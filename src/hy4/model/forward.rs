//! `hy4::model::forward` — High-speed Blackwell forward pass (`HYV4Flash`) supporting:
//! - Chunked Prefill (`M <= 2048`, attention sub-batched at `256` + LatentMoE TFQ5/FP4/FP8 wide TC)
//! - 100% CUDA-Graphed Decode (`M = 1`) and Speculative Verify (`M = 2..=32`) including Engram
//! - Dual-stream `aux_stream` overlap (`shared_experts` + paced L2 weight prefetch on MoE)
//! - External Engram (`L1, L11, L21, L31`), `iHC-4`, `HYV4FlashHyperHead`, Compressed Indexer (`kpool=4`)
//! - Exact `T == 0` AND lossless `T > 0` sampling (`hy4_sample_full_vocab_bf16` + 1-RTT TP gather)

use super::graph::Hy4Graphs;
use super::kv::{Hy4SequenceState, KvMode, LayerKvState};
use super::scratch::{Hy4Scratch, ATTN_SUB_M, MAX_BATCH_DEC, MAX_M, MAX_SPLIT_K};
use crate::hy4::config::Hy4Config;
use crate::hy4::gpu::weights::{
    DenseMlpWeights, Hy4LinearWeight, Hy4Weights, LatentMoeWeights, LayerMlpWeights, MlaWeights,
};
use crate::hy4::gpu::{dp, dtoh_subslice, htod_async_subslice, Hy4Kernels, Hy4L2PacedArgs, KArgs, MAX_VERIFY_HY4};
use crate::hy4::tp::xport::Hy4Xport;
use crate::hy4::vision::{Hy4PreparedImage, Hy4VisionTower};
use anyhow::{ensure, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DeviceSlice};
use std::sync::atomic::{fence, Ordering};
use std::sync::{Arc, OnceLock};

const L2_PACED_BUDGET_BYTES: usize = 6 * 1024 * 1024;

#[inline]
pub fn prefill_chunk_cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        crate::opts::lookup("prefill-chunk")
            .and_then(crate::opts::get)
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map(|v| v.clamp(64, MAX_M))
            .unwrap_or(2048)
    })
}

/// `ST-SPEC-047`: GPU-packed 2-bit symmetric Lloyd-Max representation of `lm_head`
/// for Tensor-Core shortlist screening + exact top-512 rescore inside `DFly2`.
pub struct Hy4LmHead2Bit {
    pub w2: CudaSlice<u32>,
    pub s2: CudaSlice<f32>,
    pub ntiles: usize,
    pub k_in: usize,
    pub n_out: usize,
}

pub struct Hy4Engine {
    pub dev: Arc<CudaDevice>,
    pub kernels: &'static Hy4Kernels,
    pub weights: Hy4Weights,
    pub lm_head_2bit: Option<Hy4LmHead2Bit>,
    pub xport: Hy4Xport,
    pub graphs: Hy4Graphs,
    pub dfly_graphs: std::sync::Mutex<Hy4Graphs>,
    pub vision: Option<Hy4VisionTower>,
}

impl Hy4Engine {
    pub fn new(dev: &Arc<CudaDevice>, mut weights: Hy4Weights, xport: Hy4Xport, enable_graphs: bool) -> Result<Self> {
        let kernels = Hy4Kernels::global(dev)?;
        let _ = crate::l2_pin::init_persisting_l2(dev);
        let vision = if weights.shard.rank == 0 {
            let cache_mib = Hy4VisionTower::resolve_cache_mib_from_opts();
            match (weights.vit.take(), weights.cfg.vision.clone()) {
                (Some(vw), Some(vc)) => Some(Hy4VisionTower::new(dev, vw, vc, cache_mib)?),
                _ => None,
            }
        } else {
            weights.vit.take();
            None
        };
        if super::spec::dfly_nvfp4_opt() {
            if let Some(ref mut dfly) = weights.dfly {
                let t_q = std::time::Instant::now();
                let (b_before, b_after) = crate::hy4::gpu::weights::quantize_dfly_to_nvfp4_46mse(dev, dfly)?;
                if b_before > 0 && weights.shard.rank == 0 {
                    crate::boot_report::notice(&format!(
                        "hy4 --dfly-nvfp4 on: baked 5L DFly2 backbone to 4/6-MSE NVFP4 ({:.1} -> {:.1} MiB in {:.0} ms)",
                        b_before as f64 / (1024.0 * 1024.0),
                        b_after as f64 / (1024.0 * 1024.0),
                        t_q.elapsed().as_secs_f64() * 1e3
                    ));
                }
            }
        }
        let use_2bit = weights.dfly.is_some()
            && crate::opts::lookup("hy4-dfly-2bit-head")
                .and_then(crate::opts::get)
                .map(|v| crate::opts::is_on_value(&v))
                .unwrap_or(true);
        let lm_head_2bit = if use_2bit {
            if let Hy4LinearWeight::Bf12 { w12, esc_off, esc_kv, eb, k_in, n_out } = &weights.lm_head {
                if *k_in % 32 == 0 && *n_out >= 1024 {
                    let ntiles = n_out.div_ceil(16);
                    let g_cnt = *k_in / 32;
                    let w2 = dev.alloc_zeros::<u32>(ntiles * g_cnt * 32)?;
                    let s2 = dev.alloc_zeros::<f32>(*n_out)?;
                    // Drain legacy stream-0 weight uploads and zero-init memsets before
                    // launching `hy4_pack_2bit_from_bf12` on non-blocking `kernels.stream`!
                    dev.synchronize()?;
                    kernels.launch(
                        "hy4_pack_2bit_from_bf12",
                        (ntiles as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w12))
                            .v(dp(esc_off))
                            .v(dp(esc_kv))
                            .v(*eb)
                            .v(dp(&w2))
                            .v(dp(&s2))
                            .v(*k_in as i32)
                            .v(*n_out as i32),
                    )?;
                    kernels.sync()?;
                    Some(Hy4LmHead2Bit { w2, s2, ntiles, k_in: *k_in, n_out: *n_out })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let graph_safe = enable_graphs && xport.is_graph_safe();
        // Drain legacy stream-0 weight uploads before non-blocking `k.stream` launches kernels.
        dev.synchronize()?;
        Ok(Self {
            dev: dev.clone(),
            kernels,
            weights,
            lm_head_2bit,
            xport,
            graphs: Hy4Graphs::new(graph_safe),
            dfly_graphs: std::sync::Mutex::new(Hy4Graphs::new(graph_safe)),
            vision,
        })
    }

    #[inline]
    pub fn stream(&self) -> sys::CUstream {
        self.kernels.stream
    }

    #[inline]
    pub fn kv_fmt_id(&self) -> i32 {
        KvMode::from_opts().kv_fmt_id()
    }

    pub fn prepare_engram_host(
        &self,
        tok_ids: &[u32],
        history_tail: &[u32],
        pos_start: usize,
    ) -> Result<(Vec<Vec<u16>>, Vec<Vec<u8>>)> {
        let mut raw_all = Vec::new();
        let mut ple_all = Vec::new();
        if self.weights.cfg.engram.is_none() || self.weights.shard.rank != 0 {
            return Ok((raw_all, ple_all));
        }
        let rt = self.weights.engram_rt.as_ref().expect("rank-0 engram runtime");
        let mut layer_rows: Vec<(usize, Vec<u32>)> = Vec::with_capacity(4);
        for l in &self.weights.layers {
            if let Some(ref en) = l.engram {
                let (row_ids, ple) = en.hash.hash_sequence(
                    tok_ids,
                    history_tail,
                    pos_start,
                    &en.lookup_table,
                    self.weights.cfg.image_token_id,
                    self.weights.cfg.video_token_id,
                );
                layer_rows.push((en.layer0, row_ids));
                ple_all.push(ple);
            }
        }
        let reqs: Vec<(usize, &[u32])> = layer_rows.iter().map(|(l0, r)| (*l0, r.as_slice())).collect();
        raw_all = rt.fetch_rows_bf16_multi(&reqs)?;
        Ok((raw_all, ple_all))
    }

    /// Parallel Engram host fetch for `B` independent decode slots (`items[m] = (tok_m, hist_tail_m, pos_m)`).
    pub fn prepare_engram_host_batch(
        &self,
        items: &[(u32, &[u32], usize)],
    ) -> Result<(Vec<Vec<u16>>, Vec<Vec<u8>>)> {
        let mut raw_all = Vec::new();
        let mut ple_all = Vec::new();
        if self.weights.cfg.engram.is_none() || self.weights.shard.rank != 0 || items.is_empty() {
            return Ok((raw_all, ple_all));
        }
        let rt = self.weights.engram_rt.as_ref().expect("rank-0 engram runtime");
        let mut layer_rows: Vec<(usize, Vec<u32>)> = Vec::with_capacity(4);
        for l in &self.weights.layers {
            if let Some(ref en) = l.engram {
                let mut rows_cat = Vec::with_capacity(items.len() * en.hash.n_heads());
                let mut ple_cat = Vec::with_capacity(items.len());
                for &(tok, hist_tail, pos) in items {
                    let (r, p) = en.hash.hash_sequence(
                        &[tok],
                        hist_tail,
                        pos,
                        &en.lookup_table,
                        self.weights.cfg.image_token_id,
                        self.weights.cfg.video_token_id,
                    );
                    rows_cat.extend_from_slice(&r);
                    ple_cat.extend_from_slice(&p);
                }
                layer_rows.push((en.layer0, rows_cat));
                ple_all.push(ple_cat);
            }
        }
        let reqs: Vec<(usize, &[u32])> = layer_rows.iter().map(|(l0, r)| (*l0, r.as_slice())).collect();
        raw_all = rt.fetch_rows_bf16_multi(&reqs)?;
        Ok((raw_all, ple_all))
    }

    /// Parallel Engram host fetch for a topological `VerifyTree` (`M <= 6`) by walking each node's
    /// exact ancestor path (`tree.parents`) back into `committed_hist_tail`.
    pub fn prepare_engram_host_tree(
        &self,
        tree: &super::spec::VerifyTree,
        committed_hist_tail: &[u32],
        base_pos: usize,
    ) -> Result<(Vec<Vec<u16>>, Vec<Vec<u8>>)> {
        let mut tails: Vec<Vec<u32>> = Vec::with_capacity(tree.tokens.len());
        for m in 0..tree.tokens.len() {
            let mut anc = Vec::with_capacity(6);
            let mut p = tree.parents[m];
            while p >= 0 {
                anc.push(tree.tokens[p as usize]);
                p = tree.parents[p as usize];
            }
            anc.reverse();
            let mut htail = Vec::with_capacity(committed_hist_tail.len() + anc.len());
            htail.extend_from_slice(committed_hist_tail);
            htail.extend_from_slice(&anc);
            if htail.len() > 4 {
                htail.drain(..htail.len() - 4);
            }
            tails.push(htail);
        }
        let items: Vec<(u32, &[u32], usize)> = (0..tree.tokens.len())
            .map(|m| (tree.tokens[m], tails[m].as_slice(), base_pos + tree.depths[m] as usize))
            .collect();
        self.prepare_engram_host_batch(&items)
    }

    pub fn encode_images(&self, images: &[Hy4PreparedImage]) -> Result<Vec<u16>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let Some(ref vit) = self.vision else {
            anyhow::bail!("vision input provided without rank-0 ViT tower");
        };
        vit.encode_images(images)
    }

    pub fn all_reduce_bf16_inplace(&self, sc: &Hy4Scratch, buf_ptr: u64, n_elems: usize) -> Result<()> {
        self.all_reduce_bf16_paced(sc, buf_ptr, n_elems, None)
    }

    /// 1-RTT distributed top-K gather across TP ranks (`tp_gather` zeroed before local write + `all_reduce`).
    pub fn gather_topk64_tp(&self, sc: &Hy4Scratch, logits_ptr: u64, rows: usize, k_top: usize) -> Result<()> {
        let k = self.kernels;
        let world = self.xport.world;
        let total = world * rows * 2 * k_top;
        if world > 1 {
            k.memset_zero(dp(&sc.tp_gather), total * 4)?;
        }
        k.launch(
            "glm53_topk64_bf16_packed",
            (rows as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(logits_ptr)
                .v(dp(&sc.tp_gather))
                .v(rows as i32)
                .v(self.weights.shard.vocab_local() as i32)
                .v(self.weights.shard.v0 as i32)
                .v(k_top as i32)
                .v(self.xport.rank as i32),
        )?;
        if world > 1 {
            self.xport.all_reduce(&self.dev, k.stream, dp(&sc.tp_gather), total)?;
        }
        Ok(())
    }

    /// 1-RTT distributed top-K gather over 512 exact-rescored shortlist candidates across TP ranks.
    pub fn gather_topk64_shortlist_tp(&self, sc: &Hy4Scratch, rows: usize, k_top: usize) -> Result<()> {
        let k = self.kernels;
        let world = self.xport.world;
        let total = world * rows * 2 * k_top;
        if world > 1 {
            k.memset_zero(dp(&sc.tp_gather), total * 4)?;
        }
        k.launch(
            "glm53_drafter_topk_shortlist",
            (rows as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.dfly_shortlist_ids))
                .v(dp(&sc.dfly_shortlist_vals))
                .v(0u64)
                .v(0u64)
                .v(dp(&sc.tp_gather))
                .v(rows as i32)
                .v(self.weights.shard.v0 as i32)
                .v(k_top as i32)
                .v(self.xport.rank as i32),
        )?;
        if world > 1 {
            self.xport.all_reduce(&self.dev, k.stream, dp(&sc.tp_gather), total)?;
        }
        Ok(())
    }

    pub fn all_reduce_bf16_paced(
        &self,
        sc: &Hy4Scratch,
        buf_ptr: u64,
        n_elems: usize,
        l2_pf: Option<&Hy4L2PacedArgs>,
    ) -> Result<()> {
        self.all_reduce_bf16_paced_dpdl(sc, buf_ptr, n_elems, 0, l2_pf)
    }

    pub fn all_reduce_bf16_paced_dpdl(
        &self,
        sc: &Hy4Scratch,
        buf_ptr: u64,
        n_elems: usize,
        dpdl_slices: usize,
        l2_pf: Option<&Hy4L2PacedArgs>,
    ) -> Result<()> {
        if self.xport.world <= 1 || n_elems == 0 {
            return Ok(());
        }
        let k = self.kernels;
        let run_ar = || -> Result<()> {
            if dpdl_slices > 0 && self.xport.all_reduce_bf16_native_dpdl(&self.dev, k.stream, buf_ptr, n_elems, dpdl_slices)? {
                return Ok(());
            }
            if self.xport.all_reduce_bf16_native(&self.dev, k.stream, buf_ptr, n_elems)? {
                return Ok(());
            }
            k.launch(
                "glm53_bf16_to_f32",
                (n_elems.div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new().v(buf_ptr).v(dp(&sc.ar_f32)).v(n_elems as i32),
            )?;
            self.xport.all_reduce(&self.dev, k.stream, dp(&sc.ar_f32), n_elems)?;
            k.launch(
                "glm53_f32_to_bf16",
                (n_elems.div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new().v(dp(&sc.ar_f32)).v(buf_ptr).v(n_elems as i32),
            )
        };
        if let Some(pf) = l2_pf {
            if pf.n > 0 {
                k.fork_aux()?;
                k.launch_l2_paced(pf, k.aux_stream)?;
                run_ar()?;
                return k.join_aux();
            }
        }
        run_ar()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens(
        &mut self,
        state: &mut Hy4SequenceState,
        sc: &mut Hy4Scratch,
        pool: Option<&crate::kv_vmm::planes::PlanePool>,
        tok_ids: &[u32],
        vis_embeds_bf16: Option<&[u16]>,
        vis_pos_map: Option<&[i32]>,
        pos3_flat: Option<&[i32]>,
        engram_raw: &[Vec<u16>],
        engram_ple: &[Vec<u8>],
        compute_logits: bool,
        record_h_prev: bool,
        use_graph: bool,
    ) -> Result<()> {
        let m = tok_ids.len();
        ensure!(m > 0 && m <= MAX_M, "hy4 forward M={m} out of [1..{MAX_M}]");
        let pos_start = state.seq_len;
        let pos_end = pos_start + m;
        state.ensure_rows(pool, pos_end)?;
        state.privatize_past(pool, pos_start, self.kernels.stream)?;
        crate::l2_pin::set_persisting_l2_phase(&self.dev, m <= MAX_VERIFY_HY4);

        // Wait for any prior async kernels on `stream` before mutating host-pinned `MappedBuf` inputs.
        self.kernels.sync()?;
        for (i, &id) in tok_ids.iter().enumerate() {
            sc.tok_ids_dev.as_mut_slice()[i] = id as i32;
        }
        sc.pos_start_dev.as_mut_slice()[0] = pos_start as i32;
        if let Some(vp) = vis_pos_map {
            ensure!(vp.len() == m);
            sc.vis_pos_map_dev.as_mut_slice()[..m].copy_from_slice(vp);
        }
        if let Some(p3) = pos3_flat {
            ensure!(p3.len() == m * 3);
            sc.pos3_dev.as_mut_slice()[..m * 3].copy_from_slice(p3);
        }
        if let Some(ve) = vis_embeds_bf16 {
            if !ve.is_empty() {
                if ve.len() > sc.vis_embeds_dev.len() {
                    sc.vis_embeds_dev = self.dev.alloc_zeros::<u16>(ve.len())?;
                    self.dev.synchronize()?;
                }
                htod_async_subslice(self.kernels.stream, ve, &mut sc.vis_embeds_dev)?;
            }
        }
        let eng_dim = self
            .weights
            .cfg
            .engram
            .as_ref()
            .map_or(1536, |ec| ec.ngram_size.saturating_sub(1) * ec.embed_dim_per_ngram);
        let has_eng_data = !engram_raw.is_empty();
        if has_eng_data {
            for (ei, (raw, ple)) in engram_raw.iter().zip(engram_ple.iter()).enumerate() {
                ensure!(raw.len() == m * eng_dim && ple.len() == m && ei < 4);
                let ple_off = ei * MAX_M;
                sc.eng_ple_mask_dev.as_mut_slice()[ple_off..ple_off + m].copy_from_slice(ple);
                let raw_byte_off = ei * MAX_M * eng_dim * 2;
                let dst_ptr = dp(&sc.eng_raw_bf16) + raw_byte_off as u64;
                let r = unsafe {
                    sys::cuMemcpyHtoDAsync_v2(dst_ptr, raw.as_ptr() as *const std::ffi::c_void, raw.len() * 2, self.kernels.stream)
                };
                ensure!(r == sys::CUresult::CUDA_SUCCESS, "hy4 engram htod: {r:?}");
            }
        }
        fence(Ordering::SeqCst);

        let graph_ok = use_graph
            && self.xport.is_graph_safe()
            && m <= MAX_VERIFY_HY4
            && vis_embeds_bf16.is_none()
            && pos3_flat.is_none();

        let split_k = if m <= 8 && pos_end >= 256 {
            ((pos_end + 255) / 256).min(MAX_SPLIT_K)
        } else {
            1
        };

        let body = |this: &Hy4Engine, sc: &mut Hy4Scratch, state: &mut Hy4SequenceState| -> Result<()> {
            let k = this.kernels;
            let cfg = &this.weights.cfg;
            let shard = &this.weights.shard;
            let h = cfg.hidden_size;
            let has_vis = vis_pos_map.is_some() && vis_embeds_bf16.is_some();
            let pos3_ptr = if pos3_flat.is_some() { dp(&sc.pos3_dev) } else { 0u64 };

            k.launch(
                "hy4_embed_vision_tile4_bf16",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&this.weights.embed_tokens))
                    .v(dp(&sc.tok_ids_dev))
                    .v(if has_vis { dp(&sc.vis_embeds_dev) } else { 0u64 })
                    .v(if has_vis { dp(&sc.vis_pos_map_dev) } else { 0u64 })
                    .v(dp(&sc.streams))
                    .v(m as i32)
                    .v(h as i32)
                    .v(shard.v0 as i32)
                    .v(shard.v1 as i32),
            )?;
            if this.xport.world > 1 {
                this.all_reduce_bf16_inplace(sc, dp(&sc.streams), m * 4 * h)?;
            }

            let mut eng_i = 0usize;
            for (l_idx, layer) in this.weights.layers.iter().enumerate() {
                if let Some(ref en) = layer.engram {
                    if has_eng_data {
                        let raw_ptr = dp(&sc.eng_raw_bf16) + (eng_i * MAX_M * eng_dim * 2) as u64;
                        let ple_ptr = sc.eng_ple_mask_dev.dev_ptr() + (eng_i * MAX_M) as u64;
                        k.launch(
                            "hy4_engram_fp8_norm_bf16",
                            (m as u32, en.hash.n_heads() as u32, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(raw_ptr)
                                .v(dp(&en.per_head_norms))
                                .v(dp(&sc.eng_norm_emb))
                                .v(m as i32)
                                .v(en.hash.n_heads() as i32)
                                .v(cfg.engram.as_ref().unwrap().head_dim as i32)
                                .v(f32::EPSILON),
                        )?;
                        k.linear_forward(&en.value_proj, dp(&sc.eng_norm_emb), dp(&sc.eng_val_bf16), m, "eng_val")?;
                        k.launch("hy4_add_bias_bf16_inplace", (((m * h + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.eng_val_bf16)).v(dp(&en.value_bias)).v(m as i32).v(h as i32))?;
                        for c in 0..4 {
                            let kdst = dp(&sc.eng_keys4_bf16) + (c * m * h * 2) as u64;
                            k.linear_forward(&en.key_projs[c], dp(&sc.eng_norm_emb), kdst, m, "eng_key")?;
                            k.launch("hy4_add_bias_bf16_inplace", (((m * h + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(kdst).v(dp(&en.key_biases[c])).v(m as i32).v(h as i32))?;
                        }
                        k.launch(
                            "hy4_engram_gate_add_bf16",
                            (m as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&sc.streams))
                                .v(dp(&sc.eng_keys4_bf16))
                                .v(dp(&sc.eng_val_bf16))
                                .v(dp(&en.norm_key))
                                .v(dp(&en.norm_query))
                                .v(dp(&en.pre_gamma))
                                .v(dp(&en.per_hc_scales))
                                .v(ple_ptr)
                                .v(m as i32)
                                .v(h as i32)
                                .v(f32::EPSILON),
                        )?;
                    }
                    eng_i += 1;
                }

                k.launch(
                    "hy4_ihc_pre_collapse_norm_bf16",
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.streams))
                        .v(dp(&layer.hc_attn.hc_fn))
                        .v(dp(&layer.hc_attn.hc_base))
                        .v(dp(&layer.hc_attn.hc_scale))
                        .v(dp(&layer.input_norm))
                        .v(dp(&sc.hc_post))
                        .v(dp(&sc.h_norm))
                        .v(m as i32)
                        .v(h as i32)
                        .v(cfg.rms_norm_eps)
                        .v(cfg.hc_eps)
                        .v(cfg.hc_magnitude),
                )?;

                let dfly_tgt_sel_ptrs = cfg
                    .dfly
                    .as_ref()
                    .and_then(|d| d.target_kv_layers.iter().position(|&tl| tl == l_idx))
                    .filter(|&ds| ds < 8)
                    .map(|ds| (state.dfly_tgt_sel_ptr(ds), state.dfly_tgt_sel_len_ptr(ds)));
                let pos_ptr_opt = if pos3_flat.is_some() { 0u64 } else { dp(&sc.pos_start_dev) };
                let mla_l2_pf = if this.xport.world > 1 {
                    match &layer.mlp {
                        LayerMlpWeights::Dense(dn) => Some(Hy4L2PacedArgs::from_ranges(
                            &[dn.gate_proj.raw_weight_range(), dn.up_proj.raw_weight_range()],
                            L2_PACED_BUDGET_BYTES,
                        )),
                        LayerMlpWeights::LatentMoe(moe) => Some(Hy4L2PacedArgs::from_ranges(
                            &[
                                moe.router_gate.raw_weight_range(),
                                moe.routed_down.raw_weight_range(),
                                moe.shared.gate_proj.raw_weight_range(),
                            ],
                            L2_PACED_BUDGET_BYTES,
                        )),
                    }
                } else {
                    None
                };
                if m <= MAX_VERIFY_HY4 {
                    if let LayerMlpWeights::LatentMoe(moe) = &layer.mlp {
                        this.launch_moe_lookahead(moe, sc, m)?;
                    }
                }
                this.run_mla_layer(
                    &layer.attn,
                    &mut state.layers[l_idx],
                    sc,
                    pos_ptr_opt,
                    pos3_ptr,
                    pos_start,
                    m,
                    split_k,
                    cfg.rms_norm_eps,
                    dfly_tgt_sel_ptrs,
                    mla_l2_pf.as_ref(),
                )?;

                k.launch(
                    "hy4_ihc_post_add_bf16",
                    (((m * h + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(dp(&sc.streams)).v(dp(&sc.block_out)).v(dp(&sc.hc_post)).v(m as i32).v(h as i32),
                )?;

                k.launch(
                    "hy4_ihc_pre_collapse_norm_bf16",
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.streams))
                        .v(dp(&layer.hc_mlp.hc_fn))
                        .v(dp(&layer.hc_mlp.hc_base))
                        .v(dp(&layer.hc_mlp.hc_scale))
                        .v(dp(&layer.post_attn_norm))
                        .v(dp(&sc.hc_post))
                        .v(dp(&sc.h_norm))
                        .v(m as i32)
                        .v(h as i32)
                        .v(cfg.rms_norm_eps)
                        .v(cfg.hc_eps)
                        .v(cfg.hc_magnitude),
                )?;

                let mlp_l2_pf = if this.xport.world > 1 && l_idx + 1 < this.weights.layers.len() {
                    let nl = &this.weights.layers[l_idx + 1];
                    Some(Hy4L2PacedArgs::from_ranges(
                        &[nl.attn.q_a_proj.raw_weight_range(), nl.attn.kv_a_proj.raw_weight_range()],
                        L2_PACED_BUDGET_BYTES,
                    ))
                } else {
                    None
                };
                match &layer.mlp {
                    LayerMlpWeights::Dense(dn) => {
                        this.run_dense_mlp(dn, dp(&sc.h_norm), dp(&sc.block_out), sc, m, k.stream)?;
                        if this.xport.world > 1 {
                            this.all_reduce_bf16_paced(sc, dp(&sc.block_out), m * h, mlp_l2_pf.as_ref())?;
                        }
                        if let Some(ref pn) = dn.post_norm {
                            k.launch("glm53_rmsnorm_bf16", (m as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.block_out)).v(dp(pn)).v(dp(&sc.block_out)).v(m as i32).v(h as i32).v(cfg.rms_norm_eps))?;
                        }
                    }
                    LayerMlpWeights::LatentMoe(moe) => {
                        this.run_latent_moe(moe, sc, m, mlp_l2_pf.as_ref())?;
                    }
                }

                k.launch(
                    "hy4_ihc_post_add_bf16",
                    (((m * h + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(dp(&sc.streams)).v(dp(&sc.block_out)).v(dp(&sc.hc_post)).v(m as i32).v(h as i32),
                )?;
                if l_idx > 0 && l_idx % crate::thermal::PASS_EVERY_LAYERS == 0 {
                    crate::thermal::pace_pass(graph_ok, || k.sync())?;
                }
            }

            if compute_logits || record_h_prev {
                k.launch(
                    "hy4_hc_head_collapse_norm_bf16",
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.streams))
                        .v(dp(&this.weights.hc_head.fn_w))
                        .v(dp(&this.weights.hc_head.base))
                        .v(dp(&this.weights.hc_head.scale))
                        .v(dp(&this.weights.final_norm))
                        .v(dp(&sc.h_collapsed))
                        .v(m as i32)
                        .v(h as i32)
                        .v(cfg.rms_norm_eps)
                        .v(cfg.hc_eps),
                )?;
                if record_h_prev {
                    let keep_m = m.min(MAX_VERIFY_HY4);
                    let src_off = ((m - keep_m) * h * 2) as u64;
                    k.d2d_copy_async_on(k.stream, dp(&sc.dfly_h_prev), dp(&sc.h_collapsed) + src_off, keep_m * h * 2)?;
                }
                if compute_logits {
                    let rows_out = if m <= MAX_VERIFY_HY4 { m } else { 1 };
                    let h_ptr = dp(&sc.h_collapsed) + (((m - rows_out) * h) * 2) as u64;
                    k.linear_forward(&this.weights.lm_head, h_ptr, dp(&sc.logits_bf16), rows_out, "lm_head")?;
                }
            }
            Ok(())
        };

        if graph_ok {
            let use_sel_any = pos_end > self.weights.cfg.index_topk;
            let g_grid = if use_sel_any {
                ((pos_end - 1) / self.weights.cfg.index_kpool + 1).div_ceil(32)
            } else {
                0
            };
            let kv0 = state.layers.first().map_or(0u64, |l| l.kv_ptr());
            let key = (
                1u8,
                m,
                split_k,
                state.slot_idx,
                (u64::from(has_eng_data))
                    | (u64::from(use_sel_any) << 1)
                    | ((g_grid as u64) << 2)
                    ^ kv0.rotate_left(17),
            );
            let mut graphs = std::mem::replace(&mut self.graphs, Hy4Graphs::new(false));
            let res = graphs.run_or_capture(self.kernels.stream, key, || body(self, sc, state));
            self.graphs = graphs;
            res?;
        } else {
            body(self, sc, state)?;
        }

        state.seq_len = pos_end;
        state.note_swa_write(pos_end);
        state.tok_history.extend_from_slice(tok_ids);
        if record_h_prev {
            let keep_m = m.min(MAX_VERIFY_HY4);
            let h = self.weights.cfg.hidden_size;
            self.kernels.d2d_copy_async_on(
                self.kernels.stream,
                dp(&state.dfly_h_prev_ring),
                dp(&sc.dfly_h_prev),
                keep_m * h * 2,
            )?;
            state.dfly_verify_base = pos_end - keep_m;
            state.dfly_verify_len = keep_m;
            state.dfly_h_prev_row = keep_m - 1;
        } else {
            state.dfly_verify_len = 0;
            state.dfly_h_prev_row = 0;
        }
        Ok(())
    }

    /// True multi-slot continuous batched decode (`ST-SERV-025`, `ST-GRAPH-012`):
    /// Advances `B` independent active slots by 1 token each in ONE batched forward + ONE multi-slot CUDA graph!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_decode_batch(
        &mut self,
        slots: &mut [Hy4SequenceState],
        slot_indices: &[usize],
        sc: &mut Hy4Scratch,
        pool: Option<&crate::kv_vmm::planes::PlanePool>,
        tok_ids: &[u32],
        engram_raw: &[Vec<u16>],
        engram_ple: &[Vec<u8>],
        use_graph: bool,
    ) -> Result<()> {
        let ones = vec![1usize; slot_indices.len()];
        self.forward_packed_batch(slots, slot_indices, &ones, sc, pool, tok_ids, engram_raw, engram_ple, use_graph)
    }

    /// Unified multi-slot packed batch decode / speculative verify (`ST-SERV-025`, `ST-GRAPH-012`, `ST-SPEC-020`):
    /// Packs `lane_sids.len()` active lanes where lane `l` contributes `lane_counts[l]` (`1..=4`) contiguous
    /// verify tokens (`total_rows = sum(lane_counts) <= MAX_BATCH_DEC`) into ONE batched forward + ONE `tag = 5`
    /// multi-slot CUDA graph replay + ONE batched `lm_head`!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_packed_batch(
        &mut self,
        slots: &mut [Hy4SequenceState],
        lane_sids: &[usize],
        lane_counts: &[usize],
        sc: &mut Hy4Scratch,
        pool: Option<&crate::kv_vmm::planes::PlanePool>,
        tok_ids: &[u32],
        engram_raw: &[Vec<u16>],
        engram_ple: &[Vec<u8>],
        use_graph: bool,
    ) -> Result<()> {
        ensure!(lane_sids.len() == lane_counts.len() && !lane_sids.is_empty(), "hy4 packed batch lane mismatch");
        let b: usize = lane_counts.iter().sum();
        ensure!(b > 0 && b <= MAX_BATCH_DEC && tok_ids.len() == b, "hy4 packed batch B={b} invalid");
        let n_layers = self.weights.layers.len();

        let mut max_pos_end = 1usize;
        for (&sid, &cnt) in lane_sids.iter().zip(lane_counts.iter()) {
            ensure!(cnt > 0 && cnt <= 4, "hy4 packed batch lane count {cnt} out of 1..=4");
            let p = slots[sid].seq_len;
            slots[sid].ensure_rows(pool, p + cnt)?;
            slots[sid].privatize_past(pool, p, self.kernels.stream)?;
            max_pos_end = max_pos_end.max(p + cnt);
        }
        crate::l2_pin::set_persisting_l2_phase(&self.dev, true);

        self.kernels.sync()?;
        let mut row_i = 0usize;
        for (&sid, &cnt) in lane_sids.iter().zip(lane_counts.iter()) {
            let p0 = slots[sid].seq_len;
            for off in 0..cnt {
                let m = row_i;
                let p = (p0 + off) as i32;
                sc.tok_ids_dev.as_mut_slice()[m] = tok_ids[m] as i32;
                sc.batch_pos_dev.as_mut_slice()[m] = p;
                sc.pos3_dev.as_mut_slice()[m * 3 + 0] = p;
                sc.pos3_dev.as_mut_slice()[m * 3 + 1] = p;
                sc.pos3_dev.as_mut_slice()[m * 3 + 2] = p;
                let mut si = 0usize;
                for li in 0..n_layers {
                    let lkv = &slots[sid].layers[li];
                    sc.batch_kv_ptrs_dev.as_mut_slice()[li * MAX_BATCH_DEC + m] = lkv.kv_ptr();
                    if lkv.is_sparse {
                        sc.batch_tok_k_ptrs_dev.as_mut_slice()[si * MAX_BATCH_DEC + m] =
                            dp(lkv.tok_k_buf.as_ref().expect("sparse tok_k"));
                        sc.batch_tok_pos3_ptrs_dev.as_mut_slice()[si * MAX_BATCH_DEC + m] =
                            dp(lkv.tok_pos3.as_ref().expect("sparse tok_pos3"));
                        sc.batch_group_k_ptrs_dev.as_mut_slice()[si * MAX_BATCH_DEC + m] =
                            dp(lkv.group_k.as_ref().expect("sparse group_k"));
                        si += 1;
                    }
                }
                row_i += 1;
            }
        }

        let eng_dim = self
            .weights
            .cfg
            .engram
            .as_ref()
            .map_or(1536, |ec| ec.ngram_size.saturating_sub(1) * ec.embed_dim_per_ngram);
        let has_eng_data = !engram_raw.is_empty();
        if has_eng_data {
            for (ei, (raw, ple)) in engram_raw.iter().zip(engram_ple.iter()).enumerate() {
                ensure!(raw.len() == b * eng_dim && ple.len() == b && ei < 4);
                let ple_off = ei * MAX_M;
                sc.eng_ple_mask_dev.as_mut_slice()[ple_off..ple_off + b].copy_from_slice(ple);
                let raw_byte_off = ei * MAX_M * eng_dim * 2;
                let dst_ptr = dp(&sc.eng_raw_bf16) + raw_byte_off as u64;
                let r = unsafe {
                    sys::cuMemcpyHtoDAsync_v2(
                        dst_ptr,
                        raw.as_ptr() as *const std::ffi::c_void,
                        raw.len() * 2,
                        self.kernels.stream,
                    )
                };
                ensure!(r == sys::CUresult::CUDA_SUCCESS, "hy4 batch engram htod: {r:?}");
            }
        }
        fence(Ordering::SeqCst);

        let split_k = if max_pos_end >= 256 {
            if b <= 4 { 4usize } else { 2usize }
        } else {
            1usize
        };
        let use_sel_any = max_pos_end > self.weights.cfg.index_topk;
        let g_grid = if use_sel_any {
            ((max_pos_end - 1) / self.weights.cfg.index_kpool + 1).div_ceil(32).max(1)
        } else {
            0usize
        };
        let ring_caps: Vec<usize> = slots[lane_sids[0]].layers.iter().map(|l| l.ring_cap).collect();
        let graph_ok = use_graph && self.xport.is_graph_safe();

        let body = |this: &Hy4Engine, sc: &mut Hy4Scratch| -> Result<()> {
            let k = this.kernels;
            let cfg = &this.weights.cfg;
            let shard = &this.weights.shard;
            let h = cfg.hidden_size;

            k.launch(
                "hy4_embed_vision_tile4_bf16",
                (b as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&this.weights.embed_tokens))
                    .v(dp(&sc.tok_ids_dev))
                    .v(0u64)
                    .v(0u64)
                    .v(dp(&sc.streams))
                    .v(b as i32)
                    .v(h as i32)
                    .v(shard.v0 as i32)
                    .v(shard.v1 as i32),
            )?;
            if this.xport.world > 1 {
                this.all_reduce_bf16_inplace(sc, dp(&sc.streams), b * 4 * h)?;
            }

            let mut eng_i = 0usize;
            let mut sparse_i = 0usize;
            for (l_idx, layer) in this.weights.layers.iter().enumerate() {
                if let Some(ref en) = layer.engram {
                    if has_eng_data {
                        let raw_ptr = dp(&sc.eng_raw_bf16) + (eng_i * MAX_M * eng_dim * 2) as u64;
                        let ple_ptr = sc.eng_ple_mask_dev.dev_ptr() + (eng_i * MAX_M) as u64;
                        k.launch(
                            "hy4_engram_fp8_norm_bf16",
                            (b as u32, en.hash.n_heads() as u32, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(raw_ptr)
                                .v(dp(&en.per_head_norms))
                                .v(dp(&sc.eng_norm_emb))
                                .v(b as i32)
                                .v(en.hash.n_heads() as i32)
                                .v(cfg.engram.as_ref().unwrap().head_dim as i32)
                                .v(f32::EPSILON),
                        )?;
                        k.linear_forward(&en.value_proj, dp(&sc.eng_norm_emb), dp(&sc.eng_val_bf16), b, "eng_val")?;
                        k.launch("hy4_add_bias_bf16_inplace", (((b * h + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.eng_val_bf16)).v(dp(&en.value_bias)).v(b as i32).v(h as i32))?;
                        for c in 0..4 {
                            let kdst = dp(&sc.eng_keys4_bf16) + (c * b * h * 2) as u64;
                            k.linear_forward(&en.key_projs[c], dp(&sc.eng_norm_emb), kdst, b, "eng_key")?;
                            k.launch("hy4_add_bias_bf16_inplace", (((b * h + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(kdst).v(dp(&en.key_biases[c])).v(b as i32).v(h as i32))?;
                        }
                        k.launch(
                            "hy4_engram_gate_add_bf16",
                            (b as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&sc.streams))
                                .v(dp(&sc.eng_keys4_bf16))
                                .v(dp(&sc.eng_val_bf16))
                                .v(dp(&en.norm_key))
                                .v(dp(&en.norm_query))
                                .v(dp(&en.pre_gamma))
                                .v(dp(&en.per_hc_scales))
                                .v(ple_ptr)
                                .v(b as i32)
                                .v(h as i32)
                                .v(f32::EPSILON),
                        )?;
                    }
                    eng_i += 1;
                }

                k.launch(
                    "hy4_ihc_pre_collapse_norm_bf16",
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.streams))
                        .v(dp(&layer.hc_attn.hc_fn))
                        .v(dp(&layer.hc_attn.hc_base))
                        .v(dp(&layer.hc_attn.hc_scale))
                        .v(dp(&layer.input_norm))
                        .v(dp(&sc.hc_post))
                        .v(dp(&sc.h_norm))
                        .v(b as i32)
                        .v(h as i32)
                        .v(cfg.rms_norm_eps)
                        .v(cfg.hc_eps)
                        .v(cfg.hc_magnitude),
                )?;

                let mla_l2_pf = if this.xport.world > 1 {
                    match &layer.mlp {
                        LayerMlpWeights::Dense(dn) => Some(Hy4L2PacedArgs::from_ranges(
                            &[dn.gate_proj.raw_weight_range(), dn.up_proj.raw_weight_range()],
                            L2_PACED_BUDGET_BYTES,
                        )),
                        LayerMlpWeights::LatentMoe(moe) => Some(Hy4L2PacedArgs::from_ranges(
                            &[
                                moe.router_gate.raw_weight_range(),
                                moe.routed_down.raw_weight_range(),
                                moe.shared.gate_proj.raw_weight_range(),
                            ],
                            L2_PACED_BUDGET_BYTES,
                        )),
                    }
                } else {
                    None
                };

                let is_sparse = layer.attn.indexer.is_some();
                if b <= MAX_VERIFY_HY4 {
                    if let LayerMlpWeights::LatentMoe(moe) = &layer.mlp {
                        this.launch_moe_lookahead(moe, sc, b)?;
                    }
                }
                this.run_mla_layer_batch(
                    &layer.attn,
                    l_idx,
                    sparse_i,
                    ring_caps[l_idx],
                    sc,
                    b,
                    split_k,
                    use_sel_any,
                    g_grid,
                    cfg.rms_norm_eps,
                    mla_l2_pf.as_ref(),
                )?;
                if is_sparse {
                    sparse_i += 1;
                }

                k.launch(
                    "hy4_ihc_post_add_bf16",
                    (((b * h + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(dp(&sc.streams)).v(dp(&sc.block_out)).v(dp(&sc.hc_post)).v(b as i32).v(h as i32),
                )?;

                k.launch(
                    "hy4_ihc_pre_collapse_norm_bf16",
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.streams))
                        .v(dp(&layer.hc_mlp.hc_fn))
                        .v(dp(&layer.hc_mlp.hc_base))
                        .v(dp(&layer.hc_mlp.hc_scale))
                        .v(dp(&layer.post_attn_norm))
                        .v(dp(&sc.hc_post))
                        .v(dp(&sc.h_norm))
                        .v(b as i32)
                        .v(h as i32)
                        .v(cfg.rms_norm_eps)
                        .v(cfg.hc_eps)
                        .v(cfg.hc_magnitude),
                )?;

                let mlp_l2_pf = if this.xport.world > 1 && l_idx + 1 < this.weights.layers.len() {
                    let nl = &this.weights.layers[l_idx + 1];
                    Some(Hy4L2PacedArgs::from_ranges(
                        &[nl.attn.q_a_proj.raw_weight_range(), nl.attn.kv_a_proj.raw_weight_range()],
                        L2_PACED_BUDGET_BYTES,
                    ))
                } else {
                    None
                };
                match &layer.mlp {
                    LayerMlpWeights::Dense(dn) => {
                        this.run_dense_mlp(dn, dp(&sc.h_norm), dp(&sc.block_out), sc, b, k.stream)?;
                        if this.xport.world > 1 {
                            this.all_reduce_bf16_paced(sc, dp(&sc.block_out), b * h, mlp_l2_pf.as_ref())?;
                        }
                        if let Some(ref pn) = dn.post_norm {
                            k.launch("glm53_rmsnorm_bf16", (b as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.block_out)).v(dp(pn)).v(dp(&sc.block_out)).v(b as i32).v(h as i32).v(cfg.rms_norm_eps))?;
                        }
                    }
                    LayerMlpWeights::LatentMoe(moe) => {
                        this.run_latent_moe(moe, sc, b, mlp_l2_pf.as_ref())?;
                    }
                }

                k.launch(
                    "hy4_ihc_post_add_bf16",
                    (((b * h + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(dp(&sc.streams)).v(dp(&sc.block_out)).v(dp(&sc.hc_post)).v(b as i32).v(h as i32),
                )?;
                if l_idx > 0 && l_idx % crate::thermal::PASS_EVERY_LAYERS == 0 {
                    crate::thermal::pace_pass(graph_ok, || k.sync())?;
                }
            }

            k.launch(
                "hy4_hc_head_collapse_norm_bf16",
                (b as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.streams))
                    .v(dp(&this.weights.hc_head.fn_w))
                    .v(dp(&this.weights.hc_head.base))
                    .v(dp(&this.weights.hc_head.scale))
                    .v(dp(&this.weights.final_norm))
                    .v(dp(&sc.h_collapsed))
                    .v(b as i32)
                    .v(h as i32)
                    .v(cfg.rms_norm_eps)
                    .v(cfg.hc_eps),
            )?;
            k.d2d_copy_async_on(k.stream, dp(&sc.dfly_h_prev), dp(&sc.h_collapsed), b * h * 2)?;
            k.linear_forward(&this.weights.lm_head, dp(&sc.h_collapsed), dp(&sc.logits_bf16), b, "lm_head")
        };

        if graph_ok {
            let key = (
                5u8,
                b,
                split_k,
                g_grid,
                u64::from(has_eng_data) | (u64::from(use_sel_any) << 1),
            );
            let mut graphs = std::mem::replace(&mut self.graphs, Hy4Graphs::new(false));
            let res = graphs.run_or_capture(self.kernels.stream, key, || body(self, sc));
            self.graphs = graphs;
            res?;
        } else {
            body(self, sc)?;
        }

        let h = self.weights.cfg.hidden_size;
        let mut off_row = 0usize;
        for (&sid, &cnt) in lane_sids.iter().zip(lane_counts.iter()) {
            let st = &mut slots[sid];
            st.seq_len += cnt;
            st.note_swa_write(st.seq_len);
            st.tok_history.extend_from_slice(&tok_ids[off_row..off_row + cnt]);
            let keep_c = cnt.min(MAX_VERIFY_HY4);
            self.kernels.d2d_copy_async_on(
                self.kernels.stream,
                dp(&st.dfly_h_prev_ring),
                dp(&sc.dfly_h_prev) + (off_row * h * 2) as u64,
                keep_c * h * 2,
            )?;
            st.dfly_verify_base = st.seq_len - keep_c;
            st.dfly_verify_len = keep_c;
            st.dfly_h_prev_row = keep_c - 1;
            self.kernels.memset_zero_on(self.kernels.stream, dp(&st.dfly_tgt_sel_len), 8 * 4)?;
            off_row += cnt;
        }
        Ok(())
    }

    /// Zero-retrain DWarp 2-branch Pivot-Tree verify pass (`M <= 6`, CUDA-graphed on `tag = 6`!):
    /// Writes tree nodes to temporary KV slots `[base_pos .. base_pos + M)`, masks non-ancestor tree
    /// nodes in both SWA-512 and IndexedSparse MLA (`hy4_mla_decode_splitk_tree` + `hy4_idx_select_topk_tree`),
    /// and leaves `state.seq_len` unchanged until `commit_tree_path` compacts the accepted branch!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_verify_tree(
        &mut self,
        state: &mut Hy4SequenceState,
        sc: &mut Hy4Scratch,
        pool: Option<&crate::kv_vmm::planes::PlanePool>,
        tree: &super::spec::VerifyTree,
        engram_raw: &[Vec<u16>],
        engram_ple: &[Vec<u8>],
        use_graph: bool,
    ) -> Result<()> {
        let m = tree.tokens.len();
        ensure!(m > 0 && m <= MAX_VERIFY_HY4, "hy4 tree verify M={m} out of 1..={MAX_VERIFY_HY4}");
        let base_pos = state.seq_len;
        let pos_end = base_pos + m;
        state.ensure_rows(pool, pos_end)?;
        state.privatize_past(pool, base_pos, self.kernels.stream)?;
        crate::l2_pin::set_persisting_l2_phase(&self.dev, true);

        self.kernels.sync()?;
        sc.pos_start_dev.as_mut_slice()[0] = base_pos as i32;
        for r in 0..m {
            sc.tok_ids_dev.as_mut_slice()[r] = tree.tokens[r] as i32;
            sc.tree_depths_dev.as_mut_slice()[r] = tree.depths[r];
            sc.tree_anc_masks_dev.as_mut_slice()[r] = tree.anc_masks[r];
            let p_eff = (base_pos as i32) + tree.depths[r];
            sc.pos3_dev.as_mut_slice()[r * 3 + 0] = p_eff;
            sc.pos3_dev.as_mut_slice()[r * 3 + 1] = p_eff;
            sc.pos3_dev.as_mut_slice()[r * 3 + 2] = p_eff;
        }
        let eng_dim = self
            .weights
            .cfg
            .engram
            .as_ref()
            .map_or(1536, |ec| ec.ngram_size.saturating_sub(1) * ec.embed_dim_per_ngram);
        let has_eng_data = !engram_raw.is_empty();
        if has_eng_data {
            for (ei, (raw, ple)) in engram_raw.iter().zip(engram_ple.iter()).enumerate() {
                ensure!(raw.len() == m * eng_dim && ple.len() == m && ei < 4);
                let ple_off = ei * MAX_M;
                sc.eng_ple_mask_dev.as_mut_slice()[ple_off..ple_off + m].copy_from_slice(ple);
                let raw_byte_off = ei * MAX_M * eng_dim * 2;
                let dst_ptr = dp(&sc.eng_raw_bf16) + raw_byte_off as u64;
                let r = unsafe {
                    sys::cuMemcpyHtoDAsync_v2(
                        dst_ptr,
                        raw.as_ptr() as *const std::ffi::c_void,
                        raw.len() * 2,
                        self.kernels.stream,
                    )
                };
                ensure!(r == sys::CUresult::CUDA_SUCCESS, "hy4 tree engram htod: {r:?}");
            }
        }
        fence(Ordering::SeqCst);

        let split_k = if pos_end >= 256 {
            ((pos_end + 255) / 256).min(MAX_SPLIT_K)
        } else {
            1
        };
        let use_sel_any = pos_end > self.weights.cfg.index_topk;
        let g_grid = if use_sel_any {
            ((pos_end - 1) / self.weights.cfg.index_kpool + 1).div_ceil(32).max(1)
        } else {
            0
        };
        let graph_ok = use_graph && self.xport.is_graph_safe();

        let body = |this: &Hy4Engine, sc: &mut Hy4Scratch, state: &mut Hy4SequenceState| -> Result<()> {
            let k = this.kernels;
            let cfg = &this.weights.cfg;
            let shard = &this.weights.shard;
            let h = cfg.hidden_size;

            k.launch(
                "hy4_embed_vision_tile4_bf16",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&this.weights.embed_tokens))
                    .v(dp(&sc.tok_ids_dev))
                    .v(0u64)
                    .v(0u64)
                    .v(dp(&sc.streams))
                    .v(m as i32)
                    .v(h as i32)
                    .v(shard.v0 as i32)
                    .v(shard.v1 as i32),
            )?;
            if this.xport.world > 1 {
                this.all_reduce_bf16_inplace(sc, dp(&sc.streams), m * 4 * h)?;
            }

            let mut eng_i = 0usize;
            for (l_idx, layer) in this.weights.layers.iter().enumerate() {
                if let Some(ref en) = layer.engram {
                    if has_eng_data {
                        let raw_ptr = dp(&sc.eng_raw_bf16) + (eng_i * MAX_M * eng_dim * 2) as u64;
                        let ple_ptr = sc.eng_ple_mask_dev.dev_ptr() + (eng_i * MAX_M) as u64;
                        k.launch(
                            "hy4_engram_fp8_norm_bf16",
                            (m as u32, en.hash.n_heads() as u32, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(raw_ptr)
                                .v(dp(&en.per_head_norms))
                                .v(dp(&sc.eng_norm_emb))
                                .v(m as i32)
                                .v(en.hash.n_heads() as i32)
                                .v(cfg.engram.as_ref().unwrap().head_dim as i32)
                                .v(f32::EPSILON),
                        )?;
                        k.linear_forward(&en.value_proj, dp(&sc.eng_norm_emb), dp(&sc.eng_val_bf16), m, "eng_val")?;
                        k.launch("hy4_add_bias_bf16_inplace", (((m * h + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.eng_val_bf16)).v(dp(&en.value_bias)).v(m as i32).v(h as i32))?;
                        for s_i in 0..4usize {
                            let kp_dst = dp(&sc.eng_keys4_bf16) + (s_i * m * h * 2) as u64;
                            k.linear_forward(&en.key_projs[s_i], dp(&sc.eng_norm_emb), kp_dst, m, "eng_key")?;
                            k.launch("hy4_add_bias_bf16_inplace", (((m * h + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(kp_dst).v(dp(&en.key_biases[s_i])).v(m as i32).v(h as i32))?;
                        }
                        k.launch(
                            "hy4_engram_gate_add_bf16",
                            (m as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&sc.streams))
                                .v(dp(&sc.eng_keys4_bf16))
                                .v(dp(&sc.eng_val_bf16))
                                .v(dp(&en.norm_key))
                                .v(dp(&en.norm_query))
                                .v(dp(&en.pre_gamma))
                                .v(dp(&en.per_hc_scales))
                                .v(ple_ptr)
                                .v(m as i32)
                                .v(h as i32)
                                .v(f32::EPSILON),
                        )?;
                    }
                    eng_i += 1;
                }

                k.launch(
                    "hy4_ihc_pre_collapse_norm_bf16",
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.streams))
                        .v(dp(&layer.hc_attn.hc_fn))
                        .v(dp(&layer.hc_attn.hc_base))
                        .v(dp(&layer.hc_attn.hc_scale))
                        .v(dp(&layer.input_norm))
                        .v(dp(&sc.hc_post))
                        .v(dp(&sc.h_norm))
                        .v(m as i32)
                        .v(h as i32)
                        .v(cfg.rms_norm_eps)
                        .v(cfg.hc_eps)
                        .v(cfg.hc_magnitude),
                )?;

                let dfly_tgt_sel_ptrs = cfg
                    .dfly
                    .as_ref()
                    .and_then(|d| d.target_kv_layers.iter().position(|&tl| tl == l_idx))
                    .filter(|&ds| ds < 8)
                    .map(|ds| (state.dfly_tgt_sel_ptr(ds), state.dfly_tgt_sel_len_ptr(ds)));
                let mla_l2_pf = if this.xport.world > 1 {
                    match &layer.mlp {
                        LayerMlpWeights::Dense(dn) => Some(Hy4L2PacedArgs::from_ranges(
                            &[dn.gate_proj.raw_weight_range(), dn.up_proj.raw_weight_range()],
                            L2_PACED_BUDGET_BYTES,
                        )),
                        LayerMlpWeights::LatentMoe(moe) => Some(Hy4L2PacedArgs::from_ranges(
                            &[
                                moe.router_gate.raw_weight_range(),
                                moe.routed_down.raw_weight_range(),
                                moe.shared.gate_proj.raw_weight_range(),
                            ],
                            L2_PACED_BUDGET_BYTES,
                        )),
                    }
                } else {
                    None
                };
                if m <= MAX_VERIFY_HY4 {
                    if let LayerMlpWeights::LatentMoe(moe) = &layer.mlp {
                        this.launch_moe_lookahead(moe, sc, m)?;
                    }
                }
                this.run_mla_layer_tree(
                    &layer.attn,
                    &mut state.layers[l_idx],
                    sc,
                    base_pos,
                    m,
                    split_k,
                    cfg.rms_norm_eps,
                    dfly_tgt_sel_ptrs,
                    mla_l2_pf.as_ref(),
                )?;

                k.launch(
                    "hy4_ihc_post_add_bf16",
                    (((m * h + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(dp(&sc.streams)).v(dp(&sc.block_out)).v(dp(&sc.hc_post)).v(m as i32).v(h as i32),
                )?;

                k.launch(
                    "hy4_ihc_pre_collapse_norm_bf16",
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.streams))
                        .v(dp(&layer.hc_mlp.hc_fn))
                        .v(dp(&layer.hc_mlp.hc_base))
                        .v(dp(&layer.hc_mlp.hc_scale))
                        .v(dp(&layer.post_attn_norm))
                        .v(dp(&sc.hc_post))
                        .v(dp(&sc.h_norm))
                        .v(m as i32)
                        .v(h as i32)
                        .v(cfg.rms_norm_eps)
                        .v(cfg.hc_eps)
                        .v(cfg.hc_magnitude),
                )?;

                let next_l2_pf = if this.xport.world > 1 {
                    this.weights.layers.get(l_idx + 1).map(|nl| {
                        Hy4L2PacedArgs::from_ranges(
                            &[nl.attn.q_a_proj.raw_weight_range(), nl.attn.kv_a_proj.raw_weight_range()],
                            L2_PACED_BUDGET_BYTES,
                        )
                    })
                } else {
                    None
                };
                match &layer.mlp {
                    LayerMlpWeights::Dense(dn) => {
                        this.run_dense_mlp(dn, dp(&sc.h_norm), dp(&sc.block_out), sc, m, k.stream)?;
                        if this.xport.world > 1 {
                            this.all_reduce_bf16_paced(sc, dp(&sc.block_out), m * h, next_l2_pf.as_ref())?;
                        }
                        if let Some(ref pn) = dn.post_norm {
                            k.launch("glm53_rmsnorm_bf16", (m as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.block_out)).v(dp(pn)).v(dp(&sc.block_out)).v(m as i32).v(h as i32).v(cfg.rms_norm_eps))?;
                        }
                    }
                    LayerMlpWeights::LatentMoe(moe) => {
                        this.run_latent_moe(moe, sc, m, next_l2_pf.as_ref())?;
                    }
                }
                k.launch(
                    "hy4_ihc_post_add_bf16",
                    (((m * h + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(dp(&sc.streams)).v(dp(&sc.block_out)).v(dp(&sc.hc_post)).v(m as i32).v(h as i32),
                )?;
                if l_idx > 0 && l_idx % crate::thermal::PASS_EVERY_LAYERS == 0 {
                    crate::thermal::pace_pass(graph_ok, || k.sync())?;
                }
            }

            k.launch(
                "hy4_hc_head_collapse_norm_bf16",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.streams))
                    .v(dp(&this.weights.hc_head.fn_w))
                    .v(dp(&this.weights.hc_head.base))
                    .v(dp(&this.weights.hc_head.scale))
                    .v(dp(&this.weights.final_norm))
                    .v(dp(&sc.h_collapsed))
                    .v(m as i32)
                    .v(h as i32)
                    .v(cfg.rms_norm_eps)
                    .v(cfg.hc_eps),
            )?;
            k.d2d_copy_async_on(k.stream, dp(&sc.dfly_h_prev), dp(&sc.h_collapsed), m * h * 2)?;
            k.linear_forward(&this.weights.lm_head, dp(&sc.h_collapsed), dp(&sc.logits_bf16), m, "lm_head")
        };

        if graph_ok {
            let key = (
                6u8,
                m,
                split_k,
                state.slot_idx,
                u64::from(has_eng_data) | (u64::from(use_sel_any) << 1) | ((g_grid as u64) << 2),
            );
            let mut graphs = std::mem::replace(&mut self.graphs, Hy4Graphs::new(false));
            let res = graphs.run_or_capture(self.kernels.stream, key, || body(self, sc, state));
            self.graphs = graphs;
            res?;
        } else {
            body(self, sc, state)?;
        }
        state.note_swa_write(pos_end);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_mla_layer_tree(
        &self,
        mla: &MlaWeights,
        kv_state: &mut LayerKvState,
        sc: &mut Hy4Scratch,
        base_pos_fb: usize,
        m: usize,
        split_k: usize,
        rms_eps: f32,
        dfly_tgt_sel_ptrs: Option<(u64, u64)>,
        l2_pf: Option<&Hy4L2PacedArgs>,
    ) -> Result<()> {
        let k = self.kernels;
        let cfg = &self.weights.cfg;
        let h = cfg.hidden_size;
        let nh = mla.nh_local;
        let qk_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
        let v_hd = cfg.v_head_dim;
        let attn_scale = (qk_dim as f32).powf(-0.5);
        let pos_start_ptr = dp(&sc.pos_start_dev);
        let pos3_ptr = dp(&sc.pos3_dev);

        k.linear_pair2_on(k.stream, &mla.q_a_proj, dp(&sc.q_lora_buf), &mla.kv_a_proj, dp(&sc.kv_a_raw), dp(&sc.h_norm), m, "mla_qa", "mla_kva")?;
        k.launch(
            "glm53_rmsnorm_bf16",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&sc.q_lora_buf)).v(dp(&mla.q_a_norm)).v(dp(&sc.q_lora_norm)).v(m as i32).v(cfg.q_lora_rank as i32).v(rms_eps),
        )?;
        k.linear_forward(&mla.q_b_proj, dp(&sc.q_lora_norm), dp(&sc.q_full), m, "mla_qb")?;
        k.linear_forward(&mla.linear_gate, dp(&sc.h_norm), dp(&sc.linear_gate_act), m, "mla_gate")?;
        k.launch(
            "hy4_mla_rope_q_interleave_bf16",
            ((m * nh) as u32, 1, 1),
            (32, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.q_full))
                .v(pos3_ptr)
                .v(pos_start_ptr)
                .v(base_pos_fb as i32)
                .v(m as i32)
                .v(nh as i32)
                .v(cfg.qk_nope_head_dim as i32)
                .v(cfg.mrope_section[1] as i32)
                .v(cfg.mrope_section[2] as i32)
                .v(mla.rope_theta),
        )?;
        k.launch(
            "hy4_mla_prep_kv_interleave",
            (m as u32, 1, 1),
            (512, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.kv_a_raw))
                .v(dp(&mla.kv_a_norm))
                .v(kv_state.kv_ptr())
                .v(0u64)
                .v(0u64)
                .v(pos3_ptr)
                .v(pos_start_ptr)
                .v(base_pos_fb as i32)
                .v(m as i32)
                .v(0i32)
                .v(kv_state.ring_cap as i32)
                .v(self.kv_fmt_id())
                .v(cfg.mrope_section[1] as i32)
                .v(cfg.mrope_section[2] as i32)
                .v(mla.rope_theta)
                .v(rms_eps),
        )?;

        let mut use_sel = false;
        if let Some(ref ix) = mla.indexer {
            k.linear_forward(&ix.query_proj, dp(&sc.q_lora_norm), dp(&sc.idx_q), m, "idx_q")?;
            k.linear_pair2_on(k.stream, &ix.token_key_proj, dp(&sc.idx_tk_raw), &ix.head_weight_proj, dp(&sc.idx_hw_bf16), dp(&sc.h_norm), m, "idx_tk", "idx_hw")?;
            k.launch(
                "hy4_idx_prep_q_tok_bf16",
                (m as u32, (cfg.index_n_heads + 1) as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.idx_q))
                    .v(dp(&sc.idx_tk_raw))
                    .v(dp(&ix.token_key_norm))
                    .v(dp(kv_state.tok_k_buf.as_ref().unwrap()))
                    .v(dp(kv_state.tok_pos3.as_ref().unwrap()))
                    .v(pos3_ptr)
                    .v(pos_start_ptr)
                    .v(base_pos_fb as i32)
                    .v(m as i32)
                    .v(cfg.index_n_heads as i32)
                    .v(cfg.mrope_section[1] as i32)
                    .v(cfg.mrope_section[2] as i32)
                    .v(mla.rope_theta)
                    .v(rms_eps),
            )?;
            if (base_pos_fb + m) > cfg.index_topk {
                use_sel = true;
                let g_raw = ((base_pos_fb + m - 1) / cfg.index_kpool) + 1;
                let g_blocks = g_raw.div_ceil(32).max(1);
                let g_tot = g_blocks * 32;
                let g_stride = sc.max_groups.max(1);
                let idx_head_scale = (cfg.index_n_heads as f32).powf(-0.5) * (cfg.index_head_dim as f32).powf(-0.5);
                k.launch(
                    "hy4_idx_score_groups_bf16",
                    (g_blocks as u32, m as u32, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.idx_q))
                        .v(dp(&sc.idx_hw_bf16))
                        .v(dp(kv_state.group_k.as_ref().unwrap()))
                        .v(dp(&sc.idx_scores))
                        .v(0u64)
                        .v(pos_start_ptr)
                        .v(base_pos_fb as i32)
                        .v(m as i32)
                        .v(cfg.index_n_heads as i32)
                        .v(g_tot as i32)
                        .v(g_stride as i32)
                        .v(idx_head_scale),
                )?;
                k.launch(
                    "hy4_idx_select_topk_tree",
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.idx_scores))
                        .v(dp(&sc.sel_indices))
                        .v(dp(&sc.sel_lens))
                        .v(dp(&sc.tree_anc_masks_dev))
                        .v(pos_start_ptr)
                        .v(base_pos_fb as i32)
                        .v(m as i32)
                        .v(g_stride as i32)
                        .v(cfg.index_topk as i32),
                )?;
                if let Some((dst_sel, dst_len)) = dfly_tgt_sel_ptrs {
                    k.d2d_copy_async_on(k.stream, dst_sel, dp(&sc.sel_indices), cfg.index_topk * 4)?;
                    k.d2d_copy_async_on(k.stream, dst_len, dp(&sc.sel_lens), 4)?;
                }
            } else if let Some((_, dst_len)) = dfly_tgt_sel_ptrs {
                k.memset_zero_on(k.stream, dst_len, 4)?;
            }
        }

        k.launch("hy4_mla_absorb_q_bf16", ((nh * 2) as u32, m.div_ceil(4) as u32, 1), (128, 1, 1), 0, KArgs::new().v(dp(&sc.q_full)).v(dp(&mla.w_uk)).v(dp(&sc.q_abs)).v(m as i32).v(nh as i32))?;
        k.launch(
            "hy4_mla_decode_splitk_tree",
            (split_k as u32, (m * nh) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.q_abs))
                .v(kv_state.kv_ptr())
                .v(if use_sel { dp(&sc.sel_indices) } else { 0u64 })
                .v(if use_sel { dp(&sc.sel_lens) } else { 0u64 })
                .v(pos_start_ptr)
                .v(dp(&sc.tree_depths_dev))
                .v(dp(&sc.tree_anc_masks_dev))
                .v(base_pos_fb as i32)
                .v(dp(&sc.part_o))
                .v(dp(&sc.part_ml))
                .v(m as i32)
                .v(nh as i32)
                .v(split_k as i32)
                .v(cfg.index_topk as i32)
                .v(mla.window as i32)
                .v(kv_state.ring_cap as i32)
                .v(self.kv_fmt_id())
                .v(attn_scale),
        )?;
        k.launch(
            "hy4_mla_decode_reduce_sink",
            ((m * nh) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&sc.part_o)).v(dp(&sc.part_ml)).v(dp(&mla.sinks)).v(dp(&sc.o_lat)).v(m as i32).v(nh as i32).v(split_k as i32),
        )?;
        k.launch(
            "hy4_mla_project_o_gate_bf16",
            (v_hd.div_ceil(8) as u32, (m.div_ceil(8) * nh) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&sc.o_lat)).v(dp(&mla.w_uv)).v(dp(&sc.linear_gate_act)).v(dp(&sc.attn_o_pre)).v(m as i32).v(nh as i32).v(v_hd as i32),
        )?;
        k.linear_forward(&mla.o_proj, dp(&sc.attn_o_pre), dp(&sc.block_out), m, "mla_o")?;
        if self.xport.world > 1 {
            self.all_reduce_bf16_paced(sc, dp(&sc.block_out), m * h, l2_pf)?;
        }
        k.launch(
            "glm53_rmsnorm_bf16",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&sc.block_out)).v(dp(&mla.post_proj_norm)).v(dp(&sc.block_out)).v(m as i32).v(h as i32).v(rms_eps),
        )
    }

    /// Commit the accepted topological path `path[0..acc]` after `forward_verify_tree`:
    /// 1) Runs 1-launch overwrite-safe `hy4_tree_compact_kv_idx` if any alt branch node was taken (`path != 0..acc`),
    /// 2) Compresses any newly completed `kpool = 4` indexer groups `[old_g .. new_g)`,
    /// 3) Copies terminal accepted node's hidden state `sc.dfly_h_prev[last_node]` -> `state.dfly_h_prev_ring[0]`,
    /// 4) Truncates VMM pool to `new_len = base_pos + path.len()` and updates `state.seq_len` & `state.tok_history`!
    #[allow(clippy::too_many_arguments)]
    pub fn commit_tree_path(
        &mut self,
        state: &mut Hy4SequenceState,
        sc: &mut Hy4Scratch,
        pool: Option<&crate::kv_vmm::planes::PlanePool>,
        base_pos: usize,
        path: &[usize],
        committed_input_tokens: &[u32],
    ) -> Result<()> {
        let acc = path.len();
        ensure!(acc >= 1 && acc <= MAX_VERIFY_HY4 && committed_input_tokens.len() == acc);
        let k = self.kernels;
        let cfg = &self.weights.cfg;
        let n_layers = self.weights.layers.len();
        let needs_compact = path.iter().enumerate().any(|(i, &s)| s != i);

        if needs_compact {
            k.sync()?;
            for (i, &s) in path.iter().enumerate() {
                sc.tree_path_dev.as_mut_slice()[i] = s as i32;
            }
            for li in 0..n_layers {
                let lkv = &state.layers[li];
                sc.compact_kv_ptrs_dev.as_mut_slice()[li] = lkv.kv_ptr();
                sc.compact_tok_k_ptrs_dev.as_mut_slice()[li] =
                    lkv.tok_k_buf.as_ref().map_or(0u64, dp);
                sc.compact_tok_pos3_ptrs_dev.as_mut_slice()[li] =
                    lkv.tok_pos3.as_ref().map_or(0u64, dp);
                sc.compact_ring_caps_dev.as_mut_slice()[li] = lkv.ring_cap as i32;
            }
            fence(Ordering::SeqCst);
            k.launch(
                "hy4_tree_compact_kv_idx",
                (n_layers as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.compact_kv_ptrs_dev))
                    .v(dp(&sc.compact_tok_k_ptrs_dev))
                    .v(dp(&sc.compact_tok_pos3_ptrs_dev))
                    .v(dp(&sc.compact_ring_caps_dev))
                    .v(dp(&sc.tree_path_dev))
                    .v(n_layers as i32)
                    .v(base_pos as i32)
                    .v(acc as i32)
                    .v(self.kv_fmt_id()),
            )?;
        }

        let new_len = base_pos + acc;
        let g0 = base_pos / cfg.index_kpool;
        let g1 = new_len / cfg.index_kpool;
        if g1 > g0 {
            let n_groups = g1 - g0;
            for (li, layer) in self.weights.layers.iter().enumerate() {
                if let Some(ref idx) = layer.attn.indexer {
                    let lkv = &state.layers[li];
                    k.launch(
                        "hy4_idx_compress_kpool_f32",
                        (n_groups as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(lkv.tok_k_buf.as_ref().unwrap()))
                            .v(dp(lkv.tok_pos3.as_ref().unwrap()))
                            .v(dp(&idx.key_value_proj_f32))
                            .v(dp(&idx.key_gate_proj_f32))
                            .v(dp(&idx.intra_group_ape_f32))
                            .v(dp(&idx.key_norm_f32))
                            .v(dp(lkv.group_k.as_ref().unwrap()))
                            .v(0u64)
                            .v(0i32)
                            .v(cfg.index_kpool as i32)
                            .v(g0 as i32)
                            .v(n_groups as i32)
                            .v(cfg.mrope_section[1] as i32)
                            .v(cfg.mrope_section[2] as i32)
                            .v(layer.attn.rope_theta)
                            .v(cfg.rms_norm_eps),
                    )?;
                }
            }
        }

        let h = cfg.hidden_size;
        let last_node = path[acc - 1];
        k.d2d_copy_async_on(
            k.stream,
            dp(&state.dfly_h_prev_ring),
            dp(&sc.dfly_h_prev) + (last_node * h * 2) as u64,
            h * 2,
        )?;
        state.seq_len = new_len;
        state.note_swa_write(new_len);
        state.tok_history.extend_from_slice(committed_input_tokens);
        state.dfly_verify_base = new_len - 1;
        state.dfly_verify_len = 1;
        state.dfly_h_prev_row = 0;
        if let Some(p) = pool {
            let _ = p.truncate(state.slot_idx, new_len, k.stream)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_mla_layer_batch(
        &self,
        mla: &MlaWeights,
        layer_idx: usize,
        sparse_idx: usize,
        ring_cap: usize,
        sc: &mut Hy4Scratch,
        b: usize,
        split_k: usize,
        use_sel_any: bool,
        g_grid: usize,
        rms_eps: f32,
        l2_pf: Option<&Hy4L2PacedArgs>,
    ) -> Result<()> {
        let k = self.kernels;
        let cfg = &self.weights.cfg;
        let nh = mla.nh_local;
        let ql = cfg.q_lora_rank;
        let qk_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
        let v_hd = cfg.v_head_dim;
        let h = cfg.hidden_size;

        let kv_ptrs_ptr = sc.batch_kv_ptrs_dev.dev_ptr() + (layer_idx * MAX_BATCH_DEC * 8) as u64;
        let pos_ptr = sc.batch_pos_dev.dev_ptr();
        let pos3_ptr = sc.pos3_dev.dev_ptr();

        k.linear_pair2_on(k.stream, &mla.q_a_proj, dp(&sc.q_lora_buf), &mla.kv_a_proj, dp(&sc.kv_a_raw), dp(&sc.h_norm), b, "mla_qa", "mla_kva")?;
        k.launch("glm53_rmsnorm_bf16", (b as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.q_lora_buf)).v(dp(&mla.q_a_norm)).v(dp(&sc.q_lora_norm)).v(b as i32).v(ql as i32).v(rms_eps))?;

        let tok_k_ptrs_ptr = sc.batch_tok_k_ptrs_dev.dev_ptr() + (sparse_idx * MAX_BATCH_DEC * 8) as u64;
        let tok_pos3_ptrs_ptr = sc.batch_tok_pos3_ptrs_dev.dev_ptr() + (sparse_idx * MAX_BATCH_DEC * 8) as u64;
        let group_k_ptrs_ptr = sc.batch_group_k_ptrs_dev.dev_ptr() + (sparse_idx * MAX_BATCH_DEC * 8) as u64;

        if let Some(ref ix) = mla.indexer {
            k.linear_pair2_on(k.stream, &mla.q_b_proj, dp(&sc.q_full), &ix.query_proj, dp(&sc.idx_q), dp(&sc.q_lora_norm), b, "mla_qb", "idx_q")?;
            k.linear_forward(&mla.linear_gate, dp(&sc.h_norm), dp(&sc.linear_gate_act), b, "mla_gate")?;
            k.linear_pair2_on(k.stream, &ix.token_key_proj, dp(&sc.idx_tk_raw), &ix.head_weight_proj, dp(&sc.idx_hw_bf16), dp(&sc.h_norm), b, "idx_tk", "idx_hw")?;
            k.launch(
                "hy4_idx_prep_q_tok_batch_bf16",
                (b as u32, (cfg.index_n_heads + 1) as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.idx_q))
                    .v(dp(&sc.idx_tk_raw))
                    .v(dp(&ix.token_key_norm))
                    .v(tok_k_ptrs_ptr)
                    .v(tok_pos3_ptrs_ptr)
                    .v(pos_ptr)
                    .v(b as i32)
                    .v(cfg.index_n_heads as i32)
                    .v(cfg.mrope_section[1] as i32)
                    .v(cfg.mrope_section[2] as i32)
                    .v(mla.rope_theta)
                    .v(rms_eps),
            )?;
        } else {
            k.linear_forward(&mla.q_b_proj, dp(&sc.q_lora_norm), dp(&sc.q_full), b, "mla_qb")?;
            k.linear_forward(&mla.linear_gate, dp(&sc.h_norm), dp(&sc.linear_gate_act), b, "mla_gate")?;
        }

        k.launch(
            "hy4_mla_rope_q_interleave_bf16",
            ((b * nh) as u32, 1, 1),
            (32, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.q_full))
                .v(pos3_ptr)
                .v(0u64)
                .v(0i32)
                .v(b as i32)
                .v(nh as i32)
                .v(cfg.qk_nope_head_dim as i32)
                .v(cfg.mrope_section[1] as i32)
                .v(cfg.mrope_section[2] as i32)
                .v(mla.rope_theta),
        )?;
        k.launch(
            "hy4_mla_prep_kv_interleave_batch",
            (b as u32, 1, 1),
            (512, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.kv_a_raw))
                .v(dp(&mla.kv_a_norm))
                .v(kv_ptrs_ptr)
                .v(pos_ptr)
                .v(b as i32)
                .v(ring_cap as i32)
                .v(self.kv_fmt_id())
                .v(cfg.mrope_section[1] as i32)
                .v(cfg.mrope_section[2] as i32)
                .v(mla.rope_theta)
                .v(rms_eps),
        )?;

        if let Some(ref ix) = mla.indexer {
            k.launch(
                "hy4_idx_compress_kpool_batch_f32",
                (b as u32, 1, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(tok_k_ptrs_ptr)
                    .v(tok_pos3_ptrs_ptr)
                    .v(dp(&ix.key_value_proj_f32))
                    .v(dp(&ix.key_gate_proj_f32))
                    .v(dp(&ix.intra_group_ape_f32))
                    .v(dp(&ix.key_norm_f32))
                    .v(group_k_ptrs_ptr)
                    .v(pos_ptr)
                    .v(b as i32)
                    .v(cfg.index_kpool as i32)
                    .v(cfg.mrope_section[1] as i32)
                    .v(cfg.mrope_section[2] as i32)
                    .v(mla.rope_theta)
                    .v(rms_eps),
            )?;
        }

        let attn_scale = (qk_dim as f32).powf(-0.5);
        let idx_head_scale = ((cfg.index_n_heads * cfg.index_head_dim) as f32).powf(-0.5);
        let g_stride = sc.max_groups;

        k.launch(
            "hy4_mla_absorb_q_bf16",
            ((nh * 2) as u32, b.div_ceil(4) as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new().v(dp(&sc.q_full)).v(dp(&mla.w_uk)).v(dp(&sc.q_abs)).v(b as i32).v(nh as i32),
        )?;

        let use_sel = mla.indexer.is_some() && use_sel_any;
        if use_sel {
            let g_tot = g_grid * 32;
            k.launch(
                "hy4_idx_score_groups_batch_bf16",
                (g_grid as u32, b as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.idx_q))
                    .v(dp(&sc.idx_hw_bf16))
                    .v(group_k_ptrs_ptr)
                    .v(dp(&sc.idx_scores))
                    .v(pos_ptr)
                    .v(b as i32)
                    .v(cfg.index_n_heads as i32)
                    .v(g_tot as i32)
                    .v(g_stride as i32)
                    .v(idx_head_scale),
            )?;
            k.launch(
                "hy4_idx_select_topk_groups",
                (b as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.idx_scores))
                    .v(dp(&sc.sel_indices))
                    .v(dp(&sc.sel_lens))
                    .v(pos_ptr)
                    .v(0u64)
                    .v(0i32)
                    .v(b as i32)
                    .v(g_stride as i32)
                    .v(cfg.index_topk as i32),
            )?;
        }

        k.launch(
            "hy4_mla_decode_splitk_batch",
            (split_k as u32, (b * nh) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.q_abs))
                .v(kv_ptrs_ptr)
                .v(if use_sel { dp(&sc.sel_indices) } else { 0u64 })
                .v(if use_sel { dp(&sc.sel_lens) } else { 0u64 })
                .v(pos_ptr)
                .v(dp(&sc.part_o))
                .v(dp(&sc.part_ml))
                .v(b as i32)
                .v(nh as i32)
                .v(split_k as i32)
                .v(cfg.index_topk as i32)
                .v(mla.window as i32)
                .v(ring_cap as i32)
                .v(self.kv_fmt_id())
                .v(attn_scale),
        )?;
        k.launch(
            "hy4_mla_decode_reduce_sink",
            ((b * nh) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&sc.part_o)).v(dp(&sc.part_ml)).v(dp(&mla.sinks)).v(dp(&sc.o_lat)).v(b as i32).v(nh as i32).v(split_k as i32),
        )?;

        k.launch(
            "hy4_mla_project_o_gate_bf16",
            (v_hd.div_ceil(8) as u32, (b.div_ceil(8) * nh) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.o_lat))
                .v(dp(&mla.w_uv))
                .v(dp(&sc.linear_gate_act))
                .v(dp(&sc.attn_o_pre))
                .v(b as i32)
                .v(nh as i32)
                .v(v_hd as i32),
        )?;

        k.linear_forward(&mla.o_proj, dp(&sc.attn_o_pre), dp(&sc.block_out), b, "mla_o")?;
        if self.xport.world > 1 {
            self.all_reduce_bf16_paced(sc, dp(&sc.block_out), b * h, l2_pf)?;
        }
        k.launch(
            "glm53_rmsnorm_bf16",
            (b as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&sc.block_out)).v(dp(&mla.post_proj_norm)).v(dp(&sc.block_out)).v(b as i32).v(h as i32).v(rms_eps),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_mla_layer(
        &self,
        mla: &MlaWeights,
        kv_state: &mut LayerKvState,
        sc: &mut Hy4Scratch,
        pos_start_ptr: u64,
        pos3_ptr: u64,
        pos_start_fb: usize,
        m: usize,
        split_k: usize,
        rms_eps: f32,
        dfly_tgt_sel_ptrs: Option<(u64, u64)>,
        l2_pf: Option<&Hy4L2PacedArgs>,
    ) -> Result<()> {
        let k = self.kernels;
        let cfg = &self.weights.cfg;
        let nh = mla.nh_local;
        let ql = cfg.q_lora_rank;
        let qk_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
        let v_hd = cfg.v_head_dim;
        let h = cfg.hidden_size;

        k.linear_pair2_on(k.stream, &mla.q_a_proj, dp(&sc.q_lora_buf), &mla.kv_a_proj, dp(&sc.kv_a_raw), dp(&sc.h_norm), m, "mla_qa", "mla_kva")?;
        k.launch("glm53_rmsnorm_bf16", (m as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.q_lora_buf)).v(dp(&mla.q_a_norm)).v(dp(&sc.q_lora_norm)).v(m as i32).v(ql as i32).v(rms_eps))?;

        if let Some(ref ix) = mla.indexer {
            k.linear_pair2_on(k.stream, &mla.q_b_proj, dp(&sc.q_full), &ix.query_proj, dp(&sc.idx_q), dp(&sc.q_lora_norm), m, "mla_qb", "idx_q")?;
            k.linear_forward(&mla.linear_gate, dp(&sc.h_norm), dp(&sc.linear_gate_act), m, "mla_gate")?;
            k.linear_pair2_on(k.stream, &ix.token_key_proj, dp(&sc.idx_tk_raw), &ix.head_weight_proj, dp(&sc.idx_hw_bf16), dp(&sc.h_norm), m, "idx_tk", "idx_hw")?;
            k.launch(
                "hy4_idx_prep_q_tok_bf16",
                (m as u32, (cfg.index_n_heads + 1) as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&sc.idx_q))
                    .v(dp(&sc.idx_tk_raw))
                    .v(dp(&ix.token_key_norm))
                    .v(dp(kv_state.tok_k_buf.as_ref().unwrap()))
                    .v(dp(kv_state.tok_pos3.as_ref().unwrap()))
                    .v(pos3_ptr)
                    .v(pos_start_ptr)
                    .v(pos_start_fb as i32)
                    .v(m as i32)
                    .v(cfg.index_n_heads as i32)
                    .v(cfg.mrope_section[1] as i32)
                    .v(cfg.mrope_section[2] as i32)
                    .v(mla.rope_theta)
                    .v(rms_eps),
            )?;
        } else {
            k.linear_forward(&mla.q_b_proj, dp(&sc.q_lora_norm), dp(&sc.q_full), m, "mla_qb")?;
            k.linear_forward(&mla.linear_gate, dp(&sc.h_norm), dp(&sc.linear_gate_act), m, "mla_gate")?;
        }

        k.launch(
            "hy4_mla_rope_q_interleave_bf16",
            ((m * nh) as u32, 1, 1),
            (32, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.q_full))
                .v(pos3_ptr)
                .v(pos_start_ptr)
                .v(pos_start_fb as i32)
                .v(m as i32)
                .v(nh as i32)
                .v(cfg.qk_nope_head_dim as i32)
                .v(cfg.mrope_section[1] as i32)
                .v(cfg.mrope_section[2] as i32)
                .v(mla.rope_theta),
        )?;
        k.launch(
            "hy4_mla_prep_kv_interleave",
            (m as u32, 1, 1),
            (512, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.kv_a_raw))
                .v(dp(&mla.kv_a_norm))
                .v(kv_state.kv_ptr())
                .v(0u64)
                .v(0u64)
                .v(pos3_ptr)
                .v(pos_start_ptr)
                .v(pos_start_fb as i32)
                .v(m as i32)
                .v(0i32)
                .v(kv_state.ring_cap as i32)
                .v(self.kv_fmt_id())
                .v(cfg.mrope_section[1] as i32)
                .v(cfg.mrope_section[2] as i32)
                .v(mla.rope_theta)
                .v(rms_eps),
        )?;

        let pos_end = pos_start_fb + m;
        if let Some(ref ix) = mla.indexer {
            if pos_start_ptr != 0 && m <= MAX_VERIFY_HY4 {
                let n_grid = m.div_ceil(cfg.index_kpool).max(1) as u32;
                k.launch(
                    "hy4_idx_compress_kpool_f32",
                    (n_grid, 1, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(kv_state.tok_k_buf.as_ref().unwrap()))
                        .v(dp(kv_state.tok_pos3.as_ref().unwrap()))
                        .v(dp(&ix.key_value_proj_f32))
                        .v(dp(&ix.key_gate_proj_f32))
                        .v(dp(&ix.intra_group_ape_f32))
                        .v(dp(&ix.key_norm_f32))
                        .v(dp(kv_state.group_k.as_ref().unwrap()))
                        .v(pos_start_ptr)
                        .v(m as i32)
                        .v(cfg.index_kpool as i32)
                        .v(0i32)
                        .v(0i32)
                        .v(cfg.mrope_section[1] as i32)
                        .v(cfg.mrope_section[2] as i32)
                        .v(mla.rope_theta)
                        .v(rms_eps),
                )?;
            } else {
                let g0_pre = pos_start_fb / cfg.index_kpool;
                let g1_pre = pos_end / cfg.index_kpool;
                if g1_pre > g0_pre {
                    k.launch(
                        "hy4_idx_compress_kpool_f32",
                        ((g1_pre - g0_pre) as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(kv_state.tok_k_buf.as_ref().unwrap()))
                            .v(dp(kv_state.tok_pos3.as_ref().unwrap()))
                            .v(dp(&ix.key_value_proj_f32))
                            .v(dp(&ix.key_gate_proj_f32))
                            .v(dp(&ix.intra_group_ape_f32))
                            .v(dp(&ix.key_norm_f32))
                            .v(dp(kv_state.group_k.as_ref().unwrap()))
                            .v(0u64)
                            .v(0i32)
                            .v(cfg.index_kpool as i32)
                            .v(g0_pre as i32)
                            .v((g1_pre - g0_pre) as i32)
                            .v(cfg.mrope_section[1] as i32)
                            .v(cfg.mrope_section[2] as i32)
                            .v(mla.rope_theta)
                            .v(rms_eps),
                    )?;
                }
            }
        }

        let attn_scale = (qk_dim as f32).powf(-0.5);
        let idx_head_scale = ((cfg.index_n_heads * cfg.index_head_dim) as f32).powf(-0.5);
        let sub_cap = if m <= MAX_VERIFY_HY4 { m } else { ATTN_SUB_M };
        let g_stride = sc.max_groups;

        let mut m0 = 0usize;
        while m0 < m {
            let sub = (m - m0).min(sub_cap);
            let sub_sk = if sub <= 8 && pos_end >= 256 { split_k } else { 1 };
            let sub_pos_fb = pos_start_fb + m0;
            let qf_ptr = dp(&sc.q_full) + (m0 * nh * qk_dim * 2) as u64;
            let qa_ptr = dp(&sc.q_abs);
            let o_pre_ptr = dp(&sc.attn_o_pre) + (m0 * nh * v_hd * 2) as u64;
            let gate_ptr = dp(&sc.linear_gate_act) + (m0 * nh * v_hd * 2) as u64;

            let use_tc_attn = sub > MAX_VERIFY_HY4;
            let use_tc_abs = use_tc_attn && qk_dim == 256 && cfg.qk_nope_head_dim == 192;
            let use_tc_out = use_tc_attn && v_hd == 256;

            if use_tc_abs {
                k.launch(
                    "glm53_mla_absorb_q_tc",
                    ((nh * 8) as u32, sub.div_ceil(16) as u32, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(qf_ptr)
                        .v(dp(&mla.w_uk))
                        .v(qa_ptr)
                        .v(sub as i32)
                        .v(nh as i32)
                        .v(cfg.qk_nope_head_dim as i32),
                )?;
            } else {
                k.launch(
                    "hy4_mla_absorb_q_bf16",
                    ((nh * 2) as u32, sub.div_ceil(4) as u32, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new().v(qf_ptr).v(dp(&mla.w_uk)).v(qa_ptr).v(sub as i32).v(nh as i32),
                )?;
            }

            let eff_pos_ptr = if m0 == 0 && pos_start_ptr != 0 { pos_start_ptr } else { 0u64 };
            let mut use_sel = false;
            if mla.indexer.is_some() && (pos_start_fb + m0 + sub) > cfg.index_topk {
                use_sel = true;
                let g_raw = ((pos_start_fb + m0 + sub - 1) / cfg.index_kpool) + 1;
                let g_blocks = g_raw.div_ceil(32).max(1);
                let g_tot = if pos_start_ptr != 0 { g_blocks * 32 } else { g_raw };
                let iq_ptr = dp(&sc.idx_q) + (m0 * cfg.index_n_heads * cfg.index_head_dim * 2) as u64;
                let hw_ptr = dp(&sc.idx_hw_bf16) + (m0 * cfg.index_n_heads * 2) as u64;

                k.launch(
                    "hy4_idx_score_groups_bf16",
                    (g_blocks as u32, sub as u32, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(iq_ptr)
                        .v(hw_ptr)
                        .v(dp(kv_state.group_k.as_ref().unwrap()))
                        .v(dp(&sc.idx_scores))
                        .v(0u64)
                        .v(eff_pos_ptr)
                        .v(sub_pos_fb as i32)
                        .v(sub as i32)
                        .v(cfg.index_n_heads as i32)
                        .v(g_tot as i32)
                        .v(g_stride as i32)
                        .v(idx_head_scale),
                )?;
                k.launch(
                    "hy4_idx_select_topk_groups",
                    (sub as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.idx_scores))
                        .v(dp(&sc.sel_indices))
                        .v(dp(&sc.sel_lens))
                        .v(0u64)
                        .v(eff_pos_ptr)
                        .v(sub_pos_fb as i32)
                        .v(sub as i32)
                        .v(g_stride as i32)
                        .v(cfg.index_topk as i32),
                )?;
                if let Some((dst_sel, dst_len)) = dfly_tgt_sel_ptrs {
                    if m0 + sub == m {
                        let last_sel_src = dp(&sc.sel_indices) + ((sub - 1) * cfg.index_topk * 4) as u64;
                        let last_len_src = dp(&sc.sel_lens) + ((sub - 1) * 4) as u64;
                        k.d2d_copy_async_on(k.stream, dst_sel, last_sel_src, cfg.index_topk * 4)?;
                        k.d2d_copy_async_on(k.stream, dst_len, last_len_src, 4)?;
                    }
                }
            } else if let Some((_, dst_len)) = dfly_tgt_sel_ptrs {
                if m0 + sub == m {
                    k.memset_zero_on(k.stream, dst_len, 4)?;
                }
            }

            if use_tc_attn {
                k.launch(
                    "hy4_mla_prefill_tc",
                    (nh.div_ceil(16) as u32, sub as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(qa_ptr)
                        .v(kv_state.kv_ptr())
                        .v(0u64)
                        .v(0u64)
                        .v(if use_sel { dp(&sc.sel_indices) } else { 0u64 })
                        .v(if use_sel { dp(&sc.sel_lens) } else { 0u64 })
                        .v(dp(&mla.sinks))
                        .v(eff_pos_ptr)
                        .v(sub_pos_fb as i32)
                        .v(0i32)
                        .v(dp(&sc.o_lat))
                        .v(sub as i32)
                        .v(nh as i32)
                        .v(cfg.index_topk as i32)
                        .v(0i32)
                        .v(mla.window as i32)
                        .v(kv_state.ring_cap as i32)
                        .v(self.kv_fmt_id())
                        .v(attn_scale),
                )?;
            } else {
                k.launch(
                    "hy4_mla_decode_splitk",
                    (sub_sk as u32, (sub * nh) as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(qa_ptr)
                        .v(kv_state.kv_ptr())
                        .v(0u64)
                        .v(0u64)
                        .v(if use_sel { dp(&sc.sel_indices) } else { 0u64 })
                        .v(if use_sel { dp(&sc.sel_lens) } else { 0u64 })
                        .v(eff_pos_ptr)
                        .v(sub_pos_fb as i32)
                        .v(0i32)
                        .v(dp(&sc.part_o))
                        .v(dp(&sc.part_ml))
                        .v(sub as i32)
                        .v(nh as i32)
                        .v(sub_sk as i32)
                        .v(cfg.index_topk as i32)
                        .v(0i32)
                        .v(mla.window as i32)
                        .v(kv_state.ring_cap as i32)
                        .v(self.kv_fmt_id())
                        .v(attn_scale),
                )?;
                k.launch(
                    "hy4_mla_decode_reduce_sink",
                    ((sub * nh) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(dp(&sc.part_o)).v(dp(&sc.part_ml)).v(dp(&mla.sinks)).v(dp(&sc.o_lat)).v(sub as i32).v(nh as i32).v(sub_sk as i32),
                )?;
            }

            if use_tc_out {
                k.launch(
                    "hy4_mla_project_o_gate_tc",
                    ((nh * 4) as u32, sub.div_ceil(16) as u32, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&sc.o_lat))
                        .v(dp(&mla.w_uv))
                        .v(gate_ptr)
                        .v(o_pre_ptr)
                        .v(sub as i32)
                        .v(nh as i32),
                )?;
            } else {
                k.launch(
                    "hy4_mla_project_o_gate_bf16",
                    (v_hd.div_ceil(8) as u32, (sub.div_ceil(8) * nh) as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(dp(&sc.o_lat)).v(dp(&mla.w_uv)).v(gate_ptr).v(o_pre_ptr).v(sub as i32).v(nh as i32).v(v_hd as i32),
                )?;
            }
            m0 += sub;
        }

        k.linear_forward(&mla.o_proj, dp(&sc.attn_o_pre), dp(&sc.block_out), m, "mla_o")?;
        if self.xport.world > 1 {
            self.all_reduce_bf16_paced(sc, dp(&sc.block_out), m * h, l2_pf)?;
        }
        k.launch(
            "glm53_rmsnorm_bf16",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&sc.block_out)).v(dp(&mla.post_proj_norm)).v(dp(&sc.block_out)).v(m as i32).v(h as i32).v(rms_eps),
        )
    }

    pub fn run_dense_mlp(
        &self,
        dn: &DenseMlpWeights,
        x_ptr: u64,
        y_ptr: u64,
        sc: &Hy4Scratch,
        m: usize,
        stream: sys::CUstream,
    ) -> Result<()> {
        let k = self.kernels;
        let i_loc = dn.gate_proj.n_out();
        k.linear_pair2_on(stream, &dn.gate_proj, dp(&sc.mlp_gate), &dn.up_proj, dp(&sc.mlp_up), x_ptr, m, "mlp_gate", "mlp_up")?;
        k.launch_on(stream, "glm53_swiglu_bf16", (((m * i_loc + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.mlp_gate)).v(dp(&sc.mlp_up)).v(dp(&sc.mlp_act)).v((m * i_loc) as i32).v(0.0f32))?;
        k.linear_forward_on(stream, &dn.down_proj, dp(&sc.mlp_act), y_ptr, m, "mlp_down")
    }

    fn launch_moe_lookahead(
        &self,
        moe: &LatentMoeWeights,
        sc: &Hy4Scratch,
        m: usize,
    ) -> Result<()> {
        let (Some(tier_pos), Some(ref mgr)) = (moe.tier_layer, &self.weights.moe_tier) else {
            return Ok(());
        };
        if !mgr.lookahead_enabled() || m == 0 || m > MAX_VERIFY_HY4 {
            return Ok(());
        }
        let k = self.kernels;
        let cfg = &self.weights.cfg;
        let e_tot = cfg.n_routed_experts;
        let topk = cfg.num_experts_per_tok;
        k.linear_forward(&moe.router_gate, dp(&sc.h_norm), dp(&sc.router_logits), m, "moe_gate_pf")?;
        k.launch(
            "glm53_moe_router_topk",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&sc.router_logits))
                .v(dp(&moe.router_bias))
                .v(0u64)
                .v(dp(&sc.topk_ids))
                .v(dp(&sc.topk_w))
                .v(m as i32)
                .v(e_tot as i32)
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
                .v(tier_pos as u32)
                .v(moe.e0 as i32)
                .v((moe.e1 - moe.e0) as u32),
        )
    }

    fn run_latent_moe(
        &self,
        moe: &LatentMoeWeights,
        sc: &Hy4Scratch,
        m: usize,
        next_l2_pf: Option<&Hy4L2PacedArgs>,
    ) -> Result<()> {
        let k = self.kernels;
        let cfg = &self.weights.cfg;
        let h = cfg.hidden_size;
        let hm = cfg.moe_hidden_size;
        let topk = cfg.num_experts_per_tok;
        let e_tot = cfg.n_routed_experts;
        let i_eff = moe.i_local;
        let e0_eff = moe.e0 as i32;
        let e1_eff = moe.e1 as i32;
        let total_pairs = m * topk;

        k.linear_pair2_on(k.stream, &moe.router_gate, dp(&sc.router_logits), &moe.routed_down, dp(&sc.moe_in), dp(&sc.h_norm), m, "moe_gate", "moe_rdown")?;
        k.launch(
            "glm53_moe_router_topk",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&sc.router_logits)).v(dp(&moe.router_bias)).v(0u64).v(dp(&sc.topk_ids)).v(dp(&sc.topk_w)).v(m as i32).v(e_tot as i32).v(topk as i32).v(cfg.routed_scaling_factor),
        )?;

        k.fork_aux()?;
        self.run_dense_mlp(&moe.shared, dp(&sc.h_norm), dp(&sc.aux_out), sc, m, k.aux_stream)?;
        if self.xport.world > 1 {
            let paced = if moe.tier_layer.is_some() {
                Hy4L2PacedArgs::from_ranges(&[moe.routed_up.raw_weight_range()], L2_PACED_BUDGET_BYTES)
            } else {
                Hy4L2PacedArgs::from_ranges(&[moe.routed_up.raw_weight_range(), (dp(&moe.w1_w), moe.w1_w.len() * 4)], L2_PACED_BUDGET_BYTES)
            };
            let _ = k.launch_l2_paced(&paced, k.aux_stream);
        }

        let max_tiles = sc.moe_tile_loc.len();
        let tier_ctx = moe.tier_layer.and_then(|tp| self.weights.moe_tier.as_ref().map(|mgr| (tp, mgr)));
        if m <= MAX_VERIFY_HY4 || crate::numerics::numerics_bitwise() {
            let (w1_ptr, w3_ptr, w2_ptr) = if let Some((_, mgr)) = tier_ctx {
                let base = mgr.l1_base_ptr();
                (base, base, base)
            } else {
                (dp(&moe.w1_w), dp(&moe.w3_w), dp(&moe.w2_w))
            };
            let mut r0 = 0usize;
            while r0 < m {
                let cm = (m - r0).min(MAX_VERIFY_HY4);
                let tp_c = cm * topk;
                let mt_c = max_tiles.min(tp_c.max(1));
                let ids_c = dp(&sc.topk_ids) + (r0 * topk * 4) as u64;
                let w_c = dp(&sc.topk_w) + (r0 * topk * 4) as u64;
                let in_c = dp(&sc.moe_in) + (r0 * hm * 2) as u64;
                let out_c = dp(&sc.moe_mid_1536) + (r0 * hm * 2) as u64;
                k.launch("glm53_tfq5_moe_plan_dec", (1, 1, 1), (256, 1, 1), 0, KArgs::new().v(ids_c).v(dp(&sc.moe_sorted_pairs)).v(dp(&sc.moe_tile_loc)).v(dp(&sc.moe_tile_start)).v(dp(&sc.moe_tile_len)).v(dp(&sc.moe_ntiles)).v(tp_c as i32).v(e0_eff).v(e1_eff).v(mt_c as i32))?;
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
                                .v(dp(&moe.w1_word_offs))
                                .v(dp(&moe.w3_word_offs))
                                .v(dp(&moe.w2_word_offs))
                                .v(tier_pos as u32)
                                .v((moe.e1 - moe.e0) as u32),
                        )?;
                        mgr.drain_if_eager(k.stream)?;
                    }
                    mgr.launch_paged_observe_on_stream(
                        k.stream,
                        tier_pos,
                        moe.e1 - moe.e0,
                        dp(&sc.moe_tile_loc),
                        dp(&sc.moe_ntiles),
                        dp(&moe.w3_word_offs),
                    )?;
                }
                let gt = mt_c.min(if cm <= 2 { 16 } else { 48 });
                k.launch("glm53_tfq5_moe_prep_w13", ((hm / 128) as u32, gt as u32, 2), (256, 1, 1), 0, KArgs::new().v(in_c).v(dp(&moe.w1_su)).v(dp(&moe.w3_su)).v(dp(&sc.moe_sorted_pairs)).v(dp(&sc.moe_tile_loc)).v(dp(&sc.moe_tile_start)).v(dp(&sc.moe_tile_len)).v(dp(&sc.moe_ntiles)).v(dp(&sc.moe_a1)).v(dp(&sc.moe_a3)).v(dp(&sc.moe_in_sc1)).v(dp(&sc.moe_in_sc3)).v(topk as i32).v(hm as i32))?;
                k.launch("glm53_tfq5_moe_w13_grouped", ((i_eff / 128) as u32, gt as u32, 2), (256, 1, 1), 0, KArgs::new().v(w1_ptr).v(dp(&moe.w1_word_offs)).v(dp(&moe.w1_rx2)).v(dp(&moe.w1_scales)).v(w3_ptr).v(dp(&moe.w3_word_offs)).v(dp(&moe.w3_rx2)).v(dp(&moe.w3_scales)).v(dp(&self.weights.tfq5_lut_fp16)).v(dp(&sc.moe_sorted_pairs)).v(dp(&sc.moe_tile_loc)).v(dp(&sc.moe_tile_start)).v(dp(&sc.moe_tile_len)).v(dp(&sc.moe_ntiles)).v(dp(&sc.moe_a1)).v(dp(&sc.moe_in_sc1)).v(dp(&sc.moe_a3)).v(dp(&sc.moe_in_sc3)).v(dp(&sc.moe_g_raw)).v(dp(&sc.moe_u_raw)).v(i_eff as i32).v(hm as i32))?;
                k.launch("glm53_tfq5_moe_swiglu_prep_w2", ((i_eff / 128) as u32, gt as u32, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.moe_g_raw)).v(dp(&sc.moe_u_raw)).v(dp(&moe.w1_sv)).v(dp(&moe.w3_sv)).v(dp(&moe.w2_su)).v(dp(&sc.moe_sorted_pairs)).v(dp(&sc.moe_tile_loc)).v(dp(&sc.moe_tile_start)).v(dp(&sc.moe_tile_len)).v(dp(&sc.moe_ntiles)).v(dp(&sc.moe_mid_h128)).v(dp(&sc.moe_mid_sc)).v(i_eff as i32).v(cfg.swiglu_limit))?;
                k.launch("glm53_tfq5_moe_w2_grouped", ((hm / 128) as u32, gt.min(16) as u32, 1), (256, 1, 1), 0, KArgs::new().v(w2_ptr).v(dp(&moe.w2_word_offs)).v(dp(&moe.w2_rx2)).v(dp(&moe.w2_scales)).v(dp(&self.weights.tfq5_lut_fp16)).v(dp(&sc.moe_sorted_pairs)).v(dp(&sc.moe_tile_loc)).v(dp(&sc.moe_tile_start)).v(dp(&sc.moe_tile_len)).v(dp(&sc.moe_ntiles)).v(dp(&sc.moe_mid_h128)).v(dp(&sc.moe_mid_sc)).v(dp(&sc.moe_w2_raw)).v(hm as i32).v(i_eff as i32))?;
                k.launch("glm53_tfq5_moe_post_reduce_bf16", ((hm / 128) as u32, cm as u32, 1), (32, 1, 1), 0, KArgs::new().v(dp(&sc.moe_w2_raw)).v(ids_c).v(w_c).v(dp(&moe.w2_sv)).v(0u64).v(out_c).v(cm as i32).v(topk as i32).v(hm as i32).v(e0_eff).v(e1_eff))?;
                r0 += cm;
            }
        } else {
            let prefill_grant = match tier_ctx {
                Some((tier_pos, mgr)) => Some((mgr, mgr.acquire_prefill_layer(tier_pos, k.stream)?)),
                None => None,
            };
            let (w1_ptr, w1_offs, w3_ptr, w3_offs, w2_ptr, w2_offs) = match &prefill_grant {
                Some((_, g)) => (
                    g.weights_base_ptr,
                    g.gt_word_offs_ptr,
                    g.weights_base_ptr,
                    g.up_word_offs_ptr,
                    g.weights_base_ptr,
                    g.dn_word_offs_ptr,
                ),
                None => (
                    dp(&moe.w1_w),
                    dp(&moe.w1_word_offs),
                    dp(&moe.w3_w),
                    dp(&moe.w3_word_offs),
                    dp(&moe.w2_w),
                    dp(&moe.w2_word_offs),
                ),
            };
            let max_t64 = max_tiles.min(total_pairs / 64 + (moe.e1 - moe.e0) + 16);
            if crate::tfq5::tfq5_prefill_mode() == crate::tfq5::Tfq5PrefillMode::Fp4 {
                k.launch("glm53_tfq5_moe_plan_w64_wt", (1, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.topk_ids)).v(dp(&sc.topk_w)).v(dp(&sc.moe_sorted_tok)).v(dp(&sc.moe_sorted_wt)).v(dp(&sc.moe_tile_loc)).v(dp(&sc.moe_tile_start)).v(dp(&sc.moe_tile_len)).v(dp(&sc.moe_ntiles)).v(total_pairs as i32).v(topk as i32).v(e0_eff).v(e1_eff).v(max_t64 as i32))?;
                let a1_ptr = dp(&sc.moe_a1);
                let a3_ptr = dp(&sc.moe_a3);
                let mid_ptr = dp(&sc.moe_mid_h128);
                let sf1_ptr = a1_ptr + (total_pairs * (hm / 2)) as u64;
                let sf3_ptr = a3_ptr + (total_pairs * (hm / 2)) as u64;
                let mid_sf_ptr = mid_ptr + (total_pairs * (i_eff / 2)) as u64;
                k.launch("glm53_tfq5_moe_prep_w13_fp4_wt", (max_t64 as u32, (hm / 128) as u32, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.moe_in)).v(dp(&moe.w1_su)).v(dp(&moe.w3_su)).v(dp(&sc.moe_sorted_tok)).v(dp(&sc.moe_tile_loc)).v(dp(&sc.moe_tile_start)).v(dp(&sc.moe_tile_len)).v(dp(&sc.moe_ntiles)).v(a1_ptr).v(a3_ptr).v(dp(&sc.moe_in_sc1)).v(dp(&sc.moe_in_sc3)).v(sf1_ptr).v(sf3_ptr).v(hm as i32))?;
                k.launch("glm53_tfq5_moe_gu_swiglu_wide_fp4", ((i_eff / 128) as u32, max_t64 as u32, 1), (256, 1, 1), 0, KArgs::new().v(w1_ptr).v(w1_offs).v(dp(&moe.w1_rx2)).v(dp(&moe.w1_scales)).v(dp(&moe.w1_sv)).v(w3_ptr).v(w3_offs).v(dp(&moe.w3_rx2)).v(dp(&moe.w3_scales)).v(dp(&moe.w3_sv)).v(dp(&moe.w2_su)).v(dp(&self.weights.tfq5_lut_e2m1)).v(a1_ptr).v(dp(&sc.moe_in_sc1)).v(sf1_ptr).v(a3_ptr).v(dp(&sc.moe_in_sc3)).v(sf3_ptr).v(dp(&sc.moe_tile_loc)).v(dp(&sc.moe_tile_start)).v(dp(&sc.moe_tile_len)).v(dp(&sc.moe_ntiles)).v(mid_ptr).v(dp(&sc.moe_mid_sc)).v(mid_sf_ptr).v(i_eff as i32).v(hm as i32).v(cfg.swiglu_limit).v(self.weights.tfq5_lut_e2m1_inv_gain))?;
                k.memset_zero(dp(&sc.moe_mid_1536), m * hm * 2)?;
                let nbc_dn = i_eff / 128;
                if nbc_dn <= 6 {
                    let br_step = 4usize;
                    let smem_dn = (10_752 + nbc_dn * 5_632) as u32;
                    k.launch("glm53_tfq5_moe_down_wide_fp4_bf16_m", ((hm / 128).div_ceil(br_step) as u32, max_t64 as u32, 1), (256, 1, 1), smem_dn, KArgs::new().v(w2_ptr).v(w2_offs).v(dp(&moe.w2_rx2)).v(dp(&moe.w2_scales)).v(dp(&moe.w2_sv)).v(dp(&self.weights.tfq5_lut_e2m1)).v(mid_ptr).v(dp(&sc.moe_mid_sc)).v(mid_sf_ptr).v(dp(&sc.moe_sorted_tok)).v(dp(&sc.moe_sorted_wt)).v(dp(&sc.moe_tile_loc)).v(dp(&sc.moe_tile_start)).v(dp(&sc.moe_tile_len)).v(dp(&sc.moe_ntiles)).v(dp(&sc.moe_mid_1536)).v(hm as i32).v(i_eff as i32).v(br_step as i32).v(self.weights.tfq5_lut_e2m1_inv_gain))?;
                } else {
                    k.launch("glm53_tfq5_moe_down_wide_fp4_bf16", ((hm / 128) as u32, max_t64 as u32, 1), (256, 1, 1), 0, KArgs::new().v(w2_ptr).v(w2_offs).v(dp(&moe.w2_rx2)).v(dp(&moe.w2_scales)).v(dp(&moe.w2_sv)).v(dp(&self.weights.tfq5_lut_e2m1)).v(mid_ptr).v(dp(&sc.moe_mid_sc)).v(mid_sf_ptr).v(dp(&sc.moe_sorted_tok)).v(dp(&sc.moe_sorted_wt)).v(dp(&sc.moe_tile_loc)).v(dp(&sc.moe_tile_start)).v(dp(&sc.moe_tile_len)).v(dp(&sc.moe_ntiles)).v(dp(&sc.moe_mid_1536)).v(hm as i32).v(i_eff as i32).v(self.weights.tfq5_lut_e2m1_inv_gain))?;
                }
            } else if m >= 1024 && (i_eff / 128) >= 4 {
                let n_loc = (moe.e1 - moe.e0).max(1);
                let max_t128 = max_tiles.min(total_pairs.min(n_loc + total_pairs / 128 + 1));
                k.launch("glm53_tfq5_moe_plan_w128_wt", (1, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.topk_ids)).v(dp(&sc.topk_w)).v(dp(&sc.moe_sorted_tok)).v(dp(&sc.moe_sorted_wt)).v(dp(&sc.moe_tile_loc)).v(dp(&sc.moe_tile_start)).v(dp(&sc.moe_tile_len)).v(dp(&sc.moe_ntiles)).v(total_pairs as i32).v(topk as i32).v(e0_eff).v(e1_eff).v(max_t128 as i32))?;
                k.launch("glm53_tfq5_moe_prep_w13_fp8_wt128", (max_t128 as u32, (hm / 128) as u32, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.moe_in)).v(dp(&moe.w1_su)).v(dp(&moe.w3_su)).v(dp(&sc.moe_sorted_tok)).v(dp(&sc.moe_tile_loc)).v(dp(&sc.moe_tile_start)).v(dp(&sc.moe_tile_len)).v(dp(&sc.moe_ntiles)).v(dp(&sc.moe_a1)).v(dp(&sc.moe_a3)).v(dp(&sc.moe_in_sc1)).v(dp(&sc.moe_in_sc3)).v(hm as i32))?;
                k.launch("glm53_tfq5_moe_gu_swiglu_wide128_fp8", ((i_eff / 128) as u32, max_t128 as u32, 1), (512, 1, 1), 89_600, KArgs::new().v(w1_ptr).v(w1_offs).v(dp(&moe.w1_rx2)).v(dp(&moe.w1_scales)).v(dp(&moe.w1_sv)).v(w3_ptr).v(w3_offs).v(dp(&moe.w3_rx2)).v(dp(&moe.w3_scales)).v(dp(&moe.w3_sv)).v(dp(&moe.w2_su)).v(dp(&self.weights.tfq5_lut_e4m3)).v(dp(&sc.moe_a1)).v(dp(&sc.moe_in_sc1)).v(dp(&sc.moe_a3)).v(dp(&sc.moe_in_sc3)).v(dp(&sc.moe_tile_loc)).v(dp(&sc.moe_tile_start)).v(dp(&sc.moe_tile_len)).v(dp(&sc.moe_ntiles)).v(dp(&sc.moe_mid_h128)).v(dp(&sc.moe_mid_sc)).v(i_eff as i32).v(hm as i32).v(cfg.swiglu_limit))?;
                k.memset_zero(dp(&sc.moe_mid_1536), m * hm * 2)?;
                k.launch("glm53_tfq5_moe_down_wide128_fp8_bf16", ((hm / 128) as u32, max_t128 as u32, 1), (512, 1, 1), 56_320, KArgs::new().v(w2_ptr).v(w2_offs).v(dp(&moe.w2_rx2)).v(dp(&moe.w2_scales)).v(dp(&moe.w2_sv)).v(dp(&self.weights.tfq5_lut_e4m3)).v(dp(&sc.moe_mid_h128)).v(dp(&sc.moe_mid_sc)).v(dp(&sc.moe_sorted_tok)).v(dp(&sc.moe_sorted_wt)).v(dp(&sc.moe_tile_loc)).v(dp(&sc.moe_tile_start)).v(dp(&sc.moe_tile_len)).v(dp(&sc.moe_ntiles)).v(dp(&sc.moe_mid_1536)).v(hm as i32).v(i_eff as i32))?;
            } else {
                k.launch("glm53_tfq5_moe_plan_w64_wt", (1, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.topk_ids)).v(dp(&sc.topk_w)).v(dp(&sc.moe_sorted_tok)).v(dp(&sc.moe_sorted_wt)).v(dp(&sc.moe_tile_loc)).v(dp(&sc.moe_tile_start)).v(dp(&sc.moe_tile_len)).v(dp(&sc.moe_ntiles)).v(total_pairs as i32).v(topk as i32).v(e0_eff).v(e1_eff).v(max_t64 as i32))?;
                k.launch("glm53_tfq5_moe_prep_w13_fp8_wt", (max_t64 as u32, (hm / 128) as u32, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.moe_in)).v(dp(&moe.w1_su)).v(dp(&moe.w3_su)).v(dp(&sc.moe_sorted_tok)).v(dp(&sc.moe_tile_loc)).v(dp(&sc.moe_tile_start)).v(dp(&sc.moe_tile_len)).v(dp(&sc.moe_ntiles)).v(dp(&sc.moe_a1)).v(dp(&sc.moe_a3)).v(dp(&sc.moe_in_sc1)).v(dp(&sc.moe_in_sc3)).v(hm as i32))?;
                k.launch("glm53_tfq5_moe_gu_swiglu_wide_fp8", ((i_eff / 128) as u32, max_t64 as u32, 1), (256, 1, 1), 0, KArgs::new().v(w1_ptr).v(w1_offs).v(dp(&moe.w1_rx2)).v(dp(&moe.w1_scales)).v(dp(&moe.w1_sv)).v(w3_ptr).v(w3_offs).v(dp(&moe.w3_rx2)).v(dp(&moe.w3_scales)).v(dp(&moe.w3_sv)).v(dp(&moe.w2_su)).v(dp(&self.weights.tfq5_lut_e4m3)).v(dp(&sc.moe_a1)).v(dp(&sc.moe_in_sc1)).v(dp(&sc.moe_a3)).v(dp(&sc.moe_in_sc3)).v(dp(&sc.moe_tile_loc)).v(dp(&sc.moe_tile_start)).v(dp(&sc.moe_tile_len)).v(dp(&sc.moe_ntiles)).v(dp(&sc.moe_mid_h128)).v(dp(&sc.moe_mid_sc)).v(i_eff as i32).v(hm as i32).v(cfg.swiglu_limit))?;
                k.memset_zero(dp(&sc.moe_mid_1536), m * hm * 2)?;
                let nbc_dn = i_eff / 128;
                if nbc_dn <= 6 {
                    let br_step = 4usize;
                    let smem_dn = (10_752 + nbc_dn * 9_472) as u32;
                    k.launch("glm53_tfq5_moe_down_wide_fp8_bf16_m", ((hm / 128).div_ceil(br_step) as u32, max_t64 as u32, 1), (256, 1, 1), smem_dn, KArgs::new().v(w2_ptr).v(w2_offs).v(dp(&moe.w2_rx2)).v(dp(&moe.w2_scales)).v(dp(&moe.w2_sv)).v(dp(&self.weights.tfq5_lut_e4m3)).v(dp(&sc.moe_mid_h128)).v(dp(&sc.moe_mid_sc)).v(dp(&sc.moe_sorted_tok)).v(dp(&sc.moe_sorted_wt)).v(dp(&sc.moe_tile_loc)).v(dp(&sc.moe_tile_start)).v(dp(&sc.moe_tile_len)).v(dp(&sc.moe_ntiles)).v(dp(&sc.moe_mid_1536)).v(hm as i32).v(i_eff as i32).v(br_step as i32))?;
                } else {
                    k.launch("glm53_tfq5_moe_down_wide_fp8_bf16", ((hm / 128) as u32, max_t64 as u32, 1), (256, 1, 1), 0, KArgs::new().v(w2_ptr).v(w2_offs).v(dp(&moe.w2_rx2)).v(dp(&moe.w2_scales)).v(dp(&moe.w2_sv)).v(dp(&self.weights.tfq5_lut_e4m3)).v(dp(&sc.moe_mid_h128)).v(dp(&sc.moe_mid_sc)).v(dp(&sc.moe_sorted_tok)).v(dp(&sc.moe_sorted_wt)).v(dp(&sc.moe_tile_loc)).v(dp(&sc.moe_tile_start)).v(dp(&sc.moe_tile_len)).v(dp(&sc.moe_ntiles)).v(dp(&sc.moe_mid_1536)).v(hm as i32).v(i_eff as i32))?;
                }
            }
            if let Some((mgr, g)) = prefill_grant {
                mgr.release_prefill_layer(g.vram_buf_slot, k.stream)?;
            }
        }
        k.linear_forward(&moe.routed_up, dp(&sc.moe_mid_1536), dp(&sc.block_out), m, "moe_rup")?;
        k.join_aux()?;
        let tot = m * h;
        let dpdl_slices = if self.xport.world > 1 && tot % 128 == 0 {
            let ns = tot / 128;
            if let Some(dpdl_rdy) = self.xport.dpdl_rdy_for_bf16(tot, ns) {
                k.launch(
                    "hy4_bf16_add_inplace_dpdl",
                    (ns as u32, 1, 1),
                    (32, 1, 1),
                    0,
                    KArgs::new().v(dp(&sc.block_out)).v(dp(&sc.aux_out)).v(dpdl_rdy).v(ns as i32),
                )?;
                ns
            } else {
                k.launch("glm53_bf16_add_inplace", (((tot + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.block_out)).v(dp(&sc.aux_out)).v(tot as i32))?;
                0
            }
        } else {
            k.launch("glm53_bf16_add_inplace", (((tot + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.block_out)).v(dp(&sc.aux_out)).v(tot as i32))?;
            0
        };
        if self.xport.world > 1 {
            self.all_reduce_bf16_paced_dpdl(sc, dp(&sc.block_out), tot, dpdl_slices, next_l2_pf)?;
        }
        k.launch("glm53_rmsnorm_bf16", (m as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&sc.block_out)).v(dp(&moe.combine_norm)).v(dp(&sc.block_out)).v(m as i32).v(h as i32).v(cfg.rms_norm_eps))
    }

    pub fn logits_to_host_f32(&self, sc: &Hy4Scratch, rows: usize) -> Result<Vec<f32>> {
        let v_loc = self.weights.shard.vocab_local();
        let bits = dtoh_subslice(&self.dev, &sc.logits_bf16, rows * v_loc)?;
        Ok(bits.into_iter().map(|b| half::bf16::from_bits(b).to_f32()).collect())
    }

    /// Apply JSON Schema FSM bitmasks (`glm53_apply_schema_mask`) on `logits_ptr` (`[rows, vocab_local]`).
    pub fn apply_schema_mask_rows(
        &self,
        sc: &mut Hy4Scratch,
        logits_ptr: u64,
        rows: usize,
        row_masks: &[Option<Vec<u32>>],
    ) -> Result<()> {
        if rows == 0 || !row_masks.iter().take(rows).any(Option::is_some) {
            return Ok(());
        }
        self.kernels.sync()?;
        let nw = self.weights.cfg.vocab_size.div_ceil(32);
        let words = &mut sc.schema_words_dev.as_mut_slice()[..rows * nw];
        let flags = &mut sc.schema_flags_dev.as_mut_slice()[..rows];
        words.fill(0);
        flags.fill(0);
        for (r, m_opt) in row_masks.iter().take(rows).enumerate() {
            if let Some(m) = m_opt {
                flags[r] = 1;
                let cp = m.len().min(nw);
                words[r * nw..r * nw + cp].copy_from_slice(&m[..cp]);
            }
        }
        fence(Ordering::SeqCst);
        let vn = self.weights.shard.vocab_local();
        self.kernels.launch(
            "glm53_apply_schema_mask",
            (vn.div_ceil(256) as u32, rows as u32, 1),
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

    /// Gather exact full-vocab FP64 `logsumexp` (at `T = 1.0`, excluding `-inf`) and optional
    /// `probe_ids[row]` logit across all TP ranks in a single 16 B/row exchange.
    pub fn gather_log_softmax_stats(
        &self,
        sc: &mut Hy4Scratch,
        logits_ptr: u64,
        rows: usize,
        probe_ids: &[i32],
    ) -> Result<Vec<(f64, Option<f32>)>> {
        let k = self.kernels;
        let shard = &self.weights.shard;
        let vn = shard.vocab_local();
        ensure!(rows >= 1 && rows <= MAX_VERIFY_HY4 && probe_ids.len() == rows);
        k.sync()?;
        sc.sample_tgt_tok_dev.as_mut_slice()[..rows].copy_from_slice(probe_ids);
        fence(Ordering::SeqCst);

        let raw: Vec<f32> = if shard.world == 1 {
            k.launch(
                "glm53_log_softmax_stats_bf16",
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(logits_ptr)
                    .v(dp(&sc.sample_tgt_tok_dev))
                    .v(dp(&sc.tp_gather))
                    .v(rows as i32)
                    .v(vn as i32)
                    .v(shard.v0 as i32)
                    .v(0i32),
            )?;
            k.sync()?;
            dtoh_subslice(&self.dev, &sc.tp_gather, rows * 4)?
        } else {
            let total_f32 = shard.world * rows * 4;
            k.memset_zero(dp(&sc.tp_gather), total_f32 * 4)?;
            k.launch(
                "glm53_log_softmax_stats_bf16",
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(logits_ptr)
                    .v(dp(&sc.sample_tgt_tok_dev))
                    .v(dp(&sc.tp_gather))
                    .v(rows as i32)
                    .v(vn as i32)
                    .v(shard.v0 as i32)
                    .v(shard.rank as i32),
            )?;
            self.xport.all_reduce(&self.dev, k.stream, dp(&sc.tp_gather), total_f32)?;
            k.sync()?;
            self.xport.check("gather_log_softmax_stats")?;
            if shard.rank != 0 {
                return Ok(vec![(f64::NAN, None); rows]);
            }
            dtoh_subslice(&self.dev, &sc.tp_gather, total_f32)?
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
}

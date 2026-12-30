//! `glm53::serve::sched` — Wave 7B-2 Continuous Multi-Slot Batching & Sarathi Interleaved Scheduler
//! for GLM-5.3 and GLM-5.3-Flash (`--max-batch 1..=8`, `T == 0` AND `T > 0` lossless Leviathan verify!).
//!
//! Architecture:
//!   - Lazy on-demand `Glm53SequenceState` + `DrafterKvSlot` pool (`slot 0` at boot -> 0 extra RAM at `C=1`!).
//!   - Prefix pool lookup runs lazily at `cur_prefill == 0` so concurrent shared-prompt bursts share slot 0's
//!     `len(P) - 1` on-device prefix checkpoint (`~2 ms DtoD` instead of N-way cold prefill!).
//!   - Sarathi chunked prefill: `MAX_M = 4096` when solo, `512`-token chunks interleaved with active decode
//!     batches so running streams never stall behind incoming long prompts.
//!   - `B == 1`: calls exact Wave 7A CUDA-graphed `forward_decode_or_verify` fast path (zero `C=1` regression!).
//!   - `B >= 2`: calls `forward_decode_batch` + `rollback_batch` packing `B` active slots (`M_tot <= 16`)
//!     into ONE target forward pass across all dense + MoE + `lm_head` weights, with concurrency-adaptive
//!     draft budgets (`B=2: K<=7`, `B=3: K<=4`, `B=4: K<=3`, `B=5..8: CPU drafters only up to K<=1..2`)!

use super::metrics;
use super::sample::{
    build_target_dist, sample_from_dist, verify_leviathan_rows, verify_tree_gumbel_match_rows,
    SplitMixRng,
};
use super::{
    choose_adaptive_draft_k, choose_adaptive_draft_k_with_extra, glm53_verify_cost_gb,
    glm53_verify_cost_gb_with_extra, hash_prefix_tokens, propose_periodic_int_draft,
    AsciiIntTable, EndReason, Job, NeuralDrafterSwitcher, WorkerEvent, PREFIX_CACHE_MAX_ENTRIES,
    PREFIX_CACHE_MAX_TOKENS, PREFIX_CACHE_MIN_TOKENS,
};
use crate::copy_span::{CopySpan, CopySpanCfg};
use crate::glm53::config::{LayerAttnKind, GLM53_THINK_END_ID, GLM53_THINK_START_ID};
use crate::glm53::drafter::litetree::{
    Glm53SpecTree, LiteTreeLogger, LiteTreeMode, LiteTreeStepCapture, LITETREE_DEFAULT_BUDGET,
};
use crate::glm53::drafter::{
    DrafterKvSlot, DrafterKvSnapshot, DrafterSampleCfg, DrafterWorkspace, Glm53Drafter,
    DRAFTER_MAX_INJECT,
};
use crate::glm53::gpu::weights::DenseDtype;
use crate::glm53::gpu::{dp, MAX_VERIFY_GLM53};
use crate::glm53::model::scratch::{Glm53Scratch, ATTN_SUB_M, MAX_M};
use crate::glm53::model::state::{Glm53SequenceState, KvMode, KvSnapshot};
use crate::glm53::model::{BatchRollbackItem, BatchSlotStep, Glm53Engine, TapRequest};
use crate::glm53::tp::{TpCoordinator, TpOp};
use crate::glm53::vision::tower::Glm53VisionTower;
use anyhow::{Context, Result};
use cudarc::driver::CudaSlice;
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use tokio::sync::mpsc;

pub(super) struct WorkerCtx<'a> {
    pub engine: &'a mut Glm53Engine,
    pub sc: &'a mut Glm53Scratch,
    pub slots: &'a mut Vec<Glm53SequenceState>,
    pub vmm_pool: Option<&'a crate::kv_vmm::planes::PlanePool>,
    pub drafter_bundle: &'a mut Option<(Glm53Drafter, DrafterWorkspace, Vec<DrafterKvSlot>)>,
    pub tp_coord: &'a mut Option<TpCoordinator>,
    pub vision_tower: &'a mut Option<Glm53VisionTower>,
    pub model_dir: &'a Path,
    pub tok: &'a crate::tokenizer::QwenTokenizer,
    pub int_tbl: &'a AsciiIntTable,
    pub prefix_pool: &'a mut crate::prefix_pool::Pool<(u64, u64, KvSnapshot, Option<DrafterKvSnapshot>)>,
    pub tier: &'a mut super::tier_pool::Glm53TierMgr,
    pub copy_rec: &'a mut Option<crate::copy_record::CopyRecord>,
    pub reprobe_cfg: &'a crate::mtp_reprobe::ReProbeCfg,
    pub max_batch: usize,
    pub max_seq_len: usize,
    pub kv_mode: KvMode,
    pub prefix_on: bool,
    pub mtp_on: bool,
    pub mtp_depth: usize,
    pub graphs_on: bool,
    pub dense_dtype: DenseDtype,
    pub copy_on: bool,
    pub copy_prefill_on: bool,
    pub copy_prefill_max_rows: usize,
    pub suffix_on: bool,
    pub litetree_mode: LiteTreeMode,
    pub litetree_logger: &'a mut Option<LiteTreeLogger>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReqPhase {
    Prefill,
    Decode,
}

struct ActiveReq {
    slot_idx: usize,
    job: Job,
    vis_emb: Option<CudaSlice<u16>>,
    vis_ready: Option<crate::dma_bypass::FastEvent>,
    phase: ReqPhase,
    prefill_started: bool,
    p0: usize,
    cur_prefill: usize,
    bulk_end: usize,
    split_last_tok: bool,
    rng: SplitMixRng,
    token_counts: HashMap<u32, usize>,
    oov_ring: Vec<u32>,
    tb: Option<crate::think_budget::ThinkBudget>,
    schema_tr: Option<crate::json_schema::SchemaTracker>,
    loop_det: Option<crate::loop_detect::LoopDetector>,
    reprobe: crate::mtp_reprobe::ReProbe,
    copy_span: Option<CopySpan>,
    pending_copy: Option<crate::host_pool::BgTask<CopySpan>>,
    full_ctx: Vec<u32>,
    prev_raw_tokens: Vec<u32>,
    cur_tok: u32,
    generated: usize,
    admitted_at: std::time::Instant,
    ema_draft_cal: f32,
    ema_draft_cal_j: [f32; 16],
    ema_round_tok: f32,
    ema_round_ms: f32,
    switcher: NeuralDrafterSwitcher,
    state_synced_for_prefix: bool,
}

impl ActiveReq {
    fn emit_tok(&mut self, tok_id: u32) -> Option<EndReason> {
        self.emit_tok_lp(tok_id, None)
    }

    fn emit_tok_lp(&mut self, tok_id: u32, lp: Option<crate::request_opts::TokenLogprob>) -> Option<EndReason> {
        self.generated += 1;
        metrics::add(&metrics::TOKENS_OUT, 1);
        *self.token_counts.entry(tok_id).or_insert(0) += 1;
        crate::nemochonk::gpu::weights::track_oov_token(&mut self.oov_ring, tok_id, None, usize::MAX);
        self.full_ctx.push(tok_id);
        let mut schema_done = false;
        if let Some(st) = self.schema_tr.as_mut() {
            if matches!(
                st.step(tok_id),
                crate::json_schema::SchemaStep::Complete | crate::json_schema::SchemaStep::Invalid
            ) {
                schema_done = true;
            }
        }
        if let Some(tlp) = lp {
            let _ = self.job.tx.send(WorkerEvent::Logprob(tlp));
        }
        let _ = self.job.tx.send(WorkerEvent::Token(tok_id));
        if (self.job.eos_ids.contains(&tok_id)
            && crate::request_opts::eos_stop_allowed(
                self.generated - 1,
                self.job.min_tokens,
                self.job.ignore_eos,
            ))
            || schema_done
        {
            return Some(EndReason::Stop);
        }
        if self.generated >= self.job.max_new_tokens {
            return Some(EndReason::Length);
        }
        if let Some(ld) = self.loop_det.as_mut() {
            if ld.feed(tok_id) {
                return Some(EndReason::LoopDetected);
            }
        }
        None
    }
}

struct DraftPlan {
    draft_toks: Vec<u32>,
    draft_qdists: Vec<Vec<(u32, f32)>>,
    draft_q_sel_probs: Vec<f32>,
    verify_masks: Vec<Option<Vec<u32>>>,
    tree: Option<Glm53SpecTree>,
    litetree_capture: Option<LiteTreeStepCapture>,
    used_copy_span: bool,
    used_mtp_round: bool,
    copy_prop: Option<crate::copy_span::Proposal>,
}

impl DraftPlan {
    fn empty() -> Self {
        Self {
            draft_toks: Vec::new(),
            draft_qdists: Vec::new(),
            draft_q_sel_probs: Vec::new(),
            verify_masks: Vec::new(),
            tree: None,
            litetree_capture: None,
            used_copy_span: false,
            used_mtp_round: false,
            copy_prop: None,
        }
    }
}

#[inline]
fn has_logit_penalties(cfg: &crate::glm53::model::RowSampleCfg) -> bool {
    ((cfg.repetition_penalty - 1.0).abs() >= 1e-6 && cfg.repetition_penalty > 0.0)
        || cfg.frequency_penalty.abs() >= 1e-6
        || cfg.presence_penalty.abs() >= 1e-6
}

fn prepare_and_gather_candidates(
    ctx: &mut WorkerCtx<'_>,
    is_mtp: bool,
    n_rows: usize,
    row_masks: Option<&[Option<Vec<u32>>]>,
    ban_pairs: &[(i32, u32)],
    row_cfgs: &[&crate::glm53::model::RowSampleCfg],
) -> Result<Vec<Vec<(f32, u32)>>> {
    let logits_ptr = if is_mtp {
        dp(&ctx.sc.mtp_logits_local)
    } else {
        dp(&ctx.sc.logits_local)
    };
    if let Some(masks) = row_masks {
        if masks.iter().any(Option::is_some) {
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::SchemaMask {
                    is_mtp,
                    rows: n_rows,
                    row_masks: masks.to_vec(),
                })?;
            }
            ctx.engine.apply_schema_mask_rows(ctx.sc, logits_ptr, n_rows, masks)?;
        }
    }
    if !ban_pairs.is_empty() {
        let ban_rows: Vec<i32> = ban_pairs.iter().map(|&(r, _)| r).collect();
        let ban_toks: Vec<u32> = ban_pairs.iter().map(|&(_, t)| t).collect();
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::BanTokens {
                is_mtp,
                rows: ban_rows.clone(),
                tok_ids: ban_toks.clone(),
            })?;
        }
        ctx.engine.ban_tokens_rows(ctx.sc, logits_ptr, &ban_rows, &ban_toks)?;
    }

    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::GatherTopk { is_mtp, rows: n_rows })?;
    }
    let mut cands = ctx.engine.gather_topk64_rows(ctx.sc, logits_ptr, n_rows)?;

    // ST-SAMP-020: GPU Log-Histogram Nucleus filter whenever `T > 0`, no restrictive `top_k <= 64`,
    // and top-64 doesn't already capture `top_p` / `min_p` probability mass!
    let mut nuc_rows = Vec::new();
    let mut nuc_invt = Vec::new();
    for (r, cfg) in row_cfgs.iter().enumerate() {
        if r >= n_rows {
            break;
        }
        let open_k = cfg.top_k == 0 || cfg.top_k > 64;
        let has_tail_filter = (cfg.top_p > 0.0 && cfg.top_p < 1.0) || (cfg.min_p > 0.0 && cfg.min_p < 1.0);
        if cfg.temperature > 0.0 && open_k && has_tail_filter {
            nuc_rows.push(r as i32);
            nuc_invt.push(1.0f32 / cfg.temperature.max(1e-5));
        }
    }
    if !nuc_rows.is_empty() {
        let probes = vec![-1i32; nuc_rows.len()];
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::LogSoftmaxStatsTemp {
                is_mtp,
                row_ids: nuc_rows.clone(),
                probe_ids: probes.clone(),
                inv_temps: nuc_invt.clone(),
            })?;
        }
        let stats = ctx
            .engine
            .gather_log_softmax_stats_temp(ctx.sc, logits_ptr, &nuc_rows, &probes, &nuc_invt)?;

        let mut ov_rows = Vec::new();
        let mut ov_gmax = Vec::new();
        let mut ov_invt = Vec::new();
        let mut ov_top_p = Vec::new();
        let mut ov_min_p = Vec::new();
        let mut ov_pen = Vec::new();
        for (j, &r_i32) in nuc_rows.iter().enumerate() {
            let r = r_i32 as usize;
            let cfg = row_cfgs[r];
            let (gmax, z_t, _) = stats[j];
            if !gmax.is_finite() || z_t <= 0.0 || !z_t.is_finite() || cands[r].is_empty() {
                continue;
            }
            let inv_t = nuc_invt[j] as f64;
            let sum64: f64 = cands[r]
                .iter()
                .map(|&(v, _)| (((v as f64) - gmax as f64) * inv_t).exp())
                .sum();
            let top_p_ok = cfg.top_p <= 0.0 || cfg.top_p >= 1.0 || sum64 >= (cfg.top_p as f64) * z_t;
            let min_p_ok = cfg.min_p <= 0.0
                || cfg.min_p >= 1.0
                || cands[r].get(63).map_or(true, |&(v63, _)| {
                    (((v63 - cands[r][0].0) as f64) * inv_t).exp() < (cfg.min_p as f64)
                });
            if !(top_p_ok && min_p_ok) {
                ov_rows.push(r_i32);
                ov_gmax.push(gmax);
                ov_invt.push(nuc_invt[j]);
                ov_top_p.push(cfg.top_p);
                ov_min_p.push(cfg.min_p);
                ov_pen.push(has_logit_penalties(cfg));
            }
        }
        if !ov_rows.is_empty() {
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::NucleusBins {
                    is_mtp,
                    row_ids: ov_rows.clone(),
                    gmax: ov_gmax.clone(),
                    inv_temps: ov_invt.clone(),
                })?;
            }
            let bins = ctx.engine.compute_nucleus_bins_rows(
                ctx.sc,
                logits_ptr,
                &ov_rows,
                &ov_gmax,
                &ov_invt,
            )?;
            let mut thresh = Vec::with_capacity(ov_rows.len());
            for k in 0..ov_rows.len() {
                thresh.push(Glm53Engine::nucleus_thresh_from_bins(
                    &bins[k * 256..(k + 1) * 256],
                    ov_gmax[k],
                    ov_invt[k],
                    ov_top_p[k],
                    ov_min_p[k],
                    ov_pen[k],
                ));
            }
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::NucleusCollect {
                    is_mtp,
                    row_ids: ov_rows.clone(),
                    thresh: thresh.clone(),
                })?;
            }
            let mut collected = ctx.engine.collect_nucleus_above_thresh_local(
                ctx.sc,
                logits_ptr,
                &ov_rows,
                &thresh,
            )?;
            if let Some(c) = ctx.tp_coord.as_mut() {
                let peers: Vec<Vec<Vec<(f32, u32)>>> = c.gather()?;
                for peer_rows in peers {
                    for (k, pr) in peer_rows.into_iter().enumerate() {
                        if k < collected.len() {
                            collected[k].extend(pr);
                        }
                    }
                }
            }
            for (k, &r_i32) in ov_rows.iter().enumerate() {
                let r = r_i32 as usize;
                let mut merged = std::mem::take(&mut collected[k]);
                merged.extend_from_slice(&cands[r]);
                merged.sort_by(|a, b| {
                    b.0.partial_cmp(&a.0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.1.cmp(&b.1))
                });
                merged.dedup_by_key(|x| x.1);
                cands[r] = merged;
            }
        }
    }
    Ok(cands)
}

fn save_prefix_checkpoint(ctx: &mut WorkerCtx<'_>, slot_idx: usize, toks: &[u32], vl_digest: u64) {
    if !ctx.prefix_pool.on() || toks.len() < PREFIX_CACHE_MIN_TOKENS || toks.len() > PREFIX_CACHE_MAX_TOKENS {
        return;
    }
    if ctx.slots[slot_idx].seq_len != toks.len() || ctx.prefix_pool.contains(toks) {
        return;
    }
    if ctx.engine.flush_kda_journal(&mut ctx.slots[slot_idx], ctx.sc).is_err() {
        return;
    }
    let key = hash_prefix_tokens(toks) ^ vl_digest;
    // PFXPOOL2: share leading positional MLA + indexer rows from the deepest compatible cached prefix
    // (aligned to 4 rows when kpool4 is active) while keeping full leaf KDA + drafter state.
    let parent_cand: Option<(u64, usize)> = ctx
        .prefix_pool
        .best_parent_by_prefix(toks, crate::prefix_pool::PFXPOOL2_MAX_DEPTH, |&(_, dig, ref ps, _)| {
            dig == vl_digest && ps.kv_mode == ctx.kv_mode
        })
        .and_then(|(pi, plen)| {
            let aligned = if ctx.slots[slot_idx].mla_has_kpool4 {
                (plen / 4) * 4
            } else {
                plen
            };
            (aligned >= PREFIX_CACHE_MIN_TOKENS && aligned < toks.len()).then(|| (ctx.prefix_pool.get(pi).unwrap().id, aligned))
        });
    let row_start = parent_cand.map_or(0, |(_, r)| r);
    let keep_parent = parent_cand.map(|(pid, _)| pid);
    if let Ok(snap) = ctx.slots[slot_idx].save_snapshot_from(&ctx.engine.dev, ctx.engine.kernels, row_start) {
        let dsnap = match ctx.drafter_bundle.as_ref() {
            Some((_, _, dslots)) if dslots[slot_idx].ctx_len == ctx.slots[slot_idx].seq_len => {
                dslots[slot_idx]
                    .save_snapshot(&ctx.engine.dev, ctx.engine.kernels)
                    .ok()
            }
            _ => None,
        };
        let sbytes = (snap.byte_cost + dsnap.as_ref().map_or(0, |d| d.byte_cost)) as u64;
        if let Some(evicted) = ctx.prefix_pool.make_room_keeping(sbytes, toks.len(), keep_parent) {
            let mut all_ev = evicted;
            while ctx.prefix_pool.len() >= PREFIX_CACHE_MAX_ENTRIES {
                let popped = ctx.prefix_pool.pop_lru_keeping(keep_parent);
                if popped.is_empty() {
                    break;
                }
                all_ev.extend(popped);
            }
            if !all_ev.is_empty() {
                let _ = ctx.engine.kernels.sync();
                ctx.tier.handle_tier1_evictions(
                    &ctx.engine.dev,
                    ctx.engine.kernels,
                    ctx.tp_coord,
                    all_ev,
                );
            }
            if let Some(c) = ctx.tp_coord.as_mut() {
                let _ = c.broadcast(&TpOp::SavePrefix { slot_idx, key, row_start });
            }
            let _ = ctx.prefix_pool.insert_marked(
                toks.to_vec(),
                sbytes,
                (key, vl_digest, snap, dsnap),
                Vec::new(),
                parent_cand,
                vec![(toks.len(), key)],
            );
        }
    }
}

fn evict_prefix_if_pressure(ctx: &mut WorkerCtx<'_>) {
    let deficit = crate::prefix_pool::uma_pressure_deficit_live();
    if deficit == 0 {
        return;
    }
    if !ctx.tier.host_pool.is_empty() {
        let hev = ctx.tier.host_pool.evict_for_pressure(deficit);
        if let Some(c) = ctx.tp_coord.as_mut() {
            for e in &hev {
                let _ = c.broadcast(&TpOp::HostEvictPrefix { key: e.buf.0 });
            }
        }
    }
    if !ctx.prefix_pool.is_empty() {
        let evicted = ctx.prefix_pool.evict_for_pressure(deficit);
        if !evicted.is_empty() {
            let _ = ctx.engine.kernels.sync();
            for e in &evicted {
                if let Some(c) = ctx.tp_coord.as_mut() {
                    let _ = c.broadcast(&TpOp::EvictPrefix { key: e.buf.0 });
                }
            }
            drop(evicted);
            crate::uma_mem::trim(&ctx.engine.dev);
        }
    }
}

fn ensure_slot_allocated(ctx: &mut WorkerCtx<'_>, slot_idx: usize) -> Result<bool> {
    if slot_idx < ctx.slots.len() {
        return Ok(true);
    }
    let kv_bytes = Glm53SequenceState::estimate_slot_bytes(
        &ctx.engine.weights.cfg,
        &ctx.engine.weights.shard,
        ctx.max_seq_len,
        ctx.kv_mode,
        ctx.mtp_on,
    );
    let draft_bytes = ctx.drafter_bundle.as_ref().map_or(0, |(d, _, _)| {
        DrafterKvSlot::estimate_slot_bytes(&d.weights, ctx.max_seq_len, slot_idx)
    });
    let est_slot_bytes = kv_bytes.saturating_add(draft_bytes);
    evict_prefix_if_pressure(ctx);
    let avail = crate::memwatch::mem_available_bytes();
    let floor = crate::memwatch::watchdog_floor_bytes();
    let need = floor
        .saturating_add(crate::prefix_pool::UMA_PRESSURE_MARGIN_BYTES)
        .saturating_add(est_slot_bytes);
    if let Some(av) = avail {
        if av < need {
            // Try evicting prefix cache to make room for an active concurrent slot
            if !ctx.prefix_pool.is_empty() {
                let evicted = ctx.prefix_pool.evict_for_pressure(need - av);
                if !evicted.is_empty() {
                    let _ = ctx.engine.kernels.sync();
                    for e in &evicted {
                        if let Some(c) = ctx.tp_coord.as_mut() {
                            let _ = c.broadcast(&TpOp::EvictPrefix { key: e.buf.0 });
                        }
                    }
                    drop(evicted);
                    crate::uma_mem::trim(&ctx.engine.dev);
                }
            }
            if crate::memwatch::mem_available_bytes().unwrap_or(0) < need {
                return Ok(false);
            }
        }
    }
    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::EnsureSlot { slot_idx })?;
    }
    while ctx.slots.len() <= slot_idx {
        let st = Glm53SequenceState::alloc(
            &ctx.engine.dev,
            &ctx.engine.weights.cfg,
            &ctx.engine.weights.shard,
            ctx.max_seq_len,
            ctx.kv_mode,
            ctx.mtp_on,
        )?;
        let (trunk_b, idx_b, draft_b) = st.kv_allocated_bytes();
        crate::metrics::kv_pool_add_bytes(0, trunk_b);
        crate::metrics::kv_pool_add_bytes(1, idx_b);
        crate::metrics::kv_pool_add_bytes(2, draft_b);
        ctx.slots.push(st);
    }
    if let Some((d, _, dslots)) = ctx.drafter_bundle.as_mut() {
        while dslots.len() <= slot_idx {
            let si = dslots.len();
            dslots.push(DrafterKvSlot::alloc_with_hidraft_slot(&ctx.engine.dev, &d.weights, ctx.max_seq_len, si)?);
        }
    }
    Ok(true)
}

fn admit_job(ctx: &mut WorkerCtx<'_>, slot_idx: usize, job: Job) -> Result<ActiveReq> {
    let (vis_emb, vis_ready) = if !job.images.is_empty() {
        if ctx.vision_tower.is_none() {
            let vcfg = ctx
                .engine
                .weights
                .cfg
                .vision
                .as_ref()
                .context("vision requested on non-VL GLM-5.3 pack")?;
            *ctx.vision_tower = Some(Glm53VisionTower::load_from_dir(
                &ctx.engine.dev,
                ctx.model_dir,
                vcfg,
            )?);
        }
        let (emb, ev) = ctx.vision_tower.as_ref().unwrap().encode_images_async(&job.images)?;
        (Some(emb), Some(ev))
    } else {
        (None, None)
    };

    let rng = SplitMixRng::new(job.seed);
    // OpenAI `frequency_penalty` / `presence_penalty` count generated output tokens only (matching
    // `crate::sampler::build_sparse_penalties` and avoiding hashing 256K prompt tokens per request).
    let token_counts: HashMap<u32, usize> = HashMap::new();
    let tb = job.think_budget.map(|b| {
        crate::metrics::think_budget_applied();
        let markers = crate::think_budget::Markers::new(
            vec![GLM53_THINK_START_ID],
            vec![GLM53_THINK_END_ID],
            vec![GLM53_THINK_END_ID],
        )
        .with_cognitive_tokens(|s| ctx.tok.encode(s, false).ok());
        crate::think_budget::ThinkBudget::new(b, markers, &job.prompt_ids)
    });
    let schema_tr = job.schema.clone().map(crate::json_schema::SchemaTracker::new);
    let loop_det = job
        .loop_detect
        .map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r));
    let reprobe = crate::mtp_reprobe::ReProbe::new(ctx.reprobe_cfg);
    if let Some(rec) = ctx.copy_rec.as_mut() {
        rec.add_prompt(&job.prompt_ids);
    }
    let full_ctx = job.prompt_ids.clone();
    let mut oov_ring = Vec::with_capacity(64);
    let tail0 = job.prompt_ids.len().saturating_sub(128);
    for &tid in &job.prompt_ids[tail0..] {
        crate::nemochonk::gpu::weights::track_oov_token(&mut oov_ring, tid, None, usize::MAX);
    }
    let (copy_span, pending_copy) = if ctx.copy_on {
        let cfg = CopySpanCfg::new(crate::copy_span::DEFAULT_MIN_N)
            .with_start_w(6)
            .with_yield_gate(15)
            .with_yield_ratio(280);
        CopySpan::start_admit(&job.prompt_ids, cfg)
    } else {
        (None, None)
    };
    let world_f = ctx.engine.weights.shard.world as f32;
    Ok(ActiveReq {
        slot_idx,
        job,
        vis_emb,
        vis_ready,
        phase: ReqPhase::Prefill,
        prefill_started: false,
        p0: 0,
        cur_prefill: 0,
        bulk_end: 0,
        split_last_tok: false,
        rng,
        token_counts,
        oov_ring,
        tb,
        schema_tr,
        loop_det,
        reprobe,
        copy_span,
        pending_copy,
        full_ctx,
        prev_raw_tokens: Vec::new(),
        cur_tok: 0,
        generated: 0,
        admitted_at: std::time::Instant::now(),
        ema_draft_cal: 0.72,
        ema_draft_cal_j: [0.72; 16],
        ema_round_tok: 3.5,
        ema_round_ms: 45.0 / world_f,
        switcher: NeuralDrafterSwitcher::new(),
        state_synced_for_prefix: true,
    })
}

fn finalize_req(ctx: &mut WorkerCtx<'_>, req: ActiveReq, end: Option<EndReason>) {
    let sid = req.slot_idx;
    if sid < ctx.tier.slot_finished_at.len() {
        ctx.tier.slot_finished_at[sid] = Some(std::time::Instant::now());
        ctx.tier.slot_normal_finish[sid] = matches!(end, Some(EndReason::Stop));
    }
    if let Some(reason) = end {
        let _ = req.job.tx.send(WorkerEvent::Done(reason));
    }
    let prompt_len = req.job.prompt_ids.len();
    let seq_len = ctx.slots[req.slot_idx].seq_len;
    if ctx.prefix_on
        && req.generated >= 8
        && req.state_synced_for_prefix
        && seq_len > prompt_len
        && seq_len + 1 == req.full_ctx.len()
    {
        save_prefix_checkpoint(ctx, req.slot_idx, &req.full_ctx[..seq_len], req.job.vl_digest);
    }
    if let Some(rec) = ctx.copy_rec.as_mut() {
        if req.full_ctx.len() > prompt_len {
            rec.add_reply(&req.job.prompt_ids, &req.full_ctx[prompt_len..]);
        }
    }
}

fn glm53_pick_vmm_victims(
    pool: &crate::kv_vmm::planes::PlanePool,
    slot_busy: &[bool],
    slot_last_used: &[u64],
    exclude_a: usize,
    exclude_b: Option<usize>,
    need_pages: usize,
) -> Result<Option<Vec<usize>>> {
    let free_now = pool.free_pages();
    if free_now >= need_pages {
        return Ok(Some(Vec::new()));
    }
    let floor = pool.floor_extent();
    let mut cands: Vec<(u64, usize)> = (0..slot_busy.len())
        .filter(|&s| {
            !slot_busy[s]
                && s != exclude_a
                && exclude_b != Some(s)
                && (pool.high_water_rows(s) > floor || pool.mapped_rows(s) > floor)
        })
        .map(|s| (slot_last_used.get(s).copied().unwrap_or(0), s))
        .collect();
    cands.sort_unstable();
    let mut victims = Vec::new();
    for (_, s) in cands {
        victims.push(s);
        if free_now + pool.victims_pages_freed(&victims)? >= need_pages {
            return Ok(Some(victims));
        }
    }
    Ok(None)
}

/// Advance one Sarathi prefill chunk for `req`. Returns `Ok(Some(EndReason))` if the request finished on
/// its first sampled token, or `Ok(None)` if it remains active (either still in `Prefill` or promoted to `Decode`).
#[allow(clippy::too_many_arguments)]
fn step_prefill(
    ctx: &mut WorkerCtx<'_>,
    req: &mut ActiveReq,
    n_decoding: usize,
    slot_busy: &[bool],
    slot_toks: &mut [(Vec<u32>, u64)],
    slot_last_used: &[u64],
) -> Result<Option<EndReason>> {
    let slot_idx = req.slot_idx;
    let prompt_len = req.job.prompt_ids.len();
    let has_active_decoders = n_decoding > 0;

    // Lazy start: reset slot & probe prefix_pool / VMM active-lane fork RIGHT before running the
    // first prefill chunk so concurrent shared-prompt bursts inherit slot 0's freshly saved prefix!
    if !req.prefill_started {
        req.prefill_started = true;
        let vmm_lazy = ctx.vmm_pool.is_some_and(|p| p.is_lazy());
        let want_rows = (prompt_len + 32).min(ctx.max_seq_len);
        let n_kda = ctx.slots[slot_idx].n_kda;

        let mut p0 = 0usize;
        let mut forked_via_vmm = false;

        if ctx.prefix_on && prompt_len > PREFIX_CACHE_MIN_TOKENS {
            let _ = ctx.tier.maybe_promote_host_hit(
                &ctx.engine.dev,
                ctx.engine.kernels,
                ctx.tp_coord,
                ctx.prefix_pool,
                &req.job.prompt_ids,
                prompt_len - 1,
                req.job.vl_digest,
                ctx.kv_mode,
            );
        }

        let pool_match = if ctx.prefix_on && prompt_len > PREFIX_CACHE_MIN_TOKENS {
            let max_match = prompt_len - 1;
            ctx.prefix_pool
                .lookup_matching(&req.job.prompt_ids, max_match, |&(_, dig, _, _)| {
                    dig == req.job.vl_digest
                })
        } else {
            None
        };

        let ckpt_pos = pool_match.map_or(0, |(_, plen)| plen);
        let slot_len_now = ctx.slots[slot_idx].seq_len;
        let self_frontier_lcp = if req.job.vis_pos_map.is_none()
            && slot_len_now >= 64
            && (!vmm_lazy || ctx.vmm_pool.unwrap().mapped_rows(slot_idx) >= slot_len_now)
        {
            ctx.tier
                .frontier_replay_match(
                    slot_len_now,
                    &slot_toks[slot_idx],
                    &req.job.prompt_ids,
                    req.job.vl_digest,
                    ckpt_pos,
                )
                .filter(|&lcp| lcp == slot_len_now || n_kda == 0)
        } else {
            None
        };

        if let Some(live_lcp) = self_frontier_lcp {
            if vmm_lazy {
                let pool = ctx.vmm_pool.unwrap();
                let st = ctx.engine.kernels.stream;
                let need = pool.net_pages_needed(slot_idx, want_rows, live_lcp)?;
                let victims = glm53_pick_vmm_victims(pool, slot_busy, slot_last_used, slot_idx, None, need)?
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "kv-vmm: pool exhausted for glm53 prompt of {prompt_len} tokens (need {need} pages, {} free) — raise --kv-pool-gb",
                            pool.free_pages()
                        )
                    })?;
                for &v in &victims {
                    slot_toks[v].0.clear();
                }
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::VmmPrepare {
                        slot_idx,
                        keep: live_lcp,
                        want: want_rows,
                        victims: victims.clone(),
                    })?;
                }
                for &v in &victims {
                    pool.truncate(v, 0, st)?;
                    crate::kv_vmm::EVICTIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                pool.privatize_past(slot_idx, live_lcp, st)?;
                pool.ensure(slot_idx, want_rows)?;
            }
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::KeepLivePrefix {
                    slot_idx,
                    seq_len: live_lcp,
                })?;
            }
            ctx.engine.flush_kda_journal(&mut ctx.slots[slot_idx], ctx.sc)?;
            ctx.slots[slot_idx].seq_len = live_lcp;
            ctx.slots[slot_idx].mtp_seq_len = ctx.slots[slot_idx].mtp_seq_len.min(live_lcp);
            if let Some((_, _, dslots)) = ctx.drafter_bundle.as_mut() {
                let ds = &mut dslots[slot_idx];
                ds.ctx_len = ds.ctx_len.min(live_lcp);
                ds.hd_committed_pos = ds.hd_committed_pos.min(live_lcp);
                ds.hd_q_total = 0;
            }
            slot_toks[slot_idx].0.truncate(live_lcp);
            p0 = live_lcp;
            forked_via_vmm = true;
            metrics::add(&metrics::PREFIX_HITS, 1);
        } else if vmm_lazy {
            let pool = ctx.vmm_pool.unwrap();
            let st = ctx.engine.kernels.stream;
            // Candidate active-lane (or warm-idle) zero-copy `/btw` fork source:
            //   - Hybrid KDA+MLA (`n_kda > 0`): requires matching `pool_match` KDA checkpoint + a
            //     resident slot `src != slot_idx` whose committed MLA prefix covers `0..plen`.
            //   - Pure MLA (`n_kda == 0`): any resident slot `src != slot_idx` with LCP >= 64!
            let fork_cand: Option<(usize, usize, Option<(usize, u64)>)> = if n_kda > 0 {
                if let Some((pidx, plen)) = pool_match {
                    let key = ctx.prefix_pool.get(pidx).unwrap().buf.0;
                    let src_opt = (0..slot_toks.len()).find(|&s| {
                        s != slot_idx
                            && slot_toks[s].1 == req.job.vl_digest
                            && slot_toks[s].0.len() >= plen
                            && slot_toks[s].0[..plen] == req.job.prompt_ids[..plen]
                    });
                    src_opt.map(|s| (s, plen, Some((pidx, key))))
                } else {
                    None
                }
            } else if ctx.prefix_on && prompt_len >= 65 {
                let pool_best = pool_match.map_or(0, |(_, l)| l);
                let max_usable = prompt_len - 1;
                let mut best: Option<(usize, usize)> = None;
                for s in 0..slot_toks.len() {
                    if s == slot_idx || slot_toks[s].1 != req.job.vl_digest {
                        continue;
                    }
                    let lcp_raw = slot_toks[s]
                        .0
                        .iter()
                        .zip(&req.job.prompt_ids)
                        .take_while(|(a, b)| a == b)
                        .count()
                        .min(max_usable);
                    let lcp = if ctx.slots[s].mla_has_kpool4 {
                        (lcp_raw / 4) * 4
                    } else {
                        lcp_raw
                    };
                    if lcp >= 64 && lcp >= pool_best && best.map_or(true, |b| lcp > b.1) {
                        best = Some((s, lcp));
                    }
                }
                best.map(|(s, lcp)| (s, lcp, None))
            } else {
                None
            };

            if let Some((src, reuse, kda_ref)) = fork_cand {
                let need = pool.fork_pages_needed(src, slot_idx, reuse, want_rows)?;
                if let Some(victims) =
                    glm53_pick_vmm_victims(pool, slot_busy, slot_last_used, slot_idx, Some(src), need)?
                {
                    for &v in &victims {
                        slot_toks[v].0.clear();
                    }
                    let kda_snap_key = kda_ref.map(|(_, k)| k);
                    if let Some(c) = ctx.tp_coord.as_mut() {
                        c.broadcast(&TpOp::VmmFork {
                            src,
                            dst: slot_idx,
                            reuse,
                            want: want_rows,
                            victims: victims.clone(),
                            kda_snap_key,
                        })?;
                    }
                    for &v in &victims {
                        pool.truncate(v, 0, st)?;
                        crate::kv_vmm::EVICTIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    let plan = pool.alias_fork(src, slot_idx, reuse, st)?;
                    if let Err(e) = pool.ensure(slot_idx, want_rows) {
                        pool.alias_rollback(slot_idx, &plan, st);
                        return Err(e);
                    }
                    pool.copy_fork_tail(&plan, st)?;
                    pool.note_fork();
                    if let Some((pidx, _)) = kda_ref {
                        ctx.prefix_pool.touch(pidx);
                        let (_, _, snap, dsnap) = &ctx.prefix_pool.get(pidx).unwrap().buf;
                        ctx.slots[slot_idx].restore_kda_only(&ctx.engine.dev, ctx.engine.kernels, snap)?;
                        if let Some((_, _, dslots)) = ctx.drafter_bundle.as_mut() {
                            if let Some(ds) = dsnap {
                                dslots[slot_idx].restore_snapshot(&ctx.engine.dev, ctx.engine.kernels, ds)?;
                            } else {
                                dslots[slot_idx].ctx_len = reuse;
                            }
                        }
                    } else {
                        ctx.slots[slot_idx].seq_len = reuse;
                        ctx.slots[slot_idx].mtp_seq_len = 0;
                        ctx.slots[slot_idx].kda_j_len = 0;
                        if let Some((_, _, dslots)) = ctx.drafter_bundle.as_mut() {
                            dslots[slot_idx].ctx_len = reuse;
                        }
                    }
                    crate::drprintln!(
                        "[kv-vmm] active-lane fork (glm53): slot {src} -> {slot_idx}, reuse {reuse} of {prompt_len} tokens, \
                         {} pages aliased, {:.1} MiB tail copied",
                        plan.shared_pages(),
                        plan.copy_bytes() as f64 / (1024.0 * 1024.0)
                    );
                    p0 = reuse;
                    metrics::add(&metrics::PREFIX_HITS, 1);
                    forked_via_vmm = true;
                }
            }

            if !forked_via_vmm {
                let need = pool.net_pages_needed(slot_idx, want_rows, 0)?;
                let victims = glm53_pick_vmm_victims(pool, slot_busy, slot_last_used, slot_idx, None, need)?
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "kv-vmm: pool exhausted for glm53 prompt of {prompt_len} tokens (need {need} pages, {} free) — raise --kv-pool-gb",
                            pool.free_pages()
                        )
                    })?;
                for &v in &victims {
                    slot_toks[v].0.clear();
                }
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::VmmPrepare {
                        slot_idx,
                        keep: 0,
                        want: want_rows,
                        victims: victims.clone(),
                    })?;
                }
                for &v in &victims {
                    pool.truncate(v, 0, st)?;
                    crate::kv_vmm::EVICTIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                pool.privatize_past(slot_idx, 0, st)?;
                pool.ensure(slot_idx, want_rows)?;
            }
        }

        if !forked_via_vmm {
            slot_toks[slot_idx].0.clear();
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::Reset { slot_idx })?;
            }
            ctx.slots[slot_idx].reset(ctx.engine.kernels, &ctx.engine.weights.shard)?;
            if let Some((_, _, dslots)) = ctx.drafter_bundle.as_mut() {
                dslots[slot_idx].reset();
            }
            if let Some((idx, plen)) = pool_match {
                restore_prefix_pool_entry_to_slot(ctx, slot_idx, idx, plen)?;
                slot_toks[slot_idx] = (req.job.prompt_ids[..plen].to_vec(), req.job.vl_digest);
                p0 = plen;
                metrics::add(&metrics::PREFIX_HITS, 1);
            }
        }
        req.p0 = p0;
        req.cur_prefill = p0;
        crate::metrics::record_prompt_tokens_cached(p0 as u64);
        let _ = req.job.tx.send(WorkerEvent::Admitted(p0));
        req.split_last_tok = prompt_len >= 2
            && (p0 == prompt_len - 1
                || (ctx.prefix_on
                    && ctx.prefix_pool.on()
                    && prompt_len > PREFIX_CACHE_MIN_TOKENS
                    && (prompt_len - 1) <= PREFIX_CACHE_MAX_TOKENS));
        req.bulk_end = if req.split_last_tok {
            prompt_len - 1
        } else {
            prompt_len
        };
    }

    let has_shared_indexer = ctx
        .engine
        .weights
        .cfg
        .attn_kinds
        .iter()
        .any(|k| matches!(k, LayerAttnKind::Mla { full_indexer: false, .. }));
    let chunk_cap = if has_shared_indexer { ATTN_SUB_M } else { MAX_M };
    let chunk_mode = crate::kelly_sched::chunked_prefill_mode();
    let base_cap = crate::kelly_sched::prefill_chunk_size(chunk_mode, chunk_cap, chunk_cap / 2, n_decoding)
        .min(chunk_cap)
        .max(1);
    let sarathi_cap = if has_active_decoders {
        base_cap.min(ATTN_SUB_M)
    } else {
        base_cap
    };
    let keep_start = ctx.drafter_bundle.as_ref().map_or(prompt_len, |(d, _, dslots)| {
        let cap = dslots.get(slot_idx).map_or(0, |s| s.arch_cap);
        if cap > 0 {
            prompt_len.saturating_sub(cap.max(d.weights.cfg.sliding_window))
        } else {
            prompt_len.saturating_sub(d.weights.cfg.sliding_window)
        }
    });

    let tail_merge: usize = crate::opts::lookup("dsv41-prefill-tail-merge")
        .and_then(crate::opts::get)
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);

    if req.cur_prefill < req.bulk_end {
        crate::thermal::pace();
        let cur = req.cur_prefill;
        let rem = req.bulk_end - cur;
        let mut step = if !has_active_decoders && rem <= sarathi_cap.saturating_add(tail_merge) && rem <= chunk_cap {
            rem
        } else if has_active_decoders && rem <= sarathi_cap.saturating_add(128) && rem <= chunk_cap {
            rem
        } else {
            rem.min(sarathi_cap)
        };
        let mut hit_tail_ckpt = false;
        if ctx.prefix_on && ctx.tier.tail_ckpt_level > 0 && req.job.vis_pos_map.is_none() {
            let max_ckpts = ctx.tier.tail_ckpt_level.min(3);
            if let Some(cp) = req
                .job
                .prefix_ckpt_positions
                .iter()
                .copied()
                .take(max_ckpts)
                .find(|&p| p > cur && p < req.bulk_end)
            {
                if cur + step >= cp {
                    step = cp - cur;
                    hit_tail_ckpt = true;
                }
            }
        }
        let is_last = !req.split_last_tok && (cur + step == prompt_len);
        let sub_ids = &req.job.prompt_ids[cur..cur + step];
        let sub_pm = req.job.vis_pos_map.as_ref().map(|pm| pm[cur..cur + step].to_vec());
        if sub_pm.as_ref().is_some_and(|p| p.iter().any(|&v| v >= 0)) {
            if let Some(ev) = req.vis_ready.take() {
                ev.wait_on_stream(ctx.engine.kernels.stream)?;
            }
        }
        let want_taps = ctx.drafter_bundle.is_some() && cur + step > keep_start;
        let prime_mtp = ctx.mtp_on && ctx.engine.weights.mtp.is_some();
        run_prefill_chunk_with_taps(
            ctx,
            slot_idx,
            sub_ids,
            req.vis_emb.as_ref(),
            sub_pm.as_deref(),
            is_last,
            want_taps,
            cur,
            keep_start,
            prime_mtp,
        )?;
        req.cur_prefill += step;
        if hit_tail_ckpt {
            save_prefix_checkpoint(
                ctx,
                slot_idx,
                &req.job.prompt_ids[..req.cur_prefill],
                req.job.vl_digest,
            );
        }

        // If more bulk prefill chunks remain, yield now so active decode slots get a Sarathi decode turn!
        if req.cur_prefill < req.bulk_end {
            // Ensure stream sync before an interleaved decode slot mutates MappedBufs
            if has_active_decoders {
                ctx.engine.kernels.sync()?;
            }
            return Ok(None);
        }
    }

    // Save `prompt_len - 1` on-device checkpoint before final 1-token step!
    if req.split_last_tok && ctx.prefix_on && req.p0 < req.bulk_end {
        save_prefix_checkpoint(
            ctx,
            slot_idx,
            &req.job.prompt_ids[..req.bulk_end],
            req.job.vl_digest,
        );
    }

    if req.split_last_tok {
        crate::thermal::pace();
        let last_idx = prompt_len - 1;
        let last_tok = req.job.prompt_ids[last_idx];
        let want_taps = ctx.drafter_bundle.is_some();
        if req.vis_emb.is_none() {
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::DecodeOrVerify {
                    slot_idx,
                    tok_ids: vec![last_tok],
                    record_snap: false,
                    use_graph: ctx.graphs_on,
                    want_taps,
                    prev_raw_tokens: Vec::new(),
                })?;
            }
            let taps_req = if want_taps {
                ctx.drafter_bundle.as_ref().map(|(d, dw, _)| TapRequest {
                    layer_ids: &d.weights.cfg.tap_layer_ids,
                    dst_ptr: dp(&dw.taps_bf16),
                })
            } else {
                None
            };
            // Sync before writing `MappedBuf` if a previous bulk prefill chunk ran async
            if req.p0 < req.bulk_end {
                ctx.engine.kernels.sync()?;
            }
            let replayed = ctx.engine.forward_decode_or_verify(
                &mut ctx.slots[slot_idx],
                ctx.sc,
                &[last_tok],
                false,
                ctx.graphs_on,
                taps_req,
            )?;
            if replayed {
                metrics::add(&metrics::GRAPH_REPLAYS, 1);
            }
        } else {
            let sub_pm = req.job.vis_pos_map.as_ref().map(|pm| vec![pm[last_idx]]);
            let prime_mtp = ctx.mtp_on && ctx.engine.weights.mtp.is_some();
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::PrefillChunk {
                    slot_idx,
                    tok_ids: vec![last_tok],
                    vis_pos_map: sub_pm.clone(),
                    compute_last_logits: true,
                    want_taps,
                    prime_mtp,
                })?;
            }
            let taps_req = if want_taps {
                ctx.drafter_bundle.as_ref().map(|(d, dw, _)| TapRequest {
                    layer_ids: &d.weights.cfg.tap_layer_ids,
                    dst_ptr: dp(&dw.taps_bf16),
                })
            } else {
                None
            };
            ctx.engine.prefill_chunk(
                &mut ctx.slots[slot_idx],
                ctx.sc,
                &[last_tok],
                req.vis_emb.as_ref(),
                sub_pm.as_deref(),
                true,
                taps_req,
                prime_mtp,
            )?;
        }
        if want_taps {
            if let Some((d, dw, dslots)) = ctx.drafter_bundle.as_mut() {
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::DrafterInject {
                        slot_idx,
                        pos_start: last_idx,
                        tap_row_off: 0,
                        m: 1,
                    })?;
                }
                if last_idx + 1 > dslots[slot_idx].hd_committed_pos {
                    d.commit_hidraft_page_scores(dw, &mut dslots[slot_idx], ctx.sc, &[0], last_idx + 1)?;
                }
                d.inject_ctx(dw, &mut dslots[slot_idx], &ctx.engine.xport, last_idx, 1)?;
            }
        }
    }

    // Sample & emit first token BEFORE optional prefix save / MTP warmup (`ST-SERV-018`)!
    let masks0 = req.schema_tr.as_ref().map(|st| vec![st.allowed_bitset().map(|a| (*a).clone())]);
    let ban0: Vec<(i32, u32)> = if !crate::request_opts::eos_stop_allowed(
        req.generated,
        req.job.min_tokens,
        req.job.ignore_eos,
    ) {
        req.job.eos_ids.iter().map(|&id| (0i32, id)).collect()
    } else {
        Vec::new()
    };
    let mut rows0 = prepare_and_gather_candidates(
        ctx,
        false,
        1,
        masks0.as_deref(),
        &ban0,
        &[&req.job.sample],
    )?;
    let pre_pen0 = if req.job.logprobs.is_some() { rows0[0].clone() } else { Vec::new() };
    Glm53Engine::apply_penalties_sparse(&mut rows0[0], Some(&req.token_counts), &[], &req.job.sample);
    let dist0 = build_target_dist(&rows0[0], &req.job.sample);
    let raw_first = sample_from_dist(&dist0, req.rng.next_f32());
    req.prev_raw_tokens = vec![raw_first];
    req.cur_tok = crate::think_budget::filter_tok(&mut req.tb, raw_first);
    let first_lp = if let Some(top_n) = req.job.logprobs {
        let probe = vec![req.cur_tok as i32];
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::LogSoftmaxStats {
                is_mtp: false,
                rows: 1,
                probe_ids: probe.clone(),
            })?;
        }
        let st = ctx
            .engine
            .gather_log_softmax_stats(ctx.sc, dp(&ctx.sc.logits_local), 1, &probe)?;
        Some(Glm53Engine::build_exact_logprob(
            st[0].0,
            st[0].1,
            &pre_pen0,
            &rows0[0],
            Some(&req.token_counts),
            &req.job.sample,
            req.cur_tok,
            top_n as usize,
        ))
    } else {
        None
    };
    if let Some(bg) = req.pending_copy.take() {
        req.copy_span = Some(bg.join());
    }
    if let Some(cs) = req.copy_span.as_mut() {
        cs.commit_follow(&[req.cur_tok]);
    }
    let first_end = req.emit_tok_lp(req.cur_tok, first_lp);

    if ctx.prefix_on && !req.split_last_tok && req.p0 < prompt_len {
        save_prefix_checkpoint(ctx, slot_idx, &req.job.prompt_ids, req.job.vl_digest);
    }
    if let Some(end) = first_end {
        return Ok(Some(end));
    }

    if ctx.mtp_on && ctx.engine.weights.mtp.is_some() {
        if req.split_last_tok && req.vis_emb.is_none() {
            let last_tok = req.job.prompt_ids[prompt_len - 1];
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::PrimeMtpBridge {
                    slot_idx,
                    tok_id: last_tok,
                })?;
            }
            ctx.engine.prime_mtp_bridge_tok(&mut ctx.slots[slot_idx], ctx.sc, last_tok)?;
        }
        let prev_h_ptr = dp(&ctx.sc.h_prev);
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::MtpForward {
                slot_idx,
                pos_start: prompt_len - 1,
                next_tokens: vec![req.cur_tok],
                reuse_last_dsa_sel: false,
            })?;
        }
        let _ = ctx.engine.forward_mtp(
            &mut ctx.slots[slot_idx],
            ctx.sc,
            prompt_len - 1,
            &[req.cur_tok],
            prev_h_ptr,
            false,
        );
    }

    req.phase = ReqPhase::Decode;
    Ok(None)
}

/// Build a lossless speculative draft plan for `req` (capped at `k_budget`, with `allow_neural` enabling
/// GPU drafters DFlash2/DSpark/MTP when `B <= 4` and CPU-only drafters when `B >= 5`).
fn build_draft_plan(
    ctx: &mut WorkerCtx<'_>,
    req: &mut ActiveReq,
    k_budget: usize,
    allow_neural: bool,
    allow_mtp: bool,
    allow_tree: bool,
) -> Result<DraftPlan> {
    let mut plan = DraftPlan::empty();
    let slot_idx = req.slot_idx;
    let state = &ctx.slots[slot_idx];
    let rem_new = req.job.max_new_tokens.saturating_sub(req.generated);
    let max_draft_room = crate::think_budget::clamp_drafts(
        rem_new
            .saturating_sub(1)
            .min(k_budget)
            .min(state.max_seq_len.saturating_sub(state.seq_len + 1)),
        req.tb.as_ref(),
    );
    let gaad_active = crate::batch::gaad::gaad_enabled()
        && req.schema_tr.as_ref().is_some_and(|st| st.is_armed());
    let can_spec = max_draft_room >= 1
        && (gaad_active || req.schema_tr.as_ref().map_or(true, |st| !st.is_masking()))
        && req.reprobe.phase != crate::mtp_reprobe::Phase::Off;
    if !can_spec {
        return Ok(plan);
    }

    let vocab_sz = ctx.engine.weights.cfg.vocab_size;

    // Priority 0 (ST-SPEC-017 GaaD): Deterministic zero-cost JSON FSM forced-token chain (`|V_valid| == 1`).
    if gaad_active {
        if let Some(st) = req.schema_tr.as_ref() {
            let forced = st.forced_chain(max_draft_room);
            if !forced.is_empty() {
                plan.draft_toks = forced;
                plan.draft_qdists = plan.draft_toks.iter().map(|&t| vec![(t, 1.0)]).collect();
                plan.used_copy_span = true;
            }
        }
    }

    // Priority 1: Live Copy-Span cursor OR yield-gated verbatim match
    if plan.draft_toks.is_empty() {
        if let Some(cs) = req.copy_span.as_mut() {
            let cap_w = if ctx.copy_prefill_on {
                crate::copy_prefill::offered_len(
                    1,
                    ctx.copy_prefill_max_rows,
                    k_budget,
                    cs.cursor_left(),
                    max_draft_room,
                )
                .max(max_draft_room.min(12))
            } else {
                max_draft_room.min(12)
            };
            let prop_opt = cs
                .propose_span(cap_w.min(max_draft_room))
                .or_else(|| cs.propose_with(cap_w.min(max_draft_room), ctx.copy_rec.as_mut()));
            if let Some(p) = prop_opt {
                let valid_len = p.tokens.iter().take_while(|&&t| (t as usize) < vocab_sz).count();
                if valid_len > 0 {
                    plan.draft_toks = p.tokens[..valid_len].to_vec();
                    plan.draft_qdists = plan.draft_toks.iter().map(|&t| vec![(t, 1.0)]).collect();
                    plan.copy_prop = Some(p);
                    plan.used_copy_span = true;
                }
            }
        }
    }

    // Priority 2: Periodic Constant-Stride ASCII Integer Drafter
    if plan.draft_toks.is_empty() && ctx.copy_on {
        if let Some(int_drafts) =
            propose_periodic_int_draft(&req.full_ctx, ctx.int_tbl, ctx.tok, vocab_sz, max_draft_room)
        {
            plan.draft_toks = int_drafts;
            plan.draft_qdists = plan.draft_toks.iter().map(|&t| vec![(t, 1.0)]).collect();
            plan.used_copy_span = true;
        }
    }

    if allow_neural {
        let ext_ready = ctx
            .drafter_bundle
            .as_ref()
            .map_or(false, |(_, _, dslots)| dslots[slot_idx].ctx_len == ctx.slots[slot_idx].seq_len);
        let mtp_ready = allow_mtp
            && ctx.mtp_on
            && ctx.engine.weights.mtp.is_some()
            && ctx.slots[slot_idx].mtp_seq_len == ctx.slots[slot_idx].seq_len;
        let try_mtp_first = req.switcher.choose_mtp(ext_ready && mtp_ready);

        // Priority 3: External DFlash2 / DSpark drafter (`T == 0` AND `T > 0`!) + Milestone 1 `LiteTree` M<=8
        if plan.draft_toks.is_empty() && ext_ready && !try_mtp_first {
            if let Some((d, dw, dslots)) = ctx.drafter_bundle.as_mut() {
                let lt_mode = if allow_tree { ctx.litetree_mode } else { LiteTreeMode::Off };
                let tree_budget = if allow_tree && lt_mode != LiteTreeMode::Off {
                    (max_draft_room + 1).min(LITETREE_DEFAULT_BUDGET)
                } else {
                    0
                };
                let capture_log = allow_tree && ctx.litetree_logger.is_some();
                let need_top20 = (d.litetree.is_some() && lt_mode != LiteTreeMode::Off && tree_budget >= 3)
                    || capture_log;
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::DrafterPropose {
                        slot_idx,
                        anchor_token: req.cur_tok,
                        need_top20,
                        oov_tokens: req.oov_ring.clone(),
                    })?;
                }
                let dcfg = DrafterSampleCfg {
                    temperature: req.job.sample.temperature,
                    top_p: req.job.sample.top_p,
                    top_k: req.job.sample.top_k,
                    min_p: req.job.sample.min_p,
                    repetition_penalty: req.job.sample.repetition_penalty,
                    frequency_penalty: req.job.sample.frequency_penalty,
                    presence_penalty: req.job.sample.presence_penalty,
                    conf_threshold: 0.35,
                };
                let n_u = d.cfg().num_draft_tokens();
                let u_vec: Vec<f32> = (0..n_u).map(|_| req.rng.next_f32()).collect();
                let prop = d.propose_ex(
                    dw,
                    &dslots[slot_idx],
                    &ctx.engine.weights,
                    &ctx.engine.xport,
                    req.cur_tok,
                    &dcfg,
                    Some(&req.token_counts),
                    &u_vec,
                    lt_mode,
                    ctx.slots[slot_idx].seq_len as u64,
                    req.job.seed,
                    tree_budget,
                    capture_log,
                    &req.oov_ring,
                )?;
                plan.litetree_capture = prop.litetree_capture;
                let extra_ms_per_exp = ctx
                    .engine
                    .weights
                    .moe_tier
                    .as_ref()
                    .map_or(0.0, |m| m.extra_ms_per_active_expert());
                if let Some(mut tb) = prop.tree_build {
                    let raw_m = tb.tree.len();
                    if raw_m >= 3 && tb.tree.tokens.iter().all(|&t| (t as usize) < vocab_sz) && tb.tree.validate() {
                        // Dynamically select roofline-optimal tree budget `m_tree ∈ {4, 5, 6, 8}` (matching the 4
                        // CUDA graph sizes used by adaptive linear!) and compare apples-to-apples against the best
                        // adaptive linear chain across `m_chain ∈ {4, 5, 6, 8}`: high-entropy steps shrink to fast
                        // M=4/5 branching trees (saving 1.6-2.8 ms MoE bandwidth) while medium-entropy steps keep M=8!
                        let world = ctx.engine.weights.shard.world;
                        let n_exp = ctx.engine.weights.cfg.n_routed_experts;
                        let topk_e = ctx.engine.weights.cfg.num_experts_per_tok;
                        let mut best_tree_m = raw_m;
                        let mut best_tree_tps = -1.0f32;
                        let mut best_chain_tps = -1.0f32;
                        for &m_cand in &[4usize, 5, 6, 8] {
                            let m_use = m_cand.min(raw_m);
                            let cost = glm53_verify_cost_gb_with_extra(
                                world,
                                ctx.dense_dtype,
                                n_exp,
                                topk_e,
                                m_use,
                                extra_ms_per_exp,
                            );
                            let t_tps = tb.tree_cum_al[m_use - 1] / cost;
                            if t_tps > best_tree_tps {
                                best_tree_tps = t_tps;
                                best_tree_m = m_use;
                            }
                            let c_tps = tb.chain_cum_al[m_use - 1] / cost;
                            if c_tps > best_chain_tps {
                                best_chain_tps = c_tps;
                            }
                        }
                        if lt_mode == LiteTreeMode::Auto && best_tree_m < raw_m {
                            tb.tree.truncate(best_tree_m);
                        }
                        let use_tree = tb.tree.has_branch()
                            && (lt_mode == LiteTreeMode::On
                                || best_tree_tps > best_chain_tps * (1.0 + tb.branch_min_gain));
                        if use_tree {
                            plan.tree = Some(tb.tree);
                        }
                    }
                }
                if plan.tree.is_none() {
                    let lambda = req.ema_round_tok / req.ema_round_ms.max(1.0);
                    let u_mod = req.rng.next_f32();
                    let (take, q_probs) = choose_adaptive_draft_k_with_extra(
                        ctx.engine.weights.shard.world,
                        ctx.dense_dtype,
                        ctx.engine.weights.cfg.n_routed_experts,
                        ctx.engine.weights.cfg.num_experts_per_tok,
                        &prop.tokens,
                        &prop.q_dists,
                        max_draft_room,
                        req.ema_draft_cal,
                        &req.ema_draft_cal_j,
                        lambda,
                        u_mod,
                        extra_ms_per_exp,
                    );
                    let valid_take = prop.tokens[..take]
                        .iter()
                        .take_while(|&&t| (t as usize) < vocab_sz)
                        .count();
                    plan.draft_toks = prop.tokens[..valid_take].to_vec();
                    plan.draft_qdists = prop.q_dists[..valid_take].to_vec();
                    plan.draft_q_sel_probs = q_probs[..valid_take].to_vec();
                    if ctx.suffix_on && valid_take == take && plan.draft_toks.len() < max_draft_room {
                        let ext = crate::suffix_draft::extend_greedy_draft(
                            &req.full_ctx,
                            &plan.draft_toks,
                            (max_draft_room - plan.draft_toks.len()).min(8),
                            ctx.copy_rec.as_ref(),
                        );
                        for et in ext {
                            if (et as usize) >= vocab_sz {
                                break;
                            }
                            plan.draft_toks.push(et);
                            plan.draft_qdists.push(vec![(et, 1.0)]);
                        }
                    }
                }
            }
        }

        // Priority 4: Bundled NextN MTP (solo path)
        if plan.draft_toks.is_empty() && plan.tree.is_none() && mtp_ready {
            plan.used_mtp_round = true;
            let mut m_rows = prepare_and_gather_candidates(
                ctx,
                true,
                1,
                None,
                &[],
                &[&req.job.sample],
            )?;
            Glm53Engine::apply_penalties_sparse(&mut m_rows[0], Some(&req.token_counts), &[], &req.job.sample);
            let q0 = build_target_dist(&m_rows[0], &req.job.sample);
            let d0 = sample_from_dist(&q0, req.rng.next_f32());
            if (d0 as usize) < vocab_sz {
                plan.draft_toks.push(d0);
                plan.draft_qdists.push(q0);
            }
            for step in 1..ctx.mtp_depth.min(max_draft_room) {
                if plan.draft_toks.is_empty() {
                    break;
                }
                let pos_s = ctx.slots[slot_idx].seq_len + step - 1;
                let prev_d = *plan.draft_toks.last().unwrap();
                let prev_h = dp(&ctx.sc.h_prev);
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::MtpForward {
                        slot_idx,
                        pos_start: pos_s,
                        next_tokens: vec![prev_d],
                        reuse_last_dsa_sel: false,
                    })?;
                }
                ctx.engine
                    .forward_mtp(&mut ctx.slots[slot_idx], ctx.sc, pos_s, &[prev_d], prev_h, false)?;
                let mut mr = prepare_and_gather_candidates(
                    ctx,
                    true,
                    1,
                    None,
                    &[],
                    &[&req.job.sample],
                )?;
                Glm53Engine::apply_penalties_sparse(
                    &mut mr[0],
                    Some(&req.token_counts),
                    &plan.draft_toks,
                    &req.job.sample,
                );
                let qs = build_target_dist(&mr[0], &req.job.sample);
                let ds = sample_from_dist(&qs, req.rng.next_f32());
                if (ds as usize) >= vocab_sz {
                    break;
                }
                plan.draft_toks.push(ds);
                plan.draft_qdists.push(qs);
            }
            if ctx.suffix_on && plan.draft_toks.len() < max_draft_room {
                let ext = crate::suffix_draft::extend_greedy_draft(
                    &req.full_ctx,
                    &plan.draft_toks,
                    max_draft_room - plan.draft_toks.len(),
                    ctx.copy_rec.as_ref(),
                );
                for et in ext {
                    if (et as usize) >= vocab_sz {
                        break;
                    }
                    plan.draft_toks.push(et);
                    plan.draft_qdists.push(vec![(et, 1.0)]);
                }
            }
        }
    }

    // Priority 5: Zero-cost standalone `suffix_draft` fallback
    if plan.draft_toks.is_empty() && plan.tree.is_none() && ctx.suffix_on {
        let s_drafts = crate::suffix_draft::propose_from_ctx(
            &req.full_ctx,
            max_draft_room.min(6),
            ctx.copy_rec.as_ref(),
        );
        let valid_len = s_drafts.iter().take_while(|&&t| (t as usize) < vocab_sz).count();
        if valid_len > 0 {
            plan.draft_toks = s_drafts[..valid_len].to_vec();
            plan.draft_qdists = plan.draft_toks.iter().map(|&t| vec![(t, 1.0)]).collect();
            plan.used_copy_span = true;
        }
    }

    // ST-SPEC-017 GaaD Filter + Trailing Forced Chain Splice + Per-Column Schema Masks
    if let Some(st) = req.schema_tr.as_ref().filter(|s| s.is_masking()) {
        if plan.tree.is_some() {
            plan.tree = None;
        }
        let mut sim = st.clone();
        let mut masks: Vec<Option<Vec<u32>>> = Vec::with_capacity(max_draft_room + 1);
        masks.push(sim.allowed_bitset().map(|a| (*a).clone()));
        let mut kept = 0usize;
        let mut completed = false;
        for &dt in &plan.draft_toks {
            if !sim.is_token_allowed(dt) {
                break;
            }
            match sim.step(dt) {
                crate::json_schema::SchemaStep::Continue => {
                    kept += 1;
                    masks.push(sim.allowed_bitset().map(|a| (*a).clone()));
                }
                crate::json_schema::SchemaStep::Complete => {
                    kept += 1;
                    masks.push(None);
                    completed = true;
                    break;
                }
                crate::json_schema::SchemaStep::Invalid => break,
            }
        }
        if kept < plan.draft_toks.len() {
            plan.draft_toks.truncate(kept);
            plan.draft_qdists.truncate(kept);
            if kept < plan.draft_q_sel_probs.len() {
                plan.draft_q_sel_probs.truncate(kept);
            }
        }
        if !completed && plan.draft_toks.len() < max_draft_room && gaad_active && sim.is_armed() {
            let trail = sim.forced_chain(max_draft_room - plan.draft_toks.len());
            for ft in trail {
                if !sim.is_token_allowed(ft) {
                    break;
                }
                match sim.step(ft) {
                    crate::json_schema::SchemaStep::Continue => {
                        plan.draft_toks.push(ft);
                        plan.draft_qdists.push(vec![(ft, 1.0)]);
                        masks.push(sim.allowed_bitset().map(|a| (*a).clone()));
                    }
                    crate::json_schema::SchemaStep::Complete => {
                        plan.draft_toks.push(ft);
                        plan.draft_qdists.push(vec![(ft, 1.0)]);
                        masks.push(None);
                        break;
                    }
                    crate::json_schema::SchemaStep::Invalid => break,
                }
            }
        }
        plan.verify_masks = masks;
    }

    Ok(plan)
}

/// Exact Wave 7A CUDA-graphed `C == 1` single-slot decode / speculative verify step (0 overhead!).
fn step_decode_single(ctx: &mut WorkerCtx<'_>, req: &mut ActiveReq) -> Result<Option<EndReason>> {
    let slot_idx = req.slot_idx;
    let rem_new = req.job.max_new_tokens.saturating_sub(req.generated);
    if rem_new == 0 || ctx.slots[slot_idx].seq_len + 1 >= ctx.slots[slot_idx].max_seq_len {
        return Ok(Some(EndReason::Length));
    }

    let plan = build_draft_plan(ctx, req, MAX_VERIFY_GLM53 - 1, true, true, true)?;
    let verify_start = ctx.slots[slot_idx].seq_len;
    let want_taps = ctx.drafter_bundle.is_some();

    // Milestone 1: Branching `LiteTree` (`M <= 8`) CUDA-graphed `Tree-KDA` / `Tree-DSA` verify path!
    if let Some(tree) = plan.tree.as_ref() {
        let verify_m = tree.len();
        let k_drafts = verify_m.saturating_sub(1);
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::TreeVerify {
                slot_idx,
                tokens: tree.tokens.clone(),
                parents: tree.parents.clone(),
                depths: tree.depths.clone(),
                anc_masks: tree.anc_masks.clone(),
                use_graph: ctx.graphs_on,
                want_taps,
                prev_raw_tokens: req.prev_raw_tokens.clone(),
            })?;
        }
        let taps_req = if want_taps {
            ctx.drafter_bundle.as_ref().map(|(d, dw, _)| TapRequest {
                layer_ids: &d.weights.cfg.tap_layer_ids,
                dst_ptr: dp(&dw.taps_bf16),
            })
        } else {
            None
        };
        let t_step = std::time::Instant::now();
        let replayed = ctx.engine.forward_tree_verify(
            &mut ctx.slots[slot_idx],
            ctx.sc,
            tree,
            ctx.graphs_on,
            taps_req,
        )?;
        if replayed {
            metrics::add(&metrics::GRAPH_REPLAYS, 1);
        }
        let mut ban_tree = Vec::new();
        for (node_idx, &depth) in tree.depths.iter().enumerate() {
            if !crate::request_opts::eos_stop_allowed(
                req.generated + depth as usize,
                req.job.min_tokens,
                req.job.ignore_eos,
            ) {
                for &eid in &req.job.eos_ids {
                    ban_tree.push((node_idx as i32, eid));
                }
            }
        }
        let cfgs_tree = vec![&req.job.sample; verify_m];
        let target_rows = prepare_and_gather_candidates(
            ctx,
            false,
            verify_m,
            None,
            &ban_tree,
            &cfgs_tree,
        )?;
        let pre_pen_rows = if req.job.logprobs.is_some() {
            target_rows.clone()
        } else {
            Vec::new()
        };
        if let (Some(lg), Some(cap)) = (ctx.litetree_logger.as_mut(), plan.litetree_capture.as_ref()) {
            let _ = lg.log_step(
                cap,
                verify_start as u64,
                req.job.sample.temperature,
                req.job.sample.top_p,
                &tree.tokens,
                &tree.parents,
                &target_rows,
            );
        }
        let outcome = verify_tree_gumbel_match_rows(
            target_rows,
            tree,
            &req.job.sample,
            Some(&req.token_counts),
            None,
            verify_start as u64,
            req.job.seed,
        );
        let acc = outcome.accepted_drafts;
        let kept = outcome.accepted_path.len();

        let emitted_lps: Option<Vec<crate::request_opts::TokenLogprob>> = if let Some(top_n) = req.job.logprobs {
            let mut probe_ids = vec![-1i32; verify_m];
            let mut filtered_emitted = Vec::with_capacity(outcome.emitted.len());
            let mut sim_tb = req.tb.clone();
            for (ei, &raw_t) in outcome.emitted.iter().enumerate() {
                let ft = crate::think_budget::filter_tok(&mut sim_tb, raw_t);
                filtered_emitted.push(ft);
                if let Some(&trow) = outcome.accepted_path.get(ei) {
                    if trow < verify_m {
                        probe_ids[trow] = ft as i32;
                    }
                }
            }
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::LogSoftmaxStats {
                    is_mtp: false,
                    rows: verify_m,
                    probe_ids: probe_ids.clone(),
                })?;
            }
            let stats = ctx
                .engine
                .gather_log_softmax_stats(ctx.sc, dp(&ctx.sc.logits_local), verify_m, &probe_ids)?;
            let mut lps = Vec::with_capacity(filtered_emitted.len());
            for (ei, &ft) in filtered_emitted.iter().enumerate() {
                let trow = outcome.accepted_path[ei];
                let mut post_pen = pre_pen_rows[trow].clone();
                Glm53Engine::apply_penalties_sparse(
                    &mut post_pen,
                    Some(&req.token_counts),
                    &filtered_emitted[..ei],
                    &req.job.sample,
                );
                let mut step_counts = req.token_counts.clone();
                for &prev in &filtered_emitted[..ei] {
                    *step_counts.entry(prev).or_insert(0) += 1;
                }
                lps.push(Glm53Engine::build_exact_logprob(
                    stats[trow].0,
                    stats[trow].1,
                    &pre_pen_rows[trow],
                    &post_pen,
                    Some(&step_counts),
                    &req.job.sample,
                    ft,
                    top_n as usize,
                ));
            }
            Some(lps)
        } else {
            None
        };

        metrics::add(&metrics::SPEC_ROUNDS, 1);
        metrics::add(&metrics::SPEC_DRAFTED, k_drafts as u64);
        metrics::add(&metrics::SPEC_ACCEPTED, acc as u64);
        metrics::add(&metrics::LITETREE_ROUNDS, 1);
        metrics::add(&metrics::LITETREE_NODES, k_drafts as u64);
        metrics::add(&metrics::LITETREE_ACCEPTED, acc as u64);
        if let Some(mgr) = ctx.engine.weights.moe_tier.as_ref() {
            mgr.observe_spec_round(acc, k_drafts);
        }
        let round_ms = (t_step.elapsed().as_secs_f32() * 1e3).clamp(1.0, 500.0);
        req.ema_round_tok = 0.85 * req.ema_round_tok + 0.15 * (kept as f32);
        req.ema_round_ms = 0.85 * req.ema_round_ms + 0.15 * round_ms;

        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::CommitTreePath {
                slot_idx,
                verify_start,
                accepted_path: outcome.accepted_path.clone(),
                compact_taps: want_taps,
            })?;
        }
        let taps_compact = ctx.drafter_bundle.as_ref().map(|(d, dw, _)| {
            (
                dp(&dw.taps_bf16),
                d.weights.cfg.tap_layer_ids.len() * d.weights.cfg.hidden_size,
            )
        });
        ctx.engine.commit_tree_path(
            &mut ctx.slots[slot_idx],
            ctx.sc,
            verify_start,
            &outcome.accepted_path,
            taps_compact,
        )?;

        if let Some((d, dw, dslots)) = ctx.drafter_bundle.as_mut() {
            d.commit_hidraft_page_scores(
                dw,
                &mut dslots[slot_idx],
                ctx.sc,
                &outcome.accepted_path,
                verify_start + outcome.accepted_path.len(),
            )?;
            let inj_m = kept.min(DRAFTER_MAX_INJECT);
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::DrafterInject {
                    slot_idx,
                    pos_start: verify_start,
                    tap_row_off: 0,
                    m: inj_m,
                })?;
            }
            d.inject_ctx(dw, &mut dslots[slot_idx], &ctx.engine.xport, verify_start, inj_m)?;
        }

        req.prev_raw_tokens = outcome.emitted.clone();
        let mut finished = None;
        let mut committed_tokens = Vec::with_capacity(outcome.emitted.len());
        for (ei, raw_t) in outcome.emitted.into_iter().enumerate() {
            let tok_out = crate::think_budget::filter_tok(&mut req.tb, raw_t);
            if ei < acc && tok_out != raw_t {
                req.state_synced_for_prefix = false;
            }
            committed_tokens.push(tok_out);
            req.cur_tok = tok_out;
            let lp = emitted_lps.as_ref().and_then(|v| v.get(ei).cloned());
            if let Some(end) = req.emit_tok_lp(tok_out, lp) {
                if ei + 1 < kept {
                    req.state_synced_for_prefix = false;
                }
                finished = Some(end);
                break;
            }
        }
        if let Some(cs) = req.copy_span.as_mut() {
            cs.commit_follow(&committed_tokens);
            cs.note_neural_round(committed_tokens.len());
        }
        if let Some(end) = finished {
            return Ok(Some(end));
        }
        if ctx.mtp_on && ctx.engine.weights.mtp.is_some() {
            let prev_h = dp(&ctx.sc.h_prev);
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::MtpForward {
                    slot_idx,
                    pos_start: verify_start,
                    next_tokens: committed_tokens.clone(),
                    reuse_last_dsa_sel: false,
                })?;
            }
            ctx.engine.forward_mtp(
                &mut ctx.slots[slot_idx],
                ctx.sc,
                verify_start,
                &committed_tokens,
                prev_h,
                false,
            )?;
        }
        return Ok(None);
    }

    let k_drafts = plan.draft_toks.len();
    let verify_m = 1 + k_drafts;
    let mut verify_in = Vec::with_capacity(verify_m);
    verify_in.push(req.cur_tok);
    verify_in.extend_from_slice(&plan.draft_toks);
    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::DecodeOrVerify {
            slot_idx,
            tok_ids: verify_in.clone(),
            record_snap: k_drafts > 0,
            use_graph: ctx.graphs_on,
            want_taps,
            prev_raw_tokens: req.prev_raw_tokens.clone(),
        })?;
    }
    let taps_req = if want_taps {
        ctx.drafter_bundle.as_ref().map(|(d, dw, _)| TapRequest {
            layer_ids: &d.weights.cfg.tap_layer_ids,
            dst_ptr: dp(&dw.taps_bf16),
        })
    } else {
        None
    };
    let t_step = std::time::Instant::now();
    let replayed = ctx.engine.forward_decode_or_verify(
        &mut ctx.slots[slot_idx],
        ctx.sc,
        &verify_in,
        k_drafts > 0,
        ctx.graphs_on,
        taps_req,
    )?;
    if replayed {
        metrics::add(&metrics::GRAPH_REPLAYS, 1);
    }

    if verify_m == 1 {
        let masks1 = if !plan.verify_masks.is_empty() {
            Some(vec![plan.verify_masks[0].clone()])
        } else {
            req.schema_tr.as_ref().map(|st| vec![st.allowed_bitset().map(|a| (*a).clone())])
        };
        let ban1: Vec<(i32, u32)> = if !crate::request_opts::eos_stop_allowed(
            req.generated,
            req.job.min_tokens,
            req.job.ignore_eos,
        ) {
            req.job.eos_ids.iter().map(|&id| (0i32, id)).collect()
        } else {
            Vec::new()
        };
        let mut r1 = prepare_and_gather_candidates(
            ctx,
            false,
            1,
            masks1.as_deref(),
            &ban1,
            &[&req.job.sample],
        )?;
        let pre_pen1 = if req.job.logprobs.is_some() { r1[0].clone() } else { Vec::new() };
        Glm53Engine::apply_penalties_sparse(&mut r1[0], Some(&req.token_counts), &[], &req.job.sample);
        let dist = build_target_dist(&r1[0], &req.job.sample);
        let raw_t = sample_from_dist(&dist, req.rng.next_f32());
        req.prev_raw_tokens = vec![raw_t];
        req.cur_tok = crate::think_budget::filter_tok(&mut req.tb, raw_t);
        let tok_lp = if let Some(top_n) = req.job.logprobs {
            let probe = vec![req.cur_tok as i32];
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::LogSoftmaxStats {
                    is_mtp: false,
                    rows: 1,
                    probe_ids: probe.clone(),
                })?;
            }
            let st = ctx
                .engine
                .gather_log_softmax_stats(ctx.sc, dp(&ctx.sc.logits_local), 1, &probe)?;
            Some(Glm53Engine::build_exact_logprob(
                st[0].0,
                st[0].1,
                &pre_pen1,
                &r1[0],
                Some(&req.token_counts),
                &req.job.sample,
                req.cur_tok,
                top_n as usize,
            ))
        } else {
            None
        };

        if let Some((d, dw, dslots)) = ctx.drafter_bundle.as_mut() {
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::DrafterInject {
                    slot_idx,
                    pos_start: verify_start,
                    tap_row_off: 0,
                    m: 1,
                })?;
            }
            if verify_start + 1 > dslots[slot_idx].hd_committed_pos {
                d.commit_hidraft_page_scores(dw, &mut dslots[slot_idx], ctx.sc, &[0], verify_start + 1)?;
            }
            d.inject_ctx(dw, &mut dslots[slot_idx], &ctx.engine.xport, verify_start, 1)?;
        }
        if ctx.mtp_on && ctx.engine.weights.mtp.is_some() {
            let prev_h = dp(&ctx.sc.h_prev);
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::MtpForward {
                    slot_idx,
                    pos_start: verify_start,
                    next_tokens: vec![req.cur_tok],
                    reuse_last_dsa_sel: true,
                })?;
            }
            ctx.engine.forward_mtp(
                &mut ctx.slots[slot_idx],
                ctx.sc,
                verify_start,
                &[req.cur_tok],
                prev_h,
                true,
            )?;
        }
        let plain_ms = t_step.elapsed().as_secs_f64() * 1e3;
        if req.reprobe.phase == crate::mtp_reprobe::Phase::Off
            && req.reprobe.observe_plain(plain_ms, ctx.reprobe_cfg)
                == crate::mtp_reprobe::PlainVerdict::ProbeDue
        {
            req.reprobe.armed_for_probe();
        }
        if let Some(cs) = req.copy_span.as_mut() {
            cs.commit_follow(&[req.cur_tok]);
        }
        return Ok(req.emit_tok_lp(req.cur_tok, tok_lp));
    }

    let row_masks_opt = (!plan.verify_masks.is_empty()).then_some(plan.verify_masks.as_slice());
    let mut ban_multi = Vec::new();
    for j in 0..verify_m {
        if !crate::request_opts::eos_stop_allowed(
            req.generated + j,
            req.job.min_tokens,
            req.job.ignore_eos,
        ) {
            for &eid in &req.job.eos_ids {
                ban_multi.push((j as i32, eid));
            }
        }
    }
    let cfgs_multi = vec![&req.job.sample; verify_m];
    let target_rows = prepare_and_gather_candidates(
        ctx,
        false,
        verify_m,
        row_masks_opt,
        &ban_multi,
        &cfgs_multi,
    )?;
    let pre_pen_rows = if req.job.logprobs.is_some() {
        target_rows.clone()
    } else {
        Vec::new()
    };
    if let (Some(lg), Some(cap)) = (ctx.litetree_logger.as_mut(), plan.litetree_capture.as_ref()) {
        let lin_pars: Vec<i32> = (0..verify_m).map(|i| i as i32 - 1).collect();
        let _ = lg.log_step(
            cap,
            verify_start as u64,
            req.job.sample.temperature,
            req.job.sample.top_p,
            &verify_in,
            &lin_pars,
            &target_rows,
        );
    }
    let outcome = verify_leviathan_rows(
        target_rows,
        &plan.draft_toks,
        &plan.draft_qdists,
        &req.job.sample,
        Some(&req.token_counts),
        &mut req.rng,
    );
    let acc = outcome.accepted_drafts;
    let kept = acc + 1;

    // ST-SAMP-006: Collect full-vocab LSE + logprobs across all accepted/resampled columns BEFORE Rollback!
    let emitted_lps: Option<Vec<crate::request_opts::TokenLogprob>> = if let Some(top_n) = req.job.logprobs {
        let mut probe_ids = vec![-1i32; verify_m];
        let mut filtered_emitted = Vec::with_capacity(outcome.emitted.len());
        let mut sim_tb = req.tb.clone();
        for (ei, &raw_t) in outcome.emitted.iter().enumerate() {
            let ft = crate::think_budget::filter_tok(&mut sim_tb, raw_t);
            filtered_emitted.push(ft);
            if ei < verify_m {
                probe_ids[ei] = ft as i32;
            }
        }
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::LogSoftmaxStats {
                is_mtp: false,
                rows: verify_m,
                probe_ids: probe_ids.clone(),
            })?;
        }
        let stats = ctx
            .engine
            .gather_log_softmax_stats(ctx.sc, dp(&ctx.sc.logits_local), verify_m, &probe_ids)?;
        let mut lps = Vec::with_capacity(filtered_emitted.len());
        for (ei, &ft) in filtered_emitted.iter().enumerate() {
            let mut post_pen = pre_pen_rows[ei].clone();
            Glm53Engine::apply_penalties_sparse(
                &mut post_pen,
                Some(&req.token_counts),
                &filtered_emitted[..ei],
                &req.job.sample,
            );
            let mut step_counts = req.token_counts.clone();
            for &prev in &filtered_emitted[..ei] {
                *step_counts.entry(prev).or_insert(0) += 1;
            }
            lps.push(Glm53Engine::build_exact_logprob(
                stats[ei].0,
                stats[ei].1,
                &pre_pen_rows[ei],
                &post_pen,
                Some(&step_counts),
                &req.job.sample,
                ft,
                top_n as usize,
            ));
        }
        Some(lps)
    } else {
        None
    };

    if plan.used_copy_span {
        metrics::add(&metrics::COPYSPAN_ROUNDS, 1);
        metrics::add(&metrics::COPYSPAN_DRAFTED, k_drafts as u64);
        metrics::add(&metrics::COPYSPAN_ACCEPTED, acc as u64);
    } else {
        metrics::add(&metrics::SPEC_ROUNDS, 1);
        metrics::add(&metrics::SPEC_DRAFTED, k_drafts as u64);
        metrics::add(&metrics::SPEC_ACCEPTED, acc as u64);
        if let Some(mgr) = ctx.engine.weights.moe_tier.as_ref() {
            mgr.observe_spec_round(acc, k_drafts);
        }
        let round_ms = (t_step.elapsed().as_secs_f32() * 1e3).clamp(1.0, 500.0);
        req.ema_round_tok = 0.85 * req.ema_round_tok + 0.15 * (kept as f32);
        req.ema_round_ms = 0.85 * req.ema_round_ms + 0.15 * round_ms;
        req.switcher.observe(plan.used_mtp_round, kept, 1.25, 1.0);
        if !plan.draft_q_sel_probs.is_empty() {
            let mut pred_acc = 0.0f32;
            let mut surv = 1.0f32;
            for &qp in &plan.draft_q_sel_probs {
                surv *= qp;
                pred_acc += surv;
            }
            let obs_ratio = ((acc as f32) / pred_acc.max(0.25)).clamp(0.25, 1.35);
            req.ema_draft_cal = 0.85 * req.ema_draft_cal + 0.15 * obs_ratio;
            let n_obs = (acc + 1).min(plan.draft_q_sel_probs.len()).min(16);
            for j in 0..n_obs {
                let hit = if j < acc { 1.0f32 } else { 0.0f32 };
                let rj = (hit / plan.draft_q_sel_probs[j].max(0.10)).clamp(0.25, 1.35);
                req.ema_draft_cal_j[j] = 0.85 * req.ema_draft_cal_j[j] + 0.15 * rj;
            }
        }
    }

    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::Rollback {
            slot_idx,
            verify_start,
            verify_m,
            accepted_drafts: acc,
        })?;
    }
    ctx.engine
        .rollback_after_verify(&mut ctx.slots[slot_idx], ctx.sc, verify_start, verify_m, acc)?;

    if let Some((d, dw, dslots)) = ctx.drafter_bundle.as_mut() {
        let lin_cols: Vec<usize> = (0..=acc).collect();
        d.commit_hidraft_page_scores(dw, &mut dslots[slot_idx], ctx.sc, &lin_cols, verify_start + acc + 1)?;
        let inj_m = kept.min(DRAFTER_MAX_INJECT);
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::DrafterInject {
                slot_idx,
                pos_start: verify_start,
                tap_row_off: 0,
                m: inj_m,
            })?;
        }
        d.inject_ctx(dw, &mut dslots[slot_idx], &ctx.engine.xport, verify_start, inj_m)?;
    }

    req.prev_raw_tokens = outcome.emitted.clone();
    let mut finished = None;
    let mut committed_tokens = Vec::with_capacity(outcome.emitted.len());
    for (ei, raw_t) in outcome.emitted.into_iter().enumerate() {
        let tok_out = crate::think_budget::filter_tok(&mut req.tb, raw_t);
        if ei < acc && tok_out != raw_t {
            req.state_synced_for_prefix = false;
        }
        committed_tokens.push(tok_out);
        req.cur_tok = tok_out;
        let lp = emitted_lps.as_ref().and_then(|v| v.get(ei).cloned());
        if let Some(end) = req.emit_tok_lp(tok_out, lp) {
            if ei + 1 < kept {
                req.state_synced_for_prefix = false;
            }
            finished = Some(end);
            break;
        }
    }
    if let Some(cs) = req.copy_span.as_mut() {
        if plan.copy_prop.is_some() {
            cs.commit(plan.copy_prop.as_ref(), acc, &committed_tokens);
        } else {
            cs.commit_follow(&committed_tokens);
            if !plan.used_copy_span {
                cs.note_neural_round(committed_tokens.len());
            }
        }
    }
    if let Some(end) = finished {
        return Ok(Some(end));
    }

    if ctx.mtp_on && ctx.engine.weights.mtp.is_some() {
        let prev_h = dp(&ctx.sc.h_prev);
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::MtpForward {
                slot_idx,
                pos_start: verify_start,
                next_tokens: committed_tokens.clone(),
                reuse_last_dsa_sel: kept == verify_m,
            })?;
        }
        ctx.engine.forward_mtp(
            &mut ctx.slots[slot_idx],
            ctx.sc,
            verify_start,
            &committed_tokens,
            prev_h,
            kept == verify_m,
        )?;
    }
    Ok(None)
}

/// Wave 7B-2 / 32-Lane Speculative Batch Budget (`B = 2..=32`, micro-batched cleanly into `<= MAX_VERIFY_GLM53` groups).
#[inline]
pub(super) fn batch_k_cap(b_cnt: usize, batch_spec_on: bool) -> usize {
    if !batch_spec_on || b_cnt == 0 {
        0
    } else {
        match b_cnt {
            2 => 4,
            3..=4 => 3,
            5..=8 => (MAX_VERIFY_GLM53 / b_cnt).saturating_sub(1).min(2),
            9..=16 => (MAX_VERIFY_GLM53 / b_cnt).saturating_sub(1),
            17..=32 => 1,
            _ => 0,
        }
    }
}

/// Returns `Vec<(active_vec_idx, EndReason)>` for every slot that reached completion in this step.
fn step_decode_batch(
    ctx: &mut WorkerCtx<'_>,
    active: &mut [ActiveReq],
    dec_indices: &[usize],
) -> Result<Vec<(usize, EndReason)>> {
    let b_cnt = dec_indices.len();
    let mut finished_out: Vec<(usize, EndReason)> = Vec::new();
    let batch_spec_on = crate::opts::lookup("glm53-batch-spec")
        .and_then(crate::opts::get)
        .map(|v| crate::opts::is_on_value(&v))
        .unwrap_or(true)
        && ctx.tier.arm_meter.should_spec(b_cnt);
    let neural_max_b: usize = crate::opts::lookup("glm53-batch-neural-max-b")
        .and_then(crate::opts::get)
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let k_cap = batch_k_cap(b_cnt, batch_spec_on);
    let allow_neural = batch_spec_on && b_cnt <= neural_max_b && k_cap >= 2;
    let want_taps = ctx.drafter_bundle.is_some();
    let t_arm = std::time::Instant::now();

    let mut live_indices: Vec<usize> = Vec::with_capacity(b_cnt);
    let mut plans: Vec<DraftPlan> = Vec::with_capacity(b_cnt);
    let mut steps: Vec<BatchSlotStep> = Vec::with_capacity(b_cnt);
    let mut verify_starts: Vec<usize> = Vec::with_capacity(b_cnt);

    for &ai in dec_indices {
        let req = &mut active[ai];
        let slot_idx = req.slot_idx;
        let rem_new = req.job.max_new_tokens.saturating_sub(req.generated);
        if rem_new == 0 || ctx.slots[slot_idx].seq_len + 1 >= ctx.slots[slot_idx].max_seq_len {
            finished_out.push((ai, EndReason::Length));
            continue;
        }
        let plan = build_draft_plan(ctx, req, k_cap, allow_neural, false, false)?;
        let k_drafts = plan.draft_toks.len();
        let mut v_in = Vec::with_capacity(1 + k_drafts);
        v_in.push(req.cur_tok);
        v_in.extend_from_slice(&plan.draft_toks);
        verify_starts.push(ctx.slots[slot_idx].seq_len);
        steps.push(BatchSlotStep {
            slot_idx,
            tok_ids: v_in,
            record_snap: k_drafts > 0,
        });
        plans.push(plan);
        live_indices.push(ai);
    }

    if steps.is_empty() {
        return Ok(finished_out);
    }

    // Partition into `sum <= MAX_VERIFY_GLM53 (32)` micro-batches so full 32-lane concurrency
    // works even when all 32 slots propose speculative tokens (`m_tot > 32`)!
    let mut c0 = 0usize;
    let mut delivered_total = 0usize;
    while c0 < steps.len() {
        let mut c1 = c0;
        let mut acc_m = 0usize;
        while c1 < steps.len() {
            let sm = steps[c1].tok_ids.len();
            if c1 > c0 && acc_m + sm > MAX_VERIFY_GLM53 {
                break;
            }
            acc_m += sm;
            c1 += 1;
        }
        let gen_before: usize = live_indices[c0..c1].iter().map(|&ai| active[ai].generated).sum();
        let sub_done = run_decode_batch_micro(
            ctx,
            active,
            &live_indices[c0..c1],
            &plans[c0..c1],
            &steps[c0..c1],
            &verify_starts[c0..c1],
            want_taps,
        )?;
        let gen_after: usize = live_indices[c0..c1].iter().map(|&ai| active[ai].generated).sum();
        delivered_total += gen_after.saturating_sub(gen_before);
        finished_out.extend(sub_done);
        c0 = c1;
    }
    let ran_spec = plans.iter().any(|p| !p.draft_toks.is_empty());
    ctx.tier.arm_meter.observe(
        b_cnt,
        ran_spec,
        delivered_total,
        t_arm.elapsed().as_secs_f32() * 1e3,
    );
    Ok(finished_out)
}

fn run_decode_batch_micro(
    ctx: &mut WorkerCtx<'_>,
    active: &mut [ActiveReq],
    live_indices: &[usize],
    plans: &[DraftPlan],
    steps: &[BatchSlotStep],
    verify_starts: &[usize],
    want_taps: bool,
) -> Result<Vec<(usize, EndReason)>> {
    let mut finished_out: Vec<(usize, EndReason)> = Vec::new();
    let m_tot: usize = steps.iter().map(|s| s.tok_ids.len()).sum();
    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::DecodeBatch {
            steps: steps.to_vec(),
            want_taps,
        })?;
    }
    let taps_req = if want_taps {
        ctx.drafter_bundle.as_ref().map(|(d, dw, _)| TapRequest {
            layer_ids: &d.weights.cfg.tap_layer_ids,
            dst_ptr: dp(&dw.taps_bf16),
        })
    } else {
        None
    };

    let t_step = std::time::Instant::now();
    let (row_ranges, replayed) = ctx
        .engine
        .forward_decode_batch(ctx.slots, ctx.sc, steps, taps_req)?;
    if replayed {
        metrics::add(&metrics::GRAPH_REPLAYS, 1);
    }

    // Build per-row schema bitmasks (including multi-column `GaaD` masks!), P7.2 EOS bans, and sampling cfgs.
    let mut row_masks: Vec<Option<Vec<u32>>> = vec![None; m_tot];
    let mut any_schema = false;
    let mut unmasked_slots: Vec<usize> = Vec::new();
    for (bi, &ai) in live_indices.iter().enumerate() {
        let (row_off, verify_m) = row_ranges[bi];
        if !plans[bi].verify_masks.is_empty() {
            for (j, m_opt) in plans[bi].verify_masks.iter().take(verify_m).enumerate() {
                if m_opt.is_some() {
                    row_masks[row_off + j] = m_opt.clone();
                    any_schema = true;
                }
            }
        } else if verify_m == 1 && active[ai].schema_tr.is_some() {
            unmasked_slots.push(bi);
        }
    }
    if !unmasked_slots.is_empty() {
        let srefs: Vec<Option<&crate::json_schema::SchemaTracker>> = unmasked_slots
            .iter()
            .map(|&bi| active[live_indices[bi]].schema_tr.as_ref())
            .collect();
        let sbits = crate::json_schema::collect_bitsets_parallel(&srefs);
        for (&bi, bits_opt) in unmasked_slots.iter().zip(sbits.into_iter()) {
            if let Some(bits) = bits_opt {
                row_masks[row_ranges[bi].0] = Some((*bits).clone());
                any_schema = true;
            }
        }
    }

    let mut ban_pairs: Vec<(i32, u32)> = Vec::new();
    let mut row_cfgs: Vec<&crate::glm53::model::RowSampleCfg> = Vec::with_capacity(m_tot);
    for (bi, &ai) in live_indices.iter().enumerate() {
        let (row_off, verify_m) = row_ranges[bi];
        let req = &active[ai];
        for j in 0..verify_m {
            row_cfgs.push(&req.job.sample);
            if !crate::request_opts::eos_stop_allowed(
                req.generated + j,
                req.job.min_tokens,
                req.job.ignore_eos,
            ) {
                for &eid in &req.job.eos_ids {
                    ban_pairs.push(((row_off + j) as i32, eid));
                }
            }
        }
    }

    let mut all_rows = prepare_and_gather_candidates(
        ctx,
        false,
        m_tot,
        any_schema.then_some(row_masks.as_slice()),
        &ban_pairs,
        &row_cfgs,
    )?;
    let step_ms = (t_step.elapsed().as_secs_f32() * 1e3).clamp(1.0, 1000.0);

    let mut rollback_items: Vec<BatchRollbackItem> = Vec::new();
    let mut inject_jobs: Vec<(usize, usize, usize, usize)> = Vec::new();
    // Resolve sampling/verification outcomes for ALL slots first, so ONE single batched `LogSoftmaxStats`
    // call covers both `verify_m == 1` AND `verify_m > 1` `logprobs` before `RollbackBatch` mutates state!
    enum BatchSlotResolved {
        Single {
            ft: u32,
            pre_pen: Vec<(f32, u32)>,
            post_pen: Vec<(f32, u32)>,
            lp_top_n: Option<usize>,
        },
        Spec {
            acc: usize,
            emitted_filtered: Vec<u32>,
            pre_pen_rows: Vec<Vec<(f32, u32)>>,
            lp_top_n: Option<usize>,
        },
    }
    let mut resolved: Vec<BatchSlotResolved> = Vec::with_capacity(live_indices.len());
    let mut any_batch_lp = false;
    let mut probe_ids = vec![-1i32; m_tot];

    for (bi, &ai) in live_indices.iter().enumerate() {
        let req = &mut active[ai];
        let (row_off, verify_m) = row_ranges[bi];
        let plan = &plans[bi];
        let lp_top_n = req.job.logprobs.map(|n| n as usize);
        if lp_top_n.is_some() {
            any_batch_lp = true;
        }
        if verify_m == 1 {
            let pre_pen = if lp_top_n.is_some() { all_rows[row_off].clone() } else { Vec::new() };
            let mut r0 = std::mem::take(&mut all_rows[row_off]);
            Glm53Engine::apply_penalties_sparse(&mut r0, Some(&req.token_counts), &[], &req.job.sample);
            let dist = build_target_dist(&r0, &req.job.sample);
            let raw_t = sample_from_dist(&dist, req.rng.next_f32());
            req.prev_raw_tokens = vec![raw_t];
            let ft = crate::think_budget::filter_tok(&mut req.tb, raw_t);
            if lp_top_n.is_some() {
                probe_ids[row_off] = ft as i32;
            }
            resolved.push(BatchSlotResolved::Single {
                ft,
                pre_pen,
                post_pen: r0,
                lp_top_n,
            });
        } else {
            let mut target_rows = Vec::with_capacity(verify_m);
            for j in 0..verify_m {
                target_rows.push(std::mem::take(&mut all_rows[row_off + j]));
            }
            let pre_pen_rows = if lp_top_n.is_some() { target_rows.clone() } else { Vec::new() };
            let outcome = verify_leviathan_rows(
                target_rows,
                &plan.draft_toks,
                &plan.draft_qdists,
                &req.job.sample,
                Some(&req.token_counts),
                &mut req.rng,
            );
            req.prev_raw_tokens = outcome.emitted.clone();
            let acc = outcome.accepted_drafts;
            let mut emitted_filtered = Vec::with_capacity(outcome.emitted.len());
            for (ei, &raw_t) in outcome.emitted.iter().enumerate() {
                let ft = crate::think_budget::filter_tok(&mut req.tb, raw_t);
                if ei < acc && ft != raw_t {
                    req.state_synced_for_prefix = false;
                }
                if lp_top_n.is_some() && ei < verify_m {
                    probe_ids[row_off + ei] = ft as i32;
                }
                emitted_filtered.push(ft);
            }
            resolved.push(BatchSlotResolved::Spec {
                acc,
                emitted_filtered,
                pre_pen_rows,
                lp_top_n,
            });
        }
    }

    let batch_lse_stats: Option<Vec<(f64, Option<f32>)>> = if any_batch_lp {
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::LogSoftmaxStats {
                is_mtp: false,
                rows: m_tot,
                probe_ids: probe_ids.clone(),
            })?;
        }
        Some(ctx.engine.gather_log_softmax_stats(
            ctx.sc,
            dp(&ctx.sc.logits_local),
            m_tot,
            &probe_ids,
        )?)
    } else {
        None
    };

    for (bi, res) in resolved.into_iter().enumerate() {
        let ai = live_indices[bi];
        let req = &mut active[ai];
        let slot_idx = req.slot_idx;
        let (row_off, verify_m) = row_ranges[bi];
        let verify_start = verify_starts[bi];
        let plan = &plans[bi];
        let k_drafts = plan.draft_toks.len();

        match res {
            BatchSlotResolved::Single {
                ft,
                pre_pen,
                post_pen,
                lp_top_n,
            } => {
                req.cur_tok = ft;
                let tok_lp = lp_top_n.map(|top_n| {
                    let (base_lse, probe_v) = batch_lse_stats.as_ref().unwrap()[row_off];
                    Glm53Engine::build_exact_logprob(
                        base_lse,
                        probe_v,
                        &pre_pen,
                        &post_pen,
                        Some(&req.token_counts),
                        &req.job.sample,
                        ft,
                        top_n,
                    )
                });
                if want_taps {
                    inject_jobs.push((slot_idx, verify_start, row_off, 1));
                }
                if let Some(cs) = req.copy_span.as_mut() {
                    cs.commit_follow(&[req.cur_tok]);
                }
                if let Some(end) = req.emit_tok_lp(req.cur_tok, tok_lp) {
                    finished_out.push((ai, end));
                }
            }
            BatchSlotResolved::Spec {
                acc,
                emitted_filtered,
                pre_pen_rows,
                lp_top_n,
            } => {
                let kept = acc + 1;
                if plan.used_copy_span {
                    metrics::add(&metrics::COPYSPAN_ROUNDS, 1);
                    metrics::add(&metrics::COPYSPAN_DRAFTED, k_drafts as u64);
                    metrics::add(&metrics::COPYSPAN_ACCEPTED, acc as u64);
                } else {
                    metrics::add(&metrics::SPEC_ROUNDS, 1);
                    metrics::add(&metrics::SPEC_DRAFTED, k_drafts as u64);
                    metrics::add(&metrics::SPEC_ACCEPTED, acc as u64);
                    if let Some(mgr) = ctx.engine.weights.moe_tier.as_ref() {
                        mgr.observe_spec_round(acc, k_drafts);
                    }
                    req.ema_round_tok = 0.85 * req.ema_round_tok + 0.15 * (kept as f32);
                    req.ema_round_ms = 0.85 * req.ema_round_ms + 0.15 * (step_ms / (live_indices.len() as f32));
                    if !plan.draft_q_sel_probs.is_empty() {
                        let mut pred_acc = 0.0f32;
                        let mut surv = 1.0f32;
                        for &qp in &plan.draft_q_sel_probs {
                            surv *= qp;
                            pred_acc += surv;
                        }
                        let obs_ratio = ((acc as f32) / pred_acc.max(0.25)).clamp(0.25, 1.35);
                        req.ema_draft_cal = 0.85 * req.ema_draft_cal + 0.15 * obs_ratio;
                        let n_obs = (acc + 1).min(plan.draft_q_sel_probs.len()).min(16);
                        for j in 0..n_obs {
                            let hit = if j < acc { 1.0f32 } else { 0.0f32 };
                            let rj = (hit / plan.draft_q_sel_probs[j].max(0.10)).clamp(0.25, 1.35);
                            req.ema_draft_cal_j[j] = 0.85 * req.ema_draft_cal_j[j] + 0.15 * rj;
                        }
                    }
                }

                rollback_items.push(BatchRollbackItem {
                    slot_idx,
                    row_off,
                    verify_start,
                    verify_m,
                    accepted_drafts: acc,
                    had_snap: true,
                });
                if want_taps {
                    inject_jobs.push((slot_idx, verify_start, row_off, kept.min(DRAFTER_MAX_INJECT)));
                }

                let mut ended = None;
                for (ei, &tok_out) in emitted_filtered.iter().enumerate() {
                    let lp = lp_top_n.map(|top_n| {
                        let (base_lse, probe_v) = batch_lse_stats.as_ref().unwrap()[row_off + ei];
                        let mut post_pen = pre_pen_rows[ei].clone();
                        Glm53Engine::apply_penalties_sparse(
                            &mut post_pen,
                            Some(&req.token_counts),
                            &[],
                            &req.job.sample,
                        );
                        Glm53Engine::build_exact_logprob(
                            base_lse,
                            probe_v,
                            &pre_pen_rows[ei],
                            &post_pen,
                            Some(&req.token_counts),
                            &req.job.sample,
                            tok_out,
                            top_n,
                        )
                    });
                    req.cur_tok = tok_out;
                    if let Some(end) = req.emit_tok_lp(tok_out, lp) {
                        if ei + 1 < kept {
                            req.state_synced_for_prefix = false;
                        }
                        ended = Some(end);
                        break;
                    }
                }
                if let Some(cs) = req.copy_span.as_mut() {
                    if plan.copy_prop.is_some() {
                        cs.commit(plan.copy_prop.as_ref(), acc, &emitted_filtered);
                    } else {
                        cs.commit_follow(&emitted_filtered);
                        if !plan.used_copy_span {
                            cs.note_neural_round(emitted_filtered.len());
                        }
                    }
                }
                if let Some(end) = ended {
                    finished_out.push((ai, end));
                }
            }
        }
    }

    let batch_items: Vec<crate::glm53::drafter::DrafterBatchInjectItem> = if ctx.drafter_bundle.is_some() {
        inject_jobs
            .into_iter()
            .map(|(slot_idx, pos_start, tap_row_off, m)| {
                crate::glm53::drafter::DrafterBatchInjectItem {
                    slot_idx,
                    pos_start,
                    tap_row_off,
                    m,
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    if !rollback_items.is_empty() && !batch_items.is_empty() {
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::CommitAndInjectBatch {
                rollback_items: rollback_items.clone(),
                inject_items: batch_items.clone(),
            })?;
        }
        ctx.engine.rollback_batch(ctx.slots, ctx.sc, &rollback_items)?;
        if let Some((d, dw, dslots)) = ctx.drafter_bundle.as_mut() {
            d.inject_ctx_batch(dw, dslots, &ctx.engine.xport, &batch_items)?;
        }
    } else {
        if !rollback_items.is_empty() {
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::RollbackBatch {
                    items: rollback_items.clone(),
                })?;
            }
            ctx.engine.rollback_batch(ctx.slots, ctx.sc, &rollback_items)?;
        }
        if !batch_items.is_empty() {
            if let Some((d, dw, dslots)) = ctx.drafter_bundle.as_mut() {
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::DrafterInjectBatch {
                        items: batch_items.clone(),
                    })?;
                }
                d.inject_ctx_batch(dw, dslots, &ctx.engine.xport, &batch_items)?;
            }
        }
    }

    Ok(finished_out)
}

/// Fail-fast TP cluster watchdog for `glm53`: if any Velo-Fabric RDMA context has aborted OR
/// any TP worker control socket has disconnected (`Broken pipe` / `EOF`), fail every in-flight
/// & queued request immediately, mark `SERVING = 0`, and return `true` so the GPU worker exits
/// cleanly (flipping `/health` to `dead` and shutting down surviving TP peers).
fn fail_all_on_xport_abort(
    ctx: &mut WorkerCtx<'_>,
    active: &mut Vec<ActiveReq>,
    pending: &mut VecDeque<(Job, std::time::Instant)>,
    slot_busy: &mut [bool],
    slot_toks: &mut [(Vec<u32>, u64)],
) -> bool {
    let ab = ctx.engine.xport.abort_code();
    let dead_peer = ctx.tp_coord.as_mut().and_then(|c| c.check_peers_alive());
    if ab == 0 && dead_peer.is_none() {
        return false;
    }
    let msg = if ab != 0 {
        format!(
            "glm53 TP rank {}: FATAL Velo-Fabric transport abort (code {ab:#x}) — failing all requests and shutting down worker",
            ctx.engine.xport.rank
        )
    } else {
        format!(
            "glm53 TP rank {}: FATAL TP peer rank {} disconnected — failing all requests and shutting down worker",
            ctx.engine.xport.rank,
            dead_peer.unwrap_or(0)
        )
    };
    crate::boot_report::error(&msg);
    metrics::set(&metrics::SERVING, 0);
    for req in active.drain(..) {
        let sid = req.slot_idx;
        if sid < slot_busy.len() {
            slot_busy[sid] = false;
        }
        if sid < slot_toks.len() {
            slot_toks[sid].0.clear();
        }
        let _ = req.job.tx.send(WorkerEvent::Error(msg.clone()));
        finalize_req(ctx, req, None);
    }
    while let Some((job, _)) = pending.pop_front() {
        let _ = job.tx.send(WorkerEvent::Error(msg.clone()));
    }
    true
}

pub(super) fn run_continuous_scheduler(ctx: &mut WorkerCtx<'_>, job_rx: &mut mpsc::UnboundedReceiver<Job>) {
    let mut pending: VecDeque<(Job, std::time::Instant)> = VecDeque::new();
    let mut active: Vec<ActiveReq> = Vec::new();
    let mut slot_busy: Vec<bool> = vec![false; ctx.max_batch];
    let mut slot_toks: Vec<(Vec<u32>, u64)> = (0..ctx.max_batch).map(|_| (Vec::new(), 0u64)).collect();
    let mut slot_last_used: Vec<u64> = vec![0u64; ctx.max_batch];
    let mut vmm_clock: u64 = 0;
    let mut idle_since: Option<std::time::Instant> = None;
    let mut parked = false;
    let mut pending_turn: Option<PendingTurnResume> = None;

    let precapture_on = ctx.graphs_on
        && crate::opts::lookup("graph-precapture")
            .and_then(crate::opts::get)
            .map_or(true, |v| crate::opts::is_on_value(&v));
    if precapture_on && !ctx.slots.is_empty() {
        let t_pre = std::time::Instant::now();
        if let Err(e) = (|| -> Result<()> {
            let want_vmm_pages = if ctx.vmm_pool.is_some_and(|p| p.is_lazy()) {
                32.min(ctx.max_seq_len)
            } else {
                0
            };
            let want_taps = ctx.drafter_bundle.is_some();
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::PrecaptureGraphs {
                    slot_idx: 0,
                    mtp_on: ctx.mtp_on,
                    want_taps,
                    want_vmm_pages,
                })?;
            }
            if want_vmm_pages > 0 {
                if let Some(pool) = ctx.vmm_pool {
                    pool.ensure(0, want_vmm_pages)?;
                }
            }
            let taps_req = ctx.drafter_bundle.as_ref().map(|(d, dw, _)| TapRequest {
                layer_ids: &d.weights.cfg.tap_layer_ids,
                dst_ptr: dp(&dw.taps_bf16),
            });
            ctx.engine.precapture_decode_graphs(
                &mut ctx.slots[0],
                ctx.sc,
                ctx.mtp_on,
                taps_req,
            )?;
            if want_vmm_pages > 0 {
                if let Some(pool) = ctx.vmm_pool {
                    let _ = pool.truncate(0, 0, ctx.engine.kernels.stream)?;
                }
            }
            Ok(())
        })() {
            crate::boot_report::warn(&format!("glm53 boot graph precapture skipped: {e:#}"));
        } else {
            crate::boot_report::notice(&format!(
                "glm53: boot-precaptured decode/verify{} graphs in {:.2}s",
                if ctx.mtp_on { "+MTP" } else { "" },
                t_pre.elapsed().as_secs_f64()
            ));
        }
    }

    // Finalize any remaining packed requests when `--prefill-pack` coalesces multiple short prompts
    fn step_prefill_packed(
        ctx: &mut WorkerCtx<'_>,
        active: &mut [ActiveReq],
        pack_indices: &[usize],
        slot_toks: &mut [(Vec<u32>, u64)],
    ) -> Result<Vec<(usize, EndReason)>> {
        let vmm_lazy = ctx.vmm_pool.is_some_and(|p| p.is_lazy());
        for &ai in pack_indices {
            let sid = active[ai].slot_idx;
            active[ai].prefill_started = true;
            active[ai].p0 = 0;
            active[ai].cur_prefill = active[ai].job.prompt_ids.len();
            active[ai].bulk_end = active[ai].job.prompt_ids.len();
            active[ai].split_last_tok = false;
            crate::metrics::record_prompt_tokens_cached(0);
            let _ = active[ai].job.tx.send(WorkerEvent::Admitted(0));
            if vmm_lazy {
                let pool = ctx.vmm_pool.unwrap();
                let want_rows = (active[ai].job.prompt_ids.len() + 32).min(ctx.max_seq_len);
                let cur_pages = pool.mapped_rows(sid);
                if cur_pages < want_rows {
                    let st = ctx.engine.kernels.stream;
                    pool.truncate(sid, 0, st)?;
                }
                pool.ensure(sid, want_rows)?;
            }
            slot_toks[sid].0.clear();
            ctx.slots[sid].reset(ctx.engine.kernels, &ctx.engine.weights.shard)?;
            if let Some((_, _, dslots)) = ctx.drafter_bundle.as_mut() {
                dslots[sid].reset();
            }
        }
        let wanted_slots: Vec<usize> = pack_indices.iter().map(|&ai| active[ai].slot_idx).collect();
        let prompt_slices: Vec<&[u32]> = pack_indices
            .iter()
            .map(|&ai| active[ai].job.prompt_ids.as_slice())
            .collect();
        {
            let mut slot_opts: Vec<Option<&mut Glm53SequenceState>> = ctx.slots.iter_mut().map(Some).collect();
            let mut segs: Vec<(&mut Glm53SequenceState, &[u32])> = wanted_slots
                .iter()
                .zip(prompt_slices.iter())
                .map(|(&sid, &toks)| (slot_opts[sid].take().unwrap(), toks))
                .collect();
            ctx.engine.prefill_packed_segs(&mut segs, ctx.sc)?;
        }

        let k_segs = pack_indices.len();
        let masks: Vec<Option<Vec<u32>>> = pack_indices
            .iter()
            .map(|&ai| {
                active[ai]
                    .schema_tr
                    .as_ref()
                    .and_then(|st| st.allowed_bitset().map(|a| (*a).clone()))
            })
            .collect();
        let mut ban_rows: Vec<(i32, u32)> = Vec::new();
        for (ri, &ai) in pack_indices.iter().enumerate() {
            let req = &active[ai];
            if crate::request_opts::eos_stop_allowed(
                req.generated,
                req.job.min_tokens,
                req.job.ignore_eos,
            ) {
                for &eid in &req.job.eos_ids {
                    ban_rows.push((ri as i32, eid));
                }
            }
        }
        let cfgs: Vec<&crate::glm53::model::RowSampleCfg> = pack_indices
            .iter()
            .map(|&ai| &active[ai].job.sample)
            .collect();
        let mut rows = prepare_and_gather_candidates(
            ctx,
            false,
            k_segs,
            Some(&masks),
            &ban_rows,
            &cfgs,
        )?;
        let pre_pen_rows: Vec<Vec<(f32, u32)>> = pack_indices
            .iter()
            .enumerate()
            .map(|(ri, &ai)| {
                if active[ai].job.logprobs.is_some() {
                    rows[ri].clone()
                } else {
                    Vec::new()
                }
            })
            .collect();
        let mut toks_out = Vec::with_capacity(k_segs);
        let mut probe_rows: Vec<(usize, i32)> = Vec::new();
        for (ri, &ai) in pack_indices.iter().enumerate() {
            let req = &mut active[ai];
            Glm53Engine::apply_penalties_sparse(&mut rows[ri], Some(&req.token_counts), &[], &req.job.sample);
            let dist = build_target_dist(&rows[ri], &req.job.sample);
            let raw_first = sample_from_dist(&dist, req.rng.next_f32());
            req.prev_raw_tokens = vec![raw_first];
            req.cur_tok = crate::think_budget::filter_tok(&mut req.tb, raw_first);
            if req.job.logprobs.is_some() {
                probe_rows.push((ri, req.cur_tok as i32));
            }
            toks_out.push(req.cur_tok);
        }
        let mut lps: Vec<Option<crate::request_opts::TokenLogprob>> = vec![None; k_segs];
        if !probe_rows.is_empty() {
            let probes: Vec<i32> = (0..k_segs)
                .map(|ri| {
                    probe_rows
                        .iter()
                        .find(|&&(r, _)| r == ri)
                        .map_or(-1, |&(_, t)| t)
                })
                .collect();
            let stats = ctx.engine.gather_log_softmax_stats(
                ctx.sc,
                dp(&ctx.sc.logits_local),
                k_segs,
                &probes,
            )?;
            for (ri, &ai) in pack_indices.iter().enumerate() {
                if let Some(top_n) = active[ai].job.logprobs {
                    lps[ri] = Some(Glm53Engine::build_exact_logprob(
                        stats[ri].0,
                        stats[ri].1,
                        &pre_pen_rows[ri],
                        &rows[ri],
                        Some(&active[ai].token_counts),
                        &active[ai].job.sample,
                        toks_out[ri],
                        top_n as usize,
                    ));
                }
            }
        }
        let mut finished = Vec::new();
        for (ri, &ai) in pack_indices.iter().enumerate() {
            let req = &mut active[ai];
            let sid = req.slot_idx;
            if let Some(bg) = req.pending_copy.take() {
                req.copy_span = Some(bg.join());
            }
            if let Some(cs) = req.copy_span.as_mut() {
                cs.commit_follow(&[req.cur_tok]);
            }
            if let Some(end) = req.emit_tok_lp(req.cur_tok, lps[ri].clone()) {
                finished.push((ai, end));
            } else {
                req.phase = ReqPhase::Decode;
                if ctx.prefix_on {
                    save_prefix_checkpoint(ctx, sid, &req.job.prompt_ids, req.job.vl_digest);
                }
                let sl = ctx.slots[sid].seq_len.min(req.full_ctx.len());
                slot_toks[sid] = (req.full_ctx[..sl].to_vec(), req.job.vl_digest);
            }
        }
        Ok(finished)
    }

    let prefill_pack_on = crate::opts::lookup("prefill-pack")
        .and_then(crate::opts::get)
        .map_or(false, |v| crate::opts::is_on_value(&v));
    let can_try_pack = prefill_pack_on
        && ctx.tp_coord.is_none()
        && ctx.drafter_bundle.is_none()
        && !ctx.mtp_on
        && !ctx.vmm_pool.is_some_and(|p| p.is_lazy());

    'sched: loop {
        if fail_all_on_xport_abort(ctx, &mut active, &mut pending, &mut slot_busy, &mut slot_toks) {
            break;
        }
        crate::metrics::kv_publish((0..ctx.max_batch).map(|s| {
            let u = if slot_busy[s] { ctx.slots.get(s).map_or(0, |st| st.seq_len) } else { 0 };
            (u, 0)
        }));
        if active.is_empty() && pending.is_empty() {
            let mut last_probe = std::time::Instant::now();
            loop {
                match job_rx.try_recv() {
                    Ok(j) => {
                        pending.push_back((j, std::time::Instant::now()));
                        idle_since = None;
                        parked = false;
                        break;
                    }
                    Err(mpsc::error::TryRecvError::Disconnected) => break 'sched,
                    Err(mpsc::error::TryRecvError::Empty) => {
                        let worked = step_turn_resume_idle(
                            ctx,
                            &mut pending_turn,
                            &slot_busy,
                            &mut slot_toks,
                            &mut slot_last_used,
                            &mut vmm_clock,
                        );
                        if matches!(worked, Ok(true)) {
                            idle_since = Some(std::time::Instant::now());
                            parked = false;
                            continue;
                        }
                        if idle_since.is_none() {
                            idle_since = Some(std::time::Instant::now());
                        }
                        if !parked
                            && ctx.tier.idle_park_ms > 0
                            && idle_since
                                .is_some_and(|t| t.elapsed() >= std::time::Duration::from_millis(ctx.tier.idle_park_ms))
                        {
                            let _ = ctx.engine.kernels.sync();
                            crate::l2_pin::set_persisting_l2_phase(&ctx.engine.dev, false);
                            crate::uma_mem::trim(&ctx.engine.dev);
                            crate::uma_mem::trim_host();
                            if let Some(c) = ctx.tp_coord.as_mut() {
                                let _ = c.broadcast(&TpOp::Park);
                            }
                            parked = true;
                        }
                        if parked && ctx.tp_coord.is_none() && pending_turn.is_none() && !crate::turn_resume::accepting() {
                            match job_rx.blocking_recv() {
                                Some(j) => {
                                    pending.push_back((j, std::time::Instant::now()));
                                    idle_since = None;
                                    parked = false;
                                    break;
                                }
                                None => break 'sched,
                            }
                        }
                        if ctx.tp_coord.is_some()
                            && last_probe.elapsed() >= std::time::Duration::from_millis(250)
                        {
                            last_probe = std::time::Instant::now();
                            if fail_all_on_xport_abort(ctx, &mut active, &mut pending, &mut slot_busy, &mut slot_toks) {
                                break 'sched;
                            }
                        }
                        std::thread::sleep(std::time::Duration::from_millis(if parked { 20 } else { 5 }));
                    }
                }
            }
        }
        if !active.is_empty() || !pending.is_empty() {
            idle_since = None;
            parked = false;
        }
        while let Ok(j) = job_rx.try_recv() {
            pending.push_back((j, std::time::Instant::now()));
        }

        // Drop disconnected clients from `pending` and `active` immediately
        pending.retain(|(j, _)| !j.tx.is_closed());
        let mut dropped_i = active.len();
        while dropped_i > 0 {
            dropped_i -= 1;
            if active[dropped_i].job.tx.is_closed() {
                let req = active.remove(dropped_i);
                let sid = req.slot_idx;
                slot_busy[sid] = false;
                vmm_clock += 1;
                slot_last_used[sid] = vmm_clock;
                let sl = ctx.slots[sid].seq_len.min(req.full_ctx.len());
                slot_toks[sid] = (req.full_ctx[..sl].to_vec(), req.job.vl_digest);
                finalize_req(ctx, req, None);
            }
        }

        crate::thermal::pace();
        evict_prefix_if_pressure(ctx);

        // 1. Conversation/Prefix Affinity (`--lane-reserve`) + Kelly-Stall Admission into free slots up to `ctx.max_batch`
        while !pending.is_empty() && active.len() < ctx.max_batch {
            let (pick, opt_slot) = if !ctx.tier.lane_cfg.reserve.is_zero() {
                ctx.tier.pick_admission_and_slot(
                    &pending,
                    &slot_busy,
                    &slot_toks,
                    &slot_last_used,
                    ctx.max_batch,
                    ctx.prefix_on,
                )
            } else {
                let pol = crate::kelly_sched::sched_policy();
                let now = std::time::Instant::now();
                let kelly_pick = crate::kelly_sched::pick_admission_idx(pending.len(), pol, now, |idx| {
                    let (jb, arrived) = &pending[idx];
                    (jb.prompt_ids.len() + jb.max_new_tokens, *arrived)
                })
                .unwrap_or(0);
                // Preserve warm-prefix affinity when `prefix_on` finds a >= 64 tok LCP match on a free slot.
                let free_s = if ctx.prefix_on {
                    let jb = &pending[kelly_pick].0;
                    (0..ctx.max_batch)
                        .filter(|&s| !slot_busy[s] && slot_toks[s].1 == jb.vl_digest && !slot_toks[s].0.is_empty())
                        .filter_map(|s| {
                            let lcp = slot_toks[s]
                                .0
                                .iter()
                                .zip(jb.prompt_ids.iter())
                                .take_while(|(a, b)| a == b)
                                .count()
                                .min(jb.prompt_ids.len().saturating_sub(1));
                            (lcp >= 64).then_some((lcp, s))
                        })
                        .max_by_key(|&(lcp, _)| lcp)
                        .map(|(_, s)| s)
                        .or_else(|| (0..ctx.max_batch).filter(|&s| !slot_busy[s]).min_by_key(|&s| slot_last_used[s]))
                } else {
                    (0..ctx.max_batch).filter(|&s| !slot_busy[s]).min_by_key(|&s| slot_last_used[s])
                };
                (kelly_pick, free_s)
            };
            if pending[pick].0.tx.is_closed() {
                pending.remove(pick);
                continue;
            }
            let mut free_slot = match opt_slot {
                Some(s) => s,
                None => break,
            };
            match ensure_slot_allocated(ctx, free_slot) {
                Ok(true) => {}
                Ok(false) => {
                    // UMA headroom too tight to grow another new slot: fall back to the oldest
                    // already-allocated idle slot instead of starving pending requests in a spin loop!
                    match (0..ctx.slots.len())
                        .filter(|&s| !slot_busy[s])
                        .min_by_key(|&s| slot_last_used[s])
                    {
                        Some(reuse_slot) => free_slot = reuse_slot,
                        None => break,
                    }
                }
                Err(e) => {
                    crate::boot_report::warn(&format!("glm53 ensure_slot_allocated failed: {e:#}"));
                    if fail_all_on_xport_abort(ctx, &mut active, &mut pending, &mut slot_busy, &mut slot_toks) {
                        break 'sched;
                    }
                    match (0..ctx.slots.len())
                        .filter(|&s| !slot_busy[s])
                        .min_by_key(|&s| slot_last_used[s])
                    {
                        Some(reuse_slot) => free_slot = reuse_slot,
                        None => break,
                    }
                }
            }
            let (job, _) = pending.remove(pick).unwrap();
            match admit_job(ctx, free_slot, job) {
                Ok(req) => {
                    slot_busy[free_slot] = true;
                    vmm_clock += 1;
                    slot_last_used[free_slot] = vmm_clock;
                    active.push(req);
                }
                Err(e) => {
                    crate::boot_report::error(&format!("glm53 admit_job error: {e:#}"));
                    continue;
                }
            }
        }

        if active.is_empty() {
            continue;
        }

        // 2. Sarathi-Interleaved Prefill (or `--prefill-pack` multi-prompt short coalesce on TP=1)
        let n_decoding = active.iter().filter(|r| r.phase == ReqPhase::Decode).count();
        let mut packed_ran = false;
        if can_try_pack {
            let mut pack_indices = Vec::new();
            let mut pack_rows = 0usize;
            for (i, r) in active.iter().enumerate() {
                if r.phase == ReqPhase::Prefill
                    && !r.prefill_started
                    && r.vis_emb.is_none()
                    && !r.job.prompt_ids.is_empty()
                    && r.job.prompt_ids.len() <= MAX_M
                    && (!ctx.prefix_on
                        || ctx
                            .prefix_pool
                            .lookup_matching(
                                &r.job.prompt_ids,
                                r.job.prompt_ids.len().saturating_sub(1),
                                |&(_, dig, _, _)| dig == r.job.vl_digest,
                            )
                            .is_none())
                    && pack_rows + r.job.prompt_ids.len() <= MAX_M
                    && pack_indices.len() < MAX_VERIFY_GLM53
                {
                    pack_rows += r.job.prompt_ids.len();
                    pack_indices.push(i);
                }
            }
            if pack_indices.len() >= 2 {
                packed_ran = true;
                match step_prefill_packed(ctx, &mut active, &pack_indices, &mut slot_toks) {
                    Ok(done) => {
                        for &(ai, end) in done.iter().rev() {
                            let req = active.remove(ai);
                            let sid = req.slot_idx;
                            slot_busy[sid] = false;
                            vmm_clock += 1;
                            slot_last_used[sid] = vmm_clock;
                            let sl = ctx.slots[sid].seq_len.min(req.full_ctx.len());
                            slot_toks[sid] = (req.full_ctx[..sl].to_vec(), req.job.vl_digest);
                            finalize_req(ctx, req, Some(end));
                        }
                    }
                    Err(e) => {
                        let msg = format!("glm53 packed prefill error: {e:#}");
                        crate::boot_report::error(&msg);
                        for &ai in pack_indices.iter().rev() {
                            let req = active.remove(ai);
                            let sid = req.slot_idx;
                            slot_busy[sid] = false;
                            slot_toks[sid].0.clear();
                            let _ = req.job.tx.send(WorkerEvent::Error(msg.clone()));
                            finalize_req(ctx, req, None);
                        }
                    }
                }
                if !active.iter().any(|r| r.phase == ReqPhase::Decode) {
                    continue;
                }
            }
        }
        let pf_now = std::time::Instant::now();
        let pf_cands: Vec<(usize, usize, f64)> = active
            .iter()
            .enumerate()
            .filter_map(|(i, r)| {
                (r.phase == ReqPhase::Prefill).then(|| {
                    let rem = if !r.prefill_started {
                        r.job.prompt_ids.len()
                    } else {
                        r.bulk_end.saturating_sub(r.cur_prefill) + usize::from(r.split_last_tok)
                    };
                    (i, rem, pf_now.duration_since(r.admitted_at).as_secs_f64())
                })
            })
            .collect();
        let pf_pol = crate::kelly_sched::sched_policy();
        if let Some(pi) = (!packed_ran)
            .then(|| crate::kelly_sched::pick_prefill_lane(&pf_cands, pf_pol))
            .flatten()
        {
            let sid = active[pi].slot_idx;
            match step_prefill(ctx, &mut active[pi], n_decoding, &slot_busy, &mut slot_toks, &slot_last_used) {
                Ok(Some(end)) => {
                    let req = active.remove(pi);
                    slot_busy[sid] = false;
                    vmm_clock += 1;
                    slot_last_used[sid] = vmm_clock;
                    let sl = ctx.slots[sid].seq_len.min(req.full_ctx.len());
                    slot_toks[sid] = (req.full_ctx[..sl].to_vec(), req.job.vl_digest);
                    finalize_req(ctx, req, Some(end));
                }
                Ok(None) => {
                    let sl = ctx.slots[sid].seq_len.min(active[pi].full_ctx.len());
                    slot_toks[sid] = (active[pi].full_ctx[..sl].to_vec(), active[pi].job.vl_digest);
                }
                Err(e) => {
                    let msg = format!("glm53 prefill error: {e:#}");
                    crate::boot_report::error(&msg);
                    let req = active.remove(pi);
                    slot_busy[sid] = false;
                    slot_toks[sid].0.clear();
                    let _ = req.job.tx.send(WorkerEvent::Error(msg));
                    finalize_req(ctx, req, None);
                    if fail_all_on_xport_abort(ctx, &mut active, &mut pending, &mut slot_busy, &mut slot_toks) {
                        break;
                    }
                }
            }
            // If no slots are in Decode yet, continue prefilling right away without empty decode dispatch
            if !active.iter().any(|r| r.phase == ReqPhase::Decode) {
                continue;
            }
        }

        // 2b. Under `--kv-pool lazy`, ensure every decoding slot has private mapped headroom!
        if let Some(pool) = ctx.vmm_pool.filter(|p| p.is_lazy()) {
            let mut exhausted: Vec<usize> = Vec::new();
            let st = ctx.engine.kernels.stream;
            for (ai, r) in active.iter().enumerate() {
                if r.phase != ReqPhase::Decode {
                    continue;
                }
                let sid = r.slot_idx;
                let cur_len = ctx.slots[sid].seq_len;
                let headroom = if ctx.copy_prefill_on { ctx.copy_prefill_max_rows.max(32) } else { 32 };
                let want = (cur_len + headroom).min(ctx.max_seq_len);
                let need_grow = pool.mapped_rows(sid) < pool.extent_rows(want);
                let need_cow = pool.needs_privatize(sid, cur_len).unwrap_or(false);
                if need_grow || need_cow {
                    let need_pages = pool
                        .net_pages_needed(sid, want, cur_len)
                        .unwrap_or(0)
                        .max(pool.cow_pages_needed(sid, cur_len).unwrap_or(0));
                    match glm53_pick_vmm_victims(pool, &slot_busy, &slot_last_used, sid, None, need_pages) {
                        Ok(Some(victims)) => {
                            for &v in &victims {
                                slot_toks[v].0.clear();
                            }
                            if let Some(c) = ctx.tp_coord.as_mut() {
                                let _ = c.broadcast(&TpOp::VmmPrepare {
                                    slot_idx: sid,
                                    keep: cur_len,
                                    want,
                                    victims: victims.clone(),
                                });
                            }
                            let mut ok = true;
                            for &v in &victims {
                                if pool.truncate(v, 0, st).is_err() { ok = false; break; }
                                crate::kv_vmm::EVICTIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                            if ok && (pool.privatize_past(sid, cur_len, st).is_err() || pool.ensure(sid, want).is_err()) {
                                ok = false;
                            }
                            if !ok {
                                exhausted.push(ai);
                            }
                        }
                        _ => exhausted.push(ai),
                    }
                }
            }
            for &ai in exhausted.iter().rev() {
                let req = active.remove(ai);
                let sid = req.slot_idx;
                slot_busy[sid] = false;
                vmm_clock += 1;
                slot_last_used[sid] = vmm_clock;
                let sl = ctx.slots[sid].seq_len.min(req.full_ctx.len());
                slot_toks[sid] = (req.full_ctx[..sl].to_vec(), req.job.vl_digest);
                crate::kv_vmm::LENGTH_ENDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                finalize_req(ctx, req, Some(EndReason::Length));
            }
        }

        // 3. Decode Step across ALL active Decode slots (`B == 1`: CUDA-graphed; `B >= 2`: packed multi-slot batch!)
        let dec_indices: Vec<usize> = active
            .iter()
            .enumerate()
            .filter_map(|(i, r)| (r.phase == ReqPhase::Decode).then_some(i))
            .collect();
        if dec_indices.is_empty() {
            continue;
        }

        if dec_indices.len() == 1 {
            let ai = dec_indices[0];
            let sid = active[ai].slot_idx;
            match step_decode_single(ctx, &mut active[ai]) {
                Ok(Some(end)) => {
                    let req = active.remove(ai);
                    slot_busy[sid] = false;
                    vmm_clock += 1;
                    slot_last_used[sid] = vmm_clock;
                    let sl = ctx.slots[sid].seq_len.min(req.full_ctx.len());
                    slot_toks[sid] = (req.full_ctx[..sl].to_vec(), req.job.vl_digest);
                    finalize_req(ctx, req, Some(end));
                }
                Ok(None) => {}
                Err(e) => {
                    let msg = format!("glm53 decode error: {e:#}");
                    crate::boot_report::error(&msg);
                    let req = active.remove(ai);
                    slot_busy[sid] = false;
                    slot_toks[sid].0.clear();
                    let _ = req.job.tx.send(WorkerEvent::Error(msg));
                    finalize_req(ctx, req, None);
                    if fail_all_on_xport_abort(ctx, &mut active, &mut pending, &mut slot_busy, &mut slot_toks) {
                        break;
                    }
                }
            }
        } else {
            match step_decode_batch(ctx, &mut active, &dec_indices) {
                Ok(mut done_list) => {
                    // Remove in reverse index order so indices remain valid!
                    done_list.sort_by(|a, b| b.0.cmp(&a.0));
                    for (ai, end) in done_list {
                        let req = active.remove(ai);
                        let sid = req.slot_idx;
                        slot_busy[sid] = false;
                        vmm_clock += 1;
                        slot_last_used[sid] = vmm_clock;
                        let sl = ctx.slots[sid].seq_len.min(req.full_ctx.len());
                        slot_toks[sid] = (req.full_ctx[..sl].to_vec(), req.job.vl_digest);
                        finalize_req(ctx, req, Some(end));
                    }
                }
                Err(e) => {
                    let msg = format!("glm53 batch decode error: {e:#}");
                    crate::boot_report::error(&msg);
                    let mut rev = dec_indices;
                    rev.sort_by(|a, b| b.cmp(a));
                    for ai in rev {
                        let req = active.remove(ai);
                        let sid = req.slot_idx;
                        slot_busy[sid] = false;
                        slot_toks[sid].0.clear();
                        let _ = req.job.tx.send(WorkerEvent::Error(msg.clone()));
                        finalize_req(ctx, req, None);
                    }
                    if fail_all_on_xport_abort(ctx, &mut active, &mut pending, &mut slot_busy, &mut slot_toks) {
                        break;
                    }
                }
            }
        }
    }
}

fn restore_prefix_pool_entry_to_slot(
    ctx: &mut WorkerCtx<'_>,
    slot_idx: usize,
    idx: usize,
    plen: usize,
) -> Result<()> {
    ctx.prefix_pool.touch(idx);
    let mut raw_parts = ctx
        .prefix_pool
        .row_parts(idx, plen)
        .unwrap_or_else(|| vec![(idx, 0, plen)]);
    raw_parts.reverse();
    let tp_parts: Vec<(u64, usize, usize)> = raw_parts
        .iter()
        .map(|&(pi, lo, hi)| (ctx.prefix_pool.get(pi).unwrap().buf.0, lo, hi))
        .collect();
    let key = ctx.prefix_pool.get(idx).unwrap().buf.0;
    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::RestorePrefix {
            slot_idx,
            key,
            parts: tp_parts,
        })?;
    }
    for &(pi, lo, hi) in &raw_parts {
        let (_, _, psnap, _) = &ctx.prefix_pool.get(pi).unwrap().buf;
        ctx.slots[slot_idx].restore_mla_rows(&ctx.engine.dev, ctx.engine.kernels, psnap, lo, hi)?;
    }
    let (_, _, snap, dsnap) = &ctx.prefix_pool.get(idx).unwrap().buf;
    ctx.slots[slot_idx].restore_kda_only(&ctx.engine.dev, ctx.engine.kernels, snap)?;
    if let Some((_, _, dslots)) = ctx.drafter_bundle.as_mut() {
        if let Some(ds) = dsnap {
            dslots[slot_idx].restore_snapshot(&ctx.engine.dev, ctx.engine.kernels, ds)?;
        } else {
            dslots[slot_idx].ctx_len = plen;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_prefill_chunk_with_taps(
    ctx: &mut WorkerCtx<'_>,
    slot_idx: usize,
    tok_ids: &[u32],
    vis_emb: Option<&CudaSlice<u16>>,
    sub_pm: Option<&[i32]>,
    is_last: bool,
    want_taps: bool,
    cur: usize,
    keep_start: usize,
    prime_mtp: bool,
) -> Result<()> {
    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::PrefillChunk {
            slot_idx,
            tok_ids: tok_ids.to_vec(),
            vis_pos_map: sub_pm.map(|s| s.to_vec()),
            compute_last_logits: is_last,
            want_taps,
            prime_mtp,
        })?;
    }
    let taps_req = if want_taps {
        ctx.drafter_bundle.as_ref().map(|(d, dw, _)| TapRequest {
            layer_ids: &d.weights.cfg.tap_layer_ids,
            dst_ptr: dp(&dw.taps_bf16),
        })
    } else {
        None
    };
    ctx.engine.prefill_chunk(
        &mut ctx.slots[slot_idx],
        ctx.sc,
        tok_ids,
        vis_emb,
        sub_pm,
        is_last,
        taps_req,
        prime_mtp,
    )?;
    if want_taps {
        if let Some((d, dw, dslots)) = ctx.drafter_bundle.as_mut() {
            let skip_rows = keep_start.saturating_sub(cur);
            let inj_m = tok_ids.len() - skip_rows;
            let inj_pos = cur + skip_rows;
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::DrafterInject {
                    slot_idx,
                    pos_start: inj_pos,
                    tap_row_off: skip_rows,
                    m: inj_m,
                })?;
            }
            d.inject_ctx_slice(dw, &mut dslots[slot_idx], &ctx.engine.xport, inj_pos, skip_rows, inj_m)?;
        }
    }
    Ok(())
}

struct PendingTurnResume {
    slot_idx: usize,
    hint: Vec<u32>,
    pos: usize,
    posted_at: std::time::Instant,
    started: bool,
}

fn step_turn_resume_idle(
    ctx: &mut WorkerCtx<'_>,
    pending_turn: &mut Option<PendingTurnResume>,
    slot_busy: &[bool],
    slot_toks: &mut [(Vec<u32>, u64)],
    slot_last_used: &mut [u64],
    vmm_clock: &mut u64,
) -> Result<bool> {
    if ctx.tier.turn_nt == crate::turn_resume::NtMode::Off || !crate::turn_resume::accepting() {
        return Ok(false);
    }
    for (hint, posted_at) in crate::turn_resume::take() {
        if hint.len() < 128 || hint.len() + 32 > ctx.max_seq_len {
            continue;
        }
        if ctx.prefix_on && ctx.prefix_pool.contains(&hint) {
            crate::turn_resume::HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            continue;
        }
        let best_sl = (0..ctx.slots.len())
            .filter(|&s| !slot_busy[s] && slot_toks[s].1 == 0)
            .max_by_key(|&s| {
                slot_toks[s]
                    .0
                    .iter()
                    .zip(hint.iter())
                    .take_while(|(a, b)| a == b)
                    .count()
            });
        let Some(sl) = best_sl else {
            crate::turn_resume::HINT_NOLANE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            continue;
        };
        *pending_turn = Some(PendingTurnResume {
            slot_idx: sl,
            hint,
            pos: 0,
            posted_at,
            started: false,
        });
    }
    if ctx.tier.turn_nt != crate::turn_resume::NtMode::On {
        return Ok(false);
    }
    let Some(mut tj) = pending_turn.take() else {
        return Ok(false);
    };
    if !tj.started && tj.posted_at.elapsed() < std::time::Duration::from_millis(150) {
        *pending_turn = Some(tj);
        return Ok(false);
    }
    let sl = tj.slot_idx;
    if sl >= ctx.slots.len() || slot_busy[sl] {
        return Ok(false);
    }
    if !tj.started {
        let want_rows = (tj.hint.len() + 32).min(ctx.max_seq_len);
        if let Some(pool) = ctx.vmm_pool.filter(|p| p.is_lazy()) {
            let need = pool.net_pages_needed(sl, want_rows, 0)?;
            if pool.free_pages() < need {
                return Ok(false);
            }
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::VmmPrepare {
                    slot_idx: sl,
                    keep: 0,
                    want: want_rows,
                    victims: Vec::new(),
                })?;
            }
            let st = ctx.engine.kernels.stream;
            pool.privatize_past(sl, 0, st)?;
            pool.ensure(sl, want_rows)?;
        }
        slot_toks[sl].0.clear();
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::Reset { slot_idx: sl })?;
        }
        ctx.slots[sl].reset(ctx.engine.kernels, &ctx.engine.weights.shard)?;
        if let Some((_, _, dslots)) = ctx.drafter_bundle.as_mut() {
            dslots[sl].reset();
        }
        if ctx.prefix_on {
            if let Some((idx, plen)) = ctx.prefix_pool.lookup_matching(
                &tj.hint,
                tj.hint.len() - 1,
                |&(_, dig, _, _)| dig == 0,
            ) {
                restore_prefix_pool_entry_to_slot(ctx, sl, idx, plen)?;
                tj.pos = plen;
            }
        }
        tj.started = true;
        crate::turn_resume::BG_PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    if tj.pos < tj.hint.len() {
        let cur = tj.pos;
        let end = (cur + ATTN_SUB_M).min(tj.hint.len());
        let sub_ids = &tj.hint[cur..end];
        let keep_start = ctx.drafter_bundle.as_ref().map_or(tj.hint.len(), |(d, _, dslots)| {
            let cap = dslots.get(sl).map_or(0, |s| s.arch_cap);
            if cap > 0 {
                tj.hint.len().saturating_sub(cap.max(d.weights.cfg.sliding_window))
            } else {
                tj.hint.len().saturating_sub(d.weights.cfg.sliding_window)
            }
        });
        let want_taps = ctx.drafter_bundle.is_some() && end > keep_start;
        let prime_mtp = ctx.mtp_on && ctx.engine.weights.mtp.is_some();
        run_prefill_chunk_with_taps(
            ctx,
            sl,
            sub_ids,
            None,
            None,
            false,
            want_taps,
            cur,
            keep_start,
            prime_mtp,
        )?;
        ctx.engine.kernels.sync()?;
        tj.pos = end;
        slot_toks[sl] = (tj.hint[..tj.pos].to_vec(), 0);
        crate::turn_resume::BG_CHUNKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        crate::turn_resume::BG_TOKENS.fetch_add(sub_ids.len() as u64, std::sync::atomic::Ordering::Relaxed);
        if tj.pos >= tj.hint.len() {
            *vmm_clock += 1;
            slot_last_used[sl] = *vmm_clock;
            if ctx.prefix_on {
                save_prefix_checkpoint(ctx, sl, &tj.hint, 0);
            }
            crate::turn_resume::HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else {
            *pending_turn = Some(tj);
        }
        return Ok(true);
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::batch_k_cap;
    use crate::glm53::gpu::{MAX_TREE_GLM53, MAX_VERIFY_GLM53};

    #[test]
    fn glm53_32_lane_verify_tree_and_batch_k_caps() {
        assert_eq!(MAX_VERIFY_GLM53, 32);
        assert_eq!(MAX_TREE_GLM53, 16);
        assert_eq!(batch_k_cap(2, true), 4);
        assert_eq!(batch_k_cap(4, true), 3);
        for b in 9..=16 {
            let k = batch_k_cap(b, true);
            assert!(k >= 1, "b={b} must still support k>=1");
            assert!(b * (1 + k) <= MAX_VERIFY_GLM53);
        }
        for b in 17..=32 {
            assert_eq!(batch_k_cap(b, true), 1, "b={b} micro-batches k=1 cleanly within 32 lanes");
        }
    }
}

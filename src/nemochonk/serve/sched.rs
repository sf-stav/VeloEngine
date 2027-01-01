//! `nemochonk::serve::sched` — Full-parity Continuous Multi-Slot (`1..=32`) & Sarathi Chunked
//! Prefill Scheduler for NemoChonk (`Nano-95B` & `Flash-422B`):
//!   - `PlanePool` KV-VMM (`alias_fork` / `privatize_past` / `ensure`) + `PFXPOOL2` prefix cache
//!   - Kelly-Stall admission (`kelly_sched::pick_admission_idx`) + Sarathi chunk sizing
//!   - Lossless `T == 0` AND `T > 0` speculative stack:
//!       * Tier 1: `copy_span::` + `copy_record::` + `copy_prefill::` + `suffix_draft::`
//!       * Tier 2: Bundled 1-layer MoE `MTP` (`depth = 1..=3`, default `3`) + `mtp_reprobe::`
//!       * Verified with Sun et al. (2024) Exact Optimal Block Verification (`verify_leviathan_rows`)
//!       * Single-launch 0-ULP rank-3 Householder GDP + conv1d rollback on partial acceptance
//!   - Lazy rank-0 30-layer Pixtral Vision Tower + `[IMG]` embedding splice across `TP=1..8`
//!   - `think_budget`, `json_schema`, `loop_detect`, `logprobs`, `thermal::pace`/`pace_pass`!

use super::metrics;
use super::sample::{
    apply_penalties_sparse, build_target_dist, sample_from_dist, spec_verify_block_enabled,
    verify_leviathan_rows, SplitMixRng,
};
use super::{
    hash_prefix_tokens, EndReason, Job, WorkerEvent, PREFIX_CACHE_MAX_TOKENS,
};
use crate::copy_span::{CopySpan, CopySpanCfg};
use crate::cuda_graph::GraphCache;
use crate::nemochonk::chat::tekken::TekkenTokenizer;
use crate::nemochonk::config::NemoChonkKvDtype;
use crate::nemochonk::dflash2::{Df2Lane, Df2Work, NemoChonkDFlash2};
use crate::nemochonk::gpu::weights::NemoChonkModelDev;
use crate::nemochonk::gpu::{dp, NemoChonkKernels, NC_MAX_VERIFY};
use crate::nemochonk::model::scratch::{
    resolve_prefill_solo_chunk, NemoChonkScratch, NC_INTERLEAVE_CHUNK, NC_TAIL_MERGE,
};
use crate::nemochonk::model::state::{NemoChonkKvSnapshot, NemoChonkState};
use crate::nemochonk::model::{
    apply_schema_mask_rows, argmax_vocab_parallel, commit_after_verify_batched,
    commit_mtp_extra_batched, draft_sample_from_rerank, draft_sample_from_rerank_batched,
    forward_mtp_batched_draft_gpu, forward_mtp_batched_lanes, forward_mtp_step,
    build_w4cert_plan_greedy, build_w4cert_plan_tree, build_w4cert_plan_vp,
    cs_greedy_eligible,
    forward_mtp_step_graphed, forward_trunk_batched_lanes_prefill,
    forward_trunk_batched_lanes_with_taps, forward_trunk_batched_lanes_with_taps_ex,
    forward_trunk_batched_lanes_with_taps_w4c,
    forward_trunk_prefill_chunk_with_taps, forward_trunk_tokens_with_taps,
    forward_trunk_tokens_with_taps_ex, forward_trunk_tokens_with_taps_w4c,
    forward_trunk_tree_with_taps, forward_trunk_tree_with_taps_w4c, gpu_verify_lanes_greedy,
    gpu_verify_lanes_greedy_ex, gpu_verify_lanes_vp,
    gpu_verify_tree_dists, has_penalties, log_softmax_stats_vocab_parallel, mask_eos_rows,
    pen_hist_bump_batch, precapture_decode_graphs_with_taps, rollback_after_verify,
    rollback_tree_after_verify, save_h_final_row_to_slot, save_h_mtp_row_to_slot,
    sync_pen_hist_clear,
    topk64_vocab_parallel, warm_prefill_plans, BatchedLaneDesc, Df2TapSpec, NcGraphKey,
    VpLaneVerifyIn,
};
use crate::nemochonk::tp::xport::NemoChonkXport;
use crate::nemochonk::tp::{BatchedCommitItem, TpCoordinator, TpOp, TpVpLaneIn};
use crate::nemochonk::vision::tower::NemoChonkVisionTower;
use anyhow::Result;
use cudarc::driver::CudaDevice;
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

pub(super) struct WorkerCtx<'a> {
    pub dev: &'a Arc<CudaDevice>,
    pub k: &'a NemoChonkKernels,
    pub model: &'a NemoChonkModelDev,
    pub xport: &'a NemoChonkXport,
    pub sc: &'a mut NemoChonkScratch,
    pub slots: &'a mut Vec<NemoChonkState>,
    pub vmm_pool: Option<&'a crate::kv_vmm::planes::PlanePool>,
    pub df2_bundle: &'a mut Option<(NemoChonkDFlash2, Df2Work, Vec<Option<Df2Lane>>)>,
    pub df2_full_head: bool,
    pub df2_tree_nodes: usize,
    pub df2_tree_beam: usize,
    pub tp_coord: &'a mut Option<TpCoordinator>,
    pub vision_tower: &'a mut Option<NemoChonkVisionTower>,
    pub graphs: &'a mut GraphCache<NcGraphKey, ()>,
    pub model_dir: &'a Path,
    pub tok: &'a TekkenTokenizer,
    pub prefix_pool: &'a mut crate::prefix_pool::Pool<(u64, u64, NemoChonkKvSnapshot)>,
    pub tier: &'a mut super::tier_pool::TierMgr,
    pub copy_rec: &'a mut Option<crate::copy_record::CopyRecord>,
    pub global_sam: &'a mut Option<crate::suffix_draft::SuffixAutomaton>,
    pub reprobe_cfg: &'a crate::mtp_reprobe::ReProbeCfg,
    pub reprobe_on: bool,
    pub engine_ema_plain: f64,
    pub max_batch: usize,
    pub max_seq_len: usize,
    pub kv_dtype: NemoChonkKvDtype,
    pub prefix_on: bool,
    pub mtp_on: bool,
    pub mtp_depth: usize,
    pub mtp_depth_dynamic: bool,
    pub mtp_conf_stop: f32,
    pub graphs_on: bool,
    pub copy_on: bool,
    pub copy_prefill_on: bool,
    pub copy_prefill_max_rows: usize,
    pub suffix_on: bool,
    pub sched_pol: crate::kelly_sched::SchedPolicy,
    pub chunk_mode: crate::kelly_sched::ChunkedPrefillMode,
    pub spec_lanes_mode: super::policy::SpecLanesMode,
    pub spec_policy: super::policy::SpecPolicy,
    pub int_tbl: super::int_draft::NcAsciiIntTable,
    /// Lanes whose request has started: never a victim, whatever its place in the active list.
    pub busy_slots: Vec<usize>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReqPhase {
    Prefill,
    Decode,
}

/// Per-request sliding-window dynamic MTP draft depth controller (`1..=7`, default start `3`).
/// Promotes `+1` up to `max_depth` on high acceptance (`>= 78%` or `>= 3/4` recent full-depth hits),
/// steps back down from `> 3` when acceptance falls (`<= 55%`), and demotes below `3` only on
/// genuinely dead stretches (`<= 20%`, since per-token `mtp_conf_stop` already prunes low-confidence
/// drafts inside `1..=3` with zero window lag).
struct DynamicMtpDepth {
    cur: usize,
    max: usize,
    dynamic: bool,
    win: VecDeque<(usize, usize)>,
    rounds_since_change: usize,
}

impl DynamicMtpDepth {
    fn new(max_depth: usize, dynamic: bool) -> Self {
        Self::new_with_start(max_depth, dynamic, 3)
    }

    fn new_with_start(max_depth: usize, dynamic: bool, init_depth: usize) -> Self {
        let max = max_depth.clamp(1, 7);
        let cur = if dynamic { max.min(init_depth.max(1)) } else { max };
        Self {
            cur,
            max,
            dynamic,
            win: VecDeque::with_capacity(16),
            rounds_since_change: 0,
        }
    }

    #[inline]
    fn depth(&self) -> usize {
        self.cur
    }

    fn observe(&mut self, accepted: usize, drafted: usize) {
        if !self.dynamic || self.max <= 1 || drafted == 0 {
            return;
        }
        if self.win.len() >= 16 {
            self.win.pop_front();
        }
        self.win.push_back((accepted.min(drafted), drafted));
        self.rounds_since_change += 1;
        if self.win.len() < 6 || self.rounds_since_change < 6 {
            return;
        }
        let mut tot_acc = 0usize;
        let mut tot_drf = 0usize;
        for &(a, d) in &self.win {
            tot_acc += a;
            tot_drf += d;
        }
        let rate = (tot_acc as f32) / (tot_drf.max(1) as f32);
        let recent_full_hits = self
            .win
            .iter()
            .rev()
            .take(4)
            .filter(|&&(a, d)| a == d && d >= self.cur)
            .count();

        let demote_thresh = match self.cur {
            0..=3 => 0.20,
            4 => 0.35,
            5 => 0.38,
            _ => 0.42,
        };
        let next = if self.cur < self.max && (rate >= 0.65 || recent_full_hits >= 2) {
            self.cur + 1
        } else if self.cur > 1 && rate <= demote_thresh {
            self.cur - 1
        } else {
            self.cur
        };
        if next != self.cur {
            self.cur = next;
            self.rounds_since_change = 0;
            while self.win.len() > 4 {
                self.win.pop_front();
            }
        }
    }
}

struct ActiveReq {
    slot_idx: usize,
    job: Job,
    /// Host BF16 `[total_img_toks, D]` vision embeddings indexed in span order.
    vis_emb_host: Vec<u16>,
    /// Per-prompt-token map: `vis_tok_map[pos] = Some(row_idx_in_vis_emb_host)` for `[IMG]` positions.
    vis_tok_map: Vec<Option<usize>>,
    phase: ReqPhase,
    prefill_started: bool,
    cur_prefill: usize,
    bulk_end: usize,
    /// The first `TpOp::PrefillChunk` carries the slot reset (`ST-SERV-004`).
    pending_reset: bool,
    rng: SplitMixRng,
    token_counts: HashMap<u32, usize>,
    tb: Option<crate::think_budget::ThinkBudget>,
    schema_tr: Option<crate::json_schema::SchemaTracker>,
    loop_det: Option<crate::loop_detect::LoopDetector>,
    reprobe: crate::mtp_reprobe::ReProbe,
    spec_ema_ms: f64,
    spec_ema_tok: f64,
    spec_ema_n: usize,
    seed_plain_probe: bool,
    copy_span: Option<CopySpan>,
    pending_copy: Option<crate::host_pool::BgTask<CopySpan>>,
    full_ctx: Vec<u32>,
    cur_tok: u32,
    generated: usize,
    /// True when `slots[slot_idx].slot_h_final` holds the post-norm trunk hidden state for the last emitted token
    /// (allowing instant GPU-only MTP depth-0..6 drafting on the next step!).
    mtp_h_primed: bool,
    mtp_dyn: DynamicMtpDepth,
    /// Ordered semantic prefix-cache checkpoint boundaries inside `64..bulk_end`
    /// (`[/SYSTEM_PROMPT]`, `</s>`, `[/TOOL_RESULTS]`).
    prefix_boundaries: Vec<usize>,
    /// Verbatim full-prompt cache hit (`ST-PF-025`): `slot_h_final` (and optional greedy `first_tok`) already loaded!
    verbatim_h_ready: bool,
    verbatim_first_tok: Option<u32>,
    df2_ema_acc: f32,
    df2_last_acc: Option<usize>,
    df2_carry_toks: Vec<u32>,
    df2_carry_probs: Vec<f32>,
    df2_carry_flag: bool,
    /// Hybrid `DFlash2 <-> MTP` adaptive switcher state (active at BOTH `T == 0` and `T > 0`!).
    prefer_df2: bool,
    df2_probe_rounds: u8,
    df2_probe_acc_sum: usize,
    df2_cooldown: u8,
    df2_low_streak: u8,
    df2_json_burst: bool,
    mtp_high_streak: u8,
    df2_tps_ema: f32,
    mtp_tps_ema: f32,
    in_think: bool,
    post_think_sniffed: bool,
    last_neural_was_df2: bool,
    sam: crate::suffix_draft::SuffixAutomaton,
    oov_ring: Vec<u32>,
    fr_mask: Option<std::sync::Arc<Vec<u32>>>,
    vocab_sz: usize,
}

fn adapt_df2_blk_len(d_block: usize, max_room: usize, last_acc: Option<usize>, ema_acc: f32) -> (usize, usize) {
    let cap_max = max_room.min(d_block.saturating_sub(1)).max(1);
    let tier_cap = if d_block < 16 {
        cap_max
    } else if last_acc.is_none() {
        // Start round 0 at blk=8 (7 drafts) instead of 5 so easy code/JSON prompts don't stall on step 0.
        7
    } else if ema_acc >= 6.0 || last_acc.is_some_and(|a| a >= 7) {
        15
    } else if ema_acc >= 3.0 || last_acc.is_some_and(|a| a >= 4) {
        11
    } else if ema_acc >= 1.1 || last_acc.is_some_and(|a| a >= 2) {
        7
    } else {
        4
    };
    let cap = cap_max.min(tier_cap);
    let blk = if cap <= 4 && d_block >= 5 { 5 }
        else if cap <= 7 && d_block >= 8 { 8 }
        else if cap <= 11 && d_block >= 12 { 12 }
        else { d_block.min(cap + 1).max(2) };
    (blk, cap.min(blk - 1))
}

fn build_df2_carry_in(reqs: &[&ActiveReq], l_per: usize) -> Option<crate::nemochonk::dflash2::Df2CarryIn> {
    if !reqs.iter().any(|r| r.df2_carry_flag) {
        return None;
    }
    const KC: usize = 8;
    let n = reqs.len();
    let stride = l_per * KC;
    let mut is_carry = vec![0u32; n];
    let mut toks_flat = vec![0u32; n * stride];
    let mut probs_flat = vec![0.0f32; n * stride];
    let mut lane_slot_ids = Vec::with_capacity(n);
    for (i, r) in reqs.iter().enumerate() {
        lane_slot_ids.push(r.slot_idx);
        if r.df2_carry_flag && !r.df2_carry_toks.is_empty() {
            is_carry[i] = 1;
            let copy_len = stride.min(r.df2_carry_toks.len());
            toks_flat[i * stride..i * stride + copy_len].copy_from_slice(&r.df2_carry_toks[..copy_len]);
            probs_flat[i * stride..i * stride + copy_len].copy_from_slice(&r.df2_carry_probs[..copy_len]);
        }
    }
    Some(crate::nemochonk::dflash2::Df2CarryIn {
        lane_slot_ids,
        toks_flat,
        probs_flat,
        is_carry,
        k_c: KC,
    })
}

impl ActiveReq {
    fn update_df2_round(&mut self, accepted: usize, drafted: usize, qdists: &[Vec<(u32, f32)>]) {
        if drafted == 0 {
            self.df2_carry_flag = false;
            return;
        }
        self.df2_last_acc = Some(accepted);
        self.df2_ema_acc = self.df2_ema_acc * 0.72 + (accepted as f32) * 0.28;
        const KC: usize = 8;
        let max_slots = 15usize;
        if accepted < drafted && qdists.len() > accepted + 1 {
            let rem = &qdists[accepted + 1..];
            let copy_slots = rem.len().min(max_slots);
            self.df2_carry_toks.resize(max_slots * KC, 0);
            self.df2_carry_probs.resize(max_slots * KC, 0.0);
            self.df2_carry_toks.fill(0);
            self.df2_carry_probs.fill(0.0);
            for (s, qrow) in rem.iter().take(copy_slots).enumerate() {
                let take = qrow.len().min(KC);
                let mut sum_p = 0.0f32;
                for &(_, p) in &qrow[..take] {
                    sum_p += p;
                }
                let inv = if sum_p > 0.0 { 1.0 / sum_p } else { 0.0 };
                for (j, &(tid, p)) in qrow[..take].iter().enumerate() {
                    self.df2_carry_toks[s * KC + j] = tid;
                    self.df2_carry_probs[s * KC + j] = p * inv;
                }
            }
            self.df2_carry_flag = true;
        } else {
            self.df2_carry_flag = false;
        }
    }

    /// Post-`[/THINK]` JSON content sniffing (`T == 0` & `T > 0`): immediately promotes to
    /// linear `DFlash2 B=16` with a 3-round lenient probe when visible output starts with `{` or `[`.
    fn observe_content_hint(
        &mut self,
        toks: &[u32],
        tok: &TekkenTokenizer,
        has_df2: bool,
    ) {
        let sp = tok.special_ids;
        for &t in toks {
            if t == sp.think {
                self.in_think = true;
                continue;
            }
            if t == sp.end_think {
                self.in_think = false;
                continue;
            }
            if self.in_think || self.post_think_sniffed {
                continue;
            }
            if t < 1000 {
                // Skip control / special Tekken tokens when sniffing visible payload start.
                continue;
            }
            let s = tok.decode(&[t], true).unwrap_or_default();
            for b in s.bytes() {
                if b.is_ascii_whitespace() {
                    continue;
                }
                self.post_think_sniffed = true;
                if has_df2 && (b == b'{' || b == b'[') {
                    self.prefer_df2 = true;
                    self.df2_json_burst = true;
                    self.df2_probe_rounds = 3;
                    self.df2_probe_acc_sum = 0;
                    self.df2_cooldown = 0;
                    self.df2_low_streak = 0;
                    self.mtp_high_streak = 0;
                    self.df2_ema_acc = 8.0;
                }
                break;
            }
        }
    }

    /// Unified `T >= 0` measured-rate dual-drafter bandit (`DFlash2 <-> MTP`) preserving NoPE MTP KV.
    fn observe_hybrid_round(&mut self, accepted: usize, drafted: usize, round_ms: f32, has_df2: bool, has_mtp: bool) {
        if !(has_df2 && has_mtp) || drafted == 0 {
            return;
        }
        let tps = ((accepted + 1) as f32) / (round_ms.max(1.0) * 1e-3);
        if self.last_neural_was_df2 {
            self.df2_tps_ema = if self.df2_tps_ema <= 0.0 {
                tps
            } else {
                self.df2_tps_ema * 0.65 + tps * 0.35
            };
            if self.df2_probe_rounds > 0 {
                self.df2_probe_rounds -= 1;
                self.df2_probe_acc_sum += accepted;
                if self.df2_probe_rounds == 0 {
                    let rate_lost = self.mtp_tps_ema > 0.0 && self.df2_tps_ema < self.mtp_tps_ema * 0.96;
                    if self.df2_probe_acc_sum <= 5 || rate_lost {
                        self.prefer_df2 = false;
                        self.df2_json_burst = false;
                        self.df2_cooldown = 12;
                        self.df2_low_streak = 0;
                    }
                }
            } else {
                if accepted <= 2 {
                    self.df2_low_streak = self.df2_low_streak.saturating_add(1);
                } else {
                    self.df2_low_streak = 0;
                }
                if self.df2_json_burst && accepted <= 2 {
                    self.df2_json_burst = false;
                }
                let rate_lost = self.mtp_tps_ema > 0.0 && self.df2_tps_ema < self.mtp_tps_ema * 0.95;
                if (self.df2_low_streak >= 2 && (self.df2_ema_acc < 3.2 || rate_lost))
                    || (accepted == 0 && drafted >= 8 && self.df2_ema_acc < 2.5)
                {
                    self.prefer_df2 = false;
                    self.df2_json_burst = false;
                    self.df2_cooldown = 10;
                    self.df2_low_streak = 0;
                }
            }
        } else {
            self.mtp_tps_ema = if self.mtp_tps_ema <= 0.0 {
                tps
            } else {
                self.mtp_tps_ema * 0.65 + tps * 0.35
            };
            if self.df2_cooldown > 0 {
                self.df2_cooldown -= 1;
            }
            if accepted >= 4 {
                self.mtp_high_streak = self.mtp_high_streak.saturating_add(1);
            } else {
                self.mtp_high_streak = 0;
            }
            let rate_favors_df2 = self.df2_tps_ema > 0.0 && self.df2_tps_ema > self.mtp_tps_ema * 1.05;
            if self.df2_cooldown == 0 && (self.mtp_high_streak >= 3 || rate_favors_df2) {
                self.prefer_df2 = true;
                self.df2_probe_rounds = 3;
                self.df2_probe_acc_sum = 0;
                self.mtp_high_streak = 0;
                self.df2_low_streak = 0;
                self.df2_ema_acc = 6.5;
            }
        }
    }
    fn emit_tok_lp(
        &mut self,
        tok_id: u32,
        lp: Option<crate::request_opts::TokenLogprob>,
    ) -> Option<EndReason> {
        self.generated += 1;
        metrics::add(&metrics::TOKENS_OUT, 1);
        *self.token_counts.entry(tok_id).or_insert(0) += 1;
        self.full_ctx.push(tok_id);
        self.sam.push(tok_id);
        crate::nemochonk::gpu::weights::track_oov_token(
            &mut self.oov_ring,
            tok_id,
            self.fr_mask.as_deref().map(Vec::as_slice),
            self.vocab_sz,
        );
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

fn publish_kv_occupancy(ctx: &WorkerCtx<'_>, active: &[ActiveReq]) {
    let lanes = active
        .iter()
        .map(|r| (r.slot_idx, ctx.slots[r.slot_idx].seq_len));
    crate::metrics::kv_publish(lanes);
}

fn evict_prefix_bytes(ctx: &mut WorkerCtx<'_>, target_bytes: u64) {
    ctx.tier
        .evict_prefix_pool_bytes(ctx.dev, ctx.k, ctx.prefix_pool, ctx.tp_coord, target_bytes);
}

fn evict_prefix_with_extra(ctx: &mut WorkerCtx<'_>, extra_reserve: u64) {
    ctx.tier
        .reclaim_prefix_headroom(ctx.dev, ctx.k, ctx.prefix_pool, ctx.tp_coord, extra_reserve);
}

fn evict_prefix_if_pressure(ctx: &mut WorkerCtx<'_>) {
    evict_prefix_with_extra(ctx, 0);
}

/// Raised before any message goes to the peers, so only this request has to end, not the engine.
const POOL_FULL: &str = "kv-vmm: KV pool full, request refused";

pub(super) fn is_pool_full(e: &anyhow::Error) -> bool {
    format!("{e:#}").contains(POOL_FULL)
}

pub(super) fn vmm_compute_victims(
    pool: &crate::kv_vmm::planes::PlanePool,
    slots_len: usize,
    slot_idx: usize,
    keep: usize,
    want: usize,
    busy: &[usize],
) -> Result<Vec<usize>> {
    let need = pool.net_pages_needed(slot_idx, want, keep)?;
    if need <= pool.free_pages() {
        return Ok(Vec::new());
    }
    let mut v = Vec::new();
    for s in 0..slots_len {
        if s != slot_idx && !busy.contains(&s) && pool.mapped_rows(s) > 0 {
            v.push(s);
        }
    }
    let (free, gain) = (pool.free_pages(), pool.victims_pages_freed(&v)?);
    if need > free + gain && keep == 0 {
        // The lane keeps nothing: give back its own pages too, also those it shares with a victim, and map anew.
        v.push(slot_idx);
        if pool.extent_pages(slot_idx, want)? <= free + pool.victims_pages_freed(&v)? {
            return Ok(v);
        }
    }
    anyhow::ensure!(
        need <= free + gain,
        "{POOL_FULL} (needs {need} pages, {free} free, {gain} evictable)"
    );
    Ok(v)
}

pub(super) fn vmm_prepare_local(
    k: &NemoChonkKernels,
    pool: &crate::kv_vmm::planes::PlanePool,
    slot_idx: usize,
    keep: usize,
    want: usize,
    victims: &[usize],
) -> Result<()> {
    k.sync()?;
    for &v in victims {
        let _ = pool.truncate(v, 0, k.stream())?;
    }
    if keep == 0 {
        // Nothing of the lane's last conversation is kept: give back the pages past `want`.
        let _ = pool.truncate(slot_idx, want, k.stream())?;
    }
    if pool.needs_privatize(slot_idx, keep)? {
        let _ = pool.privatize_past(slot_idx, keep, k.stream())?;
    }
    pool.ensure(slot_idx, want)?;
    Ok(())
}

fn vmm_prepare_slot_busy(
    ctx: &mut WorkerCtx<'_>,
    slot_idx: usize,
    keep: usize,
    want: usize,
    busy: &[usize],
) -> Result<()> {
    let hw = ctx.slots.first().map_or(1, |s| s.helix_world);
    let Some(pool) = ctx.vmm_pool else {
        return Ok(());
    };
    let want_vmm = crate::nemochonk::model::state::vmm_ensure_rows(want, hw);
    let victims = match vmm_compute_victims(pool, ctx.slots.len(), slot_idx, keep, want_vmm, busy) {
        Ok(v) => v,
        // `ensure` asks for spare rows ahead of time. A running lane whose next rows are mapped can go on.
        Err(e)
            if is_pool_full(&e)
                && keep > 0
                && pool.mapped_rows(slot_idx) >= want_vmm + NC_MAX_VERIFY
                && !pool.needs_privatize(slot_idx, keep).unwrap_or(true) =>
        {
            return Ok(());
        }
        Err(e) => return Err(e),
    };
    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::VmmPrepare {
            slot_idx,
            keep,
            want,
            victims: victims.clone(),
        })?;
    }
    vmm_prepare_local(ctx.k, pool, slot_idx, keep, want_vmm, &victims)
}

fn vmm_prepare_slot(
    ctx: &mut WorkerCtx<'_>,
    slot_idx: usize,
    keep: usize,
    want: usize,
    _active: &[ActiveReq],
) -> Result<()> {
    let busy = ctx.busy_slots.clone();
    vmm_prepare_slot_busy(ctx, slot_idx, keep, want, &busy)
}

fn try_vmm_fork_from_active(
    ctx: &mut WorkerCtx<'_>,
    dst_slot: usize,
    toks: &[u32],
    want_rows: usize,
    vl_digest: u64,
    active: &[ActiveReq],
) -> Result<usize> {
    let Some(pool) = ctx.vmm_pool else {
        return Ok(0);
    };
    let hw = ctx.slots.first().map_or(1, |s| s.helix_world);
    // Only fork from an existing cached prefix entry whose exact GDP state snapshot we hold!
    let mut best_src: Option<(usize, usize, u64)> = None;
    for r in active {
        // A lane that has not started (or was refused) still holds its previous conversation.
        if r.slot_idx == dst_slot
            || !ctx.busy_slots.contains(&r.slot_idx)
            || r.job.vl_digest != vl_digest
            || r.full_ctx.len() < 64
        {
            continue;
        }
        let raw_lcp = toks
            .iter()
            .zip(r.full_ctx.iter())
            .take_while(|(a, b)| a == b)
            .count()
            .min(toks.len().saturating_sub(1))
            .min(ctx.slots[r.slot_idx].seq_len);
        let lcp = if hw > 1 {
            let align = 16 * hw;
            (raw_lcp / align) * align
        } else {
            raw_lcp
        };
        if lcp >= 64 {
            // Look up an exact matching GDP snapshot at `lcp` in `prefix_pool`.
            if let Some((ei, hit)) = ctx
                .prefix_pool
                .lookup_matching(&toks[..lcp], lcp, |&(_, d, ref ps)| {
                    d == vl_digest && ps.kv_dtype == ctx.kv_dtype && ps.seq_len == lcp
                })
            {
                if hit == lcp {
                    let key = ctx.prefix_pool.get(ei).unwrap().buf.0;
                    let cand = (r.slot_idx, lcp, key);
                    if best_src.map_or(true, |(_, bl, _)| lcp > bl) {
                        best_src = Some(cand);
                    }
                }
            }
        }
    }
    let Some((src_slot, reuse, snap_key)) = best_src else {
        return Ok(0);
    };
    let want = want_rows.max(toks.len());
    let want_vmm = crate::nemochonk::model::state::vmm_ensure_rows(want, hw);
    let busy = ctx.busy_slots.clone();
    let victims: Vec<usize> = if pool.fork_pages_needed(src_slot, dst_slot, reuse, want_vmm)? > pool.free_pages() {
        (0..ctx.slots.len())
            .filter(|&s| s != dst_slot && s != src_slot && !busy.contains(&s) && pool.mapped_rows(s) > 0)
            .collect()
    } else {
        Vec::new()
    };
    if pool.fork_pages_needed(src_slot, dst_slot, reuse, want_vmm)? > pool.free_pages() + pool.victims_pages_freed(&victims)? {
        return Ok(0);
    }
    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::VmmFork {
            src: src_slot,
            dst: dst_slot,
            reuse,
            want,
            victims: victims.clone(),
            gdp_snap_key: Some(snap_key),
        })?;
    }
    crate::nemochonk::model::state::vmm_fork_local(
        ctx.k,
        pool,
        src_slot,
        dst_slot,
        reuse,
        want_vmm,
        &victims,
    )?;
    if let Some((ei, hit)) = ctx
        .prefix_pool
        .lookup_matching(&toks[..reuse], reuse, |&(_, d, ref ps)| {
            d == vl_digest && ps.kv_dtype == ctx.kv_dtype && ps.seq_len == reuse
        })
    {
        if hit == reuse {
            let snap = &ctx.prefix_pool.get(ei).unwrap().buf.2;
            ctx.slots[dst_slot].restore_snapshot_slice(ctx.k, snap, snap.seq_len, snap.seq_len, true)?;
        }
    }
    if let Some((d, _, dfl)) = ctx.df2_bundle.as_mut() {
        if let Some(Some(src_dl)) = dfl.get(src_slot) {
            let dst_dl = d.fork_lane(ctx.k, src_dl, reuse)?;
            dfl[dst_slot] = Some(dst_dl);
        }
    }
    ctx.k.sync()?;
    pool.note_fork();
    Ok(reuse)
}

fn save_prefix_checkpoint(
    ctx: &mut WorkerCtx<'_>,
    slot_idx: usize,
    toks: &[u32],
    vl_digest: u64,
    must_keep: bool,
) {
    save_prefix_checkpoint_ex(ctx, slot_idx, toks, vl_digest, false, None, must_keep);
}

fn save_prefix_checkpoint_ex(
    ctx: &mut WorkerCtx<'_>,
    slot_idx: usize,
    toks: &[u32],
    vl_digest: u64,
    include_h: bool,
    first_tok: Option<u32>,
    must_keep: bool,
) {
    if !ctx.prefix_on {
        return;
    }
    ctx.tier.capture_prefix_snapshot(
        ctx.dev,
        ctx.k,
        ctx.slots,
        ctx.df2_bundle.as_ref(),
        ctx.prefix_pool,
        ctx.tp_coord,
        slot_idx,
        toks,
        vl_digest,
        include_h,
        first_tok,
        must_keep,
    );
}

fn ensure_slot_allocated(ctx: &mut WorkerCtx<'_>, slot_idx: usize) -> Result<bool> {
    if slot_idx < ctx.slots.len() {
        return Ok(true);
    }
    let hw = ctx.slots.first().map_or(1, |s| s.helix_world);
    let new_slots = (slot_idx + 1) - ctx.slots.len();
    let per_slot_phys = if ctx.vmm_pool.is_some() {
        // Under `--kv-pool lazy`, DSA KV pages live inside the pre-allocated VMM pool; each new slot
        // only allocates GDP recurrent states/conv rings (+ optional Df2/MTP/Frontier buffers).
        let gdp_b = NemoChonkState::gdp_only_bytes(&ctx.model.cfg, &ctx.model.shard);
        let mtp_b = if ctx.mtp_on && ctx.model.mtp.is_some() { 8u64 << 20 } else { 0 };
        let df2_b = if ctx.df2_bundle.is_some() { 96u64 << 20 } else { 0 };
        let fr_b = if slot_idx < ctx.tier.frontier_slots {
            crate::nemochonk::model::stage::FrontierReplaySlot::approx_bytes(
                ctx.model.cfg.num_gdp_layers,
                ctx.model.shard.gdp_hn,
            )
        } else {
            0
        };
        gdp_b.saturating_add(mtp_b).saturating_add(df2_b).saturating_add(fr_b)
    } else {
        NemoChonkState::estimate_slot_bytes_ex(
            &ctx.model.cfg,
            &ctx.model.shard,
            ctx.max_seq_len,
            ctx.kv_dtype,
            ctx.mtp_on,
            hw,
        )
    };
    let est_slot_bytes = per_slot_phys.saturating_mul(new_slots as u64);
    evict_prefix_with_extra(ctx, est_slot_bytes);
    let avail = crate::memwatch::mem_available_bytes();
    let floor = crate::memwatch::watchdog_floor_bytes();
    let need = floor
        .saturating_add(crate::prefix_pool::UMA_PRESSURE_MARGIN_BYTES)
        .saturating_add(est_slot_bytes);
    if let Some(av) = avail {
        if av < need {
            evict_prefix_bytes(ctx, need - av);
            if let Some(av2) = crate::memwatch::mem_available_bytes() {
                if av2 < need && ctx.tier.host_pool.on() && !ctx.tier.host_pool.is_empty() {
                    let hev = ctx.tier.host_pool.evict_for_pressure(need - av2);
                    for he in hev {
                        if let Some(c) = ctx.tp_coord.as_mut() {
                            let _ = c.broadcast(&TpOp::HostEvictPrefix { key: he.buf.0 });
                        }
                    }
                    crate::uma_mem::trim(ctx.dev);
                }
            }
            if crate::memwatch::mem_available_bytes().map_or(false, |a2| a2 < need) {
                return Ok(false);
            }
        }
    }
    if !crate::memwatch::is_integrated_uma() {
        let min_vram = est_slot_bytes.saturating_add(512u64 << 20);
        if let Some(vfree) = crate::memwatch::device_available_bytes() {
            if vfree < min_vram && !ctx.prefix_pool.is_empty() {
                evict_prefix_bytes(ctx, min_vram - vfree);
            }
            if crate::memwatch::device_available_bytes().is_some_and(|v2| v2 < min_vram) {
                crate::rprintln!(
                    "[nemochonk-sched] deferring slot={slot_idx}: low free VRAM (< {:.2} GiB needed)",
                    min_vram as f64 / (1024.0 * 1024.0 * 1024.0)
                );
                return Ok(false);
            }
        }
    }
    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::EnsureSlot { slot_idx })?;
    }
    while ctx.slots.len() <= slot_idx {
        ctx.slots.push(NemoChonkState::alloc_with_helix(
            ctx.dev,
            &ctx.model.cfg,
            &ctx.model.shard,
            ctx.max_seq_len,
            ctx.kv_dtype,
            ctx.mtp_on,
            hw,
        )?);
    }
    if let Some((d, _, dfl)) = ctx.df2_bundle.as_mut() {
        if slot_idx < dfl.len() {
            d.ensure_slot(dfl, slot_idx, ctx.max_seq_len)?;
        }
    }
    Ok(true)
}

fn encode_uncached_req_images(ctx: &mut WorkerCtx<'_>, req: &mut ActiveReq, cached: usize) -> Result<()> {
    if req.job.images.is_empty() {
        return Ok(());
    }
    let mut need_img = vec![false; req.job.images.len()];
    let mut any_needed = false;
    for &(img_idx, tok_start, n_toks) in &req.job.image_spans {
        if tok_start + n_toks > cached && img_idx < need_img.len() {
            need_img[img_idx] = true;
            any_needed = true;
        }
    }
    if !any_needed {
        return Ok(());
    }
    if ctx.vision_tower.is_none() {
        let vt = NemoChonkVisionTower::load(ctx.dev, ctx.model_dir, &ctx.model.cfg)?;
        *ctx.vision_tower = Some(vt);
    }
    let vt = ctx.vision_tower.as_mut().expect("vision tower");
    let d_llm = ctx.model.cfg.dim;
    let mut per_img_offsets: Vec<Option<usize>> = vec![None; req.job.images.len()];
    let mut flat_row = 0usize;
    for (idx, im) in req.job.images.iter().enumerate() {
        if !need_img[idx] {
            continue;
        }
        let enc = vt.encode(ctx.k, im)?;
        per_img_offsets[idx] = Some(flat_row);
        flat_row += im.n_img_tokens();
        debug_assert_eq!(enc.len(), im.n_img_tokens() * d_llm);
        req.vis_emb_host.extend_from_slice(&enc);
    }
    for &(img_idx, tok_start, n_toks) in &req.job.image_spans {
        if let Some(Some(base_row)) = per_img_offsets.get(img_idx) {
            for j in 0..n_toks {
                let p = tok_start + j;
                if p < req.vis_tok_map.len() {
                    req.vis_tok_map[p] = Some(base_row + j);
                }
            }
        }
    }
    Ok(())
}

fn init_active_req(ctx: &mut WorkerCtx<'_>, slot_idx: usize, job: Job) -> Result<ActiveReq> {
    // The lane belongs to this request now: an unfinished background prefill in it must not go on.
    if let Some(t) = ctx.tier.turn_pending.get_mut(slot_idx) {
        *t = None;
    }
    let vis_emb_host = Vec::new();
    let vis_tok_map = vec![None; job.prompt_ids.len()];

    let rng = SplitMixRng::new(job.sample.seed);
    let sp = ctx.tok.special_ids;
    let tb = job.think_budget.map(|b| {
        let markers = crate::think_budget::Markers::new(
            vec![sp.think],
            vec![sp.end_think],
            vec![sp.end_think],
        )
        .with_cognitive_tokens(|s| Some(ctx.tok.encode_ordinary(s)));
        crate::think_budget::ThinkBudget::new(b, markers, &job.prompt_ids)
    });
    let schema_tr = job
        .schema
        .as_ref()
        .map(|m| crate::json_schema::SchemaTracker::new(Arc::clone(m)));
    let loop_det = job
        .loop_detect
        .map(|(w, r)| crate::loop_detect::LoopDetector::new(w, Some(r)));
    let (copy_span, pending_copy) = if ctx.copy_on {
        CopySpan::start_admit(&job.prompt_ids, CopySpanCfg::default())
    } else {
        (None, None)
    };

    let bulk_end = job.prompt_ids.len().saturating_sub(1);
    let mut prefix_boundaries = Vec::new();
    for pos in 64..bulk_end {
        let prev = job.prompt_ids[pos - 1];
        if prev == sp.end_system_prompt
            || prev == sp.end_available_tools
            || prev == sp.eos
            || prev == sp.end_tool_results
        {
            prefix_boundaries.push(pos);
        }
    }
    let full_ctx = job.prompt_ids.clone();
    let mut sam = crate::suffix_draft::SuffixAutomaton::new(65_536);
    sam.extend(&full_ctx);
    let fr_mask = ctx
        .model
        .draft_head
        .as_ref()
        .and_then(|d| d.fr_global_mask.clone());
    let vocab_sz = ctx.model.cfg.vocab_size;
    let mut oov_ring = Vec::with_capacity(64);
    if let Some(ref fm) = fr_mask {
        let start = full_ctx.len().saturating_sub(4096);
        for &tid in &full_ctx[start..] {
            crate::nemochonk::gpu::weights::track_oov_token(
                &mut oov_ring,
                tid,
                Some(fm.as_slice()),
                vocab_sz,
            );
        }
    }
    let has_df2_init = ctx.df2_bundle.is_some();
    let has_mtp_init = ctx.mtp_on && ctx.model.mtp.is_some();
    let starts_in_think = job.prompt_ids.last().copied() == Some(sp.think);
    Ok(ActiveReq {
        slot_idx,
        job,
        vis_emb_host,
        vis_tok_map,
        phase: ReqPhase::Prefill,
        prefill_started: false,
        cur_prefill: 0,
        bulk_end,
        pending_reset: false,
        rng,
        token_counts: HashMap::new(),
        tb,
        schema_tr,
        loop_det,
        reprobe: crate::mtp_reprobe::ReProbe::new(ctx.reprobe_cfg),
        spec_ema_ms: 0.0,
        spec_ema_tok: 0.0,
        spec_ema_n: 0,
        seed_plain_probe: false,
        copy_span,
        pending_copy,
        full_ctx,
        cur_tok: 0,
        generated: 0,
        mtp_h_primed: false,
        mtp_dyn: DynamicMtpDepth::new_with_start(
            ctx.mtp_depth,
            ctx.mtp_depth_dynamic,
            if ctx.model.has_mtp_3tap() { 5 } else { 3 },
        ),
        prefix_boundaries,
        verbatim_h_ready: false,
        verbatim_first_tok: None,
        df2_ema_acc: 6.0,
        df2_last_acc: None,
        df2_carry_toks: Vec::new(),
        df2_carry_probs: Vec::new(),
        df2_carry_flag: false,
        prefer_df2: has_df2_init && !has_mtp_init,
        df2_probe_rounds: 0,
        df2_probe_acc_sum: 0,
        df2_cooldown: 0,
        df2_low_streak: 0,
        df2_json_burst: false,
        mtp_high_streak: 0,
        df2_tps_ema: 0.0,
        mtp_tps_ema: 0.0,
        in_think: starts_in_think,
        post_think_sniffed: false,
        last_neural_was_df2: false,
        sam,
        oov_ring,
        fr_mask,
        vocab_sz,
    })
}

fn prepare_first_prefill(
    ctx: &mut WorkerCtx<'_>,
    req: &mut ActiveReq,
    other_active: &[ActiveReq],
) -> Result<()> {
    let slot_idx = req.slot_idx;
    let p_len = req.job.prompt_ids.len();
    let mut cached = 0usize;
    evict_prefix_if_pressure(ctx);
    let _ = ctx
        .tier
        .ensure_frontier_for_slot(ctx.dev, ctx.slots, ctx.tp_coord, slot_idx)?;

    // 0. Check Tier-2 HostKvStager offload + exact verbatim `first_tok`/`slot_h_final` hit (`ST-PF-025`, `ST-KV-029`).
    if ctx.prefix_on && p_len >= 64 {
        let dig = req.job.vl_digest;
        let kvd = ctx.kv_dtype;
        let _ = ctx.tier.promote_host_hit_to_gpu(
            ctx.dev,
            ctx.k,
            ctx.tp_coord,
            ctx.prefix_pool,
            &req.job.prompt_ids,
            p_len,
            dig,
            kvd,
        );
        if let Some((idx, hit_len)) =
            ctx.prefix_pool
                .lookup_matching(&req.job.prompt_ids, p_len, |&(_, d, ref ps)| {
                    d == dig && ps.kv_dtype == kvd && ps.slot_h_final.is_some()
                })
        {
            if hit_len == p_len {
                let t_res = Instant::now();
                vmm_prepare_slot(ctx, slot_idx, 0, p_len, other_active)?;
                ctx.prefix_pool.touch(idx);
                let mut parts: Vec<(u64, usize, usize)> = Vec::new();
                if let Some(mut rp) = ctx.prefix_pool.row_parts(idx, hit_len) {
                    rp.reverse();
                    for (ei, lo, hi) in rp {
                        let e = ctx.prefix_pool.get(ei).unwrap();
                        parts.push((e.buf.0, lo, hi));
                        let is_leaf = ei == idx;
                        ctx.slots[slot_idx].restore_snapshot_slice(ctx.k, &e.buf.2, lo, hi, is_leaf)?;
                        if is_leaf {
                            crate::nemochonk::model::stage::restore_snapshot_h_final(
                                ctx.k,
                                &ctx.slots[slot_idx],
                                &e.buf.2,
                            )?;
                        }
                        if let (Some((d, _, dfl)), Some(ref ds)) = (ctx.df2_bundle.as_mut(), e.buf.2.df2.as_ref()) {
                            let dl = d.ensure_slot(dfl, slot_idx, ctx.max_seq_len)?;
                            d.restore_snapshot_slice(ctx.k, dl, ds, lo, hi, is_leaf)?;
                        }
                    }
                } else {
                    let e = ctx.prefix_pool.get(idx).unwrap();
                    ctx.slots[slot_idx].restore_snapshot_slice(ctx.k, &e.buf.2, 0, hit_len, true)?;
                    crate::nemochonk::model::stage::restore_snapshot_h_final(
                        ctx.k,
                        &ctx.slots[slot_idx],
                        &e.buf.2,
                    )?;
                    if let (Some((d, _, dfl)), Some(ref ds)) = (ctx.df2_bundle.as_mut(), e.buf.2.df2.as_ref()) {
                        let dl = d.ensure_slot(dfl, slot_idx, ctx.max_seq_len)?;
                        d.restore_snapshot_slice(ctx.k, dl, ds, 0, hit_len, true)?;
                    }
                }
                ctx.k.sync()?;
                let (leaf_key, first_tok) = {
                    let e = ctx.prefix_pool.get(idx).unwrap();
                    (e.buf.0, e.buf.2.first_tok)
                };
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::RestorePrefix {
                        slot_idx,
                        key: leaf_key,
                        parts,
                    })?;
                }
                crate::metrics::pfx_pool_hit(hit_len as u64, t_res.elapsed().as_micros() as u64);
                req.verbatim_h_ready = true;
                req.verbatim_first_tok = first_tok;
                cached = p_len;
            }
        }
    }

    // 1. Try zero-copy VMM `alias_fork` from another active slot sharing a cached prefix
    if cached == 0 && ctx.prefix_on && req.bulk_end >= 64 {
        let forked = try_vmm_fork_from_active(
            ctx,
            slot_idx,
            &req.job.prompt_ids[..req.bulk_end],
            p_len,
            req.job.vl_digest,
            other_active,
        )?;
        if forked > 0 {
            cached = forked;
        }
    }

    // 1b. Try `FrontierReplay` (`ST-PF-016`) on this live slot's `DSA` KV + 512-tok `GDP` ring!
    let mut frontier_replayed = false;
    if cached == 0 && ctx.prefix_on && req.bulk_end >= 64 {
        let mapped_ok = ctx
            .vmm_pool
            .map_or(true, |pool| pool.mapped_rows(slot_idx) >= 64);
        if mapped_ok {
            let pool_best = ctx
                .prefix_pool
                .lookup_matching(&req.job.prompt_ids[..req.bulk_end], req.bulk_end, |&(_, d, ref ps)| {
                    d == req.job.vl_digest && ps.kv_dtype == ctx.kv_dtype
                })
                .map_or(0, |(_, n)| n);
            if let Some(fr_len) = ctx.tier.try_frontier_replay_live_slot(
                ctx.k,
                ctx.model,
                ctx.slots,
                ctx.sc,
                ctx.tp_coord,
                ctx.df2_bundle,
                ctx.vmm_pool,
                slot_idx,
                &req.job.prompt_ids[..req.bulk_end],
                req.job.vl_digest,
                ctx.kv_dtype,
                pool_best,
            )? {
                vmm_prepare_slot(ctx, slot_idx, fr_len, p_len, other_active)?;
                cached = fr_len;
                frontier_replayed = true;
            }
        }
    }

    // 2. Otherwise search `PFXPOOL2` on-device prefix cache (checking if it beats any FrontierReplay hit)!
    if !frontier_replayed && cached == 0 && ctx.prefix_on && req.bulk_end >= 64 {
        let query = &req.job.prompt_ids[..req.bulk_end];
        let dig = req.job.vl_digest;
        let kvd = ctx.kv_dtype;
        if let Some((idx, hit_len)) =
            ctx.prefix_pool
                .lookup_matching(query, query.len(), |&(_, d, ref ps)| {
                    d == dig && ps.kv_dtype == kvd
                })
        {
            if hit_len >= 64 {
                let t_res = Instant::now();
                vmm_prepare_slot(ctx, slot_idx, 0, p_len, other_active)?;
                ctx.prefix_pool.touch(idx);
                let mut parts: Vec<(u64, usize, usize)> = Vec::new();
                if let Some(mut rp) = ctx.prefix_pool.row_parts(idx, hit_len) {
                    // `row_parts` returns leaf-first, deepest-ancestor-last; reverse to restore
                    // rows in ascending `[0..hit_len)` order and apply leaf GDP state + seq_len ONLY on `idx`!
                    rp.reverse();
                    for (ei, lo, hi) in rp {
                        let e = ctx.prefix_pool.get(ei).unwrap();
                        parts.push((e.buf.0, lo, hi));
                        let is_leaf = ei == idx;
                        ctx.slots[slot_idx].restore_snapshot_slice(ctx.k, &e.buf.2, lo, hi, is_leaf)?;
                        if is_leaf {
                            // The peers do the same in `RestorePrefix`; the MTP bridge row is built from it.
                            crate::nemochonk::model::stage::restore_snapshot_h_final(
                                ctx.k,
                                &ctx.slots[slot_idx],
                                &e.buf.2,
                            )?;
                        }
                        if let (Some((d, _, dfl)), Some(ref ds)) = (ctx.df2_bundle.as_mut(), e.buf.2.df2.as_ref()) {
                            let dl = d.ensure_slot(dfl, slot_idx, ctx.max_seq_len)?;
                            d.restore_snapshot_slice(ctx.k, dl, ds, lo, hi, is_leaf)?;
                        }
                    }
                } else {
                    let e = ctx.prefix_pool.get(idx).unwrap();
                    ctx.slots[slot_idx].restore_snapshot_slice(ctx.k, &e.buf.2, 0, hit_len, true)?;
                    crate::nemochonk::model::stage::restore_snapshot_h_final(
                        ctx.k,
                        &ctx.slots[slot_idx],
                        &e.buf.2,
                    )?;
                    if let (Some((d, _, dfl)), Some(ref ds)) = (ctx.df2_bundle.as_mut(), e.buf.2.df2.as_ref()) {
                        let dl = d.ensure_slot(dfl, slot_idx, ctx.max_seq_len)?;
                        d.restore_snapshot_slice(ctx.k, dl, ds, 0, hit_len, true)?;
                    }
                }
                anyhow::ensure!(
                    ctx.slots[slot_idx].seq_len == hit_len,
                    "nemochonk prefix restore invariant violated: seq_len={} != hit_len={hit_len}",
                    ctx.slots[slot_idx].seq_len
                );
                ctx.k.sync()?;
                let leaf_key = ctx.prefix_pool.get(idx).unwrap().buf.0;
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::RestorePrefix {
                        slot_idx,
                        key: leaf_key,
                        parts,
                    })?;
                }
                crate::metrics::pfx_pool_hit(hit_len as u64, t_res.elapsed().as_micros() as u64);
                cached = hit_len;
            }
        }
    }

    // 3. Fallback to NVMe `--kv-spill` if GPU + Host pools missed (`ST-KV-018`)!
    if cached == 0 && ctx.prefix_on {
        if let Some(out) = ctx.tier.try_spill_restore_into_slot(
            ctx.dev,
            ctx.k,
            ctx.slots,
            ctx.vmm_pool,
            ctx.df2_bundle,
            slot_idx,
            &req.job.prompt_ids,
            req.job.vl_digest,
            ctx.kv_dtype,
            ctx.tp_coord,
        )? {
            match out {
                super::tier_pool::RestoreOutcome::VerbatimFull { first_tok } => {
                    req.verbatim_h_ready = true;
                    req.verbatim_first_tok = first_tok;
                    cached = p_len;
                }
                super::tier_pool::RestoreOutcome::Prefix(n) => {
                    cached = n;
                }
            }
        }
    }

    if cached > 0 {
        metrics::add(&metrics::PREFIX_HITS, 1);
        crate::metrics::record_prompt_tokens_cached(cached as u64);
        req.cur_prefill = cached;
        if ctx.sc.pen_hist_ptr_opt(slot_idx) != 0 {
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::PenHistClear { slot_idx })?;
            }
            sync_pen_hist_clear(ctx.k, ctx.sc, slot_idx)?;
        }
    } else {
        if ctx.prefix_on && req.bulk_end >= 64 {
            crate::metrics::pfx_pool_miss();
        }
        // Page work must reach the peers in the order the head does it: a deferred eviction can be
        // overtaken by another lane's prepare, or never be sent when the client hangs up first.
        vmm_prepare_slot(ctx, slot_idx, 0, p_len, other_active)?;
        // Defer only the `Reset` into the immediately following `PrefillChunk` (`ST-SERV-004`).
        req.pending_reset = true;
        ctx.slots[slot_idx].reset(ctx.k)?;
        sync_pen_hist_clear(ctx.k, ctx.sc, slot_idx)?;
        if let Some((d, _, dfl)) = ctx.df2_bundle.as_mut() {
            if slot_idx < dfl.len() {
                let dl = d.ensure_slot(dfl, slot_idx, ctx.max_seq_len)?;
                dl.pos = 0;
            }
        }
        if crate::opts::on(crate::opt!("zero-kv")) {
            let clear_rows = p_len.min(ctx.slots[slot_idx].max_seq);
            for lc in &ctx.slots[slot_idx].dsa_layers {
                ctx.k.ptx.memset_zero_async(lc.kv_ptr(), clear_rows * lc.kv_stride)?;
                if lc.idx_k_ptr() != 0 {
                    ctx.k.ptx.memset_zero_async(
                        lc.idx_k_ptr(),
                        clear_rows * crate::nemochonk::model::state::NC_IDX_K_STRIDE,
                    )?;
                }
            }
            if let Some(ref mc) = ctx.slots[slot_idx].mtp_cache {
                ctx.k.ptx.memset_zero_async(mc.kv_ptr(), clear_rows * mc.kv_stride)?;
                if mc.idx_k_ptr() != 0 {
                    ctx.k.ptx.memset_zero_async(
                        mc.idx_k_ptr(),
                        clear_rows * crate::nemochonk::model::state::NC_IDX_K_STRIDE,
                    )?;
                }
            }
        }
        req.cur_prefill = 0;
    }

    encode_uncached_req_images(ctx, req, cached)?;
    let _ = req.job.tx.send(WorkerEvent::Admitted(cached));
    req.prefill_started = true;
    ctx.busy_slots.push(slot_idx);
    Ok(())
}

fn build_chunk_vision_payload(
    req: &ActiveReq,
    dim: usize,
    c0: usize,
    c1: usize,
) -> (Option<Vec<u16>>, Option<Vec<i32>>) {
    if req.vis_emb_host.is_empty() {
        return (None, None);
    }
    let mut chunk_emb = Vec::new();
    let mut chunk_pos = Vec::new();
    for pos in c0..c1 {
        if let Some(row) = req.vis_tok_map[pos] {
            chunk_pos.push((pos - c0) as i32);
            let off = row * dim;
            chunk_emb.extend_from_slice(&req.vis_emb_host[off..off + dim]);
        }
    }
    if chunk_pos.is_empty() {
        (None, None)
    } else {
        (Some(chunk_emb), Some(chunk_pos))
    }
}

fn compute_rows_logprobs(
    ctx: &mut WorkerCtx<'_>,
    raw_rows: &[Vec<(f32, u32)>],
    chosen_toks: &[u32],
    top_n: u8,
) -> Result<Vec<crate::request_opts::TokenLogprob>> {
    let n = chosen_toks.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::LogSoftmaxStats {
            m: n,
            probe_ids: chosen_toks.to_vec(),
        })?;
    }
    let stats = log_softmax_stats_vocab_parallel(
        ctx.k,
        ctx.model,
        ctx.xport,
        ctx.sc,
        n,
        chosen_toks,
    )?;
    let mut out = Vec::with_capacity(n);
    for r in 0..n {
        let (lse, chosen_logit) = stats[r];
        let logprob = chosen_logit - lse;
        let top: Vec<(u32, f32)> = raw_rows[r]
            .iter()
            .take(top_n as usize)
            .map(|&(logit, id)| (id, logit - lse))
            .collect();
        out.push(crate::request_opts::TokenLogprob {
            token_id: chosen_toks[r],
            logprob,
            top,
        });
    }
    Ok(out)
}

fn compute_row_logprob(
    ctx: &mut WorkerCtx<'_>,
    row_cands: &[(f32, u32)],
    chosen_tok: u32,
    top_n: u8,
) -> Result<crate::request_opts::TokenLogprob> {
    let mut v = compute_rows_logprobs(ctx, &[row_cands.to_vec()], &[chosen_tok], top_n)?;
    Ok(v.pop().unwrap())
}

fn chunk_needs_df2_taps(ctx: &WorkerCtx<'_>, req: &ActiveReq, c1: usize, p_len: usize) -> bool {
    let Some((ref d, _, _)) = ctx.df2_bundle else {
        return false;
    };
    if d.has_full_or_linear_layers() {
        return true;
    }
    let win = d.tail_ctx_window();
    if c1 > p_len.saturating_sub(win) {
        return true;
    }
    if !ctx.prefix_on {
        return false;
    }
    let mut next_ckpt = usize::MAX;
    if ctx.tier.tail_ckpt_mode != 0 && req.bulk_end >= c1 && req.bulk_end >= 64 {
        next_ckpt = next_ckpt.min(req.bulk_end);
    }
    if ctx.tier.tail_ckpt_mode != 3 {
        if let Some(&b) = req.prefix_boundaries.iter().find(|&&b| b >= c1) {
            next_ckpt = next_ckpt.min(b);
        }
    }
    let coarse_min = c1.max(super::tier_pool::COARSE_GRID_CKPT_STRIDE);
    let coarse_next =
        coarse_min.div_ceil(super::tier_pool::COARSE_GRID_CKPT_STRIDE) * super::tier_pool::COARSE_GRID_CKPT_STRIDE;
    next_ckpt = next_ckpt.min(coarse_next);
    c1 > next_ckpt.saturating_sub(win)
}

/// Bridge a restored verbatim Phase-B prefix snapshot (`mtp_seq_len + 1 == c0`) up to `c0`
/// using the snapshot's saved `slot_h_final`/`slot_h_mtp` paired with `prompt_ids[c0]`.
/// Must run BEFORE `save_h_final_row_to_slot` overwrites `slot_h_final`/`slot_h_mtp`!
fn prime_mtp_prefill_bridge_prev(
    ctx: &mut WorkerCtx<'_>,
    slot_idx: usize,
    prompt_ids: &[u32],
    c0: usize,
) -> Result<()> {
    if !ctx.mtp_on || ctx.model.mtp.is_none() || c0 == 0 || c0 >= prompt_ids.len() {
        return Ok(());
    }
    if ctx.slots[slot_idx].mtp_seq_len + 1 == c0 && c0 <= ctx.slots[slot_idx].max_seq {
        let bridge_tok = [prompt_ids[c0] as i32];
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::MtpStep {
                slot_idx,
                tok_ids_shifted: bridge_tok.to_vec(),
                h_src: 2,
                h_row_off: 0,
                compute_last_logits: false,
                use_graph: false,
            })?;
        }
        let slot_h_ptr = dp(&ctx.slots[slot_idx].slot_h_final);
        forward_mtp_step(
            ctx.k,
            ctx.model,
            ctx.xport,
            &mut ctx.slots[slot_idx],
            ctx.sc,
            &bridge_tok,
            slot_h_ptr,
            false,
        )?;
    }
    Ok(())
}

/// Seed bundled MTP KV (KV-only write: skips attention, `wo`, AllReduce & MoE FFN) for trunk
/// prefill chunk `[c0 .. c1)` whose trunk hidden states reside at `sc.h_final[h_row_off ..]`
/// (automatically remapped to `sc.mtp_h_fused` when 3-tap fusion is active).
/// - Bulk chunk (`c1 < prompt_ids.len()`): writes `[c0 .. c1)` -> `mtp_seq_len == c1`.
/// - Final chunk (`c1 == prompt_ids.len()`): writes `[c0 .. c1 - 1)` -> `mtp_seq_len == p_len - 1`.
fn prime_mtp_prefill_chunk(
    ctx: &mut WorkerCtx<'_>,
    slot_idx: usize,
    prompt_ids: &[u32],
    c0: usize,
    c1: usize,
    h_row_off: usize,
) -> Result<()> {
    if !ctx.mtp_on || ctx.model.mtp.is_none() || c1 <= c0 {
        return Ok(());
    }
    let p_len = prompt_ids.len();
    let mtp_end = if c1 < p_len { c1 } else { c1.saturating_sub(1) };
    if mtp_end <= c0 || ctx.slots[slot_idx].mtp_seq_len != c0 {
        return Ok(());
    }
    let room = ctx.slots[slot_idx].max_seq.saturating_sub(c0);
    let n_write = (mtp_end - c0).min(room);
    if n_write == 0 {
        return Ok(());
    }
    let shifted: Vec<i32> = prompt_ids[c0 + 1..c0 + 1 + n_write]
        .iter()
        .map(|&t| t as i32)
        .collect();
    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::MtpStep {
            slot_idx,
            tok_ids_shifted: shifted.clone(),
            h_src: 0,
            h_row_off,
            compute_last_logits: false,
            use_graph: false,
        })?;
    }
    let h_ptr = dp(&ctx.sc.h_final) + (h_row_off * ctx.model.cfg.dim * 2) as u64;
    forward_mtp_step(
        ctx.k,
        ctx.model,
        ctx.xport,
        &mut ctx.slots[slot_idx],
        ctx.sc,
        &shifted,
        h_ptr,
        false,
    )?;
    Ok(())
}

fn step_prefill_chunk(
    ctx: &mut WorkerCtx<'_>,
    req: &mut ActiveReq,
    n_decoding: usize,
) -> Result<Option<EndReason>> {
    let slot_idx = req.slot_idx;
    let p_len = req.job.prompt_ids.len();
    let dim = ctx.model.cfg.dim;
    let solo_chunk = resolve_prefill_solo_chunk(ctx.model.shard.world);
    let interleave_chunk = NC_INTERLEAVE_CHUNK.min(solo_chunk);
    let chunk_cap = crate::kelly_sched::prefill_chunk_size(
        ctx.chunk_mode,
        solo_chunk,
        interleave_chunk,
        n_decoding,
    );

    // Phase A: prefill `[cur_prefill .. bulk_end)` without computing logits, seeding MTP KV in lockstep
    // and saving `PFXPOOL2` checkpoints at semantic turn boundaries (`[/SYSTEM_PROMPT]`, `</s>`, `[/TOOL_RESULTS]`),
    // coarse 4096-token checkpoints (`solo_chunk`-aligned), and `bulk_end`!
    // `--prefix-tail-ckpt 3` (`ST-PF-024`) skips forced mid-prompt semantic splits (`next_bnd`)
    // so prefill stays on peak-width `chunk_cap` stripes while still saving coarse & tail snapshots.
    if req.cur_prefill < req.bulk_end {
        let next_bnd = if ctx.tier.tail_ckpt_mode == 3 {
            None
        } else {
            req.prefix_boundaries
                .iter()
                .copied()
                .find(|&b| b > req.cur_prefill && b < req.bulk_end)
        };
        let target_end = next_bnd.unwrap_or(req.bulk_end);
        let rem = target_end - req.cur_prefill;
        let take = if rem <= chunk_cap + NC_TAIL_MERGE {
            rem
        } else {
            chunk_cap
        };
        let c0 = req.cur_prefill;
        let mut c1 = c0 + take;
        if c1 < target_end && !req.job.image_spans.is_empty() {
            for &(_, tok_start, n_toks) in &req.job.image_spans {
                let tok_end = tok_start + n_toks;
                if tok_start < c1 && c1 < tok_end {
                    if tok_end <= target_end && tok_end - c0 <= chunk_cap + NC_TAIL_MERGE {
                        c1 = tok_end;
                    } else if tok_start > c0 {
                        c1 = tok_start;
                    }
                    break;
                }
            }
        }
        let chunk_ids: Vec<i32> = req.job.prompt_ids[c0..c1].iter().map(|&t| t as i32).collect();
        let (vis_emb, vis_pos) = build_chunk_vision_payload(req, dim, c0, c1);
        let vis_slice = vis_emb.as_deref().unwrap_or(&[]);
        crate::l2_pin::set_persisting_l2_phase(ctx.dev, false);
        let need_df2_taps = chunk_needs_df2_taps(ctx, req, c1, p_len);
        let df2_commit_p0 = (ctx.df2_bundle.is_some() && need_df2_taps).then_some(c0);
        let reset_before = std::mem::take(&mut req.pending_reset);
        if let Some(c) = ctx.tp_coord.as_mut() {
            // `ST-VIS-010`: Rank 0 distributes vision embeddings via RDMA splice in trunk; zero TCP blob.
            c.broadcast(&TpOp::PrefillChunk {
                slot_idx,
                tok_ids: chunk_ids.clone(),
                vis_emb_raw_len: 0,
                vis_chunk_pos: vis_pos.clone(),
                compute_last_logits: false,
                df2_commit_p0,
                reset_before,
            })?;
        }
        let vis_dev = if !vis_slice.is_empty() {
            Some(ctx.dev.htod_sync_copy(vis_slice)?)
        } else {
            None
        };
        let tap_spec = df2_commit_p0.and(ctx.df2_bundle.as_ref()).map(|(d, dw, _)| d.tap_spec(dw));
        forward_trunk_prefill_chunk_with_taps(
            ctx.k,
            ctx.model,
            ctx.xport,
            &mut ctx.slots[slot_idx],
            ctx.sc,
            &chunk_ids,
            vis_dev.as_ref().map(|b| dp(b)),
            vis_pos.as_deref(),
            0,
            false,
            tap_spec,
        )?;
        if let (Some(_), Some((d, dw, dfl))) = (df2_commit_p0, ctx.df2_bundle.as_mut()) {
            d.ensure_slot_and_cap(ctx.k, dfl, slot_idx, ctx.max_seq_len, c1)?;
            d.commit_ctx_from_ptr(
                ctx.k,
                dw,
                dfl[slot_idx].as_mut().unwrap(),
                dp(&dw.taps_bf16),
                c1 - c0,
                c0,
            )?;
            d.update_nonlocal_dsa_from_sc(
                ctx.k,
                dw,
                dfl,
                dp(&ctx.sc.dsa_topk_idx),
                ctx.model.cfg.dsa.topk,
                &[(slot_idx, (c1 - c0 - 1) as i32, c1)],
            )?;
        }
        // Seed bundled MTP KV with exact shifted prompt tokens `prompt_ids[c0+1..c1+1]` paired with `sc.h_final[0..c1-c0]`!
        prime_mtp_prefill_bridge_prev(ctx, slot_idx, &req.job.prompt_ids, c0)?;
        prime_mtp_prefill_chunk(ctx, slot_idx, &req.job.prompt_ids, c0, c1, 0)?;
        req.cur_prefill = c1;
        let tail_hit = c1 == req.bulk_end && req.bulk_end >= 64 && ctx.tier.tail_ckpt_mode != 0;
        let coarse_hit = c1 >= 4096 && !super::tier_pool::collect_coarse_grid_marks(c0, c1).is_empty();
        let hit_boundary = tail_hit || coarse_hit || next_bnd == Some(c1);
        if hit_boundary {
            let snap_toks = req.job.prompt_ids[..c1].to_vec();
            let end_inst = ctx.tok.special_ids.end_inst;
            let user_end = req.job.prompt_ids.iter().rposition(|&t| t == end_inst).map_or(0, |p| p + 1);
            ctx.tier.last_user_end = user_end;
            // The ends of the system prompt and of the tool list are always kept: other conversations share them.
            let shared_end = req.prefix_boundaries.first() == Some(&c1)
                || req.job.prompt_ids[c1 - 1] == ctx.tok.special_ids.end_available_tools;
            ctx.tier.link_step = if shared_end { 0 } else { super::tier_pool::link_step(req.bulk_end) };
            // The next turn starts at one of these two; a grid point or a boundary in between is only a fallback.
            let must_keep = tail_hit || c1 == user_end || c1 + 1 == user_end;
            save_prefix_checkpoint(ctx, slot_idx, &snap_toks, req.job.vl_digest, must_keep);
        }
        return Ok(None);
    }

    // Phase B: final prompt token(s) `[cur_prefill .. p_len)` -> sample first generated token
    // (or fast verbatim `first_tok`/`slot_h_final` replay when `req.verbatim_h_ready`, `ST-PF-025`!).
    let (raw_first, lp) = if req.verbatim_h_ready {
        req.mtp_h_primed = true;
        let need_topk = req.job.sample.temperature > 0.0
            || req.job.logprobs.is_some()
            || has_penalties(&req.job.sample)
            || req.schema_tr.is_some();
        if !need_topk && req.generated >= req.job.min_tokens {
            if let Some(ft) = req.verbatim_first_tok {
                (ft, None)
            } else {
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::CopySlotHFinalToScRow { slot_idx, sc_row: 0 })?;
                }
                let dst = dp(&ctx.sc.h_final);
                ctx.k
                    .ptx
                    .dtod_async(dst, dp(&ctx.slots[slot_idx].slot_h_final), dim * 2)?;
                sample_single_logit_row(ctx, req)?
            }
        } else {
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::CopySlotHFinalToScRow { slot_idx, sc_row: 0 })?;
            }
            let dst = dp(&ctx.sc.h_final);
            ctx.k
                .ptx
                .dtod_async(dst, dp(&ctx.slots[slot_idx].slot_h_final), dim * 2)?;
            ctx.k.lm_head_f32(&ctx.model.output, dp(&ctx.sc.h_final), dp(&ctx.sc.logits_f32), 1)?;
            if let Some(st) = req.schema_tr.as_ref() {
                if let Some(mask) = st.allowed_bitset() {
                    let row_masks = vec![Some((*mask).clone())];
                    if let Some(c) = ctx.tp_coord.as_mut() {
                        c.broadcast(&TpOp::SchemaMask {
                            row_masks: row_masks.clone(),
                        })?;
                    }
                    apply_schema_mask_rows(ctx.k, ctx.model, ctx.sc, &row_masks)?;
                }
            }
            if req.generated < req.job.min_tokens && !req.job.eos_ids.is_empty() {
                let eos_ids = req.job.eos_ids.clone();
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::MaskEos {
                        eos_ids: eos_ids.clone(),
                        rows: vec![0],
                    })?;
                }
                mask_eos_rows(ctx.k, ctx.model, ctx.sc, &eos_ids, &[0])?;
            }
            sample_single_logit_row(ctx, req)?
        }
    } else {
        let c0 = req.cur_prefill;
        let c1 = p_len;
        let chunk_ids: Vec<i32> = req.job.prompt_ids[c0..c1].iter().map(|&t| t as i32).collect();
        let (vis_emb, vis_pos) = build_chunk_vision_payload(req, dim, c0, c1);
        let vis_slice = vis_emb.as_deref().unwrap_or(&[]);
        crate::l2_pin::set_persisting_l2_phase(ctx.dev, false);
        let df2_commit_p0 = ctx.df2_bundle.is_some().then_some(c0);
        let reset_before = std::mem::take(&mut req.pending_reset);
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::PrefillChunk {
                slot_idx,
                tok_ids: chunk_ids.clone(),
                vis_emb_raw_len: 0,
                vis_chunk_pos: vis_pos.clone(),
                compute_last_logits: true,
                df2_commit_p0,
                reset_before,
            })?;
        }
        let vis_dev = if !vis_slice.is_empty() {
            Some(ctx.dev.htod_sync_copy(vis_slice)?)
        } else {
            None
        };
        let tap_spec = ctx.df2_bundle.as_ref().map(|(d, dw, _)| d.tap_spec(dw));
        forward_trunk_prefill_chunk_with_taps(
            ctx.k,
            ctx.model,
            ctx.xport,
            &mut ctx.slots[slot_idx],
            ctx.sc,
            &chunk_ids,
            vis_dev.as_ref().map(|b| dp(b)),
            vis_pos.as_deref(),
            0,
            true,
            tap_spec,
        )?;
        if let Some((d, dw, dfl)) = ctx.df2_bundle.as_mut() {
            d.ensure_slot_and_cap(ctx.k, dfl, slot_idx, ctx.max_seq_len, c1)?;
            d.commit_ctx_from_ptr(
                ctx.k,
                dw,
                dfl[slot_idx].as_mut().unwrap(),
                dp(&dw.taps_bf16),
                c1 - c0,
                c0,
            )?;
            d.update_nonlocal_dsa_from_sc(
                ctx.k,
                dw,
                dfl,
                dp(&ctx.sc.dsa_topk_idx),
                ctx.model.cfg.dsa.topk,
                &[(slot_idx, (c1 - c0 - 1) as i32, c1)],
            )?;
        }
        req.cur_prefill = c1;

        // Prime bundled MTP KV on the final prompt chunk `[c0 .. p_len - 1)` BEFORE
        // `save_h_final_row_to_slot` overwrites `slot_h_final`/`slot_h_mtp`, ensuring
        // `mtp_seq_len == p_len - 1` at decode start even for single-chunk prompts `<= 4096`!
        prime_mtp_prefill_bridge_prev(ctx, slot_idx, &req.job.prompt_ids, c0)?;
        prime_mtp_prefill_chunk(ctx, slot_idx, &req.job.prompt_ids, c0, c1, 0)?;

        let last_h_row = chunk_ids.len() - 1;
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::SaveSlotHFinal {
                slot_idx,
                row_idx: last_h_row,
            })?;
        }
        save_h_final_row_to_slot(ctx.k, &ctx.slots[slot_idx], ctx.sc, last_h_row)?;
        req.mtp_h_primed = true;

        if let Some(st) = req.schema_tr.as_ref() {
            if let Some(mask) = st.allowed_bitset() {
                let row_masks = vec![Some((*mask).clone())];
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::SchemaMask {
                        row_masks: row_masks.clone(),
                    })?;
                }
                apply_schema_mask_rows(ctx.k, ctx.model, ctx.sc, &row_masks)?;
            }
        }
        if req.generated < req.job.min_tokens && !req.job.eos_ids.is_empty() {
            let eos_ids = req.job.eos_ids.clone();
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::MaskEos {
                    eos_ids: eos_ids.clone(),
                    rows: vec![0],
                })?;
            }
            mask_eos_rows(ctx.k, ctx.model, ctx.sc, &eos_ids, &[0])?;
        }

        let (r_first, r_lp) = sample_single_logit_row(ctx, req)?;
        (r_first, r_lp)
    };
    let tok_out = crate::think_budget::filter_tok(&mut req.tb, raw_first);
    req.cur_tok = tok_out;
    req.observe_content_hint(&[tok_out], ctx.tok, ctx.df2_bundle.is_some());
    req.phase = ReqPhase::Decode;
    // ST-SERV-018: emit FirstToken BEFORE heavy GPU PrefixPool snapshot & penalty/CopySpan commits!
    let end_reason = req.emit_tok_lp(tok_out, lp);
    if !req.verbatim_h_ready && ctx.prefix_on && p_len >= 64 && p_len <= PREFIX_CACHE_MAX_TOKENS {
        let greedy_clean = (req.job.sample.temperature <= 0.0
            && !has_penalties(&req.job.sample)
            && req.schema_tr.is_none()
            && req.job.logprobs.is_none())
        .then_some(raw_first);
        save_prefix_checkpoint_ex(ctx, slot_idx, &req.job.prompt_ids, req.job.vl_digest, true, greedy_clean, true);
    }
    if has_penalties(&req.job.sample) {
        let up = vec![(slot_idx, vec![tok_out])];
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::PenHistBump { updates: up.clone() })?;
        }
        pen_hist_bump_batch(ctx.k, ctx.model, ctx.sc, &up)?;
    }
    if let Some(bg) = req.pending_copy.take() {
        req.copy_span = Some(bg.join());
    }
    if let Some(cs) = req.copy_span.as_mut() {
        cs.commit(None, 0, &[tok_out]);
    }
    Ok(end_reason)
}

fn sample_single_logit_row(
    ctx: &mut WorkerCtx<'_>,
    req: &mut ActiveReq,
) -> Result<(u32, Option<crate::request_opts::TokenLogprob>)> {
    let want_lp = req.job.logprobs.is_some();
    let need_topk = req.job.sample.temperature > 0.0
        || want_lp
        || (req.job.sample.repetition_penalty - 1.0).abs() > 1e-6
        || req.job.sample.frequency_penalty.abs() > 1e-6
        || req.job.sample.presence_penalty.abs() > 1e-6;

    if !need_topk {
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::Argmax { m: 1 })?;
        }
        let res = argmax_vocab_parallel(ctx.k, ctx.model, ctx.xport, ctx.sc, 1)?;
        return Ok((res[0].0, None));
    }

    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::Topk64 { m: 1, k_top: 64 })?;
    }
    let mut rows = topk64_vocab_parallel(ctx.k, ctx.model, ctx.xport, ctx.sc, 1, 64)?;
    let raw_for_lp = if want_lp { Some(rows[0].clone()) } else { None };
    apply_penalties_sparse(&mut rows[0], Some(&req.token_counts), &[], &req.job.sample);
    let dist = build_target_dist(&rows[0], &req.job.sample);
    let chosen = sample_from_dist(&dist, req.rng.next_f32());
    let lp = if let (Some(top_n), Some(ref cands)) = (req.job.logprobs, raw_for_lp) {
        Some(compute_row_logprob(ctx, cands, chosen, top_n)?)
    } else {
        None
    };
    Ok((chosen, lp))
}

/// Propose up to `K` speculative draft tokens (100% lossless at BOTH `T == 0` AND `T > 0`!):
///   1. Copy-Span / Copy-Record / Copy-Prefill / Suffix Automaton
///   2. Bundled 1-layer MoE `MTP` (`depth = 1..=3`, default `3`) with `ST-SAMP-014` Two-Stage
///      NVFP4 + exact `bf12` Top-256 re-rank & batched single-RPC `TpOp::MtpDraftStep`!
/// Returns `(drafts, qdists, used_copy, copy_prop, mtp_draft_info)` where `mtp_draft_info` is
/// `Some((mtp_start, mtp_written))` when MTP ran (defers `mtp_seq_len` fixup to `PostVerifyCommit`!).
#[allow(clippy::type_complexity)]
fn spec_budget_for_req(ctx: &WorkerCtx<'_>, req: &ActiveReq) -> (usize, bool) {
    let state = &ctx.slots[req.slot_idx];
    let rem_new = req.job.max_new_tokens.saturating_sub(req.generated);
    let max_room = crate::think_budget::clamp_drafts(
        rem_new
            .saturating_sub(1)
            .min(NC_MAX_VERIFY - 1)
            .min(state.max_seq.saturating_sub(state.seq_len + 2)),
        req.tb.as_ref(),
    );
    let reprobe_ok = !ctx.reprobe_on
        || (req.reprobe.phase != crate::mtp_reprobe::Phase::Off
            && !req.reprobe.confirm_pending
            && !req.seed_plain_probe);
    let can_spec = max_room >= 1
        && req.schema_tr.as_ref().map_or(true, |st| !st.is_masking())
        && reprobe_ok;
    (max_room, can_spec)
}

#[allow(clippy::type_complexity)]
fn try_tier1_copy_drafts(
    ctx: &mut WorkerCtx<'_>,
    req: &mut ActiveReq,
    max_room: usize,
) -> Option<(Vec<u32>, Vec<Vec<(u32, f32)>>, Option<crate::copy_span::Proposal>)> {
    let vocab_sz = ctx.model.cfg.vocab_size;
    if let Some(cs) = req.copy_span.as_mut() {
        let cap_w = if ctx.copy_prefill_on {
            crate::copy_prefill::offered_len(
                1,
                ctx.copy_prefill_max_rows,
                NC_MAX_VERIFY - 1,
                cs.cursor_left(),
                max_room,
            )
            .max(max_room.min(15))
        } else {
            max_room.min(15)
        };
        let isolate_hist = req.job.sample.seed_explicit || req.job.sample.temperature <= 0.0;
        let prop_opt = cs
            .propose_span(cap_w.min(max_room))
            .or_else(|| {
                let rec = if isolate_hist {
                    None
                } else {
                    ctx.copy_rec.as_mut()
                };
                cs.propose_with(cap_w.min(max_room), rec)
            });
        if let Some(p) = prop_opt {
            let valid_len = p.tokens.iter().take_while(|&&t| (t as usize) < vocab_sz).count();
            if valid_len > 0 {
                let toks = p.tokens[..valid_len].to_vec();
                let qd: Vec<Vec<(u32, f32)>> = toks.iter().map(|&t| vec![(t, 1.0)]).collect();
                return Some((toks, qd, Some(p)));
            }
        }
    }
    None
}

#[allow(clippy::type_complexity)]
fn build_spec_drafts_after_copy(
    ctx: &mut WorkerCtx<'_>,
    req: &mut ActiveReq,
    max_room: usize,
    can_spec: bool,
) -> Result<(
    Vec<u32>,
    Vec<Vec<(u32, f32)>>,
    bool,
    Option<crate::copy_span::Proposal>,
    Option<(usize, usize)>,
)> {
    let slot_idx = req.slot_idx;
    if !can_spec {
        return Ok((Vec::new(), Vec::new(), false, None, None));
    }
    if let Some((toks, qd, prop)) = try_tier1_copy_drafts(ctx, req, max_room) {
        return Ok((toks, qd, true, prop, None));
    }
    let vocab_sz = ctx.model.cfg.vocab_size;

    // Tier 1B: Zero-cost periodic integer/numbering continuation draft (`ST-SPEC-049`)
    if let Some(toks) = super::int_draft::propose_periodic_int_draft(
        &req.full_ctx,
        &ctx.int_tbl,
        ctx.tok,
        vocab_sz,
        max_room.min(15),
    ) {
        let qd: Vec<Vec<(u32, f32)>> = toks.iter().map(|&t| vec![(t, 1.0)]).collect();
        return Ok((toks, qd, true, None, None));
    }

    // Tier 1C: Long exact Suffix-Automaton match (`mlen >= 10`) outperforming cold neural guessing
    if ctx.suffix_on {
        let sam_cap = max_room.min(crate::suffix_draft::MAX_SAM_CHAIN);
        let (mut mlen, mut toks) = req.sam.propose_chain(&req.full_ctx, 10, sam_cap);
        if mlen < 10 && !req.job.sample.seed_explicit && req.job.sample.temperature > 0.0 {
            if let Some(gsam) = ctx.global_sam.as_ref() {
                let (gm, gt) = gsam.propose_chain(&req.full_ctx, 10, sam_cap);
                if gm >= 10 {
                    mlen = gm;
                    toks = gt;
                }
            }
        }
        if mlen >= 10 {
            let valid_len = toks.iter().take_while(|&&t| (t as usize) < vocab_sz).count();
            if valid_len >= 2 {
                let sl = toks[..valid_len].to_vec();
                let qd: Vec<Vec<(u32, f32)>> = sl.iter().map(|&t| vec![(t, 1.0)]).collect();
                return Ok((sl, qd, true, None, None));
            }
        }
    }

    // Tier 2A: External DFlash2 block-diffusion drafter (lossless at BOTH T == 0 AND T > 0!)
    // When bundled MTP is also loaded (`hybrid` mode), route to DFlash2 only when `req.prefer_df2`
    // is active (JSON sniff promotion or MTP high-acceptance streak).
    let has_mtp_ready = ctx.mtp_on && ctx.model.mtp.is_some() && req.mtp_h_primed;
    let try_df2_now = ctx.df2_bundle.is_some() && (!has_mtp_ready || req.prefer_df2);
    if try_df2_now {
        let cur_seq = ctx.slots[slot_idx].seq_len;
        let full_head = ctx.df2_full_head;
        let df2_ready = ctx
            .df2_bundle
            .as_ref()
            .and_then(|(_, _, dfl)| dfl[slot_idx].as_ref())
            .is_some_and(|dl| dl.pos == cur_seq);
        if df2_ready {
            let (blk_len, cap, carry_opt) = {
                let d = &ctx.df2_bundle.as_ref().unwrap().0;
                let (b_use, c_use) = if req.df2_json_burst || req.df2_probe_rounds > 0 {
                    let burst_max = d.block;
                    let c = max_room.min(burst_max.saturating_sub(1));
                    (burst_max.min(c + 1).max(2), c)
                } else {
                    let (b_ema, c_ema) =
                        adapt_df2_blk_len(d.block, max_room, req.df2_last_acc, req.df2_ema_acc);
                    if req.df2_last_acc.is_some() {
                        let (_, c_surv) = ctx.spec_policy.recommend_df2_window(
                            d.block,
                            max_room,
                            req.job.sample.temperature <= 0.0,
                        );
                        let c_pick = c_ema.min(c_surv.max(4)).min(max_room);
                        let b_pick = super::policy::ceil_verify_bucket(1 + c_pick).clamp(2, d.block);
                        (b_pick.max(b_ema).min(d.block), c_pick.min(b_pick - 1))
                    } else {
                        (b_ema, c_ema)
                    }
                };
                let co = if d.v25.is_some() {
                    build_df2_carry_in(&[req], b_use - 1)
                } else {
                    None
                };
                (b_use, c_use, co)
            };
            if cap >= 1 {
                let oov_ring = req.oov_ring.clone();
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::Df2DraftBatched {
                        slot_ids: vec![slot_idx],
                        anchors: vec![req.cur_tok],
                        p0s: vec![cur_seq],
                        blk_len,
                        cap,
                        use_full_head: full_head,
                        temps: vec![req.job.sample.temperature],
                        top_ps: vec![req.job.sample.top_p],
                        min_ps: vec![req.job.sample.min_p],
                        top_ks: vec![req.job.sample.top_k],
                        carry: carry_opt.clone(),
                        oov_tokens: vec![oov_ring.clone()],
                    })?;
                }
                let seed = req.rng.next_u64();
                let tc_slice = [Some(&req.token_counts)];
                let (d, dw, dfl) = ctx.df2_bundle.as_mut().unwrap();
                d.set_oov_rows(ctx.k, ctx.model, dw, &[oov_ring.as_slice()])?;
                let mut res = d.draft_batched_ex(
                    ctx.k,
                    ctx.model,
                    ctx.xport,
                    dw,
                    dfl,
                    &[slot_idx],
                    &[req.cur_tok],
                    &[cur_seq],
                    blk_len,
                    cap,
                    &[req.job.sample.temperature],
                    &[req.job.sample.top_p],
                    &[req.job.sample.min_p],
                    &[req.job.sample.top_k],
                    &[req.job.sample.repetition_penalty],
                    &[req.job.sample.frequency_penalty],
                    &[req.job.sample.presence_penalty],
                    &[seed],
                    Some(&tc_slice),
                    None,
                    full_head,
                    carry_opt.as_ref(),
                )?;
                if let Some(dr) = res.pop() {
                    let valid_len = dr.toks.iter().take_while(|&&t| (t as usize) < vocab_sz).count();
                    if valid_len > 0 {
                        req.last_neural_was_df2 = true;
                        let toks = dr.toks[..valid_len].to_vec();
                        let qd = dr.q_cands[..valid_len].to_vec();
                        return Ok((toks, qd, false, None, None));
                    }
                }
            }
        }
    }

    // Tier 2B: Bundled 1-layer MoE MTP (`depth = 1..=7`, CUDA-Graphed Two-Stage FR-Spec+DynOOV, `T == 0` & `T > 0`!)
    if ctx.mtp_on && ctx.model.mtp.is_some() && req.mtp_h_primed {
        req.last_neural_was_df2 = false;
        let depth = req.mtp_dyn.depth().min(ctx.mtp_depth).min(max_room);
        if depth >= 1 {
            let mtp_start = ctx.slots[slot_idx].mtp_seq_len;
            let oov_ring = req.oov_ring.clone();
            let has_pen_solo = has_penalties(&req.job.sample);
            let can_gpu_mtp = !(has_pen_solo && ctx.xport.world > 1)
                && ctx.model.draft_head.is_some()
                && !matches!(
                    ctx.model.output,
                    crate::nemochonk::gpu::weights::NemoChonkDenseDev::Nvfp4 { .. }
                )
                && mtp_start + depth <= ctx.slots[slot_idx].max_seq;

            let mut drafts = Vec::with_capacity(depth);
            let mut qdists = Vec::with_capacity(depth);
            let mut mtp_written = 0usize;

            if can_gpu_mtp {
                // ST-SPEC-011 Solo MTP Non-Sync GPU Loop: ONE batched RPC + zero inter-step host sync!
                let mut rngs = [req.rng.state];
                let slot_idxs = [slot_idx];
                let anchors = [req.cur_tok as i32];
                let max_ds = [depth.min(8)];
                let temps = [req.job.sample.temperature];
                let top_ps = [req.job.sample.top_p];
                let min_ps = [req.job.sample.min_p];
                let top_ks = [req.job.sample.top_k];
                let rep_pens = [req.job.sample.repetition_penalty];
                let freq_pens = [req.job.sample.frequency_penalty];
                let pres_pens = [req.job.sample.presence_penalty];
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::BatchedMtpDraftGpu {
                        slot_idxs: slot_idxs.to_vec(),
                        anchors: anchors.to_vec(),
                        max_d_per_lane: max_ds.to_vec(),
                        temps: temps.to_vec(),
                        top_ps: top_ps.to_vec(),
                        min_ps: min_ps.to_vec(),
                        top_ks: top_ks.to_vec(),
                        rep_pens: rep_pens.to_vec(),
                        freq_pens: freq_pens.to_vec(),
                        pres_pens: pres_pens.to_vec(),
                        rng_states: rngs.to_vec(),
                        conf_stop: ctx.mtp_conf_stop,
                        oov_tokens: vec![oov_ring.clone()],
                    })?;
                }
                ctx.sc.upload_oov_rows(ctx.k, ctx.model, &[oov_ring.as_slice()])?;
                let g_opt = if ctx.graphs_on { Some(&mut *ctx.graphs) } else { None };
                let (mut d_out, mut q_out, _, written_out) = forward_mtp_batched_draft_gpu(
                    ctx.k,
                    ctx.model,
                    ctx.xport,
                    ctx.slots,
                    ctx.sc,
                    &slot_idxs,
                    &anchors,
                    &max_ds,
                    &temps,
                    &top_ps,
                    &min_ps,
                    &top_ks,
                    &rep_pens,
                    &freq_pens,
                    &pres_pens,
                    &mut rngs,
                    ctx.mtp_conf_stop,
                    g_opt,
                )?;
                req.rng.state = rngs[0];
                if let Some(ds) = d_out.pop() {
                    drafts = ds;
                }
                if let Some(qs) = q_out.pop() {
                    qdists = qs;
                }
                mtp_written = written_out.first().copied().unwrap_or(0);
            } else {
                let mut prev_tok = req.cur_tok;
                let use_graph = ctx.graphs_on;
                let greedy_draft = req.job.sample.temperature <= 0.0;
                let conf_stop = ctx.mtp_conf_stop;
                let k_top = if greedy_draft {
                    if conf_stop > 0.0 { 8 } else { 1 }
                } else {
                    64
                };
                let mut cum_p = 1.0f32;
                ctx.sc.upload_oov_rows(ctx.k, ctx.model, &[oov_ring.as_slice()])?;

                for d in 0..depth {
                    let h_src: u8 = if d == 0 { 2 } else { 1 };
                    if let Some(c) = ctx.tp_coord.as_mut() {
                        c.broadcast(&TpOp::MtpDraftStep {
                            slot_idx,
                            tok_id: prev_tok as i32,
                            h_src,
                            use_graph,
                            k_top,
                            oov_tokens: if d == 0 { oov_ring.clone() } else { Vec::new() },
                        })?;
                    }
                    let g_opt = if use_graph { Some(&mut *ctx.graphs) } else { None };
                    forward_mtp_step_graphed(
                        ctx.k,
                        ctx.model,
                        ctx.xport,
                        &mut ctx.slots[slot_idx],
                        ctx.sc,
                        prev_tok as i32,
                        h_src,
                        true,
                        g_opt,
                        slot_idx,
                    )?;
                    mtp_written += 1;

                    let mut cands = draft_sample_from_rerank(ctx.k, ctx.model, ctx.xport, ctx.sc, k_top)?;
                    if cands.is_empty() {
                        break;
                    }
                    let p_draft = if greedy_draft {
                        let tid = cands[0].1;
                        if (tid as usize) >= vocab_sz {
                            break;
                        }
                        let max_l = cands[0].0;
                        let mut sum_e = 0.0f32;
                        for &(lv, _) in &cands {
                            sum_e += (lv - max_l).exp();
                        }
                        drafts.push(tid);
                        qdists.push(vec![(tid, 1.0)]);
                        prev_tok = tid;
                        1.0 / sum_e.max(1.0)
                    } else {
                        apply_penalties_sparse(
                            &mut cands,
                            Some(&req.token_counts),
                            &drafts,
                            &req.job.sample,
                        );
                        let qd = build_target_dist(&cands, &req.job.sample);
                        let tid = sample_from_dist(&qd, req.rng.next_f32());
                        if (tid as usize) >= vocab_sz {
                            break;
                        }
                        let pd = qd.iter().find(|&&(id, _)| id == tid).map_or(0.0, |&(_, p)| p);
                        drafts.push(tid);
                        qdists.push(qd);
                        prev_tok = tid;
                        pd
                    };
                    cum_p *= p_draft;
                    let eff_stop = if d >= 2 && conf_stop > 0.0 {
                        conf_stop.max(0.30)
                    } else {
                        conf_stop
                    };
                    if d + 1 < depth && eff_stop > 0.0 && cum_p < eff_stop {
                        break;
                    }
                }
            }

            // Optional zero-cost suffix extension on top of MTP drafts (kept <= 7 drafts = m <= 8 precaptured tile!)
            let ext_cap = 7usize
                .saturating_sub(drafts.len())
                .min(max_room.saturating_sub(drafts.len()))
                .min(4);
            if ctx.suffix_on && ext_cap > 0 {
                let mut query = req.full_ctx[req.full_ctx.len().saturating_sub(64)..].to_vec();
                query.extend_from_slice(&drafts);
                let (_, sam_ext) = req.sam.propose_chain(&query, 5, ext_cap);
                let ext = if !sam_ext.is_empty() {
                    sam_ext
                } else {
                    let isolate_hist =
                        req.job.sample.seed_explicit || req.job.sample.temperature <= 0.0;
                    crate::suffix_draft::extend_greedy_draft(
                        &req.full_ctx,
                        &drafts,
                        ext_cap,
                        if isolate_hist { None } else { ctx.copy_rec.as_ref() },
                    )
                };
                for et in ext {
                    if (et as usize) >= vocab_sz {
                        break;
                    }
                    drafts.push(et);
                    qdists.push(vec![(et, 1.0)]);
                }
            }
            if !drafts.is_empty() {
                return Ok((drafts, qdists, false, None, Some((mtp_start, mtp_written))));
            }
            // Only rewind immediately if MTP produced 0 valid drafts!
            ctx.slots[slot_idx].mtp_seq_len = mtp_start;
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::MtpSetPos {
                    slot_idx,
                    mtp_seq_len: mtp_start,
                })?;
            }
        }
    }

    // Tier 3: Standalone zero-cost suffix automaton fallback (`SuffixAutomaton K<=31` first)
    if ctx.suffix_on {
        let (_, sam_toks) = req.sam.propose_chain(
            &req.full_ctx,
            5,
            max_room.min(crate::suffix_draft::MAX_SAM_CHAIN),
        );
        let valid_sam = sam_toks.iter().take_while(|&&t| (t as usize) < vocab_sz).count();
        if valid_sam > 0 {
            let toks = sam_toks[..valid_sam].to_vec();
            let qd: Vec<Vec<(u32, f32)>> = toks.iter().map(|&t| vec![(t, 1.0)]).collect();
            return Ok((toks, qd, true, None, None));
        }
        let isolate_hist = req.job.sample.seed_explicit || req.job.sample.temperature <= 0.0;
        let s_drafts = crate::suffix_draft::propose_from_ctx(
            &req.full_ctx,
            max_room.min(6),
            if isolate_hist { None } else { ctx.copy_rec.as_ref() },
        );
        let valid_len = s_drafts.iter().take_while(|&&t| (t as usize) < vocab_sz).count();
        if valid_len > 0 {
            let toks = s_drafts[..valid_len].to_vec();
            let qd: Vec<Vec<(u32, f32)>> = toks.iter().map(|&t| vec![(t, 1.0)]).collect();
            return Ok((toks, qd, true, None, None));
        }
    }

    Ok((Vec::new(), Vec::new(), false, None, None))
}

enum TreeSource<'a> {
    Df2(&'a crate::dflash2::round::CTreeOut),
    Sam {
        tokens: Vec<u32>,
        parent: Vec<i32>,
    },
}

/// Lossless verification for a deterministic branching `SamDag` suffix tree at `T == 0` and `T > 0`.
fn verify_sam_tree_exact<F>(
    tokens: &[u32],
    parent: &[i32],
    dist_packed: &[u64],
    dist_n: &[i32],
    temp: f32,
    mut next_u01: F,
) -> (Vec<usize>, Vec<u32>, bool)
where
    F: FnMut(usize, usize) -> f32,
{
    const SAMPLE_K_MAX: usize = 64;
    let n = tokens.len();
    let mut path = vec![0usize];
    let mut emitted = Vec::new();
    let mut u = 0usize;
    let mut took_alt = false;

    if temp < 1e-6f32 {
        loop {
            let want = (dist_packed[u * SAMPLE_K_MAX] & 0xFFFF_FFFF) as u32;
            emitted.push(want);
            let mut found = None;
            let mut child_ord = 0usize;
            for c in (u + 1)..n {
                if parent[c] == u as i32 {
                    if tokens[c] == want {
                        found = Some((c, child_ord));
                        break;
                    }
                    child_ord += 1;
                }
            }
            if let Some((w, ord)) = found {
                if ord > 0 {
                    took_alt = true;
                }
                path.push(w);
                u = w;
            } else {
                break;
            }
        }
        return (path, emitted, took_alt);
    }

    let sample_cat = |toks: &[u32], probs: &[f32], r: f32| -> u32 {
        let mut acc = 0.0f32;
        let mut last = toks[0];
        for i in 0..toks.len() {
            if probs[i] > 0.0 {
                last = toks[i];
            }
            acc += probs[i];
            if r < acc {
                return toks[i];
            }
        }
        last
    };

    let mut depth = 0usize;
    loop {
        let mut kids = [0usize; 8];
        let mut n_kids = 0usize;
        for c in (u + 1)..n {
            if parent[c] == u as i32 && n_kids < 8 {
                kids[n_kids] = c;
                n_kids += 1;
            }
        }
        let dn = (dist_n[u] as usize).clamp(1, SAMPLE_K_MAX);
        let mut p_toks = [0u32; SAMPLE_K_MAX];
        let mut p_cur = [0.0f32; SAMPLE_K_MAX];
        for s in 0..dn {
            let pk = dist_packed[u * SAMPLE_K_MAX + s];
            p_toks[s] = (pk & 0xFFFF_FFFF) as u32;
            p_cur[s] = f32::from_bits((pk >> 32) as u32);
        }
        if n_kids == 0 {
            let r = next_u01(depth, 99);
            emitted.push(sample_cat(&p_toks[..dn], &p_cur[..dn], r));
            break;
        }
        let mut accepted = None;
        for ci in 0..n_kids {
            let w = kids[ci];
            let w_tok = tokens[w];
            let p_w = (0..dn)
                .find(|&s| p_toks[s] == w_tok)
                .map_or(0.0, |s| p_cur[s])
                .clamp(0.0, 1.0);
            if next_u01(depth, ci) < p_w {
                if ci > 0 {
                    took_alt = true;
                }
                emitted.push(w_tok);
                path.push(w);
                accepted = Some(w);
                break;
            }
            let mut sum_rem = 0.0f32;
            for s in 0..dn {
                if p_toks[s] == w_tok {
                    p_cur[s] = 0.0;
                }
                sum_rem += p_cur[s];
            }
            if sum_rem > 1e-12 {
                let inv = 1.0 / sum_rem;
                for s in 0..dn {
                    p_cur[s] *= inv;
                }
            }
        }
        if let Some(w) = accepted {
            u = w;
            depth += 1;
        } else {
            let r = next_u01(depth, n_kids);
            emitted.push(sample_cat(&p_toks[..dn], &p_cur[..dn], r));
            break;
        }
    }
    (path, emitted, took_alt)
}

#[allow(clippy::too_many_arguments)]
fn verify_and_commit_tree_step(
    ctx: &mut WorkerCtx<'_>,
    req: &mut ActiveReq,
    other_active: &[ActiveReq],
    pre_pos: usize,
    tree_src: TreeSource<'_>,
    anc_masks: &[u32],
    save_mask: u32,
    captured_graph: bool,
    step_t0: Instant,
    is_df2: bool,
) -> Result<Option<EndReason>> {
    let slot_idx = req.slot_idx;
    let (tok_slice, par_slice): (&[u32], &[i32]) = match &tree_src {
        TreeSource::Df2(ct) => (&ct.tokens, &ct.parent),
        TreeSource::Sam { tokens, parent } => (tokens, parent),
    };
    let n_act = tok_slice.len();
    let k_draft = n_act.saturating_sub(1);
    let verify_toks: Vec<i32> = tok_slice.iter().map(|&t| t as i32).collect();

    if n_act > 8 {
        vmm_prepare_slot(ctx, slot_idx, pre_pos, pre_pos + n_act, other_active)?;
    }

    let mut node_depths = vec![0usize; n_act];
    for i in 1..n_act {
        let p = par_slice[i].max(0) as usize;
        node_depths[i] = node_depths[p] + 1;
    }
    let eos_rows: Vec<usize> = if req.generated < req.job.min_tokens && !req.job.eos_ids.is_empty() {
        (0..n_act)
            .filter(|&i| req.generated + node_depths[i] < req.job.min_tokens)
            .collect()
    } else {
        Vec::new()
    };
    let eos_mask = (!eos_rows.is_empty()).then(|| (req.job.eos_ids.clone(), eos_rows));

    let has_pen = has_penalties(&req.job.sample);
    let pure_greedy = req.job.sample.temperature <= 0.0 && !has_pen;
    let vp_cfg = (!pure_greedy).then_some((
        slot_idx,
        req.job.sample.temperature,
        req.job.sample.top_p,
        req.job.sample.min_p,
        req.job.sample.top_k,
        req.job.sample.repetition_penalty,
        req.job.sample.frequency_penalty,
        req.job.sample.presence_penalty,
        has_pen,
    ));

    let use_graph = ctx.graphs_on && n_act <= NC_MAX_VERIFY;
    let g_before = ctx.graphs.len();
    let want_taps = ctx.df2_bundle.is_some();
    let w4_plan = build_w4cert_plan_tree(
        ctx.sc,
        slot_idx,
        n_act,
        pure_greedy,
        req.job.sample.temperature,
        req.job.sample.top_p,
        req.job.sample.min_p,
        req.job.sample.top_k,
        req.job.sample.repetition_penalty,
        req.job.sample.frequency_penalty,
        req.job.sample.presence_penalty,
        eos_mask.is_none(),
        req.job.logprobs.is_some(),
    );
    crate::l2_pin::set_persisting_l2_phase(ctx.dev, true);
    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::VerifyTreeAndSample {
            slot_idx,
            tok_ids: verify_toks.clone(),
            parents: par_slice.to_vec(),
            anc_masks: anc_masks.to_vec(),
            save_mask,
            use_graph,
            pure_greedy,
            eos_mask: eos_mask.clone(),
            want_taps,
            vp_cfg,
            w4_cert: w4_plan.is_some(),
        })?;
    }
    let g_opt = if use_graph { Some(&mut *ctx.graphs) } else { None };
    let tap_spec = want_taps
        .then_some(ctx.df2_bundle.as_ref())
        .flatten()
        .map(|(d, dw, _)| d.tap_spec(dw));
    forward_trunk_tree_with_taps_w4c(
        ctx.k,
        ctx.model,
        ctx.xport,
        &mut ctx.slots[slot_idx],
        ctx.sc,
        &verify_toks,
        par_slice,
        anc_masks,
        save_mask,
        g_opt,
        slot_idx,
        tap_spec,
        w4_plan.as_ref(),
    )?;
    let step_captured = ctx.graphs.len() > g_before || captured_graph;
    if let Some((ref eids, ref erows)) = eos_mask {
        mask_eos_rows(ctx.k, ctx.model, ctx.sc, eids, erows)?;
    }
    if use_graph {
        metrics::add(&metrics::GRAPH_REPLAYS, 1);
    }

    let (dists_opt, ovf) = gpu_verify_tree_dists(
        ctx.k,
        ctx.model,
        ctx.xport,
        ctx.slots,
        ctx.sc,
        slot_idx,
        &verify_toks,
        if pure_greedy { 0.0 } else { req.job.sample.temperature },
        req.job.sample.top_p,
        req.job.sample.min_p,
        req.job.sample.top_k,
        req.job.sample.repetition_penalty,
        req.job.sample.frequency_penalty,
        req.job.sample.presence_penalty,
        has_pen,
    )?;
    let mut ovf_raw_rows: Option<Vec<Vec<(f32, u32)>>> = None;
    let (dist_packed, dist_n) = if let Some(d) = dists_opt {
        d
    } else if ovf {
        let raw_rows = topk64_vocab_parallel(ctx.k, ctx.model, ctx.xport, ctx.sc, n_act, 64)?;
        if req.job.logprobs.is_some() {
            ovf_raw_rows = Some(raw_rows.clone());
        }
        let mut dp_vec = vec![0u64; n_act * 64];
        let mut dn_vec = vec![0i32; n_act];
        for (r, row) in raw_rows.into_iter().enumerate() {
            let dist = super::sample::build_target_dist(&row, &req.job.sample);
            let cnt = dist.len().clamp(1, 64);
            dn_vec[r] = cnt as i32;
            for (j, &(id, pr)) in dist.iter().take(cnt).enumerate() {
                dp_vec[r * 64 + j] = (id as u64) | ((pr.to_bits() as u64) << 32);
            }
        }
        (dp_vec, dn_vec)
    } else {
        anyhow::bail!("unexpected empty GPU tree dists on rank 0");
    };

    let (path_nodes, raw_emitted, _took_alt) = match &tree_src {
        TreeSource::Df2(ct) => crate::dflash2::round::verify_ctree_exact(
            ct,
            &dist_packed,
            &dist_n,
            req.job.sample.temperature,
            |_, _| req.rng.next_f32(),
        ),
        TreeSource::Sam { tokens, parent } => verify_sam_tree_exact(
            tokens,
            parent,
            &dist_packed,
            &dist_n,
            req.job.sample.temperature,
            |_, _| req.rng.next_f32(),
        ),
    };
    let n_keep = path_nodes.len();
    let accepted = n_keep.saturating_sub(1);
    let save_h_row = path_nodes[n_keep - 1];

    let tree_lps: Vec<Option<crate::request_opts::TokenLogprob>> = if let Some(top_n) = req.job.logprobs {
        let raw_rows = if let Some(r) = ovf_raw_rows {
            r
        } else {
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::Topk64 { m: n_act, k_top: 64 })?;
            }
            topk64_vocab_parallel(ctx.k, ctx.model, ctx.xport, ctx.sc, n_act, 64)?
        };
        let stats_m = path_nodes.iter().copied().max().unwrap_or(0) + 1;
        let mut probes = vec![0u32; stats_m];
        for (&node, &tok) in path_nodes.iter().zip(raw_emitted.iter()) {
            probes[node] = tok;
        }
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::LogSoftmaxStats {
                m: stats_m,
                probe_ids: probes.clone(),
            })?;
        }
        let stats = log_softmax_stats_vocab_parallel(
            ctx.k,
            ctx.model,
            ctx.xport,
            ctx.sc,
            stats_m,
            &probes,
        )?;
        path_nodes
            .iter()
            .zip(raw_emitted.iter())
            .map(|(&node, &raw_tok)| {
                let (lse, chosen_logit) = stats[node];
                let top = raw_rows[node]
                    .iter()
                    .take(top_n as usize)
                    .map(|&(lg, id)| (id, lg - lse))
                    .collect();
                Some(crate::request_opts::TokenLogprob {
                    token_id: raw_tok,
                    logprob: chosen_logit - lse,
                    top,
                })
            })
            .collect()
    } else {
        vec![None; n_keep]
    };

    let mut filtered_emitted = Vec::with_capacity(raw_emitted.len());
    for &raw_t in &raw_emitted {
        filtered_emitted.push(crate::think_budget::filter_tok(&mut req.tb, raw_t));
    }
    let pen_bump = if has_pen { filtered_emitted.clone() } else { Vec::new() };

    let mut mtp_commit_first_cur: Option<i32> = None;
    let mut mtp_commit_extra: Vec<i32> = Vec::new();
    if ctx.mtp_on && ctx.model.mtp.is_some() && req.mtp_h_primed {
        mtp_commit_first_cur = Some(req.cur_tok as i32);
        if accepted > 0 {
            mtp_commit_extra = path_nodes[1..].iter().map(|&idx| verify_toks[idx]).collect();
        }
    }
    let df2_commit = ctx.df2_bundle.is_some();
    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::PostTreeCommit {
            slot_idx,
            pre_pos,
            path_nodes: path_nodes.clone(),
            use_graph: ctx.graphs_on,
            mtp_commit_first_cur,
            mtp_commit_extra: mtp_commit_extra.clone(),
            df2_commit,
            pen_bump: pen_bump.clone(),
        })?;
    }
    rollback_tree_after_verify(ctx.k, &mut ctx.slots[slot_idx], ctx.sc, pre_pos, &path_nodes)?;
    if let Some(ct) = mtp_commit_first_cur {
        let g_opt = if ctx.graphs_on { Some(&mut *ctx.graphs) } else { None };
        forward_mtp_step_graphed(
            ctx.k,
            ctx.model,
            ctx.xport,
            &mut ctx.slots[slot_idx],
            ctx.sc,
            ct,
            2,
            false,
            g_opt,
            slot_idx,
        )?;
    }
    if !mtp_commit_extra.is_empty() {
        let contig = path_nodes.iter().enumerate().all(|(i, &p)| i == p);
        if contig {
            forward_mtp_step(
                ctx.k,
                ctx.model,
                ctx.xport,
                &mut ctx.slots[slot_idx],
                ctx.sc,
                &mtp_commit_extra,
                dp(&ctx.sc.h_final),
                false,
            )?;
        } else {
            let d_dim = ctx.model.cfg.dim;
            for (j, &tok) in mtp_commit_extra.iter().enumerate() {
                let h_ptr = dp(&ctx.sc.h_final) + (path_nodes[j] * d_dim * 2) as u64;
                forward_mtp_step(
                    ctx.k,
                    ctx.model,
                    ctx.xport,
                    &mut ctx.slots[slot_idx],
                    ctx.sc,
                    &[tok],
                    h_ptr,
                    false,
                )?;
            }
        }
    }
    save_h_final_row_to_slot(ctx.k, &ctx.slots[slot_idx], ctx.sc, save_h_row)?;
    if !pen_bump.is_empty() {
        pen_hist_bump_batch(ctx.k, ctx.model, ctx.sc, &[(slot_idx, pen_bump)])?;
    }
    if df2_commit {
        if let Some((d, dw, dfl)) = ctx.df2_bundle.as_mut() {
            d.ensure_slot_and_cap(ctx.k, dfl, slot_idx, ctx.max_seq_len, pre_pos + n_keep)?;
            d.compact_taps_rows(ctx.k, dw, &path_nodes)?;
            d.commit_ctx_from_ptr(
                ctx.k,
                dw,
                dfl[slot_idx].as_mut().unwrap(),
                dp(&dw.taps_bf16),
                n_keep,
                pre_pos,
            )?;
            d.update_nonlocal_dsa_from_sc(
                ctx.k,
                dw,
                dfl,
                dp(&ctx.sc.dsa_topk_idx),
                ctx.model.cfg.dsa.topk,
                &[(slot_idx, save_h_row as i32, pre_pos + n_keep)],
            )?;
        }
    }
    req.mtp_h_primed = true;
    req.observe_content_hint(&filtered_emitted, ctx.tok, ctx.df2_bundle.is_some());
    if is_df2 {
        req.last_neural_was_df2 = true;
        req.update_df2_round(accepted, k_draft, &[]);
        req.observe_hybrid_round(
            accepted,
            k_draft,
            (step_t0.elapsed().as_secs_f64() * 1e3) as f32,
            ctx.df2_bundle.is_some(),
            ctx.mtp_on && ctx.model.mtp.is_some(),
        );
        ctx.spec_policy
            .observe_survival(req.job.sample.temperature <= 0.0, accepted, k_draft);
        metrics::add(&metrics::SPEC_ROUNDS, 1);
        metrics::add(&metrics::SPEC_DRAFTED, k_draft as u64);
        metrics::add(&metrics::SPEC_ACCEPTED, accepted as u64);
        req.mtp_dyn.observe(accepted, k_draft);
        if let Some(cs) = req.copy_span.as_mut() {
            cs.note_neural_round(filtered_emitted.len());
            cs.commit(None, 0, &filtered_emitted);
        }
    } else {
        metrics::add(&metrics::COPYSPAN_ROUNDS, 1);
        metrics::add(&metrics::COPYSPAN_DRAFTED, k_draft as u64);
        metrics::add(&metrics::COPYSPAN_ACCEPTED, accepted as u64);
        if let Some(cs) = req.copy_span.as_mut() {
            cs.commit(None, 0, &filtered_emitted);
        }
    }
    let ms = step_t0.elapsed().as_secs_f64() * 1e3;
    if ctx.reprobe_on && is_df2 {
        crate::mtp_reprobe::blend_cost_ema(
            &mut req.spec_ema_ms,
            &mut req.spec_ema_tok,
            &mut req.spec_ema_n,
            ms,
            filtered_emitted.len() as f64,
            step_captured,
            ctx.reprobe_cfg.probe_warmup,
            ctx.reprobe_cfg.ema_w,
        );
    }
    let mut end_reason = None;
    for (tok_out, lp) in filtered_emitted.into_iter().zip(tree_lps.into_iter()) {
        req.cur_tok = tok_out;
        if let Some(er) = req.emit_tok_lp(tok_out, lp) {
            end_reason = Some(er);
            break;
        }
    }
    Ok(end_reason)
}

fn step_decode_req_sam_tree(
    ctx: &mut WorkerCtx<'_>,
    req: &mut ActiveReq,
    other_active: &[ActiveReq],
    pre_pos: usize,
    dag: crate::suffix_draft::SamDag,
    step_t0: Instant,
) -> Result<Option<EndReason>> {
    let mut tokens = Vec::with_capacity(1 + dag.tokens.len());
    let mut parent = Vec::with_capacity(1 + dag.tokens.len());
    tokens.push(req.cur_tok);
    parent.push(-1);
    for (tid, p) in dag.tokens.into_iter().zip(dag.parent.into_iter()) {
        tokens.push(tid);
        parent.push(if p < 0 { 0 } else { p + 1 });
    }
    let n_act = tokens.len();
    let mut anc_masks = vec![0u32; n_act];
    let mut save_mask = 0u32;
    anc_masks[0] = 1u32;
    for c in 1..n_act {
        let p = parent[c];
        anc_masks[c] = (if c < 32 { 1u32 << c } else { 0 }) | if p >= 0 { anc_masks[p as usize] } else { 0 };
        if p >= 0 && p < 32 && c as i32 != p + 1 {
            save_mask |= 1u32 << p;
        }
    }
    verify_and_commit_tree_step(
        ctx,
        req,
        other_active,
        pre_pos,
        TreeSource::Sam { tokens, parent },
        &anc_masks,
        save_mask,
        false,
        step_t0,
        false,
    )
}

/// Single-lane Tree-DFlash2 decode/verify step (`T==0` Lemma-2 & `T>0` Plackett-Luce SpecTree).
fn step_decode_req_df2_tree(
    ctx: &mut WorkerCtx<'_>,
    req: &mut ActiveReq,
    other_active: &[ActiveReq],
    pre_pos: usize,
    max_room: usize,
    step_t0: Instant,
) -> Result<Option<EndReason>> {
    let slot_idx = req.slot_idx;
    let (blk_len, cap, carry_opt) = {
        let d = &ctx.df2_bundle.as_ref().unwrap().0;
        if d.v25.is_some() {
            let (b_ema, c_ema) =
                adapt_df2_blk_len(d.block, max_room, req.df2_last_acc, req.df2_ema_acc);
            let (_, c_surv) = if req.df2_last_acc.is_some() {
                ctx.spec_policy
                    .recommend_df2_window(d.block, max_room, req.job.sample.temperature <= 0.0)
            } else {
                (b_ema, c_ema)
            };
            let b_use = b_ema.max(6.min(d.block));
            let c_use = c_ema.min(c_surv.max(5)).max((b_use - 1).min(max_room));
            let co = build_df2_carry_in(&[req], b_use - 1);
            (b_use, c_use, co)
        } else {
            let cap = max_room.min(d.block - 1);
            (d.block.min(cap + 1).max(2), cap, None)
        }
    };
    let eff_n_tot = ctx.df2_tree_nodes.min(max_room + 1).clamp(2, 16);
    let beam = ctx.df2_tree_beam;
    let full_head = ctx.df2_full_head;
    let oov_ring = req.oov_ring.clone();
    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::Df2DraftTree {
            slot_idx,
            anchor: req.cur_tok,
            p0: pre_pos,
            blk_len,
            cap,
            n_tot: eff_n_tot,
            beam,
            use_full_head: full_head,
            temp: req.job.sample.temperature,
            top_p: req.job.sample.top_p,
            min_p: req.job.sample.min_p,
            top_k_sample: req.job.sample.top_k,
            carry: carry_opt.clone(),
            oov_tokens: oov_ring.clone(),
        })?;
    }
    let seed = req.rng.next_u64();
    let tree_dr = {
        let (d, dw, dfl) = ctx.df2_bundle.as_mut().unwrap();
        d.set_oov_rows(ctx.k, ctx.model, dw, &[oov_ring.as_slice()])?;
        d.draft_tree_ex(
            ctx.k,
            ctx.model,
            ctx.xport,
            dw,
            dfl,
            slot_idx,
            req.cur_tok,
            pre_pos,
            blk_len,
            cap,
            eff_n_tot,
            beam,
            req.job.sample.temperature,
            req.job.sample.top_p,
            req.job.sample.min_p,
            req.job.sample.top_k,
            req.job.sample.repetition_penalty,
            req.job.sample.frequency_penalty,
            req.job.sample.presence_penalty,
            seed,
            Some(&req.token_counts),
            None,
            full_head,
            carry_opt.as_ref(),
        )?
    };
    verify_and_commit_tree_step(
        ctx,
        req,
        other_active,
        pre_pos,
        TreeSource::Df2(&tree_dr.tree),
        &tree_dr.anc_masks,
        tree_dr.save_mask,
        tree_dr.captured_graph,
        step_t0,
        true,
    )
}

fn step_decode_req(
    ctx: &mut WorkerCtx<'_>,
    req: &mut ActiveReq,
    other_active: &[ActiveReq],
) -> Result<Option<EndReason>> {
    let slot_idx = req.slot_idx;
    let rem_new = req.job.max_new_tokens.saturating_sub(req.generated);
    if rem_new == 0 || ctx.slots[slot_idx].seq_len + 1 >= ctx.slots[slot_idx].max_seq {
        return Ok(Some(EndReason::Length));
    }

    let step_t0 = Instant::now();
    let df2_g_before = ctx
        .df2_bundle
        .as_ref()
        .map_or(0, |(d, _, _)| d.graph_count());
    // Tier 0 (`ST-SPEC-017` GaaD): when JSON Schema FSM is armed and has a deterministic forced
    // chain (`|V_valid| == 1` for `k >= 1` tokens), run ONE trunk pass over `[cur_tok, forced[..k]]`,
    // sample the first free post-chain token `t_bonus` with exact schema mask (both T==0 & T>0!),
    // commit MTP KV with 0 rollback, and emit `k + 1` tokens in one shot!
    let gaad_forced: Vec<u32> = if let Some(st) = req.schema_tr.as_ref() {
        if st.is_armed() {
            let max_room = crate::think_budget::clamp_drafts(
                rem_new
                    .saturating_sub(1)
                    .min(NC_MAX_VERIFY - 1)
                    .min(ctx.slots[slot_idx].max_seq.saturating_sub(ctx.slots[slot_idx].seq_len + 2)),
                req.tb.as_ref(),
            );
            if max_room >= 1 {
                st.forced_chain(max_room)
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    if !gaad_forced.is_empty() {
        let k_f = gaad_forced.len();
        let m = 1 + k_f;
        let pre_pos = ctx.slots[slot_idx].seq_len;
        vmm_prepare_slot(ctx, slot_idx, pre_pos, pre_pos + m, other_active)?;
        let mut toks = Vec::with_capacity(m);
        toks.push(req.cur_tok as i32);
        for &ft in &gaad_forced {
            toks.push(ft as i32);
        }
        let want_lp = req.job.logprobs.is_some();
        let use_graph = ctx.graphs_on && m <= NC_MAX_VERIFY;
        crate::l2_pin::set_persisting_l2_phase(ctx.dev, true);
        let want_taps = ctx.df2_bundle.is_some();
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::DecodeOrVerify {
                slot_idx,
                tok_ids: toks.clone(),
                record_journal: false,
                all_row_logits: want_lp,
                use_graph,
                want_taps,
            })?;
        }
        let g_opt = if use_graph { Some(&mut *ctx.graphs) } else { None };
        let tap_spec = want_taps
            .then_some(ctx.df2_bundle.as_ref())
            .flatten()
            .map(|(d, dw, _)| d.tap_spec(dw));
        forward_trunk_tokens_with_taps(
            ctx.k,
            ctx.model,
            ctx.xport,
            &mut ctx.slots[slot_idx],
            ctx.sc,
            &toks,
            false,
            want_lp,
            g_opt,
            slot_idx,
            None,
            tap_spec,
        )?;
        if use_graph {
            metrics::add(&metrics::GRAPH_REPLAYS, 1);
        }

        // Advance a cloned SchemaTracker over `gaad_forced` to get per-row masks (if `want_lp`)
        // and the post-chain free-token mask for the final bonus row!
        let mut st_clone = req.schema_tr.as_ref().unwrap().clone();
        let mut row_masks: Vec<Option<Vec<u32>>> = Vec::new();
        let mut chain_done = false;
        for &ft in &gaad_forced {
            if want_lp {
                row_masks.push(st_clone.allowed_bitset().map(|b| (*b).clone()));
            }
            if matches!(
                st_clone.step(ft),
                crate::json_schema::SchemaStep::Complete | crate::json_schema::SchemaStep::Invalid
            ) {
                chain_done = true;
            }
        }
        let final_mask = if !chain_done {
            st_clone.allowed_bitset().map(|b| (*b).clone())
        } else {
            None
        };
        if want_lp {
            row_masks.push(final_mask);
        } else if let Some(fm) = final_mask {
            row_masks.push(Some(fm));
        }
        if row_masks.iter().any(Option::is_some) {
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::SchemaMask {
                    row_masks: row_masks.clone(),
                })?;
            }
            apply_schema_mask_rows(ctx.k, ctx.model, ctx.sc, &row_masks)?;
        }
        if !chain_done && req.generated + k_f < req.job.min_tokens && !req.job.eos_ids.is_empty() {
            let eos_row = if want_lp { k_f } else { 0 };
            let eos_ids = req.job.eos_ids.clone();
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::MaskEos {
                    eos_ids: eos_ids.clone(),
                    rows: vec![eos_row],
                })?;
            }
            mask_eos_rows(ctx.k, ctx.model, ctx.sc, &eos_ids, &[eos_row])?;
        }

        let (emitted_raw, emitted_lps): (Vec<u32>, Vec<Option<crate::request_opts::TokenLogprob>>) =
            if want_lp {
                let top_n = req.job.logprobs.unwrap();
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::Topk64 { m, k_top: 64 })?;
                }
                let mut rows = topk64_vocab_parallel(ctx.k, ctx.model, ctx.xport, ctx.sc, m, 64)?;
                let raw_rows = rows.clone();
                let mut em = gaad_forced.clone();
                if !chain_done {
                    apply_penalties_sparse(&mut rows[k_f], Some(&req.token_counts), &gaad_forced, &req.job.sample);
                    let dist = build_target_dist(&rows[k_f], &req.job.sample);
                    em.push(sample_from_dist(&dist, req.rng.next_f32()));
                }
                let lps = compute_rows_logprobs(ctx, &raw_rows[..em.len()], &em, top_n)?;
                (em, lps.into_iter().map(Some).collect())
            } else {
                let mut em = gaad_forced.clone();
                if !chain_done {
                    let (raw_bonus, _) = sample_single_logit_row(ctx, req)?;
                    em.push(raw_bonus);
                }
                let lps = vec![None; em.len()];
                (em, lps)
            };

        let mut filtered_gaad = Vec::with_capacity(emitted_raw.len());
        for raw_t in emitted_raw {
            filtered_gaad.push(crate::think_budget::filter_tok(&mut req.tb, raw_t));
        }
        let gaad_pen = if has_penalties(&req.job.sample) {
            filtered_gaad.clone()
        } else {
            Vec::new()
        };

        let mtp_commit_first_cur = if ctx.mtp_on && ctx.model.mtp.is_some() && req.mtp_h_primed {
            Some(req.cur_tok as i32)
        } else {
            None
        };
        let mtp_commit_extra: Vec<i32> = if mtp_commit_first_cur.is_some() {
            gaad_forced.iter().map(|&t| t as i32).collect()
        } else {
            Vec::new()
        };
        let df2_commit = ctx.df2_bundle.is_some().then_some((pre_pos, m));
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::PostVerifyCommit {
                slot_idx,
                do_rollback: false,
                pre_pos,
                n_keep: m,
                mtp_set_pos: None,
                mtp_commit_first_cur,
                mtp_commit_extra: mtp_commit_extra.clone(),
                mtp_commit_h_off: 0,
                save_h_row: k_f,
                use_graph: ctx.graphs_on,
                df2_commit,
                save_h_done: false,
                pen_bump: gaad_pen.clone(),
            })?;
        }
        if let Some((d, dw, dfl)) = ctx.df2_bundle.as_mut() {
            d.ensure_slot_and_cap(ctx.k, dfl, slot_idx, ctx.max_seq_len, pre_pos + m)?;
            d.commit_ctx_from_ptr(
                ctx.k,
                dw,
                dfl[slot_idx].as_mut().unwrap(),
                dp(&dw.taps_bf16),
                m,
                pre_pos,
            )?;
            d.update_nonlocal_dsa_from_sc(
                ctx.k,
                dw,
                dfl,
                dp(&ctx.sc.dsa_topk_idx),
                ctx.model.cfg.dsa.topk,
                &[(slot_idx, k_f as i32, pre_pos + m)],
            )?;
        }
        if let Some(ct) = mtp_commit_first_cur {
            let g_opt = if ctx.graphs_on { Some(&mut *ctx.graphs) } else { None };
            forward_mtp_step_graphed(
                ctx.k,
                ctx.model,
                ctx.xport,
                &mut ctx.slots[slot_idx],
                ctx.sc,
                ct,
                2,
                false,
                g_opt,
                slot_idx,
            )?;
            if !mtp_commit_extra.is_empty() {
                forward_mtp_step(
                    ctx.k,
                    ctx.model,
                    ctx.xport,
                    &mut ctx.slots[slot_idx],
                    ctx.sc,
                    &mtp_commit_extra,
                    dp(&ctx.sc.h_final),
                    false,
                )?;
            }
        }
        save_h_final_row_to_slot(ctx.k, &ctx.slots[slot_idx], ctx.sc, k_f)?;
        if !gaad_pen.is_empty() {
            pen_hist_bump_batch(ctx.k, ctx.model, ctx.sc, &[(slot_idx, gaad_pen)])?;
        }
        req.mtp_h_primed = true;

        metrics::add(&metrics::SPEC_ROUNDS, 1);
        metrics::add(&metrics::SPEC_DRAFTED, k_f as u64);
        metrics::add(&metrics::SPEC_ACCEPTED, k_f as u64);
        let mut end_reason = None;
        for (tok_out, lp) in filtered_gaad.into_iter().zip(emitted_lps.into_iter()) {
            req.cur_tok = tok_out;
            if let Some(cs) = req.copy_span.as_mut() {
                cs.commit(None, 0, &[tok_out]);
            }
            if let Some(er) = req.emit_tok_lp(tok_out, lp) {
                end_reason = Some(er);
                break;
            }
        }
        return Ok(end_reason);
    }

    let pre_pos = ctx.slots[slot_idx].seq_len;
    let max_need = (pre_pos + NC_MAX_VERIFY).min(ctx.slots[slot_idx].max_seq);
    vmm_prepare_slot(ctx, slot_idx, pre_pos, max_need.min(pre_pos + 8), other_active)?;
    let (max_room, can_spec) = spec_budget_for_req(ctx, req);
    let (drafts, qdists, used_copy, copy_prop, mtp_draft_info) =
        if can_spec && max_room >= 2 && ctx.df2_tree_nodes >= 2 {
            if let Some((toks, qd, prop)) = try_tier1_copy_drafts(ctx, req, max_room) {
                (toks, qd, true, prop, None)
            } else {
                let has_mtp_ready = ctx.mtp_on && ctx.model.mtp.is_some() && req.mtp_h_primed;
                let df2_blk_cfg = ctx.df2_bundle.as_ref().map_or(0, |(d, _, _)| d.block);
                let bypass_tree_for_burst = req.df2_json_burst
                    || req.df2_probe_rounds > 0
                    || (df2_blk_cfg >= 16 && req.df2_ema_acc >= 6.0);
                let df2_ready = (!has_mtp_ready || req.prefer_df2)
                    && !bypass_tree_for_burst
                    && ctx
                        .df2_bundle
                        .as_ref()
                        .and_then(|(_, _, dfl)| dfl[slot_idx].as_ref())
                        .is_some_and(|dl| dl.pos == pre_pos);
                if df2_ready {
                    return step_decode_req_df2_tree(
                        ctx, req, other_active, pre_pos, max_room, step_t0,
                    );
                }
                if ctx.df2_bundle.is_none()
                    && ctx.suffix_on
                    && req.job.sample.temperature > 0.0
                {
                    if let Some(dag) = req.sam.propose_dag(&req.full_ctx, 5, max_room.min(16), 2) {
                        let has_branch = dag.parent.iter().enumerate().any(|(c, &p)| {
                            (c > 0 && p != c as i32 - 1) || (c == 0 && p != -1)
                        });
                        if has_branch && dag.tokens.len() >= 3 {
                            return step_decode_req_sam_tree(
                                ctx, req, other_active, pre_pos, dag, step_t0,
                            );
                        }
                    }
                }
                build_spec_drafts_after_copy(ctx, req, max_room, can_spec)?
            }
        } else {
            build_spec_drafts_after_copy(ctx, req, max_room, can_spec)?
        };
    let k_draft = drafts.len();
    let m = 1 + k_draft;

    // Ensure VMM physical pages cover `pre_pos + m` (covers Copy-Prefill > 8 too!)
    if m > 8 {
        vmm_prepare_slot(ctx, slot_idx, pre_pos, pre_pos + m, other_active)?;
    }

    let mut verify_toks = Vec::with_capacity(m);
    verify_toks.push(req.cur_tok as i32);
    for &d in &drafts {
        verify_toks.push(d as i32);
    }

    let record_journal = k_draft > 0;
    let use_graph = ctx.graphs_on && m <= NC_MAX_VERIFY;
    crate::l2_pin::set_persisting_l2_phase(ctx.dev, true);

    if k_draft == 0 {
        // Plain 1-token step (schema mask / logprobs / reprobe-off / confirm / seed)
        let g_before = ctx.graphs.len();
        let want_taps = ctx.df2_bundle.is_some();
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::DecodeOrVerify {
                slot_idx,
                tok_ids: verify_toks.clone(),
                record_journal: false,
                all_row_logits: false,
                use_graph,
                want_taps,
            })?;
        }
        let g_opt = if use_graph { Some(&mut *ctx.graphs) } else { None };
        let tap_spec = want_taps
            .then_some(ctx.df2_bundle.as_ref())
            .flatten()
            .map(|(d, dw, _)| d.tap_spec(dw));
        forward_trunk_tokens_with_taps(
            ctx.k,
            ctx.model,
            ctx.xport,
            &mut ctx.slots[slot_idx],
            ctx.sc,
            &verify_toks,
            false,
            false,
            g_opt,
            slot_idx,
            None,
            tap_spec,
        )?;
        let mut step_captured = ctx.graphs.len() > g_before;
        if use_graph {
            metrics::add(&metrics::GRAPH_REPLAYS, 1);
        }
        if let Some(st) = req.schema_tr.as_ref() {
            if let Some(mask) = st.allowed_bitset() {
                let row_masks = vec![Some((*mask).clone())];
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::SchemaMask {
                        row_masks: row_masks.clone(),
                    })?;
                }
                apply_schema_mask_rows(ctx.k, ctx.model, ctx.sc, &row_masks)?;
            }
        }
        if req.generated < req.job.min_tokens && !req.job.eos_ids.is_empty() {
            let eos_ids = req.job.eos_ids.clone();
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::MaskEos {
                    eos_ids: eos_ids.clone(),
                    rows: vec![0],
                })?;
            }
            mask_eos_rows(ctx.k, ctx.model, ctx.sc, &eos_ids, &[0])?;
        }
        let (raw_t, lp) = sample_single_logit_row(ctx, req)?;
        let tok_out = crate::think_budget::filter_tok(&mut req.tb, raw_t);
        let plain_pen = if has_penalties(&req.job.sample) {
            vec![tok_out]
        } else {
            Vec::new()
        };
        // Batched post-step commit: advance MTP/DFlash2 KV for `(cur_tok, slot_h_final)` + save `h_final[0]`!
        let mtp_commit_first_cur = if ctx.mtp_on && ctx.model.mtp.is_some() && req.mtp_h_primed {
            Some(req.cur_tok as i32)
        } else {
            None
        };
        let df2_commit = want_taps.then_some((pre_pos, 1));
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&TpOp::PostVerifyCommit {
                slot_idx,
                do_rollback: false,
                pre_pos,
                n_keep: 1,
                mtp_set_pos: None,
                mtp_commit_first_cur,
                mtp_commit_extra: Vec::new(),
                mtp_commit_h_off: 0,
                save_h_row: 0,
                use_graph: ctx.graphs_on,
                df2_commit,
                save_h_done: false,
                pen_bump: plain_pen.clone(),
            })?;
        }
        if let Some((d, dw, dfl)) = ctx.df2_bundle.as_mut() {
            d.ensure_slot_and_cap(ctx.k, dfl, slot_idx, ctx.max_seq_len, pre_pos + 1)?;
            d.commit_ctx_from_ptr(
                ctx.k,
                dw,
                dfl[slot_idx].as_mut().unwrap(),
                dp(&dw.taps_bf16),
                1,
                pre_pos,
            )?;
            d.update_nonlocal_dsa_from_sc(
                ctx.k,
                dw,
                dfl,
                dp(&ctx.sc.dsa_topk_idx),
                ctx.model.cfg.dsa.topk,
                &[(slot_idx, 0i32, pre_pos + 1)],
            )?;
        }
        if let Some(ct) = mtp_commit_first_cur {
            let gm_before = ctx.graphs.len();
            let g_opt = if ctx.graphs_on { Some(&mut *ctx.graphs) } else { None };
            forward_mtp_step_graphed(
                ctx.k,
                ctx.model,
                ctx.xport,
                &mut ctx.slots[slot_idx],
                ctx.sc,
                ct,
                2,
                false,
                g_opt,
                slot_idx,
            )?;
            if ctx.graphs.len() > gm_before {
                step_captured = true;
            }
        }
        save_h_final_row_to_slot(ctx.k, &ctx.slots[slot_idx], ctx.sc, 0)?;
        if !plain_pen.is_empty() {
            pen_hist_bump_batch(ctx.k, ctx.model, ctx.sc, &[(slot_idx, plain_pen)])?;
        }
        req.mtp_h_primed = true;

        req.cur_tok = tok_out;
        if let Some(cs) = req.copy_span.as_mut() {
            cs.commit(None, 0, &[tok_out]);
        }
        let ms = step_t0.elapsed().as_secs_f64() * 1e3;
        let df2_captured = ctx
            .df2_bundle
            .as_ref()
            .is_some_and(|(d, _, _)| d.graph_count() > df2_g_before);
        if ctx.reprobe_on && !step_captured && !df2_captured && ms > 0.0 {
            ctx.engine_ema_plain = if ctx.engine_ema_plain <= 0.0 {
                ms
            } else {
                0.75 * ctx.engine_ema_plain + 0.25 * ms
            };
            if req.seed_plain_probe {
                req.seed_plain_probe = false;
            } else if req.reprobe.confirm_pending {
                req.reprobe.confirm_sample(ms);
                let cost = if req.spec_ema_tok > 0.0 {
                    req.spec_ema_ms / req.spec_ema_tok
                } else {
                    0.0
                };
                let pref = req.reprobe.plain_reference(ctx.engine_ema_plain);
                if ctx.reprobe_cfg.drill_force
                    || crate::mtp_reprobe::ReProbe::trips(cost, pref, ctx.reprobe_cfg)
                {
                    req.reprobe.went_off(0, false, ctx.reprobe_cfg);
                } else {
                    req.reprobe.confirm_pending = false;
                    req.reprobe.confirm_plain = 0.0;
                }
            } else if req.reprobe.phase == crate::mtp_reprobe::Phase::Off
                && req.reprobe.observe_plain(ms, ctx.reprobe_cfg)
                    == crate::mtp_reprobe::PlainVerdict::ProbeDue
            {
                req.reprobe.armed_for_probe();
                req.spec_ema_ms = 0.0;
                req.spec_ema_tok = 0.0;
                req.spec_ema_n = 0;
            }
        }
        return Ok(req.emit_tok_lp(tok_out, lp));
    }

    // Speculative verify (`m = 1 + k_draft`, lossless at BOTH `T == 0` AND `T > 0`, AND with exact `logprobs`!) — single RPC!
    let want_lp = req.job.logprobs.is_some();
    let prof_fast_greedy = req.job.sample.temperature <= 0.0 && {
        let p = crate::gpu::spec_profile_cfg(false);
        p.accept_top_k > 1 && p.accept_margin > 0.0
    };
    let has_pen = has_penalties(&req.job.sample);
    let pure_greedy_verify = !want_lp
        && !prof_fast_greedy
        && req.job.sample.temperature <= 0.0
        && !has_pen;
    let use_gpu_vp = !pure_greedy_verify;
    let blk_v = spec_verify_block_enabled();
    let gpu_vp_in = use_gpu_vp.then(|| {
        (
            TpVpLaneIn {
                slot_idx,
                r0: 0,
                rlen: m,
                temp: req.job.sample.temperature,
                top_p: req.job.sample.top_p,
                min_p: req.job.sample.min_p,
                top_k: req.job.sample.top_k,
                rep_pen: req.job.sample.repetition_penalty,
                freq_pen: req.job.sample.frequency_penalty,
                pres_pen: req.job.sample.presence_penalty,
                rng_state: req.rng.state,
                q_dists: if used_copy {
                    Vec::new()
                } else {
                    qdists.clone()
                },
            },
            blk_v,
        )
    });
    let eos_lim = req.job.min_tokens.saturating_sub(req.generated).min(m);
    let eos_mask = (eos_lim > 0 && !req.job.eos_ids.is_empty())
        .then(|| (req.job.eos_ids.clone(), (0..eos_lim).collect::<Vec<usize>>()));
    let g_before = ctx.graphs.len();
    let want_taps = ctx.df2_bundle.is_some();
    let w4_plan = if pure_greedy_verify {
        build_w4cert_plan_greedy(ctx.sc, m, eos_mask.is_none(), want_lp)
    } else if let Some((ref vp, _)) = gpu_vp_in {
        build_w4cert_plan_vp(ctx.sc, std::slice::from_ref(vp), m, eos_mask.is_none(), want_lp)
    } else {
        None
    };
    let cs_argmax = if w4_plan.is_some() {
        false
    } else {
        cs_greedy_eligible(ctx.sc, ctx.model, m, pure_greedy_verify, eos_mask.is_none())
    };
    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::VerifyAndSample {
            slot_idx,
            tok_ids: verify_toks.clone(),
            record_journal,
            use_graph,
            pure_greedy: pure_greedy_verify,
            k_top: 64,
            eos_mask: eos_mask.clone(),
            want_taps,
            gpu_vp: gpu_vp_in.clone(),
            cs_argmax,
            w4_cert: w4_plan.is_some(),
        })?;
    }
    let g_opt = if use_graph { Some(&mut *ctx.graphs) } else { None };
    let tap_spec = want_taps
        .then_some(ctx.df2_bundle.as_ref())
        .flatten()
        .map(|(d, dw, _)| d.tap_spec(dw));
    forward_trunk_tokens_with_taps_w4c(
        ctx.k,
        ctx.model,
        ctx.xport,
        &mut ctx.slots[slot_idx],
        ctx.sc,
        &verify_toks,
        record_journal,
        true,
        g_opt,
        slot_idx,
        None,
        tap_spec,
        cs_argmax,
        w4_plan.as_ref(),
    )?;
    let mut step_captured = ctx.graphs.len() > g_before;
    if let Some((ref eids, ref erows)) = eos_mask {
        mask_eos_rows(ctx.k, ctx.model, ctx.sc, eids, erows)?;
    }
    if use_graph {
        metrics::add(&metrics::GRAPH_REPLAYS, 1);
    }

    let mut save_h_done = false;
    let (outcome, raw_rows_for_lp) = if pure_greedy_verify {
        let res = gpu_verify_lanes_greedy_ex(
            ctx.k,
            ctx.model,
            ctx.xport,
            ctx.slots,
            ctx.sc,
            &[slot_idx],
            &[0],
            &[m as i32],
            &verify_toks,
            cs_argmax,
        )?;
        save_h_done = true;
        let em = res[0].emitted.clone();
        let acc = em.len().saturating_sub(1);
        (
            super::sample::VerifyOutcome {
                accepted_drafts: acc,
                emitted: em,
            },
            None,
        )
    } else if let Some((ref vp, blk_flag)) = gpu_vp_in {
        let vpi = VpLaneVerifyIn {
            slot_idx: vp.slot_idx,
            r0: vp.r0,
            rlen: vp.rlen,
            temp: vp.temp,
            top_p: vp.top_p,
            min_p: vp.min_p,
            top_k: vp.top_k,
            rep_pen: vp.rep_pen,
            freq_pen: vp.freq_pen,
            pres_pen: vp.pres_pen,
            rng_state: vp.rng_state,
            q_dists: &vp.q_dists,
        };
        let res = gpu_verify_lanes_vp(
            ctx.k,
            ctx.model,
            ctx.xport,
            ctx.slots,
            ctx.sc,
            &[vpi],
            &verify_toks,
            blk_flag,
        )?;
        if !res.any_overflow {
            req.rng.state = res.rng_states[0];
            save_h_done = true;
            let em = res.lanes[0].emitted.clone();
            let acc = em.len().saturating_sub(1);
            let raw_lp = if want_lp {
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::Topk64 { m, k_top: 64 })?;
                }
                Some(topk64_vocab_parallel(ctx.k, ctx.model, ctx.xport, ctx.sc, m, 64)?)
            } else {
                None
            };
            (
                super::sample::VerifyOutcome {
                    accepted_drafts: acc,
                    emitted: em,
                },
                raw_lp,
            )
        } else {
            let target_rows = topk64_vocab_parallel(ctx.k, ctx.model, ctx.xport, ctx.sc, m, 64)?;
            let raw_lp = want_lp.then(|| target_rows.clone());
            // `vp_tops_extract` mutates `logits_f32` in-place when `has_pen` had a live `hist_ptr`: skip CPU re-apply!
            let tc_opt = if has_pen && ctx.sc.pen_hist_ptr_opt(slot_idx) != 0 {
                None
            } else {
                Some(&req.token_counts)
            };
            let out = verify_leviathan_rows(
                target_rows,
                &drafts,
                &qdists,
                &req.job.sample,
                tc_opt,
                &mut req.rng,
            );
            (out, raw_lp)
        }
    } else {
        let target_rows = topk64_vocab_parallel(ctx.k, ctx.model, ctx.xport, ctx.sc, m, 64)?;
        let raw_lp = if want_lp { Some(target_rows.clone()) } else { None };
        let out = verify_leviathan_rows(
            target_rows,
            &drafts,
            &qdists,
            &req.job.sample,
            Some(&req.token_counts),
            &mut req.rng,
        );
        (out, raw_lp)
    };
    let emitted_lps: Vec<Option<crate::request_opts::TokenLogprob>> =
        if let (Some(top_n), Some(ref raw_rows)) = (req.job.logprobs, raw_rows_for_lp) {
            let lps = compute_rows_logprobs(
                ctx,
                &raw_rows[..outcome.emitted.len()],
                &outcome.emitted,
                top_n,
            )?;
            lps.into_iter().map(Some).collect()
        } else {
            vec![None; outcome.emitted.len()]
        };
    let accepted = outcome.accepted_drafts;
    let n_keep = accepted + 1;
    let mut filtered_emitted = Vec::with_capacity(outcome.emitted.len());
    for raw_t in outcome.emitted {
        filtered_emitted.push(crate::think_budget::filter_tok(&mut req.tb, raw_t));
    }
    let pen_bump = if has_pen {
        filtered_emitted.clone()
    } else {
        Vec::new()
    };
    // Verify ran Read-Only (`record_journal = true`), so commit the accepted `[0..n_keep)` transitions onto live GDP/conv state.
    let do_rollback = record_journal;

    // Plan single-RPC `PostVerifyCommit` keeping MTP KV exact (`mtp_seq_len == seq_len - 1`):
    let mut mtp_set_pos: Option<usize> = None;
    let mut mtp_commit_first_cur: Option<i32> = None;
    let mut mtp_commit_extra: Vec<i32> = Vec::new();
    let mut mtp_commit_h_off: usize = 0;

    if ctx.mtp_on && ctx.model.mtp.is_some() && req.mtp_h_primed {
        if let Some((mtp_start, mtp_written)) = mtp_draft_info {
            // Position `mtp_start` (step d=0) used exact trunk `slot_h_final`/`slot_h_mtp`;
            // positions `1..mtp_written` used self-rollout `sc.mtp_h`. Refresh all accepted
            // draft positions `1..n_keep` from exact trunk `sc.h_final`/`sc.mtp_h_fused[0..accepted]`
            // via KV-only MTP write (`compute_last_logits = false`, skips attention & MoE!).
            let exact_kept = 1usize.min(mtp_written).min(n_keep);
            let cur_pos = (mtp_start + exact_kept).min(ctx.slots[slot_idx].max_seq);
            mtp_set_pos = Some(cur_pos);
            if exact_kept == 0 {
                mtp_commit_first_cur = Some(req.cur_tok as i32);
                if accepted > 0 && cur_pos + 1 < ctx.slots[slot_idx].max_seq {
                    let refresh_n = accepted.min(ctx.slots[slot_idx].max_seq - (cur_pos + 1));
                    mtp_commit_h_off = 0;
                    mtp_commit_extra = drafts[..refresh_n].iter().map(|&t| t as i32).collect();
                }
            } else if n_keep > exact_kept && cur_pos < ctx.slots[slot_idx].max_seq {
                let refresh_n = (n_keep - exact_kept).min(ctx.slots[slot_idx].max_seq - cur_pos);
                mtp_commit_h_off = exact_kept - 1;
                mtp_commit_extra = drafts[exact_kept - 1..exact_kept - 1 + refresh_n]
                    .iter()
                    .map(|&t| t as i32)
                    .collect();
            }
        } else {
            // Copy/suffix drafted without MTP: commit `(cur_tok, slot_h_final)`, then accepted drafts
            mtp_commit_first_cur = Some(req.cur_tok as i32);
            if accepted > 0 {
                mtp_commit_h_off = 0;
                mtp_commit_extra = drafts[..accepted].iter().map(|&t| t as i32).collect();
            }
        }
    }

    let df2_commit = ctx.df2_bundle.is_some().then_some((pre_pos, n_keep));
    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::PostVerifyCommit {
            slot_idx,
            do_rollback,
            pre_pos,
            n_keep,
            mtp_set_pos,
            mtp_commit_first_cur,
            mtp_commit_extra: mtp_commit_extra.clone(),
            mtp_commit_h_off,
            save_h_row: accepted,
            use_graph: ctx.graphs_on,
            df2_commit,
            save_h_done,
            pen_bump: pen_bump.clone(),
        })?;
    }
    if do_rollback {
        rollback_after_verify(ctx.k, &mut ctx.slots[slot_idx], ctx.sc, pre_pos, n_keep)?;
    }
    if let Some((d, dw, dfl)) = ctx.df2_bundle.as_mut() {
        d.ensure_slot_and_cap(ctx.k, dfl, slot_idx, ctx.max_seq_len, pre_pos + n_keep)?;
        d.commit_ctx_from_ptr(
            ctx.k,
            dw,
            dfl[slot_idx].as_mut().unwrap(),
            dp(&dw.taps_bf16),
            n_keep,
            pre_pos,
        )?;
        d.update_nonlocal_dsa_from_sc(
            ctx.k,
            dw,
            dfl,
            dp(&ctx.sc.dsa_topk_idx),
            ctx.model.cfg.dsa.topk,
            &[(slot_idx, accepted as i32, pre_pos + n_keep)],
        )?;
    }
    if let Some(pos) = mtp_set_pos {
        ctx.slots[slot_idx].mtp_seq_len = pos;
    }
    if let Some(ct) = mtp_commit_first_cur {
        let gm_before = ctx.graphs.len();
        let g_opt = if ctx.graphs_on { Some(&mut *ctx.graphs) } else { None };
        forward_mtp_step_graphed(
            ctx.k,
            ctx.model,
            ctx.xport,
            &mut ctx.slots[slot_idx],
            ctx.sc,
            ct,
            2,
            false,
            g_opt,
            slot_idx,
        )?;
        if ctx.graphs.len() > gm_before {
            step_captured = true;
        }
    }
    if !mtp_commit_extra.is_empty() {
        let h_ptr = dp(&ctx.sc.h_final) + (mtp_commit_h_off * ctx.model.cfg.dim * 2) as u64;
        forward_mtp_step(
            ctx.k,
            ctx.model,
            ctx.xport,
            &mut ctx.slots[slot_idx],
            ctx.sc,
            &mtp_commit_extra,
            h_ptr,
            false,
        )?;
    }
    if !save_h_done {
        save_h_final_row_to_slot(ctx.k, &ctx.slots[slot_idx], ctx.sc, accepted)?;
    } else {
        save_h_mtp_row_to_slot(ctx.k, &ctx.slots[slot_idx], ctx.sc, accepted)?;
    }
    if !pen_bump.is_empty() {
        pen_hist_bump_batch(ctx.k, ctx.model, ctx.sc, &[(slot_idx, pen_bump)])?;
    }
    req.mtp_h_primed = true;
    req.observe_content_hint(&filtered_emitted, ctx.tok, ctx.df2_bundle.is_some());

    if used_copy {
        metrics::add(&metrics::COPYSPAN_ROUNDS, 1);
        metrics::add(&metrics::COPYSPAN_DRAFTED, k_draft as u64);
        metrics::add(&metrics::COPYSPAN_ACCEPTED, accepted as u64);
        if let Some(cs) = req.copy_span.as_mut() {
            cs.commit(copy_prop.as_ref(), accepted, &filtered_emitted);
        }
    } else {
        metrics::add(&metrics::SPEC_ROUNDS, 1);
        metrics::add(&metrics::SPEC_DRAFTED, k_draft as u64);
        metrics::add(&metrics::SPEC_ACCEPTED, accepted as u64);
        if req.last_neural_was_df2 {
            req.update_df2_round(accepted, k_draft, &qdists);
        } else {
            req.mtp_dyn.observe(accepted, k_draft);
        }
        req.observe_hybrid_round(
            accepted,
            k_draft,
            (step_t0.elapsed().as_secs_f64() * 1e3) as f32,
            ctx.df2_bundle.is_some(),
            ctx.mtp_on && ctx.model.mtp.is_some(),
        );
        ctx.spec_policy
            .observe_survival(req.job.sample.temperature <= 0.0, accepted, k_draft);
        if let Some(cs) = req.copy_span.as_mut() {
            cs.note_neural_round(filtered_emitted.len());
            cs.commit(None, 0, &filtered_emitted);
        }
    }

    let ms = step_t0.elapsed().as_secs_f64() * 1e3;
    let df2_captured = ctx
        .df2_bundle
        .as_ref()
        .is_some_and(|(d, _, _)| d.graph_count() > df2_g_before);
    let any_captured = step_captured || df2_captured;
    if ctx.reprobe_on && !used_copy {
        crate::mtp_reprobe::blend_cost_ema(
            &mut req.spec_ema_ms,
            &mut req.spec_ema_tok,
            &mut req.spec_ema_n,
            ms,
            filtered_emitted.len() as f64,
            any_captured,
            ctx.reprobe_cfg.probe_warmup,
            ctx.reprobe_cfg.ema_w,
        );
        if !any_captured {
            if ctx.engine_ema_plain <= 0.0 && req.spec_ema_n >= ctx.reprobe_cfg.warmup {
                req.seed_plain_probe = true;
            } else if ctx.engine_ema_plain > 0.0 {
                let cost = if req.spec_ema_tok > 0.0 {
                    req.spec_ema_ms / req.spec_ema_tok
                } else {
                    0.0
                };
                match req
                    .reprobe
                    .observe_round(cost, ctx.engine_ema_plain, ctx.reprobe_cfg)
                {
                    crate::mtp_reprobe::RoundVerdict::Continue
                    | crate::mtp_reprobe::RoundVerdict::ConfirmControl => {}
                    crate::mtp_reprobe::RoundVerdict::Off => {
                        req.reprobe.went_off(0, false, ctx.reprobe_cfg);
                    }
                    crate::mtp_reprobe::RoundVerdict::ProbeFailed => {
                        req.reprobe.went_off(0, true, ctx.reprobe_cfg);
                    }
                    crate::mtp_reprobe::RoundVerdict::ProbeSucceeded => {
                        req.reprobe.probe_ok(ctx.reprobe_cfg);
                    }
                }
            }
        }
    }

    let mut end_reason = None;
    for (tok_out, lp) in filtered_emitted.into_iter().zip(emitted_lps.into_iter()) {
        req.cur_tok = tok_out;
        if let Some(er) = req.emit_tok_lp(tok_out, lp) {
            end_reason = Some(er);
            break;
        }
    }
    Ok(end_reason)
}

/// Execute a batch of `B >= 2` ready `ReqPhase::Decode` requests in ONE weight sweep
/// (`ST-SERV-001` continuous batching for `B = 2..32`, AND `ST-SPEC-013` packed multi-lane
/// batched MTP + verify for `B = 2..8` within `M_tot <= 16`!). Supports BOTH `T == 0` AND `T > 0`, `logprobs`,
/// `json_schema`, `think_budget`, `loop_detect`, and `TP = 1..8`!
fn step_decode_batched(
    ctx: &mut WorkerCtx<'_>,
    active: &mut [ActiveReq],
    decode_idxs: &[usize],
    busy_slots: &[usize],
    finished: &mut Vec<(usize, EndReason)>,
    errored: &mut Vec<(usize, String)>,
) -> Result<()> {
    let step_t0 = Instant::now();
    // Filter out any lanes already at length/context limit
    let mut ready: Vec<usize> = Vec::with_capacity(decode_idxs.len());
    for &idx in decode_idxs {
        let slot_idx = active[idx].slot_idx;
        let rem_new = active[idx].job.max_new_tokens.saturating_sub(active[idx].generated);
        if rem_new == 0 || ctx.slots[slot_idx].seq_len + 1 >= ctx.slots[slot_idx].max_seq {
            finished.push((idx, EndReason::Length));
        } else {
            ready.push(idx);
        }
    }
    if ready.is_empty() {
        return Ok(());
    }
    if ready.len() == 1 {
        let idx = ready[0];
        let (left, rest) = active.split_at_mut(idx);
        let (req, _) = rest.split_first_mut().unwrap();
        match step_decode_req(ctx, req, left) {
            Ok(Some(er)) => finished.push((idx, er)),
            Ok(None) => {}
            Err(e) => return Err(e),
        }
        return Ok(());
    }

    let vocab_sz = ctx.model.cfg.vocab_size;
    let b_cnt = ready.len();

    // Packed multi-lane speculative verify (`M_tot <= 32` single-read m32 ceiling!), gated by online
    // `SpecPolicy` (`--spec-lanes-max auto` `S-C4XOVER`, `ST-SPEC-058`) and concave water-filling!
    let verify_budget = NC_MAX_VERIFY.min(32);
    let spare_budget = verify_budget.saturating_sub(b_cnt);
    let batch_greedy = ready.iter().all(|&i| active[i].job.sample.temperature <= 0.0);
    let do_spec = ctx
        .spec_policy
        .should_speculate_batched(b_cnt, batch_greedy, ctx.spec_lanes_mode);
    let neural_cap = if let Some((ref d, _, _)) = *ctx.df2_bundle {
        d.block - 1
    } else {
        ctx.mtp_depth
    };
    let copy_cap = spare_budget.min(15);
    let per_lane_cap = spare_budget.min(copy_cap.max(neural_cap));
    let mut max_rooms: Vec<usize> = Vec::with_capacity(b_cnt);
    let mut lane_can_spec: Vec<bool> = Vec::with_capacity(b_cnt);
    for &idx in &ready {
        let req = &active[idx];
        let st = &ctx.slots[req.slot_idx];
        let rem_new = req.job.max_new_tokens.saturating_sub(req.generated);
        let room = crate::think_budget::clamp_drafts(
            rem_new
                .saturating_sub(1)
                .min(per_lane_cap)
                .min(st.max_seq.saturating_sub(st.seq_len + 2)),
            req.tb.as_ref(),
        );
        let reprobe_ok = !ctx.reprobe_on
            || (req.reprobe.phase != crate::mtp_reprobe::Phase::Off
                && !req.reprobe.confirm_pending
                && !req.seed_plain_probe);
        let ok = do_spec
            && room >= 1
            && reprobe_ok;
        max_rooms.push(room);
        lane_can_spec.push(ok);
    }
    let all_spec_ok = do_spec && per_lane_cap >= 1 && lane_can_spec.iter().any(|&ok| ok);

    let res = (|| -> Result<()> {
        if all_spec_ok {
            // ---- Packed Multi-Lane Speculative Batching (`B <= 32`, `M_tot <= 32`, `ST-SPEC-013`/`053`) ----
            let mut drafts_all: Vec<Vec<u32>> = vec![Vec::new(); b_cnt];
            let mut qdists_all: Vec<Vec<Vec<(u32, f32)>>> = vec![Vec::new(); b_cnt];
            let mut confs_all: Vec<Vec<f32>> = vec![Vec::new(); b_cnt];
            let mut used_copy_all: Vec<bool> = vec![false; b_cnt];
            let mut used_gaad_all: Vec<bool> = vec![false; b_cnt];
            let mut copy_props: Vec<Option<crate::copy_span::Proposal>> = (0..b_cnt).map(|_| None).collect();
            let mut mtp_info_all: Vec<Option<(usize, usize)>> = vec![None; b_cnt];

            // Tier 0 (`ST-SPEC-017` GaaD at C=2..32) + Tier 1 Copy-Span per spec-eligible lane
            let mut mtp_candidates: Vec<usize> = Vec::new();
            for b in 0..b_cnt {
                if !lane_can_spec[b] {
                    continue;
                }
                let idx = ready[b];
                let room = max_rooms[b].min(15);
                let is_schema_masking = active[idx]
                    .schema_tr
                    .as_ref()
                    .map_or(false, |s| s.is_masking());
                let mut got_copy = false;
                if let Some(st) = active[idx].schema_tr.as_ref() {
                    if st.is_armed() {
                        let forced = st.forced_chain(room);
                        if !forced.is_empty() {
                            qdists_all[b] = forced.iter().map(|&t| vec![(t, 1.0)]).collect();
                            confs_all[b] = vec![1.0f32; forced.len()];
                            drafts_all[b] = forced;
                            used_gaad_all[b] = true;
                            got_copy = true;
                        }
                    }
                    if !got_copy && !is_schema_masking {
                        if let Some(toks) = super::int_draft::propose_periodic_int_draft(
                            &active[idx].full_ctx,
                            &ctx.int_tbl,
                            ctx.tok,
                            vocab_sz,
                            room.min(15),
                        ) {
                            let valid_len = toks.len();
                            qdists_all[b] = toks.iter().map(|&t| vec![(t, 1.0)]).collect();
                            confs_all[b] = vec![0.95f32; valid_len];
                            drafts_all[b] = toks;
                            used_copy_all[b] = true;
                            got_copy = true;
                        }
                    }
                    if !got_copy && !is_schema_masking && ctx.suffix_on {
                        let (mlen, toks) = active[idx].sam.propose_chain(
                            &active[idx].full_ctx,
                            10,
                            room.min(crate::suffix_draft::MAX_SAM_CHAIN),
                        );
                        if mlen >= 10 {
                            let valid_len =
                                toks.iter().take_while(|&&t| (t as usize) < vocab_sz).count();
                            if valid_len >= 2 {
                                let sl = toks[..valid_len].to_vec();
                                qdists_all[b] = sl.iter().map(|&t| vec![(t, 1.0)]).collect();
                                confs_all[b] = vec![0.94f32; valid_len];
                                drafts_all[b] = sl;
                                used_copy_all[b] = true;
                                got_copy = true;
                            }
                        }
                    }
                }
                if !got_copy && !is_schema_masking {
                    let isolate_hist =
                        active[idx].job.sample.seed_explicit || active[idx].job.sample.temperature <= 0.0;
                    if let Some(cs) = active[idx].copy_span.as_mut() {
                        let prop_opt = cs
                            .propose_span(room)
                            .or_else(|| {
                                let rec = if isolate_hist {
                                    None
                                } else {
                                    ctx.copy_rec.as_mut()
                                };
                                cs.propose_with(room, rec)
                            });
                        if let Some(p) = prop_opt {
                            let valid_len = p.tokens.iter().take_while(|&&t| (t as usize) < vocab_sz).count();
                            if valid_len > 0 {
                                let toks = p.tokens[..valid_len].to_vec();
                                qdists_all[b] = toks.iter().map(|&t| vec![(t, 1.0)]).collect();
                                confs_all[b] = vec![0.96f32; valid_len];
                                drafts_all[b] = toks;
                                used_copy_all[b] = true;
                                copy_props[b] = Some(p);
                                got_copy = true;
                            }
                        }
                    }
                    if !got_copy && !is_schema_masking {
                        if let Some(toks) = super::int_draft::propose_periodic_int_draft(
                            &active[idx].full_ctx,
                            &ctx.int_tbl,
                            ctx.tok,
                            vocab_sz,
                            room.min(15),
                        ) {
                            let valid_len = toks.len();
                            qdists_all[b] = toks.iter().map(|&t| vec![(t, 1.0)]).collect();
                            confs_all[b] = vec![0.95f32; valid_len];
                            drafts_all[b] = toks;
                            used_copy_all[b] = true;
                            got_copy = true;
                        }
                    }
                    if !got_copy && !is_schema_masking && ctx.suffix_on {
                        let (mlen, toks) = active[idx].sam.propose_chain(
                            &active[idx].full_ctx,
                            10,
                            room.min(crate::suffix_draft::MAX_SAM_CHAIN),
                        );
                        if mlen >= 10 {
                            let valid_len =
                                toks.iter().take_while(|&&t| (t as usize) < vocab_sz).count();
                            if valid_len >= 2 {
                                let sl = toks[..valid_len].to_vec();
                                qdists_all[b] = sl.iter().map(|&t| vec![(t, 1.0)]).collect();
                                confs_all[b] = vec![0.94f32; valid_len];
                                drafts_all[b] = sl;
                                used_copy_all[b] = true;
                                got_copy = true;
                            }
                        }
                    }
                }
                // In hybrid mode at `B >= 4`, 1-layer batched GPU MTP beats 5-layer DFlash2 on
                // both latency and throughput while keeping DFlash2 taps synced for `C=1..3` bursts!
                let prefer_batched_mtp = ctx.mtp_on
                    && ctx.model.mtp.is_some()
                    && (ctx.df2_bundle.is_none() || b_cnt >= 4);
                if !got_copy && !is_schema_masking {
                    if prefer_batched_mtp && active[idx].mtp_h_primed {
                        mtp_candidates.push(b);
                    } else if let Some((_, _, ref dfl)) = *ctx.df2_bundle {
                        let sidx = active[idx].slot_idx;
                        if dfl[sidx].as_ref().is_some_and(|dl| dl.pos == ctx.slots[sidx].seq_len) {
                            mtp_candidates.push(b);
                        }
                    } else if ctx.mtp_on && ctx.model.mtp.is_some() && active[idx].mtp_h_primed {
                        mtp_candidates.push(b);
                    }
                }
            }

            // Tier 2: Batched DFlash2 OR Batched MTP Drafting (ragged `SpecPolicy` budget `ST-SPEC-053`)!
            let run_batched_df2 = ctx.df2_bundle.is_some()
                && !(ctx.mtp_on && ctx.model.mtp.is_some() && b_cnt >= 4);
            if !mtp_candidates.is_empty() && run_batched_df2 {
                let mut pre_caps = vec![0usize; b_cnt];
                let mut pre_confs: Vec<Option<&[f32]>> = vec![None; b_cnt];
                let copy_confs_ref: Vec<Vec<f32>> = confs_all.clone();
                for b in 0..b_cnt {
                    if !drafts_all[b].is_empty() {
                        pre_caps[b] = drafts_all[b].len();
                        pre_confs[b] = Some(&copy_confs_ref[b]);
                    }
                }
                let (d_blk_max, d_has_v25) = {
                    let d = &ctx.df2_bundle.as_ref().unwrap().0;
                    (d.block, d.v25.is_some())
                };
                for &b in &mtp_candidates {
                    let sidx = active[ready[b]].slot_idx;
                    let pre_pos = ctx.slots[sidx].seq_len;
                    vmm_prepare_slot_busy(ctx, sidx, pre_pos, pre_pos + 1 + max_rooms[b], busy_slots)?;
                    pre_caps[b] = (d_blk_max - 1).min(max_rooms[b]);
                }
                let pre_alloc = ctx.spec_policy.allocate_ragged_lengths(&pre_caps, &pre_confs, verify_budget);
                let live_df2: Vec<usize> = mtp_candidates
                    .iter()
                    .copied()
                    .filter(|&b| pre_alloc[b] >= 1)
                    .collect();
                let max_df2_cap = live_df2.iter().map(|&b| pre_alloc[b]).max().unwrap_or(0);
                if !live_df2.is_empty() && max_df2_cap >= 1 {
                    let raw_blk = (1 + max_df2_cap).clamp(2, d_blk_max);
                    let df2_blk = if d_has_v25 {
                        if raw_blk <= 5 && d_blk_max >= 5 { 5 }
                        else if raw_blk <= 8 && d_blk_max >= 8 { 8 }
                        else if raw_blk <= 12 && d_blk_max >= 12 { 12 }
                        else { raw_blk }
                    } else {
                        raw_blk
                    };
                    let cap = df2_blk - 1;
                    let mut df_slots = Vec::with_capacity(live_df2.len());
                    let mut df_anchors = Vec::with_capacity(live_df2.len());
                    let mut df_p0s = Vec::with_capacity(live_df2.len());
                    let mut df_temps = Vec::with_capacity(live_df2.len());
                    let mut df_top_ps = Vec::with_capacity(live_df2.len());
                    let mut df_min_ps = Vec::with_capacity(live_df2.len());
                    let mut df_top_ks = Vec::with_capacity(live_df2.len());
                    let mut df_rep = Vec::with_capacity(live_df2.len());
                    let mut df_freq = Vec::with_capacity(live_df2.len());
                    let mut df_pres = Vec::with_capacity(live_df2.len());
                    let mut df_seeds = Vec::with_capacity(live_df2.len());
                    for &b in &live_df2 {
                        let idx = ready[b];
                        let req = &mut active[idx];
                        let sidx = req.slot_idx;
                        df_slots.push(sidx);
                        df_anchors.push(req.cur_tok);
                        df_p0s.push(ctx.slots[sidx].seq_len);
                        df_temps.push(req.job.sample.temperature);
                        df_top_ps.push(req.job.sample.top_p);
                        df_min_ps.push(req.job.sample.min_p);
                        df_top_ks.push(req.job.sample.top_k);
                        df_rep.push(req.job.sample.repetition_penalty);
                        df_freq.push(req.job.sample.frequency_penalty);
                        df_pres.push(req.job.sample.presence_penalty);
                        df_seeds.push(req.rng.next_u64());
                    }
                    let tc_refs: Vec<Option<&HashMap<u32, usize>>> = live_df2
                        .iter()
                        .map(|&b| Some(&active[ready[b]].token_counts))
                        .collect();
                    let req_refs: Vec<&ActiveReq> = live_df2.iter().map(|&b| &active[ready[b]]).collect();
                    let full_head = ctx.df2_full_head;
                    let carry_opt = if d_has_v25 {
                        build_df2_carry_in(&req_refs, df2_blk - 1)
                    } else {
                        None
                    };
                    let oov_vecs: Vec<Vec<u32>> =
                        live_df2.iter().map(|&b| active[ready[b]].oov_ring.clone()).collect();
                    let oov_refs: Vec<&[u32]> = oov_vecs.iter().map(Vec::as_slice).collect();
                    if let Some(c) = ctx.tp_coord.as_mut() {
                        c.broadcast(&TpOp::Df2DraftBatched {
                            slot_ids: df_slots.clone(),
                            anchors: df_anchors.clone(),
                            p0s: df_p0s.clone(),
                            blk_len: df2_blk,
                            cap,
                            use_full_head: full_head,
                            temps: df_temps.clone(),
                            top_ps: df_top_ps.clone(),
                            min_ps: df_min_ps.clone(),
                            top_ks: df_top_ks.clone(),
                            carry: carry_opt.clone(),
                            oov_tokens: oov_vecs.clone(),
                        })?;
                    }
                    let (d, dw, dfl) = ctx.df2_bundle.as_mut().unwrap();
                    d.set_oov_rows(ctx.k, ctx.model, dw, &oov_refs)?;
                    let drs = d.draft_batched_ex(
                        ctx.k,
                        ctx.model,
                        ctx.xport,
                        dw,
                        dfl,
                        &df_slots,
                        &df_anchors,
                        &df_p0s,
                        df2_blk,
                        cap,
                        &df_temps,
                        &df_top_ps,
                        &df_min_ps,
                        &df_top_ks,
                        &df_rep,
                        &df_freq,
                        &df_pres,
                        &df_seeds,
                        Some(&tc_refs),
                        None,
                        full_head,
                        carry_opt.as_ref(),
                    )?;
                    for (&b, dr) in live_df2.iter().zip(drs.into_iter()) {
                        let take_lim = pre_alloc[b].min(max_rooms[b]);
                        let valid_len = dr
                            .toks
                            .iter()
                            .take(take_lim)
                            .take_while(|&&t| (t as usize) < vocab_sz)
                            .count();
                        if valid_len > 0 {
                            drafts_all[b] = dr.toks[..valid_len].to_vec();
                            qdists_all[b] = dr.q_cands[..valid_len].to_vec();
                            confs_all[b] = dr.confs[..valid_len.min(dr.confs.len())].to_vec();
                        }
                    }
                }
            } else if !mtp_candidates.is_empty() && ctx.mtp_on && ctx.model.mtp.is_some() {
                // Allocate per-lane ragged MTP budget BEFORE drafting so we stay strictly within `verify_budget`!
                let mut pre_caps = vec![0usize; b_cnt];
                let mut pre_confs: Vec<Option<&[f32]>> = vec![None; b_cnt];
                let copy_confs_ref: Vec<Vec<f32>> = confs_all.clone();
                for b in 0..b_cnt {
                    if used_copy_all[b] {
                        pre_caps[b] = drafts_all[b].len();
                        pre_confs[b] = Some(&copy_confs_ref[b]);
                    }
                }
                for &b in &mtp_candidates {
                    let sidx = active[ready[b]].slot_idx;
                    let pre_pos = ctx.slots[sidx].seq_len;
                    vmm_prepare_slot_busy(ctx, sidx, pre_pos, pre_pos + 1 + max_rooms[b], busy_slots)?;
                    pre_caps[b] = active[ready[b]]
                        .mtp_dyn
                        .depth()
                        .min(ctx.mtp_depth)
                        .min(max_rooms[b]);
                }
                let pre_alloc = ctx.spec_policy.allocate_ragged_lengths(&pre_caps, &pre_confs, verify_budget);
                let live_mtp: Vec<usize> = mtp_candidates
                    .iter()
                    .copied()
                    .filter(|&b| pre_alloc[b] >= 1)
                    .collect();
                let max_d = live_mtp
                    .iter()
                    .map(|&b| pre_alloc[b].min(8))
                    .max()
                    .unwrap_or(0);
                let any_pen_mtp = live_mtp
                    .iter()
                    .any(|&b| has_penalties(&active[ready[b]].job.sample));
                let all_fit_seq = max_d >= 1
                    && live_mtp.iter().all(|&b| {
                        let sidx = active[ready[b]].slot_idx;
                        ctx.slots[sidx].mtp_seq_len + max_d <= ctx.slots[sidx].max_seq
                    });
                let can_gpu_draft = !(any_pen_mtp && ctx.xport.world > 1)
                    && !live_mtp.is_empty()
                    && ctx.model.draft_head.is_some()
                    && !matches!(ctx.model.output, crate::nemochonk::gpu::weights::NemoChonkDenseDev::Nvfp4 { .. })
                    && all_fit_seq;

                if can_gpu_draft {
                    let slot_idxs: Vec<usize> = live_mtp.iter().map(|&b| active[ready[b]].slot_idx).collect();
                    let anchors: Vec<i32> = live_mtp.iter().map(|&b| active[ready[b]].cur_tok as i32).collect();
                    let max_ds: Vec<usize> = live_mtp.iter().map(|&b| pre_alloc[b].min(8)).collect();
                    let temps: Vec<f32> = live_mtp.iter().map(|&b| active[ready[b]].job.sample.temperature).collect();
                    let top_ps: Vec<f32> = live_mtp.iter().map(|&b| active[ready[b]].job.sample.top_p).collect();
                    let min_ps: Vec<f32> = live_mtp.iter().map(|&b| active[ready[b]].job.sample.min_p).collect();
                    let top_ks: Vec<usize> = live_mtp.iter().map(|&b| active[ready[b]].job.sample.top_k).collect();
                    let rep_pens: Vec<f32> = live_mtp.iter().map(|&b| active[ready[b]].job.sample.repetition_penalty).collect();
                    let freq_pens: Vec<f32> = live_mtp.iter().map(|&b| active[ready[b]].job.sample.frequency_penalty).collect();
                    let pres_pens: Vec<f32> = live_mtp.iter().map(|&b| active[ready[b]].job.sample.presence_penalty).collect();
                    let mut rngs: Vec<u64> = live_mtp.iter().map(|&b| active[ready[b]].rng.state).collect();
                    let mtp_starts: Vec<usize> = live_mtp.iter().map(|&b| ctx.slots[active[ready[b]].slot_idx].mtp_seq_len).collect();
                    let oov_vecs: Vec<Vec<u32>> =
                        live_mtp.iter().map(|&b| active[ready[b]].oov_ring.clone()).collect();
                    let oov_refs: Vec<&[u32]> = oov_vecs.iter().map(Vec::as_slice).collect();

                    if let Some(c) = ctx.tp_coord.as_mut() {
                        c.broadcast(&TpOp::BatchedMtpDraftGpu {
                            slot_idxs: slot_idxs.clone(),
                            anchors: anchors.clone(),
                            max_d_per_lane: max_ds.clone(),
                            temps: temps.clone(),
                            top_ps: top_ps.clone(),
                            min_ps: min_ps.clone(),
                            top_ks: top_ks.clone(),
                            rep_pens: rep_pens.clone(),
                            freq_pens: freq_pens.clone(),
                            pres_pens: pres_pens.clone(),
                            rng_states: rngs.clone(),
                            conf_stop: ctx.mtp_conf_stop,
                            oov_tokens: oov_vecs.clone(),
                        })?;
                    }
                    ctx.sc.upload_oov_rows(ctx.k, ctx.model, &oov_refs)?;
                    let g_opt = if ctx.graphs_on { Some(&mut *ctx.graphs) } else { None };
                    let (d_out, q_out, c_out, written_out) = forward_mtp_batched_draft_gpu(
                        ctx.k,
                        ctx.model,
                        ctx.xport,
                        ctx.slots,
                        ctx.sc,
                        &slot_idxs,
                        &anchors,
                        &max_ds,
                        &temps,
                        &top_ps,
                        &min_ps,
                        &top_ks,
                        &rep_pens,
                        &freq_pens,
                        &pres_pens,
                        &mut rngs,
                        ctx.mtp_conf_stop,
                        g_opt,
                    )?;
                    for (pos_i, &b) in live_mtp.iter().enumerate() {
                        active[ready[b]].rng.state = rngs[pos_i];
                        if !d_out[pos_i].is_empty() {
                            drafts_all[b] = d_out[pos_i].clone();
                            qdists_all[b] = q_out[pos_i].clone();
                            confs_all[b] = c_out[pos_i].clone();
                            mtp_info_all[b] = Some((mtp_starts[pos_i], written_out[pos_i]));
                        } else {
                            let sidx = active[ready[b]].slot_idx;
                            ctx.slots[sidx].mtp_seq_len = mtp_starts[pos_i];
                            if let Some(c) = ctx.tp_coord.as_mut() {
                                c.broadcast(&TpOp::MtpSetPos {
                                    slot_idx: sidx,
                                    mtp_seq_len: mtp_starts[pos_i],
                                })?;
                            }
                        }
                    }
                } else {
                    let mut mtp_starts = vec![0usize; b_cnt];
                    let mut mtp_written = vec![0usize; b_cnt];
                    let mut prev_toks = vec![0u32; b_cnt];
                    let mut cum_ps = vec![1.0f32; b_cnt];
                    let mut alive_b = vec![false; b_cnt];
                    for &b in &live_mtp {
                        let idx = ready[b];
                        mtp_starts[b] = ctx.slots[active[idx].slot_idx].mtp_seq_len;
                        prev_toks[b] = active[idx].cur_tok;
                        alive_b[b] = true;
                    }
                    for d in 0..max_d {
                        let live: Vec<usize> = live_mtp
                            .iter()
                            .copied()
                            .filter(|&b| alive_b[b] && d < pre_alloc[b])
                            .collect();
                        if live.is_empty() {
                            break;
                        }
                        let slot_idxs: Vec<usize> = live.iter().map(|&b| active[ready[b]].slot_idx).collect();
                        let tok_ids: Vec<i32> = live.iter().map(|&b| prev_toks[b] as i32).collect();
                        let oov_vecs: Vec<Vec<u32>> = if d == 0 {
                            live.iter().map(|&b| active[ready[b]].oov_ring.clone()).collect()
                        } else {
                            Vec::new()
                        };
                        if d == 0 {
                            let oov_refs: Vec<&[u32]> = oov_vecs.iter().map(Vec::as_slice).collect();
                            ctx.sc.upload_oov_rows(ctx.k, ctx.model, &oov_refs)?;
                        }
                        if let Some(c) = ctx.tp_coord.as_mut() {
                            c.broadcast(&TpOp::BatchedMtpDraft {
                                slot_idxs: slot_idxs.clone(),
                                tok_ids: tok_ids.clone(),
                                from_slot_h: d == 0,
                                k_top: 64,
                                oov_tokens: oov_vecs,
                            })?;
                        }
                        let g_opt = if ctx.graphs_on { Some(&mut *ctx.graphs) } else { None };
                        forward_mtp_batched_lanes(
                            ctx.k,
                            ctx.model,
                            ctx.xport,
                            ctx.slots,
                            ctx.sc,
                            &slot_idxs,
                            &tok_ids,
                            d == 0,
                            true,
                            g_opt,
                        )?;
                        let cands_all = draft_sample_from_rerank_batched(
                            ctx.k,
                            ctx.model,
                            ctx.xport,
                            ctx.sc,
                            live.len(),
                            64,
                        )?;
                        for (pos_i, &b) in live.iter().enumerate() {
                            mtp_written[b] += 1;
                            let mut cands = cands_all[pos_i].clone();
                            if cands.is_empty() {
                                alive_b[b] = false;
                                continue;
                            }
                            let req = &mut active[ready[b]];
                            let p_draft = if req.job.sample.temperature <= 0.0 {
                                let tid = cands[0].1;
                                if (tid as usize) >= vocab_sz {
                                    alive_b[b] = false;
                                    continue;
                                }
                                let max_l = cands[0].0;
                                let mut sum_e = 0.0f32;
                                for &(lv, _) in cands.iter().take(8) {
                                    sum_e += (lv - max_l).exp();
                                }
                                let pd = 1.0 / sum_e.max(1.0);
                                drafts_all[b].push(tid);
                                qdists_all[b].push(vec![(tid, 1.0)]);
                                confs_all[b].push(pd);
                                prev_toks[b] = tid;
                                pd
                            } else {
                                apply_penalties_sparse(
                                    &mut cands,
                                    Some(&req.token_counts),
                                    &drafts_all[b],
                                    &req.job.sample,
                                );
                                let qd = build_target_dist(&cands, &req.job.sample);
                                let tid = sample_from_dist(&qd, req.rng.next_f32());
                                if (tid as usize) >= vocab_sz {
                                    alive_b[b] = false;
                                    continue;
                                }
                                let pd = qd.iter().find(|&&(id, _)| id == tid).map_or(0.0, |&(_, p)| p);
                                drafts_all[b].push(tid);
                                qdists_all[b].push(qd);
                                confs_all[b].push(pd);
                                prev_toks[b] = tid;
                                pd
                            };
                            cum_ps[b] *= p_draft;
                            if ctx.mtp_conf_stop > 0.0 && cum_ps[b] < ctx.mtp_conf_stop {
                                alive_b[b] = false;
                            }
                        }
                    }
                    for &b in &live_mtp {
                        if !drafts_all[b].is_empty() {
                            mtp_info_all[b] = Some((mtp_starts[b], mtp_written[b]));
                        } else {
                            let sidx = active[ready[b]].slot_idx;
                            ctx.slots[sidx].mtp_seq_len = mtp_starts[b];
                            if let Some(c) = ctx.tp_coord.as_mut() {
                                c.broadcast(&TpOp::MtpSetPos {
                                    slot_idx: sidx,
                                    mtp_seq_len: mtp_starts[b],
                                })?;
                            }
                        }
                    }
                }
            }

            // Tier 3: Zero-cost suffix fallback (`SuffixAutomaton K<=31` first) for any spec-eligible lane still without drafts
            if ctx.suffix_on {
                for b in 0..b_cnt {
                    if lane_can_spec[b] && drafts_all[b].is_empty() {
                        let (_, sam_toks) = active[ready[b]].sam.propose_chain(
                            &active[ready[b]].full_ctx,
                            5,
                            max_rooms[b].min(crate::suffix_draft::MAX_SAM_CHAIN),
                        );
                        let valid_sam =
                            sam_toks.iter().take_while(|&&t| (t as usize) < vocab_sz).count();
                        if valid_sam > 0 {
                            let toks = sam_toks[..valid_sam].to_vec();
                            qdists_all[b] = toks.iter().map(|&t| vec![(t, 1.0)]).collect();
                            confs_all[b] = vec![0.93f32; valid_sam];
                            drafts_all[b] = toks;
                            used_copy_all[b] = true;
                            continue;
                        }
                        let isolate_hist = active[ready[b]].job.sample.seed_explicit
                            || active[ready[b]].job.sample.temperature <= 0.0;
                        let s_drafts = crate::suffix_draft::propose_from_ctx(
                            &active[ready[b]].full_ctx,
                            max_rooms[b],
                            if isolate_hist {
                                None
                            } else {
                                ctx.copy_rec.as_ref()
                            },
                        );
                        let valid_len = s_drafts.iter().take_while(|&&t| (t as usize) < vocab_sz).count();
                        if valid_len > 0 {
                            let toks = s_drafts[..valid_len].to_vec();
                            qdists_all[b] = toks.iter().map(|&t| vec![(t, 1.0)]).collect();
                            confs_all[b] = vec![0.92f32; valid_len];
                            drafts_all[b] = toks;
                            used_copy_all[b] = true;
                        }
                    }
                }
            }

            // Final ragged water-filling truncation across ALL B lanes (`sum(1 + drafts) <= NC_MAX_VERIFY`)!
            let total_rows_raw: usize = b_cnt + drafts_all.iter().map(Vec::len).sum::<usize>();
            if total_rows_raw > verify_budget || ctx.df2_bundle.is_some() {
                let raw_caps: Vec<usize> = drafts_all.iter().map(Vec::len).collect();
                let conf_refs: Vec<Option<&[f32]>> = confs_all
                    .iter()
                    .map(|v| (!v.is_empty()).then_some(v.as_slice()))
                    .collect();
                let ragged_alloc = ctx.spec_policy.allocate_ragged_lengths(&raw_caps, &conf_refs, verify_budget);
                for b in 0..b_cnt {
                    let keep_l = ragged_alloc[b].min(drafts_all[b].len());
                    drafts_all[b].truncate(keep_l);
                    qdists_all[b].truncate(keep_l);
                    confs_all[b].truncate(keep_l);
                }
            }

            // Pack all `B` lanes into ONE batched verify pass (`m_tot <= NC_MAX_VERIFY`)!
            let mut lanes: Vec<BatchedLaneDesc> = Vec::with_capacity(b_cnt);
            let mut tokens: Vec<i32> = Vec::with_capacity(verify_budget);
            let mut pre_positions: Vec<usize> = Vec::with_capacity(b_cnt);
            let mut any_spec = false;
            let mut any_lp = false;
            let prof_fast_greedy = ready.iter().any(|&i| active[i].job.sample.temperature <= 0.0) && {
                let p = crate::gpu::spec_profile_cfg(false);
                p.accept_top_k > 1 && p.accept_margin > 0.0
            };
            let mut all_pure_greedy = !prof_fast_greedy;
            for b in 0..b_cnt {
                let req = &active[ready[b]];
                let sidx = req.slot_idx;
                let pre_pos = ctx.slots[sidx].seq_len;
                let rlen = 1 + drafts_all[b].len();
                if rlen > 1 {
                    any_spec = true;
                }
                if req.job.logprobs.is_some() {
                    any_lp = true;
                    all_pure_greedy = false;
                }
                if req.job.sample.temperature > 0.0 || has_penalties(&req.job.sample) {
                    all_pure_greedy = false;
                }
                vmm_prepare_slot_busy(ctx, sidx, pre_pos, pre_pos + rlen, busy_slots)?;
                let r0 = tokens.len();
                tokens.push(req.cur_tok as i32);
                for &dt in &drafts_all[b] {
                    tokens.push(dt as i32);
                }
                lanes.push(BatchedLaneDesc {
                    slot_idx: sidx,
                    row_start: r0,
                    row_len: rlen,
                });
                pre_positions.push(pre_pos);
            }
            let m_tot = tokens.len();
            let srefs: Vec<Option<&crate::json_schema::SchemaTracker>> =
                ready.iter().map(|&idx| active[idx].schema_tr.as_ref()).collect();
            let sbits = crate::json_schema::collect_bitsets_parallel(&srefs);
            let mut any_mask = false;
            let mut row_mask_vecs: Vec<Option<Vec<u32>>> = vec![None; m_tot];
            for (b, bs_opt) in sbits.into_iter().enumerate() {
                if let Some(bits) = bs_opt {
                    any_mask = true;
                    row_mask_vecs[lanes[b].row_start] = Some((*bits).clone());
                }
                if lanes[b].row_len > 1 {
                    if let Some(st0) = active[ready[b]].schema_tr.as_ref() {
                        if st0.is_masking() {
                            let mut st = st0.clone();
                            for (j, &dt) in drafts_all[b].iter().enumerate() {
                                if matches!(
                                    st.step(dt),
                                    crate::json_schema::SchemaStep::Complete
                                        | crate::json_schema::SchemaStep::Invalid
                                ) {
                                    break;
                                }
                                if let Some(nb) = st.allowed_bitset() {
                                    any_mask = true;
                                    row_mask_vecs[lanes[b].row_start + 1 + j] = Some((*nb).clone());
                                }
                            }
                        }
                    }
                }
            }
            let row_masks = if any_mask { Some(row_mask_vecs) } else { None };
            let mut eos_rows = Vec::new();
            let mut eos_ids_union: Vec<u32> = Vec::new();
            for (b, &idx) in ready.iter().enumerate() {
                let req = &active[idx];
                let need = req.job.min_tokens.saturating_sub(req.generated).min(lanes[b].row_len);
                if need > 0 && !req.job.eos_ids.is_empty() {
                    for j in 0..need {
                        eos_rows.push(lanes[b].row_start + j);
                    }
                    for &id in &req.job.eos_ids {
                        if !eos_ids_union.contains(&id) {
                            eos_ids_union.push(id);
                        }
                    }
                }
            }
            let eos_mask = (!eos_rows.is_empty()).then_some((eos_ids_union, eos_rows));
            let use_gpu_vp = !all_pure_greedy;
            let blk_v = spec_verify_block_enabled();
            let gpu_vp_in = use_gpu_vp.then(|| {
                let vps: Vec<TpVpLaneIn> = (0..b_cnt)
                    .map(|b| {
                        let req = &active[ready[b]];
                        TpVpLaneIn {
                            slot_idx: lanes[b].slot_idx,
                            r0: lanes[b].row_start,
                            rlen: lanes[b].row_len,
                            temp: req.job.sample.temperature,
                            top_p: req.job.sample.top_p,
                            min_p: req.job.sample.min_p,
                            top_k: req.job.sample.top_k,
                            rep_pen: req.job.sample.repetition_penalty,
                            freq_pen: req.job.sample.frequency_penalty,
                            pres_pen: req.job.sample.presence_penalty,
                            rng_state: req.rng.state,
                            q_dists: if used_copy_all[b] {
                                Vec::new()
                            } else {
                                qdists_all[b].clone()
                            },
                        }
                    })
                    .collect();
                (vps, blk_v)
            });
            crate::l2_pin::set_persisting_l2_phase(ctx.dev, true);
            let g_before = ctx.graphs.len();
            let want_taps = ctx.df2_bundle.is_some();
            let any_lp_spec = ready.iter().any(|&idx| active[idx].job.logprobs.is_some());
            let no_masks = row_masks.is_none() && eos_mask.is_none();
            let w4_plan = if all_pure_greedy {
                build_w4cert_plan_greedy(ctx.sc, m_tot, no_masks, any_lp_spec)
            } else if let Some((ref vps, _)) = gpu_vp_in {
                build_w4cert_plan_vp(ctx.sc, vps, m_tot, no_masks, any_lp_spec)
            } else {
                None
            };
            let cs_argmax = if w4_plan.is_some() {
                false
            } else {
                cs_greedy_eligible(
                    ctx.sc,
                    ctx.model,
                    m_tot,
                    all_pure_greedy,
                    no_masks,
                )
            };
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::BatchedVerifyAndSample {
                    lanes: lanes.clone(),
                    tokens: tokens.clone(),
                    record_journal: any_spec,
                    row_masks: row_masks.clone(),
                    pure_greedy: all_pure_greedy,
                    k_top: 64,
                    eos_mask: eos_mask.clone(),
                    want_taps,
                    gpu_vp: gpu_vp_in.clone(),
                    cs_argmax,
                    w4_cert: w4_plan.is_some(),
                })?;
            }
            let g_opt = if ctx.graphs_on { Some(&mut *ctx.graphs) } else { None };
            let tap_spec = want_taps
                .then_some(ctx.df2_bundle.as_ref())
                .flatten()
                .map(|(d, dw, _)| d.tap_spec(dw));
            forward_trunk_batched_lanes_with_taps_w4c(
                ctx.k,
                ctx.model,
                ctx.xport,
                ctx.slots,
                ctx.sc,
                &lanes,
                &tokens,
                any_spec,
                g_opt,
                tap_spec,
                cs_argmax,
                w4_plan.as_ref(),
            )?;
            let mut spec_captured = ctx.graphs.len() > g_before;
            if let Some(ref rm) = row_masks {
                apply_schema_mask_rows(ctx.k, ctx.model, ctx.sc, rm)?;
            }
            if let Some((ref eids, ref erows)) = eos_mask {
                mask_eos_rows(ctx.k, ctx.model, ctx.sc, eids, erows)?;
            }

            let mut outcomes: Vec<super::sample::VerifyOutcome> = Vec::with_capacity(b_cnt);
            let mut raw_rows_all: Option<Vec<Vec<(f32, u32)>>> = None;
            let mut save_h_done_all = vec![false; b_cnt];
            if all_pure_greedy {
                let sidxs: Vec<usize> = lanes.iter().map(|l| l.slot_idx).collect();
                let starts: Vec<i32> = lanes.iter().map(|l| l.row_start as i32).collect();
                let lens: Vec<i32> = lanes.iter().map(|l| l.row_len as i32).collect();
                let res = gpu_verify_lanes_greedy_ex(
                    ctx.k,
                    ctx.model,
                    ctx.xport,
                    ctx.slots,
                    ctx.sc,
                    &sidxs,
                    &starts,
                    &lens,
                    &tokens,
                    cs_argmax,
                )?;
                for b in 0..b_cnt {
                    save_h_done_all[b] = true;
                    let em = res[b].emitted.clone();
                    let acc = em.len().saturating_sub(1);
                    outcomes.push(super::sample::VerifyOutcome {
                        accepted_drafts: acc,
                        emitted: em,
                    });
                }
            } else if let Some((ref vp_lanes, blk_flag)) = gpu_vp_in {
                let vp_in: Vec<VpLaneVerifyIn<'_>> = vp_lanes
                    .iter()
                    .map(|vp| VpLaneVerifyIn {
                        slot_idx: vp.slot_idx,
                        r0: vp.r0,
                        rlen: vp.rlen,
                        temp: vp.temp,
                        top_p: vp.top_p,
                        min_p: vp.min_p,
                        top_k: vp.top_k,
                        rep_pen: vp.rep_pen,
                        freq_pen: vp.freq_pen,
                        pres_pen: vp.pres_pen,
                        rng_state: vp.rng_state,
                        q_dists: &vp.q_dists,
                    })
                    .collect();
                let res = gpu_verify_lanes_vp(
                    ctx.k,
                    ctx.model,
                    ctx.xport,
                    ctx.slots,
                    ctx.sc,
                    &vp_in,
                    &tokens,
                    blk_flag,
                )?;
                let fb_rows = if res.any_overflow || any_lp {
                    if !res.any_overflow {
                        if let Some(c) = ctx.tp_coord.as_mut() {
                            c.broadcast(&TpOp::Topk64 { m: m_tot, k_top: 64 })?;
                        }
                    }
                    Some(topk64_vocab_parallel(ctx.k, ctx.model, ctx.xport, ctx.sc, m_tot, 64)?)
                } else {
                    None
                };
                for b in 0..b_cnt {
                    if !res.lanes[b].overflow {
                        active[ready[b]].rng.state = res.rng_states[b];
                        save_h_done_all[b] = true;
                        let em = res.lanes[b].emitted.clone();
                        let acc = em.len().saturating_sub(1);
                        outcomes.push(super::sample::VerifyOutcome {
                            accepted_drafts: acc,
                            emitted: em,
                        });
                    } else {
                        let r0 = lanes[b].row_start;
                        let rlen = lanes[b].row_len;
                        let req = &mut active[ready[b]];
                        let target_rows = fb_rows.as_ref().unwrap();
                        let slice = target_rows[r0..r0 + rlen].to_vec();
                        let has_pen = has_penalties(&req.job.sample)
                            && ctx.sc.pen_hist_ptr_opt(lanes[b].slot_idx) != 0;
                        let tc_opt = if has_pen { None } else { Some(&req.token_counts) };
                        let out = verify_leviathan_rows(
                            slice,
                            &drafts_all[b],
                            &qdists_all[b],
                            &req.job.sample,
                            tc_opt,
                            &mut req.rng,
                        );
                        outcomes.push(out);
                    }
                }
                if any_lp {
                    raw_rows_all = fb_rows;
                }
            } else {
                let target_rows = topk64_vocab_parallel(ctx.k, ctx.model, ctx.xport, ctx.sc, m_tot, 64)?;
                if any_lp {
                    raw_rows_all = Some(target_rows.clone());
                }
                for b in 0..b_cnt {
                    let r0 = lanes[b].row_start;
                    let rlen = lanes[b].row_len;
                    let req = &mut active[ready[b]];
                    let slice = target_rows[r0..r0 + rlen].to_vec();
                    let out = verify_leviathan_rows(
                        slice,
                        &drafts_all[b],
                        &qdists_all[b],
                        &req.job.sample,
                        Some(&req.token_counts),
                        &mut req.rng,
                    );
                    outcomes.push(out);
                }
            }

            // Optional exact full-vocab logprobs across ALL `m_tot` rows in ONE call!
            let all_stats = if any_lp {
                let mut probes = vec![0u32; m_tot];
                for b in 0..b_cnt {
                    let r0 = lanes[b].row_start;
                    for (j, &t) in outcomes[b].emitted.iter().enumerate() {
                        probes[r0 + j] = t;
                    }
                }
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::LogSoftmaxStats {
                        m: m_tot,
                        probe_ids: probes.clone(),
                    })?;
                }
                Some(log_softmax_stats_vocab_parallel(
                    ctx.k,
                    ctx.model,
                    ctx.xport,
                    ctx.sc,
                    m_tot,
                    &probes,
                )?)
            } else {
                None
            };

            let mut filtered_all: Vec<Vec<u32>> = Vec::with_capacity(b_cnt);
            let mut pen_bumps: Vec<(usize, Vec<u32>)> = Vec::new();
            for b in 0..b_cnt {
                let req = &mut active[ready[b]];
                let mut f = Vec::with_capacity(outcomes[b].emitted.len());
                for &raw_t in &outcomes[b].emitted {
                    f.push(crate::think_budget::filter_tok(&mut req.tb, raw_t));
                }
                if has_penalties(&req.job.sample) && !f.is_empty() {
                    pen_bumps.push((req.slot_idx, f.clone()));
                }
                filtered_all.push(f);
            }

            // Build ONE single `BatchedPostCommit` for all `B` lanes!
            let mut commit_items: Vec<BatchedCommitItem> = Vec::with_capacity(b_cnt);
            for b in 0..b_cnt {
                let req = &active[ready[b]];
                let sidx = req.slot_idx;
                let r0 = lanes[b].row_start;
                let rlen = lanes[b].row_len;
                let accepted = outcomes[b].accepted_drafts;
                let n_keep = accepted + 1;
                let _ = rlen;
                let do_rollback = any_spec;

                let mut mtp_set_pos = None;
                let mut mtp_commit_first_cur = None;
                let mut mtp_commit_extra = Vec::new();
                let mut mtp_commit_h_off = r0;
                if ctx.mtp_on && ctx.model.mtp.is_some() && req.mtp_h_primed {
                    if let Some((mtp_start, mtp_written)) = mtp_info_all[b] {
                        // Keep exact-trunk step d=0 (`mtp_start`), refresh accepted `1..n_keep`
                        // from exact trunk `sc.h_final`/`sc.mtp_h_fused[r0..r0+accepted]` via KV-only write.
                        let exact_kept = 1usize.min(mtp_written).min(n_keep);
                        let cur_pos = (mtp_start + exact_kept).min(ctx.slots[sidx].max_seq);
                        mtp_set_pos = Some(cur_pos);
                        if exact_kept == 0 {
                            mtp_commit_first_cur = Some(req.cur_tok as i32);
                            if accepted > 0 && cur_pos + 1 < ctx.slots[sidx].max_seq {
                                let refresh_n = accepted.min(ctx.slots[sidx].max_seq - (cur_pos + 1));
                                mtp_commit_h_off = r0;
                                mtp_commit_extra = drafts_all[b][..refresh_n]
                                    .iter()
                                    .map(|&t| t as i32)
                                    .collect();
                            }
                        } else if n_keep > exact_kept && cur_pos < ctx.slots[sidx].max_seq {
                            let refresh_n = (n_keep - exact_kept).min(ctx.slots[sidx].max_seq - cur_pos);
                            mtp_commit_h_off = r0 + (exact_kept - 1);
                            mtp_commit_extra = drafts_all[b][exact_kept - 1..exact_kept - 1 + refresh_n]
                                .iter()
                                .map(|&t| t as i32)
                                .collect();
                        }
                    } else {
                        mtp_commit_first_cur = Some(req.cur_tok as i32);
                        if accepted > 0 {
                            mtp_commit_h_off = r0;
                            mtp_commit_extra = drafts_all[b][..accepted]
                                .iter()
                                .map(|&t| t as i32)
                                .collect();
                        }
                    }
                }
                commit_items.push(BatchedCommitItem {
                    slot_idx: sidx,
                    base_lane: b,
                    log_row_start: r0,
                    do_rollback,
                    pre_pos: pre_positions[b],
                    n_keep,
                    mtp_set_pos,
                    mtp_commit_first_cur,
                    mtp_commit_extra,
                    mtp_commit_h_off,
                    save_h_row: r0 + accepted,
                    save_h_done: save_h_done_all[b],
                });
            }
            let df2_commits: Vec<(usize, usize, usize, usize)> = if ctx.df2_bundle.is_some() {
                commit_items
                    .iter()
                    .map(|it| (it.slot_idx, it.log_row_start, it.n_keep, it.pre_pos))
                    .collect()
            } else {
                Vec::new()
            };
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::BatchedPostCommit {
                    items: commit_items.clone(),
                    df2_commits: df2_commits.clone(),
                    pen_bumps: pen_bumps.clone(),
                })?;
            }
            let commit_tups: Vec<(usize, usize, usize, usize)> = commit_items
                .iter()
                .filter(|it| it.do_rollback)
                .map(|it| (it.slot_idx, it.log_row_start, it.pre_pos, it.n_keep))
                .collect();
            if !commit_tups.is_empty() {
                commit_after_verify_batched(ctx.k, ctx.slots, ctx.sc, &commit_tups)?;
            }
            if !df2_commits.is_empty() {
                if let Some((d, dw, dfl)) = ctx.df2_bundle.as_mut() {
                    d.commit_ctx_batched_slices(ctx.k, dw, dfl, ctx.max_seq_len, &df2_commits)?;
                    let nl_up: Vec<(usize, i32, usize)> = commit_items
                        .iter()
                        .map(|it| (it.slot_idx, it.save_h_row as i32, it.pre_pos + it.n_keep))
                        .collect();
                    d.update_nonlocal_dsa_from_sc(
                        ctx.k,
                        dw,
                        dfl,
                        dp(&ctx.sc.dsa_topk_idx),
                        ctx.model.cfg.dsa.topk,
                        &nl_up,
                    )?;
                }
            }
            for it in &commit_items {
                if let Some(pos) = it.mtp_set_pos {
                    ctx.slots[it.slot_idx].mtp_seq_len = pos;
                }
            }
            let mut first_slots = Vec::new();
            let mut first_toks = Vec::new();
            for it in &commit_items {
                if let Some(ct) = it.mtp_commit_first_cur {
                    first_slots.push(it.slot_idx);
                    first_toks.push(ct);
                }
            }
            for (cs, ct) in first_slots.chunks(NC_MAX_VERIFY).zip(first_toks.chunks(NC_MAX_VERIFY)) {
                let gm_before = ctx.graphs.len();
                let g_opt = if ctx.graphs_on { Some(&mut *ctx.graphs) } else { None };
                forward_mtp_batched_lanes(ctx.k, ctx.model, ctx.xport, ctx.slots, ctx.sc, cs, ct, true, false, g_opt)?;
                if ctx.graphs.len() > gm_before {
                    spec_captured = true;
                }
            }
            let extras: Vec<(usize, usize, &[i32])> = commit_items
                .iter()
                .filter(|it| !it.mtp_commit_extra.is_empty())
                .map(|it| (it.slot_idx, it.mtp_commit_h_off, it.mtp_commit_extra.as_slice()))
                .collect();
            if !extras.is_empty() {
                let g_opt = if ctx.graphs_on { Some(&mut *ctx.graphs) } else { None };
                commit_mtp_extra_batched(ctx.k, ctx.model, ctx.xport, ctx.slots, ctx.sc, &extras, g_opt)?;
            }
            for it in &commit_items {
                if !it.save_h_done {
                    save_h_final_row_to_slot(ctx.k, &ctx.slots[it.slot_idx], ctx.sc, it.save_h_row)?;
                } else {
                    save_h_mtp_row_to_slot(ctx.k, &ctx.slots[it.slot_idx], ctx.sc, it.save_h_row)?;
                }
            }
            if !pen_bumps.is_empty() {
                pen_hist_bump_batch(ctx.k, ctx.model, ctx.sc, &pen_bumps)?;
            }

            let ms = step_t0.elapsed().as_secs_f64() * 1e3;
            let total_emitted: usize = filtered_all.iter().map(Vec::len).sum();
            if !spec_captured {
                ctx.spec_policy
                    .observe_spec_round(b_cnt, batch_greedy, m_tot, &[], 0, ms, total_emitted);
                for b in 0..b_cnt {
                    if !used_copy_all[b] && !used_gaad_all[b] && !confs_all[b].is_empty() {
                        ctx.spec_policy.observe_confs_only(&confs_all[b], outcomes[b].accepted_drafts);
                    }
                }
            }
            for b in 0..b_cnt {
                let idx = ready[b];
                let req = &mut active[idx];
                req.mtp_h_primed = true;
                let kd = drafts_all[b].len();
                let accepted = outcomes[b].accepted_drafts;
                let r0 = lanes[b].row_start;
                let filtered = std::mem::take(&mut filtered_all[b]);
                if kd > 0 {
                    if used_copy_all[b] {
                        metrics::add(&metrics::COPYSPAN_ROUNDS, 1);
                        metrics::add(&metrics::COPYSPAN_DRAFTED, kd as u64);
                        metrics::add(&metrics::COPYSPAN_ACCEPTED, accepted as u64);
                        if let Some(cs) = req.copy_span.as_mut() {
                            cs.commit(copy_props[b].as_ref(), accepted, &filtered);
                        }
                    } else if used_gaad_all[b] {
                        metrics::add(&metrics::SPEC_ROUNDS, 1);
                        metrics::add(&metrics::SPEC_DRAFTED, kd as u64);
                        metrics::add(&metrics::SPEC_ACCEPTED, accepted as u64);
                        if let Some(cs) = req.copy_span.as_mut() {
                            cs.commit(None, 0, &filtered);
                        }
                    } else {
                        metrics::add(&metrics::SPEC_ROUNDS, 1);
                        metrics::add(&metrics::SPEC_DRAFTED, kd as u64);
                        metrics::add(&metrics::SPEC_ACCEPTED, accepted as u64);
                        req.mtp_dyn.observe(accepted, kd);
                        req.update_df2_round(accepted, kd, &qdists_all[b]);
                        ctx.spec_policy.observe_survival(
                            req.job.sample.temperature <= 0.0,
                            accepted,
                            kd,
                        );
                        if let Some(cs) = req.copy_span.as_mut() {
                            cs.note_neural_round(filtered.len());
                            cs.commit(None, 0, &filtered);
                        }
                    }
                    if ctx.reprobe_on && !used_copy_all[b] && !used_gaad_all[b] {
                        crate::mtp_reprobe::blend_cost_ema(
                            &mut req.spec_ema_ms,
                            &mut req.spec_ema_tok,
                            &mut req.spec_ema_n,
                            ms / (b_cnt as f64),
                            filtered.len() as f64,
                            spec_captured,
                            ctx.reprobe_cfg.probe_warmup,
                            ctx.reprobe_cfg.ema_w,
                        );
                        if !spec_captured {
                            if ctx.engine_ema_plain <= 0.0
                                && req.spec_ema_n >= ctx.reprobe_cfg.warmup
                            {
                                req.seed_plain_probe = true;
                            } else if ctx.engine_ema_plain > 0.0 {
                                let cost = if req.spec_ema_tok > 0.0 {
                                    req.spec_ema_ms / req.spec_ema_tok
                                } else {
                                    0.0
                                };
                                match req.reprobe.observe_round(
                                    cost,
                                    ctx.engine_ema_plain,
                                    ctx.reprobe_cfg,
                                ) {
                                    crate::mtp_reprobe::RoundVerdict::Continue
                                    | crate::mtp_reprobe::RoundVerdict::ConfirmControl => {}
                                    crate::mtp_reprobe::RoundVerdict::Off => {
                                        req.reprobe.went_off(0, false, ctx.reprobe_cfg);
                                    }
                                    crate::mtp_reprobe::RoundVerdict::ProbeFailed => {
                                        req.reprobe.went_off(0, true, ctx.reprobe_cfg);
                                    }
                                    crate::mtp_reprobe::RoundVerdict::ProbeSucceeded => {
                                        req.reprobe.probe_ok(ctx.reprobe_cfg);
                                    }
                                }
                            }
                        }
                    }
                } else if let Some(cs) = req.copy_span.as_mut() {
                    cs.commit(None, 0, &filtered);
                }

                for (j, tok_out) in filtered.into_iter().enumerate() {
                    let lp = if let (Some(top_n), Some(ref stats), Some(ref raw_rows)) =
                        (req.job.logprobs, all_stats.as_ref(), raw_rows_all.as_ref())
                    {
                        let (lse, chosen_logit) = stats[r0 + j];
                        let top = raw_rows[r0 + j]
                            .iter()
                            .take(top_n as usize)
                            .map(|&(lg, id)| (id, lg - lse))
                            .collect();
                        Some(crate::request_opts::TokenLogprob {
                            token_id: tok_out,
                            logprob: chosen_logit - lse,
                            top,
                        })
                    } else {
                        None
                    };
                    req.cur_tok = tok_out;
                    if let Some(er) = req.emit_tok_lp(tok_out, lp) {
                        finished.push((idx, er));
                        break;
                    }
                }
            }
            return Ok(());
        }

        // ---- Plain True Continuous Batching (`B = 2..32`, 1 token/lane in ONE weight sweep!) ----
        for chunk in ready.chunks(NC_MAX_VERIFY) {
            let plain_t0 = Instant::now();
            let cb = chunk.len();
            let mut lanes: Vec<BatchedLaneDesc> = Vec::with_capacity(cb);
            let mut tokens: Vec<i32> = Vec::with_capacity(cb);
            let srefs: Vec<Option<&crate::json_schema::SchemaTracker>> =
                chunk.iter().map(|&idx| active[idx].schema_tr.as_ref()).collect();
            let sbits = crate::json_schema::collect_bitsets_parallel(&srefs);
            let mut any_mask = false;
            let masks: Vec<Option<Vec<u32>>> = sbits
                .into_iter()
                .map(|opt| {
                    if let Some(bs) = opt {
                        any_mask = true;
                        Some((*bs).clone())
                    } else {
                        None
                    }
                })
                .collect();
            let mut any_lp = false;
            let mut all_pure_greedy = true;

            for (b, &idx) in chunk.iter().enumerate() {
                let req = &active[idx];
                let sidx = req.slot_idx;
                let pre_pos = ctx.slots[sidx].seq_len;
                vmm_prepare_slot_busy(ctx, sidx, pre_pos, pre_pos + 1, busy_slots)?;
                lanes.push(BatchedLaneDesc {
                    slot_idx: sidx,
                    row_start: b,
                    row_len: 1,
                });
                tokens.push(req.cur_tok as i32);
                if req.job.logprobs.is_some() {
                    any_lp = true;
                    all_pure_greedy = false;
                }
                if req.job.sample.temperature > 0.0 || has_penalties(&req.job.sample) {
                    all_pure_greedy = false;
                }
            }

            let row_masks = if any_mask { Some(masks) } else { None };
            let mut eos_rows = Vec::new();
            let mut eos_ids_union: Vec<u32> = Vec::new();
            for (b, &idx) in chunk.iter().enumerate() {
                let req = &active[idx];
                if req.generated < req.job.min_tokens && !req.job.eos_ids.is_empty() {
                    eos_rows.push(b);
                    for &id in &req.job.eos_ids {
                        if !eos_ids_union.contains(&id) {
                            eos_ids_union.push(id);
                        }
                    }
                }
            }
            let eos_mask = (!eos_rows.is_empty()).then_some((eos_ids_union, eos_rows));
            let use_gpu_vp = !all_pure_greedy;
            let gpu_vp_in = use_gpu_vp.then(|| {
                let vps: Vec<TpVpLaneIn> = (0..cb)
                    .map(|b| {
                        let req = &active[chunk[b]];
                        TpVpLaneIn {
                            slot_idx: lanes[b].slot_idx,
                            r0: b,
                            rlen: 1,
                            temp: req.job.sample.temperature,
                            top_p: req.job.sample.top_p,
                            min_p: req.job.sample.min_p,
                            top_k: req.job.sample.top_k,
                            rep_pen: req.job.sample.repetition_penalty,
                            freq_pen: req.job.sample.frequency_penalty,
                            pres_pen: req.job.sample.presence_penalty,
                            rng_state: req.rng.state,
                            q_dists: Vec::new(),
                        }
                    })
                    .collect();
                (vps, false)
            });
            crate::l2_pin::set_persisting_l2_phase(ctx.dev, true);
            let plain_g_before = ctx.graphs.len();
            let want_taps = ctx.df2_bundle.is_some();
            let no_masks = row_masks.is_none() && eos_mask.is_none();
            let w4_plan = if all_pure_greedy {
                build_w4cert_plan_greedy(ctx.sc, cb, no_masks, any_lp)
            } else if let Some((ref vps, _)) = gpu_vp_in {
                build_w4cert_plan_vp(ctx.sc, vps, cb, no_masks, any_lp)
            } else {
                None
            };
            let cs_argmax = if w4_plan.is_some() {
                false
            } else {
                cs_greedy_eligible(
                    ctx.sc,
                    ctx.model,
                    cb,
                    all_pure_greedy,
                    no_masks,
                )
            };
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::BatchedVerifyAndSample {
                    lanes: lanes.clone(),
                    tokens: tokens.clone(),
                    record_journal: false,
                    row_masks: row_masks.clone(),
                    pure_greedy: all_pure_greedy,
                    k_top: 64,
                    eos_mask: eos_mask.clone(),
                    want_taps,
                    gpu_vp: gpu_vp_in.clone(),
                    cs_argmax,
                    w4_cert: w4_plan.is_some(),
                })?;
            }
            let g_opt = if ctx.graphs_on { Some(&mut *ctx.graphs) } else { None };
            let tap_spec = want_taps
                .then_some(ctx.df2_bundle.as_ref())
                .flatten()
                .map(|(d, dw, _)| d.tap_spec(dw));
            forward_trunk_batched_lanes_with_taps_w4c(
                ctx.k,
                ctx.model,
                ctx.xport,
                ctx.slots,
                ctx.sc,
                &lanes,
                &tokens,
                false,
                g_opt,
                tap_spec,
                cs_argmax,
                w4_plan.as_ref(),
            )?;
            let mut plain_captured = ctx.graphs.len() > plain_g_before;
            if let Some(ref rm) = row_masks {
                apply_schema_mask_rows(ctx.k, ctx.model, ctx.sc, rm)?;
            }
            if let Some((ref eids, ref erows)) = eos_mask {
                mask_eos_rows(ctx.k, ctx.model, ctx.sc, eids, erows)?;
            }

            let mut chosen: Vec<u32> = Vec::with_capacity(cb);
            let mut raw_rows_opt: Option<Vec<Vec<(f32, u32)>>> = None;
            let mut save_h_done_all = vec![false; cb];
            if all_pure_greedy {
                let sidxs: Vec<usize> = lanes.iter().map(|l| l.slot_idx).collect();
                let starts: Vec<i32> = lanes.iter().map(|l| l.row_start as i32).collect();
                let lens: Vec<i32> = vec![1i32; cb];
                let res = gpu_verify_lanes_greedy_ex(
                    ctx.k,
                    ctx.model,
                    ctx.xport,
                    ctx.slots,
                    ctx.sc,
                    &sidxs,
                    &starts,
                    &lens,
                    &tokens,
                    cs_argmax,
                )?;
                for b in 0..cb {
                    save_h_done_all[b] = true;
                    chosen.push(res[b].emitted[0]);
                }
            } else if let Some((ref vp_lanes, blk_flag)) = gpu_vp_in {
                let vp_in: Vec<VpLaneVerifyIn<'_>> = vp_lanes
                    .iter()
                    .map(|vp| VpLaneVerifyIn {
                        slot_idx: vp.slot_idx,
                        r0: vp.r0,
                        rlen: vp.rlen,
                        temp: vp.temp,
                        top_p: vp.top_p,
                        min_p: vp.min_p,
                        top_k: vp.top_k,
                        rep_pen: vp.rep_pen,
                        freq_pen: vp.freq_pen,
                        pres_pen: vp.pres_pen,
                        rng_state: vp.rng_state,
                        q_dists: &vp.q_dists,
                    })
                    .collect();
                let res = gpu_verify_lanes_vp(
                    ctx.k,
                    ctx.model,
                    ctx.xport,
                    ctx.slots,
                    ctx.sc,
                    &vp_in,
                    &tokens,
                    blk_flag,
                )?;
                let fb_rows = if res.any_overflow || any_lp {
                    if !res.any_overflow {
                        if let Some(c) = ctx.tp_coord.as_mut() {
                            c.broadcast(&TpOp::Topk64 { m: cb, k_top: 64 })?;
                        }
                    }
                    Some(topk64_vocab_parallel(ctx.k, ctx.model, ctx.xport, ctx.sc, cb, 64)?)
                } else {
                    None
                };
                for (b, &idx) in chunk.iter().enumerate() {
                    if !res.lanes[b].overflow {
                        active[idx].rng.state = res.rng_states[b];
                        save_h_done_all[b] = true;
                        chosen.push(res.lanes[b].emitted[0]);
                    } else {
                        let req = &mut active[idx];
                        let mut row = fb_rows.as_ref().unwrap()[b].clone();
                        let has_pen = has_penalties(&req.job.sample)
                            && ctx.sc.pen_hist_ptr_opt(lanes[b].slot_idx) != 0;
                        let tc_opt = if has_pen { None } else { Some(&req.token_counts) };
                        apply_penalties_sparse(&mut row, tc_opt, &[], &req.job.sample);
                        let dist = build_target_dist(&row, &req.job.sample);
                        chosen.push(sample_from_dist(&dist, req.rng.next_f32()));
                    }
                }
                if any_lp {
                    raw_rows_opt = fb_rows;
                }
            } else {
                let mut rows = topk64_vocab_parallel(ctx.k, ctx.model, ctx.xport, ctx.sc, cb, 64)?;
                if any_lp {
                    raw_rows_opt = Some(rows.clone());
                }
                for (b, &idx) in chunk.iter().enumerate() {
                    let req = &mut active[idx];
                    apply_penalties_sparse(&mut rows[b], Some(&req.token_counts), &[], &req.job.sample);
                    let dist = build_target_dist(&rows[b], &req.job.sample);
                    chosen.push(sample_from_dist(&dist, req.rng.next_f32()));
                }
            }

            let all_stats = if any_lp {
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&TpOp::LogSoftmaxStats {
                        m: cb,
                        probe_ids: chosen.clone(),
                    })?;
                }
                Some(log_softmax_stats_vocab_parallel(
                    ctx.k,
                    ctx.model,
                    ctx.xport,
                    ctx.sc,
                    cb,
                    &chosen,
                )?)
            } else {
                None
            };

            let mut filtered_plain = Vec::with_capacity(cb);
            let mut pen_bumps: Vec<(usize, Vec<u32>)> = Vec::new();
            for (b, &idx) in chunk.iter().enumerate() {
                let req = &mut active[idx];
                let tok_out = crate::think_budget::filter_tok(&mut req.tb, chosen[b]);
                if has_penalties(&req.job.sample) {
                    pen_bumps.push((req.slot_idx, vec![tok_out]));
                }
                filtered_plain.push(tok_out);
            }

            let mut commit_items: Vec<BatchedCommitItem> = Vec::with_capacity(cb);
            for (b, &idx) in chunk.iter().enumerate() {
                let req = &active[idx];
                let sidx = req.slot_idx;
                let mtp_commit_first_cur = if ctx.mtp_on && ctx.model.mtp.is_some() && req.mtp_h_primed {
                    Some(req.cur_tok as i32)
                } else {
                    None
                };
                commit_items.push(BatchedCommitItem {
                    slot_idx: sidx,
                    base_lane: 0,
                    log_row_start: b,
                    do_rollback: false,
                    pre_pos: ctx.slots[sidx].seq_len.saturating_sub(1),
                    n_keep: 1,
                    mtp_set_pos: None,
                    mtp_commit_first_cur,
                    mtp_commit_extra: Vec::new(),
                    mtp_commit_h_off: b,
                    save_h_row: b,
                    save_h_done: save_h_done_all[b],
                });
            }
            let df2_commits: Vec<(usize, usize, usize, usize)> = if ctx.df2_bundle.is_some() {
                commit_items
                    .iter()
                    .map(|it| (it.slot_idx, it.log_row_start, it.n_keep, it.pre_pos))
                    .collect()
            } else {
                Vec::new()
            };
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::BatchedPostCommit {
                    items: commit_items.clone(),
                    df2_commits: df2_commits.clone(),
                    pen_bumps: pen_bumps.clone(),
                })?;
            }
            if !df2_commits.is_empty() {
                if let Some((d, dw, dfl)) = ctx.df2_bundle.as_mut() {
                    d.commit_ctx_batched_slices(ctx.k, dw, dfl, ctx.max_seq_len, &df2_commits)?;
                    let nl_up: Vec<(usize, i32, usize)> = commit_items
                        .iter()
                        .map(|it| (it.slot_idx, it.save_h_row as i32, it.pre_pos + it.n_keep))
                        .collect();
                    d.update_nonlocal_dsa_from_sc(
                        ctx.k,
                        dw,
                        dfl,
                        dp(&ctx.sc.dsa_topk_idx),
                        ctx.model.cfg.dsa.topk,
                        &nl_up,
                    )?;
                }
            }
            let mut first_slots = Vec::new();
            let mut first_toks = Vec::new();
            for it in &commit_items {
                if let Some(ct) = it.mtp_commit_first_cur {
                    first_slots.push(it.slot_idx);
                    first_toks.push(ct);
                }
            }
            for (cs, ct) in first_slots.chunks(NC_MAX_VERIFY).zip(first_toks.chunks(NC_MAX_VERIFY)) {
                let gm_before = ctx.graphs.len();
                let g_opt = if ctx.graphs_on { Some(&mut *ctx.graphs) } else { None };
                forward_mtp_batched_lanes(ctx.k, ctx.model, ctx.xport, ctx.slots, ctx.sc, cs, ct, true, false, g_opt)?;
                if ctx.graphs.len() > gm_before {
                    plain_captured = true;
                }
            }
            for it in &commit_items {
                if !it.save_h_done {
                    save_h_final_row_to_slot(ctx.k, &ctx.slots[it.slot_idx], ctx.sc, it.save_h_row)?;
                } else {
                    save_h_mtp_row_to_slot(ctx.k, &ctx.slots[it.slot_idx], ctx.sc, it.save_h_row)?;
                }
            }
            if !pen_bumps.is_empty() {
                pen_hist_bump_batch(ctx.k, ctx.model, ctx.sc, &pen_bumps)?;
            }

            let ms = plain_t0.elapsed().as_secs_f64() * 1e3;
            if !plain_captured && chunk.len() == b_cnt {
                ctx.spec_policy.observe_arm(0, batch_greedy, b_cnt, cb, ms);
            }
            for (b, &idx) in chunk.iter().enumerate() {
                let req = &mut active[idx];
                req.mtp_h_primed = true;
                let raw_t = chosen[b];
                let tok_out = filtered_plain[b];
                let lp = if let (Some(top_n), Some(ref stats), Some(ref raw_rows)) =
                    (req.job.logprobs, all_stats.as_ref(), raw_rows_opt.as_ref())
                {
                    let (lse, chosen_logit) = stats[b];
                    let top = raw_rows[b]
                        .iter()
                        .take(top_n as usize)
                        .map(|&(lg, id)| (id, lg - lse))
                        .collect();
                    Some(crate::request_opts::TokenLogprob {
                        token_id: raw_t,
                        logprob: chosen_logit - lse,
                        top,
                    })
                } else {
                    None
                };
                req.cur_tok = tok_out;
                if let Some(cs) = req.copy_span.as_mut() {
                    cs.commit(None, 0, &[tok_out]);
                }
                if ctx.reprobe_on
                    && !plain_captured
                    && req.reprobe.phase == crate::mtp_reprobe::Phase::Off
                    && req.reprobe.observe_plain(0.0, ctx.reprobe_cfg)
                        == crate::mtp_reprobe::PlainVerdict::ProbeDue
                {
                    req.reprobe.armed_for_probe();
                    req.spec_ema_ms = 0.0;
                    req.spec_ema_tok = 0.0;
                    req.spec_ema_n = 0;
                }
                if let Some(er) = req.emit_tok_lp(tok_out, lp) {
                    finished.push((idx, er));
                }
            }
        }
        Ok(())
    })();

    let _ = errored;
    res
}

/// Packed Multi-Prompt Short Prefill Pass (`ST-PF-026`): coalesces `>= 2` text-only
/// waiting/admitted prefill requests into ONE 40/52-layer trunk pass (`forward_trunk_batched_lanes_prefill`),
/// sharing weight streaming across all prompts, then samples any completed prompts' first tokens in one batch!
fn try_step_packed_prefills(
    ctx: &mut WorkerCtx<'_>,
    active: &mut [ActiveReq],
    finished: &mut Vec<(usize, EndReason)>,
    errored: &mut Vec<(usize, String)>,
) -> Result<bool> {
    if !ctx.tier.pack_on || active.len() < 2 {
        return Ok(false);
    }
    let cand_idxs: Vec<usize> = active
        .iter()
        .enumerate()
        .filter(|(_, r)| {
            !r.prefill_started
                && r.phase == ReqPhase::Prefill
                && r.job.images.is_empty()
                && r.schema_tr.is_none()
                && r.generated >= r.job.min_tokens
                && !r.job.tx.is_closed()
        })
        .map(|(i, _)| i)
        .take(ctx.max_batch.min(NC_MAX_VERIFY))
        .collect();
    if cand_idxs.len() < 2 {
        return Ok(false);
    }

    let mut ready_idxs = Vec::new();
    for &i in &cand_idxs {
        let (left, rest) = active.split_at_mut(i);
        let (req, _) = rest.split_first_mut().unwrap();
        if let Err(e) = prepare_first_prefill(ctx, req, left) {
            if crate::server::sticky_cuda_error(&e) || (ctx.tp_coord.is_some() && !is_pool_full(&e)) {
                return Err(e);
            }
            errored.push((i, format!("{e:#}")));
            continue;
        }
        if !req.verbatim_h_ready && req.cur_prefill < req.job.prompt_ids.len() {
            ready_idxs.push(i);
        }
    }
    if ready_idxs.len() < 2 {
        return Ok(false);
    }
    // Cold-burst LCP clustering: order prompts sharing long prefixes adjacent so batched prefills
    // maximize physical KV page dedup and prefix reuse.
    ready_idxs.sort_by(|&a, &b| {
        let pa = &active[a].job.prompt_ids;
        let pb = &active[b].job.prompt_ids;
        pa[..pa.len().min(512)]
            .cmp(&pb[..pb.len().min(512)])
            .then_with(|| (pa.len() - active[a].cur_prefill).cmp(&(pb.len() - active[b].cur_prefill)))
    });

    let dsa_topk = ctx.model.cfg.dsa.topk;
    let hw = ctx.slots[active[ready_idxs[0]].slot_idx].helix_world;
    let dense_cap = if hw > 1 { ctx.sc.helix_m_cap } else { ctx.sc.max_m };

    let mut packed_sel: Vec<(usize, usize, usize)> = Vec::new();
    let mut tot_rows = 0usize;
    let mut any_sparse = false;
    for &i in &ready_idxs {
        let req = &active[i];
        let c0 = req.cur_prefill;
        let rem = req.job.prompt_ids.len() - c0;
        let end_full = c0 + rem;
        let next_sparse = end_full > dsa_topk;
        let eff_cap = if any_sparse || next_sparse {
            NC_MAX_VERIFY
        } else {
            dense_cap
        };
        if tot_rows >= eff_cap {
            break;
        }
        let room = eff_cap - tot_rows;
        let take = if rem <= room {
            rem
        } else if !packed_sel.is_empty() && rem <= dense_cap && room < rem / 2 {
            break;
        } else {
            room
        };
        if c0 + take > dsa_topk {
            any_sparse = true;
            if tot_rows + take > NC_MAX_VERIFY {
                break;
            }
        }
        packed_sel.push((i, c0, c0 + take));
        tot_rows += take;
    }
    if packed_sel.len() < 2 || tot_rows == 0 {
        return Ok(false);
    }

    for &(i, _, _) in &packed_sel {
        let slot_idx = active[i].slot_idx;
        if std::mem::take(&mut active[i].pending_reset) {
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::Reset { slot_idx })?;
            }
        }
    }

    let mut lanes = Vec::with_capacity(packed_sel.len());
    let mut flat_toks = Vec::with_capacity(tot_rows);
    let mut done_bi = Vec::new();
    let mut df2_slices = Vec::with_capacity(packed_sel.len());
    for (bi, &(i, c0, c1)) in packed_sel.iter().enumerate() {
        let req = &active[i];
        let row_start = flat_toks.len();
        let row_len = c1 - c0;
        for &t in &req.job.prompt_ids[c0..c1] {
            flat_toks.push(t as i32);
        }
        lanes.push(crate::nemochonk::model::BatchedLaneDesc {
            slot_idx: req.slot_idx,
            row_start,
            row_len,
        });
        df2_slices.push((req.slot_idx, row_start, row_len, c0));
        if c1 == req.job.prompt_ids.len() {
            done_bi.push(bi);
        }
    }

    for &(i, c0, _) in &packed_sel {
        let sidx = active[i].slot_idx;
        prime_mtp_prefill_bridge_prev(ctx, sidx, &active[i].job.prompt_ids, c0)?;
    }

    crate::l2_pin::set_persisting_l2_phase(ctx.dev, false);
    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&TpOp::BatchedPrefill {
            lanes: lanes.clone(),
            tok_ids: flat_toks.clone(),
            done_lane_indices: done_bi.clone(),
        })?;
    }
    let tap_spec = ctx.df2_bundle.as_ref().map(|(d, dw, _)| d.tap_spec(dw));
    forward_trunk_batched_lanes_prefill(
        ctx.k,
        ctx.model,
        ctx.xport,
        ctx.slots,
        ctx.sc,
        &lanes,
        &flat_toks,
        &done_bi,
        tap_spec,
    )?;
    if let Some((d, dw, dfl)) = ctx.df2_bundle.as_mut() {
        d.commit_ctx_batched_slices(ctx.k, dw, dfl, ctx.max_seq_len, &df2_slices)?;
        let nl_up: Vec<(usize, i32, usize)> = lanes
            .iter()
            .zip(df2_slices.iter())
            .filter(|(_, &(_, _, rl, _))| rl > 0)
            .map(|(ln, &(sid, _, rl, base_p0))| (sid, (ln.row_start + ln.row_len - 1) as i32, base_p0 + rl))
            .collect();
        d.update_nonlocal_dsa_from_sc(
            ctx.k,
            dw,
            dfl,
            dp(&ctx.sc.dsa_topk_idx),
            ctx.model.cfg.dsa.topk,
            &nl_up,
        )?;
    }
    for (bi, &(i, c0, c1)) in packed_sel.iter().enumerate() {
        let sidx = active[i].slot_idx;
        prime_mtp_prefill_chunk(ctx, sidx, &active[i].job.prompt_ids, c0, c1, lanes[bi].row_start)?;
    }

    for &(i, _, c1) in &packed_sel {
        active[i].cur_prefill = c1;
    }

    if !done_bi.is_empty() {
        let done_n = done_bi.len();
        let need_topk = done_bi.iter().any(|&bi| {
            let r = &active[packed_sel[bi].0];
            r.job.sample.temperature > 0.0
                || r.job.logprobs.is_some()
                || has_penalties(&r.job.sample)
        });
        let sampled: Vec<(u32, Option<crate::request_opts::TokenLogprob>)> = if !need_topk {
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::Argmax { m: done_n })?;
            }
            let am = argmax_vocab_parallel(ctx.k, ctx.model, ctx.xport, ctx.sc, done_n)?;
            am.into_iter().map(|(t, _)| (t, None)).collect()
        } else {
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::Topk64 { m: done_n, k_top: 64 })?;
            }
            let mut rows = topk64_vocab_parallel(ctx.k, ctx.model, ctx.xport, ctx.sc, done_n, 64)?;
            let mut out = Vec::with_capacity(done_n);
            for (di, &bi) in done_bi.iter().enumerate() {
                let req = &mut active[packed_sel[bi].0];
                let raw_lp = req.job.logprobs.is_some().then(|| rows[di].clone());
                apply_penalties_sparse(&mut rows[di], Some(&req.token_counts), &[], &req.job.sample);
                let dist = build_target_dist(&rows[di], &req.job.sample);
                let ch = sample_from_dist(&dist, req.rng.next_f32());
                let lp = if let (Some(top_n), Some(ref cands)) = (req.job.logprobs, raw_lp) {
                    Some(compute_row_logprob(ctx, cands, ch, top_n)?)
                } else {
                    None
                };
                out.push((ch, lp));
            }
            out
        };

        let mut pen_updates = Vec::new();
        for (di, &bi) in done_bi.iter().enumerate() {
            let i = packed_sel[bi].0;
            let (raw_first, lp) = sampled[di].clone();
            let req = &mut active[i];
            let slot_idx = req.slot_idx;
            req.mtp_h_primed = true;
            let tok_out = crate::think_budget::filter_tok(&mut req.tb, raw_first);
            req.cur_tok = tok_out;
            req.observe_content_hint(&[tok_out], ctx.tok, ctx.df2_bundle.is_some());
            req.phase = ReqPhase::Decode;
            if has_penalties(&req.job.sample) {
                pen_updates.push((slot_idx, vec![tok_out]));
            }
            if let Some(bg) = req.pending_copy.take() {
                req.copy_span = Some(bg.join());
            }
            if let Some(cs) = req.copy_span.as_mut() {
                cs.commit(None, 0, &[tok_out]);
            }
            if let Some(er) = req.emit_tok_lp(tok_out, lp) {
                finished.push((i, er));
            }
        }
        if !pen_updates.is_empty() {
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::PenHistBump {
                    updates: pen_updates.clone(),
                })?;
            }
            pen_hist_bump_batch(ctx.k, ctx.model, ctx.sc, &pen_updates)?;
        }
        for &bi in &done_bi {
            let i = packed_sel[bi].0;
            let p_len = active[i].job.prompt_ids.len();
            if ctx.prefix_on && p_len >= 64 && p_len <= PREFIX_CACHE_MAX_TOKENS {
                let sidx = active[i].slot_idx;
                let toks = active[i].job.prompt_ids.clone();
                let vl = active[i].job.vl_digest;
                let ft = active[i].cur_tok;
                let greedy_clean = (active[i].job.sample.temperature <= 0.0
                    && !has_penalties(&active[i].job.sample)
                    && active[i].job.logprobs.is_none())
                .then_some(ft);
                save_prefix_checkpoint_ex(ctx, sidx, &toks, vl, true, greedy_clean, true);
            }
        }
    }
    Ok(true)
}

pub(super) fn run_continuous_scheduler(
    ctx: &mut WorkerCtx<'_>,
    job_rx: &mut mpsc::UnboundedReceiver<Job>,
) {
    let mut pending: VecDeque<(Job, Instant)> = VecDeque::new();
    let mut active: Vec<ActiveReq> = Vec::new();
    let mut free_slots: VecDeque<usize> = (0..ctx.max_batch).collect();
    let mut last_hb = Instant::now();

    // Boot-time CUDA Graph precapture (`ST-GRAPH-001`) + cuBLASLt/wide prefill warmup
    // (`ST-GRAPH-011` / `ST-IO-008`) on slot 0, then truncate slot 0 back to `0` physical pages (`ST-KV-028`).
    if !ctx.slots.is_empty() {
        let _ = ctx
            .tier
            .ensure_frontier_for_slot(ctx.dev, ctx.slots, ctx.tp_coord, 0);
        let t_pre = Instant::now();
        if let Err(e) = (|| -> Result<()> {
            vmm_prepare_slot(ctx, 0, 0, 64.min(ctx.max_seq_len), &[])?;
            let want_taps = ctx.df2_bundle.is_some();
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&TpOp::PrecaptureGraphs {
                    slot_idx: 0,
                    mtp_on: ctx.mtp_on,
                    want_taps,
                })?;
            }
            if ctx.graphs_on {
                crate::l2_pin::set_persisting_l2_phase(ctx.dev, true);
                let df2_taps = ctx.df2_bundle.as_ref().map(|(d, dw, _)| d.tap_spec(dw));
                let plain_ms = precapture_decode_graphs_with_taps(
                    ctx.k,
                    ctx.model,
                    ctx.xport,
                    &mut ctx.slots[0],
                    ctx.sc,
                    ctx.graphs,
                    0,
                    ctx.mtp_on,
                    df2_taps,
                )?;
                if plain_ms > 0.0 && ctx.engine_ema_plain <= 0.0 {
                    ctx.engine_ema_plain = plain_ms;
                }
            }
            crate::l2_pin::set_persisting_l2_phase(ctx.dev, false);
            warm_prefill_plans(
                ctx.k,
                ctx.model,
                ctx.xport,
                &mut ctx.slots[0],
                ctx.sc,
                ctx.mtp_on,
            )?;
            if let Some(pool) = ctx.vmm_pool {
                ctx.k.sync()?;
                let _ = pool.truncate(0, 0, ctx.k.stream())?;
            }
            Ok(())
        })() {
            crate::boot_report::warn(&format!("nemochonk boot warmup/precapture skipped: {e:#}"));
        } else {
            crate::boot_report::notice(&format!(
                "nemochonk: boot-precaptured decode/verify{} + warmed prefill plans in {:.2}s",
                if ctx.mtp_on { "+MTP" } else { "" },
                t_pre.elapsed().as_secs_f64()
            ));
        }
    }

    loop {
        // 1. Drain newly arrived HTTP requests and drop any pre-cancelled client channels
        while let Ok(j) = job_rx.try_recv() {
            if !j.tx.is_closed() {
                pending.push_back((j, Instant::now()));
            }
        }
        pending.retain(|(j, _)| !j.tx.is_closed());

        // If completely idle: run background `turn_compact`, park TP peers cleanly (`TpOp::Park`), or block on channel
        if active.is_empty() && pending.is_empty() {
            if ctx.tier.turn_nt != crate::turn_resume::NtMode::Off {
                let busy: Vec<usize> = Vec::new();
                let _ = ctx.tier.step_idle_turn_compact(
                    ctx.k,
                    ctx.model,
                    ctx.xport,
                    ctx.slots,
                    ctx.sc,
                    ctx.vmm_pool,
                    ctx.prefix_pool,
                    ctx.tp_coord,
                    ctx.df2_bundle,
                    &free_slots,
                    &busy,
                    || false,
                );
            }
            if !ctx.tier.park_sent && ctx.tier.last_busy.elapsed() >= Duration::from_millis(10) {
                if let Some(c) = ctx.tp_coord.as_mut() {
                    let _ = c.broadcast(&TpOp::Park);
                }
                crate::l2_pin::set_persisting_l2_phase(ctx.dev, false);
                ctx.tier.park_sent = true;
            }
            let mut got = None;
            for _ in 0..20 {
                match job_rx.try_recv() {
                    Ok(j) => {
                        got = Some(j);
                        break;
                    }
                    Err(mpsc::error::TryRecvError::Disconnected) => return,
                    Err(mpsc::error::TryRecvError::Empty) => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                }
            }
            if let Some(j) = got {
                pending.push_back((j, Instant::now()));
                ctx.tier.park_sent = false;
                ctx.tier.last_busy = Instant::now();
            } else {
                if last_hb.elapsed() >= Duration::from_secs(5) {
                    if let Some(c) = ctx.tp_coord.as_mut() {
                        let _ = c.broadcast(&TpOp::IdleNop);
                    }
                    last_hb = Instant::now();
                }
                continue;
            }
        } else {
            ctx.tier.park_sent = false;
            ctx.tier.last_busy = Instant::now();
        }

        // 1b. Short burst coalescing (`ST-PF-018`) when `--prefill-pack on --prefill-pack-wait on`
        if ctx.tier.pack_on
            && ctx.tier.pack_wait
            && active.is_empty()
            && pending.len() == 1
            && free_slots.len() >= 2
            && pending[0].0.prompt_ids.len() <= 512
            && pending[0].0.images.is_empty()
        {
            let wait_ms = ctx.tier.pack_wait_ms.min(3);
            if wait_ms > 0 {
                let deadline = Instant::now() + Duration::from_millis(wait_ms);
                while Instant::now() < deadline {
                    while let Ok(j) = job_rx.try_recv() {
                        if !j.tx.is_closed() {
                            pending.push_back((j, Instant::now()));
                        }
                    }
                    if pending.len() >= 4 {
                        break;
                    }
                    std::thread::sleep(Duration::from_micros(250));
                }
            }
        }

        // 2. Admission into free slots (`<= max_batch`, up to 32 lanes): `--lane-reserve` or Kelly-Stall!
        while !pending.is_empty() && !free_slots.is_empty() {
            let mut lr_picked: Option<(usize, usize)> = None;
            if !ctx.tier.reserve_cfg.reserve.is_zero() {
                let mut slots_busy = vec![true; ctx.max_batch];
                for &fs in &free_slots {
                    if fs < slots_busy.len() {
                        slots_busy[fs] = false;
                    }
                }
                let jobs_view: Vec<(&[u32], u64, Instant)> = pending
                    .iter()
                    .map(|(j, t)| (j.prompt_ids.as_slice(), j.vl_digest, *t))
                    .collect();
                if let Some(plan_opt) = ctx.tier.plan_lane_reserve_admit(&slots_busy, &jobs_view) {
                    match plan_opt {
                        Some(pair) => lr_picked = Some(pair),
                        None => break,
                    }
                }
            }
            let (idx, slot_idx) = if let Some((wi, sl)) = lr_picked {
                match ensure_slot_allocated(ctx, sl) {
                    Ok(true) => {
                        if let Some(pos) = free_slots.iter().position(|&x| x == sl) {
                            free_slots.remove(pos);
                        }
                        (wi, sl)
                    }
                    Ok(false) => break,
                    Err(e) => {
                        if let Some((j, _)) = pending.remove(wi) {
                            let _ = j.tx.send(WorkerEvent::Error(format!("slot alloc failed: {e:#}")));
                        }
                        continue;
                    }
                }
            } else {
                let now = Instant::now();
                let pick = crate::kelly_sched::pick_admission_idx(
                    pending.len(),
                    ctx.sched_pol,
                    now,
                    |i| (pending[i].0.prompt_ids.len(), pending[i].1),
                );
                let Some(idx) = pick else { break };
                let next_slot = *free_slots.front().unwrap();
                match ensure_slot_allocated(ctx, next_slot) {
                    Ok(true) => {}
                    Ok(false) => break,
                    Err(e) => {
                        if let Some((j, _)) = pending.remove(idx) {
                            let _ = j.tx.send(WorkerEvent::Error(format!("slot alloc failed: {e:#}")));
                        }
                        continue;
                    }
                }
                (idx, free_slots.pop_front().unwrap())
            };
            let (job, _) = pending.remove(idx).unwrap();
            match init_active_req(ctx, slot_idx, job) {
                Ok(ar) => active.push(ar),
                Err(e) => {
                    free_slots.push_front(slot_idx);
                    crate::boot_report::warn(&format!("nemochonk init_active_req failed: {e:#}"));
                }
            }
        }

        // 3. Step all active requests:
        //    - Optional packed multi-prompt prefill batch (`ST-PF-026`)
        //    - Sarathi chunked prefill for `ReqPhase::Prefill` lanes
        //    - True continuous multi-lane batching (`ST-SERV-001` / `ST-SPEC-013`) when `>= 2` decode lanes are ready!
        let n_decoding = active.iter().filter(|r| r.phase == ReqPhase::Decode).count();
        let mut finished: Vec<(usize, EndReason)> = Vec::new();
        let mut errored: Vec<(usize, String)> = Vec::new();
        let mut fatal_err: Option<anyhow::Error> = None;
        // A lane whose client hung up is never stepped again: its pages may go to others right away.
        ctx.busy_slots = active
            .iter()
            .filter(|r| r.prefill_started && !r.job.tx.is_closed())
            .map(|r| r.slot_idx)
            .collect();
        if let Err(e) = try_step_packed_prefills(ctx, &mut active, &mut finished, &mut errored) {
            fatal_err = Some(e);
        }
        let mut decode_idxs: Vec<usize> = Vec::new();

        for i in 0..active.len() {
            if fatal_err.is_some() {
                break;
            }
            if active[i].job.tx.is_closed() {
                finished.push((i, EndReason::Stop));
                continue;
            }
            if finished.iter().any(|&(fi, _)| fi == i) || errored.iter().any(|&(ei, _)| ei == i) {
                continue;
            }
            if active[i].phase == ReqPhase::Decode {
                decode_idxs.push(i);
                continue;
            }

            let (left, rest) = active.split_at_mut(i);
            let (req, _right) = rest.split_first_mut().unwrap();
            let res = if !req.prefill_started {
                if let Err(e) = prepare_first_prefill(ctx, req, left) {
                    Err(e)
                } else {
                    step_prefill_chunk(ctx, req, n_decoding)
                }
            } else {
                step_prefill_chunk(ctx, req, n_decoding)
            };
            match res {
                Ok(Some(er)) => finished.push((i, er)),
                Ok(None) => {}
                Err(e) => {
                    if crate::server::sticky_cuda_error(&e) || (ctx.tp_coord.is_some() && !is_pool_full(&e)) {
                        fatal_err = Some(e);
                        break;
                    }
                    errored.push((i, format!("{e:#}")));
                }
            }
            let _ = crate::thermal::pace_pass(false, || ctx.k.sync());
        }

        // Take the pages of a batched step before any draft is sent: a lane that gets none ends alone.
        if let (Some(pool), true) = (ctx.vmm_pool, fatal_err.is_none() && decode_idxs.len() >= 2) {
            for i in std::mem::take(&mut decode_idxs) {
                let s = active[i].slot_idx;
                let pos = ctx.slots[s].seq_len;
                let want = pos + NC_MAX_VERIFY;
                if fatal_err.is_some() || pos == 0 || pool.extent_rows(want) <= pool.mapped_rows(s) {
                    decode_idxs.push(i);
                    continue;
                }
                match vmm_prepare_slot(ctx, s, pos, want, &[]) {
                    Ok(()) => decode_idxs.push(i),
                    Err(e) if is_pool_full(&e) => {
                        finished.push((i, EndReason::Length));
                        ctx.busy_slots.retain(|&b| b != s);
                    }
                    Err(e) => fatal_err = Some(e),
                }
            }
        }

        if fatal_err.is_none() && decode_idxs.len() == 1 {
            let i = decode_idxs[0];
            let (left, rest) = active.split_at_mut(i);
            let (req, _right) = rest.split_first_mut().unwrap();
            match step_decode_req(ctx, req, left) {
                Ok(Some(er)) => finished.push((i, er)),
                Ok(None) => {}
                Err(e) if is_pool_full(&e) => finished.push((i, EndReason::Length)),
                Err(e) => {
                    if crate::server::sticky_cuda_error(&e) || ctx.tp_coord.is_some() {
                        fatal_err = Some(e);
                    } else {
                        errored.push((i, format!("{e:#}")));
                    }
                }
            }
            let _ = crate::thermal::pace_pass(false, || ctx.k.sync());
        } else if fatal_err.is_none() && decode_idxs.len() >= 2 {
            let busy_slots = ctx.busy_slots.clone();
            if let Err(e) = step_decode_batched(ctx, &mut active, &decode_idxs, &busy_slots, &mut finished, &mut errored) {
                if crate::server::sticky_cuda_error(&e) || (ctx.tp_coord.is_some() && !is_pool_full(&e)) {
                    fatal_err = Some(e);
                } else {
                    let msg = format!("{e:#}");
                    for &idx in &decode_idxs {
                        errored.push((idx, msg.clone()));
                    }
                }
            }
            let _ = crate::thermal::pace_pass(false, || ctx.k.sync());
        }

        if let Some(e) = fatal_err {
            let why = format!("nemochonk fatal worker error: {e:#}");
            crate::boot_report::warn(&why);
            crate::server::set_engine_dead(&why);
            for req in active.drain(..) {
                let _ = req.job.tx.send(WorkerEvent::Error(why.clone()));
            }
            for (j, _) in pending.drain(..) {
                let _ = j.tx.send(WorkerEvent::Error(why.clone()));
            }
            if let Some(c) = ctx.tp_coord.as_mut() {
                let _ = c.broadcast(&TpOp::Shutdown);
            }
            return;
        }

        // 4. Retire finished / errored requests & release slots
        let mut drop_indices: Vec<usize> = finished
            .iter()
            .map(|&(i, _)| i)
            .chain(errored.iter().map(|&(i, _)| i))
            .collect();
        drop_indices.sort_unstable();
        drop_indices.dedup();

        for &(i, er) in &finished {
            let _ = active[i].job.tx.send(WorkerEvent::Done(er));
            if let Some(gsam) = ctx.global_sam.as_mut() {
                if !active[i].job.sample.seed_explicit {
                    let tail = &active[i].full_ctx[active[i].full_ctx.len().saturating_sub(2048)..];
                    gsam.extend(tail);
                }
            }
            if let Some(cr) = ctx.copy_rec.as_mut() {
                let p_len = active[i].job.prompt_ids.len();
                let _ = cr.add_prompt(&active[i].job.prompt_ids);
                if active[i].full_ctx.len() > p_len {
                    let tail_start = p_len.saturating_sub(32);
                    let _ = cr.add_reply(
                        &active[i].job.prompt_ids[tail_start..],
                        &active[i].full_ctx[p_len..],
                    );
                }
            }
        }
        for (i, msg) in errored {
            let _ = active[i].job.tx.send(WorkerEvent::Error(msg));
        }

        for idx in drop_indices.into_iter().rev() {
            let had_err = finished.iter().find(|&&(fi, _)| fi == idx).is_none();
            let normal_fin = !had_err && !active[idx].job.tx.is_closed();
            let req = active.remove(idx);
            ctx.tier.record_release(
                req.slot_idx,
                normal_fin,
                // A lane that never started still holds the rows of its previous conversation.
                if req.prefill_started { &req.full_ctx } else { &[] },
                req.job.vl_digest,
                ctx.kv_dtype,
            );
            let keep_live_kv = normal_fin
                && (req.slot_idx < ctx.tier.frontier_slots || !ctx.tier.reserve_cfg.reserve.is_zero());
            if let Some(pool) = ctx.vmm_pool {
                if !keep_live_kv {
                    let _ = ctx.k.sync();
                    let _ = pool.truncate(req.slot_idx, 0, ctx.k.stream());
                    // The peers hold the same pages for this lane: without this they keep them, the head counts
                    // them as free, picks no victims, and a later prompt ends the peer with "pool exhausted".
                    if let Some(c) = ctx.tp_coord.as_mut() {
                        let _ = c.broadcast(&TpOp::VmmPrepare {
                            slot_idx: req.slot_idx,
                            keep: 0,
                            want: 0,
                            victims: vec![req.slot_idx],
                        });
                    }
                }
            }
            free_slots.push_back(req.slot_idx);
        }

        publish_kv_occupancy(ctx, &active);
        evict_prefix_if_pressure(ctx);
        crate::thermal::pace();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A prompt that replaces everything in its lane fits when the lane's own pages and an idle lane's make
    /// the room, also where the two lanes share pages.
    #[test]
    fn vmm_victims_count_pages_shared_with_an_idle_lane_gpu() {
        use crate::kv_vmm::{planes::PlanePool, Mode, PAGE};
        let dev = CudaDevice::new(0).expect("cuda dev 0");
        dev.bind_to_thread().unwrap();
        // 4,096 rows are one page; 8 pages in all. An extent has 1,024 spare rows.
        let mut pool = PlanePool::new(dev.clone(), Mode::Lazy, Some(8 * PAGE), 2, 32_768, 0).unwrap();
        let _base = pool.reserve_slab_linear(1, 32_768, 512, 1, false).unwrap();
        pool.seal_and_map_floor().unwrap();
        let null_stream: cudarc::driver::sys::CUstream = std::ptr::null_mut();
        pool.ensure(0, 15_000).unwrap();
        pool.alias_fork(0, 1, 16_384, null_stream).unwrap();
        pool.ensure(1, 19_000).unwrap();
        assert_eq!((pool.free_pages(), pool.shared_mappings()), (3, 4));
        assert!(vmm_compute_victims(&pool, 2, 1, 0, 31_000, &[0, 1]).is_err(), "lane 0 is busy");
        let victims = vmm_compute_victims(&pool, 2, 1, 0, 27_000, &[1]).unwrap();
        for &v in &victims {
            pool.truncate(v, 0, null_stream).unwrap();
        }
        pool.ensure(1, 27_000).unwrap();
        assert_eq!(pool.free_pages(), 1);
    }

    #[test]
    fn pfxpool2_five_level_chain_restores_ascending_with_leaf_only_gdp() {
        let mut pool: crate::prefix_pool::Pool<(u64, usize)> = crate::prefix_pool::Pool::new(1 << 30);
        let lens = [884usize, 3482, 6953, 13876, 27740];
        let full: Vec<u32> = (0..27741u32).map(|i| (i % 997) + 10).collect();

        for &len in &lens {
            let toks = &full[..len];
            let parent_cand = pool
                .best_parent_by_prefix(toks, crate::prefix_pool::PFXPOOL2_MAX_DEPTH, |_| true)
                .map(|(pi, plen)| (pool.get(pi).unwrap().id, plen));
            let key = hash_prefix_tokens(toks);
            let _ = pool.insert_marked(
                toks.to_vec(),
                (len * 1024) as u64,
                (key, len),
                Vec::new(),
                parent_cand,
                vec![(len, key)],
            );
        }

        // Verify lookup & reversed row_parts for every depth 0..=4!
        for &len in &lens {
            let query = &full[..len];
            let (idx, hit_len) = pool.lookup_matching(query, query.len(), |_| true).expect("hit");
            assert_eq!(hit_len, len);
            let mut rp = pool.row_parts(idx, hit_len).expect("row_parts");
            rp.reverse();

            let mut expected_lo = 0usize;
            let mut leaf_hits = 0usize;
            let mut restored_seq_len = 0usize;
            for (ei, lo, hi) in rp {
                assert_eq!(lo, expected_lo, "disjoint ascending slices for len={len}");
                expected_lo = hi;
                let e = pool.get(ei).unwrap();
                let is_leaf = ei == idx;
                if is_leaf {
                    leaf_hits += 1;
                    restored_seq_len = e.buf.1;
                }
            }
            assert_eq!(expected_lo, len);
            assert_eq!(leaf_hits, 1, "exactly one leaf restore for len={len}");
            assert_eq!(restored_seq_len, len, "leaf seq_len must match hit_len={len}");
        }
    }

    #[test]
    fn dynamic_mtp_depth_promotes_demotes_and_respects_fixed() {
        // Dynamic mode starts at 3 (capped by max_depth=7), promotes up to 7 on strong hits, demotes down to 1 on low hits
        let mut d = DynamicMtpDepth::new(7, true);
        assert_eq!(d.depth(), 3);
        for _ in 0..6 {
            d.observe(3, 3);
        }
        assert_eq!(d.depth(), 4, "should promote 3 -> 4 after 6 full hits");
        for _ in 0..6 {
            d.observe(4, 4);
        }
        assert_eq!(d.depth(), 5);
        for _ in 0..6 {
            d.observe(5, 5);
        }
        assert_eq!(d.depth(), 6);
        for _ in 0..6 {
            d.observe(6, 6);
        }
        assert_eq!(d.depth(), 7);
        for _ in 0..6 {
            d.observe(7, 7);
        }
        assert_eq!(d.depth(), 7, "must not exceed max_depth=7");

        // Now feed high-entropy 0-accept rounds: must smoothly demote back down to 1
        for _ in 0..60 {
            let cur = d.depth();
            d.observe(0, cur);
        }
        assert_eq!(d.depth(), 1, "must demote to floor depth=1");

        // Fixed mode stays pinned at exact requested depth regardless of observations
        let mut fx = DynamicMtpDepth::new(5, false);
        assert_eq!(fx.depth(), 5);
        for _ in 0..20 {
            fx.observe(0, 5);
        }
        assert_eq!(fx.depth(), 5, "fixed mode must stay pinned at 5");
    }

    #[test]
    fn sam_tree_verify_is_lossless_at_t_gt_0_and_exact_greedy() {
        // Root 0 (`100`) -> child 1 (`10`, par 0), child 2 (`20`, par 0), child 3 (`30`, par 1).
        let tokens = [100u32, 10, 20, 30];
        let parent = [-1i32, 0, 0, 1];
        let pack_row = |pairs: &[(u32, f32)]| -> ([u64; 64], i32) {
            let mut out = [0u64; 64];
            for (i, &(t, p)) in pairs.iter().enumerate() {
                out[i] = (t as u64) | ((p.to_bits() as u64) << 32);
            }
            (out, pairs.len() as i32)
        };
        let mut dist_packed = vec![0u64; 4 * 64];
        let mut dist_n = vec![1i32; 4];
        let (r0, n0) = pack_row(&[(20, 0.45), (99, 0.35), (10, 0.20)]);
        dist_packed[0..64].copy_from_slice(&r0);
        dist_n[0] = n0;
        let (r1, n1) = pack_row(&[(30, 0.70), (88, 0.30)]);
        dist_packed[64..128].copy_from_slice(&r1);
        dist_n[1] = n1;
        let (r2, n2) = pack_row(&[(77, 1.0)]);
        dist_packed[128..192].copy_from_slice(&r2);
        dist_n[2] = n2;
        let (r3, n3) = pack_row(&[(66, 1.0)]);
        dist_packed[192..256].copy_from_slice(&r3);
        dist_n[3] = n3;

        // T=0 takes branch 0->2 (token 20) and emits bonus 77 from node 2.
        let (path0, em0, alt0) =
            verify_sam_tree_exact(&tokens, &parent, &dist_packed, &dist_n, 0.0, |_, _| 0.5);
        assert_eq!(path0, vec![0, 2]);
        assert_eq!(em0, vec![20, 77]);
        assert!(alt0);

        // T>0 first-token empirical frequencies must match r0 = {20: 0.45, 99: 0.35, 10: 0.20}.
        let mut rng_s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u = || {
            rng_s ^= rng_s << 13;
            rng_s ^= rng_s >> 7;
            rng_s ^= rng_s << 17;
            ((rng_s >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
        };
        let n_trials = 40_000;
        let mut cnt = [0usize; 3];
        for _ in 0..n_trials {
            let (_p, em, _) =
                verify_sam_tree_exact(&tokens, &parent, &dist_packed, &dist_n, 0.8, |_, _| next_u());
            match em[0] {
                20 => cnt[0] += 1,
                99 => cnt[1] += 1,
                10 => cnt[2] += 1,
                other => panic!("unexpected token {other}"),
            }
        }
        let inv = 1.0 / (n_trials as f64);
        assert!((cnt[0] as f64 * inv - 0.45).abs() < 0.015);
        assert!((cnt[1] as f64 * inv - 0.35).abs() < 0.015);
        assert!((cnt[2] as f64 * inv - 0.20).abs() < 0.015);
    }
}

//! `hy4::serve::sched` — Continuous 32-lane (`MAX_LANES = 32`) + Sarathi interleaved scheduler
//! for `HYV4Flash` (`Hy4-flash-VeloQ1`):
//!   - Lazy VMM page pool (`PlanePool::from_opts` + `alias_fork_from` + `privatize_past`) across Sparse KV layers
//!   - Zero-duplication Engram rank-0 fetch -> TP peer broadcast
//!   - Active-lane VMM `/btw` & shared prefix reuse + `PFXPOOL2` checkpoint pool
//!   - 5L `DFly2` block drafter + `CopySpan` + `CopyRecord` + `SuffixDraft` + `PeriodicInt`
//!     with lossless verification across BOTH `T == 0.0` AND `T > 0.0`!

use super::metrics;
use super::{EndReason, Job, WorkerEvent, PREFIX_CACHE_MAX_ENTRIES, PREFIX_CACHE_MAX_TOKENS};
use crate::copy_span::{CopySpan, CopySpanCfg};
use crate::hy4::config::{Hy4Options, HY4_THINK_END_ID, HY4_THINK_START_ID};
use crate::hy4::gpu::dp;
use crate::hy4::model::{
    kv::{Hy4PrefixSnapshot, Hy4SequenceState, KvMode},
    scratch::MAX_BATCH_DEC,
    spec::{
        build_pivot_tree, dfly_adapt_opt, dfly_pack_batch_opt, dfly_tree_opt, sample_batch_rows,
        verify_and_sample_rows, verify_packed_batch_lanes, verify_tree_coupled_gumbel_rows,
        DflySpeculator, DwarpVerifyPlan, Hy4DwarpController, RowSampleCfg,
    },
    Hy4Engine, Hy4Scratch,
};
use crate::hy4::tp::{Hy4TpCoordinator, Hy4TpOp};
use anyhow::{ensure, Result};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::sync::mpsc;

// Cumulative lock-free telemetry counters feeding `crate::tel` -> `/health` & `/metrics`
static TEL_DF_STEPS: AtomicU64 = AtomicU64::new(0);
static TEL_DF_DRAFTS: AtomicU64 = AtomicU64::new(0);
static TEL_DF_ACCEPTED: AtomicU64 = AtomicU64::new(0);
static TEL_DF_EMITTED: AtomicU64 = AtomicU64::new(0);
static TEL_DF_ACC: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
static TEL_DF_ACCN: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
static TEL_TREE_STEPS: AtomicU64 = AtomicU64::new(0);
static TEL_TREE_DRAFTS: AtomicU64 = AtomicU64::new(0);
static TEL_TREE_ACCEPTED: AtomicU64 = AtomicU64::new(0);
static TEL_TREE_EMITTED: AtomicU64 = AtomicU64::new(0);
static TEL_TREE_NODES: AtomicU64 = AtomicU64::new(0);
static TEL_TREE_RESCUES: AtomicU64 = AtomicU64::new(0);

fn publish_hy4_tree_tel(nodes: usize, acc_drafts: usize, kept: usize, alt_won: bool) {
    let steps = TEL_TREE_STEPS.fetch_add(1, Ordering::Relaxed) + 1;
    let drafts = TEL_TREE_DRAFTS.fetch_add(nodes.saturating_sub(1) as u64, Ordering::Relaxed) + nodes.saturating_sub(1) as u64;
    let accepted = TEL_TREE_ACCEPTED.fetch_add(acc_drafts as u64, Ordering::Relaxed) + acc_drafts as u64;
    let emitted = TEL_TREE_EMITTED.fetch_add(kept as u64, Ordering::Relaxed) + kept as u64;
    let tot_nodes = TEL_TREE_NODES.fetch_add(nodes as u64, Ordering::Relaxed) + nodes as u64;
    let rescues = TEL_TREE_RESCUES.fetch_add(u64::from(alt_won), Ordering::Relaxed) + u64::from(alt_won);
    crate::tel::publish_df2_tree(steps, drafts, accepted, emitted, tot_nodes, rescues);
}

fn publish_hy4_spec_tel(k_draft: usize, acc_drafts: usize, kept: usize) {
    let steps = TEL_DF_STEPS.fetch_add(1, Ordering::Relaxed) + 1;
    let drafts = TEL_DF_DRAFTS.fetch_add(k_draft as u64, Ordering::Relaxed) + k_draft as u64;
    let accepted = TEL_DF_ACCEPTED.fetch_add(acc_drafts as u64, Ordering::Relaxed) + acc_drafts as u64;
    let emitted = TEL_DF_EMITTED.fetch_add(kept as u64, Ordering::Relaxed) + kept as u64;
    let mut acc_pairs = [(0u64, 0u64); 16];
    let reached = (acc_drafts + 1).min(k_draft).min(16);
    for col in 0..reached {
        TEL_DF_ACCN[col].fetch_add(1, Ordering::Relaxed);
        if col < acc_drafts {
            TEL_DF_ACC[col].fetch_add(1, Ordering::Relaxed);
        }
    }
    for col in 0..16 {
        acc_pairs[col] = (
            TEL_DF_ACC[col].load(Ordering::Relaxed),
            TEL_DF_ACCN[col].load(Ordering::Relaxed),
        );
    }
    crate::tel::publish_dflash(steps, drafts, accepted, emitted, k_draft + 1, &acc_pairs[..k_draft.min(16)]);
}

pub(super) struct WorkerCtx<'a> {
    pub engine: &'a mut Hy4Engine,
    pub sc: &'a mut Hy4Scratch,
    pub slots: &'a mut Vec<Hy4SequenceState>,
    pub vmm_pool: Option<&'a crate::kv_vmm::planes::PlanePool>,
    pub tp_coord: &'a mut Option<Hy4TpCoordinator>,
    pub tok: &'a crate::tokenizer::QwenTokenizer,
    pub opts: &'a Hy4Options,
    pub int_tbl: &'a AsciiIntTable,
    pub prefix_pool: &'a mut crate::prefix_pool::Pool<(u64, u64, Hy4PrefixSnapshot)>,
    pub copy_rec: &'a mut Option<crate::copy_record::CopyRecord>,
    pub reprobe_cfg: &'a crate::mtp_reprobe::ReProbeCfg,
    pub dwarp_ctrl: Hy4DwarpController,
    pub max_batch: usize,
    pub max_seq_len: usize,
    pub kv_mode: KvMode,
}

pub struct AsciiIntTable {
    vals: Vec<Option<i64>>,
}

impl AsciiIntTable {
    pub fn build(tok: &crate::tokenizer::QwenTokenizer, vocab_size: usize) -> Self {
        let mut vals = vec![None; vocab_size];
        for id in 0..vocab_size {
            if let Ok(s) = tok.decode(&[id as u32], false) {
                let b = s.as_bytes();
                if !b.is_empty() && b.len() <= 8 && b.iter().all(|c| c.is_ascii_digit()) {
                    if let Ok(v) = s.parse::<i64>() {
                        if b.len() == 1 || b[0] != b'0' {
                            vals[id] = Some(v);
                        }
                    }
                }
            }
        }
        Self { vals }
    }

    #[inline]
    fn get(&self, id: u32) -> Option<i64> {
        self.vals.get(id as usize).copied().flatten()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReqPhase {
    Prefill,
    Decode,
}

struct ActiveReq {
    slot_idx: usize,
    job: Job,
    vis_embeds_bf16: Option<Vec<u16>>,
    phase: ReqPhase,
    prefill_started: bool,
    cur_prefill: usize,
    split_last_tok: bool,
    tb: Option<crate::think_budget::ThinkBudget>,
    schema_tr: Option<crate::json_schema::SchemaTracker>,
    loop_det: Option<crate::loop_detect::LoopDetector>,
    reprobe: crate::mtp_reprobe::ReProbe,
    ema_ms: f64,
    ema_tok: f64,
    ema_n: usize,
    plain_ema: f64,
    confirm_next: bool,
    copy_span: Option<CopySpan>,
    pending_copy: Option<crate::host_pool::BgTask<CopySpan>>,
    full_ctx: Vec<u32>,
    cur_tok: u32,
    generated: usize,
    step_seed: u64,
    state_synced_for_prefix: bool,
    prefetched_engram: Option<(usize, usize, Vec<Vec<u16>>, Vec<Vec<u8>>)>,
}

impl ActiveReq {
    fn emit_tok(&mut self, tok_id: u32, lp: Option<crate::request_opts::TokenLogprob>) -> Option<EndReason> {
        self.generated += 1;
        metrics::add(&metrics::TOKENS_OUT, 1);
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

fn hash_prefix_tokens(ids: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &id in ids {
        for b in id.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    if h == 0 { 1 } else { h }
}

fn propose_periodic_int_draft(
    ctx: &[u32],
    tbl: &AsciiIntTable,
    tok: &crate::tokenizer::QwenTokenizer,
    vocab_size: usize,
    max_w: usize,
) -> Option<Vec<u32>> {
    if max_w < 2 || ctx.len() < 6 {
        return None;
    }
    let tail16 = &ctx[ctx.len().saturating_sub(16)..];
    if tail16.iter().filter(|&&id| tbl.get(id).is_some()).count() < 2 {
        return None;
    }
    let win = &ctx[ctx.len().saturating_sub(64)..];
    let n = win.len();
    for p in 1..=16usize {
        if n < 3 * p {
            continue;
        }
        let mut ok = true;
        let mut any_stride = false;
        let mut slot_delta = [0i64; 16];
        for r in 0..p {
            let t0 = win[n - 3 * p + r];
            let t1 = win[n - 2 * p + r];
            let t2 = win[n - p + r];
            if t0 == t1 && t1 == t2 {
                slot_delta[r] = 0;
            } else if let (Some(v0), Some(v1), Some(v2)) = (tbl.get(t0), tbl.get(t1), tbl.get(t2)) {
                let d1 = v1 - v0;
                let d2 = v2 - v1;
                if d1 == d2 && d1 != 0 && d1.abs() <= 10 {
                    slot_delta[r] = d1;
                    any_stride = true;
                } else {
                    ok = false;
                    break;
                }
            } else {
                ok = false;
                break;
            }
        }
        if !ok || !any_stride {
            continue;
        }
        let mut out = Vec::with_capacity(max_w);
        let mut cur_val = [0i64; 16];
        for r in 0..p {
            if slot_delta[r] != 0 {
                cur_val[r] = tbl.get(win[n - p + r]).unwrap_or(0);
            }
        }
        for step in 0..max_w {
            let r = step % p;
            if slot_delta[r] == 0 {
                let tid = win[n - p + r];
                if (tid as usize) >= vocab_size {
                    break;
                }
                out.push(tid);
            } else {
                cur_val[r] += slot_delta[r];
                if cur_val[r] < 0 {
                    break;
                }
                match tok.encode(&cur_val[r].to_string(), false) {
                    Ok(ids) if ids.len() == 1 && (ids[0] as usize) < vocab_size => out.push(ids[0]),
                    _ => break,
                }
            }
        }
        if out.len() >= 3 {
            return Some(out);
        }
    }
    None
}

fn ensure_slot_allocated(ctx: &mut WorkerCtx<'_>, slot_idx: usize) -> Result<bool> {
    if slot_idx < ctx.slots.len() {
        return Ok(true);
    }
    let avail = crate::memwatch::mem_available_bytes();
    let floor = crate::memwatch::watchdog_floor_bytes();
    let est = Hy4SequenceState::estimate_slot_bytes(&ctx.engine.weights.cfg, ctx.max_seq_len, ctx.kv_mode);
    let need = floor
        .saturating_add(crate::prefix_pool::UMA_PRESSURE_MARGIN_BYTES)
        .saturating_add(est);
    if let Some(av) = avail {
        if av < need && !ctx.prefix_pool.is_empty() {
            let evicted = ctx.prefix_pool.evict_for_pressure(need - av);
            if !evicted.is_empty() {
                let _ = ctx.engine.kernels.sync();
                let ids: Vec<u64> = evicted.iter().map(|e| e.buf.0).collect();
                if let Some(c) = ctx.tp_coord.as_mut() {
                    let _ = c.broadcast(&Hy4TpOp::PrefixEvict { ids });
                }
                drop(evicted);
                crate::uma_mem::trim(&ctx.engine.dev);
            }
        }
        if crate::memwatch::mem_available_bytes().unwrap_or(0) < need {
            return Ok(false);
        }
    }
    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&Hy4TpOp::EnsureSlot { slot_idx })?;
    }
    while ctx.slots.len() <= slot_idx {
        let st = Hy4SequenceState::alloc_standalone(&ctx.engine.dev, &ctx.engine.weights.cfg, ctx.max_seq_len, ctx.kv_mode)?;
        let (kb, ib) = st.kv_allocated_bytes();
        crate::metrics::kv_pool_add_bytes(0, kb);
        crate::metrics::kv_pool_add_bytes(1, ib);
        ctx.slots.push(st);
    }
    Ok(true)
}

fn save_prefix_checkpoint(ctx: &mut WorkerCtx<'_>, slot_idx: usize, toks: &[u32], vl_digest: u64) {
    if !ctx.opts.kv_prefix_cache || !ctx.prefix_pool.on() || toks.len() < 64 || toks.len() > PREFIX_CACHE_MAX_TOKENS {
        return;
    }
    if ctx.slots[slot_idx].seq_len != toks.len() || ctx.prefix_pool.contains(toks) {
        return;
    }
    let key = hash_prefix_tokens(toks) ^ vl_digest;
    let swa_win = ctx.engine.weights.cfg.sliding_window;
    if !ctx.slots[slot_idx].is_swa_fork_safe(toks.len(), swa_win) {
        return;
    }
    let parent_cand: Option<(u64, usize)> = ctx
        .prefix_pool
        .best_parent_by_prefix(toks, crate::prefix_pool::PFXPOOL2_MAX_DEPTH, |&(_, dig, _)| dig == vl_digest)
        .and_then(|(pi, plen)| {
            let aligned = (plen / 4) * 4;
            (aligned >= 64 && aligned < toks.len()).then(|| (ctx.prefix_pool.get(pi).unwrap().buf.0, aligned))
        });
    let row_start = parent_cand.map_or(0, |(_, r)| r);
    let keep_parent = parent_cand.map(|(pid, _)| pid);
    if let Ok(snap) = ctx.slots[slot_idx].capture_snapshot(&ctx.engine.dev, ctx.engine.stream(), row_start, swa_win) {
        let sbytes = snap.byte_cost as u64;
        if let Some(evicted) = ctx.prefix_pool.make_room_keeping(sbytes, toks.len(), keep_parent) {
            let mut ev_ids: Vec<u64> = evicted.iter().map(|e| e.buf.0).collect();
            let mut extra = Vec::new();
            while ctx.prefix_pool.len() >= PREFIX_CACHE_MAX_ENTRIES {
                let popped = ctx.prefix_pool.pop_lru_keeping(keep_parent);
                if popped.is_empty() {
                    break;
                }
                ev_ids.extend(popped.iter().map(|e| e.buf.0));
                extra.extend(popped);
            }
            if !ev_ids.is_empty() {
                let _ = ctx.engine.kernels.sync();
            }
            drop(evicted);
            drop(extra);
            if let Some(c) = ctx.tp_coord.as_mut() {
                if !ev_ids.is_empty() {
                    let _ = c.broadcast(&Hy4TpOp::PrefixEvict { ids: ev_ids });
                }
                let _ = c.broadcast(&Hy4TpOp::PrefixCapture {
                    slot_idx,
                    id: key,
                    keep_start: row_start,
                });
            }
            let _ = ctx.prefix_pool.insert_marked(
                toks.to_vec(),
                sbytes,
                (key, vl_digest, snap),
                Vec::new(),
                parent_cand,
                vec![(toks.len(), key)],
            );
        }
    }
}

fn evict_prefix_if_pressure(ctx: &mut WorkerCtx<'_>) {
    if ctx.prefix_pool.is_empty() {
        return;
    }
    let deficit = crate::prefix_pool::uma_pressure_deficit_live();
    if deficit > 0 {
        let evicted = ctx.prefix_pool.evict_for_pressure(deficit);
        if !evicted.is_empty() {
            let _ = ctx.engine.kernels.sync();
            let ids: Vec<u64> = evicted.iter().map(|e| e.buf.0).collect();
            if let Some(c) = ctx.tp_coord.as_mut() {
                let _ = c.broadcast(&Hy4TpOp::PrefixEvict { ids });
            }
            drop(evicted);
            crate::uma_mem::trim(&ctx.engine.dev);
        }
    }
}

fn admit_job(ctx: &mut WorkerCtx<'_>, slot_idx: usize, job: Job) -> Result<ActiveReq> {
    let vis_embeds_bf16 = if !job.images.is_empty() {
        if let Some(ref tower) = ctx.engine.vision {
            Some(tower.encode_images(&job.images)?)
        } else {
            None
        }
    } else {
        None
    };

    let tb = job.think_budget.map(|b| {
        let markers = crate::think_budget::Markers::new(
            vec![HY4_THINK_START_ID],
            vec![HY4_THINK_END_ID],
            vec![HY4_THINK_END_ID],
        )
        .with_cognitive_tokens(|s| ctx.tok.encode(s, false).ok());
        crate::think_budget::ThinkBudget::new(b, markers, &job.prompt_ids)
    });
    let schema_tr = job.schema.as_ref().map(|m| crate::json_schema::SchemaTracker::new(m.clone()));
    let loop_det = job
        .loop_detect
        .map(|(w, k)| crate::loop_detect::LoopDetector::new(w, Some(k)));
    let reprobe = crate::mtp_reprobe::ReProbe::new(ctx.reprobe_cfg);
    let (copy_span, pending_copy) = if ctx.opts.copy_span && schema_tr.is_none() {
        let cfg = CopySpanCfg::default();
        CopySpan::start_admit(&job.prompt_ids, cfg)
    } else {
        (None, None)
    };
    let full_ctx = job.prompt_ids.clone();
    let step_seed = job.seed;

    Ok(ActiveReq {
        slot_idx,
        job,
        vis_embeds_bf16,
        phase: ReqPhase::Prefill,
        prefill_started: false,
        cur_prefill: 0,
        split_last_tok: false,
        tb,
        schema_tr,
        loop_det,
        reprobe,
        ema_ms: 0.0,
        ema_tok: 0.0,
        ema_n: 0,
        plain_ema: 0.0,
        confirm_next: false,
        copy_span,
        pending_copy,
        full_ctx,
        cur_tok: 0,
        generated: 0,
        step_seed,
        state_synced_for_prefix: true,
        prefetched_engram: None,
    })
}

fn finalize_req(ctx: &mut WorkerCtx<'_>, req: ActiveReq, end: Option<EndReason>) {
    if let Some(reason) = end {
        let _ = req.job.tx.send(WorkerEvent::Done(reason));
    }
    let prompt_len = req.job.prompt_ids.len();
    let seq_len = ctx.slots[req.slot_idx].seq_len;
    if ctx.opts.kv_prefix_cache
        && req.generated >= 8
        && req.state_synced_for_prefix
        && seq_len > prompt_len
        && seq_len + 1 == req.full_ctx.len()
    {
        save_prefix_checkpoint(ctx, req.slot_idx, &req.full_ctx[..seq_len], req.job.vl_digest);
    }
    if let Some(rec) = ctx.copy_rec.as_mut() {
        if req.full_ctx.len() > prompt_len {
            let _ = rec.add_reply(&req.job.prompt_ids, &req.full_ctx[prompt_len..]);
        }
    }
}

fn hy4_pick_vmm_victims(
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

#[allow(clippy::too_many_arguments)]
fn step_prefill(
    ctx: &mut WorkerCtx<'_>,
    req: &mut ActiveReq,
    has_active_decoders: bool,
    slot_busy: &[bool],
    slot_toks: &mut [(Vec<u32>, u64)],
    slot_last_used: &[u64],
) -> Result<Option<EndReason>> {
    let slot_idx = req.slot_idx;
    let prompt_len = req.job.prompt_ids.len();

    if !req.prefill_started {
        req.prefill_started = true;
        let mut cached_tokens = 0usize;
        let max_usable = prompt_len.saturating_sub(1);

        // 1. Check active/warm resident VMM slot fork (`alias_fork_from`) when no custom vision embeds differ
        //    and the source slot's rolling SWA ring still holds the full `[reuse - swa_win .. reuse)` window.
        let swa_win = ctx.engine.weights.cfg.sliding_window;
        let mut best_live: Option<(usize, usize)> = None;
        if ctx.opts.kv_prefix_cache && max_usable >= 64 {
            for (s, (stoks, dig)) in slot_toks.iter().enumerate() {
                if s == slot_idx || *dig != req.job.vl_digest {
                    continue;
                }
                let lcp = stoks
                    .iter()
                    .zip(&req.job.prompt_ids)
                    .take_while(|(a, b)| a == b)
                    .count()
                    .min(max_usable);
                if lcp >= 64
                    && ctx.slots.get(s).is_some_and(|st| st.is_swa_fork_safe(lcp, swa_win))
                    && best_live.map_or(true, |b| lcp > b.1)
                {
                    best_live = Some((s, lcp));
                }
            }
        }

        // 2. Check prefix_pool checkpoint
        let pool_match = if ctx.opts.kv_prefix_cache && max_usable >= 64 {
            ctx.prefix_pool
                .lookup_matching(&req.job.prompt_ids, max_usable, |&(_, dig, ref snap)| {
                    dig == req.job.vl_digest && snap.swa_tail_start <= snap.seq_len
                })
        } else {
            None
        };

        if let Some((src, reuse)) = best_live.filter(|&(_, l)| l >= pool_match.map_or(0, |(_, pl)| pl)) {
            if let Some(pool) = ctx.vmm_pool.filter(|p| p.is_lazy()) {
                let need = pool.fork_pages_needed(src, slot_idx, reuse, prompt_len)?;
                if let Some(victims) = hy4_pick_vmm_victims(pool, slot_busy, slot_last_used, slot_idx, Some(src), need)? {
                    for &v in &victims {
                        slot_toks[v].0.clear();
                    }
                    if let Some(c) = ctx.tp_coord.as_mut() {
                        c.broadcast(&Hy4TpOp::PrefixFork {
                            src_slot: src,
                            dst_slot: slot_idx,
                            keep_len: reuse,
                        })?;
                    }
                    let (src_ref, dst_ref) = if src < slot_idx {
                        let (a, b) = ctx.slots.split_at_mut(slot_idx);
                        (&a[src], &mut b[0])
                    } else {
                        let (a, b) = ctx.slots.split_at_mut(src);
                        (&b[0], &mut a[slot_idx])
                    };
                    dst_ref.alias_fork_from(src_ref, Some(pool), reuse, swa_win, ctx.engine.stream())?;
                    cached_tokens = reuse;
                }
            }
        }

        if cached_tokens == 0 {
            if let Some((pidx, plen)) = pool_match {
                let reuse = plen.min(max_usable);
                ctx.prefix_pool.touch(pidx);
                let key = ctx.prefix_pool.get(pidx).unwrap().buf.0;
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&Hy4TpOp::PrefixRestore {
                        slot_idx,
                        id: key,
                        keep_start: 0,
                        target_len: reuse,
                    })?;
                }
                let snap = &ctx.prefix_pool.get(pidx).unwrap().buf.2;
                ctx.slots[slot_idx].restore_snapshot_slice(ctx.engine.stream(), snap, ctx.vmm_pool, Some(reuse))?;
                cached_tokens = reuse;
            } else {
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&Hy4TpOp::Reset { slot_idx })?;
                }
                ctx.slots[slot_idx].reset(ctx.vmm_pool, ctx.engine.stream())?;
            }
        }

        if cached_tokens > 0 {
            metrics::add(&metrics::PREFIX_HITS, 1);
        }
        req.cur_prefill = cached_tokens;
        req.split_last_tok = cached_tokens == 0 && prompt_len > 1 && req.vis_embeds_bf16.is_none();
        crate::metrics::record_prompt_tokens_cached(cached_tokens as u64);
        let _ = req.job.tx.send(WorkerEvent::Admitted(cached_tokens));
    }

    let chunk_mode = crate::kelly_sched::chunked_prefill_mode();
    let chunk_cap = crate::kelly_sched::prefill_chunk_size(
        chunk_mode,
        ctx.opts.prefill_chunk,
        ctx.opts.prefill_chunk.min(512),
        usize::from(has_active_decoders),
    )
    .min(super::super::model::scratch::MAX_M);
    let bulk_end = if req.split_last_tok { prompt_len - 1 } else { prompt_len };

    if req.cur_prefill < bulk_end {
        let end = (req.cur_prefill + chunk_cap).min(bulk_end);
        let chunk_ids = req.job.prompt_ids[req.cur_prefill..end].to_vec();
        let compute_logits = !req.split_last_tok && end == prompt_len;
        let hist_start = req.cur_prefill.saturating_sub(4);
        let hist_tail = req.job.prompt_ids[hist_start..req.cur_prefill].to_vec();
        // ST-PF-005: reuse GPU-overlapped prefetched Engram rows if ready from previous chunk!
        let (eng_raw, eng_ple) = match req.prefetched_engram.take() {
            Some((ps, pe, r, p)) if ps == req.cur_prefill && pe == end => (r, p),
            _ => ctx.engine.prepare_engram_host(&chunk_ids, &hist_tail, req.cur_prefill)?,
        };

        let vis_pm = req.job.vis_pos_map.as_ref().map(|v| v[req.cur_prefill..end].to_vec());
        let pos3 = if !req.job.pos3_flat.is_empty() {
            req.job.pos3_flat[req.cur_prefill * 3..end * 3].to_vec()
        } else {
            Vec::new()
        };
        let vis_emb_opt = if req.cur_prefill == 0 { req.vis_embeds_bf16.as_ref() } else { None };

        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&Hy4TpOp::PrefillChunk {
                slot_idx,
                tok_ids: chunk_ids.clone(),
                history_tail: hist_tail,
                vis_pos_map: vis_pm.clone(),
                vis_embeds_bf16: vis_emb_opt.cloned(),
                pos3_flat: pos3.clone(),
                engram_raw: eng_raw.clone(),
                engram_ple: eng_ple.clone(),
                compute_last_logits: compute_logits,
            })?;
        }
        ctx.engine.forward_tokens(
            &mut ctx.slots[slot_idx],
            ctx.sc,
            ctx.vmm_pool,
            &chunk_ids,
            vis_emb_opt.map(|v| v.as_slice()),
            vis_pm.as_deref(),
            (!pos3.is_empty()).then_some(pos3.as_slice()),
            &eng_raw,
            &eng_ple,
            compute_logits,
            compute_logits,
            false,
        )?;
        // ST-PF-005: While GPU asynchronously computes this chunk, prefetch next chunk's Engram rows on CPU!
        if end < bulk_end {
            let next_end = (end + chunk_cap).min(bulk_end);
            let n_hist_start = end.saturating_sub(4);
            if let Ok((nr, np)) = ctx.engine.prepare_engram_host(
                &req.job.prompt_ids[end..next_end],
                &req.job.prompt_ids[n_hist_start..end],
                end,
            ) {
                req.prefetched_engram = Some((end, next_end, nr, np));
            }
        } else if req.split_last_tok && end < prompt_len {
            let last_idx = prompt_len - 1;
            if let Ok((nr, np)) = ctx.engine.prepare_engram_host(
                &req.job.prompt_ids[last_idx..prompt_len],
                &req.job.prompt_ids[last_idx.saturating_sub(4)..last_idx],
                last_idx,
            ) {
                req.prefetched_engram = Some((last_idx, prompt_len, nr, np));
            }
        }
        req.cur_prefill = end;
        if end < prompt_len {
            crate::thermal::pace();
            return Ok(None);
        }
    }

    if req.cur_prefill < prompt_len {
        let last_idx = prompt_len - 1;
        let last_tok = req.job.prompt_ids[last_idx];
        let hist_tail = req.job.prompt_ids[last_idx.saturating_sub(4)..last_idx].to_vec();
        let (eng_raw, eng_ple) = match req.prefetched_engram.take() {
            Some((ps, pe, r, p)) if ps == last_idx && pe == prompt_len => (r, p),
            _ => ctx.engine.prepare_engram_host(&[last_tok], &hist_tail, last_idx)?,
        };
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&Hy4TpOp::PrefillChunk {
                slot_idx,
                tok_ids: vec![last_tok],
                history_tail: hist_tail,
                vis_pos_map: None,
                vis_embeds_bf16: None,
                pos3_flat: Vec::new(),
                engram_raw: eng_raw.clone(),
                engram_ple: eng_ple.clone(),
                compute_last_logits: true,
            })?;
        }
        ctx.engine.forward_tokens(
            &mut ctx.slots[slot_idx],
            ctx.sc,
            ctx.vmm_pool,
            &[last_tok],
            None,
            None,
            None,
            &eng_raw,
            &eng_ple,
            true,
            true,
            false,
        )?;
        req.cur_prefill = prompt_len;
        // Pre-fill prefix checkpoint before first token when length >= 64
        if ctx.opts.kv_prefix_cache && last_idx >= 64 && ctx.slots[slot_idx].seq_len == prompt_len {
            save_prefix_checkpoint(ctx, slot_idx, &req.job.prompt_ids[..last_idx], req.job.vl_digest);
        }
    }

    // Apply JSON Schema bitmask on first-token logits if active
    if let Some(st) = req.schema_tr.as_ref() {
        let masks = vec![st.allowed_bitset().map(|a| (*a).clone())];
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&Hy4TpOp::ApplySchemaMask {
                rows: 1,
                row_masks: masks.clone(),
            })?;
        }
        ctx.engine.apply_schema_mask_rows(ctx.sc, dp(&ctx.sc.logits_bf16), 1, &masks)?;
    }

    let seed0 = req.step_seed;
    req.step_seed = req.step_seed.wrapping_add(1);
    if let Some(c) = ctx.tp_coord.as_mut() {
        if ctx.engine.xport.world > 1 {
            c.broadcast(&Hy4TpOp::GatherTopk { is_dfly: false, rows: 1 })?;
            if req.job.logprobs.is_some() {
                c.broadcast(&Hy4TpOp::LogSoftmaxStats { rows: 1, probe_ids: vec![-1i32] })?;
            }
        }
    }
    let out = verify_and_sample_rows(
        ctx.engine,
        ctx.sc,
        &[],
        &[],
        &[],
        &req.job.sample,
        seed0,
        &req.full_ctx,
        req.job.logprobs,
    )?;
    let raw_tok = out.accepted[0];
    let tok_out = crate::think_budget::filter_tok(&mut req.tb, raw_tok);
    req.cur_tok = tok_out;
    if let Some(bg) = req.pending_copy.take() {
        req.copy_span = Some(bg.join());
    }
    if let Some(cs) = req.copy_span.as_mut() {
        cs.commit_follow(&[tok_out]);
    }
    if let Some(end) = req.emit_tok(tok_out, out.bonus_logprob) {
        return Ok(Some(end));
    }
    req.phase = ReqPhase::Decode;
    Ok(None)
}

fn step_decode_single(ctx: &mut WorkerCtx<'_>, req: &mut ActiveReq) -> Result<Option<EndReason>> {
    let slot_idx = req.slot_idx;
    let rem_new = req.job.max_new_tokens.saturating_sub(req.generated);
    let room_raw = ctx.max_seq_len.saturating_sub(ctx.slots[slot_idx].seq_len + 1).min(rem_new);
    if room_raw == 0 {
        return Ok(Some(EndReason::Length));
    }
    let room = crate::think_budget::clamp_drafts(room_raw, req.tb.as_ref());

    let round_t0 = std::time::Instant::now();
    // 1. Draft proposal (CopySpan / CopyRecord / Suffix / PeriodicInt / 5L DFly2) across BOTH T == 0 and T > 0!
    let mut draft_toks: Vec<u32> = Vec::new();
    let mut draft_probs: Vec<f32> = Vec::new();
    let mut draft_q_dists: Vec<Vec<(u32, f32)>> = Vec::new();
    let mut draft_confs: Vec<f32> = Vec::new();
    let mut draft_ms = 0.0f32;
    let mut pivot_tree_plan: Option<(usize, Vec<u32>, u32, u64)> = None;
    let mut used_copy = false;
    let mut used_dfly = false;
    let mut copy_prop = None;
    let seed_v = req.step_seed;
    req.step_seed = req.step_seed.wrapping_add(32);

    let allow_spec = req.job.logprobs.is_none();
    if allow_spec && room >= 3 && req.schema_tr.is_none() {
        if let Some(p_int) = propose_periodic_int_draft(&req.full_ctx, ctx.int_tbl, ctx.tok, ctx.engine.weights.cfg.vocab_size, 8.min(room)) {
            draft_toks = p_int;
            draft_probs = vec![1.0f32; draft_toks.len()];
            used_copy = true;
        }
    }
    if allow_spec && draft_toks.is_empty() && room >= 2 {
        if let Some(cs) = req.copy_span.as_mut() {
            if let Some(p) = cs.propose(8.min(room)) {
                draft_toks = p.tokens.clone();
                draft_probs = vec![1.0f32; draft_toks.len()];
                copy_prop = Some(p);
                used_copy = true;
            }
        }
    }
    if allow_spec && draft_toks.is_empty() && ctx.opts.suffix_draft && room >= 2 {
        let s_prop = crate::suffix_draft::propose_from_ctx(&req.full_ctx, 4.min(room), ctx.copy_rec.as_ref());
        if !s_prop.is_empty() {
            draft_toks = s_prop;
            draft_probs = vec![1.0f32; draft_toks.len()];
            metrics::add(&metrics::SUFFIX_ROUNDS, 1);
        }
    }
    if allow_spec
        && draft_toks.is_empty()
        && ctx.opts.dfly_enabled
        && ctx.engine.weights.dfly.is_some()
        && room >= 2
        && !req.confirm_next
        && req.reprobe.phase != crate::mtp_reprobe::Phase::Off
    {
        used_dfly = true;
        {
            let td0 = std::time::Instant::now();
            let anchor_pos = ctx.slots[slot_idx].seq_len;
            let hist_len = req.full_ctx.len();
            let hist_i32: Vec<i32> = req.full_ctx[hist_len.saturating_sub(512)..].iter().map(|&x| x as i32).collect();
            let seed_d = req.step_seed;
            req.step_seed = req.step_seed.wrapping_add(16);
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&Hy4TpOp::DraftDfly {
                    slot_idx,
                    anchor: req.cur_tok,
                    anchor_pos,
                    use_prev_hidden: req.generated > 0,
                    n_steps: room.min(5),
                    bsz_override: None,
                    temp: req.job.sample.temperature,
                    top_p: req.job.sample.top_p,
                    top_k: req.job.sample.top_k,
                    min_p: req.job.sample.min_p,
                    conf_threshold: ctx.opts.dfly_conf_thresh,
                    seed_base: seed_d,
                    hist_tokens: hist_i32,
                    rep_pen: req.job.sample.repetition_penalty,
                    freq_pen: req.job.sample.frequency_penalty,
                    pres_pen: req.job.sample.presence_penalty,
                })?;
            }
            let prop = DflySpeculator::draft_block(
                ctx.engine,
                &ctx.slots[slot_idx],
                ctx.sc,
                req.cur_tok,
                anchor_pos,
                req.generated > 0,
                &req.job.sample,
                seed_d,
                &req.full_ctx,
            )?;
            draft_ms = (td0.elapsed().as_secs_f64() * 1e3) as f32;
            let allow_adapt = dfly_adapt_opt();
            let allow_tree = dfly_tree_opt()
                && req.schema_tr.is_none()
                && req.job.logprobs.is_none()
                && room >= 4;
            match ctx.dwarp_ctrl.plan_verify(&prop, &req.job.sample, seed_d, allow_adapt, allow_tree) {
                DwarpVerifyPlan::PivotTree { pivot_slot, main_tokens, alt_tok } => {
                    pivot_tree_plan = Some((pivot_slot, main_tokens, alt_tok, seed_d));
                    draft_confs = prop.confidences;
                }
                DwarpVerifyPlan::Linear { k_drafts } => {
                    let take = k_drafts.min(prop.tokens.len()).min(room);
                    draft_toks = prop.tokens[..take].to_vec();
                    draft_probs = prop.draft_probs[..take].to_vec();
                    draft_q_dists = prop.draft_q_dists.into_iter().take(take).collect();
                    draft_confs = prop.confidences[..take].to_vec();
                }
            }
        }
    }

    // 2a. Zero-retrain DWarp 2-branch Pivot-Tree verify path (`Tree-6` at `T > 0`, 100% CUDA-graphed `tag=6`!)
    if let Some((pivot_slot, main_tokens, alt_tok, tree_seed)) = pivot_tree_plan {
        let slot_j = pivot_slot + 2;
        let depth_alt = pivot_slot + 1;
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&Hy4TpOp::DraftAltCont {
                slot_j,
                prev_tok: alt_tok,
                temp: req.job.sample.temperature,
                top_p: req.job.sample.top_p,
                top_k: req.job.sample.top_k,
                min_p: req.job.sample.min_p,
                verify_seed: tree_seed,
                depth: depth_alt,
            })?;
        }
        let (alt_next, _, _) = DflySpeculator::draft_alt_continuation(
            ctx.engine,
            ctx.sc,
            slot_j,
            alt_tok,
            &req.job.sample,
            tree_seed,
            depth_alt,
        )?;
        let tree = build_pivot_tree(req.cur_tok, &main_tokens, pivot_slot, alt_tok, alt_next);
        let base_pos = ctx.slots[slot_idx].seq_len;
        let tv0 = std::time::Instant::now();
        let htail_start = req.full_ctx.len().saturating_sub(5);
        let htail_end = req.full_ctx.len().saturating_sub(1);
        let hist_tail = &req.full_ctx[htail_start..htail_end];
        let (eng_raw, eng_ple) = ctx.engine.prepare_engram_host_tree(&tree, hist_tail, base_pos)?;
        let use_graph = !ctx.opts.no_cuda_graph;
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&Hy4TpOp::VerifyTree {
                slot_idx,
                tokens: tree.tokens.clone(),
                parents: tree.parents.clone(),
                depths: tree.depths.clone(),
                anc_masks: tree.anc_masks.clone(),
                pivot_slot: tree.pivot_slot,
                engram_raw: eng_raw.clone(),
                engram_ple: eng_ple.clone(),
                use_graph,
            })?;
        }
        ctx.engine.forward_verify_tree(
            &mut ctx.slots[slot_idx],
            ctx.sc,
            ctx.vmm_pool,
            &tree,
            &eng_raw,
            &eng_ple,
            use_graph,
        )?;
        if use_graph {
            metrics::add(&metrics::GRAPH_REPLAYS, 1);
        }
        let m = tree.tokens.len();
        if let Some(c) = ctx.tp_coord.as_mut() {
            if ctx.engine.xport.world > 1 {
                c.broadcast(&Hy4TpOp::GatherTopk { is_dfly: false, rows: m })?;
            }
        }
        let (path, emitted, alt_won) = verify_tree_coupled_gumbel_rows(
            ctx.engine,
            ctx.sc,
            &tree,
            &req.job.sample,
            tree_seed,
            &req.full_ctx,
        )?;
        let committed_in: Vec<u32> = path.iter().map(|&idx| tree.tokens[idx]).collect();
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&Hy4TpOp::CommitTree {
                slot_idx,
                base_pos,
                path: path.clone(),
                committed_tokens: committed_in.clone(),
            })?;
        }
        ctx.engine.commit_tree_path(
            &mut ctx.slots[slot_idx],
            ctx.sc,
            ctx.vmm_pool,
            base_pos,
            &path,
            &committed_in,
        )?;
        let verify_ms = (tv0.elapsed().as_secs_f64() * 1e3) as f32;
        let round_ms = round_t0.elapsed().as_secs_f64() * 1e3;
        let kept = emitted.len();
        let acc_drafts = kept.saturating_sub(1);
        ctx.dwarp_ctrl.observe_step(m, verify_ms, draft_ms, &draft_confs, acc_drafts, true, alt_won);
        crate::tel::note_step_ms(round_ms as f32);
        metrics::add(&metrics::SPEC_ROUNDS, 1);
        metrics::add(&metrics::SPEC_DRAFTED, (m - 1) as u64);
        metrics::add(&metrics::SPEC_ACCEPTED, acc_drafts as u64);
        publish_hy4_spec_tel(m - 1, acc_drafts, kept);
        publish_hy4_tree_tel(m, acc_drafts, kept, alt_won);

        let mut committed = Vec::with_capacity(kept);
        let mut finished = None;
        for (ei, &raw_t) in emitted.iter().enumerate() {
            let tok_out = crate::think_budget::filter_tok(&mut req.tb, raw_t);
            if ei < acc_drafts && tok_out != raw_t {
                req.state_synced_for_prefix = false;
            }
            committed.push(tok_out);
            req.cur_tok = tok_out;
            if let Some(end) = req.emit_tok(tok_out, None) {
                if ei + 1 < kept {
                    req.state_synced_for_prefix = false;
                }
                finished = Some(end);
                break;
            }
        }
        if let Some(cs) = req.copy_span.as_mut() {
            cs.commit_follow(&committed);
        }
        crate::thermal::pace();
        return Ok(finished);
    }

    // 2b. Verify linear batch `[cur_tok, draft_0, ...]` in ONE CUDA-graphed forward pass!
    let tv0 = std::time::Instant::now();
    let k_draft = draft_toks.len();
    let mut vin = Vec::with_capacity(1 + k_draft);
    vin.push(req.cur_tok);
    vin.extend_from_slice(&draft_toks);

    let pos_start = ctx.slots[slot_idx].seq_len;
    let htail_start = req.full_ctx.len().saturating_sub(5);
    let htail_end = req.full_ctx.len().saturating_sub(1);
    let hist_tail = req.full_ctx[htail_start..htail_end].to_vec();
    let (eng_raw, eng_ple) = ctx.engine.prepare_engram_host(&vin, &hist_tail, pos_start)?;
    let use_graph = !ctx.opts.no_cuda_graph;

    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&Hy4TpOp::DecodeOrVerify {
            slot_idx,
            tok_ids: vin.clone(),
            history_tail: hist_tail,
            engram_raw: eng_raw.clone(),
            engram_ple: eng_ple.clone(),
            record_h_prev: true,
            use_graph,
        })?;
    }
    ctx.engine.forward_tokens(
        &mut ctx.slots[slot_idx],
        ctx.sc,
        ctx.vmm_pool,
        &vin,
        None,
        None,
        None,
        &eng_raw,
        &eng_ple,
        true,
        true,
        use_graph,
    )?;
    if use_graph {
        metrics::add(&metrics::GRAPH_REPLAYS, 1);
    }

    // Apply JSON Schema mask on row 0 when decoding single token under structured output
    if k_draft == 0 {
        if let Some(st) = req.schema_tr.as_ref() {
            let masks = vec![st.allowed_bitset().map(|a| (*a).clone())];
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&Hy4TpOp::ApplySchemaMask { rows: 1, row_masks: masks.clone() })?;
            }
            ctx.engine.apply_schema_mask_rows(ctx.sc, dp(&ctx.sc.logits_bf16), 1, &masks)?;
        }
    }

    let m = vin.len();
    if let Some(c) = ctx.tp_coord.as_mut() {
        if ctx.engine.xport.world > 1 {
            c.broadcast(&Hy4TpOp::GatherTopk { is_dfly: false, rows: m })?;
            if req.job.logprobs.is_some() {
                c.broadcast(&Hy4TpOp::LogSoftmaxStats { rows: m, probe_ids: vec![-1i32; m] })?;
            }
        }
    }
    let out = verify_and_sample_rows(
        ctx.engine,
        ctx.sc,
        &draft_toks,
        &draft_probs,
        &draft_q_dists,
        &req.job.sample,
        seed_v,
        &req.full_ctx,
        req.job.logprobs,
    )?;

    let kept = out.accepted.len();
    let acc_drafts = kept.saturating_sub(1);
    let verify_ms = (tv0.elapsed().as_secs_f64() * 1e3) as f32;
    let round_ms = round_t0.elapsed().as_secs_f64() * 1e3;
    if used_dfly {
        ctx.dwarp_ctrl.observe_step(m, verify_ms, draft_ms, &draft_confs, acc_drafts, false, false);
    }
    crate::tel::note_step_ms(round_ms as f32);
    if used_copy {
        metrics::add(&metrics::COPYSPAN_ROUNDS, 1);
        metrics::add(&metrics::COPYSPAN_DRAFTED, k_draft as u64);
        metrics::add(&metrics::COPYSPAN_ACCEPTED, acc_drafts as u64);
        publish_hy4_spec_tel(k_draft, acc_drafts, kept);
    } else if k_draft > 0 {
        metrics::add(&metrics::SPEC_ROUNDS, 1);
        metrics::add(&metrics::SPEC_DRAFTED, k_draft as u64);
        metrics::add(&metrics::SPEC_ACCEPTED, acc_drafts as u64);
        publish_hy4_spec_tel(k_draft, acc_drafts, kept);
        if used_dfly {
            crate::mtp_reprobe::blend_cost_ema(
                &mut req.ema_ms,
                &mut req.ema_tok,
                &mut req.ema_n,
                round_ms,
                kept as f64,
                false,
                (1.0 / ctx.reprobe_cfg.ema_w) as usize,
                ctx.reprobe_cfg.ema_w,
            );
            let cost = if req.ema_tok > 0.0 { req.ema_ms / req.ema_tok } else { 0.0 };
            match req.reprobe.observe_round(cost, req.plain_ema, ctx.reprobe_cfg) {
                crate::mtp_reprobe::RoundVerdict::Continue => {}
                crate::mtp_reprobe::RoundVerdict::ConfirmControl => req.confirm_next = true,
                crate::mtp_reprobe::RoundVerdict::Off => req.reprobe.went_off(0, false, ctx.reprobe_cfg),
                crate::mtp_reprobe::RoundVerdict::ProbeFailed => req.reprobe.went_off(0, true, ctx.reprobe_cfg),
                crate::mtp_reprobe::RoundVerdict::ProbeSucceeded => req.reprobe.probe_ok(ctx.reprobe_cfg),
            }
        }
    } else if req.confirm_next {
        req.confirm_next = false;
        req.reprobe.confirm_sample(round_ms);
        req.plain_ema = if req.plain_ema <= 0.0 { round_ms } else { 0.75 * req.plain_ema + 0.25 * round_ms };
    } else if req.reprobe.phase == crate::mtp_reprobe::Phase::Off {
        req.plain_ema = if req.plain_ema <= 0.0 { round_ms } else { 0.75 * req.plain_ema + 0.25 * round_ms };
        if req.reprobe.observe_plain(round_ms, ctx.reprobe_cfg) == crate::mtp_reprobe::PlainVerdict::ProbeDue {
            req.reprobe.armed_for_probe();
            req.ema_ms = 0.0;
            req.ema_tok = 0.0;
            req.ema_n = 0;
        }
    }

    let keep_len = pos_start + kept;
    if keep_len < ctx.slots[slot_idx].seq_len {
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&Hy4TpOp::Rollback { slot_idx, keep_len })?;
        }
        ctx.slots[slot_idx].rollback(ctx.vmm_pool, keep_len, ctx.engine.stream())?;
    }

    let mut committed = Vec::with_capacity(kept);
    let mut finished = None;
    for (ei, &raw_t) in out.accepted.iter().enumerate() {
        let lp = if ei < out.accept_logprobs.len() {
            out.accept_logprobs[ei].clone()
        } else if ei + 1 == kept {
            out.bonus_logprob.clone()
        } else {
            None
        };
        let tok_out = crate::think_budget::filter_tok(&mut req.tb, raw_t);
        if ei < acc_drafts && tok_out != raw_t {
            req.state_synced_for_prefix = false;
        }
        committed.push(tok_out);
        req.cur_tok = tok_out;
        if let Some(end) = req.emit_tok(tok_out, lp) {
            if ei + 1 < kept {
                req.state_synced_for_prefix = false;
            }
            finished = Some(end);
            break;
        }
    }
    if let Some(cs) = req.copy_span.as_mut() {
        if copy_prop.is_some() {
            cs.commit(copy_prop.as_ref(), acc_drafts, &committed);
        } else {
            cs.commit_follow(&committed);
        }
    }
    crate::thermal::pace();
    Ok(finished)
}

/// True multi-slot continuous batched decode step (`ST-SERV-025`, `ST-GRAPH-012`, `ST-SAMP-013`):
/// Advances `batch_indices.len()` (`>= 2`) active slots in ONE batched forward pass, ONE multi-slot
/// CUDA graph replay, and ONE heterogeneous batched `sample_batch_rows` call!
fn step_decode_batch(
    ctx: &mut WorkerCtx<'_>,
    active: &mut [ActiveReq],
    batch_indices: &[usize],
) -> Result<Vec<(usize, EndReason)>> {
    let batch_t0 = std::time::Instant::now();
    let mut runnable = Vec::with_capacity(batch_indices.len());
    let mut finished = Vec::new();
    for &ai in batch_indices {
        let sid = active[ai].slot_idx;
        let rem_new = active[ai].job.max_new_tokens.saturating_sub(active[ai].generated);
        let room = ctx.max_seq_len.saturating_sub(ctx.slots[sid].seq_len + 1).min(rem_new);
        if room == 0 {
            finished.push((ai, EndReason::Length));
        } else {
            runnable.push(ai);
        }
    }
    if runnable.is_empty() {
        return Ok(finished);
    }

    let b = runnable.len();

    // Zero-retrain DWarp Packed Multi-Lane Speculative Verify (`ST-SPEC-020` / `ST-SERV-025`):
    // For `c = 2..=4` concurrent eligible lanes, pack `k_lane` (`3` for c=2 -> 8 rows, `2` for c=3..4 -> 9..12 rows)
    // drafts per lane into ONE `forward_packed_batch` (`tag = 5` CUDA graph!) + ONE `verify_packed_batch_lanes` pass!
    let pack_eligible = (2..=4).contains(&b)
        && dfly_pack_batch_opt()
        && ctx.opts.dfly_enabled
        && ctx.engine.weights.dfly.is_some()
        && runnable.iter().all(|&ai| {
            let r = &active[ai];
            let sid = r.slot_idx;
            let rem = r.job.max_new_tokens.saturating_sub(r.generated);
            let room = ctx.max_seq_len.saturating_sub(ctx.slots[sid].seq_len + 1).min(rem);
            room >= 4
                && r.schema_tr.is_none()
                && r.job.logprobs.is_none()
                && r.generated > 0
                && !r.confirm_next
                && r.reprobe.phase != crate::mtp_reprobe::Phase::Off
        });

    if pack_eligible {
        let k_lane = if b <= 2 { 3usize } else { 2usize };
        let bsz_lane = k_lane + 1;
        let mut slot_indices = Vec::with_capacity(b);
        let mut lane_counts = Vec::with_capacity(b);
        let mut base_positions = Vec::with_capacity(b);
        let mut props = Vec::with_capacity(b);
        let mut all_tok_ids = Vec::with_capacity(b * bsz_lane);
        let mut eng_tails: Vec<Vec<u32>> = Vec::with_capacity(b * bsz_lane);
        let mut eng_pos: Vec<usize> = Vec::with_capacity(b * bsz_lane);

        for &ai in &runnable {
            let req = &mut active[ai];
            let sid = req.slot_idx;
            let anchor_pos = ctx.slots[sid].seq_len;
            let hist_len = req.full_ctx.len();
            let hist_i32: Vec<i32> = req.full_ctx[hist_len.saturating_sub(512)..].iter().map(|&x| x as i32).collect();
            let seed_d = req.step_seed;
            req.step_seed = req.step_seed.wrapping_add(16);
            if let Some(c) = ctx.tp_coord.as_mut() {
                c.broadcast(&Hy4TpOp::DraftDfly {
                    slot_idx: sid,
                    anchor: req.cur_tok,
                    anchor_pos,
                    use_prev_hidden: true,
                    n_steps: k_lane,
                    bsz_override: Some(bsz_lane),
                    temp: req.job.sample.temperature,
                    top_p: req.job.sample.top_p,
                    top_k: req.job.sample.top_k,
                    min_p: req.job.sample.min_p,
                    conf_threshold: ctx.opts.dfly_conf_thresh,
                    seed_base: seed_d,
                    hist_tokens: hist_i32,
                    rep_pen: req.job.sample.repetition_penalty,
                    freq_pen: req.job.sample.frequency_penalty,
                    pres_pen: req.job.sample.presence_penalty,
                })?;
            }
            let prop = DflySpeculator::draft_block_with_bsz(
                ctx.engine,
                &ctx.slots[sid],
                ctx.sc,
                req.cur_tok,
                anchor_pos,
                true,
                &req.job.sample,
                seed_d,
                &req.full_ctx,
                Some(bsz_lane),
            )?;
            let kd = prop.tokens.len().min(k_lane);
            let m_l = 1 + kd;
            slot_indices.push(sid);
            lane_counts.push(m_l);
            base_positions.push(anchor_pos);

            let htail_start = req.full_ctx.len().saturating_sub(5);
            let htail_end = req.full_ctx.len().saturating_sub(1);
            let mut running = req.full_ctx[htail_start..htail_end].to_vec();
            for off in 0..m_l {
                let tok = if off == 0 { req.cur_tok } else { prop.tokens[off - 1] };
                all_tok_ids.push(tok);
                eng_tails.push(running.clone());
                eng_pos.push(anchor_pos + off);
                running.push(tok);
                if running.len() > 4 {
                    running.remove(0);
                }
            }
            props.push(prop);
        }

        let total_rows = all_tok_ids.len();
        let eng_items: Vec<(u32, &[u32], usize)> = (0..total_rows)
            .map(|i| (all_tok_ids[i], eng_tails[i].as_slice(), eng_pos[i]))
            .collect();
        let (eng_raw, eng_ple) = ctx.engine.prepare_engram_host_batch(&eng_items)?;
        let use_graph = !ctx.opts.no_cuda_graph;

        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&Hy4TpOp::DecodeBatch {
                slot_indices: slot_indices.clone(),
                lane_counts: lane_counts.clone(),
                tok_ids: all_tok_ids.clone(),
                engram_raw: eng_raw.clone(),
                engram_ple: eng_ple.clone(),
                use_graph,
            })?;
        }
        ctx.engine.forward_packed_batch(
            ctx.slots,
            &slot_indices,
            &lane_counts,
            ctx.sc,
            ctx.vmm_pool,
            &all_tok_ids,
            &eng_raw,
            &eng_ple,
            use_graph,
        )?;
        if use_graph {
            metrics::add(&metrics::GRAPH_REPLAYS, 1);
        }

        let mut seeds = Vec::with_capacity(b);
        for &ai in &runnable {
            let s = active[ai].step_seed;
            active[ai].step_seed = s.wrapping_add(16);
            seeds.push(s);
        }
        if let Some(c) = ctx.tp_coord.as_mut() {
            if ctx.engine.xport.world > 1 {
                c.broadcast(&Hy4TpOp::GatherTopk { is_dfly: false, rows: total_rows })?;
            }
        }

        let lane_drafts: Vec<&[u32]> = props.iter().enumerate().map(|(i, p)| &p.tokens[..lane_counts[i] - 1]).collect();
        let lane_probs: Vec<&[f32]> = props.iter().enumerate().map(|(i, p)| &p.draft_probs[..lane_counts[i] - 1]).collect();
        let lane_qs: Vec<&[Vec<(u32, f32)>]> = props.iter().enumerate().map(|(i, p)| &p.draft_q_dists[..lane_counts[i] - 1]).collect();
        let cfgs: Vec<&RowSampleCfg> = runnable.iter().map(|&ai| &active[ai].job.sample).collect();
        let hists: Vec<&[u32]> = runnable.iter().map(|&ai| active[ai].full_ctx.as_slice()).collect();
        let lane_acc = verify_packed_batch_lanes(
            ctx.engine,
            ctx.sc,
            &lane_counts,
            &lane_drafts,
            &lane_probs,
            &lane_qs,
            &cfgs,
            &seeds,
            &hists,
        )?;

        for (l, &ai) in runnable.iter().enumerate() {
            let sid = slot_indices[l];
            let accepted = &lane_acc[l];
            let kept = accepted.len();
            let kd = lane_counts[l] - 1;
            let acc_d = kept.saturating_sub(1);
            let keep_len = base_positions[l] + kept;
            if keep_len < ctx.slots[sid].seq_len {
                if let Some(c) = ctx.tp_coord.as_mut() {
                    c.broadcast(&Hy4TpOp::Rollback { slot_idx: sid, keep_len })?;
                }
                ctx.slots[sid].rollback(ctx.vmm_pool, keep_len, ctx.engine.stream())?;
            }
            metrics::add(&metrics::SPEC_ROUNDS, 1);
            metrics::add(&metrics::SPEC_DRAFTED, kd as u64);
            metrics::add(&metrics::SPEC_ACCEPTED, acc_d as u64);
            publish_hy4_spec_tel(kd, acc_d, kept);

            let req = &mut active[ai];
            let mut committed = Vec::with_capacity(kept);
            for (ei, &raw_t) in accepted.iter().enumerate() {
                let tok_out = crate::think_budget::filter_tok(&mut req.tb, raw_t);
                if ei < acc_d && tok_out != raw_t {
                    req.state_synced_for_prefix = false;
                }
                committed.push(tok_out);
                req.cur_tok = tok_out;
                if let Some(end) = req.emit_tok(tok_out, None) {
                    if ei + 1 < kept {
                        req.state_synced_for_prefix = false;
                    }
                    finished.push((ai, end));
                    break;
                }
            }
            if let Some(cs) = req.copy_span.as_mut() {
                cs.commit_follow(&committed);
            }
        }
        crate::tel::note_step_ms((batch_t0.elapsed().as_secs_f64() * 1e3) as f32);
        crate::thermal::pace();
        return Ok(finished);
    }

    let mut slot_indices = Vec::with_capacity(b);
    let mut tok_ids = Vec::with_capacity(b);
    let mut hist_tails: Vec<Vec<u32>> = Vec::with_capacity(b);
    let mut positions = Vec::with_capacity(b);
    for &ai in &runnable {
        let req = &active[ai];
        let sid = req.slot_idx;
        slot_indices.push(sid);
        tok_ids.push(req.cur_tok);
        let htail_start = req.full_ctx.len().saturating_sub(5);
        let htail_end = req.full_ctx.len().saturating_sub(1);
        hist_tails.push(req.full_ctx[htail_start..htail_end].to_vec());
        positions.push(ctx.slots[sid].seq_len);
    }
    let eng_items: Vec<(u32, &[u32], usize)> = (0..b)
        .map(|i| (tok_ids[i], hist_tails[i].as_slice(), positions[i]))
        .collect();
    let (eng_raw, eng_ple) = ctx.engine.prepare_engram_host_batch(&eng_items)?;
    let use_graph = !ctx.opts.no_cuda_graph;

    if let Some(c) = ctx.tp_coord.as_mut() {
        c.broadcast(&Hy4TpOp::DecodeBatch {
            slot_indices: slot_indices.clone(),
            lane_counts: vec![1usize; slot_indices.len()],
            tok_ids: tok_ids.clone(),
            engram_raw: eng_raw.clone(),
            engram_ple: eng_ple.clone(),
            use_graph,
        })?;
    }
    ctx.engine.forward_decode_batch(
        ctx.slots,
        &slot_indices,
        ctx.sc,
        ctx.vmm_pool,
        &tok_ids,
        &eng_raw,
        &eng_ple,
        use_graph,
    )?;
    if use_graph {
        metrics::add(&metrics::GRAPH_REPLAYS, 1);
    }

    let srefs: Vec<Option<&crate::json_schema::SchemaTracker>> = runnable
        .iter()
        .map(|&ai| active[ai].schema_tr.as_ref())
        .collect();
    let row_masks: Vec<Option<Vec<u32>>> = crate::json_schema::collect_bitsets_parallel(&srefs)
        .into_iter()
        .map(|opt| opt.map(|a| (*a).clone()))
        .collect();
    if row_masks.iter().any(Option::is_some) {
        if let Some(c) = ctx.tp_coord.as_mut() {
            c.broadcast(&Hy4TpOp::ApplySchemaMask {
                rows: b,
                row_masks: row_masks.clone(),
            })?;
        }
        ctx.engine.apply_schema_mask_rows(ctx.sc, dp(&ctx.sc.logits_bf16), b, &row_masks)?;
    }

    let mut seeds = Vec::with_capacity(b);
    let mut logprobs_ks = Vec::with_capacity(b);
    for &ai in &runnable {
        let s = active[ai].step_seed;
        active[ai].step_seed = s.wrapping_add(1);
        seeds.push(s);
        logprobs_ks.push(active[ai].job.logprobs);
    }
    if let Some(c) = ctx.tp_coord.as_mut() {
        if ctx.engine.xport.world > 1 {
            c.broadcast(&Hy4TpOp::GatherTopk { is_dfly: false, rows: b })?;
            if logprobs_ks.iter().any(Option::is_some) {
                c.broadcast(&Hy4TpOp::LogSoftmaxStats { rows: b, probe_ids: vec![-1i32; b] })?;
            }
        }
    }

    let cfgs: Vec<&RowSampleCfg> = runnable.iter().map(|&ai| &active[ai].job.sample).collect();
    let hists: Vec<&[u32]> = runnable.iter().map(|&ai| active[ai].full_ctx.as_slice()).collect();
    let sampled = sample_batch_rows(ctx.engine, ctx.sc, &cfgs, &seeds, &hists, &logprobs_ks)?;

    for (row_i, &ai) in runnable.iter().enumerate() {
        let (raw_t, lp) = sampled[row_i].clone();
        let req = &mut active[ai];
        let tok_out = crate::think_budget::filter_tok(&mut req.tb, raw_t);
        req.cur_tok = tok_out;
        if let Some(cs) = req.copy_span.as_mut() {
            cs.commit_follow(&[tok_out]);
        }
        if let Some(end) = req.emit_tok(tok_out, lp) {
            finished.push((ai, end));
        }
    }
    crate::tel::note_step_ms((batch_t0.elapsed().as_secs_f64() * 1e3) as f32);
    crate::thermal::pace();
    Ok(finished)
}

pub(super) fn run_continuous_scheduler(ctx: &mut WorkerCtx<'_>, job_rx: &mut mpsc::UnboundedReceiver<Job>) {
    let mut pending: VecDeque<(Job, std::time::Instant)> = VecDeque::new();
    let mut active: Vec<ActiveReq> = Vec::new();
    let n_slots = ctx.max_batch;
    let mut slot_busy = vec![false; n_slots];
    let mut slot_toks: Vec<(Vec<u32>, u64)> = vec![(Vec::new(), 0); n_slots];
    let mut slot_last_used = vec![0u64; n_slots];
    let mut vmm_clock = 0u64;
    let mut next_decode_rr = 0usize;

    loop {
        crate::metrics::kv_publish((0..n_slots).map(|s| {
            let u = if slot_busy[s] { ctx.slots.get(s).map_or(0, |st| st.seq_len) } else { 0 };
            (u, 0)
        }));
        if let Some(ref rt) = ctx.engine.weights.engram_rt {
            let (h, m) = rt.cache_stats();
            metrics::set(&metrics::ENGRAM_HITS, h);
            metrics::set(&metrics::ENGRAM_MISSES, m);
        }

        if active.is_empty() && pending.is_empty() {
            match job_rx.blocking_recv() {
                Some(j) => pending.push_back((j, std::time::Instant::now())),
                None => break,
            }
        }
        while let Ok(j) = job_rx.try_recv() {
            pending.push_back((j, std::time::Instant::now()));
        }

        if crate::copy_record::take_clear_request() {
            if let Some(ref mut rec) = ctx.copy_rec {
                let _ = rec.empty();
            }
        }

        let sched_pol = crate::kelly_sched::sched_policy();
        let now = std::time::Instant::now();
        while active.len() < ctx.max_batch && !pending.is_empty() {
            let Some(free_slot) = slot_busy.iter().position(|&b| !b) else { break };
            let idx = crate::kelly_sched::pick_admission_idx(pending.len(), sched_pol, now, |i| {
                (pending[i].0.prompt_ids.len() + pending[i].0.max_new_tokens.min(4096), pending[i].1)
            });
            let Some(pick) = idx else { break };
            match ensure_slot_allocated(ctx, free_slot) {
                Ok(true) => {}
                Ok(false) => break,
                Err(e) => {
                    crate::boot_report::error(&format!("hy4 slot alloc error: {e:#}"));
                    break;
                }
            }
            let (job, _) = pending.remove(pick).unwrap();
            match admit_job(ctx, free_slot, job) {
                Ok(req) => {
                    slot_busy[free_slot] = true;
                    slot_toks[free_slot].0.clear();
                    active.push(req);
                }
                Err(e) => {
                    crate::boot_report::error(&format!("hy4 admit_job error: {e:#}"));
                }
            }
        }

        evict_prefix_if_pressure(ctx);
        if active.is_empty() {
            continue;
        }

        // Advance one Sarathi prefill chunk if any slot is in Prefill
        let has_decoders = active.iter().any(|r| r.phase == ReqPhase::Decode);
        if let Some(pi) = active.iter().position(|r| r.phase == ReqPhase::Prefill) {
            let sid = active[pi].slot_idx;
            match step_prefill(ctx, &mut active[pi], has_decoders, &slot_busy, &mut slot_toks, &slot_last_used) {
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
                    let msg = format!("hy4 prefill error: {e:#}");
                    crate::boot_report::error(&msg);
                    let req = active.remove(pi);
                    slot_busy[sid] = false;
                    slot_toks[sid].0.clear();
                    let _ = req.job.tx.send(WorkerEvent::Error(msg));
                    finalize_req(ctx, req, None);
                }
            }
        }

        // Continuous batched decode (`ST-SERV-025`):
        //   - Solo decoder (`dec_indices.len() == 1`): full DFly2 / CopySpan / SuffixDraft speculation
        //   - Multi-slot decoders (`dec_indices.len() >= 2`): true batched decode (`B = 2..=16`) in ONE forward pass + ONE multi-slot CUDA graph!
        let dec_indices: Vec<usize> = active
            .iter()
            .enumerate()
            .filter_map(|(i, r)| (r.phase == ReqPhase::Decode).then_some(i))
            .collect();
        if dec_indices.len() == 1 {
            let ai = dec_indices[0];
            next_decode_rr = next_decode_rr.wrapping_add(1);
            let sid = active[ai].slot_idx;
            if let Some(pool) = ctx.vmm_pool.filter(|p| p.is_lazy()) {
                let cur_len = ctx.slots[sid].seq_len;
                let want = (cur_len + 32).min(ctx.max_seq_len);
                if pool.mapped_rows(sid) < pool.extent_rows(want) || pool.needs_privatize(sid, cur_len).unwrap_or(false) {
                    let need_p = pool
                        .net_pages_needed(sid, want, cur_len)
                        .unwrap_or(0)
                        .max(pool.cow_pages_needed(sid, cur_len).unwrap_or(0));
                    if let Ok(Some(victims)) = hy4_pick_vmm_victims(pool, &slot_busy, &slot_last_used, sid, None, need_p) {
                        for &v in &victims {
                            slot_toks[v].0.clear();
                        }
                        if let Some(c) = ctx.tp_coord.as_mut() {
                            let _ = c.broadcast(&Hy4TpOp::VmmPrepare { slot_idx: sid, keep: cur_len, want, victims: victims.clone() });
                        }
                        for &v in &victims {
                            let _ = pool.truncate(v, 0, ctx.engine.stream());
                        }
                        let _ = pool.privatize_past(sid, cur_len, ctx.engine.stream());
                        let _ = pool.ensure(sid, want);
                    }
                }
            }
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
                    let msg = format!("hy4 decode error: {e:#}");
                    crate::boot_report::error(&msg);
                    let req = active.remove(ai);
                    slot_busy[sid] = false;
                    slot_toks[sid].0.clear();
                    let _ = req.job.tx.send(WorkerEvent::Error(msg));
                    finalize_req(ctx, req, None);
                }
            }
        } else if dec_indices.len() >= 2 {
            let take = dec_indices.len().min(MAX_BATCH_DEC);
            let start = next_decode_rr % dec_indices.len();
            next_decode_rr = next_decode_rr.wrapping_add(take);
            let mut batch_indices = Vec::with_capacity(take);
            for k in 0..take {
                batch_indices.push(dec_indices[(start + k) % dec_indices.len()]);
            }
            if let Some(pool) = ctx.vmm_pool.filter(|p| p.is_lazy()) {
                for &ai in &batch_indices {
                    let sid = active[ai].slot_idx;
                    let cur_len = ctx.slots[sid].seq_len;
                    let want = (cur_len + 32).min(ctx.max_seq_len);
                    if pool.mapped_rows(sid) < pool.extent_rows(want) || pool.needs_privatize(sid, cur_len).unwrap_or(false) {
                        let need_p = pool
                            .net_pages_needed(sid, want, cur_len)
                            .unwrap_or(0)
                            .max(pool.cow_pages_needed(sid, cur_len).unwrap_or(0));
                        if let Ok(Some(victims)) = hy4_pick_vmm_victims(pool, &slot_busy, &slot_last_used, sid, None, need_p) {
                            for &v in &victims {
                                slot_toks[v].0.clear();
                            }
                            if let Some(c) = ctx.tp_coord.as_mut() {
                                let _ = c.broadcast(&Hy4TpOp::VmmPrepare { slot_idx: sid, keep: cur_len, want, victims: victims.clone() });
                            }
                            for &v in &victims {
                                let _ = pool.truncate(v, 0, ctx.engine.stream());
                            }
                            let _ = pool.privatize_past(sid, cur_len, ctx.engine.stream());
                            let _ = pool.ensure(sid, want);
                        }
                    }
                }
            }
            match step_decode_batch(ctx, &mut active, &batch_indices) {
                Ok(mut done_list) => {
                    done_list.sort_by(|a, b| b.0.cmp(&a.0));
                    for (ai, end) in done_list {
                        let sid = active[ai].slot_idx;
                        let req = active.remove(ai);
                        slot_busy[sid] = false;
                        vmm_clock += 1;
                        slot_last_used[sid] = vmm_clock;
                        let sl = ctx.slots[sid].seq_len.min(req.full_ctx.len());
                        slot_toks[sid] = (req.full_ctx[..sl].to_vec(), req.job.vl_digest);
                        finalize_req(ctx, req, Some(end));
                    }
                }
                Err(e) => {
                    let msg = format!("hy4 batched decode error: {e:#}");
                    crate::boot_report::error(&msg);
                    let mut drop_idx = batch_indices;
                    drop_idx.sort_by(|a, b| b.cmp(a));
                    for ai in drop_idx {
                        let sid = active[ai].slot_idx;
                        let req = active.remove(ai);
                        slot_busy[sid] = false;
                        slot_toks[sid].0.clear();
                        let _ = req.job.tx.send(WorkerEvent::Error(msg.clone()));
                        finalize_req(ctx, req, None);
                    }
                }
            }
        }
    }
}

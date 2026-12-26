//! Idle `<think>`-strip next-turn KV compaction for `BatchScheduler` (`--turn-resume` /
//! `--next-turn-prefill on|inline`, `--next-turn-delay-ms`, `--next-turn-chunk`).
//!
//! When a reasoning reply finishes, `server/mod.rs::NextTurn::post` renders the conversation
//! the way Turn `N+1` will send it back (with `<think>...</think>` stripped unless the client
//! echoes prior reasoning) and enqueues those token IDs in `crate::turn_resume`.
//!
//! While all lanes are idle (after `--next-turn-delay-ms`, default 150 ms), this arm rewinds
//! the matching idle physical slot back to its untouched `prompt_ckpt_slot` anchor, strips the
//! interior reasoning tail in interruptible `--next-turn-chunk` (default 512-token) chunks,
//! and advances KV + QSA + GDN + PLE + SealKV + DWarp/DFlash2 ring in place:
//!
//! - **Zero extra GPU VRAM:** reuses the idle slot's live rows past `prompt_ckpt_slot + phys`,
//!   keeping `prompt_ckpt_slot + phys`, `prompt_rings[phys]`, and all multi-scale ring checkpoints
//!   `<= base` completely untouched so edited/branched follow-ups never regress.
//! - **Zero-loss mid-compaction preemption:** every chunk ends with `slot_cache[phys] == target[..pos]`
//!   consistent with the GPU state, so an arriving request waits at most one chunk (~150–250 ms)
//!   and immediately resumes from the partial progress (or from `prompt_ckpt_slot` if it diverged).
//! - **TP=1..8 SPMD lockstep:** rank 0 schedules hints and ships `TpEvent::IdleTurnChunk` so
//!   every TP mirror applies identical chunks in lockstep.
//! - **Production safety guards:** per-slot media check (`slot_ckpt_images[phys].is_empty()` so
//!   pure-text slots still compact when a ViT tower is loaded), verbatim/no-op skip, and deep-ctx
//!   tiny-strip skip (`>= 64K` with `< 64` delta).

use super::*;
use super::admission::{pick_ring_slot_idx, plan_in_chunk_ring_snaps};
use crate::tp_serve::TurnAnchor;
use std::sync::atomic::Ordering::Relaxed;

/// Pending idle compaction job for one physical slot.
#[derive(Clone, Debug)]
pub(super) struct TurnCompactJob {
    pub phys: usize,
    /// Rewind anchor (`Ckpt`, 512-grid `Ring(j)`, or short-prompt `Reset`).
    pub anchor: TurnAnchor,
    /// Full rendered next-turn prefix `[0..target.len())`.
    pub target: Vec<u32>,
    /// Length of the rewind anchor (`slot_ckpt_seq[phys].len()`, `slot_ring_len[phys][j]`, or `0`).
    pub base: usize,
    /// Current compacted frontier (`base <= pos <= target.len()`).
    pub pos: usize,
    /// True until the first chunk rewinds `phys` to `anchor`.
    pub need_rewind: bool,
    /// Timestamp when the hint arrived (gates start by `delay`).
    pub posted_at: std::time::Instant,
    /// True iff DWarp/DFlash2 ring carry/prime should be maintained through compaction.
    pub carry_df2: bool,
}

/// Scheduler-owned controller for idle `<think>`-strip next-turn compaction.
pub(super) struct BatchTurnCompact {
    pub nt: crate::turn_resume::NtMode,
    pub chunk: usize,
    pub delay: std::time::Duration,
    /// At most one pending compaction job per physical slot (`len == max_batch`).
    pub pending: Vec<Option<TurnCompactJob>>,
}

/// Result of classifying a newly arrived next-turn hint against an idle physical slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HintDecision {
    /// Enqueue compaction on `phys` starting at `base` using `anchor`.
    Schedule { phys: usize, anchor: TurnAnchor, base: usize },
    /// No free idle slot's prompt-end or ring checkpoint matches `hint`.
    NoLane,
    /// Skipped cleanly (already matched live state, media slot, deep tiny strip, or OOB).
    Skip,
}

/// Pure slot-selection & guard classifier for a next-turn hint (unit-tested directly).
///
/// Considers (1) exact `slot_ckpt_seq[sl]` (`TurnAnchor::Ckpt`), (2) 512-grid multi-scale ring
/// checkpoints `slot_ring_len[sl][j]` (`TurnAnchor::Ring(j)` — essential when the chat template
/// appends `<think>\n` at prompt-end so the `<think>`-stripped next-turn hint diverges 2 tokens
/// before `slot_ckpt_seq[sl].len()`), and (3) short-prompt `< 512`-token fallback (`TurnAnchor::Reset`
/// when `hint` matches `slot_ckpt_seq[sl]` up to a tiny trailing `<= 8`-token `<think>\n` suffix).
#[allow(clippy::too_many_arguments)]
pub(super) fn classify_hint(
    hint: &[u32],
    kv_stride: usize,
    free_slots: &[usize],
    slot_ckpt_seq: &[Vec<u32>],
    slot_ring_len: &[Vec<usize>],
    slot_ckpt_images: &[Vec<ImageIdentity>],
    slot_cache_images: &[Vec<ImageIdentity>],
    slot_cache: &[Vec<u32>],
) -> HintDecision {
    if hint.is_empty() || hint.len() >= kv_stride {
        return HintDecision::Skip;
    }
    let mut best: Option<(usize, usize, TurnAnchor)> = None; // (base_len, phys, anchor)
    let consider = |best: &mut Option<(usize, usize, TurnAnchor)>, len: usize, sl: usize, anchor: TurnAnchor| {
        let take = match *best {
            None => true,
            Some((bl, bsl, _)) => len > bl || (len == bl && sl < bsl),
        };
        if take {
            *best = Some((len, sl, anchor));
        }
    };
    for &sl in free_slots {
        if let Some(ck) = slot_ckpt_seq.get(sl) {
            if !ck.is_empty() && ck.len() < hint.len() && hint[..ck.len()] == ck[..] {
                consider(&mut best, ck.len(), sl, TurnAnchor::Ckpt);
            }
        }
        if let (Some(rlens), Some(live)) = (slot_ring_len.get(sl), slot_cache.get(sl)) {
            for (j, &rlen) in rlens.iter().enumerate() {
                if rlen > 0 && rlen < hint.len() && rlen <= live.len() && hint[..rlen] == live[..rlen] {
                    consider(&mut best, rlen, sl, TurnAnchor::Ring(j));
                }
            }
        }
    }
    // Short thinking prompt (< 512 tokens, no 512-grid ring checkpoint yet): if `hint` matches
    // `slot_ckpt_seq[sl]` up to a tiny trailing `<= 8`-token `<think>\n` generation header and
    // carries a real reply (`hint.len() > ck.len() + 32`), rewind the live slot from 0.
    if best.is_none() {
        let mut best_short: Option<(usize, usize)> = None; // (lcp, phys)
        for &sl in free_slots {
            let Some(ck) = slot_ckpt_seq.get(sl) else { continue };
            if ck.is_empty() || ck.len() >= RING_CKPT_STRIDE || hint.len() <= ck.len() + 32 {
                continue;
            }
            let lcp = common_prefix_len(ck, hint);
            if lcp >= 8 && ck.len() - lcp <= 8 {
                let take = match best_short {
                    None => true,
                    Some((bl, bsl)) => lcp > bl || (lcp == bl && sl < bsl),
                };
                if take {
                    best_short = Some((lcp, sl));
                }
            }
        }
        if let Some((_, sl)) = best_short {
            best = Some((0, sl, TurnAnchor::Reset));
        }
    }
    let Some((base, phys, anchor)) = best else {
        return HintDecision::NoLane;
    };
    // Per-slot media guard: skip image slots, while pure-text slots stay eligible even when ViT is loaded.
    if slot_ckpt_images.get(phys).is_some_and(|imgs| !imgs.is_empty())
        || slot_cache_images.get(phys).is_some_and(|imgs| !imgs.is_empty())
    {
        return HintDecision::Skip;
    }
    let live = slot_cache.get(phys).map(|v| v.as_slice()).unwrap_or(&[]);
    let lcp_live = common_prefix_len(live, hint);
    // Live slot already holds the exact rendered reply (verbatim/echoed reasoning, or a non-thinking
    // reply where `live` is already an exact prefix of `hint` missing only trailing `<|im_end|>\n`):
    // zero `<think>` tokens to strip — never rewind & re-prefill already-valid tokens.
    if lcp_live >= hint.len() || lcp_live >= live.len() {
        return HintDecision::Skip;
    }
    // Deep-context tiny-strip guard: avoid churning >=64K slots for <64-token differences.
    if crate::turn_resume::skip_deep_tiny_strip(live.len(), lcp_live, hint.len()) {
        return HintDecision::Skip;
    }
    HintDecision::Schedule { phys, anchor, base }
}

impl BatchTurnCompact {
    /// Resolve `--turn-resume` / `--next-turn-prefill` at scheduler boot.
    /// Graceful fallback with one clear log line if preconditions fail; never refuses boot.
    pub(super) fn resolve(
        max_batch: usize,
        prefix_cache: bool,
        tp_world: usize,
        is_rank0: bool,
    ) -> Option<Self> {
        use crate::turn_resume as tr;
        let nt = tr::NtMode::parse(&crate::opts::choice(crate::opt!("next-turn-prefill")));
        let asked = crate::opts::on(crate::opt!("turn-resume")) || nt != tr::NtMode::Off;
        if is_rank0 {
            tr::set_accepting(false);
        }
        if !asked {
            return None;
        }
        let fall = |why: &str| -> Option<Self> {
            tr::MODE_RESUME.store(2, Relaxed);
            tr::MODE_NTP.store(if nt != tr::NtMode::Off { 2 } else { 0 }, Relaxed);
            if is_rank0 {
                crate::rprintln!(
                    "[turn-resume] asked for (--turn-resume on / --next-turn-prefill {}), running OFF: {why}",
                    nt.name()
                );
            }
            None
        };
        if !prefix_cache {
            return fall("it needs --prefix-cache on (the prompt-end checkpoint is its pre-turn anchor)");
        }
        if crate::numerics::numerics_bitwise() {
            return fall("--numerics bitwise forbids off-grid prefix resumes");
        }
        let chunk = crate::opts::ranged(crate::opt!("next-turn-chunk"))
            .map(|v| v as usize)
            .unwrap_or(512)
            .clamp(16, PREFILL_CHUNK);
        let delay_ms = crate::opts::ranged(crate::opt!("next-turn-delay-ms"))
            .map(|v| v as u64)
            .unwrap_or(150);
        tr::MODE_RESUME.store(1, Relaxed);
        tr::MODE_NTP.store(if nt != tr::NtMode::Off { 1 } else { 0 }, Relaxed);
        tr::STATE_BYTES.store(0, Relaxed);
        tr::STATE_LANES.store(max_batch as u64, Relaxed);
        if is_rank0 {
            tr::set_accepting(nt != tr::NtMode::Off);
            let tp_tag = if tp_world > 1 { format!(" (TP={tp_world} lockstep)") } else { String::new() };
            crate::rprintln!(
                "[turn-resume] ON{tp_tag} — zero-extra-VRAM in-place idle <think>-strip compaction across {max_batch} slot(s); \
                 mode={}{} (prompt-end & <=base multi-scale checkpoints preserved)",
                nt.name(),
                match nt {
                    tr::NtMode::On => format!(" ({chunk}-tok interruptible chunks after {delay_ms} ms idle; DWarp/DFlash2 ring carry preserved)"),
                    tr::NtMode::Inline => format!(" (DIAGNOSTIC: runs synchronously before admit in {chunk}-tok chunks)"),
                    tr::NtMode::Off => " (enable --next-turn-prefill on to compact while idle)".to_string(),
                }
            );
        }
        Some(Self {
            nt,
            chunk,
            delay: std::time::Duration::from_millis(delay_ms),
            pending: (0..max_batch).map(|_| None).collect(),
        })
    }
}

/// Chunk payload ready to execute locally (TP=1) or ship via `TpEvent::IdleTurnChunk` (TP=2..8).
pub(super) struct ReadyTurnChunk {
    pub phys: usize,
    pub anchor: TurnAnchor,
    pub base: usize,
    pub w0: usize,
    pub tokens: Vec<u32>,
    pub need_rewind: bool,
    pub carry_df2: bool,
    pub final_chunk: bool,
}

impl BatchScheduler {
    /// Cancel any queued/in-progress idle compaction job for `phys` and clear its compacted flag.
    pub(super) fn turn_cancel_slot(&mut self, phys: usize) {
        if let Some(f) = self.slot_turn_compacted.get_mut(phys) {
            *f = false;
        }
        if let Some(b) = self.slot_turn_base.get_mut(phys) {
            *b = 0;
        }
        if let Some(t) = self.turn.as_mut() {
            if let Some(slot_job) = t.pending.get_mut(phys) {
                if let Some(job) = slot_job.take() {
                    if !job.need_rewind && job.pos < job.target.len() {
                        crate::turn_resume::BG_ABORTED.fetch_add(1, Relaxed);
                    }
                }
            }
        }
    }

    /// True if this scheduler's rank-0 idle loop should watch `turn_resume::notify()`.
    pub(super) fn turn_bg_active(&self) -> bool {
        self.turn.as_ref().is_some_and(|t| t.nt == crate::turn_resume::NtMode::On)
    }

    /// True if `NtMode::Inline` diagnostic mode is armed.
    pub(super) fn turn_inline_active(&self) -> bool {
        self.turn.as_ref().is_some_and(|t| t.nt == crate::turn_resume::NtMode::Inline)
    }

    /// Drain newly posted next-turn hints from `crate::turn_resume` and attach each to its
    /// matching idle physical slot (rank 0 / TP=1 only).
    pub(super) fn turn_drain_hints(&mut self) {
        if self.turn.is_none() {
            return;
        }
        let hints = crate::turn_resume::take();
        if hints.is_empty() {
            return;
        }
        for (hint, posted_at) in hints {
            match classify_hint(
                &hint,
                self.kv_stride,
                &self.free_slots,
                &self.slot_ckpt_seq,
                &self.slot_ring_len,
                &self.slot_ckpt_images,
                &self.slot_cache_images,
                &self.slot_cache,
            ) {
                HintDecision::NoLane => {
                    crate::turn_resume::HINT_NOLANE.fetch_add(1, Relaxed);
                }
                HintDecision::Skip => {}
                HintDecision::Schedule { phys, anchor, base } => {
                    // Check whether DWarp/DFlash2 can cleanly carry `prompt_rings[phys]` from `base`
                    // (for `Ckpt`/`Ring(j)` where `saved_len - base < ring()`) or build a fresh ring
                    // from 0 (for `Reset`).
                    let carry_df2 = self.df2_carry_enabled
                        && self.df2_prime.is_some()
                        && self.df2.as_ref().is_some_and(|d| {
                            anchor == TurnAnchor::Reset || d.prompt_ring_carry_len(phys, base).is_some()
                        });
                    if let Some(t) = self.turn.as_mut() {
                        t.pending[phys] = Some(TurnCompactJob {
                            phys,
                            anchor,
                            target: hint,
                            base,
                            pos: base,
                            need_rewind: true,
                            posted_at,
                            carry_df2,
                        });
                    }
                }
            }
        }
    }

    /// Shortest remaining idle wait until any pending compaction job becomes eligible to run.
    /// Returns `Some(Duration::ZERO)` if a job is ready now, `None` if no job is queued.
    pub(super) fn turn_next_delay(&self) -> Option<std::time::Duration> {
        let t = self.turn.as_ref()?;
        if t.nt != crate::turn_resume::NtMode::On {
            return None;
        }
        let mut best: Option<std::time::Duration> = None;
        for job in t.pending.iter().flatten() {
            if !self.free_slots.contains(&job.phys) {
                continue;
            }
            let rem = if job.need_rewind {
                t.delay.saturating_sub(job.posted_at.elapsed())
            } else {
                std::time::Duration::ZERO
            };
            best = Some(match best {
                None => rem,
                Some(cur) => cur.min(rem),
            });
        }
        best
    }

    /// Pop the next ready chunk from the earliest eligible pending job.
    /// When `ignore_delay` is true (`NtMode::Inline`), ignores `delay` and filters to `prompt_match`.
    pub(super) fn turn_pop_next_chunk(
        &mut self,
        ignore_delay: bool,
        prompt_match: Option<&[u32]>,
    ) -> Option<ReadyTurnChunk> {
        let t = self.turn.as_mut()?;
        let chunk_sz = t.chunk;
        let delay = t.delay;
        let mut chosen: Option<usize> = None;
        for (phys, slot_job) in t.pending.iter().enumerate() {
            let Some(job) = slot_job.as_ref() else { continue };
            if !self.free_slots.contains(&phys) {
                continue;
            }
            if let Some(p) = prompt_match {
                // In inline mode only compact a job whose anchor/head prefix matches the incoming prompt.
                let chk = job.base.max(16).min(job.target.len());
                if p.len() <= chk || p[..chk] != job.target[..chk] {
                    continue;
                }
            }
            if !ignore_delay && job.need_rewind && job.posted_at.elapsed() < delay {
                continue;
            }
            chosen = Some(phys);
            break;
        }
        let phys = chosen?;
        let job = t.pending[phys].as_mut()?;
        let w0 = job.pos;
        let w1 = (w0 + chunk_sz).min(job.target.len());
        if w1 <= w0 {
            t.pending[phys] = None;
            return None;
        }
        let tokens = job.target[w0..w1].to_vec();
        let anchor = job.anchor;
        let need_rewind = job.need_rewind;
        let base = job.base;
        let carry_df2 = job.carry_df2;
        job.pos = w1;
        job.need_rewind = false;
        let final_chunk = job.pos >= job.target.len();
        if final_chunk {
            t.pending[phys] = None;
        }
        Some(ReadyTurnChunk {
            phys,
            anchor,
            base,
            w0,
            tokens,
            need_rewind,
            carry_df2,
            final_chunk,
        })
    }

    /// Execute ONE idle `<think>`-strip compaction chunk identically on TP=1, TP head, and TP mirrors.
    ///
    /// Leaves `phys` completely consistent at `w1 = w0 + tokens.len()` with all anchors `<= base`
    /// untouched (`prompt_ckpt_slot + phys` on `TurnAnchor::Ckpt`; `ring_ckpt_slot` entries `<= base`
    /// on `TurnAnchor::Ring(j)`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn turn_apply_chunk(
        &mut self,
        phys: usize,
        anchor: TurnAnchor,
        base: usize,
        w0: usize,
        tokens: &[u32],
        need_rewind: bool,
        carry_df2: bool,
    ) -> bool {
        if tokens.is_empty() || !self.free_slots.contains(&phys) {
            return false;
        }
        let w1 = w0 + tokens.len();
        if w1 >= self.kv_stride {
            crate::turn_resume::BG_FAILED.fetch_add(1, Relaxed);
            return false;
        }
        // Verify the slot still holds the expected anchor/frontier (defensive guard against stale events).
        let anchor_ok = if need_rewind {
            w0 == base
                && match anchor {
                    TurnAnchor::Ckpt => self.slot_ckpt_seq.get(phys).is_some_and(|c| c.len() == base),
                    TurnAnchor::Ring(j) => {
                        base > 0
                            && self.slot_ring_len.get(phys).and_then(|v| v.get(j)).copied() == Some(base)
                            && self.slot_cache.get(phys).is_some_and(|c| c.len() >= base)
                    }
                    TurnAnchor::Reset => base == 0,
                }
        } else {
            self.slot_cache.get(phys).is_some_and(|c| c.len() == w0)
        };
        if !anchor_ok {
            crate::turn_resume::BG_FAILED.fetch_add(1, Relaxed);
            return false;
        }
        let t0 = std::time::Instant::now();

        // 1. Lazy KV pool write barrier + extent mapping (identical to `admit()`).
        if need_rewind {
            let aligned_below = super::kv_pool::sealkv_aligned_below(base);
            let sealed_keep = if base > 0 && self.gpu.sealkv_seal_end(&self.state, phys) >= aligned_below {
                aligned_below
            } else {
                base
            };
            if let Err(e) = self.kv_pool_privatize_with_room(phys, sealed_keep, base, &[phys], None) {
                crate::dreprintln!("[turn-resume] slot {phys}: kv_pool privatize failed ({e:#}); skipping compaction");
                crate::turn_resume::BG_FAILED.fetch_add(1, Relaxed);
                return false;
            }
        }
        if !self.kv_pool_room(phys, w1, None) {
            crate::dreprintln!("[turn-resume] slot {phys}: kv_pool room for {w1} full; skipping compaction");
            crate::turn_resume::BG_FAILED.fetch_add(1, Relaxed);
            return false;
        }

        // 2. First chunk: rewind live slot state to `anchor` without corrupting any surviving checkpoint.
        if need_rewind {
            match anchor {
                TurnAnchor::Ckpt => {
                    self.gpu.flush_gdn_journal_slots(&mut self.state, &[self.prompt_ckpt_slot + phys, phys]);
                    self.gpu.copy_gdn_slot(&self.state, self.prompt_ckpt_slot + phys, phys);
                    self.gpu.restore_qsa_ckpt_tail(&self.state, phys, phys, base);
                }
                TurnAnchor::Ring(j) => {
                    let ring_slot = self.ring_ckpt_slot + phys * self.ring_ckpt_k + j;
                    self.gpu.flush_gdn_journal_slots(&mut self.state, &[ring_slot, phys]);
                    self.gpu.copy_gdn_slot(&self.state, ring_slot, phys);
                    // `base` is 512-aligned (divisible by QSA_BLOCK_SIZE=4) so `qsa_pool[0..base/4]` is exact.
                    // Because rows `[base, slot_ckpt_seq.len())` (including trailing `<think>\n`) will be
                    // overwritten by compaction, invalidate the old prompt-end checkpoint so any branched
                    // follow-up rewinds cleanly to `Ring(j)` at `base` (100% consistent in KV + QSA + GDN).
                    if self.slot_ckpt_seq[phys].len() > base {
                        self.slot_ckpt_seq[phys].clear();
                        self.slot_ckpt_images[phys].clear();
                    }
                }
                TurnAnchor::Reset => {
                    self.gpu.zero_slot_state(&mut self.state, phys, self.kv_stride);
                    self.slot_ckpt_seq[phys].clear();
                    self.slot_ckpt_images[phys].clear();
                }
            }
            // Preserve all multi-scale ring checkpoints `<= base`; zero only entries past `base`.
            for rlen in self.slot_ring_len[phys].iter_mut() {
                if *rlen > base {
                    *rlen = 0;
                }
            }
            self.gpu.clamp_kv_mirrors(&mut self.state, phys, base);
            self.gpu.frontier_clamp(&mut self.state, phys, base);
            let inherited = self.slot_lineage_at(phys, base);
            self.begin_slot_turn(phys, inherited);
            self.slot_dspark_len[phys] = 0;
            self.slot_mtp_primed_len[phys] = self.slot_mtp_primed_len[phys].min(base);
            if let Some(d) = self.dspark.as_mut() {
                if d.ring_slot() == Some(phys) {
                    d.invalidate_ring();
                }
            }
            self.dflash_invalidate_slot(phys);
            self.slot_cache[phys].truncate(base);
            self.slot_cache_images[phys].retain(|x| x.start < base);
            self.slot_turn_base[phys] = base;
        }

        // 3. Prepare DWarp/DFlash2 ring carry (if requested and available) and arm tap sink.
        // Preserve `prompt_rings[phys]` whenever `slot_ckpt_seq[phys]` is still intact so verbatim
        // prompt retries (`From_::Ckpt`, `reuse == plen`) never lose DWarp carry and drop to plain decode.
        let keep_prompt_ring = !self.slot_ckpt_seq[phys].is_empty();
        let mut df2_active_here = false;
        let mut df2_min_ring_len = 0usize;
        if carry_df2 && self.df2.is_some() && self.df2_prime.is_some() {
            if let Some(df2) = self.df2.as_mut() {
                if need_rewind {
                    if anchor == TurnAnchor::Reset {
                        df2.prepare_cold_slot(phys);
                        df2_active_here = true;
                        df2_min_ring_len = 0;
                    } else if let Some(saved_len) = df2.prompt_ring_carry_len(phys, base) {
                        df2.activate_slot_ring_ex(phys, base, true);
                        if !keep_prompt_ring {
                            df2.clear_prompt_ring(phys);
                        }
                        df2_active_here = true;
                        df2_min_ring_len = saved_len;
                    } else if keep_prompt_ring {
                        df2.invalidate_live_slot_ring_preserve_prompt(phys);
                    } else {
                        df2.invalidate_slot_ring(phys);
                    }
                } else if df2.ring_slot() == Some(phys) && df2.nprev() == w0 {
                    df2_active_here = true;
                    df2_min_ring_len = df2.ring_len();
                } else {
                    let (rslot, rlen, use_ps) = df2.select_carry_ring_for_slot(phys, w0, w0);
                    if rslot == Some(phys) && !use_ps && rlen >= w0 {
                        df2.activate_slot_ring_ex(phys, w0, false);
                        df2_active_here = true;
                        df2_min_ring_len = rlen;
                    } else if keep_prompt_ring {
                        df2.invalidate_live_slot_ring_preserve_prompt(phys);
                    } else {
                        df2.invalidate_slot_ring(phys);
                    }
                }
            }
            if df2_active_here {
                if let Some(ps) = self.df2_prime.as_ref() {
                    self.gpu.set_df2_prime_sink(ps.clone());
                }
            }
        } else if need_rewind {
            if let Some(df2) = self.df2.as_mut() {
                if keep_prompt_ring {
                    df2.invalidate_live_slot_ring_preserve_prompt(phys);
                } else {
                    df2.invalidate_slot_ring(phys);
                }
            }
        }

        // 4. Plan in-chunk 512-grid ring snapshots (only overwriting rolling tail slots, preserving anchors).
        let (in_chunk_snaps, next_ring_lens, next_ring_cursor) =
            if (w1 - w0) >= 256 && w0 % 32 == 0 && self.gpu.gdn_in_chunk_snap_supported() {
                let (snaps, nl, nc) = plan_in_chunk_ring_snaps(
                    w0,
                    w1,
                    self.ring_ckpt_slot + phys * self.ring_ckpt_k,
                    &self.slot_ring_len[phys],
                    self.ring_cursor[phys],
                    RING_CKPT_STRIDE,
                );
                if snaps.is_empty() || !snaps.iter().all(|&(_, ds)| self.kv_pool_ensure_aux_gdn(&[phys], ds)) {
                    (Vec::new(), None, 0)
                } else {
                    (snaps, Some(nl), nc)
                }
            } else {
                (Vec::new(), None, 0)
            };

        // 5. Prefill the stripped-reply chunk onto `phys` (no logits, no vision splice).
        self.state.vision_embeds = None;
        self.state.vision_spans.clear();
        let h = self.gpu.mtp_hidden_width();
        let (_tok, hw, _lps) = self.gpu.prefill_batch_ex_snaps(
            &mut self.pool,
            tokens,
            &mut self.state,
            phys,
            self.kv_stride,
            w0,
            false,
            None,
            &in_chunk_snaps,
            false,
            false,
        );
        if let Some(nl) = next_ring_lens {
            self.slot_ring_len[phys] = nl;
            self.ring_cursor[phys] = next_ring_cursor;
        }
        if df2_active_here {
            if let (Some(df2), Some(ps)) = (self.df2.as_mut(), self.df2_prime.as_ref()) {
                if let Err(e) = df2.prime_window(&ps.taps, w1 - w0, w0) {
                    crate::dreprintln!("[turn-resume] slot {phys}: df2 prime window {w0}..{w1} failed ({e:#})");
                    if keep_prompt_ring {
                        df2.invalidate_live_slot_ring_preserve_prompt(phys);
                    } else {
                        df2.invalidate_slot_ring(phys);
                    }
                } else {
                    df2.note_ring_at_least(phys, df2_min_ring_len);
                }
            }
            self.gpu.set_df2_prime_off();
        }
        self.pool.release_bf16(hw, h * tokens.len());

        // Capture boundary 512-grid ring checkpoint if chunk ended on grid.
        if w1 > 0 && w1 % RING_CKPT_STRIDE == 0 {
            let j = pick_ring_slot_idx(w1, &self.slot_ring_len[phys], &mut self.ring_cursor[phys]);
            let dst_r = self.ring_ckpt_slot + phys * self.ring_ckpt_k + j;
            if self.kv_pool_ensure_aux_gdn(&[phys], dst_r) {
                self.gpu.copy_gdn_slot(&self.state, phys, dst_r);
                self.slot_ring_len[phys][j] = w1;
            }
        }

        // 6. Commit live slot token sequence and mark slot compacted (invariant: slot_cache[phys] == GPU state).
        self.slot_cache[phys].extend_from_slice(tokens);
        debug_assert_eq!(self.slot_cache[phys].len(), w1);
        self.slot_turn_compacted[phys] = true;

        let us = t0.elapsed().as_micros() as u64;
        crate::metrics::sched_touch();
        crate::turn_resume::BG_CHUNKS.fetch_add(1, Relaxed);
        crate::turn_resume::BG_TOKENS.fetch_add(tokens.len() as u64, Relaxed);
        crate::turn_resume::BG_US.fetch_add(us, Relaxed);
        if need_rewind {
            crate::turn_resume::BG_PASSES.fetch_add(1, Relaxed);
        }
        crate::drprintln!(
            "[turn-resume] compacted slot={phys} rows {w0}..{w1} (anchor={anchor:?}@{base}, df2_carry={df2_active_here}) in {:.1} ms",
            us as f64 / 1e3
        );
        true
    }

    /// TP=1 helper: run one ready idle compaction chunk if eligible; returns true if a chunk ran.
    pub(super) fn turn_step_idle_one_chunk(&mut self) -> bool {
        self.turn_drain_hints();
        let Some(ch) = self.turn_pop_next_chunk(false, None) else {
            return false;
        };
        let ok = self.turn_apply_chunk(
            ch.phys, ch.anchor, ch.base, ch.w0, &ch.tokens, ch.need_rewind, ch.carry_df2,
        );
        if !ok {
            if let Some(t) = self.turn.as_mut() {
                t.pending[ch.phys] = None;
            }
        }
        ok
    }

    /// TP=1 `NtMode::Inline` diagnostic helper: synchronously flush any pending compaction matching
    /// `prompt` right before `admit()` searches free slots (verifies inline == background parity).
    pub(super) fn turn_flush_inline_for_prompt(&mut self, prompt: &[u32]) {
        if !self.turn_inline_active() {
            return;
        }
        self.turn_drain_hints();
        while let Some(ch) = self.turn_pop_next_chunk(true, Some(prompt)) {
            if !self.turn_apply_chunk(
                ch.phys, ch.anchor, ch.base, ch.w0, &ch.tokens, ch.need_rewind, ch.carry_df2,
            ) {
                if let Some(t) = self.turn.as_mut() {
                    t.pending[ch.phys] = None;
                }
                break;
            }
        }
    }

    /// TP=2..8 `NtMode::Inline` diagnostic helper: collect all matching inline chunks so the head
    /// ships them ahead of `TpEvent::Admit` in lockstep with every mirror.
    pub(super) fn turn_collect_inline_tp_events(&mut self, prompt: &[u32]) -> Vec<crate::tp_serve::TpEvent> {
        let mut out = Vec::new();
        if !self.turn_inline_active() {
            return out;
        }
        self.turn_drain_hints();
        while let Some(ch) = self.turn_pop_next_chunk(true, Some(prompt)) {
            out.push(crate::tp_serve::TpEvent::IdleTurnChunk {
                phys: ch.phys,
                anchor: ch.anchor,
                base: ch.base,
                w0: ch.w0,
                tokens: ch.tokens,
                need_rewind: ch.need_rewind,
                carry_df2: ch.carry_df2,
            });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_hint_picks_deepest_anchor_and_skips_verbatim_or_media() {
        let free = vec![2, 1, 0];
        let ckpts = vec![
            vec![10, 20, 30],         // slot 0: anchor len 3
            vec![10, 20, 30, 40, 50], // slot 1: anchor len 5 (deepest)
            vec![99, 98],             // slot 2: different convo
        ];
        let rings = vec![vec![0; 4], vec![0; 4], vec![0; 4]];
        let imgs = vec![vec![], vec![], vec![]];
        // Live states have `<think>` tokens diverging right after anchor.
        let live = vec![
            vec![10, 20, 30, 999, 998, 997],
            vec![10, 20, 30, 40, 50, 888, 887, 886, 70],
            vec![99, 98, 77],
        ];
        // Stripped next-turn hint starts with slot 1's anchor + visible answer [70, 71].
        let hint = vec![10, 20, 30, 40, 50, 70, 71];
        assert_eq!(
            classify_hint(&hint, 4096, &free, &ckpts, &rings, &imgs, &imgs, &live),
            HintDecision::Schedule { phys: 1, anchor: TurnAnchor::Ckpt, base: 5 }
        );

        // If live already equals hint (echoed reasoning / verbatim), skip with zero wasted work.
        let mut live_verbatim = live.clone();
        live_verbatim[1] = hint.clone();
        assert_eq!(
            classify_hint(&hint, 4096, &free, &ckpts, &rings, &imgs, &imgs, &live_verbatim),
            HintDecision::Skip
        );

        // If live is already an exact prefix of hint (non-thinking / echoed-reasoning reply missing
        // only trailing `<|im_end|>\n`), skip so we never rewind & re-prefill already-valid tokens.
        let mut live_prefix_only = live.clone();
        live_prefix_only[1] = hint[..hint.len() - 1].to_vec();
        assert_eq!(
            classify_hint(&hint, 4096, &free, &ckpts, &rings, &imgs, &imgs, &live_prefix_only),
            HintDecision::Skip
        );

        // Per-slot media guard: image on slot 1 skips slot 1, while pure-text slot 0 still works.
        let mut imgs_s1 = imgs.clone();
        imgs_s1[1].push(ImageIdentity { start: 2, hash: 0xdeadbeef });
        assert_eq!(
            classify_hint(&hint, 4096, &free, &ckpts, &rings, &imgs_s1, &imgs, &live),
            HintDecision::Skip
        );
        let hint_s0 = vec![10, 20, 30, 55, 56];
        assert_eq!(
            classify_hint(&hint_s0, 4096, &free, &ckpts, &rings, &imgs_s1, &imgs, &live),
            HintDecision::Schedule { phys: 0, anchor: TurnAnchor::Ckpt, base: 3 }
        );

        // No matching anchor -> NoLane.
        assert_eq!(
            classify_hint(&[1, 2, 3, 4], 4096, &free, &ckpts, &rings, &imgs, &imgs, &live),
            HintDecision::NoLane
        );
    }

    #[test]
    fn classify_hint_matches_ring_and_reset_anchors_when_prompt_ends_with_think_tag() {
        // Case 1: Prompt > 512 tokens ending with 2-token `<think>\n` ([9998, 9999]).
        // Stripped next-turn hint diverges 2 tokens before `slot_ckpt_seq[0].len()` (at 1536 + 198),
        // so `classify_hint` selects the deepest matching 512-grid ring checkpoint `Ring(2)` at 1536.
        let mut prompt: Vec<u32> = (0..1734u32).collect();
        prompt.extend_from_slice(&[9998, 9999]); // `<think>\n` at prompt end (len = 1736)
        let mut live = prompt.clone();
        live.extend_from_slice(&[50000; 400]); // reasoning tokens
        live.extend_from_slice(&[70000; 250]); // visible answer

        let mut hint: Vec<u32> = (0..1734u32).collect(); // `<think>\n` stripped!
        hint.extend_from_slice(&[70000; 250]); // visible answer + `<|im_end|>\n`

        let free = vec![0];
        let ckpts = vec![prompt.clone()];
        let rings = vec![vec![512, 1024, 1536, 2048]]; // 2048 is past `<think>`, 1536 matches!
        let imgs = vec![vec![]];
        assert_eq!(
            classify_hint(&hint, 8192, &free, &ckpts, &rings, &imgs, &imgs, &vec![live]),
            HintDecision::Schedule { phys: 0, anchor: TurnAnchor::Ring(2), base: 1536 }
        );

        // Case 2: Short prompt (< 512 tokens, no ring checkpoint yet) ending with `<think>\n`,
        // followed by a substantial stripped answer -> falls back cleanly to `TurnAnchor::Reset`.
        let mut short_prompt: Vec<u32> = (0..120u32).collect();
        short_prompt.extend_from_slice(&[9998, 9999]); // len 122
        let mut short_live = short_prompt.clone();
        short_live.extend_from_slice(&[50000; 200]);
        let mut short_hint: Vec<u32> = (0..120u32).collect();
        short_hint.extend_from_slice(&[70000; 100]); // len 220 > 122 + 32
        assert_eq!(
            classify_hint(&short_hint, 8192, &free, &vec![short_prompt], &vec![vec![0; 4]], &imgs, &imgs, &vec![short_live]),
            HintDecision::Schedule { phys: 0, anchor: TurnAnchor::Reset, base: 0 }
        );
    }

    #[test]
    fn classify_hint_enforces_deep_context_tiny_strip_guard() {
        let base_len = 65_600usize;
        let anchor: Vec<u32> = (0..base_len as u32).collect();
        let mut live = anchor.clone();
        live.extend_from_slice(&[900_001; 20]); // only 20 tokens generated
        let mut hint_tiny = anchor.clone();
        hint_tiny.extend_from_slice(&[700_001; 15]); // only 15 tokens differ at 65.6K -> skip!

        let free = vec![0];
        let ckpts = vec![anchor.clone()];
        let rings = vec![vec![65_536, 0, 0, 0]];
        let imgs = vec![vec![]];
        assert_eq!(
            classify_hint(&hint_tiny, 131_072, &free, &ckpts, &rings, &imgs, &imgs, &[live.clone()]),
            HintDecision::Skip
        );

        // Large reasoning strip (>=64 tokens stripped) at 65.6K -> still schedules!
        let mut live_big_think = anchor.clone();
        live_big_think.extend_from_slice(&[900_001; 500]);
        let mut hint_ans = anchor.clone();
        hint_ans.extend_from_slice(&[700_001; 120]);
        assert_eq!(
            classify_hint(&hint_ans, 131_072, &free, &ckpts, &rings, &imgs, &imgs, &[live_big_think]),
            HintDecision::Schedule { phys: 0, anchor: TurnAnchor::Ckpt, base: base_len }
        );
    }
}

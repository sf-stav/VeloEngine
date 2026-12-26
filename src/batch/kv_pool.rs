//! Scheduler semantics of the shared KV pool (`--kv-pool lazy|full`) for the Qwen4
//! path. The pool itself is `BatchGpuState::kv_pool` (geometry in `gpu::kv_pool_geom`).
//!
//! - Admission maps the prompt's extent up front, evicting idle lanes while the pool
//!   is full; a prompt that still cannot fit waits at the queue head, and one that can
//!   never fit finishes `length` instead of waiting.
//! - Every decode round maps each lane ahead of its speculative block. When the pool
//!   cannot grow active lanes, ONE victim lane ends `finish=length` per iteration so
//!   its pages become evictable and surviving lanes can continue.
//! - Eviction archives the victim's cached prefix into the PrefixPool before its pages
//!   drop, so a later turn restores or re-prefills.
//! - An active-lane fork aliases the source lane's completely filled immutable 2 MiB
//!   pages (refcounted + hardware `PROT_READ` tripwire in `kv_vmm`), copies each range's
//!   partial tail, and copies the GDN/PLE checkpoint (plus DWarp ring when available).
//!
//! Scope: TP=1 and TP>1 (`full` on any TP topology; `lazy` when every rank owns the
//! exact same KV-head count so every rank's page table is identical), no lossless audit.
//! Every other combination falls back to the stock per-lane allocation with one notice;
//! when the pool is off, every hook is a no-op.

use super::*;
use super::admission::{bitwise_pf_grid, reuse_len_ok};

/// `Ok(Some(mode))` = may engage, `Ok(None)` = not asked, `Err((reason, why))` = fall
/// back with that notice (reason codes match `kv_vmm::fallback_reason`).
fn resolve_decision(
    asked: Option<crate::kv_vmm::Mode>,
    tp: bool,
    uniform_kv: bool,
    audit_on: bool,
    pool_bytes: Option<usize>,
) -> Result<Option<crate::kv_vmm::Mode>, (u64, &'static str)> {
    let Some(mode) = asked else { return Ok(None) };
    if audit_on {
        return Err((2, "the lossless auditor's shadow slot needs the stock allocation"));
    }
    if mode == crate::kv_vmm::Mode::Lazy && tp && !uniform_kv {
        return Err((1, "a lazy pool requires uniform KV-head shards across every TP rank \
                        (every rank's page table must be identical)"));
    }
    if mode == crate::kv_vmm::Mode::Lazy && pool_bytes.is_none() {
        return Err((2, "--kv-pool lazy requires --kv-pool-gb on this path"));
    }
    Ok(Some(mode))
}

/// `Some` = the pool may engage (construction can still fall back). Unsupported
/// combinations record the one-line notice here.
pub(super) fn kv_pool_resolve(gpu: &GpuModel, audit_on: bool) -> Option<crate::gpu::KvPoolRequest> {
    let tp = gpu.tp_world() > 1;
    let uniform_kv = gpu.kv_heads_uniform();
    if tp {
        crate::kv_vmm::note_tp_role();
        crate::kv_vmm::note_tp_shards(uniform_kv);
    }
    let asked = crate::kv_vmm::requested_mode();
    let pool_bytes = crate::kv_vmm::pool_bytes_from_opts();
    match resolve_decision(asked, tp, uniform_kv, audit_on, pool_bytes) {
        Ok(Some(mode)) => Some(crate::gpu::KvPoolRequest { mode, pool_bytes }),
        Ok(None) => None,
        Err((reason, why)) => {
            let name = if asked == Some(crate::kv_vmm::Mode::Lazy) { "lazy" } else { "full" };
            crate::kv_vmm::note_fallback_once(reason, &format!(
                "--kv-pool {name} asked on the Qwen4 path, but {why}: served with the \
                 standard per-lane KV allocation; /metrics velogb10_kv_vmm_fallback"));
            None
        }
    }
}

/// Below one QSA page of tokens there is nothing completely filled to alias, and
/// re-prefilling is cheaper than the fork bookkeeping.
pub(super) const FORK_MIN_REUSE: usize = 8192;

/// A resumable checkpoint on a lane that is still decoding.
#[derive(Clone)]
pub(super) struct ActiveFork {
    pub src: usize,
    pub reuse: usize,
    /// State slot holding the GDN/PLE checkpoint at `reuse`.
    pub gdn_slot: usize,
    pub kind: &'static str,
    pub images: Vec<ImageIdentity>,
}

/// Pure candidate pick: deepest reuse wins, ties prefer the stable prompt
/// checkpoint over a ring entry over the live frontier.
fn pick_fork_candidate(cands: Vec<ActiveFork>) -> Option<ActiveFork> {
    fn rank(kind: &str) -> usize {
        match kind {
            "fork-ckpt" => 2,
            "fork-ring" => 1,
            _ => 0,
        }
    }
    cands.into_iter()
        .filter(|c| c.reuse >= FORK_MIN_REUSE)
        .max_by_key(|c| (c.reuse, rank(c.kind)))
}

/// Compute the 16-aligned SealKV boundary below `reuse` (used by the write barrier).
pub(super) fn sealkv_aligned_below(reuse: usize) -> usize {
    if reuse <= crate::gpu::SEALKV_SINK_CAP {
        crate::gpu::SEALKV_SINK_CAP
    } else {
        crate::gpu::SEALKV_SINK_CAP
            + ((reuse - crate::gpu::SEALKV_SINK_CAP) & !(crate::gpu::SEALKV_BLK_TOKENS - 1))
    }
}

impl BatchScheduler {
    pub(super) fn kv_pool_lazy(&self) -> bool {
        self.gpu.kv_pool_lazy(&self.state)
    }

    /// Auxiliary (`>= max_batch`) GDN `s_state` slot indices owned by physical lane `phys`
    /// (`prompt_ckpt_slot + phys` and `ring_ckpt_slot + phys * ring_ckpt_k .. +ring_ckpt_k`).
    pub(super) fn slot_aux_gdn_indices(&self, phys: usize) -> Vec<usize> {
        if !self.prefix_cache || phys >= self.max_batch {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(1 + self.ring_ckpt_k);
        out.push(self.prompt_ckpt_slot + phys);
        let base = self.ring_ckpt_slot + phys * self.ring_ckpt_k;
        for j in 0..self.ring_ckpt_k {
            out.push(base + j);
        }
        out
    }

    /// Ensure auxiliary (`prompt_ckpt_slot` / `ring_ckpt_slot`) GDN `s_state` slot `aux_slot` has
    /// physical 2 MiB pages mapped in `KvPool`, evicting idle lanes into `PrefixPool` if needed.
    pub(super) fn kv_pool_ensure_aux_gdn(&mut self, keep: &[usize], aux_slot: usize) -> bool {
        if self.gpu.kv_pool_ensure_aux_gdn_slot(&self.state, aux_slot) {
            return true;
        }
        while self.kv_pool_evict_idle(keep, None) {
            if self.gpu.kv_pool_ensure_aux_gdn_slot(&self.state, aux_slot) {
                return true;
            }
        }
        false
    }

    /// Best `(slot, reuse)` the FREE slots already offer (ring/ckpt/live), respecting both
    /// `--prefix-grid-reuse` and `--numerics bitwise` grid rules identically to `admit()`.
    /// Used both as the bar an active-lane fork must clear and to predict the exact reuse
    /// length for the read-only admission gate.
    fn free_reuse_best_slot(&self, prompt: &[u32], req_imgs: &[ImageIdentity]) -> Option<(usize, usize)> {
        let bw = crate::numerics::numerics_bitwise();
        let bw_g = bitwise_pf_grid(self.prefill_chunk);
        let grid_reuse = crate::opts::var(crate::opt!("prefix-grid-reuse")).map_or(true, |v| v != "0");
        let mut best_ring: Option<(usize, usize)> = None;
        let mut best_exact: Option<(usize, usize)> = None;
        for &sl in &self.free_slots {
            let live = common_prefix_len(&self.slot_cache[sl], prompt);
            if !bw && live > 0 && live == self.slot_cache[sl].len() && live < prompt.len()
                && images_compatible(&self.slot_cache_images[sl], req_imgs, live)
            {
                if best_exact.map_or(true, |(_, b)| live > b) { best_exact = Some((sl, live)); }
            }
            let ckpt = common_prefix_len(&self.slot_ckpt_seq[sl], prompt);
            if !bw && ckpt > 0 && ckpt == self.slot_ckpt_seq[sl].len()
                && (ckpt < prompt.len() || (ckpt == prompt.len() && self.slot_ckpt_first_tok[sl].is_some()))
                && images_compatible(&self.slot_ckpt_images[sl], req_imgs, ckpt)
            {
                if best_exact.map_or(true, |(_, b)| ckpt > b) { best_exact = Some((sl, ckpt)); }
            }
            if live > 0 {
                for &rlen in &self.slot_ring_len[sl] {
                    if rlen > 0 && rlen <= live && rlen < prompt.len() && reuse_len_ok(bw, rlen, bw_g)
                        && images_compatible(&self.slot_cache_images[sl], req_imgs, rlen)
                    {
                        if best_ring.map_or(true, |(_, b)| rlen > b) { best_ring = Some((sl, rlen)); }
                    }
                }
            }
        }
        if grid_reuse {
            match (best_ring, best_exact) {
                (Some(r), Some(e))
                    if (e.1 > r.1
                        && (e.1 + 1 >= prompt.len()
                            || (self.slot_turn_compacted.get(e.0).copied().unwrap_or(false)
                                && e.1 == self.slot_cache[e.0].len())))
                        || (e.1 == r.1
                            && self.slot_turn_compacted.get(e.0).copied().unwrap_or(false)
                            && e.1 == self.slot_cache[e.0].len()) =>
                {
                    Some(e)
                }
                (Some(r), _) => Some(r),
                (None, e) => e,
            }
        } else {
            match (best_ring, best_exact) {
                (Some(r), Some(e)) => if e.1 >= r.1 { Some(e) } else { Some(r) },
                (Some(r), None) => Some(r),
                (None, e) => e,
            }
        }
    }

    /// The deepest checkpoint this request can fork from, if it beats every free slot's
    /// reuse. The source lane keeps decoding: its prefix pages are immutable.
    pub(super) fn active_fork_candidate(
        &self, req: &BatchRequest, req_imgs: &[ImageIdentity],
    ) -> Option<ActiveFork> {
        if !self.kv_pool_lazy() || !self.prefix_cache || req.prompt_logprobs
            || self.free_slots.is_empty() || req.prompt.len() <= FORK_MIN_REUSE
        {
            return None;
        }
        let bw = crate::numerics::numerics_bitwise();
        let bw_g = bitwise_pf_grid(self.prefill_chunk);
        let plen = req.prompt.len();
        let mut cands = Vec::new();
        for lane in self.lanes.iter().flatten() {
            if lane.tp_cancelled || (!self.tp_serving && lane.tx.is_closed()) {
                continue;
            }
            let src = lane.phys;
            let live_lcp = common_prefix_len(&self.slot_cache[src], &req.prompt);
            // Prompt checkpoint: the /btw shape — same prompt, new suffix,
            // while the original lane is still generating.
            // Under --numerics bitwise, only allow grid-aligned checkpoints.
            let ckpt_len = self.slot_ckpt_seq[src].len();
            if ckpt_len > 0 && ckpt_len < plen && reuse_len_ok(bw, ckpt_len, bw_g)
                && self.gpu.kv_pool_gdn_slot_mapped(&self.state, self.prompt_ckpt_slot + src)
                && common_prefix_len(&self.slot_ckpt_seq[src], &req.prompt) == ckpt_len
                && images_compatible(&self.slot_ckpt_images[src], req_imgs, ckpt_len)
            {
                cands.push(ActiveFork {
                    src, reuse: ckpt_len, gdn_slot: self.prompt_ckpt_slot + src,
                    kind: "fork-ckpt", images: self.slot_ckpt_images[src].clone(),
                });
            }
            // Live frontier: the new prompt extends the committed sequence verbatim.
            // Under --numerics bitwise, skip fork-live (decoded GDN state != prefill arithmetic).
            let live_len = self.slot_cache[src].len();
            if !bw && live_len > 0 && live_len < plen && live_lcp == live_len
                && self.gpu.kv_pool_gdn_slot_mapped(&self.state, src)
                && images_compatible(&self.slot_cache_images[src], req_imgs, live_len)
            {
                cands.push(ActiveFork {
                    src, reuse: live_len, gdn_slot: src,
                    kind: "fork-live", images: self.slot_cache_images[src].clone(),
                });
            }
            // Ring checkpoints inside the common prefix.
            if live_lcp > 0 {
                for (j, &rlen) in self.slot_ring_len[src].iter().enumerate() {
                    let gdn_slot = self.ring_ckpt_slot + src * self.ring_ckpt_k + j;
                    if rlen > 0 && rlen <= live_lcp && rlen < plen && reuse_len_ok(bw, rlen, bw_g)
                        && self.gpu.kv_pool_gdn_slot_mapped(&self.state, gdn_slot)
                        && images_compatible(&self.slot_cache_images[src], req_imgs, rlen)
                    {
                        cands.push(ActiveFork {
                            src, reuse: rlen,
                            gdn_slot,
                            kind: "fork-ring", images: self.slot_cache_images[src].clone(),
                        });
                    }
                }
            }
        }
        let cand = pick_fork_candidate(cands)?;
        let free_best = self.free_reuse_best_slot(&req.prompt, req_imgs).map_or(0, |(_, l)| l);
        (cand.reuse > free_best).then_some(cand)
    }

    /// Drop every record claiming slot `phys` holds a reusable prefix — its pages are
    /// gone or were wound back, and a later matcher must never resume from them.
    pub(super) fn kv_pool_invalidate_slot(&mut self, phys: usize) {
        self.turn_cancel_slot(phys);
        self.slot_cache[phys].clear();
        self.slot_ckpt_seq[phys].clear();
        self.slot_cache_images[phys].clear();
        self.slot_ckpt_images[phys].clear();
        self.slot_ckpt_first_tok[phys] = None;
        self.slot_ckpt_mtp_h[phys] = None;
        self.slot_ring_len[phys].fill(0);
        self.ring_cursor[phys] = 0;
        self.slot_dspark_len[phys] = 0;
        self.slot_mtp_primed_len[phys] = 0;
        self.slot_segs[phys].clear();
        self.slot_gen[phys] = 0;
        if let Some(df2) = self.df2.as_mut() {
            df2.invalidate_slot_ring(phys);
        }
        if self.dspark.as_ref().and_then(|d| d.ring_slot()) == Some(phys) {
            if let Some(d) = self.dspark.as_mut() {
                d.invalidate_ring();
            }
        }
    }

    /// Free one idle slot's pages (smallest high-water extent first, largest idle kept).
    /// The victim is archived into the PrefixPool before its pages drop.
    pub(super) fn kv_pool_evict_idle(&mut self, keep: &[usize], protect_id: Option<u64>) -> bool {
        if !self.kv_pool_lazy() {
            return false;
        }
        let floor = crate::gpu::kv_pool_geom::floor_extent(self.kv_stride);
        // Use high_water_rows (not mapped_rows) so slots whose mapped_rows was reset to 0 by
        // privatization or rollback still get evicted and can never leak pages past the floor.
        let high_water: Vec<usize> = (0..self.max_batch)
            .map(|s| self.gpu.kv_pool_high_water_rows(&self.state, s)).collect();
        // Busy = an active lane, the prefill cursor, or an explicit keep. Only slots
        // on the free list are idle candidates.
        let mut keep_mask = vec![true; self.max_batch];
        for &s in &self.free_slots {
            if s < self.max_batch && !keep.contains(&s) {
                keep_mask[s] = false;
            }
        }
        if let Some(c) = self.pf.as_ref() {
            if c.phys < self.max_batch {
                keep_mask[c.phys] = true;
            }
        }
        let (victim, deep) = if let Some(&v) = crate::gpu::kv_pool_geom::victim_order(&high_water, &keep_mask, floor).first() {
            (v, false)
        } else if let Some(&v) = crate::gpu::kv_pool_geom::deep_victim_order(&high_water, &keep_mask).first() {
            (v, true)
        } else {
            return false;
        };
        let rows = high_water[victim];
        let cached = self.slot_cache[victim].len();
        let t0 = std::time::Instant::now();
        // Snapshot BEFORE drop: archive reads the victim's mapped prefix (only when valid).
        if !self.slot_cache[victim].is_empty() {
            self.archive_slot_to_pool(victim, protect_id);
        }
        let res = if deep {
            self.gpu.kv_pool_truncate_zero(&mut self.state, victim)
        } else {
            self.gpu.kv_pool_truncate(&mut self.state, victim, 0)
        };
        if let Err(e) = res {
            crate::reprintln!("[kv-vmm] evict idle slot {victim} (deep={deep}): truncate failed ({e:#})");
            return false;
        }
        let aux_slots = self.slot_aux_gdn_indices(victim);
        if !aux_slots.is_empty() {
            self.gpu.kv_pool_drop_aux_gdn_slots(&self.state, &aux_slots);
        }
        // Invalidate only after the pages are back: a failed truncate keeps the record
        // and the extent accounted, instead of leaking them.
        self.kv_pool_invalidate_slot(victim);
        crate::kv_vmm::EVICTIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        crate::reprintln!(
            "[kv-vmm] pool full: {}evicted idle slot {victim} ({rows} rows high-water, {cached} \
             cached tokens offered to the prefix pool) in {:.2} s",
            if deep { "deep-" } else { "" },
            t0.elapsed().as_secs_f64());
        true
    }

    /// Map `phys` out to `rows`, evicting idle slots (never any slot in `keep`) while the
    /// pool is full. False = exhausted with nothing idle left.
    pub(super) fn kv_pool_room_keep(
        &mut self, phys: usize, rows: usize, keep: &[usize], protect_id: Option<u64>,
    ) -> bool {
        if !self.kv_pool_lazy() {
            return true;
        }
        loop {
            match self.gpu.kv_pool_ensure(&mut self.state, phys, rows) {
                Ok(()) => return true,
                Err(e) if crate::kv_vmm::is_exhausted(&e) => {
                    if !self.kv_pool_evict_idle(keep, protect_id) {
                        return false;
                    }
                }
                Err(e) => {
                    crate::reprintln!("[kv-vmm] ensure slot {phys} rows {rows} failed ({e:#})");
                    return false;
                }
            }
        }
    }

    /// Map `phys` out to `rows`, protecting only `phys` from eviction.
    pub(super) fn kv_pool_room(&mut self, phys: usize, rows: usize, protect_id: Option<u64>) -> bool {
        self.kv_pool_room_keep(phys, rows, &[phys], protect_id)
    }

    /// Privatize aliased pages past `(sealed_keep, qsa_keep)` on `phys`, pre-evicting idle
    /// slots (excluding `keep`) whenever the pool needs headroom for COW straddling-page refills.
    pub(super) fn kv_pool_privatize_with_room(
        &mut self, phys: usize, sealed_keep: usize, qsa_keep: usize,
        keep: &[usize], protect_id: Option<u64>,
    ) -> anyhow::Result<usize> {
        if !self.kv_pool_lazy() {
            return Ok(0);
        }
        loop {
            let cow_need = self.gpu.kv_pool_cow_pages_needed(&self.state, phys, sealed_keep, qsa_keep);
            let free = self.gpu.kv_pool_free_pages(&self.state).unwrap_or(usize::MAX);
            if cow_need <= free {
                break;
            }
            if !self.kv_pool_evict_idle(keep, protect_id) {
                anyhow::bail!(
                    "kv-vmm: pool exhausted for COW privatize (need {cow_need} pages, {free} free)");
            }
        }
        self.gpu.kv_pool_privatize_past_split(&mut self.state, phys, sealed_keep, qsa_keep)
    }

    /// Read-only simulation of `admission::pick_miss_slot`: returns the slot index that
    /// `pick_miss_slot` would claim next without mutating `self.free_slots`.
    fn peek_miss_slot(&self) -> Option<usize> {
        if !self.prefix_cache {
            return self.free_slots.last().copied();
        }
        if self.free_slots.is_empty() {
            return None;
        }
        self.free_slots.iter().copied()
            .filter(|&sl| self.slot_cache[sl].is_empty())
            .min()
            .or_else(|| self.free_slots.first().copied())
    }

    /// Read-only list of ALL evictable idle slots holding any mapped pages (`high_water > 0`,
    /// excluding `keep` and any in-flight prefill cursor), ordered ascending by `(high_water, slot)`
    /// — covering both Phase 1 (above-floor -> floor) and Phase 2 (deep-evict floor -> 0 rows).
    fn kv_pool_idle_victims(&self, keep: &[usize]) -> Vec<usize> {
        let pf_phys = self.pf.as_ref().map(|c| c.phys);
        let mut victims: Vec<(usize, usize)> = self.free_slots.iter()
            .copied()
            .filter(|&s| s < self.max_batch && !keep.contains(&s) && pf_phys != Some(s))
            .filter_map(|s| {
                let hw = self.gpu.kv_pool_high_water_rows(&self.state, s);
                (hw > 0).then_some((hw, s))
            })
            .collect();
        victims.sort_unstable();
        victims.into_iter().map(|(_, s)| s).collect()
    }

    /// Read-only best `PrefixPool` restore hit strictly deeper than `slot_reuse_best`,
    /// returning the target restore row extent (`plen.max(snap.sealkv_seal_end)`).
    fn prefix_pool_restore_rows(
        &self, req: &BatchRequest, req_imgs: &[ImageIdentity], slot_reuse_best: usize,
    ) -> Option<usize> {
        if !self.prefix_cache || req.prompt_logprobs || !self.prefix_pool.on() {
            return None;
        }
        let bw = crate::numerics::numerics_bitwise();
        let bw_g = bitwise_pf_grid(self.prefill_chunk);
        let plen_req = req.prompt.len();
        let mut best: Option<(usize, usize)> = None; // (reuse_len, sealkv_seal_end)
        for i in 0..self.prefix_pool.len() {
            if let Some(e) = self.prefix_pool.get(i) {
                let lcp = common_prefix_len(&e.toks, &req.prompt);
                if lcp <= slot_reuse_best {
                    continue;
                }
                let n = e.toks.len();
                let full_ok = !bw && lcp == n
                    && (n < plen_req || (n == plen_req && e.buf.first_tok.is_some() && req.logprobs.is_none()));
                if full_ok && images_compatible(&e.buf.imgs, req_imgs, n) {
                    if best.map_or(true, |(b, _)| n > b) {
                        best = Some((n, e.buf.snap.sealkv_seal_end));
                    }
                } else if !e.buf.snap.ring_snaps.is_empty() {
                    for rs in &e.buf.snap.ring_snaps {
                        let rlen = rs.pos_len;
                        if rlen > slot_reuse_best && rlen <= lcp && rlen < plen_req
                            && reuse_len_ok(bw, rlen, bw_g)
                            && images_compatible(&e.buf.imgs, req_imgs, rlen)
                        {
                            if best.map_or(true, |(b, _)| rlen > b) {
                                best = Some((rlen, e.buf.snap.sealkv_seal_end));
                            }
                        }
                    }
                }
            }
        }
        best.map(|(_, seal_end)| plen_req.max(seal_end))
    }

    /// Strictly read-only admission gate: returns `true` iff `req` can fit in the lazy KV pool
    /// (counting free pages PLUS every idle slot that `admit` is allowed to evict without
    /// touching running lanes). Mutates NOTHING — safe to run on the TP head before shipping
    /// `TpEvent::Admit` (evictions then execute identically on every rank inside `admit()`).
    /// A prompt that can never fit returns `true` so `admit()` finishes it `length` instead of
    /// stalling the queue head forever.
    pub(super) fn kv_pool_can_admit(&self, req: &BatchRequest) -> bool {
        let plen = req.prompt.len();
        if !self.kv_pool_lazy() {
            return true;
        }
        if !self.gpu.kv_pool_fits_alone(&self.state, plen) {
            return true;
        }
        if self.free_slots.is_empty() {
            return false;
        }
        let Some(free) = self.gpu.kv_pool_free_pages(&self.state) else { return true };
        let req_imgs = request_image_identities(req.image_embeds.as_ref(), &req.image_spans);
        let free_hit = if self.prefix_cache && !req.prompt_logprobs {
            self.free_reuse_best_slot(&req.prompt, &req_imgs)
        } else {
            None
        };
        let fork = self.active_fork_candidate(req, &req_imgs);
        let slot_reuse_best = free_hit.map_or(0, |(_, l)| l)
            .max(fork.as_ref().map_or(0, |f| f.reuse));
        let pool_rows = self.prefix_pool_restore_rows(req, &req_imgs, slot_reuse_best);

        let (needed, keep): (usize, Vec<usize>) = if let Some(restore_rows) = pool_rows {
            let Some(dst) = self.peek_miss_slot() else { return false };
            (self.gpu.kv_pool_slot_net_pages_needed(&self.state, dst, restore_rows, 0, 0), vec![dst])
        } else if let Some(ref f) = fork {
            let Some(dst) = self.peek_miss_slot() else { return false };
            let seal_end = self.gpu.sealkv_seal_end(&self.state, f.src);
            (
                self.gpu.kv_pool_fork_pages_needed(&self.state, f.src, dst, f.reuse, plen, seal_end),
                vec![dst, f.src],
            )
        } else if let Some((sl, reuse)) = free_hit {
            let aligned = sealkv_aligned_below(reuse);
            let sealed_keep = if self.gpu.sealkv_seal_end(&self.state, sl) >= aligned {
                aligned
            } else {
                reuse
            };
            (self.gpu.kv_pool_slot_net_pages_needed(&self.state, sl, plen, sealed_keep, reuse), vec![sl])
        } else {
            let Some(dst) = self.peek_miss_slot() else { return false };
            (self.gpu.kv_pool_slot_net_pages_needed(&self.state, dst, plen, 0, 0), vec![dst])
        };

        if free >= needed {
            return true;
        }
        let victims = self.kv_pool_idle_victims(&keep);
        let reclaimable = self.gpu.kv_pool_victims_pages_freed(&self.state, &victims);
        free.saturating_add(reclaimable) >= needed
    }

    /// Strictly read-only gate for a packed short-prompt batch (`k >= 2` cold prompts <= 511
    /// tokens): simulates the exact `k` slots `admit_packed_short_batch` claims and checks
    /// whether `free + reclaimable(remaining idle victims)` covers their combined net pages.
    pub(super) fn kv_pool_can_admit_packed(&self, batch: &[BatchRequest]) -> bool {
        if !self.kv_pool_lazy() || batch.is_empty() {
            return true;
        }
        if self.free_slots.len() < batch.len() {
            return false;
        }
        let Some(free) = self.gpu.kv_pool_free_pages(&self.state) else { return true };
        let mut sim_free = self.free_slots.clone();
        let mut claimed = Vec::with_capacity(batch.len());
        let mut needed = 0usize;
        for req in batch {
            let Some(s) = super::admission::pick_miss_slot(
                &mut sim_free, &self.slot_cache, self.prefix_cache,
            ) else {
                return false;
            };
            needed = needed.saturating_add(
                self.gpu.kv_pool_slot_net_pages_needed(&self.state, s, req.prompt.len(), 0, 0),
            );
            claimed.push(s);
        }
        if free >= needed {
            return true;
        }
        let victims = self.kv_pool_idle_victims(&claimed);
        let reclaimable = self.gpu.kv_pool_victims_pages_freed(&self.state, &victims);
        free.saturating_add(reclaimable) >= needed
    }

    /// Count/log a queue-head wait once per waiting request (EXL3 rule).
    pub(super) fn kv_pool_note_wait(&mut self, req: &BatchRequest) {
        let key = (req.received_at, req.prompt.len());
        if self.kv_pool_wait_key != Some(key) {
            self.kv_pool_wait_key = Some(key);
            crate::kv_vmm::WAITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            crate::reprintln!(
                "[kv-vmm] the shared KV pool is full; a {}-token request waits for a \
                 running lane to finish", req.prompt.len());
        }
    }

    /// Ensure every active lane's extent covers its next speculative round. If one or more
    /// lanes cannot grow, end ONE victim lane (`finish=length`, preferring the shortest
    /// failing lane with reclaimable pages above floor so the longest session survives),
    /// flush its deferred GDN journal & DF2 taps, publish KV metrics, and retry survivors.
    /// Returns the surviving lane count.
    pub(super) fn kv_pool_decode_sweep(&mut self, mut b: usize) -> usize {
        if !self.kv_pool_lazy() || b == 0 {
            return b;
        }
        let floor = crate::gpu::kv_pool_geom::floor_extent(self.kv_stride);
        loop {
            let mut dead: Vec<(usize, usize, usize)> = Vec::new(); // (lane_idx, phys, pos)
            for i in 0..b {
                let Some(l) = self.lanes[i].as_ref() else { continue };
                // Skip lanes already cancelling, at max_new (#70), or (TP=1 only) disconnected /
                // backlog-ended. Under TP, mirror keepalive never drains `rx`, so client cancels
                // arrive exclusively via `TpEvent::Cancel` -> `l.tp_cancelled`.
                if l.tp_cancelled || l.generated >= l.max_new
                    || (!self.tp_serving
                        && (l.tx.is_closed() || crate::server::stream_backlog_exceeded(l.tx.len())))
                {
                    continue;
                }
                let (phys, pos) = (l.phys, l.pos);
                let rows = pos + crate::gpu::MAX_VERIFY;
                if !self.kv_pool_room(phys, rows, None) {
                    dead.push((i, phys, pos));
                }
            }
            if dead.is_empty() {
                return b;
            }
            // Pick ONE victim: prefer the shortest failing lane that holds pages above floor
            // (so evicting it actually frees pool pages for surviving longer lanes); fall back
            // to the shortest failing lane overall.
            let victim_idx = dead.iter()
                .min_by_key(|&&(_, phys, pos)| {
                    let hw = self.gpu.kv_pool_high_water_rows(&self.state, phys);
                    (hw <= floor, hw == 0, pos)
                })
                .map(|&(i, _, _)| i)
                .unwrap();

            let lane = self.lanes[victim_idx].take().unwrap();
            crate::reprintln!(
                "[kv-vmm] slot {}: the shared KV pool is full and no idle lane can \
                 be evicted — request ended at position {} (finish=length)",
                lane.phys, lane.pos);
            crate::kv_vmm::LENGTH_ENDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // P0-5: flush deferred GDN journal before freeing/archiving the slot.
            self.gpu.flush_gdn_journal_slots(&mut self.state, &[lane.phys]);
            if lane.df2_primed && !lane.df2_stale {
                if let Some(df2) = self.df2.as_mut() {
                    self.gpu.record_df2_pack_and_wait_on(df2.stream_raw());
                    let _ = df2.flush_pending_slot(lane.phys);
                }
            }
            self.free_slots.push(lane.phys);
            let _ = lane.tx.send(TokEvent::Finish { reason: "length".to_string() });
            if let Some(d) = self.step_dump.as_mut() { d.job_end(); }

            // Compact the remaining active lanes.
            let mut write = 0usize;
            for i in 0..b {
                if let Some(l) = self.lanes[i].take() {
                    self.lanes[write] = Some(l);
                    write += 1;
                }
            }
            self.resident_dirty = true;
            b = write;
            self.publish_kv();
            if b == 0 {
                return 0;
            }
            // Loop: survivors retry with the victim's slot now idle and evictable.
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{pick_fork_candidate, resolve_decision, sealkv_aligned_below, ActiveFork, FORK_MIN_REUSE};
    use crate::kv_vmm::Mode;

    fn cand(reuse: usize, kind: &'static str) -> ActiveFork {
        ActiveFork { src: 0, reuse, gdn_slot: 0, kind, images: Vec::new() }
    }

    #[test]
    fn fork_candidate_pick() {
        assert!(pick_fork_candidate(vec![]).is_none());
        assert!(pick_fork_candidate(vec![cand(FORK_MIN_REUSE - 1, "fork-ckpt")]).is_none());
        let pick = pick_fork_candidate(vec![
            cand(100_000, "fork-ring"),
            cand(100_000, "fork-ckpt"),
            cand(50_000, "fork-live"),
        ]).unwrap();
        assert_eq!((pick.reuse, pick.kind), (100_000, "fork-ckpt"));
        let pick = pick_fork_candidate(vec![
            cand(100_000, "fork-ckpt"),
            cand(131_072, "fork-ring"),
        ]).unwrap();
        assert_eq!((pick.reuse, pick.kind), (131_072, "fork-ring"));
    }

    #[test]
    fn sealkv_aligned_below_boundaries() {
        assert_eq!(sealkv_aligned_below(0), 128);
        assert_eq!(sealkv_aligned_below(128), 128);
        assert_eq!(sealkv_aligned_below(129), 128);
        assert_eq!(sealkv_aligned_below(144), 144);
        assert_eq!(sealkv_aligned_below(145), 144);
        assert_eq!(sealkv_aligned_below(100_005), 100_000);
    }

    #[test]
    fn eligibility_matrix() {
        assert_eq!(resolve_decision(None, true, false, true, None), Ok(None));
        // TP=1: lazy with --kv-pool-gb and full without it both engage.
        assert_eq!(resolve_decision(Some(Mode::Lazy), false, true, false, Some(32 << 30)),
                   Ok(Some(Mode::Lazy)));
        assert_eq!(resolve_decision(Some(Mode::Full), false, true, false, None),
                   Ok(Some(Mode::Full)));
        // TP>1: full engages on ANY TP topology (even non-uniform KV shards like TP=3 [2,1,1]).
        assert_eq!(resolve_decision(Some(Mode::Full), true, true, false, None),
                   Ok(Some(Mode::Full)));
        assert_eq!(resolve_decision(Some(Mode::Full), true, false, false, None),
                   Ok(Some(Mode::Full)));
        // TP>1: lazy engages iff KV shards are uniform across every rank AND --kv-pool-gb is set.
        assert_eq!(resolve_decision(Some(Mode::Lazy), true, true, false, Some(16 << 30)),
                   Ok(Some(Mode::Lazy)));
        assert_eq!(resolve_decision(Some(Mode::Lazy), true, false, false, Some(16 << 30)).unwrap_err().0, 1);
        assert_eq!(resolve_decision(Some(Mode::Lazy), true, true, false, None).unwrap_err().0, 2);
        // Audit always refuses both modes.
        assert_eq!(resolve_decision(Some(Mode::Lazy), false, true, true, Some(1)).unwrap_err().0, 2);
        assert_eq!(resolve_decision(Some(Mode::Full), true, true, true, None).unwrap_err().0, 2);
        assert_eq!(resolve_decision(Some(Mode::Lazy), false, true, false, None).unwrap_err().0, 2);
    }

    #[test]
    fn kv_heads_uniform_qwen_topologies() {
        let mk_cfg = |tag: &str, nh: usize, nkv: usize, ne: usize, nk: usize, nv: usize| {
            let p = std::env::temp_dir().join(format!(
                "gb10_kv_pool_test_{tag}_{}.json", std::process::id()
            ));
            let json = format!(
                r#"{{"model_type":"qwen4_moe","num_attention_heads":{nh},"num_key_value_heads":{nkv},"num_experts":{ne},"linear_num_key_heads":{nk},"linear_num_value_heads":{nv},"num_hidden_layers":1}}"#
            );
            std::fs::write(&p, json).unwrap();
            let cfg = crate::qwen::Config::from_config_json(p.to_str().unwrap()).unwrap();
            let _ = std::fs::remove_file(&p);
            cfg
        };
        // Qwen4-35B-A3B: 16Q / 2KV, 16 GDN K-heads / 32 GDN V-heads (mixers sharded on TP).
        let cfg = mk_cfg("q4", 16, 2, 256, 16, 32);
        for w in [1, 2, 3, 4, 6, 8] {
            assert!(crate::gpu::kv_heads_uniform_for(&cfg, w, true),
                "Qwen4-35B (2 KV heads) must be uniform at TP={w}");
            let expected_kv = if w == 1 { 2 } else { 1 };
            assert_eq!(crate::gpu::tp_local_kv_heads_for(&cfg, w, true), expected_kv);
        }
        // Dense 27B with 24Q / 4KV and mixers sharded at TP=3 -> uneven [2, 1, 1] KV heads.
        let dense = mk_cfg("dense", 24, 4, 0, 16, 48);
        assert!(crate::gpu::kv_heads_uniform_for(&dense, 2, true));
        assert!(crate::gpu::kv_heads_uniform_for(&dense, 4, true));
        assert!(!crate::gpu::kv_heads_uniform_for(&dense, 3, true));
        // Without mixer sharding, dense replicates KV heads uniformly on every rank.
        assert!(crate::gpu::kv_heads_uniform_for(&dense, 3, false));
    }
}

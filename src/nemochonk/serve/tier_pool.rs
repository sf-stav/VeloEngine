//! `nemochonk::serve::tier_pool` — Tier-2 Host-RAM Offload (`ST-KV-029` / `HostKvStager`),
//! NVMe Spill (`ST-KV-018` / `--kv-spill`), `FrontierReplay` (`ST-PF-016`), `turn_compact`
//! (`ST-PF-019`), `--lane-reserve` (`ST-SERV-021`), Verbatim `first_tok` Replay (`ST-PF-025`),
//! `512`-Grid Checkpoints (`ST-KV-026`/`ST-PF-013`), and Packed Multi-Prompt Prefill Coalescing.

use super::hash_prefix_tokens;
use super::sched::{is_pool_full, vmm_compute_victims, vmm_prepare_local};
use crate::host_kv_stage::resolve_host_prefix_pool_bytes;
use crate::kv_spill::{NVME_READ_BPS, PREFILL_TPS};
use crate::moe_tier::slab::PinnedHostBuf;
use crate::nemochonk::config::{NemoChonkConfig, NemoChonkKvDtype};
use crate::nemochonk::dflash2::{Df2Lane, Df2Work, NemoChonkDFlash2};
use crate::nemochonk::gpu::weights::NemoChonkModelDev;
use crate::nemochonk::gpu::{dp, NemoChonkKernels};
use crate::nemochonk::model::{forward_trunk_prefill_chunk, forward_trunk_prefill_chunk_with_taps};
use crate::nemochonk::model::scratch::{NemoChonkScratch, DSA_PAGE_SIZE, PREFILL_CHUNK};
use crate::nemochonk::model::stage::{
    self, decode_host_spill_blob, encode_host_spill_blob, frontier_replay_gdp, new_nc_stage_ctx,
    offload_snapshot_to_host, restore_snapshot_from_host, HostSnapMeta, NcStageCtx, FRONTIER_CAP,
};
use crate::nemochonk::model::state::{vmm_ensure_rows, NemoChonkKvSnapshot, NemoChonkState};
use crate::nemochonk::tp::xport::NemoChonkXport;
use crate::nemochonk::tp::{TpCoordinator, TpOp};
use crate::prefix_pool::{hash_vl_tag, Entry, Pool, PFXPOOL2_MAX_DEPTH};
use anyhow::Result;
use cudarc::driver::CudaDevice;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const GRID_CKPT_STRIDE: usize = 512;
pub const COARSE_GRID_CKPT_STRIDE: usize = 4096;

/// Outcome of inspecting Tier-1/Tier-2/Spill/FrontierReplay caches at prefill start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RestoreOutcome {
    /// Exact full-prompt hit (`seq_len == prompt_ids.len()`) with `slot_h_final` + optional greedy `first_tok`.
    VerbatimFull { first_tok: Option<u32> },
    /// Prefix hit up to `cached` tokens (`< prompt_ids.len()`).
    Prefix(usize),
}

pub struct SpillTier {
    pub pol: crate::kv_spill::Policy,
    pub store: crate::kv_spill::Store,
    pub rank: usize,
    pub max_tokens: u64,
}

#[derive(Clone)]
pub struct TurnCompactJob {
    pub hint: Vec<u32>,
    pub posted_at: Instant,
    pub base: usize,
    pub pos: usize,
    pub started: bool,
}

pub struct TierMgr {
    /// End of the last user message in the prompt that is being read (token count).
    pub last_user_end: usize,
    /// New tokens a checkpoint inside a prompt has to bring (`link_step`), set next to `last_user_end`.
    pub link_step: usize,
    pub host_pool: Pool<(u64, u64, HostSnapMeta, Arc<PinnedHostBuf>)>,
    pub stager: Option<NcStageCtx>,
    pub spill: Option<SpillTier>,
    pub reserve_cfg: crate::lane_reserve::Cfg,
    pub reserve_st: crate::lane_reserve::State,
    pub slot_tokens: Vec<Vec<u32>>,
    pub slot_vl: Vec<u64>,
    pub slot_kv: Vec<NemoChonkKvDtype>,
    pub slot_released: Vec<Option<Instant>>,
    pub slot_normal_finish: Vec<bool>,
    pub frontier_slots: usize,
    pub turn_nt: crate::turn_resume::NtMode,
    pub turn_chunk: usize,
    pub turn_delay: Duration,
    pub turn_pending: Vec<Option<TurnCompactJob>>,
    pub pack_on: bool,
    pub pack_wait: bool,
    pub pack_wait_ms: u64,
    pub tail_ckpt_mode: u8,
    pub park_sent: bool,
    pub last_busy: Instant,
}

impl TierMgr {
    pub fn from_opts(
        cfg: &NemoChonkConfig,
        max_batch: usize,
        max_seq_len: usize,
        tp_world: usize,
        rank: usize,
        prefix_on: bool,
        gdp_hn: usize,
    ) -> Self {
        let host_cap = resolve_host_prefix_pool_bytes_from_opts(prefix_on, tp_world);
        if host_cap > 0 {
            crate::boot_report::notice(&format!(
                "nemochonk Tier-2 host prefix pool: {:.1} GiB (--prefix-pool-host-gb)",
                host_cap as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        }

        let spill = init_spill_from_opts(rank, max_seq_len as u64);

        let r_s = crate::opts::ranged(crate::opt!("lane-reserve"))
            .unwrap_or(0)
            .max(0) as u64;
        let p_s = crate::opts::ranged(crate::opt!("lane-reserve-patience"))
            .unwrap_or(150)
            .max(1) as u64;
        let sw_s = crate::opts::ranged(crate::opt!("lane-reserve-swap"))
            .unwrap_or(60)
            .max(0) as u64;
        let reserve_cfg = if r_s == 0 {
            crate::lane_reserve::Cfg::off()
        } else {
            crate::boot_report::notice(&format!(
                "nemochonk --lane-reserve R={r_s}s patience={p_s}s swap={sw_s}s active"
            ));
            crate::lane_reserve::Cfg::on(r_s, p_s, sw_s)
        };

        let nt_mode = crate::turn_resume::NtMode::parse(&crate::opts::choice(crate::opt!(
            "next-turn-prefill"
        )));
        let ask_turn = crate::opts::on(crate::opt!("turn-resume"))
            || nt_mode != crate::turn_resume::NtMode::Off;
        let (turn_nt, turn_chunk, turn_delay) = if ask_turn && prefix_on {
            let chunk = crate::opts::ranged(crate::opt!("next-turn-chunk"))
                .map(|v| v as usize)
                .unwrap_or(512)
                .clamp(16, PREFILL_CHUNK);
            let dms = crate::opts::ranged(crate::opt!("next-turn-delay-ms"))
                .map(|v| v as u64)
                .unwrap_or(150);
            crate::turn_resume::set_accepting(nt_mode == crate::turn_resume::NtMode::On);
            crate::boot_report::notice(&format!(
                "nemochonk --turn-resume / --next-turn-prefill {} ({chunk}-tok chunks, {dms}ms delay)",
                nt_mode.name()
            ));
            (nt_mode, chunk, Duration::from_millis(dms))
        } else {
            crate::turn_resume::set_accepting(false);
            (crate::turn_resume::NtMode::Off, 512, Duration::from_millis(150))
        };

        let pack_choice = crate::opts::var(crate::opt!("prefill-pack"))
            .unwrap_or_else(|_| "on".to_string())
            .to_ascii_lowercase();
        let pack_on = matches!(pack_choice.as_str(), "on" | "1" | "true");
        let wait_choice = crate::opts::var(crate::opt!("prefill-pack-wait"))
            .unwrap_or_else(|_| "off".to_string())
            .to_ascii_lowercase();
        let pack_wait = matches!(wait_choice.as_str(), "on" | "1" | "true");
        let pack_wait_ms = crate::opts::var(crate::opt!("prefill-pack-wait-ms"))
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(3)
            .min(1000);

        let tail_ckpt_mode = crate::opts::var(crate::opt!("prefix-tail-ckpt"))
            .ok()
            .and_then(|s| s.trim().parse::<u8>().ok())
            .unwrap_or(1);

        let frontier_slots = stage::FrontierReplaySlot::resolve_slots(cfg, tp_world, max_batch, gdp_hn);
        if frontier_slots > 0 {
            crate::boot_report::notice(&format!(
                "nemochonk FrontierReplay ON: up to {frontier_slots} lazy slot(s), cap={FRONTIER_CAP}"
            ));
        }

        Self {
            last_user_end: 0,
            link_step: 0,
            host_pool: Pool::new(host_cap),
            stager: None,
            spill,
            reserve_cfg,
            reserve_st: crate::lane_reserve::State::new(),
            slot_tokens: vec![Vec::new(); max_batch],
            slot_vl: vec![0; max_batch],
            slot_kv: vec![NemoChonkKvDtype::Fp8; max_batch],
            slot_released: vec![None; max_batch],
            slot_normal_finish: vec![false; max_batch],
            frontier_slots,
            turn_nt,
            turn_chunk,
            turn_delay,
            turn_pending: vec![None; max_batch],
            pack_on,
            pack_wait,
            pack_wait_ms,
            tail_ckpt_mode,
            park_sent: false,
            last_busy: Instant::now(),
        }
    }

    pub fn ensure_slot_vecs(&mut self, slot_idx: usize) {
        if slot_idx >= self.slot_tokens.len() {
            let new_len = slot_idx + 1;
            self.slot_tokens.resize_with(new_len, Vec::new);
            self.slot_vl.resize(new_len, 0);
            self.slot_kv.resize(new_len, NemoChonkKvDtype::Fp8);
            self.slot_released.resize(new_len, None);
            self.slot_normal_finish.resize(new_len, false);
            self.turn_pending.resize_with(new_len, || None);
        }
    }

    pub fn record_release(&mut self, slot_idx: usize, normal_finish: bool, toks: &[u32], vl: u64, kv: NemoChonkKvDtype) {
        self.ensure_slot_vecs(slot_idx);
        self.slot_tokens[slot_idx].clear();
        self.slot_tokens[slot_idx].extend_from_slice(toks);
        self.slot_vl[slot_idx] = vl;
        self.slot_kv[slot_idx] = kv;
        self.slot_released[slot_idx] = Some(Instant::now());
        self.slot_normal_finish[slot_idx] = normal_finish && !toks.is_empty();
    }

    pub fn ensure_frontier_for_slot(
        &mut self,
        dev: &Arc<CudaDevice>,
        slots: &mut [NemoChonkState],
        tp_coord: &mut Option<TpCoordinator>,
        slot_idx: usize,
    ) -> Result<()> {
        if self.frontier_slots == 0 || slot_idx >= self.frontier_slots || slot_idx >= slots.len() {
            return Ok(());
        }
        if slots[slot_idx].frontier.is_none() {
            let st = &slots[slot_idx];
            if !matches!(stage::FrontierReplaySlot::mode_str(), "on" | "1" | "true")
                && !crate::memwatch::is_integrated_uma()
            {
                let need = stage::FrontierReplaySlot::approx_bytes(st.num_gdp, st.gdp_hn)
                    .saturating_add(3u64 << 30);
                if let Some(free) = crate::memwatch::device_available_bytes() {
                    if free < need {
                        crate::drprintln!(
                            "[nemochonk-fr] skipping lazy frontier slot={slot_idx}: free VRAM {:.2} GiB < {:.2} GiB needed",
                            free as f64 / (1024.0 * 1024.0 * 1024.0),
                            need as f64 / (1024.0 * 1024.0 * 1024.0),
                        );
                        return Ok(());
                    }
                }
            }
            if let Some(c) = tp_coord.as_mut() {
                c.broadcast(&TpOp::EnsureFrontier { slot_idx })?;
            }
            let st = &mut slots[slot_idx];
            match stage::FrontierReplaySlot::alloc(dev, st.num_gdp, st.gdp_hn) {
                Ok(fr) => st.frontier = Some(fr),
                Err(e) if tp_coord.is_none() => {
                    crate::rprintln!(
                        "[nemochonk-fr] lazy alloc slot={slot_idx} failed ({e}); continuing without FrontierReplay"
                    );
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    pub fn ensure_stager(&mut self, dev: &Arc<CudaDevice>) -> Result<&mut NcStageCtx> {
        if self.stager.is_none() {
            self.stager = Some(new_nc_stage_ctx(dev)?);
        }
        Ok(self.stager.as_mut().unwrap())
    }

    /// Offload evicted Tier-1 `prefix_pool` leaf entries to Tier-2 Host RAM / `--kv-spill` NVMe.
    pub fn handle_tier1_evictions(
        &mut self,
        dev: &Arc<CudaDevice>,
        k: &NemoChonkKernels,
        tp_coord: &mut Option<TpCoordinator>,
        evicted: Vec<Entry<(u64, u64, NemoChonkKvSnapshot)>>,
    ) {
        if evicted.is_empty() {
            return;
        }
        for e in evicted {
            let (key, vl_digest, snap) = e.buf;
            let tokens_n = e.toks.len();
            if self.host_pool.on() && e.parent.is_none() && (snap.byte_cost as u64) <= self.host_pool.cap_bytes() {
                let res = (|| -> Result<()> {
                    if let Some(c) = tp_coord.as_mut() {
                        c.broadcast(&TpOp::HostOffloadPrefix { key, vl_digest })?;
                    }
                    let st = self.ensure_stager(dev)?;
                    let (meta, slab) =
                        offload_snapshot_to_host(dev, k, st, &snap, vl_digest, key)?;
                    let bc = meta.total_payload_bytes as u64;
                    let host_evicted = self.host_pool.insert_marked_matching(
                        e.toks.clone(),
                        bc.max(1),
                        (key, vl_digest, meta, slab),
                        e.marks.clone(),
                        None,
                        Vec::new(),
                        |&(_, v, _, _)| v == vl_digest,
                    ).1;
                    for he in host_evicted {
                        if let Some(c) = tp_coord.as_mut() {
                            c.broadcast(&TpOp::HostEvictPrefix { key: he.buf.0 })?;
                        }
                        self.maybe_write_spill(dev, k, &he.toks, &he.buf.2, &he.buf.3);
                    }
                    Ok(())
                })();
                if let Err(err) = res {
                    crate::dreprintln!("[nemochonk-host-kv] offload failed: {err:#}");
                }
            } else if e.parent.is_none() && tokens_n >= 512 && self.spill.is_some() {
                if let Ok(st) = self.ensure_stager(dev) {
                    if let Ok((meta, slab)) = offload_snapshot_to_host(dev, k, st, &snap, vl_digest, key) {
                        self.maybe_write_spill(dev, k, &e.toks, &meta, &slab);
                    }
                }
            }
            if let Some(c) = tp_coord.as_mut() {
                let _ = c.broadcast(&TpOp::EvictPrefix { key });
            }
            drop(snap);
        }
    }

    fn maybe_write_spill(
        &mut self,
        _dev: &Arc<CudaDevice>,
        _k: &NemoChonkKernels,
        toks: &[u32],
        meta: &HostSnapMeta,
        slab: &Arc<PinnedHostBuf>,
    ) {
        let Some(ref mut sp) = self.spill else {
            return;
        };
        if toks.len() < 512 || meta.row_start != 0 || toks.len() as u64 > sp.max_tokens {
            return;
        }
        let conv = crate::kv_spill::conv_key(toks);
        let Ok(blob) = encode_host_spill_blob(meta, slab) else {
            return;
        };
        let b_len = blob.len() as u64;
        if !sp.pol.would_admit(conv, b_len, toks.len() as u64) {
            return;
        }
        let evicted_keys = sp.pol.put(conv, b_len, toks.len() as u64);
        for ek in evicted_keys {
            sp.store.remove(ek, sp.rank);
        }
        let _ = sp.store.put(conv, sp.rank, toks.len() as u64, &blob);
    }

    /// Promote a matching Tier-2 host entry back into GPU Tier-1 `prefix_pool`.
    /// Evict up to `target_bytes` LRU entries from Tier-1 `prefix_pool`, offloading or dropping
    /// cleanly across TP ranks and trimming CUDA UMA slabs.
    pub(super) fn evict_prefix_pool_bytes(
        &mut self,
        dev: &Arc<CudaDevice>,
        k: &NemoChonkKernels,
        prefix_pool: &mut Pool<(u64, u64, NemoChonkKvSnapshot)>,
        tp_coord: &mut Option<TpCoordinator>,
        target_bytes: u64,
    ) {
        if prefix_pool.is_empty() || target_bytes == 0 {
            return;
        }
        let evicted = prefix_pool.evict_for_pressure(target_bytes);
        if !evicted.is_empty() {
            let n_ev = evicted.len() as u64;
            let _ = k.sync();
            self.handle_tier1_evictions(dev, k, tp_coord, evicted);
            crate::uma_mem::trim(dev);
            crate::metrics::pfx_pool_evict(n_ev);
            crate::metrics::pfx_pool_state(
                prefix_pool.cap_bytes(),
                prefix_pool.bytes(),
                prefix_pool.len() as u64,
            );
        }
    }

    /// Reclaim UMA and discrete-VRAM headroom (keeping `extra_reserve` above `--mem-watchdog-gb`
    /// margin) by evicting Tier-1 LRU families and Tier-2 UMA host slabs.
    pub(super) fn reclaim_prefix_headroom(
        &mut self,
        dev: &Arc<CudaDevice>,
        k: &NemoChonkKernels,
        prefix_pool: &mut Pool<(u64, u64, NemoChonkKvSnapshot)>,
        tp_coord: &mut Option<TpCoordinator>,
        extra_reserve: u64,
    ) {
        let deficit = crate::prefix_pool::uma_pressure_deficit_live_with_extra(extra_reserve)
            .max(crate::prefix_pool::discrete_vram_pressure_deficit_live(extra_reserve));
        if deficit == 0 {
            return;
        }
        self.evict_prefix_pool_bytes(dev, k, prefix_pool, tp_coord, deficit);
        if crate::memwatch::is_integrated_uma() && self.host_pool.on() && !self.host_pool.is_empty() {
            let rem = crate::prefix_pool::uma_pressure_deficit_live_with_extra(extra_reserve);
            if rem > 0 {
                let hev = self.host_pool.evict_for_pressure(rem);
                if !hev.is_empty() {
                    for he in hev {
                        if let Some(c) = tp_coord.as_mut() {
                            let _ = c.broadcast(&TpOp::HostEvictPrefix { key: he.buf.0 });
                        }
                    }
                    crate::uma_mem::trim(dev);
                }
            }
        }
    }

    /// Estimate snapshot byte size, evict pressure & displaced entries *before* allocation, guard
    /// UMA/VRAM headroom on head + every TP worker, and insert atomically. `must_keep`: a later turn starts
    /// exactly here, so the snapshot is made even when a slightly shorter one exists.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn capture_prefix_snapshot(
        &mut self,
        dev: &Arc<CudaDevice>,
        k: &NemoChonkKernels,
        slots: &[NemoChonkState],
        df2_bundle: Option<&(NemoChonkDFlash2, Df2Work, Vec<Option<Df2Lane>>)>,
        prefix_pool: &mut Pool<(u64, u64, NemoChonkKvSnapshot)>,
        tp_coord: &mut Option<TpCoordinator>,
        slot_idx: usize,
        toks: &[u32],
        vl_digest: u64,
        include_h: bool,
        first_tok: Option<u32>,
        must_keep: bool,
    ) {
        if !prefix_pool.on()
            || toks.len() < 64
            || toks.len() > super::PREFIX_CACHE_MAX_TOKENS
            || slot_idx >= slots.len()
        {
            return;
        }
        let kvd = slots[slot_idx].kv_dtype;
        if slots[slot_idx].seq_len != toks.len()
            || prefix_pool.contains_matching(toks, |&(_, dig, ref ps)| {
                dig == vl_digest && ps.kv_dtype == kvd && (!include_h || ps.slot_h_final.is_some())
            })
        {
            crate::metrics::pfx_pool_skip();
            return;
        }
        let t0 = Instant::now();
        // With and without the final hidden row are two entries: they need two keys, or the peers keep one copy.
        let key = hash_prefix_tokens(toks) ^ vl_digest ^ if include_h { 0x9E37_79B9_7F4A_7C15 } else { 0 };
        let find_parent = |pool: &Pool<(u64, u64, NemoChonkKvSnapshot)>| -> Option<(u64, usize)> {
            // One level more for the end-of-prompt entry: one row on top of the entry at `p_len - 1`, not a second full copy.
            pool.best_parent_by_prefix(toks, PFXPOOL2_MAX_DEPTH + usize::from(include_h), |&(_, dig, ref ps)| {
                dig == vl_digest && ps.kv_dtype == kvd
            })
            .and_then(|(pi, plen)| (plen >= 64 && plen < toks.len()).then(|| (pool.get(pi).unwrap().id, plen)))
        };
        let mut parent_cand = find_parent(prefix_pool);
        let mut row_start = parent_cand.map_or(0, |(_, r)| r);
        let mut keep_parent = parent_cand.map(|(pid, _)| pid);

        let est_for = |rs: usize| -> u64 {
            slots[slot_idx].estimate_snapshot_bytes(rs, include_h)
                + df2_bundle
                    .and_then(|(d, _, dfl)| {
                        dfl.get(slot_idx)
                            .and_then(|x| x.as_ref())
                            .map(|dl| d.estimate_snapshot_bytes(dl, rs))
                    })
                    .unwrap_or(0)
        };
        let mut est_bytes = est_for(row_start);
        if est_for(0) > prefix_pool.cap_bytes() {
            // Can never fit: do not evict or age the other entries for it.
            crate::metrics::pfx_pool_refused();
            return;
        }
        // Past the depth limit every grid entry holds all rows from the same parent on, nearly a full copy.
        // Keep the newest one that fits, and the one at the end of the last user message: the next user turn
        // starts there when the template drops the thinking of the steps in between.
        let at_limit = keep_parent
            .and_then(|pid| prefix_pool.index_of(pid))
            .and_then(|i| prefix_pool.get(i))
            .is_some_and(|p| p.depth + 1 >= PFXPOOL2_MAX_DEPTH);
        // The chain has few levels. Spread them over the whole prompt: links close together at its start would leave
        // one full copy per later checkpoint, and nothing between the start and the end to come back to.
        if !include_h && !must_keep && !at_limit && toks.len() - row_start < self.link_step {
            crate::metrics::pfx_pool_skip();
            return;
        }
        if !include_h && at_limit {
            let user_end = self.last_user_end;
            let pool: &Pool<(u64, u64, NemoChonkKvSnapshot)> = prefix_pool;
            let all = || (0..pool.len()).filter_map(move |i| pool.get(i));
            // The full copies this conversation has now: every prefix of it beyond the shared parent.
            let own: Vec<usize> = (0..pool.len())
                .filter(|&i| {
                    pool.get(i).is_some_and(|e| {
                        let n = e.toks.len();
                        n > row_start
                            && n < toks.len()
                            && e.buf.1 == vl_digest
                            && e.buf.2.kv_dtype == kvd
                            && toks[..n] == e.toks[..]
                    })
                })
                .collect();
            let have = own.iter().filter_map(|&i| pool.get(i)).map(|e| e.toks.len()).max();
            if !must_keep && have.is_some_and(|n| toks.len() - n < full_copy_step(toks.len())) {
                crate::metrics::pfx_pool_skip();
                return;
            }
            let mut old: Vec<u64> = own
                .iter()
                .filter_map(|&i| pool.get(i))
                .filter(|e| {
                    let n = e.toks.len();
                    e.parent == keep_parent
                        && n != user_end
                        && n + 1 != user_end
                        && !all().any(|c| c.parent == Some(e.id) && c.toks.len() == user_end)
                })
                .map(|e| e.id)
                .collect();
            // The newest copy from before the last user message is where an edited last message starts again.
            // It stays while that leaves a quarter of the pool free.
            let before_user = old
                .iter()
                .filter_map(|&id| pool.index_of(id).and_then(|i| pool.get(i)))
                .filter(|e| e.toks.len() < user_end)
                .max_by_key(|e| e.toks.len())
                .map(|e| e.id);
            if let Some(spare) = before_user {
                let rest: Vec<u64> = old.iter().copied().filter(|&id| id != spare).collect();
                let after = pool.bytes_without(&rest).saturating_add(est_bytes);
                // as `reclaim_prefix_headroom` asks below, or keeping it would push another conversation out
                let room = est_bytes.saturating_add(2 << 30);
                let roomy = crate::prefix_pool::uma_pressure_deficit_live_with_extra(room) == 0
                    && crate::prefix_pool::discrete_vram_pressure_deficit_live(room) == 0;
                if roomy && after <= pool.cap_bytes() / 4 * 3 {
                    old = rest;
                }
            }
            // Decide before anything is removed: the next turn needs the last copy that fitted.
            if !prefix_pool.would_fit(est_bytes, toks.len(), keep_parent, &old) {
                // This refuses too and only charges the rent, which must not fall on our own copies.
                let _ = prefix_pool.make_room_keeping(est_bytes, toks.len(), keep_parent);
                for &i in &own {
                    prefix_pool.touch(i);
                }
                crate::metrics::pfx_pool_refused();
                return;
            }
            let shared: u64 = keep_parent
                .and_then(|pid| prefix_pool.index_of(pid))
                .map_or(Vec::new(), |i| prefix_pool.chain(i))
                .into_iter()
                .filter_map(|id| prefix_pool.index_of(id).and_then(|i| prefix_pool.get(i)).map(|e| e.bytes))
                .sum();
            if copy_memory_short(dev, est_bytes, prefix_pool.bytes().saturating_sub(shared)) {
                crate::metrics::pfx_pool_refused();
                return;
            }
            let mut gone = Vec::new();
            for id in old {
                gone.extend(prefix_pool.remove_id(id));
            }
            if !gone.is_empty() {
                let _ = k.sync();
                self.handle_tier1_evictions(dev, k, tp_coord, gone);
                crate::uma_mem::trim(dev);
            }
        }

        self.reclaim_prefix_headroom(dev, k, prefix_pool, tp_coord, est_bytes.max(2u64 << 30));
        if keep_parent.is_some_and(|pid| prefix_pool.index_of(pid).is_none()) {
            parent_cand = find_parent(prefix_pool);
            row_start = parent_cand.map_or(0, |(_, r)| r);
            keep_parent = parent_cand.map(|(pid, _)| pid);
            est_bytes = est_for(row_start);
        }

        let Some(mut evicted) = prefix_pool.make_room_keeping(est_bytes, toks.len(), keep_parent) else {
            crate::metrics::pfx_pool_refused();
            return;
        };
        while prefix_pool.len() >= super::PREFIX_CACHE_MAX_ENTRIES {
            let popped = prefix_pool.pop_lru_keeping(keep_parent);
            if popped.is_empty() {
                break;
            }
            evicted.extend(popped);
        }
        let n_ev = evicted.len() as u64;
        if !evicted.is_empty() {
            let _ = k.sync();
            self.handle_tier1_evictions(dev, k, tp_coord, evicted);
            crate::uma_mem::trim(dev);
        }

        if copy_memory_short(dev, est_bytes, 0) {
            crate::metrics::pfx_pool_refused();
            if n_ev > 0 {
                crate::metrics::pfx_pool_evict(n_ev);
                crate::metrics::pfx_pool_state(
                    prefix_pool.cap_bytes(),
                    prefix_pool.bytes(),
                    prefix_pool.len() as u64,
                );
            }
            return;
        }

        let mut snap = match slots[slot_idx].save_snapshot_from(dev, k, row_start) {
            Ok(s) => s,
            Err(e) => {
                crate::uma_mem::trim(dev);
                crate::metrics::pfx_pool_refused();
                crate::rprintln!(
                    "[nemochonk-prefix] save_snapshot_from(slot={slot_idx}, len={}, row_start={row_start}) failed: {e}",
                    toks.len()
                );
                let relief = (prefix_pool.bytes() / 4).max(2u64 << 30);
                self.evict_prefix_pool_bytes(dev, k, prefix_pool, tp_coord, relief);
                return;
            }
        };
        if include_h {
            if let Err(e) = stage::attach_snapshot_first_tok_h(dev, k, &slots[slot_idx], &mut snap, first_tok) {
                crate::dreprintln!("[nemochonk-prefix] attach h_final failed: {e:#}");
            }
        }
        if let Some((d, _, dfl)) = df2_bundle {
            if let Some(Some(dl)) = dfl.get(slot_idx) {
                match d.save_snapshot_from(k, dl, row_start) {
                    Ok(ds) => {
                        let _ = k.sync();
                        snap.byte_cost += ds.byte_cost;
                        snap.df2 = Some(ds);
                    }
                    Err(e) => {
                        drop(snap);
                        crate::uma_mem::trim(dev);
                        crate::metrics::pfx_pool_refused();
                        crate::rprintln!(
                            "[nemochonk-prefix] df2 save_snapshot_from(slot={slot_idx}, len={}) failed: {e}",
                            toks.len()
                        );
                        let relief = (prefix_pool.bytes() / 4).max(2u64 << 30);
                        self.evict_prefix_pool_bytes(dev, k, prefix_pool, tp_coord, relief);
                        return;
                    }
                }
            }
        }
        let sbytes = snap.byte_cost as u64;
        if prefix_pool.bytes().saturating_add(sbytes) > prefix_pool.cap_bytes() {
            let Some(extra_ev) = prefix_pool.make_room_keeping(sbytes, toks.len(), keep_parent) else {
                drop(snap);
                crate::uma_mem::trim(dev);
                crate::metrics::pfx_pool_refused();
                return;
            };
            if !extra_ev.is_empty() {
                let _ = k.sync();
                self.handle_tier1_evictions(dev, k, tp_coord, extra_ev);
            }
        }

        if let Some(c) = tp_coord.as_mut() {
            match c.broadcast_agree(&TpOp::SavePrefix {
                slot_idx,
                key,
                row_start,
                include_h,
                first_tok,
            }) {
                Ok(true) => {}
                Ok(false) => {
                    drop(snap);
                    let _ = c.broadcast(&TpOp::EvictPrefix { key });
                    crate::uma_mem::trim(dev);
                    crate::metrics::pfx_pool_refused();
                    return;
                }
                Err(e) => {
                    drop(snap);
                    crate::uma_mem::trim(dev);
                    crate::metrics::pfx_pool_refused();
                    crate::boot_report::warn(&format!("nemochonk TP SavePrefix broadcast failed: {e:#}"));
                    return;
                }
            }
        }

        let _ = prefix_pool.insert_marked_matching(
            toks.to_vec(),
            sbytes,
            (key, vl_digest, snap),
            Vec::new(),
            parent_cand,
            vec![(toks.len(), key)],
            |&(_, dig, ref ps)| {
                dig == vl_digest
                    && ps.kv_dtype == kvd
                    && (!include_h || ps.slot_h_final.is_some())
            },
        );
        if n_ev > 0 {
            crate::metrics::pfx_pool_evict(n_ev);
        }
        crate::metrics::pfx_pool_capture(t0.elapsed().as_micros() as u64);
        crate::metrics::pfx_pool_state(
            prefix_pool.cap_bytes(),
            prefix_pool.bytes(),
            prefix_pool.len() as u64,
        );
    }

    pub fn promote_host_hit_to_gpu(
        &mut self,
        dev: &Arc<CudaDevice>,
        k: &NemoChonkKernels,
        tp_coord: &mut Option<TpCoordinator>,
        prefix_pool: &mut Pool<(u64, u64, NemoChonkKvSnapshot)>,
        prompt: &[u32],
        max_match: usize,
        vl_digest: u64,
        kv_dtype: NemoChonkKvDtype,
    ) -> Result<()> {
        if !self.host_pool.on() || self.host_pool.is_empty() {
            return Ok(());
        }
        let Some((hi, h_n)) = self.host_pool.lookup_matching(prompt, max_match, |&(_, vd, ref m, _)| {
            vd == vl_digest && m.seq_len > 0 && kv_dtype_matches(m.kv_dtype_code, kv_dtype)
        }) else {
            return Ok(());
        };
        // Only promote if Tier-2 beats Tier-1's best match.
        let tier1_best = prefix_pool
            .lookup_matching(prompt, max_match, |&(_, vd, ref s)| vd == vl_digest && s.kv_dtype == kv_dtype)
            .map_or(0, |(_, n)| n);
        if h_n <= tier1_best {
            return Ok(());
        }
        let (h_toks, h_marks, key, meta, slab): (
            Vec<u32>,
            Vec<usize>,
            u64,
            HostSnapMeta,
            Arc<PinnedHostBuf>,
        ) = {
            let e = self.host_pool.get(hi).expect("host hit");
            (e.toks.clone(), e.marks.clone(), e.buf.0, e.buf.2.clone(), Arc::clone(&e.buf.3))
        };
        self.host_pool.touch(hi);
        if let Some(c) = tp_coord.as_mut() {
            c.broadcast(&TpOp::HostRestoreToGpu { key })?;
        }
        let st = self.ensure_stager(dev)?;
        let snap = restore_snapshot_from_host(dev, k, st, &meta, &slab)?;
        let bc = snap.byte_cost as u64;
        if let Some(ev) = prefix_pool.make_room(bc, h_toks.len()) {
            self.handle_tier1_evictions(dev, k, tp_coord, ev);
        }
        let evicted = prefix_pool
            .insert_marked_matching(
                h_toks,
                bc,
                (key, vl_digest, snap),
                h_marks,
                None,
                Vec::new(),
                |&(_, vd, ref s)| vd == vl_digest && s.kv_dtype == kv_dtype,
            )
            .1;
        if !evicted.is_empty() {
            self.handle_tier1_evictions(dev, k, tp_coord, evicted);
        }
        Ok(())
    }

    /// Try restoring from `--kv-spill` if exact prompt prefix `[0..n)` is stored and beats re-prefill.
    pub fn try_spill_restore_into_slot(
        &mut self,
        dev: &Arc<CudaDevice>,
        k: &NemoChonkKernels,
        slots: &mut [NemoChonkState],
        vmm_pool: Option<&crate::kv_vmm::planes::PlanePool>,
        df2_bundle: &mut Option<(NemoChonkDFlash2, Df2Work, Vec<Option<Df2Lane>>)>,
        slot_idx: usize,
        prompt: &[u32],
        vl_digest: u64,
        kv_dtype: NemoChonkKvDtype,
        tp_coord: &mut Option<TpCoordinator>,
    ) -> Result<Option<RestoreOutcome>> {
        let Some(ref mut sp) = self.spill else {
            return Ok(None);
        };
        if tp_coord.is_some() {
            return Ok(None);
        }
        let Some((conv, match_len)) = sp.pol.lookup(prompt, NVME_READ_BPS, PREFILL_TPS) else {
            return Ok(None);
        };
        if match_len == 0 || match_len > prompt.len() {
            return Ok(None);
        }
        if sp.store.is_pending(conv) {
            let budget = sp
                .pol
                .wait_budget_secs(match_len as u64 * 8192, match_len as u64, NVME_READ_BPS, PREFILL_TPS);
            if budget > 0.0 {
                let _ = sp.store.await_durable(conv, budget);
            }
        }
        let Ok((_toks, blob)) = sp.store.get(conv, sp.rank) else {
            return Ok(None);
        };
        let (meta, slab) = match decode_host_spill_blob(dev, &blob) {
            Ok(x) => x,
            Err(_) => {
                sp.pol.remove(conv);
                return Ok(None);
            }
        };
        if meta.vl_digest != vl_digest || !kv_dtype_matches(meta.kv_dtype_code, kv_dtype) || meta.seq_len > prompt.len() {
            return Ok(None);
        }
        let target_seq = meta.seq_len;
        if let Some(pool) = vmm_pool {
            let hw = slots[slot_idx].helix_world;
            pool.ensure(slot_idx, vmm_ensure_rows(target_seq, hw))?;
        }
        let st = self.ensure_stager(dev)?;
        let snap = restore_snapshot_from_host(dev, k, st, &meta, &slab)?;
        slots[slot_idx].restore_snapshot_slice(k, &snap, 0, target_seq, true)?;
        stage::restore_snapshot_h_final(k, &slots[slot_idx], &snap)?;
        if let (Some((d, _, dfl)), Some(ref ds)) = (df2_bundle.as_mut(), snap.df2.as_ref()) {
            let dl = d.ensure_slot(dfl, slot_idx, slots[slot_idx].max_seq)?;
            d.restore_snapshot_slice(k, dl, ds, 0, target_seq, true)?;
        }
        k.sync()?;
        if target_seq == prompt.len() && snap.slot_h_final.is_some() {
            Ok(Some(RestoreOutcome::VerbatimFull {
                first_tok: snap.first_tok,
            }))
        } else if target_seq < prompt.len() {
            Ok(Some(RestoreOutcome::Prefix(target_seq)))
        } else {
            Ok(None)
        }
    }

    /// Try live-slot `FrontierReplay` (`ST-PF-016`): if `slot_idx` currently holds tokens matching
    /// `prompt[..lcp]` where `lcp` exceeds any `PFXPOOL2` checkpoint and lies inside `frontier`'s
    /// 512-token window, replay ONLY `GDP` from rolling 256-grid checkpoint (or Tier-1 checkpoint) to `lcp`!
    /// Try `FrontierReplay` (`ST-PF-016`) on `slots[slot_idx]` for `prompt`, keeping `DSA` KV intact
    /// and replaying `0 < delta <= FRONTIER_CAP` GDP layers (or returning `Some(lcp)` immediately when
    /// `slots[slot_idx]` already sits at exact `seq_len == lcp`).
    pub fn try_frontier_replay_live_slot(
        &self,
        k: &NemoChonkKernels,
        model: &NemoChonkModelDev,
        slots: &mut [NemoChonkState],
        sc: &NemoChonkScratch,
        tp_coord: &mut Option<TpCoordinator>,
        df2_bundle: &mut Option<(NemoChonkDFlash2, Df2Work, Vec<Option<Df2Lane>>)>,
        vmm_pool: Option<&crate::kv_vmm::planes::PlanePool>,
        slot_idx: usize,
        prompt: &[u32],
        vl_digest: u64,
        kv_dtype: NemoChonkKvDtype,
        min_len: usize,
    ) -> Result<Option<usize>> {
        if slot_idx >= self.slot_tokens.len() {
            return Ok(None);
        }
        if self.slot_vl[slot_idx] != vl_digest || self.slot_kv[slot_idx] != kv_dtype || vl_digest != 0 {
            return Ok(None);
        }
        let held = &self.slot_tokens[slot_idx];
        // `held` ends with the last sampled token, which never ran through the model.
        let max_lcp = held.len().min(prompt.len().saturating_sub(1)).min(slots[slot_idx].seq_len);
        let lcp = held[..max_lcp]
            .iter()
            .zip(prompt[..max_lcp].iter())
            .take_while(|(a, b)| a == b)
            .count();
        if lcp < 64 || lcp < min_len {
            return Ok(None);
        }
        if vmm_pool.is_some_and(|pool| pool.mapped_rows(slot_idx) < lcp) {
            return Ok(None);
        }
        if lcp == slots[slot_idx].seq_len {
            if let Some((d, _, dfl)) = df2_bundle.as_mut() {
                if dfl.get(slot_idx).and_then(|o| o.as_ref()).is_some_and(|dl| dl.pos == lcp) {
                    return Ok(Some(lcp));
                }
                let _ = d;
            } else {
                return Ok(Some(lcp));
            }
        }
        let can_replay = {
            let Some(ref fr) = slots[slot_idx].frontier else {
                return Ok(None);
            };
            fr.best_ckpt_for(lcp).is_some()
        };
        if !can_replay {
            return Ok(None);
        }
        if let Some(c) = tp_coord.as_mut() {
            c.broadcast(&TpOp::FrontierReplayGdp {
                slot_idx,
                target_pos: lcp,
                ext_base_pos: None,
            })?;
        }
        let replayed = frontier_replay_gdp(k, model, &mut slots[slot_idx], sc, lcp, None)?;
        if replayed.is_some() {
            // Keep DFlash2 lane cursor consistent with truncated `lcp` if present.
            if let Some((d, _, dfl)) = df2_bundle.as_mut() {
                let dl = d.ensure_slot(dfl, slot_idx, slots[slot_idx].max_seq)?;
                dl.pos = lcp;
            }
            k.sync()?;
            return Ok(Some(lcp));
        }
        Ok(None)
    }

    /// Background `[THINK]...[/THINK]` turn compaction (`--turn-resume` / `--next-turn-prefill`, `ST-PF-019`).
    #[allow(clippy::too_many_arguments)]
    pub fn step_idle_turn_compact<F>(
        &mut self,
        k: &NemoChonkKernels,
        model: &NemoChonkModelDev,
        xport: &NemoChonkXport,
        slots: &mut [NemoChonkState],
        sc: &mut NemoChonkScratch,
        vmm_pool: Option<&crate::kv_vmm::planes::PlanePool>,
        prefix_pool: &mut Pool<(u64, u64, NemoChonkKvSnapshot)>,
        tp_coord: &mut Option<TpCoordinator>,
        df2_bundle: &mut Option<(NemoChonkDFlash2, Df2Work, Vec<Option<Df2Lane>>)>,
        free_slots: &VecDeque<usize>,
        busy_slots: &[usize],
        mut has_arriving: F,
    ) -> Result<()>
    where
        F: FnMut() -> bool,
    {
        if self.turn_nt == crate::turn_resume::NtMode::Off {
            return Ok(());
        }
        let hints = crate::turn_resume::take();
        for (hint, posted_at) in hints {
            if hint.len() < 128 {
                continue;
            }
            let mut chosen_slot: Option<(usize, usize)> = None;
            for &sl in free_slots {
                if sl >= slots.len() || self.slot_vl.get(sl).copied().unwrap_or(0) != 0 {
                    continue;
                }
                if let Some((_ei, match_len)) = prefix_pool.lookup_matching(
                    &hint,
                    hint.len().saturating_sub(1),
                    |&(_, vd, _)| vd == 0,
                ) {
                    let live_lcp = self.slot_tokens[sl]
                        .iter()
                        .zip(hint.iter())
                        .take_while(|(a, b)| a == b)
                        .count();
                    if live_lcp < hint.len() && match_len <= hint.len() {
                        let score = match_len.max(live_lcp);
                        if chosen_slot.map_or(true, |(_, bs)| score > bs) {
                            chosen_slot = Some((sl, match_len));
                        }
                    }
                }
            }
            let Some((sl, base)) = chosen_slot else {
                crate::turn_resume::HINT_NOLANE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                continue;
            };
            self.turn_pending[sl] = Some(TurnCompactJob {
                hint,
                posted_at,
                base,
                pos: base,
                started: false,
            });
        }

        if self.turn_nt != crate::turn_resume::NtMode::On {
            return Ok(());
        }
        let now = Instant::now();
        for sl in 0..self.turn_pending.len() {
            if has_arriving() {
                break;
            }
            if !free_slots.contains(&sl) || busy_slots.contains(&sl) || sl >= slots.len() {
                continue;
            }
            let Some(mut tj) = self.turn_pending[sl].take() else {
                continue;
            };
            if !tj.started && now.duration_since(tj.posted_at) < self.turn_delay {
                self.turn_pending[sl] = Some(tj);
                continue;
            }
            // Other lanes may have taken this lane's pages since its last chunk.
            if tj.started && vmm_pool.is_some_and(|p| p.mapped_rows(sl) < tj.hint.len()) {
                continue;
            }
            if !tj.started {
                if tj.base == 0 || slots[sl].seq_len < tj.base {
                    continue;
                }
                if let Some((_ei, n)) = prefix_pool.lookup_matching(&tj.hint, tj.base, |&(_, vd, _)| vd == 0) {
                    if let Some(snap_key) = prefix_pool.get(_ei).map(|e| e.buf.0) {
                        // A linked entry holds only its own rows, and the lane's may be gone or from another
                        // conversation: take every row from the chain, ancestors first.
                        let Some(mut rows) = prefix_pool.row_parts(_ei, n) else { continue };
                        rows.reverse();
                        let parts: Vec<(u64, usize, usize)> =
                            rows.iter().map(|&(ei, lo, hi)| (prefix_pool.get(ei).unwrap().buf.0, lo, hi)).collect();
                        if let Some(pool) = vmm_pool {
                            let want = vmm_ensure_rows(tj.hint.len(), slots[sl].helix_world);
                            let victims = match vmm_compute_victims(pool, slots.len(), sl, 0, want, busy_slots) {
                                Ok(v) => v,
                                Err(e) if is_pool_full(&e) => continue,
                                Err(e) => return Err(e),
                            };
                            if let Some(c) = tp_coord.as_mut() {
                                c.broadcast(&TpOp::VmmPrepare {
                                    slot_idx: sl,
                                    keep: 0,
                                    want: tj.hint.len(),
                                    victims: victims.clone(),
                                })?;
                            }
                            vmm_prepare_local(k, pool, sl, 0, want, &victims)?;
                        }
                        // What the lane held is overwritten from here on. `record_release` names the new tokens at the end.
                        self.slot_tokens[sl].clear();
                        if let Some(c) = tp_coord.as_mut() {
                            c.broadcast(&TpOp::RestorePrefix {
                                slot_idx: sl,
                                key: snap_key,
                                parts,
                            })?;
                        }
                        for (ei, lo, hi) in rows {
                            let e = prefix_pool.get(ei).unwrap();
                            let leaf = ei == _ei;
                            slots[sl].restore_snapshot_slice(k, &e.buf.2, lo, hi, leaf)?;
                            if let (Some((d, _, dfl)), Some(ref ds)) = (df2_bundle.as_mut(), e.buf.2.df2.as_ref()) {
                                let dl = d.ensure_slot(dfl, sl, slots[sl].max_seq)?;
                                d.restore_snapshot_slice(k, dl, ds, lo, hi, leaf)?;
                            }
                        }
                        tj.pos = n;
                        tj.started = true;
                        crate::turn_resume::BG_PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    } else {
                        continue;
                    }
                } else {
                    continue;
                }
            }
            if tj.pos < tj.hint.len() {
                let c0 = tj.pos;
                let end = (c0 + self.turn_chunk).min(tj.hint.len());
                let slice = &tj.hint[c0..end];
                let toks_i32: Vec<i32> = slice.iter().map(|&t| t as i32).collect();
                let df2_p0 = df2_bundle.is_some().then_some(c0);
                if let Some(c) = tp_coord.as_mut() {
                    c.broadcast(&TpOp::PrefillChunk {
                        slot_idx: sl,
                        tok_ids: toks_i32.clone(),
                        vis_emb_raw_len: 0,
                        vis_chunk_pos: None,
                        compute_last_logits: false,
                        df2_commit_p0: df2_p0,
                        reset_before: false,
                    })?;
                }
                if let Some((d, dw, dfl)) = df2_bundle.as_mut() {
                    let tap_spec = Some(d.tap_spec(dw));
                    forward_trunk_prefill_chunk_with_taps(
                        k,
                        model,
                        xport,
                        &mut slots[sl],
                        sc,
                        &toks_i32,
                        None,
                        None,
                        0,
                        false,
                        tap_spec,
                    )?;
                    d.ensure_slot_and_cap(k, dfl, sl, slots[sl].max_seq, end)?;
                    d.commit_ctx_from_ptr(k, dw, dfl[sl].as_mut().unwrap(), dp(&dw.taps_bf16), end - c0, c0)?;
                } else {
                    forward_trunk_prefill_chunk(
                        k,
                        model,
                        xport,
                        &mut slots[sl],
                        sc,
                        &toks_i32,
                        None,
                        None,
                        0,
                        false,
                    )?;
                }
                k.sync()?;
                tj.pos = end;
                crate::turn_resume::BG_CHUNKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                crate::turn_resume::BG_TOKENS.fetch_add(toks_i32.len() as u64, std::sync::atomic::Ordering::Relaxed);
                if tj.pos >= tj.hint.len() {
                    let full_len = tj.hint.len();
                    let kvd = slots[sl].kv_dtype;
                    self.record_release(sl, false, &tj.hint[..full_len], 0, kvd);
                    // Save compacted Turn-1 checkpoint into `prefix_pool` so Turn 2 hits regardless of slot!
                    self.capture_prefix_snapshot(
                        &k.dev,
                        k,
                        slots,
                        df2_bundle.as_ref(),
                        prefix_pool,
                        tp_coord,
                        sl,
                        &tj.hint[..full_len],
                        0,
                        false,
                        None,
                        true,
                    );
                    crate::turn_resume::HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                } else {
                    self.turn_pending[sl] = Some(tj);
                }
            }
        }
        Ok(())
    }

    /// `--lane-reserve` admission helper (`ST-SERV-021`): returns `Some((waiting_idx, picked_slot))`
    /// or `None` when the policy chooses to hold reserved free lanes momentarily.
    pub fn plan_lane_reserve_admit(
        &mut self,
        slots_busy: &[bool],
        waiting: &[(&[u32], u64, Instant)],
    ) -> Option<Option<(usize, usize)>> {
        if self.reserve_cfg.reserve.is_zero() || waiting.is_empty() {
            return None;
        }
        let n_slots = slots_busy.len();
        self.ensure_slot_vecs(n_slots.saturating_sub(1));
        let views: Vec<crate::lane_reserve::SlotView> = (0..n_slots)
            .map(|s| crate::lane_reserve::SlotView {
                busy: slots_busy[s],
                has_snapshot: !self.slot_tokens[s].is_empty(),
                released_at: self.slot_released[s],
                normal_finish: self.slot_normal_finish[s],
            })
            .collect();
        let wviews: Vec<crate::lane_reserve::WaitView> = waiting
            .iter()
            .map(|&(prompt_ids, vl_digest, arrived_at)| {
                let own = (0..n_slots).find(|&s| {
                    !slots_busy[s]
                        && !self.slot_tokens[s].is_empty()
                        && self.slot_tokens[s].len() <= prompt_ids.len()
                        && prompt_ids.starts_with(&self.slot_tokens[s])
                        && self.slot_vl[s] == vl_digest
                });
                crate::lane_reserve::WaitView {
                    arrived_at,
                    own_slot: own,
                }
            })
            .collect();
        match crate::lane_reserve::plan(&self.reserve_cfg, &mut self.reserve_st, Instant::now(), &views, &wviews) {
            crate::lane_reserve::Plan::Admit { waiting_index, allowed, kind } => {
                let kidx = match kind {
                    crate::lane_reserve::Kind::Own => 0,
                    crate::lane_reserve::Kind::Unreserved => 1,
                    crate::lane_reserve::Kind::Forced => 2,
                };
                crate::metrics::lane_reserve_admit(kidx);
                let depths: Vec<usize> = self.slot_tokens.iter().map(Vec::len).collect();
                let picked = crate::lane_reserve::victim(&allowed, &views, &depths)
                    .unwrap_or_else(|| allowed[0]);
                Some(Some((waiting_index, picked)))
            }
            crate::lane_reserve::Plan::Wait { .. } => {
                crate::metrics::lane_reserve_waiting(waiting.len() as u64);
                Some(None)
            }
        }
    }
}

/// New tokens a checkpoint inside a prompt of `prompt` tokens has to bring. Five links cover the prompt, which leaves
/// levels for its end, for the end of the last user message and for the next turn.
pub(super) fn link_step(prompt: usize) -> usize {
    (prompt / 6).max(1024)
}

/// How many new tokens a full copy of `toks` tokens has to bring before it is worth making. A copy on every
/// 4096-token grid point would move the whole conversation again for each chunk of a long prompt.
fn full_copy_step(toks: usize) -> usize {
    (toks / 16).max(32_768)
}

/// Is memory too short for a snapshot of `bytes`, even after `freed` bytes of pool entries are given back?
fn copy_memory_short(dev: &Arc<CudaDevice>, bytes: u64, freed: u64) -> bool {
    let short = || {
        if crate::memwatch::is_integrated_uma() {
            let floor = crate::prefix_pool::uma_effective_floor_bytes_for_margin(3u64 << 30);
            floor > 0
                && crate::memwatch::mem_available_bytes()
                    .is_some_and(|av| av.saturating_add(freed) < floor.saturating_add(bytes))
        } else {
            crate::memwatch::device_available_bytes()
                .is_some_and(|vf| vf.saturating_add(freed) < bytes.saturating_add(512u64 << 20))
        }
    };
    if !short() {
        return false;
    }
    crate::uma_mem::trim(dev);
    short()
}

/// Grid checkpoints (`512`, `1024`, ...) and coarse `4096`-token milestones crossed by `[prev..end)`.
pub fn collect_grid_marks(prev_len: usize, end_len: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let mut g = ((prev_len / GRID_CKPT_STRIDE) + 1) * GRID_CKPT_STRIDE;
    while g <= end_len {
        out.push(g);
        g += GRID_CKPT_STRIDE;
    }
    out
}

/// Coarse chunk-aligned (`4096`) periodic prefix checkpoints crossed by `[prev..end)`.
pub fn collect_coarse_grid_marks(prev_len: usize, end_len: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let mut g = ((prev_len / COARSE_GRID_CKPT_STRIDE) + 1) * COARSE_GRID_CKPT_STRIDE;
    while g <= end_len {
        out.push(g);
        g += COARSE_GRID_CKPT_STRIDE;
    }
    out
}

#[inline]
fn kv_dtype_matches(code: u8, dt: NemoChonkKvDtype) -> bool {
    match dt {
        NemoChonkKvDtype::Bf16 => code == 0,
        NemoChonkKvDtype::Fp8 => code == 1,
        NemoChonkKvDtype::Bf12 => code == 2,
        NemoChonkKvDtype::Nvfp4 => code == 3,
    }
}

pub fn resolve_host_prefix_pool_bytes_from_opts(prefix_on: bool, tp_world: usize) -> u64 {
    let req_gb = crate::opts::ranged(crate::opt!("prefix-pool-host-gb")).unwrap_or(-1);
    if !prefix_on || req_gb == 0 {
        return 0;
    }
    let is_uma = crate::memwatch::is_integrated_uma();
    let vram_avail = crate::memwatch::device_available_bytes();
    let vram_pool_gb = crate::prefix_pool::cap_bytes_from_opts_with_vram(
        32,
        is_uma,
        vram_avail,
        14u64 << 30,
        12u64 << 30,
    ) >> 30;
    let pool_gb_req = crate::opts::ranged(crate::opt!("prefix-pool-gb"))
        .map(|g| g.max(0) as u64)
        .unwrap_or(32);
    // When explicit `--prefix-pool-host-gb N > 0` is given on UMA, permit opt-in Tier-2 slabs too.
    let eff_uma = if req_gb > 0 { false } else { is_uma };
    resolve_host_prefix_pool_bytes(
        true,
        eff_uma,
        tp_world,
        vram_pool_gb,
        pool_gb_req,
        req_gb,
        crate::opts::ranged(crate::opt!("prefix-pool-host-floor-gb"))
            .unwrap_or(6)
            .max(0) as u64,
        crate::memwatch::mem_available_bytes(),
    )
}

fn init_spill_from_opts(rank: usize, max_tokens: u64) -> Option<SpillTier> {
    let raw = crate::opts::var(crate::opt!("kv-spill")).unwrap_or_else(|_| "off".to_string());
    let trim = raw.trim();
    if trim.is_empty() || trim.eq_ignore_ascii_case("off") || trim.eq_ignore_ascii_case("0") {
        return None;
    }
    let dir = if trim.eq_ignore_ascii_case("auto") || trim.eq_ignore_ascii_case("on") {
        std::env::temp_dir().join("velo_nemochonk_kv_spill")
    } else {
        PathBuf::from(trim)
    };
    let gb = crate::opts::ranged(crate::opt!("kv-spill-gb"))
        .unwrap_or(64)
        .max(1) as u64;
    let cap_bytes = gb * (1024 * 1024 * 1024);
    match crate::kv_spill::Store::spawn(dir.clone()) {
        Ok(store) => {
            let mut pol = crate::kv_spill::Policy::new(cap_bytes);
            let scan = store.boot_scan(rank, max_tokens, crate::kv_spill::KV_BYTES_PER_TOKEN);
            let _ = store.boot_finish(&mut pol, rank, scan);
            crate::boot_report::notice(&format!(
                "nemochonk --kv-spill {} ({gb} GiB cap, rank={rank})",
                dir.display()
            ));
            Some(SpillTier {
                pol,
                store,
                rank,
                max_tokens,
            })
        }
        Err(e) => {
            crate::dreprintln!("[nemochonk-kv-spill] disabled ({e:#})");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_marks_512_stride() {
        assert!(collect_grid_marks(0, 511).is_empty());
        assert_eq!(collect_grid_marks(0, 512), vec![512]);
        assert_eq!(collect_grid_marks(512, 1600), vec![1024, 1536]);
    }

    #[test]
    fn the_links_of_a_long_prompt_cover_all_of_it() {
        for prompt in [3_000usize, 30_000, 218_000, 438_000, 1_000_000] {
            let (mut links, mut last, mut gap) = (0usize, 0usize, 0usize);
            for at in (0..prompt).step_by(4095).skip(1) {
                if at - last >= link_step(prompt) {
                    links += 1;
                    gap = gap.max(at - last);
                    last = at;
                }
            }
            gap = gap.max(prompt - last);
            assert!(links + 2 < PFXPOOL2_MAX_DEPTH, "{prompt}: {links} links");
            assert!(gap <= prompt / 3 + 4095, "{prompt}: a gap of {gap}");
        }
    }

    #[test]
    fn a_long_prompt_makes_few_full_copies() {
        assert_eq!(full_copy_step(40_000), 32_768);
        assert_eq!(full_copy_step(1_048_576), 65_536);
        // 900K tokens read in 4095-token chunks, the first full copy at 36K
        let (mut have, mut copies) = (36_000usize, 1usize);
        for at in (have..900_000).step_by(4095) {
            if at - have >= full_copy_step(at) {
                copies += 1;
                have = at;
            }
        }
        assert!((15..=30).contains(&copies), "{copies} copies");
    }
}

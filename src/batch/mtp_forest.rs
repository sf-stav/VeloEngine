//! MTP tree and forest steps (multi-lane MTP speculation).
//! Another `impl BatchScheduler` block (file map in `mod.rs`); the methods keep their exact text.
//! Binding invariants: greedy MTP stays bitwise lossless; spec gating is per source (AGENTS.md section 4).

use super::*;

impl BatchScheduler {
    /// One FORK-THEN-CHAIN tree MTP step (greedy). Drafts a k=2 fork, verifies the tree, walks the
    /// accepted path (target argmax), compacts its KV to contiguous slots, adopts the accepted leaf's
    /// GDN checkpoint, re-primes MTP over the accepted path, and emits. Lossless: every emitted token is
    /// the target's argmax given its accepted prefix (same as the chain). Returns true if finished.
    pub(super) fn mtp_tree_step(&mut self, i: usize) -> bool {
        let h = self.gpu.mtp_hidden_width();   // backbone hidden width (hc streams on qwen4_exp)
        let depth = self.mtp.depth();
        let phys = self.lanes[i].as_ref().unwrap().phys;
        let ckpt = self.mtp_snapshot_slot;   // tree checkpoints base (slots ckpt..ckpt+n-2)
        let kv_stride = self.kv_stride;
        let (mtp_kc_ptr, mtp_vc_ptr, mtp_qsa_ptr) = self.mtp_slot_ptrs(phys);
        let h_save_ptr = *self.mtp_h_save.as_ref().unwrap().device_ptr();

        let committed_tok = self.lanes[i].as_ref().unwrap().last_tok;
        let main_pos = self.lanes[i].as_ref().unwrap().pos;
        let mtp_pos = self.lanes[i].as_ref().unwrap().mtp_pos;
        let generated = self.lanes[i].as_ref().unwrap().generated;
        let max_new = self.lanes[i].as_ref().unwrap().max_new;
        let eos = self.eos.clone();
        // Phase-8: the stop rule is a property of the REQUEST, not the serving path —
        // every emit loop must honor ignore_eos/min_new exactly like the batched decode path
        // (batch.rs' `eos_hit`), or spec-on and spec-off streams stop at different tokens.
        let (ignore_eos, min_new) = { let l = self.lanes[i].as_ref().unwrap(); (l.ignore_eos, l.min_new) };
        let (rep_pen, presence_pen, freq_pen, has_penalty) = {
            let l = self.lanes[i].as_ref().unwrap();
            (l.rep_penalty, l.presence_penalty, l.frequency_penalty, l.has_penalty())
        };
        let history: Vec<u32> = self.lanes[i].as_ref().unwrap().history.clone();

        // h_save = pre-verify hidden (for re-prime column 0).
        self.gpu.copy_hidden_col(h_save_ptr, &self.mtp_h_prev[phys], 0);

        // n-gram context (the second branch's source, if enabled).
        let ngram = self.ngram_draft;
        let mut work: Vec<u32> = Vec::new();
        if ngram > 0 {
            work.extend_from_slice(&self.slot_cache[phys]);
            work.push(committed_tok);
        }

        // ---- Draft the fork-then-chain tree. ----
        let (parent, tokens) = self.gpu.mtp_fork_draft_qsa(
            &mut self.pool, &self.mtp_h_prev[phys], committed_tok as i32, mtp_pos, depth,
            mtp_kc_ptr, mtp_vc_ptr, mtp_qsa_ptr, kv_stride, &work, ngram, self.max_verify_live);
        let n = tokens.len();

        // ---- Verify the tree. ----
        let penalty = self.make_penalty(i, rep_pen, presence_pen, freq_pen, has_penalty);
        let use_tree_dfs_ro = self.gpu.gdn_forest_replay_enabled();
        let mut topo = self.gpu.topo_from_parent(&parent, main_pos);
        topo.gdn_ro = use_tree_dfs_ro;
        let (preds, vout) = self.gpu.verify_forward_topo(
            &mut self.pool, &tokens, &mut self.state, phys, kv_stride, main_pos, Some(ckpt), penalty, Some(&topo));

        // ---- Accept walk: follow the target argmax down the tree. ----
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        for c in 1..n { children[parent[c] as usize].push(c); }
        let mut path = vec![0usize]; let mut emitted = Vec::new(); let mut cur = 0usize;
        loop {
            let want = preds[cur]; emitted.push(want);
            match children[cur].iter().copied().find(|&c| tokens[c] == want) {
                Some(c) => { path.push(c); cur = c; } None => break,
            }
        }
        let nacc = path.len() - 1;               // accepted drafts (emitted[0..nacc]); emitted[nacc]=bonus
        let leaf = *path.last().unwrap();

        // ---- Commit: compact the accepted path's KV, adopt the leaf's GDN state, re-prime MTP. ----
        let src_pos: Vec<i32> = path.iter().map(|&p| p as i32).collect();
        self.gpu.compact_kv(&mut self.pool, &mut self.state, phys, main_pos, &src_pos, kv_stride);
        // Adopt accepted leaf's GDN state (Light-First DFS read-only path journal or fallback mid_s copy).
        if use_tree_dfs_ro {
            self.commit_gdn_tree_path_ro(phys, main_pos, &path, n, ckpt, false);
        } else {
            if leaf != n - 1 { self.gpu.copy_gdn_slot(&self.state, ckpt + leaf, phys); }
            self.record_decode_ring_ckpts_path(phys, main_pos, &path, ckpt);
        }
        // h_prev = hidden at the accepted leaf.
        self.gpu.copy_hidden_col(*self.mtp_h_prev[phys].device_ptr(), &vout, leaf);
        // Re-prime MTP over the accepted path: column 0 uses h_save + committed; column k uses
        // vout[path[k-1]] + tokens[path[k]].
        let n_rp = nacc + 1;
        let rp_hidden = self.pool.get_bf16(h * n_rp);
        let rp_ptr = *rp_hidden.device_ptr();
        let mut rp_toks: Vec<u32> = vec![committed_tok];
        self.gpu.copy_hidden_col(rp_ptr, self.mtp_h_save.as_ref().unwrap(), 0);
        for k in 1..=nacc {
            self.gpu.copy_hidden_col(rp_ptr + (k * h * 2) as u64, &vout, path[k - 1]);
            rp_toks.push(tokens[path[k]]);
        }
        self.gpu.mtp_reprime_qsa(&mut self.pool, &rp_hidden, &rp_toks, main_pos - 1, mtp_kc_ptr, mtp_vc_ptr, mtp_qsa_ptr, kv_stride);
        self.pool.release_bf16(rp_hidden, h * n_rp);
        self.pool.release_bf16(vout, h * n);

        // ---- Emit (same EOS/max_new discipline as the chain). ----
        let mut new_toks: Vec<u32> = Vec::with_capacity(nacc + 1);
        let mut hit_eos = false;
        for k in 0..nacc {
            if generated + new_toks.len() >= max_new { break; }
            new_toks.push(emitted[k]);
            if eos.contains(&emitted[k]) && crate::request_opts::eos_stop_allowed(generated + new_toks.len() - 1, min_new, ignore_eos) { hit_eos = true; break; }
        }
        if !hit_eos && generated + new_toks.len() < max_new {
            new_toks.push(emitted[nacc]);   // bonus
            if eos.contains(&emitted[nacc]) && crate::request_opts::eos_stop_allowed(generated + new_toks.len() - 1, min_new, ignore_eos) { hit_eos = true; }
        }
        let emit_count = new_toks.len();
        let finished = hit_eos || generated + emit_count >= max_new;

        // Cache what was FED: committed + accepted node tokens (emitted[0..nacc]).
        {
            let cache = &mut self.slot_cache[phys];
            cache.push(committed_tok);
            cache.extend_from_slice(&emitted[..nacc]);
        }
        {
            let lane = self.lanes[i].as_mut().unwrap();
            for &t in &new_toks {
                let _ = lane.tx.send(TokEvent::Tok(t));
                lane.hist_push(t);
                lane.hist_trim();
            }
            lane.generated += emit_count;
            if !finished {
                lane.last_tok = emitted[nacc];
                lane.pos = main_pos + nacc + 1;
                lane.mtp_pos = main_pos + nacc;
            } else {
                lane.last_tok = *new_toks.last().unwrap_or(&committed_tok);
                lane.pos = main_pos + emit_count;
            }
        }
        self.mtp_stat_steps += 1;
        self.mtp_stat_drafts += (n - 1) as u64;
        self.mtp_stat_accepted += nacc as u64;
        self.mtp_stat_emitted += emit_count as u64;
        self.mtp_stat_verify_fwds += 1;
        self.mtp.record_step((n - 1) as u64, nacc as u64, emit_count as u64);
        if let Some(mgr) = self.gpu.moe_tier.as_ref() {
            mgr.observe_spec_round(nacc, n.saturating_sub(1));
        }
        if self.mtp_stat_steps % 50 == 0 {
            let acc = if self.mtp_stat_drafts > 0 { self.mtp_stat_accepted as f64 / self.mtp_stat_drafts as f64 * 100.0 } else { 0.0 };
            let eff = self.mtp_stat_emitted as f64 / self.mtp_stat_verify_fwds as f64;
            crate::reprintln!("[mtp/tree] steps={} accepted={:.1}% emitted={} tok/verify_fwd={:.3} (depth {} n {}) accept@k [{}]",
                      self.mtp_stat_steps, acc, self.mtp_stat_emitted, eff, depth, n, fmt_accept_by_depth(&self.mtp));
            self.dump_accept_curve();
        }
        finished
    }

    /// One MTP speculative-decoding step for lane `i` (greedy, penalty-free). Mirrors the validated
    /// `bench_mtp` loop body: draft (depth-1) → snapshot GDN → verify (depth) → accept longest
    /// prefix → rollback+reverify on partial reject → re-prime MTP over the accepted prefix with REAL
    /// verify hiddens. Emits the accepted drafts + bonus token, advancing the lane by nacc+1
    /// positions. Returns true if the lane finished (EOS or max_new reached).
    /// FOREST MTP step (LANES design Step 3c): draft each of `lanes`' chains, pack them into ONE forest
    /// verify (proven lossless by `--bench-lanes`), then per-lane accept / rollback / re-prime / emit.
    /// This is `mtp_lane_step` generalized to L lanes sharing one main-model forward — the concurrency
    /// throughput win. Greedy, no-penalty lanes only (v1). Returns (lane_index, finished) per lane.
    pub(super) fn mtp_forest_step(&mut self, lanes: &[usize]) -> Vec<(usize, bool)> {
        let h = self.gpu.mtp_hidden_width();   // backbone hidden width (hc streams on qwen4_exp)
        let ck = self.gpu.cfg().conv_kernel;
        let mv = crate::gpu::MAX_VERIFY;       // path table row stride (MUST match CUDA MAX_VERIFY)
        let mv_live = self.max_verify_live;    // GDN checkpoint band cap (16..=MAX_VERIFY)
        let kv_stride = self.kv_stride;
        let snapshot = self.mtp_snapshot_slot;
        let p = lanes.len();
        // Fixed depth allocator: each lane uses `n = depth` columns (1 root + depth-1 drafts), so
        // `p` lanes consume `p * depth <= mv_live` columns. At `mv_live = 64`: c=4..16 all run d=4!
        let mut depth = (mv_live / p).clamp(1, self.mtp.depth());
        if let Some(mgr) = self.gpu.moe_tier.as_ref() {
            let rec_k = mgr.recommend_spec_depth(p, depth.saturating_sub(1), 18.0, 0.4, 0.25);
            // `verify_forward_forest` asserts total verify columns `n = p * depth >= 2`.
            let min_d = if p == 1 { 2.min(depth) } else { 1 };
            depth = (1 + rec_k).clamp(min_d, depth);
        }
        if self.mtp.depth() == 0 {
            crate::reprintln!("[mtp] forest: policy depth 0 — per-lane MTP steps (no forest pack)");
            return lanes.iter().map(|&i| {
                let is_g = self.lanes[i].as_ref().unwrap().greedy;
                (i, if is_g { self.mtp_lane_step(i) } else { self.mtp_lane_step_sample(i) })
            }).collect();
        }
        let ngram = self.ngram_draft;
        let cov_on = self.cov_trace;
        let step_t0 = std::time::Instant::now();

        struct L { i: usize, phys: usize, committed: u32, main_pos: usize, mtp_pos: usize,
                   generated: usize, max_new: usize, drafts: Vec<u32>, start: usize, n: usize,
                   greedy: bool, temperature: f32, top_k: usize, top_p: f32, min_p: f32, step_key: u64,
                   defer_tok: Option<u32>,
                   rep: f32, pres: f32, freq: f32, history: Vec<u32>, ignore_eos: bool, min_new: usize,
                   cov: Vec<Vec<(u32, f32)>> }

        let mut ls: Vec<L> = Vec::with_capacity(p);
        let mut works: Vec<Vec<u32>> = Vec::with_capacity(p);
        let (mtp_kc_slab, mtp_vc_slab, mtp_qsa_slab) = self.mtp_slab_ptrs();
        let cur_batch_ptr = *self.gpu.mtp_draft_cur_buf().device_ptr() as u64;
        let mut cur_toks: Vec<i32> = Vec::with_capacity(p);
        let mut cur_dpos: Vec<i32> = Vec::with_capacity(p);
        let mut lane_slots: Vec<i32> = Vec::with_capacity(p);

        for (lidx, &i) in lanes.iter().enumerate() {
            let (phys, committed, main_pos, mtp_pos, generated, max_new,
                 greedy, temperature, top_k, top_p, min_p, step_key, defer_tok,
                 rep, pres, freq, history, ignore_eos, min_new) = {
                let l = self.lanes[i].as_ref().unwrap();
                (l.phys, l.last_tok, l.pos, l.mtp_pos, l.generated, l.max_new,
                 l.greedy, l.temperature, l.top_k, l.top_p, l.min_p, l.seed, l.schema_defer_tok(),
                 l.rep_penalty, l.presence_penalty, l.frequency_penalty, l.history.clone(),
                 l.ignore_eos, l.min_new)
            };
            // Copy lane's h_prev into column `lidx` of the persistent batched draft hidden cursor.
            self.gpu.copy_hidden_col(cur_batch_ptr + (lidx * h * 2) as u64, &self.mtp_h_prev[phys], 0);
            cur_toks.push(committed as i32);
            cur_dpos.push(mtp_pos as i32);
            lane_slots.push(phys as i32);
            let mut work = Vec::new();
            if ngram > 0 {
                work.reserve(self.slot_cache[phys].len() + depth);
                work.extend_from_slice(&self.slot_cache[phys]);
                work.push(committed);
            }
            works.push(work);
            ls.push(L {
                i, phys, committed, main_pos, mtp_pos, generated, max_new,
                drafts: Vec::with_capacity(depth.saturating_sub(1)),
                start: lidx * depth, n: depth,
                greedy, temperature, top_k, top_p, min_p, step_key, defer_tok,
                ignore_eos, min_new, rep, pres, freq, history, cov: Vec::new(),
            });
        }

        // Batched CUDA-graphed MTP drafting: `depth - 1` steps at `batch = p` (reads MTP weights
        // and draft_head ONCE per draft depth across ALL `p` lanes instead of `p` serial times!).
        for _ in 0..depth.saturating_sub(1) {
            let (next_toks, cov_step) = self.gpu.mtp_draft_step_argmax_batch(
                &mut self.pool, &cur_toks, &cur_dpos, &lane_slots,
                mtp_kc_slab, mtp_vc_slab, mtp_qsa_slab, kv_stride, cov_on,
            );
            for lidx in 0..p {
                let mut tok = next_toks[lidx];
                if let Some(ref cs) = cov_step {
                    ls[lidx].cov.push(cs[lidx].clone());
                }
                if ngram > 0 && works[lidx].len() >= ngram {
                    let w = &mut works[lidx];
                    let tail_start = w.len() - ngram;
                    for j in (0..tail_start).rev() {
                        if w[j..j + ngram] == w[tail_start..] {
                            if j + ngram < w.len() { tok = w[j + ngram]; }
                            break;
                        }
                    }
                    w.push(tok);
                }
                ls[lidx].drafts.push(tok);
                cur_toks[lidx] = tok as i32;
                cur_dpos[lidx] += 1;
            }
        }
        // Wave 11 (ST-SPEC-035 + ST-SPEC-001): Free Grace-CPU suffix + cross-request CopyRecord
        // extension past the neural MTP horizon on `p == 1` (buckets n=8 or n=12 inside ONE 16-row
        // Tensor-Core tile; fast-rejects prose in <2 us, 100% lossless at BOTH T==0 AND T>0 via
        // Sun Alg. 2 `spec_block_verify_b`!).
        let neural_drafts_per_lane = depth.saturating_sub(1);
        if p == 1 && !cov_on && crate::suffix_draft::enabled() && mv_live >= 12 {
            let l = &mut ls[0];
            let room_kv = kv_stride.saturating_sub(l.main_pos + l.n);
            let room_gen = l.max_new.saturating_sub(l.generated + l.n);
            let max_ext = 12usize.saturating_sub(l.n).min(room_kv).min(room_gen);
            if max_ext >= 4 && !l.drafts.is_empty() {
                let sc = &self.slot_cache[l.phys];
                let keep = sc.len().min(16_384);
                let mut ctx_tail = Vec::with_capacity(keep + 1);
                ctx_tail.extend_from_slice(&sc[sc.len() - keep..]);
                ctx_tail.push(l.committed);
                let ext = crate::suffix_draft::extend_greedy_draft(
                    &ctx_tail,
                    &l.drafts,
                    max_ext,
                    self.copy_rec.as_ref(),
                );
                let add_k = if ext.len() >= 8 && l.n + 8 <= 12 {
                    8
                } else if ext.len() >= 4 && l.n + 4 <= 12 {
                    4
                } else {
                    0
                };
                if add_k > 0 {
                    l.drafts.extend_from_slice(&ext[..add_k]);
                    l.n += add_k;
                }
            }
        }
        let ntot: usize = ls.iter().map(|l| l.n).sum();

        // Build the FOREST topo + packed token stream (see bench_lanes / verify_forward_core_topo).
        let mut tokens: Vec<u32> = Vec::with_capacity(ntot);
        let mut parent = vec![-1i32; ntot];
        let mut slotv = vec![0i32; ntot];
        let mut rope = vec![0i32; ntot];
        let mut kv_pos = vec![0i32; ntot];
        let mut cps = vec![0i32; ntot];
        let mut path = vec![0u8; ntot * mv];
        let mut winsrc = vec![0i32; ntot * ck];
        for l in &ls {
            tokens.push(l.committed);
            tokens.extend_from_slice(&l.drafts);
            for r in 0..l.n {
                let c = l.start + r;
                parent[c] = if r == 0 { -1 } else { (c - 1) as i32 };
                slotv[c] = l.phys as i32;
                rope[c] = (l.main_pos + r) as i32;
                kv_pos[c] = (l.main_pos + r) as i32;
                cps[c] = l.main_pos as i32;
                for dd in 0..=r { path[c * mv + dd] = dd as u8; }
                for j in 0..ck {
                    let wd = r as i32 - (ck as i32 - 1) + j as i32;
                    winsrc[c * ck + j] = if wd < 0 { wd } else { l.start as i32 + wd };
                }
            }
        }
        // Wave 7 + Wave 9 (ST-ATTN-068): zero-checkpoint read-only GDN verify + multi-round
        // deferred rank-1 GDN journal (supports c=1..32, 0-ULP FP32 exact!).
        let use_gdn_forest_ro = self.gpu.gdn_forest_replay_enabled()
            && !ls.is_empty()
            && ls.iter().all(|l| l.n == ls[0].n)
            && ls.len() * ls[0].n == ntot;
        let topo = crate::gpu::TreeTopo { rope, kv_pos, parent, path, winsrc,
                                          slot: Some(slotv), col_pos_start: Some(cps),
                                          gdn_ro: use_gdn_forest_ro };
        let pos_start_max = ls.iter().map(|l| l.main_pos).max().unwrap();

        // Per-lane verify penalty: each column carries ITS lane's rep/presence/freq penalty (buffers are
        // MAX_VERIFY-sized). None if no packed lane has a penalty.
        let ls_pen: Vec<(usize, usize, f32, f32, f32, usize)> =
            ls.iter().map(|l| (l.start, l.n, l.rep, l.pres, l.freq, l.i)).collect();
        let penalty = self.make_forest_penalty(&ls_pen, &tokens);

        // ONE CUDA-graphed packed forest verify for BOTH greedy (`T = 0`) and sampled (`T > 0`) lanes!
        // `spec_block_verify_b` executes exact argmax when `temp < 1e-6f` and exact Sun Alg. 2 block
        // verification when `temp >= 1e-6f`. Legacy `lm_head_fp32` (Hy3) keeps `verify_forward_topo`.
        let use_block_forest = !self.gpu.cfg().lm_head_fp32;
        let (greedy_preds, sampled_res, vout) = if !use_block_forest {
            let (preds, vout) = self.gpu.verify_forward_topo(
                &mut self.pool, &tokens, &mut self.state, 0, kv_stride, pos_start_max, Some(snapshot), penalty, Some(&topo));
            (Some(preds), None, vout)
        } else {
            let mut col_drafts = vec![-1i32; ntot];
            let mut temps = vec![0.0f32; ntot];
            let mut top_ks = vec![1usize; ntot];
            let mut top_ps = vec![1.0f32; ntot];
            let mut min_ps = vec![0.0f32; ntot];
            let mut seeds = vec![0u32; ntot];
            let mut lane_starts = Vec::with_capacity(p);
            let mut lane_lens = Vec::with_capacity(p);
            let mut lane_seeds = Vec::with_capacity(p);
            for l in &ls {
                lane_starts.push(l.start);
                lane_lens.push(l.n);
                lane_seeds.push(rng_u32(l.step_key, RNG_DOM_ACCEPT, 0));
                for r in 0..l.n {
                    let c = l.start + r;
                    if r < l.drafts.len() {
                        col_drafts[c] = l.drafts[r] as i32;
                    }
                    if !l.greedy {
                        temps[c] = l.temperature;
                        top_ks[c] = l.top_k;
                        top_ps[c] = l.top_p;
                        min_ps[c] = l.min_p;
                        seeds[c] = rng_u32(l.step_key, RNG_DOM_VERIFY, r);
                    }
                }
            }
            let (res, vout) = self.gpu.verify_forward_forest_sample_q1_block(
                &mut self.pool, &tokens, &mut self.state, kv_stride, pos_start_max, Some(snapshot),
                penalty, &topo, &col_drafts, &temps, &top_ks, &top_ps, &min_ps, &seeds,
                &lane_starts, &lane_lens, &lane_seeds,
            );
            (None, Some(res), vout)
        };

        // Pre-pass: resolve per-lane `(nacc, bonus)` and pack ALL `p` lanes' accepted prefixes into
        // ONE batched `mtp_reprime_batch` forward (1 MTP pass instead of `p` serial passes!).
        let mut lane_outcomes: Vec<(usize, u32)> = Vec::with_capacity(p);
        let mut total_rp = 0usize;
        for (lidx, l) in ls.iter().enumerate() {
            let draft_count = l.drafts.len();
            let (mut nacc, mut bonus) = if let Some(ref preds) = greedy_preds {
                let mut na = 0usize;
                while na < draft_count && preds[l.start + na] == l.drafts[na] { na += 1; }
                (na, preds[l.start + na])
            } else {
                sampled_res.as_ref().unwrap()[lidx]
            };
            if let Some(dt) = l.defer_tok {
                if let Some(pos) = l.drafts[..nacc].iter().position(|&t| t == dt) {
                    nacc = pos;
                    bonus = dt;
                }
            }
            total_rp += nacc + 1;
            lane_outcomes.push((nacc, bonus));
        }
        // Stage all reprime hiddens straight into persistent `mtp_draft_cur_buf()`, update every
        // lane's `mtp_h_prev` from `vout`, AND release `vout` BEFORE calling graphed
        // `mtp_reprime_batch` so pool buffers inside the captured graph can NEVER alias `vout`!
        let rp_base = *self.gpu.mtp_draft_cur_buf().device_ptr() as u64;
        let mut rp_toks: Vec<u32> = Vec::with_capacity(total_rp);
        let mut rp_pos: Vec<i32> = Vec::with_capacity(total_rp);
        let mut rp_slots: Vec<i32> = Vec::with_capacity(total_rp);
        let mut rp_col = 0usize;
        for (lidx, l) in ls.iter().enumerate() {
            let (nacc, _) = lane_outcomes[lidx];
            self.gpu.copy_hidden_col(rp_base + (rp_col * h * 2) as u64, &self.mtp_h_prev[l.phys], 0);
            rp_toks.push(l.committed);
            rp_pos.push((l.main_pos - 1) as i32);
            rp_slots.push(l.phys as i32);
            if nacc > 0 {
                self.gpu.copy_hidden_cols(rp_base + ((rp_col + 1) * h * 2) as u64, &vout, l.start, nacc);
                for k in 1..=nacc {
                    rp_toks.push(l.drafts[k - 1]);
                    rp_pos.push((l.main_pos - 1 + k) as i32);
                    rp_slots.push(l.phys as i32);
                }
            }
            // Update `mtp_h_prev[l.phys]` right after staging its previous value so `vout` can be
            // released cleanly before the graphed reprime runs!
            self.gpu.copy_hidden_col(*self.mtp_h_prev[l.phys].device_ptr(), &vout, l.start + nacc);
            rp_col += nacc + 1;
        }
        self.pool.release_bf16(vout, h * ntot);
        let eos = self.eos.clone();
        // Precompute emitted tokens + finished status so Wave 9 deferred GDN journal flushes
        // finished lanes immediately while keeping live lanes deferred (0 S writes for ~6 rounds!).
        let mut lane_emits: Vec<(Vec<u32>, bool)> = Vec::with_capacity(p);
        for (lidx, l) in ls.iter().enumerate() {
            let (nacc, bonus) = lane_outcomes[lidx];
            let mut new_toks: Vec<u32> = Vec::with_capacity(nacc + 1);
            let mut hit_eos = false;
            for &d in l.drafts.iter().take(nacc) {
                if l.generated + new_toks.len() >= l.max_new { break; }
                new_toks.push(d);
                if eos.contains(&d) && crate::request_opts::eos_stop_allowed(l.generated + new_toks.len() - 1, l.min_new, l.ignore_eos) { hit_eos = true; break; }
            }
            if !hit_eos && l.generated + new_toks.len() < l.max_new {
                new_toks.push(bonus);
                if eos.contains(&bonus) && crate::request_opts::eos_stop_allowed(l.generated + new_toks.len() - 1, l.min_new, l.ignore_eos) { hit_eos = true; }
            }
            let finished = hit_eos || l.generated + new_toks.len() >= l.max_new;
            lane_emits.push((new_toks, finished));
        }
        let mut mid_ring_updates: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut end_ring_updates: Vec<(usize, usize)> = Vec::new();
        if use_gdn_forest_ro {
            let mut gdn_commits: Vec<(usize, usize, usize, i32, bool)> = Vec::with_capacity(p);
            for (lidx, l) in ls.iter().enumerate() {
                let (nacc, _) = lane_outcomes[lidx];
                let finished = lane_emits[lidx].1;
                let mut ckpt_packed: i32 = -1;
                let mut force_flush = finished;
                if self.prefix_cache && !crate::numerics::numerics_bitwise() {
                    let new_len = l.main_pos + nacc + 1;
                    let first_ring = ((l.main_pos / RING_CKPT_STRIDE) + 1) * RING_CKPT_STRIDE;
                    if first_ring <= new_len {
                        force_flush = true;
                        if first_ring < new_len {
                            let k = first_ring - l.main_pos - 1;
                            let j = super::admission::pick_ring_slot_idx(first_ring, &self.slot_ring_len[l.phys], &mut self.ring_cursor[l.phys]);
                            let dst_slot = self.ring_ckpt_slot + l.phys * self.ring_ckpt_k + j;
                            if self.gpu.kv_pool_ensure_aux_gdn_slot(&self.state, dst_slot) {
                                ckpt_packed = ((k as i32) << 16) | (dst_slot as i32 & 0xFFFF);
                                mid_ring_updates.push((l.phys, j, first_ring, snapshot + l.start + k));
                            }
                        } else {
                            end_ring_updates.push((l.phys, first_ring));
                        }
                    }
                }
                gdn_commits.push((l.phys, l.start, nacc + 1, ckpt_packed, force_flush));
            }
            self.gpu.commit_or_append_gdn_forest(&mut self.state, &gdn_commits);
        }
        self.gpu.mtp_reprime_batch(
            &mut self.pool, None, &rp_toks, &rp_pos, &rp_slots,
            mtp_kc_slab, mtp_vc_slab, mtp_qsa_slab, kv_stride,
        );

        let mut results: Vec<(usize, bool)> = Vec::with_capacity(p);
        // Per-lane (main_pos, nacc, emitted, bonus), index-aligned with ls, for the step-dump records.
        let mut lane_stats: Vec<(usize, usize, usize, u32)> = Vec::with_capacity(p);
        // Wave 11: Batch all rejected lanes' tiny `conv_state` restores into ONE single launch!
        if use_gdn_forest_ro {
            let mut conv_pairs: Vec<(usize, usize)> = Vec::with_capacity(p);
            for (lidx, l) in ls.iter().enumerate() {
                let (nacc, _) = lane_outcomes[lidx];
                if nacc + 1 != l.n {
                    conv_pairs.push((snapshot + l.start + nacc, l.phys));
                }
            }
            for &(phys, j, first_ring, src_conv) in &mid_ring_updates {
                let dst_slot = self.ring_ckpt_slot + phys * self.ring_ckpt_k + j;
                conv_pairs.push((src_conv, dst_slot));
                self.slot_ring_len[phys][j] = first_ring;
            }
            if !conv_pairs.is_empty() {
                self.gpu.copy_gdn_conv_slots_batch(&self.state, &conv_pairs);
            }
            for &(phys, first_ring) in &end_ring_updates {
                self.record_ring_ckpt(phys, phys, first_ring);
            }
        }
        for (lidx, l) in ls.iter().enumerate() {
            let (nacc, bonus) = lane_outcomes[lidx];
            if !use_gdn_forest_ro && nacc + 1 != l.n {
                self.gpu.copy_gdn_slot(&self.state, snapshot + l.start + nacc, l.phys);
            } else if nacc + 1 == l.n && l.start + nacc != ntot - 1 {
                // Non-last lane full-accept: GDN `s_state`/`conv_state` is already committed to
                // `l.phys`, while `ple_forward_snaps_ex` only commits column `ntot - 1` to main
                // PLE state — restore this lane's committed PLE state from its snapshot slot!
                self.gpu.ple_copy_slot(&self.state, snapshot + l.start + nacc, l.phys);
            }
            if !use_gdn_forest_ro {
                self.record_decode_ring_ckpts(l.phys, l.main_pos, nacc, snapshot + l.start);
            }

            let (new_toks, finished) = std::mem::take(&mut lane_emits[lidx]);
            let emit_count = new_toks.len();
            if p == 1 {
                let nd = neural_drafts_per_lane.min(l.drafts.len());
                self.mtp.record_step(nd as u64, nacc.min(nd) as u64, emit_count as u64);
                if let Some(mgr) = self.gpu.moe_tier.as_ref() {
                    mgr.observe_spec_round(nacc.min(nd), nd);
                }
            }
            {
                let cache = &mut self.slot_cache[l.phys];
                cache.push(l.committed);
                cache.extend_from_slice(&l.drafts[..nacc]);
                if finished {
                    if let Some(rec) = self.copy_rec.as_mut() {
                        let _ = rec.add_prompt(cache);
                    }
                }
            }
            {
                let lane = self.lanes[l.i].as_mut().unwrap();
                for &t in &new_toks {
                    let _ = lane.tx.send(TokEvent::Tok(t));
                    lane.hist_push(t);
                    lane.hist_trim();
                }
                lane.generated += emit_count;
                if !l.greedy {
                    lane.seed = splitmix64(l.step_key);
                }
                if !finished {
                    lane.last_tok = bonus;
                    lane.pos = l.main_pos + nacc + 1;
                    lane.mtp_pos = l.main_pos + nacc;
                } else {
                    lane.last_tok = *new_toks.last().unwrap_or(&l.committed);
                    lane.pos = l.main_pos + emit_count;
                }
            }
            // Telemetry parity with the chain path: the forest lane's step record reaches the
            // same spec-steps ring (acceptance curves must count forest-served lanes too).
            self.rec_step(SpecStepRec {
                greedy: l.greedy, pos: l.main_pos as u32, drafts: l.drafts.len() as u32, nacc: nacc as u32,
                emitted: emit_count as u32, round_ms: 0.0, verify_ms: 0.0,
                step_ms: step_t0.elapsed().as_secs_f32() * 1e3,
            });
            self.mtp_stat_drafts += l.drafts.len() as u64;
            self.mtp_stat_accepted += nacc as u64;
            self.mtp_stat_emitted += emit_count as u64;
            lane_stats.push((l.main_pos, nacc, emit_count, bonus));
            results.push((l.i, finished));
        }
        self.mtp_stat_steps += p as u64;     // p lane-steps served by...
        self.mtp_stat_verify_fwds += 1;      // ...ONE main-model forward — the batching win

        // BATCHED_MTP §0.4 (the telemetry gap): the forest previously ended with the two counters
        // and NO [mtp] line, so a run where every step took the forest branch never showed its
        // accept@k / tok-per-forward — exactly where a collapse would hide. Same cadence and
        // counters as the chain path, labeled with the pack geometry.
        if self.mtp_stat_steps % 50 == 0 {
            let acc = if self.mtp_stat_drafts > 0 {
                self.mtp_stat_accepted as f64 / self.mtp_stat_drafts as f64 * 100.0
            } else { 0.0 };
            let eff = self.mtp_stat_emitted as f64 / self.mtp_stat_verify_fwds as f64;
            crate::reprintln!("[mtp] steps={} drafts={} accepted={:.1}% emitted={} tok/verify_fwd={:.3} (forest p={} d={}) accept@k [{}]",
                      self.mtp_stat_steps, self.mtp_stat_drafts, acc,
                      self.mtp_stat_emitted, eff, p, depth, fmt_accept_by_depth(&self.mtp));
            crate::tel::publish_mtp(self.mtp_stat_steps, self.mtp_stat_drafts,
                                    self.mtp_stat_accepted, self.mtp_stat_emitted,
                                    self.mtp_stat_verify_fwds, depth, &self.mtp.hazard_counts());
            self.dump_accept_curve();
        }
        // Coverage parity (§0.4 divergence 2): with the step dump on, each packed lane's draft
        // top-k reaches the dump — a forest run no longer under-samples its own lanes. Target
        // coverage fields stay empty (the packed verify exposes no per-lane target top-k).
        if self.step_dump.is_some() {
            for (l, &(main_pos, nacc, emit_count, bonus)) in ls.iter().zip(lane_stats.iter()) {
                let mut dk_ids = Vec::with_capacity(l.cov.len() * 8);
                let mut dk_logit = Vec::with_capacity(l.cov.len() * 8);
                for tk in &l.cov {
                    for (t, v) in tk { dk_ids.push(*t); dk_logit.push(*v); }
                }
                if let Some(d) = self.step_dump.as_mut() {
                    let rec = crate::dflash2::stepdump::MtpStepRec {
                        step: self.mtp_stat_steps, pos: main_pos, committed: l.committed, depth,
                        drafts: l.drafts.clone(), p_draft: Vec::new(), resid: Vec::new(),
                        bonus, nacc, emitted: emit_count,
                        tgt_ids: Vec::new(), tgt_logit: Vec::new(), tgt_p1: Vec::new(), tgt_margin: Vec::new(),
                        draft_topk_ids: dk_ids, draft_topk_logit: dk_logit,
                        tgt_top20: Vec::new(),
                    };
                    d.record_mtp(&rec);
                }
            }
        }
        results
    }
}

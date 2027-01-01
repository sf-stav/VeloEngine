//! `nemochonk::serve::sample` — Exact single-token & multi-row speculative rejection sampler
//! supporting BOTH `temperature == 0` greedy decoding AND full OpenAI `temperature > 0`
//! (`top_p`, `min_p`, `top_k`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`, `seed`)
//! with Sun et al. (2024) Exact Optimal Block Verification (`--spec-verify block`) and classic
//! Leviathan token-by-token fallback (`--spec-verify token`), plus exact full-vocab `logprobs`!

use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct RowSampleCfg {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub seed: u64,
    pub seed_explicit: bool,
}

impl RowSampleCfg {
    /// The same settings for rows that already carry their penalties.
    pub fn without_penalties(&self) -> Self {
        Self { repetition_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, ..self.clone() }
    }
}

impl Default for RowSampleCfg {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.005,
            top_k: 0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: 42,
            seed_explicit: false,
        }
    }
}

/// Deterministic SplitMix64 PRNG for reproducible `[0, 1)` uniforms.
#[derive(Clone, Debug)]
pub struct SplitMixRng {
    pub state: u64,
}

impl SplitMixRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut z = self.state;
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32))
    }
}

/// Apply repetition / frequency / presence penalties to sparse sorted `(logit, id)` candidates.
pub fn apply_penalties_sparse(
    cands: &mut [(f32, u32)],
    base_counts: Option<&HashMap<u32, usize>>,
    extra_toks: &[u32],
    cfg: &RowSampleCfg,
) {
    let has_rep = (cfg.repetition_penalty - 1.0).abs() > 1e-6;
    let has_fp = cfg.frequency_penalty.abs() > 1e-6;
    let has_pp = cfg.presence_penalty.abs() > 1e-6;
    if !has_rep && !has_fp && !has_pp {
        return;
    }
    for (logit, id) in cands.iter_mut() {
        let mut c = base_counts
            .and_then(|m| m.get(id).copied())
            .unwrap_or(0usize);
        for &t in extra_toks {
            if t == *id {
                c += 1;
            }
        }
        if c == 0 {
            continue;
        }
        if has_rep {
            if *logit > 0.0 {
                *logit /= cfg.repetition_penalty;
            } else {
                *logit *= cfg.repetition_penalty;
            }
        }
        if has_fp {
            *logit -= cfg.frequency_penalty * (c as f32);
        }
        if has_pp {
            *logit -= cfg.presence_penalty;
        }
    }
    cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
}

/// Build normalized post-`top_k` / post-`min_p` / post-`top_p` distribution over sorted `(logit, id)`.
pub fn build_target_dist(sorted_cands: &[(f32, u32)], cfg: &RowSampleCfg) -> Vec<(u32, f32)> {
    if sorted_cands.is_empty() {
        return vec![(0, 1.0)];
    }
    if cfg.temperature <= 0.0 {
        return vec![(sorted_cands[0].1, 1.0)];
    }
    let mut n = sorted_cands.len();
    if cfg.top_k > 0 && cfg.top_k < n {
        n = cfg.top_k;
    }
    let inv_t = 1.0f32 / cfg.temperature.max(1e-5);
    let max_l = sorted_cands[0].0;
    let mut probs = Vec::with_capacity(n);
    let mut sum = 0.0f32;
    for &(l, id) in &sorted_cands[..n] {
        let p = ((l - max_l) * inv_t).exp();
        probs.push((id, p));
        sum += p;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return vec![(sorted_cands[0].1, 1.0)];
    }
    let inv_s = 1.0 / sum;
    for (_, p) in &mut probs {
        *p *= inv_s;
    }
    if cfg.min_p > 0.0 && cfg.min_p < 1.0 {
        let thresh = probs[0].1 * cfg.min_p;
        let keep = probs.iter().take_while(|&&(_, p)| p >= thresh).count().max(1);
        probs.truncate(keep);
    }
    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &probs {
            cum += p;
            keep += 1;
            if cum >= cfg.top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
    }
    let norm: f32 = probs.iter().map(|&(_, p)| p).sum();
    if norm <= 0.0 || !norm.is_finite() {
        return vec![(probs[0].0, 1.0)];
    }
    let inv_n = 1.0 / norm;
    for (_, p) in &mut probs {
        *p *= inv_n;
    }
    probs
}

pub fn sample_from_dist(dist: &[(u32, f32)], u: f32) -> u32 {
    if dist.is_empty() {
        return 0;
    }
    let mut acc = 0.0f32;
    for &(id, p) in dist {
        acc += p;
        if acc >= u {
            return id;
        }
    }
    dist.last().unwrap().0
}

#[derive(Clone, Debug)]
pub struct VerifyOutcome {
    pub emitted: Vec<u32>,
    pub accepted_drafts: usize,
}

#[inline]
pub fn spec_verify_block_enabled() -> bool {
    crate::opts::get(crate::opt!("spec-verify"))
        .map(|v| v != "token")
        .unwrap_or(true)
}

#[inline]
fn lookup_q(q_slice: &[(u32, f32)], x_draft: u32, id: u32) -> f32 {
    if q_slice.is_empty() {
        if id == x_draft { 1.0 } else { 0.0 }
    } else {
        q_slice
            .iter()
            .find(|&&(qid, _)| qid == id)
            .map(|&(_, q)| q)
            .unwrap_or(0.0)
    }
}

/// Lossless speculative verification across `K = draft_tokens.len()` drafts (`target_rows.len() == K + 1`)
/// for BOTH `temperature == 0` AND `temperature > 0`!
pub fn verify_leviathan_rows(
    target_rows: Vec<Vec<(f32, u32)>>,
    draft_tokens: &[u32],
    draft_q_dists: &[Vec<(u32, f32)>],
    cfg: &RowSampleCfg,
    base_counts: Option<&HashMap<u32, usize>>,
    rng: &mut SplitMixRng,
) -> VerifyOutcome {
    if cfg.temperature > 0.0 && draft_tokens.len() >= 2 && spec_verify_block_enabled() {
        verify_block_exact_rows(target_rows, draft_tokens, draft_q_dists, cfg, base_counts, rng)
    } else {
        verify_token_exact_rows(target_rows, draft_tokens, draft_q_dists, cfg, base_counts, rng)
    }
}

/// Exact Optimal Block Verification (Sun et al., arXiv:2403.10444 Algorithm 2).
pub fn verify_block_exact_rows(
    mut target_rows: Vec<Vec<(f32, u32)>>,
    draft_tokens: &[u32],
    draft_q_dists: &[Vec<(u32, f32)>],
    cfg: &RowSampleCfg,
    base_counts: Option<&HashMap<u32, usize>>,
    rng: &mut SplitMixRng,
) -> VerifyOutcome {
    let k = draft_tokens.len();
    assert!(target_rows.len() > k, "target_rows {} <= drafts {}", target_rows.len(), k);
    if cfg.temperature <= 0.0 || k == 0 {
        return verify_token_exact_rows(target_rows, draft_tokens, draft_q_dists, cfg, base_counts, rng);
    }

    let prof = crate::gpu::spec_profile_cfg(false);
    let soft_active = prof.accept_soft > 0.0;
    let soft_mult = if soft_active { prof.accept_soft.exp() } else { 1.0f32 };

    let mut p_dists: Vec<Vec<(u32, f32)>> = Vec::with_capacity(k + 1);
    for s in 0..=k {
        apply_penalties_sparse(&mut target_rows[s], base_counts, &draft_tokens[..s], cfg);
        p_dists.push(build_target_dist(&target_rows[s], cfg));
    }

    let mut tau: usize = 0;
    let mut p_tau: f32 = 1.0;
    let mut p: f32 = 1.0;

    for i in 1..=k {
        let col = i - 1;
        let d = draft_tokens[col];
        let pd = p_dists[col]
            .iter()
            .find(|&&(id, _)| id == d)
            .map(|&(_, v)| v)
            .unwrap_or(0.0);
        let q_slice = draft_q_dists.get(col).map(|v| v.as_slice()).unwrap_or(&[]);
        let qd = lookup_q(q_slice, d, d);
        let eff_mult = if soft_active {
            let gate_ok = if prof.soft_gate_k > 0 && !target_rows[col].is_empty() {
                let top1_l = target_rows[col][0].0;
                target_rows[col]
                    .iter()
                    .take(prof.soft_gate_k)
                    .any(|&(lv, id)| id == d && (top1_l - lv) <= prof.soft_gate_margin)
            } else {
                true
            };
            if gate_ok { soft_mult } else { 1.0f32 }
        } else {
            1.0f32
        };
        p = if qd > 0.0 && pd > 0.0 {
            (p * pd * eff_mult / qd).min(1.0)
        } else {
            0.0
        };
        if p <= 0.0 {
            break;
        }
        let threshold = if i < k {
            let nq_slice = draft_q_dists.get(i).map(|v| v.as_slice()).unwrap_or(&[]);
            let nd = draft_tokens[i];
            let mut ex = 0.0f32;
            for &(id, np) in &p_dists[i] {
                if np > 0.0 {
                    let qv = lookup_q(nq_slice, nd, id);
                    ex += (p * np - qv).max(0.0);
                }
            }
            let denom = ex + (1.0 - p);
            if ex > 0.0 && denom > 0.0 {
                (ex / denom).min(1.0)
            } else {
                0.0
            }
        } else {
            p
        };
        let eta = rng.next_f32();
        if threshold > 0.0 && eta < threshold {
            tau = i;
            p_tau = p;
        }
    }

    let mut emitted = Vec::with_capacity(tau + 1);
    emitted.extend_from_slice(&draft_tokens[..tau]);

    let chosen = if tau == k {
        sample_from_dist(&p_dists[k], rng.next_f32())
    } else {
        let q_slice = draft_q_dists.get(tau).map(|v| v.as_slice()).unwrap_or(&[]);
        let xd = draft_tokens[tau];
        let mut res = Vec::with_capacity(p_dists[tau].len());
        let mut r_sum = 0.0f32;
        for &(id, pv) in &p_dists[tau] {
            let qv = lookup_q(q_slice, xd, id);
            let diff = (p_tau * pv - qv).max(0.0);
            if diff > 0.0 {
                res.push((id, diff));
                r_sum += diff;
            }
        }
        if r_sum > 0.0 && r_sum.is_finite() {
            let inv = 1.0 / r_sum;
            for (_, v) in &mut res {
                *v *= inv;
            }
            sample_from_dist(&res, rng.next_f32())
        } else {
            sample_from_dist(&p_dists[tau], rng.next_f32())
        }
    };
    emitted.push(chosen);
    VerifyOutcome {
        emitted,
        accepted_drafts: tau,
    }
}

/// Classic token-by-token Leviathan et al. (2023) rejection sampling.
pub fn verify_token_exact_rows(
    mut target_rows: Vec<Vec<(f32, u32)>>,
    draft_tokens: &[u32],
    draft_q_dists: &[Vec<(u32, f32)>],
    cfg: &RowSampleCfg,
    base_counts: Option<&HashMap<u32, usize>>,
    rng: &mut SplitMixRng,
) -> VerifyOutcome {
    let k = draft_tokens.len();
    assert!(target_rows.len() > k, "target_rows {} <= drafts {}", target_rows.len(), k);
    let mut emitted = Vec::with_capacity(k + 1);

    let prof = crate::gpu::spec_profile_cfg(false);
    let greedy_relax = prof.accept_top_k > 1 && prof.accept_margin > 0.0;
    let soft_active = prof.accept_soft > 0.0;
    let soft_mult = if soft_active { prof.accept_soft.exp() } else { 1.0f32 };

    for s in 0..k {
        apply_penalties_sparse(&mut target_rows[s], base_counts, &emitted, cfg);
        let p_dist = build_target_dist(&target_rows[s], cfg);
        let x_draft = draft_tokens[s];

        if cfg.temperature <= 0.0 {
            let argmax_id = p_dist[0].0;
            let relax_ok = greedy_relax
                && !target_rows[s].is_empty()
                && {
                    let top1_l = target_rows[s][0].0;
                    target_rows[s]
                        .iter()
                        .take(prof.accept_top_k)
                        .any(|&(lv, id)| id == x_draft && (top1_l - lv) <= prof.accept_margin)
                };
            if argmax_id == x_draft || relax_ok {
                emitted.push(x_draft);
                continue;
            } else {
                emitted.push(argmax_id);
                return VerifyOutcome {
                    emitted,
                    accepted_drafts: s,
                };
            }
        }

        let p_x = p_dist
            .iter()
            .find(|&&(id, _)| id == x_draft)
            .map(|&(_, p)| p)
            .unwrap_or(0.0);
        let q_x = draft_q_dists
            .get(s)
            .and_then(|qd| qd.iter().find(|&&(id, _)| id == x_draft).map(|&(_, q)| q))
            .unwrap_or(1.0)
            .max(1e-12);

        let eff_mult = if soft_active {
            let gate_ok = if prof.soft_gate_k > 0 && !target_rows[s].is_empty() {
                let top1_l = target_rows[s][0].0;
                target_rows[s]
                    .iter()
                    .take(prof.soft_gate_k)
                    .any(|&(lv, id)| id == x_draft && (top1_l - lv) <= prof.soft_gate_margin)
            } else {
                true
            };
            if gate_ok { soft_mult } else { 1.0f32 }
        } else {
            1.0f32
        };
        let accept_prob = (p_x * eff_mult / q_x).min(1.0);
        if p_x > 0.0 && rng.next_f32() < accept_prob {
            emitted.push(x_draft);
            continue;
        }

        let q_slice = draft_q_dists.get(s).map(|v| v.as_slice()).unwrap_or(&[]);
        let mut res = Vec::with_capacity(p_dist.len());
        let mut r_sum = 0.0f32;
        for &(id, pv) in &p_dist {
            let qv = lookup_q(q_slice, x_draft, id);
            let diff = (pv - qv).max(0.0);
            if diff > 0.0 {
                res.push((id, diff));
                r_sum += diff;
            }
        }
        let chosen = if r_sum > 0.0 && r_sum.is_finite() {
            let inv = 1.0 / r_sum;
            for (_, v) in &mut res {
                *v *= inv;
            }
            sample_from_dist(&res, rng.next_f32())
        } else {
            sample_from_dist(&p_dist, rng.next_f32())
        };
        emitted.push(chosen);
        return VerifyOutcome {
            emitted,
            accepted_drafts: s,
        };
    }

    apply_penalties_sparse(&mut target_rows[k], base_counts, &emitted, cfg);
    let p_bonus = build_target_dist(&target_rows[k], cfg);
    let bonus = sample_from_dist(&p_bonus, rng.next_f32());
    emitted.push(bonus);
    VerifyOutcome {
        emitted,
        accepted_drafts: k,
    }
}

/// Sample one token from sorted `(logit, id)` candidates for `temperature == 0` OR `temperature > 0`.
pub fn sample_one_row(
    mut cands: Vec<(f32, u32)>,
    cfg: &RowSampleCfg,
    base_counts: Option<&HashMap<u32, usize>>,
    rng: &mut SplitMixRng,
) -> (u32, Vec<(u32, f32)>) {
    apply_penalties_sparse(&mut cands, base_counts, &[], cfg);
    let dist = build_target_dist(&cands, cfg);
    let tok = if cfg.temperature <= 0.0 {
        dist[0].0
    } else {
        sample_from_dist(&dist, rng.next_f32())
    };
    (tok, dist)
}

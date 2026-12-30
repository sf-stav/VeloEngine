//! Speculative budget allocator, per-depth confidence calibration (`cal_j`), MMA/CUDA-graph bucket
//! pricing (`G = ceil_verify_bucket(M)`), right-censored geometric Survival-MLE hazard controller,
//! concave water-filling across up to 32 active lanes, and `--spec-lanes-max auto` crossover meter
//! (`ST-SPEC-015`, `ST-SPEC-052`, `ST-SPEC-053`, `ST-SPEC-031`, `ST-SERV-005`).

const NB: usize = 16;
const MAX_D: usize = 16;

/// Discrete CUDA-graph / MMA verify row buckets used for `BudgetSpec` pricing (`G = ceil_bucket(M)`).
pub const NC_VERIFY_BUCKETS: [usize; 14] = [1, 2, 3, 4, 5, 6, 8, 12, 16, 20, 24, 32, 48, 64];

/// Snap verify token count `m_rows` up to the smallest enclosing verify graph/MMA bucket.
#[inline]
pub fn ceil_verify_bucket(m_rows: usize) -> usize {
    let m = m_rows.max(1);
    for &b in &NC_VERIFY_BUCKETS {
        if m <= b {
            return b;
        }
    }
    m
}

/// Right-censored geometric hazard estimator (`ST-SPEC-015`): for each round producing `accepted`
/// out of `drafted` proposed tokens, exact uncensored exposure is `min(accepted + 1, drafted)` so
/// full-block acceptances (`accepted == drafted`) never bias `alpha = sum(acc) / sum(exp)` downward.
#[derive(Clone, Debug)]
pub struct SurvivalEstimator {
    eff_acc: [f64; 2],
    eff_exp: [f64; 2],
}

impl Default for SurvivalEstimator {
    fn default() -> Self {
        Self {
            // Prior: 0.72 greedy (`idx 1`), 0.58 sampled (`idx 0`) with light pseudocount = 6.0
            eff_acc: [3.48, 4.32],
            eff_exp: [6.0, 6.0],
        }
    }
}

impl SurvivalEstimator {
    #[inline]
    pub fn observe(&mut self, is_greedy: bool, accepted: usize, drafted: usize) {
        if drafted == 0 {
            return;
        }
        let gi = usize::from(is_greedy);
        let exp = (accepted + 1).min(drafted) as f64;
        let acc = (accepted.min(drafted)) as f64;
        let w = 0.08f64;
        self.eff_acc[gi] = self.eff_acc[gi] * (1.0 - w) + acc * w;
        self.eff_exp[gi] = self.eff_exp[gi] * (1.0 - w) + exp * w;
    }

    #[inline]
    pub fn alpha(&self, is_greedy: bool) -> f64 {
        let gi = usize::from(is_greedy);
        (self.eff_acc[gi] / self.eff_exp[gi].max(1e-6)).clamp(0.15, 0.96)
    }
}

/// Select DFlash2 `(blk_len, cap)` from right-censored geometric Survival-MLE `alpha`, aligned
/// to captured bucket sizes `{3, 4, 5, 7, 11, 15}` (clamped to `[1, d_block - 1]` and `max_room`).
pub fn select_df2_window_survival(
    d_block: usize,
    max_room: usize,
    alpha: f64,
    verify_slope_ratio: f64,
) -> (usize, usize) {
    let cap_max = max_room.min(d_block.saturating_sub(1)).max(1);
    let cand_caps: [usize; 6] = [3, 4, 5, 7, 11, 15];
    let mut best_cap = cap_max.min(if d_block >= 16 { 7 } else { 4 });
    let mut best_tps = -1.0f64;

    let slope = verify_slope_ratio.clamp(0.01, 0.25);
    for &c_raw in &cand_caps {
        let cap = c_raw.min(cap_max);
        if cap == 0 {
            continue;
        }
        // Geometric series E[1 + A] = 1 + sum_{j=1..cap} alpha^j
        let mut ea = 1.0f64;
        let mut pow_a = alpha;
        for _ in 0..cap {
            ea += pow_a;
            pow_a *= alpha;
        }
        let g = ceil_verify_bucket(1 + cap);
        let cost = 1.0 + slope * ((g.saturating_sub(1)) as f64);
        let tps = ea / cost.max(1.0);
        if tps > best_tps {
            best_tps = tps;
            best_cap = cap;
        }
    }

    let blk = if best_cap <= 4 && d_block >= 5 {
        5
    } else if best_cap <= 7 && d_block >= 8 {
        8
    } else if best_cap <= 11 && d_block >= 12 {
        12
    } else {
        d_block.min(best_cap + 1).max(2)
    };
    (blk, best_cap.min(blk - 1))
}

/// Mode for `--spec-lanes-max`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecLanesMode {
    /// Measure speculative batched throughput vs plain M=B step rate and switch automatically.
    Auto,
    /// Fixed hard cap on active concurrent lanes using speculation.
    Cap(usize),
}

impl SpecLanesMode {
    pub fn from_cli() -> Self {
        let val = crate::opts::get(crate::opt!("spec-lanes-max"))
            .unwrap_or_else(|| "auto".to_string())
            .trim()
            .to_ascii_lowercase();
        match val.as_str() {
            "" | "auto" | "v1" | "v2" => Self::Auto,
            _ => val
                .parse::<usize>()
                .map(|c| Self::Cap(c.clamp(0, 32)))
                .unwrap_or(Self::Auto),
        }
    }
}

/// Online calibrated draft-length & verify-cost policy shared by scheduler decode rounds.
#[derive(Clone, Debug)]
pub struct SpecPolicy {
    /// Confidence bucket `(acc_ema, tried_ema)` over `[0, 1)`.
    acc: [(f64, f64); NB],
    /// BudgetSpec per-depth ratio `(real_acc, pred_acc)` for `cal_j` in `[0.75, 1.15]`.
    depth_cal: [(f64, f64); MAX_D],
    /// Online linear verify-cost model `verify_ms(m) ~= v_base + v_slope * (m - 1)`.
    pub v_base: f64,
    pub v_slope: f64,
    pub draft_ms: f64,
    /// Empirical rate EWMA per `(busy_lanes_idx 0..=32, greedy 0/1, arm 0=plain, 1=spec)` (`tok/ms`).
    arm_rate: [[[f64; 2]; 2]; 33],
    arm_steps: [[[u64; 2]; 2]; 33],
    cur_arm: [usize; 2],
    steps_in_arm: [u64; 2],
    /// Right-censored geometric hazard tracker (`ST-SPEC-015`).
    pub survival: SurvivalEstimator,
}

#[inline]
fn conf_bucket(c: f32) -> usize {
    ((c.clamp(0.0, 0.999_999) as f64) * (NB as f64)) as usize
}

impl SpecPolicy {
    pub fn new(v_base_ms: f64, v_slope_ms: f64, draft_ms: f64) -> Self {
        let mut acc = [(0.0, 0.0); NB];
        for (b, slot) in acc.iter_mut().enumerate() {
            let mid = (b as f64 + 0.5) / (NB as f64);
            *slot = (4.0 * mid * 0.9, 4.0);
        }
        Self {
            acc,
            depth_cal: [(8.0, 8.0); MAX_D],
            v_base: v_base_ms.max(1.0),
            v_slope: v_slope_ms.max(0.05),
            draft_ms: draft_ms.max(0.1),
            arm_rate: [[[0.0; 2]; 2]; 33],
            arm_steps: [[[0; 2]; 2]; 33],
            cur_arm: [1, 1],
            steps_in_arm: [0, 0],
            survival: SurvivalEstimator::default(),
        }
    }

    #[inline]
    pub fn verify_ms(&self, m_rows: usize) -> f64 {
        let g = ceil_verify_bucket(m_rows);
        self.v_base + self.v_slope * (g.saturating_sub(1) as f64)
    }

    #[inline]
    pub fn observe_survival(&mut self, is_greedy: bool, accepted: usize, drafted: usize) {
        self.survival.observe(is_greedy, accepted, drafted);
    }

    #[inline]
    pub fn recommend_df2_window(&self, d_block: usize, max_room: usize, is_greedy: bool) -> (usize, usize) {
        let alpha = self.survival.alpha(is_greedy);
        let slope_ratio = self.v_slope / self.v_base.max(1.0);
        select_df2_window_survival(d_block, max_room, alpha, slope_ratio)
    }

    #[inline]
    pub fn est_accept(&self, conf: f32, depth: usize) -> f64 {
        let (a, n) = self.acc[conf_bucket(conf)];
        let base = (a / n.max(1e-6)).clamp(0.0, 1.0);
        let (r, p) = self.depth_cal[depth.min(MAX_D - 1)];
        let cal_j = (r / p.max(1e-3)).clamp(0.75, 1.15);
        (base * cal_j).clamp(0.0, 1.0)
    }

    pub fn observe_confs_only(&mut self, confs: &[f32], accepted: usize) {
        let w = 0.08f64;
        for (j, &c) in confs.iter().enumerate() {
            let pred = self.est_accept(c, j);
            let real = if j < accepted { 1.0 } else { 0.0 };
            let b = conf_bucket(c);
            self.acc[b].0 = self.acc[b].0 * (1.0 - w) + real * 4.0 * w;
            self.acc[b].1 = self.acc[b].1 * (1.0 - w) + 4.0 * w;
            let dc = &mut self.depth_cal[j.min(MAX_D - 1)];
            dc.0 = dc.0 * (1.0 - w) + real * 8.0 * w;
            dc.1 = dc.1 * (1.0 - w) + pred * 8.0 * w;
            if j >= accepted {
                break;
            }
        }
    }

    /// Observe outcome of one speculative round (`accepted` out of `confs.len()` drafted tokens)
    /// and update `cal_j`, confidence buckets, verify linear cost curve, and `S-C4XOVER` arm meter.
    pub fn observe_spec_round(
        &mut self,
        busy_lanes: usize,
        is_greedy: bool,
        m_verify_rows: usize,
        confs: &[f32],
        accepted: usize,
        wall_ms: f64,
        delivered_tokens: usize,
    ) {
        if !confs.is_empty() {
            self.observe_confs_only(confs, accepted);
            self.survival.observe(is_greedy, accepted, confs.len());
        }
        if wall_ms > 0.1 {
            let g = ceil_verify_bucket(m_verify_rows);
            let err = wall_ms - self.draft_ms - self.verify_ms(m_verify_rows);
            if g <= 2 {
                self.v_base = (self.v_base + 0.05 * err).clamp(2.0, 200.0);
            } else {
                self.v_base = (self.v_base + 0.02 * err).clamp(2.0, 200.0);
                let step_s = err / (g - 1) as f64;
                self.v_slope = (self.v_slope + 0.03 * step_s).clamp(0.05, 10.0);
            }
            self.observe_arm(1, is_greedy, busy_lanes, delivered_tokens, wall_ms);
        }
    }

    #[inline]
    fn arm_bucket(busy_lanes: usize) -> usize {
        let bl = busy_lanes.clamp(1, 32);
        if bl <= 8 {
            bl
        } else if bl <= 12 {
            10
        } else {
            14
        }
    }

    pub fn observe_arm(
        &mut self,
        arm: usize,
        is_greedy: bool,
        busy_lanes: usize,
        delivered_tokens: usize,
        wall_ms: f64,
    ) {
        if wall_ms <= 0.05 {
            return;
        }
        let bl = Self::arm_bucket(busy_lanes);
        let gi = usize::from(is_greedy);
        let tok_ms = (delivered_tokens as f64) / wall_ms;
        let prev = self.arm_rate[bl][gi][arm];
        self.arm_rate[bl][gi][arm] = if prev <= 0.0 || self.arm_steps[bl][gi][arm] < 4 {
            let n = (self.arm_steps[bl][gi][arm] + 1) as f64;
            prev + (tok_ms - prev) / n
        } else {
            prev * 0.90 + tok_ms * 0.10
        };
        self.arm_steps[bl][gi][arm] += 1;
        crate::metrics::spec_arm_charge(arm, wall_ms, delivered_tokens as f64);
        crate::metrics::spec_lanes_measured(arm, self.arm_rate[bl][gi][arm] * 1e3);
    }

    /// Decide whether concurrent step at `busy_lanes` uses speculation (`true`) or plain batched
    /// `1`-tok/lane (`false`), keeping `<= 8` lanes always speculative, `>= 16` always plain
    /// single-read batched (`M <= 32`), and probing `9..=15` in 2 coarse buckets (`S-C4XOVER`).
    pub fn should_speculate_batched(
        &mut self,
        busy_lanes: usize,
        is_greedy: bool,
        mode: SpecLanesMode,
    ) -> bool {
        let bl_raw = busy_lanes.clamp(1, 32);
        match mode {
            SpecLanesMode::Cap(cap) => bl_raw <= cap,
            SpecLanesMode::Auto => {
                if bl_raw <= 8 {
                    return true;
                }
                if bl_raw >= 16 {
                    return false;
                }
                let bl = Self::arm_bucket(bl_raw);
                let gi = usize::from(is_greedy);
                self.steps_in_arm[gi] += 1;
                let s_spec = self.arm_steps[bl][gi][1];
                let s_plain = self.arm_steps[bl][gi][0];
                if s_plain < 4 {
                    self.cur_arm[gi] = 0;
                    return false;
                }
                if s_spec < 4 {
                    self.cur_arm[gi] = 1;
                    return true;
                }
                let r_spec = self.arm_rate[bl][gi][1] * 1e3;
                let r_plain = self.arm_rate[bl][gi][0] * 1e3;
                crate::metrics::spec_lanes_decision(r_spec, r_plain, 1.0, bl_raw);
                if self.steps_in_arm[gi] >= 384 {
                    self.steps_in_arm[gi] = 0;
                    let alt = 1 - self.cur_arm[gi];
                    crate::metrics::spec_lanes_probe(alt);
                    self.cur_arm[gi] = alt;
                    return alt == 1;
                }
                let want = if self.cur_arm[gi] == 1 {
                    usize::from(r_spec * 1.03 >= r_plain)
                } else {
                    usize::from(r_spec >= r_plain * 1.02)
                };
                if want != self.cur_arm[gi] && self.steps_in_arm[gi] >= 12 {
                    self.cur_arm[gi] = want;
                    self.steps_in_arm[gi] = 0;
                    crate::metrics::spec_lanes_switch(want);
                }
                self.cur_arm[gi] == 1
            }
        }
    }

    /// Global concave water-filling over active lanes (`ST-SPEC-053`, `ST-SPEC-031`): given per-lane
    /// `max_drafts[b]`, predicted confidences `confs_opt[b]` (or `None` to use average curve), and
    /// total verify row budget `verify_budget` (`<= NC_MAX_VERIFY`), assigns `L_r in 0..=max_drafts[b]`
    /// such that `sum_b (1 + L_r) <= verify_budget` and expected net tokens/step is maximized!
    pub fn allocate_ragged_lengths(
        &self,
        max_drafts: &[usize],
        confs_opt: &[Option<&[f32]>],
        verify_budget: usize,
    ) -> Vec<usize> {
        let b_cnt = max_drafts.len();
        if b_cnt == 0 {
            return Vec::new();
        }
        let mut l_out = vec![0usize; b_cnt];
        let mut rem_rows = verify_budget.saturating_sub(b_cnt);
        let mut marginal_p = vec![1.0f64; b_cnt];

        // Greedy water-filling: at each step add 1 draft slot to the lane with highest marginal
        // acceptance `P(accept up to L_r + 1)` while above cost threshold (`v_slope / v_base`).
        while rem_rows > 0 {
            let mut best_b = None;
            let mut best_gain = 0.0f64;
            for b in 0..b_cnt {
                let d = l_out[b];
                if d >= max_drafts[b] {
                    continue;
                }
                let step_p = match confs_opt.get(b).and_then(|c| *c) {
                    Some(cs) if d < cs.len() => self.est_accept(cs[d], d),
                    _ => self.est_accept(0.68, d),
                };
                let gain = marginal_p[b] * step_p;
                if gain > best_gain {
                    best_gain = gain;
                    best_b = Some((b, gain));
                }
            }
            let Some((b, gain)) = best_b else {
                break;
            };
            // BudgetSpec (`ST-SPEC-052`): within the active graph bucket (`G(M+1) == G(M)`), extra
            // verify rows cost 0 marginal verify time, so fill free padding slots proactively.
            let cur_m = b_cnt + l_out.iter().sum::<usize>();
            let cur_g = ceil_verify_bucket(cur_m);
            let next_g = ceil_verify_bucket(cur_m + 1);
            let min_worthwhile = if next_g == cur_g {
                0.04
            } else {
                let d_ms = self.verify_ms(cur_m + 1) - self.verify_ms(cur_m);
                (d_ms / self.verify_ms(cur_m).max(1.0)).clamp(0.08, 0.45)
            };
            if gain < min_worthwhile {
                break;
            }
            l_out[b] += 1;
            marginal_p[b] = gain;
            rem_rows -= 1;
        }
        l_out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budgetspec_bucket_fills_free_padding_slots() {
        let mut pol = SpecPolicy::new(40.0, 2.5, 1.0);
        // Prime confidence 0.80 -> p ~= 0.72
        for _ in 0..8 {
            pol.observe_confs_only(&[0.80, 0.80, 0.80], 3);
        }
        // B=4 lanes, budget=12 -> bucket at M=8..12 allows filling free padding slots cleanly
        let confs = vec![0.80f32; 8];
        let refs = vec![Some(confs.as_slice()); 4];
        let alloc = pol.allocate_ragged_lengths(&[4, 4, 4, 4], &refs, 12);
        assert_eq!(alloc.iter().sum::<usize>(), 8);
    }

    #[test]
    fn survival_mle_unbiased_on_right_censored_all_accepts() {
        let mut est = SurvivalEstimator::default();
        // Repeated full-block acceptances (accepted == drafted == 7) at T > 0 must drive alpha -> ~0.87+
        for _ in 0..64 {
            est.observe(false, 7, 7);
        }
        let alpha_t_gt_0 = est.alpha(false);
        assert!(
            alpha_t_gt_0 >= 0.85,
            "right-censored full accepts must lift alpha toward 1.0, got {alpha_t_gt_0:.3}"
        );
        // Window selector chooses deep window on high alpha and tight window on low prose alpha
        let (_, cap_high) = select_df2_window_survival(16, 15, alpha_t_gt_0, 0.04);
        let (_, cap_low) = select_df2_window_survival(16, 15, 0.42, 0.06);
        assert!(cap_high >= 11 && cap_low <= 4);
    }
}

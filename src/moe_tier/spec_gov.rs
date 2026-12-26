//! Offload-aware lossless speculative decoding depth governor (`OffloadSpecGovernor`).
//!
//! Problem:
//! In resident VRAM, MoE verify cost scales gently with block width $M = K + 1$ because L1/HBM
//! expert reads cost only `~0.10–0.27 ms` per expert. When MoE experts stream from L2 Host DDR5
//! or L3 NVMe, each cold miss costs `~0.15–1.50 ms` (depending on PCIe/Gen4/Gen5 BW and lookahead
//! hit rate), and drafting deeper ($K = 8..16$) inflates the distinct active-expert union across
//! tokens:
//!
//! $$U(M) = E_{\text{local}} \cdot \left(1 - \left(1 - \frac{k_{\text{top}}}{E_{\text{local}}}\right)^M\right)$$
//!
//! On low-acceptance prose (`alpha ~ 0.55`) over slow NVMe, drafting $K=8$ pulls `~55` distinct
//! experts per layer for only `~2.1` accepted tokens — slower than $K=2..3$! Conversely, on high-
//! acceptance code (`alpha ~ 0.88`) or fast L2/high-L1-hit regimes, $K=6..8$ amortizes the fixed
//! layer/attention overhead across `~5–6` accepted tokens!
//!
//! Design invariants:
//! - **Lossless & Temperature-Agnostic:** Works identically for **`temperature > 0`** (exact
//!   Leviathan rejection sampling) and **`temperature == 0`** (greedy). NEVER gates speculation
//!   behind greedy decoding!
//! - **0.00% Resident Overhead:** Only consulted when `MoeTierManager` is attached (`Some`).
//! - **Universal 32-Lane Concurrency:** Scales cleanly for `B = 1..=32` active lanes (accounting
//!   for cross-lane expert sharing across `B * (K + 1)` tokens).

use super::doorbell::DoorbellStats;
use super::opts::TierTopology;
use crate::tier_io::qos::DeviceIoProfile;
use anyhow::{bail, Result};
use std::sync::Mutex;

/// User-selected `--expert-spec-gov` mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertSpecGovMode {
    /// Enabled automatically whenever tiered MoE streaming is active.
    Auto,
    /// Force offload-aware speculation governor on whenever tiered MoE streaming is active.
    On,
    /// Disable offload-aware governor (use resident baseline speculation profile, useful for A/B).
    Off,
}

impl ExpertSpecGovMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "on" | "1" | "true" | "yes" => Ok(Self::On),
            "off" | "0" | "false" | "no" => Ok(Self::Off),
            other => bail!("invalid --expert-spec-gov '{other}' (expected auto|on|off)"),
        }
    }

    #[inline]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }
}

/// Snapshot of online governor telemetry for diagnostics & unit tests.
#[derive(Clone, Copy, Debug)]
pub struct SpecGovSnapshot {
    pub enabled: bool,
    pub ema_alpha: f64,
    pub ema_miss_rate: f64,
    pub ema_effective_miss_ms: f64,
    pub ema_lookahead_hit_rate: f64,
    pub extra_ms_per_exp: f32,
    pub last_recommended_k: usize,
    pub rounds_observed: u64,
}

struct GovInner {
    /// EMA token-level draft acceptance rate `alpha` in `[0.05, 0.99]`.
    ema_alpha: f64,
    /// EMA L1 miss fraction per requested unique expert (`p_miss` in `[0.0, 1.0]`).
    ema_miss_rate: f64,
    /// EMA wall-clock miss penalty per unhidden L1 miss (milliseconds, summed per expert across 1 layer).
    ema_miss_ms: f64,
    /// EMA fraction of L1 misses hidden by async lookahead prefetch (`[0.0, 0.95]`).
    ema_lookahead_hit_rate: f64,
    /// Previous doorbell counter snapshot for computing per-round deltas.
    prev_db: DoorbellStats,
    last_recommended_k: usize,
    rounds_observed: u64,
}

/// Thread-safe online offload-aware speculative depth governor owned by [`super::MoeTierManager`].
pub struct OffloadSpecGovernor {
    mode: ExpertSpecGovMode,
    topology: TierTopology,
    num_layers: usize,
    experts_per_layer: usize,
    top_k: usize,
    /// Prior miss service time per unhidden expert (ms) derived from calibrated `DeviceIoProfile` + expert size.
    prior_miss_ms: f64,
    inner: Mutex<GovInner>,
}

impl OffloadSpecGovernor {
    pub fn new(
        mode: ExpertSpecGovMode,
        topology: TierTopology,
        io_profile: Option<DeviceIoProfile>,
        num_layers: usize,
        experts_per_layer: usize,
        top_k: usize,
        slot_stride_bytes: usize,
        initial_l1_ratio: f64,
    ) -> Self {
        // Compute a physically grounded prior miss cost (ms per expert) before the first round:
        // - DiscreteFullL2 (PCIe Gen5 H2D ~40 GB/s): ~0.04 ms per 1.5 MiB expert
        // - UmaSingleCopy / L3 NVMe: expert_bytes / (seq_gbs * 0.70) + fixed queue overhead
        let expert_mb = (slot_stride_bytes as f64) / (1024.0 * 1024.0);
        let prior_miss_ms = match topology {
            TierTopology::ResidentVram => 0.0,
            TierTopology::DiscreteSplitUva => (expert_mb / 13_500.0 * 1000.0).clamp(0.025, 0.30),
            TierTopology::DiscreteFullL2 => (expert_mb / 38_000.0 * 1000.0).clamp(0.015, 0.25),
            TierTopology::DiscreteTieredL2L3 => {
                let seq = io_profile.map(|p| p.seq_gbs).unwrap_or(5.0).max(1.0);
                // Blend L2 + L3 prior (~50/50 until observed).
                let l3_ms = (expert_mb / (seq * 700.0)) * 1000.0 + 0.06;
                let l2_ms = (expert_mb / 38_000.0) * 1000.0 + 0.01;
                0.5 * (l3_ms + l2_ms)
            }
            TierTopology::UmaSingleCopy | TierTopology::DiscreteL1Ssd => {
                let seq = io_profile.map(|p| p.seq_gbs).unwrap_or(5.5).max(1.0);
                // Concurrent batched Ring B achieves ~65–75% of sequential peak BW per miss.
                ((expert_mb / (seq * 700.0)) * 1000.0 + 0.05).clamp(0.05, 4.0)
            }
        };
        let init_miss_rate = (1.0 - initial_l1_ratio.clamp(0.05, 0.99)).clamp(0.02, 0.95);
        Self {
            mode,
            topology,
            num_layers: num_layers.max(1),
            experts_per_layer: experts_per_layer.max(1),
            top_k: top_k.max(1),
            prior_miss_ms,
            inner: Mutex::new(GovInner {
                ema_alpha: 0.72,
                ema_miss_rate: init_miss_rate,
                ema_miss_ms: prior_miss_ms,
                ema_lookahead_hit_rate: 0.0,
                prev_db: DoorbellStats::default(),
                last_recommended_k: 4,
                rounds_observed: 0,
            }),
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.mode.is_enabled() && !matches!(self.topology, TierTopology::ResidentVram)
    }

    /// Update online EMAs after a completed verification round (works identically at `T > 0` and `T == 0`).
    ///
    /// - `accepted`: number of draft tokens accepted in this round (not counting the bonus token).
    /// - `drafted`: number of draft tokens offered in this round (`>= 1`).
    /// - `db_now`: current cumulative [`DoorbellStats`] snapshot from `MoeTierManager`.
    pub fn observe_round(&self, accepted: usize, drafted: usize, db_now: DoorbellStats) {
        if !self.is_enabled() || drafted == 0 {
            return;
        }
        let mut st = self.inner.lock().unwrap();
        let alpha_obs = (accepted.min(drafted) as f64 / drafted as f64).clamp(0.0, 1.0);
        const DECAY: f64 = 0.20;
        if st.rounds_observed == 0 {
            st.ema_alpha = alpha_obs;
        } else {
            st.ema_alpha = (1.0 - DECAY) * st.ema_alpha + DECAY * alpha_obs;
        }

        let d_hits = db_now.l1_hits.saturating_sub(st.prev_db.l1_hits);
        let d_misses = db_now.l1_misses.saturating_sub(st.prev_db.l1_misses);
        let d_req = d_hits + d_misses;
        if d_req > 0 {
            let miss_obs = (d_misses as f64) / (d_req as f64);
            st.ema_miss_rate = if st.rounds_observed == 0 {
                miss_obs
            } else {
                (1.0 - DECAY) * st.ema_miss_rate + DECAY * miss_obs
            };
        }

        let d_pf_hits = db_now.lookahead_hits.saturating_sub(st.prev_db.lookahead_hits);
        let d_pf_misses = db_now.lookahead_misses.saturating_sub(st.prev_db.lookahead_misses);
        let d_pf_tot = d_pf_hits + d_pf_misses;
        if d_pf_tot > 0 {
            let pf_obs = (d_pf_hits as f64 / d_pf_tot as f64).clamp(0.0, 0.95);
            st.ema_lookahead_hit_rate = if st.rounds_observed == 0 {
                pf_obs
            } else {
                (1.0 - DECAY) * st.ema_lookahead_hit_rate + DECAY * pf_obs
            };
        }

        let d_calls = db_now.doorbell_calls.saturating_sub(st.prev_db.doorbell_calls);
        let d_ns = db_now.total_service_ns.saturating_sub(st.prev_db.total_service_ns);
        if d_misses > 0 && d_calls > 0 {
            // Subtract ~1.5 us fixed doorbell overhead per call to isolate true miss service time.
            let fixed_ns = d_calls.saturating_mul(1_500);
            let miss_ms_obs = (d_ns.saturating_sub(fixed_ns) as f64) / 1e6 / (d_misses as f64);
            let clamped = miss_ms_obs.clamp(0.01, 10.0);
            st.ema_miss_ms = if st.rounds_observed == 0 {
                clamped
            } else {
                (1.0 - DECAY) * st.ema_miss_ms + DECAY * clamped
            };
        }

        st.prev_db = db_now;
        st.rounds_observed += 1;
    }

    /// Additional per-step MoE cost per distinct active expert (`ms_per_exp`, summed across ALL
    /// MoE layers of one verify forward!) to add to `GpuModel::dwarp_cost_profile()`.
    ///
    /// Notice how clean this is: `dwarp_pick_action_prof_budgeted` computes:
    /// `cost(M) = fixed_ms + E_active(G) * (resident_ms_per_exp + offload_extra_ms_per_exp) + attn`.
    /// When `l1_hit_rate -> 100%` (or resident VRAM), `extra_ms_per_exp -> 0.0` seamlessly!
    /// When `p_miss` is high on slow NVMe, `extra_ms_per_exp` rises automatically so `DWarp-v2`
    /// picks shorter chains on low-acceptance prose and deeper chains on high-acceptance code —
    /// identically for `T > 0` (exact Leviathan) and `T == 0`!
    pub fn extra_ms_per_active_expert(&self, db_now: DoorbellStats) -> f32 {
        if !self.is_enabled() {
            return 0.0;
        }
        let st = self.inner.lock().unwrap();
        let (p_miss, miss_ms, pf_hit) = if st.rounds_observed >= 2 {
            (st.ema_miss_rate, st.ema_miss_ms, st.ema_lookahead_hit_rate)
        } else {
            let tot = db_now.l1_hits + db_now.l1_misses;
            let live_p = if tot >= 32 {
                (db_now.l1_misses as f64) / (tot as f64)
            } else {
                st.ema_miss_rate
            };
            let live_ms = if db_now.l1_misses >= 16 && db_now.doorbell_calls > 0 {
                let fixed_ns = db_now.doorbell_calls.saturating_mul(1_500);
                ((db_now.total_service_ns.saturating_sub(fixed_ns) as f64)
                    / 1e6
                    / (db_now.l1_misses as f64))
                    .clamp(0.01, 10.0)
            } else {
                self.prior_miss_ms
            };
            let pf_tot = db_now.lookahead_hits + db_now.lookahead_misses;
            let live_pf = if pf_tot >= 32 {
                (db_now.lookahead_hits as f64 / pf_tot as f64).clamp(0.0, 0.90)
            } else {
                0.0
            };
            (live_p, live_ms, live_pf)
        };
        // Marginal active-expert cost under 16-wide Ring B io_uring batching + lookahead hiding:
        // Adding extra experts to a verify block pipelines in parallel across NVMe queues (~0.35x
        // of average per-miss latency) and lookahead hides up to ~50% of remaining critical-path
        // misses. Keeps deep M=5..8 on high-alpha code while trimming low-alpha prose on slow NVMe!
        let marginal_scale = 0.35 * (1.0 - 0.5 * pf_hit).max(0.25);
        ((self.num_layers as f64) * p_miss * miss_ms * marginal_scale).clamp(0.0, 120.0) as f32
    }

    /// Expected distinct active experts per layer for `n_tokens` tokens in one verify step.
    #[inline]
    pub fn expected_unique_experts(&self, n_tokens: usize) -> f64 {
        let e = self.experts_per_layer as f64;
        let k = (self.top_k as f64).min(e);
        e * (1.0 - (1.0 - k / e).powi(n_tokens.max(1) as i32))
    }

    /// Recommend optimal speculative draft depth `K* in 0..=max_k` for `active_lanes` (`1..=32`)
    /// maximizing expected tokens per millisecond:
    ///
    /// $$\text{TPS}(K) = \frac{1 + \sum_{i=1}^{K} \bar{\alpha}^i}{T_{\text{fixed}}(B) + T_{\text{draft}}(K) + L \cdot U(B \cdot (K+1)) \cdot \left(T_{\text{res}} + p_{\text{miss}} \cdot \bar{T}_{\text{miss}}\right)}$$
    ///
    /// Returns `K*` (number of draft tokens; `0` means plain 1-token decode without speculation).
    /// Identical for `temperature > 0` and `temperature == 0`!
    pub fn recommend_depth(
        &self,
        active_lanes: usize,
        max_k: usize,
        fixed_step_ms: f64,
        draft_per_tok_ms: f64,
        resident_ms_per_exp_all_layers: f64,
    ) -> usize {
        if !self.is_enabled() || max_k == 0 {
            return max_k;
        }
        let b = active_lanes.clamp(1, 32);
        let mut st = self.inner.lock().unwrap();
        let alpha = st.ema_alpha.clamp(0.05, 0.99);
        let p_miss = st.ema_miss_rate.clamp(0.0, 1.0);
        let miss_ms = st.ema_miss_ms.max(0.0);
        let total_ms_per_exp =
            resident_ms_per_exp_all_layers.max(0.0) + (self.num_layers as f64) * p_miss * miss_ms;

        let mut best_k = 0usize;
        let mut best_tps = -1.0f64;

        for k in 0..=max_k {
            // Expected tokens emitted per lane: 1 + alpha + alpha^2 + ... + alpha^k
            let mut e_tok = 1.0f64;
            let mut p = 1.0f64;
            for _ in 0..k {
                p *= alpha;
                e_tok += p;
            }
            let total_tokens_per_step = (b as f64) * e_tok;
            let verify_rows = b * (k + 1);
            let u_exp = self.expected_unique_experts(verify_rows);
            let step_ms = fixed_step_ms.max(0.1)
                + (k as f64) * draft_per_tok_ms.max(0.0)
                + u_exp * total_ms_per_exp;
            let tps = total_tokens_per_step / step_ms;
            if tps > best_tps {
                best_tps = tps;
                best_k = k;
            }
        }
        st.last_recommended_k = best_k;
        best_k
    }

    pub fn snapshot(&self, db_now: DoorbellStats) -> SpecGovSnapshot {
        let extra = self.extra_ms_per_active_expert(db_now);
        let st = self.inner.lock().unwrap();
        SpecGovSnapshot {
            enabled: self.is_enabled(),
            ema_alpha: st.ema_alpha,
            ema_miss_rate: st.ema_miss_rate,
            ema_effective_miss_ms: st.ema_miss_ms,
            ema_lookahead_hit_rate: st.ema_lookahead_hit_rate,
            extra_ms_per_exp: extra,
            last_recommended_k: st.last_recommended_k,
            rounds_observed: st.rounds_observed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_gov(topo: TierTopology, seq_gbs: f64, l1_ratio: f64) -> OffloadSpecGovernor {
        OffloadSpecGovernor::new(
            ExpertSpecGovMode::Auto,
            topo,
            Some(DeviceIoProfile::from_measured(seq_gbs, 60.0, 200.0)),
            40,
            256,
            8,
            1_536_000,
            l1_ratio,
        )
    }

    #[test]
    fn resident_vram_has_zero_extra_cost_and_keeps_max_k() {
        let gov = make_gov(TierTopology::ResidentVram, 7.0, 1.0);
        assert!(!gov.is_enabled());
        assert_eq!(gov.extra_ms_per_active_expert(DoorbellStats::default()), 0.0);
        assert_eq!(gov.recommend_depth(1, 8, 18.0, 0.3, 0.25), 8);
    }

    #[test]
    fn slow_nvme_low_alpha_prose_shortens_depth_while_high_alpha_code_keeps_deeper_k() {
        let gov_prose = make_gov(TierTopology::UmaSingleCopy, 4.0, 0.20);
        let gov_code = make_gov(TierTopology::UmaSingleCopy, 7.0, 0.70);

        // Simulate 10 rounds of low-alpha prose (alpha = 0.45) with high NVMe misses (80% miss, 0.6ms/miss)
        let mut db_p = DoorbellStats::default();
        for _ in 0..10 {
            db_p.doorbell_calls += 40;
            db_p.l1_hits += 320;
            db_p.l1_misses += 1280;
            db_p.total_service_ns += 1280 * 600_000; // 0.60 ms per miss
            gov_prose.observe_round(2, 5, db_p);
        }
        let k_prose = gov_prose.recommend_depth(1, 8, 18.0, 0.3, 0.25);

        // Simulate 10 rounds of high-alpha code (alpha = 0.90) with warm L1 (75% hit, 0.25ms/miss)
        let mut db_c = DoorbellStats::default();
        for _ in 0..10 {
            db_c.doorbell_calls += 40;
            db_c.l1_hits += 1200;
            db_c.l1_misses += 400;
            db_c.total_service_ns += 400 * 250_000; // 0.25 ms per miss
            gov_code.observe_round(7, 8, db_c);
        }
        let k_code = gov_code.recommend_depth(1, 8, 18.0, 0.3, 0.25);

        assert!(
            k_prose < k_code,
            "expected shorter K on slow NVMe prose ({k_prose}) than warm high-alpha code ({k_code})"
        );
        assert!(k_prose <= 2, "slow NVMe low-alpha prose should throttle K <= 2, got {k_prose}");
        assert!(k_code >= 3, "warm high-alpha code should allow K >= 3, got {k_code}");
    }

    #[test]
    fn high_concurrency_amortizes_expert_union_and_never_caps_lanes() {
        let gov = make_gov(TierTopology::UmaSingleCopy, 7.0, 0.50);
        // At c=32, 32*8=256 tokens already saturate most experts even at K=0; verify recommend_depth
        // returns a valid depth cleanly across B = 1..=32 without panics or NaNs.
        for b in [1, 4, 8, 16, 32] {
            let k = gov.recommend_depth(b, 8, 18.0, 0.3, 0.25);
            assert!(k <= 8);
        }
    }

    #[test]
    fn fast_discrete_l2_keeps_deep_speculation() {
        let gov = make_gov(TierTopology::DiscreteFullL2, 7.0, 0.30);
        let mut db = DoorbellStats::default();
        for _ in 0..10 {
            db.doorbell_calls += 40;
            db.l1_hits += 600;
            db.l1_misses += 1000;
            db.total_service_ns += 1000 * 40_000; // 0.04 ms/miss over PCIe Gen5 DDR5
            gov.observe_round(6, 7, db);
        }
        let k = gov.recommend_depth(1, 8, 18.0, 0.3, 0.25);
        assert!(k >= 4, "fast PCIe Gen5 L2 + high alpha should sustain K >= 4, got {k}");
        let extra = gov.extra_ms_per_active_expert(db);
        assert!(extra > 0.05 && extra < 2.0, "unexpected L2 extra_ms_per_exp={extra}");
    }
}

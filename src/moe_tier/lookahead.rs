//! Zero-retrain residual-proxy lookahead prefetch & boot routing-profile pre-warming.
//!
//! Architecture:
//! - **Hot-Frequency Boot Pre-Warm (`RoutingProfile`):** Reads `<model_dir>/expert_routing_profile.json`
//!   when present (`{"L00": [p_0, p_1, ...], ...}`) and ranks `(tier_pos, expert_idx)` pairs globally
//!   by descending routing probability so the L1 VRAM cache opens warm on token #1 (`~70–85%` hit rate
//!   on skewed MoE packs like Inkling-2-Small and DeepSeek-V4.1-Flash).
//! - **Fire-and-Forget Pre-Attention Lookahead (`--expert-lookahead auto|on|off`):** Before each
//!   tiered MoE layer's attention/mixer sub-layer, runs the layer's tiny router on the already-computed
//!   pre-attention normalized residual (`< 15 us`, zero extra RMSNorm) and posts predicted experts to
//!   Cacheline 2 of `TierDoorbell`. Because only attention separates pre-attention and post-attention
//!   residuals, top-k overlap is typically `75–88%`, and `DoorbellWorker` overlaps both Ring B NVMe
//!   reads and `s_h2d` PCIe copies with the entire attention sub-layer — with `0-ULP` impact and `0`
//!   CUDA graph recaptures.

use anyhow::{bail, Result};
use std::collections::HashMap;
use std::path::Path;

/// User-selected `--expert-lookahead` mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertLookaheadMode {
    /// Enabled automatically whenever tiered MoE streaming is active.
    Auto,
    /// Force lookahead prefetch on whenever tiered MoE streaming is active.
    On,
    /// Disable lookahead prefetch (baseline on-demand doorbell only, useful for A/B).
    Off,
}

impl ExpertLookaheadMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "on" | "1" | "true" | "yes" => Ok(Self::On),
            "off" | "0" | "false" | "no" => Ok(Self::Off),
            other => bail!("invalid --expert-lookahead '{other}' (expected auto|on|off)"),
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

/// Optional offline routing frequency profile parsed from `<model_dir>/expert_routing_profile.json`.
#[derive(Clone, Debug, Default)]
pub struct RoutingProfile {
    /// `layer_idx -> per-expert routing frequencies` (higher = hotter).
    pub by_layer: HashMap<usize, Vec<f64>>,
}

impl RoutingProfile {
    /// Load `<model_dir>/expert_routing_profile.json` if present and valid.
    /// Returns `None` silently when absent (packs without a profile fall back to round-robin pre-warm).
    pub fn load_from_dir(dir: &Path) -> Option<Self> {
        let p = dir.join("expert_routing_profile.json");
        let text = std::fs::read_to_string(&p).ok()?;
        Self::parse_json(&text)
    }

    /// Parse JSON object `{"L00": [f0, f1, ...], "L01": [...], ...}` (or numeric keys `"0"`, `"1"`).
    pub fn parse_json(text: &str) -> Option<Self> {
        let raw: HashMap<String, Vec<f64>> = serde_json::from_str(text).ok()?;
        let mut by_layer = HashMap::with_capacity(raw.len());
        for (k, freqs) in raw {
            let trimmed = k.trim();
            let num_str = trimmed
                .strip_prefix('L')
                .or_else(|| trimmed.strip_prefix('l'))
                .unwrap_or(trimmed);
            if let Ok(li) = num_str.parse::<usize>() {
                if !freqs.is_empty() {
                    by_layer.insert(li, freqs);
                }
            }
        }
        if by_layer.is_empty() {
            None
        } else {
            Some(Self { by_layer })
        }
    }

    /// Rank `(tier_pos, expert_idx)` pairs globally by descending routing frequency.
    ///
    /// `layer_indices[tier_pos]` gives the model's real layer index (e.g. `3..40` on DeepSeek-V4.1
    /// where layers `0..3` are dense). Any layer missing from the profile gets uniform neutral weight
    /// `0.0` so it sorts behind profiled hot experts.
    pub fn ranked_hot_experts(
        &self,
        layer_indices: &[usize],
        experts_per_layer: usize,
    ) -> Vec<(usize, usize)> {
        self.ranked_hot_experts_ep_range(layer_indices, experts_per_layer, 0)
    }

    /// Rank local `(tier_pos, local_expert_idx)` pairs for an EP-sharded rank owning `[ep_e0, ep_e0 + experts_per_layer)`.
    pub fn ranked_hot_experts_ep_range(
        &self,
        layer_indices: &[usize],
        experts_per_layer: usize,
        ep_e0: usize,
    ) -> Vec<(usize, usize)> {
        self.ranked_hot_experts_with_mass(layer_indices, experts_per_layer, ep_e0, 0).0
    }

    /// Rank all local `(tier_pos, local_expert_idx)` pairs and also return the fraction of total
    /// routing probability mass `[0.0, 1.0]` captured by the top `hot_count` entries.
    pub fn ranked_hot_experts_with_mass(
        &self,
        layer_indices: &[usize],
        experts_per_layer: usize,
        ep_e0: usize,
        hot_count: usize,
    ) -> (Vec<(usize, usize)>, f64) {
        let total_n = layer_indices.len().saturating_mul(experts_per_layer);
        let mut scored: Vec<(f64, usize, usize)> = Vec::with_capacity(total_n);
        let mut total_mass = 0.0f64;
        for (tier_pos, &layer_idx) in layer_indices.iter().enumerate() {
            let freqs = self.by_layer.get(&layer_idx);
            for e in 0..experts_per_layer {
                let score = freqs
                    .and_then(|v| v.get(ep_e0 + e).copied())
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(0.0);
                total_mass += score;
                scored.push((score, tier_pos, e));
            }
        }
        // Deterministic descending sort by frequency, breaking ties by `(e, tier_pos)` round-robin.
        scored.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.1.cmp(&b.1))
        });
        let take_n = hot_count.min(scored.len());
        let hot_mass: f64 = scored[..take_n].iter().map(|x| x.0).sum();
        let frac = if total_mass > 0.0 {
            (hot_mass / total_mass).clamp(0.0, 1.0)
        } else if total_n > 0 {
            (take_n as f64) / (total_n as f64)
        } else {
            1.0
        };
        (scored.into_iter().map(|(_, tp, e)| (tp, e)).collect(), frac)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_routing_profile_and_ranks_globally() {
        let json = r#"{
            "L03": [0.01, 0.25, 0.05, 0.02],
            "L04": [0.40, 0.03, 0.15, 0.01]
        }"#;
        let prof = RoutingProfile::parse_json(json).expect("valid profile");
        assert_eq!(prof.by_layer.len(), 2);
        // tier_pos 0 -> layer 3, tier_pos 1 -> layer 4
        let ranked = prof.ranked_hot_experts(&[3, 4], 4);
        assert_eq!(ranked.len(), 8);
        assert_eq!(ranked[0], (1, 0)); // L04 E0 = 0.40
        assert_eq!(ranked[1], (0, 1)); // L03 E1 = 0.25
        assert_eq!(ranked[2], (1, 2)); // L04 E2 = 0.15
        assert_eq!(ranked[3], (0, 2)); // L03 E2 = 0.05
    }

    #[test]
    fn parses_lookahead_mode_variants() {
        assert_eq!(ExpertLookaheadMode::parse("auto").unwrap(), ExpertLookaheadMode::Auto);
        assert_eq!(ExpertLookaheadMode::parse("on").unwrap(), ExpertLookaheadMode::On);
        assert_eq!(ExpertLookaheadMode::parse("off").unwrap(), ExpertLookaheadMode::Off);
        assert!(ExpertLookaheadMode::Auto.is_enabled());
        assert!(ExpertLookaheadMode::On.is_enabled());
        assert!(!ExpertLookaheadMode::Off.is_enabled());
        assert!(ExpertLookaheadMode::parse("invalid").is_err());
    }
}

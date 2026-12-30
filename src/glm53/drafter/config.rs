//! `glm53::drafter::config` — Unified config loader for BOTH speculative drafter families
//! paired with GLM-5.3 and GLM-5.3-Flash:
//!   1. **DSpark** (`RedHatAI/GLM-5.3-{Flash-,}speculator.dspark`, `DSparkDraftModel`):
//!      - `aux_hidden_state_layer_ids` are **1-indexed** (`post-layer idx = id - 1`)
//!      - `sample_from_anchor = true` -> all `block_size` (`8`) rows emit draft tokens (`8` drafts!)
//!      - `is_causal = !sliding_window_non_causal` (`true`), `head_dim = 64`, `markov_rank = 256`
//!      - Optional `confidence_head` (`enable_confidence_head = true`, `confidence_head_with_markov = true`)
//!   2. **DFlash2** (`incoai/GLM-5.3-{Flash-,}DFlash2`, `DFlash2DraftModel`):
//!      - `dflash_config.target_layer_ids` are **0-indexed** (`post-layer idx = id`)
//!      - `sample_from_anchor = false` -> MASK rows `1..block_size` emit `block_size - 1` (`7`) drafts!
//!      - `is_causal = false`, `head_dim = 128`, `DFlashGroupedConv(k=2, g=16)`, `CandidateSelector(top_k=16, r=256)`

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrafterKind {
    DSpark,
    DFlash2,
}

impl DrafterKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::DSpark => "dspark",
            Self::DFlash2 => "dflash2",
        }
    }
}

#[derive(Clone, Debug)]
pub struct DrafterConfig {
    pub kind: DrafterKind,
    /// 0-indexed target layer indices whose post-layer output is tapped in order (`n_taps` entries).
    /// (On `NextFlash`, each tap collapses the 4 mHC streams via unweighted `0.25 * sum`.)
    pub tap_layer_ids: Vec<usize>,
    pub block_size: usize,
    pub sample_from_anchor: bool,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub mask_token_id: u32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub sliding_window: usize,
    pub is_causal: bool,
    pub rank: usize,
    pub top_k_cands: usize,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub has_confidence_head: bool,
    pub confidence_with_markov: bool,
}

impl DrafterConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let p = dir.join("config.json");
        let txt = std::fs::read_to_string(&p)
            .with_context(|| format!("read drafter config {}", p.display()))?;
        Self::from_json_str(&txt)
    }

    pub fn from_json_str(txt: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(txt).context("parse drafter config.json")?;
        let arch0 = root
            .get("architectures")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .unwrap_or("");
        let spec_mt = root
            .get("speculators_model_type")
            .and_then(Value::as_str)
            .unwrap_or("");

        if spec_mt == "dspark" || arch0 == "DSparkDraftModel" {
            Self::parse_dspark(&root)
        } else if root.get("dflash_config").is_some() || arch0 == "DFlash2DraftModel" {
            Self::parse_dflash2(&root)
        } else {
            bail!("unsupported GLM-5.3 drafter config (arch='{arch0}', speculators_model_type='{spec_mt}')")
        }
    }

    fn parse_dspark(root: &Value) -> Result<Self> {
        let tlc = root
            .get("transformer_layer_config")
            .ok_or_else(|| anyhow::anyhow!("DSpark config missing transformer_layer_config"))?;
        let raw_ids = root
            .get("aux_hidden_state_layer_ids")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow::anyhow!("DSpark config missing aux_hidden_state_layer_ids"))?;
        let mut tap_layer_ids = Vec::with_capacity(raw_ids.len());
        for v in raw_ids {
            let id1 = v
                .as_u64()
                .ok_or_else(|| anyhow::anyhow!("invalid aux_hidden_state_layer_ids entry"))?
                as usize;
            ensure!(id1 >= 1, "DSpark aux_hidden_state_layer_ids must be >= 1, got 0");
            tap_layer_ids.push(id1 - 1);
        }
        ensure!(!tap_layer_ids.is_empty(), "DSpark tap_layer_ids empty");

        let block_size = root.get("block_size").and_then(Value::as_u64).unwrap_or(8) as usize;
        let sample_from_anchor = root
            .get("sample_from_anchor")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let non_causal = root
            .get("sliding_window_non_causal")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let hidden_size = tlc.get("hidden_size").and_then(Value::as_u64).unwrap_or(4096) as usize;
        let intermediate_size = tlc
            .get("intermediate_size")
            .and_then(Value::as_u64)
            .unwrap_or(12288) as usize;
        let num_hidden_layers = tlc
            .get("num_hidden_layers")
            .and_then(Value::as_u64)
            .unwrap_or(5) as usize;
        let num_attention_heads = tlc
            .get("num_attention_heads")
            .and_then(Value::as_u64)
            .unwrap_or(64) as usize;
        let num_key_value_heads = tlc
            .get("num_key_value_heads")
            .and_then(Value::as_u64)
            .unwrap_or(num_attention_heads as u64) as usize;
        let head_dim = tlc
            .get("head_dim")
            .and_then(Value::as_u64)
            .unwrap_or((hidden_size / num_attention_heads.max(1)) as u64) as usize;
        let vocab_size = root
            .get("draft_vocab_size")
            .or_else(|| tlc.get("vocab_size"))
            .and_then(Value::as_u64)
            .unwrap_or(154_880) as usize;
        let mask_token_id = root
            .get("mask_token_id")
            .and_then(Value::as_u64)
            .unwrap_or(154_856) as u32;
        let rms_norm_eps = tlc
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(1e-5) as f32;
        let rope_theta = tlc
            .get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .or_else(|| tlc.get("rope_theta"))
            .and_then(Value::as_f64)
            .unwrap_or(10000.0) as f32;
        let sliding_window = tlc
            .get("sliding_window")
            .and_then(Value::as_u64)
            .unwrap_or(2048) as usize;
        let rank = root.get("markov_rank").and_then(Value::as_u64).unwrap_or(256) as usize;
        let has_confidence_head = root
            .get("enable_confidence_head")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let confidence_with_markov = root
            .get("confidence_head_with_markov")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        Ok(Self {
            kind: DrafterKind::DSpark,
            tap_layer_ids,
            block_size,
            sample_from_anchor,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            mask_token_id,
            rms_norm_eps,
            rope_theta,
            sliding_window,
            is_causal: !non_causal,
            rank,
            top_k_cands: 64,
            conv_kernel_size: 0,
            conv_group_size: 16,
            has_confidence_head,
            confidence_with_markov,
        })
    }

    fn parse_dflash2(root: &Value) -> Result<Self> {
        let dfc = root
            .get("dflash_config")
            .ok_or_else(|| anyhow::anyhow!("DFlash2 config missing dflash_config"))?;
        let raw_ids = dfc
            .get("target_layer_ids")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow::anyhow!("DFlash2 config missing target_layer_ids"))?;
        let mut tap_layer_ids = Vec::with_capacity(raw_ids.len());
        for v in raw_ids {
            let id0 = v
                .as_u64()
                .ok_or_else(|| anyhow::anyhow!("invalid target_layer_ids entry"))?
                as usize;
            tap_layer_ids.push(id0);
        }
        ensure!(!tap_layer_ids.is_empty(), "DFlash2 tap_layer_ids empty");

        let block_size = dfc.get("block_size").and_then(Value::as_u64).unwrap_or(8) as usize;
        ensure!(block_size >= 2, "DFlash2 block_size must be >= 2");
        let hidden_size = root.get("hidden_size").and_then(Value::as_u64).unwrap_or(4096) as usize;
        let intermediate_size = root
            .get("intermediate_size")
            .and_then(Value::as_u64)
            .unwrap_or(12288) as usize;
        let num_hidden_layers = root
            .get("num_hidden_layers")
            .and_then(Value::as_u64)
            .unwrap_or(5) as usize;
        let num_attention_heads = root
            .get("num_attention_heads")
            .and_then(Value::as_u64)
            .unwrap_or(32) as usize;
        let num_key_value_heads = root
            .get("num_key_value_heads")
            .and_then(Value::as_u64)
            .unwrap_or(8) as usize;
        let head_dim = root.get("head_dim").and_then(Value::as_u64).unwrap_or(128) as usize;
        let vocab_size = root
            .get("vocab_size")
            .and_then(Value::as_u64)
            .unwrap_or(154_880) as usize;
        let mask_token_id = dfc
            .get("mask_token_id")
            .and_then(Value::as_u64)
            .unwrap_or(154_856) as u32;
        let rms_norm_eps = root
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(1e-5) as f32;
        let rope_theta = root
            .get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .or_else(|| root.get("rope_theta"))
            .and_then(Value::as_f64)
            .unwrap_or(10000.0) as f32;
        let sliding_window = root
            .get("sliding_window")
            .and_then(Value::as_u64)
            .unwrap_or(2048) as usize;
        let is_causal = root.get("is_causal").and_then(Value::as_bool).unwrap_or(false);
        let rank = dfc.get("selector_rank").and_then(Value::as_u64).unwrap_or(256) as usize;
        let top_k_cands = dfc
            .get("selector_top_k")
            .and_then(Value::as_u64)
            .unwrap_or(16) as usize;
        let conv_kernel_size = dfc
            .get("conv_kernel_size")
            .and_then(Value::as_u64)
            .unwrap_or(2) as usize;
        let conv_group_size = dfc
            .get("conv_group_size")
            .and_then(Value::as_u64)
            .unwrap_or(16) as usize;

        Ok(Self {
            kind: DrafterKind::DFlash2,
            tap_layer_ids,
            block_size,
            sample_from_anchor: false,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            mask_token_id,
            rms_norm_eps,
            rope_theta,
            sliding_window,
            is_causal,
            rank,
            top_k_cands,
            conv_kernel_size,
            conv_group_size,
            has_confidence_head: false,
            confidence_with_markov: false,
        })
    }

    #[inline]
    pub fn n_taps(&self) -> usize {
        self.tap_layer_ids.len()
    }

    #[inline]
    pub fn tap_concat_dim(&self) -> usize {
        self.n_taps() * self.hidden_size
    }

    #[inline]
    pub fn num_draft_tokens(&self) -> usize {
        if self.sample_from_anchor {
            self.block_size
        } else {
            self.block_size.saturating_sub(1)
        }
    }

    #[inline]
    pub fn first_output_row(&self) -> usize {
        if self.sample_from_anchor {
            0
        } else {
            1
        }
    }

    pub fn apply_runtime_block_size(&mut self, block_sz: usize) -> Result<()> {
        ensure!(
            (2..=16).contains(&block_sz),
            "glm53 drafter --df2-block {block_sz} out of 2..=16"
        );
        if self.kind == DrafterKind::DFlash2 {
            self.block_size = block_sz;
        }
        Ok(())
    }

    pub fn describe(&self) -> String {
        format!(
            "{}({}L H={} {}Q/{}KV hd={} block={}->{} drafts taps={:?} causal={} r={} topk={})",
            self.kind.label(),
            self.num_hidden_layers,
            self.hidden_size,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.block_size,
            self.num_draft_tokens(),
            self.tap_layer_ids,
            self.is_causal,
            self.rank,
            self.top_k_cands,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_dspark_and_dflash2_tap_conventions_correctly() {
        let dspark_json = r#"{
            "architectures": ["DSparkDraftModel"],
            "speculators_model_type": "dspark",
            "aux_hidden_state_layer_ids": [20, 28, 32, 36, 40, 44],
            "block_size": 8,
            "sample_from_anchor": true,
            "sliding_window_non_causal": false,
            "markov_rank": 256,
            "mask_token_id": 154856,
            "enable_confidence_head": true,
            "confidence_head_with_markov": true,
            "transformer_layer_config": {
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "num_hidden_layers": 5,
                "num_attention_heads": 64,
                "num_key_value_heads": 64,
                "head_dim": 64,
                "rms_norm_eps": 1e-5,
                "sliding_window": 2048,
                "vocab_size": 154880,
                "rope_parameters": { "rope_theta": 10000.0 }
            }
        }"#;
        let ds = DrafterConfig::from_json_str(dspark_json).unwrap();
        assert_eq!(ds.kind, DrafterKind::DSpark);
        assert_eq!(ds.tap_layer_ids, vec![19, 27, 31, 35, 39, 43]);
        assert!(ds.is_causal);
        assert_eq!(ds.num_draft_tokens(), 8);
        assert_eq!(ds.first_output_row(), 0);

        let df2_json = r#"{
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 154856,
                "selector_rank": 256,
                "selector_top_k": 16,
                "target_layer_ids": [5, 19, 33, 47, 61, 75]
            },
            "hidden_size": 6144,
            "intermediate_size": 12288,
            "num_hidden_layers": 6,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "is_causal": false,
            "rms_norm_eps": 1e-5,
            "sliding_window": 2048,
            "vocab_size": 154880,
            "rope_parameters": { "rope_theta": 1000000.0 }
        }"#;
        let df2 = DrafterConfig::from_json_str(df2_json).unwrap();
        assert_eq!(df2.kind, DrafterKind::DFlash2);
        assert_eq!(df2.tap_layer_ids, vec![5, 19, 33, 47, 61, 75]);
        assert!(!df2.is_causal);
        assert_eq!(df2.num_draft_tokens(), 7);
        assert_eq!(df2.first_output_row(), 1);
    }
}

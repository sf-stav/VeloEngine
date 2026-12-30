//! `nemochonk::config` — Model configuration (`params.json`), hybrid block topology,
//! `ShardReader`-backed checkpoint manifest (`consolidated.safetensors.index.json` or
//! `model.safetensors.index.json`), and runtime dtype/format selectors for the NemoChonk
//! (`Nano-95B` and `Flash-422B`) family.
//!
//! All checkpoint tensor reads go strictly through `crate::io::ShardReader` so GB10 UMA
//! page cache stays bounded.

use anyhow::{anyhow, bail, ensure, Context, Result};
use crate::io::{ShardReader, PREFETCH_WINDOW_UMA};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Default NemoChonk routed scaling factor (`routed_scale = 3.16`).
pub const NEMOCHONK_DEFAULT_ROUTED_SCALE: f32 = 3.16;
/// Default NemoChonk clamped squared-ReLU tanh clamp scale (`c = 16.0`).
pub const NEMOCHONK_DEFAULT_CLAMP_SCALE: f32 = 16.0;
/// Default Tekken v15 EOS token ID (`</s> = 2`).
pub const NEMOCHONK_DEFAULT_EOS_ID: u32 = 2;
/// Default Tekken v15 BOS token ID (`<s> = 1`).
pub const NEMOCHONK_DEFAULT_BOS_ID: u32 = 1;

/// MoE expert weight format on disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NemoChonkPackKind {
    /// Stock upstream OCP MXFP4 (`experts.{e}.w{1,2}.{weight,weight_scale}`, `4.25 bpw`).
    Mxfp4Native,
    /// `VeloQ1` variable-rate 2-matrix `TFP5` v5 (`pw_v5_tables.bin` + `moe_L*.tffp5` + `moe_mtp.tffp5`).
    Tfq5,
}

impl NemoChonkPackKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mxfp4Native => "mxfp4",
            Self::Tfq5 => "tfq5",
        }
    }
}

/// NemoChonk 3-tier speed profile (`--speed-profile exact|balanced|max`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NemoChonkSpeedProfile {
    /// Default `0-ULP` lossless mode (`bf12` dense, `fp32` GDP state, `bf16` prefill, `W4Cert`).
    Exact,
    /// Opt-in `~0.002-0.005 KL` high-throughput mode (surgical `WHT16-NVFP4` + `MXFP8`,
    /// native Blackwell `cuBLASLt` `W4A4`/`W8A8` prefill, `FP16` RNE GDP state, `W4Cert`).
    Balanced,
    /// Opt-in `~0.010-0.015 KL` maximum-throughput mode (`Balanced` + conformal W1 +
    /// edge-protected adaptive routing + ReLU^2 thresholding + u8 prefill indexer).
    Max,
}

impl NemoChonkSpeedProfile {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "exact" | "lossless" => Ok(Self::Exact),
            "balanced" | "fast" => Ok(Self::Balanced),
            "max" | "turbo" => Ok(Self::Max),
            other => bail!("--speed-profile {other}: expected exact (default), balanced, or max"),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Balanced => "balanced",
            Self::Max => "max",
        }
    }
    /// Resolve active `--speed-profile` from explicit `args` (head or TP worker argv) or CLI opts.
    /// Default is `Exact`, and `--numerics bitwise` always forces `Exact`.
    pub fn from_args(args: &[String]) -> Result<Self> {
        if crate::numerics::numerics_bitwise() {
            return Ok(Self::Exact);
        }
        let raw = crate::arg_value(args, "--speed-profile")
            .map(str::to_string)
            .or_else(|| crate::opts::lookup("speed-profile").and_then(crate::opts::get));
        match raw.as_deref() {
            Some(s) => Self::parse(s),
            None => Ok(Self::Exact),
        }
    }
    /// Resolve active `--speed-profile` from CLI options (default `Exact`, forced `Exact` under `--numerics bitwise`).
    pub fn from_opts() -> Self {
        if crate::numerics::numerics_bitwise() {
            return Self::Exact;
        }
        crate::opts::lookup("speed-profile")
            .and_then(crate::opts::get)
            .and_then(|s| Self::parse(&s).ok())
            .unwrap_or(Self::Exact)
    }
    /// Whether GDP recurrent state uses compact `FP16` RNE storage (register recurrence stays FP32).
    pub fn gdp_state_fp16_from_args(self, args: &[String]) -> bool {
        if crate::numerics::numerics_bitwise() {
            return false;
        }
        let raw = crate::arg_value(args, "--gdp-state")
            .map(str::to_string)
            .or_else(|| crate::opts::lookup("gdp-state").and_then(crate::opts::get));
        match raw.as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("fp16" | "f16" | "16") => true,
            Some("fp32" | "f32" | "32") => false,
            _ => !matches!(self, Self::Exact),
        }
    }
    pub fn gdp_state_fp16(self) -> bool {
        self.gdp_state_fp16_from_args(&[])
    }
    /// Whether dense prefill (`M >= 64`) uses native Blackwell `cuBLASLt` `W8A8`/`W4A4` Tensor-Core GEMMs.
    pub fn prefill_quant_from_args(self, args: &[String]) -> bool {
        if crate::numerics::numerics_bitwise() {
            return false;
        }
        let raw = crate::arg_value(args, "--prefill-dtype")
            .map(str::to_string)
            .or_else(|| crate::opts::lookup("prefill-dtype").and_then(crate::opts::get));
        match raw.as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("quant" | "fp8" | "fp4" | "mxfp8" | "nvfp4") => true,
            Some("bf16" | "f16" | "off") => false,
            _ => !matches!(self, Self::Exact),
        }
    }
    pub fn prefill_quant(self) -> bool {
        self.prefill_quant_from_args(&[])
    }
    /// Edge-protected adaptive MoE minimum active experts (`0` = off / full top-K; `6` in `max`).
    pub fn moe_k_min_from_args(self, args: &[String]) -> usize {
        if crate::numerics::numerics_bitwise() {
            return 0;
        }
        let raw = crate::arg_value(args, "--moe-k-min")
            .map(str::to_string)
            .or_else(|| crate::opts::lookup("moe-k-min").and_then(crate::opts::get));
        if let Some(s) = raw {
            if let Ok(v) = s.trim().parse::<usize>() {
                return v;
            }
        }
        match self {
            Self::Max => 6,
            Self::Exact | Self::Balanced => 0,
        }
    }
    /// Opt-in ReLU^2 activation deadzone threshold (`0.0` = off; explicit `--relu2-tau`).
    pub fn relu2_tau_from_args(self, args: &[String]) -> f32 {
        if crate::numerics::numerics_bitwise() {
            return 0.0;
        }
        let raw = crate::arg_value(args, "--relu2-tau")
            .map(str::to_string)
            .or_else(|| crate::opts::lookup("relu2-tau").and_then(crate::opts::get));
        if let Some(s) = raw {
            if let Ok(v) = s.trim().parse::<f32>() {
                return v.max(0.0);
            }
        }
        0.0
    }
    /// Opt-in prefill-only 16-bit rank DSA Top-K selection (`--dsa-idx-u8`; `true` in `max`).
    /// Decode/verify ALWAYS stays exact FP32!
    pub fn dsa_idx_u8_from_args(self, args: &[String]) -> bool {
        if crate::numerics::numerics_bitwise() {
            return false;
        }
        let raw = crate::arg_value(args, "--dsa-idx-u8")
            .map(str::to_string)
            .or_else(|| crate::opts::lookup("dsa-idx-u8").and_then(crate::opts::get));
        match raw.as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("on" | "1" | "true") => true,
            Some("off" | "0" | "false") => false,
            _ => matches!(self, Self::Max),
        }
    }
    /// Opt-in cross-request global suffix automaton (`--global-sam`; strictly OFF by default!).
    pub fn global_sam_from_args(args: &[String]) -> bool {
        if crate::numerics::numerics_bitwise() {
            return false;
        }
        let raw = crate::arg_value(args, "--global-sam")
            .map(str::to_string)
            .or_else(|| crate::opts::lookup("global-sam").and_then(crate::opts::get));
        matches!(
            raw.as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref(),
            Some("on" | "1" | "true")
        )
    }
}

/// Dense projection storage/compute dtype in GPU RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NemoChonkDenseDtype {
    /// Lossless 12-bit B32 (`-25%` memory & DRAM BW, 0-ULP exact to BF16). Default!
    Bf12,
    /// Exact 16-bit BF16.
    Bf16,
    /// Opt-in Block-32 MXFP8 W8A16 B32 (`1.03 B/elem`, 1.45x less DRAM BW than bf12, zero act quant error).
    Mxfp8,
    /// Opt-in 4/6-MSE NVFP4 B32 on safe FFN/GDP/MTP dense projections (keeps DSA/router/latent/output lossless bf12!).
    Nvfp4Safe,
    /// Opt-in surgical `WHT16-NVFP4` (32x GDP wqkv_gate, 24/28 shared_w1, early dense_w1) + `MXFP8`
    /// (crest shared_w1, wo, DSA, latent down/up, shared/dense w2, output.weight) + `Bf12` router/indexer.
    Balanced,
}

impl NemoChonkDenseDtype {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "bf12" | "auto" => Ok(Self::Bf12),
            "bf16" => Ok(Self::Bf16),
            "mxfp8" | "fp8" | "fp8-all" => Ok(Self::Mxfp8),
            "nvfp4-safe" | "nvfp4" | "fp4" => Ok(Self::Nvfp4Safe),
            "balanced" | "wht16-nvfp4" => Ok(Self::Balanced),
            other => bail!(
                "--dense-dtype {other}: expected bf12 (default), bf16, mxfp8, balanced, or nvfp4-safe"
            ),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf12 => "bf12",
            Self::Bf16 => "bf16",
            Self::Mxfp8 => "mxfp8",
            Self::Nvfp4Safe => "nvfp4-safe",
            Self::Balanced => "balanced",
        }
    }
}

/// Opt-in MTP drafter backbone precision (`--mtp-prec auto|bf12|nvfp4`, `ST-SPEC-016`).
/// Note: MTP is purely speculative; trunk verification keeps 100% lossless output distribution!
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NemoChonkMtpPrec {
    Auto,
    Bf12,
    Nvfp4,
}

impl NemoChonkMtpPrec {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "bf12" | "bf16" => Ok(Self::Bf12),
            "nvfp4" | "fp4" => Ok(Self::Nvfp4),
            other => bail!("--mtp-prec {other}: expected auto (default), bf12, or nvfp4"),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Bf12 => "bf12",
            Self::Nvfp4 => "nvfp4",
        }
    }
    pub fn resolve(self, trunk_dtype: NemoChonkDenseDtype) -> NemoChonkDenseDtype {
        match self {
            Self::Auto => trunk_dtype,
            Self::Bf12 => NemoChonkDenseDtype::Bf12,
            Self::Nvfp4 => NemoChonkDenseDtype::Nvfp4Safe,
        }
    }
}

/// DSA MQA KV cache storage mode (supports `--kv-cache fp8|bf12|bf16|nvfp4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NemoChonkKvDtype {
    /// Per-128-group power-of-two FP8 E4M3 (`528 B/tok` per DSA layer — matches upstream `fp8_kv_cache: true`). Default!
    Fp8,
    /// Lossless 12-bit exponent-coded KV (`-25%` vs BF16).
    Bf12,
    /// Exact BF16 KV (`1,024 B/tok` per DSA layer).
    Bf16,
    /// Inline NVFP4 E2M1 + UE4M3 block-16 KV (`288 B/tok` per DSA layer, `3.56x` vs BF16).
    Nvfp4,
}

impl NemoChonkKvDtype {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "fp8" => Ok(Self::Fp8),
            "bf12" => Ok(Self::Bf12),
            "bf16" | "f16" => Ok(Self::Bf16),
            "nvfp4" | "fp4" => Ok(Self::Nvfp4),
            other => bail!("--kv-cache {other}: expected fp8 (default), bf12, bf16, or nvfp4"),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp8 => "fp8",
            Self::Bf12 => "bf12",
            Self::Bf16 => "bf16",
            Self::Nvfp4 => "nvfp4",
        }
    }
    /// Exact bytes stored per token for one DSA MQA layer (`head_dim = 256`, K + V).
    pub fn bytes_per_tok_layer(self, head_dim: usize) -> usize {
        match self {
            // 2 * head_dim FP8 bytes + 4 * f32 group-128 scales = 512 + 16 = 528 B for d=256
            Self::Fp8 => 2 * head_dim + (2 * head_dim / 128) * 4,
            // 12-bit packed (1.5 B/elem) + 16B header overhead per K/V
            Self::Bf12 => 2 * (head_dim * 3 / 2 + 16),
            // Exact BF16 K + V
            Self::Bf16 => 2 * head_dim * 2,
            // NVFP4 E2M1 (0.5 B/elem) + block-16 E4M3 scale (1 B/16) + 2*f32 global scales
            Self::Nvfp4 => 2 * (head_dim / 2 + head_dim / 16 + 4),
        }
    }
}

/// Space in which MoE load-balancing `router_biases` are added before Top-K selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RouterBiasSpace {
    /// `score = sigmoid(logit) + bias` (Nano-95B).
    Score,
    /// `score = logit + bias` (Flash-422B). Weights always use unbiased `sigmoid(logit)`.
    Logit,
}

impl RouterBiasSpace {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "score" => Ok(Self::Score),
            "logit" => Ok(Self::Logit),
            other => bail!("unsupported moe.router_bias_space: {other:?}"),
        }
    }
}

/// Mixer type of a logical block (`M` = GDP rank-3 Householder, `*` = DSA NoPE MQA).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MixerKind {
    Gdp,
    Dsa,
}

/// FFN type attached to a logical block (`None` = standalone `M`, `Dense` = `-`, `ShortcutMoe` = `E`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FfnKind {
    None,
    Dense,
    ShortcutMoe,
}

/// Exact mapping of one logical transformer block onto checkpoint `layers.{i}` indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockSpec {
    /// Logical block ordinal (`0..40` on Nano, `0..52` on Flash).
    pub block_idx: usize,
    /// `layers.{mixer_ckpt_idx}.*` in safetensors (always equals the pattern index of `M` or `*`).
    pub mixer_ckpt_idx: usize,
    /// `layers.{ffn_ckpt_idx}.*` in safetensors:
    /// - For `M-` (Dense): `mixer_ckpt_idx + 1` (FFN stored separately at `i+1`).
    /// - For `*E` / `ME` (ShortcutMoe): `mixer_ckpt_idx` (fused into `layers.{i}`!).
    /// - For standalone `M`: `None`.
    pub ffn_ckpt_idx: Option<usize>,
    pub mixer: MixerKind,
    pub ffn: FfnKind,
    /// Ordinal among GDP layers (`0..num_gdp_layers`) if `mixer == Gdp`.
    pub gdp_idx: Option<usize>,
    /// Ordinal among DSA layers (`0..num_dsa_layers`) if `mixer == Dsa`.
    pub dsa_idx: Option<usize>,
    /// Ordinal among MoE layers (`0..num_moe_layers`) if `ffn == ShortcutMoe`.
    pub moe_idx: Option<usize>,
    /// True if DSA indexer runs on this layer (`"full"`); false if shared (`"shared"`).
    pub dsa_runs_indexer: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GdpConfig {
    pub n_heads: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel_size: usize,
    pub num_householder: usize,
    pub decay_lower_bound: Option<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DsaConfig {
    pub topk: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub norm_eps: f32,
    pub fp8_indexer: bool,
    pub fp8_kv_cache: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MoeConfig {
    pub num_experts: usize,
    pub topk: usize,
    pub routed_scale: f32,
    pub expert_hidden_dim: usize,
    pub expert_latent_dim: usize,
    pub expert_latent_rms_norm: bool,
    pub num_shared_experts: usize,
    pub shortcut_moe_pos1: bool,
    pub router_bias_space: RouterBiasSpace,
    /// Optional per-logical-block pruned routed-expert hidden widths (`block_idx -> d_exp_layer`),
    /// parsed from `params.json`'s `"mxfp4_pruned_experts": { "blocks": { "<block_idx>": [[E, W]] } }`.
    /// Empty for standard unpruned checkpoints; unmentioned blocks and MTP use `expert_hidden_dim`.
    #[serde(default)]
    pub pruned_block_widths: BTreeMap<usize, usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WideResidualConfig {
    pub num_residuals: usize,
    pub max_forget: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MtpConfig {
    pub n_layers: usize,
    pub depth: usize,
    pub is_moe: bool,
    pub shortcut_moe: bool,
    pub dsa: DsaConfig,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VisionConfig {
    pub image_token_id: u32,
    pub image_break_token_id: u32,
    pub image_end_token_id: u32,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub spatial_merge_size: usize,
    pub patch_size: usize,
    pub max_image_size: usize,
    pub rope_theta: f32,
    pub add_pre_mm_projector_layer_norm: bool,
    pub projector_gelu_tanh_approximate: bool,
}

/// Complete parsed NemoChonk model architecture config (works identically for Nano-95B and Flash-422B).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NemoChonkConfig {
    pub dim: usize,
    pub n_layers_pattern: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub norm_eps: f32,
    pub vocab_size: usize,
    pub tied_embeddings: bool,
    pub max_position_embeddings: usize,
    pub clamped_relu2_scale: f32,
    pub unemb_logits_in_fp32: bool,
    pub hybrid_layer_pattern: String,
    pub gdp: GdpConfig,
    pub dsa: DsaConfig,
    pub moe: MoeConfig,
    pub wide_residual: WideResidualConfig,
    pub mtp: Option<MtpConfig>,
    pub vision: Option<VisionConfig>,
    pub has_mxfp8_qscales: bool,
    pub pack_kind: NemoChonkPackKind,
    pub blocks: Vec<BlockSpec>,
    pub num_gdp_layers: usize,
    pub num_dsa_layers: usize,
    pub num_moe_layers: usize,
    pub num_dense_ffn_layers: usize,
}

/// Quick directory detector: returns `true` iff `dir/params.json` is a NemoChonk
/// (`hybrid_layer_pattern` + `gdp` + `residual.wide_residual`) checkpoint (native MXFP4 or VeloQ1).
pub fn is_nemochonk_dir(dir: &Path) -> bool {
    let p = dir.join("params.json");
    if !p.is_file() {
        return false;
    }
    let Ok(bytes) = std::fs::read(&p) else {
        return false;
    };
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return false;
    };
    let has_pattern = v.get("hybrid_layer_pattern").and_then(|x| x.as_str()).is_some();
    let has_gdp = v.get("gdp").and_then(|x| x.as_object()).is_some();
    let has_wr = v
        .get("residual")
        .and_then(|r| r.get("wide_residual"))
        .and_then(|x| x.as_object())
        .is_some();
    has_pattern && has_gdp && has_wr
}

impl NemoChonkConfig {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("params.json");
        let raw_bytes = std::fs::read(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let v: serde_json::Value = serde_json::from_slice(&raw_bytes)
            .with_context(|| format!("parsing {}", path.display()))?;

        let gu = |obj: &serde_json::Value, key: &str| -> Result<usize> {
            obj.get(key)
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .ok_or_else(|| anyhow!("missing/non-u64 field `{key}` in params.json"))
        };
        let gf = |obj: &serde_json::Value, key: &str, def: f32| -> f32 {
            obj.get(key)
                .and_then(|x| x.as_f64())
                .map(|x| x as f32)
                .unwrap_or(def)
        };
        let gb = |obj: &serde_json::Value, key: &str, def: bool| -> bool {
            obj.get(key).and_then(|x| x.as_bool()).unwrap_or(def)
        };

        let dim = gu(&v, "dim")?;
        let n_layers_pattern = gu(&v, "n_layers")?;
        let head_dim = gu(&v, "head_dim")?;
        let hidden_dim = gu(&v, "hidden_dim")?;
        let n_heads = gu(&v, "n_heads")?;
        let n_kv_heads = gu(&v, "n_kv_heads")?;
        let norm_eps = gf(&v, "norm_eps", 1e-5);
        let vocab_size = gu(&v, "vocab_size")?;
        let tied_embeddings = gb(&v, "tied_embeddings", false);
        let max_position_embeddings = v
            .get("max_position_embeddings")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(1_048_576);
        let clamped_relu2_scale = gf(&v, "squared_relu_tanh_clamp_scale", NEMOCHONK_DEFAULT_CLAMP_SCALE);
        let unemb_logits_in_fp32 = gb(&v, "unemb_logits_in_fp32", true);

        let hybrid_layer_pattern = v
            .get("hybrid_layer_pattern")
            .and_then(|x| x.as_str())
            .ok_or_else(|| anyhow!("missing `hybrid_layer_pattern` in params.json"))?
            .to_string();
        ensure!(
            hybrid_layer_pattern.len() == n_layers_pattern,
            "hybrid_layer_pattern len {} != n_layers {n_layers_pattern}",
            hybrid_layer_pattern.len()
        );

        let gdp_v = v.get("gdp").ok_or_else(|| anyhow!("missing `gdp` in params.json"))?;
        let n_qk_heads = gu(gdp_v, "n_qk_heads")?;
        let n_v_heads = gu(gdp_v, "n_v_heads")?;
        ensure!(
            n_qk_heads == n_v_heads,
            "NemoChonk GDP requires n_qk_heads ({n_qk_heads}) == n_v_heads ({n_v_heads})"
        );
        let decay_lower_bound = gdp_v
            .get("decay")
            .and_then(|d| d.get("lower_bound"))
            .and_then(|x| x.as_f64())
            .map(|x| x as f32);
        let gdp = GdpConfig {
            n_heads: n_qk_heads,
            qk_head_dim: gu(gdp_v, "qk_head_dim")?,
            v_head_dim: gu(gdp_v, "v_head_dim")?,
            conv_kernel_size: gu(gdp_v, "conv_kernel_size")?,
            num_householder: gu(gdp_v, "num_householder")?,
            decay_lower_bound,
        };

        let dsa_v = v.get("dsa").ok_or_else(|| anyhow!("missing `dsa` in params.json"))?;
        let dsa = DsaConfig {
            topk: gu(dsa_v, "topk")?,
            n_heads: gu(dsa_v, "n_heads")?,
            head_dim: gu(dsa_v, "head_dim")?,
            norm_eps: gf(dsa_v, "norm_eps", 1e-6),
            fp8_indexer: gb(dsa_v, "fp8_indexer", true),
            fp8_kv_cache: gb(dsa_v, "fp8_kv_cache", true),
        };
        let dsa_sharing: Vec<&str> = dsa_v
            .get("sharing")
            .and_then(|x| x.as_str())
            .map(|s| s.split(',').map(|p| p.trim()).collect())
            .unwrap_or_default();

        let moe_v = v.get("moe").ok_or_else(|| anyhow!("missing `moe` in params.json"))?;
        let bias_space_str = moe_v
            .get("router_bias_space")
            .and_then(|x| x.as_str())
            .unwrap_or("score");
        let expert_hidden_dim = gu(moe_v, "expert_hidden_dim")?;
        let num_experts = gu(moe_v, "num_experts")?;
        let mut pruned_block_widths = BTreeMap::new();
        if let Some(pv) = v.get("mxfp4_pruned_experts").filter(|x| x.is_object()) {
            if let Some(bm) = pv.get("blocks").and_then(|x| x.as_object()) {
                for (blk_key, buckets_v) in bm {
                    let bidx: usize = blk_key.parse().with_context(|| {
                        format!("invalid block index `{blk_key}` in mxfp4_pruned_experts.blocks")
                    })?;
                    let buckets = buckets_v.as_array().ok_or_else(|| {
                        anyhow!("mxfp4_pruned_experts.blocks[{blk_key}] must be an array of [count, width] pairs")
                    })?;
                    ensure!(
                        buckets.len() == 1,
                        "mxfp4_pruned_experts.blocks[{blk_key}] must be single-bucket (got {} buckets)",
                        buckets.len()
                    );
                    let pair = buckets[0].as_array().ok_or_else(|| {
                        anyhow!("mxfp4_pruned_experts.blocks[{blk_key}][0] must be [count, width]")
                    })?;
                    ensure!(
                        pair.len() == 2,
                        "mxfp4_pruned_experts.blocks[{blk_key}][0] must have 2 elements"
                    );
                    let cnt = pair[0]
                        .as_u64()
                        .ok_or_else(|| anyhow!("non-integer expert count in blocks[{blk_key}]"))?
                        as usize;
                    let width = pair[1]
                        .as_u64()
                        .ok_or_else(|| anyhow!("non-integer pruned width in blocks[{blk_key}]"))?
                        as usize;
                    ensure!(
                        cnt == num_experts,
                        "mxfp4_pruned_experts.blocks[{blk_key}] count {cnt} != moe.num_experts {num_experts}"
                    );
                    ensure!(
                        width >= 32 && width % 32 == 0 && width <= expert_hidden_dim,
                        "mxfp4_pruned_experts.blocks[{blk_key}] width {width} must be 32-aligned in 32..={expert_hidden_dim}"
                    );
                    pruned_block_widths.insert(bidx, width);
                }
            }
        }
        let moe = MoeConfig {
            num_experts,
            topk: gu(moe_v, "num_experts_per_tok")?,
            routed_scale: gf(moe_v, "routed_scale", NEMOCHONK_DEFAULT_ROUTED_SCALE),
            expert_hidden_dim,
            expert_latent_dim: gu(moe_v, "expert_latent_dim")?,
            expert_latent_rms_norm: gb(moe_v, "expert_latent_rms_norm", true),
            num_shared_experts: gu(moe_v, "num_shared_experts")?,
            shortcut_moe_pos1: gb(moe_v, "shortcut_moe_pos1", true),
            router_bias_space: RouterBiasSpace::parse(bias_space_str)?,
            pruned_block_widths,
        };

        let wr_v = v
            .get("residual")
            .and_then(|r| r.get("wide_residual"))
            .ok_or_else(|| anyhow!("missing `residual.wide_residual` in params.json"))?;
        let wide_residual = WideResidualConfig {
            num_residuals: gu(wr_v, "num_residuals")?,
            max_forget: wr_v
                .get("retention")
                .and_then(|r| r.get("max_forget"))
                .and_then(|x| x.as_f64())
                .map(|x| x as f32)
                .unwrap_or(0.1),
        };
        ensure!(
            wide_residual.num_residuals == 3,
            "NemoChonk expects wide_residual.num_residuals == 3, got {}",
            wide_residual.num_residuals
        );

        let mtp = if let Some(mv) = v.get("mtp").filter(|x| x.is_object()) {
            let mdsa_v = mv.get("dsa").unwrap_or(dsa_v);
            Some(MtpConfig {
                n_layers: gu(mv, "n_layers")?,
                depth: mv.get("depth").and_then(|x| x.as_u64()).unwrap_or(3) as usize,
                is_moe: gb(mv, "is_moe", true),
                shortcut_moe: gb(mv, "shortcut_moe", false),
                dsa: DsaConfig {
                    topk: gu(mdsa_v, "topk")?,
                    n_heads: gu(mdsa_v, "n_heads")?,
                    head_dim: gu(mdsa_v, "head_dim")?,
                    norm_eps: gf(mdsa_v, "norm_eps", 1e-6),
                    fp8_indexer: gb(mdsa_v, "fp8_indexer", true),
                    fp8_kv_cache: gb(mdsa_v, "fp8_kv_cache", false),
                },
            })
        } else {
            None
        };

        let vision = if let Some(vv) = v.get("vision_encoder").filter(|x| x.is_object()) {
            Some(VisionConfig {
                image_token_id: vv.get("image_token_id").and_then(|x| x.as_u64()).unwrap_or(10) as u32,
                image_break_token_id: vv.get("image_break_token_id").and_then(|x| x.as_u64()).unwrap_or(12) as u32,
                image_end_token_id: vv.get("image_end_token_id").and_then(|x| x.as_u64()).unwrap_or(13) as u32,
                hidden_size: gu(vv, "hidden_size")?,
                intermediate_size: gu(vv, "intermediate_size")?,
                num_hidden_layers: gu(vv, "num_hidden_layers")?,
                num_attention_heads: gu(vv, "num_attention_heads")?,
                spatial_merge_size: vv.get("spatial_merge_size").and_then(|x| x.as_u64()).unwrap_or(2) as usize,
                patch_size: vv.get("patch_size").and_then(|x| x.as_u64()).unwrap_or(14) as usize,
                max_image_size: vv.get("max_image_size").and_then(|x| x.as_u64()).unwrap_or(1540) as usize,
                rope_theta: gf(vv, "rope_theta", 10000.0),
                add_pre_mm_projector_layer_norm: gb(vv, "add_pre_mm_projector_layer_norm", true),
                projector_gelu_tanh_approximate: gb(vv, "projector_gelu_tanh_approximate", true),
            })
        } else {
            None
        };

        let has_mxfp8_qscales = v.get("quantization").and_then(|x| x.as_object()).is_some();
        let pack_kind = if dir.join("pw_v5_tables.bin").is_file() {
            NemoChonkPackKind::Tfq5
        } else {
            NemoChonkPackKind::Mxfp4Native
        };

        // Group `hybrid_layer_pattern` into logical blocks.
        let chars: Vec<char> = hybrid_layer_pattern.chars().collect();
        let mut blocks = Vec::new();
        let mut num_gdp = 0usize;
        let mut num_dsa = 0usize;
        let mut num_moe = 0usize;
        let mut num_dense = 0usize;
        let mut i = 0usize;
        while i < chars.len() {
            let mixer = match chars[i] {
                'M' => MixerKind::Gdp,
                '*' => MixerKind::Dsa,
                other => bail!("unexpected pattern char `{other}` at index {i} (expected mixer `M` or `*`)"),
            };
            let (ffn, ffn_ckpt_idx, adv) = if i + 1 < chars.len() {
                match chars[i + 1] {
                    '-' => (FfnKind::Dense, Some(i + 1), 2),
                    'E' => (FfnKind::ShortcutMoe, Some(i), 2),
                    'M' | '*' => (FfnKind::None, None, 1),
                    other => bail!("unexpected pattern char `{other}` at index {}", i + 1),
                }
            } else {
                (FfnKind::None, None, 1)
            };
            let gdp_idx = if mixer == MixerKind::Gdp {
                let idx = num_gdp;
                num_gdp += 1;
                Some(idx)
            } else {
                None
            };
            let dsa_idx = if mixer == MixerKind::Dsa {
                let idx = num_dsa;
                num_dsa += 1;
                Some(idx)
            } else {
                None
            };
            let moe_idx = match ffn {
                FfnKind::ShortcutMoe => {
                    let idx = num_moe;
                    num_moe += 1;
                    Some(idx)
                }
                FfnKind::Dense => {
                    num_dense += 1;
                    None
                }
                FfnKind::None => None,
            };
            let dsa_runs_indexer = if mixer == MixerKind::Dsa {
                dsa_sharing.get(i).copied().unwrap_or("full") != "shared"
            } else {
                false
            };
            blocks.push(BlockSpec {
                block_idx: blocks.len(),
                mixer_ckpt_idx: i,
                ffn_ckpt_idx,
                mixer,
                ffn,
                gdp_idx,
                dsa_idx,
                moe_idx,
                dsa_runs_indexer,
            });
            i += adv;
        }

        for (&bidx, &w) in &moe.pruned_block_widths {
            let blk = blocks.get(bidx).ok_or_else(|| {
                anyhow!("mxfp4_pruned_experts block {bidx} out of range (blocks={})", blocks.len())
            })?;
            ensure!(
                blk.ffn == FfnKind::ShortcutMoe,
                "mxfp4_pruned_experts block {bidx} (width={w}) is not a ShortcutMoe block (ffn={:?})",
                blk.ffn
            );
        }

        Ok(Self {
            dim,
            n_layers_pattern,
            head_dim,
            hidden_dim,
            n_heads,
            n_kv_heads,
            norm_eps,
            vocab_size,
            tied_embeddings,
            max_position_embeddings,
            clamped_relu2_scale,
            unemb_logits_in_fp32,
            hybrid_layer_pattern,
            gdp,
            dsa,
            moe,
            wide_residual,
            mtp,
            vision,
            has_mxfp8_qscales,
            pack_kind,
            blocks,
            num_gdp_layers: num_gdp,
            num_dsa_layers: num_dsa,
            num_moe_layers: num_moe,
            num_dense_ffn_layers: num_dense,
        })
    }

    pub fn is_nano(&self) -> bool {
        self.dim == 3072 && self.n_layers_pattern == 72
    }

    pub fn is_flash(&self) -> bool {
        self.dim == 5632 && self.n_layers_pattern == 92
    }

    /// Canonical pre-mixer trunk block indices `(tap0, tap1)` captured for 3-tap residual MTP
    /// fusion (`block 3` = first DSA block after warm-up GDP; mid-depth `~52%` block `21` on
    /// 40-block Nano-95B / `27` on 52-block Flash-422B).
    #[inline]
    pub fn mtp3t_tap_blocks(&self) -> (usize, usize) {
        if self.is_flash() {
            (3, 27)
        } else {
            (3, 21)
        }
    }

    pub fn variant_label(&self) -> &'static str {
        if self.is_nano() {
            "NemoChonk-Nano-95B"
        } else if self.is_flash() {
            "NemoChonk-Flash-422B"
        } else {
            "NemoChonk-Custom"
        }
    }

    /// Routed-expert intermediate width (`D_exp`) for logical trunk block `block_idx`.
    /// Returns the block's pruned width when `"mxfp4_pruned_experts"` specifies one,
    /// otherwise `self.moe.expert_hidden_dim`. Shared experts and MTP always use `expert_hidden_dim`.
    #[inline]
    pub fn block_expert_hidden_dim(&self, block_idx: usize) -> usize {
        self.moe
            .pruned_block_widths
            .get(&block_idx)
            .copied()
            .unwrap_or(self.moe.expert_hidden_dim)
    }

    #[inline]
    pub fn has_pruned_moe(&self) -> bool {
        !self.moe.pruned_block_widths.is_empty()
    }
}

/// Metadata for one tensor stored in a NemoChonk safetensors shard.
#[derive(Clone, Debug)]
pub struct NemoChonkTensorEntry {
    pub shard: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub nbytes: usize,
}

/// `ShardReader`-backed safetensors index for NemoChonk checkpoints (never uses raw
/// `SafeTensors::deserialize`, keeping GB10 UMA page cache strictly bounded).
pub struct NemoChonkIndex {
    pub dir: PathBuf,
    pub shards: Vec<String>,
    pub entries: BTreeMap<String, NemoChonkTensorEntry>,
    pub reader: ShardReader,
}

impl NemoChonkIndex {
    /// Open either a directory of safetensors shards or a single `.safetensors` file.
    pub fn open_path(path: &Path) -> Result<Self> {
        if path.is_file() {
            let parent = path
                .parent()
                .ok_or_else(|| anyhow!("safetensors file has no parent dir: {}", path.display()))?;
            let fname = path
                .file_name()
                .ok_or_else(|| anyhow!("invalid safetensors filename: {}", path.display()))?
                .to_string_lossy()
                .to_string();
            return Self::open_shards(parent, vec![fname]);
        }
        Self::open(path)
    }

    pub fn open(dir: &Path) -> Result<Self> {
        let idx_path = [
            dir.join("consolidated.safetensors.index.json"),
            dir.join("model.safetensors.index.json"),
        ]
        .into_iter()
        .find(|p| p.is_file());

        let shards: Vec<String> = if let Some(ip) = idx_path {
            let raw = std::fs::read(&ip)
                .with_context(|| format!("reading {}", ip.display()))?;
            #[derive(Deserialize)]
            struct RawIdx {
                weight_map: BTreeMap<String, String>,
            }
            let parsed: RawIdx = serde_json::from_slice(&raw)
                .with_context(|| format!("parsing {}", ip.display()))?;
            let uniq: std::collections::BTreeSet<String> =
                parsed.weight_map.into_values().collect();
            uniq.into_iter().collect()
        } else {
            let mut found = Vec::new();
            for e in std::fs::read_dir(dir).with_context(|| format!("read_dir {}", dir.display()))? {
                let e = e?;
                if e.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                    continue;
                }
                let name = e.file_name().to_string_lossy().to_string();
                if name.ends_with(".safetensors") {
                    found.push(name);
                }
            }
            found.sort();
            ensure!(!found.is_empty(), "no safetensors shards found in {}", dir.display());
            found
        };
        Self::open_shards(dir, shards)
    }

    fn open_shards(dir: &Path, shards: Vec<String>) -> Result<Self> {
        let dir_str = dir.to_string_lossy().to_string();
        let reader = ShardReader::with_window(&dir_str, PREFETCH_WINDOW_UMA);

        let mut entries = BTreeMap::new();
        for shard in &shards {
            let mut len_buf = [0u8; 8];
            reader.read_exact_into(&mut len_buf, shard, 0, "safetensors_hdr_len")?;
            let hdr_len = u64::from_le_bytes(len_buf) as usize;
            ensure!(
                hdr_len > 0 && hdr_len < 128 * 1024 * 1024,
                "invalid safetensors header len {hdr_len} in {shard}"
            );
            let hdr_bytes = reader.read_bytes_at(shard, 8, hdr_len, "safetensors_hdr")?;
            let hdr: serde_json::Value = serde_json::from_slice(&hdr_bytes)
                .with_context(|| format!("parsing safetensors header in {shard}"))?;
            let data_base = 8u64 + hdr_len as u64;
            let obj = hdr
                .as_object()
                .ok_or_else(|| anyhow!("safetensors header not object in {shard}"))?;
            for (name, meta) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = meta
                    .get("dtype")
                    .and_then(|x| x.as_str())
                    .ok_or_else(|| anyhow!("missing dtype for `{name}`"))?
                    .to_string();
                let shape: Vec<usize> = meta
                    .get("shape")
                    .and_then(|x| x.as_array())
                    .ok_or_else(|| anyhow!("missing shape for `{name}`"))?
                    .iter()
                    .filter_map(|x| x.as_u64().map(|u| u as usize))
                    .collect();
                let offs = meta
                    .get("data_offsets")
                    .and_then(|x| x.as_array())
                    .ok_or_else(|| anyhow!("missing data_offsets for `{name}`"))?;
                ensure!(offs.len() == 2, "invalid data_offsets len for `{name}`");
                let start = offs[0].as_u64().ok_or_else(|| anyhow!("bad offset[0] for `{name}`"))?;
                let end = offs[1].as_u64().ok_or_else(|| anyhow!("bad offset[1] for `{name}`"))?;
                ensure!(end >= start, "negative span for `{name}`");
                entries.insert(
                    name.clone(),
                    NemoChonkTensorEntry {
                        shard: shard.clone(),
                        dtype,
                        shape,
                        offset: data_base + start,
                        nbytes: (end - start) as usize,
                    },
                );
            }
        }

        Ok(Self {
            dir: dir.to_path_buf(),
            shards,
            entries,
            reader,
        })
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn entry(&self, name: &str) -> Result<&NemoChonkTensorEntry> {
        self.entries
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor `{name}` in {}", self.dir.display()))
    }

    pub fn evict_all(&self) {
        self.reader.evict_all();
    }

    /// Read raw tensor bytes via bounded `ShardReader` and immediately release page cache on large spans.
    pub fn read_raw(&self, name: &str) -> Result<(Vec<u8>, &NemoChonkTensorEntry)> {
        let e = self.entry(name)?;
        let bytes = self.reader.read_bytes_at(&e.shard, e.offset, e.nbytes, name)?;
        if e.nbytes >= 256 * 1024 {
            self.reader.evict_range(&e.shard, e.offset as i64, e.nbytes as i64);
        }
        Ok((bytes, e))
    }

    /// Read raw `U8` tensor into a reusable caller scratch buffer (zero per-expert heap churn).
    pub fn read_u8_into(&self, dst: &mut Vec<u8>, name: &str) -> Result<Vec<usize>> {
        let e = self.entry(name)?;
        ensure!(
            e.dtype == "U8",
            "expected U8 for `{name}`, got `{}`",
            e.dtype
        );
        self.reader.read_bytes_into(dst, &e.shard, e.offset, e.nbytes, name)?;
        if e.nbytes >= 256 * 1024 {
            self.reader.evict_range(&e.shard, e.offset as i64, e.nbytes as i64);
        }
        Ok(e.shape.clone())
    }

    /// Read a BF16 tensor as raw `Vec<u16>` bits via bounded `ShardReader`.
    pub fn read_bf16_u16(&self, name: &str) -> Result<(Vec<u16>, Vec<usize>)> {
        let (bytes, e) = self.read_raw(name)?;
        ensure!(
            e.dtype == "BF16",
            "expected BF16 for `{name}`, got `{}`",
            e.dtype
        );
        Ok((crate::podread::pod_cow::<u16>(&bytes).into_owned(), e.shape.clone()))
    }

    /// Read a contiguous row slice `[row_start..row_end)` of a 2D BF16 tensor `[rows, cols]`.
    pub fn read_bf16_rows_u16(&self, name: &str, row_start: usize, row_end: usize) -> Result<Vec<u16>> {
        let e = self.entry(name)?;
        ensure!(e.dtype == "BF16", "expected BF16 for `{name}`, got `{}`", e.dtype);
        ensure!(e.shape.len() == 2, "expected 2D tensor for `{name}`, got {:?}", e.shape);
        let (rows, cols) = (e.shape[0], e.shape[1]);
        ensure!(row_start <= row_end && row_end <= rows, "row slice {row_start}..{row_end} out of {rows} for `{name}`");
        let byte_off = e.offset + (row_start * cols * 2) as u64;
        let nbytes = (row_end - row_start) * cols * 2;
        let bytes = self.reader.read_bytes_at(&e.shard, byte_off, nbytes, name)?;
        if nbytes >= 256 * 1024 {
            self.reader.evict_range(&e.shard, byte_off as i64, nbytes as i64);
        }
        Ok(crate::podread::pod_cow::<u16>(&bytes).into_owned())
    }

    /// Read a BF16 or F32 tensor promoted to `Vec<f32>`.
    pub fn read_as_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let (bytes, e) = self.read_raw(name)?;
        match e.dtype.as_str() {
            "F32" => {
                let vals: Vec<f32> = bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                Ok((vals, e.shape.clone()))
            }
            "BF16" => {
                let vals: Vec<f32> = bytes
                    .chunks_exact(2)
                    .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect();
                Ok((vals, e.shape.clone()))
            }
            other => bail!("expected BF16 or F32 for `{name}`, got `{other}`"),
        }
    }

    /// Read a raw `U8` tensor (e.g. packed MXFP4 `weight` or UE8M0 `weight_scale`).
    pub fn read_u8(&self, name: &str) -> Result<(Vec<u8>, Vec<usize>)> {
        let (bytes, e) = self.read_raw(name)?;
        ensure!(
            e.dtype == "U8",
            "expected U8 for `{name}`, got `{}`",
            e.dtype
        );
        Ok((bytes, e.shape.clone()))
    }
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f32_to_bf16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    let exp = (bits >> 23) & 0xFF;
    if exp == 0xFF {
        // Preserve NaN / Inf
        let mant = bits & 0x7F_FFFF;
        return ((bits >> 16) as u16) | if mant != 0 { 0x0040 } else { 0 };
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_nano_config_and_index_topology_match_exact_checkpoint() {
        let dir = Path::new("/models/NemoChonk/NemoChonk-Nano-95B-A7B-Preview");
        if !dir.join("params.json").is_file() {
            return;
        }
        assert!(is_nemochonk_dir(dir));
        let cfg = NemoChonkConfig::from_dir(dir).expect("parse Nano params.json");
        assert!(cfg.is_nano());
        assert_eq!(cfg.dim, 3072);
        assert_eq!(cfg.blocks.len(), 40);
        assert_eq!(cfg.num_gdp_layers, 32);
        assert_eq!(cfg.num_dsa_layers, 8);
        assert_eq!(cfg.num_moe_layers, 28);
        assert_eq!(cfg.num_dense_ffn_layers, 4);
        assert_eq!(cfg.moe.router_bias_space, RouterBiasSpace::Score);
        assert_eq!(cfg.gdp.decay_lower_bound, None);
        assert_eq!(cfg.pack_kind, NemoChonkPackKind::Mxfp4Native);
        assert!(cfg.mtp.as_ref().unwrap().shortcut_moe);

        // Verify exact block-to-safetensors tensor presence via ShardReader index!
        let idx = NemoChonkIndex::open(dir).expect("open Nano index");
        assert_eq!(idx.entries.len(), 60_861);
        for b in &cfg.blocks {
            assert!(
                idx.has_tensor(&format!("layers.{}.attention_norm.weight", b.mixer_ckpt_idx)),
                "missing attention_norm for block {} (ckpt {})",
                b.block_idx,
                b.mixer_ckpt_idx
            );
            match b.ffn {
                FfnKind::Dense => {
                    let fi = b.ffn_ckpt_idx.unwrap();
                    assert!(idx.has_tensor(&format!("layers.{fi}.ffn.ffn.w1.weight")));
                    assert!(idx.has_tensor(&format!("layers.{fi}.ffn_norm.weight")));
                }
                FfnKind::ShortcutMoe => {
                    let fi = b.ffn_ckpt_idx.unwrap();
                    assert_eq!(fi, b.mixer_ckpt_idx);
                    assert!(idx.has_tensor(&format!("layers.{fi}.gate.weight")));
                    assert!(idx.has_tensor(&format!("layers.{fi}.shortcut_moe_pre_norm.weight")));
                    assert!(idx.has_tensor(&format!("layers.{fi}.experts.0.w1.weight")));
                    assert!(idx.has_tensor(&format!("layers.{fi}.experts.511.w2.weight_scale")));
                    // Verify skipped index `i+1` has no gate tensor
                    assert!(!idx.has_tensor(&format!("layers.{}.gate.weight", fi + 1)));
                }
                FfnKind::None => {
                    assert!(b.ffn_ckpt_idx.is_none());
                }
            }
        }
    }
}

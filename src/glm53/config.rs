//! `glm53::config` — Unified configuration parser, architecture discriminator, and TP/EP/Vocab
//! partitioner for **both** GLM-5.3 (`GlmMoeDsaForCausalLM`, `model_type: "glm_moe_dsa"`) and
//! GLM-5.3-Flash (`Glm5NextForConditionalGeneration`, `model_type: "glm5_next"` / `"glm5_next_text"`).

use crate::exl3::Codebook;
use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use serde_json::Value;
use std::path::{Path, PathBuf};

pub const GLM53_VOCAB_SIZE: usize = 154_880;
pub const GLM53_PAD_TOKEN_ID: u32 = 154_820;
pub const GLM53_EOS_IDS: [u32; 3] = [154_820, 154_827, 154_829];
pub const GLM53_THINK_START_ID: u32 = 154_841;
pub const GLM53_THINK_END_ID: u32 = 154_842;
pub const GLM53_IMAGE_START_ID: u32 = 154_830;
pub const GLM53_IMAGE_END_ID: u32 = 154_831;
pub const GLM53_VIDEO_START_ID: u32 = 154_832;
pub const GLM53_VIDEO_END_ID: u32 = 154_833;
pub const GLM53_IMAGE_TOKEN_ID: u32 = 154_854;
pub const GLM53_VIDEO_TOKEN_ID: u32 = 154_855;
pub const GLM53_DRAFTER_MASK_ID: u32 = 154_856;

/// Which GLM-5.3 architecture variant a checkpoint represents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Glm53Arch {
    /// Non-Flash `zai-org/GLM-5.3` (`GlmMoeDsaForCausalLM`, `model_type: "glm_moe_dsa"`):
    /// 78 layers + MTP L78, H=6144, 256 experts top-8, RoPE-64 interleaved MLA + full/shared DSA, unclamped SwiGLU.
    MoeDsa,
    /// Multimodal Flash `zai-org/GLM-5.3-Flash` (`Glm5NextForConditionalGeneration`, `model_type: "glm5_next"`):
    /// 45 layers + MTP L45, H=4096, 288 experts top-8, 4-stream mHC, 34 KDA + 11 NoPE-MLA (`index_kpool=4`),
    /// clamped SwiGLU (`10.0`), 24-block Vision encoder.
    NextFlash,
}

impl Glm53Arch {
    pub const fn label(self) -> &'static str {
        match self {
            Self::MoeDsa => "glm_moe_dsa",
            Self::NextFlash => "glm5_next",
        }
    }

    pub const fn text_prefix(self) -> &'static str {
        match self {
            Self::MoeDsa => "model",
            Self::NextFlash => "model.language_model",
        }
    }
}

/// Multi-core EXL3 package view selector (`k6-compact` default, `k8-compact`, `original`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreView {
    Default,
    K6,
    K8,
    Original,
}

impl CoreView {
    pub fn parse(s: Option<&str>) -> Result<Option<Self>> {
        let Some(raw) = s else { return Ok(None) };
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "default" => Ok(Some(Self::Default)),
            "k6" | "k6-compact" => Ok(Some(Self::K6)),
            "k8" | "k8-compact" => Ok(Some(Self::K8)),
            "orig" | "original" | "bf16" => Ok(Some(Self::Original)),
            other => bail!("unknown --glm53-core-view '{other}' (expected auto|k6|k8|original)"),
        }
    }
}

/// Per-layer attention block variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerAttnKind {
    /// Kimi Delta Attention (`Glm5NextTextLinearAttention`: 64 heads, hd=128, conv1d=4, gate_lower_bound=-5.0).
    Kda,
    /// Multi-head Latent Attention + DeepSeek Sparse Attention:
    /// - `full_indexer == true`: runs `wq_b` / `wk` / `weights_proj` (+ `kpool=4` on Flash)
    /// - `full_indexer == false`: reuses preceding full layer's `topk` token indices (`MoeDsa` `"shared"` layers).
    Mla {
        full_indexer: bool,
        kpool: usize,
        has_rope: bool,
    },
}

/// Per-layer MLP block variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerMlpKind {
    Dense,
    Moe,
}

#[derive(Clone, Debug)]
pub struct PackFormat {
    pub is_exl3: bool,
    pub is_tfq5: bool,
    pub default_codebook: Option<Codebook>,
    pub bits: f32,
    pub core_bits: usize,
    pub head_bits: usize,
}

impl PackFormat {
    pub fn label(&self) -> String {
        if self.is_tfq5 {
            format!("veloq1-tfq5-{:.2}bpw", self.bits)
        } else if self.is_exl3 {
            let cb = self.default_codebook.map(|c| c.as_str()).unwrap_or("exl3");
            format!("exl3-{cb}-k{}-core{}", self.bits as usize, self.core_bits)
        } else {
            "bf16".to_string()
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct VisionConfigRaw {
    #[serde(default = "def_vis_depth")]
    pub depth: usize,
    #[serde(default = "def_vis_hidden")]
    pub hidden_size: usize,
    #[serde(default = "def_vis_inter")]
    pub intermediate_size: usize,
    #[serde(default = "def_vis_heads")]
    pub num_heads: usize,
    #[serde(default = "def_vis_out_hidden")]
    pub out_hidden_size: usize,
    #[serde(default = "def_vis_patch")]
    pub patch_size: usize,
    #[serde(default = "def_vis_tpatch")]
    pub temporal_patch_size: usize,
    #[serde(default = "def_vis_merge")]
    pub spatial_merge_size: usize,
    #[serde(default = "def_vis_proj_inter")]
    pub projection_intermediate_size: usize,
    #[serde(default = "def_vis_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "def_vis_swiglu")]
    pub swiglu_limit: f32,
    #[serde(default = "def_true")]
    pub attention_bias: bool,
    #[serde(default = "def_vis_in_ch")]
    pub in_channels: usize,
    #[serde(default)]
    pub rope_parameters: Option<Value>,
}

fn def_vis_depth() -> usize { 24 }
fn def_vis_hidden() -> usize { 1024 }
fn def_vis_inter() -> usize { 4096 }
fn def_vis_heads() -> usize { 16 }
fn def_vis_out_hidden() -> usize { 4096 }
fn def_vis_patch() -> usize { 14 }
fn def_vis_tpatch() -> usize { 2 }
fn def_vis_merge() -> usize { 2 }
fn def_vis_proj_inter() -> usize { 10240 }
fn def_vis_eps() -> f32 { 1e-5 }
fn def_vis_swiglu() -> f32 { 10.0 }
fn def_vis_in_ch() -> usize { 3 }
fn def_true() -> bool { true }

#[derive(Clone, Debug)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub out_hidden_size: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub projection_intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub swiglu_limit: f32,
    pub attention_bias: bool,
    pub in_channels: usize,
    pub rope_theta: f32,
}

impl From<VisionConfigRaw> for VisionConfig {
    fn from(r: VisionConfigRaw) -> Self {
        let rope_theta = r
            .rope_parameters
            .as_ref()
            .and_then(|v| v.get("rope_theta"))
            .and_then(|x| x.as_f64())
            .unwrap_or(10000.0) as f32;
        Self {
            depth: r.depth,
            hidden_size: r.hidden_size,
            intermediate_size: r.intermediate_size,
            num_heads: r.num_heads,
            head_dim: r.hidden_size / r.num_heads.max(1),
            out_hidden_size: r.out_hidden_size,
            patch_size: r.patch_size,
            temporal_patch_size: r.temporal_patch_size,
            spatial_merge_size: r.spatial_merge_size,
            projection_intermediate_size: r.projection_intermediate_size,
            rms_norm_eps: r.rms_norm_eps,
            swiglu_limit: r.swiglu_limit,
            attention_bias: r.attention_bias,
            in_channels: r.in_channels,
            rope_theta,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Glm53Config {
    pub arch: Glm53Arch,
    pub config_path: PathBuf,
    pub index_path: PathBuf,
    pub pack_format: PackFormat,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_nextn_predict_layers: usize,
    pub first_k_dense_replace: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    /// Overridden per `GlmMoeDsaConfig.__post_init__` (`rope_dim == qk_rope_head_dim`, NEVER raw `head_dim=192`!).
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub rope_interleave: bool,
    pub rms_norm_eps: f32,
    pub swiglu_limit: f32,
    // MoE
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub routed_scaling_factor: f32,
    // DSA Indexer
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub index_kpool: usize,
    pub index_kpool_always_select_tail: bool,
    pub index_share_for_mtp_iteration: bool,
    // KDA (NextFlash)
    pub linear_num_heads: usize,
    pub linear_head_dim: usize,
    pub short_conv_kernel_size: usize,
    pub linear_gate_lower_bound: f32,
    // mHC (NextFlash)
    pub mhc: bool,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    // Per-layer schedules (length == num_hidden_layers)
    pub attn_kinds: Vec<LayerAttnKind>,
    pub mlp_kinds: Vec<LayerMlpKind>,
    pub mtp_attn_kind: Option<LayerAttnKind>,
    // Sequence & Special IDs
    pub max_position_embeddings: usize,
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: u32,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub image_start_token_id: u32,
    pub image_end_token_id: u32,
    pub video_start_token_id: u32,
    pub video_end_token_id: u32,
    pub vision: Option<VisionConfig>,
}

impl Glm53Config {
    /// Fast, side-effect-free directory check for `ShardFormat` / `serve` / `args` routing.
    /// Matches ONLY `glm_moe_dsa` (`GlmMoeDsaForCausalLM`) and `glm5_next` (`Glm5NextForConditionalGeneration`).
    pub fn is_glm53_dir(dir: &Path) -> bool {
        for cand in ["config.json", "config.k6.json", "config.k8.json", "config.original.json"] {
            let p = dir.join(cand);
            let Ok(txt) = std::fs::read_to_string(&p) else { continue };
            let Ok(v) = serde_json::from_str::<Value>(&txt) else { continue };
            if Self::detect_arch(&v).is_some() {
                return true;
            }
        }
        false
    }

    pub fn detect_arch(root: &Value) -> Option<Glm53Arch> {
        let mt = root.get("model_type").and_then(Value::as_str).unwrap_or("");
        match mt {
            "glm_moe_dsa" => return Some(Glm53Arch::MoeDsa),
            "glm5_next" | "glm5_next_text" => return Some(Glm53Arch::NextFlash),
            _ => {}
        }
        if let Some(arr) = root.get("architectures").and_then(Value::as_array) {
            for a in arr {
                match a.as_str().unwrap_or("") {
                    "GlmMoeDsaForCausalLM" => return Some(Glm53Arch::MoeDsa),
                    "Glm5NextForConditionalGeneration" | "Glm5NextTextForCausalLM" => {
                        return Some(Glm53Arch::NextFlash);
                    }
                    _ => {}
                }
            }
        }
        None
    }

    pub fn resolve_view_paths(dir: &Path, view: Option<CoreView>) -> (PathBuf, PathBuf) {
        let v = view.unwrap_or(CoreView::Default);
        let (cfg_cands, idx_cands): (&[&str], &[&str]) = match v {
            CoreView::K6 => (
                &["config.k6.json", "config.json"],
                &["model.k6.safetensors.index.json", "model.safetensors.index.json"],
            ),
            CoreView::K8 => (
                &["config.k8.json", "config.json"],
                &["model.k8.safetensors.index.json", "model.safetensors.index.json"],
            ),
            CoreView::Original => (
                &["config.original.json", "config.json"],
                &["model.original.safetensors.index.json", "model.safetensors.index.json"],
            ),
            CoreView::Default => (
                &["config.json", "config.k6.json", "config.k8.json"],
                &["model.safetensors.index.json", "model.k6.safetensors.index.json"],
            ),
        };
        let cfg_p = cfg_cands
            .iter()
            .map(|c| dir.join(c))
            .find(|p| p.exists())
            .unwrap_or_else(|| dir.join("config.json"));
        let idx_p = idx_cands
            .iter()
            .map(|c| dir.join(c))
            .find(|p| p.exists())
            .unwrap_or_else(|| dir.join("model.safetensors.index.json"));
        (cfg_p, idx_p)
    }

    pub fn load(dir: &Path, view: Option<CoreView>) -> Result<Self> {
        let (config_path, mut index_path) = Self::resolve_view_paths(dir, view);
        let txt = std::fs::read_to_string(&config_path)
            .with_context(|| format!("read GLM-5.3 config {}", config_path.display()))?;
        let root: Value = serde_json::from_str(&txt)
            .with_context(|| format!("parse GLM-5.3 config {}", config_path.display()))?;
        let arch = Self::detect_arch(&root)
            .ok_or_else(|| anyhow::anyhow!("{} is not a GLM-5.3 / GLM-5.3-Flash config", config_path.display()))?;

        // In pre-shipped rank dirs (`gb10_shard.json`), always prefer local `model.safetensors.index.json`.
        if dir.join(crate::shard_plan::SHARD_FILE).exists() && dir.join("model.safetensors.index.json").exists() {
            index_path = dir.join("model.safetensors.index.json");
        } else if matches!(view, None | Some(CoreView::Default)) && !dir.join("model.safetensors.index.json").exists() {
            if let Some(st_idx) = root
                .get("quantization_config")
                .and_then(|q| q.get("safetensors_index"))
                .and_then(Value::as_str)
            {
                let cand = dir.join(st_idx);
                if cand.exists() {
                    index_path = cand;
                }
            }
        }

        let tc = root.get("text_config").unwrap_or(&root);
        let qc = root.get("quantization_config").or_else(|| tc.get("quantization_config"));
        let mut pack_format = parse_pack_format(qc);
        if dir.join("pw_v5_tables.bin").is_file() {
            pack_format.is_tfq5 = true;
            if let Ok(m_txt) = std::fs::read_to_string(dir.join("quant_manifest.json")) {
                if let Ok(mv) = serde_json::from_str::<Value>(&m_txt) {
                    if let Some(bpw) = mv
                        .get("achieved_bpw")
                        .or_else(|| mv.get("mean_bpw"))
                        .and_then(Value::as_f64)
                    {
                        pack_format.bits = bpw as f32;
                    }
                }
            }
        }

        let gu = |v: &Value, k: &str, def: usize| -> usize {
            v.get(k).and_then(Value::as_u64).map(|x| x as usize).unwrap_or(def)
        };
        let gf = |v: &Value, k: &str, def: f32| -> f32 {
            v.get(k).and_then(Value::as_f64).map(|x| x as f32).unwrap_or(def)
        };
        let gb = |v: &Value, k: &str, def: bool| -> bool {
            v.get(k).and_then(Value::as_bool).unwrap_or(def)
        };

        let vocab_size = gu(tc, "vocab_size", GLM53_VOCAB_SIZE);
        let hidden_size = gu(tc, "hidden_size", if arch == Glm53Arch::MoeDsa { 6144 } else { 4096 });
        let intermediate_size = gu(tc, "intermediate_size", 12288);
        let moe_intermediate_size = gu(tc, "moe_intermediate_size", 2048);
        let num_hidden_layers = gu(tc, "num_hidden_layers", if arch == Glm53Arch::MoeDsa { 78 } else { 45 });
        let num_nextn_predict_layers = gu(tc, "num_nextn_predict_layers", 0);
        let first_k_dense_replace = gu(tc, "first_k_dense_replace", 3);
        let num_attention_heads = gu(tc, "num_attention_heads", 64);
        let num_key_value_heads = gu(tc, "num_key_value_heads", 64);
        let q_lora_rank = gu(tc, "q_lora_rank", if arch == Glm53Arch::MoeDsa { 2048 } else { 1536 });
        let kv_lora_rank = gu(tc, "kv_lora_rank", 512);
        let qk_nope_head_dim = gu(tc, "qk_nope_head_dim", if arch == Glm53Arch::MoeDsa { 192 } else { 256 });
        let mla_use_nope = gb(tc, "mla_use_nope", arch == Glm53Arch::NextFlash);
        let qk_rope_head_dim = if mla_use_nope {
            0
        } else {
            gu(tc, "qk_rope_head_dim", 64)
        };
        let qk_head_dim = qk_nope_head_dim + qk_rope_head_dim;
        let v_head_dim = gu(tc, "v_head_dim", 256);
        // Critical `GlmMoeDsaConfig.__post_init__` override: `rope_dim = qk_rope_head_dim` (64 on MoeDsa, 0 on NextFlash)!
        let rope_dim = qk_rope_head_dim;
        let rope_theta = tc
            .get("rope_parameters")
            .and_then(|r| r.get("rope_theta"))
            .and_then(Value::as_f64)
            .or_else(|| tc.get("rope_theta").and_then(Value::as_f64))
            .unwrap_or(8_000_000.0) as f32;
        let rope_interleave = gb(tc, "rope_interleave", true);
        let rms_norm_eps = gf(tc, "rms_norm_eps", 1e-5);
        let swiglu_limit = if arch == Glm53Arch::NextFlash {
            gf(tc, "swiglu_limit", 10.0)
        } else {
            gf(tc, "swiglu_limit", 0.0)
        };

        let n_routed_experts = gu(tc, "n_routed_experts", if arch == Glm53Arch::MoeDsa { 256 } else { 288 });
        let n_shared_experts = gu(tc, "n_shared_experts", 1);
        let num_experts_per_tok = gu(tc, "num_experts_per_tok", 8);
        let routed_scaling_factor = gf(tc, "routed_scaling_factor", 2.5);

        let index_n_heads = gu(tc, "index_n_heads", 32);
        let index_head_dim = gu(tc, "index_head_dim", 128);
        let index_topk = gu(tc, "index_topk", 2048);
        let index_kpool = if arch == Glm53Arch::NextFlash {
            gu(tc, "index_kpool", 4).max(1)
        } else {
            1
        };
        let index_kpool_always_select_tail = gb(tc, "index_kpool_always_select_tail", arch == Glm53Arch::NextFlash);
        let index_share_for_mtp_iteration = gb(tc, "index_share_for_mtp_iteration", true);

        let lac = tc.get("linear_attn_config");
        let linear_num_heads = lac.map(|l| gu(l, "num_heads", 64)).unwrap_or(64);
        let linear_head_dim = lac.map(|l| gu(l, "head_dim", 128)).unwrap_or(128);
        let short_conv_kernel_size = lac.map(|l| gu(l, "short_conv_kernel_size", 4)).unwrap_or(4);
        let linear_gate_lower_bound = lac.map(|l| gf(l, "gate_lower_bound", -5.0)).unwrap_or(-5.0);

        let mhc = gb(tc, "mhc", arch == Glm53Arch::NextFlash);
        let hc_mult = if mhc { gu(tc, "hc_mult", 4) } else { 1 };
        let hc_sinkhorn_iters = gu(tc, "hc_sinkhorn_iters", 20);
        let hc_eps = gf(tc, "hc_eps", 1e-6);

        let indexer_types: Vec<String> = tc
            .get("indexer_types")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).map(String::from).collect())
            .unwrap_or_default();
        let layer_types: Vec<String> = tc
            .get("layer_types")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).map(String::from).collect())
            .unwrap_or_default();
        let mlp_layer_types: Vec<String> = tc
            .get("mlp_layer_types")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).map(String::from).collect())
            .unwrap_or_default();

        let mut attn_kinds = Vec::with_capacity(num_hidden_layers);
        let mut mlp_kinds = Vec::with_capacity(num_hidden_layers);
        for l in 0..num_hidden_layers {
            let is_kda = match arch {
                Glm53Arch::MoeDsa => false,
                Glm53Arch::NextFlash => {
                    if let Some(lt) = layer_types.get(l) {
                        lt == "linear_attention"
                    } else {
                        l % 4 != 3
                    }
                }
            };
            if is_kda {
                attn_kinds.push(LayerAttnKind::Kda);
            } else {
                let full_idx = indexer_types
                    .get(l)
                    .map(|s| s != "shared")
                    .unwrap_or_else(|| {
                        if arch == Glm53Arch::MoeDsa {
                            l < 3 || (l >= 3 && (l - 2) % 4 == 0)
                        } else {
                            true
                        }
                    });
                attn_kinds.push(LayerAttnKind::Mla {
                    full_indexer: full_idx,
                    kpool: index_kpool,
                    has_rope: rope_dim > 0,
                });
            }

            let is_dense = mlp_layer_types
                .get(l)
                .map(|s| s == "dense")
                .unwrap_or(l < first_k_dense_replace);
            mlp_kinds.push(if is_dense { LayerMlpKind::Dense } else { LayerMlpKind::Moe });
        }

        let mtp_attn_kind = (num_nextn_predict_layers > 0).then_some(LayerAttnKind::Mla {
            full_indexer: true,
            kpool: index_kpool,
            has_rope: rope_dim > 0,
        });

        let max_position_embeddings = gu(tc, "max_position_embeddings", 1_048_576);
        let mut eos_token_ids = parse_eos_ids(tc.get("eos_token_id").or_else(|| root.get("eos_token_id")));
        for id in crate::request_opts::load_eos_token_ids(dir, &[]) {
            if !eos_token_ids.contains(&id) {
                eos_token_ids.push(id);
            }
        }
        let pad_token_id = tc
            .get("pad_token_id")
            .or_else(|| root.get("pad_token_id"))
            .and_then(Value::as_u64)
            .unwrap_or(GLM53_PAD_TOKEN_ID as u64) as u32;

        let image_token_id = gu(&root, "image_token_id", GLM53_IMAGE_TOKEN_ID as usize) as u32;
        let video_token_id = gu(&root, "video_token_id", GLM53_VIDEO_TOKEN_ID as usize) as u32;
        let image_start_token_id = gu(&root, "image_start_token_id", GLM53_IMAGE_START_ID as usize) as u32;
        let image_end_token_id = gu(&root, "image_end_token_id", GLM53_IMAGE_END_ID as usize) as u32;
        let video_start_token_id = gu(&root, "video_start_token_id", GLM53_VIDEO_START_ID as usize) as u32;
        let video_end_token_id = gu(&root, "video_end_token_id", GLM53_VIDEO_END_ID as usize) as u32;

        let vision = if let Some(vc) = root.get("vision_config") {
            let raw: VisionConfigRaw = serde_json::from_value(vc.clone()).context("parse vision_config")?;
            Some(VisionConfig::from(raw))
        } else {
            None
        };

        ensure!(vocab_size % 128 == 0, "GLM-5.3 vocab_size {vocab_size} must be a multiple of 128");
        ensure!(hidden_size % 128 == 0, "GLM-5.3 hidden_size {hidden_size} must be a multiple of 128");
        ensure!(qk_head_dim == 256 && v_head_dim == 256, "GLM-5.3 MLA expects qk_head_dim=256, v_head_dim=256");

        Ok(Self {
            arch,
            config_path,
            index_path,
            pack_format,
            vocab_size,
            hidden_size,
            intermediate_size,
            moe_intermediate_size,
            num_hidden_layers,
            num_nextn_predict_layers,
            first_k_dense_replace,
            num_attention_heads,
            num_key_value_heads,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            qk_head_dim,
            v_head_dim,
            rope_dim,
            rope_theta,
            rope_interleave,
            rms_norm_eps,
            swiglu_limit,
            n_routed_experts,
            n_shared_experts,
            num_experts_per_tok,
            routed_scaling_factor,
            index_n_heads,
            index_head_dim,
            index_topk,
            index_kpool,
            index_kpool_always_select_tail,
            index_share_for_mtp_iteration,
            linear_num_heads,
            linear_head_dim,
            short_conv_kernel_size,
            linear_gate_lower_bound,
            mhc,
            hc_mult,
            hc_sinkhorn_iters,
            hc_eps,
            attn_kinds,
            mlp_kinds,
            mtp_attn_kind,
            max_position_embeddings,
            eos_token_ids,
            pad_token_id,
            image_token_id,
            video_token_id,
            image_start_token_id,
            image_end_token_id,
            video_start_token_id,
            video_end_token_id,
            vision,
        })
    }

    pub fn n_kda_layers(&self) -> usize {
        self.attn_kinds.iter().filter(|k| matches!(k, LayerAttnKind::Kda)).count()
    }

    pub fn n_mla_layers(&self) -> usize {
        self.attn_kinds.iter().filter(|k| matches!(k, LayerAttnKind::Mla { .. })).count()
    }

    pub fn mtp_layer_idx(&self) -> Option<usize> {
        (self.num_nextn_predict_layers > 0).then_some(self.num_hidden_layers)
    }

    /// 128-element Hadamard-block-aligned vocab partition `[v0, v1)` across `world` TP ranks!
    /// Since `154,880 = 1210 * 128` (`1210` is NOT divisible by `4` or `8`), partitioning the `1210`
    /// 128-element blocks evenly (`base = 1210 / W`, first `1210 % W` ranks get `(base + 1) * 128`)
    /// guarantees every rank's EXL3 `lm_head.{svh, trellis}` slice is 100% 128-aligned!
    pub fn vocab_band(&self, world: usize, rank: usize) -> (usize, usize) {
        vocab_band_for_rank(self.vocab_size, world, rank)
    }

    /// Contiguous EP expert range `[e0, e1)` for `rank` in `0..world`.
    /// Works cleanly for both `E=256` (`32`/rank at TP=8) and `E=288` (`36`/rank at TP=8, `72`/rank at TP=4)!
    pub fn expert_range(&self, world: usize, rank: usize) -> (usize, usize) {
        expert_range_for_rank(self.n_routed_experts, world, rank)
    }
}

pub fn vocab_band_for_rank(vocab_size: usize, world: usize, rank: usize) -> (usize, usize) {
    assert!(vocab_size % 128 == 0 && rank < world && world >= 1);
    let blocks = vocab_size / 128;
    let base = blocks / world;
    let rem = blocks % world;
    let b0 = rank * base + rank.min(rem);
    let b_len = base + usize::from(rank < rem);
    (b0 * 128, (b0 + b_len) * 128)
}

pub fn expert_range_for_rank(n_experts: usize, world: usize, rank: usize) -> (usize, usize) {
    assert!(rank < world && world >= 1);
    let base = n_experts / world;
    let rem = n_experts % world;
    let e0 = rank * base + rank.min(rem);
    let len = base + usize::from(rank < rem);
    (e0, e0 + len)
}

fn parse_eos_ids(v: Option<&Value>) -> Vec<u32> {
    match v {
        Some(Value::Number(n)) => n.as_u64().map(|x| vec![x as u32]).unwrap_or_else(|| GLM53_EOS_IDS.to_vec()),
        Some(Value::Array(arr)) => {
            let out: Vec<u32> = arr.iter().filter_map(|x| x.as_u64().map(|n| n as u32)).collect();
            if out.is_empty() { GLM53_EOS_IDS.to_vec() } else { out }
        }
        _ => GLM53_EOS_IDS.to_vec(),
    }
}

fn parse_pack_format(qc: Option<&Value>) -> PackFormat {
    let Some(q) = qc else {
        return PackFormat {
            is_exl3: false,
            is_tfq5: false,
            default_codebook: None,
            bits: 16.0,
            core_bits: 16,
            head_bits: 16,
        };
    };
    let qm = q
        .get("quant_method")
        .or_else(|| q.get("format"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let is_exl3 = qm.eq_ignore_ascii_case("exl3");
    let is_tfq5 = qm.to_ascii_lowercase().contains("tfq5") || qm.to_ascii_lowercase().contains("veloq");
    let cb = q
        .get("codebook")
        .and_then(Value::as_str)
        .and_then(Codebook::from_name);
    let bits = q
        .get("bits")
        .or_else(|| q.get("target_bpw"))
        .and_then(Value::as_f64)
        .unwrap_or(if is_tfq5 { 2.25 } else { 4.0 }) as f32;
    let core_bits = q.get("core_bits").and_then(Value::as_u64).unwrap_or(if is_tfq5 { 4 } else { 6 }) as usize;
    let head_bits = q.get("head_bits").and_then(Value::as_u64).unwrap_or(if is_tfq5 { 12 } else { 6 }) as usize;
    PackFormat {
        is_exl3,
        is_tfq5,
        default_codebook: cb,
        bits,
        core_bits,
        head_bits,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocab_band_128_aligned_across_tp_worlds() {
        for world in [1usize, 2, 3, 4, 6, 8] {
            let mut prev_end = 0usize;
            for rank in 0..world {
                let (v0, v1) = vocab_band_for_rank(GLM53_VOCAB_SIZE, world, rank);
                assert_eq!(v0, prev_end);
                assert!(v1 > v0);
                assert_eq!(v0 % 128, 0, "TP={world} rank={rank} v0={v0} not 128-aligned");
                assert_eq!(v1 % 128, 0, "TP={world} rank={rank} v1={v1} not 128-aligned");
                prev_end = v1;
            }
            assert_eq!(prev_end, GLM53_VOCAB_SIZE);
        }
        // Specific TP=3 check: 1210 = 404 + 403 + 403 -> [51712, 51584, 51584]
        assert_eq!(vocab_band_for_rank(154_880, 3, 0), (0, 51_712));
        assert_eq!(vocab_band_for_rank(154_880, 3, 1), (51_712, 103_296));
        assert_eq!(vocab_band_for_rank(154_880, 3, 2), (103_296, 154_880));
        // Specific TP=6 check: 1210 = 4 * 202 + 2 * 201 -> [25856 x4, 25728 x2]
        assert_eq!(vocab_band_for_rank(154_880, 6, 0), (0, 25_856));
        assert_eq!(vocab_band_for_rank(154_880, 6, 3), (77_568, 103_424));
        assert_eq!(vocab_band_for_rank(154_880, 6, 4), (103_424, 129_152));
        assert_eq!(vocab_band_for_rank(154_880, 6, 5), (129_152, 154_880));
        // Specific TP=8 check: 1210 = 2 * 152 + 6 * 151 -> 19456 on ranks 0..1, 19328 on ranks 2..7
        assert_eq!(vocab_band_for_rank(154_880, 8, 0), (0, 19_456));
        assert_eq!(vocab_band_for_rank(154_880, 8, 1), (19_456, 38_912));
        assert_eq!(vocab_band_for_rank(154_880, 8, 2), (38_912, 58_240));
        assert_eq!(vocab_band_for_rank(154_880, 8, 7), (135_552, 154_880));
    }

    #[test]
    fn expert_partition_covers_256_and_288_cleanly() {
        for (e_tot, w, expected_each) in [
            (256usize, 8usize, 32usize),
            (288, 8, 36),
            (288, 6, 48),
            (288, 4, 72),
            (288, 3, 96),
            (256, 4, 64),
        ] {
            for r in 0..w {
                let (e0, e1) = expert_range_for_rank(e_tot, w, r);
                assert_eq!(e1 - e0, expected_each);
                assert_eq!(e0, r * expected_each);
            }
        }
    }

    #[test]
    fn parses_real_glm53_and_flash_configs_if_present() {
        let flash_dir = Path::new("/mnt/models2/GLM-5.3-Flash-EXL3-K4-MC-MUL1");
        if flash_dir.exists() {
            assert!(Glm53Config::is_glm53_dir(flash_dir));
            let cfg = Glm53Config::load(flash_dir, None).unwrap();
            assert_eq!(cfg.arch, Glm53Arch::NextFlash);
            assert_eq!(cfg.num_hidden_layers, 45);
            assert_eq!(cfg.n_kda_layers(), 34);
            assert_eq!(cfg.n_mla_layers(), 11);
            assert_eq!(cfg.rope_dim, 0);
            assert_eq!(cfg.qk_nope_head_dim, 256);
            assert_eq!(cfg.n_routed_experts, 288);
            assert_eq!(cfg.index_kpool, 4);
            assert!(cfg.mhc && cfg.hc_mult == 4);
            assert_eq!(cfg.swiglu_limit, 10.0);
            assert!(cfg.vision.is_some());
        }
        let moe_dir = Path::new("/mnt/models2/GLM-5.3-EXL3-K4-MC");
        if moe_dir.exists() {
            assert!(Glm53Config::is_glm53_dir(moe_dir));
            let cfg = Glm53Config::load(moe_dir, None).unwrap();
            assert_eq!(cfg.arch, Glm53Arch::MoeDsa);
            assert_eq!(cfg.num_hidden_layers, 78);
            assert_eq!(cfg.n_kda_layers(), 0);
            assert_eq!(cfg.n_mla_layers(), 78);
            // Critical override: head_dim=192 in JSON, but rope_dim MUST be qk_rope_head_dim=64!
            assert_eq!(cfg.rope_dim, 64);
            assert_eq!(cfg.qk_nope_head_dim, 192);
            assert_eq!(cfg.n_routed_experts, 256);
            let full_cnt = cfg
                .attn_kinds
                .iter()
                .filter(|k| matches!(k, LayerAttnKind::Mla { full_indexer: true, .. }))
                .count();
            assert_eq!(full_cnt, 21);
        }
    }
}

//! `hy4::gpu::weights` — Unified GPU weight loader for `HYV4Flash` (`Hy4-flash-VeloQ1-2.00bpw-Speed`
//! & `Hy4-flash-VeloQ1-3.35bpw-Quality`), handling `CHALICE-NVFP4` B32-frag repack, `BF12` lossless,
//! opt-in `FP8-B32` / `4/6-MSE NVFP4`, `TFP5` v5 LatentMoE TP/EP slicing, External Engram tables,
//! 5L `DFly2`, and Rank-0 27L ViT (`VmmArena` 2 MiB slabs + `O_DIRECT` stage cache).

use super::dp;
use crate::bf12::b32_pack_bf12;
use crate::flint::pack::nv4_frag_into;
use crate::hy4::config::{Hy4Config, LayerAttnKind, LayerMlpKind};
use crate::hy4::engram::{Hy4EngramLayerHash, Hy4EngramRuntime};
use crate::hy4::pack::{Hy4LinearStorage, Hy4Pack};
use crate::hy4::tp::shard::{Hy4Shard, MoeParallelMode};
use crate::kimi31::tfq5::{advise_hugepage_slice, load_tables, tfq5_layer_path, KimiTfp5Reader};
use crate::minicpm5::pack::quantize_fp8_b32;
use crate::shard_plan::{ShardInfo, SHARD_FILE};
use crate::vmm_arena::{VmmArena, WeightBuf};
use anyhow::{ensure, Context, Result};
use cudarc::driver::{CudaDevice, CudaSlice, DeviceSlice};
use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseDtype {
    Bf12,
    Fp8Attn,
    Fp8All,
    Nvfp4Safe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DensePackKind {
    Lossless,
    Fp8B32,
    Nvfp4,
}

impl From<crate::hy4::config::DenseDtype> for DenseDtype {
    fn from(d: crate::hy4::config::DenseDtype) -> Self {
        match d {
            crate::hy4::config::DenseDtype::Bf12 => Self::Bf12,
            crate::hy4::config::DenseDtype::Fp8Attn => Self::Fp8Attn,
            crate::hy4::config::DenseDtype::Fp8All => Self::Fp8All,
            crate::hy4::config::DenseDtype::Nvfp4Safe => Self::Nvfp4Safe,
        }
    }
}

impl DenseDtype {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf12" | "bf16" | "lossless" | "auto" => Some(Self::Bf12),
            "fp8-attn" | "fp8_attn" | "fp8" => Some(Self::Fp8Attn),
            "fp8-all" | "fp8_all" => Some(Self::Fp8All),
            "nvfp4-safe" | "nvfp4_safe" | "nvfp4" => Some(Self::Nvfp4Safe),
            _ => None,
        }
    }

    pub fn from_opts() -> Self {
        crate::opts::lookup("dense-dtype")
            .and_then(crate::opts::get)
            .and_then(|s| Self::parse(&s))
            .unwrap_or(Self::Bf12)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Bf12 => "bf12",
            Self::Fp8Attn => "fp8-attn",
            Self::Fp8All => "fp8-all",
            Self::Nvfp4Safe => "nvfp4-safe",
        }
    }

    #[inline]
    fn pack_kind(self, prefix: &str, n_out: usize, k_in: usize) -> DensePackKind {
        if self == Self::Bf12 {
            return DensePackKind::Lossless;
        }
        if k_in % 32 != 0 || k_in < 128 || n_out < 128 || (n_out * k_in) < 262_144 {
            return DensePackKind::Lossless;
        }
        if prefix.ends_with(".mlp.gate")
            || prefix.contains(".compressed_indexer.")
            || prefix.contains(".routed_expert_")
            || prefix.contains(".engram_layer.")
            || prefix.contains("mtp_fusion")
            || prefix.contains("confidence_head")
        {
            return DensePackKind::Lossless;
        }
        if prefix == "lm_head" {
            return if self == Self::Fp8All { DensePackKind::Fp8B32 } else { DensePackKind::Lossless };
        }
        match self {
            Self::Bf12 => DensePackKind::Lossless,
            Self::Fp8Attn | Self::Fp8All => DensePackKind::Fp8B32,
            Self::Nvfp4Safe => {
                let nv4_safe = prefix.ends_with(".gate_proj")
                    || prefix.ends_with(".up_proj")
                    || prefix.ends_with(".down_proj");
                if nv4_safe && k_in % 64 == 0 && n_out % 16 == 0 {
                    DensePackKind::Nvfp4
                } else {
                    DensePackKind::Fp8B32
                }
            }
        }
    }
}

pub enum Hy4LinearWeight {
    Nvfp4 {
        w: WeightBuf<u8>,
        s: CudaSlice<u8>,
        gs: f32,
        k_in: usize,
        n_out: usize,
    },
    Fp8B32 {
        w8: WeightBuf<u8>,
        sc: CudaSlice<f32>,
        ntiles: usize,
        k_in: usize,
        n_out: usize,
    },
    Bf12 {
        w12: WeightBuf<u8>,
        esc_off: CudaSlice<i32>,
        esc_kv: CudaSlice<u64>,
        eb: u32,
        k_in: usize,
        n_out: usize,
    },
    Bf16 {
        w: CudaSlice<u16>,
        n_out: usize,
        k_in: usize,
    },
}

impl Hy4LinearWeight {
    pub fn n_out(&self) -> usize {
        match self {
            Self::Nvfp4 { n_out, .. } | Self::Fp8B32 { n_out, .. } | Self::Bf12 { n_out, .. } | Self::Bf16 { n_out, .. } => *n_out,
        }
    }

    pub fn k_in(&self) -> usize {
        match self {
            Self::Nvfp4 { k_in, .. } | Self::Fp8B32 { k_in, .. } | Self::Bf12 { k_in, .. } | Self::Bf16 { k_in, .. } => *k_in,
        }
    }

    pub fn bytes(&self) -> usize {
        match self {
            Self::Nvfp4 { w, s, .. } => w.len() + s.len(),
            Self::Fp8B32 { w8, sc, .. } => w8.len() + sc.len() * 4,
            Self::Bf12 { w12, esc_off, esc_kv, .. } => w12.len() + esc_off.len() * 4 + esc_kv.len() * 8,
            Self::Bf16 { w, .. } => w.len() * 2,
        }
    }

    pub fn raw_weight_range(&self) -> (u64, usize) {
        match self {
            Self::Nvfp4 { w, .. } => (w.device_ptr_u64(), w.len()),
            Self::Fp8B32 { w8, .. } => (w8.device_ptr_u64(), w8.len()),
            Self::Bf12 { w12, .. } => (w12.device_ptr_u64(), w12.len()),
            Self::Bf16 { w, .. } => (dp(w), w.len() * 2),
        }
    }
}

pub struct IhcWeights {
    pub hc_fn: CudaSlice<f32>,    // [8, 4 * H]
    pub hc_base: CudaSlice<f32>,  // [8]
    pub hc_scale: CudaSlice<f32>, // [2]
}

pub struct HyperHeadWeights {
    pub fn_w: CudaSlice<f32>,  // [4, 4 * H]
    pub base: CudaSlice<f32>,  // [4]
    pub scale: CudaSlice<f32>, // [1]
}

pub struct IndexerWeights {
    pub token_key_proj: Hy4LinearWeight,
    pub token_key_norm: CudaSlice<u16>,
    pub key_value_proj_f32: CudaSlice<f32>, // [128, 128]
    pub key_gate_proj_f32: CudaSlice<f32>,  // [128, 128]
    pub intra_group_ape_f32: CudaSlice<f32>,// [4 * 128]
    pub key_norm_f32: CudaSlice<f32>,       // [128]
    pub query_proj: Hy4LinearWeight,        // [H_idx * 128, q_lora]
    pub head_weight_proj: Hy4LinearWeight,  // [H_idx, H]
}

pub struct MlaWeights {
    pub nh_local: usize,
    pub is_sparse: bool,
    pub window: usize,
    pub rope_theta: f32,
    pub q_a_proj: Hy4LinearWeight,
    pub q_a_norm: CudaSlice<u16>,
    pub q_b_proj: Hy4LinearWeight,
    pub kv_a_proj: Hy4LinearWeight,
    pub kv_a_norm: CudaSlice<u16>,
    pub w_uk: CudaSlice<u16>,             // [nh_local * 192 * 512]
    pub w_uv: CudaSlice<u16>,             // [nh_local * 256 * 512]
    pub linear_gate: Hy4LinearWeight,     // [nh_local * 256, H]
    pub o_proj: Hy4LinearWeight,          // [H, nh_local * 256]
    pub sinks: CudaSlice<f32>,            // [nh_local]
    pub post_proj_norm: CudaSlice<u16>,   // [H]
    pub indexer: Option<IndexerWeights>,
}

pub struct DenseMlpWeights {
    pub gate_proj: Hy4LinearWeight,
    pub up_proj: Hy4LinearWeight,
    pub down_proj: Hy4LinearWeight,
    pub post_norm: Option<CudaSlice<u16>>,
}

pub struct LatentMoeWeights {
    pub router_gate: Hy4LinearWeight,
    pub router_bias: CudaSlice<f32>,
    pub routed_down: Hy4LinearWeight, // [1536, 3072]
    pub routed_up: Hy4LinearWeight,   // [3072, 1536]
    pub shared: DenseMlpWeights,
    pub combine_norm: CudaSlice<u16>,
    pub i_local: usize,
    pub e0: usize,
    pub e1: usize,
    pub tier_layer: Option<usize>,
    pub w1_w: WeightBuf<u32>,
    pub w1_word_offs: CudaSlice<u64>,
    pub w1_rx2: CudaSlice<u8>,
    pub w1_scales: CudaSlice<u16>,
    pub w1_su: CudaSlice<u16>,
    pub w1_sv: CudaSlice<u16>,
    pub w3_w: WeightBuf<u32>,
    pub w3_word_offs: CudaSlice<u64>,
    pub w3_rx2: CudaSlice<u8>,
    pub w3_scales: CudaSlice<u16>,
    pub w3_su: CudaSlice<u16>,
    pub w3_sv: CudaSlice<u16>,
    pub w2_w: WeightBuf<u32>,
    pub w2_word_offs: CudaSlice<u64>,
    pub w2_rx2: CudaSlice<u8>,
    pub w2_scales: CudaSlice<u16>,
    pub w2_su: CudaSlice<u16>,
    pub w2_sv: CudaSlice<u16>,
}

pub struct EngramLayerDev {
    pub layer0: usize,
    pub hash: Hy4EngramLayerHash,
    pub lookup_table: Vec<i32>,
    pub per_head_norms: CudaSlice<u16>, // [n_heads * head_dim]
    pub value_proj: Hy4LinearWeight,    // [H, n_heads * head_dim] + bias
    pub value_bias: CudaSlice<u16>,
    pub key_projs: Vec<Hy4LinearWeight>,// 4 * [H, n_heads * head_dim]
    pub key_biases: Vec<CudaSlice<u16>>,
    pub norm_key: CudaSlice<u16>,       // [4 * H]
    pub norm_query: CudaSlice<u16>,     // [4 * H]
    pub pre_gamma: CudaSlice<u16>,      // [H]
    pub per_hc_scales: CudaSlice<u16>,  // [4 * H]
}

pub enum LayerMlpWeights {
    Dense(DenseMlpWeights),
    LatentMoe(LatentMoeWeights),
}

pub struct LayerWeights {
    pub hc_attn: IhcWeights,
    pub input_norm: CudaSlice<u16>,
    pub attn: MlaWeights,
    pub hc_mlp: IhcWeights,
    pub post_attn_norm: CudaSlice<u16>,
    pub engram: Option<EngramLayerDev>,
    pub mlp: LayerMlpWeights,
}

pub struct DflyLayerWeights {
    pub input_norm: CudaSlice<u16>,
    pub attn: MlaWeights,
    pub post_attn_norm: CudaSlice<u16>,
    pub mlp: DenseMlpWeights,
}

pub struct DflyHiddenCorrection {
    pub hidden_norm: CudaSlice<u16>,
    pub embed_norm: CudaSlice<u16>,
    pub gate_proj: Hy4LinearWeight,
    pub up_proj: Hy4LinearWeight,
    pub down_proj: Hy4LinearWeight,
}

pub struct DflyWeights {
    pub enorm: CudaSlice<u16>,
    pub hnorm: CudaSlice<u16>,
    pub eh_proj: Hy4LinearWeight,
    pub gate: CudaSlice<u16>,
    pub layers: Vec<DflyLayerWeights>,
    pub final_norm: CudaSlice<u16>,
    pub hidden_correction: Option<DflyHiddenCorrection>,
    pub conf_w: Option<Hy4LinearWeight>,
    pub conf_b: Option<CudaSlice<u16>>,
}

pub struct VitLayerDev {
    pub ln1_w: CudaSlice<u16>,
    pub ln1_b: CudaSlice<u16>,
    pub q_w: Hy4LinearWeight,
    pub q_b: CudaSlice<u16>,
    pub k_w: Hy4LinearWeight,
    pub k_b: CudaSlice<u16>,
    pub v_w: Hy4LinearWeight,
    pub v_b: CudaSlice<u16>,
    pub o_w: Hy4LinearWeight,
    pub o_b: CudaSlice<u16>,
    pub ln2_w: CudaSlice<u16>,
    pub ln2_b: CudaSlice<u16>,
    pub fc1_w: Hy4LinearWeight,
    pub fc1_b: CudaSlice<u16>,
    pub fc2_w: Hy4LinearWeight,
    pub fc2_b: CudaSlice<u16>,
}

pub struct VitWeights {
    pub patch_w: CudaSlice<u16>,         // [1152, 768] BF16
    pub patch_b: CudaSlice<u16>,         // [1152] BF16
    pub pos_embed: CudaSlice<u16>,       // [16385, 1152] BF16
    pub layers: Vec<VitLayerDev>,
    pub perceive_norm: CudaSlice<u16>,   // [1152] BF16
    pub perceive_proj0_w: CudaSlice<u16>,// [4608, 4608] BF16
    pub perceive_proj0_b: CudaSlice<u16>,// [4608] BF16
    pub perceive_proj2_w: Hy4LinearWeight,// [3072, 4608]
    pub perceive_proj2_b: CudaSlice<u16>,// [3072] BF16
    pub image_newline: CudaSlice<u16>,   // [3072] BF16
}

pub struct Hy4Weights {
    pub cfg: Hy4Config,
    pub shard: Hy4Shard,
    pub tfq5_lut_fp16: CudaSlice<u16>,
    pub tfq5_lut_e4m3: CudaSlice<u8>,
    pub tfq5_lut_e2m1: CudaSlice<u8>,
    pub tfq5_lut_e2m1_inv_gain: f32,
    pub embed_tokens: WeightBuf<u16>,
    pub final_norm: CudaSlice<u16>,
    pub hc_head: HyperHeadWeights,
    pub lm_head: Hy4LinearWeight,
    pub layers: Vec<LayerWeights>,
    pub dfly: Option<DflyWeights>,
    pub vit: Option<VitWeights>,
    pub engram_rt: Option<Arc<Hy4EngramRuntime>>,
    pub moe_tier: Option<Arc<crate::moe_tier::MoeTierManager>>,
    pub total_device_bytes: u64,
}

impl Hy4Weights {
    pub fn load(
        dev: &Arc<CudaDevice>,
        pack: &Hy4Pack,
        shard: &Hy4Shard,
        enable_dfly: bool,
        enable_vit: bool,
        dense_dtype: DenseDtype,
    ) -> Result<Self> {
        let cfg = &pack.cfg;
        let tier_opts = crate::moe_tier::MoeTierOpts::from_cli()?;
        let force_skip_stage = tier_opts.mode != crate::moe_tier::ExpertTierMode::Auto
            || tier_opts.vram_budget_bytes.is_some();
        if !force_skip_stage {
            if let Some(cached) = super::stage::try_load(dev, &pack.dir, cfg, shard, enable_dfly, enable_vit, dense_dtype)? {
                crate::uma_mem::trim(dev);
                return Ok(cached);
            }
        }

        let shard_info: Option<ShardInfo> = std::fs::read_to_string(pack.dir.join(SHARD_FILE))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok());
        let presliced: HashSet<String> = shard_info.map(|si| si.presliced.into_iter().collect()).unwrap_or_default();
        let can_defer_moe = tier_opts.mode != crate::moe_tier::ExpertTierMode::Vram
            && cfg.is_veloq1_tfp5
            && (shard.world == 1
                || (tier_opts.ep_enabled()
                    && matches!(shard.moe, MoeParallelMode::EpRange { .. })
                    && cfg.n_routed_experts % shard.world == 0));
        let extra_nvme_dirs = crate::tier_io::TierIoOpts::from_opts().nvme_dirs;

        let vmm = VmmArena::new(dev).ok();
        let tbl = load_tables(&pack.dir)?;
        let (lut_e2m1, tfq5_lut_e2m1_inv_gain, _) = crate::tfq5::build_lut_e2m1_from_fp16(&tbl.lut_fp16);
        let tfq5_lut_fp16 = dev.htod_sync_copy(&tbl.lut_fp16)?;
        let tfq5_lut_e4m3 = dev.htod_sync_copy(&tbl.lut_e4m3)?;
        let tfq5_lut_e2m1 = dev.htod_sync_copy(&lut_e2m1)?;

        let h = cfg.hidden_size;
        let embed_tokens = load_bf16_rows(dev, vmm.as_ref(), pack, &presliced, "model.embed_tokens.weight", shard.v0, shard.v1, h)?;
        let final_norm = dev.htod_sync_copy(&pack.read_as_bf16_u16("model.norm.weight")?)?;
        let hc_head = HyperHeadWeights {
            fn_w: dev.htod_sync_copy(&pack.read_f32("model.hc_head.hc_head_fn")?)?,
            base: dev.htod_sync_copy(&pack.read_f32("model.hc_head.hc_head_base")?)?,
            scale: dev.htod_sync_copy(&pack.read_f32("model.hc_head.hc_head_scale")?)?,
        };
        let lm_head = load_linear_slice(dev, vmm.as_ref(), pack, &presliced, "lm_head", 0, h, shard.v0, shard.v1, dense_dtype)?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("model.layers.{l}");
            let is_sparse = cfg.layer_attn[l] == LayerAttnKind::IndexedSparse;
            let (h0, h1) = shard.layer_heads(is_sparse);
            let win = if is_sparse { 0 } else { cfg.sliding_window };
            let theta = cfg.rope_theta_for_layer(l) as f32;

            let hc_attn = load_ihc(dev, pack, &format!("{lp}.hc_attn_layer"))?;
            let input_norm = dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{lp}.input_layernorm.weight"))?)?;
            let attn = load_mla(dev, vmm.as_ref(), pack, &presliced, cfg, &format!("{lp}.self_attn"), h0, h1, is_sparse, win, theta, dense_dtype)?;
            let hc_mlp = load_ihc(dev, pack, &format!("{lp}.hc_mlp_layer"))?;
            let post_attn_norm = dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{lp}.post_attention_layernorm.weight"))?)?;
            let engram = if cfg.engram.as_ref().map_or(false, |e| e.layer_ids_1based.contains(&(l + 1))) {
                Some(load_engram_layer(dev, vmm.as_ref(), pack, &presliced, cfg, l, dense_dtype)?)
            } else {
                None
            };
            let mlp = match cfg.layer_mlp[l] {
                LayerMlpKind::Dense => LayerMlpWeights::Dense(load_dense_mlp(
                    dev,
                    vmm.as_ref(),
                    pack,
                    &presliced,
                    &format!("{lp}.mlp"),
                    h,
                    shard.dense_i0,
                    shard.dense_i1,
                    dense_dtype,
                )?),
                LayerMlpKind::LatentMoe => LayerMlpWeights::LatentMoe(load_latent_moe(
                    dev,
                    vmm.as_ref(),
                    pack,
                    &presliced,
                    cfg,
                    shard,
                    l,
                    &lp,
                    dense_dtype,
                    can_defer_moe,
                )?),
            };
            layers.push(LayerWeights {
                hc_attn,
                input_norm,
                attn,
                hc_mlp,
                post_attn_norm,
                engram,
                mlp,
            });
            pack.evict_cache();
        }

        let dfly = if enable_dfly && pack.has("model.dfly_layers.0.self_attn.q_a_proj.weight") {
            let dc = cfg.dfly.as_ref().context("dfly config required")?;
            let mut dl = Vec::with_capacity(dc.num_hidden_layers);
            for i in 0..dc.num_hidden_layers {
                let dp = format!("model.dfly_layers.{i}");
                dl.push(DflyLayerWeights {
                    input_norm: dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{dp}.input_layernorm.weight"))?)?,
                    attn: load_mla(
                        dev,
                        vmm.as_ref(),
                        pack,
                        &presliced,
                        cfg,
                        &format!("{dp}.self_attn"),
                        shard.sparse_h0,
                        shard.sparse_h1,
                        false,
                        0,
                        cfg.rope_theta_sparse as f32,
                        dense_dtype,
                    )?,
                    post_attn_norm: dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{dp}.post_attention_layernorm.weight"))?)?,
                    mlp: {
                        let gate_wt = format!("{dp}.mlp.gate_proj.weight");
                        let dfly_inter = match pack.linear_storage(&format!("{dp}.mlp.gate_proj"))? {
                            Hy4LinearStorage::Bf16 { out_features, .. }
                            | Hy4LinearStorage::Nvfp4 { out_features, .. } => out_features,
                        };
                        let (df_i0, df_i1) = if presliced.contains(&gate_wt) {
                            (0, dfly_inter)
                        } else {
                            crate::hy4::tp::shard::aligned128_band(dfly_inter, shard.world, shard.rank)
                        };
                        anyhow::ensure!(
                            df_i1 > df_i0,
                            "{dp}.mlp: zero intermediate slice for world={} rank={} (inter={dfly_inter})",
                            shard.world,
                            shard.rank
                        );
                        load_dense_mlp(
                            dev,
                            vmm.as_ref(),
                            pack,
                            &presliced,
                            &format!("{dp}.mlp"),
                            h,
                            df_i0,
                            df_i1,
                            dense_dtype,
                        )?
                    },
                });
            }
            let hc = if pack.has("model.dfly_layers.hidden_correction.gate_proj.weight") {
                Some(DflyHiddenCorrection {
                    hidden_norm: dev.htod_sync_copy(&pack.read_as_bf16_u16("model.dfly_layers.hidden_correction.hidden_norm.weight")?)?,
                    embed_norm: dev.htod_sync_copy(&pack.read_as_bf16_u16("model.dfly_layers.hidden_correction.embed_norm.weight")?)?,
                    gate_proj: load_linear_slice(dev, vmm.as_ref(), pack, &presliced, "model.dfly_layers.hidden_correction.gate_proj", 0, 2 * h, 0, h, DenseDtype::Bf12)?,
                    up_proj: load_linear_slice(dev, vmm.as_ref(), pack, &presliced, "model.dfly_layers.hidden_correction.up_proj", 0, 2 * h, 0, h, DenseDtype::Bf12)?,
                    down_proj: load_linear_slice(dev, vmm.as_ref(), pack, &presliced, "model.dfly_layers.hidden_correction.down_proj", 0, h, 0, h, DenseDtype::Bf12)?,
                })
            } else {
                None
            };
            let (conf_w, conf_b) = if pack.has("model.dfly_layers.confidence_head.proj.weight") {
                (
                    Some(load_linear_slice(dev, vmm.as_ref(), pack, &presliced, "model.dfly_layers.confidence_head.proj", 0, h, 0, 1, DenseDtype::Bf12)?),
                    Some(dev.htod_sync_copy(&pack.read_as_bf16_u16("model.dfly_layers.confidence_head.proj.bias")?)?),
                )
            } else {
                (None, None)
            };
            Some(DflyWeights {
                enorm: dev.htod_sync_copy(&pack.read_as_bf16_u16("model.dfly_layers.mtp_fusion.enorm.weight")?)?,
                hnorm: dev.htod_sync_copy(&pack.read_as_bf16_u16("model.dfly_layers.mtp_fusion.hnorm.weight")?)?,
                eh_proj: load_linear_slice(dev, vmm.as_ref(), pack, &presliced, "model.dfly_layers.mtp_fusion.eh_proj", 0, 2 * h, 0, h, DenseDtype::Bf12)?,
                gate: dev.htod_sync_copy(&pack.read_as_bf16_u16("model.dfly_layers.mtp_fusion.gate")?)?,
                layers: dl,
                final_norm: dev.htod_sync_copy(&pack.read_as_bf16_u16("model.dfly_layers.final_norm.weight")?)?,
                hidden_correction: hc,
                conf_w,
                conf_b,
            })
        } else {
            None
        };

        let vit = if enable_vit && shard.rank == 0 && pack.has("vit.embeddings.patch_embedding.weight") {
            Some(load_vit_weights(dev, vmm.as_ref(), pack, &presliced, cfg)?)
        } else {
            None
        };

        let engram_rt = if cfg.engram.is_some() && shard.rank == 0 {
            let mode = crate::hy4::config::EngramRamMode::from_opts();
            let cache_mib = crate::hy4::config::resolve_engram_cache_mib(shard.world);
            Hy4EngramRuntime::open(&pack.dir, cfg, mode, cache_mib)?.map(Arc::new)
        } else {
            None
        };

        let mut effective_shard = shard.clone();
        let mut moe_tier: Option<Arc<crate::moe_tier::MoeTierManager>> = None;
        if can_defer_moe {
            pack.evict_cache();
            crate::uma_mem::trim(dev);
            let mut tfp5_layer_paths: Vec<(usize, std::path::PathBuf)> = Vec::new();
            for l in 0..cfg.num_hidden_layers {
                if cfg.layer_mlp[l] == LayerMlpKind::LatentMoe {
                    let fname = format!("moe_L{l:02}.tffp5");
                    let p = crate::tier_io::tfp5_stream::resolve_striped_layer_path(
                        &pack.dir,
                        &extra_nvme_dirs,
                        &fname,
                    );
                    tfp5_layer_paths.push((l, p));
                }
            }
            let Some(first_tfp5) = tfp5_layer_paths.first().map(|(_, p)| p) else {
                anyhow::bail!("hy4 can_defer_moe: model has zero LatentMoe layers");
            };
            let (file_experts, file_moe_ni) =
                crate::tier_io::tfp5_stream::Tfp5ExpertExtentTable::peek_layer_shape(first_tfp5)?;
            let tier_plan = plan_hy4_tfp5_tier(
                shard.world,
                shard.rank,
                cfg.n_routed_experts,
                cfg.moe_intermediate_size,
                file_experts,
                file_moe_ni,
                tier_opts.ep_enabled(),
            )?;
            let tiered = if let Some(plan) = tier_plan.as_ref() {
                crate::moe_tier::MoeTierManager::try_init_tfp5_ep_slice(
                    dev,
                    vmm.as_ref(),
                    &tfp5_layer_paths,
                    cfg.moe_hidden_size,
                    plan.file_moe_ni,
                    cfg.num_experts_per_tok,
                    None,
                    plan.file_ep_range,
                    Some(plan.global_e0),
                    &tier_opts,
                )?
            } else {
                None
            };
            if let Some((mgr, metas)) = tiered {
                if let Some(moe_mode) = tier_plan.and_then(|p| p.effective_moe) {
                    effective_shard.moe = moe_mode;
                }
                for meta in metas {
                    if let LayerMlpWeights::LatentMoe(ref mut m) = layers[meta.layer_idx].mlp {
                        m.i_local = cfg.moe_intermediate_size;
                        m.e0 = meta.ep_e0;
                        m.e1 = meta.ep_e0 + meta.e_local;
                        m.tier_layer = Some(meta.tier_pos);
                        m.w1_w = WeightBuf::upload(dev, None, &[0u32])?;
                        m.w1_word_offs = dev.htod_sync_copy(&meta.gt_word_offs)?;
                        m.w1_rx2 = dev.htod_sync_copy(&meta.gt_rx2)?;
                        m.w1_scales = dev.htod_sync_copy(&meta.gt_sc)?;
                        m.w1_su = dev.htod_sync_copy(&meta.gt_su)?;
                        m.w1_sv = dev.htod_sync_copy(&meta.gt_sv)?;
                        m.w3_w = WeightBuf::upload(dev, None, &[0u32])?;
                        m.w3_word_offs = dev.htod_sync_copy(&meta.up_word_offs)?;
                        m.w3_rx2 = dev.htod_sync_copy(&meta.up_rx2)?;
                        m.w3_scales = dev.htod_sync_copy(&meta.up_sc)?;
                        m.w3_su = dev.htod_sync_copy(&meta.up_su)?;
                        m.w3_sv = dev.htod_sync_copy(&meta.up_sv)?;
                        m.w2_w = WeightBuf::upload(dev, None, &[0u32])?;
                        m.w2_word_offs = dev.htod_sync_copy(&meta.dn_word_offs)?;
                        {
                            use cudarc::driver::DevicePtr;
                            mgr.bind_layer_word_offs(
                                meta.tier_pos,
                                *m.w1_word_offs.device_ptr(),
                                *m.w3_word_offs.device_ptr(),
                                *m.w2_word_offs.device_ptr(),
                            );
                        }
                        m.w2_rx2 = dev.htod_sync_copy(&meta.dn_rx2)?;
                        m.w2_scales = dev.htod_sync_copy(&meta.dn_sc)?;
                        m.w2_su = dev.htod_sync_copy(&meta.dn_su)?;
                        m.w2_sv = dev.htod_sync_copy(&meta.dn_sv)?;
                    }
                }
                moe_tier = Some(mgr);
            } else {
                // 100% resident VRAM fit -> upload full TFQ5 slabs with 0.00% overhead!
                let h_moe = cfg.moe_hidden_size;
                let i_moe = cfg.moe_intermediate_size;
                let e_tot = cfg.n_routed_experts;
                for l in 0..cfg.num_hidden_layers {
                    if let LayerMlpWeights::LatentMoe(ref mut m) = layers[l].mlp {
                        let tfp5_path = tfq5_layer_path(&pack.dir, l);
                        let reader = KimiTfp5Reader::open(&tfp5_path)?;
                        let (h_layer, i_local, e0, e1) = match shard.moe {
                            MoeParallelMode::TpSlice { i0, i1 } => {
                                (reader.load_tp_slice(e_tot, i0, i1, h_moe, i_moe)?, i1 - i0, 0, e_tot)
                            }
                            MoeParallelMode::EpRange { e0, e1 } => {
                                (reader.load_ep_range(e0, e1, h_moe, i_moe)?, i_moe, e0, e1)
                            }
                        };
                        m.i_local = i_local;
                        m.e0 = e0;
                        m.e1 = e1;
                        m.tier_layer = None;
                        m.w1_w = WeightBuf::upload(dev, vmm.as_ref(), &h_layer.w1_w)?;
                        m.w1_word_offs = dev.htod_sync_copy(&h_layer.w1_word_offs)?;
                        m.w1_rx2 = dev.htod_sync_copy(&h_layer.w1_rx2)?;
                        m.w1_scales = dev.htod_sync_copy(&h_layer.w1_scales)?;
                        m.w1_su = dev.htod_sync_copy(&h_layer.w1_su)?;
                        m.w1_sv = dev.htod_sync_copy(&h_layer.w1_sv)?;
                        m.w3_w = WeightBuf::upload(dev, vmm.as_ref(), &h_layer.w3_w)?;
                        m.w3_word_offs = dev.htod_sync_copy(&h_layer.w3_word_offs)?;
                        m.w3_rx2 = dev.htod_sync_copy(&h_layer.w3_rx2)?;
                        m.w3_scales = dev.htod_sync_copy(&h_layer.w3_scales)?;
                        m.w3_su = dev.htod_sync_copy(&h_layer.w3_su)?;
                        m.w3_sv = dev.htod_sync_copy(&h_layer.w3_sv)?;
                        m.w2_w = WeightBuf::upload(dev, vmm.as_ref(), &h_layer.w2_w)?;
                        m.w2_word_offs = dev.htod_sync_copy(&h_layer.w2_word_offs)?;
                        m.w2_rx2 = dev.htod_sync_copy(&h_layer.w2_rx2)?;
                        m.w2_scales = dev.htod_sync_copy(&h_layer.w2_scales)?;
                        m.w2_su = dev.htod_sync_copy(&h_layer.w2_su)?;
                        m.w2_sv = dev.htod_sync_copy(&h_layer.w2_sv)?;
                    }
                }
            }
        }

        let mut model = Self {
            cfg: cfg.clone(),
            shard: effective_shard,
            tfq5_lut_fp16,
            tfq5_lut_e4m3,
            tfq5_lut_e2m1,
            tfq5_lut_e2m1_inv_gain,
            embed_tokens,
            final_norm,
            hc_head,
            lm_head,
            layers,
            dfly,
            vit,
            engram_rt,
            moe_tier,
            total_device_bytes: 0,
        };
        model.total_device_bytes = model.compute_device_bytes();
        if model.moe_tier.is_none() {
            let _ = super::stage::try_save(dev, &pack.dir, &model, enable_dfly, enable_vit, dense_dtype);
        }
        crate::uma_mem::trim(dev);
        Ok(model)
    }

    pub fn compute_device_bytes(&self) -> u64 {
        let mut b = (self.embed_tokens.len() + self.final_norm.len() + self.tfq5_lut_fp16.len()) * 2
            + self.tfq5_lut_e4m3.len()
            + self.tfq5_lut_e2m1.len()
            + (self.hc_head.fn_w.len() + self.hc_head.base.len() + self.hc_head.scale.len()) * 4
            + self.lm_head.bytes();
        for l in &self.layers {
            b += (l.input_norm.len() + l.post_attn_norm.len()) * 2;
            b += (l.hc_attn.hc_fn.len() + l.hc_attn.hc_base.len() + l.hc_attn.hc_scale.len()) * 4;
            b += (l.hc_mlp.hc_fn.len() + l.hc_mlp.hc_base.len() + l.hc_mlp.hc_scale.len()) * 4;
            b += mla_bytes(&l.attn);
            if let Some(ref en) = l.engram {
                b += (en.per_head_norms.len() + en.value_bias.len() + en.norm_key.len() + en.norm_query.len() + en.pre_gamma.len() + en.per_hc_scales.len()) * 2
                    + en.value_proj.bytes()
                    + en.key_projs.iter().map(Hy4LinearWeight::bytes).sum::<usize>()
                    + en.key_biases.iter().map(|s| s.len() * 2).sum::<usize>();
            }
            match &l.mlp {
                LayerMlpWeights::Dense(d) => {
                    b += d.gate_proj.bytes() + d.up_proj.bytes() + d.down_proj.bytes() + d.post_norm.as_ref().map_or(0, |s| s.len() * 2);
                }
                LayerMlpWeights::LatentMoe(m) => {
                    b += m.router_gate.bytes()
                        + m.router_bias.len() * 4
                        + m.routed_down.bytes()
                        + m.routed_up.bytes()
                        + m.shared.gate_proj.bytes()
                        + m.shared.up_proj.bytes()
                        + m.shared.down_proj.bytes()
                        + m.combine_norm.len() * 2
                        + (m.w1_w.len() + m.w3_w.len() + m.w2_w.len()) * 4
                        + (m.w1_word_offs.len() + m.w3_word_offs.len() + m.w2_word_offs.len()) * 8
                        + (m.w1_rx2.len() + m.w3_rx2.len() + m.w2_rx2.len())
                        + (m.w1_scales.len() + m.w1_su.len() + m.w1_sv.len() + m.w3_scales.len() + m.w3_su.len() + m.w3_sv.len() + m.w2_scales.len() + m.w2_su.len() + m.w2_sv.len()) * 2;
                }
            }
        }
        if let Some(ref df) = self.dfly {
            b += (df.enorm.len() + df.hnorm.len() + df.gate.len() + df.final_norm.len()) * 2 + df.eh_proj.bytes();
            for dl in &df.layers {
                b += (dl.input_norm.len() + dl.post_attn_norm.len()) * 2 + mla_bytes(&dl.attn) + dl.mlp.gate_proj.bytes() + dl.mlp.up_proj.bytes() + dl.mlp.down_proj.bytes();
            }
            if let Some(ref hc) = df.hidden_correction {
                b += (hc.hidden_norm.len() + hc.embed_norm.len()) * 2 + hc.gate_proj.bytes() + hc.up_proj.bytes() + hc.down_proj.bytes();
            }
        }
        if let Some(ref v) = self.vit {
            b += (v.patch_w.len() + v.patch_b.len() + v.pos_embed.len() + v.perceive_norm.len() + v.perceive_proj0_w.len() + v.perceive_proj0_b.len() + v.perceive_proj2_b.len() + v.image_newline.len()) * 2
                + v.perceive_proj2_w.bytes();
            for ly in &v.layers {
                b += (ly.ln1_w.len() + ly.ln1_b.len() + ly.q_b.len() + ly.k_b.len() + ly.v_b.len() + ly.o_b.len() + ly.ln2_w.len() + ly.ln2_b.len() + ly.fc1_b.len() + ly.fc2_b.len()) * 2
                    + ly.q_w.bytes() + ly.k_w.bytes() + ly.v_w.bytes() + ly.o_w.bytes() + ly.fc1_w.bytes() + ly.fc2_w.bytes();
            }
        }
        let mut total = b as u64;
        if let Some(ref mgr) = self.moe_tier {
            let st = mgr.stats();
            total += st.l1_bytes + st.prefill_vram_bytes;
        }
        total
    }
}

fn mla_bytes(ml: &MlaWeights) -> usize {
    let mut b = ml.q_a_proj.bytes()
        + ml.q_b_proj.bytes()
        + ml.kv_a_proj.bytes()
        + ml.linear_gate.bytes()
        + ml.o_proj.bytes()
        + (ml.q_a_norm.len() + ml.kv_a_norm.len() + ml.w_uk.len() + ml.w_uv.len() + ml.post_proj_norm.len()) * 2
        + ml.sinks.len() * 4;
    if let Some(ref ix) = ml.indexer {
        b += ix.token_key_proj.bytes()
            + ix.query_proj.bytes()
            + ix.head_weight_proj.bytes()
            + ix.token_key_norm.len() * 2
            + (ix.key_value_proj_f32.len() + ix.key_gate_proj_f32.len() + ix.intra_group_ape_f32.len() + ix.key_norm_f32.len()) * 4;
    }
    b
}

fn load_ihc(dev: &Arc<CudaDevice>, pack: &Hy4Pack, pfx: &str) -> Result<IhcWeights> {
    Ok(IhcWeights {
        hc_fn: dev.htod_sync_copy(&pack.read_f32(&format!("{pfx}.hc_pre.hc_fn"))?)?,
        hc_base: dev.htod_sync_copy(&pack.read_f32(&format!("{pfx}.hc_pre.hc_base"))?)?,
        hc_scale: dev.htod_sync_copy(&pack.read_f32(&format!("{pfx}.hc_pre.hc_scale"))?)?,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_mla(
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    pack: &Hy4Pack,
    presliced: &HashSet<String>,
    cfg: &Hy4Config,
    sa: &str,
    h0: usize,
    h1: usize,
    is_sparse: bool,
    window: usize,
    rope_theta: f32,
    dense_dtype: DenseDtype,
) -> Result<MlaWeights> {
    let h = cfg.hidden_size;
    let ql = cfg.q_lora_rank;
    let nh_local = h1 - h0;
    let specs: Vec<(String, usize, usize, usize, usize, DenseDtype)> = if is_sparse
        && pack.has(&format!("{sa}.compressed_indexer.token_key_projection.weight"))
    {
        let ix = format!("{sa}.compressed_indexer");
        vec![
            (format!("{sa}.q_a_proj"), 0, h, 0, ql, dense_dtype),
            (format!("{sa}.q_b_proj"), 0, ql, h0 * 256, h1 * 256, dense_dtype),
            (format!("{sa}.kv_a_proj_with_mqa"), 0, h, 0, cfg.kv_lora_rank + cfg.qk_rope_head_dim, dense_dtype),
            (format!("{sa}.linear_gate"), 0, h, h0 * 256, h1 * 256, dense_dtype),
            (format!("{sa}.o_proj"), h0 * 256, h1 * 256, 0, h, dense_dtype),
            (format!("{ix}.token_key_projection"), 0, h, 0, cfg.index_head_dim, DenseDtype::Bf12),
            (format!("{ix}.query_projection"), 0, ql, 0, cfg.index_n_heads * cfg.index_head_dim, DenseDtype::Bf12),
            (format!("{ix}.head_weight_projection"), 0, h, 0, cfg.index_n_heads, DenseDtype::Bf12),
        ]
    } else {
        vec![
            (format!("{sa}.q_a_proj"), 0, h, 0, ql, dense_dtype),
            (format!("{sa}.q_b_proj"), 0, ql, h0 * 256, h1 * 256, dense_dtype),
            (format!("{sa}.kv_a_proj_with_mqa"), 0, h, 0, cfg.kv_lora_rank + cfg.qk_rope_head_dim, dense_dtype),
            (format!("{sa}.linear_gate"), 0, h, h0 * 256, h1 * 256, dense_dtype),
            (format!("{sa}.o_proj"), h0 * 256, h1 * 256, 0, h, dense_dtype),
        ]
    };
    let mut linears = load_linear_slices_batch(dev, vmm, pack, presliced, &specs)?.into_iter();
    let q_a_proj = linears.next().unwrap();
    let q_b_proj = linears.next().unwrap();
    let kv_a_proj = linears.next().unwrap();
    let linear_gate = linears.next().unwrap();
    let o_proj = linears.next().unwrap();

    let q_a_norm = dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{sa}.q_a_layernorm.weight"))?)?;
    let kv_a_norm = dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{sa}.kv_a_layernorm.weight"))?)?;

    let per_h = cfg.qk_nope_head_dim + cfg.v_head_dim;
    let kv_b_rows = load_bf16_rows_host(pack, presliced, &format!("{sa}.kv_b_proj.weight"), h0 * per_h, h1 * per_h, cfg.kv_lora_rank)?;
    let mut w_uk_host = Vec::with_capacity(nh_local * cfg.qk_nope_head_dim * cfg.kv_lora_rank);
    let mut w_uv_host = Vec::with_capacity(nh_local * cfg.v_head_dim * cfg.kv_lora_rank);
    for lh in 0..nh_local {
        let base = lh * per_h * cfg.kv_lora_rank;
        w_uk_host.extend_from_slice(&kv_b_rows[base..base + cfg.qk_nope_head_dim * cfg.kv_lora_rank]);
        w_uv_host.extend_from_slice(&kv_b_rows[base + cfg.qk_nope_head_dim * cfg.kv_lora_rank..base + per_h * cfg.kv_lora_rank]);
    }
    let w_uk = dev.htod_sync_copy(&w_uk_host)?;
    let w_uv = dev.htod_sync_copy(&w_uv_host)?;
    let sink_name = format!("{sa}.learnable_sink_param");
    let sinks_all = pack.read_f32(&sink_name)?;
    let sinks_slice = if presliced.contains(&sink_name) || sinks_all.len() == nh_local {
        &sinks_all[..nh_local]
    } else {
        &sinks_all[h0..h1]
    };
    let sinks = dev.htod_sync_copy(sinks_slice)?;
    let post_proj_norm = dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{sa}.post_proj_norm.weight"))?)?;

    let indexer = if specs.len() > 5 {
        let ix = format!("{sa}.compressed_indexer");
        let token_key_proj = linears.next().unwrap();
        let query_proj = linears.next().unwrap();
        let head_weight_proj = linears.next().unwrap();
        Some(IndexerWeights {
            token_key_proj,
            token_key_norm: dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{ix}.token_key_norm.weight"))?)?,
            key_value_proj_f32: dev.htod_sync_copy(&pack.read_f32(&format!("{ix}.key_value_projection.weight"))?)?,
            key_gate_proj_f32: dev.htod_sync_copy(&pack.read_f32(&format!("{ix}.key_gate_projection.weight"))?)?,
            intra_group_ape_f32: dev.htod_sync_copy(&pack.read_f32(&format!("{ix}.intra_group_ape"))?)?,
            key_norm_f32: dev.htod_sync_copy(&pack.read_f32(&format!("{ix}.key_norm.weight"))?)?,
            query_proj,
            head_weight_proj,
        })
    } else {
        None
    };

    Ok(MlaWeights {
        nh_local,
        is_sparse,
        window,
        rope_theta,
        q_a_proj,
        q_a_norm,
        q_b_proj,
        kv_a_proj,
        kv_a_norm,
        w_uk,
        w_uv,
        linear_gate,
        o_proj,
        sinks,
        post_proj_norm,
        indexer,
    })
}

fn load_engram_layer(
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    pack: &Hy4Pack,
    presliced: &HashSet<String>,
    cfg: &Hy4Config,
    layer0: usize,
    dense_dtype: DenseDtype,
) -> Result<EngramLayerDev> {
    let ecfg = cfg.engram.as_ref().context("engram cfg")?;
    let lp = format!("model.layers.{layer0}.engram_layer");
    let lookup_table = pack.read_i32(&format!("{lp}.lookup_table"))?;
    let hash = Hy4EngramLayerHash::build(ecfg, layer0, &lookup_table)?;
    let n_heads = hash.n_heads();
    let ehd = ecfg.head_dim;
    let in_dim = n_heads * ehd;
    let h = cfg.hidden_size;

    let mut norms_h = Vec::with_capacity(n_heads * ehd);
    for hh in 0..n_heads {
        norms_h.extend_from_slice(&pack.read_as_bf16_u16(&format!("{lp}.lookup_per_head_norms.{hh}.weight"))?);
    }
    let mut eng_specs = Vec::with_capacity(5);
    eng_specs.push((format!("{lp}.value_proj"), 0, in_dim, 0, h, dense_dtype));
    for c in 0..4 {
        eng_specs.push((format!("{lp}.key_projs.{c}"), 0, in_dim, 0, h, dense_dtype));
    }
    let mut eng_linears = load_linear_slices_batch(dev, vmm, pack, presliced, &eng_specs)?.into_iter();
    let value_proj = eng_linears.next().unwrap();
    let value_bias = dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{lp}.value_proj.bias"))?)?;
    let mut key_projs = Vec::with_capacity(4);
    let mut key_biases = Vec::with_capacity(4);
    let mut nk_h = Vec::with_capacity(4 * h);
    let mut nq_h = Vec::with_capacity(4 * h);
    let mut sc_h = Vec::with_capacity(4 * h);
    for c in 0..4 {
        key_projs.push(eng_linears.next().unwrap());
        key_biases.push(dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{lp}.key_projs.{c}.bias"))?)?);
        nk_h.extend_from_slice(&pack.read_as_bf16_u16(&format!("{lp}.norm_key.{c}.weight"))?);
        nq_h.extend_from_slice(&pack.read_as_bf16_u16(&format!("{lp}.norm_query.{c}.weight"))?);
        sc_h.extend_from_slice(&pack.read_as_bf16_u16(&format!("{lp}.unified_per_hc_scales.{c}"))?);
    }
    Ok(EngramLayerDev {
        layer0,
        hash,
        lookup_table,
        per_head_norms: dev.htod_sync_copy(&norms_h)?,
        value_proj,
        value_bias,
        key_projs,
        key_biases,
        norm_key: dev.htod_sync_copy(&nk_h)?,
        norm_query: dev.htod_sync_copy(&nq_h)?,
        pre_gamma: dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{lp}.unified_pre_gamma"))?)?,
        per_hc_scales: dev.htod_sync_copy(&sc_h)?,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_dense_mlp(
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    pack: &Hy4Pack,
    presliced: &HashSet<String>,
    mp: &str,
    h: usize,
    i0: usize,
    i1: usize,
    dense_dtype: DenseDtype,
) -> Result<DenseMlpWeights> {
    let post_norm = if pack.has(&format!("{mp}.post_fc2_norm.weight")) {
        Some(dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{mp}.post_fc2_norm.weight"))?)?)
    } else {
        None
    };
    let specs = [
        (format!("{mp}.gate_proj"), 0, h, i0, i1, dense_dtype),
        (format!("{mp}.up_proj"), 0, h, i0, i1, dense_dtype),
        (format!("{mp}.down_proj"), i0, i1, 0, h, dense_dtype),
    ];
    let mut ws = load_linear_slices_batch(dev, vmm, pack, presliced, &specs)?.into_iter();
    Ok(DenseMlpWeights {
        gate_proj: ws.next().unwrap(),
        up_proj: ws.next().unwrap(),
        down_proj: ws.next().unwrap(),
        post_norm,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_latent_moe(
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    pack: &Hy4Pack,
    presliced: &HashSet<String>,
    cfg: &Hy4Config,
    shard: &Hy4Shard,
    layer_idx: usize,
    lp: &str,
    dense_dtype: DenseDtype,
    defer_tfq5: bool,
) -> Result<LatentMoeWeights> {
    let h = cfg.hidden_size;
    let h_moe = cfg.moe_hidden_size;
    let i_moe = cfg.moe_intermediate_size;
    let e_tot = cfg.n_routed_experts;

    let sh_post_norm = if pack.has(&format!("{lp}.mlp.shared_experts.post_fc2_norm.weight")) {
        Some(dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{lp}.mlp.shared_experts.post_fc2_norm.weight"))?)?)
    } else {
        None
    };
    let specs = [
        (format!("{lp}.mlp.gate"), 0, h, 0, e_tot, DenseDtype::Bf12),
        (format!("{lp}.mlp.routed_expert_down_proj"), 0, h, 0, h_moe, DenseDtype::Bf12),
        (format!("{lp}.mlp.routed_expert_up_proj"), 0, h_moe, 0, h, DenseDtype::Bf12),
        (format!("{lp}.mlp.shared_experts.gate_proj"), 0, h, shard.shared_i0, shard.shared_i1, dense_dtype),
        (format!("{lp}.mlp.shared_experts.up_proj"), 0, h, shard.shared_i0, shard.shared_i1, dense_dtype),
        (format!("{lp}.mlp.shared_experts.down_proj"), shard.shared_i0, shard.shared_i1, 0, h, dense_dtype),
    ];
    let mut ws = load_linear_slices_batch(dev, vmm, pack, presliced, &specs)?.into_iter();
    let router_gate = ws.next().unwrap();
    let router_bias = dev.htod_sync_copy(&pack.read_f32(&format!("{lp}.mlp.gate.e_score_correction_bias"))?)?;
    let routed_down = ws.next().unwrap();
    let routed_up = ws.next().unwrap();
    let shared = DenseMlpWeights {
        gate_proj: ws.next().unwrap(),
        up_proj: ws.next().unwrap(),
        down_proj: ws.next().unwrap(),
        post_norm: sh_post_norm,
    };
    let combine_norm = dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{lp}.mlp.combine_output_norm.weight"))?)?;

    if defer_tfq5 {
        return Ok(LatentMoeWeights {
            router_gate,
            router_bias,
            routed_down,
            routed_up,
            shared,
            combine_norm,
            i_local: i_moe,
            e0: 0,
            e1: e_tot,
            tier_layer: None,
            w1_w: WeightBuf::upload(dev, None, &[0u32])?,
            w1_word_offs: dev.htod_sync_copy(&[0u64])?,
            w1_rx2: dev.htod_sync_copy(&[0u8])?,
            w1_scales: dev.htod_sync_copy(&[0u16])?,
            w1_su: dev.htod_sync_copy(&[0u16])?,
            w1_sv: dev.htod_sync_copy(&[0u16])?,
            w3_w: WeightBuf::upload(dev, None, &[0u32])?,
            w3_word_offs: dev.htod_sync_copy(&[0u64])?,
            w3_rx2: dev.htod_sync_copy(&[0u8])?,
            w3_scales: dev.htod_sync_copy(&[0u16])?,
            w3_su: dev.htod_sync_copy(&[0u16])?,
            w3_sv: dev.htod_sync_copy(&[0u16])?,
            w2_w: WeightBuf::upload(dev, None, &[0u32])?,
            w2_word_offs: dev.htod_sync_copy(&[0u64])?,
            w2_rx2: dev.htod_sync_copy(&[0u8])?,
            w2_scales: dev.htod_sync_copy(&[0u16])?,
            w2_su: dev.htod_sync_copy(&[0u16])?,
            w2_sv: dev.htod_sync_copy(&[0u16])?,
        });
    }

    let tfp5_path = tfq5_layer_path(&pack.dir, layer_idx);
    let reader = KimiTfp5Reader::open(&tfp5_path)?;
    let (h_layer, i_local, e0, e1) = match shard.moe {
        MoeParallelMode::TpSlice { i0, i1 } => {
            (reader.load_tp_slice(e_tot, i0, i1, h_moe, i_moe)?, i1 - i0, 0, e_tot)
        }
        MoeParallelMode::EpRange { e0, e1 } => {
            (reader.load_ep_range(e0, e1, h_moe, i_moe)?, i_moe, e0, e1)
        }
    };
    Ok(LatentMoeWeights {
        router_gate,
        router_bias,
        routed_down,
        routed_up,
        shared,
        combine_norm,
        i_local,
        e0,
        e1,
        tier_layer: None,
        w1_w: WeightBuf::upload(dev, vmm, &h_layer.w1_w)?,
        w1_word_offs: dev.htod_sync_copy(&h_layer.w1_word_offs)?,
        w1_rx2: dev.htod_sync_copy(&h_layer.w1_rx2)?,
        w1_scales: dev.htod_sync_copy(&h_layer.w1_scales)?,
        w1_su: dev.htod_sync_copy(&h_layer.w1_su)?,
        w1_sv: dev.htod_sync_copy(&h_layer.w1_sv)?,
        w3_w: WeightBuf::upload(dev, vmm, &h_layer.w3_w)?,
        w3_word_offs: dev.htod_sync_copy(&h_layer.w3_word_offs)?,
        w3_rx2: dev.htod_sync_copy(&h_layer.w3_rx2)?,
        w3_scales: dev.htod_sync_copy(&h_layer.w3_scales)?,
        w3_su: dev.htod_sync_copy(&h_layer.w3_su)?,
        w3_sv: dev.htod_sync_copy(&h_layer.w3_sv)?,
        w2_w: WeightBuf::upload(dev, vmm, &h_layer.w2_w)?,
        w2_word_offs: dev.htod_sync_copy(&h_layer.w2_word_offs)?,
        w2_rx2: dev.htod_sync_copy(&h_layer.w2_rx2)?,
        w2_scales: dev.htod_sync_copy(&h_layer.w2_scales)?,
        w2_su: dev.htod_sync_copy(&h_layer.w2_su)?,
        w2_sv: dev.htod_sync_copy(&h_layer.w2_sv)?,
    })
}

fn load_vit_weights(
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    pack: &Hy4Pack,
    presliced: &HashSet<String>,
    cfg: &Hy4Config,
) -> Result<VitWeights> {
    let vcfg = cfg.vision.as_ref().context("vision cfg required")?;
    let hv = vcfg.hidden_size;
    let inter = vcfg.intermediate_size;
    let mut layers = Vec::with_capacity(vcfg.num_hidden_layers);
    for i in 0..vcfg.num_hidden_layers {
        let vp = format!("vit.layers.{i}");
        layers.push(VitLayerDev {
            ln1_w: dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{vp}.input_layernorm.weight"))?)?,
            ln1_b: dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{vp}.input_layernorm.bias"))?)?,
            q_w: load_linear_slice(dev, vmm, pack, presliced, &format!("{vp}.self_attn.q_proj"), 0, hv, 0, hv, DenseDtype::Bf12)?,
            q_b: dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{vp}.self_attn.q_proj.bias"))?)?,
            k_w: load_linear_slice(dev, vmm, pack, presliced, &format!("{vp}.self_attn.k_proj"), 0, hv, 0, hv, DenseDtype::Bf12)?,
            k_b: dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{vp}.self_attn.k_proj.bias"))?)?,
            v_w: load_linear_slice(dev, vmm, pack, presliced, &format!("{vp}.self_attn.v_proj"), 0, hv, 0, hv, DenseDtype::Bf12)?,
            v_b: dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{vp}.self_attn.v_proj.bias"))?)?,
            o_w: load_linear_slice(dev, vmm, pack, presliced, &format!("{vp}.self_attn.o_proj"), 0, hv, 0, hv, DenseDtype::Bf12)?,
            o_b: dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{vp}.self_attn.o_proj.bias"))?)?,
            ln2_w: dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{vp}.post_attention_layernorm.weight"))?)?,
            ln2_b: dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{vp}.post_attention_layernorm.bias"))?)?,
            fc1_w: load_linear_slice(dev, vmm, pack, presliced, &format!("{vp}.mlp.dense_h_to_4h"), 0, hv, 0, inter, DenseDtype::Bf12)?,
            fc1_b: dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{vp}.mlp.dense_h_to_4h.bias"))?)?,
            fc2_w: load_linear_slice(dev, vmm, pack, presliced, &format!("{vp}.mlp.dense_4h_to_h"), 0, inter, 0, hv, DenseDtype::Bf12)?,
            fc2_b: dev.htod_sync_copy(&pack.read_as_bf16_u16(&format!("{vp}.mlp.dense_4h_to_h.bias"))?)?,
        });
    }
    Ok(VitWeights {
        patch_w: dev.htod_sync_copy(&pack.read_as_bf16_u16("vit.embeddings.patch_embedding.weight")?)?,
        patch_b: dev.htod_sync_copy(&pack.read_as_bf16_u16("vit.embeddings.patch_embedding.bias")?)?,
        pos_embed: dev.htod_sync_copy(&pack.read_as_bf16_u16("vit.embeddings.position_embedding.weight")?)?,
        layers,
        perceive_norm: dev.htod_sync_copy(&pack.read_as_bf16_u16("vit.perceive.norm.weight")?)?,
        perceive_proj0_w: dev.htod_sync_copy(&pack.read_as_bf16_u16("vit.perceive.proj.0.weight")?)?,
        perceive_proj0_b: dev.htod_sync_copy(&pack.read_as_bf16_u16("vit.perceive.proj.0.bias")?)?,
        perceive_proj2_w: load_linear_slice(dev, vmm, pack, presliced, "vit.perceive.proj.2", 0, hv * 4, 0, vcfg.out_hidden_size, DenseDtype::Bf12)?,
        perceive_proj2_b: dev.htod_sync_copy(&pack.read_as_bf16_u16("vit.perceive.proj.2.bias")?)?,
        image_newline: dev.htod_sync_copy(&pack.read_as_bf16_u16("vit.perceive.image_newline")?)?,
    })
}

enum CpuPackedLinear {
    Nvfp4 {
        w_frag: Vec<u8>,
        s_frag: Vec<u8>,
        gs: f32,
        k_in: usize,
        n_out: usize,
    },
    Bf12 {
        buf: Vec<u8>,
        esc_off: Vec<i32>,
        esc_kv: Vec<u64>,
        e_base: u32,
        k_in: usize,
        n_out: usize,
    },
    Fp8B32 {
        w8: Vec<u8>,
        sc: Vec<f32>,
        ntiles: usize,
        k_in: usize,
        n_out: usize,
    },
    Bf16 {
        w: Vec<u16>,
        k_in: usize,
        n_out: usize,
    },
}

fn pack_bf16_cpu(
    prefix: &str,
    host_u16: &[u16],
    n_out: usize,
    k_in: usize,
    dense_dtype: DenseDtype,
) -> CpuPackedLinear {
    match dense_dtype.pack_kind(prefix, n_out, k_in) {
        DensePackKind::Nvfp4 => {
            let w_bf: Vec<half::bf16> = host_u16.iter().copied().map(half::bf16::from_bits).collect();
            let q = crate::quant::quantize_nvfp4_46mse_bf16(&w_bf, n_out, k_in);
            let mut w_frag = vec![0u8; q.qweight.len()];
            let mut s_frag = vec![0u8; q.scales.len()];
            nv4_frag_into(&q.qweight, &q.scales, n_out, k_in, &mut w_frag, &mut s_frag);
            advise_hugepage_slice(&w_frag);
            let gs = if q.global_scale > 0.0 { 1.0 / q.global_scale } else { 1.0 };
            return CpuPackedLinear::Nvfp4 { w_frag, s_frag, gs, k_in, n_out };
        }
        DensePackKind::Fp8B32 => {
            let (w8, sc, ntiles) = quantize_fp8_b32(host_u16, n_out, k_in);
            advise_hugepage_slice(&w8);
            return CpuPackedLinear::Fp8B32 { w8, sc, ntiles, k_in, n_out };
        }
        DensePackKind::Lossless => {}
    }
    if k_in % 32 == 0 && k_in >= 128 && n_out >= 128 && n_out % 2 == 0 {
        let p12 = b32_pack_bf12(host_u16, n_out, k_in);
        advise_hugepage_slice(&p12.buf);
        CpuPackedLinear::Bf12 {
            buf: p12.buf,
            esc_off: p12.esc_off,
            esc_kv: p12.esc_kv,
            e_base: p12.e_base,
            k_in,
            n_out,
        }
    } else {
        CpuPackedLinear::Bf16 {
            w: host_u16.to_vec(),
            k_in,
            n_out,
        }
    }
}

fn prepare_linear_slice_cpu(
    pack: &Hy4Pack,
    presliced: &HashSet<String>,
    prefix: &str,
    k0: usize,
    k1: usize,
    n0: usize,
    n1: usize,
    dense_dtype: DenseDtype,
) -> Result<CpuPackedLinear> {
    let k_len = k1 - k0;
    let n_len = n1 - n0;
    match pack.linear_storage(prefix)? {
        Hy4LinearStorage::Nvfp4 { out_features: disk_n, in_features: disk_k } => {
            let w_key = format!("{prefix}.weight");
            let ws_key = format!("{prefix}.weight_scale");
            let ws2_key = format!("{prefix}.weight_scale_2");
            let is_pre = presliced.contains(&w_key);
            ensure!(
                n_len % 16 == 0 && k_len % 64 == 0 && k0 % 16 == 0 && k1 % 16 == 0,
                "{prefix}: NVFP4 slice must satisfy N%16==0, K%64==0, k%16==0"
            );
            let disk_k2 = disk_k / 2;
            let disk_k16 = disk_k / 16;
            let want_k2 = k_len / 2;
            let want_k16 = k_len / 16;
            let (codes, scales) = if is_pre || (disk_n == n_len && disk_k == k_len) {
                (pack.read_raw(&w_key)?, pack.read_raw(&ws_key)?)
            } else if disk_k == k_len && k0 == 0 {
                (
                    pack.read_raw_range(&w_key, (n0 * disk_k2) as u64, n_len * disk_k2)?,
                    pack.read_raw_range(&ws_key, (n0 * disk_k16) as u64, n_len * disk_k16)?,
                )
            } else {
                let c_full = pack.read_raw_range(&w_key, (n0 * disk_k2) as u64, n_len * disk_k2)?;
                let s_full = pack.read_raw_range(&ws_key, (n0 * disk_k16) as u64, n_len * disk_k16)?;
                let mut c_out = vec![0u8; n_len * want_k2];
                let mut s_out = vec![0u8; n_len * want_k16];
                for r in 0..n_len {
                    c_out[r * want_k2..(r + 1) * want_k2].copy_from_slice(&c_full[r * disk_k2 + k0 / 2..r * disk_k2 + k1 / 2]);
                    s_out[r * want_k16..(r + 1) * want_k16].copy_from_slice(&s_full[r * disk_k16 + k0 / 16..r * disk_k16 + k1 / 16]);
                }
                (c_out, s_out)
            };
            let gs_vec = pack.read_f32(&ws2_key)?;
            ensure!(gs_vec.len() == 1 && gs_vec[0].is_finite() && gs_vec[0] > 0.0, "{ws2_key}: invalid scale_2");
            let mut w_frag = vec![0u8; codes.len()];
            let mut s_frag = vec![0u8; scales.len()];
            nv4_frag_into(&codes, &scales, n_len, k_len, &mut w_frag, &mut s_frag);
            advise_hugepage_slice(&w_frag);
            Ok(CpuPackedLinear::Nvfp4 { w_frag, s_frag, gs: gs_vec[0], k_in: k_len, n_out: n_len })
        }
        Hy4LinearStorage::Bf16 { out_features: disk_n, in_features: disk_k } => {
            let wt_name = format!("{prefix}.weight");
            let is_pre = presliced.contains(&wt_name);
            let host_u16: Vec<u16> = if is_pre || (disk_k == k_len && disk_n == n_len) {
                pack.read_as_bf16_u16(&wt_name)?
            } else if disk_k == k_len && k0 == 0 {
                load_bf16_rows_host(pack, presliced, &wt_name, n0, n1, k_len)?
            } else {
                let full = pack.read_as_bf16_u16(&wt_name)?;
                let mut sliced = Vec::with_capacity(n_len * k_len);
                for r in n0..n1 {
                    let base = r * disk_k;
                    sliced.extend_from_slice(&full[base + k0..base + k1]);
                }
                sliced
            };
            Ok(pack_bf16_cpu(prefix, &host_u16, n_len, k_len, dense_dtype))
        }
    }
}

fn upload_prepared_linear(
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    prep: CpuPackedLinear,
) -> Result<Hy4LinearWeight> {
    match prep {
        CpuPackedLinear::Nvfp4 { w_frag, s_frag, gs, k_in, n_out } => Ok(Hy4LinearWeight::Nvfp4 {
            w: WeightBuf::upload(dev, vmm, &w_frag)?,
            s: dev.htod_sync_copy(&s_frag)?,
            gs,
            k_in,
            n_out,
        }),
        CpuPackedLinear::Bf12 { buf, esc_off, esc_kv, e_base, k_in, n_out } => Ok(Hy4LinearWeight::Bf12 {
            w12: WeightBuf::upload(dev, vmm, &buf)?,
            esc_off: dev.htod_sync_copy(&esc_off)?,
            esc_kv: dev.htod_sync_copy(&esc_kv)?,
            eb: e_base,
            k_in,
            n_out,
        }),
        CpuPackedLinear::Fp8B32 { w8, sc, ntiles, k_in, n_out } => Ok(Hy4LinearWeight::Fp8B32 {
            w8: WeightBuf::upload(dev, vmm, &w8)?,
            sc: dev.htod_sync_copy(&sc)?,
            ntiles,
            k_in,
            n_out,
        }),
        CpuPackedLinear::Bf16 { w, k_in, n_out } => Ok(Hy4LinearWeight::Bf16 {
            w: dev.htod_sync_copy(&w)?,
            n_out,
            k_in,
        }),
    }
}

fn load_linear_slices_batch(
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    pack: &Hy4Pack,
    presliced: &HashSet<String>,
    specs: &[(String, usize, usize, usize, usize, DenseDtype)],
) -> Result<Vec<Hy4LinearWeight>> {
    if specs.is_empty() {
        return Ok(Vec::new());
    }
    let n_workers = crate::load_pf::tfq5_io_workers(specs.len());
    let preps: Vec<CpuPackedLinear> = if n_workers <= 1 {
        let mut out = Vec::with_capacity(specs.len());
        for (prefix, k0, k1, n0, n1, dd) in specs {
            out.push(prepare_linear_slice_cpu(pack, presliced, prefix, *k0, *k1, *n0, *n1, *dd)?);
        }
        out
    } else {
        let next_idx = AtomicUsize::new(0);
        let slots: Vec<Mutex<Option<CpuPackedLinear>>> =
            (0..specs.len()).map(|_| Mutex::new(None)).collect();
        let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
        std::thread::scope(|sc| {
            for _ in 0..n_workers {
                sc.spawn(|| loop {
                    if first_err.lock().unwrap().is_some() {
                        break;
                    }
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= specs.len() {
                        break;
                    }
                    let (ref prefix, k0, k1, n0, n1, dd) = specs[idx];
                    match prepare_linear_slice_cpu(pack, presliced, prefix, k0, k1, n0, n1, dd) {
                        Ok(p) => {
                            *slots[idx].lock().unwrap() = Some(p);
                        }
                        Err(e) => {
                            let mut g = first_err.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                            break;
                        }
                    }
                });
            }
        });
        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(e);
        }
        slots.into_iter().map(|s| s.into_inner().unwrap().expect("worker packed slot")).collect()
    };
    let mut out = Vec::with_capacity(preps.len());
    for p in preps {
        out.push(upload_prepared_linear(dev, vmm, p)?);
    }
    Ok(out)
}

/// Load-time `4/6-MSE` NVFP4 weight-only quantization of `DFly2`'s 5-layer attention & MLP backbone
/// (`ST-SPEC-020`, `--dfly-nvfp4 on`). Works even on warm `stage_v1` hits without invalidating caches,
/// keeping `eh_proj` and `hidden_correction` lossless BF12. Returns `(before_bytes, after_bytes)`.
pub fn quantize_dfly_to_nvfp4_46mse(
    dev: &Arc<CudaDevice>,
    dfly: &mut DflyWeights,
) -> Result<(usize, usize)> {
    fn quant_one(dev: &Arc<CudaDevice>, w: &mut Hy4LinearWeight) -> Result<(usize, usize)> {
        let (before, k_in, n_out, buf_u8, esc_off, esc_kv, eb) = match w {
            Hy4LinearWeight::Bf12 { w12, esc_off, esc_kv, eb, k_in, n_out } => {
                if *k_in % 64 != 0 || *n_out % 16 != 0 || (*n_out * *k_in) < 262_144 {
                    return Ok((0, 0));
                }
                let nbytes = w12.len();
                let before = nbytes + esc_off.len() * 4 + esc_kv.len() * 8;
                let mut buf_u8 = vec![0u8; nbytes];
                dev.bind_to_thread()?;
                let r = unsafe {
                    cudarc::driver::sys::cuMemcpyDtoH_v2(
                        buf_u8.as_mut_ptr() as *mut std::ffi::c_void,
                        *w12.device_ptr(),
                        nbytes,
                    )
                };
                anyhow::ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "dfly nv4 dtoh w12: {r:?}");
                let eo = dev.dtoh_sync_copy(esc_off)?;
                let ek = dev.dtoh_sync_copy(esc_kv)?;
                (before, *k_in, *n_out, buf_u8, eo, ek, *eb)
            }
            _ => return Ok((0, 0)),
        };
        let bf16_bits = crate::bf12::b32_unpack_bf12_matrix(&buf_u8, &esc_off, &esc_kv, eb, n_out, k_in);
        let w_bf: Vec<half::bf16> = bf16_bits.into_iter().map(half::bf16::from_bits).collect();
        let q = crate::quant::quantize_nvfp4_46mse_bf16(&w_bf, n_out, k_in);
        let mut w_frag = vec![0u8; q.qweight.len()];
        let mut s_frag = vec![0u8; q.scales.len()];
        nv4_frag_into(&q.qweight, &q.scales, n_out, k_in, &mut w_frag, &mut s_frag);
        let gs = if q.global_scale > 0.0 { 1.0 / q.global_scale } else { 1.0 };
        let after = w_frag.len() + s_frag.len();
        *w = Hy4LinearWeight::Nvfp4 {
            w: WeightBuf::upload(dev, None, &w_frag)?,
            s: dev.htod_sync_copy(&s_frag)?,
            gs,
            k_in,
            n_out,
        };
        Ok((before, after))
    }

    dev.synchronize()?;
    let mut tot_before = 0usize;
    let mut tot_after = 0usize;
    for l in &mut dfly.layers {
        for lin in [
            &mut l.attn.q_a_proj,
            &mut l.attn.q_b_proj,
            &mut l.attn.kv_a_proj,
            &mut l.attn.linear_gate,
            &mut l.attn.o_proj,
            &mut l.mlp.gate_proj,
            &mut l.mlp.up_proj,
            &mut l.mlp.down_proj,
        ] {
            let (b, a) = quant_one(dev, lin)?;
            tot_before += b;
            tot_after += a;
        }
    }
    dev.synchronize()?;
    Ok((tot_before, tot_after))
}

#[allow(clippy::too_many_arguments)]
pub fn load_linear_slice(
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    pack: &Hy4Pack,
    presliced: &HashSet<String>,
    prefix: &str,
    k0: usize,
    k1: usize,
    n0: usize,
    n1: usize,
    dense_dtype: DenseDtype,
) -> Result<Hy4LinearWeight> {
    let prep = prepare_linear_slice_cpu(pack, presliced, prefix, k0, k1, n0, n1, dense_dtype)?;
    upload_prepared_linear(dev, vmm, prep)
}

fn load_bf16_rows_host(
    pack: &Hy4Pack,
    presliced: &HashSet<String>,
    name: &str,
    r0: usize,
    r1: usize,
    cols: usize,
) -> Result<Vec<u16>> {
    let ti = pack.info(name).with_context(|| format!("lookup {name}"))?;
    let r_len = r1 - r0;
    if presliced.contains(name) || ti.shape.first().copied() == Some(r_len) {
        return pack.read_as_bf16_u16(name);
    }
    if ti.dtype == "BF16" {
        let off = (r0 * cols * 2) as u64;
        let raw = pack.read_raw_range(name, off, r_len * cols * 2)?;
        return Ok(raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect());
    }
    let full = pack.read_as_bf16_u16(name)?;
    Ok(full[r0 * cols..r1 * cols].to_vec())
}

fn load_bf16_rows(
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    pack: &Hy4Pack,
    presliced: &HashSet<String>,
    name: &str,
    r0: usize,
    r1: usize,
    cols: usize,
) -> Result<WeightBuf<u16>> {
    let host = load_bf16_rows_host(pack, presliced, name, r0, r1, cols)?;
    WeightBuf::upload(dev, vmm, &host)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Hy4Tfp5TierPlan {
    file_ep_range: Option<(usize, usize)>,
    global_e0: usize,
    file_moe_ni: usize,
    effective_moe: Option<MoeParallelMode>,
}

/// Resolve how deferred `.tffp5` MoE tiering maps global expert IDs against an on-disk
/// container that may be full (`TP=1` / shared NAS), EP-presliced (`TP=8`, e.g. `64` experts
/// keeping `e{e0:03}..e{e1-1:03}`), or TP-presliced (`TP=2,3,4,6`, `file_moe_ni < full_moe_ni`).
fn plan_hy4_tfp5_tier(
    world: usize,
    rank: usize,
    total_model_experts: usize,
    full_moe_ni: usize,
    file_experts: usize,
    file_moe_ni: usize,
    ep_enabled: bool,
) -> Result<Option<Hy4Tfp5TierPlan>> {
    if world <= 1 {
        anyhow::ensure!(
            file_experts == total_model_experts && file_moe_ni == full_moe_ni,
            "TP=1 expected ({total_model_experts} experts, moe_ni={full_moe_ni}) in .tffp5, got ({file_experts}, {file_moe_ni})"
        );
        return Ok(Some(Hy4Tfp5TierPlan {
            file_ep_range: None,
            global_e0: 0,
            file_moe_ni,
            effective_moe: None,
        }));
    }
    if file_moe_ni < full_moe_ni {
        return Ok(None);
    }
    if !ep_enabled || total_model_experts == 0 || total_model_experts % world != 0 {
        return Ok(None);
    }
    let per = total_model_experts / world;
    let e0 = rank * per;
    let e1 = (rank + 1) * per;
    if file_experts == per {
        Ok(Some(Hy4Tfp5TierPlan {
            file_ep_range: None,
            global_e0: e0,
            file_moe_ni,
            effective_moe: Some(MoeParallelMode::EpRange { e0, e1 }),
        }))
    } else if file_experts == total_model_experts {
        Ok(Some(Hy4Tfp5TierPlan {
            file_ep_range: Some((e0, e1)),
            global_e0: e0,
            file_moe_ni,
            effective_moe: Some(MoeParallelMode::EpRange { e0, e1 }),
        }))
    } else {
        anyhow::bail!(
            "unexpected .tffp5 shape for TP={world} rank={rank}: file has {file_experts} experts (expected {total_model_experts} or {per}), file_moe_ni={file_moe_ni}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_hy4_tfp5_tier_handles_tp1_presliced_ep8_unsliced_ep_and_tpslice() -> Result<()> {
        // TP=1 full file
        assert_eq!(
            plan_hy4_tfp5_tier(1, 0, 512, 1536, 512, 1536, true)?,
            Some(Hy4Tfp5TierPlan {
                file_ep_range: None,
                global_e0: 0,
                file_moe_ni: 1536,
                effective_moe: None,
            })
        );
        // TP=8 pre-sliced EP container (64 experts on rank 1 -> global 64..128, no inner file slice)
        assert_eq!(
            plan_hy4_tfp5_tier(8, 1, 512, 1536, 64, 1536, true)?,
            Some(Hy4Tfp5TierPlan {
                file_ep_range: None,
                global_e0: 64,
                file_moe_ni: 1536,
                effective_moe: Some(MoeParallelMode::EpRange { e0: 64, e1: 128 }),
            })
        );
        // TP=8 unsliced container (e.g. IPC / head NAS 512 experts)
        assert_eq!(
            plan_hy4_tfp5_tier(8, 2, 512, 1536, 512, 1536, true)?,
            Some(Hy4Tfp5TierPlan {
                file_ep_range: Some((128, 192)),
                global_e0: 128,
                file_moe_ni: 1536,
                effective_moe: Some(MoeParallelMode::EpRange { e0: 128, e1: 192 }),
            })
        );
        // TP=4 pre-sliced TP container (512 experts, moe_ni=384) must not enter EP tiering
        assert_eq!(plan_hy4_tfp5_tier(4, 1, 512, 1536, 512, 384, true)?, None);
        // Mismatched expert count fails loudly
        assert!(plan_hy4_tfp5_tier(8, 1, 512, 1536, 32, 1536, true).is_err());
        Ok(())
    }
}

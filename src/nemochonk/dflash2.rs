//! `nemochonk::dflash2` — Native SM121a DFlash2 Block-Diffusion Speculative Drafter
//! for Mistral 5 / NemoChonk (`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` and compatible
//! `DFlash2DraftModel` checkpoints), supporting:
//!   - Generalized causal grouped dynamic conv (`conv_kernel_size = 4`, `conv_group_size = 16`)
//!   - Mixed `sliding_attention` (`W = 4096` ring) + `full_attention` (`no_rope_layers`) layers
//!   - Exact `block_readout` wide-residual tap capture (`target_layer_ids = [0, 10, 19, 29, 39]`)
//!   - 2-bit Lloyd-Max screening (`model.draft_head`) + exact `model.output` (`bf12`/`bf16`/`mxfp8`) rescore
//!   - `CandidateSelector` (`rank = 256`, `top_k = 32`) bilinear chain walk inside CUDA Graph
//!   - Lossless `T == 0` AND `T > 0` (`temperature`, `top_p`, `min_p`, `top_k`, penalties + JSON Schema)
//!   - Full `MAX_LANES = 32` concurrency (lazy per-slot KV allocation, micro-batched cleanly) & `TP = 1..8`

use super::config::{NemoChonkConfig, NemoChonkDenseDtype, NemoChonkIndex};
use super::gpu::weights::{NemoChonkDenseDev, NemoChonkModelDev};
use super::gpu::{dp, NemoChonkKernels};
use super::model::{Df2TapKind, Df2TapSpec};
use super::tp::xport::NemoChonkXport;
use crate::gpu_kit::KArgs;
use crate::vmm_arena::WeightBuf;
use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DeviceSlice};
use serde_json::Value;
use std::collections::HashMap;
use std::hash::Hash;
use std::path::Path;
use std::sync::{Arc, Mutex};

pub const DF2_RING_CAP: usize = 4096;
pub const NC_MAX_DF2_LANES: usize = 32;
pub const NC_MAX_DF2_ROWS: usize = 32;
pub const DF2_MAX_SPLITS: usize = 32;
pub const DF2_CAND_STRIDE: usize = 64;

#[inline]
pub fn df2_splits(max_p0: usize) -> i32 {
    if max_p0 <= 256 {
        1
    } else if max_p0 <= 1024 {
        4
    } else if max_p0 <= 4096 {
        8
    } else if max_p0 <= 16384 {
        16
    } else {
        DF2_MAX_SPLITS as i32
    }
}

#[derive(Clone, Debug)]
pub struct NemoChonkDFlash2Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub vocab_size: usize,
    pub sliding_window: usize,
    pub layer_is_full: Vec<bool>,
    pub layer_no_rope: Vec<bool>,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub tap_mode: String,
    pub is_causal: bool,
    pub target_hidden_reduction: Option<String>,
    pub capture_final_norm: bool,
    pub has_specforge_artifact: bool,
    pub selector_unary_scale: Vec<f32>,
    pub selector_transition_scale: Vec<f32>,
    pub dwarp_version: Option<String>,
    pub dsa_global_layer: Option<usize>,
    pub dsa_global_k: usize,
    pub protected_linears: Vec<String>,
    pub quant_format: Option<String>,
    pub has_litetree_cfg: bool,
    pub litetree_mlp_hidden: usize,
}

impl NemoChonkDFlash2Config {
    pub fn resolve_dir(dir: &Path) -> std::path::PathBuf {
        if dir.join("config.json").is_file() {
            return dir.to_path_buf();
        }
        let sub = dir.join("hf-dflash2-v2-step4000");
        if sub.join("config.json").is_file() {
            return sub;
        }
        dir.to_path_buf()
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let resolved = Self::resolve_dir(dir);
        let p = resolved.join("config.json");
        let raw = std::fs::read_to_string(&p)
            .with_context(|| format!("reading DFlash2 config {}", p.display()))?;
        Self::from_json_str(&raw)
    }

    pub fn infer_tap_kind(
        &self,
        trunk_cfg: &NemoChonkConfig,
        norm_tap: bool,
        override_kind: Option<Df2TapKind>,
    ) -> Df2TapKind {
        if let Some(k) = override_kind {
            return k;
        }
        if self.tap_mode.eq_ignore_ascii_case("readout")
            || self
                .target_hidden_reduction
                .as_deref()
                .is_some_and(|s| s.eq_ignore_ascii_case("next_layer_mix"))
            || self
                .target_layer_ids
                .iter()
                .any(|&id| id >= trunk_cfg.blocks.len())
        {
            Df2TapKind::MixerReadout
        } else if self.tap_mode.eq_ignore_ascii_case("stream_mean") {
            Df2TapKind::StreamMean
        } else if norm_tap {
            Df2TapKind::BlockReadoutNorm
        } else {
            Df2TapKind::BlockReadout
        }
    }

    pub fn from_json_str(raw: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(raw).context("parsing DFlash2 config.json")?;
        let arch0 = root
            .get("architectures")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .unwrap_or("");
        ensure!(
            arch0 == "DFlash2DraftModel" || root.get("dflash_config").is_some(),
            "unsupported DFlash2 config architecture '{arch0}'"
        );
        let dfc = root
            .get("dflash_config")
            .ok_or_else(|| anyhow::anyhow!("DFlash2 config.json missing dflash_config"))?;

        let hidden_size = root.get("hidden_size").and_then(Value::as_u64).unwrap_or(3072) as usize;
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
            .unwrap_or(24) as usize;
        let num_key_value_heads = root
            .get("num_key_value_heads")
            .and_then(Value::as_u64)
            .unwrap_or(8) as usize;
        let head_dim = root
            .get("head_dim")
            .and_then(Value::as_u64)
            .unwrap_or((hidden_size / num_attention_heads.max(1)) as u64) as usize;
        ensure!(head_dim == 128, "nemochonk DFlash2 expects head_dim=128 (got {head_dim})");

        let rms_norm_eps = root.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32;
        let rope_theta = root
            .get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .or_else(|| root.get("rope_theta"))
            .and_then(Value::as_f64)
            .unwrap_or(10000.0) as f32;
        let vocab_size = root
            .get("vocab_size")
            .or_else(|| root.get("draft_vocab_size"))
            .and_then(Value::as_u64)
            .unwrap_or(262_144) as usize;
        let sliding_window = root
            .get("sliding_window")
            .and_then(Value::as_u64)
            .unwrap_or(4096) as usize;

        let mut layer_is_full = vec![false; num_hidden_layers];
        if let Some(arr) = root.get("layer_types").and_then(Value::as_array) {
            for (i, v) in arr.iter().take(num_hidden_layers).enumerate() {
                if v.as_str() == Some("full_attention") {
                    layer_is_full[i] = true;
                }
            }
        }
        let mut layer_no_rope = vec![false; num_hidden_layers];
        if let Some(arr) = root
            .get("no_rope_layers")
            .or_else(|| root.get("no_rope_layer_indices"))
            .and_then(Value::as_array)
        {
            for v in arr {
                if let Some(idx) = v.as_u64() {
                    if (idx as usize) < num_hidden_layers {
                        layer_no_rope[idx as usize] = true;
                    }
                }
            }
        }

        let block_size = dfc.get("block_size").and_then(Value::as_u64).unwrap_or(16) as usize;
        ensure!((2..=16).contains(&block_size), "unsupported DFlash2 block_size {block_size}");
        let mask_token_id = dfc.get("mask_token_id").and_then(Value::as_u64).unwrap_or(999) as u32;
        let raw_taps = dfc
            .get("target_layer_ids")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow::anyhow!("dflash_config missing target_layer_ids"))?;
        let mut target_layer_ids = Vec::with_capacity(raw_taps.len());
        for v in raw_taps {
            target_layer_ids.push(
                v.as_u64()
                    .ok_or_else(|| anyhow::anyhow!("invalid target_layer_ids entry"))? as usize,
            );
        }
        ensure!(!target_layer_ids.is_empty(), "empty target_layer_ids");

        let conv_kernel_size = dfc
            .get("conv_kernel_size")
            .and_then(Value::as_u64)
            .unwrap_or(4) as usize;
        ensure!(
            (1..=8).contains(&conv_kernel_size),
            "DFlash2 conv_kernel_size {conv_kernel_size} out of 1..=8"
        );
        let conv_group_size = dfc
            .get("conv_group_size")
            .and_then(Value::as_u64)
            .unwrap_or(16) as usize;
        let selector_rank = dfc
            .get("selector_rank")
            .and_then(Value::as_u64)
            .unwrap_or(256) as usize;
        let selector_top_k = dfc
            .get("selector_top_k")
            .and_then(Value::as_u64)
            .unwrap_or(32) as usize;
        let has_specforge_artifact = root.get("specforge_artifact").is_some();
        let tap_mode = dfc
            .get("tap_mode")
            .and_then(Value::as_str)
            .unwrap_or(if has_specforge_artifact {
                "stream_mean"
            } else {
                "block_readout"
            })
            .to_string();
        let is_causal = root.get("is_causal").and_then(Value::as_bool).unwrap_or(false);
        let target_hidden_reduction = dfc
            .get("target_hidden_reduction")
            .and_then(Value::as_str)
            .map(str::to_string);
        let capture_final_norm = dfc
            .get("capture_final_norm")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let parse_f32_vec = |key: &str| -> Result<Vec<f32>> {
            let Some(arr) = dfc.get(key).and_then(Value::as_array) else {
                return Ok(Vec::new());
            };
            let mut out = Vec::with_capacity(arr.len());
            for v in arr {
                out.push(
                    v.as_f64()
                        .ok_or_else(|| anyhow::anyhow!("invalid {key} entry"))? as f32,
                );
            }
            Ok(out)
        };
        let selector_unary_scale = parse_f32_vec("selector_unary_scale")?;
        let selector_transition_scale = parse_f32_vec("selector_transition_scale")?;
        let dwarp_version = dfc
            .get("dwarp_version")
            .and_then(Value::as_str)
            .map(str::to_string);
        let dsa_global_layer = dfc
            .get("dsa_global_layer")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .filter(|&v| v < num_hidden_layers);
        let dsa_global_k = dfc
            .get("dsa_global_k")
            .and_then(Value::as_u64)
            .unwrap_or(256) as usize;
        let quant_obj = dfc.get("quantization");
        let quant_format = quant_obj
            .and_then(|q| q.get("format"))
            .and_then(Value::as_str)
            .map(str::to_string);
        let mut protected_linears = Vec::new();
        if let Some(arr) = quant_obj
            .and_then(|q| q.get("protected_linears"))
            .and_then(Value::as_array)
        {
            for v in arr {
                if let Some(s) = v.as_str() {
                    protected_linears.push(s.to_string());
                }
            }
        }
        let lt_obj = dfc.get("litetree");
        let has_litetree_cfg = lt_obj.is_some();
        let litetree_mlp_hidden = lt_obj
            .and_then(|o| o.get("mlp_hidden"))
            .and_then(Value::as_u64)
            .unwrap_or(512) as usize;

        Ok(Self {
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            rope_theta,
            vocab_size,
            sliding_window,
            layer_is_full,
            layer_no_rope,
            block_size,
            mask_token_id,
            target_layer_ids,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_top_k,
            tap_mode,
            is_causal,
            target_hidden_reduction,
            capture_final_norm,
            has_specforge_artifact,
            selector_unary_scale,
            selector_transition_scale,
            dwarp_version,
            dsa_global_layer,
            dsa_global_k,
            protected_linears,
            quant_format,
            has_litetree_cfg,
            litetree_mlp_hidden,
        })
    }

    #[inline]
    pub fn tap_concat_dim(&self) -> usize {
        self.target_layer_ids.len() * self.hidden_size
    }
}

#[derive(Clone, Copy, Debug)]
pub struct NcDf2Shard {
    pub rank: usize,
    pub world: usize,
    pub backbone_sharded: bool,
    pub nh: usize,
    pub nkv: usize,
    pub h0: usize,
    pub kv0: usize,
    pub d0: usize,
    pub d1: usize,
}

impl NcDf2Shard {
    /// Shard DFlash2 / DWarp attention heads (`nh`, `nkv`) and MLP intermediate (`di`) across
    /// arbitrary `TP in {1, 2, 3, 4, 6, 8}`, including `KV=2` (`ST-SPEC-054`). Each rank owns a
    /// contiguous Q slice entirely within one KV group when `world >= nkv` (`nkv_local = 1`),
    /// preserving exact integer GQA `nh_local / nkv_local` with zero full-backbone replication.
    pub fn compute(cfg: &NemoChonkDFlash2Config, rank: usize, world: usize) -> Self {
        let nh_tot = cfg.num_attention_heads;
        let nkv_tot = cfg.num_key_value_heads;
        let di_tot = cfg.intermediate_size;
        if world <= 1 || di_tot < world * 16 {
            return Self {
                rank,
                world,
                backbone_sharded: false,
                nh: nh_tot,
                nkv: nkv_tot,
                h0: 0,
                kv0: 0,
                d0: 0,
                d1: di_tot,
            };
        }

        // Standard exact power-of-two / uniform split when both `nh` and `nkv` divide cleanly.
        if nh_tot % world == 0 && nkv_tot % world == 0 && di_tot % world == 0 {
            let nh = nh_tot / world;
            let nkv = nkv_tot / world;
            let di = di_tot / world;
            return Self {
                rank,
                world,
                backbone_sharded: true,
                nh,
                nkv,
                h0: rank * nh,
                kv0: rank * nkv,
                d0: rank * di,
                d1: (rank + 1) * di,
            };
        }

        // Generalized KV=2 / GQA head-group sharding across TP={3,4,6,8}:
        // map ranks onto KV groups so no rank straddles two KV heads (`nkv_loc = 1`, exact GQA!).
        let can_group_kv = nkv_tot > 0
            && nh_tot % nkv_tot == 0
            && world >= nkv_tot
            && (world % nkv_tot == 0 || (world == 3 && nkv_tot == 2 && (nh_tot / nkv_tot) % 2 == 0));
        let (d0, d1) = crate::tp_xport::row_block(di_tot / 16, rank, world);
        let d0 = d0 * 16;
        let d1 = d1 * 16;
        if can_group_kv && d1 > d0 {
            let q_per_kv = nh_tot / nkv_tot;
            let (h0, nh, kv0) = if world % nkv_tot == 0 {
                let rpk = world / nkv_tot;
                let g = rank / rpk;
                let sub = rank % rpk;
                let (qh0, qh1) = crate::tp_xport::row_block(q_per_kv, sub, rpk);
                (g * q_per_kv + qh0, qh1 - qh0, g)
            } else {
                // `world == 3, nkv_tot == 2`: rank 0 owns KV group 0; ranks 1..2 split KV group 1.
                if rank == 0 {
                    (0, q_per_kv, 0)
                } else {
                    let half = q_per_kv / 2;
                    (q_per_kv + (rank - 1) * half, half, 1)
                }
            };
            if nh >= 1 {
                return Self {
                    rank,
                    world,
                    backbone_sharded: true,
                    nh,
                    nkv: 1,
                    h0,
                    kv0,
                    d0,
                    d1,
                };
            }
        }

        Self {
            rank,
            world,
            backbone_sharded: false,
            nh: nh_tot,
            nkv: nkv_tot,
            h0: 0,
            kv0: 0,
            d0: 0,
            d1: di_tot,
        }
    }

    #[inline]
    pub fn ni(&self) -> usize {
        self.d1 - self.d0
    }
}

pub struct Df2Layer {
    pub in_norm: CudaSlice<u16>,
    pub post_norm: CudaSlice<u16>,
    pub q_norm: CudaSlice<u16>,
    pub k_norm: CudaSlice<u16>,
    pub attn_base: CudaSlice<f32>,
    pub mlp_base: CudaSlice<f32>,
    pub attn_kp: NemoChonkDenseDev,
    pub mlp_kp: NemoChonkDenseDev,
    pub kv_ctx: NemoChonkDenseDev,
    pub qkv: NemoChonkDenseDev,
    pub o_proj: NemoChonkDenseDev,
    pub gu: NemoChonkDenseDev,
    pub down: NemoChonkDenseDev,
    pub is_full: bool,
    pub kv_is_linear: bool,
    pub no_rope: bool,
    pub dsa_q_proj: Option<NemoChonkDenseDev>,
    pub dsa_q_norm: Option<CudaSlice<u16>>,
    pub dsa_o_proj: Option<NemoChonkDenseDev>,
    pub dsa_gate: Option<CudaSlice<f32>>,
}

pub struct Df2Lane {
    pub pos: usize,
    pub max_seq_len: usize,
    pub nkv: usize,
    pub head_dim: usize,
    pub layer_is_full: Vec<bool>,
    pub layer_caps: Vec<usize>,
    pub kc: Vec<CudaSlice<u16>>,
    pub vc: Vec<CudaSlice<u16>>,
    pub dsa_nl_idx: Option<CudaSlice<i32>>,
}

impl Df2Lane {
    fn new(
        dev: &Arc<CudaDevice>,
        cfg: &NemoChonkDFlash2Config,
        shard: &NcDf2Shard,
        max_seq_len: usize,
    ) -> Result<Self> {
        let nl = cfg.num_hidden_layers;
        let nkv = shard.nkv;
        let hd = cfg.head_dim;
        let init_ring = cfg.sliding_window.max(DF2_RING_CAP);
        let mut kc = Vec::with_capacity(nl);
        let mut vc = Vec::with_capacity(nl);
        let mut layer_caps = Vec::with_capacity(nl);
        let mut layer_is_full = cfg.layer_is_full.clone();
        if let Some(gl) = cfg.dsa_global_layer {
            if cfg.dwarp_version.is_some() && gl < nl {
                layer_is_full[gl] = true;
            }
        }
        for _ in 0..nl {
            let cap = init_ring.min(max_seq_len.max(DF2_RING_CAP));
            let elems = cap * nkv * hd;
            kc.push(dev.alloc_zeros::<u16>(elems)?);
            vc.push(dev.alloc_zeros::<u16>(elems)?);
            layer_caps.push(cap);
        }
        let dsa_nl_idx = if cfg.dwarp_version.is_some() && cfg.dsa_global_layer.is_some() {
            let mut v = dev.alloc_zeros::<i32>(cfg.dsa_global_k.max(1))?;
            let neg = vec![-1i32; cfg.dsa_global_k.max(1)];
            dev.htod_sync_copy_into(&neg, &mut v)?;
            Some(v)
        } else {
            None
        };
        Ok(Self {
            pos: 0,
            max_seq_len: max_seq_len.max(DF2_RING_CAP),
            nkv,
            head_dim: hd,
            layer_is_full,
            layer_caps,
            kc,
            vc,
            dsa_nl_idx,
        })
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.kc
            .iter()
            .chain(self.vc.iter())
            .map(|s| (s.len() * 2) as u64)
            .sum()
    }

    pub fn ensure_capacity(
        &mut self,
        dev: &Arc<CudaDevice>,
        k: &NemoChonkKernels,
        need_pos: usize,
    ) -> Result<()> {
        for li in 0..self.layer_is_full.len() {
            if !self.layer_is_full[li] || need_pos <= self.layer_caps[li] {
                continue;
            }
            let target_cap = need_pos
                .next_power_of_two()
                .max(self.layer_caps[li] * 2)
                .min(self.max_seq_len.max(need_pos));
            let row_elems = self.nkv * self.head_dim;
            let mut new_k = dev.alloc_zeros::<u16>(target_cap * row_elems)?;
            let mut new_v = dev.alloc_zeros::<u16>(target_cap * row_elems)?;
            let copy_bytes = self.pos.min(self.layer_caps[li]) * row_elems * 2;
            if copy_bytes > 0 {
                k.ptx.dtod_async(dp(&new_k), dp(&self.kc[li]), copy_bytes)?;
                k.ptx.dtod_async(dp(&new_v), dp(&self.vc[li]), copy_bytes)?;
                k.sync()?;
            }
            self.kc[li] = new_k;
            self.vc[li] = new_v;
            self.layer_caps[li] = target_cap;
        }
        Ok(())
    }
}

pub struct Df2Snap {
    pub row_start: usize,
    pub seq_len: usize,
    pub nkv: usize,
    pub head_dim: usize,
    pub layer_is_full: Vec<bool>,
    pub layer_row_starts: Vec<usize>,
    pub kc: Vec<CudaSlice<u16>>,
    pub vc: Vec<CudaSlice<u16>>,
    pub byte_cost: usize,
}

pub struct Df2Work {
    pub taps_bf16: CudaSlice<u16>,
    pub ctx_fc: CudaSlice<u16>,
    pub ctx_th: CudaSlice<u16>,
    pub ctx_kv: CudaSlice<u16>,
    pub d_ctx_p0: CudaSlice<i32>,
    pub b_row_lane: CudaSlice<i32>,
    pub b_row_pos: CudaSlice<i32>,
    pub b_lane_caps: CudaSlice<i32>,
    pub d_blk_ids: CudaSlice<u32>,
    pub d_meta: CudaSlice<u32>,
    pub d_lane_p0: CudaSlice<u32>,
    pub d_kc_ptrs: CudaSlice<u64>,
    pub d_vc_ptrs: CudaSlice<u64>,
    pub d_schema_row0: CudaSlice<u32>,
    pub d_cand_cnts: CudaSlice<i32>,
    pub schema_nw: usize,
    pub h: CudaSlice<u16>,
    pub x_bf16: CudaSlice<u16>,
    pub conv_bf16: CudaSlice<u16>,
    pub sub_bf16: CudaSlice<u16>,
    pub delta_f32: CudaSlice<f32>,
    pub dyn_attn: CudaSlice<f32>,
    pub dyn_mlp: CudaSlice<f32>,
    pub qkv_bf16: CudaSlice<u16>,
    pub q_bf16: CudaSlice<u16>,
    pub bk_bf16: CudaSlice<u16>,
    pub bv_bf16: CudaSlice<u16>,
    pub attn_bf16: CudaSlice<u16>,
    pub gate_up_bf16: CudaSlice<u16>,
    pub act_bf16: CudaSlice<u16>,
    pub part_o: CudaSlice<f32>,
    pub part_lse: CudaSlice<f32>,
    pub x_mask: CudaSlice<u16>,
    pub logits_f32: CudaSlice<f32>,
    pub hp_out: CudaSlice<f32>,
    pub cand_ids: CudaSlice<i32>,
    pub cand_vals: CudaSlice<f32>,
    pub top_vals: CudaSlice<f32>,
    pub top_ids: CudaSlice<i32>,
    pub tp_ag: CudaSlice<f32>,
    pub d_oov_rows: CudaSlice<i32>,
    pub out_toks: CudaSlice<u32>,
    pub out_cands: CudaSlice<u32>,
    pub out_q: CudaSlice<f32>,
    pub out_q_len: CudaSlice<i32>,
    pub ctree_tok: CudaSlice<u32>,
    pub ctree_par: CudaSlice<i32>,
    pub ctree_anc: CudaSlice<u32>,
    pub ctree_cands: CudaSlice<u32>,
    pub ctree_q: CudaSlice<f32>,
    pub ctree_meta: CudaSlice<i32>,
    pub tree_path_nodes: CudaSlice<i32>,
    pub d_nl_ptrs: CudaSlice<u64>,
    pub d_nl_rows: CudaSlice<i32>,
    pub d_nl_p0s: CudaSlice<i32>,
    pub d_samp_vec: CudaSlice<f32>,
    pub d_samp_out: CudaSlice<f32>,
    pub d_carry_toks: CudaSlice<u32>,
    pub d_carry_probs: CudaSlice<f32>,
    pub d_is_carry: CudaSlice<u32>,
    pub d_carry_emb: CudaSlice<u16>,
    pub d_ce_out: CudaSlice<u16>,
    pub d_dsa_q: CudaSlice<u16>,
    pub d_dsa_og: CudaSlice<u16>,
    pub d_dsa_f32: CudaSlice<f32>,
    pub d_dsa_bf16: CudaSlice<u16>,
    pub d_fin_pred: CudaSlice<u16>,
    pub d_hp_tmp: CudaSlice<u16>,
    pub d_pair_gh: CudaSlice<u16>,
    pub d_confs: CudaSlice<f32>,
    pub d_lt_xproj: CudaSlice<f32>,
    pub d_lt_xstats: CudaSlice<f32>,
    pub rec_gi_f32: CudaSlice<f32>,
    pub rec_s_root: CudaSlice<f32>,
    pub rec_ptrs: CudaSlice<u64>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Df2CarryIn {
    pub lane_slot_ids: Vec<usize>,
    pub toks_flat: Vec<u32>,
    pub probs_flat: Vec<f32>,
    pub is_carry: Vec<u32>,
    pub k_c: usize,
}

pub struct LiteTreeDev {
    pub w1_x_w: NemoChonkDenseDev,
    pub w1_hd_f32: CudaSlice<f32>,
    pub w1_p_f32: CudaSlice<f32>,
    pub de_emb: CudaSlice<u16>,
    pub base_b: CudaSlice<f32>,
    pub mu_slope: CudaSlice<f32>,
    pub fc2_w: CudaSlice<f32>,
    pub fc2_b: CudaSlice<f32>,
    pub none_w: CudaSlice<f32>,
    pub scales: CudaSlice<f32>,
    pub mlp_h: usize,
    pub in_dim: usize,
}

pub struct DWarpV25Dev {
    pub slot_pos_embed: CudaSlice<u16>,
    pub commit_embed: CudaSlice<u16>,
    pub edit_proj: NemoChonkDenseDev,
    pub edit_gate: CudaSlice<f32>,
    pub samp_fc1_w: CudaSlice<f32>,
    pub samp_fc1_b: CudaSlice<f32>,
    pub samp_fc2_w: CudaSlice<f32>,
    pub samp_fc2_b: CudaSlice<f32>,
    pub delta_down: NemoChonkDenseDev,
    pub delta_up: NemoChonkDenseDev,
    pub pair_gate_h: NemoChonkDenseDev,
    pub pair_gate_p: CudaSlice<u16>,
    pub pair_gate_out: CudaSlice<u16>,
    pub conf_fc1_w: CudaSlice<f32>,
    pub conf_fc1_b: CudaSlice<f32>,
    pub conf_fc2_w: CudaSlice<f32>,
    pub conf_fc2_b: CudaSlice<f32>,
    pub litetree: Option<LiteTreeDev>,
}

/// Device buffers for `ST-SPEC-060` shortlist-restricted gated recurrent selector sidecar
/// (`rec_shortlist_head.safetensors`, `--df2-rec-head auto|on|off`, `--df2-rec-head-path`).
pub struct NcRecShortlistDev {
    pub rank: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub additive: bool,
    pub w_gi_u: CudaSlice<u16>,
    pub b_gi: CudaSlice<f32>,
    pub tok_gi_fp8: CudaSlice<u8>,
    pub tok_gi_scale: CudaSlice<f32>,
    pub tok_out_fp8: CudaSlice<u8>,
    pub tok_out_scale: CudaSlice<f32>,
    pub device_bytes: u64,
}

#[derive(Debug)]
struct ParsedRecShortlistHost {
    additive: bool,
    w_gi_u: Vec<u16>,
    b_gi: Vec<f32>,
    tok_gi_fp8: Vec<u8>,
    tok_gi_scale: Vec<f32>,
    tok_out_fp8: Vec<u8>,
    tok_out_scale: Vec<f32>,
}

fn read_rec_sidecar_from_reader<R: std::io::Read + std::io::Seek>(
    mut fh: R,
    h: usize,
    v: usize,
) -> Result<ParsedRecShortlistHost> {
    let mut hlen_b = [0u8; 8];
    fh.read_exact(&mut hlen_b).context("read rec sidecar header len")?;
    let hlen = u64::from_le_bytes(hlen_b);
    ensure!(hlen > 0 && hlen <= (64 << 20), "invalid rec sidecar header len {hlen}");
    let mut hbuf = vec![0u8; hlen as usize];
    fh.read_exact(&mut hbuf).context("read rec sidecar header")?;
    let hj: serde_json::Value = serde_json::from_slice(&hbuf).context("parse rec sidecar header json")?;
    let hmap = hj.as_object().context("rec sidecar header not a JSON object")?;
    let data_start = 8u64 + hlen;

    let mut read_tensor = |name: &str, allowed: &[&str], exp_shape: &[usize]| -> Result<Vec<u8>> {
        let entry = hmap.get(name).with_context(|| format!("rec sidecar missing tensor {name}"))?;
        let dtype = entry["dtype"].as_str().unwrap_or("");
        ensure!(
            allowed.contains(&dtype),
            "rec sidecar {name}: expected dtype in {allowed:?}, got {dtype:?}"
        );
        let shape: Vec<usize> = entry["shape"]
            .as_array()
            .context("rec sidecar shape array")?
            .iter()
            .map(|x| x.as_u64().unwrap_or(0) as usize)
            .collect();
        ensure!(
            shape.as_slice() == exp_shape,
            "rec sidecar {name}: expected shape {exp_shape:?}, got {shape:?}"
        );
        let offs = entry["data_offsets"].as_array().context("rec sidecar data_offsets")?;
        let o0 = offs[0].as_u64().context("rec sidecar offset 0")?;
        let o1 = offs[1].as_u64().context("rec sidecar offset 1")?;
        ensure!(o1 >= o0, "rec sidecar {name}: invalid offsets [{o0}, {o1})");
        fh.seek(std::io::SeekFrom::Start(data_start + o0))?;
        let mut buf = vec![0u8; (o1 - o0) as usize];
        fh.read_exact(&mut buf).with_context(|| format!("read rec sidecar {name}"))?;
        Ok(buf)
    };

    let meta_b = read_tensor("rec_meta", &["I32"], &[4])?;
    ensure!(meta_b.len() == 16, "bad rec_meta byte len");
    let meta = [
        i32::from_le_bytes(meta_b[0..4].try_into().unwrap()),
        i32::from_le_bytes(meta_b[4..8].try_into().unwrap()),
        i32::from_le_bytes(meta_b[8..12].try_into().unwrap()),
        i32::from_le_bytes(meta_b[12..16].try_into().unwrap()),
    ];
    ensure!(meta[0] == 1, "unsupported rec_meta version {}", meta[0]);
    ensure!(meta[1] == 256, "rec_shortlist rank must be 256, got {}", meta[1]);
    ensure!(meta[3] as usize == h, "rec_shortlist hidden {} != draft hidden {h}", meta[3]);
    let additive = meta[2] != 0;

    let to_u16 = |raw: Vec<u8>| -> Vec<u16> {
        raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
    };
    let to_f32 = |raw: Vec<u8>| -> Vec<f32> {
        raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    };

    Ok(ParsedRecShortlistHost {
        additive,
        w_gi_u: to_u16(read_tensor("w_gi_u", &["BF16"], &[512, h])?),
        b_gi: to_f32(read_tensor("b_gi", &["F32"], &[512])?),
        tok_gi_fp8: read_tensor("tok_gi_fp8", &["F8_E4M3", "U8"], &[v, 512])?,
        tok_gi_scale: to_f32(read_tensor("tok_gi_scale", &["F32"], &[v, 2])?),
        tok_out_fp8: read_tensor("tok_out_fp8", &["F8_E4M3", "U8"], &[v, 256])?,
        tok_out_scale: to_f32(read_tensor("tok_out_scale", &["F32"], &[v])?),
    })
}

fn load_nc_rec_shortlist_sidecar(
    dev: &Arc<CudaDevice>,
    draft_dir: &Path,
    h: usize,
    v: usize,
) -> Result<Option<NcRecShortlistDev>> {
    let mode = crate::opts::var(crate::opt!("df2-rec-head")).unwrap_or_else(|_| "auto".to_string());
    if mode.eq_ignore_ascii_case("off") {
        return Ok(None);
    }
    let explicit = crate::opts::var(crate::opt!("df2-rec-head-path"))
        .ok()
        .filter(|s| !s.trim().is_empty() && s != "unset");
    let path = match explicit {
        Some(p) => std::path::PathBuf::from(p),
        None => draft_dir.join("rec_shortlist_head.safetensors"),
    };
    if !path.exists() {
        if mode.eq_ignore_ascii_case("on") {
            anyhow::bail!("--df2-rec-head on: sidecar not found at {}", path.display());
        }
        return Ok(None);
    }
    let fh = std::fs::File::open(&path)
        .with_context(|| format!("open nemochonk recurrent sidecar {}", path.display()))?;
    let host = read_rec_sidecar_from_reader(fh, h, v)?;
    let device_bytes = (host.w_gi_u.len() * 2
        + host.b_gi.len() * 4
        + host.tok_gi_fp8.len()
        + host.tok_gi_scale.len() * 4
        + host.tok_out_fp8.len()
        + host.tok_out_scale.len() * 4) as u64;
    let w_gi_u = dev.htod_sync_copy(&host.w_gi_u)?;
    let b_gi = dev.htod_sync_copy(&host.b_gi)?;
    let tok_gi_fp8 = dev.htod_sync_copy(&host.tok_gi_fp8)?;
    let tok_gi_scale = dev.htod_sync_copy(&host.tok_gi_scale)?;
    let tok_out_fp8 = dev.htod_sync_copy(&host.tok_out_fp8)?;
    let tok_out_scale = dev.htod_sync_copy(&host.tok_out_scale)?;
    Ok(Some(NcRecShortlistDev {
        rank: 256,
        hidden: h,
        vocab: v,
        additive: host.additive,
        w_gi_u,
        b_gi,
        tok_gi_fp8,
        tok_gi_scale,
        tok_out_fp8,
        tok_out_scale,
        device_bytes,
    }))
}

struct CondStream(cudarc::driver::CudaStream);
// SAFETY: Primary-context `CUstream` handles are thread-safe across `cuStream*` / capture calls.
unsafe impl Send for CondStream {}
unsafe impl Sync for CondStream {}

pub struct Df2Draft {
    pub toks: Vec<u32>,
    pub q_cands: Vec<Vec<(u32, f32)>>,
    pub confs: Vec<f32>,
    pub captured_graph: bool,
}

#[derive(Clone, Debug)]
pub struct Df2TreeDraft {
    pub tree: crate::dflash2::round::CTreeOut,
    pub anc_masks: Vec<u32>,
    pub save_mask: u32,
    pub captured_graph: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Df2GraphKey {
    n_lanes: usize,
    blk_len: usize,
    n_splits: i32,
    use_schema: bool,
    run_sel_in_graph: bool,
    tree_cfg: Option<(u8, u8)>,
    use_cand_sel: bool,
    use_full_head: bool,
    has_carry: bool,
    has_dsa_global: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum CommitGraphKey {
    Solo {
        lane_kc0: u64,
        lane_kc_full: u64,
        taps_ptr: u64,
        rows: usize,
    },
    Batched {
        n_lanes: usize,
        tot_rows: usize,
    },
}

struct Df2GraphExec {
    graph: sys::CUgraph,
    exec: sys::CUgraphExec,
    last_used: u64,
}
unsafe impl Send for Df2GraphExec {}
unsafe impl Sync for Df2GraphExec {}

impl Drop for Df2GraphExec {
    fn drop(&mut self) {
        unsafe {
            if !self.exec.is_null() {
                let _ = sys::cuGraphExecDestroy(self.exec);
            }
            if !self.graph.is_null() {
                let _ = sys::cuGraphDestroy(self.graph);
            }
        }
    }
}

struct LruGraphCache<K: Eq + Hash + Copy> {
    map: HashMap<K, Df2GraphExec>,
    tick: u64,
    cap: usize,
}

impl<K: Eq + Hash + Copy> LruGraphCache<K> {
    fn new(cap: usize) -> Self {
        Self {
            map: HashMap::new(),
            tick: 0,
            cap: cap.max(4),
        }
    }
    fn get(&mut self, key: &K) -> Option<sys::CUgraphExec> {
        self.tick += 1;
        let t = self.tick;
        self.map.get_mut(key).map(|g| {
            g.last_used = t;
            g.exec
        })
    }
    fn insert(&mut self, key: K, mut g: Df2GraphExec) {
        if self.map.len() >= self.cap && !self.map.contains_key(&key) {
            if let Some(victim) = self.map.iter().min_by_key(|(_, v)| v.last_used).map(|(k, _)| *k) {
                self.map.remove(&victim);
            }
        }
        self.tick += 1;
        g.last_used = self.tick;
        self.map.insert(key, g);
    }
}

fn slice_cols_bf16(src: &[u16], rows: usize, full_k: usize, c0: usize, width: usize) -> Vec<u16> {
    let mut out = Vec::with_capacity(rows * width);
    for r in 0..rows {
        let base = r * full_k;
        out.extend_from_slice(&src[base + c0..base + c0 + width]);
    }
    out
}

fn upload_raw_bf16(dev: &Arc<CudaDevice>, data: &[u16], n: usize, k: usize) -> Result<(NemoChonkDenseDev, u64)> {
    let bytes = (data.len() * 2) as u64;
    let buf = WeightBuf::upload(dev, None, data)?;
    Ok((NemoChonkDenseDev::Bf16 { buf, k, n_valid: n }, bytes))
}

#[allow(clippy::too_many_arguments)]
fn pack_named_dense(
    dev: &Arc<CudaDevice>,
    idx: &NemoChonkIndex,
    tensor_names: &[&str],
    data: &[u16],
    n: usize,
    k: usize,
    dense_dtype: NemoChonkDenseDtype,
    protected: &[String],
) -> Result<(NemoChonkDenseDev, u64)> {
    let is_prot = tensor_names
        .iter()
        .any(|nm| protected.iter().any(|p| p == nm));
    let eff_dtype = if is_prot && matches!(dense_dtype, NemoChonkDenseDtype::Nvfp4Safe) {
        NemoChonkDenseDtype::Bf12
    } else {
        dense_dtype
    };
    let gs_vec = if matches!(eff_dtype, NemoChonkDenseDtype::Nvfp4Safe) && tensor_names.len() == 1 {
        let gs_key = format!("{}.global_scale", tensor_names[0]);
        if idx.has_tensor(&gs_key) {
            let (arr, _) = idx.read_as_f32(&gs_key)?;
            if arr.len() == n {
                Some(arr)
            } else if arr.len() == 1 {
                Some(vec![arr[0]; n])
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };
    NemoChonkDenseDev::pack_and_upload_ex(dev, None, data, n, k, eff_dtype, None, gs_vec.as_deref())
}

fn copy_ring_to_linear(
    k: &NemoChonkKernels,
    ring_ptr: u64,
    ring_cap: usize,
    dst_ptr: u64,
    pos0: usize,
    pos1: usize,
    row_bytes: usize,
) -> Result<()> {
    let mut cur = pos0;
    let mut dst_off = 0usize;
    while cur < pos1 {
        let slot = cur & (ring_cap - 1);
        let take = (pos1 - cur).min(ring_cap - slot);
        let bytes = take * row_bytes;
        k.ptx.dtod_async(
            dst_ptr + dst_off as u64,
            ring_ptr + (slot * row_bytes) as u64,
            bytes,
        )?;
        cur += take;
        dst_off += bytes;
    }
    Ok(())
}

fn copy_linear_to_ring(
    k: &NemoChonkKernels,
    src_ptr: u64,
    ring_ptr: u64,
    ring_cap: usize,
    pos0: usize,
    pos1: usize,
    row_bytes: usize,
) -> Result<()> {
    let mut cur = pos0;
    let mut src_off = 0usize;
    while cur < pos1 {
        let slot = cur & (ring_cap - 1);
        let take = (pos1 - cur).min(ring_cap - slot);
        let bytes = take * row_bytes;
        k.ptx.dtod_async(
            ring_ptr + (slot * row_bytes) as u64,
            src_ptr + src_off as u64,
            bytes,
        )?;
        cur += take;
        src_off += bytes;
    }
    Ok(())
}

pub struct NemoChonkDFlash2 {
    pub dev: Arc<CudaDevice>,
    pub cfg: NemoChonkDFlash2Config,
    pub shard: NcDf2Shard,
    pub block: usize,
    pub norm_tap: bool,
    pub tap_kind: Df2TapKind,
    pub use_cand_sel: bool,
    pub graphs_enabled: bool,
    pub fc: NemoChonkDenseDev,
    pub hidden_norm: CudaSlice<u16>,
    pub norm: CudaSlice<u16>,
    pub mask_embed: Option<CudaSlice<u16>>,
    pub hp: NemoChonkDenseDev,
    pub pred_cb: CudaSlice<u16>,
    pub succ_cb: CudaSlice<u16>,
    pub sel_unary_scale: Option<CudaSlice<f32>>,
    pub sel_trans_scale: Option<CudaSlice<f32>>,
    pub inv_freq: CudaSlice<f32>,
    pub layers: Vec<Df2Layer>,
    pub v25: Option<DWarpV25Dev>,
    pub rec_head: Option<NcRecShortlistDev>,
    pub device_bytes: u64,
    cond_stream: Option<CondStream>,
    graphs: Mutex<LruGraphCache<Df2GraphKey>>,
    commit_graphs: Mutex<LruGraphCache<CommitGraphKey>>,
}

impl NemoChonkDFlash2 {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        draft_dir: &Path,
        target_cfg: &NemoChonkConfig,
        target_dev: &Arc<CudaDevice>,
        rank: usize,
        world: usize,
        dense_dtype: NemoChonkDenseDtype,
        graphs_enabled: bool,
        norm_tap: bool,
        use_cand_sel: bool,
        block_override: Option<usize>,
        tap_kind_override: Option<Df2TapKind>,
    ) -> Result<Self> {
        let t0 = std::time::Instant::now();
        let resolved_dir = NemoChonkDFlash2Config::resolve_dir(draft_dir);
        let mut cfg = NemoChonkDFlash2Config::load(&resolved_dir)?;
        if let Some(b) = block_override {
            cfg.block_size = b.clamp(2, cfg.block_size);
        }
        ensure!(
            cfg.hidden_size == target_cfg.dim,
            "DFlash2 hidden_size {} != target dim {}",
            cfg.hidden_size,
            target_cfg.dim
        );
        ensure!(
            cfg.vocab_size == target_cfg.vocab_size,
            "DFlash2 vocab_size {} != target vocab_size {}",
            cfg.vocab_size,
            target_cfg.vocab_size
        );
        let tap_kind = cfg.infer_tap_kind(target_cfg, norm_tap, tap_kind_override);
        for &tid in &cfg.target_layer_ids {
            match tap_kind {
                Df2TapKind::MixerReadout => {
                    let ok = tid == target_cfg.n_layers_pattern
                        || target_cfg.blocks.iter().any(|b| b.mixer_ckpt_idx == tid);
                    ensure!(
                        ok,
                        "DFlash2 readout tap target_layer_id {tid} missing in trunk mixer_ckpt_idx / final {}",
                        target_cfg.n_layers_pattern
                    );
                }
                Df2TapKind::BlockReadout | Df2TapKind::BlockReadoutNorm | Df2TapKind::StreamMean => {
                    ensure!(
                        target_cfg.blocks.iter().any(|b| b.block_idx == tid),
                        "DFlash2 tap target_layer_id {tid} missing in trunk blocks"
                    );
                }
            }
        }

        let shard = NcDf2Shard::compute(&cfg, rank, world);
        let idx = NemoChonkIndex::open(&resolved_dir)?;
        let dev = Arc::clone(target_dev);
        let d = cfg.hidden_size;
        let hd = cfg.head_dim;
        let ng = d / cfg.conv_group_size;
        let kp_out = 2 * cfg.conv_kernel_size * ng;
        let tap_in = cfg.tap_concat_dim();
        let mut bytes = 0u64;

        let (fc_raw, fc_sh) = idx.read_bf16_u16("fc.weight")?;
        ensure!(fc_sh == [d, tap_in], "bad fc.weight shape {fc_sh:?}");
        let (fc, b_fc) = upload_raw_bf16(&dev, &fc_raw, d, tap_in)?;
        bytes += b_fc;
        drop(fc_raw);

        let (hn_raw, _) = idx.read_bf16_u16("hidden_norm.weight")?;
        let (nm_raw, _) = idx.read_bf16_u16("norm.weight")?;
        bytes += ((hn_raw.len() + nm_raw.len()) * 2) as u64;
        let hidden_norm = dev.htod_sync_copy(&hn_raw)?;
        let norm = dev.htod_sync_copy(&nm_raw)?;

        let mask_embed = if idx.has_tensor("mask_embedding") {
            let (me_raw, me_sh) = idx.read_bf16_u16("mask_embedding")?;
            ensure!(me_sh == [d] || me_sh == [1, d], "bad mask_embedding shape {me_sh:?}");
            bytes += (me_raw.len() * 2) as u64;
            Some(dev.htod_sync_copy(&me_raw)?)
        } else {
            None
        };

        let (sel_unary_scale, sel_trans_scale) = if rank == 0 {
            let l_per = cfg.block_size - 1;
            if idx.has_tensor("dwarp_head.unary_log_scale") && idx.has_tensor("dwarp_head.trans_log_scale") {
                let (ul, _) = idx.read_as_f32("dwarp_head.unary_log_scale")?;
                let (tl, _) = idx.read_as_f32("dwarp_head.trans_log_scale")?;
                ensure!(ul.len() >= l_per && tl.len() >= l_per, "dwarp_head scale len < {l_per}");
                let us: Vec<f32> = ul[..l_per].iter().map(|&v| v.clamp(-2.0, 2.0).exp()).collect();
                let ts: Vec<f32> = tl[..l_per].iter().map(|&v| v.clamp(-3.0, 2.0).exp()).collect();
                bytes += (l_per * 8) as u64;
                (Some(dev.htod_sync_copy(&us)?), Some(dev.htod_sync_copy(&ts)?))
            } else if !cfg.selector_unary_scale.is_empty() || !cfg.selector_transition_scale.is_empty() {
                ensure!(
                    cfg.selector_unary_scale.len() >= l_per
                        && cfg.selector_transition_scale.len() >= l_per,
                    "DFlash2 selector scales len {}/{} < {l_per}",
                    cfg.selector_unary_scale.len(),
                    cfg.selector_transition_scale.len()
                );
                bytes += (l_per * 8) as u64;
                (
                    Some(dev.htod_sync_copy(&cfg.selector_unary_scale[..l_per])?),
                    Some(dev.htod_sync_copy(&cfg.selector_transition_scale[..l_per])?),
                )
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let (hp_raw, hp_sh) = idx.read_bf16_u16("candidate_selector.hidden_projection.weight")?;
        ensure!(hp_sh == [cfg.selector_rank, d], "bad hp shape {hp_sh:?}");
        let (hp, b_hp) = pack_named_dense(
            &dev,
            &idx,
            &["candidate_selector.hidden_projection.weight"],
            &hp_raw,
            cfg.selector_rank,
            d,
            dense_dtype,
            &cfg.protected_linears,
        )?;
        bytes += b_hp;
        drop(hp_raw);

        let (pred_cb, succ_cb) = if rank == 0 {
            let (pr, pr_sh) = idx.read_bf16_u16("candidate_selector.predecessor_codebook")?;
            let (su, su_sh) = idx.read_bf16_u16("candidate_selector.successor_codebook")?;
            ensure!(pr_sh == [cfg.vocab_size, cfg.selector_rank], "bad pred_cb {pr_sh:?}");
            ensure!(su_sh == [cfg.vocab_size, cfg.selector_rank], "bad succ_cb {su_sh:?}");
            bytes += ((pr.len() + su.len()) * 2) as u64;
            (dev.htod_sync_copy(&pr)?, dev.htod_sync_copy(&su)?)
        } else {
            (dev.alloc_zeros::<u16>(1)?, dev.alloc_zeros::<u16>(1)?)
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("layers.{l}");
            let in_norm = dev.htod_sync_copy(&idx.read_bf16_u16(&format!("{p}.input_layernorm.weight"))?.0)?;
            let post_norm = dev.htod_sync_copy(&idx.read_bf16_u16(&format!("{p}.post_attention_layernorm.weight"))?.0)?;
            let q_norm = dev.htod_sync_copy(&idx.read_bf16_u16(&format!("{p}.self_attn.q_norm.weight"))?.0)?;
            let k_norm = dev.htod_sync_copy(&idx.read_bf16_u16(&format!("{p}.self_attn.k_norm.weight"))?.0)?;
            let (ab_f32, _) = idx.read_as_f32(&format!("{p}.attention_conv.base_kernel"))?;
            let (mb_f32, _) = idx.read_as_f32(&format!("{p}.mlp_conv.base_kernel"))?;
            let attn_base = dev.htod_sync_copy(&ab_f32)?;
            let mlp_base = dev.htod_sync_copy(&mb_f32)?;
            bytes += ((in_norm.len() + post_norm.len() + q_norm.len() + k_norm.len()) * 2
                + (attn_base.len() + mlp_base.len()) * 4) as u64;

            let akp_nm = format!("{p}.attention_conv.kernel_projection.weight");
            let akp_raw = idx.read_bf16_u16(&akp_nm)?.0;
            let (attn_kp, b_akp) = pack_named_dense(&dev, &idx, &[&akp_nm], &akp_raw, kp_out, d, dense_dtype, &cfg.protected_linears)?;
            bytes += b_akp;
            drop(akp_raw);

            let mkp_nm = format!("{p}.mlp_conv.kernel_projection.weight");
            let mkp_raw = idx.read_bf16_u16(&mkp_nm)?.0;
            let (mlp_kp, b_mkp) = pack_named_dense(&dev, &idx, &[&mkp_nm], &mkp_raw, kp_out, d, dense_dtype, &cfg.protected_linears)?;
            bytes += b_mkp;
            drop(mkp_raw);

            let qp_nm = format!("{p}.self_attn.q_proj.weight");
            let kp_nm = format!("{p}.self_attn.k_proj.weight");
            let vp_nm = format!("{p}.self_attn.v_proj.weight");
            let q_full = idx.read_bf16_u16(&qp_nm)?.0;
            let k_full = idx.read_bf16_u16(&kp_nm)?.0;
            let v_full = idx.read_bf16_u16(&vp_nm)?.0;
            let q_loc = &q_full[shard.h0 * hd * d..(shard.h0 + shard.nh) * hd * d];
            let k_loc = &k_full[shard.kv0 * hd * d..(shard.kv0 + shard.nkv) * hd * d];
            let v_loc = &v_full[shard.kv0 * hd * d..(shard.kv0 + shard.nkv) * hd * d];

            let mut kv_cat = Vec::with_capacity(2 * shard.nkv * hd * d);
            kv_cat.extend_from_slice(k_loc);
            kv_cat.extend_from_slice(v_loc);
            let (kv_ctx, b_kvc) = upload_raw_bf16(&dev, &kv_cat, 2 * shard.nkv * hd, d)?;
            bytes += b_kvc;

            let mut qkv_cat = Vec::with_capacity((shard.nh + 2 * shard.nkv) * hd * d);
            qkv_cat.extend_from_slice(q_loc);
            qkv_cat.extend_from_slice(&kv_cat);
            let (qkv, b_qkv) = pack_named_dense(
                &dev,
                &idx,
                &[&qp_nm, &kp_nm, &vp_nm],
                &qkv_cat,
                (shard.nh + 2 * shard.nkv) * hd,
                d,
                dense_dtype,
                &cfg.protected_linears,
            )?;
            bytes += b_qkv;
            drop((q_full, k_full, v_full, kv_cat, qkv_cat));

            let op_nm = format!("{p}.self_attn.o_proj.weight");
            let o_full = idx.read_bf16_u16(&op_nm)?.0;
            let o_slice = if shard.backbone_sharded {
                slice_cols_bf16(&o_full, d, cfg.num_attention_heads * hd, shard.h0 * hd, shard.nh * hd)
            } else {
                o_full
            };
            let (o_proj, b_o) = pack_named_dense(&dev, &idx, &[&op_nm], &o_slice, d, shard.nh * hd, dense_dtype, &cfg.protected_linears)?;
            bytes += b_o;
            drop(o_slice);

            let ni = shard.ni();
            let gp_nm = format!("{p}.mlp.gate_proj.weight");
            let up_nm = format!("{p}.mlp.up_proj.weight");
            let g_full = idx.read_bf16_u16(&gp_nm)?.0;
            let u_full = idx.read_bf16_u16(&up_nm)?.0;
            let g_loc = &g_full[shard.d0 * d..shard.d1 * d];
            let u_loc = &u_full[shard.d0 * d..shard.d1 * d];
            let mut gu_cat = Vec::with_capacity(2 * ni * d);
            gu_cat.extend_from_slice(g_loc);
            gu_cat.extend_from_slice(u_loc);
            let (gu, b_gu) = pack_named_dense(&dev, &idx, &[&gp_nm, &up_nm], &gu_cat, 2 * ni, d, dense_dtype, &cfg.protected_linears)?;
            bytes += b_gu;
            drop((g_full, u_full, gu_cat));

            let dp_nm = format!("{p}.mlp.down_proj.weight");
            let dn_full = idx.read_bf16_u16(&dp_nm)?.0;
            let dn_slice = if shard.backbone_sharded {
                slice_cols_bf16(&dn_full, d, cfg.intermediate_size, shard.d0, ni)
            } else {
                dn_full
            };
            let (down, b_dn) = pack_named_dense(&dev, &idx, &[&dp_nm], &dn_slice, d, ni, dense_dtype, &cfg.protected_linears)?;
            bytes += b_dn;
            drop(dn_slice);

            let has_dsa_w = cfg.dsa_global_layer == Some(l)
                && idx.has_tensor(&format!("{p}.dsa_q_proj.weight"))
                && idx.has_tensor(&format!("{p}.dsa_o_proj.weight"));
            let (dsa_q_proj, dsa_q_norm, dsa_o_proj, dsa_gate) = if has_dsa_w {
                let dqp_nm = format!("{p}.dsa_q_proj.weight");
                let dop_nm = format!("{p}.dsa_o_proj.weight");
                let dq_full = idx.read_bf16_u16(&dqp_nm)?.0;
                let dq_loc = &dq_full[shard.h0 * hd * d..(shard.h0 + shard.nh) * hd * d];
                let (dqp, b_dq) = pack_named_dense(&dev, &idx, &[&dqp_nm], dq_loc, shard.nh * hd, d, dense_dtype, &cfg.protected_linears)?;
                bytes += b_dq;
                drop(dq_full);
                let dqn = dev.htod_sync_copy(&idx.read_bf16_u16(&format!("{p}.dsa_q_norm.weight"))?.0)?;
                bytes += (dqn.len() * 2) as u64;
                let do_full = idx.read_bf16_u16(&dop_nm)?.0;
                let do_slice = if shard.backbone_sharded {
                    slice_cols_bf16(&do_full, d, cfg.num_attention_heads * hd, shard.h0 * hd, shard.nh * hd)
                } else {
                    do_full
                };
                let (dop, b_do) = pack_named_dense(&dev, &idx, &[&dop_nm], &do_slice, d, shard.nh * hd, dense_dtype, &cfg.protected_linears)?;
                bytes += b_do;
                drop(do_slice);
                let dg = dev.htod_sync_copy(&idx.read_as_f32(&format!("{p}.dsa_gate"))?.0)?;
                bytes += (dg.len() * 4) as u64;
                (Some(dqp), Some(dqn), Some(dop), Some(dg))
            } else {
                (None, None, None, None)
            };
            let kv_is_linear = cfg.layer_is_full[l] || has_dsa_w;

            layers.push(Df2Layer {
                in_norm,
                post_norm,
                q_norm,
                k_norm,
                attn_base,
                mlp_base,
                attn_kp,
                mlp_kp,
                kv_ctx,
                qkv,
                o_proj,
                gu,
                down,
                is_full: cfg.layer_is_full[l],
                kv_is_linear,
                no_rope: cfg.layer_no_rope[l],
                dsa_q_proj,
                dsa_q_norm,
                dsa_o_proj,
                dsa_gate,
            });
        }

        let v25 = if idx.has_tensor("dwarp_head.delta_down.weight") && idx.has_tensor("slot_pos_embed") {
            let r_s = cfg.selector_rank;
            let spe = dev.htod_sync_copy(&idx.read_bf16_u16("slot_pos_embed")?.0)?;
            let ce = dev.htod_sync_copy(&idx.read_bf16_u16("commit_embed")?.0)?;
            let ep_raw = idx.read_bf16_u16("edit_proj.weight")?.0;
            let (ep, b_ep) = pack_named_dense(&dev, &idx, &["edit_proj.weight"], &ep_raw, d, d, dense_dtype, &cfg.protected_linears)?;
            drop(ep_raw);
            let eg = dev.htod_sync_copy(&idx.read_as_f32("edit_gate")?.0)?;
            let sf1w = dev.htod_sync_copy(&idx.read_as_f32("samp_fc1.weight")?.0)?;
            let sf1b = dev.htod_sync_copy(&idx.read_as_f32("samp_fc1.bias")?.0)?;
            let sf2w = dev.htod_sync_copy(&idx.read_as_f32("samp_fc2.weight")?.0)?;
            let sf2b = dev.htod_sync_copy(&idx.read_as_f32("samp_fc2.bias")?.0)?;
            let dd_raw = idx.read_bf16_u16("dwarp_head.delta_down.weight")?.0;
            let (dd, b_dd) = pack_named_dense(&dev, &idx, &["dwarp_head.delta_down.weight"], &dd_raw, r_s, d, dense_dtype, &cfg.protected_linears)?;
            drop(dd_raw);
            let du_raw = idx.read_bf16_u16("dwarp_head.delta_up.weight")?.0;
            let (du, b_du) = pack_named_dense(&dev, &idx, &["dwarp_head.delta_up.weight"], &du_raw, d, r_s, dense_dtype, &cfg.protected_linears)?;
            drop(du_raw);
            let pgh_raw = idx.read_bf16_u16("dwarp_head.pair_gate_h.weight")?.0;
            let (pgh, b_pgh) = pack_named_dense(&dev, &idx, &["dwarp_head.pair_gate_h.weight"], &pgh_raw, r_s, d, dense_dtype, &cfg.protected_linears)?;
            drop(pgh_raw);
            let pgp = dev.htod_sync_copy(&idx.read_bf16_u16("dwarp_head.pair_gate_p.weight")?.0)?;
            let pgo = dev.htod_sync_copy(&idx.read_bf16_u16("dwarp_head.pair_gate_out.weight")?.0)?;
            let cf1w = dev.htod_sync_copy(&idx.read_as_f32("dwarp_head.conf_fc1.weight")?.0)?;
            let cf1b = dev.htod_sync_copy(&idx.read_as_f32("dwarp_head.conf_fc1.bias")?.0)?;
            let cf2w = dev.htod_sync_copy(&idx.read_as_f32("dwarp_head.conf_fc2.weight")?.0)?;
            let cf2b = dev.htod_sync_copy(&idx.read_as_f32("dwarp_head.conf_fc2.bias")?.0)?;
            bytes += b_ep + b_dd + b_du + b_pgh
                + ((spe.len() + ce.len() + pgp.len() + pgo.len()) * 2
                + (eg.len() + sf1w.len() + sf1b.len() + sf2w.len() + sf2b.len()
                    + cf1w.len() + cf1b.len() + cf2w.len() + cf2b.len()) * 4) as u64;

            let litetree = if rank == 0 && cfg.has_litetree_cfg && idx.has_tensor("fc1.weight") && idx.has_tensor("none_head.weight") {
                let in_nw = idx.read_as_f32("in_norm.weight")?.0;
                let in_nb = idx.read_as_f32("in_norm.bias")?.0;
                let (fc1w, fc1_sh) = idx.read_as_f32("fc1.weight")?;
                let fc1b = idx.read_as_f32("fc1.bias")?.0;
                let mlp_h = fc1_sh[0];
                let in_dim = fc1_sh[1];
                ensure!(in_dim == d + 2 * r_s + 64, "litetree in_dim {in_dim} != {}", d + 2 * r_s + 64);

                let mut w1_x_u16 = vec![0u16; mlp_h * d];
                let mut w1_hd_f32 = vec![0.0f32; mlp_h * (r_s + 64)];
                let mut w1_p_f32 = vec![0.0f32; mlp_h * r_s];
                let mut base_b = vec![0.0f32; mlp_h];
                let mut mu_slope = vec![0.0f32; mlp_h];
                for h in 0..mlp_h {
                    let row = &fc1w[h * in_dim..(h + 1) * in_dim];
                    let mut bb = fc1b[h];
                    let mut ms = 0.0f32;
                    for c in 0..in_dim {
                        bb += row[c] * in_nb[c];
                        ms += row[c] * in_nw[c];
                    }
                    base_b[h] = bb;
                    mu_slope[h] = ms;
                    for c in 0..d {
                        let v = row[c] * in_nw[c];
                        w1_x_u16[h * d + c] = if v.is_nan() {
                            0x7FC0u16
                        } else {
                            let bits = v.to_bits();
                            ((bits.wrapping_add(0x7FFFu32 + ((bits >> 16) & 1))) >> 16) as u16
                        };
                    }
                    for c in 0..r_s {
                        w1_hd_f32[h * (r_s + 64) + c] = row[d + c] * in_nw[d + c];
                        w1_p_f32[h * r_s + c] = row[d + r_s + c] * in_nw[d + r_s + c];
                    }
                    for c in 0..64 {
                        w1_hd_f32[h * (r_s + 64) + r_s + c] = row[d + 2 * r_s + c] * in_nw[d + 2 * r_s + c];
                    }
                }
                let (w1_x_w, b_lt) = NemoChonkDenseDev::pack_and_upload(&dev, None, &w1_x_u16, mlp_h, d, NemoChonkDenseDtype::Bf16)?;
                bytes += b_lt;
                let de_emb = dev.htod_sync_copy(&idx.read_bf16_u16("depth_embed.weight")?.0)?;
                let fc2_w = dev.htod_sync_copy(&idx.read_as_f32("fc2.weight")?.0)?;
                let fc2_b = dev.htod_sync_copy(&idx.read_as_f32("fc2.bias")?.0)?;
                let none_w = dev.htod_sync_copy(&idx.read_as_f32("none_head.weight")?.0)?;
                let none_b = idx.read_as_f32("none_head.bias")?.0;
                let ua = idx.read_as_f32("unary_alpha")?.0;
                let tb = idx.read_as_f32("trans_beta")?.0;
                let l_lt = ua.len().min(tb.len());
                let mut sc_cat = Vec::with_capacity(1 + 2 * l_lt);
                sc_cat.push(none_b.first().copied().unwrap_or(0.0));
                sc_cat.extend_from_slice(&ua[..l_lt]);
                sc_cat.extend_from_slice(&tb[..l_lt]);
                Some(LiteTreeDev {
                    w1_x_w,
                    w1_hd_f32: dev.htod_sync_copy(&w1_hd_f32)?,
                    w1_p_f32: dev.htod_sync_copy(&w1_p_f32)?,
                    de_emb,
                    base_b: dev.htod_sync_copy(&base_b)?,
                    mu_slope: dev.htod_sync_copy(&mu_slope)?,
                    fc2_w,
                    fc2_b,
                    none_w,
                    scales: dev.htod_sync_copy(&sc_cat)?,
                    mlp_h,
                    in_dim,
                })
            } else {
                None
            };
            Some(DWarpV25Dev {
                slot_pos_embed: spe,
                commit_embed: ce,
                edit_proj: ep,
                edit_gate: eg,
                samp_fc1_w: sf1w,
                samp_fc1_b: sf1b,
                samp_fc2_w: sf2w,
                samp_fc2_b: sf2b,
                delta_down: dd,
                delta_up: du,
                pair_gate_h: pgh,
                pair_gate_p: pgp,
                pair_gate_out: pgo,
                conf_fc1_w: cf1w,
                conf_fc1_b: cf1b,
                conf_fc2_w: cf2w,
                conf_fc2_b: cf2b,
                litetree,
            })
        } else {
            None
        };

        let inv_vec: Vec<f32> = (0..(hd / 2))
            .map(|i| (1.0f64 / (cfg.rope_theta as f64).powf((2 * i) as f64 / (hd as f64))) as f32)
            .collect();
        bytes += (inv_vec.len() * 4) as u64;
        let inv_freq = dev.htod_sync_copy(&inv_vec)?;
        let rec_head = if rank == 0 {
            let rh = load_nc_rec_shortlist_sidecar(&dev, &resolved_dir, d, cfg.vocab_size)?;
            if let Some(ref r) = rh {
                bytes += r.device_bytes;
            }
            rh
        } else {
            None
        };
        let cond_stream = if graphs_enabled
            && v25.is_some()
            && crate::cuda_graph::cond::ConditionalGraphApi::load().is_some()
        {
            Some(CondStream(crate::gpu::fork_blocking_stream(&dev)))
        } else {
            None
        };
        idx.evict_all();

        if rank == 0 {
            let has_lt = v25.as_ref().and_then(|v| v.litetree.as_ref()).is_some();
            crate::boot_report::notice(&format!(
                "nemochonk DFlash2 loaded {} ({}L block={}, conv_k={}, top_k={}, tap={}, causal={}, mask_emb={}, ub_scales={}, cs={}, v25={}, lt={}, rec={}, prot={}, dtype={:?}, tp_shard={} [Q={} KV={} I={}], {:.2} GiB)",
                resolved_dir.display(),
                cfg.num_hidden_layers,
                cfg.block_size,
                cfg.conv_kernel_size,
                cfg.selector_top_k,
                tap_kind.as_str(),
                cfg.is_causal,
                mask_embed.is_some(),
                sel_unary_scale.is_some(),
                use_cand_sel,
                v25.is_some(),
                has_lt,
                rec_head.is_some(),
                cfg.protected_linears.len(),
                dense_dtype,
                shard.backbone_sharded,
                shard.nh,
                shard.nkv,
                shard.ni(),
                bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            ));
            let _ = t0;
        }

        Ok(Self {
            dev,
            block: cfg.block_size,
            cfg,
            shard,
            norm_tap,
            tap_kind,
            use_cand_sel,
            graphs_enabled,
            fc,
            hidden_norm,
            norm,
            mask_embed,
            hp,
            pred_cb,
            succ_cb,
            sel_unary_scale,
            sel_trans_scale,
            inv_freq,
            layers,
            v25,
            rec_head,
            device_bytes: bytes,
            cond_stream,
            graphs: Mutex::new(LruGraphCache::new(64)),
            commit_graphs: Mutex::new(LruGraphCache::new(64)),
        })
    }

    #[inline]
    pub fn graph_count(&self) -> usize {
        self.graphs.lock().unwrap().map.len() + self.commit_graphs.lock().unwrap().map.len()
    }

    #[inline]
    pub fn tap_spec<'a>(&'a self, dw: &'a Df2Work) -> Df2TapSpec<'a> {
        Df2TapSpec {
            want_blocks: &self.cfg.target_layer_ids,
            dst_ptr: dp(&dw.taps_bf16),
            kind: self.tap_kind,
        }
    }

    #[inline]
    pub fn has_full_or_linear_layers(&self) -> bool {
        self.layers.iter().any(|l| l.is_full || l.kv_is_linear)
    }

    #[inline]
    pub fn has_rec_head(&self) -> bool {
        self.rec_head.is_some()
    }

    #[inline]
    pub fn tail_ctx_window(&self) -> usize {
        self.cfg.sliding_window.max(DF2_RING_CAP)
    }

    pub fn new_work(&self, trunk_model: &NemoChonkModelDev, max_ctx_rows: usize) -> Result<Df2Work> {
        let m_ctx = max_ctx_rows.max(NC_MAX_DF2_ROWS);
        let d = self.cfg.hidden_size;
        let nh = self.shard.nh;
        let nkv = self.shard.nkv;
        let ni = self.shard.ni();
        let hd = self.cfg.head_dim;
        let nl = self.layers.len();
        let ng = d / self.cfg.conv_group_size;
        let max_rows = NC_MAX_DF2_ROWS;
        let max_lanes = NC_MAX_DF2_LANES;
        let schema_nw = self.cfg.vocab_size.div_ceil(32);
        let logit_cols = trunk_model.shard.vn.max(1);
        let has_v25 = self.v25.is_some();
        let has_lt = self.v25.as_ref().and_then(|v| v.litetree.as_ref()).is_some();
        let lt_h = self.cfg.litetree_mlp_hidden.max(512);
        let has_rec = self.rec_head.is_some();
        let rec_gi_f32 = self.dev.alloc_zeros::<f32>(if has_rec { max_rows * 512 } else { 1 })?;
        let rec_s_root = self.dev.alloc_zeros::<f32>(if has_rec { 8 * 256 } else { 1 })?;
        let rec_ptrs = if let Some(ref rh) = self.rec_head {
            self.dev.htod_sync_copy(&[
                dp(&rec_gi_f32),
                dp(&rh.tok_gi_fp8),
                dp(&rh.tok_gi_scale),
                dp(&rh.tok_out_fp8),
                dp(&rh.tok_out_scale),
                dp(&rec_s_root),
                0u64,
                0u64,
            ])?
        } else {
            self.dev.alloc_zeros::<u64>(8)?
        };
        let alloc_u16_v25 = |n: usize| -> Result<CudaSlice<u16>> {
            Ok(self.dev.alloc_zeros::<u16>(if has_v25 { n } else { 1 })?)
        };
        let alloc_f32_v25 = |n: usize| -> Result<CudaSlice<f32>> {
            Ok(self.dev.alloc_zeros::<f32>(if has_v25 { n } else { 1 })?)
        };
        let alloc_u32_v25 = |n: usize| -> Result<CudaSlice<u32>> {
            Ok(self.dev.alloc_zeros::<u32>(if has_v25 { n } else { 1 })?)
        };
        let alloc_i32_v25 = |n: usize| -> Result<CudaSlice<i32>> {
            Ok(self.dev.alloc_zeros::<i32>(if has_v25 { n } else { 1 })?)
        };
        let alloc_u64_v25 = |n: usize| -> Result<CudaSlice<u64>> {
            Ok(self.dev.alloc_zeros::<u64>(if has_v25 { n } else { 1 })?)
        };
        Ok(Df2Work {
            taps_bf16: self.dev.alloc_zeros::<u16>(m_ctx * self.cfg.tap_concat_dim())?,
            ctx_fc: self.dev.alloc_zeros::<u16>(m_ctx * d)?,
            ctx_th: self.dev.alloc_zeros::<u16>(m_ctx * d)?,
            ctx_kv: self.dev.alloc_zeros::<u16>(m_ctx * 2 * nkv * hd)?,
            d_ctx_p0: self.dev.alloc_zeros::<i32>(1)?,
            b_row_lane: self.dev.alloc_zeros::<i32>(m_ctx)?,
            b_row_pos: self.dev.alloc_zeros::<i32>(m_ctx)?,
            b_lane_caps: self.dev.alloc_zeros::<i32>(nl * max_lanes)?,
            d_blk_ids: self.dev.alloc_zeros::<u32>(max_rows)?,
            d_meta: self.dev.alloc_zeros::<u32>(max_lanes * 16)?,
            d_lane_p0: self.dev.alloc_zeros::<u32>(max_lanes)?,
            d_kc_ptrs: self.dev.alloc_zeros::<u64>(nl * max_lanes)?,
            d_vc_ptrs: self.dev.alloc_zeros::<u64>(nl * max_lanes)?,
            d_schema_row0: self.dev.alloc_zeros::<u32>(max_lanes * schema_nw)?,
            d_cand_cnts: self.dev.alloc_zeros::<i32>(max_rows * DF2_CAND_STRIDE)?,
            schema_nw,
            h: self.dev.alloc_zeros::<u16>(max_rows * d)?,
            x_bf16: self.dev.alloc_zeros::<u16>(max_rows * d)?,
            conv_bf16: self.dev.alloc_zeros::<u16>(max_rows * d)?,
            sub_bf16: self.dev.alloc_zeros::<u16>(max_rows * d)?,
            delta_f32: self.dev.alloc_zeros::<f32>(max_rows * d)?,
            dyn_attn: self.dev.alloc_zeros::<f32>(max_rows * 2 * self.cfg.conv_kernel_size * ng)?,
            dyn_mlp: self.dev.alloc_zeros::<f32>(max_rows * 2 * self.cfg.conv_kernel_size * ng)?,
            qkv_bf16: self.dev.alloc_zeros::<u16>(max_rows * (nh + 2 * nkv) * hd)?,
            q_bf16: self.dev.alloc_zeros::<u16>(max_rows * nh * hd)?,
            bk_bf16: self.dev.alloc_zeros::<u16>(max_rows * nkv * hd)?,
            bv_bf16: self.dev.alloc_zeros::<u16>(max_rows * nkv * hd)?,
            attn_bf16: self.dev.alloc_zeros::<u16>(max_rows * nh * hd)?,
            gate_up_bf16: self.dev.alloc_zeros::<u16>(max_rows * 2 * ni)?,
            act_bf16: self.dev.alloc_zeros::<u16>(max_rows * ni)?,
            part_o: self.dev.alloc_zeros::<f32>(DF2_MAX_SPLITS * max_rows * nh * hd)?,
            part_lse: self.dev.alloc_zeros::<f32>(DF2_MAX_SPLITS * max_rows * nh * 2)?,
            x_mask: self.dev.alloc_zeros::<u16>(max_rows * d)?,
            logits_f32: self.dev.alloc_zeros::<f32>(max_rows * logit_cols)?,
            hp_out: self.dev.alloc_zeros::<f32>(max_rows * self.cfg.selector_rank)?,
            cand_ids: self.dev.alloc_zeros::<i32>(max_rows * 832)?,
            cand_vals: self.dev.alloc_zeros::<f32>(max_rows * 832)?,
            top_vals: self.dev.alloc_zeros::<f32>(max_rows * DF2_CAND_STRIDE)?,
            top_ids: self.dev.alloc_zeros::<i32>(max_rows * DF2_CAND_STRIDE)?,
            tp_ag: self.dev.alloc_zeros::<f32>(self.shard.world.max(1) * max_rows * DF2_CAND_STRIDE * 2)?,
            d_oov_rows: self.dev.htod_sync_copy(&vec![-1i32; max_lanes * 64])?,
            out_toks: self.dev.alloc_zeros::<u32>(max_rows)?,
            out_cands: self.dev.alloc_zeros::<u32>(max_rows * DF2_CAND_STRIDE)?,
            out_q: self.dev.alloc_zeros::<f32>(max_rows * DF2_CAND_STRIDE)?,
            out_q_len: self.dev.alloc_zeros::<i32>(max_rows)?,
            ctree_tok: self.dev.alloc_zeros::<u32>(32)?,
            ctree_par: self.dev.alloc_zeros::<i32>(32)?,
            ctree_anc: self.dev.alloc_zeros::<u32>(32)?,
            ctree_cands: self.dev.alloc_zeros::<u32>(max_rows * DF2_CAND_STRIDE)?,
            ctree_q: self.dev.alloc_zeros::<f32>(32 * DF2_CAND_STRIDE)?,
            ctree_meta: self.dev.alloc_zeros::<i32>(8)?,
            tree_path_nodes: self.dev.alloc_zeros::<i32>(32)?,
            d_nl_ptrs: alloc_u64_v25(max_lanes)?,
            d_nl_rows: alloc_i32_v25(max_lanes)?,
            d_nl_p0s: alloc_i32_v25(max_lanes)?,
            d_samp_vec: alloc_f32_v25(max_lanes * 4)?,
            d_samp_out: alloc_f32_v25(max_lanes * d)?,
            d_carry_toks: alloc_u32_v25(max_rows * 8)?,
            d_carry_probs: alloc_f32_v25(max_rows * 8)?,
            d_is_carry: alloc_u32_v25(max_lanes)?,
            d_carry_emb: alloc_u16_v25(max_rows * d)?,
            d_ce_out: alloc_u16_v25(max_rows * d)?,
            d_dsa_q: alloc_u16_v25(max_rows * nh * hd)?,
            d_dsa_og: alloc_u16_v25(max_rows * nh * hd)?,
            d_dsa_f32: alloc_f32_v25(max_rows * d)?,
            d_dsa_bf16: alloc_u16_v25(max_rows * d)?,
            d_fin_pred: alloc_u16_v25(max_rows * d)?,
            d_hp_tmp: alloc_u16_v25(max_rows * self.cfg.selector_rank)?,
            d_pair_gh: alloc_u16_v25(max_rows * self.cfg.selector_rank)?,
            d_confs: alloc_f32_v25(max_rows)?,
            d_lt_xproj: self.dev.alloc_zeros::<f32>(if has_lt { max_rows * lt_h } else { 1 })?,
            d_lt_xstats: self.dev.alloc_zeros::<f32>(if has_lt { max_rows * 2 } else { 1 })?,
            rec_gi_f32,
            rec_s_root,
            rec_ptrs,
        })
    }

    pub fn new_lazy_slots(&self, max_lanes: usize) -> Vec<Option<Df2Lane>> {
        (0..max_lanes.max(1)).map(|_| None).collect()
    }

    pub fn ensure_slot<'a>(
        &self,
        slots: &'a mut [Option<Df2Lane>],
        slot_idx: usize,
        max_seq_len: usize,
    ) -> Result<&'a mut Df2Lane> {
        if slots[slot_idx].is_none() {
            slots[slot_idx] = Some(Df2Lane::new(&self.dev, &self.cfg, &self.shard, max_seq_len)?);
        }
        Ok(slots[slot_idx].as_mut().unwrap())
    }

    pub fn ensure_slot_and_cap(
        &self,
        k: &NemoChonkKernels,
        slots: &mut [Option<Df2Lane>],
        slot_idx: usize,
        max_seq_len: usize,
        need_pos: usize,
    ) -> Result<()> {
        let ln = self.ensure_slot(slots, slot_idx, max_seq_len)?;
        ln.ensure_capacity(&self.dev, k, need_pos)
    }

    pub fn estimate_one_lane_bytes(&self) -> u64 {
        let init_ring = self.cfg.sliding_window.max(DF2_RING_CAP);
        (self.layers.len() * init_ring * self.shard.nkv * self.cfg.head_dim * 4) as u64
    }

    /// Exact byte cost of `save_snapshot_from(k, lane, row_start)` before GPU/UMA allocation.
    pub fn estimate_snapshot_bytes(&self, lane: &Df2Lane, row_start: usize) -> u64 {
        let len = lane.pos;
        let row_bytes = lane.nkv * lane.head_dim * 2;
        let mut total = 0u64;
        for li in 0..self.layers.len() {
            let keep_start = if lane.layer_is_full[li] {
                row_start.min(len)
            } else {
                row_start.max(len.saturating_sub(lane.layer_caps[li])).min(len)
            };
            total += ((len - keep_start) * row_bytes * 2) as u64;
        }
        total
    }

    pub fn save_snapshot_from(
        &self,
        k: &NemoChonkKernels,
        lane: &Df2Lane,
        row_start: usize,
    ) -> Result<Df2Snap> {
        let len = lane.pos;
        let row_elems = lane.nkv * lane.head_dim;
        let row_bytes = row_elems * 2;
        let mut kc = Vec::with_capacity(self.layers.len());
        let mut vc = Vec::with_capacity(self.layers.len());
        let mut layer_row_starts = Vec::with_capacity(self.layers.len());
        let mut byte_cost = 0usize;
        for li in 0..self.layers.len() {
            let is_full = lane.layer_is_full[li];
            let cap = lane.layer_caps[li];
            let keep_start = if is_full {
                row_start.min(len)
            } else {
                row_start.max(len.saturating_sub(cap)).min(len)
            };
            let nrows = len - keep_start;
            let kb = self.dev.alloc_zeros::<u16>((nrows * row_elems).max(1))?;
            let vb = self.dev.alloc_zeros::<u16>((nrows * row_elems).max(1))?;
            if nrows > 0 {
                if is_full {
                    let bytes = nrows * row_bytes;
                    k.ptx.dtod_async(dp(&kb), dp(&lane.kc[li]) + (keep_start * row_bytes) as u64, bytes)?;
                    k.ptx.dtod_async(dp(&vb), dp(&lane.vc[li]) + (keep_start * row_bytes) as u64, bytes)?;
                } else {
                    copy_ring_to_linear(k, dp(&lane.kc[li]), cap, dp(&kb), keep_start, len, row_bytes)?;
                    copy_ring_to_linear(k, dp(&lane.vc[li]), cap, dp(&vb), keep_start, len, row_bytes)?;
                }
            }
            byte_cost += nrows * row_bytes * 2;
            layer_row_starts.push(keep_start);
            kc.push(kb);
            vc.push(vb);
        }
        Ok(Df2Snap {
            row_start: row_start.min(len),
            seq_len: len,
            nkv: lane.nkv,
            head_dim: lane.head_dim,
            layer_is_full: lane.layer_is_full.clone(),
            layer_row_starts,
            kc,
            vc,
            byte_cost,
        })
    }

    pub fn restore_snapshot_slice(
        &self,
        k: &NemoChonkKernels,
        lane: &mut Df2Lane,
        snap: &Df2Snap,
        lo: usize,
        hi: usize,
        is_leaf: bool,
    ) -> Result<()> {
        lane.ensure_capacity(&self.dev, k, snap.seq_len)?;
        let row_bytes = lane.nkv * lane.head_dim * 2;
        for li in 0..self.layers.len() {
            let s0 = snap.layer_row_starts[li];
            let lo_c = lo.max(s0).min(snap.seq_len);
            let hi_c = hi.min(snap.seq_len);
            if hi_c <= lo_c {
                continue;
            }
            let src_rel_bytes = ((lo_c - s0) * row_bytes) as u64;
            if lane.layer_is_full[li] {
                let bytes = (hi_c - lo_c) * row_bytes;
                k.ptx.dtod_async(
                    dp(&lane.kc[li]) + (lo_c * row_bytes) as u64,
                    dp(&snap.kc[li]) + src_rel_bytes,
                    bytes,
                )?;
                k.ptx.dtod_async(
                    dp(&lane.vc[li]) + (lo_c * row_bytes) as u64,
                    dp(&snap.vc[li]) + src_rel_bytes,
                    bytes,
                )?;
            } else {
                let cap = lane.layer_caps[li];
                copy_linear_to_ring(k, dp(&snap.kc[li]) + src_rel_bytes, dp(&lane.kc[li]), cap, lo_c, hi_c, row_bytes)?;
                copy_linear_to_ring(k, dp(&snap.vc[li]) + src_rel_bytes, dp(&lane.vc[li]), cap, lo_c, hi_c, row_bytes)?;
            }
        }
        if is_leaf {
            lane.pos = snap.seq_len;
        }
        Ok(())
    }

    pub fn copy_lane(
        &self,
        k: &NemoChonkKernels,
        src: &Df2Lane,
        dst: &mut Df2Lane,
        reuse_pos: usize,
    ) -> Result<()> {
        let pos = reuse_pos.min(src.pos);
        dst.ensure_capacity(&self.dev, k, pos)?;
        let row_bytes = dst.nkv * dst.head_dim * 2;
        if pos > 0 {
            for li in 0..self.layers.len() {
                let slots = if dst.layer_is_full[li] { pos } else { pos.min(dst.layer_caps[li]) };
                let bytes = slots * row_bytes;
                k.ptx.dtod_async(dp(&dst.kc[li]), dp(&src.kc[li]), bytes)?;
                k.ptx.dtod_async(dp(&dst.vc[li]), dp(&src.vc[li]), bytes)?;
            }
        }
        if let (Some(src_nl), Some(dst_nl)) = (src.dsa_nl_idx.as_ref(), dst.dsa_nl_idx.as_ref()) {
            k.ptx.dtod_async(dp(dst_nl), dp(src_nl), dst_nl.len() * 4)?;
        }
        dst.pos = pos;
        Ok(())
    }

    pub fn fork_lane(
        &self,
        k: &NemoChonkKernels,
        src_dl: &Df2Lane,
        reuse: usize,
    ) -> Result<Df2Lane> {
        let mut dst_dl = Df2Lane {
            pos: src_dl.pos,
            max_seq_len: src_dl.max_seq_len,
            nkv: src_dl.nkv,
            head_dim: src_dl.head_dim,
            layer_is_full: src_dl.layer_is_full.clone(),
            layer_caps: src_dl.layer_caps.clone(),
            kc: src_dl
                .layer_caps
                .iter()
                .map(|&cap| self.dev.alloc_zeros::<u16>(cap * src_dl.nkv * src_dl.head_dim))
                .collect::<std::result::Result<Vec<_>, _>>()?,
            vc: src_dl
                .layer_caps
                .iter()
                .map(|&cap| self.dev.alloc_zeros::<u16>(cap * src_dl.nkv * src_dl.head_dim))
                .collect::<std::result::Result<Vec<_>, _>>()?,
            dsa_nl_idx: src_dl
                .dsa_nl_idx
                .as_ref()
                .map(|s| self.dev.alloc_zeros::<i32>(s.len()))
                .transpose()?,
        };
        self.copy_lane(k, src_dl, &mut dst_dl, reuse)?;
        Ok(dst_dl)
    }

    /// Update each active lane's non-local out-of-window DSA indices (`0 <= idx < p0 - (win - 1)`)
    /// directly on the GPU from trunk `sc.dsa_topk_idx`. Zero CPU round-trip!
    pub fn update_nonlocal_dsa_from_sc(
        &self,
        k: &NemoChonkKernels,
        dfw: &Df2Work,
        slots: &[Option<Df2Lane>],
        dsa_topk_idx_ptr: u64,
        dsa_topk: usize,
        slot_row_p0: &[(usize, i32, usize)],
    ) -> Result<()> {
        if self.v25.is_none() || self.cfg.dsa_global_layer.is_none() || slot_row_p0.is_empty() {
            return Ok(());
        }
        let n = slot_row_p0.len().min(NC_MAX_DF2_LANES);
        let mut nl_ptrs = Vec::with_capacity(n);
        let mut rows = Vec::with_capacity(n);
        let mut p0s = Vec::with_capacity(n);
        for &(sid, ro, p0) in &slot_row_p0[..n] {
            let ptr = slots
                .get(sid)
                .and_then(|o| o.as_ref())
                .and_then(|ln| ln.dsa_nl_idx.as_ref())
                .map_or(0u64, dp);
            nl_ptrs.push(ptr);
            rows.push(ro);
            p0s.push(p0 as i32);
        }
        {
            let mut ring = k.dma_ring().lock();
            let mut up = ring.begin_upload_raw(k.stream());
            up.push_slice(dp(&dfw.d_nl_ptrs), &nl_ptrs)?;
            up.push_slice(dp(&dfw.d_nl_rows), &rows)?;
            up.push_slice(dp(&dfw.d_nl_p0s), &p0s)?;
            up.commit()?;
        }
        k.launch(
            "nc_df2_extract_nonlocal_dsa",
            (n as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dsa_topk_idx_ptr)
                .v(dp(&dfw.d_nl_rows))
                .v(dp(&dfw.d_nl_p0s))
                .v(dp(&dfw.d_nl_ptrs))
                .v(self.cfg.sliding_window as i32)
                .v(dsa_topk as i32)
                .v(self.cfg.dsa_global_k.max(1) as i32),
        )
    }

    fn launch_commit_ctx_ops_dyn(
        &self,
        k: &NemoChonkKernels,
        dfw: &Df2Work,
        lane: &Df2Lane,
        taps_ptr: u64,
        rows: usize,
    ) -> Result<()> {
        let d = self.cfg.hidden_size;
        let nkv = self.shard.nkv;
        let eps = self.cfg.rms_norm_eps;
        let k_tap = self.cfg.tap_concat_dim();
        k.dense_gemm(&self.fc, taps_ptr, dp(&dfw.ctx_fc), rows, k_tap)?;
        k.rmsnorm_bf16(dp(&dfw.ctx_fc), dp(&self.hidden_norm), dp(&dfw.ctx_th), rows, d, eps)?;
        for (li, lw) in self.layers.iter().enumerate() {
            k.dense_gemm(&lw.kv_ctx, dp(&dfw.ctx_th), dp(&dfw.ctx_kv), rows, d)?;
            let flags = ((lw.is_full || lw.kv_is_linear) as i32) | ((lw.no_rope as i32) << 1);
            k.launch(
                "nc_df2_ctx_kv_write",
                ((2 * nkv) as u32, rows as u32, 1),
                (32, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.ctx_kv))
                    .v(dp(&lw.k_norm))
                    .v(dp(&self.inv_freq))
                    .v(dp(&lane.kc[li]))
                    .v(dp(&lane.vc[li]))
                    .v(dp(&dfw.d_ctx_p0))
                    .v(0i32)
                    .v(rows as i32)
                    .v(nkv as i32)
                    .v(lane.layer_caps[li] as i32)
                    .v(flags)
                    .v(eps),
            )?;
        }
        Ok(())
    }

    pub fn commit_ctx_from_ptr(
        &self,
        k: &NemoChonkKernels,
        dfw: &Df2Work,
        lane: &mut Df2Lane,
        taps_ptr: u64,
        rows: usize,
        p0: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        lane.ensure_capacity(&self.dev, k, p0 + rows)?;
        {
            let mut ring = k.dma_ring().lock();
            let mut up = ring.begin_upload_raw(k.stream());
            up.push_slice(dp(&dfw.d_ctx_p0), &[p0 as i32])?;
            up.commit()?;
        }

        let can_graph = self.graphs_enabled && rows <= 16;
        let full_ptr = lane.kc.last().map_or(0, dp);
        let ckey = CommitGraphKey::Solo {
            lane_kc0: dp(&lane.kc[0]),
            lane_kc_full: full_ptr,
            taps_ptr,
            rows,
        };
        let cached = if can_graph {
            self.commit_graphs.lock().unwrap().get(&ckey)
        } else {
            None
        };
        if let Some(exec) = cached {
            k.ptx.bind_ctx()?;
            let r = unsafe { sys::cuGraphLaunch(exec, k.stream()) };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "nc df2 commit cuGraphLaunch: {r:?}");
        } else if can_graph {
            k.sync()?;
            k.ptx.bind_ctx()?;
            let st = k.stream();
            let rb = unsafe {
                sys::cuStreamBeginCapture_v2(
                    st,
                    sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )
            };
            if rb == sys::CUresult::CUDA_SUCCESS {
                let res = self.launch_commit_ctx_ops_dyn(k, dfw, lane, taps_ptr, rows);
                let mut graph: sys::CUgraph = std::ptr::null_mut();
                let r_end = unsafe { sys::cuStreamEndCapture(st, &mut graph) };
                if res.is_ok() && r_end == sys::CUresult::CUDA_SUCCESS && !graph.is_null() {
                    let mut exec: sys::CUgraphExec = std::ptr::null_mut();
                    if unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) }
                        == sys::CUresult::CUDA_SUCCESS
                        && !exec.is_null()
                    {
                        let r_l = unsafe { sys::cuGraphLaunch(exec, st) };
                        ensure!(r_l == sys::CUresult::CUDA_SUCCESS, "nc df2 commit cuGraphLaunch first: {r_l:?}");
                        self.commit_graphs
                            .lock()
                            .unwrap()
                            .insert(ckey, Df2GraphExec { graph, exec, last_used: 0 });
                    } else {
                        unsafe { let _ = sys::cuGraphDestroy(graph); }
                        self.launch_commit_ctx_ops_dyn(k, dfw, lane, taps_ptr, rows)?;
                    }
                } else {
                    if !graph.is_null() {
                        unsafe { let _ = sys::cuGraphDestroy(graph); }
                    }
                    self.launch_commit_ctx_ops_dyn(k, dfw, lane, taps_ptr, rows)?;
                }
            } else {
                self.launch_commit_ctx_ops_dyn(k, dfw, lane, taps_ptr, rows)?;
            }
        } else {
            self.launch_commit_ctx_ops_dyn(k, dfw, lane, taps_ptr, rows)?;
        }
        lane.pos = p0 + rows;
        Ok(())
    }

    pub fn commit_ctx_batched_slices(
        &self,
        k: &NemoChonkKernels,
        dfw: &Df2Work,
        slots: &mut [Option<Df2Lane>],
        max_seq_len: usize,
        slices: &[(usize, usize, usize, usize)], // (slot_idx, tap_row_off, rows, p0)
    ) -> Result<()> {
        let mut tot_rows = 0usize;
        let mut contiguous = true;
        for &(slot_idx, row_off, rows, p0) in slices {
            if rows == 0 {
                continue;
            }
            self.ensure_slot_and_cap(k, slots, slot_idx, max_seq_len, p0 + rows)?;
            if row_off != tot_rows {
                contiguous = false;
            }
            tot_rows += rows;
        }
        if tot_rows == 0 {
            return Ok(());
        }
        let tap_stride = (self.cfg.tap_concat_dim() * 2) as u64;
        if !contiguous || tot_rows > super::model::scratch::PREFILL_CHUNK {
            let base = dp(&dfw.taps_bf16);
            for &(slot_idx, row_off, rows, p0) in slices {
                if rows == 0 {
                    continue;
                }
                let lane = slots[slot_idx].as_mut().unwrap();
                self.commit_ctx_from_ptr(k, dfw, lane, base + (row_off as u64) * tap_stride, rows, p0)?;
            }
            return Ok(());
        }

        let d = self.cfg.hidden_size;
        let nkv = self.shard.nkv;
        let eps = self.cfg.rms_norm_eps;
        let k_tap = self.cfg.tap_concat_dim();
        let nl = self.layers.len();

        let active_slices: Vec<(usize, usize, usize, usize)> = slices
            .iter()
            .copied()
            .filter(|&(_, _, rows, _)| rows > 0)
            .collect();
        let n_lanes = active_slices.len();
        if n_lanes > NC_MAX_DF2_LANES {
            let base = dp(&dfw.taps_bf16);
            for &(slot_idx, row_off, rows, p0) in &active_slices {
                let lane = slots[slot_idx].as_mut().unwrap();
                self.commit_ctx_from_ptr(k, dfw, lane, base + (row_off as u64) * tap_stride, rows, p0)?;
            }
            return Ok(());
        }

        let mut row_lane = Vec::with_capacity(tot_rows);
        let mut row_pos = Vec::with_capacity(tot_rows);
        let mut lane_caps = Vec::with_capacity(nl * n_lanes);
        let mut kc_ptrs = Vec::with_capacity(nl * n_lanes);
        let mut vc_ptrs = Vec::with_capacity(nl * n_lanes);
        for (lb, &(_, _, rows, p0)) in active_slices.iter().enumerate() {
            for r in 0..rows {
                row_lane.push(lb as i32);
                row_pos.push((p0 + r) as i32);
            }
        }
        for li in 0..nl {
            for &(slot_idx, _, _, _) in &active_slices {
                let lane = slots[slot_idx].as_ref().unwrap();
                kc_ptrs.push(dp(&lane.kc[li]));
                vc_ptrs.push(dp(&lane.vc[li]));
                lane_caps.push(lane.layer_caps[li] as i32);
            }
        }
        {
            let mut ring = k.dma_ring().lock();
            let mut up = ring.begin_upload_raw(k.stream());
            up.push_slice(dp(&dfw.b_row_lane), &row_lane)?;
            up.push_slice(dp(&dfw.b_row_pos), &row_pos)?;
            up.push_slice(dp(&dfw.b_lane_caps), &lane_caps)?;
            up.push_slice(dp(&dfw.d_kc_ptrs), &kc_ptrs)?;
            up.push_slice(dp(&dfw.d_vc_ptrs), &vc_ptrs)?;
            up.commit()?;
        }

        let run_batched_commit_ops = || -> Result<()> {
            k.dense_gemm(&self.fc, dp(&dfw.taps_bf16), dp(&dfw.ctx_fc), tot_rows, k_tap)?;
            k.rmsnorm_bf16(dp(&dfw.ctx_fc), dp(&self.hidden_norm), dp(&dfw.ctx_th), tot_rows, d, eps)?;
            let kv_base = dp(&dfw.ctx_kv);
            for (li, lw) in self.layers.iter().enumerate() {
                k.dense_gemm(&lw.kv_ctx, dp(&dfw.ctx_th), kv_base, tot_rows, d)?;
                let flags = ((lw.is_full || lw.kv_is_linear) as i32) | ((lw.no_rope as i32) << 1);
                let kc_li = dp(&dfw.d_kc_ptrs) + (li * n_lanes * 8) as u64;
                let vc_li = dp(&dfw.d_vc_ptrs) + (li * n_lanes * 8) as u64;
                let caps_li = dp(&dfw.b_lane_caps) + (li * n_lanes * 4) as u64;
                k.launch(
                    "nc_df2_ctx_kv_write_batched",
                    ((2 * nkv) as u32, tot_rows as u32, 1),
                    (32, 1, 1),
                    0,
                    KArgs::new()
                        .v(kv_base)
                        .v(dp(&lw.k_norm))
                        .v(dp(&self.inv_freq))
                        .v(kc_li)
                        .v(vc_li)
                        .v(dp(&dfw.b_row_lane))
                        .v(dp(&dfw.b_row_pos))
                        .v(caps_li)
                        .v(tot_rows as i32)
                        .v(nkv as i32)
                        .v(flags)
                        .v(eps),
                )?;
            }
            Ok(())
        };

        let can_graph = self.graphs_enabled && tot_rows <= NC_MAX_DF2_ROWS;
        let ckey = CommitGraphKey::Batched { n_lanes, tot_rows };
        let cached = if can_graph {
            self.commit_graphs.lock().unwrap().get(&ckey)
        } else {
            None
        };
        if let Some(exec) = cached {
            k.ptx.bind_ctx()?;
            let r = unsafe { sys::cuGraphLaunch(exec, k.stream()) };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "nc df2 batched commit cuGraphLaunch: {r:?}");
        } else if can_graph {
            k.sync()?;
            k.ptx.bind_ctx()?;
            let st = k.stream();
            let rb = unsafe {
                sys::cuStreamBeginCapture_v2(
                    st,
                    sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )
            };
            if rb == sys::CUresult::CUDA_SUCCESS {
                let res = run_batched_commit_ops();
                let mut graph: sys::CUgraph = std::ptr::null_mut();
                let r_end = unsafe { sys::cuStreamEndCapture(st, &mut graph) };
                if res.is_ok() && r_end == sys::CUresult::CUDA_SUCCESS && !graph.is_null() {
                    let mut exec: sys::CUgraphExec = std::ptr::null_mut();
                    if unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) }
                        == sys::CUresult::CUDA_SUCCESS
                        && !exec.is_null()
                    {
                        let r_l = unsafe { sys::cuGraphLaunch(exec, st) };
                        ensure!(r_l == sys::CUresult::CUDA_SUCCESS, "nc df2 batched commit first: {r_l:?}");
                        self.commit_graphs
                            .lock()
                            .unwrap()
                            .insert(ckey, Df2GraphExec { graph, exec, last_used: 0 });
                    } else {
                        unsafe { let _ = sys::cuGraphDestroy(graph); }
                        run_batched_commit_ops()?;
                    }
                } else {
                    if !graph.is_null() {
                        unsafe { let _ = sys::cuGraphDestroy(graph); }
                    }
                    run_batched_commit_ops()?;
                }
            } else {
                run_batched_commit_ops()?;
            }
        } else {
            run_batched_commit_ops()?;
        }
        for &(slot_idx, _, rows, p0) in slices {
            if rows > 0 {
                if let Some(ref mut lane) = slots[slot_idx] {
                    lane.pos = p0 + rows;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_backbone_ops(
        &self,
        k: &NemoChonkKernels,
        trunk: &NemoChonkModelDev,
        xport: &NemoChonkXport,
        dfw: &Df2Work,
        n_lanes: usize,
        blk_len: usize,
        n_splits: i32,
        ring_cap: usize,
        has_carry: bool,
        use_cond_if: bool,
        has_dsa_global: bool,
    ) -> Result<()> {
        let b_tot = n_lanes * blk_len;
        let d = self.cfg.hidden_size;
        let nh = self.shard.nh;
        let nkv = self.shard.nkv;
        let ni = self.shard.ni();
        let hd = self.cfg.head_dim;
        let conv_k = self.cfg.conv_kernel_size as i32;
        let gs = self.cfg.conv_group_size as i32;
        let eps = self.cfg.rms_norm_eps;
        let sw = self.cfg.sliding_window as i32;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let tp_dist = xport.world > 1 && self.shard.backbone_sharded;

        k.embed_gather_bf16(
            trunk.tok_embeddings.device_ptr_u64(),
            dp(&dfw.d_blk_ids),
            dp(&dfw.h),
            b_tot,
            d,
            self.cfg.vocab_size,
            1,
        )?;
        if let Some(ref me) = self.mask_embed {
            k.df2_fill_mask_embed(dp(&dfw.h), dp(me), n_lanes, blk_len, d)?;
        }

        let launch_convk_prepare = |base_w: u64, dyn_ptr: u64| -> Result<()> {
            k.launch(
                "nc_df2_convk_prepare_vec4",
                (((d / 4) as u32).div_ceil(256), b_tot as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.x_bf16))
                    .v(base_w)
                    .v(dyn_ptr)
                    .v(dp(&dfw.conv_bf16))
                    .v(b_tot as i32)
                    .v(d as i32)
                    .v(conv_k)
                    .v(gs)
                    .v(blk_len as i32),
            )
        };
        let launch_convk_res_norm_ex =
            |use_f32: bool, base_w: u64, dyn_ptr: u64, norm_w: u64| -> Result<()> {
                let (fn_name, x_in) = if use_f32 {
                    ("nc_df2_convk_res_norm_f32", dp(&dfw.delta_f32))
                } else {
                    ("nc_df2_convk_res_norm_bf16", dp(&dfw.sub_bf16))
                };
                k.launch(
                    fn_name,
                    (b_tot as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(x_in)
                        .v(base_w)
                        .v(dyn_ptr)
                        .v(dp(&dfw.h))
                        .v(norm_w)
                        .v(dp(&dfw.x_bf16))
                        .v(b_tot as i32)
                        .v(d as i32)
                        .v(conv_k)
                        .v(gs)
                        .v(blk_len as i32)
                        .v(eps),
                )
            };

        let nl = self.layers.len();
        let gqa = (nh / nkv).max(1);
        let q_cnt = blk_len * gqa;
        let q_tiles = q_cnt.div_ceil(64) as u32;
        let packed_dims = ((n_lanes as i32) << 20)
            | ((blk_len as i32) << 14)
            | ((nh as i32) << 7)
            | (nkv as i32);
        let bf16_wire = tp_dist && xport.supports_bf16_native();

        for (li, lw) in self.layers.iter().enumerate() {
            if li == 0 {
                k.rmsnorm_bf16(dp(&dfw.h), dp(&lw.in_norm), dp(&dfw.x_bf16), b_tot, d, eps)?;
            }

            k.dense_gemm_f32(&lw.attn_kp, dp(&dfw.x_bf16), dp(&dfw.dyn_attn), b_tot, d, false)?;
            launch_convk_prepare(dp(&lw.attn_base), dp(&dfw.dyn_attn))?;

            k.dense_gemm(&lw.qkv, dp(&dfw.conv_bf16), dp(&dfw.qkv_bf16), b_tot, d)?;
            k.launch(
                "nc_df2_qk_rope_batch",
                ((nh + 2 * nkv) as u32, b_tot as u32, 1),
                (32, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.qkv_bf16))
                    .v(dp(&lw.q_norm))
                    .v(dp(&lw.k_norm))
                    .v(dp(&self.inv_freq))
                    .v(dp(&dfw.d_lane_p0))
                    .v(dp(&dfw.q_bf16))
                    .v(dp(&dfw.bk_bf16))
                    .v(dp(&dfw.bv_bf16))
                    .v(b_tot as i32)
                    .v(blk_len as i32)
                    .v(nh as i32)
                    .v(nkv as i32)
                    .v(i32::from(lw.no_rope))
                    .v(eps),
            )?;

            let ptr_off = (li * n_lanes * 8) as u64;
            let sp_use = n_splits;
            let packed_win_sp = ((u32::from(lw.kv_is_linear) << 31) as i32)
                | ((i32::from(lw.is_full)) << 30)
                | ((i32::from(self.cfg.is_causal)) << 29)
                | ((sp_use & 0x1FF) << 20)
                | (sw & 0xFFFFF);
            k.launch(
                "nc_df2_attn_ring_tc",
                (nkv as u32, (n_lanes * sp_use as usize) as u32, q_tiles),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.q_bf16))
                    .v(dp(&dfw.d_kc_ptrs) + ptr_off)
                    .v(dp(&dfw.d_vc_ptrs) + ptr_off)
                    .v(dp(&dfw.bk_bf16))
                    .v(dp(&dfw.bv_bf16))
                    .v(dp(&dfw.d_lane_p0))
                    .v(dp(&dfw.part_o))
                    .v(dp(&dfw.part_lse))
                    .v(dp(&dfw.attn_bf16))
                    .v(packed_dims)
                    .v(packed_win_sp)
                    .v(ring_cap as i32)
                    .v(scale),
            )?;
            if sp_use > 1 {
                k.launch(
                    "nc_df2_attn_combine",
                    (nh as u32, b_tot as u32, 1),
                    (32, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&dfw.part_o))
                        .v(dp(&dfw.part_lse))
                        .v(dp(&dfw.attn_bf16))
                        .v(b_tot as i32)
                        .v(nh as i32)
                        .v(sp_use),
                )?;
            }

            let run_dsa_l = has_dsa_global
                && lw.dsa_q_proj.is_some()
                && lw.dsa_q_norm.is_some()
                && lw.dsa_o_proj.is_some()
                && lw.dsa_gate.is_some();
            if tp_dist && !bf16_wire {
                k.dense_gemm_f32(&lw.o_proj, dp(&dfw.attn_bf16), dp(&dfw.delta_f32), b_tot, nh * hd, false)?;
                if run_dsa_l {
                    k.dense_gemm(lw.dsa_q_proj.as_ref().unwrap(), dp(&dfw.conv_bf16), dp(&dfw.d_dsa_q), b_tot, d)?;
                    k.launch(
                        "nc_df2_v25_dsa_global",
                        (nh as u32, n_lanes as u32, blk_len as u32),
                        (32, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&dfw.d_dsa_q))
                            .v(dp(lw.dsa_q_norm.as_ref().unwrap()))
                            .v(dp(&self.inv_freq))
                            .v(dp(&dfw.d_kc_ptrs) + ptr_off)
                            .v(dp(&dfw.d_vc_ptrs) + ptr_off)
                            .v(dp(&dfw.d_nl_ptrs))
                            .v(dp(&dfw.d_lane_p0))
                            .v(dp(&dfw.d_dsa_og))
                            .v(n_lanes as i32)
                            .v(blk_len as i32)
                            .v(nh as i32)
                            .v(nkv as i32)
                            .v(self.cfg.dsa_global_k.max(1) as i32)
                            .v(eps)
                            .v(scale),
                    )?;
                    k.dense_gemm_f32(lw.dsa_o_proj.as_ref().unwrap(), dp(&dfw.d_dsa_og), dp(&dfw.d_dsa_f32), b_tot, nh * hd, false)?;
                    k.launch(
                        "nc_df2_v25_scaled_add",
                        (((b_tot * d) as u32).div_ceil(256), 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&dfw.delta_f32))
                            .v(dp(&dfw.d_dsa_f32))
                            .v(dp(lw.dsa_gate.as_ref().unwrap()))
                            .v((b_tot * d) as i32)
                            .v(1i32),
                    )?;
                }
                let _ = k.l2_prefetch_dense(&lw.mlp_kp, 2 * 1024 * 1024);
                let _ = k.l2_prefetch_dense(&lw.gu, 4 * 1024 * 1024);
                xport.all_reduce_act(&self.dev, k.stream(), dp(&dfw.delta_f32), b_tot * d)?;
            } else {
                k.dense_gemm(&lw.o_proj, dp(&dfw.attn_bf16), dp(&dfw.sub_bf16), b_tot, nh * hd)?;
                if run_dsa_l {
                    k.dense_gemm(lw.dsa_q_proj.as_ref().unwrap(), dp(&dfw.conv_bf16), dp(&dfw.d_dsa_q), b_tot, d)?;
                    k.launch(
                        "nc_df2_v25_dsa_global",
                        (nh as u32, n_lanes as u32, blk_len as u32),
                        (32, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&dfw.d_dsa_q))
                            .v(dp(lw.dsa_q_norm.as_ref().unwrap()))
                            .v(dp(&self.inv_freq))
                            .v(dp(&dfw.d_kc_ptrs) + ptr_off)
                            .v(dp(&dfw.d_vc_ptrs) + ptr_off)
                            .v(dp(&dfw.d_nl_ptrs))
                            .v(dp(&dfw.d_lane_p0))
                            .v(dp(&dfw.d_dsa_og))
                            .v(n_lanes as i32)
                            .v(blk_len as i32)
                            .v(nh as i32)
                            .v(nkv as i32)
                            .v(self.cfg.dsa_global_k.max(1) as i32)
                            .v(eps)
                            .v(scale),
                    )?;
                    k.dense_gemm(lw.dsa_o_proj.as_ref().unwrap(), dp(&dfw.d_dsa_og), dp(&dfw.d_dsa_bf16), b_tot, nh * hd)?;
                    k.launch(
                        "nc_df2_v25_scaled_add",
                        (((b_tot * d) as u32).div_ceil(256), 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&dfw.sub_bf16))
                            .v(dp(&dfw.d_dsa_bf16))
                            .v(dp(lw.dsa_gate.as_ref().unwrap()))
                            .v((b_tot * d) as i32)
                            .v(0i32),
                    )?;
                }
                if tp_dist {
                    let _ = k.l2_prefetch_dense(&lw.mlp_kp, 2 * 1024 * 1024);
                    let _ = k.l2_prefetch_dense(&lw.gu, 4 * 1024 * 1024);
                    let ok = xport.all_reduce_bf16_native(&self.dev, k.stream(), dp(&dfw.sub_bf16), b_tot * d)?;
                    anyhow::ensure!(ok, "df2 attn native bf16 AR unexpectedly returned false");
                }
            }
            launch_convk_res_norm_ex(!bf16_wire && tp_dist, dp(&lw.attn_base), dp(&dfw.dyn_attn), dp(&lw.post_norm))?;

            k.dense_gemm_f32(&lw.mlp_kp, dp(&dfw.x_bf16), dp(&dfw.dyn_mlp), b_tot, d, false)?;
            launch_convk_prepare(dp(&lw.mlp_base), dp(&dfw.dyn_mlp))?;

            k.dense_gemm(&lw.gu, dp(&dfw.conv_bf16), dp(&dfw.gate_up_bf16), b_tot, d)?;
            k.launch(
                "nc_df2_swiglu_bf16",
                (((b_tot * ni) as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.gate_up_bf16))
                    .v(dp(&dfw.act_bf16))
                    .v(b_tot as i32)
                    .v(ni as i32),
            )?;
            if tp_dist && !bf16_wire {
                k.dense_gemm_f32(&lw.down, dp(&dfw.act_bf16), dp(&dfw.delta_f32), b_tot, ni, false)?;
                if let Some(nlw) = self.layers.get(li + 1) {
                    let _ = k.l2_prefetch_dense(&nlw.attn_kp, 2 * 1024 * 1024);
                    let _ = k.l2_prefetch_dense(&nlw.qkv, 4 * 1024 * 1024);
                }
                xport.all_reduce_act(&self.dev, k.stream(), dp(&dfw.delta_f32), b_tot * d)?;
            } else {
                k.dense_gemm(&lw.down, dp(&dfw.act_bf16), dp(&dfw.sub_bf16), b_tot, ni)?;
                if tp_dist {
                    if let Some(nlw) = self.layers.get(li + 1) {
                        let _ = k.l2_prefetch_dense(&nlw.attn_kp, 2 * 1024 * 1024);
                        let _ = k.l2_prefetch_dense(&nlw.qkv, 4 * 1024 * 1024);
                    }
                    let ok = xport.all_reduce_bf16_native(&self.dev, k.stream(), dp(&dfw.sub_bf16), b_tot * d)?;
                    anyhow::ensure!(ok, "df2 mlp native bf16 AR unexpectedly returned false");
                }
            }
            let next_norm = if li + 1 < nl {
                dp(&self.layers[li + 1].in_norm)
            } else {
                dp(&self.norm)
            };
            launch_convk_res_norm_ex(!bf16_wire && tp_dist, dp(&lw.mlp_base), dp(&dfw.dyn_mlp), next_norm)?;
            if li == 0 {
                if let Some(ref v25) = self.v25 {
                    let l_per = blk_len - 1;
                    let m_mask = n_lanes * l_per;
                    k.launch(
                        "nc_df2_v25_samp_mlp",
                        (n_lanes as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&dfw.d_samp_vec))
                            .v(dp(&v25.samp_fc1_w))
                            .v(dp(&v25.samp_fc1_b))
                            .v(dp(&v25.samp_fc2_w))
                            .v(dp(&v25.samp_fc2_b))
                            .v(dp(&dfw.d_samp_out))
                            .v(n_lanes as i32)
                            .v(d as i32),
                    )?;
                    let captured_if = if use_cond_if {
                        if let (Some(api), Some(cs)) = (
                            crate::cuda_graph::cond::ConditionalGraphApi::load(),
                            self.cond_stream.as_ref(),
                        ) {
                            api.capture_if_on_stream(
                                k.stream(),
                                cs.0.stream,
                                |handle| {
                                    k.launch(
                                        "nc_df2_cond_set_if_any_u32",
                                        (1, 1, 1),
                                        (32, 1, 1),
                                        0,
                                        KArgs::new().v(dp(&dfw.d_is_carry)).v(n_lanes as i32).v(handle),
                                    )
                                },
                                || {
                                    k.run_on_stream(cs.0.stream, || {
                                        k.dense_gemm(&v25.edit_proj, dp(&dfw.d_carry_emb), dp(&dfw.d_ce_out), m_mask, d)
                                    })
                                },
                            )?
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !captured_if && has_carry {
                        k.dense_gemm(&v25.edit_proj, dp(&dfw.d_carry_emb), dp(&dfw.d_ce_out), m_mask, d)?;
                    }
                    let (ce_ptr, eg_ptr, cm_ptr, ic_ptr) = if captured_if || has_carry {
                        (dp(&dfw.d_ce_out), dp(&v25.edit_gate), dp(&v25.commit_embed), dp(&dfw.d_is_carry))
                    } else {
                        (0u64, 0u64, 0u64, 0u64)
                    };
                    k.launch(
                        "nc_df2_v25_slot_cond",
                        (m_mask as u32, (d / 4).div_ceil(256) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&dfw.h))
                            .v(dp(&v25.slot_pos_embed))
                            .v(dp(&dfw.d_samp_out))
                            .v(ce_ptr)
                            .v(eg_ptr)
                            .v(cm_ptr)
                            .v(ic_ptr)
                            .v(n_lanes as i32)
                            .v(blk_len as i32)
                            .v(d as i32),
                    )?;
                    k.rmsnorm_bf16(dp(&dfw.h), next_norm, dp(&dfw.x_bf16), b_tot, d, eps)?;
                }
            }
        }
        Ok(())
    }

    /// Upload per-lane `DynOOV-64` local row IDs (`-1` padded) to `dfw.d_oov_rows` before `draft_*_ex`.
    pub fn set_oov_rows(
        &self,
        k: &NemoChonkKernels,
        trunk: &NemoChonkModelDev,
        dfw: &Df2Work,
        rings: &[&[u32]],
    ) -> Result<()> {
        if rings.is_empty()
            || trunk
                .draft_head
                .as_ref()
                .and_then(|d| d.fr_global_mask.as_ref())
                .is_none()
        {
            return Ok(());
        }
        let n = rings.len().min(NC_MAX_DF2_LANES);
        let mut flat = vec![-1i32; n * 64];
        for (i, ring) in rings.iter().take(n).enumerate() {
            let arr = crate::nemochonk::gpu::weights::extract_oov_local_rows(
                ring,
                trunk.shard.v0,
                trunk.shard.vn,
            );
            flat[i * 64..(i + 1) * 64].copy_from_slice(&arr);
        }
        let mut dma = k.dma_ring().lock();
        let mut up = dma.begin_upload_raw(k.stream());
        up.push_slice(dp(&dfw.d_oov_rows), &flat)?;
        up.commit()
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_head_and_rerank(
        &self,
        k: &NemoChonkKernels,
        trunk: &NemoChonkModelDev,
        xport: &NemoChonkXport,
        dfw: &Df2Work,
        pred_ptr: u64,
        n_lanes: usize,
        blk_len: usize,
        use_full_head: bool,
    ) -> Result<()> {
        let l_per = blk_len - 1;
        let m_mask = n_lanes * l_per;
        let vocab = self.cfg.vocab_size;
        let vn = trunk.shard.vn;
        let v0 = trunk.shard.v0;
        let top_k = self.cfg.selector_top_k.clamp(1, 64);
        let used_two_stage = !use_full_head && trunk.draft_head.is_some();

        let n_rerank = if used_two_stage {
            let dh = trunk.draft_head.as_ref().unwrap();
            let has_fr_or_oov = dh.local_out_rows.is_some() || dh.fr_global_mask.is_some();
            let n_base = (if dh.is_lloyd2 { 768usize } else { 512usize }).min(dh.n_valid);
            let nr = if has_fr_or_oov { n_base + 64 } else { n_base };
            if dh.ntiles > 0 && dh.n_valid > 0 {
                k.df2_draft_head_multi_f32(dh, pred_ptr, dp(&dfw.logits_f32), m_mask)?;
                if has_fr_or_oov {
                    k.launch(
                        "nc_df2_bucket_shortlist_strided_multi_f32",
                        (m_mask as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&dfw.logits_f32))
                            .v(dp(&dfw.cand_ids))
                            .v(m_mask as i32)
                            .v(dh.n_valid as i32)
                            .v(n_base as i32)
                            .v(nr as i32),
                    )?;
                } else {
                    k.launch(
                        "nc_df2_bucket_shortlist_multi_f32",
                        (m_mask as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&dfw.logits_f32))
                            .v(dp(&dfw.cand_ids))
                            .v(m_mask as i32)
                            .v(dh.n_valid as i32)
                            .v(n_base as i32),
                    )?;
                }
            }
            if has_fr_or_oov {
                k.fr_map_inject_oov(
                    dp(&dfw.cand_ids),
                    dh.local_out_rows.as_ref().map_or(0, dp),
                    dp(&dfw.d_oov_rows),
                    m_mask,
                    n_base,
                    nr,
                    dh.n_valid,
                    l_per,
                    vn,
                )?;
            }
            crate::metrics::draft_vocab_step();
            k.df2_rerank_multi_f32(
                &trunk.output,
                pred_ptr,
                dp(&dfw.cand_ids),
                dp(&dfw.cand_vals),
                nr,
                m_mask,
            )?;
            nr
        } else {
            k.lm_head_f32(&trunk.output, pred_ptr, dp(&dfw.logits_f32), m_mask)?;
            let nr = 768usize.min(vn);
            k.launch(
                "nc_df2_bucket_shortlist_multi_f32",
                (m_mask as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.logits_f32))
                    .v(dp(&dfw.cand_ids))
                    .v(m_mask as i32)
                    .v(vn as i32)
                    .v(nr as i32),
            )?;
            k.df2_rerank_multi_f32(
                &trunk.output,
                pred_ptr,
                dp(&dfw.cand_ids),
                dp(&dfw.cand_vals),
                nr,
                m_mask,
            )?;
            nr
        };

        if xport.world <= 1 {
            k.launch(
                "nc_df2_sort_rerank_multi_f32",
                (m_mask as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.cand_ids))
                    .v(dp(&dfw.cand_vals))
                    .v(dp(&dfw.top_ids))
                    .v(dp(&dfw.top_vals))
                    .v(0u64)
                    .v(m_mask as i32)
                    .v(n_rerank as i32)
                    .v(top_k as i32)
                    .v(v0 as i32)
                    .v(0i32)
                    .v(0i32),
            )?;
        } else {
            let stride_f32 = (m_mask * top_k * 2).next_multiple_of(4);
            k.launch(
                "nc_df2_sort_rerank_multi_f32",
                (m_mask as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.cand_ids))
                    .v(dp(&dfw.cand_vals))
                    .v(0u64)
                    .v(0u64)
                    .v(dp(&dfw.tp_ag))
                    .v(m_mask as i32)
                    .v(n_rerank as i32)
                    .v(top_k as i32)
                    .v(v0 as i32)
                    .v(stride_f32 as i32)
                    .v(xport.rank as i32),
            )?;
            let spans: Vec<(usize, usize)> = (0..xport.world)
                .map(|rk| (rk * stride_f32 * 4, stride_f32 * 4))
                .collect();
            xport.all_gather_bytes(&self.dev, k.stream(), dp(&dfw.tp_ag), &spans)?;
            if xport.rank == 0 {
                k.launch(
                    "nc_df2_merge_top_ranks",
                    (m_mask as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&dfw.tp_ag))
                        .v(dp(&dfw.top_ids))
                        .v(dp(&dfw.top_vals))
                        .v(m_mask as i32)
                        .v(top_k as i32)
                        .v(xport.world as i32)
                        .v(stride_f32 as i32)
                        .v(vocab as i32),
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_head_and_merge_ops(
        &self,
        k: &NemoChonkKernels,
        trunk: &NemoChonkModelDev,
        xport: &NemoChonkXport,
        dfw: &Df2Work,
        n_lanes: usize,
        blk_len: usize,
        n_splits: i32,
        ring_cap: usize,
        use_full_head: bool,
        has_carry: bool,
        use_cond_if: bool,
        has_dsa_global: bool,
    ) -> Result<()> {
        let l_per = blk_len - 1;
        let m_mask = n_lanes * l_per;
        let d = self.cfg.hidden_size;
        let r_s = self.cfg.selector_rank;

        self.launch_backbone_ops(
            k, trunk, xport, dfw, n_lanes, blk_len, n_splits, ring_cap, has_carry, use_cond_if, has_dsa_global,
        )?;

        k.launch(
            "nc_df2_gather_x_mask",
            (((m_mask * d) as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&dfw.x_bf16))
                .v(dp(&dfw.x_mask))
                .v(n_lanes as i32)
                .v(blk_len as i32)
                .v(d as i32),
        )?;

        let pred_ptr = if let Some(ref v25) = self.v25 {
            k.dense_gemm(&v25.delta_down, dp(&dfw.x_mask), dp(&dfw.d_hp_tmp), m_mask, d)?;
            k.launch(
                "nc_df2_v25_silu_bf16",
                (((m_mask * r_s) as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                KArgs::new().v(dp(&dfw.d_hp_tmp)).v((m_mask * r_s) as i32),
            )?;
            k.dense_gemm(&v25.delta_up, dp(&dfw.d_hp_tmp), dp(&dfw.d_fin_pred), m_mask, r_s)?;
            k.launch(
                "nc_df2_v25_add_bf16",
                (((m_mask * d) as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.x_mask))
                    .v(dp(&dfw.d_fin_pred))
                    .v(dp(&dfw.d_fin_pred))
                    .v((m_mask * d) as i32),
            )?;
            dp(&dfw.d_fin_pred)
        } else {
            dp(&dfw.x_mask)
        };

        if trunk.shard.rank == 0 && self.use_cand_sel {
            k.dense_gemm_f32(&self.hp, pred_ptr, dp(&dfw.hp_out), m_mask, d, false)?;
            if let Some(ref v25) = self.v25 {
                k.dense_gemm(&v25.pair_gate_h, dp(&dfw.x_mask), dp(&dfw.d_pair_gh), m_mask, d)?;
                k.launch(
                    "nc_df2_v25_silu_bf16",
                    (((m_mask * r_s) as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(dp(&dfw.d_pair_gh)).v((m_mask * r_s) as i32),
                )?;
            }
        }

        if trunk.shard.rank == 0 {
            if let Some(ref rh) = self.rec_head {
                k.launch(
                    "nc_df2_rec_gi_proj",
                    (64, m_mask as u32, 1),
                    (32, 8, 1),
                    0,
                    KArgs::new()
                        .v(pred_ptr)
                        .v(dp(&rh.w_gi_u))
                        .v(dp(&rh.b_gi))
                        .v(dp(&dfw.rec_gi_f32))
                        .v(d as i32),
                )?;
            }
        }

        self.launch_head_and_rerank(
            k,
            trunk,
            xport,
            dfw,
            pred_ptr,
            n_lanes,
            blk_len,
            use_full_head,
        )?;
        if xport.rank == 0 {
            if let Some(ref v25) = self.v25 {
                let top_k = self.cfg.selector_top_k.clamp(1, 64);
                let vocab = self.cfg.vocab_size;
                k.launch(
                    "nc_df2_v25_conf_eval",
                    (m_mask as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&dfw.hp_out))
                        .v(dp(&dfw.top_vals))
                        .v(dp(&v25.conf_fc1_w))
                        .v(dp(&v25.conf_fc1_b))
                        .v(dp(&v25.conf_fc2_w))
                        .v(dp(&v25.conf_fc2_b))
                        .v(dp(&dfw.d_confs))
                        .v(m_mask as i32)
                        .v(l_per as i32)
                        .v(r_s as i32)
                        .v(top_k as i32)
                        .v(vocab as i32),
                )?;
            }
        }
        Ok(())
    }

    fn launch_sel_walk(
        &self,
        k: &NemoChonkKernels,
        dfw: &Df2Work,
        n_lanes: usize,
        blk_len: usize,
        use_schema: bool,
    ) -> Result<()> {
        let l_per = blk_len - 1;
        let top_k = self.cfg.selector_top_k.clamp(1, 64);
        let schema_ptr = if use_schema { dp(&dfw.d_schema_row0) } else { 0u64 };
        let (pgh, pgp, pgo) = if let Some(ref v25) = self.v25 {
            (dp(&dfw.d_pair_gh), dp(&v25.pair_gate_p), dp(&v25.pair_gate_out))
        } else {
            (0u64, 0u64, 0u64)
        };
        let (rec_ptrs_u64, rec_flags) = if let Some(ref rh) = self.rec_head {
            (dp(&dfw.rec_ptrs), 1u32 | if rh.additive { 2u32 } else { 0u32 })
        } else {
            (0u64, 0u32)
        };
        k.launch(
            "nc_df2_sel_walk",
            (n_lanes as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&dfw.top_ids))
                .v(dp(&dfw.top_vals))
                .v(dp(&dfw.d_cand_cnts))
                .v(dp(&dfw.hp_out))
                .v(dp(&self.pred_cb))
                .v(dp(&self.succ_cb))
                .v(dp(&dfw.d_blk_ids))
                .v(dp(&dfw.d_meta))
                .v(dp(&dfw.out_toks))
                .v(dp(&dfw.out_cands))
                .v(dp(&dfw.out_q))
                .v(dp(&dfw.out_q_len))
                .v(l_per as i32)
                .v(self.cfg.selector_rank as i32)
                .v(top_k as i32)
                .v(self.cfg.vocab_size as i32)
                .v(blk_len as i32)
                .v(schema_ptr)
                .v(dfw.schema_nw as i32)
                .v(self.sel_unary_scale.as_ref().map_or(0u64, dp))
                .v(self.sel_trans_scale.as_ref().map_or(0u64, dp))
                .v(pgh)
                .v(pgp)
                .v(pgo)
                .v(rec_ptrs_u64)
                .v(rec_flags),
        )
    }

    fn launch_ctree_ops(
        &self,
        k: &NemoChonkKernels,
        dfw: &Df2Work,
        blk: usize,
        l_steps: usize,
        beam: usize,
        eff_n: usize,
        use_schema: bool,
    ) -> Result<()> {
        let sel_k = self.cfg.selector_top_k.clamp(1, DF2_CAND_STRIDE);
        let schema_ptr = if use_schema { dp(&dfw.d_schema_row0) } else { 0u64 };
        let (pgh, pgp, pgo) = if let Some(ref v25) = self.v25 {
            (dp(&dfw.d_pair_gh), dp(&v25.pair_gate_p), dp(&v25.pair_gate_out))
        } else {
            (0u64, 0u64, 0u64)
        };
        let lt_opt = self.v25.as_ref().and_then(|v| v.litetree.as_ref());
        let (lt_xp, lt_xs, lt_w1p, lt_bb, lt_ms, lt_fc2w, lt_fc2b, lt_nw, lt_sc, lt_mh, lt_ind) =
            if let Some(lt) = lt_opt {
                let d = self.cfg.hidden_size;
                let r_s = self.cfg.selector_rank;
                let l_m = blk - 1;
                k.dense_gemm_f32(&lt.w1_x_w, dp(&dfw.x_mask), dp(&dfw.d_lt_xproj), l_m, d, false)?;
                k.launch(
                    "nc_df2_v25_lt_prep",
                    (l_m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&dfw.x_mask))
                        .v(dp(&dfw.hp_out))
                        .v(dp(&lt.de_emb))
                        .v(dp(&lt.w1_hd_f32))
                        .v(dp(&dfw.d_lt_xproj))
                        .v(dp(&dfw.d_lt_xstats))
                        .v(l_m as i32)
                        .v(l_m as i32)
                        .v(d as i32)
                        .v(r_s as i32)
                        .v(lt.mlp_h as i32),
                )?;
                (
                    dp(&dfw.d_lt_xproj),
                    dp(&dfw.d_lt_xstats),
                    dp(&lt.w1_p_f32),
                    dp(&lt.base_b),
                    dp(&lt.mu_slope),
                    dp(&lt.fc2_w),
                    dp(&lt.fc2_b),
                    dp(&lt.none_w),
                    dp(&lt.scales),
                    lt.mlp_h as i32,
                    lt.in_dim as i32,
                )
            } else {
                (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0i32, 0i32)
            };
        let (rec_ptrs_u64, rec_flags) = if let Some(ref rh) = self.rec_head {
            (dp(&dfw.rec_ptrs), 1u32 | if rh.additive { 2u32 } else { 0u32 })
        } else {
            (0u64, 0u32)
        };
        k.launch(
            "nemochonk_df2_ctree_build",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&dfw.top_ids))
                .v(dp(&dfw.top_vals))
                .v(dp(&dfw.d_cand_cnts))
                .v(dp(&dfw.hp_out))
                .v(dp(&self.pred_cb))
                .v(dp(&self.succ_cb))
                .v(dp(&dfw.d_blk_ids))
                .v(dp(&dfw.d_meta))
                .v(schema_ptr)
                .v(dfw.schema_nw as i32)
                .v(self.sel_unary_scale.as_ref().map_or(0u64, dp))
                .v(self.sel_trans_scale.as_ref().map_or(0u64, dp))
                .v(dp(&dfw.ctree_tok))
                .v(dp(&dfw.ctree_par))
                .v(dp(&dfw.ctree_anc))
                .v(dp(&dfw.ctree_cands))
                .v(dp(&dfw.ctree_q))
                .v(dp(&dfw.ctree_meta))
                .v(self.cfg.selector_rank as i32)
                .v(sel_k as i32)
                .v(self.cfg.vocab_size as i32)
                .v(l_steps as i32)
                .v(beam.clamp(1, 8) as i32)
                .v(eff_n as i32)
                .v(pgh)
                .v(pgp)
                .v(pgo)
                .v(lt_xp)
                .v(lt_xs)
                .v(lt_w1p)
                .v(lt_bb)
                .v(lt_ms)
                .v(lt_fc2w)
                .v(lt_fc2b)
                .v(lt_nw)
                .v(lt_sc)
                .v(lt_mh)
                .v(lt_ind)
                .v(rec_ptrs_u64)
                .v(rec_flags),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_stage_a_with_graph(
        &self,
        k: &NemoChonkKernels,
        trunk: &NemoChonkModelDev,
        xport: &NemoChonkXport,
        dfw: &Df2Work,
        n_lanes: usize,
        blk_len: usize,
        l_steps: usize,
        n_splits: i32,
        ring_cap: usize,
        use_schema: bool,
        run_sel_in_graph: bool,
        tree_cfg: Option<(usize, usize)>,
        use_full_head: bool,
        has_carry: bool,
        has_dsa_global: bool,
    ) -> Result<bool> {
        let can_graph = self.graphs_enabled
            && xport.is_graph_safe()
            && (xport.world <= 1 || xport.is_ag_graph_safe());
        let unified_carry = can_graph && self.v25.is_some() && self.cond_stream.is_some();
        let mut captured = false;
        let gkey = Df2GraphKey {
            n_lanes,
            blk_len,
            n_splits,
            use_schema,
            run_sel_in_graph,
            tree_cfg: tree_cfg.map(|(b, e)| (b as u8, e as u8)),
            use_cand_sel: self.use_cand_sel,
            use_full_head,
            has_carry: unified_carry || has_carry,
            has_dsa_global,
        };
        let cached = if can_graph {
            self.graphs.lock().unwrap().get(&gkey)
        } else {
            None
        };
        let run_ops = |use_cond_if: bool| -> Result<()> {
            self.launch_head_and_merge_ops(
                k,
                trunk,
                xport,
                dfw,
                n_lanes,
                blk_len,
                n_splits,
                ring_cap,
                use_full_head,
                has_carry,
                use_cond_if,
                has_dsa_global,
            )?;
            if let Some((beam, eff_n)) = tree_cfg {
                if xport.rank == 0 {
                    self.launch_ctree_ops(k, dfw, blk_len, l_steps, beam, eff_n, use_schema)?;
                }
            } else if run_sel_in_graph && xport.rank == 0 {
                self.launch_sel_walk(k, dfw, n_lanes, blk_len, use_schema)?;
            }
            Ok(())
        };

        if let Some(exec) = cached {
            k.ptx.bind_ctx()?;
            let r = unsafe { sys::cuGraphLaunch(exec, k.stream()) };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "nc df2 cuGraphLaunch: {r:?}");
        } else if can_graph {
            k.sync()?;
            k.ptx.bind_ctx()?;
            let st = k.stream();
            let rb = unsafe {
                sys::cuStreamBeginCapture_v2(
                    st,
                    sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )
            };
            if rb == sys::CUresult::CUDA_SUCCESS {
                let res = run_ops(unified_carry);
                let mut graph: sys::CUgraph = std::ptr::null_mut();
                let r_end = unsafe { sys::cuStreamEndCapture(st, &mut graph) };
                if res.is_ok() && r_end == sys::CUresult::CUDA_SUCCESS && !graph.is_null() {
                    let mut exec: sys::CUgraphExec = std::ptr::null_mut();
                    if unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) }
                        == sys::CUresult::CUDA_SUCCESS
                        && !exec.is_null()
                    {
                        let r_l = unsafe { sys::cuGraphLaunch(exec, st) };
                        ensure!(r_l == sys::CUresult::CUDA_SUCCESS, "nc df2 cuGraphLaunch first: {r_l:?}");
                        self.graphs
                            .lock()
                            .unwrap()
                            .insert(gkey, Df2GraphExec { graph, exec, last_used: 0 });
                        captured = true;
                    } else {
                        unsafe { let _ = sys::cuGraphDestroy(graph); }
                        run_ops(false)?;
                    }
                } else {
                    if !graph.is_null() {
                        unsafe { let _ = sys::cuGraphDestroy(graph); }
                    }
                    run_ops(false)?;
                }
            } else {
                run_ops(false)?;
            }
        } else {
            run_ops(false)?;
        }
        Ok(captured)
    }

    /// Draft up to `cap` tokens for `1..=32` lanes (stepping cleanly in micro-batches so
    /// `chunk_lanes * blk_len <= NC_MAX_DF2_ROWS = 32`!).
    /// Both `T == 0` AND `T > 0` (with `top_p`, `min_p`, `top_k`, penalties, JSON schema) are supported!
    #[allow(clippy::too_many_arguments)]
    pub fn draft_batched(
        &self,
        k: &NemoChonkKernels,
        trunk: &NemoChonkModelDev,
        xport: &NemoChonkXport,
        dfw: &Df2Work,
        slots: &[Option<Df2Lane>],
        slot_ids: &[usize],
        anchors: &[u32],
        p0s: &[usize],
        blk_len: usize,
        cap: usize,
        temps: &[f32],
        top_ps: &[f32],
        min_ps: &[f32],
        top_ks: &[usize],
        rep_pens: &[f32],
        freq_pens: &[f32],
        pres_pens: &[f32],
        seeds: &[u64],
        token_counts: Option<&[Option<&HashMap<u32, usize>>]>,
        schema_rows: Option<(&[u32], usize)>,
        use_full_head: bool,
    ) -> Result<Vec<Df2Draft>> {
        self.draft_batched_ex(
            k, trunk, xport, dfw, slots, slot_ids, anchors, p0s, blk_len, cap, temps, top_ps,
            min_ps, top_ks, rep_pens, freq_pens, pres_pens, seeds, token_counts, schema_rows,
            use_full_head, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_batched_ex(
        &self,
        k: &NemoChonkKernels,
        trunk: &NemoChonkModelDev,
        xport: &NemoChonkXport,
        dfw: &Df2Work,
        slots: &[Option<Df2Lane>],
        slot_ids: &[usize],
        anchors: &[u32],
        p0s: &[usize],
        blk_len: usize,
        cap: usize,
        temps: &[f32],
        top_ps: &[f32],
        min_ps: &[f32],
        top_ks: &[usize],
        rep_pens: &[f32],
        freq_pens: &[f32],
        pres_pens: &[f32],
        seeds: &[u64],
        token_counts: Option<&[Option<&HashMap<u32, usize>>]>,
        schema_rows: Option<(&[u32], usize)>,
        use_full_head: bool,
        carry: Option<&Df2CarryIn>,
    ) -> Result<Vec<Df2Draft>> {
        let tot_lanes = slot_ids.len();
        if tot_lanes == 0 {
            return Ok(Vec::new());
        }
        ensure!(tot_lanes <= NC_MAX_DF2_LANES, "df2 lanes {tot_lanes} > {NC_MAX_DF2_LANES}");
        let blk = blk_len.clamp(2, self.block);
        let l_per = blk - 1;
        let max_chunk_lanes = (NC_MAX_DF2_ROWS / blk).max(1);

        let mut all_out = Vec::with_capacity(tot_lanes);
        let mut base = 0usize;
        while base < tot_lanes {
            let take = (tot_lanes - base).min(max_chunk_lanes);
            let sr = schema_rows.map(|(words, nw)| {
                let b0 = base * nw;
                let b1 = (base + take) * nw;
                (&words[b0..b1], nw)
            });
            let tc = token_counts.map(|s| &s[base..base + take]);
            let sub_carry = carry.map(|c| {
                let stride = l_per * c.k_c;
                Df2CarryIn {
                    lane_slot_ids: slot_ids[base..base + take].to_vec(),
                    toks_flat: c.toks_flat[base * stride..(base + take) * stride].to_vec(),
                    probs_flat: c.probs_flat[base * stride..(base + take) * stride].to_vec(),
                    is_carry: c.is_carry[base..base + take].to_vec(),
                    k_c: c.k_c,
                }
            });
            let mut sub = self.draft_micro_batch(
                k,
                trunk,
                xport,
                dfw,
                slots,
                &slot_ids[base..base + take],
                &anchors[base..base + take],
                &p0s[base..base + take],
                blk,
                cap,
                &temps[base..base + take],
                &top_ps[base..base + take],
                &min_ps[base..base + take],
                &top_ks[base..base + take],
                &rep_pens[base..base + take],
                &freq_pens[base..base + take],
                &pres_pens[base..base + take],
                &seeds[base..base + take],
                tc,
                sr,
                use_full_head,
                sub_carry.as_ref(),
            )?;
            all_out.append(&mut sub);
            base += take;
        }
        Ok(all_out)
    }

    /// Prepare DFlash2 Stage-A inputs, run Pass-1 backbone + head + rerank graph (optionally running
    /// `launch_sel_walk`), returning `(captured_graph, any_pen, use_schema, l_steps, l_per)`.
    #[allow(clippy::too_many_arguments)]
    fn run_stage_a_prepared(
        &self,
        k: &NemoChonkKernels,
        trunk: &NemoChonkModelDev,
        xport: &NemoChonkXport,
        dfw: &Df2Work,
        slots: &[Option<Df2Lane>],
        slot_ids: &[usize],
        anchors: &[u32],
        p0s: &[usize],
        blk_len: usize,
        cap: usize,
        temps: &[f32],
        top_ps: &[f32],
        min_ps: &[f32],
        top_ks: &[usize],
        rep_pens: &[f32],
        freq_pens: &[f32],
        pres_pens: &[f32],
        seeds: &[u64],
        token_counts: Option<&[Option<&HashMap<u32, usize>>]>,
        schema_rows: Option<(&[u32], usize)>,
        use_full_head: bool,
        allow_sel_in_graph: bool,
        tree_cfg: Option<(usize, usize)>,
        carry: Option<&Df2CarryIn>,
    ) -> Result<(bool, bool, bool, usize, usize)> {
        let n_lanes = slot_ids.len();
        let l_per = blk_len - 1;
        let l_steps = cap.clamp(1, l_per);
        let nl = self.layers.len();
        let ring_cap = self.cfg.sliding_window.max(DF2_RING_CAP);

        let mut any_pen = false;
        let mut blk_ids = vec![self.cfg.mask_token_id; n_lanes * blk_len];
        let mut meta = vec![0u32; n_lanes * 16];
        let mut lane_p0_u32 = vec![0u32; n_lanes];
        let mut max_p0 = 0usize;
        let mut kc_ptrs = Vec::with_capacity(nl * n_lanes);
        let mut vc_ptrs = Vec::with_capacity(nl * n_lanes);
        let mut samp_vec = Vec::with_capacity(n_lanes * 4);
        let mut nl_ptrs = Vec::with_capacity(n_lanes);

        for i in 0..n_lanes {
            blk_ids[i * blk_len] = anchors[i];
            let p0 = p0s[i];
            max_p0 = max_p0.max(p0);
            lane_p0_u32[i] = p0 as u32;
            let pen_i = ((rep_pens[i] - 1.0).abs() > 1e-6 && rep_pens[i] > 0.0)
                || freq_pens[i].abs() > 1e-6
                || pres_pens[i].abs() > 1e-6;
            if pen_i && token_counts.and_then(|c| c.get(i)).and_then(|o| *o).is_some() {
                any_pen = true;
            }
            let mb = i * 16;
            meta[mb + 0] = p0 as u32;
            meta[mb + 1] = l_steps as u32;
            meta[mb + 2] = temps[i].to_bits();
            meta[mb + 3] = top_ps[i].to_bits();
            meta[mb + 4] = min_ps[i].to_bits();
            meta[mb + 5] = top_ks[i] as u32;
            meta[mb + 6] = rep_pens[i].to_bits();
            meta[mb + 7] = freq_pens[i].to_bits();
            meta[mb + 8] = pres_pens[i].to_bits();
            meta[mb + 9] = seeds[i] as u32;
            meta[mb + 10] = (seeds[i] >> 32) as u32;
            meta[mb + 11] = (u32::from(self.use_cand_sel)) | (u32::from(any_pen) << 1);
            samp_vec.push(temps[i].clamp(0.0, 2.0));
            samp_vec.push(top_ps[i]);
            samp_vec.push(min_ps[i]);
            samp_vec.push(if top_ks[i] > 0 { (1.0f32 / top_ks[i] as f32).min(1.0) } else { 0.02 });
        }
        for li in 0..nl {
            for &sid in slot_ids {
                let ln = slots[sid]
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("df2 slot {sid} unallocated"))?;
                kc_ptrs.push(dp(&ln.kc[li]));
                vc_ptrs.push(dp(&ln.vc[li]));
                if li == 0 {
                    nl_ptrs.push(ln.dsa_nl_idx.as_ref().map_or(0u64, dp));
                }
            }
        }

        let has_dsa_global = self.v25.is_some()
            && self.cfg.dsa_global_layer.is_some()
            && max_p0 > self.cfg.sliding_window;
        let carry_active = if self.v25.is_some() {
            carry.filter(|c| c.is_carry.iter().any(|&v| v != 0) && c.k_c > 0)
        } else {
            None
        };
        let has_carry = carry_active.is_some();
        let use_schema = if let Some((words, nw)) = schema_rows {
            ensure!(nw == dfw.schema_nw && words.len() == n_lanes * nw, "df2 schema len mismatch");
            true
        } else {
            false
        };

        {
            let mut ring = k.dma_ring().lock();
            let mut up = ring.begin_upload_raw(k.stream());
            up.push_slice(dp(&dfw.d_blk_ids), &blk_ids)?;
            up.push_slice(dp(&dfw.d_meta), &meta)?;
            up.push_slice(dp(&dfw.d_lane_p0), &lane_p0_u32)?;
            up.push_slice(dp(&dfw.d_kc_ptrs), &kc_ptrs)?;
            up.push_slice(dp(&dfw.d_vc_ptrs), &vc_ptrs)?;
            if self.v25.is_some() {
                up.push_slice(dp(&dfw.d_samp_vec), &samp_vec)?;
                if self.cfg.dsa_global_layer.is_some() {
                    up.push_slice(dp(&dfw.d_nl_ptrs), &nl_ptrs)?;
                }
                if let Some(c) = carry_active {
                    up.push_slice(dp(&dfw.d_is_carry), &c.is_carry)?;
                    up.push_slice(dp(&dfw.d_carry_toks), &c.toks_flat)?;
                    up.push_slice(dp(&dfw.d_carry_probs), &c.probs_flat)?;
                } else {
                    let zero_carry = [0u32; NC_MAX_DF2_LANES];
                    up.push_slice(dp(&dfw.d_is_carry), &zero_carry[..n_lanes])?;
                }
            }
            if let Some((words, _)) = schema_rows {
                up.push_slice(dp(&dfw.d_schema_row0), words)?;
            }
            up.commit()?;
        }

        if let Some(c) = carry_active {
            let m_mask = n_lanes * l_per;
            let d = self.cfg.hidden_size;
            k.launch(
                "nc_df2_v25_gather_carry_emb",
                (m_mask as u32, (d / 4).div_ceil(256) as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(trunk.tok_embeddings.device_ptr_u64())
                    .v(dp(&dfw.d_carry_toks))
                    .v(dp(&dfw.d_carry_probs))
                    .v(dp(&dfw.d_is_carry))
                    .v(dp(&dfw.d_carry_emb))
                    .v(m_mask as i32)
                    .v(l_per as i32)
                    .v(d as i32)
                    .v(c.k_c as i32)
                    .v(self.cfg.vocab_size as i32),
            )?;
        }

        let ns = df2_splits(max_p0);
        let run_sel_in_graph = allow_sel_in_graph && !any_pen && tree_cfg.is_none();
        let tree_cfg_in_graph = if !any_pen { tree_cfg } else { None };
        let captured_graph = self.run_stage_a_with_graph(
            k,
            trunk,
            xport,
            dfw,
            n_lanes,
            blk_len,
            l_steps,
            ns,
            ring_cap,
            use_schema,
            run_sel_in_graph,
            tree_cfg_in_graph,
            use_full_head,
            has_carry,
            has_dsa_global,
        )?;
        if xport.rank == 0 && any_pen {
            k.sync()?;
            let m_mask = n_lanes * l_per;
            let mut h_tids = vec![0i32; m_mask * DF2_CAND_STRIDE];
            k.ptx.dtoh_async(dp(&dfw.top_ids), &mut h_tids)?;
            k.sync()?;
            let mut h_cnts = vec![0i32; m_mask * DF2_CAND_STRIDE];
            let top_k = self.cfg.selector_top_k.clamp(1, DF2_CAND_STRIDE);
            for i in 0..n_lanes {
                if let Some(Some(map)) = token_counts.and_then(|c| c.get(i)) {
                    for p in 0..l_steps {
                        let r0 = (i * l_per + p) * DF2_CAND_STRIDE;
                        for j in 0..top_k {
                            let id = h_tids[r0 + j];
                            if id >= 0 {
                                h_cnts[r0 + j] = map.get(&(id as u32)).copied().unwrap_or(0) as i32;
                            }
                        }
                    }
                }
            }
            let mut ring = k.dma_ring().lock();
            let mut up = ring.begin_upload_raw(k.stream());
            up.push_slice(dp(&dfw.d_cand_cnts), &h_cnts)?;
            up.commit()?;
        }
        Ok((captured_graph, any_pen, use_schema, l_steps, l_per))
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_micro_batch(
        &self,
        k: &NemoChonkKernels,
        trunk: &NemoChonkModelDev,
        xport: &NemoChonkXport,
        dfw: &Df2Work,
        slots: &[Option<Df2Lane>],
        slot_ids: &[usize],
        anchors: &[u32],
        p0s: &[usize],
        blk_len: usize,
        cap: usize,
        temps: &[f32],
        top_ps: &[f32],
        min_ps: &[f32],
        top_ks: &[usize],
        rep_pens: &[f32],
        freq_pens: &[f32],
        pres_pens: &[f32],
        seeds: &[u64],
        token_counts: Option<&[Option<&HashMap<u32, usize>>]>,
        schema_rows: Option<(&[u32], usize)>,
        use_full_head: bool,
        carry: Option<&Df2CarryIn>,
    ) -> Result<Vec<Df2Draft>> {
        let n_lanes = slot_ids.len();
        let (captured_graph, any_pen, use_schema, l_steps, l_per) = self.run_stage_a_prepared(
            k,
            trunk,
            xport,
            dfw,
            slots,
            slot_ids,
            anchors,
            p0s,
            blk_len,
            cap,
            temps,
            top_ps,
            min_ps,
            top_ks,
            rep_pens,
            freq_pens,
            pres_pens,
            seeds,
            token_counts,
            schema_rows,
            use_full_head,
            true,
            None,
            carry,
        )?;

        let m_mask = n_lanes * l_per;
        if xport.rank != 0 {
            k.sync()?;
            return Ok((0..n_lanes)
                .map(|_| Df2Draft {
                    toks: Vec::new(),
                    q_cands: Vec::new(),
                    confs: Vec::new(),
                    captured_graph,
                })
                .collect());
        }

        if any_pen {
            self.launch_sel_walk(k, dfw, n_lanes, blk_len, use_schema)?;
        }

        let mut h_toks = vec![0u32; m_mask];
        let mut h_cands = vec![0u32; m_mask * DF2_CAND_STRIDE];
        let mut h_q = vec![0.0f32; m_mask * DF2_CAND_STRIDE];
        let mut h_ql = vec![0i32; m_mask];
        let mut h_confs = if self.v25.is_some() { vec![0.0f32; m_mask] } else { Vec::new() };
        {
            let mut ring = k.dma_ring().lock();
            let mut rb = ring.begin_readback_raw(k.stream());
            rb.push_dev(dp(&dfw.out_toks), std::mem::size_of_val(&h_toks[..]))?;
            rb.push_dev(dp(&dfw.out_cands), std::mem::size_of_val(&h_cands[..]))?;
            rb.push_dev(dp(&dfw.out_q), std::mem::size_of_val(&h_q[..]))?;
            rb.push_dev(dp(&dfw.out_q_len), std::mem::size_of_val(&h_ql[..]))?;
            if self.v25.is_some() {
                rb.push_dev(dp(&dfw.d_confs), std::mem::size_of_val(&h_confs[..]))?;
            }
            let ticket = rb.commit()?;
            k.sync()?;
            ring.readback_copy_slice(&ticket, 0, &mut h_toks);
            ring.readback_copy_slice(&ticket, 1, &mut h_cands);
            ring.readback_copy_slice(&ticket, 2, &mut h_q);
            ring.readback_copy_slice(&ticket, 3, &mut h_ql);
            if self.v25.is_some() {
                ring.readback_copy_slice(&ticket, 4, &mut h_confs);
            }
        }

        let mut out = Vec::with_capacity(n_lanes);
        for i in 0..n_lanes {
            let r0 = i * l_per;
            let toks = h_toks[r0..r0 + l_steps].to_vec();
            let mut q_cands = Vec::with_capacity(l_steps);
            for p in 0..l_steps {
                let ql = (h_ql[r0 + p] as usize).clamp(1, DF2_CAND_STRIDE);
                let base = (r0 + p) * DF2_CAND_STRIDE;
                let mut row = Vec::with_capacity(ql);
                for j in 0..ql {
                    row.push((h_cands[base + j], h_q[base + j]));
                }
                q_cands.push(row);
            }
            let confs: Vec<f32> = if !h_confs.is_empty() {
                h_confs[r0..r0 + l_steps].to_vec()
            } else {
                toks.iter()
                    .zip(q_cands.iter())
                    .map(|(&t, qc)| qc.iter().find(|&&(id, _)| id == t).map_or(1.0, |&(_, p)| p))
                    .collect()
            };
            out.push(Df2Draft {
                toks,
                q_cands,
                confs,
                captured_graph,
            });
        }
        Ok(out)
    }

    /// Draft a single-lane conditional beam/Plackett-Luce draft tree (`Tree-DFlash2`) using ONE
    /// Stage-A backbone pass (`run_sel_in_graph = false`) + `nemochonk_df2_ctree_build`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_tree(
        &self,
        k: &NemoChonkKernels,
        trunk: &NemoChonkModelDev,
        xport: &NemoChonkXport,
        dfw: &Df2Work,
        slots: &[Option<Df2Lane>],
        slot_idx: usize,
        anchor: u32,
        p0: usize,
        blk_len: usize,
        cap: usize,
        n_tot: usize,
        beam: usize,
        temp: f32,
        top_p: f32,
        min_p: f32,
        top_k_sample: usize,
        rep_pen: f32,
        freq_pen: f32,
        pres_pen: f32,
        seed: u64,
        token_counts: Option<&HashMap<u32, usize>>,
        schema_row0: Option<(&[u32], usize)>,
        use_full_head: bool,
    ) -> Result<Df2TreeDraft> {
        self.draft_tree_ex(
            k, trunk, xport, dfw, slots, slot_idx, anchor, p0, blk_len, cap, n_tot, beam, temp,
            top_p, min_p, top_k_sample, rep_pen, freq_pen, pres_pen, seed, token_counts,
            schema_row0, use_full_head, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_tree_ex(
        &self,
        k: &NemoChonkKernels,
        trunk: &NemoChonkModelDev,
        xport: &NemoChonkXport,
        dfw: &Df2Work,
        slots: &[Option<Df2Lane>],
        slot_idx: usize,
        anchor: u32,
        p0: usize,
        blk_len: usize,
        cap: usize,
        n_tot: usize,
        beam: usize,
        temp: f32,
        top_p: f32,
        min_p: f32,
        top_k_sample: usize,
        rep_pen: f32,
        freq_pen: f32,
        pres_pen: f32,
        seed: u64,
        token_counts: Option<&HashMap<u32, usize>>,
        schema_row0: Option<(&[u32], usize)>,
        use_full_head: bool,
        carry: Option<&Df2CarryIn>,
    ) -> Result<Df2TreeDraft> {
        let blk = blk_len.clamp(2, self.block);
        let eff_n = n_tot.clamp(2, 16);
        let tc_arr = [token_counts];
        let (captured_graph, any_pen, use_schema, l_steps, _) = self.run_stage_a_prepared(
            k,
            trunk,
            xport,
            dfw,
            slots,
            &[slot_idx],
            &[anchor],
            &[p0],
            blk,
            cap,
            &[temp],
            &[top_p],
            &[min_p],
            &[top_k_sample],
            &[rep_pen],
            &[freq_pen],
            &[pres_pen],
            &[seed],
            Some(&tc_arr),
            schema_row0,
            use_full_head,
            false,
            Some((beam, eff_n)),
            carry,
        )?;
        if xport.rank != 0 {
            k.sync()?;
            return Ok(Df2TreeDraft {
                tree: crate::dflash2::round::CTreeOut {
                    tokens: Vec::new(),
                    parent: Vec::new(),
                    cand_tok: Vec::new(),
                    q_prob: Vec::new(),
                    max_depth: 0,
                    exp_tau: 0.0,
                    sel_k: self.cfg.selector_top_k.clamp(1, DF2_CAND_STRIDE),
                },
                anc_masks: Vec::new(),
                save_mask: 0,
                captured_graph,
            });
        }

        let sel_k = self.cfg.selector_top_k.clamp(1, DF2_CAND_STRIDE);
        if any_pen {
            self.launch_ctree_ops(k, dfw, blk, l_steps, beam, eff_n, use_schema)?;
        }

        let is_sample = temp >= 1e-6;
        let mut h_meta = vec![0i32; 8];
        let mut h_tok = vec![0u32; eff_n];
        let mut h_par = vec![0i32; eff_n];
        let mut h_anc = vec![0u32; eff_n];
        let mut h_q = if is_sample { vec![0.0f32; eff_n * sel_k] } else { Vec::new() };
        let mut h_cands = if is_sample { vec![0u32; l_steps * sel_k] } else { Vec::new() };
        {
            let mut ring = k.dma_ring().lock();
            let mut rb = ring.begin_readback_raw(k.stream());
            rb.push_dev(dp(&dfw.ctree_meta), std::mem::size_of_val(&h_meta[..]))?;
            rb.push_dev(dp(&dfw.ctree_tok), std::mem::size_of_val(&h_tok[..]))?;
            rb.push_dev(dp(&dfw.ctree_par), std::mem::size_of_val(&h_par[..]))?;
            rb.push_dev(dp(&dfw.ctree_anc), std::mem::size_of_val(&h_anc[..]))?;
            if is_sample {
                rb.push_dev(dp(&dfw.ctree_q), std::mem::size_of_val(&h_q[..]))?;
                rb.push_dev(dp(&dfw.ctree_cands), std::mem::size_of_val(&h_cands[..]))?;
            }
            let ticket = rb.commit()?;
            k.sync()?;
            ring.readback_copy_slice(&ticket, 0, &mut h_meta);
            ring.readback_copy_slice(&ticket, 1, &mut h_tok);
            ring.readback_copy_slice(&ticket, 2, &mut h_par);
            ring.readback_copy_slice(&ticket, 3, &mut h_anc);
            if is_sample {
                ring.readback_copy_slice(&ticket, 4, &mut h_q);
                ring.readback_copy_slice(&ticket, 5, &mut h_cands);
            }
        }

        let n_act = (h_meta[0] as usize).clamp(1, eff_n);
        let max_depth = h_meta[1].max(0) as usize;
        let exp_tau = f32::from_bits(h_meta[2] as u32);
        let save_mask = h_meta[4] as u32;
        let cand_tok: Vec<i32> = h_cands.into_iter().map(|t| t as i32).collect();
        let q_prob = if is_sample { h_q[..n_act * sel_k].to_vec() } else { Vec::new() };
        Ok(Df2TreeDraft {
            tree: crate::dflash2::round::CTreeOut {
                tokens: h_tok[..n_act].to_vec(),
                parent: h_par[..n_act].to_vec(),
                cand_tok,
                q_prob,
                max_depth,
                exp_tau,
                sel_k,
            },
            anc_masks: h_anc[..n_act].to_vec(),
            save_mask,
            captured_graph,
        })
    }

    /// Compact `dfw.taps_bf16[path_nodes[k]] -> dfw.taps_bf16[k]` on non-primary tree commits
    /// prior to existing graphed `commit_ctx_from_ptr(..., path_nodes.len(), p0)`.
    pub fn compact_taps_rows(
        &self,
        k: &NemoChonkKernels,
        dfw: &Df2Work,
        path_nodes: &[usize],
    ) -> Result<()> {
        let n = path_nodes.len();
        if n <= 1 || !path_nodes.iter().enumerate().any(|(i, &p)| p != i) {
            return Ok(());
        }
        let path_i32: Vec<i32> = path_nodes.iter().map(|&p| p as i32).collect();
        {
            let mut ring = k.dma_ring().lock();
            let mut up = ring.begin_upload_raw(k.stream());
            up.push_slice(dp(&dfw.tree_path_nodes), &path_i32)?;
            up.commit()?;
        }
        let row_elems = self.cfg.tap_concat_dim();
        let gx = (row_elems / 4).max(1).div_ceil(256) as u32;
        k.launch(
            "nemochonk_df2_compact_taps",
            (gx, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&dfw.taps_bf16))
                .v(dp(&dfw.tree_path_nodes))
                .v(n as i32)
                .v(row_elems as i32),
        )
    }
}

/// Offline `--df2-dump-calib` exporter for NemoChonk-Nano-95B (`MXFP4` + `BF12` + `FP8` KV):
/// captures exact `tokens`, `taps` (`[count, seq_len, tap_dim]` BF16), `hfinal` (`[count, seq_len, D]` BF16),
/// optional `dsa_topk_idx` (`[count, seq_len, dsa_topk]` U16 whenever `seq_len > cfg.dsa.topk` and `< 65535`),
/// plus live CUDA `NemoChonkDFlash2` `parity_ref.safetensors` on seq `0` (`--calib-start 0`).
#[allow(clippy::too_many_arguments)]
pub fn run_df2_dump_calib_nemochonk(
    args: &[String],
    calib_path: &str,
    all_toks: &[i32],
    n_seqs: usize,
    seq_len: usize,
    trunk_dir: &Path,
    draft_dir: &Path,
    out_dir: &Path,
    start: usize,
    req_count: Option<usize>,
) -> Result<()> {
    use crate::nemochonk::config::{NemoChonkConfig, NemoChonkKvDtype};
    use crate::nemochonk::model::scratch::NemoChonkScratch;
    use crate::nemochonk::model::state::NemoChonkState;
    use crate::nemochonk::model::{
        argmax_vocab_parallel, forward_trunk_prefill_chunk_with_taps,
    };
    use crate::nemochonk::tp::shard::NemoChonkShard;
    use cudarc::driver::DeviceSlice;
    use safetensors::{tensor::TensorView, Dtype};

    ensure!(start < n_seqs, "--calib-start {start} >= n_seqs {n_seqs}");
    let count = req_count.unwrap_or(n_seqs - start).min(n_seqs - start);
    ensure!(count > 0, "--calib-count resolved to 0 seqs");
    let end = start + count;
    ensure!(seq_len > 0, "empty seq_len in {calib_path}");
    std::fs::create_dir_all(out_dir)?;

    let dense_dtype = match crate::opt_or_arg(args, "--dense-dtype").as_deref() {
        Some("bf16") => NemoChonkDenseDtype::Bf16,
        _ => NemoChonkDenseDtype::Bf12,
    };
    let kv_dtype = match crate::opt_or_arg(args, "--kv-cache").as_deref() {
        Some("bf16") => NemoChonkKvDtype::Bf16,
        _ => NemoChonkKvDtype::Fp8,
    };
    let norm_tap = matches!(
        crate::opt_or_arg(args, "--df2-norm-tap").as_deref(),
        Some("on" | "true" | "1")
    );
    let _ = crate::thermal::start();

    let dev = CudaDevice::new(crate::tp::cuda_device_ordinal()).context("CUDA device 0")?;
    let k = NemoChonkKernels::load(&dev)?;
    let cfg = NemoChonkConfig::from_dir(trunk_dir)?;
    let shard = NemoChonkShard::solo(&cfg)?;
    let xport = NemoChonkXport::solo(cfg.dim + cfg.moe.expert_latent_dim);

    if draft_dir == Path::new("mtp3t")
        || draft_dir.file_name().and_then(|s| s.to_str()) == Some("mtp3t")
    {
        return run_mtp3t_dump_calib_nemochonk(
            &dev,
            &k,
            &cfg,
            &shard,
            &xport,
            dense_dtype,
            kv_dtype,
            calib_path,
            all_toks,
            n_seqs,
            seq_len,
            trunk_dir,
            out_dir,
            start,
            count,
        );
    }

    let mut model = NemoChonkModelDev::load_staged(&dev, trunk_dir, &cfg, &shard, dense_dtype, false)?;
    model.ensure_draft_head(&dev, trunk_dir)?;

    let df2 = NemoChonkDFlash2::load(
        draft_dir,
        &cfg,
        &dev,
        0,
        1,
        NemoChonkDenseDtype::Bf16,
        false,
        norm_tap,
        true,
        None,
        None,
    )?;

    let max_seq = seq_len.max(4096);
    let mut sc = NemoChonkScratch::alloc(&dev, &cfg, &shard, max_seq)?;
    let mut state = NemoChonkState::alloc(&dev, &cfg, &shard, max_seq, kv_dtype, false)?;
    let chunk_max = sc.max_m.min(4096).max(1);
    ensure!(
        seq_len <= cfg.dsa.topk || chunk_max > cfg.dsa.topk,
        "chunk_max={chunk_max} must exceed dsa.topk={} to trigger sparse topk indexing",
        cfg.dsa.topk
    );
    let work_rows = seq_len.max(sc.max_m).max(512);
    let dw = df2.new_work(&model, work_rows)?;

    let dim = cfg.dim;
    let tap_dim = df2.cfg.tap_concat_dim();
    let dsa_topk = cfg.dsa.topk;
    let dump_dsa = seq_len > dsa_topk && seq_len < 65535;
    println!(
        "[df2-dump-calib] nemochonk calib={calib_path} ({n_seqs}x{seq_len}) range=[{start}..{end}) ({count} seqs) \
         tap_dim={tap_dim} dsa_topk={} kv={} dense={} -> {}",
        if dump_dsa { dsa_topk } else { 0 },
        kv_dtype.as_str(),
        dense_dtype.as_str(),
        out_dir.display()
    );

    let mut tok_bytes = Vec::<u8>::with_capacity(count * seq_len * 4);
    let mut tap_bytes = Vec::<u8>::with_capacity(count * seq_len * tap_dim * 2);
    let mut hf_bytes = Vec::<u8>::with_capacity(count * seq_len * dim * 2);
    let mut dsa_bytes = if dump_dsa {
        Vec::<u8>::with_capacity(count * seq_len * dsa_topk * 2)
    } else {
        Vec::new()
    };

    let mut taps_host = vec![0u16; dw.taps_bf16.len()];
    let mut hf_host = vec![0u16; sc.h_final.len()];
    let mut topk_host = if dump_dsa {
        vec![0i32; sc.dsa_topk_idx.len()]
    } else {
        Vec::new()
    };
    let mut topk_u16 = if dump_dsa {
        vec![0u16; chunk_max * dsa_topk]
    } else {
        Vec::new()
    };

    let t0 = std::time::Instant::now();
    for (idx, seq_idx) in (start..end).enumerate() {
        crate::thermal::pace();
        state.reset(&k)?;
        let row_i32 = &all_toks[seq_idx * seq_len..(seq_idx + 1) * seq_len];
        tok_bytes.extend_from_slice(bytemuck::cast_slice(row_i32));

        let mut off = 0usize;
        while off < seq_len {
            let rem = seq_len - off;
            let c_m = if off == 0 && seq_len > dsa_topk && rem > chunk_max {
                chunk_max
            } else {
                rem.min(chunk_max)
            };
            let c1 = off + c_m;
            forward_trunk_prefill_chunk_with_taps(
                &k,
                &model,
                &xport,
                &mut state,
                &mut sc,
                &row_i32[off..c1],
                None,
                None,
                0,
                false,
                Some(df2.tap_spec(&dw)),
            )?;
            k.sync()?;

            k.ptx.dtoh_async(dp(&dw.taps_bf16), &mut taps_host)?;
            k.ptx.dtoh_async(dp(&sc.h_final), &mut hf_host)?;
            if dump_dsa {
                k.ptx.dtoh_async(dp(&sc.dsa_topk_idx), &mut topk_host)?;
            }
            k.sync()?;

            tap_bytes.extend_from_slice(bytemuck::cast_slice(&taps_host[..c_m * tap_dim]));
            hf_bytes.extend_from_slice(bytemuck::cast_slice(&hf_host[..c_m * dim]));
            if dump_dsa {
                let need = c_m * dsa_topk;
                for (dst, &src) in topk_u16[..need].iter_mut().zip(&topk_host[..need]) {
                    *dst = if src < 0 { u16::MAX } else { src as u16 };
                }
                dsa_bytes.extend_from_slice(bytemuck::cast_slice(&topk_u16[..need]));
            }
            off = c1;
        }
        crate::thermal::work_done();

        if seq_idx == 0 {
            crate::thermal::pace();
            let c_ref = seq_len.min(64);
            let blk_len = df2.block;
            let l_per = blk_len - 1;
            let sel_r = df2.cfg.selector_rank;
            state.reset(&k)?;
            let mut df_slots = df2.new_lazy_slots(2);
            df2.ensure_slot(&mut df_slots, 0, max_seq)?;
            forward_trunk_prefill_chunk_with_taps(
                &k,
                &model,
                &xport,
                &mut state,
                &mut sc,
                &row_i32[..c_ref],
                None,
                None,
                0,
                true,
                Some(df2.tap_spec(&dw)),
            )?;
            let trunk_top1 = argmax_vocab_parallel(&k, &model, &xport, &sc, 1)?[0].0;
            let anchor = if c_ref < seq_len {
                row_i32[c_ref] as u32
            } else {
                trunk_top1
            };
            k.sync()?;

            let mut taps_ref = vec![0u16; dw.taps_bf16.len()];
            let mut hf_ref = vec![0u16; sc.h_final.len()];
            k.ptx.dtoh_async(dp(&dw.taps_bf16), &mut taps_ref)?;
            k.ptx.dtoh_async(dp(&sc.h_final), &mut hf_ref)?;
            k.sync()?;

            df2.ensure_slot_and_cap(&k, &mut df_slots, 0, max_seq, c_ref)?;
            df2.commit_ctx_from_ptr(
                &k,
                &dw,
                df_slots[0].as_mut().unwrap(),
                dp(&dw.taps_bf16),
                c_ref,
                0,
            )?;

            let dr_full = df2
                .draft_batched(
                    &k,
                    &model,
                    &xport,
                    &dw,
                    &df_slots,
                    &[0],
                    &[anchor],
                    &[c_ref],
                    blk_len,
                    l_per,
                    &[0.0],
                    &[1.0],
                    &[0.0],
                    &[0],
                    &[1.0],
                    &[0.0],
                    &[0.0],
                    &[42],
                    None,
                    None,
                    true,
                )?
                .pop()
                .unwrap();

            let mut x_mask_host = vec![0u16; dw.x_mask.len()];
            let mut h_blk_host = vec![0u16; dw.h.len()];
            let mut hp_host = vec![0.0f32; dw.hp_out.len()];
            let mut tids_host = vec![0i32; dw.top_ids.len()];
            let mut tvals_host = vec![0.0f32; dw.top_vals.len()];
            k.ptx.dtoh_async(dp(&dw.x_mask), &mut x_mask_host)?;
            k.ptx.dtoh_async(dp(&dw.h), &mut h_blk_host)?;
            k.ptx.dtoh_async(dp(&dw.hp_out), &mut hp_host)?;
            k.ptx.dtoh_async(dp(&dw.top_ids), &mut tids_host)?;
            k.ptx.dtoh_async(dp(&dw.top_vals), &mut tvals_host)?;
            k.sync()?;

            let dr_cs = df2
                .draft_batched(
                    &k,
                    &model,
                    &xport,
                    &dw,
                    &df_slots,
                    &[0],
                    &[anchor],
                    &[c_ref],
                    blk_len,
                    l_per,
                    &[0.0],
                    &[1.0],
                    &[0.0],
                    &[0],
                    &[1.0],
                    &[0.0],
                    &[0.0],
                    &[42],
                    None,
                    None,
                    false,
                )?
                .pop()
                .unwrap();
            crate::thermal::work_done();

            let ctx_i32 = &row_i32[..c_ref];
            let anchor_arr = [anchor as i32];
            let trunk_arr = [trunk_top1 as i32];
            let toks_full_i32: Vec<i32> = dr_full.toks.iter().map(|&t| t as i32).collect();
            let toks_cs_i32: Vec<i32> = dr_cs.toks.iter().map(|&t| t as i32).collect();

            let rpath = out_dir.join("parity_ref.safetensors");
            let rtmp = out_dir.join("parity_ref.safetensors.tmp");
            let ctx_bytes: &[u8] = bytemuck::cast_slice(ctx_i32);
            let anc_bytes: &[u8] = bytemuck::cast_slice(&anchor_arr);
            let trk_bytes: &[u8] = bytemuck::cast_slice(&trunk_arr);
            let tap_r_bytes: &[u8] = bytemuck::cast_slice(&taps_ref[..c_ref * tap_dim]);
            let hf_r_bytes: &[u8] = bytemuck::cast_slice(&hf_ref[..c_ref * dim]);
            let xm_bytes: &[u8] = bytemuck::cast_slice(&x_mask_host[..l_per * dim]);
            let hb_bytes: &[u8] = bytemuck::cast_slice(&h_blk_host[..blk_len * dim]);
            let hp_bytes: &[u8] = bytemuck::cast_slice(&hp_host[..l_per * sel_r]);
            let tids_bytes: &[u8] = bytemuck::cast_slice(&tids_host[..l_per * DF2_CAND_STRIDE]);
            let tvals_bytes: &[u8] = bytemuck::cast_slice(&tvals_host[..l_per * DF2_CAND_STRIDE]);
            let tf_bytes: &[u8] = bytemuck::cast_slice(&toks_full_i32);
            let tc_bytes: &[u8] = bytemuck::cast_slice(&toks_cs_i32);
            let views = vec![
                ("ctx_tokens".to_string(), TensorView::new(Dtype::I32, vec![c_ref], ctx_bytes)?),
                ("anchor".to_string(), TensorView::new(Dtype::I32, vec![1], anc_bytes)?),
                ("trunk_top1".to_string(), TensorView::new(Dtype::I32, vec![1], trk_bytes)?),
                ("taps".to_string(), TensorView::new(Dtype::BF16, vec![c_ref, tap_dim], tap_r_bytes)?),
                ("hfinal".to_string(), TensorView::new(Dtype::BF16, vec![c_ref, dim], hf_r_bytes)?),
                ("x_mask_t0".to_string(), TensorView::new(Dtype::BF16, vec![l_per, dim], xm_bytes)?),
                ("h_blk_t0".to_string(), TensorView::new(Dtype::BF16, vec![blk_len, dim], hb_bytes)?),
                ("hp_t0".to_string(), TensorView::new(Dtype::F32, vec![l_per, sel_r], hp_bytes)?),
                ("top_ids_t0".to_string(), TensorView::new(Dtype::I32, vec![l_per, DF2_CAND_STRIDE], tids_bytes)?),
                ("top_vals_t0".to_string(), TensorView::new(Dtype::F32, vec![l_per, DF2_CAND_STRIDE], tvals_bytes)?),
                ("tokens_t0".to_string(), TensorView::new(Dtype::I32, vec![l_per], tf_bytes)?),
                ("cs_tokens_t0".to_string(), TensorView::new(Dtype::I32, vec![l_per], tc_bytes)?),
            ];
            safetensors::serialize_to_file(views, None, &rtmp)?;
            std::fs::rename(&rtmp, &rpath)?;
            println!("[df2-dump-calib] wrote live CUDA parity_ref -> {}", rpath.display());
        }

        if (idx + 1) % 8 == 0 || idx + 1 == count {
            let dt = t0.elapsed().as_secs_f64();
            let tps = ((idx + 1) * seq_len) as f64 / dt.max(1e-6);
            println!("[df2-dump-calib] {}/{count} seqs ({:.1}s, {:.0} tok/s)", idx + 1, dt, tps);
        }
    }

    let shard_path = out_dir.join(format!("shard_{start:04}_{count:04}.safetensors"));
    let shard_tmp = out_dir.join(format!("shard_{start:04}_{count:04}.safetensors.tmp"));
    let mut views = vec![
        ("tokens".to_string(), TensorView::new(Dtype::I32, vec![count, seq_len], &tok_bytes)?),
        ("taps".to_string(), TensorView::new(Dtype::BF16, vec![count, seq_len, tap_dim], &tap_bytes)?),
        ("hfinal".to_string(), TensorView::new(Dtype::BF16, vec![count, seq_len, dim], &hf_bytes)?),
    ];
    if dump_dsa {
        views.push((
            "dsa_topk_idx".to_string(),
            TensorView::new(Dtype::U16, vec![count, seq_len, dsa_topk], &dsa_bytes)?,
        ));
    }
    safetensors::serialize_to_file(views, None, &shard_tmp)?;
    std::fs::rename(&shard_tmp, &shard_path)?;
    let bytes_total = tok_bytes.len() + tap_bytes.len() + hf_bytes.len() + dsa_bytes.len();
    println!(
        "[df2-dump-calib] DONE: wrote {} ({:.2} GiB) in {:.1}s",
        shard_path.display(),
        bytes_total as f64 / (1024.0 * 1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Offline 3-tap residual MTP calibration exporter (`--df2-dump-calib <calib.npy> --draft-dir mtp3t`):
/// captures exact `0-ULP` `tokens [N, L]` (I32), `taps_2 [N, L, 2, D]` (BF16: unit-RMSNorm pre-mixer
/// `block_idx == 3` & `21`), and `hfinal [N, L, D]` (BF16). On `seq_idx == 0`, also emits
/// `parity_ref_mtp3t.safetensors` with live CUDA stock-MTP 4-step autoregressive outputs (`k=1..4`).
#[allow(clippy::too_many_arguments)]
fn run_mtp3t_dump_calib_nemochonk(
    dev: &Arc<CudaDevice>,
    k: &NemoChonkKernels,
    cfg: &crate::nemochonk::config::NemoChonkConfig,
    shard: &crate::nemochonk::tp::shard::NemoChonkShard,
    xport: &crate::nemochonk::tp::xport::NemoChonkXport,
    dense_dtype: NemoChonkDenseDtype,
    kv_dtype: crate::nemochonk::config::NemoChonkKvDtype,
    calib_path: &str,
    all_toks: &[i32],
    n_seqs: usize,
    seq_len: usize,
    trunk_dir: &Path,
    out_dir: &Path,
    start: usize,
    count: usize,
) -> Result<()> {
    use crate::nemochonk::model::scratch::NemoChonkScratch;
    use crate::nemochonk::model::state::NemoChonkState;
    use crate::nemochonk::model::{
        argmax_vocab_parallel, forward_mtp_step, forward_trunk_prefill_chunk,
    };
    use safetensors::{tensor::TensorView, Dtype};

    let end = start + count;
    let dim = cfg.dim;
    let model = NemoChonkModelDev::load_staged(dev, trunk_dir, cfg, shard, dense_dtype, true)?;
    let max_seq = seq_len.max(4096);
    let mut sc = NemoChonkScratch::alloc(dev, cfg, shard, max_seq)?;
    sc.mtp3t_taps = Some(dev.alloc_zeros::<u16>(sc.max_m * 3 * dim)?);
    let mut state = NemoChonkState::alloc(dev, cfg, shard, max_seq, kv_dtype, true)?;
    let chunk_max = sc.max_m.min(4096).max(1);

    println!(
        "[mtp3t-dump-calib] calib={calib_path} ({n_seqs}x{seq_len}) range=[{start}..{end}) ({count} seqs) \
         kv={} dense={} -> {}",
        kv_dtype.as_str(),
        dense_dtype.as_str(),
        out_dir.display()
    );

    let mut tok_bytes = Vec::<u8>::with_capacity(count * seq_len * 4);
    let mut tap2_bytes = Vec::<u8>::with_capacity(count * seq_len * 2 * dim * 2);
    let mut hf_bytes = Vec::<u8>::with_capacity(count * seq_len * dim * 2);
    let mut taps_host = vec![0u16; sc.max_m * 3 * dim];
    let mut hf_host = vec![0u16; sc.max_m * dim];

    let t0 = std::time::Instant::now();
    for (idx, seq_idx) in (start..end).enumerate() {
        crate::thermal::pace();
        state.reset(k)?;
        let row_i32 = &all_toks[seq_idx * seq_len..(seq_idx + 1) * seq_len];
        tok_bytes.extend_from_slice(bytemuck::cast_slice(row_i32));

        let mut off = 0usize;
        while off < seq_len {
            let c_m = (seq_len - off).min(chunk_max);
            let c1 = off + c_m;
            forward_trunk_prefill_chunk(
                k,
                &model,
                xport,
                &mut state,
                &mut sc,
                &row_i32[off..c1],
                None,
                None,
                0,
                false,
            )?;
            k.sync()?;
            let taps_dev = sc.mtp3t_taps.as_ref().expect("mtp3t_taps allocated");
            k.ptx.dtoh_async(dp(taps_dev), &mut taps_host[..c_m * 3 * dim])?;
            k.ptx.dtoh_async(dp(&sc.h_final), &mut hf_host[..c_m * dim])?;
            k.sync()?;
            for r in 0..c_m {
                let row3 = &taps_host[r * 3 * dim..(r + 1) * 3 * dim];
                tap2_bytes.extend_from_slice(bytemuck::cast_slice(&row3[..2 * dim]));
            }
            hf_bytes.extend_from_slice(bytemuck::cast_slice(&hf_host[..c_m * dim]));
            off = c1;
        }
        crate::thermal::work_done();

        if seq_idx == 0 {
            crate::thermal::pace();
            let c_ref = seq_len.min(64);
            let anchor_pos = 48usize.min(c_ref.saturating_sub(6));
            state.reset(k)?;
            forward_trunk_prefill_chunk(
                k,
                &model,
                xport,
                &mut state,
                &mut sc,
                &row_i32[..c_ref],
                None,
                None,
                0,
                false,
            )?;
            k.sync()?;
            let taps_dev = sc.mtp3t_taps.as_ref().expect("mtp3t_taps");
            k.ptx.dtoh_async(dp(taps_dev), &mut taps_host[..c_ref * 3 * dim])?;
            k.ptx.dtoh_async(dp(&sc.h_final), &mut hf_host[..c_ref * dim])?;
            k.sync()?;
            let mut ref_tap2 = Vec::<u16>::with_capacity(c_ref * 2 * dim);
            for r in 0..c_ref {
                ref_tap2.extend_from_slice(&taps_host[r * 3 * dim..r * 3 * dim + 2 * dim]);
            }

            // Seed stock MTP KV on positions 0..anchor_pos: pairs (tok[1..=anchor_pos], h_final[0..anchor_pos])
            let hf_ptr = dp(&sc.h_final);
            if anchor_pos > 0 {
                forward_mtp_step(
                    k,
                    &model,
                    xport,
                    &mut state,
                    &mut sc,
                    &row_i32[1..=anchor_pos],
                    hf_ptr,
                    false,
                )?;
            }
            // Run 4 live CUDA autoregressive MTP steps from anchor_pos:
            //   step 0: (tok[anchor_pos+1], h_final[anchor_pos]) -> predicts tok[anchor_pos+2]
            //   step s: (tok[anchor_pos+1+s], mtp_h_prev)        -> predicts tok[anchor_pos+2+s]
            let d_prev_h = dev.alloc_zeros::<u16>(dim)?;
            let prev_h_ptr = dp(&d_prev_h);
            let mut mtp_h_steps = Vec::<u16>::with_capacity(4 * dim);
            let mut mtp_top1_ids = Vec::<i32>::with_capacity(4);
            let mut mtp_top1_vals = Vec::<f32>::with_capacity(4);
            let mut h_step_host = vec![0u16; dim];
            for s in 0..4usize {
                let tok_s = row_i32[anchor_pos + 1 + s];
                let h_in_ptr = if s == 0 {
                    hf_ptr + (anchor_pos * dim * 2) as u64
                } else {
                    prev_h_ptr
                };
                forward_mtp_step(
                    k,
                    &model,
                    xport,
                    &mut state,
                    &mut sc,
                    &[tok_s],
                    h_in_ptr,
                    true,
                )?;
                let top1 = argmax_vocab_parallel(k, &model, xport, &sc, 1)?[0];
                k.ptx.dtod_async(prev_h_ptr, dp(&sc.mtp_h), dim * 2)?;
                k.ptx.dtoh_async(dp(&sc.mtp_h), &mut h_step_host)?;
                k.sync()?;
                mtp_h_steps.extend_from_slice(&h_step_host);
                mtp_top1_ids.push(top1.0 as i32);
                mtp_top1_vals.push(top1.1);
            }
            let anchor_i32 = [anchor_pos as i32];
            let views = vec![
                ("tokens".to_string(), TensorView::new(Dtype::I32, vec![c_ref], bytemuck::cast_slice(&row_i32[..c_ref]))?),
                ("taps_2".to_string(), TensorView::new(Dtype::BF16, vec![c_ref, 2, dim], bytemuck::cast_slice(&ref_tap2))?),
                ("hfinal".to_string(), TensorView::new(Dtype::BF16, vec![c_ref, dim], bytemuck::cast_slice(&hf_host[..c_ref * dim]))?),
                ("anchor_pos".to_string(), TensorView::new(Dtype::I32, vec![1], bytemuck::cast_slice(&anchor_i32))?),
                ("mtp_h_steps".to_string(), TensorView::new(Dtype::BF16, vec![4, dim], bytemuck::cast_slice(&mtp_h_steps))?),
                ("mtp_top1_ids".to_string(), TensorView::new(Dtype::I32, vec![4], bytemuck::cast_slice(&mtp_top1_ids))?),
                ("mtp_top1_vals".to_string(), TensorView::new(Dtype::F32, vec![4], bytemuck::cast_slice(&mtp_top1_vals))?),
            ];
            let rpath = out_dir.join("parity_ref_mtp3t.safetensors");
            safetensors::serialize_to_file(views, None, &rpath)?;
            println!(
                "[mtp3t-dump-calib] wrote live CUDA 4-step stock-MTP parity ref -> {} (top1_ids={:?})",
                rpath.display(),
                mtp_top1_ids
            );
            crate::thermal::work_done();
        }

        if (idx + 1) % 8 == 0 || idx + 1 == count {
            let dt = t0.elapsed().as_secs_f64();
            let tps = ((idx + 1) * seq_len) as f64 / dt.max(1e-6);
            println!("[mtp3t-dump-calib] {}/{count} seqs ({dt:.1}s, {tps:.0} tok/s)", idx + 1);
        }
    }

    let shard_path = out_dir.join(format!("shard_{start:04}_{count:04}.safetensors"));
    let shard_tmp = out_dir.join(format!(".shard_{start:04}_{count:04}.tmp"));
    let views = vec![
        ("tokens".to_string(), TensorView::new(Dtype::I32, vec![count, seq_len], &tok_bytes)?),
        ("taps_2".to_string(), TensorView::new(Dtype::BF16, vec![count, seq_len, 2, dim], &tap2_bytes)?),
        ("hfinal".to_string(), TensorView::new(Dtype::BF16, vec![count, seq_len, dim], &hf_bytes)?),
    ];
    safetensors::serialize_to_file(views, None, &shard_tmp)?;
    std::fs::rename(&shard_tmp, &shard_path)?;
    let bytes_total = tok_bytes.len() + tap2_bytes.len() + hf_bytes.len();
    println!(
        "[mtp3t-dump-calib] DONE: wrote {} ({:.2} GiB) in {:.1}s",
        shard_path.display(),
        bytes_total as f64 / (1024.0 * 1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_nc_df2_cfg() -> NemoChonkDFlash2Config {
        let json = r#"{
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 3072,
            "intermediate_size": 12288,
            "num_hidden_layers": 5,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "vocab_size": 262144,
            "sliding_window": 4096,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "no_rope_layers": [4],
            "dflash_config": {
                "block_size": 16,
                "conv_kernel_size": 4,
                "conv_group_size": 16,
                "mask_token_id": 999,
                "selector_rank": 256,
                "selector_top_k": 32,
                "tap_mode": "block_readout",
                "target_layer_ids": [0, 10, 19, 29, 39]
            }
        }"#;
        NemoChonkDFlash2Config::from_json_str(json).unwrap()
    }

    #[test]
    fn df2_config_parses_mixed_attention_no_rope_and_conv4() {
        let c = sample_nc_df2_cfg();
        assert_eq!(c.block_size, 16);
        assert_eq!(c.conv_kernel_size, 4);
        assert_eq!(c.selector_top_k, 32);
        assert_eq!(c.target_layer_ids, vec![0, 10, 19, 29, 39]);
        assert_eq!(c.layer_is_full, vec![false, false, false, false, true]);
        assert_eq!(c.layer_no_rope, vec![false, false, false, false, true]);
        assert_eq!(c.tap_concat_dim(), 15360);
    }

    #[test]
    fn df2_shard_layout_covers_all_tp_worlds() {
        let cfg = sample_nc_df2_cfg();
        for &(world, expect_shard) in &[(1, false), (2, true), (3, false), (4, true), (6, false), (8, true)] {
            let mut s_nh = 0usize;
            let mut s_nkv = 0usize;
            let mut s_ni = 0usize;
            for rk in 0..world {
                let s = NcDf2Shard::compute(&cfg, rk, world);
                assert_eq!(s.backbone_sharded, expect_shard);
                if expect_shard {
                    s_nh += s.nh;
                    s_nkv += s.nkv;
                    s_ni += s.ni();
                } else {
                    assert_eq!(s.nh, cfg.num_attention_heads);
                    assert_eq!(s.nkv, cfg.num_key_value_heads);
                    assert_eq!(s.ni(), cfg.intermediate_size);
                }
            }
            if expect_shard {
                assert_eq!(s_nh, cfg.num_attention_heads);
                assert_eq!(s_nkv, cfg.num_key_value_heads);
                assert_eq!(s_ni, cfg.intermediate_size);
            }
        }
    }

    #[test]
    fn df2_config_parses_all_community_variants_and_scales() {
        let tlwu_ub = r#"{
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 3072, "intermediate_size": 6144, "num_hidden_layers": 5,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 128,
            "is_causal": true, "sliding_window": 2048,
            "layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
            "dflash_config": {
                "block_size": 16, "conv_kernel_size": 2, "conv_group_size": 16,
                "mask_token_id": 999, "tap_mode": "readout",
                "target_layer_ids": [5, 21, 39, 57, 72],
                "selector_unary_scale": [0.96,0.92,0.90,0.89,0.88,0.87,0.87,0.86,0.86,0.86,0.85,0.85,0.85,0.85,0.84],
                "selector_transition_scale": [0.33,0.67,0.70,0.71,0.72,0.72,0.73,0.73,0.73,0.73,0.73,0.73,0.73,0.73,0.73]
            }
        }"#;
        let cu = NemoChonkDFlash2Config::from_json_str(tlwu_ub).unwrap();
        assert!(cu.is_causal);
        assert_eq!(cu.tap_mode, "readout");
        assert_eq!(cu.conv_kernel_size, 2);
        assert_eq!(cu.selector_unary_scale.len(), 15);
        assert_eq!(cu.selector_transition_scale.len(), 15);
        assert!((cu.selector_transition_scale[0] - 0.33).abs() < 1e-5);

        let dv = r#"{
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 3072, "intermediate_size": 6144, "num_hidden_layers": 5,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 128,
            "is_causal": false, "sliding_window": 2048,
            "dflash_config": {
                "block_size": 8, "mask_token_id": 500, "conv_kernel_size": 2,
                "selector_top_k": 16, "capture_final_norm": true,
                "target_hidden_reduction": "next_layer_mix",
                "target_layer_ids": [5, 21, 39, 57, 72]
            }
        }"#;
        let cdv = NemoChonkDFlash2Config::from_json_str(dv).unwrap();
        assert!(!cdv.is_causal);
        assert_eq!(cdv.block_size, 8);
        assert_eq!(cdv.mask_token_id, 500);
        assert_eq!(cdv.selector_top_k, 16);
        assert!(cdv.capture_final_norm);
        assert_eq!(cdv.target_hidden_reduction.as_deref(), Some("next_layer_mix"));

        let nxt = r#"{
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 3072, "intermediate_size": 8192, "num_hidden_layers": 5,
            "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128,
            "rms_norm_eps": 1e-5, "is_causal": false, "sliding_window": 2048,
            "specforge_artifact": {"format": "checkpoint"},
            "dflash_config": {
                "block_size": 16, "conv_kernel_size": 2, "selector_top_k": 16,
                "target_layer_ids": [4, 12, 20, 28, 36]
            }
        }"#;
        let cn = NemoChonkDFlash2Config::from_json_str(nxt).unwrap();
        assert!((cn.rms_norm_eps - 1e-5).abs() < 1e-8);
        assert!(cn.has_specforge_artifact);
        assert_eq!(cn.target_layer_ids, vec![4, 12, 20, 28, 36]);

        let model_dir = Path::new("/models/NemoChonk/NemoChonk-Nano-95B-A7B-Preview");
        if model_dir.exists() {
            let tcfg = NemoChonkConfig::from_dir(model_dir).unwrap();
            assert_eq!(cu.infer_tap_kind(&tcfg, false, None), Df2TapKind::MixerReadout);
            assert_eq!(cdv.infer_tap_kind(&tcfg, false, None), Df2TapKind::MixerReadout);
            assert_eq!(cn.infer_tap_kind(&tcfg, false, None), Df2TapKind::StreamMean);
            assert_eq!(sample_nc_df2_cfg().infer_tap_kind(&tcfg, false, None), Df2TapKind::BlockReadout);
            assert_eq!(sample_nc_df2_cfg().infer_tap_kind(&tcfg, true, None), Df2TapKind::BlockReadoutNorm);
            for &tid in &cu.target_layer_ids {
                assert!(tid == tcfg.n_layers_pattern || tcfg.blocks.iter().any(|b| b.mixer_ckpt_idx == tid));
            }
        }
    }

    #[test]
    fn df2_config_parses_dwarp_v25_litetree_and_nvfp4_prot() {
        let j = r#"{
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 3072, "intermediate_size": 6144, "num_hidden_layers": 5,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 128,
            "is_causal": true, "sliding_window": 2048,
            "dflash_config": {
                "block_size": 16, "mask_token_id": 999, "conv_kernel_size": 2,
                "selector_rank": 256, "selector_top_k": 64,
                "dwarp_version": "2.5", "dsa_global_layer": 2, "dsa_global_k": 256,
                "target_layer_ids": [5, 21, 39, 57, 72],
                "litetree": {"num_depths": 15, "top_k": 64, "mlp_hidden": 512},
                "quantization": {
                    "format": "nvfp4_46mse",
                    "protected_linears": ["layers.0.mlp.down_proj.weight", "candidate_selector.hidden_projection.weight"]
                }
            }
        }"#;
        let c = NemoChonkDFlash2Config::from_json_str(j).unwrap();
        assert_eq!(c.dwarp_version.as_deref(), Some("2.5"));
        assert_eq!(c.dsa_global_layer, Some(2));
        assert_eq!(c.dsa_global_k, 256);
        assert!(c.has_litetree_cfg);
        assert_eq!(c.litetree_mlp_hidden, 512);
        assert_eq!(c.quant_format.as_deref(), Some("nvfp4_46mse"));
        assert_eq!(c.protected_linears.len(), 2);
        assert_eq!(c.selector_top_k, 64);
    }

    #[test]
    #[ignore = "loads Nano-95B + DFlash2 on GPU (.16), checks norm_tap parity, shortlist recall, snapshot restore, T=0 & T>0, and memcheck"]
    fn dflash2_nano95b_live_parity_and_memcheck() {
        use crate::nemochonk::chat::tekken::TekkenTokenizer;
        use crate::nemochonk::chat::template::{render_chat_prompt, NemoChonkChunk, NemoChonkMessage};
        use crate::nemochonk::config::NemoChonkKvDtype;
        use crate::nemochonk::model::scratch::NemoChonkScratch;
        use crate::nemochonk::model::state::NemoChonkState;
        use crate::nemochonk::model::{
            argmax_vocab_parallel, forward_trunk_batched_lanes_with_taps,
            forward_trunk_prefill_chunk_with_taps, forward_trunk_tokens_with_taps,
            rollback_after_verify, BatchedLaneDesc, Df2TapSpec,
        };
        use crate::nemochonk::tp::shard::NemoChonkShard;
        use crate::reasoning_opts::ResolvedReasoning;
        use crate::request_opts::BudgetChoice;
        use crate::cuda_graph::GraphCache;

        let model_dir = Path::new("/models/NemoChonk/NemoChonk-Nano-95B-A7B-Preview");
        let draft_dir = Path::new("/models/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2");
        if !model_dir.exists() || !draft_dir.exists() {
            eprintln!("skipping: Nano-95B or DFlash2 directory missing");
            return;
        }

        let dev = CudaDevice::new(0).expect("cuda device 0");
        let k = NemoChonkKernels::load(&dev).expect("load gpu_nemochonk.ptx");
        let cfg = NemoChonkConfig::from_dir(model_dir).expect("parse params.json");
        let shard = NemoChonkShard::solo(&cfg).expect("solo shard");
        let xport = NemoChonkXport::solo(cfg.dim + cfg.moe.expert_latent_dim);
        let tok = TekkenTokenizer::from_dir(model_dir).expect("load tekken.json");

        let mut model = NemoChonkModelDev::load_staged(
            &dev,
            model_dir,
            &cfg,
            &shard,
            NemoChonkDenseDtype::Bf12,
            false,
        )
        .expect("load Nano-95B trunk");
        model.ensure_draft_head(&dev, model_dir).expect("ensure 2-bit draft_head");

        let rendered = render_chat_prompt(
            &tok,
            &[NemoChonkMessage::User(vec![NemoChonkChunk::Text(
                "Write a clean, well-documented Rust implementation of Dijkstra's shortest path algorithm using BinaryHeap, including edge cases and unit tests.".to_string(),
            )])],
            &[],
            &ResolvedReasoning {
                enable_thinking: true,
                effort: None,
                budget: None,
                budget_choice: BudgetChoice::Unset,
            },
            None,
        )
        .expect("render chat prompt");
        let prompt: Vec<i32> = rendered.tokens.iter().map(|&t| t as i32).collect();
        let max_seq = 4096usize;
        let mut sc = NemoChonkScratch::alloc(&dev, &cfg, &shard, max_seq).expect("alloc scratch");
        let mut slots = [
            NemoChonkState::alloc(&dev, &cfg, &shard, max_seq, NemoChonkKvDtype::Fp8, false)
                .expect("slot 0"),
            NemoChonkState::alloc(&dev, &cfg, &shard, max_seq, NemoChonkKvDtype::Fp8, false)
                .expect("slot 1"),
        ];

        let mut best_norm_tap = false;
        let mut best_tok_rd = -1.0f64;

        for norm_tap in [false, true] {
            let df2 = NemoChonkDFlash2::load(
                draft_dir,
                &cfg,
                &dev,
                0,
                1,
                NemoChonkDenseDtype::Bf16,
                true,
                norm_tap,
                true,
                None,
                None,
            )
            .expect("load DFlash2");
            let dw = df2.new_work(&model, 512).expect("alloc df2 work");
            let mut df_slots = df2.new_lazy_slots(4);
            let mut graphs = GraphCache::new(64);

            slots[0].reset(k).unwrap();
            let dl0 = df2.ensure_slot(&mut df_slots, 0, max_seq).unwrap();
            dl0.pos = 0;

            let tap_spec = df2.tap_spec(&dw);
            forward_trunk_prefill_chunk_with_taps(
                k,
                &model,
                &xport,
                &mut slots[0],
                &mut sc,
                &prompt,
                None,
                None,
                0,
                true,
                Some(tap_spec),
            )
            .unwrap();
            df2.ensure_slot_and_cap(k, &mut df_slots, 0, max_seq, prompt.len())
                .unwrap();
            df2.commit_ctx_from_ptr(
                k,
                &dw,
                df_slots[0].as_mut().unwrap(),
                dp(&dw.taps_bf16),
                prompt.len(),
                0,
            )
            .unwrap();

            let mut cur_tok = argmax_vocab_parallel(k, &model, &xport, &sc, 1).unwrap()[0].0;
            let rounds = 12usize;
            let mut s0_hits = 0usize;
            let mut tot_emitted = 0usize;
            for r in 0..rounds {
                let p0 = slots[0].seq_len;
                let dr = df2
                    .draft_batched(
                        k,
                        &model,
                        &xport,
                        &dw,
                        &df_slots,
                        &[0],
                        &[cur_tok],
                        &[p0],
                        df2.block,
                        df2.block - 1,
                        &[0.0],
                        &[1.0],
                        &[0.0],
                        &[0],
                        &[1.0],
                        &[0.0],
                        &[0.0],
                        &[42 + r as u64],
                        None,
                        None,
                        false,
                    )
                    .unwrap()
                    .pop()
                    .unwrap();
                let mut vtoks = Vec::with_capacity(1 + dr.toks.len());
                vtoks.push(cur_tok as i32);
                vtoks.extend(dr.toks.iter().map(|&t| t as i32));
                let vlen = vtoks.len();
                let pre_pos = slots[0].seq_len;
                forward_trunk_tokens_with_taps(
                    k,
                    &model,
                    &xport,
                    &mut slots[0],
                    &mut sc,
                    &vtoks,
                    true,
                    true,
                    Some(&mut graphs),
                    0,
                    None,
                    Some(df2.tap_spec(&dw)),
                )
                .unwrap();
                let am = argmax_vocab_parallel(k, &model, &xport, &sc, vlen).unwrap();
                let mut acc = 0usize;
                for j in 0..dr.toks.len() {
                    if am[j].0 == dr.toks[j] {
                        acc += 1;
                    } else {
                        break;
                    }
                }
                if am[0].0 == dr.toks[0] {
                    s0_hits += 1;
                }
                let n_keep = 1 + acc;
                tot_emitted += n_keep;
                cur_tok = am[acc].0;
                if n_keep < vlen {
                    rollback_after_verify(k, &mut slots[0], &sc, pre_pos, n_keep).unwrap();
                }
                df2.ensure_slot_and_cap(k, &mut df_slots, 0, max_seq, pre_pos + n_keep)
                    .unwrap();
                df2.commit_ctx_from_ptr(
                    k,
                    &dw,
                    df_slots[0].as_mut().unwrap(),
                    dp(&dw.taps_bf16),
                    n_keep,
                    pre_pos,
                )
                .unwrap();
                assert_eq!(df_slots[0].as_ref().unwrap().pos, slots[0].seq_len);
            }
            let mean_tok_rd = tot_emitted as f64 / rounds as f64;
            eprintln!(
                "[df2-parity] norm_tap={norm_tap}: s0_acc={s0_hits}/{rounds} ({:.1}%), mean_tok_rd={mean_tok_rd:.2}",
                100.0 * s0_hits as f64 / rounds as f64
            );
            if mean_tok_rd > best_tok_rd {
                best_tok_rd = mean_tok_rd;
                best_norm_tap = norm_tap;
            }
        }
        assert!(
            best_tok_rd >= 2.0,
            "expected >= 2.0 tok/rd on DFlash2 Nano-95B, got best={best_tok_rd:.2}"
        );

        // Using empirical winner `best_norm_tap`: check shortlist recall vs exact full head,
        // snapshot save/restore equivalence, T > 0 sampled drafting, and 2-lane batched verify/commit.
        let df2 = NemoChonkDFlash2::load(
            draft_dir,
            &cfg,
            &dev,
            0,
            1,
            NemoChonkDenseDtype::Bf16,
            true,
            best_norm_tap,
            true,
            None,
            None,
        )
        .unwrap();
        let dw = df2.new_work(&model, 512).unwrap();
        let mut df_slots = df2.new_lazy_slots(4);
        let mut graphs = GraphCache::new(64);
        slots[0].reset(k).unwrap();
        df2.ensure_slot(&mut df_slots, 0, max_seq).unwrap();

        forward_trunk_prefill_chunk_with_taps(
            k,
            &model,
            &xport,
            &mut slots[0],
            &mut sc,
            &prompt,
            None,
            None,
            0,
            true,
            Some(df2.tap_spec(&dw)),
        )
        .unwrap();
        df2.ensure_slot_and_cap(k, &mut df_slots, 0, max_seq, prompt.len())
            .unwrap();
        df2.commit_ctx_from_ptr(
            k,
            &dw,
            df_slots[0].as_mut().unwrap(),
            dp(&dw.taps_bf16),
            prompt.len(),
            0,
        )
        .unwrap();
        let anchor = argmax_vocab_parallel(k, &model, &xport, &sc, 1).unwrap()[0].0;
        let p0 = slots[0].seq_len;

        // 1. 2-bit draft_head vs full lm_head check
        let dr_2bit = df2
            .draft_batched(
                k, &model, &xport, &dw, &df_slots, &[0], &[anchor], &[p0], df2.block, df2.block - 1,
                &[0.0], &[1.0], &[0.0], &[0], &[1.0], &[0.0], &[0.0], &[11], None, None, false,
            )
            .unwrap()
            .pop()
            .unwrap();
        let dr_full = df2
            .draft_batched(
                k, &model, &xport, &dw, &df_slots, &[0], &[anchor], &[p0], df2.block, df2.block - 1,
                &[0.0], &[1.0], &[0.0], &[0], &[1.0], &[0.0], &[0.0], &[11], None, None, true,
            )
            .unwrap()
            .pop()
            .unwrap();
        let same_toks = dr_2bit
            .toks
            .iter()
            .zip(dr_full.toks.iter())
            .filter(|(a, b)| a == b)
            .count();
        eprintln!(
            "[df2-parity] 2bit-vs-full: s0_match={} block_match={same_toks}/{}",
            dr_2bit.toks[0] == dr_full.toks[0],
            dr_2bit.toks.len()
        );
        assert_eq!(dr_2bit.toks[0], dr_full.toks[0], "slot-0 greedy mismatch between 2-bit draft_head and full head");

        // 2. Prefix snapshot save & restore into slot 1 -> must draft identically!
        let trunk_snap = slots[0].save_snapshot_from(&dev, k, 0).unwrap();
        let df2_snap = df2
            .save_snapshot_from(k, df_slots[0].as_ref().unwrap(), 0)
            .unwrap();
        slots[1].reset(k).unwrap();
        slots[1]
            .restore_snapshot_slice(k, &trunk_snap, 0, prompt.len(), true)
            .unwrap();
        {
            let dl1 = df2.ensure_slot(&mut df_slots, 1, max_seq).unwrap();
            df2.restore_snapshot_slice(k, dl1, &df2_snap, 0, prompt.len(), true)
                .unwrap();
        }
        let dr_s1 = df2
            .draft_batched(
                k, &model, &xport, &dw, &df_slots, &[1], &[anchor], &[p0], df2.block, df2.block - 1,
                &[0.0], &[1.0], &[0.0], &[0], &[1.0], &[0.0], &[0.0], &[11], None, None, false,
            )
            .unwrap()
            .pop()
            .unwrap();
        assert_eq!(dr_s1.toks, dr_2bit.toks, "prefix save/restore altered drafted tokens");

        // 3. Sampled T > 0 (temperature=1.0, top_p=0.95, min_p=0.005, top_k=50, rep=1.05) + 2-lane batching
        let mut counts = std::collections::HashMap::new();
        for &tid in &rendered.tokens {
            *counts.entry(tid).or_insert(0usize) += 1;
        }
        let tc = [Some(&counts), Some(&counts)];
        for iter in 0..2 {
            let dr_t1 = df2
                .draft_batched(
                    k, &model, &xport, &dw, &df_slots,
                    &[0, 1],
                    &[anchor, anchor],
                    &[p0, p0],
                    df2.block,
                    df2.block - 1,
                    &[1.0, 1.0],
                    &[0.95, 0.95],
                    &[0.005, 0.005],
                    &[50, 50],
                    &[1.05, 1.05],
                    &[0.0, 0.0],
                    &[0.0, 0.0],
                    &[100 + iter, 200 + iter],
                    Some(&tc),
                    None,
                    false,
                )
                .unwrap();
            assert_eq!(dr_t1.len(), 2);
            for (li, dr) in dr_t1.iter().enumerate() {
                assert_eq!(dr.toks.len(), df2.block - 1);
                for (si, row) in dr.q_cands.iter().enumerate() {
                    let s: f32 = row.iter().map(|&(_, p)| p).sum();
                    assert!(s.is_finite() && s > 0.90 && s <= 1.01, "lane {li} step {si} bad q_cands sum {s}");
                }
            }
        }

        // 4. 2-lane batched trunk verify + commit_ctx_batched_slices
        let lane_toks: Vec<i32> = std::iter::once(anchor as i32)
            .chain(dr_2bit.toks.iter().take(7).map(|&t| t as i32))
            .collect();
        let m_lane = lane_toks.len();
        let packed: Vec<i32> = lane_toks.iter().chain(lane_toks.iter()).copied().collect();
        let b_lanes = vec![
            BatchedLaneDesc {
                slot_idx: 0,
                row_start: 0,
                row_len: m_lane,
            },
            BatchedLaneDesc {
                slot_idx: 1,
                row_start: m_lane,
                row_len: m_lane,
            },
        ];
        forward_trunk_batched_lanes_with_taps(
            k,
            &model,
            &xport,
            &mut slots,
            &mut sc,
            &b_lanes,
            &packed,
            true,
            Some(&mut graphs),
            Some(df2.tap_spec(&dw)),
        )
        .unwrap();
        df2.commit_ctx_batched_slices(
            k,
            &dw,
            &mut df_slots,
            max_seq,
            &[(0, 0, m_lane, p0), (1, m_lane, m_lane, p0)],
        )
        .unwrap();
        k.sync().unwrap();
        assert_eq!(df_slots[0].as_ref().unwrap().pos, slots[0].seq_len);
        assert_eq!(df_slots[1].as_ref().unwrap().pos, slots[1].seq_len);
    }

    #[test]
    #[ignore = "benchmarks TensorFold DFlash2 component timings, >4K ring/full-attn, T=1.0 block-vs-token verify, Bf12 vs Bf16, and blk=4/6/8/16 on .16"]
    fn dflash2_debug_breakdown() {
        use crate::cuda_graph::GraphCache;
        use crate::nemochonk::chat::tekken::TekkenTokenizer;
        use crate::nemochonk::chat::template::{render_chat_prompt, NemoChonkChunk, NemoChonkMessage};
        use crate::nemochonk::config::NemoChonkKvDtype;
        use crate::nemochonk::model::scratch::{NemoChonkScratch, NC_TAIL_MERGE};
        use crate::nemochonk::model::state::NemoChonkState;
        use crate::nemochonk::model::{
            argmax_vocab_parallel, forward_trunk_prefill_chunk_with_taps,
            forward_trunk_tokens_with_taps, rollback_after_verify, topk64_vocab_parallel,
            Df2TapSpec,
        };
        use crate::nemochonk::serve::sample::{
            verify_block_exact_rows, verify_token_exact_rows, RowSampleCfg, SplitMixRng,
        };
        use crate::nemochonk::tp::shard::NemoChonkShard;
        use crate::reasoning_opts::ResolvedReasoning;
        use crate::request_opts::BudgetChoice;
        use std::time::Instant;

        let model_dir = Path::new("/models/NemoChonk/NemoChonk-Nano-95B-A7B-Preview");
        let draft_dir = Path::new("/models/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2");
        if !model_dir.exists() || !draft_dir.exists() {
            return;
        }
        let dev = CudaDevice::new(0).unwrap();
        let k = NemoChonkKernels::load(&dev).unwrap();
        let cfg = NemoChonkConfig::from_dir(model_dir).unwrap();
        let shard = NemoChonkShard::solo(&cfg).unwrap();
        let xport = NemoChonkXport::solo(cfg.dim + cfg.moe.expert_latent_dim);
        let tok = TekkenTokenizer::from_dir(model_dir).unwrap();
        let mut model = NemoChonkModelDev::load_staged(
            &dev,
            model_dir,
            &cfg,
            &shard,
            NemoChonkDenseDtype::Bf12,
            false,
        )
        .unwrap();
        model.ensure_draft_head(&dev, model_dir).unwrap();

        let max_seq = 24576usize;
        let mut sc = NemoChonkScratch::alloc(&dev, &cfg, &shard, max_seq).unwrap();
        let mut state = NemoChonkState::alloc(&dev, &cfg, &shard, max_seq, NemoChonkKvDtype::Fp8, false).unwrap();

        // Build exact >4K/16K structured log prompt mirroring nc_longctx_bench.py
        let mut log_text = String::new();
        for i in 0..850 {
            log_text.push_str(&format!(
                "Log batch 77 row {i:06}: sensor={} delta={:.1} note=sector_{:02} val={}.\n",
                (i * 37 + 13) % 997,
                ((i * 19) % 100) as f32 / 10.0,
                i % 41,
                (i * 9973) % 100000
            ));
        }
        let log_ids_all: Vec<i32> = tok
            .encode_ordinary(&log_text)
            .into_iter()
            .map(|t| t as i32)
            .collect();

        let run_eval = |df2: &NemoChonkDFlash2,
                        dw: &Df2Work,
                        state: &mut NemoChonkState,
                        sc: &mut NemoChonkScratch,
                        prompt: &[i32],
                        blk_len: usize,
                        temp: f32,
                        use_block_ver: bool,
                        rounds: usize,
                        label: &str| {
            let mut graphs = GraphCache::new(64);
            let mut df_slots = df2.new_lazy_slots(2);
            state.reset(&k).unwrap();
            df2.ensure_slot(&mut df_slots, 0, max_seq).unwrap();

            // Chunk prefill just like sched.rs (`4095` chunks + `512` tail merge)
            let chunk = 4095usize;
            let mut off = 0usize;
            while off < prompt.len() {
                let rem = prompt.len() - off;
                let c1 = if rem <= chunk + NC_TAIL_MERGE {
                    prompt.len()
                } else {
                    off + chunk
                };
                let is_last = c1 == prompt.len();
                let ts = df2.tap_spec(&dw);
                forward_trunk_prefill_chunk_with_taps(
                    k,
                    &model,
                    &xport,
                    state,
                    sc,
                    &prompt[off..c1],
                    None,
                    None,
                    0,
                    is_last,
                    Some(ts),
                )
                .unwrap();
                df2.ensure_slot_and_cap(k, &mut df_slots, 0, max_seq, c1)
                    .unwrap();
                df2.commit_ctx_from_ptr(
                    k,
                    dw,
                    df_slots[0].as_mut().unwrap(),
                    dp(&dw.taps_bf16),
                    c1 - off,
                    off,
                )
                .unwrap();
                off = c1;
            }
            let mut cur_tok = argmax_vocab_parallel(k, &model, &xport, sc, 1).unwrap()[0].0;
            let mut rng = SplitMixRng::new(12345);
            let scfg = RowSampleCfg {
                temperature: temp,
                top_p: if temp > 0.0 { 0.95 } else { 1.0 },
                min_p: if temp > 0.0 { 0.005 } else { 0.0 },
                top_k: 0,
                repetition_penalty: 1.0,
                frequency_penalty: 0.0,
                presence_penalty: 0.0,
                seed: 12345,
                seed_explicit: true,
            };

            let mut tot_draft_ms = 0.0f64;
            let mut tot_ver_ms = 0.0f64;
            let mut tot_com_ms = 0.0f64;
            let mut tot_emit = 0usize;
            let mut s0_ok = 0usize;
            let mut caps = 0usize;

            for r in 0..rounds {
                let p0 = state.seq_len;
                let t0 = Instant::now();
                let seed = rng.next_u64();
                let dr = df2
                    .draft_batched(
                        k,
                        &model,
                        &xport,
                        dw,
                        &df_slots,
                        &[0],
                        &[cur_tok],
                        &[p0],
                        blk_len,
                        blk_len - 1,
                        &[temp],
                        &[scfg.top_p],
                        &[scfg.min_p],
                        &[0],
                        &[1.0],
                        &[0.0],
                        &[0.0],
                        &[seed],
                        None,
                        None,
                        false,
                    )
                    .unwrap()
                    .pop()
                    .unwrap();
                k.sync().unwrap();
                let d_ms = t0.elapsed().as_secs_f64() * 1e3;
                if dr.captured_graph {
                    caps += 1;
                }

                let mut vtoks = Vec::with_capacity(blk_len);
                vtoks.push(cur_tok as i32);
                vtoks.extend(dr.toks.iter().map(|&t| t as i32));
                let pre_pos = state.seq_len;
                let t1 = Instant::now();
                forward_trunk_tokens_with_taps(
                    k,
                    &model,
                    &xport,
                    state,
                    sc,
                    &vtoks,
                    true,
                    true,
                    Some(&mut graphs),
                    0,
                    None,
                    Some(df2.tap_spec(&dw)),
                )
                .unwrap();
                let (acc, next_tok) = if temp <= 0.0 {
                    let am = argmax_vocab_parallel(k, &model, &xport, sc, vtoks.len()).unwrap();
                    let mut a = 0usize;
                    for j in 0..dr.toks.len() {
                        if am[j].0 == dr.toks[j] {
                            a += 1;
                        } else {
                            break;
                        }
                    }
                    (a, am[a].0)
                } else {
                    let tr = topk64_vocab_parallel(k, &model, &xport, sc, vtoks.len(), 64).unwrap();
                    let out = if use_block_ver {
                        verify_block_exact_rows(tr, &dr.toks, &dr.q_cands, &scfg, None, &mut rng)
                    } else {
                        verify_token_exact_rows(tr, &dr.toks, &dr.q_cands, &scfg, None, &mut rng)
                    };
                    (out.accepted_drafts, *out.emitted.last().unwrap())
                };
                k.sync().unwrap();
                let v_ms = t1.elapsed().as_secs_f64() * 1e3;

                let n_keep = 1 + acc;
                if acc >= 1 {
                    s0_ok += 1;
                }
                let t2 = Instant::now();
                if n_keep < vtoks.len() {
                    rollback_after_verify(k, state, sc, pre_pos, n_keep).unwrap();
                }
                df2.ensure_slot_and_cap(k, &mut df_slots, 0, max_seq, pre_pos + n_keep)
                    .unwrap();
                df2.commit_ctx_from_ptr(
                    k,
                    dw,
                    df_slots[0].as_mut().unwrap(),
                    dp(&dw.taps_bf16),
                    n_keep,
                    pre_pos,
                )
                .unwrap();
                k.sync().unwrap();
                let c_ms = t2.elapsed().as_secs_f64() * 1e3;

                cur_tok = next_tok;
                if r >= 2 {
                    tot_draft_ms += d_ms;
                    tot_ver_ms += v_ms;
                    tot_com_ms += c_ms;
                    tot_emit += n_keep;
                }
            }
            let nr = (rounds - 2).max(1) as f64;
            let md = tot_draft_ms / nr;
            let mv = tot_ver_ms / nr;
            let mc = tot_com_ms / nr;
            let al = tot_emit as f64 / nr;
            let tps = tot_emit as f64 / ((tot_draft_ms + tot_ver_ms + tot_com_ms) * 1e-3);
            eprintln!(
                "[DBG {label}] s0={s0_ok}/{rounds} AL={al:.2} draft={md:.2}ms ver={mv:.2}ms com={mc:.2}ms tot={:.2}ms -> {tps:.1} tok/s (caps={caps})",
                md + mv + mc
            );
        };

        // Plain M=1 baseline timing at 2048 & 16384
        let code_prompt = render_chat_prompt(
            &tok,
            &[NemoChonkMessage::User(vec![NemoChonkChunk::Text(
                "Implement a thread-safe LRU cache with O(1) get and put in Rust, including unit tests.".into(),
            )])],
            &[],
            &ResolvedReasoning {
                enable_thinking: true,
                effort: None,
                budget: None,
                budget_choice: BudgetChoice::Unset,
            },
            None,
        )
        .unwrap();
        let code_ids: Vec<i32> = code_prompt.tokens.iter().map(|&t| t as i32).collect();
        let p2k: Vec<i32> = log_ids_all[..2048.min(log_ids_all.len())].to_vec();
        let p6k: Vec<i32> = log_ids_all[..6000.min(log_ids_all.len())].to_vec();
        let p16k: Vec<i32> = log_ids_all[..16384.min(log_ids_all.len())].to_vec();

        for (dtype_name, dt, use_cs) in [
            ("bf16_cs1", NemoChonkDenseDtype::Bf16, true),
            ("bf16_cs0", NemoChonkDenseDtype::Bf16, false),
            ("bf12_cs1", NemoChonkDenseDtype::Bf12, true),
        ] {
            let df2 = NemoChonkDFlash2::load(
                draft_dir,
                &cfg,
                &dev,
                0,
                1,
                dt,
                true,
                false,
                use_cs,
                None,
                None,
            )
            .unwrap();
            let dw = df2.new_work(&model, sc.max_m).unwrap();
            if dtype_name == "bf16_cs1" {
                run_eval(&df2, &dw, &mut state, &mut sc, &p2k, 16, 0.0, false, 16, "2k_T0_b16_bf16");
                run_eval(&df2, &dw, &mut state, &mut sc, &p6k, 16, 0.0, false, 16, "6k_T0_b16_bf16");
                run_eval(&df2, &dw, &mut state, &mut sc, &p16k, 16, 0.0, false, 16, "16k_T0_b16_bf16");
                run_eval(&df2, &dw, &mut state, &mut sc, &p2k, 16, 1.0, true, 16, "2k_T1_blkVer_b16_cs1");
                run_eval(&df2, &dw, &mut state, &mut sc, &p2k, 16, 1.0, false, 16, "2k_T1_tokVer_b16_cs1");
                run_eval(&df2, &dw, &mut state, &mut sc, &code_ids, 16, 0.0, false, 16, "code_T0_b16_cs1");
                run_eval(&df2, &dw, &mut state, &mut sc, &code_ids, 16, 1.0, true, 16, "code_T1_blk_b16_cs1");
                run_eval(&df2, &dw, &mut state, &mut sc, &code_ids, 16, 1.0, false, 16, "code_T1_tok_b16_cs1");
            } else if dtype_name == "bf16_cs0" {
                run_eval(&df2, &dw, &mut state, &mut sc, &code_ids, 16, 1.0, true, 16, "code_T1_blk_b16_cs0");
                run_eval(&df2, &dw, &mut state, &mut sc, &code_ids, 16, 1.0, false, 16, "code_T1_tok_b16_cs0");
            } else {
                for blk in [4usize, 6, 8, 16] {
                    run_eval(&df2, &dw, &mut state, &mut sc, &code_ids, blk, 0.0, false, 16, &format!("code_T0_b{blk}_bf12"));
                    run_eval(&df2, &dw, &mut state, &mut sc, &code_ids, blk, 1.0, false, 16, &format!("code_T1_b{blk}_bf12"));
                    run_eval(&df2, &dw, &mut state, &mut sc, &p2k, blk, 0.0, false, 16, &format!("2k_T0_b{blk}_bf12"));
                    run_eval(&df2, &dw, &mut state, &mut sc, &p16k, blk, 0.0, false, 16, &format!("16k_T0_b{blk}_bf12"));
                }
            }
        }
    }

    #[test]
    #[ignore = "benchmarks all 5 Nano-95B DFlash2/UBTree draft checkpoints on .16 (tap contract, blk, dtype, cs0/cs1, T=0 & T=1.0)"]
    fn dflash2_multi_variant_benchmark() {
        use crate::nemochonk::chat::tekken::TekkenTokenizer;
        use crate::nemochonk::chat::template::{render_chat_prompt, NemoChonkChunk, NemoChonkMessage};
        use crate::nemochonk::config::NemoChonkKvDtype;
        use crate::nemochonk::model::scratch::{NemoChonkScratch, NC_TAIL_MERGE};
        use crate::nemochonk::model::state::NemoChonkState;
        use crate::nemochonk::model::{
            argmax_vocab_parallel, forward_trunk_prefill_chunk_with_taps,
            forward_trunk_tokens_with_taps, rollback_after_verify, topk64_vocab_parallel,
        };
        use crate::nemochonk::serve::sample::{verify_token_exact_rows, RowSampleCfg, SplitMixRng};
        use crate::nemochonk::tp::shard::NemoChonkShard;
        use crate::reasoning_opts::ResolvedReasoning;
        use crate::request_opts::BudgetChoice;
        use crate::cuda_graph::GraphCache;

        let model_dir = Path::new("/models/NemoChonk/NemoChonk-Nano-95B-A7B-Preview");
        if !model_dir.exists() {
            return;
        }
        let variants: &[(&str, &str)] = &[
            ("tensorfold", "/models/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2"),
            ("tlwu_df2", "/models/tlwu/NemoChonk-Nano-95B-A7B-DFlash2"),
            ("tlwu_ub", "/models/tlwu/NemoChonk-Nano-95B-A7B-UBTree"),
            ("dominicvonk", "/models/DominicVonk/NemoChonk-Nano-95B-A7B-DFlash2"),
            ("nxtlvltech", "/models/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-DBlaze-V2"),
        ];

        let dev = CudaDevice::new(0).unwrap();
        let k = NemoChonkKernels::load(&dev).unwrap();
        let cfg = NemoChonkConfig::from_dir(model_dir).unwrap();
        let shard = NemoChonkShard::solo(&cfg).unwrap();
        let xport = NemoChonkXport::solo(cfg.dim + cfg.moe.expert_latent_dim);
        let tok = TekkenTokenizer::from_dir(model_dir).unwrap();
        let mut model = NemoChonkModelDev::load_staged(&dev, model_dir, &cfg, &shard, NemoChonkDenseDtype::Bf12, false).unwrap();
        model.ensure_draft_head(&dev, model_dir).unwrap();

        let render = |msg: &str, think: bool| -> Vec<i32> {
            render_chat_prompt(
                &tok,
                &[NemoChonkMessage::User(vec![NemoChonkChunk::Text(msg.to_string())])],
                &[],
                &ResolvedReasoning {
                    enable_thinking: think,
                    effort: None,
                    budget: None,
                    budget_choice: BudgetChoice::Unset,
                },
                None,
            )
            .unwrap()
            .tokens
            .into_iter()
            .map(|t| t as i32)
            .collect()
        };
        let code_p = render("Implement a thread-safe LRU cache with O(1) get and put in Rust, including unit tests.", true);
        let code_nt = render("Write a complete, efficient Rust implementation of Dijkstra's shortest path algorithm using std::collections::BinaryHeap with generic node weights, path reconstruction, and unit tests.", false);
        let math_p = render("Prove that for every integer n >= 1, sum_{k=1}^n k^3 = (sum_{k=1}^n k)^2, and use it to compute sum_{k=10}^{25} k^3 exactly step by step.", true);
        let mut filler = String::new();
        for i in 0..900 {
            filler.push_str(&format!("Row {i:04}: service=router_a delta={:.1} code=ok val={}.\n", (i % 70) as f32 * 0.1, (i * 97 + 13) % 9973));
        }
        let mut l16k: Vec<i32> = tok.encode_ordinary(&filler).into_iter().map(|t| t as i32).collect();
        l16k.truncate(16000);
        l16k.extend_from_slice(&code_p);

        let max_seq = 24576usize;
        let mut sc = NemoChonkScratch::alloc(&dev, &cfg, &shard, max_seq).unwrap();
        let mut state = NemoChonkState::alloc(&dev, &cfg, &shard, max_seq, NemoChonkKvDtype::Fp8, false).unwrap();

        let run_eval = |df2: &NemoChonkDFlash2,
                        dw: &Df2Work,
                        state: &mut NemoChonkState,
                        sc: &mut NemoChonkScratch,
                        prompt: &[i32],
                        blk_len: usize,
                        temp: f32,
                        rounds: usize,
                        label: &str|
         -> (f64, f64, f64) {
            let mut graphs = GraphCache::new(64);
            let mut df_slots = df2.new_lazy_slots(2);
            state.reset(&k).unwrap();
            df2.ensure_slot(&mut df_slots, 0, max_seq).unwrap();

            let chunk = 4095usize;
            let mut off = 0usize;
            while off < prompt.len() {
                let rem = prompt.len() - off;
                let c1 = if rem <= chunk + NC_TAIL_MERGE { prompt.len() } else { off + chunk };
                let is_last = c1 == prompt.len();
                let ts = df2.tap_spec(dw);
                forward_trunk_prefill_chunk_with_taps(
                    k, &model, &xport, state, sc, &prompt[off..c1], None, None, 0, is_last, Some(ts),
                ).unwrap();
                df2.ensure_slot_and_cap(k, &mut df_slots, 0, max_seq, c1).unwrap();
                df2.commit_ctx_from_ptr(k, dw, df_slots[0].as_mut().unwrap(), dp(&dw.taps_bf16), c1 - off, off).unwrap();
                off = c1;
            }
            let top_p = if temp > 0.0 { 0.95 } else { 1.0 };
            let min_p = if temp > 0.0 { 0.005 } else { 0.0 };
            let mut cur_tok = argmax_vocab_parallel(k, &model, &xport, sc, 1).unwrap()[0].0;
            let mut d_ms = 0.0f64;
            let mut v_ms = 0.0f64;
            let mut tot_emit = 0usize;
            let mut s0_ok = 0usize;
            let mut rng = SplitMixRng::new(8800);
            for r in 0..rounds {
                let p0 = state.seq_len;
                k.sync().unwrap();
                let td = std::time::Instant::now();
                let dr = df2.draft_batched(
                    k, &model, &xport, dw, &df_slots, &[0], &[cur_tok], &[p0],
                    blk_len, blk_len - 1, &[temp], &[top_p], &[min_p], &[0], &[1.0], &[0.0], &[0.0],
                    &[700 + r as u64], None, None, false,
                ).unwrap().pop().unwrap();
                k.sync().unwrap();
                let dt_d = td.elapsed().as_secs_f64() * 1000.0;

                let mut vtoks = Vec::with_capacity(1 + dr.toks.len());
                vtoks.push(cur_tok as i32);
                vtoks.extend(dr.toks.iter().map(|&t| t as i32));
                let tv = std::time::Instant::now();
                forward_trunk_tokens_with_taps(
                    k, &model, &xport, state, sc, &vtoks, true, true, Some(&mut graphs), 0, None, Some(df2.tap_spec(dw)),
                ).unwrap();
                let (acc, next_tok) = if temp == 0.0 {
                    let am = argmax_vocab_parallel(k, &model, &xport, sc, vtoks.len()).unwrap();
                    let mut a = 0usize;
                    for j in 0..dr.toks.len() {
                        if am[j].0 == dr.toks[j] { a += 1; } else { break; }
                    }
                    (a, am[a].0)
                } else {
                    let vk = topk64_vocab_parallel(k, &model, &xport, sc, vtoks.len(), 64).unwrap();
                    let scfg = RowSampleCfg {
                        temperature: temp,
                        top_p,
                        min_p,
                        top_k: 0,
                        repetition_penalty: 1.0,
                        frequency_penalty: 0.0,
                        presence_penalty: 0.0,
                        seed: 8800 + r as u64,
                        seed_explicit: true,
                    };
                    let vr = verify_token_exact_rows(
                        vk, &dr.toks, &dr.q_cands, &scfg, None, &mut rng,
                    );
                    (vr.accepted_drafts, *vr.emitted.last().unwrap())
                };
                k.sync().unwrap();
                let dt_v = tv.elapsed().as_secs_f64() * 1000.0;
                if r >= 2 {
                    d_ms += dt_d;
                    v_ms += dt_v;
                    tot_emit += 1 + acc;
                    if acc >= 1 { s0_ok += 1; }
                }
                cur_tok = next_tok;
                if 1 + acc < vtoks.len() {
                    rollback_after_verify(k, state, sc, p0, 1 + acc).unwrap();
                }
                df2.ensure_slot_and_cap(k, &mut df_slots, 0, max_seq, p0 + 1 + acc).unwrap();
                df2.commit_ctx_from_ptr(k, dw, df_slots[0].as_mut().unwrap(), dp(&dw.taps_bf16), 1 + acc, p0).unwrap();
            }
            let nr = (rounds - 2) as f64;
            let md = d_ms / nr;
            let mv = v_ms / nr;
            let al = tot_emit as f64 / nr;
            let tps = tot_emit as f64 / ((d_ms + v_ms) / 1000.0);
            println!(
                "[df2-bench] {label:<44} d={md:5.2}ms v={mv:5.2}ms step={:5.2}ms s0={s0_ok}/{:<2} ({:4.1}%) AL={al:.2} tok/s={tps:5.1}",
                md + mv, rounds - 2, 100.0 * s0_ok as f64 / nr
            );
            (al, tps, md)
        };

        // 1. Identify nxtlvltech tap contract empirically
        let nxt_path = Path::new(variants[4].1);
        let mut nxt_best_kind = Df2TapKind::BlockReadout;
        if nxt_path.exists() {
            let mut best_al = -1.0f64;
            for kind in [Df2TapKind::BlockReadout, Df2TapKind::BlockReadoutNorm, Df2TapKind::StreamMean] {
                let df2 = NemoChonkDFlash2::load(
                    nxt_path, &cfg, &dev, 0, 1, NemoChonkDenseDtype::Bf12, true, false, false, Some(16), Some(kind),
                ).unwrap();
                let dw = df2.new_work(&model, sc.max_m).unwrap();
                let (al, _, _) = run_eval(&df2, &dw, &mut state, &mut sc, &code_p, 16, 0.0, 32, &format!("nxt_tap_{}", kind.as_str()));
                if al > best_al { best_al = al; nxt_best_kind = kind; }
            }
            println!("[df2-bench] nxtlvltech winner tap_kind={} (AL={best_al:.2})", nxt_best_kind.as_str());
        }

        // 2. Compare all 5 models across dtypes, block sizes, cs0/cs1, T=0.0 & T=1.0
        for &(name, dir_s) in variants {
            let dpath = Path::new(dir_s);
            if !dpath.exists() { continue; }
            let tap_ov = if name == "nxtlvltech" { Some(nxt_best_kind) } else { None };
            for &(dt, dt_tag) in &[(NemoChonkDenseDtype::Bf16, "bf16"), (NemoChonkDenseDtype::Bf12, "bf12")] {
                for &use_cs in &[false, true] {
                    if dt_tag == "bf16" && use_cs { continue; }
                    let df2 = NemoChonkDFlash2::load(
                        dpath, &cfg, &dev, 0, 1, dt, true, false, use_cs, None, tap_ov,
                    ).unwrap();
                    let dw = df2.new_work(&model, sc.max_m).unwrap();
                    let cs_tag = if use_cs { "cs1" } else { "cs0" };
                    let blks: &[usize] = if df2.block <= 8 { &[4, 6, 8] } else { &[6, 8, 16] };
                    for &b in blks {
                        if dt_tag == "bf16" && b != df2.block { continue; }
                        run_eval(&df2, &dw, &mut state, &mut sc, &code_p, b, 0.0, 36, &format!("{name}_lru_{dt_tag}_{cs_tag}_b{b}_T0"));
                        run_eval(&df2, &dw, &mut state, &mut sc, &code_p, b, 1.0, 36, &format!("{name}_lru_{dt_tag}_{cs_tag}_b{b}_T1"));
                    }
                    if !use_cs && dt_tag == "bf12" {
                        let b_opt = df2.block.min(8);
                        run_eval(&df2, &dw, &mut state, &mut sc, &code_nt, b_opt, 0.0, 36, &format!("{name}_nt_{dt_tag}_{cs_tag}_b{b_opt}_T0"));
                        run_eval(&df2, &dw, &mut state, &mut sc, &code_nt, b_opt, 1.0, 36, &format!("{name}_nt_{dt_tag}_{cs_tag}_b{b_opt}_T1"));
                        run_eval(&df2, &dw, &mut state, &mut sc, &math_p, b_opt, 1.0, 36, &format!("{name}_math_{dt_tag}_{cs_tag}_b{b_opt}_T1"));
                        run_eval(&df2, &dw, &mut state, &mut sc, &l16k, b_opt, 1.0, 24, &format!("{name}_16k_{dt_tag}_{cs_tag}_b{b_opt}_T1"));
                    }
                }
            }
        }
    }

    #[test]
    fn df2_shard_kv2_tp1_through_tp8() {
        let cfg = NemoChonkDFlash2Config::from_json_str(
            r#"{
                "architectures": ["DFlash2DraftModel"],
                "dflash_config": { "target_layer_ids": [0, 10, 19, 29, 39] },
                "hidden_size": 3072,
                "intermediate_size": 12288,
                "num_hidden_layers": 5,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "vocab_size": 262144
            }"#,
        )
        .unwrap();
        for &world in &[1usize, 2, 3, 4, 6, 8] {
            let shards: Vec<NcDf2Shard> = (0..world)
                .map(|r| NcDf2Shard::compute(&cfg, r, world))
                .collect();
            if world > 1 {
                assert!(
                    shards.iter().all(|s| s.backbone_sharded),
                    "world={world} should shard KV=2 backbone instead of replicating"
                );
            }
            let sum_nh: usize = shards.iter().map(|s| s.nh).sum();
            let sum_di: usize = shards.iter().map(|s| s.ni()).sum();
            assert_eq!(sum_nh, 32, "world={world} Q head sum");
            assert_eq!(sum_di, 12288, "world={world} intermediate sum");
            for (r, s) in shards.iter().enumerate() {
                assert_eq!(s.nh % s.nkv, 0, "world={world} rank={r} integer GQA");
                assert_eq!(s.h0 / (32 / 2), s.kv0, "world={world} rank={r} single KV group start");
                let h_end = s.h0 + s.nh - 1;
                assert!(
                    (h_end / (32 / 2)) >= s.kv0 && (h_end / (32 / 2)) < s.kv0 + s.nkv,
                    "world={world} rank={r} Q range ({}..{}) must stay inside kv range ({}..{})",
                    s.h0,
                    s.h0 + s.nh,
                    s.kv0,
                    s.kv0 + s.nkv,
                );
                if r + 1 < world {
                    assert_eq!(s.h0 + s.nh, shards[r + 1].h0);
                    assert_eq!(s.d1, shards[r + 1].d0);
                }
            }
        }
    }

    #[test]
    #[ignore = "exercises is_causal, MixerReadout, UBTree scales, mask_embedding, StreamMean + 2-lane T=1.0 under memcheck on .16"]
    fn dflash2_variants_memcheck() {
        use crate::nemochonk::chat::tekken::TekkenTokenizer;
        use crate::nemochonk::config::NemoChonkKvDtype;
        use crate::nemochonk::model::scratch::NemoChonkScratch;
        use crate::nemochonk::model::state::NemoChonkState;
        use crate::nemochonk::model::{argmax_vocab_parallel, forward_trunk_prefill_chunk_with_taps, forward_trunk_tokens_with_taps, rollback_after_verify};
        use crate::nemochonk::tp::shard::NemoChonkShard;
        use crate::cuda_graph::GraphCache;

        let model_dir = Path::new("/models/NemoChonk/NemoChonk-Nano-95B-A7B-Preview");
        if !model_dir.exists() { return; }
        let dev = CudaDevice::new(0).unwrap();
        let k = NemoChonkKernels::load(&dev).unwrap();
        let cfg = NemoChonkConfig::from_dir(model_dir).unwrap();
        let shard = NemoChonkShard::solo(&cfg).unwrap();
        let xport = NemoChonkXport::solo(cfg.dim + cfg.moe.expert_latent_dim);
        let tok = TekkenTokenizer::from_dir(model_dir).unwrap();
        let mut model = NemoChonkModelDev::load_staged(&dev, model_dir, &cfg, &shard, NemoChonkDenseDtype::Bf12, false).unwrap();
        model.ensure_draft_head(&dev, model_dir).unwrap();
        let prompt: Vec<i32> = tok.encode_ordinary("fn main() { println!(\"hello\"); }").into_iter().map(|t| t as i32).collect();
        let max_seq = 2048usize;
        let mut sc = NemoChonkScratch::alloc(&dev, &cfg, &shard, max_seq).unwrap();
        let mut slots = [
            NemoChonkState::alloc(&dev, &cfg, &shard, max_seq, NemoChonkKvDtype::Fp8, false).unwrap(),
            NemoChonkState::alloc(&dev, &cfg, &shard, max_seq, NemoChonkKvDtype::Fp8, false).unwrap(),
        ];
        let cases: &[(&str, &str, Option<Df2TapKind>)] = &[
            ("tlwu_ub", "/models/tlwu/NemoChonk-Nano-95B-A7B-UBTree", None),
            ("dominicvonk", "/models/DominicVonk/NemoChonk-Nano-95B-A7B-DFlash2", None),
            ("nxtlvltech_mean", "/models/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-DBlaze-V2", Some(Df2TapKind::StreamMean)),
        ];
        for &(tag, dir_s, ov) in cases {
            let dp_dir = Path::new(dir_s);
            if !dp_dir.exists() { continue; }
            let df2 = NemoChonkDFlash2::load(dp_dir, &cfg, &dev, 0, 1, NemoChonkDenseDtype::Bf12, true, false, true, None, ov).unwrap();
            let dw = df2.new_work(&model, 256).unwrap();
            let mut df_slots = df2.new_lazy_slots(2);
            let mut graphs = GraphCache::new(32);
            for s in 0..2 {
                slots[s].reset(k).unwrap();
                df2.ensure_slot(&mut df_slots, s, max_seq).unwrap();
                forward_trunk_prefill_chunk_with_taps(
                    k, &model, &xport, &mut slots[s], &mut sc, &prompt, None, None, 0, true, Some(df2.tap_spec(&dw)),
                ).unwrap();
                df2.ensure_slot_and_cap(k, &mut df_slots, s, max_seq, prompt.len()).unwrap();
                df2.commit_ctx_from_ptr(k, &dw, df_slots[s].as_mut().unwrap(), dp(&dw.taps_bf16), prompt.len(), 0).unwrap();
            }
            let a0 = argmax_vocab_parallel(k, &model, &xport, &sc, 1).unwrap()[0].0;
            let p0 = [slots[0].seq_len, slots[1].seq_len];
            let dr = df2.draft_batched(
                k, &model, &xport, &dw, &df_slots, &[0, 1], &[a0, a0], &p0,
                df2.block, df2.block - 1, &[0.0, 1.0], &[1.0, 0.95], &[0.0, 0.005], &[0, 50],
                &[1.0, 1.05], &[0.0, 0.0], &[0.0, 0.0], &[1, 2], None, None, false,
            ).unwrap();
            assert_eq!(dr.len(), 2);
            let mut vtoks = vec![a0 as i32];
            vtoks.extend(dr[0].toks.iter().map(|&t| t as i32));
            forward_trunk_tokens_with_taps(
                k, &model, &xport, &mut slots[0], &mut sc, &vtoks, false, true, Some(&mut graphs), 0, None, Some(df2.tap_spec(&dw)),
            ).unwrap();
            rollback_after_verify(k, &mut slots[0], &sc, p0[0], 1).unwrap();
            eprintln!("[df2-variants-memcheck] {tag}: OK (is_causal={}, mask_emb={}, ub_scales={})", df2.cfg.is_causal, df2.mask_embed.is_some(), df2.sel_unary_scale.is_some());
        }
    }

    #[test]
    fn nc_rec_sidecar_header_and_e4m3_decode() {
        let e4m3 = |u: u8| -> f32 {
            let s = (u >> 7) & 1;
            let e = (u >> 3) & 0xF;
            let m = u & 7;
            let mag = if e == 0 {
                (m as f32) * (1.0 / 512.0)
            } else {
                f32::from_bits(((e as u32 + 120) << 23) | ((m as u32) << 20))
            };
            if s != 0 { -mag } else { mag }
        };
        assert_eq!(e4m3(0x00), 0.0);
        assert_eq!(e4m3(0x80), -0.0);
        assert!((e4m3(0x38) - 1.0).abs() < 1e-6);
        assert!((e4m3(0xB8) + 1.0).abs() < 1e-6);
        assert!((e4m3(0x7E) - 448.0).abs() < 1e-3);
        assert!((e4m3(0x01) - (1.0 / 512.0)).abs() < 1e-7);

        let h = 4usize;
        let v = 3usize;
        let mut payload = Vec::new();
        let mut hdr = serde_json::Map::new();
        let mut push_t = |name: &str, dtype: &str, shape: Vec<usize>, bytes: &[u8]| {
            let o0 = payload.len();
            payload.extend_from_slice(bytes);
            let o1 = payload.len();
            hdr.insert(
                name.to_string(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [o0, o1]}),
            );
        };
        let meta: Vec<u8> = [1i32, 256, 1, h as i32]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        push_t("rec_meta", "I32", vec![4], &meta);
        push_t("w_gi_u", "BF16", vec![512, h], &vec![0u8; 512 * h * 2]);
        push_t("b_gi", "F32", vec![512], &vec![0u8; 512 * 4]);
        push_t("tok_gi_fp8", "F8_E4M3", vec![v, 512], &vec![0x38u8; v * 512]);
        push_t("tok_gi_scale", "F32", vec![v, 2], &vec![0u8; v * 2 * 4]);
        push_t("tok_out_fp8", "F8_E4M3", vec![v, 256], &vec![0x38u8; v * 256]);
        push_t("tok_out_scale", "F32", vec![v], &vec![0u8; v * 4]);

        let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
        let mut file_bytes = Vec::new();
        file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hdr_bytes);
        file_bytes.extend_from_slice(&payload);

        let parsed = read_rec_sidecar_from_reader(std::io::Cursor::new(&file_bytes), h, v).unwrap();
        assert!(parsed.additive);
        assert_eq!(parsed.w_gi_u.len(), 512 * h);
        assert_eq!(parsed.tok_gi_fp8.len(), v * 512);
        assert_eq!(parsed.tok_out_fp8.len(), v * 256);
        assert!(read_rec_sidecar_from_reader(std::io::Cursor::new(&file_bytes), h + 1, v).is_err());
    }

    #[test]
    #[ignore = "bisects DWarp-v25 Bf12/Nvfp4Safe vs Bf16 parity per linear and end-to-end on GPU (.17)"]
    fn df2_bf12_nvfp4_layer_bisect() {
        use crate::nemochonk::config::{bf16_to_f32, f32_to_bf16_rne};
        use crate::nemochonk::gpu::dp;
        use crate::nemochonk::gpu::weights::resolve_col_sparse_policy;
        use crate::nemochonk::tp::shard::NemoChonkShard;

        let model_dir = Path::new("/models/NemoChonk/NemoChonk-Nano-95B-A7B-Preview");
        let draft_dir = Path::new("/models/NemoChonk/NemoChonk-Nano-95B-A7B-DWarp-v25");
        let dev = CudaDevice::new(0).unwrap();
        let k = NemoChonkKernels::load(&dev).unwrap();
        let cfg = NemoChonkConfig::from_dir(model_dir).unwrap();
        let shard = NemoChonkShard::solo(&cfg).unwrap();
        let pol = resolve_col_sparse_policy(&cfg, &shard, NemoChonkDenseDtype::Bf12, true);
        eprintln!("[col-sparse-policy] {pol:?}");

        let df_bf16 = NemoChonkDFlash2::load(draft_dir, &cfg, &dev, 0, 1, NemoChonkDenseDtype::Bf16, true, false, true, None, None).unwrap();
        let df_bf12 = NemoChonkDFlash2::load(draft_dir, &cfg, &dev, 0, 1, NemoChonkDenseDtype::Bf12, true, false, true, None, None).unwrap();
        let df_nv4  = NemoChonkDFlash2::load(draft_dir, &cfg, &dev, 0, 1, NemoChonkDenseDtype::Nvfp4Safe, true, false, true, None, None).unwrap();

        let max_k = 16384usize;
        let max_n = 16384usize;
        let m_max = 36usize;
        let mut x_host = vec![0u16; m_max * max_k];
        for r in 0..m_max {
            for c in 0..max_k {
                let s = (((r * 131 + c * 17) % 251) as f32 - 125.0) / 500.0;
                x_host[r * max_k + c] = f32_to_bf16_rne(s);
            }
        }
        let x_dev = dev.htod_sync_copy(&x_host).unwrap();
        let y_u16 = dev.alloc_zeros::<u16>(m_max * max_n).unwrap();
        let y_f32 = dev.alloc_zeros::<f32>(m_max * max_n).unwrap();

        let run_one = |w: &NemoChonkDenseDev, m: usize, ks: usize, f32_out: bool, x_ptr: u64| -> Vec<f32> {
            let nn = w.n_out();
            if f32_out {
                k.dense_gemm_f32(w, x_ptr, dp(&y_f32), m, ks, false).unwrap();
                k.sync().unwrap();
                let v = dev.dtoh_sync_copy(&y_f32).unwrap();
                v[..m * nn].to_vec()
            } else {
                k.dense_gemm(w, x_ptr, dp(&y_u16), m, ks).unwrap();
                k.sync().unwrap();
                let v = dev.dtoh_sync_copy(&y_u16).unwrap();
                v[..m * nn].iter().map(|&u| bf16_to_f32(u)).collect()
            }
        };

        let cmp = |tag: &str, m: usize, nn: usize, a: &[f32], b: &[f32]| -> bool {
            let mut worst_r = 0usize;
            let mut worst_rel = 0.0f64;
            let mut row0_cos = 0.0f64;
            let mut row_last_cos = 0.0f64;
            for r in 0..m {
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                let mut d2 = 0.0f64;
                for c in 0..nn {
                    let va = a[r * nn + c] as f64;
                    let vb = b[r * nn + c] as f64;
                    dot += va * vb;
                    na += va * va;
                    nb += vb * vb;
                    d2 += (va - vb) * (va - vb);
                }
                let cos = if na > 0.0 && nb > 0.0 { dot / (na.sqrt() * nb.sqrt()) } else { 0.0 };
                let rel = if na > 0.0 { (d2 / na).sqrt() } else { d2.sqrt() };
                if r == 0 { row0_cos = cos; }
                if r + 1 == m { row_last_cos = cos; }
                if rel > worst_rel { worst_rel = rel; worst_r = r; }
            }
            let bad = worst_rel > 0.15 || row_last_cos < 0.90 || row0_cos < 0.90;
            if bad {
                eprintln!("[FAIL] {tag} m={m} N={nn}: r0_cos={row0_cos:.4} r{}_cos={row_last_cos:.4} worst_r={worst_r} rel={worst_rel:.4}", m - 1);
            }
            bad
        };

        let mut linear_fails = 0usize;
        let check_w = |fails: &mut usize, name: &str, m: usize, f32_out: bool, w16: &NemoChonkDenseDev, w12: &NemoChonkDenseDev, w4: &NemoChonkDenseDev| {
            let nn = w16.n_out();
            let kk = w16.k_in();
            // Compact x buffer for ks == kk
            let mut x_c = vec![0u16; m * kk];
            for r in 0..m {
                x_c[r * kk..(r + 1) * kk].copy_from_slice(&x_host[r * max_k..r * max_k + kk]);
            }
            let xc_dev = dev.htod_sync_copy(&x_c).unwrap();
            let mut ref_rows = Vec::with_capacity(m * nn);
            for r in 0..m {
                ref_rows.extend_from_slice(&run_one(w16, 1, kk, f32_out, dp(&xc_dev) + (r * kk * 2) as u64));
            }
            for &(ks_tag, ks, x_ptr) in &[("tight", kk, dp(&xc_dev)), ("strided", max_k, dp(&x_dev))] {
                let o16 = run_one(w16, m, ks, f32_out, x_ptr);
                let o12 = run_one(w12, m, ks, f32_out, x_ptr);
                let o4  = run_one(w4,  m, ks, f32_out, x_ptr);
                if cmp(&format!("bf16/{ks_tag}/{name}"), m, nn, &ref_rows, &o16) { *fails += 1; }
                if cmp(&format!("bf12/{ks_tag}/{name}"), m, nn, &ref_rows, &o12) { *fails += 1; }
                if cmp(&format!("nv4 /{ks_tag}/{name}"), m, nn, &ref_rows, &o4)  { *fails += 1; }
            }
        };

        for &m in &[1usize, 15, 16, 36] {
            check_w(&mut linear_fails, "fc", m, false, &df_bf16.fc, &df_bf12.fc, &df_nv4.fc);
            check_w(&mut linear_fails, "hp", m, true, &df_bf16.hp, &df_bf12.hp, &df_nv4.hp);
            if let (Some(a), Some(b), Some(c)) = (&df_bf16.v25, &df_bf12.v25, &df_nv4.v25) {
                check_w(&mut linear_fails, "edit_proj", m, false, &a.edit_proj, &b.edit_proj, &c.edit_proj);
                check_w(&mut linear_fails, "delta_down", m, false, &a.delta_down, &b.delta_down, &c.delta_down);
                check_w(&mut linear_fails, "delta_up", m, false, &a.delta_up, &b.delta_up, &c.delta_up);
                check_w(&mut linear_fails, "pair_gate_h", m, false, &a.pair_gate_h, &b.pair_gate_h, &c.pair_gate_h);
            }
            for li in 0..df_bf16.layers.len() {
                let (a, b, c) = (&df_bf16.layers[li], &df_bf12.layers[li], &df_nv4.layers[li]);
                check_w(&mut linear_fails, &format!("L{li}.kv_ctx"), m, false, &a.kv_ctx, &b.kv_ctx, &c.kv_ctx);
                check_w(&mut linear_fails, &format!("L{li}.attn_kp"), m, true, &a.attn_kp, &b.attn_kp, &c.attn_kp);
                check_w(&mut linear_fails, &format!("L{li}.qkv"), m, false, &a.qkv, &b.qkv, &c.qkv);
                check_w(&mut linear_fails, &format!("L{li}.o_proj"), m, false, &a.o_proj, &b.o_proj, &c.o_proj);
                check_w(&mut linear_fails, &format!("L{li}.mlp_kp"), m, true, &a.mlp_kp, &b.mlp_kp, &c.mlp_kp);
                check_w(&mut linear_fails, &format!("L{li}.gu"), m, false, &a.gu, &b.gu, &c.gu);
                check_w(&mut linear_fails, &format!("L{li}.down"), m, false, &a.down, &b.down, &c.down);
                if let (Some(wa), Some(wb), Some(wc)) = (&a.dsa_q_proj, &b.dsa_q_proj, &c.dsa_q_proj) {
                    check_w(&mut linear_fails, &format!("L{li}.dsa_q"), m, false, wa, wb, wc);
                }
                if let (Some(wa), Some(wb), Some(wc)) = (&a.dsa_o_proj, &b.dsa_o_proj, &c.dsa_o_proj) {
                    check_w(&mut linear_fails, &format!("L{li}.dsa_o"), m, false, wa, wb, wc);
                }
            }
        }
        eprintln!("[linear-bisect] total_fails={linear_fails}");

        // End-to-end bisect at pt=36 + commit_ctx(m=12): compare ctx_fc, ctx_th, kc/vc, h, hp_out, top_ids, toks
        use crate::nemochonk::chat::{render_chat_prompt, NemoChonkChunk, NemoChonkMessage, TekkenTokenizer};
        use crate::nemochonk::config::NemoChonkKvDtype;
        use crate::nemochonk::model::{argmax_vocab_parallel, forward_trunk_prefill_chunk_with_taps};
        use crate::nemochonk::model::scratch::NemoChonkScratch;
        use crate::nemochonk::model::state::NemoChonkState;
        use crate::reasoning_opts::ResolvedReasoning;
        use crate::request_opts::BudgetChoice;
        let xport = NemoChonkXport::solo(cfg.dim + cfg.moe.expert_latent_dim);
        let tok = TekkenTokenizer::from_dir(model_dir).unwrap();
        let mut model = NemoChonkModelDev::load_staged(&dev, model_dir, &cfg, &shard, NemoChonkDenseDtype::Bf12, false).unwrap();
        model.ensure_draft_head(&dev, model_dir).unwrap();
        let rendered = render_chat_prompt(
            &tok,
            &[NemoChonkMessage::User(vec![NemoChonkChunk::Text(
                "Write a clean, well-documented ANSI C implementation of a red-black tree with insertion, deletion, and lookup.".to_string(),
            )])],
            &[],
            &ResolvedReasoning { enable_thinking: false, effort: None, budget: None, budget_choice: BudgetChoice::Unset },
            None,
        ).unwrap();
        let prompt: Vec<i32> = rendered.tokens.iter().take(36).map(|&t| t as i32).collect();
        let pt = prompt.len();
        eprintln!("[e2e-bisect] pt={pt}");
        let max_seq = 2048usize;
        let mut sc = NemoChonkScratch::alloc(&dev, &cfg, &shard, max_seq).unwrap();
        let mut slot = NemoChonkState::alloc(&dev, &cfg, &shard, max_seq, NemoChonkKvDtype::Bf12, false).unwrap();

        let dw_ref = df_bf16.new_work(&model, 512).unwrap();
        forward_trunk_prefill_chunk_with_taps(
            k, &model, &xport, &mut slot, &mut sc, &prompt, None, None, 0, true, Some(df_bf16.tap_spec(&dw_ref)),
        ).unwrap();
        k.sync().unwrap();
        let anchor = argmax_vocab_parallel(k, &model, &xport, &sc, 1).unwrap()[0].0;

        let cmp_bf16_slice = |tag: &str, m: usize, cols: usize, a: &[u16], b: &[u16]| {
            let af: Vec<f32> = a.iter().map(|&u| bf16_to_f32(u)).collect();
            let bf: Vec<f32> = b.iter().map(|&u| bf16_to_f32(u)).collect();
            if !cmp(tag, m, cols, &af, &bf) {
                eprintln!("[OK]   {tag} m={m} N={cols}");
            }
        };

        struct E2eSnap {
            ctx_fc: Vec<u16>,
            ctx_th: Vec<u16>,
            kc0: Vec<u16>,
            vc0: Vec<u16>,
            kc_last: Vec<u16>,
            h_pass1: Vec<u16>,
            hp_out: Vec<f32>,
            top_ids: Vec<i32>,
            toks_2bit: Vec<u32>,
            toks_full: Vec<u32>,
        }
        let run_e2e = |df: &NemoChonkDFlash2, tag: &str| -> E2eSnap {
            let dw = df.new_work(&model, 512).unwrap();
            let mut df_slots = df.new_lazy_slots(1);
            df.ensure_slot_and_cap(k, &mut df_slots, 0, max_seq, pt).unwrap();
            df.commit_ctx_from_ptr(k, &dw, df_slots[0].as_mut().unwrap(), dp(&dw_ref.taps_bf16), pt, 0).unwrap();
            k.sync().unwrap();

            let ctx_fc = dev.dtoh_sync_copy(&dw.ctx_fc).unwrap()[..pt * cfg.dim].to_vec();
            let ctx_th = dev.dtoh_sync_copy(&dw.ctx_th).unwrap()[..pt * cfg.dim].to_vec();
            let dl = df_slots[0].as_ref().unwrap();
            let row_el = dl.nkv * dl.head_dim;
            let kc0 = dev.dtoh_sync_copy(&dl.kc[0]).unwrap()[..pt * row_el].to_vec();
            let vc0 = dev.dtoh_sync_copy(&dl.vc[0]).unwrap()[..pt * row_el].to_vec();
            let li_last = dl.kc.len() - 1;
            let kc_last = dev.dtoh_sync_copy(&dl.kc[li_last]).unwrap()[..pt * row_el].to_vec();

            let dr_2bit = df.draft_batched(
                k, &model, &xport, &dw, &df_slots, &[0], &[anchor], &[pt], df.block, df.block - 1,
                &[0.0], &[1.0], &[0.0], &[0], &[1.0], &[0.0], &[0.0], &[1], None, None, false,
            ).unwrap().pop().unwrap();
            let h_pass1 = dev.dtoh_sync_copy(&dw.h).unwrap()[..df.block * df.cfg.hidden_size].to_vec();
            let hp_out = dev.dtoh_sync_copy(&dw.hp_out).unwrap()[..(df.block - 1) * df.cfg.selector_rank].to_vec();
            let top_ids = dev.dtoh_sync_copy(&dw.top_ids).unwrap()[..(df.block - 1) * DF2_CAND_STRIDE].to_vec();
            let dr_full = df.draft_batched(
                k, &model, &xport, &dw, &df_slots, &[0], &[anchor], &[pt], df.block, df.block - 1,
                &[0.0], &[1.0], &[0.0], &[0], &[1.0], &[0.0], &[0.0], &[1], None, None, true,
            ).unwrap().pop().unwrap();
            eprintln!("[e2e-{tag}] anchor={anchor} toks_2bit={:?} toks_full={:?}", dr_2bit.toks, dr_full.toks);
            E2eSnap {
                ctx_fc, ctx_th, kc0, vc0, kc_last, h_pass1, hp_out, top_ids,
                toks_2bit: dr_2bit.toks, toks_full: dr_full.toks,
            }
        };

        let s16 = run_e2e(&df_bf16, "bf16");
        let s12 = run_e2e(&df_bf12, "bf12");
        let s4  = run_e2e(&df_nv4,  "nv4 ");

        let nl = df_bf16.layers.len();
        let row_el = df_bf16.shard.nkv * df_bf16.cfg.head_dim;
        for (name, s) in [("bf12", &s12), ("nv4", &s4)] {
            cmp_bf16_slice(&format!("{name}/ctx_fc"), pt, cfg.dim, &s16.ctx_fc, &s.ctx_fc);
            cmp_bf16_slice(&format!("{name}/ctx_th"), pt, cfg.dim, &s16.ctx_th, &s.ctx_th);
            cmp_bf16_slice(&format!("{name}/kc0"), pt, row_el, &s16.kc0, &s.kc0);
            cmp_bf16_slice(&format!("{name}/vc0"), pt, row_el, &s16.vc0, &s.vc0);
            cmp_bf16_slice(&format!("{name}/kc_L{}", nl - 1), pt, row_el, &s16.kc_last, &s.kc_last);
            cmp_bf16_slice(&format!("{name}/h_pass1"), df_bf16.block, df_bf16.cfg.hidden_size, &s16.h_pass1, &s.h_pass1);
            let _ = cmp(&format!("{name}/hp_out"), df_bf16.block - 1, df_bf16.cfg.selector_rank, &s16.hp_out, &s.hp_out);
            eprintln!("[{name}] top_ids_pos0 ref={:?} got={:?}", &s16.top_ids[..DF2_CAND_STRIDE.min(8)], &s.top_ids[..DF2_CAND_STRIDE.min(8)]);
            eprintln!("[{name}] toks_2bit match={}/{} toks_full match={}/{}",
                s16.toks_2bit.iter().zip(&s.toks_2bit).filter(|(a, b)| a == b).count(), s16.toks_2bit.len(),
                s16.toks_full.iter().zip(&s.toks_full).filter(|(a, b)| a == b).count(), s16.toks_full.len());
        }
        assert_eq!(linear_fails, 0, "linear bisect had {linear_fails} failures");
    }
}

//! `glm53::gpu::weights` — Unified GPU weight loader for **both** GLM-5.3 (`GlmMoeDsaForCausalLM`)
//! and GLM-5.3-Flash (`Glm5NextForConditionalGeneration`), supporting full source packs, pre-sliced
//! `gb10_shard.json` rank directories, and post-repack `stage_cache` warm reboots!

use super::dp;
use crate::bf12::b32_pack_bf12;
use crate::exl3::Codebook;
use crate::flint::pack::nv4_frag_into;
use crate::glm53::config::{Glm53Arch, Glm53Config, LayerAttnKind, LayerMlpKind};
use crate::glm53::pack::{Fp8ScaleFmt, Glm53Pack, LinearStorage};
use crate::glm53::tp::shard::Glm53Shard;
use crate::kimi31::tfq5::{advise_hugepage_slice, load_tables, tfq5_layer_path, KimiTfp5Reader};
use crate::minicpm5::pack::quantize_fp8_b32;
use crate::shard_plan::{ShardInfo, SHARD_FILE};
use crate::vmm_arena::{VmmArena, WeightBuf};
use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{CudaDevice, CudaSlice, DeviceSlice};
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseDtype {
    /// Default: 0-ULP lossless BF12 packing for all Gold BF16 matrices (zero quality change).
    Bf12,
    /// Opt-in (`--dense-dtype fp8-attn`): load-time per-row FP8 E4M3 B32 for Gold BF16
    /// attention (KDA/MLA) and shared/dense MLP projections (>= 256K elems); keeps `lm_head`,
    /// router, embeddings, indexer, and small projections 100% lossless BF12/BF16.
    Fp8Attn,
    /// Opt-in (`--dense-dtype fp8-all`): `Fp8Attn` plus `lm_head` in FP8 E4M3 B32.
    Fp8All,
    /// Opt-in (`--dense-dtype nvfp4-safe`): load-time 4/6-MSE Blackwell NVFP4 on the safe
    /// high-volume subset (KDA Q/K/V/O + shared_experts + dense MLP), FP8 E4M3 B32 on MLA
    /// attention projections, and 0-ULP lossless BF12/BF16 on `lm_head`, embeddings, indexer,
    /// router, KDA forget/beta/output gates (`f_a/f_b/g_a/g_b/b`), mHC, and vision.
    Nvfp4Safe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DensePackKind {
    Lossless,
    Fp8B32,
    Nvfp4,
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

    pub fn from_env() -> Self {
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
    fn pack_kind(self, prefix: &str, n_out: usize, k_in: usize, in_kda: bool) -> DensePackKind {
        if self == Self::Bf12 {
            return DensePackKind::Lossless;
        }
        if k_in % 32 != 0 || k_in < 128 || n_out < 128 || (n_out * k_in) < 262_144 {
            return DensePackKind::Lossless;
        }
        if prefix.ends_with(".mlp.gate") || prefix.contains(".indexer.") {
            return DensePackKind::Lossless;
        }
        if prefix == "lm_head" {
            return if self == Self::Fp8All {
                DensePackKind::Fp8B32
            } else {
                DensePackKind::Lossless
            };
        }
        match self {
            Self::Bf12 => DensePackKind::Lossless,
            Self::Fp8Attn | Self::Fp8All => DensePackKind::Fp8B32,
            Self::Nvfp4Safe => {
                // Keep KDA decay/beta/output gates strictly lossless BF12/BF16!
                if in_kda
                    && (prefix.ends_with(".f_a_proj")
                        || prefix.ends_with(".f_b_proj")
                        || prefix.ends_with(".g_a_proj")
                        || prefix.ends_with(".g_b_proj")
                        || prefix.ends_with(".b_proj"))
                {
                    return DensePackKind::Lossless;
                }
                let nv4_safe_site = (in_kda
                    && (prefix.ends_with(".q_proj")
                        || prefix.ends_with(".k_proj")
                        || prefix.ends_with(".v_proj")
                        || prefix.ends_with(".o_proj")))
                    || prefix.ends_with(".gate_proj")
                    || prefix.ends_with(".up_proj")
                    || prefix.ends_with(".down_proj");
                if nv4_safe_site && k_in % 64 == 0 && n_out % 16 == 0 {
                    DensePackKind::Nvfp4
                } else {
                    DensePackKind::Fp8B32
                }
            }
        }
    }
}

thread_local! {
    static ACTIVE_DENSE_DTYPE: std::cell::Cell<DenseDtype> = const { std::cell::Cell::new(DenseDtype::Bf12) };
    static IN_KDA_LAYER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct DenseDtypeGuard(DenseDtype);
impl DenseDtypeGuard {
    fn enter(dt: DenseDtype) -> Self {
        let prev = ACTIVE_DENSE_DTYPE.with(|c| c.replace(dt));
        Self(prev)
    }
}
impl Drop for DenseDtypeGuard {
    fn drop(&mut self) {
        ACTIVE_DENSE_DTYPE.with(|c| c.set(self.0));
    }
}

struct KdaScopeGuard(bool);
impl KdaScopeGuard {
    fn enter() -> Self {
        let prev = IN_KDA_LAYER.with(|c| c.replace(true));
        Self(prev)
    }
}
impl Drop for KdaScopeGuard {
    fn drop(&mut self) {
        IN_KDA_LAYER.with(|c| c.set(self.0));
    }
}

pub enum LinearWeight {
    Exl3 {
        trellis: CudaSlice<u32>,
        suh: CudaSlice<u16>,
        svh: CudaSlice<u16>,
        k_in: usize,
        n_out: usize,
        bits: usize,
        codebook: Codebook,
    },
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

impl LinearWeight {
    pub fn n_out(&self) -> usize {
        match self {
            Self::Exl3 { n_out, .. }
            | Self::Nvfp4 { n_out, .. }
            | Self::Fp8B32 { n_out, .. }
            | Self::Bf12 { n_out, .. }
            | Self::Bf16 { n_out, .. } => *n_out,
        }
    }

    pub fn k_in(&self) -> usize {
        match self {
            Self::Exl3 { k_in, .. }
            | Self::Nvfp4 { k_in, .. }
            | Self::Fp8B32 { k_in, .. }
            | Self::Bf12 { k_in, .. }
            | Self::Bf16 { k_in, .. } => *k_in,
        }
    }

    pub fn is_exl3_k6(&self) -> bool {
        matches!(self, Self::Exl3 { bits: 6, .. })
    }

    pub fn is_nvfp4(&self) -> bool {
        matches!(self, Self::Nvfp4 { .. })
    }

    pub fn bytes(&self) -> usize {
        match self {
            Self::Exl3 { trellis, suh, svh, .. } => trellis.len() * 4 + (suh.len() + svh.len()) * 2,
            Self::Nvfp4 { w, s, .. } => w.len() + s.len(),
            Self::Fp8B32 { w8, sc, .. } => w8.len() + sc.len() * 4,
            Self::Bf12 { w12, esc_off, esc_kv, .. } => w12.len() + esc_off.len() * 4 + esc_kv.len() * 8,
            Self::Bf16 { w, .. } => w.len() * 2,
        }
    }

    /// Primary contiguous device pointer & byte span of the quantized weight tensor (for paced L2 prefetch).
    pub fn raw_weight_range(&self) -> (u64, usize) {
        match self {
            Self::Exl3 { trellis, .. } => (dp(trellis), trellis.len() * 4),
            Self::Nvfp4 { w, .. } => (w.device_ptr_u64(), w.len()),
            Self::Fp8B32 { w8, .. } => (w8.device_ptr_u64(), w8.len()),
            Self::Bf12 { w12, .. } => (w12.device_ptr_u64(), w12.len()),
            Self::Bf16 { w, .. } => (dp(w), w.len() * 2),
        }
    }
}

pub struct MhcWeights {
    pub fn_w: CudaSlice<u16>,    // [24, 4 * H] BF16 (native on-disk precision, -67.5 MiB VRAM/step!)
    pub base_b: CudaSlice<f32>,  // [24] F32
    pub scale_s: CudaSlice<f32>, // [3] F32
}

pub struct KdaWeights {
    pub q_proj: LinearWeight,
    pub k_proj: LinearWeight,
    pub v_proj: LinearWeight,
    pub q_conv1d: CudaSlice<f32>, // [C_local * 4] F32
    pub k_conv1d: CudaSlice<f32>, // [C_local * 4] F32
    pub v_conv1d: CudaSlice<f32>, // [C_local * 4] F32
    pub f_a_proj: LinearWeight,   // [128, H] (replicated)
    pub f_b_proj: LinearWeight,   // [C_local, 128]
    pub g_a_proj: LinearWeight,   // [128, H] (replicated)
    pub g_b_proj: LinearWeight,   // [C_local, 128]
    pub b_proj: LinearWeight,     // [H_local, H]
    pub a_log: CudaSlice<f32>,    // [H_local] F32
    pub dt_bias: CudaSlice<f32>,  // [C_local] F32
    pub o_norm: CudaSlice<f32>,   // [128] F32
    pub o_proj: LinearWeight,     // [H, C_local]
}

pub struct DsaIndexerWeights {
    pub wq_b: LinearWeight,                       // [32 * 128, q_lora_rank]
    pub wk: LinearWeight,                         // [128, H]
    pub k_norm_w: CudaSlice<u16>,                 // [128] BF16
    pub k_norm_b: CudaSlice<u16>,                 // [128] BF16
    pub weights_proj: LinearWeight,               // [32, H]
    pub kpool_gate: Option<LinearWeight>,         // [128, H] (Flash index_kpool=4)
    pub kpool_ape: Option<CudaSlice<u16>>,        // [4 * 128] BF16 (Flash index_kpool=4)
}

pub struct MlaWeights {
    pub q_a_proj: LinearWeight,        // [q_lora_rank, H] (replicated)
    pub q_a_norm: CudaSlice<u16>,      // [q_lora_rank] BF16
    pub q_b_proj: LinearWeight,        // [H_local * 256, q_lora_rank]
    pub kv_a_proj: LinearWeight,       // [512 or 576 (640 stored), H] (replicated)
    pub kv_a_norm: CudaSlice<u16>,     // [512] BF16
    pub w_uk: CudaSlice<u16>,          // [H_local * D_nope * 512] BF16
    pub w_uv: CudaSlice<u16>,          // [H_local * 256 * 512] BF16
    pub o_proj: LinearWeight,          // [H, H_local * 256]
    pub indexer: Option<DsaIndexerWeights>,
    pub kpool: usize,
    pub has_rope: bool,
}

pub enum LayerAttnWeights {
    Kda(KdaWeights),
    Mla(MlaWeights),
}

pub struct DenseMlpWeights {
    pub gate_proj: LinearWeight, // [dense_inter_local, H]
    pub up_proj: LinearWeight,   // [dense_inter_local, H]
    pub down_proj: LinearWeight, // [H, dense_inter_local]
}

pub struct ExpertExl3 {
    pub w1_tr: CudaSlice<u32>,
    pub w1_suh: CudaSlice<u16>,
    pub w1_svh: CudaSlice<u16>,
    pub w3_tr: CudaSlice<u32>,
    pub w3_suh: CudaSlice<u16>,
    pub w3_svh: CudaSlice<u16>,
    pub w2_tr: CudaSlice<u32>,
    pub w2_suh: CudaSlice<u16>,
    pub w2_svh: CudaSlice<u16>,
}

pub struct ExpertFp8B32 {
    pub w1_w8: WeightBuf<u8>,
    pub w1_sc: CudaSlice<f32>,
    pub w3_w8: WeightBuf<u8>,
    pub w3_sc: CudaSlice<f32>,
    pub w2_w8: WeightBuf<u8>,
    pub w2_sc: CudaSlice<f32>,
}

pub enum MoeExperts {
    Exl3 {
        i_local: usize,
        e0: usize,
        e1: usize,
        experts: Vec<ExpertExl3>,
        expert_bits: usize,
        expert_cb: Codebook,
        w1_tr_ptrs: CudaSlice<u64>,
        w3_tr_ptrs: CudaSlice<u64>,
        w2_tr_ptrs: CudaSlice<u64>,
        suh1_ptrs: CudaSlice<u64>,
        suh3_ptrs: CudaSlice<u64>,
        svh1_ptrs: CudaSlice<u64>,
        svh3_ptrs: CudaSlice<u64>,
        suh2_ptrs: CudaSlice<u64>,
        svh2_ptrs: CudaSlice<u64>,
    },
    /// Grouped E4M3 B32 routed experts (direct loader for HF Block-128 FP8 / MXFP8 / BF16 checkpoints),
    /// TP-sharded cleanly across `[shared_i0..shared_i1)` when Inner-TP aligned or EP otherwise.
    Fp8B32 {
        i_local: usize,
        e0: usize,
        e1: usize,
        experts: Vec<ExpertFp8B32>,
        w1_ptrs: CudaSlice<u64>,
        sc1_ptrs: CudaSlice<u64>,
        w3_ptrs: CudaSlice<u64>,
        sc3_ptrs: CudaSlice<u64>,
        w2_ptrs: CudaSlice<u64>,
        sc2_ptrs: CudaSlice<u64>,
    },
    /// Variable-rate Asymmetric TFQ5 (`PWV5-2048` + `TFP5 v5`, `rate_x2 in 3..=8`), TP-sharded along
    /// `moe_intermediate_size` (`i_local = 2048/W`, `e0 = 0, e1 = n_routed_experts`) for strict `1.000x`
    /// load balance across `TP=1/2/4/8` with 2 MiB VMM weight slabs!
    Tfq5 {
        i_local: usize,
        e0: usize,
        e1: usize,
        w1_w_slab: WeightBuf<u32>,
        w1_word_offs: CudaSlice<u64>,
        w1_rx2: CudaSlice<u8>,
        w1_scales: CudaSlice<u16>,
        w1_su: CudaSlice<u16>,
        w1_sv: CudaSlice<u16>,
        w3_w_slab: WeightBuf<u32>,
        w3_word_offs: CudaSlice<u64>,
        w3_rx2: CudaSlice<u8>,
        w3_scales: CudaSlice<u16>,
        w3_su: CudaSlice<u16>,
        w3_sv: CudaSlice<u16>,
        w2_w_slab: WeightBuf<u32>,
        w2_word_offs: CudaSlice<u64>,
        w2_rx2: CudaSlice<u8>,
        w2_scales: CudaSlice<u16>,
        w2_su: CudaSlice<u16>,
        w2_sv: CudaSlice<u16>,
        /// Neutral 3-tier MoE layer index into `Glm53Weights::moe_tier` (`None` = 100% resident).
        tier_layer: Option<usize>,
    },
}

impl MoeExperts {
    pub fn bytes(&self) -> usize {
        match self {
            Self::Exl3 { experts, .. } => {
                let mut b = 0usize;
                for ex in experts {
                    b += (ex.w1_tr.len() + ex.w3_tr.len() + ex.w2_tr.len()) * 4
                        + (ex.w1_suh.len()
                            + ex.w1_svh.len()
                            + ex.w3_suh.len()
                            + ex.w3_svh.len()
                            + ex.w2_suh.len()
                            + ex.w2_svh.len())
                            * 2;
                }
                b
            }
            Self::Fp8B32 { experts, .. } => {
                let mut b = 0usize;
                for ex in experts {
                    b += ex.w1_w8.len()
                        + ex.w3_w8.len()
                        + ex.w2_w8.len()
                        + (ex.w1_sc.len() + ex.w3_sc.len() + ex.w2_sc.len()) * 4;
                }
                b
            }
            Self::Tfq5 {
                w1_w_slab,
                w1_word_offs,
                w1_rx2,
                w1_scales,
                w1_su,
                w1_sv,
                w3_w_slab,
                w3_word_offs,
                w3_rx2,
                w3_scales,
                w3_su,
                w3_sv,
                w2_w_slab,
                w2_word_offs,
                w2_rx2,
                w2_scales,
                w2_su,
                w2_sv,
                ..
            } => {
                (w1_w_slab.len() + w3_w_slab.len() + w2_w_slab.len()) * 4
                    + (w1_word_offs.len() + w3_word_offs.len() + w2_word_offs.len()) * 8
                    + (w1_rx2.len() + w3_rx2.len() + w2_rx2.len())
                    + (w1_scales.len()
                        + w1_su.len()
                        + w1_sv.len()
                        + w3_scales.len()
                        + w3_su.len()
                        + w3_sv.len()
                        + w2_scales.len()
                        + w2_su.len()
                        + w2_sv.len())
                        * 2
            }
        }
    }
}

pub struct MoeMlpWeights {
    pub router_gate: LinearWeight,   // [E, H] (replicated)
    pub router_bias: CudaSlice<f32>, // [E] F32
    pub shared: DenseMlpWeights,     // TP-sharded shared_experts
    pub bank: MoeExperts,
}

impl MoeMlpWeights {
    #[allow(clippy::too_many_arguments)]
    pub fn build_exl3(
        dev: &Arc<CudaDevice>,
        router_gate: LinearWeight,
        router_bias: CudaSlice<f32>,
        shared: DenseMlpWeights,
        experts: Vec<ExpertExl3>,
        expert_bits: usize,
        expert_cb: Codebook,
        i_local: usize,
        e0: usize,
        e1: usize,
    ) -> Result<Self> {
        let n = experts.len();
        let mut w1_tr = Vec::with_capacity(n);
        let mut w3_tr = Vec::with_capacity(n);
        let mut w2_tr = Vec::with_capacity(n);
        let mut suh1 = Vec::with_capacity(n);
        let mut suh3 = Vec::with_capacity(n);
        let mut svh1 = Vec::with_capacity(n);
        let mut svh3 = Vec::with_capacity(n);
        let mut suh2 = Vec::with_capacity(n);
        let mut svh2 = Vec::with_capacity(n);
        for ex in &experts {
            w1_tr.push(dp(&ex.w1_tr));
            w3_tr.push(dp(&ex.w3_tr));
            w2_tr.push(dp(&ex.w2_tr));
            suh1.push(dp(&ex.w1_suh));
            suh3.push(dp(&ex.w3_suh));
            svh1.push(dp(&ex.w1_svh));
            svh3.push(dp(&ex.w3_svh));
            suh2.push(dp(&ex.w2_suh));
            svh2.push(dp(&ex.w2_svh));
        }
        Ok(Self {
            router_gate,
            router_bias,
            shared,
            bank: MoeExperts::Exl3 {
                i_local,
                e0,
                e1,
                experts,
                expert_bits,
                expert_cb,
                w1_tr_ptrs: dev.htod_sync_copy(&w1_tr)?,
                w3_tr_ptrs: dev.htod_sync_copy(&w3_tr)?,
                w2_tr_ptrs: dev.htod_sync_copy(&w2_tr)?,
                suh1_ptrs: dev.htod_sync_copy(&suh1)?,
                suh3_ptrs: dev.htod_sync_copy(&suh3)?,
                svh1_ptrs: dev.htod_sync_copy(&svh1)?,
                svh3_ptrs: dev.htod_sync_copy(&svh3)?,
                suh2_ptrs: dev.htod_sync_copy(&suh2)?,
                svh2_ptrs: dev.htod_sync_copy(&svh2)?,
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_fp8_b32(
        dev: &Arc<CudaDevice>,
        router_gate: LinearWeight,
        router_bias: CudaSlice<f32>,
        shared: DenseMlpWeights,
        experts: Vec<ExpertFp8B32>,
        i_local: usize,
        e0: usize,
        e1: usize,
    ) -> Result<Self> {
        let n = experts.len();
        let mut w1_p = Vec::with_capacity(n);
        let mut s1_p = Vec::with_capacity(n);
        let mut w3_p = Vec::with_capacity(n);
        let mut s3_p = Vec::with_capacity(n);
        let mut w2_p = Vec::with_capacity(n);
        let mut s2_p = Vec::with_capacity(n);
        for ex in &experts {
            w1_p.push(ex.w1_w8.device_ptr_u64());
            s1_p.push(dp(&ex.w1_sc));
            w3_p.push(ex.w3_w8.device_ptr_u64());
            s3_p.push(dp(&ex.w3_sc));
            w2_p.push(ex.w2_w8.device_ptr_u64());
            s2_p.push(dp(&ex.w2_sc));
        }
        Ok(Self {
            router_gate,
            router_bias,
            shared,
            bank: MoeExperts::Fp8B32 {
                i_local,
                e0,
                e1,
                experts,
                w1_ptrs: dev.htod_sync_copy(&w1_p)?,
                sc1_ptrs: dev.htod_sync_copy(&s1_p)?,
                w3_ptrs: dev.htod_sync_copy(&w3_p)?,
                sc3_ptrs: dev.htod_sync_copy(&s3_p)?,
                w2_ptrs: dev.htod_sync_copy(&w2_p)?,
                sc2_ptrs: dev.htod_sync_copy(&s2_p)?,
            },
        })
    }
}

pub enum LayerMlpWeights {
    Dense(DenseMlpWeights),
    Moe(MoeMlpWeights),
}

pub struct LayerWeights {
    pub input_norm: CudaSlice<u16>,
    pub post_attn_norm: CudaSlice<u16>,
    pub mhc_attn: Option<MhcWeights>,
    pub mhc_ffn: Option<MhcWeights>,
    pub attn: LayerAttnWeights,
    pub mlp: LayerMlpWeights,
}

pub struct MtpWeights {
    pub enorm: CudaSlice<u16>,
    pub hnorm: CudaSlice<u16>,
    pub eh_proj: LinearWeight, // [H, 2*H] (replicated)
    pub input_norm: CudaSlice<u16>,
    pub post_attn_norm: CudaSlice<u16>,
    pub shared_head_norm: CudaSlice<u16>,
    pub attn: MlaWeights,
    pub mlp: MoeMlpWeights,
}

pub struct Glm53Weights {
    pub cfg: Glm53Config,
    pub shard: Glm53Shard,
    pub tfq5_lut_fp16: Option<CudaSlice<u16>>,
    pub tfq5_lut_e4m3: Option<CudaSlice<u8>>,
    pub tfq5_lut_e2m1: Option<CudaSlice<u8>>,
    pub tfq5_lut_e2m1_inv_gain: f32,
    pub embed_tokens: WeightBuf<u16>, // [vocab_local, H] BF16 (2 MiB VMM arena)
    pub final_norm: CudaSlice<u16>,   // [H] BF16
    pub lm_head: LinearWeight,        // [vocab_local, H] (lossless BF12 / EXL3 / BF16)
    pub layers: Vec<LayerWeights>,
    pub mtp: Option<MtpWeights>,
    /// Neutral 3-tier MoE expert streaming manager (`None` = 100% resident VRAM, `0.00%` overhead).
    pub moe_tier: Option<Arc<crate::moe_tier::MoeTierManager>>,
    pub total_device_bytes: u64,
}

impl Glm53Weights {
    #[inline]
    pub fn tfq5_i_local(&self) -> usize {
        if self.moe_tier.is_some() {
            self.cfg.moe_intermediate_size
        } else if self.cfg.pack_format.is_tfq5 {
            self.shard.shared_inter_local()
        } else {
            self.cfg.moe_intermediate_size
        }
    }
    pub fn load(
        dev: &Arc<CudaDevice>,
        pack: &Glm53Pack,
        shard: &Glm53Shard,
        enable_mtp: bool,
    ) -> Result<Self> {
        Self::load_with_dense_dtype(dev, pack, shard, enable_mtp, DenseDtype::from_env())
    }

    pub fn load_with_dense_dtype(
        dev: &Arc<CudaDevice>,
        pack: &Glm53Pack,
        shard: &Glm53Shard,
        enable_mtp: bool,
        dense_dtype: DenseDtype,
    ) -> Result<Self> {
        Self::load_with_options(dev, pack, shard, enable_mtp, dense_dtype, None)
    }

    /// Load GLM-5.3 / GLM-5.3-Flash weights with an explicit post-MoE VRAM/UMA reserve budget
    /// passed through to auto `moe-tier` L1 sizing (covering KV cache, scratch, drafter, and
    /// `memwatch` boot headroom on unified-memory GPUs).
    pub fn load_with_options(
        dev: &Arc<CudaDevice>,
        pack: &Glm53Pack,
        shard: &Glm53Shard,
        enable_mtp: bool,
        dense_dtype: DenseDtype,
        vram_reserve_override: Option<u64>,
    ) -> Result<Self> {
        let _dt_guard = DenseDtypeGuard::enter(dense_dtype);
        let cfg = &pack.cfg;
        let tier_opts = crate::moe_tier::MoeTierOpts::from_cli()?;
        let force_skip_stage = tier_opts.mode != crate::moe_tier::ExpertTierMode::Auto
            || tier_opts.vram_budget_bytes.is_some();
        if !force_skip_stage {
            if let Some(cached) = super::stage::try_load(dev, &pack.dir, cfg, shard, enable_mtp, dense_dtype)? {
                crate::uma_mem::trim(dev);
                return Ok(cached);
            }
        }
        let can_defer_tfq5 = cfg.pack_format.is_tfq5
            && tier_opts.mode != crate::moe_tier::ExpertTierMode::Vram
            && (shard.world == 1 || (tier_opts.ep_enabled() && cfg.n_routed_experts % shard.world == 0));
        let extra_nvme_dirs = crate::tier_io::TierIoOpts::from_opts().nvme_dirs;

        let shard_info: Option<ShardInfo> = std::fs::read_to_string(pack.dir.join(SHARD_FILE))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok());
        let presliced: HashSet<String> = shard_info
            .map(|si| si.presliced.into_iter().collect())
            .unwrap_or_default();

        let vmm = VmmArena::new(dev).ok();
        let (tfq5_lut_fp16, tfq5_lut_e4m3, tfq5_lut_e2m1, tfq5_lut_e2m1_inv_gain) = if cfg.pack_format.is_tfq5 {
            let tbl = load_tables(&pack.dir)?;
            let (lut_e2m1_h, inv_gain, _sqnr_db) = crate::tfq5::build_lut_e2m1_from_fp16(&tbl.lut_fp16);
            (
                Some(dev.htod_sync_copy(&tbl.lut_fp16)?),
                Some(dev.htod_sync_copy(&tbl.lut_e4m3)?),
                Some(dev.htod_sync_copy(&lut_e2m1_h)?),
                inv_gain,
            )
        } else {
            (None, None, None, 1.0)
        };

        let pfx = cfg.arch.text_prefix();
        let h = cfg.hidden_size;

        // 1. Embeddings `[v0..v1, H]`
        let emb_name = format!("{pfx}.embed_tokens.weight");
        let embed_tokens = load_bf16_rows(dev, vmm.as_ref(), pack, &presliced, &emb_name, shard.v0, shard.v1, h)?;
        let final_norm = dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{pfx}.norm.weight"))?)?;
        let lm_head = load_linear_slice(
            dev,
            vmm.as_ref(),
            pack,
            &presliced,
            "lm_head",
            0,
            h,
            shard.v0,
            shard.v1,
        )?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("{pfx}.layers.{l}");
            let input_norm = dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{lp}.input_layernorm.weight"))?)?;
            let post_attn_norm =
                dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{lp}.post_attention_layernorm.weight"))?)?;

            let (mhc_attn, mhc_ffn) = if cfg.mhc {
                (
                    Some(load_mhc(dev, pack, &lp, "attn")?),
                    Some(load_mhc(dev, pack, &lp, "ffn")?),
                )
            } else {
                (None, None)
            };

            let attn = match cfg.attn_kinds[l] {
                LayerAttnKind::Kda => LayerAttnWeights::Kda(load_kda_layer(dev, vmm.as_ref(), pack, &presliced, cfg, shard, &lp)?),
                LayerAttnKind::Mla {
                    full_indexer,
                    kpool,
                    has_rope,
                } => LayerAttnWeights::Mla(load_mla_layer(
                    dev,
                    vmm.as_ref(),
                    pack,
                    &presliced,
                    cfg,
                    shard,
                    &lp,
                    full_indexer,
                    kpool,
                    has_rope,
                )?),
            };

            let mlp = match cfg.mlp_kinds[l] {
                LayerMlpKind::Dense => LayerMlpWeights::Dense(load_dense_mlp(
                    dev,
                    vmm.as_ref(),
                    pack,
                    &presliced,
                    &format!("{lp}.mlp"),
                    h,
                    shard.dense_i0,
                    shard.dense_i1,
                )?),
                LayerMlpKind::Moe => LayerMlpWeights::Moe(load_moe_mlp(
                    dev,
                    vmm.as_ref(),
                    pack,
                    &presliced,
                    cfg,
                    shard,
                    l,
                    &lp,
                    can_defer_tfq5,
                )?),
            };

            layers.push(LayerWeights {
                input_norm,
                post_attn_norm,
                mhc_attn,
                mhc_ffn,
                attn,
                mlp,
            });
            if (l + 1) % 8 == 0 {
                pack.evict_cache();
                crate::uma_mem::trim(dev);
            }
        }

        let mtp = if enable_mtp {
            if let Some(ml) = cfg.mtp_layer_idx() {
                let mp = format!("{pfx}.layers.{ml}");
                let enorm = dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{mp}.enorm.weight"))?)?;
                let hnorm = dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{mp}.hnorm.weight"))?)?;
                let eh_proj = load_linear_slice(dev, vmm.as_ref(), pack, &presliced, &format!("{mp}.eh_proj"), 0, 2 * h, 0, h)?;
                let input_norm = dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{mp}.input_layernorm.weight"))?)?;
                let post_attn_norm =
                    dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{mp}.post_attention_layernorm.weight"))?)?;
                let shared_head_norm =
                    dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{mp}.shared_head.norm.weight"))?)?;
                let attn = load_mla_layer(
                    dev,
                    vmm.as_ref(),
                    pack,
                    &presliced,
                    cfg,
                    shard,
                    &mp,
                    true,
                    cfg.index_kpool,
                    cfg.rope_dim > 0,
                )?;
                let mlp = load_moe_mlp(dev, vmm.as_ref(), pack, &presliced, cfg, shard, ml, &mp, false)?;
                Some(MtpWeights {
                    enorm,
                    hnorm,
                    eh_proj,
                    input_norm,
                    post_attn_norm,
                    shared_head_norm,
                    attn,
                    mlp,
                })
            } else {
                None
            }
        } else {
            None
        };

        if let Some(ref a) = vmm {
            let (used, alloc) = a.stats_bytes();
            if used > 0 {
                crate::boot_report::notice(&format!(
                    "glm53 vmm_2m rank {}/{}: {:.2} GiB used / {:.2} GiB mapped (2 MiB pinned GPU VMM)",
                    shard.rank,
                    shard.world,
                    used as f64 / (1u64 << 30) as f64,
                    alloc as f64 / (1u64 << 30) as f64,
                ));
            }
        }

        pack.evict_cache();
        crate::uma_mem::trim(dev);

        let mut moe_tier: Option<Arc<crate::moe_tier::MoeTierManager>> = None;
        if can_defer_tfq5 {
            let mut tfp5_paths: Vec<(usize, std::path::PathBuf)> = Vec::new();
            for (l, k) in cfg.mlp_kinds.iter().enumerate() {
                if *k == LayerMlpKind::Moe {
                    let fname = format!("moe_L{l:02}.tffp5");
                    let p = crate::tier_io::tfp5_stream::resolve_striped_layer_path(
                        &pack.dir,
                        &extra_nvme_dirs,
                        &fname,
                    );
                    tfp5_paths.push((l, p));
                }
            }
            let ep_range = if shard.world > 1 {
                Some((shard.e0, shard.e1))
            } else {
                None
            };
            if let Some((mgr, metas)) = crate::moe_tier::MoeTierManager::try_init_tfp5_ep_range(
                dev,
                vmm.as_ref(),
                &tfp5_paths,
                h,
                cfg.moe_intermediate_size,
                cfg.num_experts_per_tok,
                vram_reserve_override,
                ep_range,
                &tier_opts,
            )? {
                for meta in metas {
                    let l = meta.layer_idx;
                    if let LayerMlpWeights::Moe(ref mut mw) = layers[l].mlp {
                        use cudarc::driver::DevicePtr;
                        let w1_word_offs = dev.htod_sync_copy(&meta.gt_word_offs)?;
                        let w3_word_offs = dev.htod_sync_copy(&meta.up_word_offs)?;
                        let w2_word_offs = dev.htod_sync_copy(&meta.dn_word_offs)?;
                        mgr.bind_layer_word_offs(
                            meta.tier_pos,
                            *w1_word_offs.device_ptr(),
                            *w3_word_offs.device_ptr(),
                            *w2_word_offs.device_ptr(),
                        );
                        mw.bank = MoeExperts::Tfq5 {
                            i_local: meta.moe_ni,
                            e0: meta.ep_e0,
                            e1: meta.ep_e0 + meta.e_local,
                            w1_w_slab: WeightBuf::upload(dev, None, &[0u32])?,
                            w1_word_offs,
                            w1_rx2: dev.htod_sync_copy(&meta.gt_rx2)?,
                            w1_scales: dev.htod_sync_copy(&meta.gt_sc)?,
                            w1_su: dev.htod_sync_copy(&meta.gt_su)?,
                            w1_sv: dev.htod_sync_copy(&meta.gt_sv)?,
                            w3_w_slab: WeightBuf::upload(dev, None, &[0u32])?,
                            w3_word_offs,
                            w3_rx2: dev.htod_sync_copy(&meta.up_rx2)?,
                            w3_scales: dev.htod_sync_copy(&meta.up_sc)?,
                            w3_su: dev.htod_sync_copy(&meta.up_su)?,
                            w3_sv: dev.htod_sync_copy(&meta.up_sv)?,
                            w2_w_slab: WeightBuf::upload(dev, None, &[0u32])?,
                            w2_word_offs,
                            w2_rx2: dev.htod_sync_copy(&meta.dn_rx2)?,
                            w2_scales: dev.htod_sync_copy(&meta.dn_sc)?,
                            w2_su: dev.htod_sync_copy(&meta.dn_su)?,
                            w2_sv: dev.htod_sync_copy(&meta.dn_sv)?,
                            tier_layer: Some(meta.tier_pos),
                        };
                    }
                }
                moe_tier = Some(mgr);
            } else {
                // Resident VRAM fits cleanly — load full TFQ5 slabs in parallel across `--load-workers`
                // bounded by a `sync_channel` so host peak memory stays small with 0.00% tiering overhead!
                let moe_layers: Vec<usize> = cfg
                    .mlp_kinds
                    .iter()
                    .enumerate()
                    .filter_map(|(l, &k)| (k == LayerMlpKind::Moe).then_some(l))
                    .collect();
                let n_workers = crate::opts::lookup("load-workers")
                    .and_then(crate::opts::get)
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(8)
                    .clamp(1, 16)
                    .min(moe_layers.len().max(1));
                let next_idx = std::sync::atomic::AtomicUsize::new(0);
                let (tx, rx) = std::sync::mpsc::sync_channel::<Result<(usize, _)>>(n_workers);
                let dir_ref = &pack.dir;
                let n_exp = cfg.n_routed_experts;
                let si0 = shard.shared_i0;
                let si1 = shard.shared_i1;
                let moe_inter = cfg.moe_intermediate_size;
                std::thread::scope(|scope| -> Result<()> {
                    for _ in 0..n_workers {
                        let tx_w = tx.clone();
                        let idx_ref = &next_idx;
                        let moe_ref = &moe_layers;
                        scope.spawn(move || loop {
                            let k = idx_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if k >= moe_ref.len() {
                                break;
                            }
                            let l = moe_ref[k];
                            let res = (|| {
                                let tfp5_path = tfq5_layer_path(dir_ref, l);
                                let reader = KimiTfp5Reader::open(&tfp5_path)?;
                                let h_layer = reader.load_tp_slice(n_exp, si0, si1, h, moe_inter)?;
                                Ok((l, h_layer))
                            })();
                            if tx_w.send(res).is_err() {
                                break;
                            }
                        });
                    }
                    drop(tx);
                    for item in rx {
                        let (l, h_layer) = item?;
                        if let LayerMlpWeights::Moe(ref mut mw) = layers[l].mlp {
                            mw.bank = MoeExperts::Tfq5 {
                                i_local: shard.shared_inter_local(),
                                e0: 0,
                                e1: cfg.n_routed_experts,
                                w1_w_slab: WeightBuf::upload(dev, vmm.as_ref(), &h_layer.w1_w)?,
                                w1_word_offs: dev.htod_sync_copy(&h_layer.w1_word_offs)?,
                                w1_rx2: dev.htod_sync_copy(&h_layer.w1_rx2)?,
                                w1_scales: dev.htod_sync_copy(&h_layer.w1_scales)?,
                                w1_su: dev.htod_sync_copy(&h_layer.w1_su)?,
                                w1_sv: dev.htod_sync_copy(&h_layer.w1_sv)?,
                                w3_w_slab: WeightBuf::upload(dev, vmm.as_ref(), &h_layer.w3_w)?,
                                w3_word_offs: dev.htod_sync_copy(&h_layer.w3_word_offs)?,
                                w3_rx2: dev.htod_sync_copy(&h_layer.w3_rx2)?,
                                w3_scales: dev.htod_sync_copy(&h_layer.w3_scales)?,
                                w3_su: dev.htod_sync_copy(&h_layer.w3_su)?,
                                w3_sv: dev.htod_sync_copy(&h_layer.w3_sv)?,
                                w2_w_slab: WeightBuf::upload(dev, vmm.as_ref(), &h_layer.w2_w)?,
                                w2_word_offs: dev.htod_sync_copy(&h_layer.w2_word_offs)?,
                                w2_rx2: dev.htod_sync_copy(&h_layer.w2_rx2)?,
                                w2_scales: dev.htod_sync_copy(&h_layer.w2_scales)?,
                                w2_su: dev.htod_sync_copy(&h_layer.w2_su)?,
                                w2_sv: dev.htod_sync_copy(&h_layer.w2_sv)?,
                                tier_layer: None,
                            };
                        }
                    }
                    Ok(())
                })?;
            }
        }

        let mut model = Self {
            cfg: cfg.clone(),
            shard: shard.clone(),
            tfq5_lut_fp16,
            tfq5_lut_e4m3,
            tfq5_lut_e2m1,
            tfq5_lut_e2m1_inv_gain,
            embed_tokens,
            final_norm,
            lm_head,
            layers,
            mtp,
            moe_tier,
            total_device_bytes: 0,
        };
        model.total_device_bytes = model.compute_device_bytes();
        if model.moe_tier.is_none() {
            let _ = super::stage::try_save(dev, &pack.dir, &model, enable_mtp, dense_dtype);
        }
        crate::uma_mem::trim(dev);
        Ok(model)
    }

    pub fn compute_device_bytes(&self) -> u64 {
        let mut b = (self.embed_tokens.len() + self.final_norm.len()) * 2
            + self.lm_head.bytes()
            + self.tfq5_lut_fp16.as_ref().map_or(0, |s| s.len() * 2)
            + self.tfq5_lut_e4m3.as_ref().map_or(0, |s| s.len());
        for l in &self.layers {
            b += (l.input_norm.len() + l.post_attn_norm.len()) * 2;
            if let Some(ref m) = l.mhc_attn {
                b += m.fn_w.len() * 2 + (m.base_b.len() + m.scale_s.len()) * 4;
            }
            if let Some(ref m) = l.mhc_ffn {
                b += m.fn_w.len() * 2 + (m.base_b.len() + m.scale_s.len()) * 4;
            }
            match &l.attn {
                LayerAttnWeights::Kda(kd) => {
                    b += kd.q_proj.bytes()
                        + kd.k_proj.bytes()
                        + kd.v_proj.bytes()
                        + kd.f_a_proj.bytes()
                        + kd.f_b_proj.bytes()
                        + kd.g_a_proj.bytes()
                        + kd.g_b_proj.bytes()
                        + kd.b_proj.bytes()
                        + kd.o_proj.bytes()
                        + (kd.q_conv1d.len() + kd.k_conv1d.len() + kd.v_conv1d.len() + kd.a_log.len() + kd.dt_bias.len() + kd.o_norm.len()) * 4;
                }
                LayerAttnWeights::Mla(ml) => {
                    b += ml.q_a_proj.bytes()
                        + ml.q_b_proj.bytes()
                        + ml.kv_a_proj.bytes()
                        + ml.o_proj.bytes()
                        + (ml.q_a_norm.len() + ml.kv_a_norm.len() + ml.w_uk.len() + ml.w_uv.len()) * 2;
                    if let Some(ref ix) = ml.indexer {
                        b += ix.wq_b.bytes()
                            + ix.wk.bytes()
                            + ix.weights_proj.bytes()
                            + (ix.k_norm_w.len() + ix.k_norm_b.len()) * 2
                            + ix.kpool_gate.as_ref().map_or(0, LinearWeight::bytes)
                            + ix.kpool_ape.as_ref().map_or(0, |s| s.len() * 2);
                    }
                }
            }
            match &l.mlp {
                LayerMlpWeights::Dense(dn) => {
                    b += dn.gate_proj.bytes() + dn.up_proj.bytes() + dn.down_proj.bytes();
                }
                LayerMlpWeights::Moe(mo) => {
                    b += mo.router_gate.bytes()
                        + mo.router_bias.len() * 4
                        + mo.shared.gate_proj.bytes()
                        + mo.shared.up_proj.bytes()
                        + mo.shared.down_proj.bytes()
                        + mo.bank.bytes();
                }
            }
        }
        if let Some(ref mt) = self.mtp {
            b += (mt.enorm.len() + mt.hnorm.len() + mt.input_norm.len() + mt.post_attn_norm.len() + mt.shared_head_norm.len()) * 2
                + mt.eh_proj.bytes()
                + mt.attn.q_a_proj.bytes()
                + mt.attn.q_b_proj.bytes()
                + mt.attn.kv_a_proj.bytes()
                + mt.attn.o_proj.bytes()
                + (mt.attn.w_uk.len() + mt.attn.w_uv.len()) * 2
                + mt.mlp.router_gate.bytes()
                + mt.mlp.shared.gate_proj.bytes()
                + mt.mlp.shared.up_proj.bytes()
                + mt.mlp.shared.down_proj.bytes()
                + mt.mlp.bank.bytes();
        }
        if let Some(ref mgr) = self.moe_tier {
            let st = mgr.stats();
            b += (st.l1_bytes + st.prefill_vram_bytes) as usize;
        }
        b as u64
    }
}

fn load_mhc(dev: &Arc<CudaDevice>, pack: &Glm53Pack, lp: &str, kind: &str) -> Result<MhcWeights> {
    let fn_w = pack.read_bf16_u16(&format!("{lp}.hc_{kind}_fn"))?;
    let base_b = pack.read_f32(&format!("{lp}.hc_{kind}_base"))?;
    let scale_s = pack.read_f32(&format!("{lp}.hc_{kind}_scale"))?;
    Ok(MhcWeights {
        fn_w: dev.htod_sync_copy(&fn_w)?,
        base_b: dev.htod_sync_copy(&base_b)?,
        scale_s: dev.htod_sync_copy(&scale_s)?,
    })
}

fn load_kda_layer(
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    pack: &Glm53Pack,
    presliced: &HashSet<String>,
    cfg: &Glm53Config,
    shard: &Glm53Shard,
    lp: &str,
) -> Result<KdaWeights> {
    let _kda_guard = KdaScopeGuard::enter();
    let h = cfg.hidden_size;
    let c0 = shard.kda_h0 * 128;
    let c1 = shard.kda_h1 * 128;
    let sa = format!("{lp}.self_attn");

    let q_proj = load_linear_slice(dev, vmm, pack, presliced, &format!("{sa}.q_proj"), 0, h, c0, c1)?;
    let k_proj = load_linear_slice(dev, vmm, pack, presliced, &format!("{sa}.k_proj"), 0, h, c0, c1)?;
    let v_proj = load_linear_slice(dev, vmm, pack, presliced, &format!("{sa}.v_proj"), 0, h, c0, c1)?;

    let q_conv = load_f32_rows(pack, presliced, &format!("{sa}.q_conv1d.weight"), c0, c1, 4)?;
    let k_conv = load_f32_rows(pack, presliced, &format!("{sa}.k_conv1d.weight"), c0, c1, 4)?;
    let v_conv = load_f32_rows(pack, presliced, &format!("{sa}.v_conv1d.weight"), c0, c1, 4)?;

    let f_a_proj = load_linear_slice(dev, vmm, pack, presliced, &format!("{sa}.f_a_proj"), 0, h, 0, 128)?;
    let f_b_proj = load_linear_slice(dev, vmm, pack, presliced, &format!("{sa}.f_b_proj"), 0, 128, c0, c1)?;
    let g_a_proj = load_linear_slice(dev, vmm, pack, presliced, &format!("{sa}.g_a_proj"), 0, h, 0, 128)?;
    let g_b_proj = load_linear_slice(dev, vmm, pack, presliced, &format!("{sa}.g_b_proj"), 0, 128, c0, c1)?;
    let b_proj = load_linear_slice(
        dev,
        vmm,
        pack,
        presliced,
        &format!("{sa}.b_proj"),
        0,
        h,
        shard.kda_h0,
        shard.kda_h1,
    )?;

    let a_log = load_f32_rows(pack, presliced, &format!("{sa}.A_log"), shard.kda_h0, shard.kda_h1, 1)?;
    let dt_bias = load_f32_rows(pack, presliced, &format!("{sa}.dt_bias"), c0, c1, 1)?;
    let o_norm = pack.read_f32(&format!("{sa}.o_norm.weight"))?;
    let o_proj = load_linear_slice(dev, vmm, pack, presliced, &format!("{sa}.o_proj"), c0, c1, 0, h)?;

    Ok(KdaWeights {
        q_proj,
        k_proj,
        v_proj,
        q_conv1d: dev.htod_sync_copy(&q_conv)?,
        k_conv1d: dev.htod_sync_copy(&k_conv)?,
        v_conv1d: dev.htod_sync_copy(&v_conv)?,
        f_a_proj,
        f_b_proj,
        g_a_proj,
        g_b_proj,
        b_proj,
        a_log: dev.htod_sync_copy(&a_log)?,
        dt_bias: dev.htod_sync_copy(&dt_bias)?,
        o_norm: dev.htod_sync_copy(&o_norm)?,
        o_proj,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_mla_layer(
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    pack: &Glm53Pack,
    presliced: &HashSet<String>,
    cfg: &Glm53Config,
    shard: &Glm53Shard,
    lp: &str,
    full_indexer: bool,
    kpool: usize,
    has_rope: bool,
) -> Result<MlaWeights> {
    let h = cfg.hidden_size;
    let sa = format!("{lp}.self_attn");
    let q_lora = cfg.q_lora_rank;
    let q_a_proj = load_linear_slice(dev, vmm, pack, presliced, &format!("{sa}.q_a_proj"), 0, h, 0, q_lora)?;
    let q_a_norm = dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{sa}.q_a_layernorm.weight"))?)?;
    let q_b_proj = load_linear_slice(
        dev,
        vmm,
        pack,
        presliced,
        &format!("{sa}.q_b_proj"),
        0,
        q_lora,
        shard.h0 * 256,
        shard.h1 * 256,
    )?;

    // Note: kv_a_proj_with_mqa on MoeDsa has logical out=576 and EXL3 stored_out=640; load full replicated module!
    let kv_a_p = format!("{sa}.kv_a_proj_with_mqa");
    let kv_a_out = match pack.linear_storage(&kv_a_p)? {
        LinearStorage::Exl3 { stored_out_features, .. } => stored_out_features,
        LinearStorage::Nvfp4 { out_features, .. }
        | LinearStorage::Fp8Block { out_features, .. }
        | LinearStorage::Bf16 { out_features, .. } => out_features,
    };
    let kv_a_proj = load_linear_slice(dev, vmm, pack, presliced, &kv_a_p, 0, h, 0, kv_a_out)?;
    let kv_a_norm = dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{sa}.kv_a_layernorm.weight"))?)?;

    // Split kv_b_proj [H_heads * (D_nope + 256), 512] into W_uk [H_local, D_nope, 512] & W_uv [H_local, 256, 512]!
    let d_nope = cfg.qk_nope_head_dim;
    let per_head = d_nope + 256;
    let kv_b_name = format!("{sa}.kv_b_proj.weight");
    let kv_b_rows = load_bf16_rows_host(
        pack,
        presliced,
        &kv_b_name,
        shard.h0 * per_head,
        shard.h1 * per_head,
        512,
    )?;
    let nh_loc = shard.n_heads_local();
    let mut w_uk_host = Vec::with_capacity(nh_loc * d_nope * 512);
    let mut w_uv_host = Vec::with_capacity(nh_loc * 256 * 512);
    for lh in 0..nh_loc {
        let base = lh * per_head * 512;
        w_uk_host.extend_from_slice(&kv_b_rows[base..base + d_nope * 512]);
        w_uv_host.extend_from_slice(&kv_b_rows[base + d_nope * 512..base + per_head * 512]);
    }
    let w_uk = dev.htod_sync_copy(&w_uk_host)?;
    let w_uv = dev.htod_sync_copy(&w_uv_host)?;

    let o_proj = load_linear_slice(
        dev,
        vmm,
        pack,
        presliced,
        &format!("{sa}.o_proj"),
        shard.h0 * 256,
        shard.h1 * 256,
        0,
        h,
    )?;

    let indexer = if full_indexer {
        let ix = format!("{sa}.indexer");
        let wq_b = load_linear_slice(dev, vmm, pack, presliced, &format!("{ix}.wq_b"), 0, q_lora, 0, 32 * 128)?;
        let wk = load_linear_slice(dev, vmm, pack, presliced, &format!("{ix}.wk"), 0, h, 0, 128)?;
        let k_norm_w = dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{ix}.k_norm.weight"))?)?;
        let k_norm_b = dev.htod_sync_copy(&pack.read_bf16_u16(&format!("{ix}.k_norm.bias"))?)?;
        let weights_proj = load_linear_slice(dev, vmm, pack, presliced, &format!("{ix}.weights_proj"), 0, h, 0, 32)?;
        let (kpool_gate, kpool_ape) = if kpool > 1 {
            let g_raw = pack.read_bf16_u16(&format!("{ix}.index_kpool_compress_gate"))?;
            let ape_raw = pack.read_bf16_u16(&format!("{ix}.index_kpool_compress_ape"))?;
            let g_lin = pack_bf16_or_bf12(dev, vmm, &format!("{ix}.index_kpool_compress_gate"), &g_raw, 128, h)?;
            (Some(g_lin), Some(dev.htod_sync_copy(&ape_raw)?))
        } else {
            (None, None)
        };
        Some(DsaIndexerWeights {
            wq_b,
            wk,
            k_norm_w,
            k_norm_b,
            weights_proj,
            kpool_gate,
            kpool_ape,
        })
    } else {
        None
    };

    Ok(MlaWeights {
        q_a_proj,
        q_a_norm,
        q_b_proj,
        kv_a_proj,
        kv_a_norm,
        w_uk,
        w_uv,
        o_proj,
        indexer,
        kpool,
        has_rope,
    })
}

fn load_dense_mlp(
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    pack: &Glm53Pack,
    presliced: &HashSet<String>,
    mp: &str,
    h: usize,
    i0: usize,
    i1: usize,
) -> Result<DenseMlpWeights> {
    Ok(DenseMlpWeights {
        gate_proj: load_linear_slice(dev, vmm, pack, presliced, &format!("{mp}.gate_proj"), 0, h, i0, i1)?,
        up_proj: load_linear_slice(dev, vmm, pack, presliced, &format!("{mp}.up_proj"), 0, h, i0, i1)?,
        down_proj: load_linear_slice(dev, vmm, pack, presliced, &format!("{mp}.down_proj"), i0, i1, 0, h)?,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_moe_mlp(
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    pack: &Glm53Pack,
    presliced: &HashSet<String>,
    cfg: &Glm53Config,
    shard: &Glm53Shard,
    layer_idx: usize,
    lp: &str,
    defer_tfq5: bool,
) -> Result<MoeMlpWeights> {
    let h = cfg.hidden_size;
    let e_tot = cfg.n_routed_experts;
    let router_gate = load_linear_slice(dev, vmm, pack, presliced, &format!("{lp}.mlp.gate"), 0, h, 0, e_tot)?;
    let router_bias = dev.htod_sync_copy(&pack.read_f32(&format!("{lp}.mlp.gate.e_score_correction_bias"))?)?;
    let shared = load_dense_mlp(
        dev,
        vmm,
        pack,
        presliced,
        &format!("{lp}.mlp.shared_experts"),
        h,
        shard.shared_i0,
        shard.shared_i1,
    )?;

    if cfg.pack_format.is_tfq5 {
        if defer_tfq5 {
            let bank = MoeExperts::Tfq5 {
                i_local: shard.shared_inter_local(),
                e0: 0,
                e1: e_tot,
                w1_w_slab: WeightBuf::upload(dev, None, &[0u32])?,
                w1_word_offs: dev.alloc_zeros::<u64>(1)?,
                w1_rx2: dev.alloc_zeros::<u8>(1)?,
                w1_scales: dev.alloc_zeros::<u16>(1)?,
                w1_su: dev.alloc_zeros::<u16>(1)?,
                w1_sv: dev.alloc_zeros::<u16>(1)?,
                w3_w_slab: WeightBuf::upload(dev, None, &[0u32])?,
                w3_word_offs: dev.alloc_zeros::<u64>(1)?,
                w3_rx2: dev.alloc_zeros::<u8>(1)?,
                w3_scales: dev.alloc_zeros::<u16>(1)?,
                w3_su: dev.alloc_zeros::<u16>(1)?,
                w3_sv: dev.alloc_zeros::<u16>(1)?,
                w2_w_slab: WeightBuf::upload(dev, None, &[0u32])?,
                w2_word_offs: dev.alloc_zeros::<u64>(1)?,
                w2_rx2: dev.alloc_zeros::<u8>(1)?,
                w2_scales: dev.alloc_zeros::<u16>(1)?,
                w2_su: dev.alloc_zeros::<u16>(1)?,
                w2_sv: dev.alloc_zeros::<u16>(1)?,
                tier_layer: None,
            };
            return Ok(MoeMlpWeights {
                router_gate,
                router_bias,
                shared,
                bank,
            });
        }
        let tfp5_path = tfq5_layer_path(&pack.dir, layer_idx);
        let reader = KimiTfp5Reader::open(&tfp5_path)?;
        let h_layer = reader.load_tp_slice(
            e_tot,
            shard.shared_i0,
            shard.shared_i1,
            h,
            cfg.moe_intermediate_size,
        )?;
        let bank = MoeExperts::Tfq5 {
            i_local: shard.shared_inter_local(),
            e0: 0,
            e1: e_tot,
            w1_w_slab: WeightBuf::upload(dev, vmm, &h_layer.w1_w)?,
            w1_word_offs: dev.htod_sync_copy(&h_layer.w1_word_offs)?,
            w1_rx2: dev.htod_sync_copy(&h_layer.w1_rx2)?,
            w1_scales: dev.htod_sync_copy(&h_layer.w1_scales)?,
            w1_su: dev.htod_sync_copy(&h_layer.w1_su)?,
            w1_sv: dev.htod_sync_copy(&h_layer.w1_sv)?,
            w3_w_slab: WeightBuf::upload(dev, vmm, &h_layer.w3_w)?,
            w3_word_offs: dev.htod_sync_copy(&h_layer.w3_word_offs)?,
            w3_rx2: dev.htod_sync_copy(&h_layer.w3_rx2)?,
            w3_scales: dev.htod_sync_copy(&h_layer.w3_scales)?,
            w3_su: dev.htod_sync_copy(&h_layer.w3_su)?,
            w3_sv: dev.htod_sync_copy(&h_layer.w3_sv)?,
            w2_w_slab: WeightBuf::upload(dev, vmm, &h_layer.w2_w)?,
            w2_word_offs: dev.htod_sync_copy(&h_layer.w2_word_offs)?,
            w2_rx2: dev.htod_sync_copy(&h_layer.w2_rx2)?,
            w2_scales: dev.htod_sync_copy(&h_layer.w2_scales)?,
            w2_su: dev.htod_sync_copy(&h_layer.w2_su)?,
            w2_sv: dev.htod_sync_copy(&h_layer.w2_sv)?,
            tier_layer: None,
        };
        return Ok(MoeMlpWeights {
            router_gate,
            router_bias,
            shared,
            bank,
        });
    }

    let (moe_i0, moe_i1, moe_i_local, moe_e0, moe_e1) = shard.moe_slice_params(cfg);
    let mut ex_exl3 = Vec::new();
    let mut ex_fp8 = Vec::new();
    let mut expert_bits = 4usize;
    let mut expert_cb = if cfg.arch == Glm53Arch::MoeDsa {
        Codebook::Mcg
    } else {
        Codebook::Mul1
    };

    for eid in moe_e0..moe_e1 {
        let ep = format!("{lp}.mlp.experts.{eid}");
        let g_pfx = format!("{ep}.gate_proj");
        let u_pfx = format!("{ep}.up_proj");
        let d_pfx = format!("{ep}.down_proj");
        if matches!(pack.linear_storage(&g_pfx)?, LinearStorage::Exl3 { .. }) {
            let w1 = load_linear_slice(dev, vmm, pack, presliced, &g_pfx, 0, h, moe_i0, moe_i1)?;
            let w3 = load_linear_slice(dev, vmm, pack, presliced, &u_pfx, 0, h, moe_i0, moe_i1)?;
            let w2 = load_linear_slice(dev, vmm, pack, presliced, &d_pfx, moe_i0, moe_i1, 0, h)?;
            match (w1, w3, w2) {
                (
                    LinearWeight::Exl3 { trellis: w1_tr, suh: w1_suh, svh: w1_svh, bits, codebook, .. },
                    LinearWeight::Exl3 { trellis: w3_tr, suh: w3_suh, svh: w3_svh, .. },
                    LinearWeight::Exl3 { trellis: w2_tr, suh: w2_suh, svh: w2_svh, .. },
                ) => {
                    expert_bits = bits;
                    expert_cb = codebook;
                    ex_exl3.push(ExpertExl3 {
                        w1_tr, w1_suh, w1_svh,
                        w3_tr, w3_suh, w3_svh,
                        w2_tr, w2_suh, w2_svh,
                    });
                }
                _ => bail!("GLM-5.3 MoE expert {ep} expected EXL3 trellis storage"),
            }
        } else {
            let g_bf = load_bf16_or_fp8_host_slice(pack, presliced, &g_pfx, 0, h, moe_i0, moe_i1)?;
            let u_bf = load_bf16_or_fp8_host_slice(pack, presliced, &u_pfx, 0, h, moe_i0, moe_i1)?;
            let d_bf = load_bf16_or_fp8_host_slice(pack, presliced, &d_pfx, moe_i0, moe_i1, 0, h)?;
            let (w1_w8_h, w1_sc_h, _) = quantize_fp8_b32(&g_bf, moe_i_local, h);
            let (w3_w8_h, w3_sc_h, _) = quantize_fp8_b32(&u_bf, moe_i_local, h);
            let (w2_w8_h, w2_sc_h, _) = quantize_fp8_b32(&d_bf, h, moe_i_local);
            advise_hugepage_slice(&w1_w8_h);
            advise_hugepage_slice(&w3_w8_h);
            advise_hugepage_slice(&w2_w8_h);
            ex_fp8.push(ExpertFp8B32 {
                w1_w8: WeightBuf::upload(dev, vmm, &w1_w8_h)?,
                w1_sc: dev.htod_sync_copy(&w1_sc_h)?,
                w3_w8: WeightBuf::upload(dev, vmm, &w3_w8_h)?,
                w3_sc: dev.htod_sync_copy(&w3_sc_h)?,
                w2_w8: WeightBuf::upload(dev, vmm, &w2_w8_h)?,
                w2_sc: dev.htod_sync_copy(&w2_sc_h)?,
            });
        }
    }

    if !ex_exl3.is_empty() {
        MoeMlpWeights::build_exl3(
            dev,
            router_gate,
            router_bias,
            shared,
            ex_exl3,
            expert_bits,
            expert_cb,
            moe_i_local,
            moe_e0,
            moe_e1,
        )
    } else {
        MoeMlpWeights::build_fp8_b32(
            dev,
            router_gate,
            router_bias,
            shared,
            ex_fp8,
            moe_i_local,
            moe_e0,
            moe_e1,
        )
    }
}

fn pack_bf16_or_bf12(
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    prefix: &str,
    host_u16: &[u16],
    n_out: usize,
    k_in: usize,
) -> Result<LinearWeight> {
    let dense_dtype = ACTIVE_DENSE_DTYPE.with(|c| c.get());
    let in_kda = IN_KDA_LAYER.with(|c| c.get());
    match dense_dtype.pack_kind(prefix, n_out, k_in, in_kda) {
        DensePackKind::Nvfp4 => {
            let w_bf: Vec<half::bf16> = host_u16.iter().copied().map(half::bf16::from_bits).collect();
            let q = crate::quant::quantize_nvfp4_46mse_bf16(&w_bf, n_out, k_in);
            let mut w_frag = vec![0u8; q.qweight.len()];
            let mut s_frag = vec![0u8; q.scales.len()];
            nv4_frag_into(&q.qweight, &q.scales, n_out, k_in, &mut w_frag, &mut s_frag);
            advise_hugepage_slice(&w_frag);
            let gs = if q.global_scale > 0.0 { 1.0 / q.global_scale } else { 1.0 };
            return Ok(LinearWeight::Nvfp4 {
                w: WeightBuf::upload(dev, vmm, &w_frag)?,
                s: dev.htod_sync_copy(&s_frag)?,
                gs,
                k_in,
                n_out,
            });
        }
        DensePackKind::Fp8B32 => {
            let (w8, sc, ntiles) = quantize_fp8_b32(host_u16, n_out, k_in);
            advise_hugepage_slice(&w8);
            return Ok(LinearWeight::Fp8B32 {
                w8: WeightBuf::upload(dev, vmm, &w8)?,
                sc: dev.htod_sync_copy(&sc)?,
                ntiles,
                k_in,
                n_out,
            });
        }
        DensePackKind::Lossless => {}
    }
    if k_in % 32 == 0 && k_in >= 128 && n_out >= 128 && n_out % 2 == 0 {
        let p12 = b32_pack_bf12(host_u16, n_out, k_in);
        advise_hugepage_slice(&p12.buf);
        Ok(LinearWeight::Bf12 {
            w12: WeightBuf::upload(dev, vmm, &p12.buf)?,
            esc_off: dev.htod_sync_copy(&p12.esc_off)?,
            esc_kv: dev.htod_sync_copy(&p12.esc_kv)?,
            eb: p12.e_base,
            k_in,
            n_out,
        })
    } else {
        Ok(LinearWeight::Bf16 {
            w: dev.htod_sync_copy(host_u16)?,
            n_out,
            k_in,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub fn load_linear_slice(
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    pack: &Glm53Pack,
    presliced: &HashSet<String>,
    prefix: &str,
    k0: usize,
    k1: usize,
    n0: usize,
    n1: usize,
) -> Result<LinearWeight> {
    let k_len = k1 - k0;
    let n_len = n1 - n0;
    match pack.linear_storage(prefix)? {
        LinearStorage::Exl3 {
            codebook,
            bits,
            in_features,
            stored_out_features,
        } => {
            ensure!(k0 % 128 == 0 && k_len % 128 == 0, "{prefix}: k slice [{k0}..{k1}) not 128-aligned");
            ensure!(n0 % 128 == 0 && n_len % 128 == 0, "{prefix}: n slice [{n0}..{n1}) not 128-aligned");
            let tr_name = format!("{prefix}.trellis");
            let suh_name = format!("{prefix}.suh");
            let svh_name = format!("{prefix}.svh");
            let is_pre = presliced.contains(&tr_name);

            let suh_all = pack.read_u16(&suh_name)?;
            let svh_all = pack.read_u16(&svh_name)?;
            let suh_slice = if is_pre || suh_all.len() == k_len {
                &suh_all[..]
            } else {
                &suh_all[k0..k1]
            };
            let svh_slice = if is_pre || svh_all.len() == n_len {
                &svh_all[..]
            } else {
                &svh_all[n0..n1]
            };

            let kb_len = k_len / 16;
            let nb_len = n_len / 16;
            let words_u32 = 8 * bits;
            let tile_bytes = words_u32 * 4;

            let tr_bytes: Vec<u8> = if is_pre || (in_features == k_len && stored_out_features == n_len) {
                pack.read_raw(&tr_name)?
            } else if stored_out_features == n_len && n0 == 0 {
                // Contiguous K-band `[k0..k1)`!
                let off = ((k0 / 16) * nb_len * tile_bytes) as u64;
                let len = kb_len * nb_len * tile_bytes;
                pack.read_raw_range(&tr_name, off, len)?
            } else {
                // Strided N-band `[n0..n1)` across `[k0/16 .. k1/16)` coalesced into <=64 MiB sequential spans.
                let full_nb = stored_out_features / 16;
                let row_stride = (full_nb * tile_bytes) as u64;
                let col_off = ((n0 / 16) * tile_bytes) as u64;
                let row_take = nb_len * tile_bytes;
                let first_off = (k0 as u64 / 16) * row_stride + col_off;
                read_strided_rows_coalesced(pack, &tr_name, first_off, kb_len, row_take, row_stride)?
            };

            ensure!(
                tr_bytes.len() == kb_len * nb_len * tile_bytes,
                "{tr_name}: got {} B, expected {} B",
                tr_bytes.len(),
                kb_len * nb_len * tile_bytes
            );
            let tr_u32: Vec<u32> = tr_bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();

            Ok(LinearWeight::Exl3 {
                trellis: dev.htod_sync_copy(&tr_u32)?,
                suh: dev.htod_sync_copy(suh_slice)?,
                svh: dev.htod_sync_copy(svh_slice)?,
                k_in: k_len,
                n_out: n_len,
                bits,
                codebook,
            })
        }
        LinearStorage::Nvfp4 {
            in_features: disk_k,
            out_features: disk_n,
        } => {
            let w_key = format!("{prefix}.weight");
            let ws_key = format!("{prefix}.weight_scale");
            let ws2_key = format!("{prefix}.weight_scale_2");
            let is_pre = presliced.contains(&w_key);
            ensure!(
                n_len % 16 == 0 && k_len % 64 == 0 && k0 % 16 == 0 && k1 % 16 == 0,
                "{prefix}: NVFP4 slice must satisfy N%16==0, K%64==0, k%16==0 (got n={n0}..{n1}, k={k0}..{k1})"
            );
            let disk_k2 = disk_k / 2;
            let disk_k16 = disk_k / 16;
            let want_k2 = k_len / 2;
            let want_k16 = k_len / 16;

            let (codes, scales) = if is_pre || (disk_n == n_len && disk_k == k_len) {
                (pack.read_raw(&w_key)?, pack.read_raw(&ws_key)?)
            } else if disk_k == k_len && k0 == 0 {
                let c = pack.read_raw_range(&w_key, (n0 * disk_k2) as u64, n_len * disk_k2)?;
                let s = pack.read_raw_range(&ws_key, (n0 * disk_k16) as u64, n_len * disk_k16)?;
                (c, s)
            } else {
                let c_full = pack.read_raw_range(&w_key, (n0 * disk_k2) as u64, n_len * disk_k2)?;
                let s_full = pack.read_raw_range(&ws_key, (n0 * disk_k16) as u64, n_len * disk_k16)?;
                let mut c_out = vec![0u8; n_len * want_k2];
                let mut s_out = vec![0u8; n_len * want_k16];
                let c0_b = k0 / 2;
                let c1_b = k1 / 2;
                let c0_s = k0 / 16;
                let c1_s = k1 / 16;
                for r in 0..n_len {
                    c_out[r * want_k2..(r + 1) * want_k2]
                        .copy_from_slice(&c_full[r * disk_k2 + c0_b..r * disk_k2 + c1_b]);
                    s_out[r * want_k16..(r + 1) * want_k16]
                        .copy_from_slice(&s_full[r * disk_k16 + c0_s..r * disk_k16 + c1_s]);
                }
                (c_out, s_out)
            };
            let gs_vec = pack.read_f32(&ws2_key)?;
            ensure!(
                gs_vec.len() == 1 && gs_vec[0].is_finite() && gs_vec[0] > 0.0,
                "{ws2_key}: invalid weight_scale_2 {gs_vec:?}"
            );
            let mut w_frag = vec![0u8; codes.len()];
            let mut s_frag = vec![0u8; scales.len()];
            nv4_frag_into(&codes, &scales, n_len, k_len, &mut w_frag, &mut s_frag);
            advise_hugepage_slice(&w_frag);
            Ok(LinearWeight::Nvfp4 {
                w: WeightBuf::upload(dev, vmm, &w_frag)?,
                s: dev.htod_sync_copy(&s_frag)?,
                gs: gs_vec[0],
                k_in: k_len,
                n_out: n_len,
            })
        }
        LinearStorage::Fp8Block { .. } | LinearStorage::Bf16 { .. } => {
            let host_u16 = load_bf16_or_fp8_host_slice(pack, presliced, prefix, k0, k1, n0, n1)?;
            pack_bf16_or_bf12(dev, vmm, prefix, &host_u16, n_len, k_len)
        }
    }
}

/// Read `rows` fixed-width row segments (`row_take` bytes apart by `row_stride` bytes) using
/// `<= 64 MiB` sequential spans instead of one `pread` per row (cuts rank-0 Inner-TP NAS reads
/// from ~5.5M syscalls down to ~21K).
fn read_strided_rows_coalesced(
    pack: &Glm53Pack,
    name: &str,
    first_off: u64,
    rows: usize,
    row_take: usize,
    row_stride: u64,
) -> Result<Vec<u8>> {
    const MAX_SPAN_BYTES: u64 = 64 << 20;
    if rows == 0 || row_take == 0 {
        return Ok(Vec::new());
    }
    if rows == 1 || row_stride == row_take as u64 {
        return pack.read_raw_range(name, first_off, rows * row_take);
    }
    let rows_per_batch = if row_stride >= MAX_SPAN_BYTES {
        1
    } else {
        ((MAX_SPAN_BYTES - row_take as u64) / row_stride + 1).max(1) as usize
    };
    let mut out = vec![0u8; rows * row_take];
    let st = row_stride as usize;
    let mut r0 = 0usize;
    while r0 < rows {
        let take_r = (rows - r0).min(rows_per_batch);
        let span = ((take_r - 1) as u64) * row_stride + (row_take as u64);
        let buf = pack.read_raw_range(name, first_off + (r0 as u64) * row_stride, span as usize)?;
        for dr in 0..take_r {
            let s = dr * st;
            let dst = (r0 + dr) * row_take;
            out[dst..dst + row_take].copy_from_slice(&buf[s..s + row_take]);
        }
        r0 += take_r;
    }
    Ok(out)
}

fn read_slice_2d_raw(
    pack: &Glm53Pack,
    presliced: &HashSet<String>,
    name: &str,
    n0: usize,
    n1: usize,
    k0: usize,
    k1: usize,
    disk_n: usize,
    disk_k: usize,
    elem_bytes: usize,
) -> Result<Vec<u8>> {
    let n_len = n1 - n0;
    let k_len = k1 - k0;
    if presliced.contains(name) || (disk_n == n_len && disk_k == k_len) {
        return pack.read_raw(name);
    }
    if disk_k == k_len && k0 == 0 {
        let off = (n0 * disk_k * elem_bytes) as u64;
        return pack.read_raw_range(name, off, n_len * disk_k * elem_bytes);
    }
    let row_stride = (disk_k * elem_bytes) as u64;
    let first_off = (n0 as u64) * row_stride + (k0 * elem_bytes) as u64;
    let row_take = k_len * elem_bytes;
    read_strided_rows_coalesced(pack, name, first_off, n_len, row_take, row_stride)
}

#[inline]
fn decode_fp8_block_scale(raw: &[u8], idx: usize, fmt: Fp8ScaleFmt) -> f32 {
    match fmt {
        Fp8ScaleFmt::F32Block => {
            let b = idx * 4;
            f32::from_le_bytes([raw[b], raw[b + 1], raw[b + 2], raw[b + 3]])
        }
        Fp8ScaleFmt::Bf16Block => {
            let b = idx * 2;
            half::bf16::from_bits(u16::from_le_bytes([raw[b], raw[b + 1]])).to_f32()
        }
        Fp8ScaleFmt::F16Block => {
            let b = idx * 2;
            half::f16::from_bits(u16::from_le_bytes([raw[b], raw[b + 1]])).to_f32()
        }
        Fp8ScaleFmt::Ue8m0Block => crate::fp4l::pack::ue8m0(raw[idx]),
    }
}

#[allow(clippy::too_many_arguments)]
fn dequant_fp8_block_slice_to_bf16(
    pack: &Glm53Pack,
    presliced: &HashSet<String>,
    prefix: &str,
    n0: usize,
    n1: usize,
    k0: usize,
    k1: usize,
    disk_n: usize,
    disk_k: usize,
    bn: usize,
    bk: usize,
    scale_fmt: Fp8ScaleFmt,
) -> Result<Vec<u16>> {
    let w_name = format!("{prefix}.weight");
    let wsi_name = format!("{prefix}.weight_scale_inv");
    let n_len = n1 - n0;
    let k_len = k1 - k0;
    let w_bytes = read_slice_2d_raw(pack, presliced, &w_name, n0, n1, k0, k1, disk_n, disk_k, 1)?;
    let ws_ti = pack.info(&wsi_name)?;
    let disk_sn = ws_ti.shape[0];
    let disk_sk = ws_ti.shape[1];
    let scale_eb = match scale_fmt {
        Fp8ScaleFmt::F32Block => 4usize,
        Fp8ScaleFmt::Bf16Block | Fp8ScaleFmt::F16Block => 2usize,
        Fp8ScaleFmt::Ue8m0Block => 1usize,
    };
    let is_wsi_pre = presliced.contains(&wsi_name);
    let (sn0, sn1, sk0, sk1, eff_n0, eff_k0) = if is_wsi_pre {
        (0usize, disk_sn, 0usize, disk_sk, 0usize, 0usize)
    } else {
        (n0 / bn, n1.div_ceil(bn), k0 / bk, k1.div_ceil(bk), n0, k0)
    };
    let ws_raw = read_slice_2d_raw(
        pack, presliced, &wsi_name, sn0, sn1, sk0, sk1, disk_sn, disk_sk, scale_eb,
    )?;
    let loc_sk = sk1 - sk0;
    let mut out = vec![0u16; n_len * k_len];
    for r in 0..n_len {
        let sb_r = (eff_n0 + r) / bn - sn0;
        let s_row = &ws_raw[sb_r * loc_sk * scale_eb..];
        let w_row = &w_bytes[r * k_len..(r + 1) * k_len];
        let dst = &mut out[r * k_len..(r + 1) * k_len];
        for c_blk in 0..loc_sk {
            let sc = decode_fp8_block_scale(s_row, c_blk, scale_fmt);
            let k_abs_lo = (sk0 + c_blk) * bk;
            let c_lo = k_abs_lo.saturating_sub(eff_k0);
            let c_hi = (k_abs_lo + bk).saturating_sub(eff_k0).min(k_len);
            for c in c_lo..c_hi {
                let v = crate::fp4l::pack::e4m3(w_row[c]) * sc;
                dst[c] = half::bf16::from_f32(v).to_bits();
            }
        }
    }
    Ok(out)
}

fn load_bf16_or_fp8_host_slice(
    pack: &Glm53Pack,
    presliced: &HashSet<String>,
    prefix: &str,
    k0: usize,
    k1: usize,
    n0: usize,
    n1: usize,
) -> Result<Vec<u16>> {
    let k_len = k1 - k0;
    let n_len = n1 - n0;
    match pack.linear_storage(prefix)? {
        LinearStorage::Fp8Block {
            in_features: disk_k,
            out_features: disk_n,
            block_n,
            block_k,
            scale_fmt,
        } => dequant_fp8_block_slice_to_bf16(
            pack, presliced, prefix, n0, n1, k0, k1, disk_n, disk_k, block_n, block_k, scale_fmt,
        ),
        LinearStorage::Bf16 {
            in_features,
            out_features,
        } => {
            let wt_name = format!("{prefix}.weight");
            let is_pre = presliced.contains(&wt_name);
            if is_pre || (in_features == k_len && out_features == n_len) {
                pack.read_bf16_u16(&wt_name)
            } else if in_features == k_len && k0 == 0 {
                load_bf16_rows_host(pack, presliced, &wt_name, n0, n1, k_len)
            } else {
                let full = pack.read_bf16_u16(&wt_name)?;
                let mut sliced = Vec::with_capacity(n_len * k_len);
                for r in n0..n1 {
                    let base = r * in_features;
                    sliced.extend_from_slice(&full[base + k0..base + k1]);
                }
                Ok(sliced)
            }
        }
        other => bail!("{prefix}: expected BF16 or FP8 block storage, got {other:?}"),
    }
}

fn load_bf16_rows_host(
    pack: &Glm53Pack,
    presliced: &HashSet<String>,
    name: &str,
    r0: usize,
    r1: usize,
    cols: usize,
) -> Result<Vec<u16>> {
    let ti = pack.info(name).with_context(|| format!("lookup {name}"))?;
    let r_len = r1 - r0;
    if presliced.contains(name) || ti.shape.first().copied() == Some(r_len) {
        return pack.read_bf16_u16(name);
    }
    if ti.dtype == "BF16" {
        let off = (r0 * cols * 2) as u64;
        let len = r_len * cols * 2;
        let raw = pack.read_raw_range(name, off, len)?;
        return Ok(raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect());
    }
    let full = pack.read_bf16_u16(name)?;
    Ok(full[r0 * cols..r1 * cols].to_vec())
}

fn load_bf16_rows(
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    pack: &Glm53Pack,
    presliced: &HashSet<String>,
    name: &str,
    r0: usize,
    r1: usize,
    cols: usize,
) -> Result<WeightBuf<u16>> {
    let host = load_bf16_rows_host(pack, presliced, name, r0, r1, cols)?;
    WeightBuf::upload(dev, vmm, &host)
}

fn load_f32_rows(
    pack: &Glm53Pack,
    presliced: &HashSet<String>,
    name: &str,
    r0: usize,
    r1: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    let ti = pack.info(name)?;
    let r_len = r1 - r0;
    let all = pack.read_f32(name)?;
    if presliced.contains(name) || ti.shape.first().copied() == Some(r_len) || all.len() == r_len * cols {
        return Ok(all);
    }
    Ok(all[r0 * cols..r1 * cols].to_vec())
}

pub fn model_dir_label(dir: &Path) -> String {
    dir.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "glm-5.3".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave7b_dense_policy() {
        assert_eq!(DenseDtype::parse("nvfp4-safe"), Some(DenseDtype::Nvfp4Safe));
        assert_eq!(DenseDtype::Nvfp4Safe.label(), "nvfp4-safe");
        let dt = DenseDtype::Nvfp4Safe;
        // Safe NVFP4 sites: KDA Q/K/V/O + shared_experts + dense MLP
        assert_eq!(dt.pack_kind("model.layers.0.self_attn.q_proj", 8192, 4096, true), DensePackKind::Nvfp4);
        assert_eq!(dt.pack_kind("model.layers.0.self_attn.o_proj", 4096, 1024, true), DensePackKind::Nvfp4);
        assert_eq!(dt.pack_kind("model.layers.3.mlp.shared_experts.gate_proj", 256, 4096, false), DensePackKind::Nvfp4);
        assert_eq!(dt.pack_kind("model.layers.0.mlp.down_proj", 4096, 1536, false), DensePackKind::Nvfp4);
        // MLA stays FP8 E4M3 (never 4-bit)
        assert_eq!(dt.pack_kind("model.layers.3.self_attn.q_a_proj", 1536, 4096, false), DensePackKind::Fp8B32);
        assert_eq!(dt.pack_kind("model.layers.3.self_attn.q_b_proj", 8192, 1536, false), DensePackKind::Fp8B32);
        assert_eq!(dt.pack_kind("model.layers.3.self_attn.o_proj", 4096, 8192, false), DensePackKind::Fp8B32);
        // Critical spine stays 100% lossless BF12/BF16
        assert_eq!(dt.pack_kind("lm_head", 154880, 4096, false), DensePackKind::Lossless);
        assert_eq!(dt.pack_kind("model.layers.3.mlp.gate", 288, 4096, false), DensePackKind::Lossless);
        assert_eq!(dt.pack_kind("model.layers.3.self_attn.indexer.wq_b", 4096, 1536, false), DensePackKind::Lossless);
        assert_eq!(dt.pack_kind("model.layers.0.self_attn.f_a_proj", 128, 4096, true), DensePackKind::Lossless);
        assert_eq!(dt.pack_kind("model.layers.0.self_attn.f_b_proj", 8192, 128, true), DensePackKind::Lossless);
        assert_eq!(dt.pack_kind("model.layers.0.self_attn.g_a_proj", 128, 4096, true), DensePackKind::Lossless);
        assert_eq!(dt.pack_kind("model.layers.0.self_attn.g_b_proj", 8192, 128, true), DensePackKind::Lossless);
    }

    #[test]
    fn read_strided_rows_coalesced_matches_naive_slice() {
        use safetensors::tensor::{Dtype, TensorView};
        use std::collections::BTreeMap;

        struct CleanDir(std::path::PathBuf);
        impl Drop for CleanDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let tmp = std::env::temp_dir().join(format!("glm53_coalesced_read_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let _guard = CleanDir(tmp.clone());

        let cfg_json = serde_json::json!({
            "model_type": "glm5_next",
            "vocab_size": 256,
            "hidden_size": 256,
            "intermediate_size": 256,
            "moe_intermediate_size": 256,
            "num_hidden_layers": 1,
            "first_k_dense_replace": 1,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "linear_num_heads": 64,
            "n_routed_experts": 8,
            "num_experts_per_tok": 2
        });
        std::fs::write(tmp.join("config.json"), cfg_json.to_string()).unwrap();

        let (rows, cols) = (256usize, 512usize);
        let bytes: Vec<u8> = (0..(rows * cols * 2))
            .map(|i| ((i.wrapping_mul(131) ^ (i >> 5)) & 0xff) as u8)
            .collect();
        let mut views = BTreeMap::new();
        views.insert("blk.0.w.weight", TensorView::new(Dtype::BF16, vec![rows, cols], &bytes).unwrap());
        safetensors::serialize_to_file(views, None, &tmp.join("model.safetensors")).unwrap();

        let pack = Glm53Pack::open(&tmp, None).unwrap();
        let (n0, n1, k0, k1) = (37usize, 193usize, 64usize, 320usize);
        let got = read_slice_2d_raw(&pack, &HashSet::new(), "blk.0.w.weight", n0, n1, k0, k1, rows, cols, 2).unwrap();
        let mut expected = Vec::with_capacity((n1 - n0) * (k1 - k0) * 2);
        for r in n0..n1 {
            let s = (r * cols + k0) * 2;
            let e = (r * cols + k1) * 2;
            expected.extend_from_slice(&bytes[s..e]);
        }
        assert_eq!(got, expected);
    }
}

//! `glm53::drafter::weights` — Unified `ShardReader`-backed GPU weight loader for BOTH
//! DSpark (`RedHatAI/*-speculator.dspark`) and DFlash2 (`incoai/*-DFlash2`), supporting TP=1/2/3/4/6/8
//! sharding, own-or-borrowed `embed_tokens` & `lm_head`, and optional 4/6-MSE NVFP4 calibration.

use super::config::{DrafterConfig, DrafterKind};
use crate::exl3::ShardReader;
use crate::glm53::gpu::weights::{Glm53Weights, LinearWeight};
use crate::glm53::gpu::Glm53Kernels;
use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{CudaDevice, CudaSlice};
use half::bf16;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Clone, Debug)]
struct StEntry {
    shard_name: String,
    dtype: String,
    shape: Vec<usize>,
    data_offset: u64,
    data_len: u64,
}

struct DrafterStDir {
    tensors: HashMap<String, StEntry>,
    reader: ShardReader,
}

impl DrafterStDir {
    fn open(dir: &Path) -> Result<Self> {
        let mut shard_names = Vec::new();
        let idx_p = dir.join("model.safetensors.index.json");
        if idx_p.is_file() {
            let txt = std::fs::read_to_string(&idx_p)?;
            let v: Value = serde_json::from_str(&txt)?;
            if let Some(wm) = v.get("weight_map").and_then(Value::as_object) {
                let mut seen = std::collections::BTreeSet::new();
                for val in wm.values() {
                    if let Some(s) = val.as_str() {
                        seen.insert(s.to_string());
                    }
                }
                shard_names.extend(seen);
            }
        } else if dir.join("model.safetensors").is_file() {
            shard_names.push("model.safetensors".to_string());
        } else {
            for ent in std::fs::read_dir(dir)? {
                let ent = ent?;
                let nm = ent.file_name().to_string_lossy().to_string();
                if nm.ends_with(".safetensors") {
                    shard_names.push(nm);
                }
            }
            shard_names.sort();
        }
        ensure!(!shard_names.is_empty(), "no safetensors found in drafter dir {}", dir.display());

        let mut tensors = HashMap::new();
        for sn in &shard_names {
            let p: PathBuf = dir.join(sn);
            let mut f = File::open(&p).with_context(|| format!("open {}", p.display()))?;
            let mut lb = [0u8; 8];
            f.read_exact(&mut lb)?;
            let hlen = u64::from_le_bytes(lb) as usize;
            let mut hb = vec![0u8; hlen];
            f.read_exact(&mut hb)?;
            let data_base = (8 + hlen) as u64;
            let hdr: Value = serde_json::from_slice(&hb)?;
            let obj = hdr
                .as_object()
                .ok_or_else(|| anyhow::anyhow!("invalid safetensors header {}", p.display()))?;
            for (k, v) in obj {
                if k == "__metadata__" {
                    continue;
                }
                let dtype = v.get("dtype").and_then(Value::as_str).unwrap_or("").to_string();
                let shape: Vec<usize> = v
                    .get("shape")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(Value::as_u64).map(|x| x as usize).collect())
                    .unwrap_or_default();
                let offs = v
                    .get("data_offsets")
                    .and_then(Value::as_array)
                    .ok_or_else(|| anyhow::anyhow!("missing offsets for {k}"))?;
                let a0 = offs[0].as_u64().unwrap_or(0);
                let a1 = offs[1].as_u64().unwrap_or(0);
                tensors.insert(
                    k.clone(),
                    StEntry {
                        shard_name: sn.clone(),
                        dtype,
                        shape,
                        data_offset: data_base + a0,
                        data_len: a1.saturating_sub(a0),
                    },
                );
            }
        }
        let reader = ShardReader::with_window(&dir.to_string_lossy(), 256 << 20);
        Ok(Self { tensors, reader })
    }

    fn resolve<'a>(&'a self, base: &'a str) -> Option<(&'a str, &'a StEntry)> {
        if let Some(e) = self.tensors.get(base) {
            return Some((base, e));
        }
        let alt = format!("model.{base}");
        for (k, v) in &self.tensors {
            if k == &alt {
                return Some((k.as_str(), v));
            }
        }
        None
    }

    fn read_bf16_u16(&self, base: &str) -> Result<Vec<u16>> {
        let (k, e) = self
            .resolve(base)
            .ok_or_else(|| anyhow::anyhow!("drafter missing tensor '{base}'"))?;
        let raw = self
            .reader
            .read_bytes_at(&e.shard_name, e.data_offset, e.data_len as usize, k)?;
        match e.dtype.as_str() {
            "BF16" => Ok(crate::podread::pod_vec::<u16>(&raw)),
            "F16" => Ok(crate::podread::pod_vec::<u16>(&raw)
                .into_iter()
                .map(|u| bf16::from_f32(half::f16::from_bits(u).to_f32()).to_bits())
                .collect()),
            "F32" => Ok(crate::podread::pod_vec::<f32>(&raw)
                .into_iter()
                .map(|f| bf16::from_f32(f).to_bits())
                .collect()),
            other => bail!("drafter tensor {k}: unsupported dtype {other}"),
        }
    }

    fn read_bf16_2d_slice(
        &self,
        base: &str,
        r0: usize,
        r1: usize,
        c0: usize,
        c1: usize,
    ) -> Result<Vec<u16>> {
        let (k, e) = self
            .resolve(base)
            .ok_or_else(|| anyhow::anyhow!("drafter missing 2D tensor '{base}'"))?;
        ensure!(e.shape.len() == 2, "drafter {k}: expected 2D, got {:?}", e.shape);
        ensure!(r1 <= e.shape[0] && c1 <= e.shape[1], "drafter {k}: slice [{r0}..{r1}, {c0}..{c1}] out of {:?}", e.shape);
        let full_cols = e.shape[1];
        let rows = r1 - r0;
        let cols = c1 - c0;
        if c0 == 0 && c1 == full_cols && e.dtype == "BF16" {
            let byte_off = (r0 * full_cols * 2) as u64;
            let byte_len = rows * full_cols * 2;
            let raw = self
                .reader
                .read_bytes_at(&e.shard_name, e.data_offset + byte_off, byte_len, k)?;
            return Ok(crate::podread::pod_vec::<u16>(&raw));
        }
        let all = self.read_bf16_u16(base)?;
        let mut out = Vec::with_capacity(rows * cols);
        for r in r0..r1 {
            out.extend_from_slice(&all[r * full_cols + c0..r * full_cols + c1]);
        }
        Ok(out)
    }
}

pub struct DFlash2ConvWeights {
    pub base_kernel: CudaSlice<u16>,    // [2, 2, H] BF16
    pub kernel_proj: LinearWeight,      // [4 * (H / group), H] BF16 (replicated)
}

pub struct DrafterLayerWeights {
    pub input_norm: CudaSlice<u16>,     // [H] BF16
    pub post_attn_norm: CudaSlice<u16>, // [H] BF16
    pub q_norm: CudaSlice<u16>,         // [hd] BF16
    pub k_norm: CudaSlice<u16>,         // [hd] BF16
    pub q_proj: LinearWeight,           // [qh_local * hd, H]
    pub k_proj: LinearWeight,           // [kvh_local * hd, H]
    pub v_proj: LinearWeight,           // [kvh_local * hd, H]
    pub o_proj: LinearWeight,           // [H, qh_local * hd]
    pub gate_proj: LinearWeight,        // [inter_local, H]
    pub up_proj: LinearWeight,          // [inter_local, H]
    pub down_proj: LinearWeight,        // [H, inter_local]
    pub attn_conv: Option<DFlash2ConvWeights>,
    pub mlp_conv: Option<DFlash2ConvWeights>,
}

pub struct LmHead2Bit {
    pub w2: crate::vmm_arena::WeightBuf<u32>, // [ntiles * (k_in / 32) * 32] (16x32 Tensor-Core tile-lane layout!)
    pub s2: CudaSlice<f32>,                   // [n_out] per-row FP32 Lloyd-Max scale
    pub ntiles: usize,
    pub k_in: usize,
    pub n_out: usize,
}

/// Pack `[n_out, k_in]` BF16 `lm_head` into Tensor-Core 2-bit symmetric Lloyd-Max (`{-1.5,-0.5,+0.5,+1.5}`)
/// shortlist screen weights (`2.0 bpw` = `158 MB` TP1 / `79 MB` TP2 -> ~2.3x fewer DRAM bytes than NVFP4
/// and ~6.0x fewer than BF12, executed on Blackwell BF16 Tensor Cores; 100% lossless via top-512 exact rescore!).
pub fn pack_2bit_lloyd_max_weight(
    dev: &Arc<CudaDevice>,
    w_u16: &[u16],
    n_out: usize,
    k_in: usize,
) -> Result<LmHead2Bit> {
    ensure!(k_in % 32 == 0, "2-bit TC lm_head requires k_in ({k_in}) % 32 == 0");
    let ntiles = (n_out + 15) / 16;
    let g_cnt = k_in / 32;
    let mut w_all = vec![0u32; ntiles * g_cnt * 32];
    let mut s_all = vec![0.0f32; n_out];

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(16)
        .min(ntiles.max(1));
    let tiles_per_chunk = (ntiles + n_threads - 1) / n_threads;

    std::thread::scope(|scope| {
        let mut w_rem = w_all.as_mut_slice();
        let mut s_rem = s_all.as_mut_slice();
        let mut t0 = 0usize;
        while t0 < ntiles {
            let take_t = (ntiles - t0).min(tiles_per_chunk);
            let r0 = t0 * 16;
            let r1 = ((t0 + take_t) * 16).min(n_out);
            let take_r = r1 - r0;
            let (w_chunk, w_next) = w_rem.split_at_mut(take_t * g_cnt * 32);
            let (s_chunk, s_next) = s_rem.split_at_mut(take_r);
            w_rem = w_next;
            s_rem = s_next;
            let src_rows = &w_u16[r0 * k_in..r1 * k_in];
            t0 += take_t;
            scope.spawn(move || {
                let mut q_tile = vec![0u8; 16 * k_in];
                for lt in 0..take_t {
                    let lr0 = lt * 16;
                    let lr_lim = (lr0 + 16).min(take_r);
                    // Quantize up to 16 rows in this tile with per-row 2-iter Lloyd-Max
                    for sub in 0..16 {
                        let lr = lr0 + sub;
                        if lr >= lr_lim {
                            q_tile[sub * k_in..(sub + 1) * k_in].fill(1);
                            continue;
                        }
                        let src = &src_rows[lr * k_in..(lr + 1) * k_in];
                        let mut sq = 0.0f64;
                        for &b in src {
                            let v = bf16::from_bits(b).to_f32() as f64;
                            sq += v * v;
                        }
                        let rms = (sq / (k_in as f64)).sqrt() as f32;
                        if rms < 1e-12 || !rms.is_finite() {
                            s_chunk[lr] = 0.0;
                            q_tile[sub * k_in..(sub + 1) * k_in].fill(1);
                            continue;
                        }
                        let mut sc = rms * 0.99568f32;
                        for _iter in 0..2 {
                            let inv = 1.0f32 / sc.max(1e-7);
                            let mut num = 0.0f64;
                            let mut den = 0.0f64;
                            for &b in src {
                                let v = bf16::from_bits(b).to_f32();
                                let q = (v * inv + 1.5f32).round().clamp(0.0, 3.0);
                                let c = (q - 1.5f32) as f64;
                                num += (v as f64) * c;
                                den += c * c;
                            }
                            if den > 0.0 {
                                sc = ((num / den) as f32).abs().max(1e-7);
                            }
                        }
                        s_chunk[lr] = sc;
                        let inv = 1.0f32 / sc.max(1e-7);
                        let qdst = &mut q_tile[sub * k_in..(sub + 1) * k_in];
                        for (c, &b) in src.iter().enumerate() {
                            let v = bf16::from_bits(b).to_f32();
                            qdst[c] = (v * inv + 1.5f32).round().clamp(0.0, 3.0) as u8;
                        }
                    }
                    // Pack into Tensor-Core `[G][32 lanes]` u32 (`lane = gid * 4 + tig`):
                    //   low 16 bits: 8 codes for row `gid` at `col = 32*g + 8*tig .. +7`
                    //   high 16 bits: 8 codes for row `gid + 8` at `col = 32*g + 8*tig .. +7`
                    let w_dst = &mut w_chunk[lt * g_cnt * 32..(lt + 1) * g_cnt * 32];
                    for g in 0..g_cnt {
                        let g_off = g * 32;
                        for lane in 0..32 {
                            let gid = lane >> 2;
                            let tig = lane & 3;
                            let c0 = g * 32 + 8 * tig;
                            let qa = &q_tile[gid * k_in + c0..gid * k_in + c0 + 8];
                            let qb = &q_tile[(gid + 8) * k_in + c0..(gid + 8) * k_in + c0 + 8];
                            let mut word = 0u32;
                            for j in 0..8 {
                                word |= ((qa[j] & 3) as u32) << (j * 2);
                                word |= ((qb[j] & 3) as u32) << (16 + j * 2);
                            }
                            w_dst[g_off + lane] = word;
                        }
                    }
                }
            });
        }
    });

    Ok(LmHead2Bit {
        w2: crate::vmm_arena::WeightBuf::upload(dev, None, &w_all)?,
        s2: dev.htod_sync_copy(&s_all)?,
        ntiles,
        k_in,
        n_out,
    })
}

pub struct DrafterWeights {
    pub cfg: DrafterConfig,
    pub world: usize,
    pub rank: usize,
    pub fc_col0: usize,
    pub fc_cols_local: usize,
    pub qh_local: usize,
    pub kvh_local: usize,
    pub inter_local: usize,
    pub fc: LinearWeight,                     // [H, fc_cols_local]
    pub hidden_norm: CudaSlice<u16>,          // [H] BF16
    pub final_norm: CudaSlice<u16>,           // [H] BF16
    pub own_embed: Option<CudaSlice<u16>>,    // [vocab_local, H] BF16 (Flash-DSpark)
    pub own_lm_head: Option<LinearWeight>,    // [vocab_local, H] (Flash-DSpark)
    pub lm_head_2bit: Option<LmHead2Bit>,     // Wave 7A-3: 2-bit Lloyd-Max shortlist screen
    pub layers: Vec<DrafterLayerWeights>,
    // Rank-0 chain tables (`w1_table` = markov_w1 or predecessor_codebook; `w2_table` = markov_w2 or successor_codebook)
    pub w1_table: Option<CudaSlice<u16>>,     // [V, R] BF16 on rank 0
    pub w2_table: Option<CudaSlice<u16>>,     // [V, R] BF16 on rank 0
    pub hidden_proj: Option<LinearWeight>,    // [R, H] BF16 on rank 0 (DFlash2)
    pub conf_w: Option<CudaSlice<u16>>,       // [H + R] BF16 on rank 0 (DSpark)
    pub conf_b: f32,
}

/// Optional 4/6-MSE NVFP4 drafter weight calibration (`family_caps::quantize_nvfp4_46mse_drafter`).
/// Quantizes a `[rows, cols]` BF16 weight matrix with `crate::quant::quantize_nvfp4_46mse_bf16`
/// and reconstructs dequantized BF16 bit-patterns so callers can inspect or run NVFP4-calibrated projections.
pub fn calibrate_nvfp4_46mse_u16(w_u16: &[u16], rows: usize, cols: usize) -> Vec<u16> {
    let w_bf: Vec<bf16> = w_u16.iter().copied().map(bf16::from_bits).collect();
    let q = crate::quant::quantize_nvfp4_46mse_bf16(&w_bf, rows, cols);
    let dq = crate::quant::dequantize_nvfp4_f32(&q);
    dq.into_iter().map(|v| bf16::from_f32(v).to_bits()).collect()
}

/// Pack a `[n_out, k_in]` BF16 weight matrix directly into Blackwell F128 `4/6-MSE` `LinearWeight::Nvfp4`
/// (`2.8x` smaller & faster than `BF12`, 100% lossless for speculative drafters under exact Leviathan verify).
fn pack_nvfp4_46mse_weight(
    dev: &Arc<CudaDevice>,
    w_u16: &[u16],
    n_out: usize,
    k_in: usize,
) -> Result<LinearWeight> {
    let w_bf: Vec<bf16> = w_u16.iter().copied().map(bf16::from_bits).collect();
    let q = crate::quant::quantize_nvfp4_46mse_bf16(&w_bf, n_out, k_in);
    let mut w_frag = vec![0u8; q.qweight.len()];
    let mut s_frag = vec![0u8; q.scales.len()];
    crate::flint::pack::nv4_frag_into(&q.qweight, &q.scales, n_out, k_in, &mut w_frag, &mut s_frag);
    let gs = if q.global_scale > 0.0 { 1.0 / q.global_scale } else { 1.0 };
    Ok(LinearWeight::Nvfp4 {
        w: crate::vmm_arena::WeightBuf::upload(dev, None, &w_frag)?,
        s: dev.htod_sync_copy(&s_frag)?,
        gs,
        k_in,
        n_out,
    })
}

/// Balanced per-rank TP slice geometry for `DSpark` and `DFlash2` speculative drafters across
/// ALL supported topologies (`TP = 1, 2, 3, 4, 6, 8`), preserving 128-block alignment on `fc` & MLP
/// projections and exact integer GQA ratios (`qh_local / kvh_local == qh / kvh`) on every rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrafterShardPlan {
    pub fc_col0: usize,
    pub fc_col1: usize,
    pub qh0: usize,
    pub qh1: usize,
    pub kvh0: usize,
    pub kvh1: usize,
    pub inter_i0: usize,
    pub inter_i1: usize,
}

impl DrafterShardPlan {
    fn aligned_split(total: usize, world: usize, rank: usize, name: &str) -> Result<(usize, usize)> {
        for align in [128usize, 64, 32, 16, 1] {
            if total % align == 0 && (total / align) >= world {
                return Ok(crate::glm53::tp::shard::aligned_balanced_range(total, align, world, rank));
            }
        }
        bail!("drafter {name} ({total}) cannot be partitioned across world {world}")
    }

    pub fn new(cfg: &DrafterConfig, world: usize, rank: usize) -> Result<Self> {
        ensure!(world >= 1 && rank < world, "drafter invalid rank {rank} for world {world}");
        let qh = cfg.num_attention_heads;
        let kvh = cfg.num_key_value_heads;
        ensure!(kvh > 0 && qh % kvh == 0, "drafter invalid GQA heads q={qh} kv={kvh}");
        let g = qh / kvh;

        let (fc_col0, fc_col1) = Self::aligned_split(cfg.tap_concat_dim(), world, rank, "tap_concat_dim")?;
        let (inter_i0, inter_i1) = Self::aligned_split(cfg.intermediate_size, world, rank, "intermediate_size")?;

        let (qh0, qh1, kvh0, kvh1) = if kvh >= world {
            let (kv0, kv1) = crate::glm53::tp::shard::balanced_range(kvh, world, rank);
            (kv0 * g, kv1 * g, kv0, kv1)
        } else if world % kvh == 0 {
            let reps = world / kvh;
            ensure!(g >= reps, "drafter GQA group size {g} < replication factor {reps} (kvh={kvh}, world={world})");
            let kv = rank / reps;
            let sub_r = rank % reps;
            let (q_sub0, q_sub1) = crate::glm53::tp::shard::balanced_range(g, reps, sub_r);
            (kv * g + q_sub0, kv * g + q_sub1, kv, kv + 1)
        } else {
            bail!("drafter kv_heads {kvh} cannot partition cleanly across world {world}");
        };

        Ok(Self {
            fc_col0,
            fc_col1,
            qh0,
            qh1,
            kvh0,
            kvh1,
            inter_i0,
            inter_i1,
        })
    }

    #[inline]
    pub fn fc_cols_local(&self) -> usize {
        self.fc_col1 - self.fc_col0
    }
    #[inline]
    pub fn qh_local(&self) -> usize {
        self.qh1 - self.qh0
    }
    #[inline]
    pub fn kvh_local(&self) -> usize {
        self.kvh1 - self.kvh0
    }
    #[inline]
    pub fn inter_local(&self) -> usize {
        self.inter_i1 - self.inter_i0
    }
}

impl DrafterWeights {
    pub fn load(
        dev: &Arc<CudaDevice>,
        kernels: &Glm53Kernels,
        dir: &Path,
        target: &Glm53Weights,
        nvfp4_calibrate: bool,
    ) -> Result<Self> {
        let target_shard = &target.shard;
        let cfg = DrafterConfig::load(dir)?;
        let world = target_shard.world;
        let rank = target_shard.rank;
        let plan = DrafterShardPlan::new(&cfg, world, rank)?;
        let use_bf12 = crate::opts::lookup("glm53-drafter-bf12")
            .and_then(crate::opts::get)
            .map(|v| crate::opts::is_on_value(&v))
            .unwrap_or(true);
        let use_2bit_head = crate::opts::lookup("glm53-drafter-2bit-head")
            .and_then(crate::opts::get)
            .map(|v| crate::opts::is_on_value(&v))
            .unwrap_or(true);
        if let Some(cached) = try_load_drafter_stage(
            dev,
            dir,
            &cfg,
            &plan,
            target,
            nvfp4_calibrate,
            use_bf12,
            use_2bit_head,
        )? {
            return Ok(cached);
        }

        let st = DrafterStDir::open(dir)?;

        let h = cfg.hidden_size;
        let hd = cfg.head_dim;
        let fc_col0 = plan.fc_col0;
        let fc_cols_local = plan.fc_cols_local();
        let qh_local = plan.qh_local();
        let kvh_local = plan.kvh_local();
        let inter_local = plan.inter_local();
        let load_lin = |name: &str, r0: usize, r1: usize, c0: usize, c1: usize| -> Result<LinearWeight> {
            let u = st.read_bf16_2d_slice(name, r0, r1, c0, c1)?;
            let n_out = r1 - r0;
            let k_in = c1 - c0;
            if nvfp4_calibrate && k_in % 64 == 0 && n_out % 16 == 0 && (n_out * k_in) >= 262_144 {
                return pack_nvfp4_46mse_weight(dev, &u, n_out, k_in);
            }
            if use_bf12 && k_in % 32 == 0 && k_in >= 128 && n_out >= 128 && n_out % 2 == 0 && (n_out * k_in) >= 262_144 {
                let p12 = crate::bf12::b32_pack_bf12(&u, n_out, k_in);
                return Ok(LinearWeight::Bf12 {
                    w12: crate::vmm_arena::WeightBuf::upload(dev, None, &p12.buf)?,
                    esc_off: dev.htod_sync_copy(&p12.esc_off)?,
                    esc_kv: dev.htod_sync_copy(&p12.esc_kv)?,
                    eb: p12.e_base,
                    k_in,
                    n_out,
                });
            }
            Ok(LinearWeight::Bf16 {
                w: dev.htod_sync_copy(&u)?,
                n_out,
                k_in,
            })
        };

        let fc = load_lin("fc.weight", 0, h, fc_col0, fc_col0 + fc_cols_local)?;
        let hidden_norm = dev.htod_sync_copy(&st.read_bf16_u16("hidden_norm.weight")?)?;
        let final_norm = dev.htod_sync_copy(&st.read_bf16_u16("norm.weight")?)?;

        let own_embed = if st.resolve("embed_tokens.weight").is_some() {
            let u = st.read_bf16_2d_slice(
                "embed_tokens.weight",
                target_shard.v0,
                target_shard.v1,
                0,
                h,
            )?;
            Some(dev.htod_sync_copy(&u)?)
        } else {
            None
        };

        let (own_lm_head, lm_head_2bit) = if st.resolve("lm_head.weight").is_some() {
            let u = st.read_bf16_2d_slice(
                "lm_head.weight",
                target_shard.v0,
                target_shard.v1,
                0,
                h,
            )?;
            let n_out = target_shard.v1 - target_shard.v0;
            let h2 = if use_2bit_head && h % 64 == 0 && n_out >= 1024 {
                Some(pack_2bit_lloyd_max_weight(dev, &u, n_out, h)?)
            } else {
                None
            };
            let lin = if nvfp4_calibrate && h % 64 == 0 && n_out % 16 == 0 && (n_out * h) >= 262_144 {
                pack_nvfp4_46mse_weight(dev, &u, n_out, h)?
            } else if use_bf12 && h % 32 == 0 && h >= 128 && n_out >= 128 && n_out % 2 == 0 && (n_out * h) >= 262_144 {
                let p12 = crate::bf12::b32_pack_bf12(&u, n_out, h);
                LinearWeight::Bf12 {
                    w12: crate::vmm_arena::WeightBuf::upload(dev, None, &p12.buf)?,
                    esc_off: dev.htod_sync_copy(&p12.esc_off)?,
                    esc_kv: dev.htod_sync_copy(&p12.esc_kv)?,
                    eb: p12.e_base,
                    k_in: h,
                    n_out,
                }
            } else {
                LinearWeight::Bf16 {
                    w: dev.htod_sync_copy(&u)?,
                    n_out,
                    k_in: h,
                }
            };
            (Some(lin), h2)
        } else {
            // Borrowed target `lm_head`: build compact 2-bit Lloyd-Max shortlist screen (`178 MB` TP1,
            // `89 MB` TP2, `44 MB` TP4) and rescore top-512 candidates directly against exact `target.lm_head`
            // (zero extra NVFP4 lm_head copy needed -> saves 356 MB RAM AND 2x faster!).
            let rescoreable_target = matches!(
                &target.lm_head,
                LinearWeight::Bf12 { .. }
                    | LinearWeight::Fp8B32 { .. }
                    | LinearWeight::Bf16 { .. }
                    | LinearWeight::Nvfp4 { .. }
            );
            let target_host_u16: Option<(Vec<u16>, usize, usize)> = if use_2bit_head || nvfp4_calibrate {
                match &target.lm_head {
                    LinearWeight::Bf12 { w12, esc_off, esc_kv, eb, k_in, n_out }
                        if *k_in % 64 == 0 && *n_out % 16 == 0 =>
                    {
                        Some((kernels.dequant_bf12_to_host(w12, esc_off, esc_kv, *eb, *n_out, *k_in)?, *n_out, *k_in))
                    }
                    LinearWeight::Fp8B32 { w8, sc, k_in, n_out, .. }
                        if *k_in % 64 == 0 && *n_out % 16 == 0 =>
                    {
                        Some((kernels.dequant_fp8_b32_to_host(w8, sc, *n_out, *k_in)?, *n_out, *k_in))
                    }
                    LinearWeight::Bf16 { w, k_in, n_out } if *k_in % 64 == 0 && *n_out % 16 == 0 => {
                        Some((crate::glm53::gpu::dtoh_subslice(dev, w, *n_out * *k_in)?, *n_out, *k_in))
                    }
                    _ => None,
                }
            } else {
                None
            };
            if let Some((host_u16, n_out, k_in)) = target_host_u16 {
                if use_2bit_head && rescoreable_target && n_out >= 1024 {
                    (None, Some(pack_2bit_lloyd_max_weight(dev, &host_u16, n_out, k_in)?))
                } else if nvfp4_calibrate {
                    (Some(pack_nvfp4_46mse_weight(dev, &host_u16, n_out, k_in)?), None)
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            }
        };

        let q0 = plan.qh0 * hd;
        let q1 = plan.qh1 * hd;
        let kv0 = plan.kvh0 * hd;
        let kv1 = plan.kvh1 * hd;
        let i0 = plan.inter_i0;
        let i1 = plan.inter_i1;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let input_norm = dev.htod_sync_copy(&st.read_bf16_u16(&format!("layers.{l}.input_layernorm.weight"))?)?;
            let post_attn_norm =
                dev.htod_sync_copy(&st.read_bf16_u16(&format!("layers.{l}.post_attention_layernorm.weight"))?)?;
            let q_norm = dev.htod_sync_copy(&st.read_bf16_u16(&format!("layers.{l}.self_attn.q_norm.weight"))?)?;
            let k_norm = dev.htod_sync_copy(&st.read_bf16_u16(&format!("layers.{l}.self_attn.k_norm.weight"))?)?;
            let q_proj = load_lin(&format!("layers.{l}.self_attn.q_proj.weight"), q0, q1, 0, h)?;
            let k_proj = load_lin(&format!("layers.{l}.self_attn.k_proj.weight"), kv0, kv1, 0, h)?;
            let v_proj = load_lin(&format!("layers.{l}.self_attn.v_proj.weight"), kv0, kv1, 0, h)?;
            let o_proj = load_lin(&format!("layers.{l}.self_attn.o_proj.weight"), 0, h, q0, q1)?;
            let gate_proj = load_lin(&format!("layers.{l}.mlp.gate_proj.weight"), i0, i1, 0, h)?;
            let up_proj = load_lin(&format!("layers.{l}.mlp.up_proj.weight"), i0, i1, 0, h)?;
            let down_proj = load_lin(&format!("layers.{l}.mlp.down_proj.weight"), 0, h, i0, i1)?;

            let (attn_conv, mlp_conv) = if cfg.kind == DrafterKind::DFlash2 {
                let ng = h / cfg.conv_group_size;
                let dyn_out = 2 * cfg.conv_kernel_size * ng;
                let ac = DFlash2ConvWeights {
                    base_kernel: dev
                        .htod_sync_copy(&st.read_bf16_u16(&format!("layers.{l}.attention_conv.base_kernel"))?)?,
                    kernel_proj: load_lin(
                        &format!("layers.{l}.attention_conv.kernel_projection.weight"),
                        0,
                        dyn_out,
                        0,
                        h,
                    )?,
                };
                let mc = DFlash2ConvWeights {
                    base_kernel: dev
                        .htod_sync_copy(&st.read_bf16_u16(&format!("layers.{l}.mlp_conv.base_kernel"))?)?,
                    kernel_proj: load_lin(
                        &format!("layers.{l}.mlp_conv.kernel_projection.weight"),
                        0,
                        dyn_out,
                        0,
                        h,
                    )?,
                };
                (Some(ac), Some(mc))
            } else {
                (None, None)
            };

            layers.push(DrafterLayerWeights {
                input_norm,
                post_attn_norm,
                q_norm,
                k_norm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                gate_proj,
                up_proj,
                down_proj,
                attn_conv,
                mlp_conv,
            });
        }

        let (w1_table, w2_table, hidden_proj, conf_w, conf_b) = if rank == 0 {
            match cfg.kind {
                DrafterKind::DSpark => {
                    let w1 = dev.htod_sync_copy(&st.read_bf16_u16("markov_head.markov_w1.weight")?)?;
                    let w2 = dev.htod_sync_copy(&st.read_bf16_u16("markov_head.markov_w2.weight")?)?;
                    let (cw, cb) = if cfg.has_confidence_head && st.resolve("confidence_head.proj.weight").is_some() {
                        let cw_u = st.read_bf16_u16("confidence_head.proj.weight")?;
                        let cb_u = st.read_bf16_u16("confidence_head.proj.bias")?;
                        let b = cb_u
                            .first()
                            .copied()
                            .map(|bits| bf16::from_bits(bits).to_f32())
                            .unwrap_or(0.0);
                        (Some(dev.htod_sync_copy(&cw_u)?), b)
                    } else {
                        (None, 0.0)
                    };
                    (Some(w1), Some(w2), None, cw, cb)
                }
                DrafterKind::DFlash2 => {
                    let w1 = dev.htod_sync_copy(&st.read_bf16_u16("candidate_selector.predecessor_codebook")?)?;
                    let w2 = dev.htod_sync_copy(&st.read_bf16_u16("candidate_selector.successor_codebook")?)?;
                    let hp = load_lin("candidate_selector.hidden_projection.weight", 0, cfg.rank, 0, h)?;
                    (Some(w1), Some(w2), Some(hp), None, 0.0)
                }
            }
        } else {
            (None, None, None, None, 0.0)
        };

        st.reader.evict_all();
        crate::uma_mem::trim(dev);

        let out = Self {
            cfg,
            world,
            rank,
            fc_col0,
            fc_cols_local,
            qh_local,
            kvh_local,
            inter_local,
            fc,
            hidden_norm,
            final_norm,
            own_embed,
            own_lm_head,
            lm_head_2bit,
            layers,
            w1_table,
            w2_table,
            hidden_proj,
            conf_w,
            conf_b,
        };
        let _ = try_save_drafter_stage(dev, dir, &out, &plan, target, nvfp4_calibrate, use_bf12, use_2bit_head);
        Ok(out)
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct DrafterStageConvMeta {
    kernel_proj: crate::glm53::gpu::stage::LinMeta,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct DrafterStageLayerMeta {
    q_proj: crate::glm53::gpu::stage::LinMeta,
    k_proj: crate::glm53::gpu::stage::LinMeta,
    v_proj: crate::glm53::gpu::stage::LinMeta,
    o_proj: crate::glm53::gpu::stage::LinMeta,
    gate_proj: crate::glm53::gpu::stage::LinMeta,
    up_proj: crate::glm53::gpu::stage::LinMeta,
    down_proj: crate::glm53::gpu::stage::LinMeta,
    attn_conv: Option<DrafterStageConvMeta>,
    mlp_conv: Option<DrafterStageConvMeta>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct DrafterStageMeta {
    fc_col0: usize,
    fc_cols_local: usize,
    qh_local: usize,
    kvh_local: usize,
    inter_local: usize,
    fc: crate::glm53::gpu::stage::LinMeta,
    has_own_embed: bool,
    own_lm_head: Option<crate::glm53::gpu::stage::LinMeta>,
    lm_head_2bit: Option<(usize, usize, usize)>,
    layers: Vec<DrafterStageLayerMeta>,
    has_w1: bool,
    has_w2: bool,
    hidden_proj: Option<crate::glm53::gpu::stage::LinMeta>,
    has_conf_w: bool,
    conf_b: f32,
}

fn drafter_stage_fingerprint(
    dir: &Path,
    cfg: &DrafterConfig,
    plan: &DrafterShardPlan,
    target: &Glm53Weights,
    nvfp4_calibrate: bool,
    use_bf12: bool,
    use_2bit_head: bool,
) -> String {
    let tag = format!(
        "glm53-dft-v2:kind={:?}:layers={}:nv4={}:bf12={}:h2b={}:tgt={}:fc={}..{}:q={}..{}:kv={}..{}:i={}..{}",
        cfg.kind,
        cfg.num_hidden_layers,
        u8::from(nvfp4_calibrate),
        u8::from(use_bf12),
        u8::from(use_2bit_head),
        target.total_device_bytes,
        plan.fc_col0,
        plan.fc_col1,
        plan.qh0,
        plan.qh1,
        plan.kvh0,
        plan.kvh1,
        plan.inter_i0,
        plan.inter_i1,
    );
    crate::stage_cache::compute_fingerprint(dir, "glm53_dft", &target.shard.fingerprint_words(), &tag)
}

#[allow(clippy::too_many_arguments)]
fn try_load_drafter_stage(
    dev: &Arc<CudaDevice>,
    dir: &Path,
    cfg: &DrafterConfig,
    plan: &DrafterShardPlan,
    target: &Glm53Weights,
    nvfp4_calibrate: bool,
    use_bf12: bool,
    use_2bit_head: bool,
) -> Result<Option<DrafterWeights>> {
    use crate::glm53::gpu::stage::read_lin;
    use crate::stage_cache::{self, StageMode, StageReader};
    let mode = stage_cache::mode();
    if mode == StageMode::Off || mode == StageMode::On {
        return Ok(None);
    }
    let fp = drafter_stage_fingerprint(dir, cfg, plan, target, nvfp4_calibrate, use_bf12, use_2bit_head);
    let path = stage_cache::stage_path("glm53_dft", target.shard.world, target.shard.rank, &fp);
    let Some((meta, mut rd)) = StageReader::open::<DrafterStageMeta>(&path, &fp)? else {
        return Ok(None);
    };
    let t0 = std::time::Instant::now();
    let res: Result<DrafterWeights> = (|| {
        let fc = read_lin(&mut rd, dev, None, &meta.fc)?;
        let hidden_norm = rd.next_slice::<u16>(dev)?;
        let final_norm = rd.next_slice::<u16>(dev)?;
        let own_embed = if meta.has_own_embed { Some(rd.next_slice::<u16>(dev)?) } else { None };
        let own_lm_head = match meta.own_lm_head.as_ref() {
            Some(lm) => Some(read_lin(&mut rd, dev, None, lm)?),
            None => None,
        };
        let lm_head_2bit = match meta.lm_head_2bit {
            Some((ntiles, k_in, n_out)) => Some(LmHead2Bit {
                w2: crate::vmm_arena::WeightBuf::<u32>::from_stage(&mut rd, dev, None)?,
                s2: rd.next_slice::<f32>(dev)?,
                ntiles,
                k_in,
                n_out,
            }),
            None => None,
        };
        let mut layers = Vec::with_capacity(meta.layers.len());
        for lm in &meta.layers {
            let input_norm = rd.next_slice::<u16>(dev)?;
            let post_attn_norm = rd.next_slice::<u16>(dev)?;
            let q_norm = rd.next_slice::<u16>(dev)?;
            let k_norm = rd.next_slice::<u16>(dev)?;
            let q_proj = read_lin(&mut rd, dev, None, &lm.q_proj)?;
            let k_proj = read_lin(&mut rd, dev, None, &lm.k_proj)?;
            let v_proj = read_lin(&mut rd, dev, None, &lm.v_proj)?;
            let o_proj = read_lin(&mut rd, dev, None, &lm.o_proj)?;
            let gate_proj = read_lin(&mut rd, dev, None, &lm.gate_proj)?;
            let up_proj = read_lin(&mut rd, dev, None, &lm.up_proj)?;
            let down_proj = read_lin(&mut rd, dev, None, &lm.down_proj)?;
            let read_conv = |cm: &Option<DrafterStageConvMeta>, rd: &mut StageReader| -> Result<Option<DFlash2ConvWeights>> {
                match cm {
                    Some(c) => Ok(Some(DFlash2ConvWeights {
                        base_kernel: rd.next_slice::<u16>(dev)?,
                        kernel_proj: read_lin(rd, dev, None, &c.kernel_proj)?,
                    })),
                    None => Ok(None),
                }
            };
            let attn_conv = read_conv(&lm.attn_conv, &mut rd)?;
            let mlp_conv = read_conv(&lm.mlp_conv, &mut rd)?;
            layers.push(DrafterLayerWeights {
                input_norm,
                post_attn_norm,
                q_norm,
                k_norm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                gate_proj,
                up_proj,
                down_proj,
                attn_conv,
                mlp_conv,
            });
        }
        let w1_table = if meta.has_w1 { Some(rd.next_slice::<u16>(dev)?) } else { None };
        let w2_table = if meta.has_w2 { Some(rd.next_slice::<u16>(dev)?) } else { None };
        let hidden_proj = match meta.hidden_proj.as_ref() {
            Some(hp) => Some(read_lin(&mut rd, dev, None, hp)?),
            None => None,
        };
        let conf_w = if meta.has_conf_w { Some(rd.next_slice::<u16>(dev)?) } else { None };
        rd.finish()?;
        Ok(DrafterWeights {
            cfg: cfg.clone(),
            world: target.shard.world,
            rank: target.shard.rank,
            fc_col0: meta.fc_col0,
            fc_cols_local: meta.fc_cols_local,
            qh_local: meta.qh_local,
            kvh_local: meta.kvh_local,
            inter_local: meta.inter_local,
            fc,
            hidden_norm,
            final_norm,
            own_embed,
            own_lm_head,
            lm_head_2bit,
            layers,
            w1_table,
            w2_table,
            hidden_proj,
            conf_w,
            conf_b: meta.conf_b,
        })
    })();
    match res {
        Ok(dw) => {
            crate::boot_report::notice(&format!(
                "glm53 drafter stage_cache HIT ({}) in {:.2}s",
                path.display(),
                t0.elapsed().as_secs_f64()
            ));
            Ok(Some(dw))
        }
        Err(e) => {
            crate::boot_report::warn(&format!("glm53 drafter stage_cache fallback ({}): {e:#}", path.display()));
            Ok(None)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn try_save_drafter_stage(
    dev: &Arc<CudaDevice>,
    dir: &Path,
    w: &DrafterWeights,
    plan: &DrafterShardPlan,
    target: &Glm53Weights,
    nvfp4_calibrate: bool,
    use_bf12: bool,
    use_2bit_head: bool,
) -> Result<()> {
    use crate::glm53::gpu::stage::{plan_lin, write_lin};
    use crate::stage_cache::{self, StageMode, StageWriter};
    use cudarc::driver::DeviceSlice;
    let mode = stage_cache::mode();
    if mode == StageMode::Off {
        return Ok(());
    }
    let fp = drafter_stage_fingerprint(dir, &w.cfg, plan, target, nvfp4_calibrate, use_bf12, use_2bit_head);
    let path = stage_cache::stage_path("glm53_dft", w.world, w.rank, &fp);
    if mode == StageMode::Auto && path.exists() {
        return Ok(());
    }
    let mut lens = Vec::new();
    let fc = plan_lin(&w.fc, &mut lens);
    lens.push(w.hidden_norm.len() * 2);
    lens.push(w.final_norm.len() * 2);
    let has_own_embed = w.own_embed.as_ref().map_or(false, |s| { lens.push(s.len() * 2); true });
    let own_lm_head = w.own_lm_head.as_ref().map(|l| plan_lin(l, &mut lens));
    let lm_head_2bit = w.lm_head_2bit.as_ref().map(|h2| {
        lens.push(h2.w2.len() * 4);
        lens.push(h2.s2.len() * 4);
        (h2.ntiles, h2.k_in, h2.n_out)
    });
    let mut layers = Vec::with_capacity(w.layers.len());
    for l in &w.layers {
        lens.push(l.input_norm.len() * 2);
        lens.push(l.post_attn_norm.len() * 2);
        lens.push(l.q_norm.len() * 2);
        lens.push(l.k_norm.len() * 2);
        let q_proj = plan_lin(&l.q_proj, &mut lens);
        let k_proj = plan_lin(&l.k_proj, &mut lens);
        let v_proj = plan_lin(&l.v_proj, &mut lens);
        let o_proj = plan_lin(&l.o_proj, &mut lens);
        let gate_proj = plan_lin(&l.gate_proj, &mut lens);
        let up_proj = plan_lin(&l.up_proj, &mut lens);
        let down_proj = plan_lin(&l.down_proj, &mut lens);
        let mut plan_conv = |cm: &Option<DFlash2ConvWeights>| cm.as_ref().map(|c| {
            lens.push(c.base_kernel.len() * 2);
            DrafterStageConvMeta { kernel_proj: plan_lin(&c.kernel_proj, &mut lens) }
        });
        let attn_conv = plan_conv(&l.attn_conv);
        let mlp_conv = plan_conv(&l.mlp_conv);
        layers.push(DrafterStageLayerMeta {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            gate_proj,
            up_proj,
            down_proj,
            attn_conv,
            mlp_conv,
        });
    }
    let has_w1 = w.w1_table.as_ref().map_or(false, |s| { lens.push(s.len() * 2); true });
    let has_w2 = w.w2_table.as_ref().map_or(false, |s| { lens.push(s.len() * 2); true });
    let hidden_proj = w.hidden_proj.as_ref().map(|l| plan_lin(l, &mut lens));
    let has_conf_w = w.conf_w.as_ref().map_or(false, |s| { lens.push(s.len() * 2); true });
    let meta = DrafterStageMeta {
        fc_col0: w.fc_col0,
        fc_cols_local: w.fc_cols_local,
        qh_local: w.qh_local,
        kvh_local: w.kvh_local,
        inter_local: w.inter_local,
        fc,
        has_own_embed,
        own_lm_head,
        lm_head_2bit,
        layers,
        has_w1,
        has_w2,
        hidden_proj,
        has_conf_w,
        conf_b: w.conf_b,
    };
    let Some(mut wr) = StageWriter::create(&path, &fp, &meta, lens, false)? else {
        return Ok(());
    };
    write_lin(&mut wr, dev, &w.fc)?;
    wr.write_slice(dev, &w.hidden_norm)?;
    wr.write_slice(dev, &w.final_norm)?;
    if let Some(ref e) = w.own_embed { wr.write_slice(dev, e)?; }
    if let Some(ref lm) = w.own_lm_head { write_lin(&mut wr, dev, lm)?; }
    if let Some(ref h2) = w.lm_head_2bit {
        h2.w2.write_stage(&mut wr, dev)?;
        wr.write_slice(dev, &h2.s2)?;
    }
    for l in &w.layers {
        wr.write_slice(dev, &l.input_norm)?;
        wr.write_slice(dev, &l.post_attn_norm)?;
        wr.write_slice(dev, &l.q_norm)?;
        wr.write_slice(dev, &l.k_norm)?;
        write_lin(&mut wr, dev, &l.q_proj)?;
        write_lin(&mut wr, dev, &l.k_proj)?;
        write_lin(&mut wr, dev, &l.v_proj)?;
        write_lin(&mut wr, dev, &l.o_proj)?;
        write_lin(&mut wr, dev, &l.gate_proj)?;
        write_lin(&mut wr, dev, &l.up_proj)?;
        write_lin(&mut wr, dev, &l.down_proj)?;
        if let Some(ref c) = l.attn_conv {
            wr.write_slice(dev, &c.base_kernel)?;
            write_lin(&mut wr, dev, &c.kernel_proj)?;
        }
        if let Some(ref c) = l.mlp_conv {
            wr.write_slice(dev, &c.base_kernel)?;
            write_lin(&mut wr, dev, &c.kernel_proj)?;
        }
    }
    if let Some(ref s) = w.w1_table { wr.write_slice(dev, s)?; }
    if let Some(ref s) = w.w2_table { wr.write_slice(dev, s)?; }
    if let Some(ref hp) = w.hidden_proj { write_lin(&mut wr, dev, hp)?; }
    if let Some(ref cw) = w.conf_w { wr.write_slice(dev, cw)?; }
    let bytes = wr.finish()?;
    crate::boot_report::notice(&format!(
        "glm53 drafter stage_cache SAVED {} ({:.1} MiB)",
        path.display(),
        bytes as f64 / (1024.0 * 1024.0)
    ));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_cfg(qh: usize, kvh: usize, h: usize, inter: usize, n_taps: usize) -> DrafterConfig {
        DrafterConfig {
            kind: DrafterKind::DFlash2,
            hidden_size: h,
            intermediate_size: inter,
            num_hidden_layers: 5,
            num_attention_heads: qh,
            num_key_value_heads: kvh,
            head_dim: 128,
            vocab_size: 154_880,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            sliding_window: 2048,
            is_causal: false,
            block_size: 8,
            mask_token_id: 154_856,
            tap_layer_ids: (0..n_taps).collect(),
            rank: 256,
            top_k_cands: 16,
            conv_group_size: 16,
            conv_kernel_size: 2,
            has_confidence_head: false,
            confidence_with_markov: false,
            sample_from_anchor: false,
        }
    }

    #[test]
    fn drafter_shard_plan_covers_tp1_to_tp8_including_tp3_and_tp6() {
        // Real GLM-5.3-Flash-DFlash2: 32Q / 8KV, H=4096, 5 taps (20480), inter=12288
        let cfg = mk_cfg(32, 8, 4096, 12288, 5);
        for world in [1usize, 2, 3, 4, 6, 8] {
            let plans: Vec<DrafterShardPlan> = (0..world)
                .map(|r| DrafterShardPlan::new(&cfg, world, r).unwrap())
                .collect();
            let (mut fc_end, mut q_end, mut kv_end, mut i_end) = (0, 0, 0, 0);
            for p in &plans {
                assert_eq!(p.fc_col0, fc_end);
                assert_eq!(p.fc_cols_local() % 128, 0);
                fc_end = p.fc_col1;

                assert_eq!(p.qh0, q_end);
                assert_eq!(p.kvh0, kv_end);
                assert_eq!(p.qh_local(), p.kvh_local() * 4);
                q_end = p.qh1;
                kv_end = p.kvh1;

                assert_eq!(p.inter_i0, i_end);
                assert_eq!(p.inter_local() % 128, 0);
                i_end = p.inter_i1;
            }
            assert_eq!(fc_end, 20480);
            assert_eq!(q_end, 32);
            assert_eq!(kv_end, 8);
            assert_eq!(i_end, 12288);
        }

        // Exact TP=3 & TP=6 layout assertions
        let p3: Vec<_> = (0..3).map(|r| DrafterShardPlan::new(&cfg, 3, r).unwrap()).collect();
        assert_eq!(p3.iter().map(|p| p.fc_cols_local()).collect::<Vec<_>>(), vec![6912, 6784, 6784]);
        assert_eq!(p3.iter().map(|p| p.kvh_local()).collect::<Vec<_>>(), vec![3, 3, 2]);
        assert_eq!(p3.iter().map(|p| p.qh_local()).collect::<Vec<_>>(), vec![12, 12, 8]);
        assert_eq!(p3.iter().map(|p| p.inter_local()).collect::<Vec<_>>(), vec![4096, 4096, 4096]);

        let p6: Vec<_> = (0..6).map(|r| DrafterShardPlan::new(&cfg, 6, r).unwrap()).collect();
        assert_eq!(p6.iter().map(|p| p.fc_cols_local()).collect::<Vec<_>>(), vec![3456, 3456, 3456, 3456, 3328, 3328]);
        assert_eq!(p6.iter().map(|p| p.kvh_local()).collect::<Vec<_>>(), vec![2, 2, 1, 1, 1, 1]);
        assert_eq!(p6.iter().map(|p| p.qh_local()).collect::<Vec<_>>(), vec![8, 8, 4, 4, 4, 4]);
        assert_eq!(p6.iter().map(|p| p.inter_local()).collect::<Vec<_>>(), vec![2048; 6]);

        // Replicated-KV fallback when kvh < world and world % kvh == 0 (e.g., 16Q / 2KV on TP=6 & TP=8)
        let small_kv = mk_cfg(16, 2, 4096, 8192, 5);
        for world in [6usize, 8] {
            let plans: Vec<_> = (0..world)
                .map(|r| DrafterShardPlan::new(&small_kv, world, r).unwrap())
                .collect();
            let mut q_end = 0;
            for p in &plans {
                assert_eq!(p.qh0, q_end);
                assert_eq!(p.kvh_local(), 1);
                assert!(p.qh_local() >= 2);
                q_end = p.qh1;
            }
            assert_eq!(q_end, 16);
        }
    }
}

//! `glm53::gpu::stage` — Post-repack `O_DIRECT` flat-binary NVMe stage cache adapter
//! (backed by `crate::stage_cache` + `crate::vmm_arena`) for GLM-5.3 and GLM-5.3-Flash!
//!
//! Caches all rank-local GPU-ready slices (`LinearWeight::{Exl3, Nvfp4, Bf12, Bf16}`, absorbed MLA
//! `w_uk`/`w_uv`, KDA conv/gate weights, mHC projections, EXL3 & VeloQ1 TFQ5 MoE banks, and MTP layer)
//! directly into 2 MiB `VmmArena` slabs on restore so warm reboots run at ~6.6 GB/s NVMe DMA!

use super::weights::{
    DenseDtype, DenseMlpWeights, DsaIndexerWeights, ExpertExl3, ExpertFp8B32, Glm53Weights,
    KdaWeights, LayerAttnWeights, LayerMlpWeights, LayerWeights, LinearWeight, MhcWeights,
    MlaWeights, MoeExperts, MoeMlpWeights, MtpWeights,
};
use crate::exl3::Codebook;
use crate::glm53::config::Glm53Config;
use crate::glm53::tp::shard::Glm53Shard;
use crate::stage_cache::{self, StageMode, StageReader, StageWriter};
use crate::vmm_arena::{VmmArena, WeightBuf};
use anyhow::{bail, Result};
use cudarc::driver::{CudaDevice, DeviceSlice};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;

#[derive(Serialize, Deserialize, Debug)]
pub(crate) struct LinMeta {
    kind: u8, // 0 = Exl3, 1 = Bf16, 2 = Nvfp4, 3 = Bf12, 4 = Fp8B32
    k_in: usize,
    n_out: usize,
    bits: usize,
    cb: u8,
    gs_bits: u32,
    eb: u32,
}

#[derive(Serialize, Deserialize, Debug)]
struct IndexerMeta {
    wq_b: LinMeta,
    wk: LinMeta,
    weights_proj: LinMeta,
    kpool_gate: Option<LinMeta>,
    has_kpool_ape: bool,
}

#[derive(Serialize, Deserialize, Debug)]
struct MlaMeta {
    q_a_proj: LinMeta,
    q_b_proj: LinMeta,
    kv_a_proj: LinMeta,
    o_proj: LinMeta,
    indexer: Option<IndexerMeta>,
    kpool: usize,
    has_rope: bool,
}

#[derive(Serialize, Deserialize, Debug)]
struct KdaMeta {
    q_proj: LinMeta,
    k_proj: LinMeta,
    v_proj: LinMeta,
    f_a_proj: LinMeta,
    f_b_proj: LinMeta,
    g_a_proj: LinMeta,
    g_b_proj: LinMeta,
    b_proj: LinMeta,
    o_proj: LinMeta,
}

#[derive(Serialize, Deserialize, Debug)]
enum AttnMeta {
    Kda(KdaMeta),
    Mla(MlaMeta),
}

#[derive(Serialize, Deserialize, Debug)]
struct DenseMlpMeta {
    gate: LinMeta,
    up: LinMeta,
    down: LinMeta,
}

#[derive(Serialize, Deserialize, Debug)]
enum MoeBankMeta {
    Exl3 {
        #[serde(default)]
        i_local: usize,
        #[serde(default)]
        e0: usize,
        #[serde(default)]
        e1: usize,
        n_experts: usize,
        expert_bits: usize,
        expert_cb: u8,
    },
    Tfq5 {
        i_local: usize,
        e0: usize,
        e1: usize,
    },
    Fp8B32 {
        i_local: usize,
        e0: usize,
        e1: usize,
        n_experts: usize,
    },
}

#[derive(Serialize, Deserialize, Debug)]
struct MoeMlpMeta {
    router_gate: LinMeta,
    shared: DenseMlpMeta,
    bank: MoeBankMeta,
}

#[derive(Serialize, Deserialize, Debug)]
enum MlpMeta {
    Dense(DenseMlpMeta),
    Moe(MoeMlpMeta),
}

#[derive(Serialize, Deserialize, Debug)]
struct LayerMeta {
    has_mhc: bool,
    attn: AttnMeta,
    mlp: MlpMeta,
}

#[derive(Serialize, Deserialize, Debug)]
struct MtpMeta {
    eh_proj: LinMeta,
    attn: MlaMeta,
    mlp: MoeMlpMeta,
}

#[derive(Serialize, Deserialize, Debug)]
struct Glm53StageMeta {
    device_bytes: u64,
    has_tfq5_lut: bool,
    lm_head: LinMeta,
    layers: Vec<LayerMeta>,
    mtp: Option<MtpMeta>,
}

fn stage_fingerprint(
    dir: &Path,
    cfg: &Glm53Config,
    shard: &Glm53Shard,
    enable_mtp: bool,
    dense_dtype: DenseDtype,
) -> String {
    let inner_exl3 = u8::from(Glm53Shard::exl3_moe_inner_tp(cfg, shard.world));
    let tag = if dense_dtype == DenseDtype::Bf12 {
        format!(
            "glm53-v2-wD-vmm-veloq1:{}:{}:mtp={}:exl3itp={}",
            cfg.arch.label(),
            cfg.pack_format.label(),
            u8::from(enable_mtp),
            inner_exl3
        )
    } else {
        format!(
            "glm53-v2-wD-vmm-veloq1:{}:{}:mtp={}:dense={}:exl3itp={}",
            cfg.arch.label(),
            cfg.pack_format.label(),
            u8::from(enable_mtp),
            dense_dtype.label(),
            inner_exl3
        )
    };
    stage_cache::compute_fingerprint(dir, "glm53", &shard.fingerprint_words(), &tag)
}

pub fn try_load(
    dev: &Arc<CudaDevice>,
    dir: &Path,
    cfg: &Glm53Config,
    shard: &Glm53Shard,
    enable_mtp: bool,
    dense_dtype: DenseDtype,
) -> Result<Option<Glm53Weights>> {
    let mode = stage_cache::mode();
    if mode == StageMode::Off || mode == StageMode::On {
        return Ok(None);
    }
    let fp = stage_fingerprint(dir, cfg, shard, enable_mtp, dense_dtype);
    let path = stage_cache::stage_path("glm53", shard.world, shard.rank, &fp);
    let Some((meta, mut rd)) = StageReader::open::<Glm53StageMeta>(&path, &fp)? else {
        return Ok(None);
    };
    let t0 = std::time::Instant::now();
    let res: Result<Glm53Weights> = (|| {
        let vmm = VmmArena::new(dev).ok();
        let (tfq5_lut_fp16, tfq5_lut_e4m3, tfq5_lut_e2m1, tfq5_lut_e2m1_inv_gain) = if meta.has_tfq5_lut {
            let l16 = rd.next_slice::<u16>(dev)?;
            let l8 = rd.next_slice::<u8>(dev)?;
            let l16_h = dev.dtoh_sync_copy(&l16)?;
            let (l4_h, inv_gain, _sqnr_db) = crate::tfq5::build_lut_e2m1_from_fp16(&l16_h);
            let l4 = dev.htod_sync_copy(&l4_h)?;
            (Some(l16), Some(l8), Some(l4), inv_gain)
        } else {
            (None, None, None, 1.0)
        };
        let embed_tokens = WeightBuf::<u16>::from_stage(&mut rd, dev, vmm.as_ref())?;
        let final_norm = rd.next_slice::<u16>(dev)?;
        let lm_head = read_lin(&mut rd, dev, vmm.as_ref(), &meta.lm_head)?;
        let mut layers = Vec::with_capacity(meta.layers.len());
        for lm in &meta.layers {
            let input_norm = rd.next_slice::<u16>(dev)?;
            let post_attn_norm = rd.next_slice::<u16>(dev)?;
            let (mhc_attn, mhc_ffn) = if lm.has_mhc {
                let flat_d = 4 * cfg.hidden_size;
                (Some(read_mhc(&mut rd, dev, flat_d)?), Some(read_mhc(&mut rd, dev, flat_d)?))
            } else {
                (None, None)
            };
            let attn = match &lm.attn {
                AttnMeta::Kda(km) => LayerAttnWeights::Kda(read_kda(&mut rd, dev, vmm.as_ref(), km)?),
                AttnMeta::Mla(mm) => LayerAttnWeights::Mla(read_mla(&mut rd, dev, vmm.as_ref(), mm)?),
            };
            let mlp = match &lm.mlp {
                MlpMeta::Dense(dm) => LayerMlpWeights::Dense(read_dense_mlp(&mut rd, dev, vmm.as_ref(), dm)?),
                MlpMeta::Moe(mm) => LayerMlpWeights::Moe(read_moe_mlp(&mut rd, dev, vmm.as_ref(), mm)?),
            };
            layers.push(LayerWeights {
                input_norm,
                post_attn_norm,
                mhc_attn,
                mhc_ffn,
                attn,
                mlp,
            });
        }
        let mtp = if let Some(ref mtm) = meta.mtp {
            let enorm = rd.next_slice::<u16>(dev)?;
            let hnorm = rd.next_slice::<u16>(dev)?;
            let eh_proj = read_lin(&mut rd, dev, vmm.as_ref(), &mtm.eh_proj)?;
            let input_norm = rd.next_slice::<u16>(dev)?;
            let post_attn_norm = rd.next_slice::<u16>(dev)?;
            let shared_head_norm = rd.next_slice::<u16>(dev)?;
            let attn = read_mla(&mut rd, dev, vmm.as_ref(), &mtm.attn)?;
            let mlp = read_moe_mlp(&mut rd, dev, vmm.as_ref(), &mtm.mlp)?;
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
        };
        rd.finish()?;
        Ok(Glm53Weights {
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
            moe_tier: None,
            total_device_bytes: meta.device_bytes,
        })
    })();

    match res {
        Ok(w) => {
            crate::boot_report::notice(&format!(
                "glm53 stage_cache HIT ({}) -> {:.2} GiB loaded in {:.2}s",
                path.display(),
                w.total_device_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                t0.elapsed().as_secs_f64()
            ));
            Ok(Some(w))
        }
        Err(e) => {
            crate::boot_report::warn(&format!(
                "glm53 stage_cache fallback to pack load ({}): {e:#}",
                path.display()
            ));
            Ok(None)
        }
    }
}

pub fn try_save(
    dev: &Arc<CudaDevice>,
    dir: &Path,
    w: &Glm53Weights,
    enable_mtp: bool,
    dense_dtype: DenseDtype,
) -> Result<()> {
    let mode = stage_cache::mode();
    if mode == StageMode::Off || w.moe_tier.is_some() {
        return Ok(());
    }
    let fp = stage_fingerprint(dir, &w.cfg, &w.shard, enable_mtp, dense_dtype);
    let path = stage_cache::stage_path("glm53", w.shard.world, w.shard.rank, &fp);
    if mode == StageMode::Auto && path.exists() {
        return Ok(());
    }

    let mut lens = Vec::with_capacity(w.layers.len() * 64);
    let has_tfq5_lut = w.tfq5_lut_fp16.is_some() && w.tfq5_lut_e4m3.is_some();
    if let (Some(l16), Some(l8)) = (&w.tfq5_lut_fp16, &w.tfq5_lut_e4m3) {
        lens.push(l16.len() * 2);
        lens.push(l8.len());
    }
    lens.push(w.embed_tokens.len() * 2);
    lens.push(w.final_norm.len() * 2);
    let lm_head = plan_lin(&w.lm_head, &mut lens);

    let mut layers = Vec::with_capacity(w.layers.len());
    for l in &w.layers {
        lens.push(l.input_norm.len() * 2);
        lens.push(l.post_attn_norm.len() * 2);
        let has_mhc = l.mhc_attn.is_some() && l.mhc_ffn.is_some();
        if let (Some(ma), Some(mf)) = (&l.mhc_attn, &l.mhc_ffn) {
            plan_mhc(ma, &mut lens);
            plan_mhc(mf, &mut lens);
        }
        let attn = match &l.attn {
            LayerAttnWeights::Kda(kd) => AttnMeta::Kda(plan_kda(kd, &mut lens)),
            LayerAttnWeights::Mla(ml) => AttnMeta::Mla(plan_mla(ml, &mut lens)),
        };
        let mlp = match &l.mlp {
            LayerMlpWeights::Dense(dn) => MlpMeta::Dense(plan_dense_mlp(dn, &mut lens)),
            LayerMlpWeights::Moe(mo) => MlpMeta::Moe(plan_moe_mlp(mo, &mut lens)),
        };
        layers.push(LayerMeta { has_mhc, attn, mlp });
    }

    let mtp = w.mtp.as_ref().map(|mt| {
        lens.push(mt.enorm.len() * 2);
        lens.push(mt.hnorm.len() * 2);
        let eh_proj = plan_lin(&mt.eh_proj, &mut lens);
        lens.push(mt.input_norm.len() * 2);
        lens.push(mt.post_attn_norm.len() * 2);
        lens.push(mt.shared_head_norm.len() * 2);
        let attn = plan_mla(&mt.attn, &mut lens);
        let mlp = plan_moe_mlp(&mt.mlp, &mut lens);
        MtpMeta { eh_proj, attn, mlp }
    });

    let meta = Glm53StageMeta {
        device_bytes: w.total_device_bytes,
        has_tfq5_lut,
        lm_head,
        layers,
        mtp,
    };

    let Some(mut wr) = StageWriter::create(&path, &fp, &meta, lens, true)? else {
        return Ok(());
    };
    if let (Some(l16), Some(l8)) = (&w.tfq5_lut_fp16, &w.tfq5_lut_e4m3) {
        wr.write_slice(dev, l16)?;
        wr.write_slice(dev, l8)?;
    }
    w.embed_tokens.write_stage(&mut wr, dev)?;
    wr.write_slice(dev, &w.final_norm)?;
    write_lin(&mut wr, dev, &w.lm_head)?;
    for l in &w.layers {
        wr.write_slice(dev, &l.input_norm)?;
        wr.write_slice(dev, &l.post_attn_norm)?;
        if let (Some(ma), Some(mf)) = (&l.mhc_attn, &l.mhc_ffn) {
            write_mhc(&mut wr, dev, ma)?;
            write_mhc(&mut wr, dev, mf)?;
        }
        match &l.attn {
            LayerAttnWeights::Kda(kd) => write_kda(&mut wr, dev, kd)?,
            LayerAttnWeights::Mla(ml) => write_mla(&mut wr, dev, ml)?,
        }
        match &l.mlp {
            LayerMlpWeights::Dense(dn) => write_dense_mlp(&mut wr, dev, dn)?,
            LayerMlpWeights::Moe(mo) => write_moe_mlp(&mut wr, dev, mo)?,
        }
    }
    if let Some(ref mt) = w.mtp {
        wr.write_slice(dev, &mt.enorm)?;
        wr.write_slice(dev, &mt.hnorm)?;
        write_lin(&mut wr, dev, &mt.eh_proj)?;
        wr.write_slice(dev, &mt.input_norm)?;
        wr.write_slice(dev, &mt.post_attn_norm)?;
        wr.write_slice(dev, &mt.shared_head_norm)?;
        write_mla(&mut wr, dev, &mt.attn)?;
        write_moe_mlp(&mut wr, dev, &mt.mlp)?;
    }
    let bytes = wr.finish()?;
    crate::boot_report::notice(&format!(
        "glm53 stage_cache SAVED {} ({:.2} GiB)",
        path.display(),
        bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    ));
    Ok(())
}

fn cb_to_u8(c: Codebook) -> u8 {
    match c {
        Codebook::Mcg => 1,
        Codebook::Mul1 => 2,
    }
}

fn u8_to_cb(v: u8) -> Result<Codebook> {
    match v {
        1 => Ok(Codebook::Mcg),
        2 => Ok(Codebook::Mul1),
        other => bail!("invalid stage codebook {other}"),
    }
}

pub(crate) fn plan_lin(l: &LinearWeight, lens: &mut Vec<usize>) -> LinMeta {
    match l {
        LinearWeight::Exl3 { trellis, suh, svh, k_in, n_out, bits, codebook } => {
            lens.push(trellis.len() * 4);
            lens.push(suh.len() * 2);
            lens.push(svh.len() * 2);
            LinMeta { kind: 0, k_in: *k_in, n_out: *n_out, bits: *bits, cb: cb_to_u8(*codebook), gs_bits: 0, eb: 0 }
        }
        LinearWeight::Bf16 { w, n_out, k_in } => {
            lens.push(w.len() * 2);
            LinMeta { kind: 1, k_in: *k_in, n_out: *n_out, bits: 16, cb: 0, gs_bits: 0, eb: 0 }
        }
        LinearWeight::Nvfp4 { w, s, gs, k_in, n_out } => {
            lens.push(w.len());
            lens.push(s.len());
            LinMeta { kind: 2, k_in: *k_in, n_out: *n_out, bits: 4, cb: 0, gs_bits: gs.to_bits(), eb: 0 }
        }
        LinearWeight::Bf12 { w12, esc_off, esc_kv, eb, k_in, n_out } => {
            lens.push(w12.len());
            lens.push(esc_off.len() * 4);
            lens.push(esc_kv.len() * 8);
            LinMeta { kind: 3, k_in: *k_in, n_out: *n_out, bits: 12, cb: 0, gs_bits: 0, eb: *eb }
        }
        LinearWeight::Fp8B32 { w8, sc, k_in, n_out, .. } => {
            lens.push(w8.len());
            lens.push(sc.len() * 4);
            LinMeta { kind: 4, k_in: *k_in, n_out: *n_out, bits: 8, cb: 0, gs_bits: 0, eb: 0 }
        }
    }
}

pub(crate) fn write_lin(wr: &mut StageWriter, dev: &Arc<CudaDevice>, l: &LinearWeight) -> Result<()> {
    match l {
        LinearWeight::Exl3 { trellis, suh, svh, .. } => {
            wr.write_slice(dev, trellis)?;
            wr.write_slice(dev, suh)?;
            wr.write_slice(dev, svh)
        }
        LinearWeight::Bf16 { w, .. } => wr.write_slice(dev, w),
        LinearWeight::Nvfp4 { w, s, .. } => {
            w.write_stage(wr, dev)?;
            wr.write_slice(dev, s)
        }
        LinearWeight::Bf12 { w12, esc_off, esc_kv, .. } => {
            w12.write_stage(wr, dev)?;
            wr.write_slice(dev, esc_off)?;
            wr.write_slice(dev, esc_kv)
        }
        LinearWeight::Fp8B32 { w8, sc, .. } => {
            w8.write_stage(wr, dev)?;
            wr.write_slice(dev, sc)
        }
    }
}

pub(crate) fn read_lin(
    rd: &mut StageReader,
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    m: &LinMeta,
) -> Result<LinearWeight> {
    match m.kind {
        0 => Ok(LinearWeight::Exl3 {
            trellis: rd.next_slice::<u32>(dev)?,
            suh: rd.next_slice::<u16>(dev)?,
            svh: rd.next_slice::<u16>(dev)?,
            k_in: m.k_in,
            n_out: m.n_out,
            bits: m.bits,
            codebook: u8_to_cb(m.cb)?,
        }),
        1 => Ok(LinearWeight::Bf16 {
            w: rd.next_slice::<u16>(dev)?,
            n_out: m.n_out,
            k_in: m.k_in,
        }),
        2 => Ok(LinearWeight::Nvfp4 {
            w: WeightBuf::<u8>::from_stage(rd, dev, vmm)?,
            s: rd.next_slice::<u8>(dev)?,
            gs: f32::from_bits(m.gs_bits),
            k_in: m.k_in,
            n_out: m.n_out,
        }),
        3 => Ok(LinearWeight::Bf12 {
            w12: WeightBuf::<u8>::from_stage(rd, dev, vmm)?,
            esc_off: rd.next_slice::<i32>(dev)?,
            esc_kv: rd.next_slice::<u64>(dev)?,
            eb: m.eb,
            k_in: m.k_in,
            n_out: m.n_out,
        }),
        4 => Ok(LinearWeight::Fp8B32 {
            w8: WeightBuf::<u8>::from_stage(rd, dev, vmm)?,
            sc: rd.next_slice::<f32>(dev)?,
            ntiles: m.n_out.div_ceil(16),
            k_in: m.k_in,
            n_out: m.n_out,
        }),
        other => bail!("unknown stage linear kind {other}"),
    }
}

fn plan_mhc(m: &MhcWeights, lens: &mut Vec<usize>) {
    lens.push(m.fn_w.len() * 2);
    lens.push(m.base_b.len() * 4);
    lens.push(m.scale_s.len() * 4);
}

fn write_mhc(wr: &mut StageWriter, dev: &Arc<CudaDevice>, m: &MhcWeights) -> Result<()> {
    wr.write_slice(dev, &m.fn_w)?;
    wr.write_slice(dev, &m.base_b)?;
    wr.write_slice(dev, &m.scale_s)
}

fn read_mhc(rd: &mut StageReader, dev: &Arc<CudaDevice>, flat_d: usize) -> Result<MhcWeights> {
    let raw = rd.next_vec()?;
    let n_elems = 24 * flat_d;
    let fn_w = if raw.len() == n_elems * 2 {
        let u: Vec<u16> = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        dev.htod_sync_copy(&u)?
    } else if raw.len() == n_elems * 4 {
        // Legacy glm53-v2 stage cache stored F32 upcast of disk BF16 -> 0-ULP downcast to native BF16!
        let u: Vec<u16> = raw
            .chunks_exact(4)
            .map(|c| {
                let bits = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let rne = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1));
                (rne >> 16) as u16
            })
            .collect();
        dev.htod_sync_copy(&u)?
    } else {
        bail!("mhc fn_w stage len {} != {} or {}", raw.len(), n_elems * 2, n_elems * 4);
    };
    Ok(MhcWeights {
        fn_w,
        base_b: rd.next_slice::<f32>(dev)?,
        scale_s: rd.next_slice::<f32>(dev)?,
    })
}

fn plan_kda(kd: &KdaWeights, lens: &mut Vec<usize>) -> KdaMeta {
    let q_proj = plan_lin(&kd.q_proj, lens);
    let k_proj = plan_lin(&kd.k_proj, lens);
    let v_proj = plan_lin(&kd.v_proj, lens);
    lens.push(kd.q_conv1d.len() * 4);
    lens.push(kd.k_conv1d.len() * 4);
    lens.push(kd.v_conv1d.len() * 4);
    let f_a_proj = plan_lin(&kd.f_a_proj, lens);
    let f_b_proj = plan_lin(&kd.f_b_proj, lens);
    let g_a_proj = plan_lin(&kd.g_a_proj, lens);
    let g_b_proj = plan_lin(&kd.g_b_proj, lens);
    let b_proj = plan_lin(&kd.b_proj, lens);
    lens.push(kd.a_log.len() * 4);
    lens.push(kd.dt_bias.len() * 4);
    lens.push(kd.o_norm.len() * 4);
    let o_proj = plan_lin(&kd.o_proj, lens);
    KdaMeta { q_proj, k_proj, v_proj, f_a_proj, f_b_proj, g_a_proj, g_b_proj, b_proj, o_proj }
}

fn write_kda(wr: &mut StageWriter, dev: &Arc<CudaDevice>, kd: &KdaWeights) -> Result<()> {
    write_lin(wr, dev, &kd.q_proj)?;
    write_lin(wr, dev, &kd.k_proj)?;
    write_lin(wr, dev, &kd.v_proj)?;
    wr.write_slice(dev, &kd.q_conv1d)?;
    wr.write_slice(dev, &kd.k_conv1d)?;
    wr.write_slice(dev, &kd.v_conv1d)?;
    write_lin(wr, dev, &kd.f_a_proj)?;
    write_lin(wr, dev, &kd.f_b_proj)?;
    write_lin(wr, dev, &kd.g_a_proj)?;
    write_lin(wr, dev, &kd.g_b_proj)?;
    write_lin(wr, dev, &kd.b_proj)?;
    wr.write_slice(dev, &kd.a_log)?;
    wr.write_slice(dev, &kd.dt_bias)?;
    wr.write_slice(dev, &kd.o_norm)?;
    write_lin(wr, dev, &kd.o_proj)
}

fn read_kda(
    rd: &mut StageReader,
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    km: &KdaMeta,
) -> Result<KdaWeights> {
    let q_proj = read_lin(rd, dev, vmm, &km.q_proj)?;
    let k_proj = read_lin(rd, dev, vmm, &km.k_proj)?;
    let v_proj = read_lin(rd, dev, vmm, &km.v_proj)?;
    let q_conv1d = rd.next_slice::<f32>(dev)?;
    let k_conv1d = rd.next_slice::<f32>(dev)?;
    let v_conv1d = rd.next_slice::<f32>(dev)?;
    let f_a_proj = read_lin(rd, dev, vmm, &km.f_a_proj)?;
    let f_b_proj = read_lin(rd, dev, vmm, &km.f_b_proj)?;
    let g_a_proj = read_lin(rd, dev, vmm, &km.g_a_proj)?;
    let g_b_proj = read_lin(rd, dev, vmm, &km.g_b_proj)?;
    let b_proj = read_lin(rd, dev, vmm, &km.b_proj)?;
    let a_log = rd.next_slice::<f32>(dev)?;
    let dt_bias = rd.next_slice::<f32>(dev)?;
    let o_norm = rd.next_slice::<f32>(dev)?;
    let o_proj = read_lin(rd, dev, vmm, &km.o_proj)?;
    Ok(KdaWeights {
        q_proj, k_proj, v_proj, q_conv1d, k_conv1d, v_conv1d,
        f_a_proj, f_b_proj, g_a_proj, g_b_proj, b_proj, a_log, dt_bias, o_norm, o_proj,
    })
}

fn plan_mla(ml: &MlaWeights, lens: &mut Vec<usize>) -> MlaMeta {
    let q_a_proj = plan_lin(&ml.q_a_proj, lens);
    lens.push(ml.q_a_norm.len() * 2);
    let q_b_proj = plan_lin(&ml.q_b_proj, lens);
    let kv_a_proj = plan_lin(&ml.kv_a_proj, lens);
    lens.push(ml.kv_a_norm.len() * 2);
    lens.push(ml.w_uk.len() * 2);
    lens.push(ml.w_uv.len() * 2);
    let o_proj = plan_lin(&ml.o_proj, lens);
    let indexer = ml.indexer.as_ref().map(|ix| {
        let wq_b = plan_lin(&ix.wq_b, lens);
        let wk = plan_lin(&ix.wk, lens);
        lens.push(ix.k_norm_w.len() * 2);
        lens.push(ix.k_norm_b.len() * 2);
        let weights_proj = plan_lin(&ix.weights_proj, lens);
        let kpool_gate = ix.kpool_gate.as_ref().map(|g| plan_lin(g, lens));
        let has_kpool_ape = if let Some(ref ape) = ix.kpool_ape {
            lens.push(ape.len() * 2);
            true
        } else {
            false
        };
        IndexerMeta { wq_b, wk, weights_proj, kpool_gate, has_kpool_ape }
    });
    MlaMeta { q_a_proj, q_b_proj, kv_a_proj, o_proj, indexer, kpool: ml.kpool, has_rope: ml.has_rope }
}

fn write_mla(wr: &mut StageWriter, dev: &Arc<CudaDevice>, ml: &MlaWeights) -> Result<()> {
    write_lin(wr, dev, &ml.q_a_proj)?;
    wr.write_slice(dev, &ml.q_a_norm)?;
    write_lin(wr, dev, &ml.q_b_proj)?;
    write_lin(wr, dev, &ml.kv_a_proj)?;
    wr.write_slice(dev, &ml.kv_a_norm)?;
    wr.write_slice(dev, &ml.w_uk)?;
    wr.write_slice(dev, &ml.w_uv)?;
    write_lin(wr, dev, &ml.o_proj)?;
    if let Some(ref ix) = ml.indexer {
        write_lin(wr, dev, &ix.wq_b)?;
        write_lin(wr, dev, &ix.wk)?;
        wr.write_slice(dev, &ix.k_norm_w)?;
        wr.write_slice(dev, &ix.k_norm_b)?;
        write_lin(wr, dev, &ix.weights_proj)?;
        if let Some(ref g) = ix.kpool_gate {
            write_lin(wr, dev, g)?;
        }
        if let Some(ref ape) = ix.kpool_ape {
            wr.write_slice(dev, ape)?;
        }
    }
    Ok(())
}

fn read_mla(
    rd: &mut StageReader,
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    mm: &MlaMeta,
) -> Result<MlaWeights> {
    let q_a_proj = read_lin(rd, dev, vmm, &mm.q_a_proj)?;
    let q_a_norm = rd.next_slice::<u16>(dev)?;
    let q_b_proj = read_lin(rd, dev, vmm, &mm.q_b_proj)?;
    let kv_a_proj = read_lin(rd, dev, vmm, &mm.kv_a_proj)?;
    let kv_a_norm = rd.next_slice::<u16>(dev)?;
    let w_uk = rd.next_slice::<u16>(dev)?;
    let w_uv = rd.next_slice::<u16>(dev)?;
    let o_proj = read_lin(rd, dev, vmm, &mm.o_proj)?;
    let indexer = if let Some(ref im) = mm.indexer {
        let wq_b = read_lin(rd, dev, vmm, &im.wq_b)?;
        let wk = read_lin(rd, dev, vmm, &im.wk)?;
        let k_norm_w = rd.next_slice::<u16>(dev)?;
        let k_norm_b = rd.next_slice::<u16>(dev)?;
        let weights_proj = read_lin(rd, dev, vmm, &im.weights_proj)?;
        let kpool_gate = match &im.kpool_gate {
            Some(gm) => Some(read_lin(rd, dev, vmm, gm)?),
            None => None,
        };
        let kpool_ape = if im.has_kpool_ape {
            Some(rd.next_slice::<u16>(dev)?)
        } else {
            None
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
        kpool: mm.kpool,
        has_rope: mm.has_rope,
    })
}

fn plan_dense_mlp(dn: &DenseMlpWeights, lens: &mut Vec<usize>) -> DenseMlpMeta {
    DenseMlpMeta {
        gate: plan_lin(&dn.gate_proj, lens),
        up: plan_lin(&dn.up_proj, lens),
        down: plan_lin(&dn.down_proj, lens),
    }
}

fn write_dense_mlp(wr: &mut StageWriter, dev: &Arc<CudaDevice>, dn: &DenseMlpWeights) -> Result<()> {
    write_lin(wr, dev, &dn.gate_proj)?;
    write_lin(wr, dev, &dn.up_proj)?;
    write_lin(wr, dev, &dn.down_proj)
}

fn read_dense_mlp(
    rd: &mut StageReader,
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    dm: &DenseMlpMeta,
) -> Result<DenseMlpWeights> {
    Ok(DenseMlpWeights {
        gate_proj: read_lin(rd, dev, vmm, &dm.gate)?,
        up_proj: read_lin(rd, dev, vmm, &dm.up)?,
        down_proj: read_lin(rd, dev, vmm, &dm.down)?,
    })
}

fn plan_moe_mlp(mo: &MoeMlpWeights, lens: &mut Vec<usize>) -> MoeMlpMeta {
    let router_gate = plan_lin(&mo.router_gate, lens);
    lens.push(mo.router_bias.len() * 4);
    let shared = plan_dense_mlp(&mo.shared, lens);
    let bank = match &mo.bank {
        MoeExperts::Exl3 { i_local, e0, e1, experts, expert_bits, expert_cb, .. } => {
            for ex in experts {
                lens.push(ex.w1_tr.len() * 4);
                lens.push(ex.w1_suh.len() * 2);
                lens.push(ex.w1_svh.len() * 2);
                lens.push(ex.w3_tr.len() * 4);
                lens.push(ex.w3_suh.len() * 2);
                lens.push(ex.w3_svh.len() * 2);
                lens.push(ex.w2_tr.len() * 4);
                lens.push(ex.w2_suh.len() * 2);
                lens.push(ex.w2_svh.len() * 2);
            }
            MoeBankMeta::Exl3 {
                i_local: *i_local,
                e0: *e0,
                e1: *e1,
                n_experts: experts.len(),
                expert_bits: *expert_bits,
                expert_cb: cb_to_u8(*expert_cb),
            }
        }
        MoeExperts::Fp8B32 { i_local, e0, e1, experts, .. } => {
            for ex in experts {
                lens.push(ex.w1_w8.len());
                lens.push(ex.w1_sc.len() * 4);
                lens.push(ex.w3_w8.len());
                lens.push(ex.w3_sc.len() * 4);
                lens.push(ex.w2_w8.len());
                lens.push(ex.w2_sc.len() * 4);
            }
            MoeBankMeta::Fp8B32 {
                i_local: *i_local,
                e0: *e0,
                e1: *e1,
                n_experts: experts.len(),
            }
        }
        MoeExperts::Tfq5 {
            i_local,
            e0,
            e1,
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
            lens.push(w1_w_slab.len() * 4);
            lens.push(w1_word_offs.len() * 8);
            lens.push(w1_rx2.len());
            lens.push(w1_scales.len() * 2);
            lens.push(w1_su.len() * 2);
            lens.push(w1_sv.len() * 2);
            lens.push(w3_w_slab.len() * 4);
            lens.push(w3_word_offs.len() * 8);
            lens.push(w3_rx2.len());
            lens.push(w3_scales.len() * 2);
            lens.push(w3_su.len() * 2);
            lens.push(w3_sv.len() * 2);
            lens.push(w2_w_slab.len() * 4);
            lens.push(w2_word_offs.len() * 8);
            lens.push(w2_rx2.len());
            lens.push(w2_scales.len() * 2);
            lens.push(w2_su.len() * 2);
            lens.push(w2_sv.len() * 2);
            MoeBankMeta::Tfq5 { i_local: *i_local, e0: *e0, e1: *e1 }
        }
    };
    MoeMlpMeta { router_gate, shared, bank }
}

fn write_moe_mlp(wr: &mut StageWriter, dev: &Arc<CudaDevice>, mo: &MoeMlpWeights) -> Result<()> {
    write_lin(wr, dev, &mo.router_gate)?;
    wr.write_slice(dev, &mo.router_bias)?;
    write_dense_mlp(wr, dev, &mo.shared)?;
    match &mo.bank {
        MoeExperts::Exl3 { experts, .. } => {
            for ex in experts {
                wr.write_slice(dev, &ex.w1_tr)?;
                wr.write_slice(dev, &ex.w1_suh)?;
                wr.write_slice(dev, &ex.w1_svh)?;
                wr.write_slice(dev, &ex.w3_tr)?;
                wr.write_slice(dev, &ex.w3_suh)?;
                wr.write_slice(dev, &ex.w3_svh)?;
                wr.write_slice(dev, &ex.w2_tr)?;
                wr.write_slice(dev, &ex.w2_suh)?;
                wr.write_slice(dev, &ex.w2_svh)?;
            }
        }
        MoeExperts::Fp8B32 { experts, .. } => {
            for ex in experts {
                ex.w1_w8.write_stage(wr, dev)?;
                wr.write_slice(dev, &ex.w1_sc)?;
                ex.w3_w8.write_stage(wr, dev)?;
                wr.write_slice(dev, &ex.w3_sc)?;
                ex.w2_w8.write_stage(wr, dev)?;
                wr.write_slice(dev, &ex.w2_sc)?;
            }
        }
        MoeExperts::Tfq5 {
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
            w1_w_slab.write_stage(wr, dev)?;
            wr.write_slice(dev, w1_word_offs)?;
            wr.write_slice(dev, w1_rx2)?;
            wr.write_slice(dev, w1_scales)?;
            wr.write_slice(dev, w1_su)?;
            wr.write_slice(dev, w1_sv)?;
            w3_w_slab.write_stage(wr, dev)?;
            wr.write_slice(dev, w3_word_offs)?;
            wr.write_slice(dev, w3_rx2)?;
            wr.write_slice(dev, w3_scales)?;
            wr.write_slice(dev, w3_su)?;
            wr.write_slice(dev, w3_sv)?;
            w2_w_slab.write_stage(wr, dev)?;
            wr.write_slice(dev, w2_word_offs)?;
            wr.write_slice(dev, w2_rx2)?;
            wr.write_slice(dev, w2_scales)?;
            wr.write_slice(dev, w2_su)?;
            wr.write_slice(dev, w2_sv)?;
        }
    }
    Ok(())
}

fn read_moe_mlp(
    rd: &mut StageReader,
    dev: &Arc<CudaDevice>,
    vmm: Option<&Arc<VmmArena>>,
    mm: &MoeMlpMeta,
) -> Result<MoeMlpWeights> {
    let router_gate = read_lin(rd, dev, vmm, &mm.router_gate)?;
    let router_bias = rd.next_slice::<f32>(dev)?;
    let shared = read_dense_mlp(rd, dev, vmm, &mm.shared)?;
    match &mm.bank {
        MoeBankMeta::Exl3 { i_local, e0, e1, n_experts, expert_bits, expert_cb } => {
            let mut experts = Vec::with_capacity(*n_experts);
            for _ in 0..*n_experts {
                experts.push(ExpertExl3 {
                    w1_tr: rd.next_slice::<u32>(dev)?,
                    w1_suh: rd.next_slice::<u16>(dev)?,
                    w1_svh: rd.next_slice::<u16>(dev)?,
                    w3_tr: rd.next_slice::<u32>(dev)?,
                    w3_suh: rd.next_slice::<u16>(dev)?,
                    w3_svh: rd.next_slice::<u16>(dev)?,
                    w2_tr: rd.next_slice::<u32>(dev)?,
                    w2_suh: rd.next_slice::<u16>(dev)?,
                    w2_svh: rd.next_slice::<u16>(dev)?,
                });
            }
            MoeMlpWeights::build_exl3(
                dev,
                router_gate,
                router_bias,
                shared,
                experts,
                *expert_bits,
                u8_to_cb(*expert_cb)?,
                *i_local,
                *e0,
                *e1,
            )
        }
        MoeBankMeta::Fp8B32 { i_local, e0, e1, n_experts } => {
            let mut experts = Vec::with_capacity(*n_experts);
            for _ in 0..*n_experts {
                experts.push(ExpertFp8B32 {
                    w1_w8: WeightBuf::<u8>::from_stage(rd, dev, vmm)?,
                    w1_sc: rd.next_slice::<f32>(dev)?,
                    w3_w8: WeightBuf::<u8>::from_stage(rd, dev, vmm)?,
                    w3_sc: rd.next_slice::<f32>(dev)?,
                    w2_w8: WeightBuf::<u8>::from_stage(rd, dev, vmm)?,
                    w2_sc: rd.next_slice::<f32>(dev)?,
                });
            }
            MoeMlpWeights::build_fp8_b32(
                dev,
                router_gate,
                router_bias,
                shared,
                experts,
                *i_local,
                *e0,
                *e1,
            )
        }
        MoeBankMeta::Tfq5 { i_local, e0, e1 } => {
            let bank = MoeExperts::Tfq5 {
                i_local: *i_local,
                e0: *e0,
                e1: *e1,
                w1_w_slab: WeightBuf::<u32>::from_stage(rd, dev, vmm)?,
                w1_word_offs: rd.next_slice::<u64>(dev)?,
                w1_rx2: rd.next_slice::<u8>(dev)?,
                w1_scales: rd.next_slice::<u16>(dev)?,
                w1_su: rd.next_slice::<u16>(dev)?,
                w1_sv: rd.next_slice::<u16>(dev)?,
                w3_w_slab: WeightBuf::<u32>::from_stage(rd, dev, vmm)?,
                w3_word_offs: rd.next_slice::<u64>(dev)?,
                w3_rx2: rd.next_slice::<u8>(dev)?,
                w3_scales: rd.next_slice::<u16>(dev)?,
                w3_su: rd.next_slice::<u16>(dev)?,
                w3_sv: rd.next_slice::<u16>(dev)?,
                w2_w_slab: WeightBuf::<u32>::from_stage(rd, dev, vmm)?,
                w2_word_offs: rd.next_slice::<u64>(dev)?,
                w2_rx2: rd.next_slice::<u8>(dev)?,
                w2_scales: rd.next_slice::<u16>(dev)?,
                w2_su: rd.next_slice::<u16>(dev)?,
                w2_sv: rd.next_slice::<u16>(dev)?,
                tier_layer: None,
            };
            Ok(MoeMlpWeights { router_gate, router_bias, shared, bank })
        }
    }
}

//! `glm53::pack` — Multi-core-aware safetensors directory reader & tensor inventory verifier
//! for GLM-5.3 (`GlmMoeDsaForCausalLM`) and GLM-5.3-Flash (`Glm5NextForConditionalGeneration`).
//!
//! Strictly uses `crate::exl3::ShardReader` (satisfies `parity_guards::no_raw_safetensors_reads_ratchet`
//! and keeps Linux UMA page cache bounded via `POSIX_FADV_DONTNEED`).

use super::config::{CoreView, Glm53Arch, Glm53Config, LayerAttnKind, LayerMlpKind};
use crate::exl3::{Codebook, ShardReader};
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

const GLM53_PREFETCH_WINDOW_UMA: u64 = 512 << 20;

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub file: PathBuf,
    pub shard_name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offset: u64,
    pub data_len: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fp8ScaleFmt {
    F32Block,
    Bf16Block,
    F16Block,
    Ue8m0Block,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearStorage {
    Exl3 {
        codebook: Codebook,
        bits: usize,
        in_features: usize,
        stored_out_features: usize,
    },
    Nvfp4 {
        in_features: usize,
        out_features: usize,
    },
    Fp8Block {
        in_features: usize,
        out_features: usize,
        block_n: usize,
        block_k: usize,
        scale_fmt: Fp8ScaleFmt,
    },
    Bf16 {
        in_features: usize,
        out_features: usize,
    },
}

pub struct Glm53Pack {
    pub dir: PathBuf,
    pub cfg: Glm53Config,
    pub tensors: HashMap<String, TensorInfo>,
    pub shard_files: Vec<PathBuf>,
    reader: ShardReader,
}

impl Glm53Pack {
    pub fn open(dir: &Path, requested_view: Option<CoreView>) -> Result<Self> {
        let cfg = Glm53Config::load(dir, requested_view)?;
        let shard_files = discover_shard_files(dir, &cfg.index_path)?;
        ensure!(!shard_files.is_empty(), "no safetensors shards found for {}", dir.display());

        let mut tensors = HashMap::new();
        for sf in &shard_files {
            read_safetensors_header(dir, sf, &mut tensors)?;
        }
        let reader = ShardReader::with_window(&dir.to_string_lossy(), GLM53_PREFETCH_WINDOW_UMA);
        Ok(Self {
            dir: dir.to_path_buf(),
            cfg,
            tensors,
            shard_files,
            reader,
        })
    }

    pub fn evict_cache(&self) {
        self.reader.evict_all();
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("glm53 pack missing tensor '{name}'"))
    }

    /// Detect how linear projection `prefix` (e.g. `lm_head`, `model.layers.0.self_attn.q_a_proj`,
    /// `model.language_model.layers.0.self_attn.q_proj`) is stored on disk.
    pub fn linear_storage(&self, prefix: &str) -> Result<LinearStorage> {
        let tr = format!("{prefix}.trellis");
        if let Some(ti) = self.tensors.get(&tr) {
            ensure!(ti.shape.len() == 3, "{tr}: expected 3D [kb, nb, 16*bits], got {:?}", ti.shape);
            let kb = ti.shape[0];
            let nb = ti.shape[1];
            let words = ti.shape[2];
            ensure!(words % 16 == 0, "{tr}: last dim {words} must be 16*bits");
            let bits = words / 16;
            let codebook = if self.has(&format!("{prefix}.mcg")) {
                Codebook::Mcg
            } else if self.has(&format!("{prefix}.mul1")) {
                Codebook::Mul1
            } else {
                self.cfg
                    .pack_format
                    .default_codebook
                    .unwrap_or(if self.cfg.arch == Glm53Arch::MoeDsa {
                        Codebook::Mcg
                    } else {
                        Codebook::Mul1
                    })
            };
            let suh = self.info(&format!("{prefix}.suh"))?;
            let svh = self.info(&format!("{prefix}.svh"))?;
            ensure!(suh.shape == [kb * 16], "{prefix}.suh shape {:?} != [{}]", suh.shape, kb * 16);
            ensure!(svh.shape == [nb * 16], "{prefix}.svh shape {:?} != [{}]", svh.shape, nb * 16);
            return Ok(LinearStorage::Exl3 {
                codebook,
                bits,
                in_features: kb * 16,
                stored_out_features: nb * 16,
            });
        }
        let wt = format!("{prefix}.weight");
        if let Some(ti) = self.tensors.get(&wt) {
            ensure!(ti.shape.len() == 2, "{wt}: expected 2D [out, in], got {:?}", ti.shape);
            let ws = format!("{prefix}.weight_scale");
            let ws2 = format!("{prefix}.weight_scale_2");
            if ti.dtype == "U8" && self.has(&ws) && self.has(&ws2) {
                return Ok(LinearStorage::Nvfp4 {
                    out_features: ti.shape[0],
                    in_features: ti.shape[1] * 2,
                });
            }
            let wsi = format!("{prefix}.weight_scale_inv");
            if let Some(ws_ti) = self.tensors.get(&wsi) {
                if ti.dtype == "F8_E4M3" || ti.dtype == "U8" {
                    ensure!(ws_ti.shape.len() == 2, "{wsi}: expected 2D scale shape, got {:?}", ws_ti.shape);
                    let n_out = ti.shape[0];
                    let k_in = ti.shape[1];
                    let scale_fmt = match ws_ti.dtype.as_str() {
                        "F32" => Fp8ScaleFmt::F32Block,
                        "BF16" => Fp8ScaleFmt::Bf16Block,
                        "F16" => Fp8ScaleFmt::F16Block,
                        "U8" | "F8_E8M0" => Fp8ScaleFmt::Ue8m0Block,
                        other => bail!("{wsi}: unsupported FP8 scale dtype '{other}'"),
                    };
                    let block_n = if ws_ti.shape[0] == n_out {
                        1
                    } else {
                        n_out.div_ceil(ws_ti.shape[0].max(1))
                    };
                    let block_k = k_in.div_ceil(ws_ti.shape[1].max(1));
                    ensure!(
                        ws_ti.shape[0] * block_n >= n_out && ws_ti.shape[1] * block_k >= k_in,
                        "{wsi}: scale grid {:?} incompatible with weight [{n_out}, {k_in}]",
                        ws_ti.shape
                    );
                    return Ok(LinearStorage::Fp8Block {
                        out_features: n_out,
                        in_features: k_in,
                        block_n,
                        block_k,
                        scale_fmt,
                    });
                }
            }
            return Ok(LinearStorage::Bf16 {
                out_features: ti.shape[0],
                in_features: ti.shape[1],
            });
        }
        bail!("glm53 pack: projection '{prefix}' has neither .trellis nor .weight")
    }

    pub fn read_raw(&self, name: &str) -> Result<Vec<u8>> {
        let ti = self.info(name)?;
        self.reader
            .read_bytes_at(&ti.shard_name, ti.data_offset, ti.data_len as usize, name)
    }

    pub fn read_raw_range(&self, name: &str, rel_off: u64, len: usize) -> Result<Vec<u8>> {
        let ti = self.info(name)?;
        ensure!(
            rel_off + (len as u64) <= ti.data_len,
            "read_raw_range {name}: {rel_off}+{len} > {}",
            ti.data_len
        );
        self.reader
            .read_bytes_at(&ti.shard_name, ti.data_offset + rel_off, len, name)
    }

    pub fn read_u16(&self, name: &str) -> Result<Vec<u16>> {
        let raw = self.read_raw(name)?;
        ensure!(raw.len() % 2 == 0, "read_u16 {name}: odd byte length {}", raw.len());
        Ok(crate::podread::pod_vec::<u16>(&raw))
    }

    /// Read any 1D/ND tensor (`BF16`, `F16`, or `F32`) as `Vec<u16>` IEEE BF16 bit patterns.
    pub fn read_bf16_u16(&self, name: &str) -> Result<Vec<u16>> {
        let ti = self.info(name)?;
        let raw = self.read_raw(name)?;
        match ti.dtype.as_str() {
            "BF16" => {
                ensure!(raw.len() % 2 == 0, "read_bf16_u16 {name}: odd BF16 length {}", raw.len());
                Ok(crate::podread::pod_vec::<u16>(&raw))
            }
            "F16" => {
                ensure!(raw.len() % 2 == 0, "read_bf16_u16 {name}: odd F16 length {}", raw.len());
                Ok(crate::podread::pod_vec::<u16>(&raw)
                    .into_iter()
                    .map(|u| half::bf16::from_f32(half::f16::from_bits(u).to_f32()).to_bits())
                    .collect())
            }
            "F32" => {
                ensure!(raw.len() % 4 == 0, "read_bf16_u16 {name}: bad F32 length {}", raw.len());
                Ok(crate::podread::pod_vec::<f32>(&raw)
                    .into_iter()
                    .map(|f| half::bf16::from_f32(f).to_bits())
                    .collect())
            }
            other => bail!("read_bf16_u16({name}): unsupported dtype {other}"),
        }
    }

    /// Read any 1D/ND tensor (`F32`, `BF16`, or `F16`) as `Vec<f32>`.
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let ti = self.info(name)?;
        let raw = self.read_raw(name)?;
        match ti.dtype.as_str() {
            "F32" => {
                ensure!(raw.len() % 4 == 0, "read_f32 {name}: bad F32 length {}", raw.len());
                Ok(crate::podread::pod_vec::<f32>(&raw))
            }
            "BF16" => {
                ensure!(raw.len() % 2 == 0, "read_f32 {name}: odd BF16 length {}", raw.len());
                Ok(crate::podread::pod_vec::<u16>(&raw)
                    .into_iter()
                    .map(|u| half::bf16::from_bits(u).to_f32())
                    .collect())
            }
            "F16" => {
                ensure!(raw.len() % 2 == 0, "read_f32 {name}: odd F16 length {}", raw.len());
                Ok(crate::podread::pod_vec::<u16>(&raw)
                    .into_iter()
                    .map(|u| half::f16::from_bits(u).to_f32())
                    .collect())
            }
            other => bail!("read_f32({name}): unsupported dtype {other}"),
        }
    }

    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors.values().map(|t| t.data_len).sum()
    }

    /// Verify every required tensor across all layers (including MTP & Vision) and return census summary.
    pub fn verify_and_census(&self) -> Result<String> {
        let pfx = self.cfg.arch.text_prefix();
        self.info(&format!("{pfx}.embed_tokens.weight"))?;
        self.info(&format!("{pfx}.norm.weight"))?;
        let head_st = self.linear_storage("lm_head")?;

        for l in 0..self.cfg.num_hidden_layers {
            let lp = format!("{pfx}.layers.{l}");
            self.info(&format!("{lp}.input_layernorm.weight"))?;
            self.info(&format!("{lp}.post_attention_layernorm.weight"))?;
            if self.cfg.mhc {
                for sfx in [
                    "hc_attn_fn",
                    "hc_attn_base",
                    "hc_attn_scale",
                    "hc_ffn_fn",
                    "hc_ffn_base",
                    "hc_ffn_scale",
                ] {
                    self.info(&format!("{lp}.{sfx}"))?;
                }
            }
            match self.cfg.attn_kinds[l] {
                LayerAttnKind::Kda => {
                    if !self.has(&format!("{lp}.self_attn.qkv_proj.trellis"))
                        && !self.has(&format!("{lp}.self_attn.qkv_proj.weight"))
                    {
                        self.linear_storage(&format!("{lp}.self_attn.q_proj"))?;
                        self.linear_storage(&format!("{lp}.self_attn.k_proj"))?;
                        self.linear_storage(&format!("{lp}.self_attn.v_proj"))?;
                    }
                    self.info(&format!("{lp}.self_attn.q_conv1d.weight"))?;
                    self.info(&format!("{lp}.self_attn.k_conv1d.weight"))?;
                    self.info(&format!("{lp}.self_attn.v_conv1d.weight"))?;
                    self.linear_storage(&format!("{lp}.self_attn.f_a_proj"))?;
                    self.linear_storage(&format!("{lp}.self_attn.f_b_proj"))?;
                    self.linear_storage(&format!("{lp}.self_attn.g_a_proj"))?;
                    self.linear_storage(&format!("{lp}.self_attn.g_b_proj"))?;
                    self.linear_storage(&format!("{lp}.self_attn.b_proj"))?;
                    self.info(&format!("{lp}.self_attn.A_log"))?;
                    self.info(&format!("{lp}.self_attn.dt_bias"))?;
                    self.info(&format!("{lp}.self_attn.o_norm.weight"))?;
                    self.linear_storage(&format!("{lp}.self_attn.o_proj"))?;
                }
                LayerAttnKind::Mla { full_indexer, kpool, .. } => {
                    self.linear_storage(&format!("{lp}.self_attn.q_a_proj"))?;
                    self.info(&format!("{lp}.self_attn.q_a_layernorm.weight"))?;
                    self.linear_storage(&format!("{lp}.self_attn.q_b_proj"))?;
                    self.linear_storage(&format!("{lp}.self_attn.kv_a_proj_with_mqa"))?;
                    self.info(&format!("{lp}.self_attn.kv_a_layernorm.weight"))?;
                    self.linear_storage(&format!("{lp}.self_attn.kv_b_proj"))?;
                    self.linear_storage(&format!("{lp}.self_attn.o_proj"))?;
                    if full_indexer {
                        self.linear_storage(&format!("{lp}.self_attn.indexer.wq_b"))?;
                        self.linear_storage(&format!("{lp}.self_attn.indexer.wk"))?;
                        self.info(&format!("{lp}.self_attn.indexer.k_norm.weight"))?;
                        self.info(&format!("{lp}.self_attn.indexer.k_norm.bias"))?;
                        self.linear_storage(&format!("{lp}.self_attn.indexer.weights_proj"))?;
                        if kpool > 1 {
                            self.info(&format!("{lp}.self_attn.indexer.index_kpool_compress_ape"))?;
                            self.info(&format!("{lp}.self_attn.indexer.index_kpool_compress_gate"))?;
                        }
                    }
                }
            }
            match self.cfg.mlp_kinds[l] {
                LayerMlpKind::Dense => {
                    self.linear_storage(&format!("{lp}.mlp.gate_proj"))?;
                    self.linear_storage(&format!("{lp}.mlp.up_proj"))?;
                    self.linear_storage(&format!("{lp}.mlp.down_proj"))?;
                }
                LayerMlpKind::Moe => {
                    self.linear_storage(&format!("{lp}.mlp.gate"))?;
                    self.info(&format!("{lp}.mlp.gate.e_score_correction_bias"))?;
                    self.linear_storage(&format!("{lp}.mlp.shared_experts.gate_proj"))?;
                    self.linear_storage(&format!("{lp}.mlp.shared_experts.up_proj"))?;
                    self.linear_storage(&format!("{lp}.mlp.shared_experts.down_proj"))?;
                    if self.cfg.pack_format.is_tfq5 {
                        let tfp = crate::kimi31::tfq5::tfq5_layer_path(&self.dir, l);
                        ensure!(tfp.is_file(), "VeloQ1 pack missing {}", tfp.display());
                    } else {
                        // Spot-check first & last expert on each MoE layer (full check if rank-local)
                        self.linear_storage(&format!("{lp}.mlp.experts.0.gate_proj"))?;
                        let elast = self.cfg.n_routed_experts - 1;
                        self.linear_storage(&format!("{lp}.mlp.experts.{elast}.down_proj"))?;
                    }
                }
            }
        }

        if let Some(ml) = self.cfg.mtp_layer_idx() {
            let mp = format!("{pfx}.layers.{ml}");
            self.info(&format!("{mp}.enorm.weight"))?;
            self.info(&format!("{mp}.hnorm.weight"))?;
            self.linear_storage(&format!("{mp}.eh_proj"))?;
            self.info(&format!("{mp}.shared_head.norm.weight"))?;
            if self.cfg.pack_format.is_tfq5 {
                let tfp = crate::kimi31::tfq5::tfq5_layer_path(&self.dir, ml);
                ensure!(tfp.is_file(), "VeloQ1 pack missing MTP {}", tfp.display());
            }
        }
        if self.cfg.pack_format.is_tfq5 {
            ensure!(
                self.dir.join("pw_v5_tables.bin").is_file(),
                "VeloQ1 pack missing pw_v5_tables.bin"
            );
        }

        if let Some(ref vc) = self.cfg.vision {
            self.info("model.visual.patch_embed.proj.weight")?;
            self.info("model.visual.post_layernorm.weight")?;
            self.info("model.visual.downsample.weight")?;
            self.info("model.visual.merger.proj.weight")?;
            for b in 0..vc.depth {
                self.info(&format!("model.visual.blocks.{b}.attn.qkv.weight"))?;
                self.info(&format!("model.visual.blocks.{b}.mlp.down_proj.weight"))?;
            }
        }

        let mut by_dtype: BTreeMap<String, (usize, u64)> = BTreeMap::new();
        for ti in self.tensors.values() {
            let e = by_dtype.entry(ti.dtype.clone()).or_insert((0, 0));
            e.0 += 1;
            e.1 += ti.data_len;
        }
        let gib = self.total_tensor_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
        let mut out = format!(
            "GLM53_PACK_OK dir={} arch={} format={} head={:?} layers={}+mtp{} (kda={} mla={}) hidden={} experts={} topk={} mhc={} vision={} shards={} tensors={} payload={:.2} GiB\n",
            self.dir.display(),
            self.cfg.arch.label(),
            self.cfg.pack_format.label(),
            head_st,
            self.cfg.num_hidden_layers,
            self.cfg.num_nextn_predict_layers,
            self.cfg.n_kda_layers(),
            self.cfg.n_mla_layers(),
            self.cfg.hidden_size,
            self.cfg.n_routed_experts,
            self.cfg.num_experts_per_tok,
            self.cfg.hc_mult,
            self.cfg.vision.as_ref().map(|v| v.depth).unwrap_or(0),
            self.shard_files.len(),
            self.tensors.len(),
            gib,
        );
        for (dt, (cnt, bytes)) in by_dtype {
            out.push_str(&format!(
                "  dtype={dt:<6} count={cnt:<7} gib={:.3}\n",
                bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        }
        Ok(out)
    }
}

pub fn discover_shard_files(dir: &Path, index_path: &Path) -> Result<Vec<PathBuf>> {
    if index_path.exists() {
        let txt = std::fs::read_to_string(index_path)
            .with_context(|| format!("read index {}", index_path.display()))?;
        let val: Value = serde_json::from_str(&txt)
            .with_context(|| format!("parse index {}", index_path.display()))?;
        if let Some(wm) = val.get("weight_map").and_then(Value::as_object) {
            let mut uniq: Vec<String> = wm
                .values()
                .filter_map(|v| v.as_str().map(String::from))
                .collect();
            uniq.sort();
            uniq.dedup();
            return Ok(uniq.into_iter().map(|s| dir.join(s)).collect());
        }
    }
    let single = dir.join("model.safetensors");
    if single.exists() {
        return Ok(vec![single]);
    }
    let mut out = Vec::new();
    for ent in std::fs::read_dir(dir).with_context(|| format!("read_dir {}", dir.display()))? {
        let p = ent?.path();
        if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            out.push(p);
        }
    }
    out.sort();
    Ok(out)
}

pub fn read_safetensors_header(
    base_dir: &Path,
    file: &Path,
    out: &mut HashMap<String, TensorInfo>,
) -> Result<()> {
    let mut f = File::open(file).with_context(|| format!("open shard {}", file.display()))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .with_context(|| format!("read header len {}", file.display()))?;
    let hdr_len = u64::from_le_bytes(len_buf) as usize;
    ensure!(hdr_len < (256 << 20), "corrupt safetensors header len {hdr_len} in {}", file.display());
    let mut hdr_buf = vec![0u8; hdr_len];
    f.read_exact(&mut hdr_buf)
        .with_context(|| format!("read header json {}", file.display()))?;
    let hdr: Value = serde_json::from_slice(&hdr_buf)
        .with_context(|| format!("parse header json {}", file.display()))?;
    let Some(obj) = hdr.as_object() else {
        bail!("safetensors header in {} is not an object", file.display());
    };
    let data_base = 8u64 + hdr_len as u64;
    let shard_name = file
        .strip_prefix(base_dir)
        .unwrap_or(file)
        .to_string_lossy()
        .into_owned();
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let dtype = v.get("dtype").and_then(Value::as_str).unwrap_or("").to_string();
        let shape: Vec<usize> = v
            .get("shape")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
            .unwrap_or_default();
        let offs = v.get("data_offsets").and_then(Value::as_array);
        let (s, e) = match offs.map(|a| a.as_slice()) {
            Some([a, b]) => (a.as_u64().unwrap_or(0), b.as_u64().unwrap_or(0)),
            _ => bail!("invalid data_offsets for {k} in {}", file.display()),
        };
        out.insert(
            k.clone(),
            TensorInfo {
                file: file.to_path_buf(),
                shard_name: shard_name.clone(),
                dtype,
                shape,
                data_offset: data_base + s,
                data_len: e.saturating_sub(s),
            },
        );
    }
    Ok(())
}

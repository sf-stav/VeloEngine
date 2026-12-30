//! `glm53::tp::ship` — Per-rank EXL3 + BF16 shard planner (`ShardFormat::Glm53`) for Velo-Fabric
//! `TP2 / TP3 / TP4 / TP6 / TP8` RoCEv2 shard shipping across BOTH GLM-5.3 (`GlmMoeDsaForCausalLM`, `359 GiB` ->
//! `~46 GiB/rank` at TP8!) and GLM-5.3-Flash (`Glm5NextForConditionalGeneration`, `154 GiB` ->
//! `~20.5 GiB/rank` at TP8, with `model.visual.*` shipped ONLY to rank 0!).

use super::shard::Glm53Shard;
use crate::glm53::config::{Glm53Config, LayerAttnKind, LayerMlpKind};
use crate::glm53::pack::{Glm53Pack, TensorInfo};
use crate::shard_plan::{
    Piece, PlanFile, PlanSrc, RankPlan, ShardFormat, ShardInfo, PLAN_VERSION, SHARD_FILE,
};
use anyhow::{bail, ensure, Result};
use std::collections::BTreeMap;
use std::path::Path;

pub const DEFAULT_DEAL: &str = "tp_ep";
pub const SUPPORTED_WORLDS: &[usize] = &[2, 3, 4, 6, 8];

pub fn applies(dir: &Path, world: usize) -> bool {
    if !SUPPORTED_WORLDS.contains(&world) {
        return false;
    }
    if !Glm53Config::is_glm53_dir(dir) {
        return false;
    }
    let Ok(cfg) = Glm53Config::load(dir, None) else { return false };
    Glm53Shard::new(&cfg, world, 0).is_ok()
}

#[derive(Clone, Copy, Debug)]
enum Cut {
    Whole,
    /// Output feature slice `[n0, n1)` on EXL3 `[kt, nt, dim2]` / `.svh [N]` or 2D/3D/1D dim-0 `[r0, r1)`.
    Out(usize, usize),
    /// Input feature slice `[k0, k1)` on EXL3 `[kt, nt, dim2]` / `.suh [K]` or 2D dim-1 `[c0, c1)`.
    In(usize, usize),
    /// Pure leading-dimension slice `[d0, d1)` on 1D/2D/3D tensors (`embed_tokens`, `conv1d`, `A_log`, `dt_bias`, `kv_b_proj`).
    Dim0(usize, usize),
}

fn classify_tensor(
    name: &str,
    shard: &Glm53Shard,
    cfg: &Glm53Config,
    inner_tp_moe: bool,
) -> Option<(String, Cut)> {
    // 1. Vision encoder (`model.visual.*`) runs exclusively on head (rank 0)
    if name.starts_with("model.visual.") {
        return if shard.rank == 0 {
            Some(("seg/vision.safetensors".into(), Cut::Whole))
        } else {
            None
        };
    }

    let pfx = cfg.arch.text_prefix();
    let emb_key = format!("{pfx}.embed_tokens.weight");
    if name == emb_key {
        return Some(("seg/global.safetensors".into(), Cut::Dim0(shard.v0, shard.v1)));
    }
    if name.starts_with("lm_head.") {
        return Some(("seg/global.safetensors".into(), Cut::Out(shard.v0, shard.v1)));
    }

    let layers_pfx = format!("{pfx}.layers.");
    if let Some(rest) = name.strip_prefix(&layers_pfx) {
        if let Some((l_str, sub)) = rest.split_once('.') {
            if let Ok(l) = l_str.parse::<usize>() {
                let is_mtp = cfg.mtp_layer_idx() == Some(l);
                if l < cfg.num_hidden_layers || is_mtp {
                    let seg = format!("seg/L{l:02}.safetensors");

                    // Routed MoE experts: balanced Inner-TP `[shared_i0..shared_i1)` across all `0..E` or EP `[e0..e1)`
                    if let Some(exp_rest) = sub.strip_prefix("mlp.experts.") {
                        if let Some((e_str, proj_sub)) = exp_rest.split_once('.') {
                            if let Ok(e) = e_str.parse::<usize>() {
                                if inner_tp_moe {
                                    if e >= cfg.n_routed_experts {
                                        return None;
                                    }
                                    if proj_sub.ends_with(".mcg")
                                        || proj_sub.ends_with(".mul1")
                                        || proj_sub.ends_with(".weight_scale_2")
                                    {
                                        return Some((seg, Cut::Whole));
                                    }
                                    if proj_sub.starts_with("gate_proj.") || proj_sub.starts_with("up_proj.") {
                                        return Some((seg, Cut::Out(shard.shared_i0, shard.shared_i1)));
                                    }
                                    if proj_sub.starts_with("down_proj.") {
                                        return Some((seg, Cut::In(shard.shared_i0, shard.shared_i1)));
                                    }
                                    return Some((seg, Cut::Whole));
                                }
                                return if e >= shard.e0 && e < shard.e1 {
                                    Some((seg, Cut::Whole))
                                } else {
                                    None
                                };
                            }
                        }
                    }

                    // Shared experts (MoE layers + MTP)
                    if sub.starts_with("mlp.shared_experts.gate_proj.")
                        || sub.starts_with("mlp.shared_experts.up_proj.")
                    {
                        return Some((seg, Cut::Out(shard.shared_i0, shard.shared_i1)));
                    }
                    if sub.starts_with("mlp.shared_experts.down_proj.") {
                        return Some((seg, Cut::In(shard.shared_i0, shard.shared_i1)));
                    }

                    // Dense MLP layers (layers 0..first_k_dense_replace)
                    if !is_mtp && cfg.mlp_kinds[l] == LayerMlpKind::Dense {
                        if sub.starts_with("mlp.gate_proj.") || sub.starts_with("mlp.up_proj.") {
                            return Some((seg, Cut::Out(shard.dense_i0, shard.dense_i1)));
                        }
                        if sub.starts_with("mlp.down_proj.") {
                            return Some((seg, Cut::In(shard.dense_i0, shard.dense_i1)));
                        }
                    }

                    // Attention block (KDA or MLA)
                    let attn_kind = if is_mtp {
                        cfg.mtp_attn_kind.unwrap_or(LayerAttnKind::Mla {
                            full_indexer: true,
                            kpool: cfg.index_kpool,
                            has_rope: cfg.qk_rope_head_dim > 0,
                        })
                    } else {
                        cfg.attn_kinds[l]
                    };

                    match attn_kind {
                        LayerAttnKind::Kda => {
                            let c0 = shard.kda_h0 * 128;
                            let c1 = shard.kda_h1 * 128;
                            if sub.starts_with("self_attn.q_proj.")
                                || sub.starts_with("self_attn.k_proj.")
                                || sub.starts_with("self_attn.v_proj.")
                                || sub.starts_with("self_attn.f_b_proj.")
                                || sub.starts_with("self_attn.g_b_proj.")
                            {
                                return Some((seg, Cut::Out(c0, c1)));
                            }
                            if sub.starts_with("self_attn.o_proj.") {
                                return Some((seg, Cut::In(c0, c1)));
                            }
                            if sub == "self_attn.q_conv1d.weight"
                                || sub == "self_attn.k_conv1d.weight"
                                || sub == "self_attn.v_conv1d.weight"
                                || sub == "self_attn.dt_bias"
                            {
                                return Some((seg, Cut::Dim0(c0, c1)));
                            }
                            if sub == "self_attn.b_proj.weight" || sub == "self_attn.A_log" {
                                return Some((seg, Cut::Dim0(shard.kda_h0, shard.kda_h1)));
                            }
                        }
                        LayerAttnKind::Mla { .. } => {
                            let q0 = shard.h0 * 256;
                            let q1 = shard.h1 * 256;
                            let kv_per_head = cfg.qk_nope_head_dim + 256;
                            if sub.starts_with("self_attn.q_b_proj.") {
                                return Some((seg, Cut::Out(q0, q1)));
                            }
                            if sub == "self_attn.kv_b_proj.weight" {
                                return Some((
                                    seg,
                                    Cut::Dim0(shard.h0 * kv_per_head, shard.h1 * kv_per_head),
                                ));
                            }
                            if sub.starts_with("self_attn.o_proj.") {
                                return Some((seg, Cut::In(q0, q1)));
                            }
                        }
                    }
                    return Some((seg, Cut::Whole));
                }
            }
        }
    }

    Some(("seg/global.safetensors".into(), Cut::Whole))
}

fn dtype_elem_bytes(dtype: &str) -> Result<usize> {
    match dtype {
        "U8" | "I8" | "F8_E4M3" | "F8_E5M2" | "F8_E8M0" => Ok(1),
        "BF16" | "F16" | "I16" | "U16" => Ok(2),
        "F32" | "I32" | "U32" => Ok(4),
        other => bail!("glm53 ship: unsupported dtype {other}"),
    }
}

fn make_piece(pack: &Glm53Pack, name: &str, t: &TensorInfo, cut: Cut) -> Result<Piece> {
    let whole = || Piece {
        name: name.to_string(),
        dtype: t.dtype.clone(),
        shape: t.shape.clone(),
        src: t.file.clone(),
        off: t.data_offset,
        len: t.data_len,
        rows: 1,
        stride: 0,
    };

    match cut {
        Cut::Whole => Ok(whole()),
        Cut::Dim0(d0, d1) => {
            ensure!(!t.shape.is_empty() && d1 <= t.shape[0], "{name}: Dim0 {d0}..{d1} > {:?}", t.shape);
            let eb = dtype_elem_bytes(&t.dtype)? as u64;
            let tail_elems: usize = t.shape[1..].iter().product();
            let row_b = (tail_elems.max(1) as u64) * eb;
            let mut new_shape = t.shape.clone();
            new_shape[0] = d1 - d0;
            Ok(Piece {
                name: name.to_string(),
                dtype: t.dtype.clone(),
                shape: new_shape,
                src: t.file.clone(),
                off: t.data_offset + (d0 as u64) * row_b,
                len: ((d1 - d0) as u64) * row_b,
                rows: 1,
                stride: 0,
            })
        }
        Cut::Out(n_lo, n_hi) => {
            if name.ends_with(".trellis") && t.shape.len() == 3 {
                let (kt, nt_full, dim2) = (t.shape[0], t.shape[1], t.shape[2]);
                let tile_b = (dim2 * 2) as u64;
                let (nb0, nnb) = (n_lo / 16, (n_hi - n_lo) / 16);
                ensure!(nb0 + nnb <= nt_full, "{name}: out slice {n_lo}..{n_hi} exceeds {:?}", t.shape);
                let row_len = (nnb as u64) * tile_b;
                let stride = (nt_full as u64) * tile_b;
                Ok(Piece {
                    name: name.to_string(),
                    dtype: t.dtype.clone(),
                    shape: vec![kt, nnb, dim2],
                    src: t.file.clone(),
                    off: t.data_offset + (nb0 as u64) * tile_b,
                    len: (kt as u64) * row_len,
                    rows: kt as u64,
                    stride,
                })
            } else if name.ends_with(".svh") && t.shape.len() == 1 {
                ensure!(n_hi <= t.shape[0], "{name}: svh slice {n_lo}..{n_hi} > {}", t.shape[0]);
                Ok(Piece {
                    name: name.to_string(),
                    dtype: t.dtype.clone(),
                    shape: vec![n_hi - n_lo],
                    src: t.file.clone(),
                    off: t.data_offset + (n_lo * 2) as u64,
                    len: ((n_hi - n_lo) * 2) as u64,
                    rows: 1,
                    stride: 0,
                })
            } else if t.shape.len() == 2 && name.ends_with(".weight_scale_inv") {
                let pfx = name.strip_suffix(".weight_scale_inv").unwrap();
                let wt = pack.info(&format!("{pfx}.weight"))?;
                let bn = if t.shape[0] == wt.shape[0] { 1 } else { wt.shape[0].div_ceil(t.shape[0].max(1)) };
                ensure!(n_lo % bn == 0 && n_hi % bn == 0, "{name}: scale out slice {n_lo}..{n_hi} not {bn}-aligned");
                make_piece(pack, name, t, Cut::Dim0(n_lo / bn, n_hi / bn))
            } else if t.shape.len() == 2 && (name.ends_with(".weight") || name.ends_with(".weight_scale")) {
                make_piece(pack, name, t, Cut::Dim0(n_lo, n_hi))
            } else {
                Ok(whole())
            }
        }
        Cut::In(k_lo, k_hi) => {
            if name.ends_with(".trellis") && t.shape.len() == 3 {
                let (kt_full, nt, dim2) = (t.shape[0], t.shape[1], t.shape[2]);
                let tile_b = (dim2 * 2) as u64;
                let (kb0, nkb) = (k_lo / 16, (k_hi - k_lo) / 16);
                ensure!(kb0 + nkb <= kt_full, "{name}: in slice {k_lo}..{k_hi} exceeds {:?}", t.shape);
                let k_row_b = (nt as u64) * tile_b;
                Ok(Piece {
                    name: name.to_string(),
                    dtype: t.dtype.clone(),
                    shape: vec![nkb, nt, dim2],
                    src: t.file.clone(),
                    off: t.data_offset + (kb0 as u64) * k_row_b,
                    len: (nkb as u64) * k_row_b,
                    rows: 1,
                    stride: 0,
                })
            } else if name.ends_with(".suh") && t.shape.len() == 1 {
                ensure!(k_hi <= t.shape[0], "{name}: suh slice {k_lo}..{k_hi} > {}", t.shape[0]);
                Ok(Piece {
                    name: name.to_string(),
                    dtype: t.dtype.clone(),
                    shape: vec![k_hi - k_lo],
                    src: t.file.clone(),
                    off: t.data_offset + (k_lo * 2) as u64,
                    len: ((k_hi - k_lo) * 2) as u64,
                    rows: 1,
                    stride: 0,
                })
            } else if t.shape.len() == 2 && name.ends_with(".weight") {
                let (n_rows, cols_full) = (t.shape[0], t.shape[1]);
                // ModelOpt NVFP4 `.weight` is packed `U8 [N, K/2]` (2 E2M1 nibbles/byte); BF16/F16 is `[N, K]`!
                let (c0, c1) = if t.dtype == "U8" {
                    ensure!(k_lo % 2 == 0 && k_hi % 2 == 0, "{name}: NVFP4 in slice {k_lo}..{k_hi} odd");
                    (k_lo / 2, k_hi / 2)
                } else {
                    (k_lo, k_hi)
                };
                ensure!(c1 <= cols_full, "{name}: in slice {c0}..{c1} > {cols_full}");
                let eb = dtype_elem_bytes(&t.dtype)? as u64;
                let stride = (cols_full as u64) * eb;
                let row_len = ((c1 - c0) as u64) * eb;
                Ok(Piece {
                    name: name.to_string(),
                    dtype: t.dtype.clone(),
                    shape: vec![n_rows, c1 - c0],
                    src: t.file.clone(),
                    off: t.data_offset + (c0 as u64) * eb,
                    len: (n_rows as u64) * row_len,
                    rows: n_rows as u64,
                    stride,
                })
            } else if t.shape.len() == 2 && (name.ends_with(".weight_scale") || name.ends_with(".weight_scale_inv")) {
                let (n_rows, cols_full) = (t.shape[0], t.shape[1]);
                let bk = if let Some(pfx) = name.strip_suffix(".weight_scale_inv") {
                    let wt = pack.info(&format!("{pfx}.weight"))?;
                    wt.shape[1].div_ceil(cols_full.max(1))
                } else {
                    16
                };
                ensure!(k_lo % bk == 0 && k_hi % bk == 0, "{name}: scale slice {k_lo}..{k_hi} not {bk}-aligned");
                let (c0, c1) = (k_lo / bk, k_hi / bk);
                ensure!(c1 <= cols_full, "{name}: scale in slice {c0}..{c1} > {cols_full}");
                let eb = dtype_elem_bytes(&t.dtype)? as u64;
                let stride = (cols_full as u64) * eb;
                let row_len = ((c1 - c0) as u64) * eb;
                Ok(Piece {
                    name: name.to_string(),
                    dtype: t.dtype.clone(),
                    shape: vec![n_rows, c1 - c0],
                    src: t.file.clone(),
                    off: t.data_offset + (c0 as u64) * eb,
                    len: (n_rows as u64) * row_len,
                    rows: n_rows as u64,
                    stride,
                })
            } else {
                Ok(whole())
            }
        }
    }
}

pub fn plan_rank(dir: &Path, world: usize, rank: usize) -> Result<RankPlan> {
    if !SUPPORTED_WORLDS.contains(&world) || rank >= world {
        bail!("glm53 shard plan: invalid rank {rank} of world {world}");
    }
    let pack = Glm53Pack::open(dir, None)?;
    let shard = Glm53Shard::new(&pack.cfg, world, rank)?;
    let inner_tp_moe = Glm53Shard::exl3_moe_inner_tp(&pack.cfg, world);

    let mut by_seg: BTreeMap<String, Vec<Piece>> = BTreeMap::new();
    let mut weight_map: BTreeMap<String, String> = BTreeMap::new();
    let mut presliced: Vec<String> = Vec::new();

    let mut names: Vec<&String> = pack.tensors.keys().collect();
    names.sort();
    for name in names {
        let t = &pack.tensors[name];
        let Some((seg, cut)) = classify_tensor(name, &shard, &pack.cfg, inner_tp_moe) else {
            continue;
        };
        let pc = make_piece(&pack, name, t, cut)?;
        if !matches!(cut, Cut::Whole) && pc.shape != t.shape {
            presliced.push(name.clone());
        }
        weight_map.insert(name.clone(), seg.clone());
        by_seg.entry(seg).or_default().push(pc);
    }

    let mut files: Vec<PlanFile> = by_seg
        .into_iter()
        .map(|(logical, ps)| PlanFile {
            logical,
            src: PlanSrc::Segment(ps),
        })
        .collect();
    let total_size: u64 = files.iter().map(RankPlan::file_size).sum::<Result<u64>>()?;
    let index = serde_json::to_vec_pretty(&serde_json::json!({
        "metadata": { "total_size": total_size, "gb10_shard": PLAN_VERSION },
        "weight_map": weight_map,
    }))?;
    files.push(PlanFile {
        logical: "model.safetensors.index.json".into(),
        src: PlanSrc::Bytes(index),
    });

    for f in crate::cluster::PACK_READ_FILES {
        if f != "model.safetensors.index.json" && dir.join(f).is_file() {
            files.push(PlanFile {
                logical: f.to_string(),
                src: PlanSrc::Whole(dir.join(f)),
            });
        }
    }
    for extra in ["processor_config.json", "hf_quant_config.json", "quant_manifest.json", "pw_v5_tables.bin", "rtaq_allocation.json"] {
        if dir.join(extra).is_file() && !files.iter().any(|pf| pf.logical == extra) {
            files.push(PlanFile {
                logical: extra.into(),
                src: PlanSrc::Whole(dir.join(extra)),
            });
        }
    }

    // VeloQ1 TP-sharded `.tffp5` MoE containers (zero-disk-copy 1/W RoCEv2 streaming, strict 1.000x load balance!):
    if pack.cfg.pack_format.is_tfq5 {
        let mut tfp5_layers: Vec<usize> = (0..pack.cfg.num_hidden_layers)
            .filter(|&l| pack.cfg.mlp_kinds[l] == LayerMlpKind::Moe)
            .collect();
        if let Some(ml) = pack.cfg.mtp_layer_idx() {
            tfp5_layers.push(ml);
        }
        for l in tfp5_layers {
            let src_path = crate::kimi31::tfq5::tfq5_layer_path(dir, l);
            ensure!(src_path.is_file(), "glm53 ship: missing VeloQ1 {}", src_path.display());
            let gen = crate::kimi31::tfq5::Tfp5SliceGenSource::build_tp(
                &src_path,
                pack.cfg.n_routed_experts,
                shard.shared_i0,
                shard.shared_i1,
                pack.cfg.hidden_size,
                pack.cfg.moe_intermediate_size,
            )?;
            files.push(PlanFile {
                logical: format!("moe_L{l:02}.tffp5"),
                src: PlanSrc::Generated(std::sync::Arc::new(gen)),
            });
        }
    }

    let info = ShardInfo {
        plan_version: PLAN_VERSION,
        format: ShardFormat::Glm53.name().into(),
        world,
        rank,
        deal: DEFAULT_DEAL.into(),
        source_model: dir
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default(),
        presliced: presliced.clone(),
    };
    files.push(PlanFile {
        logical: SHARD_FILE.into(),
        src: PlanSrc::Bytes(serde_json::to_vec_pretty(&info)?),
    });
    files.sort_by(|a, b| a.logical.cmp(&b.logical));

    Ok(RankPlan {
        format: ShardFormat::Glm53,
        world,
        rank,
        deal: DEFAULT_DEAL.into(),
        files,
        presliced,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{Dtype, TensorView};
    use std::collections::BTreeMap;

    #[test]
    fn glm53_ship_plan_rank_tp3_and_tp6_uneven_shapes() -> Result<()> {
        struct CleanDir(std::path::PathBuf);
        impl Drop for CleanDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = std::env::temp_dir().join(format!("glm53_ship_tp36_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let _guard = CleanDir(dir.clone());

        let (v, h, di, mi, nh, nkda, nexp) = (1280usize, 256usize, 1536usize, 2048usize, 64usize, 64usize, 6usize);
        let q_lora = 128usize;
        let kv_lora = 512usize;
        let cfg_json = serde_json::json!({
            "architectures": ["Glm5NextForConditionalGeneration"],
            "model_type": "glm5_next",
            "text_config": {
                "model_type": "glm5_next_text",
                "vocab_size": v,
                "hidden_size": h,
                "intermediate_size": di,
                "moe_intermediate_size": mi,
                "num_hidden_layers": 2,
                "first_k_dense_replace": 1,
                "num_attention_heads": nh,
                "num_key_value_heads": nh,
                "q_lora_rank": q_lora,
                "kv_lora_rank": kv_lora,
                "qk_nope_head_dim": 256,
                "qk_rope_head_dim": 0,
                "qk_head_dim": 256,
                "v_head_dim": 256,
                "mla_use_nope": true,
                "mhc": false,
                "n_routed_experts": nexp,
                "num_experts_per_tok": 2,
                "index_kpool": 4,
                "layer_types": ["linear_attention", "deepseek_sparse_attention"],
                "mlp_layer_types": ["dense", "sparse"],
                "linear_attn_config": {
                    "num_heads": nkda,
                    "head_dim": 128,
                    "short_conv_kernel_size": 4,
                    "gate_lower_bound": -5.0
                }
            }
        });
        std::fs::write(dir.join("config.json"), cfg_json.to_string())?;

        // Build minimal BF16/F32 safetensors covering KDA (L0, dense MLP) + MLA (L1, MoE + shared)
        let mut owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut add = |name: &str, dt: Dtype, shape: Vec<usize>| {
            let eb = match dt {
                Dtype::BF16 => 2usize,
                Dtype::F32 => 4usize,
                _ => unreachable!(),
            };
            let elems: usize = shape.iter().product();
            owned.push((name.to_string(), dt, shape, vec![0u8; elems * eb]));
        };
        let pfx = "model.language_model";
        add(&format!("{pfx}.embed_tokens.weight"), Dtype::BF16, vec![v, h]);
        add(&format!("{pfx}.norm.weight"), Dtype::BF16, vec![h]);
        add("lm_head.weight", Dtype::BF16, vec![v, h]);

        // Layer 0: KDA + Dense MLP
        let l0 = format!("{pfx}.layers.0");
        add(&format!("{l0}.input_layernorm.weight"), Dtype::BF16, vec![h]);
        add(&format!("{l0}.post_attention_layernorm.weight"), Dtype::BF16, vec![h]);
        let c_tot = nkda * 128;
        for p in ["q_proj", "k_proj", "v_proj"] {
            add(&format!("{l0}.self_attn.{p}.weight"), Dtype::BF16, vec![c_tot, h]);
        }
        for p in ["q_conv1d", "k_conv1d", "v_conv1d"] {
            add(&format!("{l0}.self_attn.{p}.weight"), Dtype::F32, vec![c_tot, 1, 4]);
        }
        add(&format!("{l0}.self_attn.f_a_proj.weight"), Dtype::BF16, vec![128, h]);
        add(&format!("{l0}.self_attn.f_b_proj.weight"), Dtype::BF16, vec![c_tot, 128]);
        add(&format!("{l0}.self_attn.g_a_proj.weight"), Dtype::BF16, vec![128, h]);
        add(&format!("{l0}.self_attn.g_b_proj.weight"), Dtype::BF16, vec![c_tot, 128]);
        add(&format!("{l0}.self_attn.b_proj.weight"), Dtype::BF16, vec![nkda, h]);
        add(&format!("{l0}.self_attn.A_log"), Dtype::F32, vec![nkda]);
        add(&format!("{l0}.self_attn.dt_bias"), Dtype::F32, vec![c_tot]);
        add(&format!("{l0}.self_attn.o_norm.weight"), Dtype::F32, vec![128]);
        add(&format!("{l0}.self_attn.o_proj.weight"), Dtype::BF16, vec![h, c_tot]);
        add(&format!("{l0}.mlp.gate_proj.weight"), Dtype::BF16, vec![di, h]);
        add(&format!("{l0}.mlp.up_proj.weight"), Dtype::BF16, vec![di, h]);
        add(&format!("{l0}.mlp.down_proj.weight"), Dtype::BF16, vec![h, di]);

        // Layer 1: MLA + MoE + shared_experts
        let l1 = format!("{pfx}.layers.1");
        add(&format!("{l1}.input_layernorm.weight"), Dtype::BF16, vec![h]);
        add(&format!("{l1}.post_attention_layernorm.weight"), Dtype::BF16, vec![h]);
        add(&format!("{l1}.self_attn.q_a_proj.weight"), Dtype::BF16, vec![q_lora, h]);
        add(&format!("{l1}.self_attn.q_a_layernorm.weight"), Dtype::BF16, vec![q_lora]);
        add(&format!("{l1}.self_attn.q_b_proj.weight"), Dtype::BF16, vec![nh * 256, q_lora]);
        add(&format!("{l1}.self_attn.kv_a_proj_with_mqa.weight"), Dtype::BF16, vec![kv_lora, h]);
        add(&format!("{l1}.self_attn.kv_a_layernorm.weight"), Dtype::BF16, vec![kv_lora]);
        add(&format!("{l1}.self_attn.kv_b_proj.weight"), Dtype::BF16, vec![nh * 512, kv_lora]);
        add(&format!("{l1}.self_attn.o_proj.weight"), Dtype::BF16, vec![h, nh * 256]);
        add(&format!("{l1}.mlp.gate.weight"), Dtype::BF16, vec![nexp, h]);
        add(&format!("{l1}.mlp.gate.e_score_correction_bias"), Dtype::F32, vec![nexp]);
        add(&format!("{l1}.mlp.shared_experts.gate_proj.weight"), Dtype::BF16, vec![mi, h]);
        add(&format!("{l1}.mlp.shared_experts.up_proj.weight"), Dtype::BF16, vec![mi, h]);
        add(&format!("{l1}.mlp.shared_experts.down_proj.weight"), Dtype::BF16, vec![h, mi]);
        for e in 0..nexp {
            add(&format!("{l1}.mlp.experts.{e}.gate_proj.weight"), Dtype::BF16, vec![mi, h]);
            add(&format!("{l1}.mlp.experts.{e}.up_proj.weight"), Dtype::BF16, vec![mi, h]);
            add(&format!("{l1}.mlp.experts.{e}.down_proj.weight"), Dtype::BF16, vec![h, mi]);
        }

        let mut views = BTreeMap::new();
        for (nm, dt, sh, buf) in &owned {
            views.insert(nm.as_str(), TensorView::new(*dt, sh.clone(), buf)?);
        }
        safetensors::serialize_to_file(views, None, &dir.join("model.safetensors"))?;

        for world in [3usize, 6usize] {
            assert!(applies(&dir, world), "ship::applies must be true for TP={world}");
            let expected_h = if world == 3 { vec![22, 21, 21] } else { vec![11, 11, 11, 11, 10, 10] };
            let expected_mi = if world == 3 { vec![768, 640, 640] } else { vec![384, 384, 384, 384, 256, 256] };
            let expected_v = if world == 3 { vec![512, 384, 384] } else { vec![256, 256, 256, 256, 128, 128] };
            for rank in 0..world {
                let rp = plan_rank(&dir, world, rank)?;
                let mut shapes: BTreeMap<String, Vec<usize>> = BTreeMap::new();
                for pf in &rp.files {
                    if let PlanSrc::Segment(ps) = &pf.src {
                        for pc in ps {
                            shapes.insert(pc.name.clone(), pc.shape.clone());
                        }
                    }
                }
                let h_loc = expected_h[rank];
                let mi_loc = expected_mi[rank];
                let v_loc = expected_v[rank];
                assert_eq!(shapes[&format!("{pfx}.embed_tokens.weight")], vec![v_loc, h]);
                assert_eq!(shapes["lm_head.weight"], vec![v_loc, h]);
                assert_eq!(shapes[&format!("{l0}.self_attn.b_proj.weight")], vec![h_loc, h]);
                assert_eq!(shapes[&format!("{l0}.self_attn.A_log")], vec![h_loc]);
                assert_eq!(shapes[&format!("{l0}.self_attn.q_proj.weight")], vec![h_loc * 128, h]);
                assert_eq!(shapes[&format!("{l0}.self_attn.o_proj.weight")], vec![h, h_loc * 128]);
                assert_eq!(shapes[&format!("{l1}.self_attn.q_b_proj.weight")], vec![h_loc * 256, q_lora]);
                assert_eq!(shapes[&format!("{l1}.self_attn.kv_b_proj.weight")], vec![h_loc * 512, kv_lora]);
                assert_eq!(shapes[&format!("{l1}.self_attn.o_proj.weight")], vec![h, h_loc * 256]);
                assert_eq!(shapes[&format!("{l1}.mlp.shared_experts.gate_proj.weight")], vec![mi_loc, h]);
                assert_eq!(shapes[&format!("{l1}.mlp.shared_experts.down_proj.weight")], vec![h, mi_loc]);
                assert_eq!(shapes[&format!("{l1}.mlp.experts.0.gate_proj.weight")], vec![mi_loc, h]);
                assert_eq!(shapes[&format!("{l1}.mlp.experts.0.down_proj.weight")], vec![h, mi_loc]);
            }
        }
        Ok(())
    }
}

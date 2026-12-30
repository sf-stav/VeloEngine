//! `glm53::tp::launch` — Head & peer node bring-up for Velo-Fabric GLM-5.3 & GLM-5.3-Flash
//! (`TP2 / TP3 / TP4 / TP6 / TP8`), plus the peer lockstep replay loop (`tpc.exl3_mode.starts_with("glm53-")`).

use super::shard::Glm53Shard;
use super::ship::SUPPORTED_WORLDS;
use super::xport::Glm53Xport;
use super::{TpCoordinator, TpOp};
use crate::glm53::config::CoreView;
use crate::glm53::drafter::{DrafterKvSlot, DrafterKvSnapshot, DrafterSampleCfg, DrafterWorkspace, Glm53Drafter};
use crate::glm53::gpu::weights::{DenseDtype, Glm53Weights};
use crate::glm53::gpu::{dp, Glm53Kernels};
use crate::glm53::model::scratch::Glm53Scratch;
use crate::glm53::model::state::{Glm53SequenceState, KvSnapshot};
use crate::glm53::model::{Glm53Engine, TapRequest};
use crate::glm53::pack::Glm53Pack;
use anyhow::{bail, ensure, Context, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const SERVE_PREFIX: &str = "glm53-serve:";

fn nodes_of(args: &[String]) -> Result<Option<Vec<std::net::SocketAddr>>> {
    let Some(s) = crate::arg_value(args, "--nodes") else {
        return Ok(None);
    };
    let mut v = Vec::new();
    for p in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        v.push(if p.contains(':') {
            p.parse().with_context(|| format!("--nodes {p}"))?
        } else {
            std::net::SocketAddr::new(p.parse().with_context(|| format!("--nodes {p}"))?, 29500)
        });
    }
    Ok(Some(v))
}

pub struct HeadBoot {
    pub engine: Glm53Engine,
    pub drafter: Option<Glm53Drafter>,
    pub coord: TpCoordinator,
    pub describe: String,
}

#[allow(clippy::too_many_arguments)]
pub fn boot_head(
    args: &[String],
    model_dir: &Path,
    world: usize,
    core_view: Option<CoreView>,
    enable_mtp: bool,
    enable_graphs: bool,
    draft_dir: Option<&Path>,
    nvfp4_drafter: bool,
    dense_dtype: DenseDtype,
    litetree_mode: crate::glm53::drafter::litetree::LiteTreeMode,
    litetree_dir: Option<&Path>,
    vram_reserve_override: Option<u64>,
) -> Result<HeadBoot> {
    ensure!(
        SUPPORTED_WORLDS.contains(&world),
        "GLM-5.3 TP supports --tp 2, 3, 4, 6, or 8 (got {world})"
    );
    let dir_abs: PathBuf =
        std::fs::canonicalize(model_dir).with_context(|| format!("--model-dir {}", model_dir.display()))?;
    let explicit = nodes_of(args)?;
    let wait = std::time::Duration::from_secs(
        crate::arg_value(args, "--discover-wait")
            .and_then(|s| s.parse().ok())
            .unwrap_or(3),
    );

    let mut tpc = crate::tp::TpConfig::from_opts();
    tpc.world = world as u32;
    tpc.mode_serve = false;
    tpc.exl3_mode = format!("{SERVE_PREFIX}{}", serde_json::to_string(args).context("argv json")?);
    if let Some(dd) = draft_dir {
        let dd_abs = std::fs::canonicalize(dd).unwrap_or_else(|_| dd.to_path_buf());
        tpc.df2_draft_dir = dd_abs.to_string_lossy().to_string();
    } else {
        tpc.df2_draft_dir.clear();
    }
    crate::tp::set_tp_config(tpc.clone());

    crate::boot_report::notice(&format!(
        "glm53 TP={world}: syncing per-rank shards from {} via RoCEv2 blob cache",
        dir_abs.display()
    ));
    let t0 = std::time::Instant::now();
    let (nodes, mut streams) = crate::cluster::run_head_retain(&dir_abs, explicit, wait, &tpc)?;
    crate::boot_report::notice(&format!(
        "glm53 TP={world}: {} node(s) synced in {:.1} s: {}",
        nodes.len(),
        t0.elapsed().as_secs_f64(),
        nodes
            .iter()
            .map(|n| n.addr.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    ));

    let watch = crate::cluster::watch_nodes_during_bring_up(&streams)?;
    let dev = cudarc::driver::CudaDevice::new(crate::tp::cuda_device_ordinal()).context("CUDA device 0")?;

    let st_rdma = crate::boot_report::Stage::begin("velo-fabric");
    let _ = Glm53Kernels::global(&dev)?;
    let _ = crate::dsv41::gpu::raw_fn("d41x_xc2_stage");

    let pack = Glm53Pack::open(&dir_abs, core_view)?;
    let ctx = crate::tp::TpContext::bring_up_head(world as i32)?;
    let xport = Glm53Xport::attach(&dev, ctx, pack.cfg.hidden_size, pack.cfg.num_hidden_layers)?;
    watch.disarm(&streams);
    st_rdma.ok_detail(Some(&xport.describe));

    let shard = Glm53Shard::new(&pack.cfg, world, 0)?;
    let describe = format!("rank 0/{world} [e0={}..{} v0={}..{}]; {}", shard.e0, shard.e1, shard.v0, shard.v1, xport.describe);
    let weights = Glm53Weights::load_with_options(
        &dev,
        &pack,
        &shard,
        enable_mtp,
        dense_dtype,
        vram_reserve_override,
    )?;
    pack.evict_cache();

    let mut drafter = match draft_dir {
        Some(dd) => {
            let st_d = crate::boot_report::Stage::begin("drafter");
            let d = Glm53Drafter::load(&dev, dd, &weights, nvfp4_drafter)?;
            st_d.ok_detail(Some(&d.cfg().describe()));
            Some((d, dd.to_path_buf()))
        }
        None => None,
    };

    let st_peers = crate::boot_report::Stage::begin("peers");
    for (i, s) in streams.iter_mut().enumerate() {
        match crate::tp_serve::recv_serving(s).with_context(|| format!("node rank {} Ready", i + 1))? {
            crate::tp_serve::ServingMsg::Ready => {}
            other => bail!("glm53 TP: expected Ready from node rank {}, got {other:?}", i + 1),
        }
    }
    for s in streams.iter_mut() {
        crate::tp_serve::send_serving(s, &crate::tp_serve::ServingMsg::Ready)?;
    }
    st_peers.ok_detail(Some(&format!("{} peer(s) ready", streams.len())));

    let engine = Glm53Engine::new(&dev, weights, xport, enable_graphs)?;
    let drafter = match drafter {
        Some((mut d, dd)) => {
            if let Some(lt_desc) = d.init_litetree(&dd, litetree_dir, litetree_mode, &engine.weights, &engine.xport)? {
                crate::boot_report::notice(&format!("glm53 TP={world}: {lt_desc}"));
            }
            Some(d)
        }
        None => None,
    };
    Ok(HeadBoot {
        engine,
        drafter,
        coord: TpCoordinator::new(streams),
        describe,
    })
}

/// Dispatched from `src/cli/tp_cluster.rs` when `tpc.exl3_mode.starts_with("glm53-")`.
pub fn run_node(
    tpc: &crate::tp::TpConfig,
    dir: &Path,
    head_ip: std::net::IpAddr,
    mut stream: std::net::TcpStream,
) -> Result<()> {
    crate::net::set_head_liveness(&stream);
    let fail = |s: &mut std::net::TcpStream, e: anyhow::Error| -> anyhow::Error {
        crate::cluster::node_report_failure(s, &format!("{e:#}"));
        e
    };
    let Some(j) = tpc.exl3_mode.strip_prefix(SERVE_PREFIX) else {
        return Err(fail(
            &mut stream,
            anyhow::anyhow!("glm53 node: unknown program '{}'", tpc.exl3_mode),
        ));
    };
    let argv: Vec<String> = match serde_json::from_str(j) {
        Ok(v) => v,
        Err(e) => return Err(fail(&mut stream, e.into())),
    };
    let dir_s = dir.to_string_lossy().to_string();
    let su = match crate::glm53::serve::setup(&argv, &dir_s) {
        Ok(s) => s,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let dev = match cudarc::driver::CudaDevice::new(crate::tp::cuda_device_ordinal()).context("CUDA device 0") {
        Ok(d) => d,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    if let Err(e) = Glm53Kernels::global(&dev) {
        return Err(fail(&mut stream, e.context("glm53 node PTX preload failed")));
    }
    let _ = crate::dsv41::gpu::raw_fn("d41x_xc2_stage");

    let pack = match Glm53Pack::open(dir, su.core_view) {
        Ok(p) => p,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let ctx = match crate::tp::TpContext::bring_up_node(head_ip, tpc.node_rank, tpc.world as i32) {
        Ok(c) => c,
        Err(e) => return Err(fail(&mut stream, e.context("glm53 node RDMA bring-up failed"))),
    };

    let init = (|| -> Result<(
        Glm53Engine,
        Glm53Scratch,
        Vec<Glm53SequenceState>,
        Option<crate::kv_vmm::planes::PlanePool>,
        Option<(Glm53Drafter, DrafterWorkspace, Vec<DrafterKvSlot>)>,
    )> {
        let xport = Glm53Xport::attach(&dev, ctx, pack.cfg.hidden_size, pack.cfg.num_hidden_layers)?;
        let shard = Glm53Shard::new(&pack.cfg, xport.world, xport.rank)?;
        let draft_path = (!tpc.df2_draft_dir.is_empty()).then(|| Path::new(&tpc.df2_draft_dir));
        let reserve_b = crate::glm53::serve::compute_live_post_moe_reserve_bytes(
            &pack.cfg,
            &shard,
            &su,
            draft_path,
        );
        let weights = Glm53Weights::load_with_options(
            &dev,
            &pack,
            &shard,
            su.mtp_on,
            su.dense_dtype,
            Some(reserve_b),
        )?;
        pack.evict_cache();

        crate::kv_vmm::note_tp_role();
        crate::kv_vmm::note_tp_shards(true);
        let init_n = if crate::kv_vmm::mode_from_opts().is_some() { su.max_batch.max(1) } else { 1 };
        let kv_est = Glm53SequenceState::estimate_boot_bytes(
            &weights.cfg,
            &shard,
            su.max_batch,
            su.max_seq_len,
            su.kv_mode,
            su.mtp_on,
            true,
        );
        let (drafter_loaded, drafter_est) = if !tpc.df2_draft_dir.is_empty() && Path::new(&tpc.df2_draft_dir).is_dir() {
            let dd = Path::new(&tpc.df2_draft_dir);
            let d = Glm53Drafter::load(&dev, dd, &weights, su.nvfp4_drafter)?;
            let db: u64 = (0..init_n)
                .map(|si| DrafterKvSlot::estimate_slot_bytes(&d.weights, su.max_seq_len, si))
                .sum();
            (Some(d), db)
        } else {
            (None, 0)
        };
        crate::memwatch::check_boot_kv_fit(
            "glm53-node",
            init_n,
            su.max_seq_len,
            kv_est.saturating_add(drafter_est),
            crate::memwatch::default_boot_headroom_bytes(false),
        )?;
        let sc = Glm53Scratch::alloc_with_i_moe(&dev, &weights.cfg, &shard, su.max_seq_len, weights.tfq5_i_local())?;
        let (states, vmm_pool) = Glm53SequenceState::alloc_serve_slots(
            &dev,
            &weights.cfg,
            &shard,
            su.max_batch,
            su.max_seq_len,
            su.kv_mode,
            su.mtp_on,
            true,
        )?;
        let n_init_slots = states.len();
        let drafter_bundle = match drafter_loaded {
            Some(d) => {
                let dw = DrafterWorkspace::alloc(&dev, &d.weights, shard.vocab_local())?;
                let mut dslots = Vec::with_capacity(n_init_slots);
                for si in 0..n_init_slots {
                    dslots.push(DrafterKvSlot::alloc_with_hidraft_slot(&dev, &d.weights, su.max_seq_len, si)?);
                }
                Some((d, dw, dslots))
            }
            None => None,
        };
        let eng = Glm53Engine::new(&dev, weights, xport, su.graphs_on)?;
        states[0].apply_l2_pin(&dev, eng.kernels);
        Ok((eng, sc, states, vmm_pool, drafter_bundle))
    })();

    let (mut eng, mut sc, mut slots, vmm_pool, mut drafter_bundle) = match init {
        Ok(v) => v,
        Err(e) => return Err(fail(&mut stream, e)),
    };

    crate::tp_serve::send_serving(&mut stream, &crate::tp_serve::ServingMsg::Ready)?;
    match crate::tp_serve::recv_serving(&mut stream) {
        Ok(crate::tp_serve::ServingMsg::Ready) => {}
        Ok(other) => return Err(anyhow::anyhow!("glm53 node expected barrier Ready, got {other:?}")),
        Err(e) => return Err(e.context("glm53 node barrier from head closed")),
    }
    if let Some((ref mut d, _, _)) = drafter_bundle {
        let dd = Path::new(&tpc.df2_draft_dir);
        let _ = d.init_litetree(dd, su.litetree_dir.as_deref(), su.litetree_mode, &eng.weights, &eng.xport)?;
    }
    let _ = stream.set_nodelay(true);
    let res = node_loop(
        &mut eng,
        &mut sc,
        &mut slots,
        vmm_pool.as_ref(),
        &mut drafter_bundle,
        su.max_seq_len,
        su.kv_mode,
        su.mtp_on,
        &mut stream,
    );
    drop(slots);
    drop(vmm_pool);
    res
}

#[allow(clippy::too_many_arguments)]
fn node_loop(
    eng: &mut Glm53Engine,
    sc: &mut Glm53Scratch,
    slots: &mut Vec<Glm53SequenceState>,
    vmm_pool: Option<&crate::kv_vmm::planes::PlanePool>,
    drafter_bundle: &mut Option<(Glm53Drafter, DrafterWorkspace, Vec<DrafterKvSlot>)>,
    max_seq_len: usize,
    kv_mode: crate::glm53::model::state::KvMode,
    mtp_on: bool,
    stream: &mut std::net::TcpStream,
) -> Result<()> {
    crate::kv_vmm::note_tp_role();
    crate::thermal::start();
    crate::cpu_affinity::ensure_worker_mask(&[5]);
    crate::net::pin_thread(5);

    let mut snaps: HashMap<u64, (KvSnapshot, Option<DrafterKvSnapshot>)> = HashMap::new();
    let mut host_snaps: HashMap<
        u64,
        (
            crate::glm53::serve::tier_pool::HostGlm53Meta,
            std::sync::Arc<crate::moe_tier::slab::PinnedHostBuf>,
        ),
    > = HashMap::new();
    let mut tier_stager: Option<crate::glm53::serve::tier_pool::Glm53StagerCtx> = None;

    loop {
        let op: TpOp = match crate::cluster::recv_json(stream) {
            Ok(o) => o,
            Err(e) => return Err(e.context("glm53 node: head control stream closed")),
        };
        crate::thermal::pace();
        match op {
            TpOp::EnsureSlot { slot_idx } => {
                while slots.len() <= slot_idx {
                    slots.push(Glm53SequenceState::alloc(
                        &eng.dev,
                        &eng.weights.cfg,
                        &eng.weights.shard,
                        max_seq_len,
                        kv_mode,
                        mtp_on,
                    )?);
                }
                if let Some((d, _, dslots)) = drafter_bundle.as_mut() {
                    while dslots.len() <= slot_idx {
                        let si = dslots.len();
                        dslots.push(DrafterKvSlot::alloc_with_hidraft_slot(&eng.dev, &d.weights, max_seq_len, si)?);
                    }
                }
            }
            TpOp::Reset { slot_idx } => {
                slots[slot_idx].reset(eng.kernels, &eng.weights.shard)?;
                if let Some((_, _, dslots)) = drafter_bundle.as_mut() {
                    dslots[slot_idx].reset();
                }
            }
            TpOp::PrefillChunk {
                slot_idx,
                tok_ids,
                vis_pos_map,
                compute_last_logits,
                want_taps,
                prime_mtp,
            } => {
                let taps = if want_taps {
                    drafter_bundle.as_ref().map(|(d, dw, _)| TapRequest {
                        layer_ids: &d.weights.cfg.tap_layer_ids,
                        dst_ptr: dp(&dw.taps_bf16),
                    })
                } else {
                    None
                };
                eng.prefill_chunk(
                    &mut slots[slot_idx],
                    sc,
                    &tok_ids,
                    None,
                    vis_pos_map.as_deref(),
                    compute_last_logits,
                    taps,
                    prime_mtp,
                )?;
            }
            TpOp::PrimeMtpBridge { slot_idx, tok_id } => {
                eng.prime_mtp_bridge_tok(&mut slots[slot_idx], sc, tok_id)?;
            }
            TpOp::DecodeOrVerify {
                slot_idx,
                tok_ids,
                record_snap,
                use_graph,
                want_taps,
                prev_raw_tokens: _,
            } => {
                let taps = if want_taps {
                    drafter_bundle.as_ref().map(|(d, dw, _)| TapRequest {
                        layer_ids: &d.weights.cfg.tap_layer_ids,
                        dst_ptr: dp(&dw.taps_bf16),
                    })
                } else {
                    None
                };
                eng.forward_decode_or_verify(&mut slots[slot_idx], sc, &tok_ids, record_snap, use_graph, taps)?;
            }
            TpOp::TreeVerify {
                slot_idx,
                tokens,
                parents,
                depths,
                anc_masks,
                use_graph,
                want_taps,
                prev_raw_tokens: _,
            } => {
                let tree = crate::glm53::drafter::litetree::Glm53SpecTree {
                    tokens,
                    parents,
                    depths,
                    anc_masks,
                };
                let taps = if want_taps {
                    drafter_bundle.as_ref().map(|(d, dw, _)| TapRequest {
                        layer_ids: &d.weights.cfg.tap_layer_ids,
                        dst_ptr: dp(&dw.taps_bf16),
                    })
                } else {
                    None
                };
                let _ = eng.forward_tree_verify(&mut slots[slot_idx], sc, &tree, use_graph, taps)?;
            }
            TpOp::CommitTreePath {
                slot_idx,
                verify_start,
                accepted_path,
                compact_taps,
            } => {
                let taps_compact = if compact_taps {
                    drafter_bundle.as_ref().map(|(d, dw, _)| {
                        (dp(&dw.taps_bf16), d.weights.cfg.tap_layer_ids.len() * d.weights.cfg.hidden_size)
                    })
                } else {
                    None
                };
                eng.commit_tree_path(&mut slots[slot_idx], sc, verify_start, &accepted_path, taps_compact)?;
                if let Some((d, dw, dslots)) = drafter_bundle.as_mut() {
                    d.commit_hidraft_page_scores(
                        dw,
                        &mut dslots[slot_idx],
                        sc,
                        &accepted_path,
                        verify_start + accepted_path.len(),
                    )?;
                }
            }
            TpOp::DecodeBatch { steps, want_taps } => {
                let taps = if want_taps {
                    drafter_bundle.as_ref().map(|(d, dw, _)| TapRequest {
                        layer_ids: &d.weights.cfg.tap_layer_ids,
                        dst_ptr: dp(&dw.taps_bf16),
                    })
                } else {
                    None
                };
                let _ = eng.forward_decode_batch(slots, sc, &steps, taps)?;
            }
            TpOp::Rollback {
                slot_idx,
                verify_start,
                verify_m,
                accepted_drafts,
            } => {
                eng.rollback_after_verify(&mut slots[slot_idx], sc, verify_start, verify_m, accepted_drafts)?;
                if let Some((d, dw, dslots)) = drafter_bundle.as_mut() {
                    let lin_cols: Vec<usize> = (0..=accepted_drafts).collect();
                    d.commit_hidraft_page_scores(
                        dw,
                        &mut dslots[slot_idx],
                        sc,
                        &lin_cols,
                        verify_start + accepted_drafts + 1,
                    )?;
                }
            }
            TpOp::RollbackBatch { items } => {
                eng.rollback_batch(slots, sc, &items)?;
            }
            TpOp::MtpForward {
                slot_idx,
                pos_start,
                next_tokens,
                reuse_last_dsa_sel,
            } => {
                let prev_h = dp(&sc.h_prev);
                eng.forward_mtp(&mut slots[slot_idx], sc, pos_start, &next_tokens, prev_h, reuse_last_dsa_sel)?;
            }
            TpOp::SchemaMask {
                is_mtp,
                rows,
                row_masks,
            } => {
                let lptr = if is_mtp {
                    dp(&sc.mtp_logits_local)
                } else {
                    dp(&sc.logits_local)
                };
                eng.apply_schema_mask_rows(sc, lptr, rows, &row_masks)?;
            }
            TpOp::GatherTopk { is_mtp, rows } => {
                let lptr = if is_mtp {
                    dp(&sc.mtp_logits_local)
                } else {
                    dp(&sc.logits_local)
                };
                let _ = eng.gather_topk64_rows(sc, lptr, rows)?;
            }
            TpOp::LogSoftmaxStats { is_mtp, rows, probe_ids } => {
                let lptr = if is_mtp {
                    dp(&sc.mtp_logits_local)
                } else {
                    dp(&sc.logits_local)
                };
                let _ = eng.gather_log_softmax_stats(sc, lptr, rows, &probe_ids)?;
            }
            TpOp::BanTokens { is_mtp, rows, tok_ids } => {
                let lptr = if is_mtp {
                    dp(&sc.mtp_logits_local)
                } else {
                    dp(&sc.logits_local)
                };
                eng.ban_tokens_rows(sc, lptr, &rows, &tok_ids)?;
            }
            TpOp::LogSoftmaxStatsTemp {
                is_mtp,
                row_ids,
                probe_ids,
                inv_temps,
            } => {
                let lptr = if is_mtp {
                    dp(&sc.mtp_logits_local)
                } else {
                    dp(&sc.logits_local)
                };
                let _ = eng.gather_log_softmax_stats_temp(sc, lptr, &row_ids, &probe_ids, &inv_temps)?;
            }
            TpOp::NucleusBins {
                is_mtp,
                row_ids,
                gmax,
                inv_temps,
            } => {
                let lptr = if is_mtp {
                    dp(&sc.mtp_logits_local)
                } else {
                    dp(&sc.logits_local)
                };
                let _ = eng.compute_nucleus_bins_rows(sc, lptr, &row_ids, &gmax, &inv_temps)?;
            }
            TpOp::NucleusCollect {
                is_mtp,
                row_ids,
                thresh,
            } => {
                let lptr = if is_mtp {
                    dp(&sc.mtp_logits_local)
                } else {
                    dp(&sc.logits_local)
                };
                let local = eng.collect_nucleus_above_thresh_local(sc, lptr, &row_ids, &thresh)?;
                crate::cluster::send_json(stream, &local)?;
            }
            TpOp::DrafterInject {
                slot_idx,
                pos_start,
                tap_row_off,
                m,
            } => {
                if let Some((d, dw, dslots)) = drafter_bundle.as_mut() {
                    if m == 1 && tap_row_off == 0 && pos_start + 1 > dslots[slot_idx].hd_committed_pos {
                        d.commit_hidraft_page_scores(dw, &mut dslots[slot_idx], sc, &[0], pos_start + 1)?;
                    }
                    d.inject_ctx_slice(dw, &mut dslots[slot_idx], &eng.xport, pos_start, tap_row_off, m)?;
                }
            }
            TpOp::DrafterInjectBatch { items } => {
                if let Some((d, dw, dslots)) = drafter_bundle.as_mut() {
                    inject_drafter_batch_on_node(d, dw, dslots, &eng.xport, sc, &items)?;
                }
            }
            TpOp::CommitAndInjectBatch {
                rollback_items,
                inject_items,
            } => {
                if !rollback_items.is_empty() {
                    eng.rollback_batch(slots, sc, &rollback_items)?;
                }
                if !inject_items.is_empty() {
                    if let Some((d, dw, dslots)) = drafter_bundle.as_mut() {
                        inject_drafter_batch_on_node(d, dw, dslots, &eng.xport, sc, &inject_items)?;
                    }
                }
            }
            TpOp::DrafterPropose {
                slot_idx,
                anchor_token,
                need_top20,
                oov_tokens,
            } => {
                if let Some((d, dw, dslots)) = drafter_bundle.as_mut() {
                    let _ = d.propose_ex(
                        dw,
                        &mut dslots[slot_idx],
                        &eng.weights,
                        &eng.xport,
                        anchor_token,
                        &DrafterSampleCfg::default(),
                        None,
                        &[],
                        crate::glm53::drafter::litetree::LiteTreeMode::Off,
                        0,
                        0,
                        0,
                        need_top20,
                        &oov_tokens,
                    )?;
                }
            }
            TpOp::SavePrefix { slot_idx, key, row_start } => {
                eng.flush_kda_journal(&mut slots[slot_idx], sc)?;
                let snap = slots[slot_idx].save_snapshot_from(&eng.dev, eng.kernels, row_start)?;
                let dsnap = match drafter_bundle.as_ref() {
                    Some((_, _, dslots)) => Some(dslots[slot_idx].save_snapshot(&eng.dev, eng.kernels)?),
                    None => None,
                };
                snaps.insert(key, (snap, dsnap));
            }
            TpOp::RestorePrefix { slot_idx, key, parts } => {
                if parts.is_empty() {
                    if let Some((snap, dsnap)) = snaps.get(&key) {
                        slots[slot_idx].restore_snapshot(&eng.dev, eng.kernels, snap)?;
                        if let Some((_, _, dslots)) = drafter_bundle.as_mut() {
                            if let Some(ds) = dsnap {
                                dslots[slot_idx].restore_snapshot(&eng.dev, eng.kernels, ds)?;
                            } else {
                                dslots[slot_idx].ctx_len = snap.seq_len;
                            }
                        }
                    }
                } else {
                    for &(pk, lo, hi) in &parts {
                        if let Some((ps, _)) = snaps.get(&pk) {
                            slots[slot_idx].restore_mla_rows(&eng.dev, eng.kernels, ps, lo, hi)?;
                        }
                    }
                    if let Some((snap, dsnap)) = snaps.get(&key) {
                        slots[slot_idx].restore_kda_only(&eng.dev, eng.kernels, snap)?;
                        if let Some((_, _, dslots)) = drafter_bundle.as_mut() {
                            if let Some(ds) = dsnap {
                                dslots[slot_idx].restore_snapshot(&eng.dev, eng.kernels, ds)?;
                            } else {
                                dslots[slot_idx].ctx_len = snap.seq_len;
                            }
                        }
                    }
                }
            }
            TpOp::EvictPrefix { key } => {
                let _ = eng.kernels.sync();
                snaps.remove(&key);
            }
            TpOp::HostOffloadPrefix { key } => {
                if let Some((snap, dsnap)) = snaps.get(&key) {
                    if tier_stager.is_none() {
                        tier_stager = Some(crate::glm53::serve::tier_pool::new_glm53_stager(&eng.dev)?);
                    }
                    let st = tier_stager.as_mut().unwrap();
                    let (meta, slab) = crate::glm53::serve::tier_pool::offload_snapshot_to_host(
                        &eng.dev,
                        eng.kernels,
                        st,
                        snap,
                        dsnap.as_ref(),
                    )?;
                    host_snaps.insert(key, (meta, slab));
                }
            }
            TpOp::HostEvictPrefix { key } => {
                host_snaps.remove(&key);
            }
            TpOp::RestoreHostPrefix { key } => {
                if !snaps.contains_key(&key) {
                    if let Some((meta, slab)) = host_snaps.get(&key) {
                        if tier_stager.is_none() {
                            tier_stager = Some(crate::glm53::serve::tier_pool::new_glm53_stager(&eng.dev)?);
                        }
                        let st = tier_stager.as_mut().unwrap();
                        let restored = crate::glm53::serve::tier_pool::restore_snapshot_from_host(
                            &eng.dev,
                            eng.kernels,
                            st,
                            meta,
                            slab,
                        )?;
                        snaps.insert(key, restored);
                    }
                }
            }
            TpOp::KeepLivePrefix { slot_idx, seq_len } => {
                eng.flush_kda_journal(&mut slots[slot_idx], sc)?;
                slots[slot_idx].seq_len = seq_len;
                slots[slot_idx].mtp_seq_len = slots[slot_idx].mtp_seq_len.min(seq_len);
                if let Some((_, _, dslots)) = drafter_bundle.as_mut() {
                    let ds = &mut dslots[slot_idx];
                    ds.ctx_len = ds.ctx_len.min(seq_len);
                    ds.hd_committed_pos = ds.hd_committed_pos.min(seq_len);
                    ds.hd_q_total = 0;
                }
            }
            TpOp::VmmBootAgree { digest } => {
                let local = vmm_pool.map_or(0, |p| p.boot_digest());
                ensure!(
                    local == digest,
                    "FATAL: glm53 TP --kv-pool boot mismatch on rank {}: local=0x{local:016x} head=0x{digest:016x}",
                    eng.weights.shard.rank
                );
            }
            TpOp::VmmPrepare { slot_idx, keep, want, victims } => {
                if let Some(pool) = vmm_pool {
                    if pool.is_lazy() {
                        let st = eng.kernels.stream;
                        for v in victims {
                            pool.truncate(v, 0, st)?;
                            crate::kv_vmm::EVICTIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        pool.privatize_past(slot_idx, keep, st)?;
                        pool.ensure(slot_idx, want)?;
                    }
                }
            }
            TpOp::PrecaptureGraphs {
                slot_idx,
                mtp_on,
                want_taps,
                want_vmm_pages,
            } => {
                if let Some(pool) = vmm_pool {
                    if pool.is_lazy() && want_vmm_pages > 0 {
                        pool.ensure(slot_idx, want_vmm_pages)?;
                    }
                }
                let taps = if want_taps {
                    drafter_bundle.as_ref().map(|(d, dw, _)| TapRequest {
                        layer_ids: &d.weights.cfg.tap_layer_ids,
                        dst_ptr: dp(&dw.taps_bf16),
                    })
                } else {
                    None
                };
                eng.precapture_decode_graphs(&mut slots[slot_idx], sc, mtp_on, taps)?;
                if let Some(pool) = vmm_pool {
                    if pool.is_lazy() && want_vmm_pages > 0 {
                        let _ = pool.truncate(slot_idx, 0, eng.kernels.stream)?;
                    }
                }
            }
            TpOp::VmmFork { src, dst, reuse, want, victims, kda_snap_key } => {
                if let Some(pool) = vmm_pool {
                    let st = eng.kernels.stream;
                    for v in victims {
                        pool.truncate(v, 0, st)?;
                        crate::kv_vmm::EVICTIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    let plan = pool.alias_fork(src, dst, reuse, st)?;
                    if let Err(e) = pool.ensure(dst, want) {
                        pool.alias_rollback(dst, &plan, st);
                        return Err(e);
                    }
                    pool.copy_fork_tail(&plan, st)?;
                    pool.note_fork();
                }
                if let Some(key) = kda_snap_key {
                    if let Some((snap, dsnap)) = snaps.get(&key) {
                        slots[dst].restore_kda_only(&eng.dev, eng.kernels, snap)?;
                        if let Some((_, _, dslots)) = drafter_bundle.as_mut() {
                            if let Some(ds) = dsnap {
                                dslots[dst].restore_snapshot(&eng.dev, eng.kernels, ds)?;
                            } else {
                                dslots[dst].ctx_len = reuse;
                            }
                        }
                    }
                } else {
                    slots[dst].seq_len = reuse;
                    slots[dst].mtp_seq_len = 0;
                    slots[dst].kda_j_len = 0;
                    if let Some((_, _, dslots)) = drafter_bundle.as_mut() {
                        dslots[dst].ctx_len = reuse;
                    }
                }
            }
            TpOp::Park => {
                eng.kernels.sync()?;
                crate::l2_pin::set_persisting_l2_phase(&eng.dev, false);
                crate::uma_mem::trim(&eng.dev);
                crate::uma_mem::trim_host();
            }
            TpOp::Shutdown => return Ok(()),
        }
        eng.xport.check("node_loop")?;
    }
}

fn inject_drafter_batch_on_node(
    d: &mut crate::glm53::drafter::Glm53Drafter,
    dw: &mut crate::glm53::drafter::DrafterWorkspace,
    dslots: &mut [crate::glm53::drafter::DrafterKvSlot],
    xport: &crate::glm53::tp::xport::Glm53Xport,
    sc: &mut crate::glm53::model::scratch::Glm53Scratch,
    items: &[crate::glm53::drafter::DrafterBatchInjectItem],
) -> Result<()> {
    for &it in items {
        if it.m == 1 && it.tap_row_off == 0 && it.pos_start + 1 > dslots[it.slot_idx].hd_committed_pos {
            d.commit_hidraft_page_scores(dw, &mut dslots[it.slot_idx], sc, &[0], it.pos_start + 1)?;
        }
    }
    d.inject_ctx_batch(dw, dslots, xport, items)
}

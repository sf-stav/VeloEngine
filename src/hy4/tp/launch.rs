//! `hy4::tp::launch` — Head & Peer Node Velo-Fabric bring-up for `HYV4Flash` across
//! `TP ∈ {2, 3, 4, 6, 8}`, with pre-sliced `ShardFormat::Hy4` shipping (`~20 GiB/rank` at TP=3),
//! `gpu_hy4.ptx` preload before RDMA handshake, CUDA VMM KV boot digest check, rank-0-only ViT +
//! Engram zero-duplication broadcast, and lockstep peer replay (`tpc.exl3_mode.starts_with("hy4-")`).

use super::shard::Hy4Shard;
use super::ship::SUPPORTED_WORLDS;
use super::xport::Hy4Xport;
use super::{Hy4TpCoordinator, Hy4TpOp};
use crate::hy4::config::{Hy4Config, Hy4Options};
use crate::hy4::gpu::weights::Hy4Weights;
use crate::hy4::gpu::{dp, Hy4Kernels};
use crate::hy4::model::{
    kv::{Hy4PrefixSnapshot, Hy4SequenceState},
    spec::{DflySpeculator, RowSampleCfg},
    Hy4Engine, Hy4Scratch,
};
use crate::hy4::pack::Hy4Pack;
use anyhow::{bail, ensure, Context, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const SERVE_PREFIX: &str = "hy4-serve:";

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
    pub dev: Arc<cudarc::driver::CudaDevice>,
    pub engine: Hy4Engine,
    pub coord: Hy4TpCoordinator,
    pub describe: String,
}

#[allow(clippy::too_many_arguments)]
pub fn boot_head(
    args: &[String],
    model_dir: &Path,
    world: usize,
    opts: &Hy4Options,
) -> Result<HeadBoot> {
    ensure!(
        SUPPORTED_WORLDS.contains(&world),
        "Hy4 TP supports --tp 2, 3, 4, 6, or 8 (got {world})"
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
    tpc.df2_draft_dir.clear();
    crate::tp::set_tp_config(tpc.clone());

    crate::boot_report::notice(&format!(
        "hy4 TP={world}: syncing pre-sliced shards from {} via RoCEv2 blob cache",
        dir_abs.display()
    ));
    let t0 = std::time::Instant::now();
    let (nodes, mut streams) = crate::cluster::run_head_retain(&dir_abs, explicit, wait, &tpc)?;
    crate::boot_report::notice(&format!(
        "hy4 TP={world}: {} peer node(s) synced in {:.1}s",
        nodes.len(),
        t0.elapsed().as_secs_f64()
    ));

    let watch = crate::cluster::watch_nodes_during_bring_up(&streams)?;
    let dev = cudarc::driver::CudaDevice::new(crate::tp::cuda_device_ordinal()).context("CUDA device 0")?;

    let st_rdma = crate::boot_report::Stage::begin("velo-fabric");
    let _ = Hy4Kernels::global(&dev)?;

    let cfg = Hy4Config::from_dir(&dir_abs)?;
    let ctx = crate::tp::TpContext::bring_up_head(world as i32)?;
    let xport = Hy4Xport::attach(&dev, ctx, cfg.hidden_size, cfg.num_hidden_layers)?;
    watch.disarm(&streams);
    st_rdma.ok_detail(Some(&xport.describe));

    let pack = Hy4Pack::open(&dir_abs)?;
    let shard = Hy4Shard::new(&pack.cfg, world, 0)?;
    let (h0, h1) = shard.layer_heads(true);
    let describe = format!(
        "rank 0/{world} [sparse_h={h0}..{h1} moe={:?} v0={}..{}]; {}",
        shard.moe, shard.v0, shard.v1, xport.describe
    );
    let weights = Hy4Weights::load(
        &dev,
        &pack,
        &shard,
        opts.dfly_enabled,
        opts.vision_enabled,
        opts.dense_dtype.into(),
    )?;
    pack.evict_cache();

    let st_peers = crate::boot_report::Stage::begin("peers");
    for (i, s) in streams.iter_mut().enumerate() {
        match crate::tp_serve::recv_serving(s).with_context(|| format!("node rank {} Ready", i + 1))? {
            crate::tp_serve::ServingMsg::Ready => {}
            other => bail!("hy4 TP: expected Ready from node rank {}, got {other:?}", i + 1),
        }
    }
    for s in streams.iter_mut() {
        crate::tp_serve::send_serving(s, &crate::tp_serve::ServingMsg::Ready)?;
    }
    st_peers.ok_detail(Some(&format!("{} peer(s) ready", streams.len())));

    let engine = Hy4Engine::new(&dev, weights, xport, !opts.no_cuda_graph)?;
    Ok(HeadBoot {
        dev,
        engine,
        coord: Hy4TpCoordinator::new(streams),
        describe,
    })
}

/// Dispatched from `src/cli/tp_cluster.rs` when `tpc.exl3_mode.starts_with("hy4-")`.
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
        return Err(fail(&mut stream, anyhow::anyhow!("hy4 node: unknown program '{}'", tpc.exl3_mode)));
    };
    let argv: Vec<String> = match serde_json::from_str(j) {
        Ok(v) => v,
        Err(e) => return Err(fail(&mut stream, e.into())),
    };
    let dir_s = dir.to_string_lossy().to_string();
    let su = match crate::hy4::serve::setup(&argv, &dir_s) {
        Ok(s) => s,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let dev = match cudarc::driver::CudaDevice::new(crate::tp::cuda_device_ordinal()).context("CUDA device 0") {
        Ok(d) => d,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    if let Err(e) = Hy4Kernels::global(&dev) {
        return Err(fail(&mut stream, e.context("hy4 node PTX preload failed")));
    }
    let pack = match Hy4Pack::open(dir) {
        Ok(p) => p,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let ctx = match crate::tp::TpContext::bring_up_node(head_ip, tpc.node_rank, tpc.world as i32) {
        Ok(c) => c,
        Err(e) => return Err(fail(&mut stream, e.context("hy4 node RDMA bring-up failed"))),
    };

    let init = (|| -> Result<(
        Hy4Engine,
        Hy4Scratch,
        Vec<Hy4SequenceState>,
        Option<crate::kv_vmm::planes::PlanePool>,
    )> {
        let xport = Hy4Xport::attach(&dev, ctx, pack.cfg.hidden_size, pack.cfg.num_hidden_layers)?;
        let shard = Hy4Shard::new(&pack.cfg, xport.world, xport.rank)?;
        // Peer rank never loads ViT or Engram disk shards (rank 0 handles them cleanly!)
        let weights = Hy4Weights::load(
            &dev,
            &pack,
            &shard,
            su.opts.dfly_enabled,
            false,
            su.opts.dense_dtype.into(),
        )?;
        pack.evict_cache();

        crate::kv_vmm::note_tp_role();
        crate::kv_vmm::note_tp_shards(true);
        let sc = Hy4Scratch::alloc(&dev, &weights.cfg, &weights.shard, su.max_seq_len)?;
        let (slots, vmm_pool) = Hy4SequenceState::alloc_serve_slots(
            &dev,
            &weights.cfg,
            &weights.shard,
            su.max_batch,
            su.max_seq_len,
            su.kv_mode,
            true,
        )?;
        let eng = Hy4Engine::new(&dev, weights, xport, !su.opts.no_cuda_graph)?;
        Ok((eng, sc, slots, vmm_pool))
    })();

    let (mut eng, mut sc, mut slots, vmm_pool) = match init {
        Ok(v) => v,
        Err(e) => return Err(fail(&mut stream, e)),
    };

    crate::tp_serve::send_serving(&mut stream, &crate::tp_serve::ServingMsg::Ready)?;
    match crate::tp_serve::recv_serving(&mut stream)? {
        crate::tp_serve::ServingMsg::Ready => {}
        other => bail!("hy4 node: expected head Ready ack, got {other:?}"),
    }

    crate::thermal::start();
    crate::uma_mem::trim(&dev);
    let _ = crate::cpu_affinity::apply_for_serve(&argv, &[5], "hy4-node");
    let _ = crate::net::pin_thread(5);

    let rank = eng.weights.shard.rank;
    let res = node_loop(&mut eng, &mut sc, &mut slots, vmm_pool.as_ref(), &su, &mut stream);
    if let Err(ref e) = res {
        crate::boot_report::error(&format!("hy4 node rank {rank} exited with error: {e:#}"));
    }
    res
}

fn ensure_peer_slot(
    eng: &Hy4Engine,
    slots: &mut Vec<Hy4SequenceState>,
    su: &crate::hy4::serve::Setup,
    slot_idx: usize,
) -> Result<()> {
    while slots.len() <= slot_idx {
        let st = Hy4SequenceState::alloc_standalone(&eng.dev, &eng.weights.cfg, su.max_seq_len, su.kv_mode)?;
        slots.push(st);
    }
    Ok(())
}

fn node_loop(
    eng: &mut Hy4Engine,
    sc: &mut Hy4Scratch,
    slots: &mut Vec<Hy4SequenceState>,
    vmm_pool: Option<&crate::kv_vmm::planes::PlanePool>,
    su: &crate::hy4::serve::Setup,
    stream: &mut std::net::TcpStream,
) -> Result<()> {
    let _ = stream.set_nodelay(true);
    let mut snaps: HashMap<u64, Hy4PrefixSnapshot> = HashMap::new();
    let swa_win = eng.weights.cfg.sliding_window;
    loop {
        crate::thermal::pace();
        let op: Hy4TpOp = super::recv_hy4_op(stream)?;
        match op {
            Hy4TpOp::Ping => {}
            Hy4TpOp::EnsureSlot { slot_idx } => {
                ensure_peer_slot(eng, slots, su, slot_idx)?;
            }
            Hy4TpOp::Reset { slot_idx } => {
                if slot_idx < slots.len() {
                    slots[slot_idx].reset(vmm_pool, eng.stream())?;
                }
            }
            Hy4TpOp::PrefillChunk {
                slot_idx,
                tok_ids,
                history_tail,
                vis_pos_map,
                vis_embeds_bf16,
                pos3_flat,
                engram_raw,
                engram_ple,
                compute_last_logits,
            } => {
                let _ = history_tail;
                eng.forward_tokens(
                    &mut slots[slot_idx],
                    sc,
                    vmm_pool,
                    &tok_ids,
                    vis_embeds_bf16.as_deref(),
                    vis_pos_map.as_deref(),
                    (!pos3_flat.is_empty()).then_some(pos3_flat.as_slice()),
                    &engram_raw,
                    &engram_ple,
                    compute_last_logits,
                    compute_last_logits,
                    false,
                )?;
            }
            Hy4TpOp::DecodeOrVerify {
                slot_idx,
                tok_ids,
                history_tail,
                engram_raw,
                engram_ple,
                record_h_prev,
                use_graph,
            } => {
                let _ = history_tail;
                eng.forward_tokens(
                    &mut slots[slot_idx],
                    sc,
                    vmm_pool,
                    &tok_ids,
                    None,
                    None,
                    None,
                    &engram_raw,
                    &engram_ple,
                    true,
                    record_h_prev,
                    use_graph,
                )?;
            }
            Hy4TpOp::DecodeBatch {
                slot_indices,
                lane_counts,
                tok_ids,
                engram_raw,
                engram_ple,
                use_graph,
            } => {
                let counts = if lane_counts.is_empty() {
                    vec![1usize; slot_indices.len()]
                } else {
                    lane_counts
                };
                eng.forward_packed_batch(
                    slots,
                    &slot_indices,
                    &counts,
                    sc,
                    vmm_pool,
                    &tok_ids,
                    &engram_raw,
                    &engram_ple,
                    use_graph,
                )?;
            }
            Hy4TpOp::VerifyTree {
                slot_idx,
                tokens,
                parents,
                depths,
                anc_masks,
                pivot_slot,
                engram_raw,
                engram_ple,
                use_graph,
            } => {
                let tree = crate::hy4::model::spec::VerifyTree {
                    tokens,
                    parents,
                    depths,
                    anc_masks,
                    pivot_slot,
                };
                eng.forward_verify_tree(
                    &mut slots[slot_idx],
                    sc,
                    vmm_pool,
                    &tree,
                    &engram_raw,
                    &engram_ple,
                    use_graph,
                )?;
            }
            Hy4TpOp::CommitTree {
                slot_idx,
                base_pos,
                path,
                committed_tokens,
            } => {
                eng.commit_tree_path(
                    &mut slots[slot_idx],
                    sc,
                    vmm_pool,
                    base_pos,
                    &path,
                    &committed_tokens,
                )?;
            }
            Hy4TpOp::Rollback { slot_idx, keep_len } => {
                slots[slot_idx].rollback(vmm_pool, keep_len, eng.stream())?;
            }
            Hy4TpOp::DraftDfly {
                slot_idx,
                anchor,
                anchor_pos,
                use_prev_hidden,
                n_steps,
                bsz_override,
                temp,
                top_p,
                top_k,
                min_p,
                conf_threshold: _,
                seed_base,
                hist_tokens,
                rep_pen,
                freq_pen,
                pres_pen,
            } => {
                let _ = n_steps;
                let cfg_s = RowSampleCfg {
                    temperature: temp,
                    top_p,
                    top_k,
                    min_p,
                    repetition_penalty: rep_pen,
                    frequency_penalty: freq_pen,
                    presence_penalty: pres_pen,
                };
                let hist_u32: Vec<u32> = hist_tokens.into_iter().map(|x| x as u32).collect();
                let _ = DflySpeculator::draft_block_with_bsz(
                    eng,
                    &slots[slot_idx],
                    sc,
                    anchor,
                    anchor_pos,
                    use_prev_hidden,
                    &cfg_s,
                    seed_base,
                    &hist_u32,
                    bsz_override,
                )?;
            }
            Hy4TpOp::DraftAltCont {
                slot_j,
                prev_tok,
                temp,
                top_p,
                top_k,
                min_p,
                verify_seed,
                depth,
            } => {
                let cfg_s = RowSampleCfg {
                    temperature: temp,
                    top_p,
                    top_k,
                    min_p,
                    ..Default::default()
                };
                let _ = DflySpeculator::draft_alt_continuation(
                    eng,
                    sc,
                    slot_j,
                    prev_tok,
                    &cfg_s,
                    verify_seed,
                    depth,
                )?;
            }
            Hy4TpOp::ApplySchemaMask { rows, row_masks } => {
                eng.apply_schema_mask_rows(sc, dp(&sc.logits_bf16), rows, &row_masks)?;
            }
            Hy4TpOp::GatherTopk { is_dfly, rows } => {
                let ptr = if is_dfly { dp(&sc.dfly_logits) } else { dp(&sc.logits_bf16) };
                eng.gather_topk64_tp(sc, ptr, rows, 64)?;
            }
            Hy4TpOp::LogSoftmaxStats { rows, probe_ids } => {
                let _ = eng.gather_log_softmax_stats(sc, dp(&sc.logits_bf16), rows, &probe_ids)?;
            }
            Hy4TpOp::PrefixCapture { slot_idx, id, keep_start } => {
                let snap = slots[slot_idx].capture_snapshot(&eng.dev, eng.stream(), keep_start, swa_win)?;
                snaps.insert(id, snap);
            }
            Hy4TpOp::PrefixRestore { slot_idx, id, keep_start, target_len } => {
                let _ = keep_start;
                if let Some(snap) = snaps.get(&id) {
                    slots[slot_idx].restore_snapshot_slice(eng.stream(), snap, vmm_pool, Some(target_len))?;
                }
            }
            Hy4TpOp::PrefixFork { src_slot, dst_slot, keep_len } => {
                ensure_peer_slot(eng, slots, su, dst_slot)?;
                let (first, second) = if src_slot < dst_slot {
                    let (a, b) = slots.split_at_mut(dst_slot);
                    (&a[src_slot], &mut b[0])
                } else {
                    let (a, b) = slots.split_at_mut(src_slot);
                    (&b[0], &mut a[dst_slot])
                };
                second.alias_fork_from(first, vmm_pool, keep_len, swa_win, eng.stream())?;
            }
            Hy4TpOp::VmmPrepare { slot_idx, keep, want, victims } => {
                if let Some(pool) = vmm_pool {
                    if pool.is_lazy() {
                        let st = eng.stream();
                        for v in victims {
                            pool.truncate(v, 0, st)?;
                            crate::kv_vmm::EVICTIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        pool.privatize_past(slot_idx, keep, st)?;
                        pool.ensure(slot_idx, want)?;
                    }
                }
            }
            Hy4TpOp::VmmFork { src_slot, dst_slot, reuse, want, victims } => {
                if let Some(pool) = vmm_pool {
                    let st = eng.stream();
                    for v in victims {
                        pool.truncate(v, 0, st)?;
                        crate::kv_vmm::EVICTIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    let plan = pool.alias_fork(src_slot, dst_slot, reuse, st)?;
                    if let Err(e) = pool.ensure(dst_slot, want) {
                        pool.alias_rollback(dst_slot, &plan, st);
                        return Err(e);
                    }
                    pool.copy_fork_tail(&plan, st)?;
                    pool.note_fork();
                }
                if dst_slot < slots.len() {
                    slots[dst_slot].seq_len = reuse;
                }
            }
            Hy4TpOp::PrefixEvict { ids } => {
                let _ = eng.kernels.sync();
                for id in ids {
                    snaps.remove(&id);
                }
            }
            Hy4TpOp::VmmBootAgree { digest } => {
                let local = vmm_pool.map_or(0, |p| p.boot_digest());
                ensure!(
                    local == digest,
                    "FATAL: hy4 TP --kv-pool boot mismatch on rank {}: local=0x{local:016x} head=0x{digest:016x}",
                    eng.weights.shard.rank
                );
            }
            Hy4TpOp::Shutdown => return Ok(()),
        }
        eng.xport.check("node_loop")?;
    }
}

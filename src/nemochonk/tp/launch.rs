//! `nemochonk::tp::launch` — Head & Peer Node Velo-Fabric bring-up for NemoChonk
//! (`Nano-95B` & `Flash-422B`) across `TP ∈ {2, 3, 4, 6, 8}`, with pre-sliced
//! `ShardFormat::NemoChonk` shipping, PTX preload before RDMA handshake, CUDA VMM KV
//! agreement, and lockstep peer replay (`tpc.exl3_mode.starts_with("nemochonk-")`).

use super::shard::{NemoChonkMoeLayout, NemoChonkShard};
use super::ship::SUPPORTED_WORLDS;
use super::xport::NemoChonkXport;
use super::{BatchedCommitItem, TpCoordinator, TpFrame, TpOp, TpVpLaneIn};
use crate::cuda_graph::GraphCache;
use crate::nemochonk::config::{
    NemoChonkConfig, NemoChonkDenseDtype, NemoChonkKvDtype, NemoChonkMtpPrec,
};
use crate::nemochonk::dflash2::{Df2Lane, Df2Work, NemoChonkDFlash2};
use crate::nemochonk::gpu::weights::NemoChonkModelDev;
use crate::nemochonk::gpu::{dp, NemoChonkKernels};
use crate::nemochonk::model::scratch::NemoChonkScratch;
use crate::nemochonk::model::state::{NemoChonkKvSnapshot, NemoChonkState};
use crate::nemochonk::model::{
    apply_schema_mask_rows, argmax_vocab_parallel, commit_after_verify_batched,
    commit_mtp_extra_batched, draft_sample_from_rerank, draft_sample_from_rerank_batched,
    forward_mtp_batched_draft_gpu, forward_mtp_batched_lanes, forward_mtp_step,
    forward_mtp_step_graphed, forward_trunk_batched_lanes_prefill,
    forward_trunk_batched_lanes_with_taps, forward_trunk_batched_lanes_with_taps_ex,
    forward_trunk_batched_lanes_with_taps_w4c,
    forward_trunk_prefill_chunk_with_taps, forward_trunk_tokens_with_taps,
    forward_trunk_tokens_with_taps_ex, forward_trunk_tokens_with_taps_w4c,
    forward_trunk_tree_with_taps, forward_trunk_tree_with_taps_w4c,
    build_w4cert_plan_greedy, build_w4cert_plan_tree, build_w4cert_plan_vp,
    gpu_verify_lanes_greedy,
    gpu_verify_lanes_greedy_ex,
    gpu_verify_lanes_vp, gpu_verify_tree_dists, log_softmax_stats_vocab_parallel, mask_eos_rows,
    pen_hist_bump_batch, precapture_decode_graphs_with_taps, rollback_after_verify,
    rollback_tree_after_verify, save_h_final_row_to_slot, save_h_mtp_row_to_slot, stage,
    sync_pen_hist_clear,
    topk64_vocab_parallel, warm_prefill_plans, Df2TapSpec, NcGraphKey, VpLaneVerifyIn,
};
use anyhow::{bail, ensure, Context, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const SERVE_PREFIX: &str = "nemochonk-serve:";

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
    pub dev: std::sync::Arc<cudarc::driver::CudaDevice>,
    pub model: NemoChonkModelDev,
    pub xport: NemoChonkXport,
    pub coord: TpCoordinator,
    pub df2: Option<NemoChonkDFlash2>,
    pub describe: String,
}

#[allow(clippy::too_many_arguments)]
pub fn boot_head(
    args: &[String],
    model_dir: &Path,
    world: usize,
    enable_mtp: bool,
    dense_dtype: NemoChonkDenseDtype,
    mtp_prec: NemoChonkMtpPrec,
    mtp_patch: Option<&Path>,
    moe_layout: NemoChonkMoeLayout,
    ep_mirror: bool,
    draft_dir: Option<&Path>,
    df2_dtype: NemoChonkDenseDtype,
    df2_block: Option<usize>,
    df2_norm_tap: bool,
    df2_cand_sel: bool,
    df2_tap_kind: Option<crate::nemochonk::model::Df2TapKind>,
    graphs_on: bool,
) -> Result<HeadBoot> {
    ensure!(
        SUPPORTED_WORLDS.contains(&world),
        "NemoChonk TP supports --tp 2, 3, 4, 6, or 8 (got {world})"
    );
    let _ = crate::inkling2::tp::shard::set_shard_balance_from_args(args)?;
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
        let dd_res = crate::nemochonk::dflash2::NemoChonkDFlash2Config::resolve_dir(dd);
        let dd_abs = std::fs::canonicalize(&dd_res)
            .with_context(|| format!("--draft-dir {}", dd.display()))?;
        tpc.df2_draft_dir = dd_abs.to_string_lossy().to_string();
    } else {
        tpc.df2_draft_dir.clear();
    }
    crate::tp::set_tp_config(tpc.clone());

    crate::boot_report::notice(&format!(
        "nemochonk TP={world}: syncing pre-sliced shards from {} via RoCEv2 blob cache",
        dir_abs.display()
    ));
    let t0 = std::time::Instant::now();
    let (nodes, mut streams) = crate::cluster::run_head_retain(&dir_abs, explicit, wait, &tpc)?;
    crate::boot_report::notice(&format!(
        "nemochonk TP={world}: {} peer node(s) synced in {:.1}s",
        nodes.len(),
        t0.elapsed().as_secs_f64()
    ));

    let watch = crate::cluster::watch_nodes_during_bring_up(&streams)?;
    let dev = cudarc::driver::CudaDevice::new(crate::tp::cuda_device_ordinal()).context("CUDA device 0")?;

    let st_rdma = crate::boot_report::Stage::begin("velo-fabric");
    let _ = NemoChonkKernels::load(&dev)?;

    let cfg = NemoChonkConfig::from_dir(&dir_abs)?;
    let ctx = crate::tp::TpContext::bring_up_head(world as i32)?;
    let xport = NemoChonkXport::attach(&dev, ctx, cfg.dim + cfg.moe.expert_latent_dim)?;
    watch.disarm(&streams);
    st_rdma.ok_detail(Some(&xport.describe));

    let shard = NemoChonkShard::build_with_mirror(&cfg, world, 0, moe_layout, ep_mirror)?;
    let describe = format!(
        "rank 0/{world} [gdp_h={}..{} dsa_h={}..{} moe_i={}..{} v={}..{}]; {}",
        shard.gdp_h0,
        shard.gdp_h0 + shard.gdp_hn,
        shard.dsa_h0,
        shard.dsa_h0 + shard.dsa_hn,
        shard.moe_i0,
        shard.moe_i0 + shard.moe_ns,
        shard.v0,
        shard.v0 + shard.vn,
        xport.describe
    );
    let mut model = NemoChonkModelDev::load_staged_with_mtp_prec(
        &dev,
        &dir_abs,
        &cfg,
        &shard,
        dense_dtype,
        mtp_prec,
        enable_mtp,
    )?;
    model.refresh_draft_head_for_opt(&dev, &dir_abs)?;
    if let Some(pp) = mtp_patch {
        model.apply_mtp_patch(&dev, pp, dense_dtype, mtp_prec)?;
    }
    let df2 = if let Some(dd) = draft_dir {
        model.ensure_draft_head(&dev, &dir_abs)?;
        Some(NemoChonkDFlash2::load(
            dd,
            &cfg,
            &dev,
            0,
            world,
            df2_dtype,
            graphs_on,
            df2_norm_tap,
            df2_cand_sel,
            df2_block,
            df2_tap_kind,
        )?)
    } else {
        None
    };

    let st_peers = crate::boot_report::Stage::begin("peers");
    for (i, s) in streams.iter_mut().enumerate() {
        match crate::tp_serve::recv_serving(s).with_context(|| format!("node rank {} Ready", i + 1))? {
            crate::tp_serve::ServingMsg::Ready => {}
            other => bail!("nemochonk TP: expected Ready from node rank {}, got {other:?}", i + 1),
        }
    }
    for s in streams.iter_mut() {
        crate::tp_serve::send_serving(s, &crate::tp_serve::ServingMsg::Ready)?;
    }
    st_peers.ok_detail(Some(&format!("{} peer(s) ready", streams.len())));

    Ok(HeadBoot {
        dev,
        model,
        xport,
        coord: TpCoordinator::new(streams),
        df2,
        describe,
    })
}

/// Dispatched from `src/cli/tp_cluster.rs` when `tpc.exl3_mode.starts_with("nemochonk-")`.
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
            anyhow::anyhow!("nemochonk node: unknown program '{}'", tpc.exl3_mode),
        ));
    };
    let mut argv: Vec<String> = match serde_json::from_str(j) {
        Ok(v) => v,
        Err(e) => return Err(fail(&mut stream, e.into())),
    };
    if !tpc.df2_draft_dir.is_empty() {
        let mut replaced = false;
        let mut idx = 0usize;
        while idx < argv.len() {
            if argv[idx] == "--draft-dir" && idx + 1 < argv.len() {
                argv[idx + 1] = tpc.df2_draft_dir.clone();
                replaced = true;
                idx += 2;
            } else if argv[idx].starts_with("--draft-dir=") {
                argv[idx] = format!("--draft-dir={}", tpc.df2_draft_dir);
                replaced = true;
                idx += 1;
            } else {
                idx += 1;
            }
        }
        if !replaced {
            argv.push("--draft-dir".into());
            argv.push(tpc.df2_draft_dir.clone());
        }
    }
    let dir_s = dir.to_string_lossy().to_string();
    let su = match crate::nemochonk::serve::setup(&argv, &dir_s) {
        Ok(s) => s,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let node_pf_chunk = tpc
        .prefill_chunk
        .or_else(|| crate::nemochonk::model::scratch::parse_prefill_chunk_from_argv(&argv));
    crate::nemochonk::model::scratch::set_prefill_solo_chunk_override(node_pf_chunk);
    NemoChonkKernels::set_global_runtime_profile(su.gdp_state_fp16, su.prefill_quant);
    NemoChonkKernels::set_global_max_profile_knobs(su.moe_k_min, su.relu2_tau, su.dsa_idx_u8);
    let dev = match cudarc::driver::CudaDevice::new(crate::tp::cuda_device_ordinal()).context("CUDA device 0") {
        Ok(d) => d,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    if let Err(e) = NemoChonkKernels::load(&dev) {
        return Err(fail(&mut stream, e.context("nemochonk node PTX preload failed")));
    }

    let cfg = match NemoChonkConfig::from_dir(dir) {
        Ok(c) => c,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let ctx = match crate::tp::TpContext::bring_up_node(head_ip, tpc.node_rank, tpc.world as i32) {
        Ok(c) => c,
        Err(e) => return Err(fail(&mut stream, e.context("nemochonk node RDMA bring-up failed"))),
    };

    let init = (|| -> Result<(
        NemoChonkModelDev,
        NemoChonkXport,
        NemoChonkScratch,
        Vec<NemoChonkState>,
        Option<crate::kv_vmm::planes::PlanePool>,
        Option<(NemoChonkDFlash2, Df2Work, Vec<Option<Df2Lane>>)>,
    )> {
        let xport = NemoChonkXport::attach(&dev, ctx, cfg.dim + cfg.moe.expert_latent_dim)?;
        let shard = NemoChonkShard::build_with_mirror(&cfg, xport.world, xport.rank, su.moe_layout, su.ep_mirror)?;
        let mut model = NemoChonkModelDev::load_staged_with_mtp_prec(
            &dev,
            dir,
            &cfg,
            &shard,
            su.dense_dtype,
            su.mtp_prec,
            su.mtp_on,
        )?;
        model.refresh_draft_head_for_opt(&dev, dir)?;
        if let Some(pp) = su.mtp_patch.as_deref() {
            model.apply_mtp_patch(&dev, pp, su.dense_dtype, su.mtp_prec)?;
        }
        crate::kv_vmm::note_tp_role();
        crate::kv_vmm::note_tp_shards(true);
        let helix_world = crate::nemochonk::model::state::resolve_helix_world(
            &su.kv_parallel,
            xport.world,
            su.max_seq_len,
            xport.a2a_ready(),
        )?;
        let mut sc = NemoChonkScratch::alloc_with_helix(&dev, &model.cfg, &model.shard, su.max_seq_len, helix_world)?;
        sc.ensure_mtp_3tap(&dev, &model)?;
        let df2_bundle = if let Some(dd) = su.draft_dir.as_deref() {
            ensure!(dd.exists(), "nemochonk-node: --draft-dir {} missing on node", dd.display());
            model.ensure_draft_head(&dev, dir)?;
            let df2 = NemoChonkDFlash2::load(
                dd,
                &model.cfg,
                &dev,
                xport.rank,
                xport.world,
                su.df2_dense_dtype,
                su.graphs_on,
                su.df2_norm_tap,
                su.df2_cand_sel,
                su.df2_block,
                su.df2_tap_kind,
            )?;
            let dfw = df2.new_work(&model, sc.max_m)?;
            let dfl = df2.new_lazy_slots(su.max_batch);
            Some((df2, dfw, dfl))
        } else {
            None
        };
        let (slots, vmm_pool) = NemoChonkState::alloc_serve_slots_ex(
            &dev,
            &model.cfg,
            &model.shard,
            su.max_batch,
            su.max_seq_len,
            su.kv_dtype,
            su.mtp_on,
            true,
            helix_world,
        )?;
        let k = NemoChonkKernels::load(&dev)?;
        model.prepack_cublaslt_weights(k)?;
        sc.init_output_cs(k, &model)?;
        slots[0].apply_l2_pin(&dev, k);
        crate::uma_mem::trim(&dev);
        Ok((model, xport, sc, slots, vmm_pool, df2_bundle))
    })();

    let (model, xport, mut sc, mut slots, vmm_pool, mut df2_bundle) = match init {
        Ok(v) => v,
        Err(e) => return Err(fail(&mut stream, e)),
    };

    crate::tp_serve::send_serving(&mut stream, &crate::tp_serve::ServingMsg::Ready)?;
    match crate::tp_serve::recv_serving(&mut stream) {
        Ok(crate::tp_serve::ServingMsg::Ready) => {}
        Ok(other) => return Err(anyhow::anyhow!("nemochonk node expected barrier Ready, got {other:?}")),
        Err(e) => return Err(e.context("nemochonk node barrier closed")),
    }
    let _ = stream.set_nodelay(true);
    // Respect `--cpu-affinity off` + host topology while pinning worker compute away from RDMA cores.
    crate::cpu_affinity::ensure_worker_mask(&[3, 4, 13, 14]);
    let worker_core = crate::cpu_affinity::resolve(crate::cpu_affinity::AffinityMode::Auto)
        .ok()
        .and_then(|(cpus, _)| cpus)
        .and_then(|v| v.into_iter().find(|c| !matches!(c, 3 | 4 | 13 | 14)))
        .unwrap_or(5);
    let _ = crate::net::pin_thread(worker_core as i32);
    let res = node_loop(
        &dev,
        &model,
        &xport,
        &mut sc,
        &mut slots,
        vmm_pool.as_ref(),
        &mut df2_bundle,
        su.max_seq_len,
        su.kv_dtype,
        su.mtp_on,
        su.graphs_on,
        &mut stream,
    );
    drop(df2_bundle);
    drop(slots);
    drop(vmm_pool);
    res
}

fn apply_vmm_prepare(
    k: &NemoChonkKernels,
    vmm_pool: Option<&crate::kv_vmm::planes::PlanePool>,
    slot_idx: usize,
    keep: usize,
    want: usize,
    helix_world: usize,
    victims: &[usize],
) -> Result<()> {
    let Some(pool) = vmm_pool else {
        return Ok(());
    };
    k.sync()?;
    for &v in victims {
        let _ = pool.truncate(v, 0, k.stream())?;
    }
    if keep > 0 && pool.needs_privatize(slot_idx, keep)? {
        let _ = pool.privatize_past(slot_idx, keep, k.stream())?;
    }
    pool.ensure(slot_idx, crate::nemochonk::model::state::vmm_ensure_rows(want, helix_world))?;
    Ok(())
}

fn apply_slot_reset(
    k: &NemoChonkKernels,
    slots: &mut [NemoChonkState],
    sc: &NemoChonkScratch,
    df2_bundle: &mut Option<(NemoChonkDFlash2, Df2Work, Vec<Option<Df2Lane>>)>,
    slot_idx: usize,
    max_seq_len: usize,
) -> Result<()> {
    if let Some(st) = slots.get_mut(slot_idx) {
        st.reset(k)?;
    }
    sync_pen_hist_clear(k, sc, slot_idx)?;
    if let Some((df2, _, dfl)) = df2_bundle.as_mut() {
        if slot_idx < dfl.len() {
            let ln = df2.ensure_slot(dfl, slot_idx, max_seq_len)?;
            ln.pos = 0;
        }
    }
    Ok(())
}

fn ensure_node_stager<'a>(
    stager: &'a mut Option<stage::NcStageCtx>,
    dev: &std::sync::Arc<cudarc::driver::CudaDevice>,
) -> Result<&'a mut stage::NcStageCtx> {
    if stager.is_none() {
        *stager = Some(stage::new_nc_stage_ctx(dev)?);
    }
    Ok(stager.as_mut().unwrap())
}

fn try_worker_save_prefix(
    dev: &std::sync::Arc<cudarc::driver::CudaDevice>,
    k: &NemoChonkKernels,
    slots: &[NemoChonkState],
    df2_bundle: Option<&(NemoChonkDFlash2, Df2Work, Vec<Option<Df2Lane>>)>,
    snaps: &mut HashMap<u64, NemoChonkKvSnapshot>,
    slot_idx: usize,
    key: u64,
    row_start: usize,
    include_h: bool,
    first_tok: Option<u32>,
) -> Result<bool> {
    if slot_idx >= slots.len() {
        return Ok(false);
    }
    let est_bytes = slots[slot_idx].estimate_snapshot_bytes(row_start, include_h)
        + df2_bundle
            .and_then(|(d, _, dfl)| {
                dfl.get(slot_idx)
                    .and_then(|x| x.as_ref())
                    .map(|dl| d.estimate_snapshot_bytes(dl, row_start))
            })
            .unwrap_or(0);
    let floor_target = crate::prefix_pool::uma_effective_floor_bytes_for_margin(2u64 << 30);
    if crate::memwatch::is_integrated_uma() && floor_target > 0 {
        let need = floor_target.saturating_add(est_bytes);
        if crate::memwatch::mem_available_bytes().is_some_and(|av| av < need) {
            k.sync()?;
            crate::uma_mem::trim(dev);
            if let Some(av2) = crate::memwatch::mem_available_bytes() {
                if av2 < need {
                    crate::rprintln!(
                        "[nemochonk-tp-node] refusing SavePrefix(key={key:#x}, {:.2} GiB): MemAvailable {:.2} GiB < {:.2} GiB headroom",
                        est_bytes as f64 / (1u64 << 30) as f64,
                        av2 as f64 / (1u64 << 30) as f64,
                        need as f64 / (1u64 << 30) as f64,
                    );
                    return Ok(false);
                }
            }
        }
    } else if !crate::memwatch::is_integrated_uma() {
        let need_vram = est_bytes.saturating_add(512u64 << 20);
        if crate::memwatch::device_available_bytes().is_some_and(|vf| vf < need_vram) {
            return Ok(false);
        }
    }
    let mut snap = match slots[slot_idx].save_snapshot_from(dev, k, row_start) {
        Ok(s) => s,
        Err(e) => {
            crate::uma_mem::trim(dev);
            crate::rprintln!("[nemochonk-tp-node] SavePrefix alloc failed safely (key={key:#x}): {e:#}");
            return Ok(false);
        }
    };
    if include_h {
        if let Err(e) = stage::attach_snapshot_first_tok_h(dev, k, &slots[slot_idx], &mut snap, first_tok) {
            drop(snap);
            crate::uma_mem::trim(dev);
            crate::rprintln!("[nemochonk-tp-node] SavePrefix attach_h failed safely (key={key:#x}): {e:#}");
            return Ok(false);
        }
    }
    if let Some((d, _, dfl)) = df2_bundle {
        if let Some(Some(dl)) = dfl.get(slot_idx) {
            match d.save_snapshot_from(k, dl, row_start) {
                Ok(ds) => {
                    k.sync()?;
                    snap.byte_cost += ds.byte_cost;
                    snap.df2 = Some(ds);
                }
                Err(e) => {
                    drop(snap);
                    crate::uma_mem::trim(dev);
                    crate::rprintln!("[nemochonk-tp-node] SavePrefix df2 failed safely (key={key:#x}): {e:#}");
                    return Ok(false);
                }
            }
        }
    }
    snaps.insert(key, snap);
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn node_loop(
    dev: &std::sync::Arc<cudarc::driver::CudaDevice>,
    model: &NemoChonkModelDev,
    xport: &NemoChonkXport,
    sc: &mut NemoChonkScratch,
    slots: &mut Vec<NemoChonkState>,
    vmm_pool: Option<&crate::kv_vmm::planes::PlanePool>,
    df2_bundle: &mut Option<(NemoChonkDFlash2, Df2Work, Vec<Option<Df2Lane>>)>,
    max_seq_len: usize,
    kv_dtype: NemoChonkKvDtype,
    mtp_on: bool,
    graphs_on: bool,
    stream: &mut std::net::TcpStream,
) -> Result<()> {
    let k = NemoChonkKernels::load(dev)?;
    let mut graphs: GraphCache<NcGraphKey, ()> = GraphCache::new(512);
    let mut snaps: HashMap<u64, NemoChonkKvSnapshot> = HashMap::new();
    let mut host_snaps: HashMap<u64, (stage::HostSnapMeta, std::sync::Arc<crate::moe_tier::slab::PinnedHostBuf>)> =
        HashMap::new();
    let mut stager: Option<stage::NcStageCtx> = None;
    let mut expected_seq = 0u64;
    let mut rx_buf: Vec<u8> = Vec::with_capacity(8192);

    loop {
        use std::io::Read as _;
        let mut len_b = [0u8; 4];
        if let Err(e) = stream.read_exact(&mut len_b) {
            crate::boot_report::notice(&format!("nemochonk node: head closed ({e:#}) — exiting"));
            return Ok(());
        }
        let n = u32::from_be_bytes(len_b) as usize;
        ensure!(n > 0 && n <= 64 * 1024 * 1024, "nemochonk TP control message invalid len ({n} B)");
        rx_buf.resize(n, 0);
        if let Err(e) = stream.read_exact(&mut rx_buf) {
            crate::boot_report::notice(&format!("nemochonk node: head closed ({e:#}) — exiting"));
            return Ok(());
        }
        let frame: TpFrame = match super::decode_tp_frame_slice(&rx_buf) {
            Ok(f) => f,
            Err(e) => return Err(e.context("nemochonk node decode frame")),
        };
        ensure!(
            frame.seq == expected_seq,
            "nemochonk TP lockstep seq mismatch: expected {expected_seq}, got {}",
            frame.seq
        );
        expected_seq = expected_seq.wrapping_add(1);
        let op = frame.op;
        match op {
            TpOp::EnsureSlot { slot_idx } => {
                let hw = slots.first().map_or(1, |s| s.helix_world);
                while slots.len() <= slot_idx {
                    slots.push(NemoChonkState::alloc_with_helix(
                        dev,
                        &model.cfg,
                        &model.shard,
                        max_seq_len,
                        kv_dtype,
                        mtp_on,
                        hw,
                    )?);
                }
                if let Some((df2, _, dfl)) = df2_bundle.as_mut() {
                    if slot_idx < dfl.len() {
                        df2.ensure_slot(dfl, slot_idx, max_seq_len)?;
                    }
                }
            }
            TpOp::Reset { slot_idx } => {
                apply_slot_reset(k, slots, sc, df2_bundle, slot_idx, max_seq_len)?;
            }
            TpOp::PrefillChunk {
                slot_idx,
                tok_ids,
                vis_emb_raw_len,
                vis_chunk_pos,
                compute_last_logits,
                df2_commit_p0,
                reset_before,
                vmm_prepare,
            } => {
                if let Some((keep, want, victims)) = vmm_prepare {
                    let hw = slots.first().map_or(1, |s| s.helix_world);
                    apply_vmm_prepare(k, vmm_pool, slot_idx, keep, want, hw, &victims)?;
                }
                if reset_before {
                    apply_slot_reset(k, slots, sc, df2_bundle, slot_idx, max_seq_len)?;
                }
                crate::l2_pin::set_persisting_l2_phase(dev, false);
                let vis_dev = if vis_emb_raw_len > 0 {
                    use std::io::Read as _;
                    let mut raw_bytes = vec![0u8; vis_emb_raw_len * 2];
                    stream.read_exact(&mut raw_bytes)?;
                    let host_u16: Vec<u16> = raw_bytes
                        .chunks_exact(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]]))
                        .collect();
                    Some(dev.htod_sync_copy(&host_u16)?)
                } else {
                    None
                };
                let tap_spec = df2_commit_p0.and(df2_bundle.as_ref()).map(|(d, dw, _)| d.tap_spec(dw));
                forward_trunk_prefill_chunk_with_taps(
                    k,
                    model,
                    xport,
                    &mut slots[slot_idx],
                    sc,
                    &tok_ids,
                    vis_dev.as_ref().map(|b| dp(b)),
                    vis_chunk_pos.as_deref(),
                    0,
                    compute_last_logits,
                    tap_spec,
                )?;
                if let (Some(p0), Some((d, dw, dfl))) = (df2_commit_p0, df2_bundle.as_mut()) {
                    d.ensure_slot_and_cap(k, dfl, slot_idx, max_seq_len, p0 + tok_ids.len())?;
                    d.commit_ctx_from_ptr(
                        k,
                        dw,
                        dfl[slot_idx].as_mut().unwrap(),
                        dp(&dw.taps_bf16),
                        tok_ids.len(),
                        p0,
                    )?;
                    d.update_nonlocal_dsa_from_sc(
                        k,
                        dw,
                        dfl,
                        dp(&sc.dsa_topk_idx),
                        model.cfg.dsa.topk,
                        &[(slot_idx, (tok_ids.len() - 1) as i32, p0 + tok_ids.len())],
                    )?;
                }
            }
            TpOp::DecodeOrVerify {
                slot_idx,
                tok_ids,
                record_journal,
                all_row_logits,
                use_graph,
                want_taps,
            } => {
                crate::l2_pin::set_persisting_l2_phase(dev, true);
                let g_opt = if graphs_on && use_graph { Some(&mut graphs) } else { None };
                let tap_spec = want_taps
                    .then_some(df2_bundle.as_ref())
                    .flatten()
                    .map(|(d, dw, _)| d.tap_spec(dw));
                forward_trunk_tokens_with_taps(
                    k,
                    model,
                    xport,
                    &mut slots[slot_idx],
                    sc,
                    &tok_ids,
                    record_journal,
                    all_row_logits,
                    g_opt,
                    slot_idx,
                    None,
                    tap_spec,
                )?;
            }
            TpOp::Rollback {
                slot_idx,
                pre_pos,
                n_accept,
            } => {
                rollback_after_verify(k, &mut slots[slot_idx], sc, pre_pos, n_accept)?;
            }
            TpOp::SaveSlotHFinal { slot_idx, row_idx } => {
                save_h_final_row_to_slot(k, &slots[slot_idx], sc, row_idx)?;
            }
            TpOp::MtpStep {
                slot_idx,
                tok_ids_shifted,
                h_src,
                h_row_off,
                compute_last_logits,
                use_graph,
            } => {
                if tok_ids_shifted.len() == 1 && (h_src == 1 || h_src == 2) {
                    let g_opt = if graphs_on && use_graph { Some(&mut graphs) } else { None };
                    forward_mtp_step_graphed(
                        k,
                        model,
                        xport,
                        &mut slots[slot_idx],
                        sc,
                        tok_ids_shifted[0],
                        h_src,
                        compute_last_logits,
                        g_opt,
                        slot_idx,
                    )?;
                } else {
                    let h_in = match h_src {
                        2 => dp(&slots[slot_idx].slot_h_final),
                        1 => dp(&sc.mtp_h),
                        _ => dp(&sc.h_final) + (h_row_off * model.cfg.dim * 2) as u64,
                    };
                    forward_mtp_step(
                        k,
                        model,
                        xport,
                        &mut slots[slot_idx],
                        sc,
                        &tok_ids_shifted,
                        h_in,
                        compute_last_logits,
                    )?;
                }
            }
            TpOp::MtpSetPos {
                slot_idx,
                mtp_seq_len,
            } => {
                if let Some(st) = slots.get_mut(slot_idx) {
                    st.mtp_seq_len = mtp_seq_len;
                }
            }
            TpOp::MtpDraftStep {
                slot_idx,
                tok_id,
                h_src,
                use_graph,
                k_top,
                oov_tokens,
            } => {
                if h_src == 2 {
                    sc.upload_oov_rows(k, model, &[oov_tokens.as_slice()])?;
                }
                let g_opt = if graphs_on && use_graph { Some(&mut graphs) } else { None };
                forward_mtp_step_graphed(
                    k,
                    model,
                    xport,
                    &mut slots[slot_idx],
                    sc,
                    tok_id,
                    h_src,
                    true,
                    g_opt,
                    slot_idx,
                )?;
                let _ = draft_sample_from_rerank(k, model, xport, sc, k_top)?;
            }
            TpOp::VerifyAndSample {
                slot_idx,
                tok_ids,
                record_journal,
                use_graph,
                pure_greedy,
                k_top,
                eos_mask,
                want_taps,
                gpu_vp,
                cs_argmax,
                w4_cert,
            } => {
                crate::l2_pin::set_persisting_l2_phase(dev, true);
                let g_opt = if graphs_on && use_graph { Some(&mut graphs) } else { None };
                let m = tok_ids.len();
                let tap_spec = want_taps
                    .then_some(df2_bundle.as_ref())
                    .flatten()
                    .map(|(d, dw, _)| d.tap_spec(dw));
                let w4_plan = if w4_cert {
                    if pure_greedy {
                        build_w4cert_plan_greedy(sc, m, eos_mask.is_none(), false)
                    } else if let Some((ref vp, _)) = gpu_vp {
                        build_w4cert_plan_vp(sc, std::slice::from_ref(vp), m, eos_mask.is_none(), false)
                    } else {
                        None
                    }
                } else {
                    None
                };
                forward_trunk_tokens_with_taps_w4c(
                    k,
                    model,
                    xport,
                    &mut slots[slot_idx],
                    sc,
                    &tok_ids,
                    record_journal,
                    true,
                    g_opt,
                    slot_idx,
                    None,
                    tap_spec,
                    cs_argmax,
                    w4_plan.as_ref(),
                )?;
                if let Some((ref eos_ids, ref rows)) = eos_mask {
                    mask_eos_rows(k, model, sc, eos_ids, rows)?;
                }
                if pure_greedy {
                    let _ = gpu_verify_lanes_greedy_ex(
                        k,
                        model,
                        xport,
                        slots,
                        sc,
                        &[slot_idx],
                        &[0],
                        &[m as i32],
                        &tok_ids,
                        cs_argmax,
                    )?;
                } else if let Some((ref vp, blk_v)) = gpu_vp {
                    let vpi = VpLaneVerifyIn {
                        slot_idx: vp.slot_idx,
                        r0: vp.r0,
                        rlen: vp.rlen,
                        temp: vp.temp,
                        top_p: vp.top_p,
                        min_p: vp.min_p,
                        top_k: vp.top_k,
                        rep_pen: vp.rep_pen,
                        freq_pen: vp.freq_pen,
                        pres_pen: vp.pres_pen,
                        rng_state: vp.rng_state,
                        q_dists: &vp.q_dists,
                    };
                    let res = gpu_verify_lanes_vp(
                        k,
                        model,
                        xport,
                        slots,
                        sc,
                        &[vpi],
                        &tok_ids,
                        blk_v,
                    )?;
                    if res.any_overflow {
                        let _ = topk64_vocab_parallel(k, model, xport, sc, m, k_top)?;
                    }
                } else {
                    let _ = topk64_vocab_parallel(k, model, xport, sc, m, k_top)?;
                }
            }
            TpOp::PostVerifyCommit {
                slot_idx,
                do_rollback,
                pre_pos,
                n_keep,
                mtp_set_pos,
                mtp_commit_first_cur,
                mtp_commit_extra,
                mtp_commit_h_off,
                save_h_row,
                use_graph,
                df2_commit,
                save_h_done,
                pen_bump,
            } => {
                if do_rollback {
                    rollback_after_verify(k, &mut slots[slot_idx], sc, pre_pos, n_keep)?;
                }
                if let Some(pos) = mtp_set_pos {
                    slots[slot_idx].mtp_seq_len = pos;
                }
                if let Some(cur_tok) = mtp_commit_first_cur {
                    let g_opt = if graphs_on && use_graph { Some(&mut graphs) } else { None };
                    forward_mtp_step_graphed(
                        k,
                        model,
                        xport,
                        &mut slots[slot_idx],
                        sc,
                        cur_tok,
                        2,
                        false,
                        g_opt,
                        slot_idx,
                    )?;
                }
                if !mtp_commit_extra.is_empty() {
                    let h_ptr = dp(&sc.h_final) + (mtp_commit_h_off * model.cfg.dim * 2) as u64;
                    forward_mtp_step(
                        k,
                        model,
                        xport,
                        &mut slots[slot_idx],
                        sc,
                        &mtp_commit_extra,
                        h_ptr,
                        false,
                    )?;
                }
                if !save_h_done {
                    save_h_final_row_to_slot(k, &slots[slot_idx], sc, save_h_row)?;
                } else {
                    save_h_mtp_row_to_slot(k, &slots[slot_idx], sc, save_h_row)?;
                }
                if !pen_bump.is_empty() {
                    pen_hist_bump_batch(k, model, sc, &[(slot_idx, pen_bump)])?;
                }
                if let (Some((p0, rows)), Some((d, dw, dfl))) = (df2_commit, df2_bundle.as_mut()) {
                    d.ensure_slot_and_cap(k, dfl, slot_idx, max_seq_len, p0 + rows)?;
                    d.commit_ctx_from_ptr(
                        k,
                        dw,
                        dfl[slot_idx].as_mut().unwrap(),
                        dp(&dw.taps_bf16),
                        rows,
                        p0,
                    )?;
                    d.update_nonlocal_dsa_from_sc(
                        k,
                        dw,
                        dfl,
                        dp(&sc.dsa_topk_idx),
                        model.cfg.dsa.topk,
                        &[(slot_idx, save_h_row as i32, p0 + rows)],
                    )?;
                }
            }
            TpOp::PenHistClear { slot_idx } => {
                sync_pen_hist_clear(k, sc, slot_idx)?;
            }
            TpOp::PenHistBump { updates } => {
                pen_hist_bump_batch(k, model, sc, &updates)?;
            }
            TpOp::SchemaMask { row_masks } => {
                apply_schema_mask_rows(k, model, sc, &row_masks)?;
            }
            TpOp::MaskEos { eos_ids, rows } => {
                mask_eos_rows(k, model, sc, &eos_ids, &rows)?;
            }
            TpOp::Argmax { m } => {
                let _ = argmax_vocab_parallel(k, model, xport, sc, m)?;
            }
            TpOp::Topk64 { m, k_top } => {
                let _ = topk64_vocab_parallel(k, model, xport, sc, m, k_top)?;
            }
            TpOp::LogSoftmaxStats { m, probe_ids } => {
                let _ = log_softmax_stats_vocab_parallel(k, model, xport, sc, m, &probe_ids)?;
            }
            TpOp::SavePrefix {
                slot_idx,
                key,
                row_start,
                include_h,
                first_tok,
            } => {
                use std::io::Write as _;
                let ok = try_worker_save_prefix(
                    dev,
                    &k,
                    slots,
                    df2_bundle.as_ref(),
                    &mut snaps,
                    slot_idx,
                    key,
                    row_start,
                    include_h,
                    first_tok,
                )?;
                stream.write_all(&[u8::from(ok)])?;
                stream.flush()?;
            }
            TpOp::RestorePrefix {
                slot_idx,
                key,
                parts,
            } => {
                if parts.is_empty() {
                    if let Some(snap) = snaps.get(&key) {
                        slots[slot_idx].restore_snapshot_slice(k, snap, 0, snap.seq_len, true)?;
                        stage::restore_snapshot_h_final(k, &slots[slot_idx], snap)?;
                        if let (Some((d, _, dfl)), Some(ref ds)) = (df2_bundle.as_mut(), snap.df2.as_ref()) {
                            let dl = d.ensure_slot(dfl, slot_idx, max_seq_len)?;
                            d.restore_snapshot_slice(k, dl, ds, 0, snap.seq_len, true)?;
                        }
                    }
                } else {
                    for &(pk, lo, hi) in &parts {
                        let snap = snaps.get(&pk).ok_or_else(|| {
                            anyhow::anyhow!("nemochonk peer missing prefix snapshot {pk:#x}")
                        })?;
                        let is_leaf = pk == key;
                        slots[slot_idx].restore_snapshot_slice(k, snap, lo, hi, is_leaf)?;
                        if is_leaf {
                            stage::restore_snapshot_h_final(k, &slots[slot_idx], snap)?;
                        }
                        if let (Some((d, _, dfl)), Some(ref ds)) = (df2_bundle.as_mut(), snap.df2.as_ref()) {
                            let dl = d.ensure_slot(dfl, slot_idx, max_seq_len)?;
                            d.restore_snapshot_slice(k, dl, ds, lo, hi, is_leaf)?;
                        }
                    }
                }
                k.sync()?;
            }
            TpOp::EvictPrefix { key } => {
                k.sync()?;
                if snaps.remove(&key).is_some() {
                    crate::uma_mem::trim(dev);
                }
            }
            TpOp::VmmBootAgree { digest } => {
                let mine = vmm_pool.map_or(0, |p| p.boot_digest());
                ensure!(
                    mine == digest,
                    "nemochonk VMM boot digest mismatch: head={digest:#x} peer={mine:#x}"
                );
            }
            TpOp::VmmPrepare {
                slot_idx,
                keep,
                want,
                victims,
            } => {
                let hw = slots.first().map_or(1, |s| s.helix_world);
                apply_vmm_prepare(k, vmm_pool, slot_idx, keep, want, hw, &victims)?;
            }
            TpOp::VmmFork {
                src,
                dst,
                reuse,
                want,
                victims,
                gdp_snap_key,
            } => {
                if let Some(pool) = vmm_pool {
                    let hw = slots.first().map_or(1, |s| s.helix_world);
                    let want_vmm = crate::nemochonk::model::state::vmm_ensure_rows(want, hw);
                    crate::nemochonk::model::state::vmm_fork_local(
                        k,
                        pool,
                        src,
                        dst,
                        reuse,
                        want_vmm,
                        &victims,
                    )?;
                    if let Some(gk) = gdp_snap_key {
                        if let Some(snap) = snaps.get(&gk) {
                            slots[dst].restore_snapshot_slice(k, snap, snap.seq_len, snap.seq_len, true)?;
                        }
                    }
                    if let Some((d, _, dfl)) = df2_bundle.as_mut() {
                        if let Some(Some(src_dl)) = dfl.get(src) {
                            let dst_dl = d.fork_lane(k, src_dl, reuse)?;
                            dfl[dst] = Some(dst_dl);
                        }
                    }
                    k.sync()?;
                }
            }
            TpOp::PrecaptureGraphs { slot_idx, mtp_on, want_taps } => {
                if graphs_on {
                    crate::l2_pin::set_persisting_l2_phase(dev, true);
                    let df2_taps = want_taps
                        .then_some(df2_bundle.as_ref())
                        .flatten()
                        .map(|(d, dw, _)| d.tap_spec(dw));
                    let _ = precapture_decode_graphs_with_taps(
                        k,
                        model,
                        xport,
                        &mut slots[slot_idx],
                        sc,
                        &mut graphs,
                        slot_idx,
                        mtp_on,
                        df2_taps,
                    )?;
                }
                crate::l2_pin::set_persisting_l2_phase(dev, false);
                warm_prefill_plans(k, model, xport, &mut slots[slot_idx], sc, mtp_on)?;
                if let Some(pool) = vmm_pool {
                    k.sync()?;
                    let _ = pool.truncate(slot_idx, 0, k.stream())?;
                }
            }
            TpOp::BatchedMtpDraft {
                slot_idxs,
                tok_ids,
                from_slot_h,
                k_top,
                oov_tokens,
            } => {
                if from_slot_h {
                    if oov_tokens.len() == slot_idxs.len() {
                        let refs: Vec<&[u32]> = oov_tokens.iter().map(Vec::as_slice).collect();
                        sc.upload_oov_rows(k, model, &refs)?;
                    } else {
                        let empty = vec![&[][..]; slot_idxs.len()];
                        sc.upload_oov_rows(k, model, &empty)?;
                    }
                }
                let g_opt = if graphs_on { Some(&mut graphs) } else { None };
                forward_mtp_batched_lanes(
                    k,
                    model,
                    xport,
                    slots,
                    sc,
                    &slot_idxs,
                    &tok_ids,
                    from_slot_h,
                    true,
                    g_opt,
                )?;
                let _ = draft_sample_from_rerank_batched(k, model, xport, sc, slot_idxs.len(), k_top)?;
            }
            TpOp::BatchedMtpDraftGpu {
                slot_idxs,
                anchors,
                max_d_per_lane,
                temps,
                top_ps,
                min_ps,
                top_ks,
                rep_pens,
                freq_pens,
                pres_pens,
                mut rng_states,
                conf_stop,
                oov_tokens,
            } => {
                if oov_tokens.len() == slot_idxs.len() {
                    let refs: Vec<&[u32]> = oov_tokens.iter().map(Vec::as_slice).collect();
                    sc.upload_oov_rows(k, model, &refs)?;
                } else {
                    let empty = vec![&[][..]; slot_idxs.len()];
                    sc.upload_oov_rows(k, model, &empty)?;
                }
                let g_opt = if graphs_on { Some(&mut graphs) } else { None };
                let _ = forward_mtp_batched_draft_gpu(
                    k,
                    model,
                    xport,
                    slots,
                    sc,
                    &slot_idxs,
                    &anchors,
                    &max_d_per_lane,
                    &temps,
                    &top_ps,
                    &min_ps,
                    &top_ks,
                    &rep_pens,
                    &freq_pens,
                    &pres_pens,
                    &mut rng_states,
                    conf_stop,
                    g_opt,
                )?;
            }
            TpOp::Df2DraftBatched {
                slot_ids,
                anchors,
                p0s,
                blk_len,
                cap,
                use_full_head,
                temps,
                top_ps,
                min_ps,
                top_ks,
                carry,
                oov_tokens,
            } => {
                if let Some((d, dw, dfl)) = df2_bundle.as_mut() {
                    let n = slot_ids.len();
                    if oov_tokens.len() == n {
                        let refs: Vec<&[u32]> = oov_tokens.iter().map(Vec::as_slice).collect();
                        d.set_oov_rows(k, model, dw, &refs)?;
                    } else {
                        let empty = vec![&[][..]; n];
                        d.set_oov_rows(k, model, dw, &empty)?;
                    }
                    let t_use = if temps.len() == n { temps } else { vec![0.0f32; n] };
                    let tp_use = if top_ps.len() == n { top_ps } else { vec![1.0f32; n] };
                    let mp_use = if min_ps.len() == n { min_ps } else { vec![0.0f32; n] };
                    let tk_use = if top_ks.len() == n { top_ks } else { vec![0usize; n] };
                    let of = vec![1.0f32; n];
                    let zf = vec![0.0f32; n];
                    let zs = vec![0u64; n];
                    let _ = d.draft_batched_ex(
                        k,
                        model,
                        xport,
                        dw,
                        dfl,
                        &slot_ids,
                        &anchors,
                        &p0s,
                        blk_len,
                        cap,
                        &t_use,
                        &tp_use,
                        &mp_use,
                        &tk_use,
                        &of,
                        &zf,
                        &zf,
                        &zs,
                        None,
                        None,
                        use_full_head,
                        carry.as_ref(),
                    )?;
                }
            }
            TpOp::Df2DraftTree {
                slot_idx,
                anchor,
                p0,
                blk_len,
                cap,
                n_tot,
                beam,
                use_full_head,
                temp,
                top_p,
                min_p,
                top_k_sample,
                carry,
                oov_tokens,
            } => {
                if let Some((d, dw, dfl)) = df2_bundle.as_mut() {
                    d.set_oov_rows(k, model, dw, &[oov_tokens.as_slice()])?;
                    let tp_u = if top_p > 0.0 { top_p } else { 1.0 };
                    let _ = d.draft_tree_ex(
                        k,
                        model,
                        xport,
                        dw,
                        dfl,
                        slot_idx,
                        anchor,
                        p0,
                        blk_len,
                        cap,
                        n_tot,
                        beam,
                        temp,
                        tp_u,
                        min_p,
                        top_k_sample,
                        1.0,
                        0.0,
                        0.0,
                        0,
                        None,
                        None,
                        use_full_head,
                        carry.as_ref(),
                    )?;
                }
            }
            TpOp::VerifyTreeAndSample {
                slot_idx,
                tok_ids,
                parents,
                anc_masks,
                save_mask,
                use_graph,
                pure_greedy,
                eos_mask,
                want_taps,
                vp_cfg,
                w4_cert,
            } => {
                crate::l2_pin::set_persisting_l2_phase(dev, true);
                let g_opt = if graphs_on && use_graph { Some(&mut graphs) } else { None };
                let m = tok_ids.len();
                let tap_spec = want_taps
                    .then_some(df2_bundle.as_ref())
                    .flatten()
                    .map(|(d, dw, _)| d.tap_spec(dw));
                let w4_plan = if w4_cert {
                    if pure_greedy {
                        build_w4cert_plan_greedy(sc, m, eos_mask.is_none(), false)
                    } else if let Some((sidx, temp, top_p, min_p, top_k, rep_p, freq_p, pres_p, _)) = vp_cfg {
                        build_w4cert_plan_tree(
                            sc, sidx, m, false, temp, top_p, min_p, top_k, rep_p, freq_p, pres_p,
                            eos_mask.is_none(), false,
                        )
                    } else {
                        None
                    }
                } else {
                    None
                };
                forward_trunk_tree_with_taps_w4c(
                    k,
                    model,
                    xport,
                    &mut slots[slot_idx],
                    sc,
                    &tok_ids,
                    &parents,
                    &anc_masks,
                    save_mask,
                    g_opt,
                    slot_idx,
                    tap_spec,
                    w4_plan.as_ref(),
                )?;
                if let Some((ref eos_ids, ref rows)) = eos_mask {
                    mask_eos_rows(k, model, sc, eos_ids, rows)?;
                }
                if pure_greedy {
                    let _ = gpu_verify_tree_dists(
                        k, model, xport, slots, sc, slot_idx, &tok_ids, 0.0, 1.0, 0.0, 0, 1.0,
                        0.0, 0.0, false,
                    )?;
                } else if let Some((sidx, temp, top_p, min_p, top_k, rep_p, freq_p, pres_p, hp)) = vp_cfg {
                    let (_dists, ovf) = gpu_verify_tree_dists(
                        k, model, xport, slots, sc, sidx, &tok_ids, temp, top_p, min_p, top_k,
                        rep_p, freq_p, pres_p, hp,
                    )?;
                    if ovf {
                        let _ = topk64_vocab_parallel(k, model, xport, sc, m, 64)?;
                    }
                } else {
                    let _ = topk64_vocab_parallel(k, model, xport, sc, m, 64)?;
                }
            }
            TpOp::PostTreeCommit {
                slot_idx,
                pre_pos,
                path_nodes,
                use_graph,
                mtp_commit_first_cur,
                mtp_commit_extra,
                df2_commit,
                pen_bump,
            } => {
                rollback_tree_after_verify(k, &mut slots[slot_idx], sc, pre_pos, &path_nodes)?;
                let save_h_row = path_nodes[path_nodes.len() - 1];
                if let Some(cur_tok) = mtp_commit_first_cur {
                    let g_opt = if graphs_on && use_graph { Some(&mut graphs) } else { None };
                    forward_mtp_step_graphed(
                        k,
                        model,
                        xport,
                        &mut slots[slot_idx],
                        sc,
                        cur_tok,
                        2,
                        false,
                        g_opt,
                        slot_idx,
                    )?;
                }
                if !mtp_commit_extra.is_empty() {
                    let contig = path_nodes.iter().enumerate().all(|(i, &p)| i == p);
                    if contig {
                        forward_mtp_step(
                            k,
                            model,
                            xport,
                            &mut slots[slot_idx],
                            sc,
                            &mtp_commit_extra,
                            dp(&sc.h_final),
                            false,
                        )?;
                    } else {
                        let d_dim = model.cfg.dim;
                        for (j, &tok) in mtp_commit_extra.iter().enumerate() {
                            let h_ptr = dp(&sc.h_final) + (path_nodes[j] * d_dim * 2) as u64;
                            forward_mtp_step(
                                k,
                                model,
                                xport,
                                &mut slots[slot_idx],
                                sc,
                                &[tok],
                                h_ptr,
                                false,
                            )?;
                        }
                    }
                }
                save_h_final_row_to_slot(k, &slots[slot_idx], sc, save_h_row)?;
                if !pen_bump.is_empty() {
                    pen_hist_bump_batch(k, model, sc, &[(slot_idx, pen_bump)])?;
                }
                if df2_commit {
                    if let Some((d, dw, dfl)) = df2_bundle.as_mut() {
                        let n_keep = path_nodes.len();
                        d.ensure_slot_and_cap(k, dfl, slot_idx, max_seq_len, pre_pos + n_keep)?;
                        d.compact_taps_rows(k, dw, &path_nodes)?;
                        d.commit_ctx_from_ptr(
                            k,
                            dw,
                            dfl[slot_idx].as_mut().unwrap(),
                            dp(&dw.taps_bf16),
                            n_keep,
                            pre_pos,
                        )?;
                        d.update_nonlocal_dsa_from_sc(
                            k,
                            dw,
                            dfl,
                            dp(&sc.dsa_topk_idx),
                            model.cfg.dsa.topk,
                            &[(slot_idx, save_h_row as i32, pre_pos + n_keep)],
                        )?;
                    }
                }
            }
            TpOp::BatchedVerifyAndSample {
                lanes,
                tokens,
                record_journal,
                row_masks,
                pure_greedy,
                k_top,
                eos_mask,
                want_taps,
                gpu_vp,
                cs_argmax,
                w4_cert,
            } => {
                crate::l2_pin::set_persisting_l2_phase(dev, true);
                let m_tot = tokens.len();
                let g_opt = if graphs_on { Some(&mut graphs) } else { None };
                let tap_spec = want_taps
                    .then_some(df2_bundle.as_ref())
                    .flatten()
                    .map(|(d, dw, _)| d.tap_spec(dw));
                let no_masks = row_masks.is_none() && eos_mask.is_none();
                let w4_plan = if w4_cert {
                    if pure_greedy {
                        build_w4cert_plan_greedy(sc, m_tot, no_masks, false)
                    } else if let Some((ref vp_lanes, _)) = gpu_vp {
                        build_w4cert_plan_vp(sc, vp_lanes, m_tot, no_masks, false)
                    } else {
                        None
                    }
                } else {
                    None
                };
                forward_trunk_batched_lanes_with_taps_w4c(
                    k,
                    model,
                    xport,
                    slots,
                    sc,
                    &lanes,
                    &tokens,
                    record_journal,
                    g_opt,
                    tap_spec,
                    cs_argmax,
                    w4_plan.as_ref(),
                )?;
                if let Some(ref masks) = row_masks {
                    apply_schema_mask_rows(k, model, sc, masks)?;
                }
                if let Some((ref eos_ids, ref rows)) = eos_mask {
                    mask_eos_rows(k, model, sc, eos_ids, rows)?;
                }
                if pure_greedy {
                    let sidxs: Vec<usize> = lanes.iter().map(|l| l.slot_idx).collect();
                    let starts: Vec<i32> = lanes.iter().map(|l| l.row_start as i32).collect();
                    let lens: Vec<i32> = lanes.iter().map(|l| l.row_len as i32).collect();
                    let _ = gpu_verify_lanes_greedy_ex(
                        k,
                        model,
                        xport,
                        slots,
                        sc,
                        &sidxs,
                        &starts,
                        &lens,
                        &tokens,
                        cs_argmax,
                    )?;
                } else if let Some((ref vp_lanes, blk_v)) = gpu_vp {
                    let vp_in: Vec<VpLaneVerifyIn<'_>> = vp_lanes
                        .iter()
                        .map(|vp| VpLaneVerifyIn {
                            slot_idx: vp.slot_idx,
                            r0: vp.r0,
                            rlen: vp.rlen,
                            temp: vp.temp,
                            top_p: vp.top_p,
                            min_p: vp.min_p,
                            top_k: vp.top_k,
                            rep_pen: vp.rep_pen,
                            freq_pen: vp.freq_pen,
                            pres_pen: vp.pres_pen,
                            rng_state: vp.rng_state,
                            q_dists: &vp.q_dists,
                        })
                        .collect();
                    let res = gpu_verify_lanes_vp(
                        k,
                        model,
                        xport,
                        slots,
                        sc,
                        &vp_in,
                        &tokens,
                        blk_v,
                    )?;
                    if res.any_overflow {
                        let _ = topk64_vocab_parallel(k, model, xport, sc, m_tot, k_top)?;
                    }
                } else {
                    let _ = topk64_vocab_parallel(k, model, xport, sc, m_tot, k_top)?;
                }
            }
            TpOp::BatchedPostCommit {
                items,
                df2_commits,
                pen_bumps,
            } => {
                let commit_tups: Vec<(usize, usize, usize, usize)> = items
                    .iter()
                    .filter(|it| it.do_rollback)
                    .map(|it| (it.slot_idx, it.log_row_start, it.pre_pos, it.n_keep))
                    .collect();
                if !commit_tups.is_empty() {
                    commit_after_verify_batched(k, slots, sc, &commit_tups)?;
                }
                for it in &items {
                    if let Some(pos) = it.mtp_set_pos {
                        slots[it.slot_idx].mtp_seq_len = pos;
                    }
                }
                let mut first_slots = Vec::new();
                let mut first_toks = Vec::new();
                for it in &items {
                    if let Some(ct) = it.mtp_commit_first_cur {
                        first_slots.push(it.slot_idx);
                        first_toks.push(ct);
                    }
                }
                for (cs, ct) in first_slots
                    .chunks(crate::nemochonk::gpu::NC_MAX_VERIFY)
                    .zip(first_toks.chunks(crate::nemochonk::gpu::NC_MAX_VERIFY))
                {
                    let g_opt = if graphs_on { Some(&mut graphs) } else { None };
                    forward_mtp_batched_lanes(k, model, xport, slots, sc, cs, ct, true, false, g_opt)?;
                }
                let extras: Vec<(usize, usize, &[i32])> = items
                    .iter()
                    .filter(|it| !it.mtp_commit_extra.is_empty())
                    .map(|it| (it.slot_idx, it.mtp_commit_h_off, it.mtp_commit_extra.as_slice()))
                    .collect();
                if !extras.is_empty() {
                    let g_opt = if graphs_on { Some(&mut graphs) } else { None };
                    commit_mtp_extra_batched(k, model, xport, slots, sc, &extras, g_opt)?;
                }
                for it in &items {
                    if !it.save_h_done {
                        save_h_final_row_to_slot(k, &slots[it.slot_idx], sc, it.save_h_row)?;
                    } else {
                        save_h_mtp_row_to_slot(k, &slots[it.slot_idx], sc, it.save_h_row)?;
                    }
                }
                if !pen_bumps.is_empty() {
                    pen_hist_bump_batch(k, model, sc, &pen_bumps)?;
                }
                if !df2_commits.is_empty() {
                    if let Some((d, dw, dfl)) = df2_bundle.as_mut() {
                        d.commit_ctx_batched_slices(k, dw, dfl, max_seq_len, &df2_commits)?;
                        let nl_up: Vec<(usize, i32, usize)> = items
                            .iter()
                            .map(|it| (it.slot_idx, it.save_h_row as i32, it.pre_pos + it.n_keep))
                            .collect();
                        d.update_nonlocal_dsa_from_sc(k, dw, dfl, dp(&sc.dsa_topk_idx), model.cfg.dsa.topk, &nl_up)?;
                    }
                }
                for it in &items {
                    slots[it.slot_idx].frontier_after_commit(dev, k)?;
                }
            }
            TpOp::EnsureFrontier { slot_idx } => {
                if let Some(st) = slots.get_mut(slot_idx) {
                    if st.frontier.is_none() {
                        st.frontier = Some(stage::FrontierReplaySlot::alloc(
                            dev,
                            st.num_gdp,
                            st.gdp_hn,
                        )?);
                    }
                }
            }
            TpOp::FrontierReplayGdp {
                slot_idx,
                target_pos,
                ext_base_pos,
            } => {
                if let Some(st) = slots.get_mut(slot_idx) {
                    let _ = stage::frontier_replay_gdp(k, model, st, sc, target_pos, ext_base_pos)?;
                    k.sync()?;
                }
            }
            TpOp::FrontierClamp { slot_idx, seq_len } => {
                if let Some(st) = slots.get_mut(slot_idx) {
                    st.seq_len = seq_len;
                    st.page_sigs.truncate(seq_len / crate::nemochonk::model::scratch::DSA_PAGE_SIZE);
                    st.frontier_clamp(seq_len);
                }
            }
            TpOp::CopySlotHFinalToScRow { slot_idx, sc_row } => {
                let dst = dp(&sc.h_final) + (sc_row * model.cfg.dim * 2) as u64;
                k.ptx.dtod_async(dst, dp(&slots[slot_idx].slot_h_final), model.cfg.dim * 2)?;
                // The head samples from this row next: each rank needs the logits of its own half of the vocabulary.
                if sc_row == 0 {
                    k.lm_head_f32(&model.output, dp(&sc.h_final), dp(&sc.logits_f32), 1)?;
                }
            }
            TpOp::BatchedPrefill {
                lanes,
                tok_ids,
                done_lane_indices,
            } => {
                crate::l2_pin::set_persisting_l2_phase(dev, true);
                let df2_taps = df2_bundle.as_ref().map(|(d, dw, _)| d.tap_spec(dw));
                let base_pos_per_lane: Vec<usize> =
                    lanes.iter().map(|ln| slots[ln.slot_idx].seq_len).collect();
                forward_trunk_batched_lanes_prefill(
                    k,
                    model,
                    xport,
                    slots,
                    sc,
                    &lanes,
                    &tok_ids,
                    &done_lane_indices,
                    df2_taps,
                )?;
                if let Some((d, dw, dfl)) = df2_bundle.as_mut() {
                    let slices: Vec<(usize, usize, usize, usize)> = lanes
                        .iter()
                        .enumerate()
                        .map(|(b, ln)| (ln.slot_idx, ln.row_start, ln.row_len, base_pos_per_lane[b]))
                        .collect();
                    d.commit_ctx_batched_slices(k, dw, dfl, max_seq_len, &slices)?;
                    let nl_up: Vec<(usize, i32, usize)> = lanes
                        .iter()
                        .enumerate()
                        .filter(|(_, ln)| ln.row_len > 0)
                        .map(|(b, ln)| (ln.slot_idx, (ln.row_start + ln.row_len - 1) as i32, base_pos_per_lane[b] + ln.row_len))
                        .collect();
                    d.update_nonlocal_dsa_from_sc(k, dw, dfl, dp(&sc.dsa_topk_idx), model.cfg.dsa.topk, &nl_up)?;
                }
            }
            TpOp::HostOffloadPrefix { key, vl_digest } => {
                if let Some(snap) = snaps.remove(&key) {
                    let st = ensure_node_stager(&mut stager, dev)?;
                    let (meta, slab) =
                        stage::offload_snapshot_to_host(dev, k, st, &snap, vl_digest, key)?;
                    host_snaps.insert(key, (meta, slab));
                }
            }
            TpOp::HostRestoreToGpu { key } => {
                if !snaps.contains_key(&key) {
                    if let Some((ref meta, ref slab)) = host_snaps.get(&key) {
                        let st = ensure_node_stager(&mut stager, dev)?;
                        let snap = stage::restore_snapshot_from_host(dev, k, st, meta, slab)?;
                        snaps.insert(key, snap);
                    }
                }
            }
            TpOp::HostEvictPrefix { key } => {
                host_snaps.remove(&key);
            }
            TpOp::Park => {
                k.sync()?;
                crate::l2_pin::set_persisting_l2_phase(dev, false);
                crate::uma_mem::trim(dev);
                crate::uma_mem::trim_host();
            }
            TpOp::IdleNop => {}
            TpOp::Shutdown => return Ok(()),
        }
    }
}

//! Unified [`MoeTierManager`] orchestrating L1 VRAM VMM, L2 Host DDR5 (discrete-only),
//! L3 NVMe `tier_io`, mapped GPU doorbell paging, lookahead prefetch, hot-frequency boot
//! pre-warming, offload-aware lossless `T > 0` speculation governor, and `TidewayPrefillPipe`.

use super::cpu_cold::{
    ColdExpertCpuPolicy, MappedCpuColdBuf, CPU_COLD_MAX_HIDDEN, TIER_LAYER_FLAG_CPU_COLD,
};
use super::doorbell::{DoorbellStats, DoorbellWorker, NOT_SYNCED_SLOT, TIER_LAYER_FLAG_SPLIT_DOWN};
use super::lookahead::RoutingProfile;
use super::opts::{
    check_tier_fit, default_host_ram_reserve_bytes, default_vram_reserve_bytes, ExpertSplitMode,
    MoeTierOpts, TierBudgetInputs, TierPlan, TierTopology,
};
use super::pager::{
    AsyncExpertPager, AsyncPagerInit, AsyncPagerStats, PagedColdEntry, PAGED_MAX_SLOTS,
};
use super::prefill_pipe::{
    compute_layer_span, PrefillLayerGrant, PrefillPipeStats, TidewayPrefillPipe,
};
use super::s3fifo::{ExpertKey, S3FifoCache, S3FifoStats};
use super::slab::{
    align_up_usize, uva_word_off, H2dStream, L1VramSlab, L2HostSlab, MappedHostBuf, PinnedHostBuf,
    SplitColdLayer,
};
use super::spec_gov::{OffloadSpecGovernor, SpecGovSnapshot};
use crate::tier_io::qos::{BulkReadHandle, DeviceIoProfile, DualQosConfig, DualQosEngine};
use crate::tier_io::tfp5_stream::{ExpertMatrixLayout, Tfp5ExpertExtentTable};
use crate::tier_io::DIRECT_ALIGN;
use crate::vmm_arena::VmmArena;
use anyhow::{ensure, Result};
use cudarc::driver::{sys as cu, CudaDevice};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Pipelined Ring B wave width for boot L1 pre-warming.
const PREWARM_WAVE_SLOTS: usize = 16;

/// Maximum NVMe bytes read during profile-guided boot pre-warm (~0.35s on Gen5, ~0.6s on Gen4).
const PROFILE_PREWARM_MAX_NVME_BYTES: u64 = 2560u64 << 20;

/// Per-layer pinned tiny metadata (`~1–2%` of MoE bytes) extracted once at boot from unmodified
/// `moe_L{ll}.tffp5` headers, ready to upload straight into Qwen4 `GpuTfq5Moe`, Inkling-2
/// `Tfq5ExpertsDev`, or DeepSeek-V4.1 `D41Tfq5Layer` (zero weight upload!).
pub struct MoeTierLayerMeta {
    pub layer_idx: usize,
    pub tier_pos: usize,
    pub layout: ExpertMatrixLayout,
    pub e_local: usize,
    pub ep_e0: usize,
    pub hidden: usize,
    pub moe_ni: usize,
    pub gt_rx2: Vec<u8>,
    pub up_rx2: Vec<u8>,
    pub dn_rx2: Vec<u8>,
    /// Initial `*_word_offs` pointing to boot-prewarmed L1 slots (`0` for non-prewarmed experts;
    /// any non-prewarmed expert misses L1 on first use and is patched by the doorbell kernel).
    pub gt_word_offs: Vec<u64>,
    pub up_word_offs: Vec<u64>,
    pub dn_word_offs: Vec<u64>,
    pub gt_sc: Vec<u16>,
    pub up_sc: Vec<u16>,
    pub dn_sc: Vec<u16>,
    pub gt_su: Vec<u16>,
    pub gt_sv: Vec<u16>,
    pub up_su: Vec<u16>,
    pub up_sv: Vec<u16>,
    pub dn_su: Vec<u16>,
    pub dn_sv: Vec<u16>,
    pub avg_bpw: f32,
}

/// Aggregated telemetry snapshot for logging & metrics.
#[derive(Clone, Copy, Debug)]
pub struct MoeTierStatsSnapshot {
    pub topology: TierTopology,
    pub l1_slots: usize,
    pub l1_bytes: u64,
    pub l2_bytes: u64,
    pub prefill_vram_bytes: u64,
    pub lookahead_enabled: bool,
    pub doorbell: DoorbellStats,
    pub l1_cache: S3FifoStats,
    pub prefill: PrefillPipeStats,
    pub spec_gov: SpecGovSnapshot,
}

/// Top-level neutral 3-tier MoE expert streaming runtime attached to a serving model.
pub struct MoeTierManager {
    plan: TierPlan,
    io_profile: Option<DeviceIoProfile>,
    lookahead_enabled: bool,
    split_enabled: bool,
    cold_cpu_policy: ColdExpertCpuPolicy,
    l1_slab: Arc<L1VramSlab>,
    l2_slab: Arc<Mutex<L2HostSlab>>,
    doorbell: DoorbellWorker,
    async_pager: Option<AsyncExpertPager>,
    prefill: TidewayPrefillPipe,
    spec_gov: OffloadSpecGovernor,
}

impl MoeTierManager {
    /// Inspect unmodified `moe_L*.tffp5` headers (reading ONLY ~1–2% metadata, zero weight reads!),
    /// run hardware-aware [`check_tier_fit`], and return `Ok(None)` when the model stays 100%
    /// VRAM-resident (`TierTopology::ResidentVram` — zero overhead) OR `Ok(Some((manager, metas)))`
    /// when tiered streaming is active!
    pub fn try_init_tfp5(
        dev: &Arc<CudaDevice>,
        arena: Option<&Arc<VmmArena>>,
        layer_paths: &[(usize, PathBuf)],
        hidden: usize,
        moe_ni: usize,
        opts: &MoeTierOpts,
    ) -> Result<Option<(Arc<Self>, Vec<MoeTierLayerMeta>)>> {
        Self::try_init_tfp5_with_topk(dev, arena, layer_paths, hidden, moe_ni, 8, opts)
    }

    /// Same as [`Self::try_init_tfp5`] with explicit `top_k` (for `OffloadSpecGovernor` expert-union math).
    pub fn try_init_tfp5_with_topk(
        dev: &Arc<CudaDevice>,
        arena: Option<&Arc<VmmArena>>,
        layer_paths: &[(usize, PathBuf)],
        hidden: usize,
        moe_ni: usize,
        top_k: usize,
        opts: &MoeTierOpts,
    ) -> Result<Option<(Arc<Self>, Vec<MoeTierLayerMeta>)>> {
        Self::try_init_tfp5_with_reserve(dev, arena, layer_paths, hidden, moe_ni, top_k, None, opts)
    }

    /// Same as [`Self::try_init_tfp5_with_topk`] with an optional explicit `vram_reserve_override`
    /// (bytes kept free for post-load KV cache, Engram row cache, drafter, and watchdog headroom).
    #[allow(clippy::too_many_arguments)]
    pub fn try_init_tfp5_with_reserve(
        dev: &Arc<CudaDevice>,
        arena: Option<&Arc<VmmArena>>,
        layer_paths: &[(usize, PathBuf)],
        hidden: usize,
        moe_ni: usize,
        top_k: usize,
        vram_reserve_override: Option<u64>,
        opts: &MoeTierOpts,
    ) -> Result<Option<(Arc<Self>, Vec<MoeTierLayerMeta>)>> {
        Self::try_init_tfp5_ep_range(
            dev,
            arena,
            layer_paths,
            hidden,
            moe_ni,
            top_k,
            vram_reserve_override,
            None,
            opts,
        )
    }

    /// Same as [`Self::try_init_tfp5_with_reserve`] with an optional EP-sharded expert range
    /// `ep_range = Some((e0, e1))` for multi-GPU sharded L1 hot caches (zero duplicate experts
    /// across GPUs, half L2 RAM, half Tideway staging) and full `Swiglu3` + `UpDown2` support.
    #[allow(clippy::too_many_arguments)]
    pub fn try_init_tfp5_ep_range(
        dev: &Arc<CudaDevice>,
        arena: Option<&Arc<VmmArena>>,
        layer_paths: &[(usize, PathBuf)],
        hidden: usize,
        moe_ni: usize,
        top_k: usize,
        vram_reserve_override: Option<u64>,
        ep_range: Option<(usize, usize)>,
        opts: &MoeTierOpts,
    ) -> Result<Option<(Arc<Self>, Vec<MoeTierLayerMeta>)>> {
        Self::try_init_tfp5_ep_slice(
            dev,
            arena,
            layer_paths,
            hidden,
            moe_ni,
            top_k,
            vram_reserve_override,
            ep_range,
            None,
            opts,
        )
    }

    /// Variant of [`Self::try_init_tfp5_ep_range`] supporting pre-sliced `-moe2d` rank files where
    /// in-file expert range `file_ep_range` (`None` = `0..total_file_experts`) maps to global
    /// expert ids starting at `global_e0_override` (if provided).
    #[allow(clippy::too_many_arguments)]
    pub fn try_init_tfp5_ep_slice(
        dev: &Arc<CudaDevice>,
        arena: Option<&Arc<VmmArena>>,
        layer_paths: &[(usize, PathBuf)],
        hidden: usize,
        moe_ni: usize,
        top_k: usize,
        vram_reserve_override: Option<u64>,
        file_ep_range: Option<(usize, usize)>,
        global_e0_override: Option<usize>,
        opts: &MoeTierOpts,
    ) -> Result<Option<(Arc<Self>, Vec<MoeTierLayerMeta>)>> {
        if opts.mode == super::opts::ExpertTierMode::Vram || layer_paths.is_empty() {
            return Ok(None);
        }

        let t0 = Instant::now();
        let extents = Arc::new(Tfp5ExpertExtentTable::open_layers_ep_range_with_base(
            layer_paths,
            file_ep_range,
            global_e0_override,
        )?);
        let num_layers = extents.layers.len();
        let experts_per_layer = extents.layers[0].num_experts;
        let layout = extents.layers[0].layout;
        for l in &extents.layers {
            ensure!(
                l.layout == layout,
                "moe_tier: non-uniform layer matrix layout on L{} ({:?} vs {:?})",
                l.layer_idx,
                l.layout,
                layout
            );
            ensure!(
                l.num_experts == experts_per_layer,
                "moe_tier: non-uniform expert count ({} vs {})",
                l.num_experts,
                experts_per_layer
            );
        }

        let slot_stride_bytes = align_up_usize(extents.max_expert_aligned_bytes, DIRECT_ALIGN);
        let mut max_layer_bytes = 0usize;
        let mut total_moe_bytes = 0u64;
        let mut layer_spans: Vec<(u64, usize)> = Vec::with_capacity(num_layers);
        for li in 0..num_layers {
            let (off, len) = compute_layer_span(&extents, li)?;
            max_layer_bytes = max_layer_bytes.max(len);
            total_moe_bytes += len as u64;
            layer_spans.push((off, len));
        }

        dev.bind_to_thread()?;
        let is_uma = crate::memwatch::is_integrated_uma();
        let (free_vram, total_vram) = if is_uma {
            let avail = crate::memwatch::mem_available_bytes().unwrap_or(64u64 << 30);
            (avail, avail)
        } else {
            crate::memwatch::device_mem_info().unwrap_or((16u64 << 30, 16u64 << 30))
        };
        let free_host_ram = crate::memwatch::mem_available_bytes().unwrap_or(free_vram);

        let inp = TierBudgetInputs {
            is_uma,
            free_vram_bytes: free_vram,
            total_vram_bytes: total_vram,
            free_host_ram_bytes: free_host_ram,
            total_moe_bytes,
            num_layers,
            experts_per_layer,
            slot_stride_bytes,
            max_layer_bytes,
            vram_reserve_bytes: vram_reserve_override
                .unwrap_or_else(|| default_vram_reserve_bytes(is_uma, total_vram)),
            host_ram_reserve_bytes: default_host_ram_reserve_bytes(),
        };

        let plan = check_tier_fit(opts, &inp)?;
        if !plan.is_tiered() {
            return Ok(None);
        }

        // Open Phase 1 DualQosEngine whenever L3 NVMe is needed (or to load FullL2 at peak NVMe BW!).
        let io_opts = crate::tier_io::TierIoOpts::from_opts();
        let mut qos_cfg = DualQosConfig {
            bulk_inflight_bytes: io_opts.bulk_inflight_bytes,
            bulk_chunk_bytes: io_opts.bulk_chunk_bytes,
            ..Default::default()
        };
        let raw_qos = Arc::new(extents.open_qos_engine(qos_cfg.clone())?);
        let io_profile = if let Ok(prof) = raw_qos.calibrate_profile(0) {
            if crate::opts::var(crate::opt!("tier-bulk-inflight-mib")).is_err()
                && crate::opts::var(crate::opt!("tier-bulk-chunk-kib")).is_err()
            {
                qos_cfg = prof.to_qos_config();
                drop(raw_qos);
                let calibrated = Arc::new(extents.open_qos_engine(qos_cfg)?);
                Some((calibrated, prof))
            } else {
                Some((raw_qos, prof))
            }
        } else {
            Some((raw_qos, DeviceIoProfile::from_measured(4.0, 100.0, 400.0)))
        };

        let (qos_boot, calibrated_prof) = match io_profile {
            Some((eng, p)) => (eng, Some(p)),
            None => unreachable!(),
        };

        // 1. Allocate L1 VRAM VMM slab (2 MiB pages when VmmArena is provided).
        let l1_slab = Arc::new(L1VramSlab::alloc(
            dev,
            arena,
            plan.l1_slots,
            slot_stride_bytes,
        )?);
        let total_keys = num_layers * experts_per_layer;
        let mut l1_cache = S3FifoCache::new(plan.l1_slots, total_keys);

        let routing_profile = layer_paths
            .first()
            .and_then(|(_, p)| p.parent())
            .and_then(RoutingProfile::load_from_dir);
        let has_profile = routing_profile.is_some();

        // Measure real pinned Host-RAM -> GPU VRAM PCIe H2D bandwidth (`~3–7 ms` one-time probe)
        // before `l1_slab` is populated so `ColdExpertCpuPolicy` and `DoorbellWorker` use true
        // hardware PCIe bandwidth (e.g. `6.8 GB/s` Gen 3 x8 vs `13.8 GB/s` Gen 4 x8 vs `55 GB/s` Gen 5 x16).
        let measured_pcie_h2d_gbs: f64 = if !is_uma && l1_slab.total_bytes() >= (16u64 << 20) {
            (|| -> Option<f64> {
                const PROBE_BYTES: usize = 16 << 20;
                let probe_host = PinnedHostBuf::alloc(dev, PROBE_BYTES, true).ok()?;
                let s_probe = H2dStream::new(dev).ok()?;
                unsafe {
                    s_probe.htod_async(l1_slab.base_ptr(), probe_host.as_ptr(), PROBE_BYTES).ok()?;
                }
                s_probe.synchronize().ok()?;
                let t0 = std::time::Instant::now();
                for _ in 0..2 {
                    unsafe {
                        s_probe.htod_async(l1_slab.base_ptr(), probe_host.as_ptr(), PROBE_BYTES).ok()?;
                    }
                }
                s_probe.synchronize().ok()?;
                let secs = t0.elapsed().as_secs_f64();
                (secs > 1e-6).then(|| ((2 * PROBE_BYTES) as f64 / 1e9) / secs)
            })()
            .unwrap_or(24.0)
        } else {
            24.0
        };

        // 2 & 3. Allocate L2 Host DDR5 slab (discrete GPUs ONLY; strictly Disabled on UMA!),
        // extract ~1–2% pinned metadata, and populate L1 (or static SplitUva L1 + Cold-UVA DDR)!
        let mut metas = extract_all_layer_metas(&extents, hidden, moe_ni)?;
        let mut pager_init_opt: Option<AsyncPagerInit> = None;
        let avail_host_for_l2 = inp
            .free_host_ram_bytes
            .saturating_sub(inp.host_ram_reserve_bytes);
        let (l2_slab_val, prewarm_count, gpu_synced_slot, initial_l1_hit_prior) = match plan.topology {
            TierTopology::DiscreteSplitUva => {
                let (split_layers, warmed, synced, hot_mass, p_init) = load_split_uva_boot(
                    dev,
                    &extents,
                    layer_paths,
                    &qos_boot,
                    &l1_slab,
                    &mut l1_cache,
                    &mut metas,
                    experts_per_layer,
                    routing_profile.as_ref(),
                    avail_host_for_l2,
                )?;
                pager_init_opt = p_init;
                (
                    L2HostSlab::SplitColdLayers {
                        layers: split_layers,
                    },
                    warmed,
                    synced,
                    hot_mass,
                )
            }
            TierTopology::DiscreteFullL2 => {
                let mut layer_bufs = Vec::with_capacity(num_layers);
                let mut layer_offs = Vec::with_capacity(num_layers);
                if num_layers > 0 {
                    let (off0, len0) = layer_spans[0];
                    let mut cur_buf = PinnedHostBuf::alloc(dev, len0, true)?;
                    let mut cur_handle = unsafe {
                        qos_boot.submit_bulk_raw(
                            extents.layers[0].file_idx,
                            off0,
                            len0,
                            cur_buf.as_mut_ptr(),
                        )?
                    };
                    let mut cur_off = off0;
                    for next_li in 1..num_layers {
                        let (next_off, next_len) = layer_spans[next_li];
                        // Overlap `mmap + cuMemHostRegister` of `next_li` while `cur_handle` reads NVMe!
                        let mut next_buf = PinnedHostBuf::alloc(dev, next_len, true)?;
                        cur_handle.wait()?;
                        layer_bufs.push(cur_buf);
                        layer_offs.push(cur_off);
                        cur_handle = unsafe {
                            qos_boot.submit_bulk_raw(
                                extents.layers[next_li].file_idx,
                                next_off,
                                next_len,
                                next_buf.as_mut_ptr(),
                            )?
                        };
                        cur_buf = next_buf;
                        cur_off = next_off;
                    }
                    cur_handle.wait()?;
                    layer_bufs.push(cur_buf);
                    layer_offs.push(cur_off);
                }
                let l2_tmp = Mutex::new(L2HostSlab::FullLayers {
                    layers: layer_bufs,
                    layer_aligned_offs: layer_offs,
                });
                let (pw, sync) = prewarm_l1_boot(
                    dev,
                    &extents,
                    &qos_boot,
                    &l1_slab,
                    &mut l1_cache,
                    &l2_tmp,
                    &mut metas,
                    experts_per_layer,
                    routing_profile.as_ref(),
                    calibrated_prof,
                )?;
                let prior = (plan.l1_slots as f64) / (total_keys.max(1) as f64);
                (l2_tmp.into_inner().unwrap(), pw, sync, prior)
            }
            TierTopology::DiscreteTieredL2L3 => {
                let l2_tmp = Mutex::new(L2HostSlab::alloc_cache_slots(
                    dev,
                    plan.l2_slots,
                    slot_stride_bytes,
                    total_keys,
                )?);
                let (pw, sync) = prewarm_l1_boot(
                    dev,
                    &extents,
                    &qos_boot,
                    &l1_slab,
                    &mut l1_cache,
                    &l2_tmp,
                    &mut metas,
                    experts_per_layer,
                    routing_profile.as_ref(),
                    calibrated_prof,
                )?;
                let prior = (plan.l1_slots as f64) / (total_keys.max(1) as f64);
                (l2_tmp.into_inner().unwrap(), pw, sync, prior)
            }
            TierTopology::UmaSingleCopy | TierTopology::DiscreteL1Ssd => {
                let l2_tmp = Mutex::new(L2HostSlab::Disabled);
                let (pw, sync) = prewarm_l1_boot(
                    dev,
                    &extents,
                    &qos_boot,
                    &l1_slab,
                    &mut l1_cache,
                    &l2_tmp,
                    &mut metas,
                    experts_per_layer,
                    routing_profile.as_ref(),
                    calibrated_prof,
                )?;
                let prior = (plan.l1_slots as f64) / (total_keys.max(1) as f64);
                (L2HostSlab::Disabled, pw, sync, prior)
            }
            TierTopology::ResidentVram => unreachable!(),
        };
        let l2_slab = Arc::new(Mutex::new(l2_slab_val));

        // Keep `DualQosEngine` alive only if runtime topology uses L3 NVMe; drop it on FullL2 /
        // SplitUva to free io_uring threads/buffers after boot load!
        let runtime_qos = if plan.topology.uses_l3_nvme() {
            Some(qos_boot)
        } else {
            drop(qos_boot);
            None
        };

        // 4. Allocate Tideway sequential prefill pipeline (1x or 2x VRAM staging; cold-only on SplitUva!).
        let prefill = TidewayPrefillPipe::new_with_l1(
            dev,
            arena,
            &extents,
            runtime_qos.clone(),
            Arc::clone(&l2_slab),
            Some(&l1_slab),
            plan.prefill_vram_bufs,
        )?;

        let is_swiglu3 = extents.layers[0].layout == ExpertMatrixLayout::Swiglu3;
        let split_enabled = match opts.split_mode {
            ExpertSplitMode::On => is_swiglu3,
            ExpertSplitMode::Off => false,
            ExpertSplitMode::Auto => !is_uma && is_swiglu3 && plan.l1_bytes < (6u64 << 30),
        };
        let async_pager = match pager_init_opt {
            Some(p_init) => match AsyncExpertPager::spawn(
                dev,
                Arc::clone(&l1_slab),
                Arc::clone(&l2_slab),
                p_init,
            ) {
                Ok(pager) => Some(pager),
                Err(e) => {
                    crate::reprintln!("[moe-tier] warning: AsyncExpertPager init failed ({e:#}); keeping static SplitUva");
                    None
                }
            },
            None => None,
        };
        let pager_host_sink = async_pager.as_ref().map(|p| p.host_miss_sink());

        let mut cold_cpu_policy = ColdExpertCpuPolicy::resolve_with_hw(
            opts.cold_cpu_mode,
            is_uma,
            plan.topology,
            measured_pcie_h2d_gbs,
            initial_l1_hit_prior,
        );
        // Live CPU cold-expert co-execution requires Swiglu3, hidden <= CPU_COLD_MAX_HIDDEN, and the
        // model's `pw_v5_tables.bin` LUT loaded in host RAM (~8 KiB).
        let cpu_cold_init = if cold_cpu_policy.enabled
            && is_swiglu3
            && hidden <= CPU_COLD_MAX_HIDDEN
        {
            let lut_opt = layer_paths
                .first()
                .and_then(|(_, p)| p.parent())
                .and_then(|dir| crate::tfq5::PwV5Tables::load(dir).ok())
                .map(|t| Arc::new(t.lut_f32));
            if let Some(lut_f32) = lut_opt {
                match MappedCpuColdBuf::alloc(dev) {
                    Ok(buf) => Some((Arc::new(buf), cold_cpu_policy, lut_f32)),
                    Err(e) => {
                        crate::reprintln!("[moe-tier] warning: MappedCpuColdBuf alloc failed ({e:#}); cold-cpu disabled");
                        cold_cpu_policy.enabled = false;
                        cold_cpu_policy.disabled_reason = "alloc-failed";
                        None
                    }
                }
            } else {
                cold_cpu_policy.enabled = false;
                cold_cpu_policy.disabled_reason = "no-pwv5-lut";
                None
            }
        } else {
            if cold_cpu_policy.enabled {
                cold_cpu_policy.enabled = false;
                cold_cpu_policy.disabled_reason = "unsupported-layout";
            }
            None
        };

        // 5. Spawn mapped GPU doorbell + lookahead prefetch + optional discrete CPU cold worker.
        let lookahead_auto_gate = matches!(opts.lookahead, super::lookahead::ExpertLookaheadMode::Auto);
        let doorbell = DoorbellWorker::spawn(
            Arc::clone(dev),
            Arc::clone(&extents),
            runtime_qos,
            Arc::clone(&l1_slab),
            l1_cache,
            gpu_synced_slot,
            Arc::clone(&l2_slab),
            experts_per_layer,
            opts.verify_xxh64,
            lookahead_auto_gate,
            measured_pcie_h2d_gbs,
            pager_host_sink,
            cpu_cold_init,
        )?;

        let lookahead_enabled = opts.lookahead.is_enabled() && plan.topology.uses_doorbell();
        let spec_gov = OffloadSpecGovernor::new(
            opts.spec_gov,
            plan.topology,
            calibrated_prof,
            num_layers,
            experts_per_layer,
            top_k,
            slot_stride_bytes,
            initial_l1_hit_prior,
        );
        let pager_desc = match &async_pager {
            Some(p) => {
                let st = p.stats();
                format!(
                    " | paged-experts=on(pin={},dyn={})",
                    st.pinned_slots, st.dynamic_slots
                )
            }
            None => String::new(),
        };

        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let pcie_desc = if !is_uma {
            format!(" | pcie_h2d={measured_pcie_h2d_gbs:.1} GB/s")
        } else {
            String::new()
        };
        let io_desc = calibrated_prof
            .map(|p| {
                format!(
                    "{}, {:.2} GB/s seq, p99={:.0} us{pcie_desc}",
                    p.tier_label, p.seq_gbs, p.rand_p99_us
                )
            })
            .unwrap_or_else(|| "n/a".to_string());
        let e0_disp = extents.layers[0].ep_e0;
        let ep_desc = if file_ep_range.is_some() || global_e0_override.is_some() {
            format!(" | ep=[{e0_disp}..{})/{}", e0_disp + experts_per_layer, extents.layers[0].total_file_experts)
        } else {
            String::new()
        };
        let split_desc = if split_enabled { " | split=on" } else { "" };
        let cold_cpu_desc = if cold_cpu_policy.enabled {
            format!(
                " | cold-cpu={}({}t,live)",
                cold_cpu_policy.isa.label(),
                cold_cpu_policy.workers
            )
        } else {
            String::new()
        };
        println!(
            "  [moe-tier] active ({}){} | L1={:.2} GiB ({}/{} experts, {}, prewarmed {}{}) | \
             L2={:.2} GiB | Tideway={}x ({:.2} GiB) | lookahead={} | spec-gov={}{}{}{} | IO=[{}] | boot {:.2}s",
            plan.topology.label(),
            ep_desc,
            gib(l1_slab.total_bytes()),
            prewarm_count.max(plan.l1_slots),
            total_keys,
            if l1_slab.is_vmm() { "VMM-2MiB" } else { "cudaMalloc" },
            prewarm_count,
            if has_profile { " hot-profile" } else { " rr" },
            gib(l2_slab.lock().unwrap().total_bytes()),
            prefill.num_vram_bufs(),
            gib(prefill.vram_bytes()),
            if lookahead_enabled { "on" } else { "off" },
            if spec_gov.is_enabled() { "on" } else { "off" },
            split_desc,
            cold_cpu_desc,
            pager_desc,
            io_desc,
            t0.elapsed().as_secs_f32(),
        );

        let mgr = Arc::new(Self {
            plan,
            io_profile: calibrated_prof,
            lookahead_enabled,
            split_enabled,
            cold_cpu_policy,
            l1_slab,
            l2_slab,
            doorbell,
            async_pager,
            prefill,
            spec_gov,
        });
        Ok(Some((mgr, metas)))
    }

    #[inline]
    pub fn topology(&self) -> TierTopology {
        self.plan.topology
    }

    #[inline]
    pub fn plan(&self) -> TierPlan {
        self.plan
    }

    #[inline]
    pub fn io_profile(&self) -> Option<DeviceIoProfile> {
        self.io_profile
    }

    #[inline]
    pub fn uses_doorbell(&self) -> bool {
        self.plan.topology.uses_doorbell()
    }

    #[inline]
    pub fn lookahead_enabled(&self) -> bool {
        self.lookahead_enabled && self.uses_doorbell()
    }

    /// Resolved discrete-only `x86_64` AVX-512/AVX2 cold-expert CPU co-execution policy
    /// (hard-disabled on integrated UMA).
    #[inline]
    pub fn cold_cpu_policy(&self) -> ColdExpertCpuPolicy {
        self.cold_cpu_policy
    }

    /// True when `MoEpic` vertical expert split (`gate+up` H2D before `ack_seq`, `down` H2D
    /// overlapped with GPU `W13 + SwiGLU` before `down_ack_seq`) is enabled.
    #[inline]
    pub fn split_enabled(&self) -> bool {
        self.split_enabled
    }

    /// Encoded `layer_id` argument for `*_tfq5_tier_doorbell` kernels that support `*_tier_down_wait`.
    #[inline]
    pub fn doorbell_layer_arg(&self, tier_pos: usize) -> u32 {
        let base = tier_pos as u32;
        if self.split_enabled {
            base | TIER_LAYER_FLAG_SPLIT_DOWN
        } else {
            base
        }
    }

    /// Encoded `layer_id` argument for `*_tfq5_tier_doorbell_cpu` kernels (sets `TIER_LAYER_FLAG_CPU_COLD`
    /// alongside optional `TIER_LAYER_FLAG_SPLIT_DOWN`).
    #[inline]
    pub fn doorbell_layer_arg_cpu(&self, tier_pos: usize) -> u32 {
        self.doorbell_layer_arg(tier_pos) | TIER_LAYER_FLAG_CPU_COLD
    }

    /// Mapped device pointer of [`MappedCpuColdBuf`] (`0` when disabled or on integrated UMA).
    #[inline]
    pub fn cpu_cold_dev_ptr(&self) -> u64 {
        self.doorbell.cpu_cold_dev_ptr()
    }

    /// Total `u32` words of `L1VramSlab` when `DiscreteSplitUva` is active (`0` on doorbell topologies),
    /// enabling `tfq5_tier_doorbell_cpu_b` to identify live cold UVA misses (`up_word_offs >= split_l1_words`)
    /// and fast-exit in `< 0.3 us` without ringing the doorbell when `u_cold <= 1`.
    #[inline]
    pub fn split_uva_l1_words(&self) -> u64 {
        if matches!(self.plan.topology, TierTopology::DiscreteSplitUva) {
            self.l1_slab.total_bytes() / 4
        } else {
            0
        }
    }

    #[inline]
    pub fn spec_gov(&self) -> &OffloadSpecGovernor {
        &self.spec_gov
    }

    #[inline]
    fn merged_hit_counters(&self) -> DoorbellStats {
        let mut db = self.doorbell.counters();
        if let Some(p) = &self.async_pager {
            let ps = p.stats();
            db.l1_hits = db.l1_hits.saturating_add(ps.l1_hits);
            db.l1_misses = db.l1_misses.saturating_add(ps.uva_misses);
        }
        db
    }

    /// Record a completed speculative verification round (works identically at `T > 0` and `T == 0`).
    #[inline]
    pub fn observe_spec_round(&self, accepted: usize, drafted: usize) {
        self.spec_gov
            .observe_round(accepted, drafted, self.merged_hit_counters());
    }

    /// Extra per-active-expert cost (ms, summed across all MoE layers) for `DWarp-v2` / `BudgetSpec`.
    #[inline]
    pub fn extra_ms_per_active_expert(&self) -> f32 {
        self.spec_gov
            .extra_ms_per_active_expert(self.merged_hit_counters())
    }

    /// Recommend optimal speculative draft depth `K* in 0..=max_k` for `active_lanes` (`1..=32`).
    #[inline]
    pub fn recommend_spec_depth(
        &self,
        active_lanes: usize,
        max_k: usize,
        fixed_step_ms: f64,
        draft_per_tok_ms: f64,
        resident_ms_per_exp_all_layers: f64,
    ) -> usize {
        self.spec_gov.recommend_depth(
            active_lanes,
            max_k,
            fixed_step_ms,
            draft_per_tok_ms,
            resident_ms_per_exp_all_layers,
        )
    }

    /// Single contiguous L1 VRAM slab base pointer shared by every tiered MoE layer during decode
    /// and speculative verify.
    #[inline]
    pub fn l1_base_ptr(&self) -> u64 {
        self.l1_slab.base_ptr()
    }

    /// Mapped device pointer of `TierDoorbell` passed to doorbell and lookahead prefetch kernels.
    #[inline]
    pub fn doorbell_dev_ptr(&self) -> u64 {
        self.doorbell.dev_ptr()
    }

    /// Bind uploaded device addresses of `{gt,up,dn}_word_offs` for `tier_pos` so the Two-Zone
    /// `AsyncExpertPager` can promote topic-hot experts into Zone 2 in the background.
    #[inline]
    pub fn bind_layer_word_offs(&self, tier_pos: usize, gt_dev: u64, up_dev: u64, dn_dev: u64) {
        if let Some(p) = &self.async_pager {
            p.bind_layer_word_offs(tier_pos, gt_dev, up_dev, dn_dev);
        }
    }

    /// Returns `(ring_dev_ptr, l1_total_words, slot_stride_words, pinned_slots, layer_meta_packed)`
    /// when Two-Zone Async Paged Experts is active on `tier_pos`.
    #[inline]
    pub fn paged_observe_args(
        &self,
        tier_pos: usize,
        e_local: usize,
    ) -> Option<(u64, u64, u32, u32, u32)> {
        self.async_pager
            .as_ref()
            .map(|p| p.observe_launch_args(tier_pos, e_local))
    }

    pub fn async_pager_stats(&self) -> Option<AsyncPagerStats> {
        self.async_pager.as_ref().map(|p| p.stats())
    }

    /// Launch the `< 0.6 us` non-blocking Two-Zone Async Paged Experts GPU observer directly onto
    /// `stream` when `AsyncExpertPager` is active (`no-op` otherwise; 100% CUDA-graph-capturable).
    #[inline]
    pub fn launch_paged_observe_on_stream(
        &self,
        stream: cu::CUstream,
        tier_pos: usize,
        e_local: usize,
        tile_experts_dev: u64,
        total_tiles_dev: u64,
        up_word_offs_dev: u64,
    ) -> Result<()> {
        if let Some(p) = &self.async_pager {
            p.launch_observe_on_stream(
                stream,
                tier_pos,
                e_local,
                tile_experts_dev,
                total_tiles_dev,
                up_word_offs_dev,
            )?;
        }
        Ok(())
    }

    /// Eager-mode doorbell drain invariant (never synchronizes during CUDA graph capture or replay):
    /// when `compute_stream` is NOT actively capturing a CUDA graph, synchronize it right after
    /// enqueuing a `*_tfq5_tier_doorbell` kernel so subsequent layers cannot fill CUDA's pushbuffer
    /// or call `cuMemAlloc` while holding `libcuda`'s submit lock (which would otherwise block the
    /// background `moe-tier-db` thread's `cuMemcpyHtoDAsync` on `s_h2d`).
    #[inline]
    pub fn drain_if_eager(&self, compute_stream: cu::CUstream) -> Result<()> {
        let mut cap_status = cu::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        let is_cap = unsafe { cu::cuStreamIsCapturing(compute_stream, &mut cap_status) }
            == cu::CUresult::CUDA_SUCCESS
            && cap_status != cu::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        if !is_cap {
            let r = unsafe { cu::cuStreamSynchronize(compute_stream) };
            ensure!(
                r == cu::CUresult::CUDA_SUCCESS,
                "moe_tier doorbell eager sync failed: {r:?}"
            );
        }
        Ok(())
    }

    /// Acquire a whole-layer VRAM staging buffer for wide prefill, bypassing the L1 decode hot
    /// cache and overlapping layer `L+1` streaming.
    #[inline]
    pub fn acquire_prefill_layer(
        &self,
        tier_pos: usize,
        compute_stream: cu::CUstream,
    ) -> Result<PrefillLayerGrant> {
        self.prefill.acquire_layer(tier_pos, compute_stream)
    }

    /// Mark wide prefill kernels for `vram_buf_slot` enqueued on `compute_stream`.
    #[inline]
    pub fn release_prefill_layer(
        &self,
        vram_buf_slot: usize,
        compute_stream: cu::CUstream,
    ) -> Result<()> {
        self.prefill.release_layer(vram_buf_slot, compute_stream)
    }

    /// Check whether the background doorbell worker hit any fatal storage/CUDA error.
    #[inline]
    pub fn check_health(&self) -> Result<()> {
        if let Some(err) = self.doorbell.last_error() {
            anyhow::bail!("moe_tier doorbell worker error: {err}");
        }
        Ok(())
    }

    pub fn stats(&self) -> MoeTierStatsSnapshot {
        let db = self.merged_hit_counters();
        MoeTierStatsSnapshot {
            topology: self.plan.topology,
            l1_slots: self.plan.l1_slots,
            l1_bytes: self.l1_slab.total_bytes(),
            l2_bytes: self.l2_slab.lock().unwrap().total_bytes(),
            prefill_vram_bytes: self.prefill.vram_bytes(),
            lookahead_enabled: self.lookahead_enabled,
            doorbell: db,
            l1_cache: self.doorbell.l1_stats(),
            prefill: self.prefill.stats(),
            spec_gov: self.spec_gov.snapshot(db),
        }
    }
}

impl Drop for MoeTierManager {
    fn drop(&mut self) {
        if let Some(ps) = self.async_pager_stats() {
            let p_tot = ps.l1_hits + ps.uva_misses;
            if p_tot > 0 || ps.promotions > 0 {
                let p_pct = if p_tot > 0 {
                    100.0 * (ps.l1_hits as f64) / (p_tot as f64)
                } else {
                    0.0
                };
                eprintln!(
                    "  [moe-tier] paged-experts summary | L1 hit={:.1}% ({}/{}) | promotions={} ({:.2} GiB async H2D, pin={}, dyn={})",
                    p_pct,
                    ps.l1_hits,
                    p_tot,
                    ps.promotions,
                    ps.bytes_paged as f64 / (1u64 << 30) as f64,
                    ps.pinned_slots,
                    ps.dynamic_slots,
                );
            }
        }
        let s = self.stats();
        let tot = s.doorbell.l1_hits + s.doorbell.l1_misses;
        if tot > 0 || s.prefill.layers_streamed > 0 {
            let hit_pct = if tot > 0 {
                100.0 * (s.doorbell.l1_hits as f64) / (tot as f64)
            } else {
                0.0
            };
            let avg_us = if s.doorbell.doorbell_calls > 0 {
                (s.doorbell.total_service_ns as f64) / (s.doorbell.doorbell_calls as f64) / 1e3
            } else {
                0.0
            };
            let pf_tot = s.doorbell.lookahead_hits + s.doorbell.lookahead_misses;
            let pf_desc = if pf_tot > 0 {
                let pf_pct = 100.0 * (s.doorbell.lookahead_hits as f64) / (pf_tot as f64);
                format!(
                    " | lookahead={:.1}% ({}/{}, hidden={}, joined={}, sub={})",
                    pf_pct,
                    s.doorbell.lookahead_hits,
                    pf_tot,
                    s.doorbell.lookahead_fully_hidden,
                    s.doorbell.lookahead_inflight_joined,
                    s.doorbell.lookahead_submitted,
                )
            } else {
                String::new()
            };
            let cpu_desc = if s.doorbell.cpu_cold_experts > 0 {
                let avg_c_us = (s.doorbell.cpu_cold_ns as f64)
                    / (s.doorbell.cpu_cold_calls.max(1) as f64)
                    / 1e3;
                format!(
                    " | cpu-cold={} exp ({} calls, avg {:.0} us)",
                    s.doorbell.cpu_cold_experts, s.doorbell.cpu_cold_calls, avg_c_us
                )
            } else {
                String::new()
            };
            eprintln!(
                "  [moe-tier] summary ({}) | calls={} (all-hit={}) | L1 hit={:.1}% ({}/{}) | \
                 L2 hits={} | L3 reads={} ({:.2} GB) | evict={} ghost={} | avg_db={:.1} us{}{} | \
                 Tideway={} layers ({} lookahead hits, {:.2} GB NVMe)",
                s.topology.label(),
                s.doorbell.doorbell_calls,
                s.doorbell.all_hit_calls,
                hit_pct,
                s.doorbell.l1_hits,
                tot,
                s.doorbell.l2_hits,
                s.doorbell.l3_nvme_reads,
                s.doorbell.l3_nvme_bytes as f64 / 1e9,
                s.doorbell.evictions,
                s.doorbell.ghost_promotions,
                avg_us,
                pf_desc,
                cpu_desc,
                s.prefill.layers_streamed,
                s.prefill.lookahead_hits,
                s.prefill.bytes_nvme as f64 / 1e9,
            );
        }
    }
}

/// Extract per-layer pinned `scales`, `su`, `sv`, and `rx2` metadata in the EXACT flat layout
/// expected by `GpuTfq5Moe`, `Tfq5ExpertsDev`, and `D41Tfq5Layer`.
fn extract_all_layer_metas(
    extents: &Tfp5ExpertExtentTable,
    hidden: usize,
    moe_ni: usize,
) -> Result<Vec<MoeTierLayerMeta>> {
    ensure!(hidden % 128 == 0 && (moe_ni == 0 || moe_ni % 128 == 0));
    let nbc = hidden / 128;
    let mut out = Vec::with_capacity(extents.layers.len());

    for (tier_pos, layer) in extents.layers.iter().enumerate() {
        let e_local = layer.num_experts;
        let layer_moe_ni = if moe_ni == 0 {
            layer.experts.first().map_or(0, |ex| ex.mats[0].r as usize)
        } else {
            moe_ni
        };
        ensure!(
            layer_moe_ni > 0 && layer_moe_ni % 128 == 0,
            "moe_tier L{}: invalid layer moe_ni={layer_moe_ni}",
            layer.layer_idx
        );
        let nbr = layer_moe_ni / 128;
        let n_sc = nbr * nbc;
        let is_updown2 = layer.layout == ExpertMatrixLayout::UpDown2;
        let mut gt_rx2 = Vec::with_capacity(if is_updown2 { 0 } else { e_local });
        let mut up_rx2 = Vec::with_capacity(e_local);
        let mut dn_rx2 = Vec::with_capacity(e_local);
        let mut gt_sc = Vec::with_capacity(if is_updown2 { 0 } else { e_local * n_sc });
        let mut up_sc = Vec::with_capacity(e_local * n_sc);
        let mut dn_sc = Vec::with_capacity(e_local * n_sc);
        let mut gt_su = Vec::with_capacity(if is_updown2 { 0 } else { e_local * hidden });
        let mut gt_sv = Vec::with_capacity(if is_updown2 { 0 } else { e_local * layer_moe_ni });
        let mut up_su = Vec::with_capacity(e_local * hidden);
        let mut up_sv = Vec::with_capacity(e_local * layer_moe_ni);
        let mut dn_su = Vec::with_capacity(e_local * layer_moe_ni);
        let mut dn_sv = Vec::with_capacity(e_local * hidden);
        let mut bpw_sum = 0u64;

        for (e, ext) in layer.experts.iter().enumerate() {
            if is_updown2 {
                let mu = ext.mats[0];
                let md = ext.mats[1];
                ensure!(
                    mu.r as usize == layer_moe_ni
                        && mu.c as usize == hidden
                        && md.r as usize == hidden
                        && md.c as usize == layer_moe_ni,
                    "moe_tier L{} E{e}: UpDown2 shape mismatch (expected H={hidden}, I={layer_moe_ni}, got up=({},{}) dn=({},{}))",
                    layer.layer_idx, mu.r, mu.c, md.r, md.c
                );
                ensure!(
                    mu.buf_byte_off % 4 == 0 && md.buf_byte_off % 4 == 0,
                    "moe_tier L{} E{e}: unaligned UpDown2 matrix buf_byte_off",
                    layer.layer_idx
                );
                up_rx2.push(mu.rate_x2);
                dn_rx2.push(md.rate_x2);
                bpw_sum += mu.rate_x2 as u64 + md.rate_x2 as u64;

                let sc_u0 = mu.sc_off as usize;
                let sc_d0 = md.sc_off as usize;
                up_sc.extend_from_slice(&layer.scales[sc_u0..sc_u0 + n_sc]);
                dn_sc.extend_from_slice(&layer.scales[sc_d0..sc_d0 + n_sc]);

                let usu = mu.su_off as usize;
                let usv = mu.sv_off as usize;
                let dsu = md.su_off as usize;
                let dsv = md.sv_off as usize;
                up_su.extend_from_slice(&layer.su_sv[usu..usu + hidden]);
                up_sv.extend_from_slice(&layer.su_sv[usv..usv + layer_moe_ni]);
                dn_su.extend_from_slice(&layer.su_sv[dsu..dsu + layer_moe_ni]);
                dn_sv.extend_from_slice(&layer.su_sv[dsv..dsv + hidden]);
            } else {
                let mg = ext.mats[0];
                let mu = ext.mats[1];
                let md = ext.mats[2];
                ensure!(
                    mg.r as usize == layer_moe_ni
                        && mg.c as usize == hidden
                        && mu.r as usize == layer_moe_ni
                        && mu.c as usize == hidden
                        && md.r as usize == hidden
                        && md.c as usize == layer_moe_ni,
                    "moe_tier L{} E{e}: shape mismatch (expected H={hidden}, I={layer_moe_ni}, got gt=({},{}) dn=({},{}))",
                    layer.layer_idx, mg.r, mg.c, md.r, md.c
                );
                ensure!(
                    mg.buf_byte_off % 4 == 0 && mu.buf_byte_off % 4 == 0 && md.buf_byte_off % 4 == 0,
                    "moe_tier L{} E{e}: unaligned matrix buf_byte_off",
                    layer.layer_idx
                );

                gt_rx2.push(mg.rate_x2);
                up_rx2.push(mu.rate_x2);
                dn_rx2.push(md.rate_x2);
                bpw_sum += mg.rate_x2 as u64 + mu.rate_x2 as u64 + md.rate_x2 as u64;

                let sc_g0 = mg.sc_off as usize;
                let sc_u0 = mu.sc_off as usize;
                let sc_d0 = md.sc_off as usize;
                gt_sc.extend_from_slice(&layer.scales[sc_g0..sc_g0 + n_sc]);
                up_sc.extend_from_slice(&layer.scales[sc_u0..sc_u0 + n_sc]);
                dn_sc.extend_from_slice(&layer.scales[sc_d0..sc_d0 + n_sc]);

                let gsu = mg.su_off as usize;
                let gsv = mg.sv_off as usize;
                let usu = mu.su_off as usize;
                let usv = mu.sv_off as usize;
                let dsu = md.su_off as usize;
                let dsv = md.sv_off as usize;
                gt_su.extend_from_slice(&layer.su_sv[gsu..gsu + hidden]);
                gt_sv.extend_from_slice(&layer.su_sv[gsv..gsv + layer_moe_ni]);
                up_su.extend_from_slice(&layer.su_sv[usu..usu + hidden]);
                up_sv.extend_from_slice(&layer.su_sv[usv..usv + layer_moe_ni]);
                dn_su.extend_from_slice(&layer.su_sv[dsu..dsu + layer_moe_ni]);
                dn_sv.extend_from_slice(&layer.su_sv[dsv..dsv + hidden]);
            }
        }

        let avg_bpw = if e_local > 0 {
            let denom = if is_updown2 { 4.0 } else { 6.0 };
            bpw_sum as f32 / (denom * e_local as f32)
        } else {
            0.0
        };

        out.push(MoeTierLayerMeta {
            layer_idx: layer.layer_idx,
            tier_pos,
            layout: layer.layout,
            e_local,
            ep_e0: layer.ep_e0,
            hidden,
            moe_ni: layer_moe_ni,
            gt_rx2,
            up_rx2,
            dn_rx2,
            gt_word_offs: if is_updown2 { Vec::new() } else { vec![0u64; e_local] },
            up_word_offs: vec![0u64; e_local],
            dn_word_offs: vec![0u64; e_local],
            gt_sc,
            up_sc,
            dn_sc,
            gt_su,
            gt_sv,
            up_su,
            up_sv,
            dn_su,
            dn_sv,
            avg_bpw,
        });
    }
    Ok(out)
}

/// Populate static [`TierTopology::DiscreteSplitUva`] at boot:
/// - Ranks all `(tier_pos, expert)` pairs globally by [`RoutingProfile`] (or round-robin fallback).
/// - Streams each layer's `.tffp5` file ONCE sequentially at full NVMe bandwidth, uploading hot
///   experts directly into `L1VramSlab` and copying ONLY the remaining cold experts contiguously
///   into mapped UVA Host DDR (`MappedHostBuf`), then evicting `.tffp5` OS page cache so 0 B of
///   file cache duplicates Host RAM!
/// - Writes permanent, immutable `{gt,up,dn}_word_offs[e]` for BOTH hot (L1) and cold (UVA) experts.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn load_split_uva_boot(
    dev: &Arc<CudaDevice>,
    extents: &Tfp5ExpertExtentTable,
    layer_paths: &[(usize, PathBuf)],
    qos: &DualQosEngine,
    l1_slab: &L1VramSlab,
    l1_cache: &mut S3FifoCache,
    metas: &mut [MoeTierLayerMeta],
    experts_per_layer: usize,
    profile: Option<&RoutingProfile>,
    avail_host_for_l2: u64,
) -> Result<(
    Vec<SplitColdLayer>,
    usize,
    Vec<u32>,
    f64,
    Option<AsyncPagerInit>,
)> {
    let num_layers = extents.layers.len();
    let total_keys = num_layers * experts_per_layer;
    let l1_total_bytes = l1_slab.total_bytes() as usize;
    let stride_b = l1_slab.slot_stride_bytes() as u64;
    let mut total_moe_aligned_b = 0u64;
    let mut min_expert_aligned_b = usize::MAX;
    for l in &extents.layers {
        for ext in &l.experts {
            let al = ext.aligned_len as usize;
            total_moe_aligned_b += al as u64;
            min_expert_aligned_b = min_expert_aligned_b.min(al);
        }
    }
    if min_expert_aligned_b == usize::MAX {
        min_expert_aligned_b = DIRECT_ALIGN;
    }
    let has_cold_spill = total_moe_aligned_b > (l1_total_bytes as u64);
    let base_cold_est_b = total_moe_aligned_b.saturating_sub(l1_total_bytes as u64);
    // Leave 64 MiB alignment margin in Host RAM estimation when sizing Zone-2 backing slots.
    let host_margin_b = 64u64 << 20;
    let extra_host_slots = (avail_host_for_l2
        .saturating_sub(base_cold_est_b)
        .saturating_sub(host_margin_b)
        / stride_b.max(1)) as usize;
    let dynamic_slots = if has_cold_spill && l1_slab.num_slots() >= 256 {
        let want_dyn = (l1_slab.num_slots() / 4).clamp(64, 2048);
        let eff = want_dyn.min(extra_host_slots).min(PAGED_MAX_SLOTS);
        if eff >= 64 { eff } else { 0 }
    } else {
        0
    };
    let mut gpu_synced_slot = vec![NOT_SYNCED_SLOT; total_keys];

    let ranked = if let Some(prof) = profile {
        let layer_ids: Vec<usize> = extents.layers.iter().map(|l| l.layer_idx).collect();
        let ep_e0 = extents.layers.first().map_or(0, |l| l.ep_e0);
        prof.ranked_hot_experts_ep_range(&layer_ids, experts_per_layer, ep_e0)
    } else {
        let mut v = Vec::with_capacity(total_keys);
        for e in 0..experts_per_layer {
            for li in 0..num_layers {
                v.push((li, e));
            }
        }
        v
    };

    // Physical layout inside `L1VramSlab`:
    // - Zone 2 (`0 .. dynamic_slots * slot_stride_bytes`): fixed-stride dynamic paging slots
    //   `phys_slot in 0 .. dynamic_slots`, prewarmed at boot AND backed in `SplitColdLayer.buf`.
    // - Zone 1 (`dynamic_slots * slot_stride_bytes .. l1_total_bytes`): variable-rate tightly
    //   byte-packed pinned hot-core experts (`0` internal rate-padding waste on variable-rate packs!).
    let mut zone1_cursor = dynamic_slots * l1_slab.slot_stride_bytes();
    let mut pinned_l1_byte_offs: Vec<Vec<Option<u64>>> =
        vec![vec![None; experts_per_layer]; num_layers];
    let mut zone2_l1_slots: Vec<Vec<Option<usize>>> =
        vec![vec![None; experts_per_layer]; num_layers];
    let mut zone2_initial_keys: Vec<u32> = Vec::with_capacity(dynamic_slots);
    let mut pinned_count = 0usize;
    let mut warmed = 0usize;

    for &(li, e) in &ranked {
        let len = align_up_usize(extents.layers[li].experts[e].aligned_len as usize, 256);
        let key = (li * experts_per_layer + e) as ExpertKey;
        if zone1_cursor + len <= l1_total_bytes {
            pinned_l1_byte_offs[li][e] = Some(zone1_cursor as u64);
            zone1_cursor += len;
            pinned_count += 1;
            warmed += 1;
        } else if zone2_initial_keys.len() < dynamic_slots {
            let z2_slot = zone2_initial_keys.len();
            zone2_l1_slots[li][e] = Some(z2_slot);
            zone2_initial_keys.push(key);
            if let Some(s) = l1_cache.prewarm_unpinned(key) {
                gpu_synced_slot[key as usize] = s as u32;
            }
            warmed += 1;
        } else if l1_total_bytes.saturating_sub(zone1_cursor) < min_expert_aligned_b {
            break;
        }
    }

    let hot_mass = if let Some(prof) = profile {
        let layer_ids: Vec<usize> = extents.layers.iter().map(|l| l.layer_idx).collect();
        let ep_e0 = extents.layers.first().map_or(0, |l| l.ep_e0);
        prof.ranked_hot_experts_with_mass(&layer_ids, experts_per_layer, ep_e0, warmed)
            .1
    } else {
        (warmed as f64) / (total_keys.max(1) as f64)
    };

    // Stream one layer at a time via Ring B bulk read into a single reusable host staging buffer,
    // dispatching hot experts asynchronously to `L1VramSlab` on `s_h2d` while packing non-Zone-1
    // experts contiguously into that layer's `MappedHostBuf` (`0` duplicate file cache, fast boot!).
    let mut max_span = DIRECT_ALIGN;
    let mut spans = Vec::with_capacity(num_layers);
    for li in 0..num_layers {
        let (off, len) = compute_layer_span(extents, li)?;
        max_span = max_span.max(len);
        spans.push((off, len));
    }
    let mut stage = PinnedHostBuf::alloc(dev, max_span, true)?;
    let s_h2d = H2dStream::new(dev)?;
    let l1_base = l1_slab.base_ptr();
    let mut split_layers = Vec::with_capacity(num_layers);
    let mut pager_entries: Vec<Option<PagedColdEntry>> = if dynamic_slots > 0 {
        vec![None; total_keys]
    } else {
        Vec::new()
    };

    for li in 0..num_layers {
        let (span_off, span_len) = spans[li];
        let layer_ext = &extents.layers[li];
        unsafe {
            qos.submit_bulk_raw(layer_ext.file_idx, span_off, span_len, stage.as_mut_ptr())?
        }
        .wait()?;

        // Compute exact packed cold+Zone2 byte size for layer `li` (every non-Zone-1 expert gets UVA backing).
        let mut cold_total = 0usize;
        let mut cold_offs = vec![None; experts_per_layer];
        for (e, ext) in layer_ext.experts.iter().enumerate() {
            if pinned_l1_byte_offs[li][e].is_none() {
                cold_offs[e] = Some(cold_total);
                cold_total += align_up_usize(ext.aligned_len as usize, 256);
            }
        }
        let mut cold_buf = if cold_total > 0 {
            Some(MappedHostBuf::alloc(dev, cold_total)?)
        } else {
            None
        };
        let cold_dev_base = cold_buf.as_ref().map_or(0, |b| b.dev_ptr());

        let stage_slice = stage.as_slice();
        for (e, ext) in layer_ext.experts.iter().enumerate() {
            let rel_off = (ext.aligned_off - span_off) as usize;
            let len = ext.aligned_len as usize;
            let src_bytes = &stage_slice[rel_off..rel_off + len];

            // Copy every non-Zone-1 expert into `cold_buf` so both cold-tail AND dynamic Zone-2
            // experts have a permanent, immutable fallback UVA pointer (and TidewayPrefillPipe backing).
            let mut uva_triple = (0u64, 0u64, 0u64);
            if let Some(c_off) = cold_offs[e] {
                let cb = cold_buf.as_mut().unwrap();
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src_bytes.as_ptr(),
                        cb.as_mut_ptr().add(c_off),
                        len,
                    );
                }
                let exp_dev = cold_dev_base + (c_off as u64);
                if ext.n_mats == 2 {
                    uva_triple = (
                        0,
                        uva_word_off(l1_base, exp_dev + ext.mats[0].buf_byte_off as u64),
                        uva_word_off(l1_base, exp_dev + ext.mats[1].buf_byte_off as u64),
                    );
                } else {
                    uva_triple = (
                        uva_word_off(l1_base, exp_dev + ext.mats[0].buf_byte_off as u64),
                        uva_word_off(l1_base, exp_dev + ext.mats[1].buf_byte_off as u64),
                        uva_word_off(l1_base, exp_dev + ext.mats[2].buf_byte_off as u64),
                    );
                }
                if dynamic_slots > 0 {
                    let key = li * experts_per_layer + e;
                    pager_entries[key] = Some(PagedColdEntry {
                        uva_gt: uva_triple.0,
                        uva_up: uva_triple.1,
                        uva_dn: uva_triple.2,
                        mat_byte_offs: [
                            ext.mats[0].buf_byte_off,
                            ext.mats[1].buf_byte_off,
                            if ext.n_mats >= 3 { ext.mats[2].buf_byte_off } else { 0 },
                        ],
                        n_mats: ext.n_mats,
                        cold_off: c_off,
                        aligned_len: len,
                    });
                }
            }

            if let Some(l1_byte_off) = pinned_l1_byte_offs[li][e] {
                unsafe {
                    s_h2d.htod_async(
                        l1_slab.byte_off_dev_ptr(l1_byte_off),
                        src_bytes.as_ptr(),
                        len,
                    )?;
                }
                if ext.n_mats == 2 {
                    metas[li].up_word_offs[e] =
                        l1_slab.byte_off_word_off(l1_byte_off, ext.mats[0].buf_byte_off);
                    metas[li].dn_word_offs[e] =
                        l1_slab.byte_off_word_off(l1_byte_off, ext.mats[1].buf_byte_off);
                } else {
                    metas[li].gt_word_offs[e] =
                        l1_slab.byte_off_word_off(l1_byte_off, ext.mats[0].buf_byte_off);
                    metas[li].up_word_offs[e] =
                        l1_slab.byte_off_word_off(l1_byte_off, ext.mats[1].buf_byte_off);
                    metas[li].dn_word_offs[e] =
                        l1_slab.byte_off_word_off(l1_byte_off, ext.mats[2].buf_byte_off);
                }
            } else if let Some(slot) = zone2_l1_slots[li][e] {
                unsafe {
                    s_h2d.htod_async(l1_slab.slot_dev_ptr(slot), src_bytes.as_ptr(), len)?;
                }
                if ext.n_mats == 2 {
                    metas[li].up_word_offs[e] = l1_slab.slot_word_off(slot, ext.mats[0].buf_byte_off);
                    metas[li].dn_word_offs[e] = l1_slab.slot_word_off(slot, ext.mats[1].buf_byte_off);
                } else {
                    metas[li].gt_word_offs[e] = l1_slab.slot_word_off(slot, ext.mats[0].buf_byte_off);
                    metas[li].up_word_offs[e] = l1_slab.slot_word_off(slot, ext.mats[1].buf_byte_off);
                    metas[li].dn_word_offs[e] = l1_slab.slot_word_off(slot, ext.mats[2].buf_byte_off);
                }
            } else {
                if ext.n_mats == 2 {
                    metas[li].up_word_offs[e] = uva_triple.1;
                    metas[li].dn_word_offs[e] = uva_triple.2;
                } else {
                    metas[li].gt_word_offs[e] = uva_triple.0;
                    metas[li].up_word_offs[e] = uva_triple.1;
                    metas[li].dn_word_offs[e] = uva_triple.2;
                }
            }
        }
        // Wait for `s_h2d` before overwriting `stage` with layer `li + 1`!
        s_h2d.synchronize()?;
        if let Some((_, p)) = layer_paths.get(li) {
            if let Ok(f) = std::fs::File::open(p) {
                crate::cluster::evict_file_cache(&f, 0, 0);
            }
        }
        split_layers.push(SplitColdLayer {
            buf: cold_buf,
            expert_l1_byte_offs: std::mem::take(&mut pinned_l1_byte_offs[li]),
            expert_cold_offs: cold_offs,
        });
    }

    let eff_dyn = zone2_initial_keys.len();
    let pager_init = if eff_dyn >= 64 {
        Some(AsyncPagerInit {
            num_layers,
            experts_per_layer,
            pinned_count,
            dynamic_slots: eff_dyn,
            zone2_initial_keys,
            entries: pager_entries,
        })
    } else {
        None
    };

    Ok((split_layers, warmed, gpu_synced_slot, hot_mass, pager_init))
}

/// Pre-warm L1 experts at boot in 16-wide Ring B waves (or full-speed PCIe H2D on `DiscreteFullL2`),
/// prioritizing globally hottest `(tier_pos, expert)` pairs from `expert_routing_profile.json` when
/// present so token #1 opens hot! Returns `(warmed_count, gpu_synced_slot)`.
#[allow(clippy::too_many_arguments)]
fn prewarm_l1_boot(
    dev: &Arc<CudaDevice>,
    extents: &Tfp5ExpertExtentTable,
    qos: &DualQosEngine,
    l1_slab: &L1VramSlab,
    l1_cache: &mut S3FifoCache,
    l2_slab: &Mutex<L2HostSlab>,
    metas: &mut [MoeTierLayerMeta],
    experts_per_layer: usize,
    profile: Option<&RoutingProfile>,
    io_prof: Option<DeviceIoProfile>,
) -> Result<(usize, Vec<u32>)> {
    let num_layers = extents.layers.len();
    let total_keys = num_layers * experts_per_layer;
    let mut gpu_synced_slot = vec![NOT_SYNCED_SLOT; total_keys];

    let l2_is_full = l2_slab.lock().unwrap().is_full_layers();
    let stride = l1_slab.slot_stride_bytes().max(4096);
    let fast_nvme = !crate::memwatch::is_integrated_uma()
        && io_prof.map_or(false, |p| p.seq_gbs >= 1.5);
    let max_prewarm_bytes = if fast_nvme {
        8192u64 << 20
    } else {
        PROFILE_PREWARM_MAX_NVME_BYTES
    };
    let target = if l2_is_full {
        l1_slab.num_slots().min(total_keys)
    } else if profile.is_some() {
        // Profile-guided boot pre-warm: read up to ~2.5 GiB (or 8 GiB on discrete fast NVMe) of
        // globally hottest experts in 16-wide Ring B waves so token #1 hits ~75–88% immediately!
        let by_bytes = (max_prewarm_bytes / stride as u64) as usize;
        l1_slab.num_slots().min(by_bytes.max(512)).min(total_keys)
    } else {
        l1_slab.num_slots().min(512).min(total_keys)
    };
    if target == 0 {
        return Ok((0, gpu_synced_slot));
    }

    let order: Vec<(usize, usize)> = if let Some(prof) = profile {
        let layer_ids: Vec<usize> = extents.layers.iter().map(|l| l.layer_idx).collect();
        let ep_e0 = extents.layers.first().map_or(0, |l| l.ep_e0);
        prof.ranked_hot_experts_ep_range(&layer_ids, experts_per_layer, ep_e0)
            .into_iter()
            .take(target)
            .collect()
    } else {
        let mut v = Vec::with_capacity(target);
        'rr: for e in 0..experts_per_layer {
            for li in 0..num_layers {
                if v.len() >= target {
                    break 'rr;
                }
                v.push((li, e));
            }
        }
        v
    };

    let s_h2d = H2dStream::new(dev)?;
    let mut warmed = 0usize;

    if l2_is_full {
        let l2_guard = l2_slab.lock().unwrap();
        for &(li, e) in &order {
            let key = (li * experts_per_layer + e) as ExpertKey;
            let Some(slot) = l1_cache.prewarm_unpinned(key) else {
                break;
            };
            let ext = extents.layers[li].experts[e];
            let len = ext.aligned_len as usize;
            if let Some(src) = l2_guard.full_layer_expert_ptr(li, ext.aligned_off, len) {
                unsafe {
                    s_h2d.htod_async(l1_slab.slot_dev_ptr(slot), src, len)?;
                }
            }
            if ext.n_mats == 2 {
                metas[li].up_word_offs[e] = l1_slab.slot_word_off(slot, ext.mats[0].buf_byte_off);
                metas[li].dn_word_offs[e] = l1_slab.slot_word_off(slot, ext.mats[1].buf_byte_off);
            } else {
                metas[li].gt_word_offs[e] = l1_slab.slot_word_off(slot, ext.mats[0].buf_byte_off);
                metas[li].up_word_offs[e] = l1_slab.slot_word_off(slot, ext.mats[1].buf_byte_off);
                metas[li].dn_word_offs[e] = l1_slab.slot_word_off(slot, ext.mats[2].buf_byte_off);
            }
            gpu_synced_slot[key as usize] = slot as u32;
            warmed += 1;
        }
        s_h2d.synchronize()?;
        return Ok((warmed, gpu_synced_slot));
    }

    // L3 NVMe path: pipeline 16-wide Ring B waves into pinned bounce buffers -> async H2D!
    let wave_n = PREWARM_WAVE_SLOTS.min(order.len()).max(1);
    let mut bounce_pool = Vec::with_capacity(wave_n);
    for _ in 0..wave_n {
        bounce_pool.push(PinnedHostBuf::alloc(dev, stride, true)?);
    }

    for wave in order.chunks(wave_n) {
        let mut inflight: Vec<(usize, usize, usize, usize, BulkReadHandle)> =
            Vec::with_capacity(wave.len());
        for (bi, &(li, e)) in wave.iter().enumerate() {
            let key = (li * experts_per_layer + e) as ExpertKey;
            let Some(slot) = l1_cache.prewarm_unpinned(key) else {
                break;
            };
            let ext = extents.layers[li].experts[e];
            let len = ext.aligned_len as usize;
            let h = unsafe {
                qos.submit_bulk_raw(
                    ext.file_idx,
                    ext.aligned_off,
                    len,
                    bounce_pool[bi].as_mut_ptr(),
                )?
            };
            inflight.push((bi, li, e, slot, h));
        }
        for (bi, li, e, slot, handle) in inflight {
            handle.wait()?;
            let ext = extents.layers[li].experts[e];
            let len = ext.aligned_len as usize;
            unsafe {
                s_h2d.htod_async(l1_slab.slot_dev_ptr(slot), bounce_pool[bi].as_ptr(), len)?;
            }
            let key = (li * experts_per_layer + e) as ExpertKey;
            if ext.n_mats == 2 {
                metas[li].up_word_offs[e] = l1_slab.slot_word_off(slot, ext.mats[0].buf_byte_off);
                metas[li].dn_word_offs[e] = l1_slab.slot_word_off(slot, ext.mats[1].buf_byte_off);
            } else {
                metas[li].gt_word_offs[e] = l1_slab.slot_word_off(slot, ext.mats[0].buf_byte_off);
                metas[li].up_word_offs[e] = l1_slab.slot_word_off(slot, ext.mats[1].buf_byte_off);
                metas[li].dn_word_offs[e] = l1_slab.slot_word_off(slot, ext.mats[2].buf_byte_off);
            }
            gpu_synced_slot[key as usize] = slot as u32;
            warmed += 1;
        }
        s_h2d.synchronize()?;
    }

    Ok((warmed, gpu_synced_slot))
}

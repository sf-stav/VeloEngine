//! `nemochonk::model::state` — Per-request KV cache (`PlanePool` VMM + `--kv-cache fp8|bf12|bf16|nvfp4`),
//! FP8 DSA indexer K cache, contiguous GDP rank-3 recurrent & conv1d state buffers, bundled MTP BF16 KV,
//! and prefix-cache `NemoChonkSnapshot` (`alias_fork` / `privatize_past`).

use crate::kv_vmm::planes::{KvBuf, PlanePool};
use crate::nemochonk::config::{NemoChonkConfig, NemoChonkKvDtype};
use crate::nemochonk::gpu::dp;
use crate::nemochonk::tp::shard::NemoChonkShard;
use anyhow::Result;
use cudarc::driver::{CudaDevice, CudaSlice, DevicePtr, DeviceSlice};
use std::sync::Arc;

/// Indexer K row size in bytes (`128` FP8 E4M3 + `4` F32 scale = `132 B`).
pub const NC_IDX_K_STRIDE: usize = 132;
/// MTP DSA uses exact BF16 KV (`2 * 256 * 2 = 1024 B/tok`).
pub const NC_MTP_KV_STRIDE: usize = 1024;

/// Helix 16-token stripe ownership: local KV rows populated on `rank` when `global_rows` tokens exist.
#[inline]
pub fn helix_local_rows(global_rows: usize, rank: usize, world: usize) -> usize {
    if world <= 1 {
        return global_rows;
    }
    let period = world * 16;
    let full = global_rows / period;
    let rem = global_rows - full * period;
    let extra = rem.saturating_sub(rank * 16).min(16);
    full * 16 + extra
}

/// Upper-bound local KV capacity across all ranks (`rank 0` always has the most rows).
#[inline]
pub fn helix_local_cap(max_seq: usize, world: usize) -> usize {
    helix_local_rows(max_seq, 0, world).max(1)
}

/// Add stripe-boundary headroom to global row count passed to `PlanePool::ensure` when Helix is active.
#[inline]
pub fn vmm_ensure_rows(global_rows: usize, helix_world: usize) -> usize {
    if helix_world > 1 && global_rows > 0 {
        global_rows.saturating_add(15 * helix_world)
    } else {
        global_rows
    }
}

/// Execute local KV-VMM active-lane fork (`victims` truncate -> `alias_fork` -> `ensure` -> `copy_fork_tail`),
/// rolling back `dst` aliases and partial private mappings if `ensure` or `copy_fork_tail` fails.
pub fn vmm_fork_local_on_stream(
    pool: &PlanePool,
    stream: cudarc::driver::sys::CUstream,
    src: usize,
    dst: usize,
    reuse: usize,
    want_vmm: usize,
    victims: &[usize],
) -> Result<()> {
    if !stream.is_null() {
        unsafe {
            cudarc::driver::result::stream::synchronize(stream)?;
        }
    }
    for &v in victims {
        let _ = pool.truncate(v, 0, stream)?;
    }
    // The lane's previous conversation may have been longer: give back the rest.
    let _ = pool.truncate(dst, want_vmm, stream)?;
    let plan = pool.alias_fork(src, dst, reuse, stream)?;
    if let Err(e) = pool.ensure(dst, want_vmm) {
        pool.alias_rollback(dst, &plan, stream);
        let _ = pool.truncate(dst, 0, stream);
        return Err(e);
    }
    if let Err(e) = pool.copy_fork_tail(&plan, stream) {
        pool.alias_rollback(dst, &plan, stream);
        let _ = pool.truncate(dst, 0, stream);
        return Err(e);
    }
    Ok(())
}

/// Synchronize `k` and run `vmm_fork_local_on_stream` on `k.stream()`.
pub fn vmm_fork_local(
    k: &crate::nemochonk::gpu::NemoChonkKernels,
    pool: &PlanePool,
    src: usize,
    dst: usize,
    reuse: usize,
    want_vmm: usize,
    victims: &[usize],
) -> Result<()> {
    k.sync()?;
    vmm_fork_local_on_stream(pool, k.stream(), src, dst, reuse, want_vmm, victims)
}

/// Resolve `helix_world` (`1` = standard head-parallel KV, `world` = 16-token striped Helix KV).
#[inline]
pub fn resolve_helix_world(
    mode_s: &str,
    world: usize,
    max_seq_len: usize,
    a2a_ready: bool,
) -> Result<usize> {
    let norm = mode_s.trim().to_ascii_lowercase();
    match norm.as_str() {
        "heads" | "off" | "0" | "false" => Ok(1),
        "helix" => {
            if world <= 1 {
                return Ok(1);
            }
            anyhow::ensure!(
                a2a_ready,
                "nemochonk: --kv-parallel helix requires RDMA/NVLink All-to-All ready on TP={world}"
            );
            Ok(world)
        }
        _ => {
            if world >= 4 && max_seq_len >= 65_536 && a2a_ready {
                Ok(world)
            } else {
                Ok(1)
            }
        }
    }
}

#[inline]
pub fn kv_mode_id(mode: NemoChonkKvDtype) -> i32 {
    match mode {
        NemoChonkKvDtype::Fp8 => 0,
        NemoChonkKvDtype::Bf16 => 1,
        NemoChonkKvDtype::Bf12 => 2,
        NemoChonkKvDtype::Nvfp4 => 3,
    }
}

pub struct DsaLayerCache {
    pub kv_cache: KvBuf<u8>,              // [max_seq, kv_stride]
    pub idx_k_cache: Option<KvBuf<u8>>,   // [max_seq, 132]
    pub idx_page_bounds: Option<KvBuf<f32>>, // [max_seq / 256, 512] Box+Ball bounds (0 phys until mapped)
    pub kv_stride: usize,
}

impl DsaLayerCache {
    pub fn alloc(
        dev: &Arc<CudaDevice>,
        max_seq: usize,
        kv_stride: usize,
        has_indexer: bool,
    ) -> Result<Self> {
        let kv_cache = KvBuf::owned(dev.alloc_zeros::<u8>(max_seq * kv_stride)?);
        let (idx_k_cache, idx_page_bounds) = if has_indexer {
            let np = max_seq / crate::nemochonk::model::scratch::DSA_PAGE_SIZE;
            let pb = if np > 0 {
                Some(KvBuf::owned(dev.alloc_zeros::<f32>(
                    np * crate::nemochonk::model::scratch::DSA_BND_STRIDE,
                )?))
            } else {
                None
            };
            (Some(KvBuf::owned(dev.alloc_zeros::<u8>(max_seq * NC_IDX_K_STRIDE)?)), pb)
        } else {
            (None, None)
        };
        Ok(Self {
            kv_cache,
            idx_k_cache,
            idx_page_bounds,
            kv_stride,
        })
    }

    pub fn alloc_on_pool(
        dev: &Arc<CudaDevice>,
        pool: &mut PlanePool,
        slot: usize,
        max_seq: usize,
        kv_stride: usize,
        has_indexer: bool,
    ) -> Result<Self> {
        Self::alloc_on_pool_ex(dev, pool, slot, max_seq, 1, kv_stride, has_indexer, has_indexer)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn alloc_on_pool_ex(
        dev: &Arc<CudaDevice>,
        pool: &mut PlanePool,
        slot: usize,
        kv_cap: usize,
        div: usize,
        kv_stride: usize,
        has_indexer: bool,
        has_bounds: bool,
    ) -> Result<Self> {
        let kv_va = pool.reserve_slot_linear(slot, 1, kv_cap, kv_stride, div, true)?;
        let kv_cache = unsafe { KvBuf::from_vmm(dev, kv_va, kv_cap * kv_stride) };
        let (idx_k_cache, idx_page_bounds) = if has_indexer {
            let idx_va = pool.reserve_slot_linear(slot, 1, kv_cap, NC_IDX_K_STRIDE, div, true)?;
            let np = if has_bounds {
                kv_cap / crate::nemochonk::model::scratch::DSA_PAGE_SIZE
            } else {
                0
            };
            let pb = if np > 0 {
                let pb_va = pool.reserve_slot_linear(slot, 1, kv_cap, 8, div, true)?;
                Some(unsafe {
                    KvBuf::from_vmm(
                        dev,
                        pb_va,
                        np * crate::nemochonk::model::scratch::DSA_BND_STRIDE,
                    )
                })
            } else {
                None
            };
            (Some(unsafe { KvBuf::from_vmm(dev, idx_va, kv_cap * NC_IDX_K_STRIDE) }), pb)
        } else {
            (None, None)
        };
        Ok(Self {
            kv_cache,
            idx_k_cache,
            idx_page_bounds,
            kv_stride,
        })
    }

    #[inline]
    pub fn kv_ptr(&self) -> u64 {
        self.kv_cache.ptr_u64()
    }

    #[inline]
    pub fn idx_k_ptr(&self) -> u64 {
        self.idx_k_cache.as_ref().map(|b| b.ptr_u64()).unwrap_or(0)
    }

    #[inline]
    pub fn idx_pb_ptr(&self) -> u64 {
        self.idx_page_bounds.as_ref().map(|b| b.ptr_u64()).unwrap_or(0)
    }
}

/// Complete per-lane runtime state (DSA KV + Indexer K + GDP FP32 states/conv + MTP BF16 KV).
pub struct NemoChonkState {
    pub max_seq: usize,
    pub seq_len: usize,
    pub mtp_seq_len: usize,
    pub kv_dtype: NemoChonkKvDtype,
    pub num_gdp: usize,
    pub gdp_hn: usize,
    pub rank: usize,
    pub helix_world: usize,

    /// Per-DSA-layer KV & FP8 indexer K cache (`8` on Nano, `12` on Flash).
    pub dsa_layers: Vec<DsaLayerCache>,
    /// Bundled 1-layer MTP BF16 KV & FP8 indexer K cache.
    pub mtp_cache: Option<DsaLayerCache>,

    /// Contiguous GDP recurrent states across all GDP layers (`[num_gdp, gdp_hn, 64, 128]`,
    /// `FP32` = `4 B/elem` in `exact` or `FP16` RNE = `2 B/elem` in `balanced`/`max`).
    pub gdp_states: CudaSlice<u8>,
    pub gdp_state_fp16: bool,
    /// Contiguous GDP conv1d histories: `[num_gdp, 3, gdp_hn * 128]`, `[num_gdp, 3, gdp_hn * 3 * 128]`, `[num_gdp, 3, gdp_hn * 3 * 64]`.
    pub gdp_conv_q: CudaSlice<u16>,
    pub gdp_conv_k: CudaSlice<u16>,
    pub gdp_conv_v: CudaSlice<u16>,
    /// Per-slot GPU-resident last trunk `h_final` (`[D]` BF16, 6 KB) so MTP depth-0 stays 100% on GPU!
    pub slot_h_final: CudaSlice<u16>,
    /// Per-slot 3-tap residual fused MTP hidden input (`[D]` BF16, 6 KB; populated when `--mtp-patch` has `mtp_fc_3tap`).
    pub slot_h_mtp: CudaSlice<u16>,
    /// Per-256-token-page deterministic KV execution signatures for bit-exact `ST-ATTN-041` Hydragen prefix sharing.
    pub page_sigs: Vec<u64>,
    /// Lazy circular `FrontierReplay` ring + rolling 256-grid GDP checkpoints (`ST-PF-016`).
    pub frontier: Option<super::stage::FrontierReplaySlot>,
}

/// Compact prefix-cache snapshot of GDP recurrent/conv state (paired with `PlanePool::alias_fork` for DSA KV!).
#[derive(Clone)]
pub struct NemoChonkGdpSnap {
    pub seq_len: usize,
    pub mtp_seq_len: usize,
    pub gdp_states: Vec<u8>,
    pub gdp_state_fp16: bool,
    pub gdp_conv_q: Vec<u16>,
    pub gdp_conv_k: Vec<u16>,
    pub gdp_conv_v: Vec<u16>,
    pub page_sigs: Vec<u64>,
}

impl NemoChonkState {
    pub fn gdp_only_bytes(cfg: &NemoChonkConfig, shard: &NemoChonkShard) -> u64 {
        let ng = cfg.num_gdp_layers as u64;
        let hn = shard.gdp_hn as u64;
        let elem_b = if crate::nemochonk::gpu::NemoChonkKernels::global_gdp_state_fp16() {
            2u64
        } else {
            4u64
        };
        let state_b = ng * hn * 64 * 128 * elem_b;
        let conv_b = ng * 3 * (hn * 128 + hn * 3 * 128 + hn * 3 * 64) * 2;
        state_b + conv_b
    }

    pub fn estimate_slot_bytes(
        cfg: &NemoChonkConfig,
        shard: &NemoChonkShard,
        max_seq: usize,
        kv_dtype: NemoChonkKvDtype,
        enable_mtp: bool,
    ) -> u64 {
        Self::estimate_slot_bytes_ex(cfg, shard, max_seq, kv_dtype, enable_mtp, 1)
    }

    pub fn estimate_slot_bytes_ex(
        cfg: &NemoChonkConfig,
        shard: &NemoChonkShard,
        max_seq: usize,
        kv_dtype: NemoChonkKvDtype,
        enable_mtp: bool,
        helix_world: usize,
    ) -> u64 {
        let hw = helix_world.max(1);
        let kv_cap = helix_local_cap(max_seq, hw) as u64;
        let kv_stride = kv_dtype.bytes_per_tok_layer(cfg.head_dim) as u64;
        let idx_per_tok = if hw > 1 {
            NC_IDX_K_STRIDE as u64
        } else {
            (NC_IDX_K_STRIDE + 8) as u64
        };
        let mut dsa_b = 0u64;
        for b in &cfg.blocks {
            if b.dsa_idx.is_some() {
                dsa_b += kv_cap * kv_stride;
                if b.dsa_runs_indexer {
                    dsa_b += kv_cap * idx_per_tok;
                }
            }
        }
        if enable_mtp && cfg.mtp.is_some() {
            dsa_b += (max_seq as u64) * ((NC_MTP_KV_STRIDE + NC_IDX_K_STRIDE) as u64);
        }
        dsa_b + Self::gdp_only_bytes(cfg, shard)
    }

    pub fn estimate_boot_bytes(
        cfg: &NemoChonkConfig,
        shard: &NemoChonkShard,
        max_batch: usize,
        max_seq: usize,
        kv_dtype: NemoChonkKvDtype,
        enable_mtp: bool,
        allow_vmm: bool,
    ) -> u64 {
        Self::estimate_boot_bytes_ex(cfg, shard, max_batch, max_seq, kv_dtype, enable_mtp, allow_vmm, 1)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn estimate_boot_bytes_ex(
        cfg: &NemoChonkConfig,
        shard: &NemoChonkShard,
        max_batch: usize,
        max_seq: usize,
        kv_dtype: NemoChonkKvDtype,
        enable_mtp: bool,
        allow_vmm: bool,
        helix_world: usize,
    ) -> u64 {
        let slots_n = max_batch.max(1) as u64;
        let per_slot = Self::estimate_slot_bytes_ex(cfg, shard, max_seq, kv_dtype, enable_mtp, helix_world);
        if allow_vmm {
            if let Some(mode) = crate::kv_vmm::mode_from_opts() {
                if mode == crate::kv_vmm::Mode::Lazy {
                    let gdp_only = Self::gdp_only_bytes(cfg, shard);
                    // ST-KV-028 Zero-floor VMM pool (`floor = 0` so idle/precapture slots cost 0 physical RAM!).
                    let dsa_floor = 0u64;
                    let dsa_per_slot = per_slot.saturating_sub(gdp_only);
                    // When `--kv-pool-gb` is omitted, `KvVmm::new(Mode::Lazy, _, None)` sets
                    // `cover_all = true` and pre-allocates physical pages for all reserved slots.
                    let pool_b = match crate::kv_vmm::pool_bytes_from_opts() {
                        Some(pb) => (pb as u64).max(dsa_floor),
                        None => slots_n.saturating_mul(dsa_per_slot),
                    };
                    return slots_n.saturating_mul(gdp_only).saturating_add(pool_b);
                }
                return slots_n.saturating_mul(per_slot);
            }
        }
        per_slot
    }

    pub fn alloc(
        dev: &Arc<CudaDevice>,
        cfg: &NemoChonkConfig,
        shard: &NemoChonkShard,
        max_seq: usize,
        kv_dtype: NemoChonkKvDtype,
        enable_mtp: bool,
    ) -> Result<Self> {
        Self::alloc_with_helix(dev, cfg, shard, max_seq, kv_dtype, enable_mtp, 1)
    }

    pub fn alloc_with_helix(
        dev: &Arc<CudaDevice>,
        cfg: &NemoChonkConfig,
        shard: &NemoChonkShard,
        max_seq: usize,
        kv_dtype: NemoChonkKvDtype,
        enable_mtp: bool,
        helix_world: usize,
    ) -> Result<Self> {
        Self::alloc_inner(dev, cfg, shard, max_seq, kv_dtype, enable_mtp, helix_world.max(1), None, 0)
    }

    /// Allocate serving slots with `PlanePool` KV-VMM (`--kv-pool`) and `memwatch::check_boot_kv_fit`.
    #[allow(clippy::too_many_arguments)]
    pub fn alloc_serve_slots(
        dev: &Arc<CudaDevice>,
        cfg: &NemoChonkConfig,
        shard: &NemoChonkShard,
        max_batch: usize,
        max_seq: usize,
        kv_dtype: NemoChonkKvDtype,
        enable_mtp: bool,
        allow_vmm: bool,
    ) -> Result<(Vec<Self>, Option<PlanePool>)> {
        Self::alloc_serve_slots_ex(dev, cfg, shard, max_batch, max_seq, kv_dtype, enable_mtp, allow_vmm, 1)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn alloc_serve_slots_ex(
        dev: &Arc<CudaDevice>,
        cfg: &NemoChonkConfig,
        shard: &NemoChonkShard,
        max_batch: usize,
        max_seq: usize,
        kv_dtype: NemoChonkKvDtype,
        enable_mtp: bool,
        allow_vmm: bool,
        helix_world: usize,
    ) -> Result<(Vec<Self>, Option<PlanePool>)> {
        let hw = helix_world.max(1);
        let slots_n = max_batch.max(1);
        crate::kv_vmm::note_tp_shards(shard.world > 1);
        let vmm_mode = if allow_vmm {
            crate::kv_vmm::mode_from_opts()
        } else {
            None
        };
        let est_bytes = Self::estimate_boot_bytes_ex(
            cfg,
            shard,
            slots_n,
            max_seq,
            kv_dtype,
            enable_mtp,
            allow_vmm,
            hw,
        );
        crate::memwatch::check_boot_kv_fit(
            "nemochonk",
            if vmm_mode.is_some() { slots_n } else { 1 },
            max_seq,
            est_bytes,
            crate::memwatch::default_boot_headroom_bytes(shard.world <= 1),
        )?;

        let kv_cap = helix_local_cap(max_seq, hw);
        let pool_cap = if hw > 1 { kv_cap * hw } else { max_seq };

        if let Some(mode) = vmm_mode {
            let floor = 0usize;
            match PlanePool::new(
                dev.clone(),
                mode,
                crate::kv_vmm::pool_bytes_from_opts(),
                slots_n,
                pool_cap,
                floor,
            ) {
                Ok(mut pool) => {
                    let build: Result<Vec<Self>> = (|| {
                        let mut out = Vec::with_capacity(slots_n);
                        for s in 0..slots_n {
                            out.push(Self::alloc_inner(
                                dev,
                                cfg,
                                shard,
                                max_seq,
                                kv_dtype,
                                enable_mtp,
                                hw,
                                Some(&mut pool),
                                s,
                            )?);
                        }
                        pool.seal_and_map_floor()?;
                        Ok(out)
                    })();
                    match build {
                        Ok(v) => return Ok((v, Some(pool))),
                        Err(e) => {
                            if crate::kv_vmm::is_oom_or_budget_err(&e) {
                                return Err(e);
                            }
                            crate::kv_vmm::note_fallback_once(
                                2,
                                &format!("nemochonk --kv-pool fell back to standard KV allocation: {e:#}"),
                            );
                        }
                    }
                }
                Err(e) => {
                    if crate::kv_vmm::is_oom_or_budget_err(&e) {
                        return Err(e);
                    }
                    crate::kv_vmm::note_fallback_once(
                        2,
                        &format!("nemochonk --kv-pool fell back to standard KV allocation: {e:#}"),
                    );
                }
            }
        }
        let s0 = Self::alloc_with_helix(dev, cfg, shard, max_seq, kv_dtype, enable_mtp, hw)?;
        Ok((vec![s0], None))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn alloc_inner(
        dev: &Arc<CudaDevice>,
        cfg: &NemoChonkConfig,
        shard: &NemoChonkShard,
        max_seq: usize,
        kv_dtype: NemoChonkKvDtype,
        enable_mtp: bool,
        helix_world: usize,
        mut pool: Option<&mut PlanePool>,
        slot: usize,
    ) -> Result<Self> {
        let hw = helix_world.max(1);
        let kv_cap = helix_local_cap(max_seq, hw);
        let kv_stride = kv_dtype.bytes_per_tok_layer(cfg.head_dim);
        let mut dsa_layers = Vec::with_capacity(cfg.num_dsa_layers);
        for b in &cfg.blocks {
            if b.dsa_idx.is_some() {
                let lc = if let Some(ref mut p) = pool {
                    DsaLayerCache::alloc_on_pool_ex(
                        dev,
                        p,
                        slot,
                        kv_cap,
                        hw,
                        kv_stride,
                        b.dsa_runs_indexer,
                        b.dsa_runs_indexer && hw <= 1,
                    )?
                } else if hw > 1 {
                    let kv_cache = KvBuf::owned(dev.alloc_zeros::<u8>(kv_cap * kv_stride)?);
                    let idx_k_cache = if b.dsa_runs_indexer {
                        Some(KvBuf::owned(dev.alloc_zeros::<u8>(kv_cap * NC_IDX_K_STRIDE)?))
                    } else {
                        None
                    };
                    DsaLayerCache {
                        kv_cache,
                        idx_k_cache,
                        idx_page_bounds: None,
                        kv_stride,
                    }
                } else {
                    DsaLayerCache::alloc(dev, max_seq, kv_stride, b.dsa_runs_indexer)?
                };
                dsa_layers.push(lc);
            }
        }
        let mtp_cache = if enable_mtp && cfg.mtp.is_some() {
            let mc = if let Some(ref mut p) = pool {
                DsaLayerCache::alloc_on_pool(dev, p, slot, max_seq, NC_MTP_KV_STRIDE, true)?
            } else {
                DsaLayerCache::alloc(dev, max_seq, NC_MTP_KV_STRIDE, true)?
            };
            Some(mc)
        } else {
            None
        };

        let ng = cfg.num_gdp_layers;
        let hn = shard.gdp_hn;
        let gdp_state_fp16 = crate::nemochonk::gpu::NemoChonkKernels::global_gdp_state_fp16();
        let state_elem_b = if gdp_state_fp16 { 2 } else { 4 };
        let gdp_states = dev.alloc_zeros::<u8>(ng * hn * 64 * 128 * state_elem_b)?;
        let gdp_conv_q = dev.alloc_zeros::<u16>(ng * 3 * hn * 128)?;
        let gdp_conv_k = dev.alloc_zeros::<u16>(ng * 3 * hn * 3 * 128)?;
        let gdp_conv_v = dev.alloc_zeros::<u16>(ng * 3 * hn * 3 * 64)?;
        let slot_h_final = dev.alloc_zeros::<u16>(cfg.dim)?;
        let slot_h_mtp = dev.alloc_zeros::<u16>(cfg.dim)?;

        Ok(Self {
            max_seq,
            seq_len: 0,
            mtp_seq_len: 0,
            kv_dtype,
            num_gdp: ng,
            gdp_hn: hn,
            rank: shard.rank,
            helix_world: hw,
            dsa_layers,
            mtp_cache,
            gdp_states,
            gdp_state_fp16,
            gdp_conv_q,
            gdp_conv_k,
            gdp_conv_v,
            slot_h_final,
            slot_h_mtp,
            page_sigs: Vec::new(),
            frontier: None,
        })
    }

    #[inline]
    pub fn helix_on(&self) -> bool {
        self.helix_world > 1
    }

    #[inline]
    pub fn local_seq_len(&self, g_len: usize) -> usize {
        helix_local_rows(g_len, self.rank, self.helix_world)
    }

    pub fn frontier_clamp(&mut self, seq_len: usize) {
        if let Some(fr) = self.frontier.as_mut() {
            fr.clamp(seq_len);
        }
    }

    pub fn frontier_after_commit(&mut self, dev: &Arc<CudaDevice>, k: &crate::nemochonk::gpu::NemoChonkKernels) -> Result<()> {
        let pos = self.seq_len;
        if let Some(fr) = self.frontier.as_mut() {
            fr.maybe_save_ckpt(
                dev,
                k,
                &self.gdp_states,
                &self.gdp_conv_q,
                &self.gdp_conv_k,
                &self.gdp_conv_v,
                pos,
            )?;
        }
        Ok(())
    }

    /// Zero GDP recurrent & conv1d states and reset sequence cursors for a fresh prompt.
    pub fn reset(&mut self, k: &crate::nemochonk::gpu::NemoChonkKernels) -> Result<()> {
        k.ptx.memset_zero_async(dp(&self.gdp_states), self.gdp_states.len())?;
        k.ptx.memset_zero_async(dp(&self.gdp_conv_q), self.gdp_conv_q.len() * 2)?;
        k.ptx.memset_zero_async(dp(&self.gdp_conv_k), self.gdp_conv_k.len() * 2)?;
        k.ptx.memset_zero_async(dp(&self.gdp_conv_v), self.gdp_conv_v.len() * 2)?;
        self.seq_len = 0;
        self.mtp_seq_len = 0;
        self.page_sigs.clear();
        if let Some(fr) = self.frontier.as_mut() {
            fr.reset();
        }
        Ok(())
    }

    #[inline]
    pub fn gdp_state_ptr(&self, gdp_idx: usize) -> u64 {
        let elem_b = if self.gdp_state_fp16 { 2 } else { 4 };
        let elem_off = gdp_idx * self.gdp_hn * 64 * 128;
        (*self.gdp_states.device_ptr()) + (elem_off * elem_b) as u64
    }

    #[inline]
    pub fn gdp_conv_q_ptr(&self, gdp_idx: usize) -> u64 {
        let elem_off = gdp_idx * 3 * self.gdp_hn * 128;
        (*self.gdp_conv_q.device_ptr()) + (elem_off * 2) as u64
    }

    #[inline]
    pub fn gdp_conv_k_ptr(&self, gdp_idx: usize) -> u64 {
        let elem_off = gdp_idx * 3 * self.gdp_hn * 3 * 128;
        (*self.gdp_conv_k.device_ptr()) + (elem_off * 2) as u64
    }

    #[inline]
    pub fn gdp_conv_v_ptr(&self, gdp_idx: usize) -> u64 {
        let elem_off = gdp_idx * 3 * self.gdp_hn * 3 * 64;
        (*self.gdp_conv_v.device_ptr()) + (elem_off * 2) as u64
    }

    /// Record completed 256-token page execution signatures for bit-exact `ST-ATTN-041` Hydragen prefix sharing.
    pub fn record_page_sigs(&mut self, start_pos: usize, tokens: &[i32]) {
        const PAGE: usize = crate::nemochonk::model::scratch::DSA_PAGE_SIZE;
        let end_pos = start_pos + tokens.len();
        let first_p = start_pos / PAGE;
        let end_p = end_pos / PAGE;
        if end_p <= first_p {
            return;
        }
        if self.page_sigs.len() < end_p {
            self.page_sigs.resize(end_p, 0);
        }
        let chunk_tag = (start_pos as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (tokens.len() as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        for p in first_p..end_p {
            let p_start = p * PAGE;
            if p_start >= start_pos {
                let mut h = 0x517cc1b727220a95u64 ^ chunk_tag ^ (p as u64);
                let rel0 = p_start - start_pos;
                for &tok in &tokens[rel0..rel0 + PAGE] {
                    h = h.rotate_left(7) ^ (tok as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                }
                self.page_sigs[p] = h | 1;
            }
        }
    }

    pub fn snapshot_gdp(&self, dev: &Arc<CudaDevice>) -> Result<NemoChonkGdpSnap> {
        Ok(NemoChonkGdpSnap {
            seq_len: self.seq_len,
            mtp_seq_len: self.mtp_seq_len,
            gdp_states: dev.dtoh_sync_copy(&self.gdp_states)?,
            gdp_state_fp16: self.gdp_state_fp16,
            gdp_conv_q: dev.dtoh_sync_copy(&self.gdp_conv_q)?,
            gdp_conv_k: dev.dtoh_sync_copy(&self.gdp_conv_k)?,
            gdp_conv_v: dev.dtoh_sync_copy(&self.gdp_conv_v)?,
            page_sigs: self.page_sigs.clone(),
        })
    }

    pub fn restore_gdp(&mut self, k: &crate::nemochonk::gpu::NemoChonkKernels, snap: &NemoChonkGdpSnap) -> Result<()> {
        anyhow::ensure!(
            snap.gdp_state_fp16 == self.gdp_state_fp16 && snap.gdp_states.len() == self.gdp_states.len(),
            "GDP snapshot precision mismatch (snap_fp16={}, slot_fp16={})",
            snap.gdp_state_fp16,
            self.gdp_state_fp16
        );
        k.ptx.htod_async(&snap.gdp_states, dp(&self.gdp_states))?;
        k.ptx.htod_async(&snap.gdp_conv_q, dp(&self.gdp_conv_q))?;
        k.ptx.htod_async(&snap.gdp_conv_k, dp(&self.gdp_conv_k))?;
        k.ptx.htod_async(&snap.gdp_conv_v, dp(&self.gdp_conv_v))?;
        self.seq_len = snap.seq_len;
        self.mtp_seq_len = snap.mtp_seq_len;
        self.page_sigs = snap.page_sigs.clone();
        Ok(())
    }

    /// Report `(trunk_dsa_kv_bytes, idx_k_bytes, mtp_kv_bytes)` for Prometheus KV pool gauges.
    pub fn kv_allocated_bytes(&self) -> (u64, u64, u64) {
        let cap = helix_local_cap(self.max_seq, self.helix_world);
        let mut trunk = 0u64;
        let mut idx = 0u64;
        for lc in &self.dsa_layers {
            trunk += (cap * lc.kv_stride) as u64;
            if lc.idx_k_cache.is_some() {
                idx += (cap * NC_IDX_K_STRIDE) as u64;
            }
        }
        let mtp = self.mtp_cache.as_ref().map_or(0, |mc| {
            let k = (self.max_seq * mc.kv_stride) as u64;
            let i = if mc.idx_k_cache.is_some() {
                (self.max_seq * NC_IDX_K_STRIDE) as u64
            } else {
                0
            };
            k + i
        });
        (trunk, idx, mtp)
    }

    /// Pin the contiguous GDP recurrent state buffer in GB10's L2 persisting window when `--l2-pin-mib > 0`.
    pub fn apply_l2_pin(&self, dev: &Arc<CudaDevice>, k: &crate::nemochonk::gpu::NemoChonkKernels) {
        let armed = crate::l2_pin::init_persisting_l2(dev);
        if armed > 0 {
            let gdp_bytes = self.gdp_states.len();
            let _ = crate::l2_pin::pin_stream_window(k.stream(), dp(&self.gdp_states), gdp_bytes, 1.0);
        }
    }

    /// Pure byte-cost calculation shared between `estimate_snapshot_bytes` and host unit tests.
    pub(crate) fn estimate_kv_snapshot_bytes_raw(
        seq_len: usize,
        mtp_seq_len: usize,
        row_start: usize,
        rank: usize,
        helix_world: usize,
        dsa_kv_strides: &[(usize, bool)],
        mtp_stride: Option<(usize, bool)>,
        gdp_bytes: usize,
        slot_h_bytes: usize,
        include_h: bool,
    ) -> u64 {
        let start = row_start.min(seq_len);
        let loc_start = helix_local_rows(start, rank, helix_world);
        let loc_len = helix_local_rows(seq_len, rank, helix_world);
        let nrows = loc_len.saturating_sub(loc_start);
        let mut total = 0usize;
        for &(kv_stride, has_idx) in dsa_kv_strides {
            total += nrows * kv_stride;
            if has_idx {
                total += nrows * NC_IDX_K_STRIDE;
            }
        }
        if let Some((mtp_kv_stride, has_idx)) = mtp_stride {
            let mtp_start = start.min(mtp_seq_len);
            let mtp_rows = mtp_seq_len.saturating_sub(mtp_start);
            total += mtp_rows * mtp_kv_stride;
            if has_idx {
                total += mtp_rows * NC_IDX_K_STRIDE;
            }
        }
        total += gdp_bytes;
        if include_h {
            total += slot_h_bytes;
        }
        total as u64
    }

    /// Exact byte cost of `save_snapshot_from(dev, k, row_start)` + optional `first_tok` `h_final`
    /// before any GPU/UMA allocation occurs. Must stay in lockstep with `save_snapshot_from` and
    /// `stage::attach_snapshot_first_tok_h` so pre-allocation pressure eviction never under-estimates.
    pub fn estimate_snapshot_bytes(&self, row_start: usize, include_h: bool) -> u64 {
        let strides: Vec<(usize, bool)> = self
            .dsa_layers
            .iter()
            .map(|lc| (lc.kv_stride, lc.idx_k_cache.is_some()))
            .collect();
        let mtp = self
            .mtp_cache
            .as_ref()
            .map(|mc| (mc.kv_stride, mc.idx_k_cache.is_some()));
        let gdp = self.gdp_states.len()
            + (self.gdp_conv_q.len() + self.gdp_conv_k.len() + self.gdp_conv_v.len()) * 2;
        Self::estimate_kv_snapshot_bytes_raw(
            self.seq_len,
            self.mtp_seq_len,
            row_start,
            self.rank,
            self.helix_world,
            &strides,
            mtp,
            gdp,
            self.slot_h_final.len() * 2,
            include_h,
        )
    }

    /// Save a `PFXPOOL2` prefix checkpoint covering DSA KV rows `[row_start..self.seq_len)` +
    /// full leaf GDP recurrent & conv1d state (`cuMemcpyDtoDAsync_v2` on UMA).
    pub fn save_snapshot_from(
        &self,
        dev: &Arc<CudaDevice>,
        k: &crate::nemochonk::gpu::NemoChonkKernels,
        row_start: usize,
    ) -> Result<NemoChonkKvSnapshot> {
        let len = self.seq_len;
        let start = row_start.min(len);
        let loc_start = helix_local_rows(start, self.rank, self.helix_world);
        let loc_len = helix_local_rows(len, self.rank, self.helix_world);
        let nrows = loc_len.saturating_sub(loc_start);
        let mut dsa_kv = Vec::with_capacity(self.dsa_layers.len());
        let mut dsa_idx = Vec::with_capacity(self.dsa_layers.len());
        let mut byte_cost = 0usize;
        for lc in &self.dsa_layers {
            let nb = nrows * lc.kv_stride;
            let buf = dev.alloc_zeros::<u8>(nb.max(1))?;
            if nb > 0 {
                let src = lc.kv_ptr() + (loc_start * lc.kv_stride) as u64;
                k.ptx.dtod_async(dp(&buf), src, nb)?;
            }
            byte_cost += nb;
            dsa_kv.push(buf);
            if lc.idx_k_cache.is_some() {
                let ib = nrows * NC_IDX_K_STRIDE;
                let ibuf = dev.alloc_zeros::<u8>(ib.max(1))?;
                if ib > 0 {
                    let isrc = lc.idx_k_ptr() + (loc_start * NC_IDX_K_STRIDE) as u64;
                    k.ptx.dtod_async(dp(&ibuf), isrc, ib)?;
                }
                byte_cost += ib;
                dsa_idx.push(Some(ibuf));
            } else {
                dsa_idx.push(None);
            }
        }
        let mtp_len = self.mtp_seq_len;
        let mtp_start = start.min(mtp_len);
        let mtp_rows = mtp_len - mtp_start;
        let mtp_snap = if let Some(ref mc) = self.mtp_cache {
            let nb = mtp_rows * mc.kv_stride;
            let buf = dev.alloc_zeros::<u8>(nb.max(1))?;
            if nb > 0 {
                k.ptx.dtod_async(dp(&buf), mc.kv_ptr() + (mtp_start * mc.kv_stride) as u64, nb)?;
            }
            byte_cost += nb;
            let ibuf = if mc.idx_k_cache.is_some() {
                let ib = mtp_rows * NC_IDX_K_STRIDE;
                let b = dev.alloc_zeros::<u8>(ib.max(1))?;
                if ib > 0 {
                    k.ptx.dtod_async(dp(&b), mc.idx_k_ptr() + (mtp_start * NC_IDX_K_STRIDE) as u64, ib)?;
                }
                byte_cost += ib;
                Some(b)
            } else {
                None
            };
            Some((buf, ibuf))
        } else {
            None
        };

        let gdp_states = dev.alloc_zeros::<u8>(self.gdp_states.len())?;
        let gdp_conv_q = dev.alloc_zeros::<u16>(self.gdp_conv_q.len())?;
        let gdp_conv_k = dev.alloc_zeros::<u16>(self.gdp_conv_k.len())?;
        let gdp_conv_v = dev.alloc_zeros::<u16>(self.gdp_conv_v.len())?;
        k.ptx.dtod_async(dp(&gdp_states), dp(&self.gdp_states), self.gdp_states.len())?;
        k.ptx.dtod_async(dp(&gdp_conv_q), dp(&self.gdp_conv_q), self.gdp_conv_q.len() * 2)?;
        k.ptx.dtod_async(dp(&gdp_conv_k), dp(&self.gdp_conv_k), self.gdp_conv_k.len() * 2)?;
        k.ptx.dtod_async(dp(&gdp_conv_v), dp(&self.gdp_conv_v), self.gdp_conv_v.len() * 2)?;
        byte_cost += self.gdp_states.len()
            + (self.gdp_conv_q.len() + self.gdp_conv_k.len() + self.gdp_conv_v.len()) * 2;
        k.sync()?;

        Ok(NemoChonkKvSnapshot {
            row_start: start,
            seq_len: len,
            mtp_row_start: mtp_start,
            mtp_seq_len: mtp_len,
            kv_dtype: self.kv_dtype,
            dsa_kv,
            dsa_idx,
            mtp_snap,
            gdp_states,
            gdp_conv_q,
            gdp_conv_k,
            gdp_conv_v,
            page_sigs: self.page_sigs.clone(),
            df2: None,
            first_tok: None,
            slot_h_final: None,
            slot_h_mtp: None,
            byte_cost,
        })
    }

    /// Restore DSA KV rows `[lo..hi)` from `snap` (and leaf GDP state when `restore_gdp == true`).
    pub fn restore_snapshot_slice(
        &mut self,
        k: &crate::nemochonk::gpu::NemoChonkKernels,
        snap: &NemoChonkKvSnapshot,
        lo: usize,
        hi: usize,
        restore_gdp: bool,
    ) -> Result<()> {
        let lo_c = lo.max(snap.row_start).min(snap.seq_len);
        let hi_c = hi.min(snap.seq_len);
        if hi_c > lo_c {
            let loc_snap0 = helix_local_rows(snap.row_start, self.rank, self.helix_world);
            let loc_lo = helix_local_rows(lo_c, self.rank, self.helix_world);
            let loc_hi = helix_local_rows(hi_c, self.rank, self.helix_world);
            if loc_hi > loc_lo {
                let src_rel = loc_lo - loc_snap0;
                let nrows = loc_hi - loc_lo;
                for (li, lc) in self.dsa_layers.iter().enumerate() {
                    let nb = nrows * lc.kv_stride;
                    let dst = lc.kv_ptr() + (loc_lo * lc.kv_stride) as u64;
                    let src = dp(&snap.dsa_kv[li]) + (src_rel * lc.kv_stride) as u64;
                    k.ptx.dtod_async(dst, src, nb)?;
                    if let (Some(_), Some(ref ibuf)) = (&lc.idx_k_cache, &snap.dsa_idx[li]) {
                        let ib = nrows * NC_IDX_K_STRIDE;
                        let idst = lc.idx_k_ptr() + (loc_lo * NC_IDX_K_STRIDE) as u64;
                        let isrc = dp(ibuf) + (src_rel * NC_IDX_K_STRIDE) as u64;
                        k.ptx.dtod_async(idst, isrc, ib)?;
                    }
                }
            }
        }
        if let (Some(ref mc), Some((ref mbuf, ref mibuf))) = (&self.mtp_cache, &snap.mtp_snap) {
            let mlo = lo.max(snap.mtp_row_start).min(snap.mtp_seq_len);
            let mhi = hi.min(snap.mtp_seq_len);
            if mhi > mlo {
                let rel = mlo - snap.mtp_row_start;
                let nrows = mhi - mlo;
                let nb = nrows * mc.kv_stride;
                k.ptx.dtod_async(
                    mc.kv_ptr() + (mlo * mc.kv_stride) as u64,
                    dp(mbuf) + (rel * mc.kv_stride) as u64,
                    nb,
                )?;
                if let (Some(_), Some(ref ib)) = (&mc.idx_k_cache, mibuf) {
                    let ib_n = nrows * NC_IDX_K_STRIDE;
                    k.ptx.dtod_async(
                        mc.idx_k_ptr() + (mlo * NC_IDX_K_STRIDE) as u64,
                        dp(ib) + (rel * NC_IDX_K_STRIDE) as u64,
                        ib_n,
                    )?;
                }
            }
        }
        if restore_gdp {
            k.ptx.dtod_async(dp(&self.gdp_states), dp(&snap.gdp_states), self.gdp_states.len())?;
            k.ptx.dtod_async(dp(&self.gdp_conv_q), dp(&snap.gdp_conv_q), self.gdp_conv_q.len() * 2)?;
            k.ptx.dtod_async(dp(&self.gdp_conv_k), dp(&snap.gdp_conv_k), self.gdp_conv_k.len() * 2)?;
            k.ptx.dtod_async(dp(&self.gdp_conv_v), dp(&snap.gdp_conv_v), self.gdp_conv_v.len() * 2)?;
            self.seq_len = snap.seq_len;
            // The replay ring and its checkpoints belong to the lane's previous conversation.
            if let Some(fr) = self.frontier.as_mut() {
                fr.reset();
            }
            self.mtp_seq_len = snap.mtp_seq_len;
            self.page_sigs = snap.page_sigs.clone();
            self.page_sigs.truncate(snap.seq_len / crate::nemochonk::model::scratch::DSA_PAGE_SIZE);
            // Rebuild Box+Ball bounds for restored prefix pages so pruned DSA scoring never sees
            // stale/zeroed VMM bounds after a prefix-cache hit.
            let max_pages = self
                .max_seq
                .div_ceil(crate::nemochonk::model::scratch::DSA_PAGE_SIZE)
                .max(1);
            // After a fork (`lo == seq_len`) the full 2 MiB pages of the bounds plane are shared and read-only,
            // and already right: build only what lies past them (8 bytes per row, 262,144 rows per page).
            let bnd0 = if lo >= snap.seq_len {
                snap.seq_len / 262_144 * (262_144 / crate::nemochonk::model::scratch::DSA_PAGE_SIZE)
            } else {
                0
            };
            if self.helix_world <= 1 {
                let np_dsa = self.seq_len / crate::nemochonk::model::scratch::DSA_PAGE_SIZE;
                if np_dsa > 0 {
                    for lc in &self.dsa_layers {
                        let pb_ptr = lc.idx_pb_ptr();
                        if pb_ptr != 0 {
                            k.dsa_page_bounds_build_range(
                                lc.idx_k_ptr(),
                                pb_ptr,
                                bnd0,
                                np_dsa.saturating_sub(bnd0),
                                max_pages,
                            )?;
                        }
                    }
                }
            }
            if let Some(mc) = self.mtp_cache.as_ref() {
                let np_mtp = self.mtp_seq_len / crate::nemochonk::model::scratch::DSA_PAGE_SIZE;
                let pb_ptr = mc.idx_pb_ptr();
                if np_mtp > 0 && pb_ptr != 0 {
                    k.dsa_page_bounds_build_range(
                        mc.idx_k_ptr(),
                        pb_ptr,
                        bnd0,
                        np_mtp.saturating_sub(bnd0),
                        max_pages,
                    )?;
                }
            }
        }
        Ok(())
    }
}

/// On-device `PFXPOOL2` prefix checkpoint for NemoChonk (`DSA` KV + Indexer K + `MTP` KV + `GDP` state).
pub struct NemoChonkKvSnapshot {
    pub row_start: usize,
    pub seq_len: usize,
    pub mtp_row_start: usize,
    pub mtp_seq_len: usize,
    pub kv_dtype: NemoChonkKvDtype,
    pub dsa_kv: Vec<CudaSlice<u8>>,
    pub dsa_idx: Vec<Option<CudaSlice<u8>>>,
    pub mtp_snap: Option<(CudaSlice<u8>, Option<CudaSlice<u8>>)>,
    pub gdp_states: CudaSlice<u8>,
    pub gdp_conv_q: CudaSlice<u16>,
    pub gdp_conv_k: CudaSlice<u16>,
    pub gdp_conv_v: CudaSlice<u16>,
    pub page_sigs: Vec<u64>,
    pub df2: Option<crate::nemochonk::dflash2::Df2Snap>,
    pub first_tok: Option<u32>,
    pub slot_h_final: Option<CudaSlice<u16>>,
    pub slot_h_mtp: Option<CudaSlice<u16>>,
    pub byte_cost: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helix_stripe_ownership_and_snapshot_slices_exact() {
        for world in [2usize, 3, 4, 6, 8] {
            for len in [0usize, 1, 15, 16, 17, 31, 32, 33, 135, 300, 2049, 4096, 65_537] {
                let sum: usize = (0..world).map(|r| helix_local_rows(len, r, world)).sum();
                assert_eq!(sum, len, "world={world} len={len}");
                let cap = helix_local_cap(len.max(1), world);
                for r in 0..world {
                    assert!(helix_local_rows(len, r, world) <= cap);
                }
            }
            // Monotonic snapshot slice bijection check: [lo..hi) partitions cleanly across all ranks
            let mut sum_delta = 0usize;
            for r in 0..world {
                let a = helix_local_rows(135, r, world);
                let b = helix_local_rows(300, r, world);
                assert!(b >= a);
                sum_delta += b - a;
            }
            assert_eq!(sum_delta, 300 - 135, "world={world} unaligned delta");
        }
        assert_eq!(resolve_helix_world("heads", 8, 262_144, true).unwrap(), 1);
        assert_eq!(resolve_helix_world("helix", 4, 4096, true).unwrap(), 4);
        assert!(resolve_helix_world("helix", 4, 4096, false).is_err());
        assert_eq!(resolve_helix_world("auto", 2, 262_144, true).unwrap(), 1);
        assert_eq!(resolve_helix_world("auto", 4, 262_144, true).unwrap(), 4);
    }

    #[test]
    fn snapshot_byte_estimator_matches_helix_tp3_flash422b_layout() {
        // Flash-422B TP=3 (helix_world=3): 12 DSA layers (bf12 = 768+192? 256+64 bf12=480? wait stride=512*1.5=768 B + idx 128 B)
        let dsa = vec![(832usize, true); 12];
        let gdp_bytes = 256usize << 20;
        let slot_h = 5632 * 2;
        let full_ranks: u64 = (0..3)
            .map(|r| {
                NemoChonkState::estimate_kv_snapshot_bytes_raw(
                    219_000,
                    219_000,
                    0,
                    r,
                    3,
                    &dsa,
                    Some((832, true)),
                    gdp_bytes,
                    slot_h,
                    true,
                )
            })
            .sum();
        let delta_r0 = NemoChonkState::estimate_kv_snapshot_bytes_raw(
            219_000,
            219_000,
            192_000,
            0,
            3,
            &dsa,
            Some((832, true)),
            gdp_bytes,
            slot_h,
            false,
        );
        let full_r0 = NemoChonkState::estimate_kv_snapshot_bytes_raw(
            219_000,
            219_000,
            0,
            0,
            3,
            &dsa,
            Some((832, true)),
            gdp_bytes,
            slot_h,
            true,
        );
        assert!(delta_r0 < full_r0);
        // Across 3 Helix ranks, total equals 3x(gdp+mtp) + 12 layers * 219_000 rows:
        let expected_dsa_all = (219_000 * 12 * (832 + NC_IDX_K_STRIDE)) as u64;
        let expected_shared = 3 * ((219_000 * (832 + NC_IDX_K_STRIDE) + gdp_bytes + slot_h) as u64);
        assert_eq!(full_ranks, expected_dsa_all + expected_shared);
    }

    #[test]
    fn vmm_fork_local_maps_tail_before_copy_and_rolls_back_on_oom() {
        use crate::kv_vmm::{Mode, PAGE};

        let dev = CudaDevice::new(0).expect("cuda dev 0");
        dev.bind_to_thread().unwrap();
        // 2 slots x 32768 rows x 512 B/row = 16 MiB/slot (8 pages/slot); pool = 8 pages (16 MiB)
        let mut pool = PlanePool::new(dev.clone(), Mode::Lazy, Some(8 * PAGE), 2, 32_768, 4096).unwrap();
        let base = pool.reserve_slab_linear(1, 32_768, 512, 1, false).unwrap();
        let _buf = unsafe { KvBuf::<u8>::from_vmm(&dev, base, 2 * 32_768 * 512) };
        pool.seal_and_map_floor().unwrap();
        // Floor = extent(4096) = 8192 rows = 2 pages/slot -> 4 mapped, 4 free.
        assert_eq!(pool.free_pages(), 4);

        // Grow slot 0 to 15000 rows -> 4 pages (2 shared + 1 tail + 1 extra) -> 2 free.
        pool.ensure(0, 15_000).unwrap();
        assert_eq!(pool.free_pages(), 2);

        let reuse = 10_000usize; // 8192 rows (2 full pages) + 1808 rows unaligned tail in page 2!
        let nbytes = reuse * 512;
        let pat: Vec<u8> = (0..nbytes).map(|i| ((i.wrapping_mul(37) ^ (i >> 5)) & 0xFF) as u8).collect();
        unsafe {
            cudarc::driver::result::memcpy_htod_sync(base as cudarc::driver::sys::CUdeviceptr, &pat).unwrap();
        }

        // Slot 1 only has floor (pages 0..2), so page 2 (the fork tail) is unmapped before ensure.
        // Calling ensure before copy_fork_tail avoids SIGSEGV and copies tail exact bytes.
        let null_stream: cudarc::driver::sys::CUstream = std::ptr::null_mut();
        vmm_fork_local_on_stream(&pool, null_stream, 0, 1, reuse, 10_500, &[]).unwrap();
        dev.synchronize().unwrap();
        assert_eq!(pool.shared_mappings(), 2);

        let dst_base = base + (32_768 * 512) as u64;
        let mut got = vec![0u8; nbytes];
        unsafe {
            cudarc::driver::result::memcpy_dtoh_sync(&mut got, dst_base as cudarc::driver::sys::CUdeviceptr).unwrap();
        }
        assert_eq!(got, pat);

        // Release slot 1 aliases back to floor cleanly, then trigger pool-exhausted failure on ensure
        // and verify alias_rollback + truncate leaves 0 shared mappings and keeps slot 0 writable.
        pool.privatize_past(1, 0, null_stream).unwrap();
        pool.truncate(1, 0, null_stream).unwrap();
        assert_eq!(pool.shared_mappings(), 0);

        let err = vmm_fork_local_on_stream(&pool, null_stream, 0, 1, reuse, 32_768, &[])
            .expect_err("over-budget fork ensure must fail cleanly");
        assert!(format!("{err:#}").contains("pool exhausted"), "unexpected err: {err:#}");
        assert_eq!(pool.shared_mappings(), 0, "failed fork must roll back RO aliases on src");

        let probe = vec![0x5Au8; 4096];
        unsafe {
            cudarc::driver::result::memcpy_htod_sync(base as cudarc::driver::sys::CUdeviceptr, &probe).unwrap();
        }
    }
}

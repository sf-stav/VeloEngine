//! `glm53::model::state` — Per-request compressed MLA KV cache (`KvMode::{Bf16, Bf12}`, `1152 B`
//! or lossless `864 B` per token-layer!), DSA indexer caches (`idx_k_cache`, plus `idx_gate_cache`
//! and `idx_pool_cache` on Flash `index_kpool=4`), 34-layer KDA recurrent + conv1d states + device
//! pointer tables for single-launch 0-ULP rollback, bundled MTP KV cache, and `KvSnapshot` for
//! `prefix_pool::Pool`!

use crate::glm53::config::{Glm53Config, LayerAttnKind};
use crate::glm53::gpu::{dp, Glm53Kernels};
use crate::glm53::tp::shard::Glm53Shard;
use crate::kv_vmm::planes::{KvBuf, PlanePool};
use anyhow::Result;
use cudarc::driver::{CudaDevice, CudaSlice, DeviceSlice};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvMode {
    /// Standard 16-bit BF16 compressed MLA KV (`576 * 2 = 1152 B/slot`).
    Bf16,
    /// Lossless 12-bit BF12 compressed MLA KV (`864 B/slot`, 25% KV UMA savings, backed by `crate::bf12`!).
    Bf12,
    /// Opt-in (`--kv-cache fp8`) per-row E4M3 compressed MLA KV (`516 B/slot`, -40% KV bandwidth vs BF12!).
    Fp8,
    /// Opt-in (`--kv-cache nvfp4`) inline block-16 E2M1+UE4M3 compressed MLA KV (`288 B/slot`, -66.7% vs BF12!).
    Nvfp4,
}

impl KvMode {
    pub fn parse(raw: Option<&str>) -> Self {
        // Touch crate::bf12 so BF12 invariants remain linked & verified
        let _ = std::mem::size_of::<crate::bf12::Bf12B32>();
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("bf16" | "f16" | "fp16") => Self::Bf16,
            Some("fp8" | "e4m3") => Self::Fp8,
            Some("nvfp4" | "fp4") => Self::Nvfp4,
            Some("bf12" | "auto" | "") | None => Self::Bf12,
            _ => Self::Bf12,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Bf12 => "bf12",
            Self::Fp8 => "fp8",
            Self::Nvfp4 => "nvfp4",
        }
    }

    pub const fn bytes_per_mla_slot(self) -> usize {
        match self {
            Self::Bf16 => 1152,
            Self::Bf12 => 864,
            Self::Fp8 => 516,
            Self::Nvfp4 => 288,
        }
    }
}

pub struct MlaCache {
    pub kv_bf16: Option<KvBuf<u16>>,      // [max_seq, 576]
    pub kv_bf12: Option<KvBuf<u8>>,       // [max_seq, 864]
    pub kv_fp8_u32: Option<KvBuf<u32>>,   // [max_seq, 128] E4M3x4 (512 B/slot)
    pub kv_fp8_sc: Option<KvBuf<f32>>,    // [max_seq] F32 scale (4 B/slot)
    pub kv_nvfp4: Option<KvBuf<u8>>,      // [max_seq, 288] inline NVFP4 (256 B nibbles + 32 B UE4M3 scales)
    pub kv_rope_bf16: Option<KvBuf<u16>>, // [max_seq, 64] BF16 (only when has_rope && (Fp8 | Nvfp4))
    pub idx_k_cache: Option<KvBuf<u16>>,  // [max_seq, 128] (full_indexer layers only)
    pub idx_gate_cache: Option<KvBuf<u16>>, // [max_seq, 128] (kpool=4 layers)
    pub idx_pool_cache: Option<KvBuf<u16>>, // [max_seq / 4 + 1, 128] (kpool=4 layers)
}

impl MlaCache {
    pub fn estimate_bytes(
        max_seq: usize,
        kv_mode: KvMode,
        full_indexer: bool,
        kpool: usize,
        has_rope: bool,
    ) -> u64 {
        let ms = max_seq as u64;
        let kv_row: u64 = match kv_mode {
            KvMode::Bf16 => 576 * 2,
            KvMode::Bf12 => 864,
            KvMode::Fp8 => 128 * 4 + 4 + if has_rope { 64 * 2 } else { 0 },
            KvMode::Nvfp4 => 288 + if has_rope { 64 * 2 } else { 0 },
        };
        let mut total = ms.saturating_mul(kv_row);
        if full_indexer {
            total = total.saturating_add(ms.saturating_mul(128 * 2));
            if kpool == 4 {
                total = total
                    .saturating_add(ms.saturating_mul(128 * 2))
                    .saturating_add(((max_seq / 4 + 2) as u64).saturating_mul(128 * 2));
            }
        }
        total
    }

    /// Exact 2 MiB-aligned physical VMM bytes for `rows` tokens of one MLA(+indexer) layer,
    /// matching the separate per-tensor `reserve_slot_linear` segments in [`Self::alloc_on_pool`].
    pub fn vmm_bytes_for_rows(
        rows: usize,
        max_seq: usize,
        kv_mode: KvMode,
        full_indexer: bool,
        kpool: usize,
        has_rope: bool,
    ) -> u64 {
        if rows == 0 {
            return 0;
        }
        let page = crate::kv_vmm::PAGE as u64;
        let round_p = |b: u64| if b == 0 { 0 } else { b.div_ceil(page) * page };
        let r = rows.min(max_seq) as u64;
        let pool_rows = if full_indexer && kpool == 4 {
            rows.div_ceil(4).min(max_seq / 4 + 2) as u64
        } else {
            0
        };
        let mut total = match kv_mode {
            KvMode::Bf16 => round_p(r.saturating_mul(576 * 2)),
            KvMode::Bf12 => round_p(r.saturating_mul(864)),
            KvMode::Fp8 => round_p(r.saturating_mul(128 * 4))
                .saturating_add(round_p(r.saturating_mul(4)))
                .saturating_add(if has_rope { round_p(r.saturating_mul(64 * 2)) } else { 0 }),
            KvMode::Nvfp4 => round_p(r.saturating_mul(288))
                .saturating_add(if has_rope { round_p(r.saturating_mul(64 * 2)) } else { 0 }),
        };
        if full_indexer {
            total = total.saturating_add(round_p(r.saturating_mul(128 * 2)));
            if kpool == 4 {
                total = total
                    .saturating_add(round_p(r.saturating_mul(128 * 2)))
                    .saturating_add(round_p(pool_rows.saturating_mul(128 * 2)));
            }
        }
        total
    }

    pub fn alloc(
        dev: &Arc<CudaDevice>,
        max_seq: usize,
        kv_mode: KvMode,
        full_indexer: bool,
        kpool: usize,
        has_rope: bool,
    ) -> Result<Self> {
        let (kv_bf16, kv_bf12, kv_fp8_u32, kv_fp8_sc, kv_nvfp4, kv_rope_bf16) = match kv_mode {
            KvMode::Bf16 => (Some(KvBuf::owned(dev.alloc_zeros::<u16>(max_seq * 576)?)), None, None, None, None, None),
            KvMode::Bf12 => (None, Some(KvBuf::owned(dev.alloc_zeros::<u8>(max_seq * 864)?)), None, None, None, None),
            KvMode::Fp8 => (
                None,
                None,
                Some(KvBuf::owned(dev.alloc_zeros::<u32>(max_seq * 128)?)),
                Some(KvBuf::owned(dev.alloc_zeros::<f32>(max_seq)?)),
                None,
                if has_rope {
                    Some(KvBuf::owned(dev.alloc_zeros::<u16>(max_seq * 64)?))
                } else {
                    None
                },
            ),
            KvMode::Nvfp4 => (
                None,
                None,
                None,
                None,
                Some(KvBuf::owned(dev.alloc_zeros::<u8>(max_seq * 288)?)),
                if has_rope {
                    Some(KvBuf::owned(dev.alloc_zeros::<u16>(max_seq * 64)?))
                } else {
                    None
                },
            ),
        };
        let idx_k_cache = if full_indexer {
            Some(KvBuf::owned(dev.alloc_zeros::<u16>(max_seq * 128)?))
        } else {
            None
        };
        let (idx_gate_cache, idx_pool_cache) = if full_indexer && kpool == 4 {
            (
                Some(KvBuf::owned(dev.alloc_zeros::<u16>(max_seq * 128)?)),
                Some(KvBuf::owned(dev.alloc_zeros::<u16>((max_seq / 4 + 2) * 128)?)),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            kv_bf16,
            kv_bf12,
            kv_fp8_u32,
            kv_fp8_sc,
            kv_nvfp4,
            kv_rope_bf16,
            idx_k_cache,
            idx_gate_cache,
            idx_pool_cache,
        })
    }

    /// Reserve all positional planes for `slot` on a shared `PlanePool` (every plane 2 MiB-aligned).
    pub fn alloc_on_pool(
        dev: &Arc<CudaDevice>,
        pool: &mut PlanePool,
        slot: usize,
        max_seq: usize,
        kv_mode: KvMode,
        full_indexer: bool,
        kpool: usize,
        has_rope: bool,
    ) -> Result<Self> {
        let (kv_bf16, kv_bf12, kv_fp8_u32, kv_fp8_sc, kv_nvfp4, kv_rope_bf16) = match kv_mode {
            KvMode::Bf16 => {
                let a = pool.reserve_slot_linear(slot, 1, max_seq, 576 * 2, 1, true)?;
                (Some(unsafe { KvBuf::from_vmm(dev, a, max_seq * 576) }), None, None, None, None, None)
            }
            KvMode::Bf12 => {
                let a = pool.reserve_slot_linear(slot, 1, max_seq, 864, 1, true)?;
                (None, Some(unsafe { KvBuf::from_vmm(dev, a, max_seq * 864) }), None, None, None, None)
            }
            KvMode::Fp8 => {
                let qa = pool.reserve_slot_linear(slot, 1, max_seq, 128 * 4, 1, true)?;
                let sa = pool.reserve_slot_linear(slot, 1, max_seq, 4, 1, true)?;
                let ra = if has_rope {
                    let a = pool.reserve_slot_linear(slot, 1, max_seq, 64 * 2, 1, true)?;
                    Some(unsafe { KvBuf::from_vmm(dev, a, max_seq * 64) })
                } else {
                    None
                };
                (
                    None,
                    None,
                    Some(unsafe { KvBuf::from_vmm(dev, qa, max_seq * 128) }),
                    Some(unsafe { KvBuf::from_vmm(dev, sa, max_seq) }),
                    None,
                    ra,
                )
            }
            KvMode::Nvfp4 => {
                let qa = pool.reserve_slot_linear(slot, 1, max_seq, 288, 1, true)?;
                let ra = if has_rope {
                    let a = pool.reserve_slot_linear(slot, 1, max_seq, 64 * 2, 1, true)?;
                    Some(unsafe { KvBuf::from_vmm(dev, a, max_seq * 64) })
                } else {
                    None
                };
                (
                    None,
                    None,
                    None,
                    None,
                    Some(unsafe { KvBuf::from_vmm(dev, qa, max_seq * 288) }),
                    ra,
                )
            }
        };
        let idx_k_cache = if full_indexer {
            let a = pool.reserve_slot_linear(slot, 1, max_seq, 128 * 2, 1, true)?;
            Some(unsafe { KvBuf::from_vmm(dev, a, max_seq * 128) })
        } else {
            None
        };
        let (idx_gate_cache, idx_pool_cache) = if full_indexer && kpool == 4 {
            let ga = pool.reserve_slot_linear(slot, 1, max_seq, 128 * 2, 1, true)?;
            let pool_cap = max_seq / 4 + 2;
            let pa = pool.reserve_slot_linear(slot, 1, pool_cap, 128 * 2, 4, true)?;
            (
                Some(unsafe { KvBuf::from_vmm(dev, ga, max_seq * 128) }),
                Some(unsafe { KvBuf::from_vmm(dev, pa, pool_cap * 128) }),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            kv_bf16,
            kv_bf12,
            kv_fp8_u32,
            kv_fp8_sc,
            kv_nvfp4,
            kv_rope_bf16,
            idx_k_cache,
            idx_gate_cache,
            idx_pool_cache,
        })
    }

    #[inline]
    pub fn kv_bf16_ptr(&self) -> u64 {
        self.kv_bf16.as_ref().map(|b| dp(b)).unwrap_or(0)
    }

    #[inline]
    pub fn kv_bf12_ptr(&self) -> u64 {
        self.kv_bf12.as_ref().map(|b| dp(b)).unwrap_or(0)
    }

    #[inline]
    pub fn kv_fp8_u32_ptr(&self) -> u64 {
        self.kv_fp8_u32.as_ref().map(|b| dp(b)).unwrap_or(0)
    }

    #[inline]
    pub fn kv_fp8_sc_ptr(&self) -> u64 {
        self.kv_fp8_sc.as_ref().map(|b| dp(b)).unwrap_or(0)
    }

    #[inline]
    pub fn kv_nvfp4_ptr(&self) -> u64 {
        self.kv_nvfp4.as_ref().map(|b| dp(b)).unwrap_or(0)
    }

    #[inline]
    pub fn kv_rope_bf16_ptr(&self) -> u64 {
        self.kv_rope_bf16.as_ref().map(|b| dp(b)).unwrap_or(0)
    }

    #[inline]
    pub fn is_fp8(&self) -> bool {
        self.kv_fp8_u32.is_some()
    }

    #[inline]
    pub fn is_nvfp4(&self) -> bool {
        self.kv_nvfp4.is_some()
    }

    /// Bytes allocated for `(trunk_kv, indexer_keys)` in this MLA cache layer.
    pub fn allocated_bytes(&self) -> (u64, u64) {
        let kv = self.kv_bf16.as_ref().map_or(0, |s| (s.len() * 2) as u64)
            .saturating_add(self.kv_bf12.as_ref().map_or(0, |s| s.len() as u64))
            .saturating_add(self.kv_fp8_u32.as_ref().map_or(0, |s| (s.len() * 4) as u64))
            .saturating_add(self.kv_fp8_sc.as_ref().map_or(0, |s| (s.len() * 4) as u64))
            .saturating_add(self.kv_nvfp4.as_ref().map_or(0, |s| s.len() as u64))
            .saturating_add(self.kv_rope_bf16.as_ref().map_or(0, |s| (s.len() * 2) as u64));
        let idx = self.idx_k_cache.as_ref().map_or(0, |s| (s.len() * 2) as u64)
            .saturating_add(self.idx_gate_cache.as_ref().map_or(0, |s| (s.len() * 2) as u64))
            .saturating_add(self.idx_pool_cache.as_ref().map_or(0, |s| (s.len() * 2) as u64));
        (kv, idx)
    }
}

pub struct KdaLayerState {
    pub q_conv: CudaSlice<u16>, // [3 * C_local] BF16
    pub k_conv: CudaSlice<u16>, // [3 * C_local] BF16
    pub v_conv: CudaSlice<u16>, // [3 * C_local] BF16
    pub rec_s: CudaSlice<f32>,  // [H_kda_local * 16384] F32
}

pub enum LayerState {
    Kda {
        kda_ord: usize,
        st: KdaLayerState,
    },
    Mla(MlaCache),
}

pub struct Glm53SequenceState {
    pub kv_mode: KvMode,
    pub max_seq_len: usize,
    pub seq_len: usize,
    pub mtp_seq_len: usize,
    /// Number of committed KDA rank-1 journal entries pending materialization in `sc.j_{sk,sg,delta}_slab`.
    pub kda_j_len: usize,
    pub layers: Vec<LayerState>,
    pub mtp_mla: Option<MlaCache>,
    pub n_kda: usize,
    pub n_mla: usize,
    pub mla_has_kpool4: bool,
    pub mla_has_rope: bool,
    // Device pointer tables for 1-launch `glm53_kda_rollback_all` / `glm53_kda_commit_tree_path_all`
    pub kda_rec_ptrs: CudaSlice<u64>,
    pub kda_q_conv_ptrs: CudaSlice<u64>,
    pub kda_k_conv_ptrs: CudaSlice<u64>,
    pub kda_v_conv_ptrs: CudaSlice<u64>,
    // Device pointer tables for 1-launch `glm53_dsa_compact_tree_rows` / `glm53_dsa_idx_build_kpool_all`
    pub mla_kv_ptrs: CudaSlice<u64>,
    pub mla_kv_sc_ptrs: CudaSlice<u64>,
    pub mla_kv_rope_ptrs: CudaSlice<u64>,
    pub mla_idx_k_ptrs: CudaSlice<u64>,
    pub mla_idx_gate_ptrs: CudaSlice<u64>,
    pub mla_idx_pool_ptrs: CudaSlice<u64>,
}

/// On-device snapshot of `row_start..seq_len` prefix state stored inside `prefix_pool::Pool`
/// (uses `cuMemcpyDtoDAsync_v2` at full unified LPDDR5X DMA bandwidth instead of host bounce copies).
/// Under `PFXPOOL2` parent-child sharing, rows `0..row_start` live in the parent chain while
/// `mla_*` buffers hold only delta rows `row_start..seq_len` and `kda_states` holds the full leaf recurrent state.
pub struct KvSnapshot {
    pub row_start: usize,
    pub seq_len: usize,
    pub kv_mode: KvMode,
    pub mla_kv: Vec<Option<CudaSlice<u8>>>,
    pub mla_kv_sc: Vec<Option<CudaSlice<f32>>>,
    pub mla_kv_rope: Vec<Option<CudaSlice<u16>>>,
    pub mla_idx_k: Vec<Option<CudaSlice<u16>>>,
    pub mla_idx_gate: Vec<Option<CudaSlice<u16>>>,
    pub mla_idx_pool: Vec<Option<CudaSlice<u16>>>,
    pub kda_states: Vec<(CudaSlice<u16>, CudaSlice<u16>, CudaSlice<u16>, CudaSlice<f32>)>,
    pub byte_cost: usize,
}

impl Glm53SequenceState {
    /// Bytes allocated for `(trunk_kv, indexer_keys, draft_head)` in this sequence slot.
    pub fn kv_allocated_bytes(&self) -> (u64, u64, u64) {
        let mut trunk = 0u64;
        let mut idx = 0u64;
        for l in &self.layers {
            if let LayerState::Mla(m) = l {
                let (tk, ik) = m.allocated_bytes();
                trunk = trunk.saturating_add(tk);
                idx = idx.saturating_add(ik);
            }
        }
        let draft = self.mtp_mla.as_ref().map_or(0, |m| {
            let (tk, ik) = m.allocated_bytes();
            tk.saturating_add(ik)
        });
        (trunk, idx, draft)
    }

    /// Exact 2 MiB-aligned physical VMM bytes for `rows` tokens of one MLA(+indexer) layer,
    /// matching the separate per-tensor `reserve_slot_linear` segments in [`Self::alloc_on_pool`].
    pub fn vmm_bytes_for_rows(
        rows: usize,
        max_seq: usize,
        kv_mode: KvMode,
        full_indexer: bool,
        kpool: usize,
        has_rope: bool,
    ) -> u64 {
        if rows == 0 {
            return 0;
        }
        let page = crate::kv_vmm::PAGE as u64;
        let round_p = |b: u64| if b == 0 { 0 } else { b.div_ceil(page) * page };
        let r = rows.min(max_seq) as u64;
        let pool_rows = if full_indexer && kpool == 4 {
            rows.div_ceil(4).min(max_seq / 4 + 2) as u64
        } else {
            0
        };
        let mut total = match kv_mode {
            KvMode::Bf16 => round_p(r.saturating_mul(576 * 2)),
            KvMode::Bf12 => round_p(r.saturating_mul(864)),
            KvMode::Fp8 => round_p(r.saturating_mul(128 * 4))
                .saturating_add(round_p(r.saturating_mul(4)))
                .saturating_add(if has_rope { round_p(r.saturating_mul(64 * 2)) } else { 0 }),
            KvMode::Nvfp4 => round_p(r.saturating_mul(288))
                .saturating_add(if has_rope { round_p(r.saturating_mul(64 * 2)) } else { 0 }),
        };
        if full_indexer {
            total = total.saturating_add(round_p(r.saturating_mul(128 * 2)));
            if kpool == 4 {
                total = total
                    .saturating_add(round_p(r.saturating_mul(128 * 2)))
                    .saturating_add(round_p(pool_rows.saturating_mul(128 * 2)));
            }
        }
        total
    }

    pub fn alloc(
        dev: &Arc<CudaDevice>,
        cfg: &Glm53Config,
        shard: &Glm53Shard,
        max_seq_len: usize,
        kv_mode: KvMode,
        enable_mtp: bool,
    ) -> Result<Self> {
        Self::alloc_inner(dev, cfg, shard, max_seq_len, kv_mode, enable_mtp, None, 0)
    }

    /// Allocate serving slots with optional shared `--kv-pool lazy|full` backing all MLA & indexer
    /// positional planes. When VMM engages, all `max_batch` virtual slots are pre-registered on ONE
    /// `PlanePool` (zero physical MLA bytes past boot floor until mapped!); when off or fallback,
    /// returns `[slot 0]` preserving existing lazy-slot allocation.
    #[allow(clippy::too_many_arguments)]
    pub fn estimate_slot_bytes(
        cfg: &Glm53Config,
        shard: &Glm53Shard,
        max_seq_len: usize,
        kv_mode: KvMode,
        enable_mtp: bool,
    ) -> u64 {
        let mut n_kda = 0u64;
        let mut mla_bytes = 0u64;
        for &ak in &cfg.attn_kinds {
            match ak {
                LayerAttnKind::Kda => n_kda += 1,
                LayerAttnKind::Mla {
                    full_indexer,
                    kpool,
                    has_rope,
                } => {
                    mla_bytes = mla_bytes.saturating_add(MlaCache::estimate_bytes(
                        max_seq_len,
                        kv_mode,
                        full_indexer,
                        kpool,
                        has_rope,
                    ));
                }
            }
        }
        if enable_mtp {
            if let Some(LayerAttnKind::Mla {
                full_indexer,
                kpool,
                has_rope,
            }) = cfg.mtp_attn_kind
            {
                mla_bytes = mla_bytes.saturating_add(MlaCache::estimate_bytes(
                    max_seq_len,
                    kv_mode,
                    full_indexer,
                    kpool,
                    has_rope,
                ));
            }
        }
        let kda_bytes = n_kda.saturating_mul(
            (shard.n_kda_heads_local() as u64) * 16384 * 4
                + (3 * 3 * shard.kda_channels_local() as u64) * 2,
        );
        mla_bytes.saturating_add(kda_bytes)
    }

    pub fn estimate_boot_bytes(
        cfg: &Glm53Config,
        shard: &Glm53Shard,
        max_batch: usize,
        max_seq_len: usize,
        kv_mode: KvMode,
        enable_mtp: bool,
        allow_vmm: bool,
    ) -> u64 {
        let vmm_mode = if allow_vmm {
            crate::kv_vmm::mode_from_opts()
        } else {
            None
        };
        Self::estimate_boot_bytes_for_mode(
            cfg,
            shard,
            max_batch,
            max_seq_len,
            kv_mode,
            enable_mtp,
            vmm_mode,
        )
    }

    /// Exact 2 MiB-aligned physical VMM backing bytes for `rows` tokens across all MLA(+MTP)
    /// layers of one `Glm53SequenceState` slot.
    pub fn estimate_vmm_slot_bytes(
        cfg: &Glm53Config,
        max_seq_len: usize,
        rows: usize,
        kv_mode: KvMode,
        enable_mtp: bool,
    ) -> u64 {
        let mut sum = 0u64;
        for &ak in &cfg.attn_kinds {
            if let LayerAttnKind::Mla { full_indexer, kpool, has_rope } = ak {
                sum = sum.saturating_add(MlaCache::vmm_bytes_for_rows(
                    rows, max_seq_len, kv_mode, full_indexer, kpool, has_rope,
                ));
            }
        }
        if enable_mtp {
            if let Some(LayerAttnKind::Mla { full_indexer, kpool, has_rope }) = cfg.mtp_attn_kind {
                sum = sum.saturating_add(MlaCache::vmm_bytes_for_rows(
                    rows, max_seq_len, kv_mode, full_indexer, kpool, has_rope,
                ));
            }
        }
        sum
    }

    /// Single source of truth for `PlanePool` sizing (`(floor_rows, pool_bytes)`):
    /// - Under `Mode::Lazy`, sets `floor_rows = 0` (`sched` + `tp::launch` map active lanes
    ///   transactionally via `PlanePool::ensure` on admission/decode, leaving 0 MiB pinned on
    ///   idle lanes), and when `--kv-pool-gb` is omitted (`None`), auto-sizes a finite physical
    ///   pool (`cap = 6 GiB`, always covering >= 1 full `max_seq_len` lane + `512 MiB` margin,
    ///   and bounded by `slots * one_lane`) instead of letting `KvVmm::new(..., None)` trigger
    ///   `cover_all = true` (~90 GiB eager `cuMemCreate` across 32 slots at 256K).
    /// - Under `Mode::Full`, passes `(0, None)` so `KvVmm` maps all slots eagerly.
    pub(crate) fn resolve_vmm_pool_spec(
        cfg: &Glm53Config,
        slots: usize,
        max_seq_len: usize,
        kv_mode: KvMode,
        enable_mtp: bool,
        mode: crate::kv_vmm::Mode,
        explicit_pool_bytes: Option<usize>,
    ) -> (usize, Option<usize>) {
        match mode {
            crate::kv_vmm::Mode::Full => (0, None),
            crate::kv_vmm::Mode::Lazy => {
                let floor_rows = 0usize;
                let pool_b = match explicit_pool_bytes {
                    Some(pb) => pb,
                    None => {
                        let page = crate::kv_vmm::PAGE as u64;
                        let one_lane = Self::estimate_vmm_slot_bytes(
                            cfg,
                            max_seq_len,
                            max_seq_len,
                            kv_mode,
                            enable_mtp,
                        );
                        let all_slots = (slots.max(1) as u64).saturating_mul(one_lane);
                        let min_workable = one_lane.saturating_add(512u64 << 20);
                        let cap = (6u64 << 30).max(min_workable);
                        let target = all_slots.min(cap).max(page);
                        (target.div_ceil(page) * page) as usize
                    }
                };
                (floor_rows, Some(pool_b))
            }
        }
    }

    pub fn estimate_boot_bytes_for_mode(
        cfg: &Glm53Config,
        shard: &Glm53Shard,
        max_batch: usize,
        max_seq_len: usize,
        kv_mode: KvMode,
        enable_mtp: bool,
        vmm_mode: Option<crate::kv_vmm::Mode>,
    ) -> u64 {
        Self::estimate_boot_bytes_for_mode_and_pool(
            cfg,
            shard,
            max_batch,
            max_seq_len,
            kv_mode,
            enable_mtp,
            vmm_mode,
            crate::kv_vmm::pool_bytes_from_opts(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn estimate_boot_bytes_for_mode_and_pool(
        cfg: &Glm53Config,
        shard: &Glm53Shard,
        max_batch: usize,
        max_seq_len: usize,
        kv_mode: KvMode,
        enable_mtp: bool,
        vmm_mode: Option<crate::kv_vmm::Mode>,
        explicit_pool_bytes: Option<usize>,
    ) -> u64 {
        let slots_n = max_batch.max(1) as u64;
        let per_slot = Self::estimate_slot_bytes(cfg, shard, max_seq_len, kv_mode, enable_mtp);
        if let Some(mode) = vmm_mode {
            if mode == crate::kv_vmm::Mode::Lazy {
                let n_kda = cfg
                    .attn_kinds
                    .iter()
                    .filter(|ak| matches!(ak, LayerAttnKind::Kda))
                    .count() as u64;
                let kda_only = n_kda.saturating_mul(
                    (shard.n_kda_heads_local() as u64) * 16384 * 4
                        + (3 * 3 * shard.kda_channels_local() as u64) * 2,
                );
                let (floor_rows, pool_opt) = Self::resolve_vmm_pool_spec(
                    cfg,
                    max_batch.max(1),
                    max_seq_len,
                    kv_mode,
                    enable_mtp,
                    mode,
                    explicit_pool_bytes,
                );
                let floor_extent = if floor_rows == 0 {
                    0
                } else {
                    floor_rows.saturating_add(crate::kv_vmm::planes::DEFAULT_MARGIN_ROWS)
                };
                let floor_vmm = slots_n.saturating_mul(Self::estimate_vmm_slot_bytes(
                    cfg,
                    max_seq_len,
                    floor_extent,
                    kv_mode,
                    enable_mtp,
                ));
                let pool_b = (pool_opt.unwrap_or(0) as u64)
                    .max(floor_vmm)
                    .saturating_add(crate::kv_vmm::PAGE as u64);
                return slots_n.saturating_mul(kda_only).saturating_add(pool_b);
            }
            return slots_n.saturating_mul(per_slot);
        }
        // Standard eager boot allocates 1 initial slot [s0]; remaining slots grow lazily on admission.
        per_slot
    }

    pub fn alloc_serve_slots(
        dev: &Arc<CudaDevice>,
        cfg: &Glm53Config,
        shard: &Glm53Shard,
        max_batch: usize,
        max_seq_len: usize,
        kv_mode: KvMode,
        enable_mtp: bool,
        allow_vmm: bool,
    ) -> Result<(Vec<Self>, Option<PlanePool>)> {
        let slots_n = max_batch.max(1);
        let vmm_mode = if allow_vmm {
            crate::kv_vmm::mode_from_opts()
        } else {
            None
        };
        let explicit_pool = crate::kv_vmm::pool_bytes_from_opts();
        let est_bytes = Self::estimate_boot_bytes_for_mode_and_pool(
            cfg,
            shard,
            slots_n,
            max_seq_len,
            kv_mode,
            enable_mtp,
            vmm_mode,
            explicit_pool,
        );
        crate::memwatch::check_boot_kv_fit(
            "glm53",
            if vmm_mode.is_some() { slots_n } else { 1 },
            max_seq_len,
            est_bytes,
            crate::memwatch::default_boot_headroom_bytes(shard.world <= 1),
        )?;
        if let Some(mode) = vmm_mode {
            let (floor, resolved_pool_bytes) = Self::resolve_vmm_pool_spec(
                cfg,
                slots_n,
                max_seq_len,
                kv_mode,
                enable_mtp,
                mode,
                explicit_pool,
            );
            match PlanePool::new(
                dev.clone(),
                mode,
                resolved_pool_bytes,
                slots_n,
                max_seq_len,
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
                                max_seq_len,
                                kv_mode,
                                enable_mtp,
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
                                &format!("glm53 --kv-pool fell back to standard KV allocation: {e:#}"),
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
                        &format!("glm53 --kv-pool fell back to standard KV allocation: {e:#}"),
                    );
                }
            }
        }
        let s0 = Self::alloc(dev, cfg, shard, max_seq_len, kv_mode, enable_mtp)?;
        Ok((vec![s0], None))
    }

    #[allow(clippy::too_many_arguments)]
    fn alloc_inner(
        dev: &Arc<CudaDevice>,
        cfg: &Glm53Config,
        shard: &Glm53Shard,
        max_seq_len: usize,
        kv_mode: KvMode,
        enable_mtp: bool,
        mut pool: Option<&mut PlanePool>,
        slot: usize,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut rec_ptrs = Vec::new();
        let mut qc_ptrs = Vec::new();
        let mut kc_ptrs = Vec::new();
        let mut vc_ptrs = Vec::new();
        let mut mla_kv_ptrs_h = Vec::new();
        let mut mla_kv_sc_ptrs_h = Vec::new();
        let mut mla_kv_rope_ptrs_h = Vec::new();
        let mut mla_idx_k_ptrs_h = Vec::new();
        let mut mla_idx_gate_ptrs_h = Vec::new();
        let mut mla_idx_pool_ptrs_h = Vec::new();
        let mut mla_has_kpool4 = false;
        let mut mla_has_rope = false;
        let c_loc = shard.kda_channels_local();
        let nkda_loc = shard.n_kda_heads_local();

        let mut kda_ord = 0usize;
        for &ak in &cfg.attn_kinds {
            match ak {
                LayerAttnKind::Kda => {
                    let st = KdaLayerState {
                        q_conv: dev.alloc_zeros::<u16>(3 * c_loc)?,
                        k_conv: dev.alloc_zeros::<u16>(3 * c_loc)?,
                        v_conv: dev.alloc_zeros::<u16>(3 * c_loc)?,
                        rec_s: dev.alloc_zeros::<f32>(nkda_loc * 16384)?,
                    };
                    rec_ptrs.push(dp(&st.rec_s));
                    qc_ptrs.push(dp(&st.q_conv));
                    kc_ptrs.push(dp(&st.k_conv));
                    vc_ptrs.push(dp(&st.v_conv));
                    layers.push(LayerState::Kda { kda_ord, st });
                    kda_ord += 1;
                }
                LayerAttnKind::Mla {
                    full_indexer,
                    kpool,
                    has_rope,
                } => {
                    let mc = match pool.as_deref_mut() {
                        Some(p) => MlaCache::alloc_on_pool(
                            dev, p, slot, max_seq_len, kv_mode, full_indexer, kpool, has_rope,
                        )?,
                        None => MlaCache::alloc(dev, max_seq_len, kv_mode, full_indexer, kpool, has_rope)?,
                    };
                    let kv_p = match kv_mode {
                        KvMode::Bf16 => mc.kv_bf16_ptr(),
                        KvMode::Bf12 => mc.kv_bf12_ptr(),
                        KvMode::Fp8 => mc.kv_fp8_u32_ptr(),
                        KvMode::Nvfp4 => mc.kv_nvfp4_ptr(),
                    };
                    mla_kv_ptrs_h.push(kv_p);
                    mla_kv_sc_ptrs_h.push(mc.kv_fp8_sc_ptr());
                    mla_kv_rope_ptrs_h.push(mc.kv_rope_bf16_ptr());
                    mla_idx_k_ptrs_h.push(mc.idx_k_cache.as_ref().map(|b| dp(b)).unwrap_or(0));
                    mla_idx_gate_ptrs_h.push(mc.idx_gate_cache.as_ref().map(|b| dp(b)).unwrap_or(0));
                    mla_idx_pool_ptrs_h.push(mc.idx_pool_cache.as_ref().map(|b| dp(b)).unwrap_or(0));
                    if full_indexer && kpool == 4 {
                        mla_has_kpool4 = true;
                    }
                    if has_rope {
                        mla_has_rope = true;
                    }
                    layers.push(LayerState::Mla(mc));
                }
            }
        }

        let mtp_mla = if enable_mtp {
            if let Some(LayerAttnKind::Mla {
                full_indexer,
                kpool,
                has_rope,
            }) = cfg.mtp_attn_kind
            {
                let mc = match pool.as_deref_mut() {
                    Some(p) => MlaCache::alloc_on_pool(
                        dev, p, slot, max_seq_len, kv_mode, full_indexer, kpool, has_rope,
                    )?,
                    None => MlaCache::alloc(dev, max_seq_len, kv_mode, full_indexer, kpool, has_rope)?,
                };
                Some(mc)
            } else {
                None
            }
        } else {
            None
        };

        let n_kda = kda_ord;
        let n_mla = mla_kv_ptrs_h.len();
        let pad_empty = |v: Vec<u64>| if v.is_empty() { vec![0u64] } else { v };
        let kda_rec_ptrs = dev.htod_sync_copy(&pad_empty(rec_ptrs))?;
        let kda_q_conv_ptrs = dev.htod_sync_copy(&pad_empty(qc_ptrs))?;
        let kda_k_conv_ptrs = dev.htod_sync_copy(&pad_empty(kc_ptrs))?;
        let kda_v_conv_ptrs = dev.htod_sync_copy(&pad_empty(vc_ptrs))?;
        let mla_kv_ptrs = dev.htod_sync_copy(&pad_empty(mla_kv_ptrs_h))?;
        let mla_kv_sc_ptrs = dev.htod_sync_copy(&pad_empty(mla_kv_sc_ptrs_h))?;
        let mla_kv_rope_ptrs = dev.htod_sync_copy(&pad_empty(mla_kv_rope_ptrs_h))?;
        let mla_idx_k_ptrs = dev.htod_sync_copy(&pad_empty(mla_idx_k_ptrs_h))?;
        let mla_idx_gate_ptrs = dev.htod_sync_copy(&pad_empty(mla_idx_gate_ptrs_h))?;
        let mla_idx_pool_ptrs = dev.htod_sync_copy(&pad_empty(mla_idx_pool_ptrs_h))?;

        Ok(Self {
            kv_mode,
            max_seq_len,
            seq_len: 0,
            mtp_seq_len: 0,
            kda_j_len: 0,
            layers,
            mtp_mla,
            n_kda,
            n_mla,
            mla_has_kpool4,
            mla_has_rope,
            kda_rec_ptrs,
            kda_q_conv_ptrs,
            kda_k_conv_ptrs,
            kda_v_conv_ptrs,
            mla_kv_ptrs,
            mla_kv_sc_ptrs,
            mla_kv_rope_ptrs,
            mla_idx_k_ptrs,
            mla_idx_gate_ptrs,
            mla_idx_pool_ptrs,
        })
    }

    pub fn reset(&mut self, kernels: &Glm53Kernels, shard: &Glm53Shard) -> Result<()> {
        self.seq_len = 0;
        self.mtp_seq_len = 0;
        self.kda_j_len = 0;
        let c_loc = shard.kda_channels_local();
        let nkda_loc = shard.n_kda_heads_local();
        for ls in &self.layers {
            if let LayerState::Kda { st, .. } = ls {
                kernels.memset_zero(dp(&st.q_conv), 3 * c_loc * 2)?;
                kernels.memset_zero(dp(&st.k_conv), 3 * c_loc * 2)?;
                kernels.memset_zero(dp(&st.v_conv), 3 * c_loc * 2)?;
                kernels.memset_zero(dp(&st.rec_s), nkda_loc * 16384 * 4)?;
            }
        }
        Ok(())
    }

    /// Stable per-slot device address tag for CUDA graph keying across multiple batch slots!
    #[inline]
    pub fn state_tag(&self) -> u64 {
        match self.layers.first() {
            Some(LayerState::Kda { st, .. }) => dp(&st.rec_s),
            Some(LayerState::Mla(mc)) => {
                if mc.kv_nvfp4.is_some() {
                    mc.kv_nvfp4_ptr()
                } else if mc.kv_fp8_u32.is_some() {
                    mc.kv_fp8_u32_ptr()
                } else if mc.kv_bf12.is_some() {
                    mc.kv_bf12_ptr()
                } else {
                    mc.kv_bf16_ptr()
                }
            }
            None => 0,
        }
    }

    /// Pin hot compressed MLA KV cache / recurrent state window in SM121a persisting L2 (`l2_pin::`).
    pub fn apply_l2_pin(&self, dev: &Arc<CudaDevice>, kernels: &Glm53Kernels) {
        if crate::l2_pin::init_persisting_l2(dev) == 0 {
            return;
        }
        for ls in &self.layers {
            match ls {
                LayerState::Kda { st, .. } => {
                    let _ = crate::l2_pin::pin_stream_window(
                        kernels.stream,
                        dp(&st.rec_s),
                        crate::l2_pin::target_bytes(),
                        1.0,
                    );
                    return;
                }
                LayerState::Mla(mc) => {
                    let ptr = if mc.kv_nvfp4.is_some() {
                        mc.kv_nvfp4_ptr()
                    } else if mc.kv_fp8_u32.is_some() {
                        mc.kv_fp8_u32_ptr()
                    } else if mc.kv_bf12.is_some() {
                        mc.kv_bf12_ptr()
                    } else {
                        mc.kv_bf16_ptr()
                    };
                    let _ = crate::l2_pin::pin_stream_window(
                        kernels.stream,
                        ptr,
                        crate::l2_pin::target_bytes(),
                        1.0,
                    );
                    return;
                }
            }
        }
    }

    pub fn save_snapshot(&self, dev: &Arc<CudaDevice>, kernels: &Glm53Kernels) -> Result<KvSnapshot> {
        self.save_snapshot_from(dev, kernels, 0)
    }

    /// Capture an on-device prefix snapshot storing full leaf KDA recurrent state and ONLY delta
    /// positional MLA + indexer rows `[row_start..self.seq_len)` (`PFXPOOL2` parent row sharing).
    pub fn save_snapshot_from(
        &self,
        dev: &Arc<CudaDevice>,
        kernels: &Glm53Kernels,
        row_start: usize,
    ) -> Result<KvSnapshot> {
        anyhow::ensure!(
            self.kda_j_len == 0,
            "save_snapshot called with {} unflushed KDA journal steps (call flush_kda_journal first)",
            self.kda_j_len
        );
        let sl = self.seq_len;
        anyhow::ensure!(
            row_start <= sl,
            "save_snapshot_from: row_start {row_start} > seq_len {sl}"
        );
        anyhow::ensure!(
            !self.mla_has_kpool4 || row_start % 4 == 0,
            "save_snapshot_from: row_start {row_start} must be 4-aligned when kpool4 is active"
        );
        dev.bind_to_thread()?;
        let n_rows = sl - row_start;
        let p_start = row_start / 4;
        let p_end = sl / 4;
        let np = p_end.saturating_sub(p_start);
        let mut mla_kv = Vec::new();
        let mut mla_kv_sc = Vec::new();
        let mut mla_kv_rope = Vec::new();
        let mut mla_idx_k = Vec::new();
        let mut mla_idx_gate = Vec::new();
        let mut mla_idx_pool = Vec::new();
        let mut kda_states = Vec::new();
        let mut byte_cost = 0usize;

        for ls in &self.layers {
            match ls {
                LayerState::Kda { st, .. } => {
                    let qc = unsafe { dev.alloc::<u16>(st.q_conv.len())? };
                    let kc = unsafe { dev.alloc::<u16>(st.k_conv.len())? };
                    let vc = unsafe { dev.alloc::<u16>(st.v_conv.len())? };
                    let rs = unsafe { dev.alloc::<f32>(st.rec_s.len())? };
                    kernels.dtod_async(dp(&qc), dp(&st.q_conv), st.q_conv.len() * 2)?;
                    kernels.dtod_async(dp(&kc), dp(&st.k_conv), st.k_conv.len() * 2)?;
                    kernels.dtod_async(dp(&vc), dp(&st.v_conv), st.v_conv.len() * 2)?;
                    kernels.dtod_async(dp(&rs), dp(&st.rec_s), st.rec_s.len() * 4)?;
                    byte_cost += (qc.len() + kc.len() + vc.len()) * 2 + rs.len() * 4;
                    kda_states.push((qc, kc, vc, rs));
                }
                LayerState::Mla(mc) => {
                    let (row_b, kv_src) = if mc.kv_nvfp4.is_some() {
                        (288usize, mc.kv_nvfp4_ptr())
                    } else if mc.kv_fp8_u32.is_some() {
                        (512usize, mc.kv_fp8_u32_ptr())
                    } else if mc.kv_bf12.is_some() {
                        (864usize, mc.kv_bf12_ptr())
                    } else {
                        (1152usize, mc.kv_bf16_ptr())
                    };
                    let kv_bytes = n_rows * row_b;
                    if kv_bytes > 0 && kv_src != 0 {
                        let dst = unsafe { dev.alloc::<u8>(kv_bytes)? };
                        kernels.dtod_async(dp(&dst), kv_src + (row_start * row_b) as u64, kv_bytes)?;
                        byte_cost += kv_bytes;
                        mla_kv.push(Some(dst));
                    } else {
                        mla_kv.push(None);
                    }
                    let sc_snap = match &mc.kv_fp8_sc {
                        Some(s) if n_rows > 0 => {
                            let dst = unsafe { dev.alloc::<f32>(n_rows)? };
                            kernels.dtod_async(dp(&dst), dp(s) + (row_start * 4) as u64, n_rows * 4)?;
                            byte_cost += n_rows * 4;
                            Some(dst)
                        }
                        _ => None,
                    };
                    let rp_snap = match &mc.kv_rope_bf16 {
                        Some(s) if n_rows > 0 => {
                            let n = n_rows * 64;
                            let dst = unsafe { dev.alloc::<u16>(n)? };
                            kernels.dtod_async(dp(&dst), dp(s) + (row_start * 64 * 2) as u64, n * 2)?;
                            byte_cost += n * 2;
                            Some(dst)
                        }
                        _ => None,
                    };
                    mla_kv_sc.push(sc_snap);
                    mla_kv_rope.push(rp_snap);

                    let ik = match &mc.idx_k_cache {
                        Some(s) if n_rows > 0 => {
                            let n = n_rows * 128;
                            let dst = unsafe { dev.alloc::<u16>(n)? };
                            kernels.dtod_async(dp(&dst), dp(s) + (row_start * 128 * 2) as u64, n * 2)?;
                            byte_cost += n * 2;
                            Some(dst)
                        }
                        _ => None,
                    };
                    let ig = match &mc.idx_gate_cache {
                        Some(s) if n_rows > 0 => {
                            let n = n_rows * 128;
                            let dst = unsafe { dev.alloc::<u16>(n)? };
                            kernels.dtod_async(dp(&dst), dp(s) + (row_start * 128 * 2) as u64, n * 2)?;
                            byte_cost += n * 2;
                            Some(dst)
                        }
                        _ => None,
                    };
                    let ip = match &mc.idx_pool_cache {
                        Some(s) if np > 0 => {
                            let n = np * 128;
                            let dst = unsafe { dev.alloc::<u16>(n)? };
                            kernels.dtod_async(dp(&dst), dp(s) + (p_start * 128 * 2) as u64, n * 2)?;
                            byte_cost += n * 2;
                            Some(dst)
                        }
                        _ => None,
                    };
                    mla_idx_k.push(ik);
                    mla_idx_gate.push(ig);
                    mla_idx_pool.push(ip);
                }
            }
        }
        // Single stream sync ensures snapshot contents are materialized before returning.
        kernels.sync()?;

        Ok(KvSnapshot {
            row_start,
            seq_len: sl,
            kv_mode: self.kv_mode,
            mla_kv,
            mla_kv_sc,
            mla_kv_rope,
            mla_idx_k,
            mla_idx_gate,
            mla_idx_pool,
            kda_states,
            byte_cost,
        })
    }

    /// Restore MLA + indexer positional rows `[lo..hi)` from `snap` (which stores `[snap.row_start..snap.seq_len)`).
    pub fn restore_mla_rows(
        &mut self,
        dev: &Arc<CudaDevice>,
        kernels: &Glm53Kernels,
        snap: &KvSnapshot,
        lo: usize,
        hi: usize,
    ) -> Result<()> {
        if hi <= lo {
            return Ok(());
        }
        anyhow::ensure!(
            lo >= snap.row_start && hi <= snap.seq_len && hi <= self.max_seq_len,
            "restore_mla_rows: [{lo}..{hi}) out of snap [{}, {}) / max {}",
            snap.row_start,
            snap.seq_len,
            self.max_seq_len
        );
        dev.bind_to_thread()?;
        let rel = lo - snap.row_start;
        let n_rows = hi - lo;
        let p_lo = lo / 4;
        let p_hi = hi / 4;
        let p_rel = p_lo.saturating_sub(snap.row_start / 4);
        let np = p_hi.saturating_sub(p_lo);
        let mut mi = 0usize;
        for ls in &mut self.layers {
            if let LayerState::Mla(mc) = ls {
                if let Some(src) = &snap.mla_kv[mi] {
                    let (row_b, dst_ptr) = if mc.kv_nvfp4.is_some() {
                        (288usize, mc.kv_nvfp4_ptr())
                    } else if mc.kv_fp8_u32.is_some() {
                        (512usize, mc.kv_fp8_u32_ptr())
                    } else if mc.kv_bf12.is_some() {
                        (864usize, mc.kv_bf12_ptr())
                    } else {
                        (1152usize, mc.kv_bf16_ptr())
                    };
                    if dst_ptr != 0 {
                        kernels.dtod_async(
                            dst_ptr + (lo * row_b) as u64,
                            dp(src) + (rel * row_b) as u64,
                            n_rows * row_b,
                        )?;
                    }
                }
                if let (Some(dst), Some(src)) = (&mc.kv_fp8_sc, &snap.mla_kv_sc[mi]) {
                    kernels.dtod_async(
                        dp(dst) + (lo * 4) as u64,
                        dp(src) + (rel * 4) as u64,
                        n_rows * 4,
                    )?;
                }
                if let (Some(dst), Some(src)) = (&mc.kv_rope_bf16, &snap.mla_kv_rope[mi]) {
                    kernels.dtod_async(
                        dp(dst) + (lo * 64 * 2) as u64,
                        dp(src) + (rel * 64 * 2) as u64,
                        n_rows * 64 * 2,
                    )?;
                }
                if let (Some(dst), Some(src)) = (&mc.idx_k_cache, &snap.mla_idx_k[mi]) {
                    kernels.dtod_async(
                        dp(dst) + (lo * 128 * 2) as u64,
                        dp(src) + (rel * 128 * 2) as u64,
                        n_rows * 128 * 2,
                    )?;
                }
                if let (Some(dst), Some(src)) = (&mc.idx_gate_cache, &snap.mla_idx_gate[mi]) {
                    kernels.dtod_async(
                        dp(dst) + (lo * 128 * 2) as u64,
                        dp(src) + (rel * 128 * 2) as u64,
                        n_rows * 128 * 2,
                    )?;
                }
                if let (Some(dst), Some(src)) = (&mc.idx_pool_cache, &snap.mla_idx_pool[mi]) {
                    if np > 0 {
                        kernels.dtod_async(
                            dp(dst) + (p_lo * 128 * 2) as u64,
                            dp(src) + (p_rel * 128 * 2) as u64,
                            np * 128 * 2,
                        )?;
                    }
                }
                mi += 1;
            }
        }
        Ok(())
    }

    pub fn restore_snapshot(&mut self, dev: &Arc<CudaDevice>, kernels: &Glm53Kernels, snap: &KvSnapshot) -> Result<()> {
        anyhow::ensure!(
            snap.row_start == 0,
            "restore_snapshot called on delta snapshot (row_start={}); use restore_mla_rows + restore_kda_only",
            snap.row_start
        );
        self.restore_mla_rows(dev, kernels, snap, 0, snap.seq_len)?;
        self.restore_kda_only(dev, kernels, snap)
    }

    /// Restore ONLY the KDA recurrent/conv states from a `KvSnapshot` (used by `--kv-pool lazy`
    /// active-lane `/btw` forks where all MLA + indexer 2 MiB pages are aliased zero-copy!).
    pub fn restore_kda_only(&mut self, dev: &Arc<CudaDevice>, kernels: &Glm53Kernels, snap: &KvSnapshot) -> Result<()> {
        dev.bind_to_thread()?;
        let mut ki = 0usize;
        for ls in &mut self.layers {
            if let LayerState::Kda { st, .. } = ls {
                let (qc, kc, vc, rs) = &snap.kda_states[ki];
                ki += 1;
                kernels.dtod_async(dp(&st.q_conv), dp(qc), qc.len() * 2)?;
                kernels.dtod_async(dp(&st.k_conv), dp(kc), kc.len() * 2)?;
                kernels.dtod_async(dp(&st.v_conv), dp(vc), vc.len() * 2)?;
                kernels.dtod_async(dp(&st.rec_s), dp(rs), rs.len() * 4)?;
            }
        }
        self.seq_len = snap.seq_len;
        self.mtp_seq_len = 0;
        self.kda_j_len = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glm53_pfxpool2_lineage_restore_and_kpool4_parity() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Glm53Kernels::global(&dev)?;
        let max_seq = 260usize;
        for mode in [KvMode::Bf12, KvMode::Nvfp4, KvMode::Fp8, KvMode::Bf16] {
            let make_slot = || -> Result<Glm53SequenceState> {
                let mla = MlaCache::alloc(&dev, max_seq, mode, true, 4, true)?;
                let kda = KdaLayerState {
                    q_conv: dev.alloc_zeros::<u16>(24)?,
                    k_conv: dev.alloc_zeros::<u16>(24)?,
                    v_conv: dev.alloc_zeros::<u16>(24)?,
                    rec_s: dev.alloc_zeros::<f32>(64)?,
                };
                Ok(Glm53SequenceState {
                    kv_mode: mode,
                    max_seq_len: max_seq,
                    seq_len: 0,
                    mtp_seq_len: 0,
                    kda_j_len: 0,
                    layers: vec![LayerState::Kda { kda_ord: 0, st: kda }, LayerState::Mla(mla)],
                    mtp_mla: None,
                    n_kda: 1,
                    n_mla: 1,
                    mla_has_kpool4: true,
                    mla_has_rope: true,
                    kda_rec_ptrs: dev.alloc_zeros::<u64>(1)?,
                    kda_q_conv_ptrs: dev.alloc_zeros::<u64>(1)?,
                    kda_k_conv_ptrs: dev.alloc_zeros::<u64>(1)?,
                    kda_v_conv_ptrs: dev.alloc_zeros::<u64>(1)?,
                    mla_kv_ptrs: dev.alloc_zeros::<u64>(1)?,
                    mla_kv_sc_ptrs: dev.alloc_zeros::<u64>(1)?,
                    mla_kv_rope_ptrs: dev.alloc_zeros::<u64>(1)?,
                    mla_idx_k_ptrs: dev.alloc_zeros::<u64>(1)?,
                    mla_idx_gate_ptrs: dev.alloc_zeros::<u64>(1)?,
                    mla_idx_pool_ptrs: dev.alloc_zeros::<u64>(1)?,
                })
            };

            let mut src = make_slot()?;
            let mut dst = make_slot()?;

            // Fill src with deterministic patterns across 257 rows (intentionally non-multiple of 4!)
            if let LayerState::Mla(ref mut mc) = src.layers[1] {
                if let Some(ref mut b) = mc.kv_bf12 {
                    let v: Vec<u8> = (0..max_seq * 864).map(|i| ((i * 13 + 7) & 0xff) as u8).collect();
                    dev.htod_sync_copy_into(&v, b.as_slice_mut())?;
                }
                if let Some(ref mut b) = mc.kv_nvfp4 {
                    let v: Vec<u8> = (0..max_seq * 288).map(|i| ((i * 17 + 3) & 0xff) as u8).collect();
                    dev.htod_sync_copy_into(&v, b.as_slice_mut())?;
                }
                if let Some(ref mut b) = mc.kv_fp8_u32 {
                    let v: Vec<u32> = (0..max_seq * 128).map(|i| (i as u32).wrapping_mul(2654435761)).collect();
                    dev.htod_sync_copy_into(&v, b.as_slice_mut())?;
                }
                if let Some(ref mut b) = mc.kv_fp8_sc {
                    let v: Vec<f32> = (0..max_seq).map(|i| 0.5 + (i as f32) * 0.01).collect();
                    dev.htod_sync_copy_into(&v, b.as_slice_mut())?;
                }
                if let Some(ref mut b) = mc.kv_bf16 {
                    let v: Vec<u16> = (0..max_seq * 576).map(|i| ((i * 29 + 5) & 0xffff) as u16).collect();
                    dev.htod_sync_copy_into(&v, b.as_slice_mut())?;
                }
                if let Some(ref mut b) = mc.kv_rope_bf16 {
                    let v: Vec<u16> = (0..max_seq * 64).map(|i| ((i * 7 + 1) & 0xffff) as u16).collect();
                    dev.htod_sync_copy_into(&v, b.as_slice_mut())?;
                }
                if let Some(ref mut b) = mc.idx_k_cache {
                    let v: Vec<u16> = (0..max_seq * 128).map(|i| ((i * 11 + 2) & 0xffff) as u16).collect();
                    dev.htod_sync_copy_into(&v, b.as_slice_mut())?;
                }
                if let Some(ref mut b) = mc.idx_gate_cache {
                    let v: Vec<u16> = (0..max_seq * 128).map(|i| ((i * 19 + 4) & 0xffff) as u16).collect();
                    dev.htod_sync_copy_into(&v, b.as_slice_mut())?;
                }
                if let Some(ref mut b) = mc.idx_pool_cache {
                    let n = b.len();
                    let v: Vec<u16> = (0..n).map(|i| ((i * 23 + 9) & 0xffff) as u16).collect();
                    dev.htod_sync_copy_into(&v, b.as_slice_mut())?;
                }
            }
            if let LayerState::Kda { ref mut st, .. } = src.layers[0] {
                let rs: Vec<f32> = (0..64).map(|i| -1.0 + (i as f32) * 0.125).collect();
                dev.htod_sync_copy_into(&rs, &mut st.rec_s)?;
            }

            let mut pool: crate::prefix_pool::Pool<KvSnapshot> = crate::prefix_pool::Pool::new(64 << 20);
            let toks = |n: usize| -> Vec<u32> { (0..n as u32).map(|x| x + 42).collect() };
            let mut full_sum = 0u64;
            // Non-4-aligned turns (85 -> 171 -> 257) verify kpool4 4-row rounding!
            for &end in &[85usize, 171, 257] {
                src.seq_len = end;
                let t = toks(end);
                full_sum += src.save_snapshot(&dev, k)?.byte_cost as u64;
                let parent = pool
                    .best_parent_by_prefix(&t, crate::prefix_pool::PFXPOOL2_MAX_DEPTH, |ps| ps.kv_mode == mode)
                    .map(|(pi, plen)| (pool.get(pi).unwrap().id, (plen / 4) * 4));
                let row_start = parent.map_or(0, |(_, r)| r);
                let snap = src.save_snapshot_from(&dev, k, row_start)?;
                let sb = snap.byte_cost as u64;
                let _ = pool.insert_marked(t, sb, snap, Vec::new(), parent, vec![(end, end as u64)]);
            }
            assert!(pool.bytes() < full_sum, "glm53 PFXPOOL2 ({mode:?}) must save bytes");

            let (idx, plen) = pool.lookup(&toks(258), 257).unwrap();
            assert_eq!(plen, 257);
            let mut parts = pool.row_parts(idx, plen).unwrap();
            parts.reverse();
            assert_eq!(parts.len(), 3);
            for &(pi, lo, hi) in &parts {
                dst.restore_mla_rows(&dev, k, &pool.get(pi).unwrap().buf, lo, hi)?;
            }
            dst.restore_kda_only(&dev, k, &pool.get(idx).unwrap().buf)?;
            k.sync()?;
            assert_eq!(dst.seq_len, 257);

            // Verify 0-ULP bitwise identity on all 257 rows (and 257/4 = 64 pooled rows) + KDA!
            if let (LayerState::Mla(s), LayerState::Mla(d)) = (&src.layers[1], &dst.layers[1]) {
                if let (Some(a), Some(b)) = (&s.kv_bf12, &d.kv_bf12) {
                    assert_eq!(&dev.dtoh_sync_copy(a.as_slice())?[..257 * 864], &dev.dtoh_sync_copy(b.as_slice())?[..257 * 864]);
                }
                if let (Some(a), Some(b)) = (&s.kv_nvfp4, &d.kv_nvfp4) {
                    assert_eq!(&dev.dtoh_sync_copy(a.as_slice())?[..257 * 288], &dev.dtoh_sync_copy(b.as_slice())?[..257 * 288]);
                }
                if let (Some(a), Some(b)) = (&s.kv_fp8_u32, &d.kv_fp8_u32) {
                    assert_eq!(&dev.dtoh_sync_copy(a.as_slice())?[..257 * 128], &dev.dtoh_sync_copy(b.as_slice())?[..257 * 128]);
                }
                if let (Some(a), Some(b)) = (&s.kv_fp8_sc, &d.kv_fp8_sc) {
                    assert_eq!(&dev.dtoh_sync_copy(a.as_slice())?[..257], &dev.dtoh_sync_copy(b.as_slice())?[..257]);
                }
                if let (Some(a), Some(b)) = (&s.kv_bf16, &d.kv_bf16) {
                    assert_eq!(&dev.dtoh_sync_copy(a.as_slice())?[..257 * 576], &dev.dtoh_sync_copy(b.as_slice())?[..257 * 576]);
                }
                if let (Some(a), Some(b)) = (&s.kv_rope_bf16, &d.kv_rope_bf16) {
                    assert_eq!(&dev.dtoh_sync_copy(a.as_slice())?[..257 * 64], &dev.dtoh_sync_copy(b.as_slice())?[..257 * 64]);
                }
                assert_eq!(&dev.dtoh_sync_copy(s.idx_k_cache.as_ref().unwrap().as_slice())?[..257 * 128], &dev.dtoh_sync_copy(d.idx_k_cache.as_ref().unwrap().as_slice())?[..257 * 128]);
                assert_eq!(&dev.dtoh_sync_copy(s.idx_gate_cache.as_ref().unwrap().as_slice())?[..257 * 128], &dev.dtoh_sync_copy(d.idx_gate_cache.as_ref().unwrap().as_slice())?[..257 * 128]);
                assert_eq!(&dev.dtoh_sync_copy(s.idx_pool_cache.as_ref().unwrap().as_slice())?[..(257 / 4) * 128], &dev.dtoh_sync_copy(d.idx_pool_cache.as_ref().unwrap().as_slice())?[..(257 / 4) * 128]);
            }
            if let (LayerState::Kda { st: a, .. }, LayerState::Kda { st: b, .. }) = (&src.layers[0], &dst.layers[0]) {
                assert_eq!(dev.dtoh_sync_copy(&a.rec_s)?, dev.dtoh_sync_copy(&b.rec_s)?);
            }
            println!(
                "GLM53_PFXPOOL2_OK mode={mode:?} pooled_B={} standalone_B={} saved={:.1}%",
                pool.bytes(),
                full_sum,
                100.0 * (1.0 - pool.bytes() as f64 / full_sum as f64)
            );
        }
        Ok(())
    }

    #[test]
    fn lazy_vmm_pool_auto_sizes_finite_pool_instead_of_cover_all() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("glm53_vmm_pool_spec_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        std::fs::write(
            dir.join("config.json"),
            r#"{
  "model_type": "glm5_next",
  "vocab_size": 154880,
  "hidden_size": 4096,
  "intermediate_size": 12288,
  "moe_intermediate_size": 2048,
  "num_hidden_layers": 45,
  "num_attention_heads": 64,
  "num_key_value_heads": 64,
  "q_lora_rank": 1536,
  "kv_lora_rank": 512,
  "qk_nope_head_dim": 256,
  "qk_rope_head_dim": 0,
  "qk_head_dim": 256,
  "v_head_dim": 256,
  "n_routed_experts": 288,
  "max_position_embeddings": 262144
}"#,
        )?;
        let cfg = Glm53Config::load(&dir, None)?;
        let _ = std::fs::remove_dir_all(&dir);

        let one_lane = Glm53SequenceState::estimate_vmm_slot_bytes(&cfg, 262_144, 262_144, KvMode::Fp8, false);
        let (floor, pool_opt) = Glm53SequenceState::resolve_vmm_pool_spec(
            &cfg,
            32,
            262_144,
            KvMode::Fp8,
            false,
            crate::kv_vmm::Mode::Lazy,
            None,
        );
        // CRITICAL (Bug #8): omitting `--kv-pool-gb` MUST NOT yield `None` (which sets cover_all=true
        // and eagerly cuMemCreate-allocates ~90 GiB at boot); instead floor=0 and finite 6 GiB pool!
        assert_eq!(floor, 0);
        let pb = pool_opt.expect("lazy pool without --kv-pool-gb must resolve finite pool_bytes") as u64;
        assert!(pb >= one_lane.saturating_add(512u64 << 20), "pb={pb} < one_lane={one_lane}");
        assert!(pb <= (7u64 << 30), "pb={pb} too large for 128 GB UMA TP=1");

        // Explicit --kv-pool-gb is honored verbatim.
        assert_eq!(
            Glm53SequenceState::resolve_vmm_pool_spec(
                &cfg, 32, 262_144, KvMode::Fp8, false, crate::kv_vmm::Mode::Lazy, Some(12 << 30)
            ),
            (0, Some(12 << 30))
        );
        Ok(())
    }
}

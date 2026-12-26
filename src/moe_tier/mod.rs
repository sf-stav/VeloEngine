//! Neutral 3-Tier MoE Expert Streaming Runtime (`src/moe_tier/`).
//!
//! Architecture:
//! - **L1 Hot Expert Cache (VRAM):** Unified cross-layer 2 MiB-page CUDA VMM slab (`VmmArena`)
//!   managed by scan-resistant [`s3fifo::S3FifoCache`] with strict pin-refcounting (`refs[slot] > 0`
//!   never evicted).
//! - **L2 Warm Expert Cache (Host DDR5 — discrete GPUs ONLY, hard-disabled on GB10 UMA):**
//!   `mmap + MADV_HUGEPAGE` + best-effort `cuMemHostRegister` either holding 100% of layers
//!   contiguously (`DiscreteFullL2`, zero NVMe after boot) or a fixed-stride `S3-FIFO` warm cache
//!   (`DiscreteTieredL2L3`).
//! - **L3 Cold Backing Store (NVMe):** Zero-repack Phase 1 `crate::tier_io` (`DualQosEngine`
//!   Ring B `O_DIRECT` + `Tfp5ExpertExtentTable` + `DeviceIoProfile` Gen4/Gen5 auto-calibration).
//! - **Zero-Rewrite CUDA Graphs:** Mapped host-device [`doorbell::TierDoorbell`] invoked right
//!   after `tfq5_moe_build_tiles_b` patches per-layer 64-bit `*_word_offs[e]` tables in-place on
//!   the GPU before MoE GEMMs — 0 CUDA graph recaptures, 0-ULP identical to resident VRAM, and
//!   0.00% overhead when resident (`--expert-tier vram` / auto-fit).
//! - **Zero-Retrain Lookahead Prefetch (`lookahead`):** Fire-and-forget pre-attention router
//!   prefetch over Cacheline 2 of `TierDoorbell` + `expert_routing_profile.json` boot pre-warming,
//!   overlapping NVMe reads and PCIe H2D with the entire attention sub-layer (`0-ULP` exact).
//! - **Offload-Aware Lossless `T > 0` Speculation Governor (`spec_gov`):** Dynamically prices
//!   active-expert union inflation against live L1 miss rate and miss service latency for both
//!   `temperature > 0` (exact Leviathan rejection sampling) and `temperature == 0` across `1..=32`
//!   concurrent lanes.
//! - **Phase-Aware Prefill (`TidewayPrefillPipe`):** Wide prefill (`M > MAX_VERIFY`) bypasses the
//!   L1 decode cache completely, streaming whole layers sequentially through a double-buffered VRAM
//!   staging ring with `CUevent` overlap of `L+1` NVMe/H2D against `L` Tensor-Core compute.

pub mod blob_tier;
pub mod cpu_cold;
pub mod doorbell;
pub mod lookahead;
pub mod manager;
pub mod opts;
pub mod pager;
pub mod prefill_pipe;
pub mod s3fifo;
pub mod slab;
pub mod spec_gov;

pub use blob_tier::{
    compute_blob_slot_offs, BlobExpertReader, BlobLayerInitOffs, BlobPrefillGrant, BlobTierManager,
    BlobTierStatsSnapshot,
};
pub use cpu_cold::{
    ColdActKind, ColdDispatchSplit, ColdExpertCpuPolicy, CpuColdBuf, CpuSimdIsa, MappedCpuColdBuf,
    CPU_COLD_MAX_HIDDEN, CPU_COLD_MAX_TOKENS, TIER_LAYER_FLAG_CPU_COLD,
};
pub use doorbell::{DoorbellStats, TierDoorbell, MAX_DOORBELL_EXPERTS};
pub use lookahead::{ExpertLookaheadMode, RoutingProfile};
pub use manager::{MoeTierLayerMeta, MoeTierManager, MoeTierStatsSnapshot};
pub use opts::{
    check_tier_fit, default_host_ram_reserve_bytes, default_host_ram_reserve_bytes_for,
    default_vram_reserve_bytes, ExpertTierMode, MoeTierOpts, TierBudgetInputs, TierPlan,
    TierTopology,
};
pub use prefill_pipe::{PrefillLayerGrant, TidewayPrefillPipe};
pub use s3fifo::{CacheLookup, EvictResult, S3FifoCache, S3FifoStats};
pub use slab::{L1VramSlab, L2HostSlab, PinnedHostBuf};
pub use spec_gov::{ExpertSpecGovMode, OffloadSpecGovernor, SpecGovSnapshot};

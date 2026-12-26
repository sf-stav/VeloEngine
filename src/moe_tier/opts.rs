//! CLI configuration, hardware-aware tier resolution, and upfront pre-flight fit checks.
//!
//! Hardware discipline:
//! - On integrated UMA GPUs (`crate::memwatch::is_integrated_uma() == true`, e.g., GB10 / DGX
//!   Spark), VRAM and host RAM share the same physical memory pool — **L2 Host RAM is HARD-OFF**
//!   (`0` bytes) so unified memory is never double-allocated.
//! - On discrete GPUs (RTX PRO Blackwell, RTX 50-series), L2 Host DDR5 is automatically enabled
//!   whenever experts exceed VRAM (`DiscreteFullL2` when all experts fit in host RAM, or
//!   `DiscreteTieredL2L3` when backed by NVMe).
//! - Pre-flight [`check_tier_fit`] validates that L1 can hold at least one full layer's active
//!   experts (`e_local` slots — guaranteeing deadlock-free 32-lane concurrency) plus at least one
//!   whole-layer `Tideway` prefill buffer, failing cleanly before binding HTTP if impossible.

use super::lookahead::ExpertLookaheadMode;
use super::spec_gov::ExpertSpecGovMode;
use anyhow::{bail, ensure, Result};

const GIB: u64 = 1u64 << 30;
const MIB: u64 = 1u64 << 20;

/// User-selected `--expert-tier` mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertTierMode {
    /// Stay 100% VRAM-resident whenever MoE weights fit (zero overhead); activate tiering only
    /// when experts exceed VRAM or `--expert-vram-gb` explicitly caps L1 below model MoE size.
    Auto,
    /// Force 100% resident VRAM (disables tiering completely).
    Vram,
    /// Force L1 VRAM + L2 Host RAM tiering (discrete GPUs only; refused on integrated UMA).
    Ram,
    /// Force L1 VRAM + L3 NVMe streaming (with optional L2 on discrete GPUs unless `--expert-ram-gb 0`).
    Ssd,
}

impl ExpertTierMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "vram" | "off" | "resident" => Ok(Self::Vram),
            "ram" | "host" => Ok(Self::Ram),
            "ssd" | "nvme" => Ok(Self::Ssd),
            other => bail!("invalid --expert-tier '{other}' (expected auto|vram|ram|ssd)"),
        }
    }
}

/// Multi-GPU EP-sharded L1 hot cache mode (`--expert-tier-ep auto|on|off`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertTierEpMode {
    Auto,
    On,
    Off,
}

impl ExpertTierEpMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "on" | "1" | "true" | "yes" => Ok(Self::On),
            "off" | "0" | "false" | "no" => Ok(Self::Off),
            other => bail!("invalid --expert-tier-ep '{other}' (expected auto|on|off)"),
        }
    }
}

/// Vertical expert split (`MoEpic`) mode (`--expert-split auto|on|off`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertSplitMode {
    Auto,
    On,
    Off,
}

impl ExpertSplitMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "on" | "1" | "true" | "yes" => Ok(Self::On),
            "off" | "0" | "false" | "no" => Ok(Self::Off),
            other => bail!("invalid --expert-split '{other}' (expected auto|on|off)"),
        }
    }
}

/// Discrete-only x86_64 AVX-512/AVX2 cold-expert CPU co-execution mode (`--cold-expert-cpu auto|on|off`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColdExpertCpuMode {
    Auto,
    On,
    Off,
}

impl ColdExpertCpuMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "on" | "1" | "true" | "yes" => Ok(Self::On),
            "off" | "0" | "false" | "no" => Ok(Self::Off),
            other => bail!("invalid --cold-expert-cpu '{other}' (expected auto|on|off)"),
        }
    }
}

/// Parsed neutral CLI options for `src/moe_tier`.
#[derive(Clone, Debug)]
pub struct MoeTierOpts {
    pub mode: ExpertTierMode,
    /// Explicit L1 VRAM hot-cache budget in bytes (`None` = auto-size from free VRAM).
    pub vram_budget_bytes: Option<u64>,
    /// Explicit L2 Host RAM budget in bytes (`None` = auto-size on discrete GPUs; `Some(0)` = off).
    pub ram_budget_bytes: Option<u64>,
    /// Verify `XXH64` checksum on every expert streamed from NVMe.
    pub verify_xxh64: bool,
    /// Phase 3 zero-retrain lookahead prefetch (`--expert-lookahead auto|on|off`).
    pub lookahead: ExpertLookaheadMode,
    /// Phase 3 offload-aware lossless `T > 0` speculation governor (`--expert-spec-gov auto|on|off`).
    pub spec_gov: ExpertSpecGovMode,
    /// Phase 4 multi-GPU EP-sharded L1 hot cache (`--expert-tier-ep auto|on|off`).
    pub ep_mode: ExpertTierEpMode,
    /// Phase 4 vertical expert split (`--expert-split auto|on|off`).
    pub split_mode: ExpertSplitMode,
    /// Phase 4 discrete-only x86_64 AVX-512/AVX2 cold-expert CPU co-execution (`--cold-expert-cpu auto|on|off`).
    pub cold_cpu_mode: ColdExpertCpuMode,
}

impl MoeTierOpts {
    /// True when multi-GPU EP-sharded L1 tiering is permitted at `world >= 2`.
    #[inline]
    pub const fn ep_enabled(&self) -> bool {
        !matches!(self.ep_mode, ExpertTierEpMode::Off)
    }
}

impl Default for MoeTierOpts {
    fn default() -> Self {
        Self {
            mode: ExpertTierMode::Auto,
            vram_budget_bytes: None,
            ram_budget_bytes: None,
            verify_xxh64: false,
            lookahead: ExpertLookaheadMode::Auto,
            spec_gov: ExpertSpecGovMode::Auto,
            ep_mode: ExpertTierEpMode::Auto,
            split_mode: ExpertSplitMode::Auto,
            cold_cpu_mode: ColdExpertCpuMode::Auto,
        }
    }
}

fn parse_optional_gib(raw: &str, flag: &str) -> Result<Option<u64>> {
    let t = raw.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("auto") || t.eq_ignore_ascii_case("unset") {
        return Ok(None);
    }
    let val: f64 = t
        .parse()
        .map_err(|_| anyhow::anyhow!("--{flag} expects a non-negative number in GiB or 'auto' (got '{raw}')"))?;
    ensure!(
        val.is_finite() && val >= 0.0,
        "--{flag} must be finite and >= 0 (got '{raw}')"
    );
    Ok(Some((val * (GIB as f64)).round() as u64))
}

impl MoeTierOpts {
    /// Load neutral tiering options from the global `crate::opts` registry.
    pub fn from_cli() -> Result<Self> {
        let mode = match crate::opts::var(crate::opt!("expert-tier")) {
            Ok(v) => ExpertTierMode::parse(&v)?,
            Err(_) => ExpertTierMode::Auto,
        };
        let vram_budget_bytes = match crate::opts::var(crate::opt!("expert-vram-gb")) {
            Ok(v) => parse_optional_gib(&v, "expert-vram-gb")?,
            Err(_) => None,
        };
        let ram_budget_bytes = match crate::opts::var(crate::opt!("expert-ram-gb")) {
            Ok(v) => parse_optional_gib(&v, "expert-ram-gb")?,
            Err(_) => None,
        };
        let verify_xxh64 = crate::opts::var(crate::opt!("expert-tier-verify"))
            .map(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
            .unwrap_or(false);
        let lookahead = match crate::opts::var(crate::opt!("expert-lookahead")) {
            Ok(v) => ExpertLookaheadMode::parse(&v)?,
            Err(_) => ExpertLookaheadMode::Auto,
        };
        let spec_gov = match crate::opts::var(crate::opt!("expert-spec-gov")) {
            Ok(v) => ExpertSpecGovMode::parse(&v)?,
            Err(_) => ExpertSpecGovMode::Auto,
        };
        let ep_mode = match crate::opts::var(crate::opt!("expert-tier-ep")) {
            Ok(v) => ExpertTierEpMode::parse(&v)?,
            Err(_) => ExpertTierEpMode::Auto,
        };
        let split_mode = match crate::opts::var(crate::opt!("expert-split")) {
            Ok(v) => ExpertSplitMode::parse(&v)?,
            Err(_) => ExpertSplitMode::Auto,
        };
        let cold_cpu_mode = match crate::opts::var(crate::opt!("cold-expert-cpu")) {
            Ok(v) => ColdExpertCpuMode::parse(&v)?,
            Err(_) => ColdExpertCpuMode::Auto,
        };
        Ok(Self {
            mode,
            vram_budget_bytes,
            ram_budget_bytes,
            verify_xxh64,
            lookahead,
            spec_gov,
            ep_mode,
            split_mode,
            cold_cpu_mode,
        })
    }
}

/// Active physical storage topology chosen by [`check_tier_fit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TierTopology {
    /// 100% resident VRAM — zero tiering overhead.
    ResidentVram,
    /// Integrated UMA (e.g. GB10 / DGX Spark): 2-tier L1 VRAM VMM ↔ L3 NVMe `O_DIRECT` (L2 HARD-OFF).
    UmaSingleCopy,
    /// Discrete GPU + exclusive static Hot-L1 VRAM + Cold-Tail Mapped UVA Host DDR (0 doorbells, 0 evictions, 0 NVMe at runtime).
    DiscreteSplitUva,
    /// Discrete GPU + enough Host RAM for 100% of MoE layers: L1 VRAM ↔ L2 full-layer RAM (0 NVMe at runtime).
    DiscreteFullL2,
    /// Discrete GPU + partial Host RAM + NVMe: L1 VRAM ↔ L2 S3-FIFO RAM ↔ L3 NVMe.
    DiscreteTieredL2L3,
    /// Discrete GPU with L2 disabled (`--expert-ram-gb 0` or tiny RAM): L1 VRAM ↔ L3 NVMe.
    DiscreteL1Ssd,
}

impl TierTopology {
    pub const fn label(self) -> &'static str {
        match self {
            Self::ResidentVram => "resident-vram",
            Self::UmaSingleCopy => "uma-l1-nvme",
            Self::DiscreteSplitUva => "discrete-split-uva",
            Self::DiscreteFullL2 => "discrete-l1-full-l2",
            Self::DiscreteTieredL2L3 => "discrete-l1-l2-nvme",
            Self::DiscreteL1Ssd => "discrete-l1-nvme",
        }
    }

    pub const fn uses_l2_ram(self) -> bool {
        matches!(
            self,
            Self::DiscreteSplitUva | Self::DiscreteFullL2 | Self::DiscreteTieredL2L3
        )
    }

    pub const fn uses_l3_nvme(self) -> bool {
        matches!(
            self,
            Self::UmaSingleCopy | Self::DiscreteTieredL2L3 | Self::DiscreteL1Ssd
        )
    }

    /// True when decode/verify layers require `TierDoorbell` dynamic L1 paging (`false` for
    /// `ResidentVram` and static zero-doorbell `DiscreteSplitUva`).
    pub const fn uses_doorbell(self) -> bool {
        !matches!(self, Self::ResidentVram | Self::DiscreteSplitUva)
    }
}

/// Hardware & model geometry inputs to the pure pre-flight [`check_tier_fit`] planner.
#[derive(Clone, Copy, Debug)]
pub struct TierBudgetInputs {
    pub is_uma: bool,
    /// Free GPU device memory right before MoE loading (bytes).
    pub free_vram_bytes: u64,
    /// Total GPU device memory (bytes; used for headroom scaling on discrete cards).
    pub total_vram_bytes: u64,
    /// Available host RAM (`/proc/meminfo` `MemAvailable`) right before MoE loading (bytes).
    pub free_host_ram_bytes: u64,
    /// Total sum of aligned expert bytes across all MoE layers.
    pub total_moe_bytes: u64,
    /// Total number of MoE layers.
    pub num_layers: usize,
    /// Experts per layer (`e_local`).
    pub experts_per_layer: usize,
    /// 4 KiB-aligned slot stride covering the largest single expert across all layers.
    pub slot_stride_bytes: usize,
    /// 4 KiB-aligned whole-layer weight byte span of the largest MoE layer (for `TidewayPrefillPipe`).
    pub max_layer_bytes: usize,
    /// Reserved VRAM headroom for KV cache, scratch, CUDA graphs, and runtime safety (bytes).
    pub vram_reserve_bytes: u64,
    /// Reserved Host RAM headroom for OS + page tables + runtime buffers (bytes).
    pub host_ram_reserve_bytes: u64,
}

/// Resolved, pre-flight-validated tier allocation plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierPlan {
    pub topology: TierTopology,
    pub l1_slots: usize,
    pub l1_bytes: u64,
    pub l2_slots: usize,
    pub l2_bytes: u64,
    /// Number of whole-layer VRAM staging buffers in `TidewayPrefillPipe` (`1` or `2`; `0` when resident).
    pub prefill_vram_bufs: usize,
    pub prefill_vram_bytes: u64,
}

impl TierPlan {
    pub const fn is_tiered(&self) -> bool {
        !matches!(self.topology, TierTopology::ResidentVram)
    }
}

/// Pure, unit-testable pre-flight planner & memory fit verifier.
///
/// Guarantees:
/// - Never enables L2 Host RAM on integrated UMA (`is_uma == true`).
/// - Never silently falls back to OOM; returns an actionable `Err` if L1 cannot fit at least
///   1 full layer (`experts_per_layer` slots) so 32-lane concurrency is always deadlock-free.
/// - Returns [`TierTopology::ResidentVram`] with zero overhead when `--expert-tier auto` fits
///   comfortably in VRAM and no smaller `--expert-vram-gb` cap was requested.
pub fn check_tier_fit(opts: &MoeTierOpts, inp: &TierBudgetInputs) -> Result<TierPlan> {
    ensure!(
        inp.num_layers > 0 && inp.experts_per_layer > 0 && inp.slot_stride_bytes > 0,
        "moe_tier: invalid MoE geometry (layers={}, experts={}, stride={})",
        inp.num_layers,
        inp.experts_per_layer,
        inp.slot_stride_bytes
    );

    let total_experts = inp.num_layers * inp.experts_per_layer;
    let gib = |b: u64| b as f64 / (GIB as f64);

    if opts.mode == ExpertTierMode::Ram && inp.is_uma {
        bail!(
            "--expert-tier ram is disabled on integrated UMA GPUs (VRAM and host RAM share the same physical pool); \
             use --expert-tier auto or --expert-tier ssd instead"
        );
    }

    if opts.mode == ExpertTierMode::Vram {
        return Ok(TierPlan {
            topology: TierTopology::ResidentVram,
            l1_slots: total_experts,
            l1_bytes: inp.total_moe_bytes,
            l2_slots: 0,
            l2_bytes: 0,
            prefill_vram_bufs: 0,
            prefill_vram_bytes: 0,
        });
    }

    let avail_vram_for_moe = inp.free_vram_bytes.saturating_sub(inp.vram_reserve_bytes);
    let explicit_vram_smaller = opts
        .vram_budget_bytes
        .map_or(false, |b| b < inp.total_moe_bytes);

    // Zero-overhead auto-resident fast path when all experts fit comfortably in VRAM.
    if opts.mode == ExpertTierMode::Auto
        && !explicit_vram_smaller
        && inp.total_moe_bytes <= avail_vram_for_moe
    {
        return Ok(TierPlan {
            topology: TierTopology::ResidentVram,
            l1_slots: total_experts,
            l1_bytes: inp.total_moe_bytes,
            l2_slots: 0,
            l2_bytes: 0,
            prefill_vram_bufs: 0,
            prefill_vram_bytes: 0,
        });
    }

    // Determine usable VRAM budget for (L1 hot cache + Tideway prefill staging).
    let raw_vram_budget = match opts.vram_budget_bytes {
        Some(req) => {
            ensure!(
                req <= inp.free_vram_bytes.saturating_sub(512 * MIB),
                "moe_tier: --expert-vram-gb {:.2} GiB exceeds free VRAM ({:.2} GiB available minus 0.50 GiB safety floor)",
                gib(req),
                gib(inp.free_vram_bytes)
            );
            req
        }
        None => avail_vram_for_moe,
    };

    let min_l1_slots = inp.experts_per_layer;
    let min_l1_bytes = (min_l1_slots as u64) * (inp.slot_stride_bytes as u64);
    let one_pf_bytes = inp.max_layer_bytes as u64;
    let two_pf_bytes = one_pf_bytes.saturating_mul(2);

    // Choose 2x double-buffered Tideway prefill staging whenever VRAM comfortably supports
    // `min_l1_bytes + two_pf_bytes` (on >= 24 GiB cards / UMA); on tight <= 20 GiB discrete
    // cards prefer 1x staging so the extra whole-layer buffer becomes permanent L1 hot slots!
    let prefer_single_pf = !inp.is_uma && inp.total_vram_bytes > 0 && inp.total_vram_bytes <= 20 * GIB;
    let (prefill_vram_bufs, prefill_vram_bytes) =
        if !prefer_single_pf && raw_vram_budget >= min_l1_bytes.saturating_add(two_pf_bytes) {
            (2usize, two_pf_bytes)
        } else if raw_vram_budget >= min_l1_bytes.saturating_add(one_pf_bytes) {
            (1usize, one_pf_bytes)
        } else {
            let need_min = min_l1_bytes.saturating_add(one_pf_bytes);
            bail!(
                "moe_tier: insufficient VRAM for expert streaming — need at least {:.2} GiB \
                 ({} L1 slots = {:.2} GiB for deadlock-free 32-lane decode + 1x Tideway prefill buffer = {:.2} GiB), \
                 but only {:.2} GiB is budgeted (free VRAM {:.2} GiB, reserve {:.2} GiB). \
                 Reduce --max-seq-len / --max-batch, use a smaller KV format (--kv-cache k8v4/sealkv), \
                 or increase --expert-vram-gb.",
                gib(need_min),
                min_l1_slots,
                gib(min_l1_bytes),
                gib(one_pf_bytes),
                gib(raw_vram_budget),
                gib(inp.free_vram_bytes),
                gib(inp.vram_reserve_bytes),
            );
        };

    let l1_budget = raw_vram_budget.saturating_sub(prefill_vram_bytes);
    let l1_slots = ((l1_budget / inp.slot_stride_bytes as u64) as usize)
        .clamp(min_l1_slots, total_experts);
    let l1_bytes = (l1_slots as u64) * (inp.slot_stride_bytes as u64);

    // Integrated UMA (GB10): strict 2-tier (L1 VRAM VMM <-> L3 NVMe). L2 Host RAM is HARD-OFF.
    if inp.is_uma {
        return Ok(TierPlan {
            topology: TierTopology::UmaSingleCopy,
            l1_slots,
            l1_bytes,
            l2_slots: 0,
            l2_bytes: 0,
            prefill_vram_bufs,
            prefill_vram_bytes,
        });
    }

    // Discrete GPU: compute L2 Host RAM budget.
    let avail_host = inp
        .free_host_ram_bytes
        .saturating_sub(inp.host_ram_reserve_bytes);
    let want_l2_bytes = match opts.ram_budget_bytes {
        Some(0) => 0,
        Some(req) => {
            ensure!(
                req <= avail_host,
                "moe_tier: --expert-ram-gb {:.2} GiB exceeds available Host RAM ({:.2} GiB after {:.2} GiB OS reserve)",
                gib(req),
                gib(avail_host),
                gib(inp.host_ram_reserve_bytes),
            );
            req
        }
        None => {
            if opts.mode == ExpertTierMode::Ssd {
                // Explicit `--expert-tier ssd` defaults to pure L1 <-> L3 NVMe unless user also sets `--expert-ram-gb`.
                0
            } else {
                avail_host
            }
        }
    };

    // Exclusive Hot-L1 VRAM + Cold-Tail Mapped UVA Host DDR (`DiscreteSplitUva`):
    // Engage whenever (L1 + available Host RAM) covers 100% of all experts AND either:
    //   - Host RAM cannot hold a redundant full copy of all layers (`want_l2_bytes < total_moe_bytes`), OR
    //   - L1 holds >= 30% of all experts (`~70–95%` permanent routing hit rate in VRAM!), eliminating
    //     all 40/layer doorbell barriers, L1 evictions, and duplicate Host-RAM weight copies!
    let cold_slots = total_experts.saturating_sub(l1_slots);
    let avail_l2_slots = (want_l2_bytes / inp.slot_stride_bytes as u64) as usize;
    if cold_slots > 0
        && avail_l2_slots >= cold_slots
        && (want_l2_bytes < inp.total_moe_bytes || l1_slots * 10 >= total_experts * 3)
    {
        return Ok(TierPlan {
            topology: TierTopology::DiscreteSplitUva,
            l1_slots,
            l1_bytes,
            l2_slots: cold_slots,
            l2_bytes: (cold_slots as u64) * (inp.slot_stride_bytes as u64),
            prefill_vram_bufs,
            prefill_vram_bytes,
        });
    }

    // Full-layer L2 fits all layers contiguously in Host DDR5 (0 NVMe after boot!).
    if want_l2_bytes >= inp.total_moe_bytes {
        return Ok(TierPlan {
            topology: TierTopology::DiscreteFullL2,
            l1_slots,
            l1_bytes,
            l2_slots: total_experts,
            l2_bytes: inp.total_moe_bytes,
            prefill_vram_bufs,
            prefill_vram_bytes,
        });
    }

    // Partial L2 S3-FIFO cache + L3 NVMe (require at least 1 layer worth of L2 slots to be worthwhile).
    let l2_slots = (want_l2_bytes / inp.slot_stride_bytes as u64) as usize;
    if l2_slots >= min_l1_slots {
        let clamped_l2 = l2_slots.min(total_experts);
        return Ok(TierPlan {
            topology: TierTopology::DiscreteTieredL2L3,
            l1_slots,
            l1_bytes,
            l2_slots: clamped_l2,
            l2_bytes: (clamped_l2 as u64) * (inp.slot_stride_bytes as u64),
            prefill_vram_bufs,
            prefill_vram_bytes,
        });
    }

    if opts.mode == ExpertTierMode::Ram {
        bail!(
            "moe_tier: --expert-tier ram requires at least {:.2} GiB free Host RAM for L2 expert cache \
             (available {:.2} GiB after {:.2} GiB reserve); use --expert-tier auto or --expert-tier ssd",
            gib(min_l1_bytes),
            gib(avail_host),
            gib(inp.host_ram_reserve_bytes),
        );
    }

    Ok(TierPlan {
        topology: TierTopology::DiscreteL1Ssd,
        l1_slots,
        l1_bytes,
        l2_slots: 0,
        l2_bytes: 0,
        prefill_vram_bufs,
        prefill_vram_bytes,
    })
}

/// Default VRAM headroom reserved when auto-sizing L1 (keeps KV + CUDA graphs + scratch +
/// boot watchdog headroom safe — 24 GiB on 128 GiB UMA so 12 GiB boot headroom + 12 GiB KV/drafter
/// always pass `check_boot_kv_fit` cleanly without user overrides).
pub fn default_vram_reserve_bytes(is_uma: bool, total_vram_bytes: u64) -> u64 {
    if is_uma {
        if total_vram_bytes >= 80 * GIB {
            24 * GIB
        } else {
            16 * GIB
        }
    } else if total_vram_bytes <= 16 * GIB {
        3 * GIB
    } else if total_vram_bytes <= 36 * GIB {
        6 * GIB
    } else {
        10 * GIB
    }
}

/// Pure Host RAM headroom scaling for discrete hosts (`~3.0 GiB` on `18 GiB` boxes up to `8 GiB` on `>= 48 GiB`).
pub fn default_host_ram_reserve_bytes_for(total_host_ram_bytes: u64) -> u64 {
    if total_host_ram_bytes == 0 {
        return 8 * GIB;
    }
    (total_host_ram_bytes / 6).clamp(2 * GIB, 8 * GIB)
}

/// Default Host RAM headroom reserved for OS + kernel buffers on discrete hosts.
pub fn default_host_ram_reserve_bytes() -> u64 {
    crate::memwatch::mem_total_bytes()
        .map(default_host_ram_reserve_bytes_for)
        .unwrap_or(8 * GIB)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen4_35b_inputs(is_uma: bool, free_vram_gb: u64, free_ram_gb: u64) -> TierBudgetInputs {
        TierBudgetInputs {
            is_uma,
            free_vram_bytes: free_vram_gb * GIB,
            total_vram_bytes: free_vram_gb * GIB,
            free_host_ram_bytes: free_ram_gb * GIB,
            total_moe_bytes: 16 * GIB,
            num_layers: 40,
            experts_per_layer: 256,
            slot_stride_bytes: 1_536_000, // ~1.46 MiB
            max_layer_bytes: 393_216_000, // ~375 MiB
            vram_reserve_bytes: 4 * GIB,
            host_ram_reserve_bytes: 8 * GIB,
        }
    }

    #[test]
    fn auto_stays_resident_when_model_fits() {
        let opts = MoeTierOpts::default();
        let inp = qwen4_35b_inputs(false, 32, 128);
        let plan = check_tier_fit(&opts, &inp).unwrap();
        assert_eq!(plan.topology, TierTopology::ResidentVram);
        assert!(!plan.is_tiered());
    }

    #[test]
    fn uma_hard_disables_l2_and_refuses_ram_mode() {
        let inp = qwen4_35b_inputs(true, 100, 100);
        let err = check_tier_fit(
            &MoeTierOpts {
                mode: ExpertTierMode::Ram,
                ..Default::default()
            },
            &inp,
        )
        .unwrap_err();
        assert!(err.to_string().contains("integrated UMA"));

        let plan = check_tier_fit(
            &MoeTierOpts {
                mode: ExpertTierMode::Auto,
                vram_budget_bytes: Some(2 * GIB),
                ram_budget_bytes: Some(32 * GIB), // MUST be ignored on UMA!
                verify_xxh64: false,
                ..Default::default()
            },
            &inp,
        )
        .unwrap();
        assert_eq!(plan.topology, TierTopology::UmaSingleCopy);
        assert_eq!(plan.l2_bytes, 0);
        assert_eq!(plan.l2_slots, 0);
        assert_eq!(plan.prefill_vram_bufs, 2);
        assert!(plan.l1_slots >= 256);
    }

    #[test]
    fn discrete_auto_selects_full_l2_then_tiered_l2_l3() {
        // 154 GiB Inkling-2 on 1x 32 GiB RTX 5090 + 256 GiB DDR5 -> DiscreteFullL2!
        let mut inp = TierBudgetInputs {
            is_uma: false,
            free_vram_bytes: 28 * GIB,
            total_vram_bytes: 32 * GIB,
            free_host_ram_bytes: 240 * GIB,
            total_moe_bytes: 154 * GIB,
            num_layers: 60,
            experts_per_layer: 256,
            slot_stride_bytes: 10 << 20, // 10 MiB
            max_layer_bytes: 2560 << 20, // 2.5 GiB
            vram_reserve_bytes: 6 * GIB,
            host_ram_reserve_bytes: 8 * GIB,
        };
        let p_full = check_tier_fit(&MoeTierOpts::default(), &inp).unwrap();
        assert_eq!(p_full.topology, TierTopology::DiscreteFullL2);
        assert_eq!(p_full.prefill_vram_bufs, 2);
        assert!(p_full.l1_slots >= 1500);

        // Shrink Host RAM to 64 GiB -> DiscreteTieredL2L3!
        inp.free_host_ram_bytes = 64 * GIB;
        let p_tier = check_tier_fit(&MoeTierOpts::default(), &inp).unwrap();
        assert_eq!(p_tier.topology, TierTopology::DiscreteTieredL2L3);
        assert!(p_tier.l2_slots > 5000);
        assert!(p_tier.topology.uses_l3_nvme());
    }

    #[test]
    fn discrete_16gb_vram_18gb_ram_selects_zero_doorbell_split_uva() {
        // 16 GiB RTX 5060 Ti + 18.25 GiB Host RAM serving Qwen4-35B-A3B-VeloQ2 (15.5 GiB MoE):
        let inp = TierBudgetInputs {
            is_uma: false,
            free_vram_bytes: 12 * GIB,
            total_vram_bytes: 16 * GIB,
            free_host_ram_bytes: 17 * GIB,
            total_moe_bytes: 15_530 * MIB,
            num_layers: 40,
            experts_per_layer: 256,
            slot_stride_bytes: 1_560_576, // ~1.49 MiB
            max_layer_bytes: 399_507_456, // ~381 MiB
            vram_reserve_bytes: 6 * GIB,
            host_ram_reserve_bytes: default_host_ram_reserve_bytes_for(18 * GIB),
        };
        let plan = check_tier_fit(&MoeTierOpts::default(), &inp).unwrap();
        assert_eq!(plan.topology, TierTopology::DiscreteSplitUva);
        assert_eq!(plan.prefill_vram_bufs, 1);
        assert_eq!(plan.l1_slots + plan.l2_slots, 40 * 256);
        assert!(!plan.topology.uses_doorbell());
        assert!(!plan.topology.uses_l3_nvme());
    }

    #[test]
    fn rejects_impossibly_tiny_vram_budget_cleanly() {
        let inp = qwen4_35b_inputs(true, 100, 100);
        let err = check_tier_fit(
            &MoeTierOpts {
                mode: ExpertTierMode::Ssd,
                vram_budget_bytes: Some(256 * MIB),
                ram_budget_bytes: None,
                verify_xxh64: false,
                ..Default::default()
            },
            &inp,
        )
        .unwrap_err();
        assert!(err.to_string().contains("insufficient VRAM"));
    }

    #[test]
    fn ep2_sharded_l1_doubles_aggregate_hot_ratio_and_halves_tideway() {
        // Inkling-2-Small (154 GiB MoE, 48L x 384 experts): compare 1x 32 GiB vs 2x 32 GiB EP=2.
        // At EP=2 each rank owns strictly disjoint half (`192` experts, `77 GiB` MoE, half max_layer).
        let base_1x = TierBudgetInputs {
            is_uma: false,
            free_vram_bytes: 28 * GIB,
            total_vram_bytes: 32 * GIB,
            free_host_ram_bytes: 192 * GIB,
            total_moe_bytes: 154 * GIB,
            num_layers: 48,
            experts_per_layer: 384,
            slot_stride_bytes: 8 << 20,
            max_layer_bytes: 3072 << 20, // 3.0 GiB/layer full
            vram_reserve_bytes: 6 * GIB,
            host_ram_reserve_bytes: 8 * GIB,
        };
        let ep2_rank = TierBudgetInputs {
            total_moe_bytes: base_1x.total_moe_bytes / 2,
            experts_per_layer: base_1x.experts_per_layer / 2,
            max_layer_bytes: base_1x.max_layer_bytes / 2, // 1.5 GiB/layer per rank!
            ..base_1x
        };
        let p1 = check_tier_fit(&MoeTierOpts::default(), &base_1x).unwrap();
        let p2 = check_tier_fit(&MoeTierOpts::default(), &ep2_rank).unwrap();
        assert_eq!(p2.topology, TierTopology::DiscreteFullL2);
        // Tideway VRAM per rank halves (3 GiB vs 6 GiB), giving EVERY EP=2 GPU MORE L1 VRAM
        // AND covering 2x aggregate fraction of the model with ZERO duplicate cached experts!
        assert_eq!(p2.prefill_vram_bytes * 2, p1.prefill_vram_bytes);
        assert!(p2.l1_slots > p1.l1_slots);
        assert!(p2.l2_bytes * 2 == p1.l2_bytes);
    }
}

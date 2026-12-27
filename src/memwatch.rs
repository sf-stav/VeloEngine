//! Host-memory watchdog. On a GB10 the GPU allocations live in the same 128 GB of unified memory as
//! the host: when a process exhausts it, the kernel's OOM path cannot reclaim the pinned device
//! pages and the whole box can hang hard (two reboots on 2026-08-28 while bringing up
//! Qwen3.8-Flash-Next). A process that EXITS frees everything instantly. So: sample
//! `/proc/meminfo` every 200 ms and, below a floor of available memory, print what happened and
//! `exit(3)` — losing the process is always better than losing the machine (and the SSH session).
//!
//! `--mem-watchdog-gb=<floor>` (default 5; `0` disables). The minimum seen is reported by
//! `min_available_gb()` for the load/serve summaries.

use std::sync::atomic::{AtomicU64, Ordering};

static MIN_AVAIL: AtomicU64 = AtomicU64::new(u64::MAX);
static STARTED: std::sync::Once = std::sync::Once::new();
static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

fn t0() -> f64 {
    T0.get_or_init(std::time::Instant::now).elapsed().as_secs_f64()
}

pub fn parse_cgroup_v2_available(max_s: &str, cur_s: &str, stat_s: Option<&str>) -> Option<u64> {
    let max_trim = max_s.trim();
    if max_trim.is_empty() || max_trim == "max" {
        return None;
    }
    let limit = max_trim.parse::<u64>().ok()?;
    if limit == 0 || limit >= (1u64 << 60) {
        return None;
    }
    let current = cur_s.trim().parse::<u64>().ok()?;
    let mut inactive_file = 0u64;
    let mut active_file = 0u64;
    let mut slab_reclaimable = 0u64;
    let mut file_dirty = 0u64;
    let mut unevictable = 0u64;
    if let Some(st) = stat_s {
        for line in st.lines() {
            let mut it = line.split_whitespace();
            let (Some(k), Some(v)) = (it.next(), it.next()) else { continue };
            let Ok(val) = v.parse::<u64>() else { continue };
            match k {
                "inactive_file" => inactive_file = val,
                "active_file" => active_file = val,
                "slab_reclaimable" => slab_reclaimable = val,
                "file_dirty" => file_dirty = val,
                "unevictable" => unevictable = val,
                _ => {}
            }
        }
    }
    let reclaimable = (inactive_file + active_file / 2 + slab_reclaimable / 2)
        .saturating_sub(file_dirty.saturating_add(unevictable));
    let used_non_reclaimable = current.saturating_sub(reclaimable);
    Some(limit.saturating_sub(used_non_reclaimable))
}

fn cgroup_mem_available_bytes() -> Option<u64> {
    let try_v2_dir = |dir: &std::path::Path| -> Option<u64> {
        let max_s = std::fs::read_to_string(dir.join("memory.max")).ok()?;
        let cur_s = std::fs::read_to_string(dir.join("memory.current")).ok()?;
        let stat_s = std::fs::read_to_string(dir.join("memory.stat")).ok();
        parse_cgroup_v2_available(&max_s, &cur_s, stat_s.as_deref())
    };
    if let Some(av) = try_v2_dir(std::path::Path::new("/sys/fs/cgroup")) {
        return Some(av);
    }
    if let Ok(cg) = std::fs::read_to_string("/proc/self/cgroup") {
        for line in cg.lines() {
            if let Some(sub) = line.strip_prefix("0::") {
                let rel = sub.trim().trim_start_matches('/');
                if !rel.is_empty() {
                    let p = std::path::Path::new("/sys/fs/cgroup").join(rel);
                    if let Some(av) = try_v2_dir(&p) {
                        return Some(av);
                    }
                }
            }
        }
    }
    // cgroup v1 fallback
    let limit = std::fs::read_to_string("/sys/fs/cgroup/memory/memory.limit_in_bytes")
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()?;
    if limit == 0 || limit >= (1u64 << 60) {
        return None;
    }
    let usage = std::fs::read_to_string("/sys/fs/cgroup/memory/memory.usage_in_bytes")
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()?;
    let stat_s = std::fs::read_to_string("/sys/fs/cgroup/memory/memory.stat").ok();
    let mut inactive_file = 0u64;
    if let Some(st) = stat_s.as_deref() {
        for line in st.lines() {
            let mut it = line.split_whitespace();
            let (Some(k), Some(v)) = (it.next(), it.next()) else { continue };
            if matches!(k, "total_inactive_file" | "inactive_file") {
                if let Ok(val) = v.parse::<u64>() {
                    inactive_file = inactive_file.max(val);
                }
            }
        }
    }
    let used = usage.saturating_sub(inactive_file);
    Some(limit.saturating_sub(used))
}

pub fn mem_available_bytes() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let l = s.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let proc_avail = l.split_whitespace().nth(1)?.parse::<u64>().ok().map(|kb| kb * 1024)?;
    match cgroup_mem_available_bytes() {
        Some(cg_avail) => Some(proc_avail.min(cg_avail)),
        None => Some(proc_avail),
    }
}

pub fn mem_total_bytes() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let l = s.lines().find(|l| l.starts_with("MemTotal:"))?;
    l.split_whitespace().nth(1)?.parse::<u64>().ok().map(|kb| kb * 1024)
}

pub fn min_available_gb() -> f64 {
    let v = MIN_AVAIL.load(Ordering::Relaxed);
    if v == u64::MAX { f64::NAN } else { v as f64 / 1e9 }
}

/// B14/B13 serve-prep instrumentation: log one NAMED phase of the boot memory timeline —
/// host-available, this process's RSS, and the running minimum. On GB10 the CUDA allocations
/// live in the same 128 GB as the host, so MemAvailable is the ground truth; the per-phase
/// deltas name the allocation site that owns a sink (method: instrument, then bisect).
pub fn phase(tag: &str) {
    let avail = mem_available_bytes().map(|b| b as f64 / 1e9).unwrap_or(f64::NAN);
    let rss = std::fs::read_to_string("/proc/self/status").ok()
        .and_then(|s| s.lines()
            .find(|l| l.starts_with("VmRSS:"))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<u64>().ok()))
        .map(|kb| kb as f64 / 1e6)
        .unwrap_or(f64::NAN);
    if crate::boot_report::debug() {
        eprintln!("[memwatch] phase {tag} @{:.1}s: avail {avail:.1} GB | rss {rss:.1} GB | min-so-far {:.1} GB",
              t0(), min_available_gb());
    }
}

/// Env-gated 1 Hz sampler (`--mem-trace=1`): the timeline BETWEEN phases. An oscillating
/// MemAvailable inside one phase is an allocate/free retry loop, not a monotonic leak — the
/// boot-6 signature of the TP=2 serve-prep sink. Started explicitly where serving begins.
pub fn trace_loop() {
    if crate::opts::var(crate::opt!("mem-trace")).is_err() { return; }
    std::thread::Builder::new().name("memtrace".into()).spawn(|| {
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            if let Some(a) = mem_available_bytes() {
                MIN_AVAIL.fetch_min(a, Ordering::Relaxed);
                eprintln!("[memtrace] @{:.1}s avail {:.1} GB", t0(), a as f64 / 1e9);
            }
        }
    }).expect("memtrace thread");
}

/// Returns `true` when the active CUDA device shares physical memory with the host CPU
/// (`CU_DEVICE_ATTRIBUTE_INTEGRATED == 1`, e.g. GB10 / DGX Spark UMA).
/// Returns `false` on discrete GPUs (RTX PRO Blackwell, RTX 50-series).
/// Falls back to `true` when no CUDA context is initialized (CPU-only tests / GB10 default).
pub fn is_integrated_uma() -> bool {
    static UMA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if let Some(&v) = UMA.get() {
        return v;
    }
    unsafe {
        use cudarc::driver::sys;
        let query = || -> Option<bool> {
            let mut dev: sys::CUdevice = 0;
            if sys::cuCtxGetDevice(&mut dev) != sys::CUresult::CUDA_SUCCESS {
                let ord = crate::tp::cuda_device_ordinal() as i32;
                if sys::cuDeviceGet(&mut dev, ord) != sys::CUresult::CUDA_SUCCESS {
                    return None;
                }
            }
            let mut integ: std::ffi::c_int = 1;
            if sys::cuDeviceGetAttribute(
                &mut integ,
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_INTEGRATED,
                dev,
            ) != sys::CUresult::CUDA_SUCCESS
            {
                return None;
            }
            Some(integ != 0)
        };
        if let Some(is_uma) = query() {
            let _ = UMA.set(is_uma);
            return is_uma;
        }
        let _ = sys::cuInit(0);
        if let Some(is_uma) = query() {
            let _ = UMA.set(is_uma);
            return is_uma;
        }
        true
    }
}

/// Live `(free_bytes, total_bytes)` of the active CUDA device via `cuMemGetInfo_v2`.
static LAST_CUDA_CTX: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Record the calling thread's current CUDA context (if any) so `device_mem_info()` can
/// temporarily push it when queried from a freshly spawned thread.
pub fn record_current_cuda_ctx() {
    unsafe {
        let mut cur: cudarc::driver::sys::CUcontext = std::ptr::null_mut();
        if cudarc::driver::sys::cuCtxGetCurrent(&mut cur) == cudarc::driver::sys::CUresult::CUDA_SUCCESS
            && !cur.is_null()
        {
            LAST_CUDA_CTX.store(cur as usize, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Query CUDA free/total device memory (`cuMemGetInfo_v2`). Works even from threads that have not
/// bound a CUDA context yet if a prior thread recorded or queried one.
pub fn device_mem_info() -> Option<(u64, u64)> {
    unsafe {
        use cudarc::driver::sys;
        let mut cur: sys::CUcontext = std::ptr::null_mut();
        let has_ctx = sys::cuCtxGetCurrent(&mut cur) == sys::CUresult::CUDA_SUCCESS && !cur.is_null();
        let mut pushed = false;
        if has_ctx {
            LAST_CUDA_CTX.store(cur as usize, std::sync::atomic::Ordering::Relaxed);
        } else {
            let saved = LAST_CUDA_CTX.load(std::sync::atomic::Ordering::Relaxed);
            if saved != 0 {
                pushed = sys::cuCtxPushCurrent_v2(saved as sys::CUcontext)
                    == sys::CUresult::CUDA_SUCCESS;
            }
        }
        let (mut free_b, mut total_b) = (0usize, 0usize);
        let ok = sys::cuMemGetInfo_v2(&mut free_b, &mut total_b) == sys::CUresult::CUDA_SUCCESS
            && total_b > 0;
        if pushed {
            let mut popped: sys::CUcontext = std::ptr::null_mut();
            let _ = sys::cuCtxPopCurrent_v2(&mut popped);
        }
        if ok {
            Some((free_b as u64, total_b as u64))
        } else {
            None
        }
    }
}

/// Available memory for GPU allocations:
/// - On integrated UMA (GB10 / DGX Spark): Linux `/proc/meminfo` `MemAvailable`.
/// - On discrete GPUs (RTX PRO Blackwell, RTX 50-series): device VRAM free bytes (`cuMemGetInfo_v2`).
pub fn device_available_bytes() -> Option<u64> {
    if is_integrated_uma() {
        mem_available_bytes()
    } else {
        device_mem_info().map(|(free, _)| free)
    }
}

/// Pure headroom scaling for discrete VRAM GPUs (keeps small 8–32 GiB cards usable while
/// preserving full 12/8 GiB headroom on >= 96 GiB cards).
pub fn headroom_bytes_for(is_uma: bool, total_vram_bytes: Option<u64>, is_tp_solo: bool) -> u64 {
    let base = if is_tp_solo { 12u64 << 30 } else { 8u64 << 30 };
    if is_uma {
        return base;
    }
    match total_vram_bytes {
        Some(total) if total > 0 && total <= (17u64 << 30) => 1u64 << 30,
        Some(total) if total > 0 => (total / 8).clamp(1u64 << 30, base),
        _ => base,
    }
}

/// Default headroom reserved above requested KV/state allocations during pre-flight boot checks.
/// Keeps 12 GiB (solo) / 8 GiB (TP) on 128 GiB GB10 UMA, and scales down to `clamp(total/8, 1 GiB, base)`
/// on discrete GPUs (e.g. RTX 5060 8 GiB -> 1 GiB, RTX PRO 4000 24 GiB -> 3 GiB, RTX 5090 32 GiB -> 4 GiB).
pub fn default_boot_headroom_bytes(is_tp_solo: bool) -> u64 {
    let is_uma = is_integrated_uma();
    let total = if is_uma { None } else { device_mem_info().map(|(_, t)| t) };
    headroom_bytes_for(is_uma, total, is_tp_solo)
}

/// Select the lazy-KV remediation hint so we do not tell the user to pass `--kv-pool lazy` when they already did.
fn kv_fit_lazy_hint(
    asked: Option<crate::kv_vmm::Mode>,
    active: Option<crate::kv_vmm::Mode>,
) -> &'static str {
    match (asked, active) {
        (_, Some(crate::kv_vmm::Mode::Lazy)) => "pass a tighter --kv-pool-gb <N>",
        (Some(crate::kv_vmm::Mode::Lazy), None) => {
            "switch to a uniform-KV --tp width (requested --kv-pool lazy fell back to fixed allocation on this topology/model)"
        }
        _ => "pass --kv-pool lazy --kv-pool-gb <N>",
    }
}

/// Pure pre-flight UMA fit check against an explicit `avail_bytes` reading (for unit tests and `check_boot_kv_fit`).
pub fn check_boot_kv_fit_with_avail(
    family: &str,
    lanes: usize,
    max_seq_len: usize,
    need_bytes: u64,
    headroom_bytes: u64,
    avail_bytes: Option<u64>,
) -> anyhow::Result<()> {
    let Some(avail) = avail_bytes else {
        return Ok(());
    };
    let budget = avail.saturating_sub(headroom_bytes);
    if need_bytes > budget {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let lazy_hint = kv_fit_lazy_hint(crate::kv_vmm::requested_mode(), crate::kv_vmm::mode_from_opts());
        anyhow::bail!(
            "[{family}] KV/state memory does not fit UMA budget: requested {lanes} lane(s) × {max_seq_len} ctx \
             requires {:.2} GiB, exceeding usable budget {:.2} GiB (MemAvailable {:.2} GiB minus {:.2} GiB headroom). \
             Reduce --max-batch or --max-seq-len, select a tighter --kv-cache (bf12 / fp8 / nvfp4), \
             or {lazy_hint}.",
            gib(need_bytes),
            gib(budget),
            gib(avail),
            gib(headroom_bytes),
        );
    }
    Ok(())
}

/// Pre-flight memory check against `MemAvailable` (UMA) or free VRAM (`cuMemGetInfo_v2`, discrete GPU)
/// before bulk KV/state allocation.
pub fn check_boot_kv_fit(
    family: &str,
    lanes: usize,
    max_seq_len: usize,
    need_bytes: u64,
    headroom_bytes: u64,
) -> anyhow::Result<()> {
    check_boot_kv_fit_with_avail(family, lanes, max_seq_len, need_bytes, headroom_bytes, device_available_bytes())
}

pub(crate) fn watchdog_floor_bytes_for(
    explicit_gb: Option<f64>,
    is_uma: bool,
    total_host_ram_bytes: Option<u64>,
) -> u64 {
    if let Some(floor_gb) = explicit_gb {
        if !floor_gb.is_finite() || floor_gb <= 0.0 {
            return 0;
        }
        return (floor_gb * 1e9) as u64;
    }
    if !is_uma {
        if let Some(tot) = total_host_ram_bytes.filter(|&t| t > 0) {
            return (tot / 18).clamp(1_000_000_000, 5_000_000_000);
        }
    }
    5_000_000_000
}

/// Configured watchdog floor in bytes. Zero disables the watchdog.
pub(crate) fn watchdog_floor_bytes() -> u64 {
    let explicit = crate::opts::var(crate::opt!("mem-watchdog-gb"))
        .ok()
        .and_then(|v| v.parse::<f64>().ok());
    watchdog_floor_bytes_for(explicit, is_integrated_uma(), mem_total_bytes())
}

/// Start the watchdog thread once per process (idempotent).
pub fn start() {
    STARTED.call_once(|| {
        let floor = watchdog_floor_bytes();
        if floor == 0 { return; }
        let floor_gb = floor as f64 / 1e9;
        std::thread::Builder::new().name("memwatch".into()).spawn(move || {
            let mut strikes = 0u32;
            loop {
                std::thread::sleep(std::time::Duration::from_millis(200));
                let Some(avail) = mem_available_bytes() else { continue };
                MIN_AVAIL.fetch_min(avail, Ordering::Relaxed);
                if avail < floor {
                    // Two consecutive samples below the floor (400 ms) — a single spike from a
                    // transient allocation the kernel is already reclaiming should not kill us.
                    strikes += 1;
                    if strikes >= 2 {
                        eprintln!("\n[memwatch] MemAvailable {:.1} GB < floor {:.1} GB — exiting NOW to keep the box alive \
                                   (--mem-watchdog-gb raises/lowers the floor, 0 disables).",
                                  avail as f64 / 1e9, floor_gb);
                        crate::logq::flush(std::time::Duration::from_millis(300));
                        // Bypass C/CUDA atexit teardown (`std::process::exit`) so concurrent threads inside
                        // `cuMemCreate`/driver calls do not observe CUDA_ERROR_DEINITIALIZED and double-panic.
                        unsafe { libc::_exit(3); }
                    }
                } else {
                    strikes = 0;
                }
            }
        }).expect("memwatch thread");
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_boot_headroom_matches_solo_vs_tp() {
        assert_eq!(headroom_bytes_for(true, None, true), 12u64 << 30);
        assert_eq!(headroom_bytes_for(true, None, false), 8u64 << 30);
        assert_eq!(headroom_bytes_for(false, Some(8 << 30), true), 1u64 << 30);
        assert_eq!(headroom_bytes_for(false, Some(16 << 30), true), 1u64 << 30);
        assert_eq!(headroom_bytes_for(false, Some(24 << 30), true), 3u64 << 30);
        assert_eq!(headroom_bytes_for(false, Some(32 << 30), true), 4u64 << 30);
        assert_eq!(headroom_bytes_for(false, Some(96 << 30), true), 12u64 << 30);
        assert_eq!(headroom_bytes_for(false, Some(96 << 30), false), 8u64 << 30);
        assert_eq!(watchdog_floor_bytes_for(None, true, Some(18 << 30)), 5_000_000_000);
        assert_eq!(watchdog_floor_bytes_for(None, false, Some(18 << 30)), 1 << 30);
        assert_eq!(watchdog_floor_bytes_for(None, false, Some(128 << 30)), 5_000_000_000);
        assert_eq!(watchdog_floor_bytes_for(Some(0.0), false, Some(18 << 30)), 0);
    }

    #[test]
    fn check_boot_kv_fit_passes_within_budget_and_when_unavailable() {
        assert!(check_boot_kv_fit_with_avail("ling32", 32, 65536, 40 << 30, 12 << 30, None).is_ok());
        assert!(check_boot_kv_fit_with_avail("ling32", 32, 65536, 40 << 30, 12 << 30, Some(60 << 30)).is_ok());
        assert!(check_boot_kv_fit_with_avail("ling32", 32, 65536, 48 << 30, 12 << 30, Some(60 << 30)).is_ok());
    }

    #[test]
    fn check_boot_kv_fit_fails_with_actionable_message() {
        let err = check_boot_kv_fit_with_avail("flint", 32, 262_144, 96 << 30, 12 << 30, Some(64 << 30))
            .expect_err("oversize request must fail pre-flight UMA check");
        let msg = format!("{err:#}");
        assert!(msg.contains("flint"), "{msg}");
        assert!(msg.contains("32 lane(s) × 262144 ctx"), "{msg}");
        assert!(msg.contains("96.00 GiB"), "{msg}");
        assert!(msg.contains("52.00 GiB"), "{msg}");
        assert!(msg.contains("--max-batch"), "{msg}");
        assert!(msg.contains("--max-seq-len"), "{msg}");
        assert!(msg.contains("--kv-cache"), "{msg}");
        assert!(msg.contains("--kv-pool lazy --kv-pool-gb"), "{msg}");
    }

    #[test]
    fn parse_cgroup_v2_accounts_for_reclaimable_file_cache() {
        let stat = "\
anon 1990864896
file 15414603776
file_dirty 1475567616
inactive_file 15403339776
active_file 11259904
unevictable 0
slab_reclaimable 22316128
";
        let av = parse_cgroup_v2_available("26843545600", "16245735424", Some(stat))
            .expect("numeric limit must yield avail");
        // 25 GiB limit - ~2.3 GiB non-reclaimable = ~22.8 GiB available.
        assert!(av > (22u64 << 30) && av < (23u64 << 30), "got {av}");
        assert!(parse_cgroup_v2_available("max\n", "1234", None).is_none());
    }

    #[test]
    fn kv_fit_lazy_hint_distinguishes_active_vs_fallback_lazy() {
        use crate::kv_vmm::Mode;

        assert_eq!(kv_fit_lazy_hint(None, None), "pass --kv-pool lazy --kv-pool-gb <N>");
        assert_eq!(kv_fit_lazy_hint(Some(Mode::Full), Some(Mode::Full)), "pass --kv-pool lazy --kv-pool-gb <N>");
        assert_eq!(kv_fit_lazy_hint(Some(Mode::Lazy), Some(Mode::Lazy)), "pass a tighter --kv-pool-gb <N>");
        let fb = kv_fit_lazy_hint(Some(Mode::Lazy), None);
        assert!(fb.contains("fell back"), "expected fallback explanation, got {fb}");
        assert!(!fb.contains("pass --kv-pool lazy"), "must not suggest --kv-pool lazy when already requested: {fb}");
    }
}

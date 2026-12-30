//! Row extents over the worker's separately reserved K/V planes (Inkling-2 `--kv-pool lazy`).

use anyhow::{bail, ensure, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DevicePtr};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;

use crate::inkling2::kv::PoolPlane;
use crate::kv_vmm::{self, rows_grid, KvVmm, Mode, PAGE};

const FLOOR: usize = 4096;

/// Minimum shared prefix length for an Inkling-2 active-lane zero-copy page-aliased fork.
pub(crate) const FORK_MIN_REUSE: usize = 8192;

pub(crate) fn requested_bytes(mode: Mode, bytes: Option<usize>) -> Result<Option<usize>> {
    match mode {
        Mode::Full => Ok(None),
        Mode::Lazy => bytes.map(Some).ok_or_else(|| anyhow::anyhow!("Inkling-2 --kv-pool lazy requires --kv-pool-gb")),
    }
}

// Model, target work and image tower are already allocated when this fit check runs.
pub(crate) struct Fit {
    fixed: usize,
    serving: usize,
    floor: u64,
}

impl Fit {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_geom(
        c: &crate::inkling2::config::Inkling2Config,
        nkv: usize,
        kv_fmt: super::KvFmt,
        lanes: usize,
        ctx: usize,
        mtp: bool,
        prefix: bool,
        image_tokens: Option<usize>,
        is_uma: bool,
        fit_floor_gb: Option<u64>,
        uma_memwatch_floor: u64,
    ) -> Self {
        let sliding = c.sliding_visits();
        let row_pair_b = super::kv_row_pair_bytes(nkv, kv_fmt) as usize;
        let rings = super::conv_rings_bytes(c, nkv) as usize;
        let target = sliding * super::SWA_CAP * row_pair_b + rings;
        // The drafter's planes are all per-lane device rings (its full-attention layer is capped at
        // MTP_FULL_CAP rows), none pooled; the prefix snapshot copies every ring whole.
        let drafter = if mtp {
            super::bundled_mtp_lane_bytes(c, ctx) as usize
        } else {
            0
        };
        // Shared `commit_ctx` scratch now lives once on the drafter device (not per lane):
        // ~28-40 MiB per-lane work (`64 MiB` budget) + ~2.4 GiB drafter weights/shared commit/batch (`2.5 GiB` budget).
        let fixed = (target + drafter + if mtp { 64 << 20 } else { 0 }) * lanes
            + if mtp { 2560 << 20 } else { 0 };
        let snapshot = if prefix {
            sliding * super::prefix::WIN * row_pair_b + rings + drafter
        } else {
            0
        };
        let image = image_tokens.map_or(0, |tokens| tokens * (c.hidden * 4 + 4 * 4800 * 4));
        let tower = image_tokens.map_or(0, |_| 256 << 20);
        let serving_base = if is_uma { 1 << 30 } else { 512 << 20 };
        let serving = (snapshot + 3 * ctx * 4 + image) * lanes + tower + serving_base;
        let floor = if is_uma {
            (fit_floor_gb.unwrap_or(20) * 1_000_000_000).max(uma_memwatch_floor)
        } else {
            fit_floor_gb.map(|g| g * 1_000_000_000).unwrap_or(512 << 20)
        };
        Self { fixed, serving, floor }
    }

    pub(crate) fn new(
        g: &super::GpuModel,
        lanes: usize,
        ctx: usize,
        mtp: bool,
        prefix: bool,
        image_tokens: Option<usize>,
    ) -> Self {
        Self::new_with_nkv(g, g.rank.nkv, lanes, ctx, mtp, prefix, image_tokens)
    }

    pub(crate) fn new_with_nkv(
        g: &super::GpuModel,
        nkv: usize,
        lanes: usize,
        ctx: usize,
        mtp: bool,
        prefix: bool,
        image_tokens: Option<usize>,
    ) -> Self {
        let configured: Option<u64> = crate::opts::var(crate::opt!("fit-floor-gb"))
            .ok()
            .and_then(|v| v.parse().ok());
        Self::from_geom(
            &g.cfg,
            nkv,
            g.kv_fmt,
            lanes,
            ctx,
            mtp,
            prefix,
            image_tokens,
            crate::memwatch::is_integrated_uma(),
            configured,
            crate::dsv41::tp::mem::floor(),
        )
    }

    fn pending_bytes(&self, pool_to_allocate: Option<usize>) -> usize {
        pool_to_allocate.map_or(0, |bytes| bytes.div_ceil(PAGE) * PAGE + self.fixed)
    }

    pub(super) fn need_bytes(&self, pool_to_allocate: Option<usize>) -> u64 {
        self.pending_bytes(pool_to_allocate) as u64 + self.serving as u64 + self.floor
    }

    pub(super) fn check_with_avail(&self, pool_to_allocate: Option<usize>, available: u64, label: &str) -> Result<()> {
        let pending = self.pending_bytes(pool_to_allocate);
        let need = pending as u64 + self.serving as u64 + self.floor;
        ensure!(available >= need,
            "Inkling-2 Lazy KV pool does not fit: need {:.2} GB available (pending {:.2}, serving {:.2}, floor {:.2}); {label} {:.2} GB. \
             Reduce --max-batch, --kv-pool-gb, or --expert-vram-gb.",
            need as f64 / 1e9, pending as f64 / 1e9, self.serving as f64 / 1e9, self.floor as f64 / 1e9, available as f64 / 1e9);
        Ok(())
    }

    pub(crate) fn check(&self, pool_to_allocate: Option<usize>) -> Result<()> {
        if crate::memwatch::is_integrated_uma() {
            let available = crate::memwatch::mem_available_bytes()
                .ok_or_else(|| anyhow::anyhow!("Inkling-2 Lazy fit: MemAvailable is unavailable"))?;
            self.check_with_avail(pool_to_allocate, available, "MemAvailable")
        } else {
            let available = crate::memwatch::device_available_bytes()
                .ok_or_else(|| anyhow::anyhow!("Inkling-2 Lazy fit: free VRAM is unavailable"))?;
            self.check_with_avail(pool_to_allocate, available, "free VRAM")
        }
    }
}

/// A request needs its whole prompt and the first decode row. The length already includes a reused prefix.
pub(super) fn admission_extent(tokens: usize, cap: usize) -> Option<usize> {
    (tokens > 0 && tokens < cap).then(|| tokens + 1)
}

struct LaneExtent {
    planes: Vec<PoolPlane>,
    mapped: usize,
    high_water: usize,
}

pub(crate) struct Layout {
    cap: usize,
    lanes: Vec<LaneExtent>,
}

impl Layout {
    pub(crate) fn new(cap: usize, planes: Vec<Vec<PoolPlane>>) -> Self {
        Self {
            cap,
            lanes: planes.into_iter().map(|planes| LaneExtent { planes, mapped: 0, high_water: 0 }).collect(),
        }
    }

    fn extent(&self, rows: usize) -> usize {
        rows_grid(rows.max(FLOOR), self.cap)
    }

    // Only idle lanes above the floor can give back pages. Lower high-water extents go first so
    // slots whose contiguous `mapped` was reset by COW privatization or alias rollback never leak.
    fn victims(&self, busy: &[bool], keep: &[usize]) -> Vec<usize> {
        let floor = self.extent(0);
        let mut idle: Vec<_> = (0..self.lanes.len())
            .filter(|&i| !keep.contains(&i) && !busy[i] && self.lanes[i].high_water > floor)
            .collect();
        idle.sort_unstable_by_key(|&i| (self.lanes[i].high_water, i));
        idle
    }

    fn pages(&self, requested_lane: usize, rows: usize) -> usize {
        self.lanes.iter().enumerate().map(|(i, lane)| {
            let extent = self.extent(if i == requested_lane { rows } else { 0 });
            lane.planes.iter().map(|p| page_count(extent, p.row_bytes)).sum::<usize>()
        }).sum()
    }
}

fn page_count(rows: usize, row_bytes: usize) -> usize {
    (rows * row_bytes).div_ceil(PAGE)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ForkPlan {
    /// `(src_addr, dst_addr, shared_bytes, copy_tail_bytes)` per full-attention K/V plane.
    pub(crate) ranges: Vec<(u64, u64, usize, usize)>,
}

impl ForkPlan {
    pub(crate) fn shared_pages(&self) -> usize {
        self.ranges.iter().map(|&(_, _, s, _)| s / PAGE).sum()
    }
    pub(crate) fn copy_bytes(&self) -> usize {
        self.ranges.iter().map(|&(_, _, _, c)| c).sum()
    }
}

/// Pure fork planner for Inkling-2: every `(lane, visit, K|V)` plane is its own `KvVmm::reserve`
/// (always 2 MiB `PAGE`-aligned), so `[0..floor(reuse*rb/PAGE)*PAGE)` aliases zero-copy and only
/// the single partial trailing page `< 2 MiB` copies privately.
pub(super) fn plan_inkling2_fork(planes: &[(u64, u64, usize)], reuse: usize) -> ForkPlan {
    let mut ranges = Vec::with_capacity(planes.len());
    for &(sa, da, rb) in planes {
        let total = reuse * rb;
        if total == 0 { continue; }
        let shared = if sa % PAGE as u64 == 0 && da % PAGE as u64 == 0 {
            (total / PAGE) * PAGE
        } else {
            0
        };
        ranges.push((sa, da, shared, total - shared));
    }
    ForkPlan { ranges }
}

pub(crate) struct LazyKv<'a> {
    pub(crate) layout: Layout,
    pool: &'a mut KvVmm,
    dev: Option<&'a Arc<CudaDevice>>,
    /// Pre-allocated 2 MiB staging buffer for straddling-page COW privatization (0 runtime allocs).
    cow_buf: Option<CudaSlice<u8>>,
}

impl<'a> LazyKv<'a> {
    pub(crate) fn new(layout: Layout, pool: &'a mut KvVmm, dev: &'a Arc<CudaDevice>) -> Result<Self> {
        let cow_buf = dev.alloc_zeros::<u8>(PAGE)?;
        Ok(Self { layout, pool, dev: Some(dev), cow_buf: Some(cow_buf) })
    }

    pub(crate) fn new_shadow(layout: Layout, pool: &'a mut KvVmm) -> Self {
        Self { layout, pool, dev: None, cow_buf: None }
    }

    pub(crate) fn floor(&self) -> usize { self.layout.extent(0) }
    pub(crate) fn pool_pages(&self) -> usize { self.pool.pool_pages() }
    pub(crate) fn covers(&self, lane: usize, rows: usize) -> bool { self.layout.lanes[lane].mapped >= rows }
    pub(crate) fn free_pages(&self) -> usize { self.pool.free_pages() }

    pub(crate) fn plan_fork(&self, src: usize, dst: usize, reuse: usize) -> ForkPlan {
        let pairs: Vec<(u64, u64, usize)> = self.layout.lanes[src].planes.iter()
            .zip(&self.layout.lanes[dst].planes)
            .map(|(sp, dp)| (sp.addr, dp.addr, sp.row_bytes))
            .collect();
        plan_inkling2_fork(&pairs, reuse)
    }

    pub(crate) fn would_trim(&self, li: usize, keep: usize) -> bool {
        let want = self.layout.extent(keep);
        let lane = &self.layout.lanes[li];
        want < lane.high_water || want < lane.mapped
    }

    pub(crate) fn pages_needed_for_ensure(&self, li: usize, rows: usize) -> Result<usize> {
        ensure!(rows <= self.layout.cap, "Inkling-2 KV extent {rows} exceeds context {}", self.layout.cap);
        let want = self.layout.extent(rows);
        if want <= self.layout.lanes[li].mapped { return Ok(0); }
        let ranges: Vec<(u64, usize)> = self.layout.lanes[li].planes.iter()
            .map(|&p| (p.addr, page_count(want, p.row_bytes) * PAGE))
            .collect();
        self.pool.pages_needed_union(&ranges)
    }

    pub(crate) fn any_shared_past(&self, li: usize, keep_rows: usize) -> Result<bool> {
        let cap = self.layout.cap;
        let write_ranges: Vec<(u64, usize)> = self.layout.lanes[li].planes.iter().filter_map(|&p| {
            let keep_b = keep_rows.min(cap) * p.row_bytes;
            let cap_b = page_count(cap, p.row_bytes) * PAGE;
            (cap_b > keep_b).then_some((p.addr + keep_b as u64, cap_b - keep_b))
        }).collect();
        Ok(self.pool.shared_pages_touched_union(&write_ranges)? > 0)
    }

    pub(crate) fn boot(&mut self) -> Result<()> {
        ensure!(self.fits_alone(0, self.floor()), "Inkling-2 KV pool is smaller than the lane floors");
        for i in 0..self.layout.lanes.len() {
            ensure!(self.ensure(i, self.floor())?, "Inkling-2 KV pool ran out while mapping the lane floors");
        }
        Ok(())
    }

    pub(super) fn fits_alone(&self, lane: usize, rows: usize) -> bool {
        rows <= self.layout.cap && self.layout.pages(lane, rows) <= self.pool.pool_pages()
    }

    pub(super) fn victims(&self, busy: &[bool], keep: &[usize]) -> Vec<usize> { self.layout.victims(busy, keep) }

    /// Exact physical pages freed by trimming `victims` in order down to the floor (tracks
    /// cumulative refcount decrements across idle-to-idle shared pages).
    pub(super) fn victims_pages_freed(&self, victims: &[usize]) -> Result<usize> {
        if victims.is_empty() { return Ok(0); }
        let floor = self.floor();
        let cap = self.layout.cap;
        let mut lists = Vec::with_capacity(victims.len());
        for &li in victims {
            let mut ranges = Vec::new();
            for &p in &self.layout.lanes[li].planes {
                let a = page_count(floor, p.row_bytes) * PAGE;
                let b = page_count(cap, p.row_bytes) * PAGE;
                if b > a {
                    ranges.push((p.addr + a as u64, b - a));
                }
            }
            lists.push(ranges);
        }
        self.pool.pages_freed_seq(&lists)
    }

    /// Exact new pool pages a non-fork admission on `li` for `end_rows` (keeping `[0..keep_rows)`)
    /// needs: unmapped pages inside `extent(end_rows)` plus aliased pages past `keep_rows` inside
    /// `extent(end_rows)` that COW privatization will unmap (freeing 0 while `refs > 1`) and refill.
    pub(super) fn slot_net_pages_needed(&self, li: usize, end_rows: usize, keep_rows: usize) -> Result<usize> {
        let want = self.layout.extent(end_rows);
        let cap = self.layout.cap;
        let lane = &self.layout.lanes[li];
        let ext_ranges: Vec<(u64, usize)> = lane.planes.iter()
            .map(|&p| (p.addr, page_count(want, p.row_bytes) * PAGE)).collect();
        let unmapped = self.pool.pages_needed_union(&ext_ranges)?;
        let write_ranges: Vec<(u64, usize)> = lane.planes.iter().filter_map(|&p| {
            let keep_b = keep_rows.min(cap) * p.row_bytes;
            let cap_b = page_count(cap, p.row_bytes) * PAGE;
            (cap_b > keep_b).then_some((p.addr + keep_b as u64, cap_b - keep_b))
        }).collect();
        let shared_w = self.pool.shared_pages_touched_union(&write_ranges)?;
        let shared_e = self.pool.shared_pages_touched_union(&ext_ranges)?;
        Ok(unmapped.saturating_add(shared_w.min(shared_e)))
    }

    /// Exact net pool pages an active-lane fork from `src` into `dst` (reusing `reuse`, extending
    /// to `end_rows`) needs: `total_pages(dst, extent(end_rows)) - shared_pages - priv_mapped`.
    pub(super) fn fork_pages_needed(&self, src: usize, dst: usize, reuse: usize, end_rows: usize) -> Result<usize> {
        let want = self.layout.extent(end_rows);
        let dst_lane = &self.layout.lanes[dst];
        let ext_ranges: Vec<(u64, usize)> = dst_lane.planes.iter()
            .map(|&p| (p.addr, page_count(want, p.row_bytes) * PAGE)).collect();
        let total: usize = dst_lane.planes.iter().map(|&p| page_count(want, p.row_bytes)).sum();
        let pairs: Vec<(u64, u64, usize)> = self.layout.lanes[src].planes.iter()
            .zip(&dst_lane.planes).map(|(sp, dp)| (sp.addr, dp.addr, sp.row_bytes)).collect();
        let plan = plan_inkling2_fork(&pairs, reuse);
        let priv_mapped = self.pool.private_pages_mapped_union(&ext_ranges)?;
        Ok(total.saturating_sub(plan.shared_pages()).saturating_sub(priv_mapped))
    }

    /// Distinct straddling aliased pages `privatize_past(li, keep_rows)` needs to COW-refill.
    pub(super) fn cow_pages_needed(&self, li: usize, keep_rows: usize) -> usize {
        let cap = self.layout.cap;
        let mut n = 0usize;
        for &p in &self.layout.lanes[li].planes {
            let keep_b = keep_rows.min(cap) * p.row_bytes;
            let at = p.addr + keep_b as u64;
            if at % PAGE as u64 != 0 && self.pool.is_shared_page(at) {
                n += 1;
            }
        }
        n
    }

    /// Write barrier: unmap every aliased page `li` would write from `keep_rows` onward,
    /// COW-preserving any straddling page prefix through `self.cow_buf`. Transactional on COW headroom.
    pub(crate) fn privatize_past(&mut self, li: usize, keep_rows: usize) -> Result<usize> {
        let cap = self.layout.cap;
        let write_ranges: Vec<(u64, usize)> = self.layout.lanes[li].planes.iter().filter_map(|&p| {
            let keep_b = keep_rows.min(cap) * p.row_bytes;
            let cap_b = page_count(cap, p.row_bytes) * PAGE;
            (cap_b > keep_b).then_some((p.addr + keep_b as u64, cap_b - keep_b))
        }).collect();
        if self.pool.shared_pages_touched_union(&write_ranges)? == 0 {
            return Ok(0);
        }
        let cow_need = self.cow_pages_needed(li, keep_rows);
        if cow_need > self.pool.free_pages() {
            bail!("kv-vmm: pool exhausted (Inkling-2 COW privatize needs {cow_need} pages, {} free)",
                  self.pool.free_pages());
        }
        if let Some(dev) = self.dev {
            dev.bind_to_thread()?;
            let status = unsafe { sys::cuCtxSynchronize() };
            ensure!(status == sys::CUresult::CUDA_SUCCESS, "Inkling-2 KV privatize sync: {status:?}");
        }
        // Reset contiguous fast-path while preserving `high_water` so eviction never leaks pages.
        self.layout.lanes[li].mapped = 0;
        let cow_ptr = self.cow_buf.as_ref().map(|b| *b.device_ptr() as u64);
        let mut n = 0usize;
        for (at, len) in write_ranges {
            let cow = if at % PAGE as u64 != 0 && self.pool.is_shared_page(at) {
                let page_at = at - (at % PAGE as u64);
                let keep_b = (at - page_at) as usize;
                if let Some(cp) = cow_ptr {
                    let st = unsafe { sys::cuMemcpyDtoD_v2(cp as sys::CUdeviceptr, page_at as sys::CUdeviceptr, keep_b) };
                    ensure!(st == sys::CUresult::CUDA_SUCCESS, "Inkling-2 KV COW stage copy: {st:?}");
                }
                Some((page_at, keep_b))
            } else {
                None
            };
            n += self.pool.privatize_range(at, len)?;
            if let Some((page_at, keep_b)) = cow {
                self.pool.ensure(page_at, PAGE)?;
                if let Some(cp) = cow_ptr {
                    let st = unsafe { sys::cuMemcpyDtoD_v2(page_at as sys::CUdeviceptr, cp as sys::CUdeviceptr, keep_b) };
                    ensure!(st == sys::CUresult::CUDA_SUCCESS, "Inkling-2 KV COW restore copy: {st:?}");
                }
            }
        }
        if self.dev.is_some() {
            kv_vmm::MAPPED_BYTES.store(self.pool.mapped_bytes() as u64, Relaxed);
            kv_vmm::SHARED_PAGES.store(self.pool.shared_mappings() as u64, Relaxed);
        }
        Ok(n)
    }

    /// Active-lane fork: privatize `dst`, then zero-copy alias `src`'s completely filled immutable
    /// 2 MiB full-attention KV pages `[0..floor(reuse*rb/PAGE)*PAGE)` into `dst` (hardware `PROT_READ`).
    pub(crate) fn alias_fork(&mut self, src: usize, dst: usize, reuse: usize) -> Result<ForkPlan> {
        ensure!(src != dst, "Inkling-2 KV alias fork: src == dst ({src})");
        self.privatize_past(dst, 0)?;
        let plan = self.plan_fork(src, dst, reuse);
        ensure!(plan.shared_pages() > 0 || plan.copy_bytes() > 0,
                "Inkling-2 KV alias fork of {reuse} tokens has nothing to alias or copy");
        if let Some(dev) = self.dev {
            dev.bind_to_thread()?;
            let status = unsafe { sys::cuCtxSynchronize() };
            ensure!(status == sys::CUresult::CUDA_SUCCESS, "Inkling-2 KV alias sync: {status:?}");
        }
        let reuse_ext = self.layout.extent(reuse);
        self.layout.lanes[dst].high_water = self.layout.lanes[dst].high_water.max(reuse_ext);
        if plan.shared_pages() == 0 {
            return Ok(plan);
        }
        self.layout.lanes[dst].mapped = 0;
        for &(_, da, shared, _) in &plan.ranges {
            if shared > 0 {
                self.pool.drop_range(da, shared)?;
            }
        }
        let mut done: Vec<(u64, usize)> = Vec::new();
        for &(sa, da, shared, _) in &plan.ranges {
            if shared == 0 { continue; }
            match self.pool.alias_range(sa, da, shared) {
                Ok(_) => done.push((da, shared)),
                Err(e) => {
                    for (at, len) in done { let _ = self.pool.drop_range(at, len); }
                    if self.dev.is_some() {
                        kv_vmm::MAPPED_BYTES.store(self.pool.mapped_bytes() as u64, Relaxed);
                        kv_vmm::SHARED_PAGES.store(self.pool.shared_mappings() as u64, Relaxed);
                    }
                    return Err(e);
                }
            }
        }
        if self.dev.is_some() {
            kv_vmm::MAPPED_BYTES.store(self.pool.mapped_bytes() as u64, Relaxed);
            kv_vmm::SHARED_PAGES.store(self.pool.shared_mappings() as u64, Relaxed);
        }
        Ok(plan)
    }

    /// Roll back `dst`'s aliased mappings on fork failure (preserves `high_water` for clean trim).
    pub(crate) fn alias_rollback(&mut self, dst: usize, plan: &ForkPlan) {
        if let Some(dev) = self.dev {
            let _ = dev.bind_to_thread();
            let _ = unsafe { sys::cuCtxSynchronize() };
        }
        self.layout.lanes[dst].mapped = 0;
        for &(_, da, shared, _) in &plan.ranges {
            if shared > 0 {
                let _ = self.pool.drop_range(da, shared);
            }
        }
        if self.dev.is_some() {
            kv_vmm::MAPPED_BYTES.store(self.pool.mapped_bytes() as u64, Relaxed);
            kv_vmm::SHARED_PAGES.store(self.pool.shared_mappings() as u64, Relaxed);
        }
    }

    /// Copy each plane's partial trailing page (`< 2 MiB`) privately into `dst`.
    pub(crate) fn copy_fork_tail(&self, plan: &ForkPlan) -> Result<()> {
        let Some(dev) = self.dev else { return Ok(()); };
        dev.bind_to_thread()?;
        for &(sa, da, shared, copy_len) in &plan.ranges {
            if copy_len > 0 {
                let st = unsafe {
                    sys::cuMemcpyDtoD_v2(
                        (da + shared as u64) as sys::CUdeviceptr,
                        (sa + shared as u64) as sys::CUdeviceptr,
                        copy_len,
                    )
                };
                ensure!(st == sys::CUresult::CUDA_SUCCESS, "Inkling-2 KV fork tail copy: {st:?}");
            }
        }
        Ok(())
    }

    /// One lane's full-attention planes grow as one transaction, scanning `[0..want)` so any holes
    /// left by COW privatization or partial aliasing are filled cleanly. Capacity failure maps nothing.
    pub(crate) fn ensure(&mut self, li: usize, rows: usize) -> Result<bool> {
        ensure!(rows <= self.layout.cap, "Inkling-2 KV extent {rows} exceeds context {}", self.layout.cap);
        let want = self.layout.extent(rows);
        if want <= self.layout.lanes[li].mapped { return Ok(true); }
        let ranges: Vec<(u64, usize)> = self.layout.lanes[li].planes.iter()
            .map(|&p| (p.addr, page_count(want, p.row_bytes) * PAGE))
            .collect();
        let needed = self.pool.pages_needed_union(&ranges)?;
        if needed > self.pool.free_pages() { return Ok(false); }
        if let Some(dev) = self.dev { dev.bind_to_thread()?; }
        self.layout.lanes[li].high_water = self.layout.lanes[li].high_water.max(want);
        for (at, len) in ranges {
            self.pool.ensure(at, len)?;
        }
        self.layout.lanes[li].mapped = want;
        if self.dev.is_some() {
            kv_vmm::MAPPED_BYTES.store(self.pool.mapped_bytes() as u64, Relaxed);
        }
        Ok(true)
    }

    /// Invalidation of any affected prefix precedes this call. Wait for graph and eager work alike.
    pub(crate) fn trim(&mut self, li: usize, keep: usize) -> Result<bool> {
        let want = self.layout.extent(keep);
        let cap = self.layout.cap;
        let lane = &mut self.layout.lanes[li];
        if want >= lane.high_water && want >= lane.mapped { return Ok(false); }
        if let Some(dev) = self.dev {
            dev.bind_to_thread()?;
            let status = unsafe { sys::cuCtxSynchronize() };
            ensure!(status == sys::CUresult::CUDA_SUCCESS, "Inkling-2 KV reclaim synchronization: {status:?}");
        }
        lane.mapped = lane.mapped.min(want);
        for &plane in &lane.planes {
            let a = page_count(want, plane.row_bytes) * PAGE;
            let b = page_count(cap, plane.row_bytes) * PAGE;
            if b > a {
                self.pool.drop_range(plane.addr + a as u64, b - a)?;
            }
        }
        lane.high_water = want;
        if self.dev.is_some() {
            kv_vmm::MAPPED_BYTES.store(self.pool.mapped_bytes() as u64, Relaxed);
            kv_vmm::SHARED_PAGES.store(self.pool.shared_mappings() as u64, Relaxed);
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lazy_requires_explicit_pool_size() {
        assert!(requested_bytes(Mode::Lazy, None).unwrap_err().to_string().contains("--kv-pool-gb"));
        assert_eq!(requested_bytes(Mode::Lazy, Some(40_000_000_000)).unwrap(), Some(40_000_000_000));
        assert_eq!(requested_bytes(Mode::Full, Some(1_000_000_000)).unwrap(), None);
    }

    #[test]
    fn floor_grid_and_page_bounds() {
        let layout = Layout::new(1_048_576, Vec::new());
        assert_eq!(layout.extent(0), 4096);
        assert_eq!(layout.extent(4096), 4096);
        assert_eq!(layout.extent(4097), 8192);
        let layout = Layout::new(4100, Vec::new());
        assert_eq!(layout.extent(4097), 4100);
        assert_eq!(page_count(1024, 2048), 1);
        assert_eq!(page_count(1025, 2048), 2);
        assert_eq!(page_count(4100, 2048), 5);
    }

    #[test]
    fn admission_bounds_and_pool_capacity_use_the_whole_prompt() {
        assert_eq!(admission_extent(0, 1_048_576), None);
        assert_eq!(admission_extent(1_048_576, 1_048_576), None);
        assert_eq!(admission_extent(1_048_575, 1_048_576), Some(1_048_576));
        assert_eq!(admission_extent(4096, 1_048_576), Some(4097));
        let plane = PoolPlane { addr: 0, row_bytes: 2048 };
        let layout = Layout::new(1_048_576, vec![vec![plane; 18]; 8]);
        assert_eq!(layout.pages(0, 1_048_576), 18_936);
        assert!(layout.pages(0, 1_048_576) * PAGE < 40_000_000_000);
    }

    #[test]
    fn eviction_is_smallest_idle_first_and_protects_keep_and_tracks_high_water() {
        let mut layout = Layout::new(1_048_576, vec![vec![]; 5]);
        for (lane, hw) in layout.lanes.iter_mut().zip([16_384, 4_096, 8_192, 12_288, 20_480]) {
            lane.high_water = hw;
            lane.mapped = 0; // privatized/rolled-back lane still gets evicted via high_water!
        }
        assert_eq!(layout.victims(&[false, false, false, true, false], &[4]), vec![2, 0]);
        assert_eq!(layout.victims(&[false, false, false, true, false], &[4, 2]), vec![0]);
    }

    #[test]
    fn fork_plan_aliases_whole_2mib_pages_and_copies_partial_tail() {
        let pairs = vec![
            (0x1_0000_0000u64, 0x2_0000_0000u64, 2048usize),
            (0x1_4000_0000u64, 0x2_4000_0000u64, 2048usize),
        ];
        // 8_500 rows * 2048 B = 17_408_000 B = 8 full 2 MiB pages (8192 rows) + 308 rows (630_784 B) tail.
        let plan = plan_inkling2_fork(&pairs, 8_500);
        assert_eq!(plan.shared_pages(), 16);
        assert_eq!(plan.copy_bytes(), 2 * 308 * 2048);
        // Exact multiple of 1024 rows -> 0 tail copy!
        let exact = plan_inkling2_fork(&pairs, 16_384);
        assert_eq!(exact.shared_pages(), 32);
        assert_eq!(exact.copy_bytes(), 0);
    }

    #[test]
    fn fit_check_rejects_oversize_discrete_vram_with_actionable_error() {
        let fit = Fit {
            fixed: 12 << 30,
            serving: 1 << 30,
            floor: 512 << 20,
        };
        let err = fit
            .check_with_avail(Some(3 << 30), 6 << 30, "free VRAM")
            .expect_err("oversize 32-lane discrete VRAM allocation must fail pre-flight check");
        let msg = format!("{err:#}");
        assert!(msg.contains("free VRAM"), "{msg}");
        assert!(msg.contains("--max-batch"), "{msg}");
        assert!(fit.check_with_avail(Some(1 << 30), 15 << 30, "free VRAM").is_ok());
    }

    #[test]
    fn shadow_lazy_enforces_uneven_tp3_tp6_capacity_and_cow() {
        // Model TP=6 uneven split: min_nkv=1 rank (rb=256 B, Fp16) vs max_nkv=2 rank (rb=512 B).
        let cap = 16_384usize;
        let rb_min = 256usize;
        let rb_max = 512usize;
        let mk_planes = |rb: usize| -> Vec<Vec<PoolPlane>> {
            (0..2)
                .map(|li| vec![PoolPlane { addr: ((li + 1) as u64) * 0x1_0000_0000u64, row_bytes: rb }])
                .collect()
        };
        let mut p_min = KvVmm::new_shadow(Mode::Lazy, Some(4 * PAGE)).unwrap();
        let min_planes: Vec<Vec<PoolPlane>> = (0..2)
            .map(|_| vec![PoolPlane { addr: p_min.reserve(cap * rb_min, false).unwrap(), row_bytes: rb_min }])
            .collect();
        p_min.seal();
        let mut p_max = KvVmm::new_shadow(Mode::Lazy, Some(4 * PAGE)).unwrap();
        let max_planes: Vec<Vec<PoolPlane>> = (0..2)
            .map(|_| vec![PoolPlane { addr: p_max.reserve(cap * rb_max, false).unwrap(), row_bytes: rb_max }])
            .collect();
        p_max.seal();
        let _ = mk_planes;

        let mut kv_min = LazyKv::new_shadow(Layout::new(cap, min_planes), &mut p_min);
        let mut kv_max = LazyKv::new_shadow(Layout::new(cap, max_planes), &mut p_max);
        kv_min.boot().unwrap();
        kv_max.boot().unwrap();

        // Populate lane 0 to 8192 rows: kv_min uses 1 page (4096*256=1 MiB, rounded up) -> 1 page; kv_max uses 2 pages (4 MiB).
        assert!(kv_min.ensure(0, 8192).unwrap());
        assert!(kv_max.ensure(0, 8192).unwrap());
        // Fork lane 0 -> lane 1 at reuse=8192 (4096*2=8192): both alias >= 1 page cleanly.
        assert_eq!(kv_min.alias_fork(0, 1, 8192).unwrap().shared_pages(), 1);
        assert_eq!(kv_max.alias_fork(0, 1, 8192).unwrap().shared_pages(), 2);
        // At keep_rows=4096: max rank is 2 MiB-aligned (cow=0), while min rank straddles page 0 (cow=1)!
        assert_eq!(kv_max.cow_pages_needed(1, 4096), 0);
        assert_eq!(kv_min.cow_pages_needed(1, 4096), 1);
        assert!(kv_min.free_pages() >= 1);
        kv_min.privatize_past(1, 4096).unwrap();
        kv_max.privatize_past(1, 4096).unwrap();
        assert!(kv_min.trim(0, 0).unwrap());
        assert!(kv_max.trim(0, 0).unwrap());
    }
}

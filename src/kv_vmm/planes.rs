//! Family-agnostic CUDA VMM `PlanePool` and unwind-safe `KvBuf<T>` built on `crate::kv_vmm::KvVmm`.
//!
//! Unifies on-demand 2 MiB paging (`--kv-pool lazy|full`), monotonic high-water truncation (zero page
//! leaks), pre-allocated 2 MiB COW staging, hardware `PROT_READ` active-lane `/btw` page-aliased forks
//! (3-piece interior aliasing for arbitrary alignment), transactional `ensure`, and cumulative
//! dry-run victim accounting across all model families without duplicating VMM plumbing.

use std::collections::HashSet;
use std::mem::ManuallyDrop;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{sys as cu, CudaDevice, CudaSlice, DevicePtr, DeviceSlice};

use super::{KvVmm, Mode, EVICTIONS, FORKS, MAPPED_BYTES, PAGE, POOL_BYTES, RESERVED_BYTES, SHARED_PAGES};

/// Default rows mapped ahead of `pos` (covers verify blocks, seal lag, and look-ahead).
pub const DEFAULT_MARGIN_ROWS: usize = 1024;

/// Unwind-safe owning-or-VMM device buffer.
///
/// Derefs to `CudaSlice<T>` so existing kernel launches and `DevicePtr` calls need no signature
/// changes. On `Drop`, standard `cuMemAlloc` buffers free normally while VMM views leak only the
/// `CudaSlice<T>` wrapper handle — the backing VA and physical handles are released by `KvVmm::drop`.
pub struct KvBuf<T> {
    inner: ManuallyDrop<CudaSlice<T>>,
    is_vmm: bool,
}

impl<T> KvBuf<T> {
    /// Wrap a standard `cuMemAlloc`-backed `CudaSlice<T>`.
    pub fn owned(slice: CudaSlice<T>) -> Self {
        Self { inner: ManuallyDrop::new(slice), is_vmm: false }
    }

    /// Wrap a `KvVmm`-reserved VA as a non-owning `CudaSlice<T>` of `len` elements.
    ///
    /// # Safety
    /// `addr` must be a valid `KvVmm`-reserved device VA of at least `len * size_of::<T>()` bytes
    /// whose owning `PlanePool`/`KvVmm` outlives this `KvBuf<T>`.
    pub unsafe fn from_vmm(dev: &Arc<CudaDevice>, addr: u64, len: usize) -> Self {
        let slice = dev.upgrade_device_ptr::<T>(addr, len);
        Self { inner: ManuallyDrop::new(slice), is_vmm: true }
    }

    pub fn is_vmm(&self) -> bool {
        self.is_vmm
    }

    pub fn as_slice(&self) -> &CudaSlice<T> {
        &self.inner
    }

    pub fn as_slice_mut(&mut self) -> &mut CudaSlice<T> {
        &mut self.inner
    }

    pub fn ptr_u64(&self) -> u64 {
        *self.inner.device_ptr() as u64
    }
}

impl<T> Deref for KvBuf<T> {
    type Target = CudaSlice<T>;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<T> DerefMut for KvBuf<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl<T> Drop for KvBuf<T> {
    fn drop(&mut self) {
        if !self.is_vmm {
            unsafe { ManuallyDrop::drop(&mut self.inner) };
        }
    }
}

/// How a logical token position `rows` maps to byte prefixes within one slot segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowScale {
    /// Linear unit plane: `rows` tokens cover `rows.div_ceil(div).min(cap_units) * unit_bytes` bytes
    /// for mapping/copy, and `(rows / div).min(cap_units) * unit_bytes` bytes strictly immutable.
    Linear {
        unit_bytes: usize,
        div: usize,
        cap_units: usize,
    },
    /// Sealed block plane (SealKV): tokens `< sink_cap` live in the fixed unpooled sink ring;
    /// tokens `>= sink_cap` seal into blocks of `blk_tokens` tokens (`block_bytes` per block across
    /// all local heads of one slot). Mapping/tail-copy use `div_ceil`; immutable alias & write
    /// barriers use `floor` so a partial block is never aliased read-only.
    Sealed {
        sink_cap: usize,
        blk_tokens: usize,
        block_bytes: usize,
        usable_blocks: usize,
    },
}

impl RowScale {
    /// Bytes covering positions `< rows` (mapping & tail copy).
    pub fn prefix_bytes(&self, rows: usize, cap_bytes: usize) -> usize {
        match *self {
            RowScale::Linear { unit_bytes, div, cap_units } => {
                let d = div.max(1);
                rows.div_ceil(d).min(cap_units).saturating_mul(unit_bytes)
            }
            RowScale::Sealed { sink_cap, blk_tokens, block_bytes, usable_blocks } => {
                rows.saturating_sub(sink_cap)
                    .div_ceil(blk_tokens.max(1))
                    .min(usable_blocks)
                    .saturating_mul(block_bytes)
            }
        }
        .min(cap_bytes)
    }

    /// Bytes strictly immutable once positions `< rows` are fixed (aliasing & write barriers).
    pub fn immutable_bytes(&self, rows: usize, cap_bytes: usize) -> usize {
        match *self {
            RowScale::Linear { unit_bytes, div, cap_units } => {
                let d = div.max(1);
                (rows / d).min(cap_units).saturating_mul(unit_bytes)
            }
            RowScale::Sealed { sink_cap, blk_tokens, block_bytes, usable_blocks } => {
                (rows.saturating_sub(sink_cap) / blk_tokens.max(1))
                    .min(usable_blocks)
                    .saturating_mul(block_bytes)
            }
        }
        .min(cap_bytes)
    }
}

/// One positional segment owned by a single slot inside a `KvVmm` reservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotSegment {
    pub addr: u64,
    pub cap_bytes: usize,
    pub scale: RowScale,
}

/// 3-piece interior aliasing plan for one segment during an active-lane `/btw` fork:
/// `[0..head_copy)` copied privately (handles odd-MiB segment boundaries),
/// `[head_copy..head_copy+shared_len)` page-aligned zero-copy alias (hardware `PROT_READ`),
/// `[head_copy+shared_len..head_copy+shared_len+tail_copy)` copied privately.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegmentAlias {
    pub src_at: u64,
    pub dst_at: u64,
    pub head_copy: usize,
    pub shared_len: usize,
    pub tail_copy: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ForkAliasPlan {
    pub ranges: Vec<SegmentAlias>,
}

impl ForkAliasPlan {
    pub fn shared_pages(&self) -> usize {
        self.ranges.iter().map(|r| r.shared_len / PAGE).sum()
    }

    pub fn copy_bytes(&self) -> usize {
        self.ranges.iter().map(|r| r.head_copy + r.tail_copy).sum()
    }
}

/// Pure 3-piece interior aliasing planner (unit-tested with no GPU).
pub fn plan_fork_alias(src_segs: &[SlotSegment], dst_segs: &[SlotSegment], reuse: usize) -> ForkAliasPlan {
    let page64 = PAGE as u64;
    let mut ranges = Vec::with_capacity(src_segs.len());
    for (s, d) in src_segs.iter().zip(dst_segs.iter()) {
        let total = s.scale.prefix_bytes(reuse, s.cap_bytes).min(d.cap_bytes);
        let imm = s.scale.immutable_bytes(reuse, s.cap_bytes).min(total);
        if total == 0 {
            continue;
        }
        let (head_copy, shared_len, tail_copy) = if imm >= PAGE && s.addr % page64 == d.addr % page64 {
            let phase = (s.addr % page64) as usize;
            let head = if phase == 0 { 0 } else { PAGE - phase };
            if imm >= head + PAGE {
                let rem_imm = imm - head;
                let shared = (rem_imm / PAGE) * PAGE;
                (head, shared, total - head - shared)
            } else {
                (0, 0, total)
            }
        } else {
            (0, 0, total)
        };
        ranges.push(SegmentAlias {
            src_at: s.addr,
            dst_at: d.addr,
            head_copy,
            shared_len,
            tail_copy,
        });
    }
    ForkAliasPlan { ranges }
}

/// Pure write-range builder: returns every byte span `[imm(keep_rows)..cap_bytes)` a slot will
/// write (or overwrite) when resuming from `keep_rows`.
pub fn write_ranges_past(segs: &[SlotSegment], keep_rows: usize) -> Vec<(u64, usize)> {
    let mut out = Vec::with_capacity(segs.len());
    for s in segs {
        let keep_b = s.scale.immutable_bytes(keep_rows, s.cap_bytes);
        if keep_b < s.cap_bytes {
            out.push((s.addr + keep_b as u64, s.cap_bytes - keep_b));
        }
    }
    out
}

/// Pure distinct page count in the union of `ranges` (used by fork net-page dry-runs).
pub fn union_page_count(ranges: &[(u64, usize)]) -> usize {
    let page64 = PAGE as u64;
    let mut seen = HashSet::new();
    for &(at, len) in ranges {
        if len == 0 {
            continue;
        }
        let p0 = at / page64;
        let p1 = (at + len as u64).div_ceil(page64);
        for p in p0..p1 {
            seen.insert(p);
        }
    }
    seen.len()
}

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Smallest unit count `>= cap_units` such that `segs_per_slot * units * unit_bytes` is a multiple
/// of 2 MiB (`PAGE`), ensuring identical 2 MiB page phase across all slots of a contiguous slab.
pub fn page_aligned_units(cap_units: usize, unit_bytes: usize, segs_per_slot: usize) -> usize {
    let stride_unit = segs_per_slot.saturating_mul(unit_bytes);
    if stride_unit == 0 || cap_units == 0 {
        return cap_units;
    }
    let step = PAGE / gcd_usize(PAGE, stride_unit);
    cap_units.div_ceil(step).saturating_mul(step)
}

/// Shared CUDA VMM pool controller for any model family's positional KV planes.
pub struct PlanePool {
    dev: Arc<CudaDevice>,
    vmm: Mutex<KvVmm>,
    mode: Mode,
    slots: usize,
    cap_rows: usize,
    floor_rows: usize,
    margin_rows: usize,
    /// Per-slot list of registered positional segments.
    slot_segs: Vec<Vec<SlotSegment>>,
    /// Per-slot contiguously mapped rows (fast-path check; reset to 0 after privatization/alias).
    mapped_rows: Vec<AtomicUsize>,
    /// Per-slot monotonic high-water rows (ensures privatized or rolled-back slots never leak pages).
    high_water: Vec<AtomicUsize>,
    /// Pre-allocated 2 MiB device staging buffer for straddling-page COW preservation.
    cow_buf: Option<CudaSlice<u8>>,
}

impl PlanePool {
    /// Create a new unsealed `PlanePool` for `slots` lanes of logical capacity `cap_rows`.
    /// Call `reserve_*` methods to register positional planes, then `seal_and_map_floor()`.
    pub fn new(
        dev: Arc<CudaDevice>,
        mode: Mode,
        pool_bytes: Option<usize>,
        slots: usize,
        cap_rows: usize,
        floor_rows: usize,
    ) -> Result<Self> {
        ensure!(slots > 0 && cap_rows > 0, "kv-vmm: invalid PlanePool shape slots={slots} cap={cap_rows}");
        if mode == Mode::Lazy {
            if let Some(pb) = pool_bytes {
                crate::memwatch::check_boot_kv_fit(
                    "kv-vmm",
                    slots,
                    cap_rows,
                    pb as u64,
                    crate::memwatch::default_boot_headroom_bytes(!super::is_tp_role()),
                )?;
            }
        }
        dev.bind_to_thread()?;
        let vmm = KvVmm::new(mode, dev.ordinal(), pool_bytes)?;
        let cow_buf = if mode == Mode::Lazy {
            Some(unsafe { dev.alloc::<u8>(PAGE) }.context("kv-vmm: alloc 2 MiB COW staging buffer")?)
        } else {
            None
        };
        Ok(Self {
            dev,
            vmm: Mutex::new(vmm),
            mode,
            slots,
            cap_rows,
            floor_rows: floor_rows.min(cap_rows),
            margin_rows: DEFAULT_MARGIN_ROWS,
            slot_segs: (0..slots).map(|_| Vec::new()).collect(),
            mapped_rows: (0..slots).map(|_| AtomicUsize::new(0)).collect(),
            high_water: (0..slots).map(|_| AtomicUsize::new(0)).collect(),
            cow_buf,
        })
    }

    /// Convenience: create from `--kv-pool` / `--kv-pool-gb` if active (`None` when off or fallback).
    pub fn from_opts(
        dev: Arc<CudaDevice>,
        slots: usize,
        cap_rows: usize,
        floor_rows: usize,
    ) -> Result<Option<Self>> {
        let Some(mode) = super::mode_from_opts() else { return Ok(None) };
        Ok(Some(Self::new(dev, mode, super::pool_bytes_from_opts(), slots, cap_rows, floor_rows)?))
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    pub fn is_lazy(&self) -> bool {
        self.mode == Mode::Lazy
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    pub fn cap_rows(&self) -> usize {
        self.cap_rows
    }

    pub fn floor_extent(&self) -> usize {
        if self.floor_rows == 0 {
            0
        } else {
            super::rows_grid(self.floor_rows.saturating_add(self.margin_rows), self.cap_rows)
        }
    }

    pub fn extent_rows(&self, rows: usize) -> usize {
        if rows == 0 {
            self.floor_extent()
        } else {
            super::rows_grid(rows.saturating_add(self.margin_rows), self.cap_rows)
        }
    }

    /// Reserve ONE contiguous slab `[slots][segs_per_slot][cap_units][unit_bytes]` and register
    /// every slot's segments. Returns the slab base VA.
    pub fn reserve_slab_linear(
        &mut self,
        segs_per_slot: usize,
        cap_units: usize,
        unit_bytes: usize,
        div: usize,
        zero: bool,
    ) -> Result<u64> {
        ensure!(segs_per_slot > 0 && cap_units > 0 && unit_bytes > 0, "kv-vmm: empty linear slab");
        let seg_bytes = cap_units.checked_mul(unit_bytes).context("kv-vmm: seg_bytes overflow")?;
        let slot_stride = segs_per_slot.checked_mul(seg_bytes).context("kv-vmm: slot_stride overflow")?;
        let total_bytes = self.slots.checked_mul(slot_stride).context("kv-vmm: total_bytes overflow")?;
        self.dev.bind_to_thread()?;
        let base = self.vmm.lock().unwrap().reserve(total_bytes, zero)?;
        let scale = RowScale::Linear { unit_bytes, div: div.max(1), cap_units };
        for s in 0..self.slots {
            for g in 0..segs_per_slot {
                let addr = base + (s * slot_stride + g * seg_bytes) as u64;
                self.slot_segs[s].push(SlotSegment { addr, cap_bytes: seg_bytes, scale });
            }
        }
        Ok(base)
    }

    /// Reserve ONE contiguous SealKV slab `[slots][max_blocks][block_bytes]` and register every
    /// slot's segment. Returns the slab base VA.
    pub fn reserve_slab_sealed(
        &mut self,
        max_blocks: usize,
        usable_blocks: usize,
        sink_cap: usize,
        blk_tokens: usize,
        block_bytes: usize,
        zero: bool,
    ) -> Result<u64> {
        ensure!(max_blocks > 0 && block_bytes > 0, "kv-vmm: empty sealed slab");
        let slot_stride = max_blocks.checked_mul(block_bytes).context("kv-vmm: sealed slot_stride overflow")?;
        let total_bytes = self.slots.checked_mul(slot_stride).context("kv-vmm: sealed total_bytes overflow")?;
        self.dev.bind_to_thread()?;
        let base = self.vmm.lock().unwrap().reserve(total_bytes, zero)?;
        let scale = RowScale::Sealed { sink_cap, blk_tokens: blk_tokens.max(1), block_bytes, usable_blocks };
        for s in 0..self.slots {
            self.slot_segs[s].push(SlotSegment {
                addr: base + (s * slot_stride) as u64,
                cap_bytes: slot_stride,
                scale,
            });
        }
        Ok(base)
    }

    /// Reserve ONE per-slot plane `[segs][cap_units][unit_bytes]` exclusively for `slot` (always
    /// 2 MiB-aligned at segment 0, ideal for per-slot layouts like `glm53`, `ling32`, `dsv41`).
    pub fn reserve_slot_linear(
        &mut self,
        slot: usize,
        segs: usize,
        cap_units: usize,
        unit_bytes: usize,
        div: usize,
        zero: bool,
    ) -> Result<u64> {
        ensure!(slot < self.slots, "kv-vmm: slot {slot} >= {}", self.slots);
        ensure!(segs > 0 && cap_units > 0 && unit_bytes > 0, "kv-vmm: empty per-slot plane");
        let seg_bytes = cap_units.checked_mul(unit_bytes).context("kv-vmm: seg_bytes overflow")?;
        let total_bytes = segs.checked_mul(seg_bytes).context("kv-vmm: total_bytes overflow")?;
        self.dev.bind_to_thread()?;
        let base = self.vmm.lock().unwrap().reserve(total_bytes, zero)?;
        let scale = RowScale::Linear { unit_bytes, div: div.max(1), cap_units };
        for g in 0..segs {
            self.slot_segs[slot].push(SlotSegment {
                addr: base + (g * seg_bytes) as u64,
                cap_bytes: seg_bytes,
                scale,
            });
        }
        Ok(base)
    }

    /// Finalize reservations, map the boot floor across all slots (checking pool capacity up front),
    /// publish `/metrics` gauges, and mark `kv_vmm::note_engaged`.
    pub fn seal_and_map_floor(&mut self) -> Result<()> {
        self.dev.bind_to_thread()?;
        let floor = self.floor_extent();
        let mut g = self.vmm.lock().unwrap();
        g.seal();
        if self.mode == Mode::Full {
            for s in 0..self.slots {
                self.mapped_rows[s].store(self.cap_rows, Relaxed);
                self.high_water[s].store(self.cap_rows, Relaxed);
            }
        } else if floor > 0 {
            let mut ranges = Vec::new();
            for s in 0..self.slots {
                for seg in &self.slot_segs[s] {
                    let b = seg.scale.prefix_bytes(floor, seg.cap_bytes);
                    if b > 0 {
                        ranges.push((seg.addr, b));
                    }
                }
            }
            let need = g.pages_needed_union(&ranges)?;
            if need > g.free_pages() {
                bail!(
                    "kv-vmm: pool too small for boot floor ({need} pages = {:.2} GiB needed for {} slots x {} rows, {} pages = {:.2} GiB available)",
                    (need * PAGE) as f64 / (1u64 << 30) as f64,
                    self.slots,
                    floor,
                    g.free_pages(),
                    (g.free_pages() * PAGE) as f64 / (1u64 << 30) as f64
                );
            }
            for (at, len) in ranges {
                g.ensure(at, len)?;
            }
            for s in 0..self.slots {
                self.mapped_rows[s].store(floor, Relaxed);
                self.high_water[s].store(floor, Relaxed);
            }
        }
        POOL_BYTES.store(g.pool_bytes() as u64, Relaxed);
        MAPPED_BYTES.store(g.mapped_bytes() as u64, Relaxed);
        RESERVED_BYTES.store(g.reserved_bytes() as u64, Relaxed);
        SHARED_PAGES.store(g.shared_mappings() as u64, Relaxed);
        drop(g);
        super::note_engaged(self.mode);
        Ok(())
    }

    fn extent_ranges(&self, slot: usize, want_rows: usize) -> Vec<(u64, usize)> {
        self.slot_segs[slot]
            .iter()
            .filter_map(|seg| {
                let b = seg.scale.prefix_bytes(want_rows, seg.cap_bytes);
                (b > 0).then_some((seg.addr, b))
            })
            .collect()
    }

    /// Transactional ensure: checks `pages_needed_union <= free_pages()` BEFORE mutating page tables.
    pub fn ensure(&self, slot: usize, rows: usize) -> Result<()> {
        ensure!(slot < self.slots, "kv-vmm: slot {slot} >= {}", self.slots);
        if self.mode == Mode::Full {
            return Ok(());
        }
        let want = self.extent_rows(rows);
        if want == 0 || want <= self.mapped_rows[slot].load(Relaxed) {
            return Ok(());
        }
        let ranges = self.extent_ranges(slot, want);
        let mut g = self.vmm.lock().unwrap();
        let need = g.pages_needed_union(&ranges)?;
        if need > g.free_pages() {
            bail!("kv-vmm: pool exhausted (need {need} pages, {} free)", g.free_pages());
        }
        self.dev.bind_to_thread()?;
        self.high_water[slot].fetch_max(want, Relaxed);
        for (at, len) in ranges {
            g.ensure(at, len)?;
        }
        self.mapped_rows[slot].store(want, Relaxed);
        Ok(())
    }

    /// Unmap all pages wholly past `keep` rows (floored at `floor_extent()`). Driven by monotonic
    /// `high_water[slot]` so privatized or rolled-back slots never leak pages.
    pub fn truncate(&self, slot: usize, keep: usize, stream: cu::CUstream) -> Result<usize> {
        ensure!(slot < self.slots, "kv-vmm: slot {slot} >= {}", self.slots);
        if self.mode == Mode::Full {
            return Ok(0);
        }
        let keep = self.extent_rows(keep.max(self.floor_rows));
        if keep >= self.high_water[slot].load(Relaxed) && keep >= self.mapped_rows[slot].load(Relaxed) {
            return Ok(0);
        }
        let mut g = self.vmm.lock().unwrap();
        self.dev.bind_to_thread()?;
        self.dev.synchronize()?;
        if !stream.is_null() {
            unsafe { cudarc::driver::result::stream::synchronize(stream)?; }
        }
        self.mapped_rows[slot].fetch_min(keep, Relaxed);
        let mut freed = 0usize;
        for seg in &self.slot_segs[slot] {
            let keep_b = seg.scale.prefix_bytes(keep, seg.cap_bytes);
            if keep_b < seg.cap_bytes {
                freed += g.drop_range(seg.addr + keep_b as u64, seg.cap_bytes - keep_b)?;
            }
        }
        self.high_water[slot].store(keep, Relaxed);
        Ok(freed)
    }

    /// True iff any aliased (`refs > 1`) page on `slot` overlaps `[keep_rows..cap)`.
    pub fn needs_privatize(&self, slot: usize, keep_rows: usize) -> Result<bool> {
        ensure!(slot < self.slots, "kv-vmm: slot {slot} >= {}", self.slots);
        if self.mode == Mode::Full {
            return Ok(false);
        }
        let g = self.vmm.lock().unwrap();
        if g.shared_mappings() == 0 {
            return Ok(false);
        }
        let wr = write_ranges_past(&self.slot_segs[slot], keep_rows);
        Ok(g.shared_pages_touched_union(&wr)? > 0)
    }

    /// Distinct straddling aliased pages that `privatize_past(slot, keep_rows)` needs to COW-refill.
    pub fn cow_pages_needed(&self, slot: usize, keep_rows: usize) -> Result<usize> {
        ensure!(slot < self.slots, "kv-vmm: slot {slot} >= {}", self.slots);
        if self.mode == Mode::Full {
            return Ok(0);
        }
        let g = self.vmm.lock().unwrap();
        let page64 = PAGE as u64;
        let mut seen = HashSet::new();
        for (at, _len) in write_ranges_past(&self.slot_segs[slot], keep_rows) {
            if at % page64 != 0 && g.is_shared_page(at) {
                seen.insert(at - at % page64);
            }
        }
        Ok(seen.len())
    }

    /// Write barrier before any write to rows `>= keep_rows` on `slot`: unmaps every aliased
    /// `PROT_READ` page touched by `[keep_rows..cap)`, COW-preserving straddling page prefixes
    /// through the pre-allocated 2 MiB staging buffer. Transactional on COW pool headroom.
    pub fn privatize_past(&self, slot: usize, keep_rows: usize, stream: cu::CUstream) -> Result<usize> {
        ensure!(slot < self.slots, "kv-vmm: slot {slot} >= {}", self.slots);
        if self.mode == Mode::Full {
            return Ok(0);
        }
        let wr = write_ranges_past(&self.slot_segs[slot], keep_rows);
        let mut g = self.vmm.lock().unwrap();
        if g.shared_pages_touched_union(&wr)? == 0 {
            return Ok(0);
        }
        let page64 = PAGE as u64;
        let mut cow_pages = HashSet::new();
        for &(at, _len) in &wr {
            if at % page64 != 0 && g.is_shared_page(at) {
                cow_pages.insert(at - at % page64);
            }
        }
        if cow_pages.len() > g.free_pages() {
            bail!(
                "kv-vmm: pool exhausted (COW privatize needs {} pages, {} free)",
                cow_pages.len(),
                g.free_pages()
            );
        }
        let cow_ptr = *self.cow_buf.as_ref().context("kv-vmm: missing COW staging buffer")?.device_ptr() as u64;
        self.dev.bind_to_thread()?;
        self.dev.synchronize()?;
        if !stream.is_null() {
            unsafe { cudarc::driver::result::stream::synchronize(stream)?; }
        }
        // Contiguous fast-path no longer holds; reset `mapped_rows` while PRESERVING `high_water`.
        self.mapped_rows[slot].store(0, Relaxed);
        let mut n = 0usize;
        for (at, len) in wr {
            let cow = if at % page64 != 0 && g.is_shared_page(at) {
                let page_at = at - at % page64;
                let keep_b = (at - page_at) as usize;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(cow_ptr, page_at, keep_b, stream)?;
                    cudarc::driver::result::stream::synchronize(stream)?;
                }
                Some((page_at, keep_b))
            } else {
                None
            };
            n += g.privatize_range(at, len)?;
            if let Some((page_at, keep_b)) = cow {
                g.ensure(page_at, PAGE)?;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(page_at, cow_ptr, keep_b, stream)?;
                    cudarc::driver::result::stream::synchronize(stream)?;
                }
            }
        }
        Ok(n)
    }

    /// Zero-copy active-lane `/btw` fork: privatizes `dst`, drops `dst`'s private pages over
    /// interior aligned regions, and aliases `src`'s immutable `[0..reuse)` 2 MiB pages into `dst`
    /// with hardware `PROT_READ` COW protection. Caller then calls `ensure(dst, plen)` and
    /// `copy_fork_tail(&plan, stream)`.
    pub fn alias_fork(&self, src: usize, dst: usize, reuse: usize, stream: cu::CUstream) -> Result<ForkAliasPlan> {
        ensure!(self.mode == Mode::Lazy, "kv-vmm: alias_fork is lazy-pool only");
        ensure!(src < self.slots && dst < self.slots && src != dst, "kv-vmm: invalid fork {src} -> {dst}");
        self.privatize_past(dst, 0, stream)?;
        let plan = plan_fork_alias(&self.slot_segs[src], &self.slot_segs[dst], reuse);
        let mut g = self.vmm.lock().unwrap();
        self.dev.bind_to_thread()?;
        self.dev.synchronize()?;
        if !stream.is_null() {
            unsafe { cudarc::driver::result::stream::synchronize(stream)?; }
        }
        let want = self.extent_rows(reuse);
        self.high_water[dst].fetch_max(want, Relaxed);
        if plan.shared_pages() == 0 {
            return Ok(plan);
        }
        self.mapped_rows[dst].store(0, Relaxed);
        for r in &plan.ranges {
            if r.shared_len > 0 {
                g.drop_range(r.dst_at + r.head_copy as u64, r.shared_len)?;
            }
        }
        let mut done: Vec<(u64, usize)> = Vec::new();
        for r in &plan.ranges {
            if r.shared_len == 0 {
                continue;
            }
            let sa = r.src_at + r.head_copy as u64;
            let da = r.dst_at + r.head_copy as u64;
            match g.alias_range(sa, da, r.shared_len) {
                Ok(_) => done.push((da, r.shared_len)),
                Err(e) => {
                    for (at, len) in done {
                        let _ = g.drop_range(at, len);
                    }
                    return Err(e);
                }
            }
        }
        Ok(plan)
    }

    /// Roll back `dst`'s aliased mappings after a failed fork, preserving `high_water` for clean truncate.
    pub fn alias_rollback(&self, dst: usize, plan: &ForkAliasPlan, stream: cu::CUstream) {
        if self.mode != Mode::Lazy || dst >= self.slots {
            return;
        }
        let mut g = self.vmm.lock().unwrap();
        let _ = self.dev.bind_to_thread();
        let _ = self.dev.synchronize();
        if !stream.is_null() {
            unsafe { let _ = cudarc::driver::result::stream::synchronize(stream); }
        }
        self.mapped_rows[dst].store(0, Relaxed);
        for r in &plan.ranges {
            if r.shared_len > 0 {
                let _ = g.drop_range(r.dst_at + r.head_copy as u64, r.shared_len);
            }
        }
    }

    /// Copy unaligned head and tail slices of a `ForkAliasPlan` on `stream` (call AFTER `ensure(dst, plen)`).
    pub fn copy_fork_tail(&self, plan: &ForkAliasPlan, stream: cu::CUstream) -> Result<()> {
        for r in &plan.ranges {
            if r.head_copy > 0 {
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(r.dst_at, r.src_at, r.head_copy, stream)?;
                }
            }
            if r.tail_copy > 0 {
                let off = (r.head_copy + r.shared_len) as u64;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(r.dst_at + off, r.src_at + off, r.tail_copy, stream)?;
                }
            }
        }
        Ok(())
    }

    /// Read-only dry-run: exact net new physical pages required by a non-fork admission on `slot`
    /// for `rows` tokens (preserving `[0..keep_rows)`).
    pub fn net_pages_needed(&self, slot: usize, rows: usize, keep_rows: usize) -> Result<usize> {
        ensure!(slot < self.slots, "kv-vmm: slot {slot} >= {}", self.slots);
        if self.mode == Mode::Full {
            return Ok(0);
        }
        let want = self.extent_rows(rows);
        let ext = self.extent_ranges(slot, want);
        let wr = write_ranges_past(&self.slot_segs[slot], keep_rows);
        let g = self.vmm.lock().unwrap();
        let unmapped = g.pages_needed_union(&ext)?;
        let shared_w = g.shared_pages_touched_union(&wr)?;
        let shared_e = g.shared_pages_touched_union(&ext)?;
        Ok(unmapped.saturating_add(shared_w.min(shared_e)))
    }

    /// Pages a lane with `rows` rows maps when it starts from nothing.
    pub fn extent_pages(&self, slot: usize, rows: usize) -> Result<usize> {
        ensure!(slot < self.slots, "kv-vmm: slot {slot} >= {}", self.slots);
        Ok(union_page_count(&self.extent_ranges(slot, self.extent_rows(rows))))
    }

    /// Read-only dry-run: exact net new physical pages required for an active-lane fork `src -> dst`.
    pub fn fork_pages_needed(&self, src: usize, dst: usize, reuse: usize, rows: usize) -> Result<usize> {
        ensure!(src < self.slots && dst < self.slots && src != dst, "kv-vmm: invalid fork {src} -> {dst}");
        if self.mode == Mode::Full {
            return Ok(0);
        }
        let want = self.extent_rows(rows);
        let ext = self.extent_ranges(dst, want);
        let total = union_page_count(&ext);
        let plan = plan_fork_alias(&self.slot_segs[src], &self.slot_segs[dst], reuse);
        let g = self.vmm.lock().unwrap();
        let priv_mapped = g.private_pages_mapped_union(&ext)?;
        Ok(total.saturating_sub(plan.shared_pages()).saturating_sub(priv_mapped))
    }

    /// Read-only dry-run: exact physical pages returned by sequentially truncating `victims` to floor.
    pub fn victims_pages_freed(&self, victims: &[usize]) -> Result<usize> {
        if self.mode == Mode::Full || victims.is_empty() {
            return Ok(0);
        }
        let keep = self.floor_extent();
        let mut lists = Vec::with_capacity(victims.len());
        for &slot in victims {
            ensure!(slot < self.slots, "kv-vmm: victim slot {slot} >= {}", self.slots);
            let mut ranges = Vec::new();
            for seg in &self.slot_segs[slot] {
                let keep_b = seg.scale.prefix_bytes(keep, seg.cap_bytes);
                if keep_b < seg.cap_bytes {
                    ranges.push((seg.addr + keep_b as u64, seg.cap_bytes - keep_b));
                }
            }
            lists.push(ranges);
        }
        self.vmm.lock().unwrap().pages_freed_seq(&lists)
    }

    /// Ensure `slot` has rows `< rows`, evicting idle victims returned by `pick_victim` (never
    /// evicting `keep` slots) when the pool is full. Counts each eviction in `EVICTIONS`.
    pub fn ensure_with_evict<F>(
        &self,
        slot: usize,
        rows: usize,
        stream: cu::CUstream,
        mut pick_victim: F,
    ) -> Result<()>
    where
        F: FnMut() -> Option<usize>,
    {
        if self.mode == Mode::Full {
            return Ok(());
        }
        loop {
            match self.ensure(slot, rows) {
                Ok(()) => return Ok(()),
                Err(e) if super::is_exhausted(&e) => {
                    let Some(v) = pick_victim() else { return Err(e) };
                    self.truncate(v, 0, stream)?;
                    EVICTIONS.fetch_add(1, Relaxed);
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Privatize `slot` past `keep_rows`, pre-evicting idle victims via `pick_victim` whenever
    /// COW straddling-page refills need pool headroom.
    pub fn privatize_with_evict<F>(
        &self,
        slot: usize,
        keep_rows: usize,
        stream: cu::CUstream,
        mut pick_victim: F,
    ) -> Result<usize>
    where
        F: FnMut() -> Option<usize>,
    {
        if self.mode == Mode::Full {
            return Ok(0);
        }
        loop {
            let need = self.cow_pages_needed(slot, keep_rows)?;
            if need <= self.free_pages() {
                break;
            }
            let Some(v) = pick_victim() else {
                bail!("kv-vmm: pool exhausted (COW privatize needs {need} pages, {} free)", self.free_pages());
            };
            self.truncate(v, 0, stream)?;
            EVICTIONS.fetch_add(1, Relaxed);
        }
        self.privatize_past(slot, keep_rows, stream)
    }

    /// Increment global active-lane fork counter (`/metrics velogb10_kv_vmm_forks_total`).
    pub fn note_fork(&self) {
        FORKS.fetch_add(1, Relaxed);
    }

    pub fn high_water_rows(&self, slot: usize) -> usize {
        self.high_water.get(slot).map_or(0, |a| a.load(Relaxed))
    }

    pub fn mapped_rows(&self, slot: usize) -> usize {
        self.mapped_rows.get(slot).map_or(0, |a| a.load(Relaxed))
    }

    pub fn free_pages(&self) -> usize {
        self.vmm.lock().unwrap().free_pages()
    }

    pub fn pool_pages(&self) -> usize {
        self.vmm.lock().unwrap().pool_pages()
    }

    pub fn pool_bytes(&self) -> usize {
        self.vmm.lock().unwrap().pool_bytes()
    }

    pub fn shared_mappings(&self) -> usize {
        self.vmm.lock().unwrap().shared_mappings()
    }

    /// `(pool_bytes, mapped_bytes, reserved_bytes)`.
    pub fn stats(&self) -> (usize, usize, usize) {
        let g = self.vmm.lock().unwrap();
        (g.pool_bytes(), g.mapped_bytes(), g.reserved_bytes())
    }

    /// Deterministic boot-time geometry hash for TP agreement (`Mode::Full` hashes only mode;
    /// `Mode::Lazy` hashes pool/reserved/free/slots/cap so all ranks prove identical page tables).
    pub fn boot_digest(&self) -> u64 {
        let g = self.vmm.lock().unwrap();
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |x: u64| {
            h ^= x;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        mix(0x4B56_5002);
        mix(if self.mode == Mode::Lazy { 2 } else { 1 });
        if self.mode == Mode::Lazy {
            mix(g.pool_bytes() as u64);
            mix(g.reserved_bytes() as u64);
            mix(g.free_pages() as u64);
            mix(self.slots as u64);
            mix(self.cap_rows as u64);
        }
        h
    }

    /// Lightweight per-step `(free_pages, shared_mappings)` pair for TP lockstep verification.
    pub fn step_fingerprint(&self) -> (u32, u32) {
        let g = self.vmm.lock().unwrap();
        (g.free_pages() as u32, g.shared_mappings() as u32)
    }
}

/// Host-side slot metadata used by [`pick_vmm_victims`] for deterministic TP-lockstep-safe eviction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotActivity {
    pub slot: usize,
    pub active: bool,
    pub last_used_seq: u64,
    pub mapped_rows: usize,
}

/// Pure, deterministic victim-slot selector: chooses idle, non-protected slots with mapped rows
/// in strictly ascending `(last_used_seq, slot)` order until cumulative freed pages reach
/// `pages_needed`. Identical ordering on every TP rank guarantees lockstep VMM eviction.
pub fn select_victim_slots_pure(
    slots: &[SlotActivity],
    protected: &[usize],
    pages_needed: usize,
    pages_for_slot: impl Fn(usize) -> usize,
) -> Vec<usize> {
    if pages_needed == 0 {
        return Vec::new();
    }
    let mut candidates: Vec<&SlotActivity> = slots
        .iter()
        .filter(|s| !s.active && s.mapped_rows > 0 && !protected.contains(&s.slot))
        .collect();
    candidates.sort_by_key(|s| (s.last_used_seq, s.slot));

    let mut chosen = Vec::new();
    let mut freed = 0usize;
    for cand in candidates {
        let gain = pages_for_slot(cand.slot);
        if gain == 0 {
            continue;
        }
        chosen.push(cand.slot);
        freed = freed.saturating_add(gain);
        if freed >= pages_needed {
            break;
        }
    }
    chosen
}

/// Deterministic TP-lockstep-safe VMM victim picker backed by [`PlanePool::victims_pages_freed`].
pub fn pick_vmm_victims(
    slots: &[SlotActivity],
    protected: &[usize],
    pages_needed: usize,
    pool: &PlanePool,
) -> Vec<usize> {
    if pages_needed == 0 {
        return Vec::new();
    }
    let mut candidates: Vec<&SlotActivity> = slots
        .iter()
        .filter(|s| !s.active && s.mapped_rows > 0 && !protected.contains(&s.slot))
        .collect();
    candidates.sort_by_key(|s| (s.last_used_seq, s.slot));

    let mut chosen = Vec::new();
    for cand in candidates {
        chosen.push(cand.slot);
        if pool.victims_pages_freed(&chosen).unwrap_or(0) >= pages_needed {
            break;
        }
    }
    chosen
}

/// Canonical Prometheus KV-pool byte registration (`init`) and live occupancy publisher (`publish`)
/// for both lazy-VMM and eager modes.
pub fn init_kv_metrics(
    n_slots: usize,
    max_pos: usize,
    pool: Option<&PlanePool>,
    eager_trunk_bytes: u64,
    aux_bytes: u64,
    draft_bytes: u64,
) {
    crate::metrics::kv_pool_init(n_slots, max_pos);
    let trunk = pool.map_or(eager_trunk_bytes, |p| p.pool_bytes() as u64);
    crate::metrics::kv_pool_add_bytes(0, trunk);
    crate::metrics::kv_pool_add_bytes(1, aux_bytes);
    crate::metrics::kv_pool_add_bytes(2, draft_bytes);
}

/// Publish per-lane `(used_positions, cached_positions)` occupancy pairs to `/metrics`.
#[inline]
pub fn publish_kv_metrics(lanes: impl Iterator<Item = (usize, usize)>) {
    crate::metrics::kv_publish(lanes);
}

/// Check TP KV-head uniformity across all global attention layers and record TP VMM eligibility
/// via `kv_vmm::note_tp_role` + `kv_vmm::note_tp_shards`.
pub fn check_tp_uniform_kv_heads<F>(
    world: usize,
    global_layer_kv_heads: &[usize],
    shard_kv_heads: F,
) -> bool
where
    F: Fn(usize, usize) -> Result<usize>,
{
    if world <= 1 {
        return true;
    }
    crate::kv_vmm::note_tp_role();
    let uniform = global_layer_kv_heads.iter().all(|&kv_total| {
        let Ok(k0) = shard_kv_heads(0, kv_total) else {
            return false;
        };
        (1..world).all(|r| shard_kv_heads(r, kv_total).map_or(false, |kr| kr == k0))
    });
    crate::kv_vmm::note_tp_shards(uniform);
    uniform
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plane_pool_3piece_interior_and_sealed_floor_math() {
        let base = 0x1_0000_0000u64;
        // 1. Odd-MiB aligned pair (same 1 MiB phase): 3-piece interior aliasing
        let s0 = SlotSegment {
            addr: base + (1 << 20),
            cap_bytes: 16 * PAGE,
            scale: RowScale::Linear { unit_bytes: 512, div: 1, cap_units: 65536 },
        };
        let d0 = SlotSegment {
            addr: base + 16 * PAGE as u64 + (1 << 20),
            cap_bytes: 16 * PAGE,
            scale: s0.scale,
        };
        // 2. Phase-mismatched pair: clean copy-only fallback
        let s1 = SlotSegment {
            addr: base + 0x1000_0000,
            cap_bytes: 8 * PAGE,
            scale: RowScale::Linear { unit_bytes: 256, div: 4, cap_units: 65536 },
        };
        let d1 = SlotSegment {
            addr: base + 0x1000_0000 + (1 << 20),
            cap_bytes: 8 * PAGE,
            scale: s1.scale,
        };
        // 3. Sealed block plane (sink=128, blk=16, block_bytes=4096): reuse=128 + 16*1024 + 5
        //    -> imm_blocks = 1024 -> 4 MiB = 2 pages aliased; prefix_blocks = 1025 -> +4096 B tail copied!
        let s2 = SlotSegment {
            addr: base + 0x2000_0000,
            cap_bytes: 8 * PAGE,
            scale: RowScale::Sealed { sink_cap: 128, blk_tokens: 16, block_bytes: 4096, usable_blocks: 4096 },
        };
        let d2 = SlotSegment {
            addr: base + 0x2000_0000 + 8 * PAGE as u64,
            cap_bytes: 8 * PAGE,
            scale: s2.scale,
        };
        let reuse = 128 + 16 * 1024 + 5; // 16517
        let plan = plan_fork_alias(&[s0, s1, s2], &[d0, d1, d2], reuse);
        // Seg 0: 16517 * 512 = 8_456_704 B (~8.06 MiB) -> 1 MiB head + 6 MiB (3 pages) shared + tail
        assert_eq!(plan.ranges[0].head_copy, 1 << 20);
        assert_eq!(plan.ranges[0].shared_len, 3 * PAGE);
        assert_eq!(plan.ranges[0].tail_copy, 16517 * 512 - (1 << 20) - 3 * PAGE);
        // Seg 1: phase mismatch -> 0 shared, full ceil(16517/4)*256 = 4130*256 copied
        assert_eq!(plan.ranges[1].shared_len, 0);
        assert_eq!(plan.ranges[1].tail_copy, 16517usize.div_ceil(4) * 256);
        // Seg 2: 2 full sealed pages (4 MiB) aliased, 1 partial sealed block (4096 B) copied!
        assert_eq!(plan.ranges[2].head_copy, 0);
        assert_eq!(plan.ranges[2].shared_len, 2 * PAGE);
        assert_eq!(plan.ranges[2].tail_copy, 4096);
        assert_eq!(plan.shared_pages(), 5);

        // Write barrier on Seg 2 at reuse=16517 starts at floor block 1024 (4 MiB), covering partial block 1024!
        let wr = write_ranges_past(&[s2], reuse);
        assert_eq!(wr, vec![(s2.addr + 2 * PAGE as u64, 6 * PAGE)]);

        // Alignment helper: 262145 rows @ 288 B -> multiple of 65536 (65536*288 = 9*2 MiB) -> 327680
        assert_eq!(page_aligned_units(262_145, 288, 1), 327_680);
        assert_eq!(page_aligned_units(262_144, 512, 1), 262_144);
    }

    #[test]
    fn plane_pool_gpu_lazy_fork_cow_and_zero_leak() {
        let dev = CudaDevice::new(0).expect("cuda dev 0");
        dev.bind_to_thread().unwrap();
        // 2 slots x 32768 rows x 512 B/row = 16 MiB/slot (8 pages/slot); pool = 12 pages (24 MiB)
        let mut pool = PlanePool::new(dev.clone(), Mode::Lazy, Some(12 * PAGE), 2, 32_768, 4096).unwrap();
        let base = pool.reserve_slab_linear(1, 32_768, 512, 1, false).unwrap();
        let buf = unsafe { KvBuf::<u8>::from_vmm(&dev, base, 2 * 32_768 * 512) };
        assert!(buf.is_vmm());
        assert_eq!(buf.ptr_u64(), base);
        pool.seal_and_map_floor().unwrap();
        // Boot floor: extent(4096) = 8192 rows = 4 MiB = 2 pages per slot -> 4 mapped, 8 free!
        assert_eq!(pool.free_pages(), 8);
        assert_eq!(pool.shared_mappings(), 0);

        // Grow slot 0 to 15000 rows -> extent 16384 rows = 8 MiB = 4 pages (+2 pages -> 6 free).
        pool.ensure(0, 15_000).unwrap();
        assert_eq!(pool.free_pages(), 6);

        // Fill slot 0 rows 0..10000 (5_120_000 B = 2 full pages + 925_696 B tail) with deterministic pattern.
        let reuse = 10_000usize;
        let nbytes = reuse * 512;
        let pat: Vec<u8> = (0..nbytes).map(|i| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xFF) as u8).collect();
        unsafe {
            cudarc::driver::result::memcpy_htod_sync(base as cu::CUdeviceptr, &pat).unwrap();
        }

        // Active-lane fork slot 0 -> slot 1 at reuse=10000:
        // 2 full pages (4 MiB) aliased RO; slot 1's 2 private floor pages get dropped -> +2 free!
        let null_stream: cu::CUstream = std::ptr::null_mut();
        let plan = pool.alias_fork(0, 1, reuse, null_stream).unwrap();
        assert_eq!(plan.shared_pages(), 2);
        assert_eq!(plan.copy_bytes(), nbytes - 2 * PAGE);
        assert_eq!(pool.shared_mappings(), 2);
        // Ensure slot 1 to 10500 rows (extent 12288 = 3 pages: 2 aliased + 1 private tail page!)
        pool.ensure(1, 10_500).unwrap();
        pool.copy_fork_tail(&plan, null_stream).unwrap();
        dev.synchronize().unwrap();

        // Read back full [0..reuse) from slot 1 and verify 100% byte-identical!
        let dst_base = base + (32_768 * 512) as u64;
        let mut got = vec![0u8; nbytes];
        unsafe {
            cudarc::driver::result::memcpy_dtoh_sync(&mut got, dst_base as cu::CUdeviceptr).unwrap();
        }
        assert_eq!(got, pat, "forked slot 1 bytes must match slot 0 across aliased pages + tail");

        // Mid-page straddling COW privatization on slot 1 at keep_rows = 6000 (inside page 1: 6000*512 = 3_072_000 B):
        // Page 0 stays aliased RO (refs=2), Page 1 is COW-preserved [0..974848) and privatized!
        assert_eq!(pool.cow_pages_needed(1, 6000).unwrap(), 1);
        let priv_n = pool.privatize_past(1, 6000, null_stream).unwrap();
        assert_eq!(priv_n, 1);
        assert_eq!(pool.shared_mappings(), 1); // only page 0 still shared!

        // Verify page 1 prefix [2*1024*1024 .. 6000*512) survived COW intact AND slot 1 can write at row 6000!
        let mut got_keep = vec![0u8; 6000 * 512];
        unsafe {
            cudarc::driver::result::memcpy_dtoh_sync(&mut got_keep, dst_base as cu::CUdeviceptr).unwrap();
        }
        assert_eq!(got_keep, pat[..6000 * 512], "COW straddling page prefix must be preserved byte-exact");
        let write_probe = vec![0xA5u8; 4096];
        unsafe {
            cudarc::driver::result::memcpy_htod_sync((dst_base + (6000 * 512) as u64) as cu::CUdeviceptr, &write_probe).unwrap();
            // Slot 0's page 1 was restored to PROT_READWRITE too -> writing there must also succeed!
            cudarc::driver::result::memcpy_htod_sync((base + (6000 * 512) as u64) as cu::CUdeviceptr, &write_probe).unwrap();
        }

        // Full privatization on slot 1 + truncate both slots back to floor -> 0 shared, 0 leaked pages!
        pool.privatize_past(1, 0, null_stream).unwrap();
        assert_eq!(pool.shared_mappings(), 0);
        pool.truncate(0, 0, null_stream).unwrap();
        pool.truncate(1, 0, null_stream).unwrap();
        // Ensure floor is mapped on slot 1 again (privatize_past(1, 0) unmapped page 0).
        pool.ensure(1, 1).unwrap();
        assert_eq!(pool.free_pages(), 8, "all non-floor pages must return to pool (zero leaks)");

        // Drop VMM KvBuf before PlanePool: must NOT call cuMemFree!
        drop(buf);
        drop(pool);
    }

    #[test]
    fn select_victim_slots_pure_orders_lru_and_respects_exclusions() {
        let slots = vec![
            SlotActivity { slot: 0, active: true, last_used_seq: 1, mapped_rows: 8192 },
            SlotActivity { slot: 1, active: false, last_used_seq: 5, mapped_rows: 8192 },
            SlotActivity { slot: 2, active: false, last_used_seq: 2, mapped_rows: 8192 },
            SlotActivity { slot: 3, active: false, last_used_seq: 2, mapped_rows: 8192 },
            SlotActivity { slot: 4, active: false, last_used_seq: 1, mapped_rows: 0 },
            SlotActivity { slot: 5, active: false, last_used_seq: 3, mapped_rows: 8192 },
        ];
        // Protected slot 2 and active slot 0 and zero-row slot 4 must be skipped.
        // Remaining order: slot 3 (seq=2), slot 5 (seq=3), slot 1 (seq=5).
        let victims = select_victim_slots_pure(&slots, &[2], 5, |s| match s {
            3 => 3,
            5 => 3,
            1 => 4,
            _ => 0,
        });
        assert_eq!(victims, vec![3, 5]);
        assert!(select_victim_slots_pure(&slots, &[2], 0, |_| 3).is_empty());
    }
}

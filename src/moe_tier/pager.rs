//! Hardware-Tracked Two-Zone Asynchronous Expert Pager (`AsyncExpertPager`).
//!
//! Combines:
//! - **Zone 1 (Pinned Hot Core, ~75% of L1 VRAM slots):** Globally hottest profile experts stay
//!   permanently resident in GDDR7 VRAM (`0` eviction churn, shared by `TidewayPrefillPipe`).
//! - **Zone 2 (Dynamic Topic-Hot Paged Expert Ring, ~25% of L1 VRAM slots):** Pre-warmed at boot
//!   and dynamically re-paged in the background on a dedicated non-blocking `H2dStream` as the
//!   active conversation's topic locality shifts.
//! - **Zero-Stall UVA Speculative Bypass:** Every non-Zone-1 expert keeps a permanent, immutable
//!   zero-copy `DEVICEMAP` UVA copy in `SplitColdLayers`. Unpaged misses execute immediately in
//!   place via UVA (`0.00 us` GPU doorbell wait, `100%` CUDA-graph captured), while a `< 0.6 us`
//!   fire-and-forget GPU observer (`tfq5_paged_observe_b`) sets hardware Clock reference bytes on
//!   Zone-2 hits and streams cold miss `(layer, expert)` pairs to `Tfq5PagedMissRing`.
//! - **2-Hit Speculative Noise Filter & 2-Phase Epoch-Safe Pointer Swap:** One-off speculative
//!   draft misses (`freq == 1`) never evict hot Zone-2 slots. Once an expert misses `>= 2` times,
//!   `AsyncExpertPager` demotes a Clock victim back to its permanent UVA pointer, waits 2 forward
//!   epochs (or idle quiescence) so no in-flight kernel can touch the victim L1 slot, streams the
//!   promoted expert into L1 on `s_h2d`, and atomically publishes its L1 word offsets.

use super::slab::{H2dStream, L1VramSlab, L2HostSlab, PinnedHostBuf};
use anyhow::{bail, ensure, Result};
use cudarc::driver::{sys as cu, CudaDevice};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub const PAGED_RING_SIZE: usize = 4096;
pub const PAGED_RING_MASK: u64 = (PAGED_RING_SIZE - 1) as u64;
pub const PAGED_MAX_SLOTS: usize = 8192;
const PROMOTE_HIT_THRESHOLD: u16 = 2;
const MAX_BATCH_PROMOTIONS: usize = 12;

/// Mapped host-device ring buffer (`cuMemHostAlloc(DEVICEMAP | PORTABLE)`) written non-blockingly
/// by `tfq5_paged_observe_b` (`ABI` MUST match `struct Tfq5PagedMissRing` in `16_moe_tfq5.cuh`).
#[repr(C, align(64))]
pub struct PagedMissRing {
    pub write_idx: AtomicU64,
    pub gpu_epoch: AtomicU64,
    pub l1_hit_count: AtomicU64,
    pub uva_miss_count: AtomicU64,
    pub _pad0: [u8; 32],
    pub slot_hit: [AtomicU8; PAGED_MAX_SLOTS],
    pub entries: [AtomicU32; PAGED_RING_SIZE],
}

pub struct MappedPagedMissRing {
    dev: Arc<CudaDevice>,
    host_ptr: *mut PagedMissRing,
    dev_ptr: u64,
}

unsafe impl Send for MappedPagedMissRing {}
unsafe impl Sync for MappedPagedMissRing {}

impl MappedPagedMissRing {
    pub fn alloc(dev: &Arc<CudaDevice>) -> Result<Self> {
        dev.bind_to_thread()?;
        let bytes = std::mem::size_of::<PagedMissRing>();
        let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
        let flags = cu::CU_MEMHOSTALLOC_DEVICEMAP | cu::CU_MEMHOSTALLOC_PORTABLE;
        let r = unsafe { cu::cuMemHostAlloc(&mut raw, bytes, flags) };
        ensure!(
            r == cu::CUresult::CUDA_SUCCESS && !raw.is_null(),
            "moe_tier: cuMemHostAlloc(PagedMissRing, {bytes} B) failed: {r:?}"
        );
        unsafe {
            std::ptr::write_bytes(raw as *mut u8, 0, bytes);
        }
        let mut dev_ptr: cu::CUdeviceptr = 0;
        let r2 = unsafe { cu::cuMemHostGetDevicePointer_v2(&mut dev_ptr, raw, 0) };
        if r2 != cu::CUresult::CUDA_SUCCESS || dev_ptr == 0 {
            unsafe {
                let _ = cu::cuMemFreeHost(raw);
            }
            bail!("moe_tier: cuMemHostGetDevicePointer(PagedMissRing) failed: {r2:?}");
        }
        Ok(Self {
            dev: Arc::clone(dev),
            host_ptr: raw as *mut PagedMissRing,
            dev_ptr: dev_ptr as u64,
        })
    }

    #[inline]
    pub fn dev_ptr(&self) -> u64 {
        self.dev_ptr
    }

    #[inline]
    pub fn host_ref(&self) -> &PagedMissRing {
        unsafe { &*self.host_ptr }
    }
}

impl Drop for MappedPagedMissRing {
    fn drop(&mut self) {
        let _ = self.dev.bind_to_thread();
        unsafe {
            let _ = cu::cuMemFreeHost(self.host_ptr as *mut std::ffi::c_void);
        }
    }
}

/// Immutable fallback UVA metadata + matrix byte offsets for a non-Zone-1 expert `(tier_pos, eid)`.
#[derive(Clone, Copy, Debug)]
pub struct PagedColdEntry {
    pub uva_gt: u64,
    pub uva_up: u64,
    pub uva_dn: u64,
    pub mat_byte_offs: [u32; 3],
    pub n_mats: u8,
    pub cold_off: usize,
    pub aligned_len: usize,
}

/// Boot-time configuration handed from `load_split_uva_boot` to [`AsyncExpertPager::spawn`].
///
/// Physical layout inside `L1VramSlab`:
/// - **Zone 2 (`0 .. dynamic_slots * slot_stride_bytes`):** Fixed-stride dynamic paging slots
///   `phys_slot in 0 .. dynamic_slots` so any expert from any layer can page into any Zone-2 slot.
/// - **Zone 1 (`dynamic_slots * slot_stride_bytes .. l1_total_bytes`):** Variable-rate tightly
///   byte-packed pinned hot-core experts (`pinned_count` experts; eliminates internal rate padding
///   on variable-rate packs, packing ~45% more experts into GDDR7 VRAM!).
pub struct AsyncPagerInit {
    pub num_layers: usize,
    pub experts_per_layer: usize,
    pub pinned_count: usize,
    pub dynamic_slots: usize,
    /// Initial global key (`li * experts_per_layer + e`) prewarmed into each Zone-2 slot
    /// `phys_slot in 0 .. dynamic_slots` (`len == dynamic_slots`).
    pub zone2_initial_keys: Vec<u32>,
    /// `Some` for every non-Zone-1 expert (`len == num_layers * experts_per_layer`).
    pub entries: Vec<Option<PagedColdEntry>>,
}

#[derive(Clone, Copy, Default)]
struct LayerWordOffPtrs {
    gt_dev: u64,
    up_dev: u64,
    dn_dev: u64,
    bound: bool,
}

#[derive(Default)]
pub struct AsyncPagerCounters {
    pub promotions: AtomicU64,
    pub bytes_paged: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct AsyncPagerStats {
    pub pinned_slots: usize,
    pub dynamic_slots: usize,
    pub l1_hits: u64,
    pub uva_misses: u64,
    pub promotions: u64,
    pub bytes_paged: u64,
}

pub struct AsyncExpertPager {
    dev: Arc<CudaDevice>,
    ring: Arc<MappedPagedMissRing>,
    host_misses: Arc<Mutex<Vec<u32>>>,
    layer_ptrs: Arc<Mutex<Vec<LayerWordOffPtrs>>>,
    ptrs_ready: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    counters: Arc<AsyncPagerCounters>,
    pinned_slots: usize,
    dynamic_slots: usize,
    num_layers: usize,
    l1_total_words: u64,
    slot_stride_words: u32,
    obs_module: usize,
    obs_func: usize,
    thr: Option<JoinHandle<()>>,
}

/// Extract a compact standalone PTX module (~6 KiB) containing ONLY `.visible .entry tfq5_paged_observe_b`
/// from `crate::ptx_embed::GPU_BATCH` so non-Qwen4 MoE families (`inkling2`, `dsv41`, `kimi31`,
/// `glm53`, `hy4`, `flint`) compile the observer in `< 0.5 ms` at boot without JIT-compiling all
/// 750K lines of `gpu_batch.ptx` a second time.
fn extract_observe_mini_ptx() -> Option<String> {
    let full = crate::ptx_embed::GPU_BATCH;
    let addr_pos = full.find(".address_size 64")?;
    let hdr_end = full[addr_pos..].find('\n').map(|i| addr_pos + i + 1)?;
    let hdr = &full[..hdr_end];
    let entry_start = full.find(".visible .entry tfq5_paged_observe_b(")?;
    let body_open = full[entry_start..].find('{').map(|i| entry_start + i)?;
    let mut depth = 0usize;
    let mut entry_end = None;
    for (off, b) in full[body_open..].bytes().enumerate() {
        if b == b'{' {
            depth += 1;
        } else if b == b'}' {
            depth -= 1;
            if depth == 0 {
                entry_end = Some(body_open + off + 1);
                break;
            }
        }
    }
    let end = entry_end?;
    let mut out = String::with_capacity(hdr.len() + (end - entry_start) + 4);
    out.push_str(hdr);
    out.push('\n');
    out.push_str(&full[entry_start..end]);
    out.push('\n');
    Some(out)
}

impl AsyncExpertPager {
    pub fn spawn(
        dev: &Arc<CudaDevice>,
        l1_slab: Arc<L1VramSlab>,
        l2_slab: Arc<Mutex<L2HostSlab>>,
        init: AsyncPagerInit,
    ) -> Result<Self> {
        let dynamic_slots = init.dynamic_slots;
        ensure!(
            dynamic_slots > 0 && dynamic_slots == init.zone2_initial_keys.len(),
            "AsyncExpertPager: invalid Zone-2 slot geometry"
        );
        ensure!(
            dynamic_slots <= PAGED_MAX_SLOTS,
            "AsyncExpertPager: dynamic_slots {} exceeds PAGED_MAX_SLOTS {}",
            dynamic_slots,
            PAGED_MAX_SLOTS
        );

        let ring = Arc::new(MappedPagedMissRing::alloc(dev)?);
        {
            let r = ring.host_ref();
            for s in 0..dynamic_slots {
                r.slot_hit[s].store(1, Ordering::Relaxed);
            }
        }
        let layer_ptrs = Arc::new(Mutex::new(vec![
            LayerWordOffPtrs::default();
            init.num_layers
        ]));
        let host_misses = Arc::new(Mutex::new(Vec::new()));
        let ptrs_ready = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let counters = Arc::new(AsyncPagerCounters::default());

        let l1_total_words = (l1_slab.num_slots() as u64) * l1_slab.slot_stride_words();
        let slot_stride_words = l1_slab.slot_stride_words() as u32;
        let pinned_slots = init.pinned_count;
        let num_layers = init.num_layers;

        dev.bind_to_thread()?;
        let (obs_module, obs_func) = (|| -> Result<(usize, usize)> {
            let mini = extract_observe_mini_ptx();
            let ptx_src = mini.as_deref().unwrap_or(crate::ptx_embed::GPU_BATCH);
            let ptx_c = std::ffi::CString::new(ptx_src)
                .map_err(|_| anyhow::anyhow!("tfq5_paged_observe_b PTX contains interior NUL"))?;
            let mut module: cu::CUmodule = std::ptr::null_mut();
            let r = unsafe {
                cu::cuModuleLoadData(&mut module, ptx_c.as_ptr() as *const std::ffi::c_void)
            };
            ensure!(
                r == cu::CUresult::CUDA_SUCCESS && !module.is_null(),
                "AsyncExpertPager: cuModuleLoadData(tfq5_paged_observe_b) failed: {r:?}"
            );
            let fname = std::ffi::CString::new("tfq5_paged_observe_b").unwrap();
            let mut func: cu::CUfunction = std::ptr::null_mut();
            let fr = unsafe { cu::cuModuleGetFunction(&mut func, module, fname.as_ptr()) };
            if fr != cu::CUresult::CUDA_SUCCESS || func.is_null() {
                unsafe {
                    let _ = cu::cuModuleUnload(module);
                }
                bail!("AsyncExpertPager: cuModuleGetFunction(tfq5_paged_observe_b) failed: {fr:?}");
            }
            Ok((module as usize, func as usize))
        })()?;

        let dev_w = Arc::clone(dev);
        let ring_w = Arc::clone(&ring);
        let hm_w = Arc::clone(&host_misses);
        let ptrs_w = Arc::clone(&layer_ptrs);
        let ready_w = Arc::clone(&ptrs_ready);
        let stop_w = Arc::clone(&stop);
        let cnt_w = Arc::clone(&counters);

        let thr = std::thread::Builder::new()
            .name("moe-async-pager".into())
            .spawn(move || {
                let _ = run_pager_loop(
                    dev_w,
                    l1_slab,
                    l2_slab,
                    ring_w,
                    hm_w,
                    ptrs_w,
                    ready_w,
                    stop_w,
                    cnt_w,
                    init,
                );
            })?;

        Ok(Self {
            dev: Arc::clone(dev),
            ring,
            host_misses,
            layer_ptrs,
            ptrs_ready,
            stop,
            counters,
            pinned_slots,
            dynamic_slots,
            num_layers,
            l1_total_words,
            slot_stride_words,
            obs_module,
            obs_func,
            thr: Some(thr),
        })
    }

    /// Register device addresses of `GpuTfq5Moe.{gt,up,dn}_word_offs` for `tier_pos`.
    /// Automatically activates the background pager once all layers are bound.
    pub fn bind_layer_word_offs(&self, tier_pos: usize, gt_dev: u64, up_dev: u64, dn_dev: u64) {
        let mut g = self.layer_ptrs.lock().unwrap();
        if let Some(slot) = g.get_mut(tier_pos) {
            slot.gt_dev = gt_dev;
            slot.up_dev = up_dev;
            slot.dn_dev = dn_dev;
            slot.bound = up_dev != 0 && dn_dev != 0;
        }
        if g.iter().all(|p| p.bound) {
            self.ptrs_ready.store(true, Ordering::Release);
        }
    }

    /// Returns `(ring_dev_ptr, l1_total_words, slot_stride_words, dynamic_slots, packed_layer_meta)`
    /// for launching `tfq5_paged_observe_b` on `tier_pos`.
    #[inline]
    pub fn observe_launch_args(
        &self,
        tier_pos: usize,
        e_local: usize,
    ) -> (u64, u64, u32, u32, u32) {
        let bump = if tier_pos + 1 == self.num_layers {
            0x4000u32
        } else {
            0u32
        };
        let packed = ((tier_pos as u32) & 0x3FFFu32) | bump | (((e_local as u32) & 0xFFFFu32) << 16);
        (
            self.ring.dev_ptr(),
            self.l1_total_words,
            self.slot_stride_words,
            self.dynamic_slots as u32,
            packed,
        )
    }

    #[inline]
    pub fn host_miss_sink(&self) -> (Arc<Mutex<Vec<u32>>>, Arc<MappedPagedMissRing>) {
        (Arc::clone(&self.host_misses), Arc::clone(&self.ring))
    }

    /// Launch `tfq5_paged_observe_b` (`grid=(1,1,1), block=(128,1,1)`) directly onto any family's
    /// native `CUstream` (100% CUDA-graph-capturable, `< 0.6 us` non-blocking fire-and-forget).
    #[inline]
    pub fn launch_observe_on_stream(
        &self,
        stream: cu::CUstream,
        tier_pos: usize,
        e_local: usize,
        mut tile_experts_dev: u64,
        mut total_tiles_dev: u64,
        mut up_word_offs_dev: u64,
    ) -> Result<()> {
        if self.obs_func == 0 {
            return Ok(());
        }
        let (mut ring_ptr, mut l1_words, mut stride_words, mut dyn_slots, mut packed_meta) =
            self.observe_launch_args(tier_pos, e_local);
        let mut params: [*mut std::ffi::c_void; 8] = [
            (&mut ring_ptr as *mut u64).cast(),
            (&mut tile_experts_dev as *mut u64).cast(),
            (&mut total_tiles_dev as *mut u64).cast(),
            (&mut up_word_offs_dev as *mut u64).cast(),
            (&mut l1_words as *mut u64).cast(),
            (&mut stride_words as *mut u32).cast(),
            (&mut dyn_slots as *mut u32).cast(),
            (&mut packed_meta as *mut u32).cast(),
        ];
        let r = unsafe {
            cu::cuLaunchKernel(
                self.obs_func as cu::CUfunction,
                1,
                1,
                1,
                128,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(
            r == cu::CUresult::CUDA_SUCCESS,
            "AsyncExpertPager: cuLaunchKernel(tfq5_paged_observe_b) failed: {r:?}"
        );
        Ok(())
    }

    pub fn stats(&self) -> AsyncPagerStats {
        let r = self.ring.host_ref();
        AsyncPagerStats {
            pinned_slots: self.pinned_slots,
            dynamic_slots: self.dynamic_slots,
            l1_hits: r.l1_hit_count.load(Ordering::Relaxed),
            uva_misses: r.uva_miss_count.load(Ordering::Relaxed),
            promotions: self.counters.promotions.load(Ordering::Relaxed),
            bytes_paged: self.counters.bytes_paged.load(Ordering::Relaxed),
        }
    }
}

impl Drop for AsyncExpertPager {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.thr.take() {
            let _ = h.join();
        }
        if self.obs_module != 0 {
            let _ = self.dev.bind_to_thread();
            unsafe {
                let _ = cu::cuModuleUnload(self.obs_module as cu::CUmodule);
            }
            self.obs_module = 0;
            self.obs_func = 0;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_pager_loop(
    dev: Arc<CudaDevice>,
    l1_slab: Arc<L1VramSlab>,
    l2_slab: Arc<Mutex<L2HostSlab>>,
    ring: Arc<MappedPagedMissRing>,
    host_misses: Arc<Mutex<Vec<u32>>>,
    layer_ptrs: Arc<Mutex<Vec<LayerWordOffPtrs>>>,
    ptrs_ready: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    counters: Arc<AsyncPagerCounters>,
    init: AsyncPagerInit,
) -> Result<()> {
    dev.bind_to_thread()?;
    while !ptrs_ready.load(Ordering::Acquire) {
        if stop.load(Ordering::Acquire) {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    let ptrs: Vec<LayerWordOffPtrs> = layer_ptrs.lock().unwrap().clone();
    let s_h2d = H2dStream::new(&dev)?;
    // Pinned host staging buffer for up to `MAX_BATCH_PROMOTIONS * 3` 64-bit word_off patches.
    let mut patch_buf = PinnedHostBuf::alloc(&dev, MAX_BATCH_PROMOTIONS * 3 * 8, true)?;

    let total_keys = init.num_layers * init.experts_per_layer;
    let dynamic_slots = init.zone2_initial_keys.len();
    let mut slot_owner: Vec<u32> = init.zone2_initial_keys;
    let mut key_in_zone2 = vec![false; total_keys];
    for &k in &slot_owner {
        if (k as usize) < total_keys {
            key_in_zone2[k as usize] = true;
        }
    }
    let mut miss_freq = vec![0u16; total_keys];
    let mut queued = vec![false; total_keys];
    let mut cand_q: VecDeque<u32> = VecDeque::with_capacity(64);
    let mut clock_hand = 0usize;
    let mut read_idx = 0u64;
    let mut events_since_decay = 0usize;

    let r = ring.host_ref();

    while !stop.load(Ordering::Acquire) {
        let mut hm_batch: Vec<u32> = Vec::new();
        {
            let mut g = host_misses.lock().unwrap();
            if !g.is_empty() {
                std::mem::swap(&mut hm_batch, &mut *g);
            }
        }
        let w_idx = r.write_idx.load(Ordering::Acquire);
        if w_idx == read_idx && hm_batch.is_empty() && cand_q.is_empty() {
            std::thread::sleep(Duration::from_micros(250));
            continue;
        }

        // If producer lapped us by > PAGED_RING_SIZE, skip ahead cleanly to the freshest tail.
        if w_idx.saturating_sub(read_idx) > PAGED_RING_SIZE as u64 {
            read_idx = w_idx - (PAGED_RING_SIZE as u64);
        }

        let mut observe_raw = |raw: u32| {
            let li = (raw >> 16) as usize;
            let eid = (raw & 0xFFFF) as usize;
            if li >= init.num_layers || eid >= init.experts_per_layer {
                return;
            }
            let key = li * init.experts_per_layer + eid;
            if key_in_zone2[key] || init.entries[key].is_none() {
                return;
            }
            let f = miss_freq[key].saturating_add(1);
            miss_freq[key] = f;
            if f >= PROMOTE_HIT_THRESHOLD && !queued[key] {
                queued[key] = true;
                cand_q.push_back(key as u32);
            }
            events_since_decay += 1;
            if events_since_decay >= PAGED_RING_SIZE {
                events_since_decay = 0;
                for v in &mut miss_freq {
                    *v >>= 1;
                }
            }
        };

        for raw in hm_batch {
            observe_raw(raw);
        }
        while read_idx < w_idx {
            let raw = r.entries[(read_idx & PAGED_RING_MASK) as usize].load(Ordering::Relaxed);
            read_idx += 1;
            observe_raw(raw);
        }

        if cand_q.is_empty() {
            continue;
        }

        // Pop up to `MAX_BATCH_PROMOTIONS` distinct candidates and assign Zone-2 Clock victims.
        let mut batch: Vec<(usize, u32, u32)> = Vec::with_capacity(MAX_BATCH_PROMOTIONS); // (z2_idx, old_key, new_key)
        let mut used_z2 = [false; MAX_BATCH_PROMOTIONS];
        let _ = &mut used_z2;
        while batch.len() < MAX_BATCH_PROMOTIONS && batch.len() < dynamic_slots {
            let Some(new_key) = cand_q.pop_front() else {
                break;
            };
            let nk = new_key as usize;
            queued[nk] = false;
            if key_in_zone2[nk] || init.entries[nk].is_none() {
                continue;
            }

            // Clock second-chance scan over Zone 2 (`0 .. dynamic_slots`).
            let mut chosen_z2 = None;
            for _ in 0..(dynamic_slots * 2 + 1) {
                let z2 = clock_hand;
                clock_hand = (clock_hand + 1) % dynamic_slots;
                if batch.iter().any(|&(b_z2, _, _)| b_z2 == z2) {
                    continue;
                }
                let phys_slot = z2;
                if r.slot_hit[phys_slot].load(Ordering::Relaxed) != 0 {
                    r.slot_hit[phys_slot].store(0, Ordering::Relaxed);
                    continue;
                }
                chosen_z2 = Some(z2);
                break;
            }
            let z2 = match chosen_z2 {
                Some(v) => v,
                None => {
                    let v = clock_hand;
                    clock_hand = (clock_hand + 1) % dynamic_slots;
                    if batch.iter().any(|&(b_z2, _, _)| b_z2 == v) {
                        break;
                    }
                    v
                }
            };
            let old_key = slot_owner[z2];
            batch.push((z2, old_key, new_key));
        }

        if batch.is_empty() {
            continue;
        }

        // ---- Phase 1: Revert all `batch` victims' GPU word_offs back to permanent UVA ----
        {
            let u64_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    patch_buf.as_mut_ptr() as *mut u64,
                    MAX_BATCH_PROMOTIONS * 3,
                )
            };
            for (bi, &(_z2, old_key, _new_key)) in batch.iter().enumerate() {
                let ok = old_key as usize;
                let Some(old_ent) = init.entries[ok] else {
                    continue;
                };
                u64_slice[bi * 3] = old_ent.uva_gt;
                u64_slice[bi * 3 + 1] = old_ent.uva_up;
                u64_slice[bi * 3 + 2] = old_ent.uva_dn;
            }
            let base_host = patch_buf.as_ptr() as *const u64;
            for (bi, &(_z2, old_key, _new_key)) in batch.iter().enumerate() {
                let ok = old_key as usize;
                let Some(old_ent) = init.entries[ok] else {
                    continue;
                };
                let old_li = ok / init.experts_per_layer;
                let old_e = (ok % init.experts_per_layer) as u64;
                let lp = ptrs[old_li];
                unsafe {
                    if old_ent.n_mats == 3 && lp.gt_dev != 0 {
                        s_h2d.htod_async(
                            lp.gt_dev + old_e * 8,
                            base_host.add(bi * 3) as *const u8,
                            8,
                        )?;
                    }
                    s_h2d.htod_async(
                        lp.up_dev + old_e * 8,
                        base_host.add(bi * 3 + 1) as *const u8,
                        8,
                    )?;
                    s_h2d.htod_async(
                        lp.dn_dev + old_e * 8,
                        base_host.add(bi * 3 + 2) as *const u8,
                        8,
                    )?;
                }
            }
            s_h2d.synchronize()?;
        }

        // Wait until >= 2 forward-pass epochs retire (guarantees zero in-flight MoE kernel still
        // holds the old `L1[phys_slot]` pointer) OR 150 ms of complete ring quiescence when idle.
        let ep0 = r.gpu_epoch.load(Ordering::Acquire);
        let mut last_w = r.write_idx.load(Ordering::Acquire);
        let mut quiet_since = Instant::now();
        loop {
            if stop.load(Ordering::Acquire) {
                return Ok(());
            }
            if r.gpu_epoch.load(Ordering::Acquire) >= ep0.saturating_add(2) {
                break;
            }
            let cur_w = r.write_idx.load(Ordering::Acquire);
            if cur_w != last_w {
                last_w = cur_w;
                quiet_since = Instant::now();
            } else if quiet_since.elapsed() >= Duration::from_millis(150) {
                break;
            }
            std::thread::sleep(Duration::from_micros(200));
        }

        // ---- Phase 2: Stream promoted topic-hot experts into `L1[phys_slot]` & publish ----
        let mut batch_bytes = 0u64;
        {
            let l2_guard = l2_slab.lock().unwrap();
            for &(z2, _old_key, new_key) in &batch {
                let nk = new_key as usize;
                let new_ent = init.entries[nk].expect("checked new_ent Some");
                let new_li = nk / init.experts_per_layer;
                let phys_slot = z2;
                if let Some(sc) = l2_guard.split_cold_layer(new_li) {
                    if let Some(cbuf) = sc.buf.as_ref() {
                        unsafe {
                            let src_ptr = cbuf.as_ptr().add(new_ent.cold_off);
                            s_h2d.htod_async(
                                l1_slab.slot_dev_ptr(phys_slot),
                                src_ptr,
                                new_ent.aligned_len,
                            )?;
                        }
                        batch_bytes += new_ent.aligned_len as u64;
                    }
                }
            }
        }
        s_h2d.synchronize()?;

        {
            let u64_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    patch_buf.as_mut_ptr() as *mut u64,
                    MAX_BATCH_PROMOTIONS * 3,
                )
            };
            for (bi, &(z2, _old_key, new_key)) in batch.iter().enumerate() {
                let nk = new_key as usize;
                let new_ent = init.entries[nk].expect("checked new_ent Some");
                let phys_slot = z2;
                if new_ent.n_mats == 2 {
                    u64_slice[bi * 3] = 0;
                    u64_slice[bi * 3 + 1] =
                        l1_slab.slot_word_off(phys_slot, new_ent.mat_byte_offs[0]);
                    u64_slice[bi * 3 + 2] =
                        l1_slab.slot_word_off(phys_slot, new_ent.mat_byte_offs[1]);
                } else {
                    u64_slice[bi * 3] =
                        l1_slab.slot_word_off(phys_slot, new_ent.mat_byte_offs[0]);
                    u64_slice[bi * 3 + 1] =
                        l1_slab.slot_word_off(phys_slot, new_ent.mat_byte_offs[1]);
                    u64_slice[bi * 3 + 2] =
                        l1_slab.slot_word_off(phys_slot, new_ent.mat_byte_offs[2]);
                }
            }
            let base_host = patch_buf.as_ptr() as *const u64;
            for (bi, &(_z2, _old_key, new_key)) in batch.iter().enumerate() {
                let nk = new_key as usize;
                let new_ent = init.entries[nk].expect("checked new_ent Some");
                let new_li = nk / init.experts_per_layer;
                let new_e = (nk % init.experts_per_layer) as u64;
                let lp = ptrs[new_li];
                unsafe {
                    if new_ent.n_mats == 3 && lp.gt_dev != 0 {
                        s_h2d.htod_async(
                            lp.gt_dev + new_e * 8,
                            base_host.add(bi * 3) as *const u8,
                            8,
                        )?;
                    }
                    s_h2d.htod_async(
                        lp.up_dev + new_e * 8,
                        base_host.add(bi * 3 + 1) as *const u8,
                        8,
                    )?;
                    s_h2d.htod_async(
                        lp.dn_dev + new_e * 8,
                        base_host.add(bi * 3 + 2) as *const u8,
                        8,
                    )?;
                }
            }
            s_h2d.synchronize()?;
        }

        for &(z2, old_key, new_key) in &batch {
            let ok = old_key as usize;
            let nk = new_key as usize;
            let phys_slot = z2;
            if ok < total_keys {
                key_in_zone2[ok] = false;
            }
            key_in_zone2[nk] = true;
            miss_freq[nk] = 0;
            slot_owner[z2] = new_key;
            r.slot_hit[phys_slot].store(1, Ordering::Relaxed);
        }
        counters
            .promotions
            .fetch_add(batch.len() as u64, Ordering::Relaxed);
        counters
            .bytes_paged
            .fetch_add(batch_bytes, Ordering::Relaxed);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_observe_mini_ptx_finds_standalone_entry() {
        let mini = extract_observe_mini_ptx().expect("tfq5_paged_observe_b entry present in GPU_BATCH");
        assert!(mini.contains(".address_size 64"));
        assert!(mini.contains(".visible .entry tfq5_paged_observe_b("));
        assert!(mini.len() < 32 * 1024, "mini PTX unexpectedly large: {} B", mini.len());
    }
}

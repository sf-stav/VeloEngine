//! Physical VRAM (`L1VramSlab`), Host DDR5 (`L2HostSlab`), and 4 KiB-aligned DMA staging
//! (`PinnedHostBuf`) memory slabs + dedicated non-blocking H2D CUDA stream (`H2dStream`).

use crate::tier_io::DIRECT_ALIGN;
use crate::vmm_arena::{VmmArena, WeightBuf};
use anyhow::{bail, ensure, Result};
use cudarc::driver::{sys as cu, CudaDevice};
use std::sync::Arc;

#[inline]
pub fn align_up_usize(val: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (val + align - 1) & !(align - 1)
}

/// Exact 64-bit `u32` word offset from `base_dev_ptr` to `target_dev_ptr` for CUDA kernels
/// computing `base_u32 + (size_t)word_off`. Works identically whether `target_dev_ptr >= base_dev_ptr`
/// or `target_dev_ptr < base_dev_ptr` (mod $2^{64}$) for all 4-byte-aligned UVA device pointers.
#[inline]
pub const fn uva_word_off(base_dev_ptr: u64, target_dev_ptr: u64) -> u64 {
    debug_assert!(base_dev_ptr % 4 == 0 && target_dev_ptr % 4 == 0);
    target_dev_ptr.wrapping_sub(base_dev_ptr) >> 2
}

/// Dedicated non-blocking CUDA stream (`CU_STREAM_NON_BLOCKING`) exclusively for async H2D expert
/// transfers so expert DMA overlaps with GPU compute on `s_compute` without NULL-stream stalls.
pub struct H2dStream {
    dev: Arc<CudaDevice>,
    raw: cu::CUstream,
}

unsafe impl Send for H2dStream {}
unsafe impl Sync for H2dStream {}

impl H2dStream {
    pub fn new(dev: &Arc<CudaDevice>) -> Result<Self> {
        dev.bind_to_thread()?;
        let mut raw: cu::CUstream = std::ptr::null_mut();
        let r = unsafe {
            cu::cuStreamCreate(
                &mut raw,
                cu::CUstream_flags::CU_STREAM_NON_BLOCKING as u32,
            )
        };
        ensure!(
            r == cu::CUresult::CUDA_SUCCESS && !raw.is_null(),
            "moe_tier: cuStreamCreate(s_h2d) failed: {r:?}"
        );
        Ok(Self {
            dev: Arc::clone(dev),
            raw,
        })
    }

    #[inline]
    pub fn raw(&self) -> cu::CUstream {
        self.raw
    }

    /// Enqueue async host-to-device DMA (`dst_dev <- src_host`, `bytes`).
    #[inline]
    pub unsafe fn htod_async(&self, dst_dev: u64, src_host: *const u8, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let r = cu::cuMemcpyHtoDAsync_v2(
            dst_dev as cu::CUdeviceptr,
            src_host as *const std::ffi::c_void,
            bytes,
            self.raw,
        );
        ensure!(
            r == cu::CUresult::CUDA_SUCCESS,
            "moe_tier: cuMemcpyHtoDAsync({bytes} B) failed: {r:?}"
        );
        Ok(())
    }

    /// Wait until every queued copy on `s_h2d` completes in GPU L2/HBM using non-blocking
    /// `cuStreamQuery` polling (avoids holding a blocking driver wait lock while compute runs).
    #[inline]
    pub fn synchronize(&self) -> Result<()> {
        let t0 = std::time::Instant::now();
        loop {
            let r = unsafe { cu::cuStreamQuery(self.raw) };
            match r {
                cu::CUresult::CUDA_SUCCESS => return Ok(()),
                cu::CUresult::CUDA_ERROR_NOT_READY => {
                    if t0.elapsed() < std::time::Duration::from_micros(500) {
                        std::hint::spin_loop();
                    } else {
                        std::thread::sleep(std::time::Duration::from_micros(10));
                    }
                }
                other => bail!("moe_tier: cuStreamQuery(s_h2d) failed: {other:?}"),
            }
        }
    }
}

impl Drop for H2dStream {
    fn drop(&mut self) {
        let _ = self.dev.bind_to_thread();
        unsafe {
            let _ = cu::cuStreamSynchronize(self.raw);
            let _ = cu::cuStreamDestroy_v2(self.raw);
        }
    }
}

/// 4 KiB-aligned, DMA-pinned host memory buffer suitable for BOTH `O_DIRECT` `io_uring` reads
/// AND peak-bandwidth `cuMemcpyHtoDAsync` transfers.
///
/// Uses `mmap(MAP_PRIVATE | MAP_ANONYMOUS) + madvise(MADV_HUGEPAGE)` plus best-effort
/// `cuMemHostRegister(CU_MEMHOSTREGISTER_PORTABLE)` (falls back gracefully to unpinned THP if
/// host `mlock`/pinning limits reject huge registrations, so we never fail on large staging slabs).
pub struct PinnedHostBuf {
    dev: Arc<CudaDevice>,
    ptr: *mut u8,
    len: usize,
    mmap_len: usize,
    cuda_registered: bool,
}

unsafe impl Send for PinnedHostBuf {}
unsafe impl Sync for PinnedHostBuf {}

impl PinnedHostBuf {
    pub fn alloc(dev: &Arc<CudaDevice>, len: usize, try_cuda_pin: bool) -> Result<Self> {
        ensure!(len > 0, "PinnedHostBuf::alloc(0)");
        let mmap_len = align_up_usize(len, DIRECT_ALIGN);
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                mmap_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED || raw.is_null() {
            bail!(
                "moe_tier: mmap({mmap_len} B) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        unsafe {
            // Request 2 MiB transparent hugepages for lower TLB pressure on PCIe DMA.
            let _ = libc::madvise(raw, mmap_len, libc::MADV_HUGEPAGE);
        }
        let ptr = raw as *mut u8;
        debug_assert_eq!((ptr as usize) % DIRECT_ALIGN, 0);

        let mut cuda_registered = false;
        if try_cuda_pin {
            let _ = dev.bind_to_thread();
            let r = unsafe {
                cu::cuMemHostRegister_v2(
                    raw,
                    mmap_len,
                    cu::CU_MEMHOSTREGISTER_PORTABLE,
                )
            };
            if r == cu::CUresult::CUDA_SUCCESS {
                cuda_registered = true;
            }
        }

        Ok(Self {
            dev: Arc::clone(dev),
            ptr,
            len,
            mmap_len,
            cuda_registered,
        })
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_cuda_pinned(&self) -> bool {
        self.cuda_registered
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for PinnedHostBuf {
    fn drop(&mut self) {
        if self.cuda_registered {
            let _ = self.dev.bind_to_thread();
            unsafe {
                let _ = cu::cuMemHostUnregister(self.ptr as *mut std::ffi::c_void);
            }
        }
        unsafe {
            let _ = libc::munmap(self.ptr as *mut libc::c_void, self.mmap_len);
        }
    }
}

/// Unified cross-layer L1 VRAM hot-expert slab backed by a single contiguous 2 MiB-page CUDA VMM
/// allocation (`WeightBuf<u32>`).
///
/// Every L1 slot `s in 0..num_slots` starts at `base_ptr + s * slot_stride_bytes` (`4096 B` aligned,
/// `u32` word offset `s * slot_stride_words`). Because all `GpuTfq5Moe` layers share this single
/// `base_ptr`, any expert from any layer can occupy any L1 slot via its 64-bit `*_word_offs[e]`.
pub struct L1VramSlab {
    buf: WeightBuf<u32>,
    num_slots: usize,
    slot_stride_bytes: usize,
    slot_stride_words: u64,
}

impl L1VramSlab {
    pub fn alloc(
        dev: &Arc<CudaDevice>,
        arena: Option<&Arc<VmmArena>>,
        num_slots: usize,
        raw_max_expert_bytes: usize,
    ) -> Result<Self> {
        ensure!(num_slots > 0 && raw_max_expert_bytes > 0);
        // Align slot stride to 4096 B (simultaneously 4 KiB O_DIRECT, 256 B GPU cacheline, and 4 B word aligned).
        let slot_stride_bytes = align_up_usize(raw_max_expert_bytes, DIRECT_ALIGN);
        let slot_stride_words = (slot_stride_bytes / 4) as u64;
        let total_bytes = num_slots
            .checked_mul(slot_stride_bytes)
            .ok_or_else(|| anyhow::anyhow!("L1VramSlab total_bytes overflow"))?;
        let total_words = total_bytes / 4;
        let buf = WeightBuf::<u32>::alloc_uninit(dev, arena, total_words)?;
        Ok(Self {
            buf,
            num_slots,
            slot_stride_bytes,
            slot_stride_words,
        })
    }

    #[inline]
    pub fn base_ptr(&self) -> u64 {
        self.buf.device_ptr_u64()
    }

    #[inline]
    pub fn num_slots(&self) -> usize {
        self.num_slots
    }

    #[inline]
    pub fn slot_stride_bytes(&self) -> usize {
        self.slot_stride_bytes
    }

    #[inline]
    pub fn slot_stride_words(&self) -> u64 {
        self.slot_stride_words
    }

    #[inline]
    pub fn total_bytes(&self) -> u64 {
        (self.num_slots as u64) * (self.slot_stride_bytes as u64)
    }

    #[inline]
    pub fn is_vmm(&self) -> bool {
        self.buf.is_vmm()
    }

    /// Device pointer of L1 slot `slot`.
    #[inline]
    pub fn slot_dev_ptr(&self, slot: usize) -> u64 {
        debug_assert!(slot < self.num_slots);
        self.base_ptr() + (slot as u64) * (self.slot_stride_bytes as u64)
    }

    /// 64-bit `u32` word offset from `base_ptr` to `slot` plus `mat_buf_byte_off`.
    #[inline]
    pub fn slot_word_off(&self, slot: usize, mat_buf_byte_off: u32) -> u64 {
        debug_assert!(slot < self.num_slots);
        debug_assert_eq!(mat_buf_byte_off % 4, 0);
        (slot as u64) * self.slot_stride_words + (mat_buf_byte_off / 4) as u64
    }

    /// Device pointer at arbitrary 4-byte-aligned `byte_off` inside `L1VramSlab` (used by
    /// variable-rate byte-packed Zone-1 hot-core experts).
    #[inline]
    pub fn byte_off_dev_ptr(&self, byte_off: u64) -> u64 {
        debug_assert!(byte_off <= self.total_bytes());
        self.base_ptr() + byte_off
    }

    /// 64-bit `u32` word offset from `base_ptr` to `byte_off + mat_buf_byte_off`.
    #[inline]
    pub fn byte_off_word_off(&self, byte_off: u64, mat_buf_byte_off: u32) -> u64 {
        debug_assert_eq!(byte_off % 4, 0);
        debug_assert_eq!(mat_buf_byte_off % 4, 0);
        (byte_off + mat_buf_byte_off as u64) / 4
    }
}

/// 4 KiB-aligned, device-mapped (`CU_MEMHOSTALLOC_DEVICEMAP`) host memory buffer exposing BOTH
/// a CPU host slice (`as_ptr` / `as_mut_slice`) AND a direct GPU UVA pointer (`dev_ptr`) so GPU
/// MoE kernels can stream cold-tail experts directly over PCIe in a single pass (`ld.global.cs`)
/// with zero doorbell latency, while `TidewayPrefillPipe` DMAs the contiguous buffer via `htod_async`.
pub struct MappedHostBuf {
    dev: Arc<CudaDevice>,
    host_ptr: *mut u8,
    dev_ptr: u64,
    len: usize,
    mmap_len: usize,
    via_cu_host_alloc: bool,
}

unsafe impl Send for MappedHostBuf {}
unsafe impl Sync for MappedHostBuf {}

impl MappedHostBuf {
    pub fn alloc(dev: &Arc<CudaDevice>, len: usize) -> Result<Self> {
        ensure!(len > 0, "MappedHostBuf::alloc(0)");
        let alloc_len = align_up_usize(len, DIRECT_ALIGN);
        dev.bind_to_thread()?;

        // First try `cuMemHostAlloc(DEVICEMAP | PORTABLE)`.
        let mut raw_cu: *mut std::ffi::c_void = std::ptr::null_mut();
        let cu_flags = (cu::CU_MEMHOSTALLOC_DEVICEMAP | cu::CU_MEMHOSTALLOC_PORTABLE) as u32;
        let r0 = unsafe { cu::cuMemHostAlloc(&mut raw_cu, alloc_len, cu_flags) };
        if r0 == cu::CUresult::CUDA_SUCCESS && !raw_cu.is_null() {
            let mut dptr: cu::CUdeviceptr = 0;
            let r1 = unsafe { cu::cuMemHostGetDevicePointer_v2(&mut dptr, raw_cu, 0) };
            if r1 == cu::CUresult::CUDA_SUCCESS && dptr != 0 {
                return Ok(Self {
                    dev: Arc::clone(dev),
                    host_ptr: raw_cu as *mut u8,
                    dev_ptr: dptr as u64,
                    len,
                    mmap_len: alloc_len,
                    via_cu_host_alloc: true,
                });
            }
            unsafe {
                let _ = cu::cuMemFreeHost(raw_cu);
            }
        }

        // Fallback: anonymous `mmap` + `MADV_HUGEPAGE` + `cuMemHostRegister(PORTABLE | DEVICEMAP)`.
        let raw_mm = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                alloc_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw_mm == libc::MAP_FAILED || raw_mm.is_null() {
            bail!(
                "moe_tier: MappedHostBuf mmap({alloc_len} B) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        unsafe {
            let _ = libc::madvise(raw_mm, alloc_len, libc::MADV_HUGEPAGE);
        }
        let reg_flags = (cu::CU_MEMHOSTREGISTER_PORTABLE | cu::CU_MEMHOSTREGISTER_DEVICEMAP) as u32;
        let r_reg = unsafe { cu::cuMemHostRegister_v2(raw_mm, alloc_len, reg_flags) };
        if r_reg != cu::CUresult::CUDA_SUCCESS {
            unsafe {
                let _ = libc::munmap(raw_mm, alloc_len);
            }
            bail!("moe_tier: cuMemHostRegister(DEVICEMAP, {alloc_len} B) failed: {r_reg:?}");
        }
        let mut dptr: cu::CUdeviceptr = 0;
        let r_dp = unsafe { cu::cuMemHostGetDevicePointer_v2(&mut dptr, raw_mm, 0) };
        if r_dp != cu::CUresult::CUDA_SUCCESS || dptr == 0 {
            unsafe {
                let _ = cu::cuMemHostUnregister(raw_mm);
                let _ = libc::munmap(raw_mm, alloc_len);
            }
            bail!("moe_tier: cuMemHostGetDevicePointer(MappedHostBuf) failed: {r_dp:?}");
        }
        Ok(Self {
            dev: Arc::clone(dev),
            host_ptr: raw_mm as *mut u8,
            dev_ptr: dptr as u64,
            len,
            mmap_len: alloc_len,
            via_cu_host_alloc: false,
        })
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.host_ptr
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.host_ptr
    }

    #[inline]
    pub fn dev_ptr(&self) -> u64 {
        self.dev_ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }
}

impl Drop for MappedHostBuf {
    fn drop(&mut self) {
        let _ = self.dev.bind_to_thread();
        if self.via_cu_host_alloc {
            unsafe {
                let _ = cu::cuMemFreeHost(self.host_ptr as *mut std::ffi::c_void);
            }
        } else {
            unsafe {
                let _ = cu::cuMemHostUnregister(self.host_ptr as *mut std::ffi::c_void);
                let _ = libc::munmap(self.host_ptr as *mut libc::c_void, self.mmap_len);
            }
        }
    }
}

/// Per-layer exclusive cold-expert mapped Host DDR slab for [`TierTopology::DiscreteSplitUva`].
/// Hot experts of the layer live permanently in [`L1VramSlab`]; cold experts are packed
/// contiguously in `buf` (`None` if all 100% of this layer's experts landed in L1!).
pub struct SplitColdLayer {
    pub buf: Option<MappedHostBuf>,
    /// `Some(l1_byte_off)` when local expert `e` resides permanently in `L1VramSlab` Zone 1.
    pub expert_l1_byte_offs: Vec<Option<u64>>,
    /// `Some(byte_off)` inside `buf` when local expert `e` resides in mapped Host DDR.
    pub expert_cold_offs: Vec<Option<usize>>,
}

impl SplitColdLayer {
    #[inline]
    pub fn cold_bytes(&self) -> usize {
        self.buf.as_ref().map_or(0, |b| b.len())
    }
}

/// Discrete-GPU-only L2 Host DDR5 expert storage (NEVER allocated on GB10 UMA).
pub enum L2HostSlab {
    /// Disabled (integrated UMA or `--expert-ram-gb 0`).
    Disabled,
    /// Exclusive static cold-tail per-layer UVA slabs (`DiscreteSplitUva`):
    /// - Decode & verify read hot experts from L1 VRAM and cold experts zero-copy via `buf.dev_ptr()`.
    /// - Wide `Tideway` prefill DMAs ONLY `buf` (`cold_bytes`) into a compact VRAM staging buffer!
    SplitColdLayers {
        layers: Vec<SplitColdLayer>,
    },
    /// Entire model's MoE layers stored contiguously in Host DDR5 (`DiscreteFullL2`):
    /// - Single-expert decode misses DMA directly from `layer_buf[li] + rel_off`.
    /// - Whole-layer `Tideway` prefill DMAs the entire `layer_buf[li]` in ONE `cuMemcpyHtoDAsync`.
    FullLayers {
        layers: Vec<PinnedHostBuf>,
        /// File offset where `layers[li]` begins (`layer_aligned_off`), so any expert's pointer is
        /// `layers[li].as_ptr().add((ext.aligned_off - layer_aligned_offs[li]) as usize)`.
        layer_aligned_offs: Vec<u64>,
    },
    /// Fixed-stride `S3-FIFO`-managed L2 warm expert cache (`DiscreteTieredL2L3`):
    /// backed by L3 NVMe Ring B when a key misses both L1 and L2.
    CacheSlots {
        buf: PinnedHostBuf,
        num_slots: usize,
        slot_stride_bytes: usize,
        cache: super::s3fifo::S3FifoCache,
    },
}

impl L2HostSlab {
    pub fn alloc_cache_slots(
        dev: &Arc<CudaDevice>,
        num_slots: usize,
        raw_max_expert_bytes: usize,
        num_total_keys: usize,
    ) -> Result<Self> {
        let slot_stride_bytes = align_up_usize(raw_max_expert_bytes, DIRECT_ALIGN);
        let total_bytes = num_slots
            .checked_mul(slot_stride_bytes)
            .ok_or_else(|| anyhow::anyhow!("L2HostSlab total_bytes overflow"))?;
        let buf = PinnedHostBuf::alloc(dev, total_bytes, true)?;
        Ok(Self::CacheSlots {
            buf,
            num_slots,
            slot_stride_bytes,
            cache: super::s3fifo::S3FifoCache::new(num_slots, num_total_keys),
        })
    }

    pub fn total_bytes(&self) -> u64 {
        match self {
            Self::Disabled => 0,
            Self::SplitColdLayers { layers } => layers.iter().map(|l| l.cold_bytes() as u64).sum(),
            Self::FullLayers { layers, .. } => layers.iter().map(|b| b.len() as u64).sum(),
            Self::CacheSlots { buf, .. } => buf.len() as u64,
        }
    }

    pub fn is_full_layers(&self) -> bool {
        matches!(self, Self::FullLayers { .. })
    }

    pub fn is_split_cold_layers(&self) -> bool {
        matches!(self, Self::SplitColdLayers { .. })
    }

    #[inline]
    pub fn split_cold_layer(&self, layer_pos: usize) -> Option<&SplitColdLayer> {
        match self {
            Self::SplitColdLayers { layers } => layers.get(layer_pos),
            _ => None,
        }
    }

    /// Return host pointer to a whole layer's contiguous weight buffer if `FullLayers` is active.
    #[inline]
    pub fn full_layer_ptr(&self, layer_pos: usize) -> Option<(*const u8, usize)> {
        match self {
            Self::FullLayers { layers, .. } => {
                layers.get(layer_pos).map(|b| (b.as_ptr(), b.len()))
            }
            _ => None,
        }
    }

    /// Return host pointer to one expert's `aligned_len` bytes if `FullLayers` is active.
    #[inline]
    pub fn full_layer_expert_ptr(
        &self,
        layer_pos: usize,
        expert_aligned_off: u64,
        expert_aligned_len: usize,
    ) -> Option<*const u8> {
        match self {
            Self::FullLayers {
                layers,
                layer_aligned_offs,
            } => {
                let buf = layers.get(layer_pos)?;
                let base_off = *layer_aligned_offs.get(layer_pos)?;
                let rel = expert_aligned_off.checked_sub(base_off)? as usize;
                if rel + expert_aligned_len <= buf.len() {
                    Some(unsafe { buf.as_ptr().add(rel) })
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uva_word_off_bijection_covers_positive_and_negative_64bit_ptrs() {
        let pairs: &[(u64, u64)] = &[
            (0x7f00_0000_0000, 0x7f00_1234_5678),
            (0x7f00_1234_5678, 0x7f00_0000_0000),
            (0x7fff_8000_0000, 0x0000_1000_4000),
            (0x0000_1000_4000, 0x7fff_8000_0000),
            (0xffff_0000_0000_0000, 0x0000_7f00_0000_1000),
            (0x0000_7f00_0000_1000, 0xffff_0000_0000_0000),
        ];
        for &(base, target) in pairs {
            let wo = uva_word_off(base, target);
            // Mirrors C++/CUDA `base_u32 + (size_t)wo` (64-bit unsigned `wo * 4` byte offset).
            let reconstructed = base.wrapping_add(wo.wrapping_shl(2));
            assert_eq!(reconstructed, target, "base={base:#x} target={target:#x} wo={wo:#x}");
        }
    }
}

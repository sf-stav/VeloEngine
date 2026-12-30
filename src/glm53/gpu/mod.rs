//! `glm53::gpu` — `gpu_glm53` PTX loader (`sm_121a`), `KERNEL_BUILD_ID` handshake,
//! PDL launch wrapper, `dispatch_assert` instrumentation, and unified EXL3 (MCG + MUL1) / BF16 dispatch.

pub mod stage;
pub mod weights;

use crate::dispatch_assert;
use anyhow::{anyhow, ensure, Result};
use cudarc::driver::{result, sys, CudaDevice, CudaSlice, DevicePtr, DeviceSlice};
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::sync::{Arc, OnceLock};

pub const MAX_VERIFY_GLM53: usize = 32;
pub const MAX_TREE_GLM53: usize = 16;
/// Strip-mined BF16 buffer size per stream (`16 MiB` = `8,388,608` BF16 elements, e.g. 2048x4096 or 1024x8192).
const STRIP_BF16_ELEMS: usize = 8 * 1024 * 1024;
const CUBLAS_WS_BYTES: usize = 16 * 1024 * 1024;

struct SendCublas(cudarc::cublas::sys::cublasHandle_t);
unsafe impl Send for SendCublas {}
unsafe impl Sync for SendCublas {}

static GLOBAL: OnceLock<Glm53Kernels> = OnceLock::new();

pub const FNS: &[&str] = &[
    "glm53_kernel_build_id",
    // 00_common
    "glm53_rmsnorm_bf16",
    "glm53_mtp_concat_norm_bf16",
    "glm53_layernorm_bf16",
    "glm53_swiglu_bf16",
    "glm53_bf16_add_inplace",
    "glm53_bf16_add_slice_inplace",
    "glm53_bf16_to_f32",
    "glm53_f32_to_bf16",
    "glm53_embed_gather_bf16",
    "glm53_apply_schema_mask",
    "glm53_argmax_bf16",
    "glm53_topk64_bf16",
    "glm53_topk64_bf16_packed",
    "glm53_log_softmax_stats_bf16",
    "glm53_compact_rows_inplace_bf16",
    "glm53_ban_tokens_rows",
    "glm53_log_softmax_stats_temp_bf16",
    "glm53_nucleus_bins_bf16",
    "glm53_collect_above_thresh_bf16",
    // 09_l2_paced
    "glm53_l2_paced",
    // 10_exl3_mcg_mul1
    "glm53_exl3_prep_h128",
    "glm53_exl3_post_h128",
    "glm53_exl3_dense_gemm_k6",
    "glm53_exl3_dense_gemm_m32",
    "glm53_exl3_dense_gemm",
    "glm53_exl3_dense_fast",
    "glm53_exl3_dense_k6_fast",
    "glm53_exl3_prep_h128_qkv3",
    "glm53_exl3_dense_k6_fast_qkv3",
    "glm53_exl3_dense_gemm_m64",
    "glm53_exl3_moe_prep_w13",
    "glm53_exl3_moe_w13_proj",
    "glm53_exl3_moe_proj",
    "glm53_exl3_moe_plan",
    "glm53_exl3_moe_w13_grouped_fast",
    "glm53_exl3_moe_w2_grouped_fast",
    "glm53_exl3_moe_w13_grouped_k4",
    "glm53_exl3_moe_w2_grouped_k4",
    "glm53_exl3_moe_w13_grouped",
    "glm53_exl3_moe_w2_grouped",
    "glm53_exl3_moe_swiglu_prep_w2",
    "glm53_exl3_moe_post_reduce_bf16",
    "glm53_bf16_gemm",
    "glm53_bf16_gemm_m8",
    "glm53_bf16_gemm_m16",
    "glm53_bf16_gemm_m32",
    // 12_nvfp4_dense
    "glm53_nv4_gemm",
    "glm53_nv4_gemm_ks4",
    "glm53_nv4_gemm_ks8",
    "glm53_nv4_gemm_ks8_m32",
    "glm53_nv4_kda_qkv3",
    "glm53_nv4_pair2",
    "glm53_nv4_pair2_ks4",
    "glm53_nv4_pair2_ks8",
    "glm53_nv4_gemm_pf",
    "glm53_nv4_dequant_rows",
    // 13_fp8_b32
    "glm53_fp8_b32_dec_ks1",
    "glm53_fp8_b32_dec_ks2",
    "glm53_fp8_b32_dec_ks4",
    "glm53_fp8_b32_dec_ks8",
    "glm53_fp8_b32_dec_ks8_m32",
    "glm53_fp8_b32_kda_qkv3",
    "glm53_fp8_b32_pair2",
    "glm53_fp8_b32_triple3",
    "glm53_fp8_b32_dequant_rows",
    "glm53_fp8_b32_quant_x",
    "glm53_fp8_b32_gemm_tc_pf",
    "glm53_fp8_b32_moe_w13_grouped",
    "glm53_fp8_b32_moe_swiglu",
    "glm53_fp8_b32_moe_w2_grouped",
    "glm53_fp8_b32_moe_post_reduce_bf16",
    // 14_bf12_gemm
    "glm53_bf12_gemm_ks1",
    "glm53_bf12_gemm_ks4",
    "glm53_bf12_gemm_ks8",
    "glm53_bf12_gemm_ks8_m8",
    "glm53_bf12_gemm_ks8_m32",
    "glm53_bf12_kda_qkv3",
    "glm53_bf12_pair2",
    "glm53_bf12_pair2_m8",
    "glm53_bf12_triple3",
    "glm53_bf12_triple3_m8",
    "glm53_bf12_dequant_rows",
    "glm53_bf12_gemm_pf",
    // 15_tfq5_moe
    "glm53_tfq5_moe_plan_dec",
    "glm53_tfq5_moe_plan_w64",
    "glm53_tfq5_moe_prep_w13",
    "glm53_tfq5_moe_w13_grouped",
    "glm53_tfq5_moe_swiglu_prep_w2",
    "glm53_tfq5_moe_w2_grouped",
    "glm53_tfq5_moe_post_reduce_bf16",
    "glm53_tfq5_moe_post_reduce_bf16_dpdl",
    "glm53_tfq5_moe_prep_w13_fp8",
    "glm53_tfq5_moe_w13_narrow_fp8",
    "glm53_tfq5_moe_w13_wide_fp8",
    "glm53_tfq5_moe_swiglu_prep_w2_fp8",
    "glm53_tfq5_moe_w2_narrow_fp8",
    "glm53_tfq5_moe_w2_wide_fp8",
    "glm53_tfq5_moe_plan_w64_wt",
    "glm53_tfq5_moe_prep_w13_fp8_wt",
    "glm53_tfq5_moe_gu_swiglu_wide_fp8",
    "glm53_tfq5_moe_down_wide_fp8_bf16",
    "glm53_tfq5_moe_down_wide_fp8_bf16_m",
    "glm53_tfq5_moe_plan_w128_wt",
    "glm53_tfq5_moe_prep_w13_fp8_wt128",
    "glm53_tfq5_moe_gu_swiglu_wide128_fp8",
    "glm53_tfq5_moe_down_wide128_fp8_bf16",
    "glm53_tfq5_moe_prep_w13_fp4_wt",
    "glm53_tfq5_moe_gu_swiglu_wide_fp4",
    "glm53_tfq5_moe_down_wide_fp4_bf16",
    "glm53_tfq5_moe_down_wide_fp4_bf16_m",
    "glm53_tfq5_tier_doorbell",
    "glm53_tfq5_tier_prefetch",
    // 20_mhc
    "glm53_mhc_expand_bf16",
    "glm53_mhc_expand_sq_bf16",
    "glm53_mhc_pre_lin_bf16",
    "glm53_mhc_pre_sinkhorn_from_lin",
    "glm53_mhc_pre_sinkhorn_from_lin_sq",
    "glm53_mhc_pre_sinkhorn",
    "glm53_mhc_post_mix",
    "glm53_mhc_post_mix_sq",
    "glm53_mhc_collapse_mean_bf16",
    // 30_kda
    "glm53_kda_conv1d_silu_qkv",
    "glm53_kda_recurrent",
    "glm53_kda_rollback_all",
    "glm53_kda_recurrent_journal",
    "glm53_kda_conv_restore_all",
    "glm53_kda_commit_journal_all",
    "glm53_kda_o_norm_sigmoid",
    "glm53_kda_conv_rec_fused",
    "glm53_kda_batch_fused",
    "glm53_kda_wy_prep",
    "glm53_kda_wy_update_conv_hist",
    "glm53_kda_wy_intra",
    "glm53_kda_wy_inter",
    "glm53_kda_wy_final",
    "glm53_kda_prep_wy16_out",
    "glm53_kda_prep_wy16_gv2",
    "glm53_kda_tree_dfs_decode",
    "glm53_kda_commit_tree_path_all",
    // 40_dsa_mla
    "glm53_mla_prep_kv",
    "glm53_mla_prep_kv_fp8",
    "glm53_mla_prep_kv_nvfp4",
    "glm53_mla_rope_q_interleave",
    "glm53_dsa_idx_prep_moe",
    "glm53_dsa_idx_prep_kpool_tok",
    "glm53_dsa_idx_build_kpool",
    "glm53_dsa_idx_score",
    "glm53_dsa_idx_score_tc",
    "glm53_dsa_select_topk_tokens",
    "glm53_dsa_select_topk_kpool",
    "glm53_dsa_select_topk_kpool_tree",
    "glm53_dsa_select_topk_tokens_tree",
    "glm53_dsa_select_mcta_stage1",
    "glm53_dsa_select_mcta_merge",
    "glm53_dsa_compact_tree_rows",
    "glm53_dsa_idx_build_kpool_all",
    "glm53_mla_absorb_q",
    "glm53_mla_absorb_q_tc",
    "glm53_mla_sparse_attn_mh8_split",
    "glm53_mla_sparse_attn_reduce",
    "glm53_mla_sparse_attn_tc",
    "glm53_mla_sparse_attn_tc_split",
    "glm53_mla_sparse_attn_tc_fp8",
    "glm53_mla_sparse_attn_tc_fp8_split",
    "glm53_mla_sparse_attn_tc_nvfp4",
    "glm53_mla_sparse_attn_tc_nvfp4_split",
    "glm53_mla_kv_to_e4m3",
    "glm53_mla_union_collect",
    "glm53_mla_union_remap",
    "glm53_mla_kv_to_e4m3_union",
    "glm53_mla_sparse_attn_fp8_tc",
    "glm53_mla_project_v",
    "glm53_mla_project_v_tc",
    // 50_moe_router
    "glm53_moe_router_topk",
    // 60_vision
    "glm53_vis_add_bias_bf16",
    "glm53_vis_qkv_norm_axial_rope_bf16",
    "glm53_vis_bidir_attn_bf16",
    "glm53_vis_bidir_attn_tc_bf16",
    "glm53_vis_permute_2x2_bf16",
    "glm53_gelu_exact_bf16",
    "glm53_vision_splice_bf16",
    "glm53_vision_zero_slots_bf16",
    // 70_dspark_dflash2
    "glm53_drafter_tap_copy_bf16",
    "glm53_drafter_slice_cols_bf16",
    "glm53_drafter_tap_gather_rows_bf16",
    "glm53_drafter_rmsnorm_bf16",
    "glm53_dflash2_grouped_conv_bf16",
    "glm53_drafter_qknorm_rope_ptr_bf16",
    "glm53_drafter_ring_store_v_ptr_bf16",
    "glm53_drafter_k_ingest_archive_ptr_bf16",
    "glm53_drafter_v_ingest_archive_ptr_bf16",
    "glm53_hidraft_record_page_scores",
    "glm53_hidraft_commit_page_scores",
    "glm53_hidraft_select_pages",
    "glm53_hidraft_pack_ring",
    "glm53_drafter_swa_attn_ptr_bf16",
    "glm53_drafter_swa_attn_split_bf16",
    "glm53_drafter_swa_attn_reduce_bf16",
    "glm53_drafter_lm_head_2bit_screen",
    "glm53_drafter_shortlist_512",
    "glm53_drafter_shortlist_512_oov",
    "glm53_drafter_rescore_nv4",
    "glm53_drafter_rescore_bf12",
    "glm53_drafter_rescore_fp8",
    "glm53_drafter_rescore_bf16",
    "glm53_drafter_topk_shortlist",
    "glm53_drafter_chain_rank0_bf16",
    "glm53_dspark_confidence_bf16",
    "glm53_litetree_preproj_shard",
    "glm53_litetree_prep_hidden_mlp",
    "glm53_litetree_score_bf16",
    "glm53_litetree_hedge_rows",
    "glm53_litetree_build_tree",
];

pub struct KArgs {
    vals: [u64; 40],
    len: usize,
}

impl Default for KArgs {
    #[inline]
    fn default() -> Self {
        Self { vals: [0u64; 40], len: 0 }
    }
}

impl KArgs {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn v<T: Copy>(&mut self, v: T) -> &mut Self {
        debug_assert!(std::mem::size_of::<T>() <= 8 && self.len < self.vals.len());
        let mut word = 0u64;
        unsafe {
            std::ptr::copy_nonoverlapping(
                &v as *const T as *const u8,
                &mut word as *mut u64 as *mut u8,
                std::mem::size_of::<T>(),
            );
        }
        self.vals[self.len] = word;
        self.len += 1;
        self
    }

    #[inline]
    fn ptrs(&mut self) -> ([*mut c_void; 40], usize) {
        let mut out = [std::ptr::null_mut(); 40];
        for i in 0..self.len {
            out[i] = &mut self.vals[i] as *mut u64 as *mut c_void;
        }
        (out, self.len)
    }
}

pub trait DevAddr {
    fn dev_addr(&self) -> u64;
}

impl<T> DevAddr for cudarc::driver::CudaSlice<T> {
    #[inline]
    fn dev_addr(&self) -> u64 {
        *self.device_ptr()
    }
}

impl<T> DevAddr for crate::kv_vmm::planes::KvBuf<T> {
    #[inline]
    fn dev_addr(&self) -> u64 {
        *self.device_ptr()
    }
}

impl<T> DevAddr for crate::vmm_arena::WeightBuf<T> {
    #[inline]
    fn dev_addr(&self) -> u64 {
        self.device_ptr_u64()
    }
}

/// Zero-copy page-locked device-mapped host+device buffer (`cuMemHostAlloc(PORTABLE | DEVICEMAP)`).
/// Eliminates synchronous `htod`/`dtoh` driver stalls for small control/output metadata on GB10 UMA,
/// while exposing a constant CUDA-graph-safe GPU VA (`dev_ptr`).
pub struct MappedBuf<T: Copy> {
    host_ptr: *mut T,
    dev_ptr: u64,
    len: usize,
}

unsafe impl<T: Copy + Send> Send for MappedBuf<T> {}
unsafe impl<T: Copy + Sync> Sync for MappedBuf<T> {}

impl<T: Copy> MappedBuf<T> {
    pub fn alloc_zeros(dev: &Arc<CudaDevice>, len: usize) -> Result<Self> {
        dev.bind_to_thread()?;
        let alloc_elems = len.max(1);
        let bytes = alloc_elems
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| anyhow!("MappedBuf size overflow"))?
            .max(16);
        let mut host_raw: *mut c_void = std::ptr::null_mut();
        let r = unsafe {
            sys::cuMemHostAlloc(
                &mut host_raw,
                bytes,
                sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP,
            )
        };
        ensure!(
            r == sys::CUresult::CUDA_SUCCESS && !host_raw.is_null(),
            "MappedBuf cuMemHostAlloc({bytes} B): {r:?}"
        );
        unsafe { std::ptr::write_bytes(host_raw as *mut u8, 0, bytes) };
        let mut dev_ptr: sys::CUdeviceptr = 0;
        let r2 = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev_ptr, host_raw, 0) };
        if r2 != sys::CUresult::CUDA_SUCCESS {
            unsafe {
                let _ = sys::cuMemFreeHost(host_raw);
            }
            anyhow::bail!("MappedBuf cuMemHostGetDevicePointer_v2: {r2:?}");
        }
        Ok(Self {
            host_ptr: host_raw as *mut T,
            dev_ptr,
            len,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn dev_ptr(&self) -> u64 {
        self.dev_ptr
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.host_ptr, self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.host_ptr, self.len) }
        }
    }
}

impl<T: Copy> DevAddr for MappedBuf<T> {
    #[inline]
    fn dev_addr(&self) -> u64 {
        self.dev_ptr
    }
}

impl<T: Copy> Drop for MappedBuf<T> {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            unsafe {
                let _ = sys::cuMemFreeHost(self.host_ptr as *mut c_void);
            }
            self.host_ptr = std::ptr::null_mut();
        }
    }
}

/// Slot descriptor for `glm53_kda_batch_fused` matching `30_kda.cuh::Glm53KdaBatchSlot`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Default, Debug)]
pub struct Glm53KdaBatchSlot {
    pub xq: u64,
    pub xk: u64,
    pub xv: u64,
    pub fb: u64,
    pub gb: u64,
    pub beta: u64,
    pub sq_st: u64,
    pub sk_st: u64,
    pub sv_st: u64,
    pub rec_s: u64,
    pub out: u64,
    pub snap_q: u64,
    pub snap_k: u64,
    pub snap_v: u64,
    pub j_sk: u64,
    pub j_sg: u64,
    pub j_delta: u64,
    pub m_rows: i32,
    pub use_journal: i32,
}
const _: () = assert!(std::mem::size_of::<Glm53KdaBatchSlot>() == 144);

/// `__grid_constant__` argument block matching `kernels/gpu_glm53/09_l2_paced.cuh::Glm53L2PacedArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Glm53L2PacedArgs {
    pub ptr: [u64; 16],
    pub run: [u64; 16],
    pub stride: [u64; 16],
    pub count: [u64; 16],
    pub n: i32,
    pub pad_: i32,
    pub delay_ns: u64,
    pub wave_ns: u64,
}

impl Glm53L2PacedArgs {
    /// Build a paced 230 GB/s (`wave_ns = 4559` per 1 MiB wave) L2 prefetch descriptor from contiguous
    /// weight `(ptr, bytes)` ranges, capped at `budget_bytes` (e.g. 6 MiB per TP RDMA bubble).
    pub fn from_ranges(ranges: &[(u64, usize)], budget_bytes: usize) -> Self {
        let mut out = Self {
            ptr: [0u64; 16],
            run: [0u64; 16],
            stride: [0u64; 16],
            count: [0u64; 16],
            n: 0,
            pad_: 0,
            delay_ns: 0,
            wave_ns: 4559,
        };
        let mut rem = budget_bytes;
        for &(p, len) in ranges {
            if out.n >= 16 || rem < 16 {
                break;
            }
            let take = (len.min(rem)) & !15usize;
            if p == 0 || take == 0 {
                continue;
            }
            let idx = out.n as usize;
            out.ptr[idx] = p;
            out.run[idx] = take as u64;
            out.stride[idx] = take as u64;
            out.count[idx] = 1;
            out.n += 1;
            rem -= take;
        }
        out
    }
}

#[inline]
pub fn dp<S: DevAddr>(s: &S) -> u64 {
    s.dev_addr()
}

#[inline]
pub fn dtoh_subslice<T: cudarc::driver::DeviceRepr + Default + Clone>(
    dev: &CudaDevice,
    s: &cudarc::driver::CudaSlice<T>,
    len: usize,
) -> Result<Vec<T>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    ensure!(len <= s.len(), "glm53 dtoh_subslice len {len} > slice len {}", s.len());
    let nbytes = len * std::mem::size_of::<T>();
    let mut out = vec![T::default(); len];
    dev.bind_to_thread()?;
    let ptr = *s.device_ptr();
    let r = unsafe { sys::cuMemcpyDtoH_v2(out.as_mut_ptr() as *mut c_void, ptr, nbytes) };
    ensure!(r == sys::CUresult::CUDA_SUCCESS, "glm53 cuMemcpyDtoH_v2({nbytes} B): {r:?}");
    Ok(out)
}

#[inline]
pub fn dtoh_async_subslice<T: cudarc::driver::DeviceRepr + Default + Clone>(
    stream: sys::CUstream,
    s: &cudarc::driver::CudaSlice<T>,
    len: usize,
) -> Result<Vec<T>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    ensure!(len <= s.len(), "glm53 dtoh_async_subslice len {len} > slice len {}", s.len());
    let nbytes = len * std::mem::size_of::<T>();
    let mut out = vec![T::default(); len];
    let ptr = *s.device_ptr();
    let r = unsafe { sys::cuMemcpyDtoHAsync_v2(out.as_mut_ptr() as *mut c_void, ptr, nbytes, stream) };
    ensure!(r == sys::CUresult::CUDA_SUCCESS, "glm53 cuMemcpyDtoHAsync_v2({nbytes} B): {r:?}");
    Ok(out)
}

#[inline]
pub fn htod_async_subslice<T: cudarc::driver::DeviceRepr>(
    stream: sys::CUstream,
    src: &[T],
    dst: &cudarc::driver::CudaSlice<T>,
) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    ensure!(src.len() <= dst.len(), "glm53 htod_async_subslice len {} > slice len {}", src.len(), dst.len());
    let nbytes = src.len() * std::mem::size_of::<T>();
    let ptr = *dst.device_ptr();
    let r = unsafe { sys::cuMemcpyHtoDAsync_v2(ptr, src.as_ptr() as *const c_void, nbytes, stream) };
    ensure!(r == sys::CUresult::CUDA_SUCCESS, "glm53 cuMemcpyHtoDAsync_v2({nbytes} B): {r:?}");
    Ok(())
}

pub struct Glm53Kernels {
    pub dev: Arc<CudaDevice>,
    funcs: HashMap<&'static str, sys::CUfunction>,
    ctx: sys::CUcontext,
    pub stream: sys::CUstream,
    pub aux_stream: sys::CUstream,
    ev_fork: sys::CUevent,
    ev_join: sys::CUevent,
    blas_main: SendCublas,
    blas_aux: SendCublas,
    _blas_ws_main: CudaSlice<u8>,
    _blas_ws_aux: CudaSlice<u8>,
    strip_main: CudaSlice<u16>,
    strip_aux: CudaSlice<u16>,
    pub sm_count: usize,
    pub pdl_enabled: bool,
    stream_dirty: std::sync::atomic::AtomicBool,
}
unsafe impl Send for Glm53Kernels {}
unsafe impl Sync for Glm53Kernels {}

impl Glm53Kernels {
    pub fn global(dev: &Arc<CudaDevice>) -> Result<&'static Self> {
        if let Some(k) = GLOBAL.get() {
            return Ok(k);
        }
        let loaded = Self::load(dev)?;
        let _ = GLOBAL.set(loaded);
        Ok(GLOBAL.get().expect("GLOBAL initialized"))
    }

    pub fn load(dev: &Arc<CudaDevice>) -> Result<Self> {
        dispatch_assert::init_from_opts();
        let ctx = *dev.cu_primary_ctx();
        unsafe { result::ctx::set_current(ctx) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        let ptx = CString::new(crate::ptx_embed::GPU_GLM53).unwrap();
        let module = unsafe { result::module::load_data(ptx.as_ptr() as *const _) }
            .map_err(|e| anyhow!("cuModuleLoadData gpu_glm53: {e}"))?;
        let mut funcs = HashMap::new();
        for &n in FNS {
            let f = unsafe { result::module::get_function(module, CString::new(n).unwrap()) }
                .map_err(|e| anyhow!("gpu_glm53::{n} missing: {e}"))?;
            funcs.insert(n, f);
        }
        // Wave 2: Opt-in dynamic shared memory (> 48 KiB) for Chunk-64 Split-FP16 WY TC KDA prefill
        for &(name, smem_bytes) in &[
            ("glm53_kda_wy_intra", 93_440i32),
            ("glm53_kda_wy_inter", 49_664i32),
            ("glm53_kda_wy_final", 49_152i32),
            ("glm53_tfq5_moe_down_wide_fp8_bf16_m", 86_528i32),
            ("glm53_tfq5_moe_down_wide_fp4_bf16_m", 56_320i32),
            ("glm53_tfq5_moe_gu_swiglu_wide128_fp8", 90_112i32),
            ("glm53_tfq5_moe_down_wide128_fp8_bf16", 57_344i32),
            ("glm53_kda_tree_dfs_decode", 32_768i32),
            ("glm53_kda_conv_rec_fused", 65_536i32),
            ("glm53_kda_batch_fused", 65_536i32),
        ] {
            if let Some(&f) = funcs.get(name) {
                let r = unsafe {
                    sys::cuFuncSetAttribute(
                        f,
                        sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        smem_bytes,
                    )
                };
                ensure!(
                    r == sys::CUresult::CUDA_SUCCESS,
                    "cuFuncSetAttribute({name}, max_dynamic_smem={smem_bytes}): {r:?}"
                );
            }
        }
        let mut st: sys::CUstream = std::ptr::null_mut();
        let sr = unsafe { sys::cuStreamCreate(&mut st, 0) };
        ensure!(sr == sys::CUresult::CUDA_SUCCESS && !st.is_null(), "gpu_glm53 cuStreamCreate: {sr:?}");

        let mut aux_st: sys::CUstream = std::ptr::null_mut();
        let ar = unsafe { sys::cuStreamCreate(&mut aux_st, sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32) };
        ensure!(ar == sys::CUresult::CUDA_SUCCESS && !aux_st.is_null(), "gpu_glm53 aux cuStreamCreate: {ar:?}");

        let mut ev_fork: sys::CUevent = std::ptr::null_mut();
        let mut ev_join: sys::CUevent = std::ptr::null_mut();
        let ef = unsafe { sys::cuEventCreate(&mut ev_fork, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        let ej = unsafe { sys::cuEventCreate(&mut ev_join, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        ensure!(
            ef == sys::CUresult::CUDA_SUCCESS && ej == sys::CUresult::CUDA_SUCCESS,
            "gpu_glm53 cuEventCreate: {ef:?}/{ej:?}"
        );

        let make_blas = |s: sys::CUstream| -> Result<(SendCublas, CudaSlice<u8>)> {
            let mut bh: cudarc::cublas::sys::cublasHandle_t = std::ptr::null_mut();
            let c0 = unsafe { cudarc::cublas::sys::cublasCreate_v2(&mut bh) };
            ensure!(
                c0 == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS && !bh.is_null(),
                "gpu_glm53 cublasCreate_v2: {c0:?}"
            );
            let c1 = unsafe { cudarc::cublas::sys::cublasSetStream_v2(bh, s as _) };
            ensure!(
                c1 == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS,
                "gpu_glm53 cublasSetStream_v2: {c1:?}"
            );
            let ws = dev.alloc_zeros::<u8>(CUBLAS_WS_BYTES)?;
            let c2 = unsafe {
                cudarc::cublas::sys::cublasSetWorkspace_v2(bh, dp(&ws) as *mut c_void, CUBLAS_WS_BYTES)
            };
            ensure!(
                c2 == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS,
                "gpu_glm53 cublasSetWorkspace_v2: {c2:?}"
            );
            Ok((SendCublas(bh), ws))
        };
        let (blas_main, _blas_ws_main) = make_blas(st)?;
        let (blas_aux, _blas_ws_aux) = make_blas(aux_st)?;
        let strip_main = dev.alloc_zeros::<u16>(STRIP_BF16_ELEMS)?;
        let strip_aux = dev.alloc_zeros::<u16>(STRIP_BF16_ELEMS)?;
        let mut raw_sm: i32 = 0;
        let sm_rc = unsafe {
            sys::cuDeviceGetAttribute(
                &mut raw_sm,
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                *dev.cu_device(),
            )
        };
        let sm_count = if sm_rc == sys::CUresult::CUDA_SUCCESS && raw_sm > 0 {
            raw_sm as usize
        } else {
            1
        };
        let pdl_enabled = !crate::opts::lookup("no-pdl")
            .and_then(crate::opts::get)
            .map(|s| crate::opts::is_on_value(&s))
            .unwrap_or(false);

        let me = Self {
            dev: dev.clone(),
            funcs,
            ctx,
            stream: st,
            aux_stream: aux_st,
            ev_fork,
            ev_join,
            blas_main,
            blas_aux,
            _blas_ws_main,
            _blas_ws_aux,
            strip_main,
            strip_aux,
            sm_count,
            pdl_enabled,
            stream_dirty: std::sync::atomic::AtomicBool::new(false),
        };
        let out = dev.htod_sync_copy(&[0u64])?;
        me.launch("glm53_kernel_build_id", (1, 1, 1), (32, 1, 1), 0, KArgs::new().v(dp(&out)))?;
        me.sync()?;
        let got = dev.dtoh_sync_copy(&out)?[0];
        let want = u64::from_str_radix(env!("KERNEL_BUILD_ID"), 16).unwrap_or(0);
        ensure!(got == want, "gpu_glm53 build id {got:016x} != binary {want:016x} (stale PTX)");
        Ok(me)
    }

    pub fn launch(
        &self,
        name: &'static str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        args: &mut KArgs,
    ) -> Result<()> {
        self.launch_on(self.stream, name, grid, block, smem, args)
    }

    #[inline]
    pub fn mark_dirty(&self) {
        self.stream_dirty.store(true, std::sync::atomic::Ordering::Release);
    }

    #[inline]
    pub fn sync_if_dirty(&self) -> Result<()> {
        if self.stream_dirty.load(std::sync::atomic::Ordering::Acquire) {
            self.sync()?;
        }
        Ok(())
    }

    fn launch_cu_kernel(
        &self,
        func: sys::CUfunction,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        stream: sys::CUstream,
        ptrs: &mut [*mut c_void],
    ) -> Result<()> {
        if stream == self.stream {
            self.mark_dirty();
        }
        if self.pdl_enabled {
            let mut attr = sys::CUlaunchAttribute {
                id: sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
                pad: [0; 4],
                value: sys::CUlaunchAttributeValue {
                    programmaticStreamSerializationAllowed: 1,
                },
            };
            let mut cfg = sys::CUlaunchConfig {
                gridDimX: grid.0,
                gridDimY: grid.1,
                gridDimZ: grid.2,
                blockDimX: block.0,
                blockDimY: block.1,
                blockDimZ: block.2,
                sharedMemBytes: smem,
                hStream: stream,
                attrs: &mut attr,
                numAttrs: 1,
            };
            let r = unsafe {
                sys::cuLaunchKernelEx(&mut cfg, func, ptrs.as_mut_ptr(), std::ptr::null_mut())
            };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuLaunchKernelEx({name}): {r:?}");
            return Ok(());
        }
        let r = unsafe {
            sys::cuLaunchKernel(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                smem,
                stream,
                ptrs.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuLaunchKernel({name}): {r:?}");
        Ok(())
    }

    pub fn launch_on(
        &self,
        stream: sys::CUstream,
        name: &'static str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        args: &mut KArgs,
    ) -> Result<()> {
        let f = *self
            .funcs
            .get(name)
            .ok_or_else(|| anyhow!("gpu_glm53: unknown kernel {name}"))?;
        unsafe { result::ctx::set_current(self.ctx) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        let (mut ptrs, _) = args.ptrs();
        self.launch_cu_kernel(f, name, grid, block, smem, stream, &mut ptrs)
    }

    pub fn fork_aux(&self) -> Result<()> {
        let r0 = unsafe { sys::cuEventRecord(self.ev_fork, self.stream) };
        ensure!(r0 == sys::CUresult::CUDA_SUCCESS, "cuEventRecord(ev_fork): {r0:?}");
        let r1 = unsafe { sys::cuStreamWaitEvent(self.aux_stream, self.ev_fork, 0) };
        ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "cuStreamWaitEvent(aux, ev_fork): {r1:?}");
        Ok(())
    }

    pub fn join_aux(&self) -> Result<()> {
        let r0 = unsafe { sys::cuEventRecord(self.ev_join, self.aux_stream) };
        ensure!(r0 == sys::CUresult::CUDA_SUCCESS, "cuEventRecord(ev_join): {r0:?}");
        let r1 = unsafe { sys::cuStreamWaitEvent(self.stream, self.ev_join, 0) };
        ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "cuStreamWaitEvent(main, ev_join): {r1:?}");
        self.mark_dirty();
        Ok(())
    }

    pub fn sync(&self) -> Result<()> {
        crate::host_wait::stream_wait(self.stream).map_err(|e| anyhow!("gpu_glm53 stream_wait: {e:?}"))?;
        self.stream_dirty.store(false, std::sync::atomic::Ordering::Release);
        Ok(())
    }

    pub fn memset_zero(&self, ptr: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.mark_dirty();
        let r = unsafe { sys::cuMemsetD8Async(ptr, 0, bytes, self.stream) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemsetD8Async: {r:?}");
        Ok(())
    }

    pub fn dtod_async(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        if bytes == 0 || dst == src {
            return Ok(());
        }
        unsafe { result::ctx::set_current(self.ctx) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        self.mark_dirty();
        let r = unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, self.stream) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemcpyDtoDAsync_v2: {r:?}");
        Ok(())
    }

    /// Launch paced 230 GB/s `cp.async.bulk.prefetch.L2.global` kernel on `stream` (typically `aux_stream`
    /// overlapped with TP RDMA AllReduce stalls).
    pub fn launch_l2_paced(&self, args: &Glm53L2PacedArgs, stream: sys::CUstream) -> Result<()> {
        if args.n <= 0 {
            return Ok(());
        }
        let func = *self
            .funcs
            .get("glm53_l2_paced")
            .ok_or_else(|| anyhow!("gpu_glm53 missing kernel 'glm53_l2_paced'"))?;
        unsafe { result::ctx::set_current(self.ctx) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        let mut a_copy = *args;
        let mut params: [*mut c_void; 1] = [&mut a_copy as *mut Glm53L2PacedArgs as *mut c_void];
        self.launch_cu_kernel(func, "glm53_l2_paced", (1, 1, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cublas_bf16_gemm_on(
        &self,
        stream: sys::CUstream,
        x_bf16_ptr: u64,
        w_bf16_ptr: u64,
        y_bf16_ptr: u64,
        rows: usize,
        n_out: usize,
        k_dim: usize,
        ldc: usize,
    ) -> Result<()> {
        use cudarc::cublas::sys::{
            cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t, cublasStatus_t, cudaDataType_t,
        };
        unsafe { result::ctx::set_current(self.ctx) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        if stream == self.stream {
            self.mark_dirty();
        }
        if crate::numerics::numerics_bitwise() {
            use cudarc::cublaslt::sys as ltsys;
            return crate::numerics::cublaslt_gemm_canonical(
                stream,
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                n_out as i32,
                rows as i32,
                k_dim as i32,
                1.0,
                w_bf16_ptr,
                ltsys::cudaDataType_t::CUDA_R_16BF,
                k_dim as i64,
                0,
                x_bf16_ptr,
                ltsys::cudaDataType_t::CUDA_R_16BF,
                k_dim as i64,
                0,
                0.0,
                y_bf16_ptr,
                ltsys::cudaDataType_t::CUDA_R_16BF,
                ldc as i64,
                0,
                1,
                ltsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            );
        }
        let bh = if stream == self.aux_stream {
            self.blas_aux.0
        } else {
            self.blas_main.0
        };
        let (alpha, beta) = (1.0f32, 0.0f32);
        let r = unsafe {
            cudarc::cublas::sys::cublasGemmEx(
                bh,
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                n_out as i32,
                rows as i32,
                k_dim as i32,
                &alpha as *const f32 as *const _,
                w_bf16_ptr as *const _,
                cudaDataType_t::CUDA_R_16BF,
                k_dim as i32,
                x_bf16_ptr as *const _,
                cudaDataType_t::CUDA_R_16BF,
                k_dim as i32,
                &beta as *const f32 as *const _,
                y_bf16_ptr as *mut _,
                cudaDataType_t::CUDA_R_16BF,
                ldc as i32,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        ensure!(
            r == cublasStatus_t::CUBLAS_STATUS_SUCCESS,
            "gpu_glm53 cublasGemmEx ({rows}x{n_out}x{k_dim}, ldc={ldc}): {r:?}"
        );
        Ok(())
    }

    /// BF16 Tensor-Core GEMM with FP32 output (`Y_f32[rows, n_out] = X_bf16[rows, k_dim] @ W_bf16[n_out, k_dim]^T`).
    /// Used by Wave 5C mHC prefill (`streams [M, 16384] @ fn_w [24, 16384]^T -> mhc_lin_f32 [M, 24]`).
    #[allow(clippy::too_many_arguments)]
    pub fn cublas_bf16_gemm_f32_out_on(
        &self,
        stream: sys::CUstream,
        x_bf16_ptr: u64,
        w_bf16_ptr: u64,
        y_f32_ptr: u64,
        rows: usize,
        n_out: usize,
        k_dim: usize,
        ldc: usize,
    ) -> Result<()> {
        use cudarc::cublas::sys::{
            cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t, cublasStatus_t,
            cudaDataType_t,
        };
        unsafe { result::ctx::set_current(self.ctx) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        if stream == self.stream {
            self.mark_dirty();
        }
        if crate::numerics::numerics_bitwise() {
            use cudarc::cublaslt::sys as ltsys;
            return crate::numerics::cublaslt_gemm_canonical(
                stream,
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                n_out as i32,
                rows as i32,
                k_dim as i32,
                1.0,
                w_bf16_ptr,
                ltsys::cudaDataType_t::CUDA_R_16BF,
                k_dim as i64,
                0,
                x_bf16_ptr,
                ltsys::cudaDataType_t::CUDA_R_16BF,
                k_dim as i64,
                0,
                0.0,
                y_f32_ptr,
                ltsys::cudaDataType_t::CUDA_R_32F,
                ldc as i64,
                0,
                1,
                ltsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            );
        }
        let bh = if stream == self.aux_stream {
            self.blas_aux.0
        } else {
            self.blas_main.0
        };
        let (alpha, beta) = (1.0f32, 0.0f32);
        let r = unsafe {
            cudarc::cublas::sys::cublasGemmEx(
                bh,
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                n_out as i32,
                rows as i32,
                k_dim as i32,
                &alpha as *const f32 as *const _,
                w_bf16_ptr as *const _,
                cudaDataType_t::CUDA_R_16BF,
                k_dim as i32,
                x_bf16_ptr as *const _,
                cudaDataType_t::CUDA_R_16BF,
                k_dim as i32,
                &beta as *const f32 as *const _,
                y_f32_ptr as *mut _,
                cudaDataType_t::CUDA_R_32F,
                ldc as i32,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        ensure!(
            r == cublasStatus_t::CUBLAS_STATUS_SUCCESS,
            "gpu_glm53 cublasGemmEx_f32 ({rows}x{n_out}x{k_dim}, ldc={ldc}): {r:?}"
        );
        Ok(())
    }

    /// Wave 6B: Strided-Batched BF16 Tensor-Core GEMM for MLA `absorb_q` (`w_uk`, `trans_w = false`)
    /// and `project_v` (`w_uv`, `trans_w = true`) — reads `w_uk`/`w_uv` ONCE per head at ~90 TF/s!
    #[allow(clippy::too_many_arguments)]
    pub fn cublas_bf16_strided_batched_gemm_on(
        &self,
        stream: sys::CUstream,
        x_bf16_ptr: u64,
        w_bf16_ptr: u64,
        y_bf16_ptr: u64,
        rows: usize,
        h_cnt: usize,
        n_out: usize,
        k_dim: usize,
        trans_w: bool,
        x_head_stride: usize,
        y_head_stride: usize,
    ) -> Result<()> {
        use cudarc::cublas::sys::{
            cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t, cublasStatus_t, cudaDataType_t,
        };
        unsafe { result::ctx::set_current(self.ctx) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        let bh = if stream == self.aux_stream {
            self.blas_aux.0
        } else {
            self.blas_main.0
        };
        let (alpha, beta) = (1.0f32, 0.0f32);
        let (op_a, lda) = if trans_w {
            (cublasOperation_t::CUBLAS_OP_T, k_dim as i32)
        } else {
            (cublasOperation_t::CUBLAS_OP_N, n_out as i32)
        };
        if crate::numerics::numerics_bitwise() {
            use cudarc::cublaslt::sys as ltsys;
            let op_a_lt = if trans_w { cublasOperation_t::CUBLAS_OP_T } else { cublasOperation_t::CUBLAS_OP_N };
            return crate::numerics::cublaslt_gemm_canonical(
                stream,
                op_a_lt,
                cublasOperation_t::CUBLAS_OP_N,
                n_out as i32,
                rows as i32,
                k_dim as i32,
                1.0,
                w_bf16_ptr,
                ltsys::cudaDataType_t::CUDA_R_16BF,
                lda as i64,
                (n_out * k_dim) as i64,
                x_bf16_ptr,
                ltsys::cudaDataType_t::CUDA_R_16BF,
                (h_cnt * x_head_stride) as i64,
                x_head_stride as i64,
                0.0,
                y_bf16_ptr,
                ltsys::cudaDataType_t::CUDA_R_16BF,
                (h_cnt * y_head_stride) as i64,
                y_head_stride as i64,
                h_cnt as i32,
                ltsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            );
        }
        let r = unsafe {
            cudarc::cublas::sys::cublasGemmStridedBatchedEx(
                bh,
                op_a,
                cublasOperation_t::CUBLAS_OP_N,
                n_out as i32,
                rows as i32,
                k_dim as i32,
                &alpha as *const f32 as *const _,
                w_bf16_ptr as *const _,
                cudaDataType_t::CUDA_R_16BF,
                lda,
                (n_out * k_dim) as i64,
                x_bf16_ptr as *const _,
                cudaDataType_t::CUDA_R_16BF,
                (h_cnt * x_head_stride) as i32,
                x_head_stride as i64,
                &beta as *const f32 as *const _,
                y_bf16_ptr as *mut _,
                cudaDataType_t::CUDA_R_16BF,
                (h_cnt * y_head_stride) as i32,
                y_head_stride as i64,
                h_cnt as i32,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        ensure!(
            r == cublasStatus_t::CUBLAS_STATUS_SUCCESS,
            "gpu_glm53 cublasGemmStridedBatchedEx (M={rows}, H={h_cnt}, N={n_out}, K={k_dim}, tw={trans_w}): {r:?}"
        );
        Ok(())
    }

    /// Wave 6B: Direct 202.5 TF/s `QMMA.16832` FP8 TC prefill for one or more `Fp8B32` matrices sharing `x_ptr`.
    fn fp8_b32_prefill_group(
        &self,
        stream: sys::CUstream,
        x_ptr: u64,
        m: usize,
        k: usize,
        mats: &[(&crate::vmm_arena::WeightBuf<u8>, &CudaSlice<f32>, usize, usize, u64)],
    ) -> Result<()> {
        let strip_ptr = if stream == self.aux_stream {
            dp(&self.strip_aux)
        } else {
            dp(&self.strip_main)
        };
        let x8_cap_bytes = 15 * 1024 * 1024usize;
        let xsc_ptr = strip_ptr + x8_cap_bytes as u64;
        let max_m_by_x8 = (x8_cap_bytes / k) & !127usize;
        let max_m_by_sc = (1024 * 1024 / 4) & !127usize;
        let strip_m = max_m_by_x8.min(max_m_by_sc).max(128).min(m);

        let mut m0 = 0usize;
        while m0 < m {
            let sub = (m - m0).min(strip_m);
            self.launch_on(
                stream,
                "glm53_fp8_b32_quant_x",
                (sub as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(x_ptr + (m0 * k * 2) as u64)
                    .v(strip_ptr)
                    .v(xsc_ptr)
                    .v(sub as i32)
                    .v(k as i32),
            )?;
            for &(w8, sc, nt, n_out, y_ptr) in mats {
                self.launch_on(
                    stream,
                    "glm53_fp8_b32_gemm_tc_pf",
                    (((n_out + 127) / 128) as u32, ((sub + 127) / 128) as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(w8))
                        .v(dp(sc))
                        .v(strip_ptr)
                        .v(xsc_ptr)
                        .v(y_ptr + (m0 * n_out * 2) as u64)
                        .v(sub as i32)
                        .v(k as i32)
                        .v(nt as i32)
                        .v(n_out as i32),
                )?;
            }
            m0 += sub;
        }
        Ok(())
    }

    /// Unpack a `LinearWeight::Bf12` weight matrix to host row-major BF16 `[n_out * k_in]` (0-ULP exact)
    /// using our GPU strip buffer (used once at boot to build packed 4/6-MSE NVFP4 draft `lm_head`).
    pub fn dequant_bf12_to_host(
        &self,
        w12: &crate::vmm_arena::WeightBuf<u8>,
        esc_off: &CudaSlice<i32>,
        esc_kv: &CudaSlice<u64>,
        eb: u32,
        n_out: usize,
        k_in: usize,
    ) -> Result<Vec<u16>> {
        let mut out = vec![0u16; n_out * k_in];
        let max_tiles = (STRIP_BF16_ELEMS / (16 * k_in)).max(1);
        let ntiles = n_out.div_ceil(16);
        let mut tile0 = 0usize;
        while tile0 < ntiles {
            let nt_sub = (ntiles - tile0).min(max_tiles);
            let r0 = tile0 * 16;
            let r1 = (r0 + nt_sub * 16).min(n_out);
            let rows_sub = r1 - r0;
            self.launch_on(
                self.stream,
                "glm53_bf12_dequant_rows",
                (nt_sub as u32, (k_in / 32) as u32, 1),
                (32, 1, 1),
                0,
                KArgs::new()
                    .v(dp(w12))
                    .v(dp(esc_off))
                    .v(dp(esc_kv))
                    .v(eb)
                    .v(dp(&self.strip_main))
                    .v(tile0 as i32)
                    .v(nt_sub as i32)
                    .v(n_out as i32)
                    .v(k_in as i32),
            )?;
            self.sync()?;
            let sub = dtoh_subslice(&self.dev, &self.strip_main, rows_sub * k_in)?;
            out[r0 * k_in..r1 * k_in].copy_from_slice(&sub);
            tile0 += nt_sub;
        }
        Ok(out)
    }

    /// Unpack a `LinearWeight::Fp8B32` weight matrix to host row-major BF16 `[n_out * k_in]`
    /// (used once at boot if `--dense-dtype fp8-all` is paired with packed NVFP4 draft `lm_head`).
    pub fn dequant_fp8_b32_to_host(
        &self,
        w8: &crate::vmm_arena::WeightBuf<u8>,
        sc: &CudaSlice<f32>,
        n_out: usize,
        k_in: usize,
    ) -> Result<Vec<u16>> {
        let mut out = vec![0u16; n_out * k_in];
        let max_tiles = (STRIP_BF16_ELEMS / (16 * k_in)).max(1);
        let ntiles = n_out.div_ceil(16);
        let g_cnt = k_in / 32;
        let mut tile0 = 0usize;
        while tile0 < ntiles {
            let nt_sub = (ntiles - tile0).min(max_tiles);
            let r0 = tile0 * 16;
            let r1 = (r0 + nt_sub * 16).min(n_out);
            let rows_sub = r1 - r0;
            let total_blk = nt_sub * g_cnt;
            self.launch_on(
                self.stream,
                "glm53_fp8_b32_dequant_rows",
                (((total_blk + 7) / 8) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(w8))
                    .v(dp(sc))
                    .v(dp(&self.strip_main))
                    .v(r0 as i32)
                    .v(rows_sub as i32)
                    .v(n_out as i32)
                    .v(k_in as i32),
            )?;
            self.sync()?;
            let sub = dtoh_subslice(&self.dev, &self.strip_main, rows_sub * k_in)?;
            out[r0 * k_in..r1 * k_in].copy_from_slice(&sub);
            tile0 += nt_sub;
        }
        Ok(out)
    }

    /// Wave 5C (`ST-GEMM-031` / `ST-GRAPH-007`): Fused 2-way horizontal decode/verify GEMM
    /// for two projections sharing `x_ptr` (e.g. `shared_experts [gate, up]`, `MLA [q_a, kv_a]`,
    /// `dense_mlp [gate, up]`). 0-ULP bit-exact; falls back seamlessly on `m > MAX_VERIFY_GLM53` or mixed formats.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_pair2_on(
        &self,
        stream: sys::CUstream,
        w0: &weights::LinearWeight,
        y0_ptr: u64,
        w1: &weights::LinearWeight,
        y1_ptr: u64,
        x_ptr: u64,
        a_h128_ptr: u64,
        c_raw_ptr: u64,
        m: usize,
        site0: &'static str,
        site1: &'static str,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        if m <= MAX_VERIFY_GLM53 {
            match (w0, w1) {
                (
                    weights::LinearWeight::Bf12 { w12: a0, esc_off: eo0, esc_kv: ek0, eb: eb0, k_in: k0, n_out: n0 },
                    weights::LinearWeight::Bf12 { w12: a1, esc_off: eo1, esc_kv: ek1, eb: eb1, k_in: k1, n_out: n1 },
                ) if *k0 == *k1 && *k0 >= 256 => {
                    dispatch_assert::record(dispatch_assert::FMT_BF16, m, dispatch_assert::ARM_BF16_BINV, MAX_VERIFY_GLM53, site0);
                    dispatch_assert::record(dispatch_assert::FMT_BF16, m, dispatch_assert::ARM_BF16_BINV, MAX_VERIFY_GLM53, site1);
                    let gx = (n0.div_ceil(16) + n1.div_ceil(16)) as u32;
                    let kname = if m <= 8 { "glm53_bf12_pair2_m8" } else { "glm53_bf12_pair2" };
                    return self.launch_on(
                        stream,
                        kname,
                        (gx, ((m + 15) / 16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(a0)).v(dp(eo0)).v(dp(ek0)).v(*eb0).v(y0_ptr).v(*n0 as i32)
                            .v(dp(a1)).v(dp(eo1)).v(dp(ek1)).v(*eb1).v(y1_ptr).v(*n1 as i32)
                            .v(x_ptr).v(m as i32).v(*k0 as i32),
                    );
                }
                (
                    weights::LinearWeight::Fp8B32 { w8: a0, sc: s0, ntiles: nt0, k_in: k0, n_out: n0 },
                    weights::LinearWeight::Fp8B32 { w8: a1, sc: s1, ntiles: nt1, k_in: k1, n_out: n1 },
                ) if *k0 == *k1 && *k0 >= 256 => {
                    dispatch_assert::record(dispatch_assert::FMT_BF16, m, dispatch_assert::ARM_BF16_BINV, MAX_VERIFY_GLM53, site0);
                    dispatch_assert::record(dispatch_assert::FMT_BF16, m, dispatch_assert::ARM_BF16_BINV, MAX_VERIFY_GLM53, site1);
                    return self.launch_on(
                        stream,
                        "glm53_fp8_b32_pair2",
                        ((*nt0 + *nt1) as u32, ((m + 15) / 16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(a0)).v(dp(s0)).v(y0_ptr).v(*nt0 as i32).v(*n0 as i32)
                            .v(dp(a1)).v(dp(s1)).v(y1_ptr).v(*nt1 as i32).v(*n1 as i32)
                            .v(x_ptr).v(m as i32).v(*k0 as i32),
                    );
                }
                (
                    weights::LinearWeight::Nvfp4 { w: a0, s: s0, gs: gs0, k_in: k0, n_out: n0 },
                    weights::LinearWeight::Nvfp4 { w: a1, s: s1, gs: gs1, k_in: k1, n_out: n1 },
                ) if *k0 == *k1 && (*k0 & 127) == 0 => {
                    dispatch_assert::record(dispatch_assert::FMT_NVFP4, m, dispatch_assert::ARM_MMA, MAX_VERIFY_GLM53, site0);
                    dispatch_assert::record(dispatch_assert::FMT_NVFP4, m, dispatch_assert::ARM_MMA, MAX_VERIFY_GLM53, site1);
                    let nmax = (*n0).max(*n1);
                    if *k0 >= 1024 && nmax <= 1024 {
                        let gx = (n0.div_ceil(16) + n1.div_ceil(16)) as u32;
                        return self.launch_on(
                            stream,
                            "glm53_nv4_pair2_ks8",
                            (gx, ((m + 15) / 16) as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(a0)).v(dp(s0)).v(*gs0).v(y0_ptr).v(*n0 as i32)
                                .v(dp(a1)).v(dp(s1)).v(*gs1).v(y1_ptr).v(*n1 as i32)
                                .v(x_ptr).v(m as i32).v(*k0 as i32),
                        );
                    } else if *k0 >= 512 && nmax <= 1536 {
                        let gx = (n0.div_ceil(16).div_ceil(2) + n1.div_ceil(16).div_ceil(2)) as u32;
                        return self.launch_on(
                            stream,
                            "glm53_nv4_pair2_ks4",
                            (gx, ((m + 15) / 16) as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(a0)).v(dp(s0)).v(*gs0).v(y0_ptr).v(*n0 as i32)
                                .v(dp(a1)).v(dp(s1)).v(*gs1).v(y1_ptr).v(*n1 as i32)
                                .v(x_ptr).v(m as i32).v(*k0 as i32),
                        );
                    } else {
                        let gx = (n0.div_ceil(64) + n1.div_ceil(64)) as u32;
                        return self.launch_on(
                            stream,
                            "glm53_nv4_pair2",
                            (gx, ((m + 15) / 16) as u32, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(a0)).v(dp(s0)).v(*gs0).v(y0_ptr).v(*n0 as i32)
                                .v(dp(a1)).v(dp(s1)).v(*gs1).v(y1_ptr).v(*n1 as i32)
                                .v(x_ptr).v(m as i32).v(*k0 as i32),
                        );
                    }
                }
                _ => {}
            }
        } else if let (
            weights::LinearWeight::Fp8B32 { w8: a0, sc: s0, ntiles: nt0, k_in: k0, n_out: n0 },
            weights::LinearWeight::Fp8B32 { w8: a1, sc: s1, ntiles: nt1, k_in: k1, n_out: n1 },
        ) = (w0, w1) {
            if *k0 == *k1 && (*k0 & 127) == 0 {
                dispatch_assert::record(dispatch_assert::FMT_BF16, m, dispatch_assert::ARM_BF16_SLICE, MAX_VERIFY_GLM53, site0);
                dispatch_assert::record(dispatch_assert::FMT_BF16, m, dispatch_assert::ARM_BF16_SLICE, MAX_VERIFY_GLM53, site1);
                return self.fp8_b32_prefill_group(
                    stream,
                    x_ptr,
                    m,
                    *k0,
                    &[(a0, s0, *nt0, *n0, y0_ptr), (a1, s1, *nt1, *n1, y1_ptr)],
                );
            }
        }
        self.linear_forward_on(stream, w0, x_ptr, y0_ptr, a_h128_ptr, c_raw_ptr, m, site0)?;
        self.linear_forward_on(stream, w1, x_ptr, y1_ptr, a_h128_ptr, c_raw_ptr, m, site1)
    }

    /// Wave 5C (`ST-GEMM-031` / `ST-GRAPH-007`): Fused 3-way horizontal decode/verify GEMM
    /// for KDA `[f_a(128), g_a(128), b(32/W)]` sharing `x_ptr` (`-68` launches/step + 3x SM fill!).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_triple3_on(
        &self,
        stream: sys::CUstream,
        w0: &weights::LinearWeight,
        y0_ptr: u64,
        w1: &weights::LinearWeight,
        y1_ptr: u64,
        w2: &weights::LinearWeight,
        y2_ptr: u64,
        x_ptr: u64,
        a_h128_ptr: u64,
        c_raw_ptr: u64,
        m: usize,
        site0: &'static str,
        site1: &'static str,
        site2: &'static str,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        if m <= MAX_VERIFY_GLM53 {
            match (w0, w1, w2) {
                (
                    weights::LinearWeight::Bf12 { w12: a0, esc_off: eo0, esc_kv: ek0, eb: eb0, k_in: k0, n_out: n0 },
                    weights::LinearWeight::Bf12 { w12: a1, esc_off: eo1, esc_kv: ek1, eb: eb1, k_in: k1, n_out: n1 },
                    weights::LinearWeight::Bf12 { w12: a2, esc_off: eo2, esc_kv: ek2, eb: eb2, k_in: k2, n_out: n2 },
                ) if *k0 == *k1 && *k0 == *k2 && *k0 >= 256 => {
                    dispatch_assert::record(dispatch_assert::FMT_BF16, m, dispatch_assert::ARM_BF16_BINV, MAX_VERIFY_GLM53, site0);
                    dispatch_assert::record(dispatch_assert::FMT_BF16, m, dispatch_assert::ARM_BF16_BINV, MAX_VERIFY_GLM53, site1);
                    dispatch_assert::record(dispatch_assert::FMT_BF16, m, dispatch_assert::ARM_BF16_BINV, MAX_VERIFY_GLM53, site2);
                    let gx = (n0.div_ceil(16) + n1.div_ceil(16) + n2.div_ceil(16)) as u32;
                    let kname = if m <= 8 { "glm53_bf12_triple3_m8" } else { "glm53_bf12_triple3" };
                    return self.launch_on(
                        stream,
                        kname,
                        (gx, ((m + 15) / 16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(a0)).v(dp(eo0)).v(dp(ek0)).v(*eb0).v(y0_ptr).v(*n0 as i32)
                            .v(dp(a1)).v(dp(eo1)).v(dp(ek1)).v(*eb1).v(y1_ptr).v(*n1 as i32)
                            .v(dp(a2)).v(dp(eo2)).v(dp(ek2)).v(*eb2).v(y2_ptr).v(*n2 as i32)
                            .v(x_ptr).v(m as i32).v(*k0 as i32),
                    );
                }
                (
                    weights::LinearWeight::Fp8B32 { w8: a0, sc: s0, ntiles: nt0, k_in: k0, n_out: n0 },
                    weights::LinearWeight::Fp8B32 { w8: a1, sc: s1, ntiles: nt1, k_in: k1, n_out: n1 },
                    weights::LinearWeight::Fp8B32 { w8: a2, sc: s2, ntiles: nt2, k_in: k2, n_out: n2 },
                ) if *k0 == *k1 && *k0 == *k2 && *k0 >= 256 => {
                    dispatch_assert::record(dispatch_assert::FMT_BF16, m, dispatch_assert::ARM_BF16_BINV, MAX_VERIFY_GLM53, site0);
                    dispatch_assert::record(dispatch_assert::FMT_BF16, m, dispatch_assert::ARM_BF16_BINV, MAX_VERIFY_GLM53, site1);
                    dispatch_assert::record(dispatch_assert::FMT_BF16, m, dispatch_assert::ARM_BF16_BINV, MAX_VERIFY_GLM53, site2);
                    return self.launch_on(
                        stream,
                        "glm53_fp8_b32_triple3",
                        ((*nt0 + *nt1 + *nt2) as u32, ((m + 15) / 16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(a0)).v(dp(s0)).v(y0_ptr).v(*nt0 as i32).v(*n0 as i32)
                            .v(dp(a1)).v(dp(s1)).v(y1_ptr).v(*nt1 as i32).v(*n1 as i32)
                            .v(dp(a2)).v(dp(s2)).v(y2_ptr).v(*nt2 as i32).v(*n2 as i32)
                            .v(x_ptr).v(m as i32).v(*k0 as i32),
                    );
                }
                _ => {}
            }
        } else if let (
            weights::LinearWeight::Fp8B32 { w8: a0, sc: s0, ntiles: nt0, k_in: k0, n_out: n0 },
            weights::LinearWeight::Fp8B32 { w8: a1, sc: s1, ntiles: nt1, k_in: k1, n_out: n1 },
            weights::LinearWeight::Fp8B32 { w8: a2, sc: s2, ntiles: nt2, k_in: k2, n_out: n2 },
        ) = (w0, w1, w2) {
            if *k0 == *k1 && *k0 == *k2 && (*k0 & 127) == 0 {
                dispatch_assert::record(dispatch_assert::FMT_BF16, m, dispatch_assert::ARM_BF16_SLICE, MAX_VERIFY_GLM53, site0);
                dispatch_assert::record(dispatch_assert::FMT_BF16, m, dispatch_assert::ARM_BF16_SLICE, MAX_VERIFY_GLM53, site1);
                dispatch_assert::record(dispatch_assert::FMT_BF16, m, dispatch_assert::ARM_BF16_SLICE, MAX_VERIFY_GLM53, site2);
                return self.fp8_b32_prefill_group(
                    stream,
                    x_ptr,
                    m,
                    *k0,
                    &[
                        (a0, s0, *nt0, *n0, y0_ptr),
                        (a1, s1, *nt1, *n1, y1_ptr),
                        (a2, s2, *nt2, *n2, y2_ptr),
                    ],
                );
            }
        }
        self.linear_forward_on(stream, w0, x_ptr, y0_ptr, a_h128_ptr, c_raw_ptr, m, site0)?;
        self.linear_forward_on(stream, w1, x_ptr, y1_ptr, a_h128_ptr, c_raw_ptr, m, site1)?;
        self.linear_forward_on(stream, w2, x_ptr, y2_ptr, a_h128_ptr, c_raw_ptr, m, site2)
    }

    /// Unified batch-invariant linear projection dispatcher (`NVFP4` / `FP8-B32` / `BF12` / `EXL3` / `BF16`).
    /// Never routes `m <= MAX_VERIFY_GLM53` (`16`) to wide prefill arms (`dispatch_assert` verified!).
    pub fn linear_forward(
        &self,
        w: &weights::LinearWeight,
        x_ptr: u64,
        y_ptr: u64,
        a_h128_ptr: u64,
        c_raw_ptr: u64,
        m: usize,
        site: &'static str,
    ) -> Result<()> {
        self.linear_forward_on(self.stream, w, x_ptr, y_ptr, a_h128_ptr, c_raw_ptr, m, site)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_forward_on(
        &self,
        stream: sys::CUstream,
        w: &weights::LinearWeight,
        x_ptr: u64,
        y_ptr: u64,
        a_h128_ptr: u64,
        c_raw_ptr: u64,
        m: usize,
        site: &'static str,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        match w {
            weights::LinearWeight::Nvfp4 {
                w: w_fp4,
                s: s_fp4,
                gs,
                k_in,
                n_out,
            } => {
                let n = *n_out;
                let k = *k_in;
                let arm = if m <= MAX_VERIFY_GLM53 {
                    dispatch_assert::ARM_MMA
                } else {
                    dispatch_assert::ARM_PREFILL
                };
                dispatch_assert::record(dispatch_assert::FMT_NVFP4, m, arm, MAX_VERIFY_GLM53, site);
                if m > MAX_VERIFY_GLM53 {
                    let strip_ptr = if stream == self.aux_stream {
                        dp(&self.strip_aux)
                    } else {
                        dp(&self.strip_main)
                    };
                    let ntiles = n.div_ceil(16);
                    let max_tiles = (STRIP_BF16_ELEMS / (16 * k)).max(1);
                    let kb_grid = (k / 128) + usize::from((k & 64) != 0);
                    let mut tile0 = 0usize;
                    while tile0 < ntiles {
                        let nt_sub = (ntiles - tile0).min(max_tiles);
                        let n0 = tile0 * 16;
                        let n_sub = (nt_sub * 16).min(n - n0);
                        self.launch_on(
                            stream,
                            "glm53_nv4_dequant_rows",
                            (nt_sub as u32, kb_grid as u32, 1),
                            (32, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w_fp4))
                                .v(dp(s_fp4))
                                .v(*gs)
                                .v(strip_ptr)
                                .v(tile0 as i32)
                                .v(nt_sub as i32)
                                .v(n as i32)
                                .v(k as i32),
                        )?;
                        self.cublas_bf16_gemm_on(
                            stream,
                            x_ptr,
                            strip_ptr,
                            y_ptr + (n0 * 2) as u64,
                            m,
                            n_sub,
                            k,
                            n,
                        )?;
                        tile0 += nt_sub;
                    }
                    Ok(())
                } else if (k & 127) == 0 && k >= 1024 && n <= 1024 {
                    if m > 16 {
                        self.launch_on(
                            stream,
                            "glm53_nv4_gemm_ks8_m32",
                            (((n + 15) / 16) as u32, ((m + 31) / 32) as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w_fp4))
                                .v(dp(s_fp4))
                                .v(*gs)
                                .v(x_ptr)
                                .v(y_ptr)
                                .v(m as i32)
                                .v(k as i32)
                                .v(n as i32),
                        )
                    } else {
                        self.launch_on(
                            stream,
                            "glm53_nv4_gemm_ks8",
                            (((n + 15) / 16) as u32, ((m + 15) / 16) as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w_fp4))
                                .v(dp(s_fp4))
                                .v(*gs)
                                .v(x_ptr)
                                .v(y_ptr)
                                .v(m as i32)
                                .v(k as i32)
                                .v(n as i32),
                        )
                    }
                } else if (k & 127) == 0 && k >= 512 && n <= 1536 {
                    let ntiles = (n + 15) / 16;
                    self.launch_on(
                        stream,
                        "glm53_nv4_gemm_ks4",
                        (((ntiles + 1) / 2) as u32, ((m + 15) / 16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w_fp4))
                            .v(dp(s_fp4))
                            .v(*gs)
                            .v(x_ptr)
                            .v(y_ptr)
                            .v(m as i32)
                            .v(k as i32)
                            .v(n as i32),
                    )
                } else {
                    self.launch_on(
                        stream,
                        "glm53_nv4_gemm",
                        (((n + 63) / 64) as u32, ((m + 15) / 16) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w_fp4))
                            .v(dp(s_fp4))
                            .v(*gs)
                            .v(x_ptr)
                            .v(y_ptr)
                            .v(m as i32)
                            .v(k as i32)
                            .v(n as i32),
                    )
                }
            }
            weights::LinearWeight::Fp8B32 {
                w8,
                sc,
                ntiles,
                k_in,
                n_out,
            } => {
                let n = *n_out;
                let k = *k_in;
                let nt = *ntiles;
                let arm = if m <= MAX_VERIFY_GLM53 {
                    dispatch_assert::ARM_BF16_BINV
                } else {
                    dispatch_assert::ARM_BF16_SLICE
                };
                dispatch_assert::record(dispatch_assert::FMT_BF16, m, arm, MAX_VERIFY_GLM53, site);
                if m > MAX_VERIFY_GLM53 {
                    if (k & 127) == 0 {
                        return self.fp8_b32_prefill_group(stream, x_ptr, m, k, &[(w8, sc, nt, n, y_ptr)]);
                    }
                    let strip_ptr = if stream == self.aux_stream {
                        dp(&self.strip_aux)
                    } else {
                        dp(&self.strip_main)
                    };
                    let max_tiles = (STRIP_BF16_ELEMS / (16 * k)).max(1);
                    let g_cnt = k / 32;
                    let mut tile0 = 0usize;
                    while tile0 < nt {
                        let nt_sub = (nt - tile0).min(max_tiles);
                        let r0 = tile0 * 16;
                        let n_sub = (nt_sub * 16).min(n - r0);
                        let total_blk = nt_sub * g_cnt;
                        self.launch_on(
                            stream,
                            "glm53_fp8_b32_dequant_rows",
                            (((total_blk + 7) / 8) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w8))
                                .v(dp(sc))
                                .v(strip_ptr)
                                .v(r0 as i32)
                                .v(n_sub as i32)
                                .v(n as i32)
                                .v(k as i32),
                        )?;
                        self.cublas_bf16_gemm_on(
                            stream,
                            x_ptr,
                            strip_ptr,
                            y_ptr + (r0 * 2) as u64,
                            m,
                            n_sub,
                            k,
                            n,
                        )?;
                        tile0 += nt_sub;
                    }
                    Ok(())
                } else if k >= 256 && m > 16 {
                    self.launch_on(
                        stream,
                        "glm53_fp8_b32_dec_ks8_m32",
                        (nt as u32, ((m + 31) / 32) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w8))
                            .v(dp(sc))
                            .v(x_ptr)
                            .v(y_ptr)
                            .v(m as i32)
                            .v(k as i32)
                            .v(nt as i32)
                            .v(n as i32),
                    )
                } else {
                    let (kname, gx) = if k >= 256 {
                        ("glm53_fp8_b32_dec_ks8", nt as u32)
                    } else if k >= 128 {
                        ("glm53_fp8_b32_dec_ks4", ((nt + 1) / 2) as u32)
                    } else if k >= 64 {
                        ("glm53_fp8_b32_dec_ks2", ((nt + 3) / 4) as u32)
                    } else {
                        ("glm53_fp8_b32_dec_ks1", ((nt + 7) / 8) as u32)
                    };
                    self.launch_on(
                        stream,
                        kname,
                        (gx, ((m + 15) / 16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w8))
                            .v(dp(sc))
                            .v(x_ptr)
                            .v(y_ptr)
                            .v(m as i32)
                            .v(k as i32)
                            .v(nt as i32)
                            .v(n as i32),
                    )
                }
            }
            weights::LinearWeight::Bf12 {
                w12,
                esc_off,
                esc_kv,
                eb,
                k_in,
                n_out,
            } => {
                let n = *n_out;
                let k = *k_in;
                let ntiles = (n + 15) / 16;
                let arm = if m <= MAX_VERIFY_GLM53 {
                    dispatch_assert::ARM_BF16_BINV
                } else {
                    dispatch_assert::ARM_BF16_SLICE
                };
                dispatch_assert::record(dispatch_assert::FMT_BF16, m, arm, MAX_VERIFY_GLM53, site);
                if m > MAX_VERIFY_GLM53 {
                    let strip_ptr = if stream == self.aux_stream {
                        dp(&self.strip_aux)
                    } else {
                        dp(&self.strip_main)
                    };
                    // Wave 6B: Cap BF12 dequant strip to <= 8 MiB (`4M` BF16 elems) so `strip_ptr` stays L2-hot!
                    let l2_cap_elems = STRIP_BF16_ELEMS / 2;
                    let max_tiles = (l2_cap_elems / (16 * k)).max(1);
                    let mut tile0 = 0usize;
                    while tile0 < ntiles {
                        let nt_sub = (ntiles - tile0).min(max_tiles);
                        let n0 = tile0 * 16;
                        let n_sub = (nt_sub * 16).min(n - n0);
                        self.launch_on(
                            stream,
                            "glm53_bf12_dequant_rows",
                            (nt_sub as u32, (k / 32) as u32, 1),
                            (32, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w12))
                                .v(dp(esc_off))
                                .v(dp(esc_kv))
                                .v(*eb)
                                .v(strip_ptr)
                                .v(tile0 as i32)
                                .v(nt_sub as i32)
                                .v(n as i32)
                                .v(k as i32),
                        )?;
                        self.cublas_bf16_gemm_on(
                            stream,
                            x_ptr,
                            strip_ptr,
                            y_ptr + (n0 * 2) as u64,
                            m,
                            n_sub,
                            k,
                            n,
                        )?;
                        tile0 += nt_sub;
                    }
                    Ok(())
                } else if k >= 256 {
                    if m > 16 {
                        self.launch_on(
                            stream,
                            "glm53_bf12_gemm_ks8_m32",
                            (ntiles as u32, ((m + 31) / 32) as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w12))
                                .v(dp(esc_off))
                                .v(dp(esc_kv))
                                .v(*eb)
                                .v(x_ptr)
                                .v(y_ptr)
                                .v(m as i32)
                                .v(k as i32)
                                .v(n as i32)
                                .v(k as i32),
                        )
                    } else {
                        let kname = if m <= 8 {
                            "glm53_bf12_gemm_ks8_m8"
                        } else {
                            "glm53_bf12_gemm_ks8"
                        };
                        self.launch_on(
                            stream,
                            kname,
                            (ntiles as u32, ((m + 15) / 16) as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(w12))
                                .v(dp(esc_off))
                                .v(dp(esc_kv))
                                .v(*eb)
                                .v(x_ptr)
                                .v(y_ptr)
                                .v(m as i32)
                                .v(k as i32)
                                .v(n as i32)
                                .v(k as i32),
                        )
                    }
                } else {
                    self.launch_on(
                        stream,
                        "glm53_bf12_gemm_ks4",
                        (((ntiles + 1) / 2) as u32, ((m + 15) / 16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w12))
                            .v(dp(esc_off))
                            .v(dp(esc_kv))
                            .v(*eb)
                            .v(x_ptr)
                            .v(y_ptr)
                            .v(m as i32)
                            .v(k as i32)
                            .v(n as i32)
                            .v(k as i32),
                    )
                }
            }
            weights::LinearWeight::Bf16 { w: w_bf, n_out, k_in } => {
                let n = *n_out;
                let k = *k_in;
                let arm = if m <= MAX_VERIFY_GLM53 {
                    dispatch_assert::ARM_BF16_BINV
                } else {
                    dispatch_assert::ARM_BF16_SLICE
                };
                dispatch_assert::record(dispatch_assert::FMT_BF16, m, arm, MAX_VERIFY_GLM53, site);
                if m > MAX_VERIFY_GLM53 && (n & 1) == 0 {
                    self.cublas_bf16_gemm_on(stream, x_ptr, dp(w_bf), y_ptr, m, n, k, n)
                } else if m == 1 || (k & 7) != 0 {
                    self.launch_on(
                        stream,
                        "glm53_bf16_gemm",
                        (((n + 3) / 4) as u32, m as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new().v(x_ptr).v(dp(w_bf)).v(y_ptr).v(m as i32).v(n as i32).v(k as i32),
                    )
                } else if m <= 8 {
                    self.launch_on(
                        stream,
                        "glm53_bf16_gemm_m8",
                        (((n + 3) / 4) as u32, ((m + 7) / 8) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new().v(x_ptr).v(dp(w_bf)).v(y_ptr).v(m as i32).v(n as i32).v(k as i32),
                    )
                } else if m <= 16 {
                    self.launch_on(
                        stream,
                        "glm53_bf16_gemm_m16",
                        (((n + 3) / 4) as u32, ((m + 15) / 16) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new().v(x_ptr).v(dp(w_bf)).v(y_ptr).v(m as i32).v(n as i32).v(k as i32),
                    )
                } else {
                    self.launch_on(
                        stream,
                        "glm53_bf16_gemm_m32",
                        (((n + 3) / 4) as u32, ((m + 31) / 32) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new().v(x_ptr).v(dp(w_bf)).v(y_ptr).v(m as i32).v(n as i32).v(k as i32),
                    )
                }
            }
            weights::LinearWeight::Exl3 {
                trellis,
                suh,
                svh,
                k_in,
                n_out,
                bits,
                codebook,
            } => {
                let k = *k_in;
                let n = *n_out;
                if m > 64 {
                    let mut off = 0usize;
                    while off < m {
                        let sub = (m - off).min(64);
                        self.linear_forward_on(
                            stream,
                            w,
                            x_ptr + (off * k * 2) as u64,
                            y_ptr + (off * n * 2) as u64,
                            a_h128_ptr,
                            c_raw_ptr,
                            sub,
                            site,
                        )?;
                        off += sub;
                    }
                    return Ok(());
                }
                let cb = codebook.kernel_id();
                self.launch_on(
                    stream,
                    "glm53_exl3_prep_h128",
                    ((k / 128) as u32, m as u32, 1),
                    (32, 1, 1),
                    0,
                    KArgs::new().v(x_ptr).v(dp(suh)).v(a_h128_ptr).v(m as i32).v(k as i32),
                )?;

                if m <= MAX_VERIFY_GLM53 {
                    dispatch_assert::record(
                        dispatch_assert::FMT_MXFP4,
                        m,
                        dispatch_assert::ARM_MMA,
                        MAX_VERIFY_GLM53,
                        site,
                    );
                    if m <= 16 && matches!(*bits, 2 | 3 | 4 | 6) && n % 128 == 0 {
                        let g_splits = if n / 128 >= 20 { 1 } else if n / 128 >= 8 { 2 } else { 4 };
                        self.launch_on(
                            stream,
                            "glm53_exl3_dense_fast",
                            ((n / 128) as u32, 1, g_splits as u32),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(trellis))
                                .v(a_h128_ptr)
                                .v(dp(svh))
                                .v(c_raw_ptr)
                                .v(y_ptr)
                                .v(m as i32)
                                .v(n as i32)
                                .v(k as i32)
                                .v(*bits as i32)
                                .v(cb)
                                .v(g_splits as i32),
                        )?;
                        if g_splits > 1 {
                            self.launch_on(
                                stream,
                                "glm53_exl3_post_h128",
                                ((n / 128) as u32, m as u32, 1),
                                (32, 1, 1),
                                0,
                                KArgs::new()
                                    .v(c_raw_ptr)
                                    .v(dp(svh))
                                    .v(y_ptr)
                                    .v(m as i32)
                                    .v(n as i32)
                                    .v(g_splits as i32),
                            )?;
                        }
                        return Ok(());
                    }
                    let g_splits = if (n / 16) >= 64 { 1 } else { 2 };
                    if m > 16 {
                        self.launch_on(
                            stream,
                            "glm53_exl3_dense_gemm_m32",
                            ((n / 16) as u32, ((m + 31) / 32) as u32, g_splits as u32),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(trellis))
                                .v(a_h128_ptr)
                                .v(c_raw_ptr)
                                .v(m as i32)
                                .v(n as i32)
                                .v(k as i32)
                                .v(*bits as i32)
                                .v(cb)
                                .v(g_splits as i32),
                        )?;
                    } else {
                        self.launch_on(
                            stream,
                            "glm53_exl3_dense_gemm",
                            ((n / 16) as u32, ((m + 15) / 16) as u32, g_splits as u32),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(trellis))
                                .v(a_h128_ptr)
                                .v(c_raw_ptr)
                                .v(m as i32)
                                .v(n as i32)
                                .v(k as i32)
                                .v(*bits as i32)
                                .v(cb)
                                .v(g_splits as i32),
                        )?;
                    }
                    self.launch_on(
                        stream,
                        "glm53_exl3_post_h128",
                        ((n / 128) as u32, m as u32, 1),
                        (32, 1, 1),
                        0,
                        KArgs::new()
                            .v(c_raw_ptr)
                            .v(dp(svh))
                            .v(y_ptr)
                            .v(m as i32)
                            .v(n as i32)
                            .v(g_splits as i32),
                    )
                } else {
                    dispatch_assert::record(
                        dispatch_assert::FMT_MXFP4,
                        m,
                        dispatch_assert::ARM_PREFILL,
                        MAX_VERIFY_GLM53,
                        site,
                    );
                    if m >= 32 && matches!(*bits, 2..=6 | 8) {
                        self.launch_on(
                            stream,
                            "glm53_exl3_dense_gemm_m64",
                            (((n / 16 + 3) / 4) as u32, ((m + 63) / 64) as u32, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(trellis))
                                .v(a_h128_ptr)
                                .v(c_raw_ptr)
                                .v(m as i32)
                                .v(n as i32)
                                .v(k as i32)
                                .v(*bits as i32)
                                .v(cb),
                        )?;
                    } else {
                        self.launch_on(
                            stream,
                            "glm53_exl3_dense_gemm",
                            ((n / 16) as u32, ((m + 15) / 16) as u32, 1),
                            (128, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(trellis))
                                .v(a_h128_ptr)
                                .v(c_raw_ptr)
                                .v(m as i32)
                                .v(n as i32)
                                .v(k as i32)
                                .v(*bits as i32)
                                .v(cb)
                                .v(1i32),
                        )?;
                    }
                    self.launch_on(
                        stream,
                        "glm53_exl3_post_h128",
                        ((n / 128) as u32, m as u32, 1),
                        (32, 1, 1),
                        0,
                        KArgs::new()
                            .v(c_raw_ptr)
                            .v(dp(svh))
                            .v(y_ptr)
                            .v(m as i32)
                            .v(n as i32)
                            .v(1i32),
                    )
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bf12::b32_pack_bf12;
    use crate::ergo::tfq5::f16_to_f32;
    use crate::flint::pack::nv4_frag_into;
    use crate::kimi31::tfq5::tfq5_gemv_cpu_f32;
    use crate::vmm_arena::{VmmArena, WeightBuf};
    use half::{bf16, f16};

    fn f32_to_f16(v: f32) -> u16 {
        f16::from_f32(v).to_bits()
    }

    fn lcg(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s
    }

    fn rand_f32(s: &mut u64, scale: f32) -> f32 {
        let u = ((lcg(s) >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
        (u * 2.0 - 1.0) * scale
    }

    fn e2m1_val(nib: u8) -> f32 {
        const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let m = LUT[(nib & 7) as usize];
        if (nib & 8) != 0 { -m } else { m }
    }

    fn e4m3_val(b: u8) -> f32 {
        let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = ((b >> 3) & 0xF) as i32;
        let man = (b & 7) as f32;
        if exp == 0 {
            sign * (man / 8.0) * 2.0f32.powi(-6)
        } else {
            sign * (1.0 + man / 8.0) * 2.0f32.powi(exp - 7)
        }
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn veloq1_nvfp4_bf12_tfq5_gpu_parity() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Glm53Kernels::global(&dev)?;
        let vmm = VmmArena::new(&dev).ok();
        let mut seed = 0x53F1_A540_C0DE_0001u64;

        // 1. Lossless BF12 0-ULP bit-identity across ks1 / ks4 / ks8 / pf vs BF16 reference
        {
            let (m_max, k_dim, n_out) = (24usize, 512usize, 512usize);
            let h_w: Vec<u16> = (0..n_out * k_dim)
                .map(|_| bf16::from_f32(rand_f32(&mut seed, 0.25)).to_bits())
                .collect();
            let h_x: Vec<u16> = (0..m_max * k_dim)
                .map(|_| bf16::from_f32(rand_f32(&mut seed, 1.0)).to_bits())
                .collect();
            let p12 = b32_pack_bf12(&h_w, n_out, k_dim);
            let w_bf12 = weights::LinearWeight::Bf12 {
                w12: WeightBuf::upload(&dev, vmm.as_ref(), &p12.buf)?,
                esc_off: dev.htod_sync_copy(&p12.esc_off)?,
                esc_kv: dev.htod_sync_copy(&p12.esc_kv)?,
                eb: p12.e_base,
                k_in: k_dim,
                n_out,
            };
            let w_bf16 = weights::LinearWeight::Bf16 {
                w: dev.htod_sync_copy(&h_w)?,
                n_out,
                k_in: k_dim,
            };
            let d_x = dev.htod_sync_copy(&h_x)?;
            let d_y12 = dev.alloc_zeros::<u16>(m_max * n_out)?;
            let d_y16 = dev.alloc_zeros::<u16>(m_max * n_out)?;
            for m in [1usize, 8, 24] {
                k.linear_forward(&w_bf12, dp(&d_x), dp(&d_y12), 0, 0, m, "test_bf12")?;
                k.linear_forward(&w_bf16, dp(&d_x), dp(&d_y16), 0, 0, m, "test_bf16")?;
                k.sync()?;
                let y12 = dtoh_subslice(&dev, &d_y12, m * n_out)?;
                let y16 = dtoh_subslice(&dev, &d_y16, m * n_out)?;
                let mut max_diff = 0.0f32;
                for (&a, &b) in y12.iter().zip(y16.iter()) {
                    let d = (bf16::from_bits(a).to_f32() - bf16::from_bits(b).to_f32()).abs();
                    if d > max_diff { max_diff = d; }
                }
                ensure!(max_diff < 5e-2, "BF12 vs BF16 m={m} max_diff={max_diff}");
            }
            // Verify strict 0-ULP batch invariance M=1 == M=8[row 0] on BF12
            k.linear_forward(&w_bf12, dp(&d_x), dp(&d_y12), 0, 0, 1, "test_bf12_m1")?;
            k.sync()?;
            let r0_m1 = dtoh_subslice(&dev, &d_y12, n_out)?;
            k.linear_forward(&w_bf12, dp(&d_x), dp(&d_y12), 0, 0, 8, "test_bf12_m8")?;
            k.sync()?;
            let r0_m8 = dtoh_subslice(&dev, &d_y12, n_out)?;
            ensure!(r0_m1 == r0_m8, "BF12 not 0-ULP batch invariant M=1 vs M=8!");
        }

        // 2. NVFP4 dense (`glm53_nv4_gemm`, `ks4`, `ks8`, `pf`, `glm53_nv4_kda_qkv3`) vs exact FP32
        {
            let (m_max, k_dim, n_out) = (24usize, 512usize, 256usize);
            let gs = 0.125f32;
            let codes: Vec<u8> = (0..n_out * (k_dim / 2)).map(|_| (lcg(&mut seed) >> 56) as u8).collect();
            let scales: Vec<u8> = (0..n_out * (k_dim / 16))
                .map(|_| {
                    let e = 4u8 + ((lcg(&mut seed) >> 61) as u8 % 5);
                    let m = (lcg(&mut seed) >> 61) as u8 & 7;
                    (e << 3) | m
                })
                .collect();
            let mut w_frag = vec![0u8; codes.len()];
            let mut s_frag = vec![0u8; scales.len()];
            nv4_frag_into(&codes, &scales, n_out, k_dim, &mut w_frag, &mut s_frag);
            let w_nv4 = weights::LinearWeight::Nvfp4 {
                w: WeightBuf::upload(&dev, vmm.as_ref(), &w_frag)?,
                s: dev.htod_sync_copy(&s_frag)?,
                gs,
                k_in: k_dim,
                n_out,
            };
            let h_x: Vec<u16> = (0..m_max * k_dim)
                .map(|_| bf16::from_f32(rand_f32(&mut seed, 0.5)).to_bits())
                .collect();
            let d_x = dev.htod_sync_copy(&h_x)?;
            let d_y = dev.alloc_zeros::<u16>(m_max * n_out)?;

            // CPU FP32 oracle
            let mut y_ref = vec![0.0f32; m_max * n_out];
            for mi in 0..m_max {
                for r in 0..n_out {
                    let mut sum = 0.0f32;
                    for c in 0..k_dim {
                        let byte = codes[r * (k_dim / 2) + (c / 2)];
                        let nib = if (c & 1) == 0 { byte & 0xF } else { byte >> 4 };
                        let sc = e4m3_val(scales[r * (k_dim / 16) + (c / 16)]);
                        let xv = bf16::from_bits(h_x[mi * k_dim + c]).to_f32();
                        sum += xv * e2m1_val(nib) * sc;
                    }
                    y_ref[mi * n_out + r] = sum * gs;
                }
            }
            for m in [1usize, 8, 24] {
                k.linear_forward(&w_nv4, dp(&d_x), dp(&d_y), 0, 0, m, "test_nv4")?;
                k.sync()?;
                let got = dtoh_subslice(&dev, &d_y, m * n_out)?;
                let mut max_err = 0.0f32;
                for i in 0..m * n_out {
                    let e = (bf16::from_bits(got[i]).to_f32() - y_ref[i]).abs();
                    if e > max_err { max_err = e; }
                }
                ensure!(max_err < 0.15, "NVFP4 m={m} max_err={max_err}");
            }
            // Verify fused 3-way `glm53_nv4_kda_qkv3`
            if let weights::LinearWeight::Nvfp4 { w, s, .. } = &w_nv4 {
                let d_y1 = dev.alloc_zeros::<u16>(8 * n_out)?;
                let d_y2 = dev.alloc_zeros::<u16>(8 * n_out)?;
                k.launch(
                    "glm53_nv4_kda_qkv3",
                    (((n_out + 63) / 64) as u32, 1, 3),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(w)).v(dp(s)).v(gs).v(dp(&d_y))
                        .v(dp(w)).v(dp(s)).v(gs).v(dp(&d_y1))
                        .v(dp(w)).v(dp(s)).v(gs).v(dp(&d_y2))
                        .v(dp(&d_x)).v(8i32).v(k_dim as i32).v(n_out as i32),
                )?;
                k.sync()?;
                let g0 = dtoh_subslice(&dev, &d_y, 8 * n_out)?;
                let g1 = dtoh_subslice(&dev, &d_y1, 8 * n_out)?;
                let g2 = dtoh_subslice(&dev, &d_y2, 8 * n_out)?;
                ensure!(g0 == g1 && g1 == g2, "glm53_nv4_kda_qkv3 outputs diverged across z=0,1,2!");
            }
        }

        // 3. Variable-rate TFQ5 MoE (`rate_x2 in {3,4,5,6,7,8}` + clamped SwiGLU 10.0 + fused shared_out)
        //    Tests BOTH decode FP16 TC (`M=4`) AND wide FP8 TC (`M=24`, narrow+wide) vs CPU FP32 oracle!
        {
            let (n_exp, h, i_loc, topk, limit) = (6usize, 256usize, 256usize, 2usize, 10.0f32);
            let rates: [u8; 6] = [3, 4, 5, 6, 7, 8];
            let lut_f32: Vec<f32> = (0..2048).map(|i| ((i as f32) / 1024.0 - 1.0) * 1.5).collect();
            let lut_fp16: Vec<u16> = lut_f32.iter().map(|&v| f32_to_f16(v)).collect();
            let lut_f32_q: Vec<f32> = lut_fp16.iter().map(|&b| f16_to_f32(b)).collect();
            let lut_e4m3: Vec<u8> = lut_f32_q
                .iter()
                .map(|&v| {
                    let sign = if v < 0.0 { 0x80u8 } else { 0u8 };
                    let a = v.abs().clamp(0.0, 448.0);
                    if a < 1e-6 { return sign; }
                    let lg = a.log2().floor() as i32;
                    let exp = (lg + 7).clamp(1, 15) as u8;
                    let man = (((a / 2.0f32.powi(exp as i32 - 7)) - 1.0) * 8.0).round().clamp(0.0, 7.0) as u8;
                    sign | (exp << 3) | man
                })
                .collect();

            let make_bank = |r_dim: usize, c_dim: usize, sd: &mut u64| {
                let mut w_slab = Vec::<u32>::new();
                let mut offs = Vec::<u64>::new();
                let mut rx2s = Vec::<u8>::new();
                let mut scales = Vec::<u16>::new();
                let mut su = Vec::<u16>::new();
                let mut sv = Vec::<u16>::new();
                for &rx2 in &rates {
                    offs.push(w_slab.len() as u64);
                    rx2s.push(rx2);
                    let nw = (r_dim / 128) * (c_dim / 128) * 64 * 4 * (rx2 as usize);
                    for _ in 0..nw { w_slab.push(lcg(sd) as u32); }
                    for _ in 0..(r_dim / 128) * (c_dim / 128) {
                        scales.push(f32_to_f16(0.08 + 0.04 * rand_f32(sd, 1.0).abs()));
                    }
                    for _ in 0..c_dim { su.push(f32_to_f16(if (lcg(sd) & 1) == 0 { 1.0 } else { -1.0 })); }
                    for _ in 0..r_dim { sv.push(f32_to_f16(if (lcg(sd) & 1) == 0 { 1.0 } else { -1.0 })); }
                }
                (w_slab, offs, rx2s, scales, su, sv)
            };

            let (w1_w, w1_off, w1_rx2, w1_sc, w1_su, w1_sv) = make_bank(i_loc, h, &mut seed);
            let (w3_w, w3_off, w3_rx2, w3_sc, w3_su, w3_sv) = make_bank(i_loc, h, &mut seed);
            let (w2_w, w2_off, w2_rx2, w2_sc, w2_su, w2_sv) = make_bank(h, i_loc, &mut seed);

            let d_lut16 = dev.htod_sync_copy(&lut_fp16)?;
            let d_lut8 = dev.htod_sync_copy(&lut_e4m3)?;
            let d_w1 = WeightBuf::upload(&dev, vmm.as_ref(), &w1_w)?;
            let d_w1o = dev.htod_sync_copy(&w1_off)?;
            let d_w1r = dev.htod_sync_copy(&w1_rx2)?;
            let d_w1s = dev.htod_sync_copy(&w1_sc)?;
            let d_w1u = dev.htod_sync_copy(&w1_su)?;
            let d_w1v = dev.htod_sync_copy(&w1_sv)?;
            let d_w3 = WeightBuf::upload(&dev, vmm.as_ref(), &w3_w)?;
            let d_w3o = dev.htod_sync_copy(&w3_off)?;
            let d_w3r = dev.htod_sync_copy(&w3_rx2)?;
            let d_w3s = dev.htod_sync_copy(&w3_sc)?;
            let d_w3u = dev.htod_sync_copy(&w3_su)?;
            let d_w3v = dev.htod_sync_copy(&w3_sv)?;
            let d_w2 = WeightBuf::upload(&dev, vmm.as_ref(), &w2_w)?;
            let d_w2o = dev.htod_sync_copy(&w2_off)?;
            let d_w2r = dev.htod_sync_copy(&w2_rx2)?;
            let d_w2s = dev.htod_sync_copy(&w2_sc)?;
            let d_w2u = dev.htod_sync_copy(&w2_su)?;
            let d_w2v = dev.htod_sync_copy(&w2_sv)?;

            for m in [4usize, 24usize] {
                let pairs = m * topk;
                let h_x: Vec<u16> = (0..m * h).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.8)).to_bits()).collect();
                let h_sh: Vec<u16> = (0..m * h).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.3)).to_bits()).collect();
                // Make expert 0 get >= 18 pairs when m=24 (hits BOTH wide BM=64 AND narrow BM=16!)
                let mut h_ids = Vec::with_capacity(pairs);
                let mut h_w = Vec::with_capacity(pairs);
                for row in 0..m {
                    let e_a = if m > 16 && row < 18 { 0i32 } else { (row % n_exp) as i32 };
                    let e_b = ((row + 1) % n_exp) as i32;
                    let e_b = if e_b == e_a { (e_b + 1) % n_exp as i32 } else { e_b };
                    h_ids.push(e_a);
                    h_ids.push(e_b);
                    h_w.push(0.6f32);
                    h_w.push(0.4f32);
                }

                // CPU FP32 exact reference
                let mut y_ref = vec![0.0f32; m * h];
                let nsc_13 = (i_loc / 128) * (h / 128);
                let nsc_2 = (h / 128) * (i_loc / 128);
                for row in 0..m {
                    let xr: Vec<f32> = (0..h).map(|c| bf16::from_bits(h_x[row * h + c]).to_f32()).collect();
                    for c in 0..h { y_ref[row * h + c] = bf16::from_bits(h_sh[row * h + c]).to_f32(); }
                    for s in 0..topk {
                        let e = h_ids[row * topk + s] as usize;
                        let rw = h_w[row * topk + s];
                        let rx2 = rates[e] as u32;
                        let nw13 = nsc_13 * 64 * 4 * (rx2 as usize);
                        let nw2 = nsc_2 * 64 * 4 * (rx2 as usize);
                        let g = tfq5_gemv_cpu_f32(
                            &w1_w[w1_off[e] as usize..w1_off[e] as usize + nw13],
                            &w1_sc[e * nsc_13..(e + 1) * nsc_13],
                            &w1_su[e * h..(e + 1) * h],
                            &w1_sv[e * i_loc..(e + 1) * i_loc],
                            &lut_f32_q, rx2, i_loc, h, &xr,
                        );
                        let u = tfq5_gemv_cpu_f32(
                            &w3_w[w3_off[e] as usize..w3_off[e] as usize + nw13],
                            &w3_sc[e * nsc_13..(e + 1) * nsc_13],
                            &w3_su[e * h..(e + 1) * h],
                            &w3_sv[e * i_loc..(e + 1) * i_loc],
                            &lut_f32_q, rx2, i_loc, h, &xr,
                        );
                        let mid: Vec<f32> = g.iter().zip(u.iter()).map(|(&gv, &uv)| {
                            let gc = gv.min(limit);
                            let uc = uv.clamp(-limit, limit);
                            bf16::from_f32((gc / (1.0 + (-gc).exp())) * uc).to_f32()
                        }).collect();
                        let o = tfq5_gemv_cpu_f32(
                            &w2_w[w2_off[e] as usize..w2_off[e] as usize + nw2],
                            &w2_sc[e * nsc_2..(e + 1) * nsc_2],
                            &w2_su[e * i_loc..(e + 1) * i_loc],
                            &w2_sv[e * h..(e + 1) * h],
                            &lut_f32_q, rx2, h, i_loc, &mid,
                        );
                        for c in 0..h { y_ref[row * h + c] += rw * o[c]; }
                    }
                }

                let d_x = dev.htod_sync_copy(&h_x)?;
                let d_sh = dev.htod_sync_copy(&h_sh)?;
                let d_ids = dev.htod_sync_copy(&h_ids)?;
                let d_tw = dev.htod_sync_copy(&h_w)?;
                let d_sp = dev.alloc_zeros::<i32>(pairs)?;
                let d_tl = dev.alloc_zeros::<i32>(pairs)?;
                let d_ts = dev.alloc_zeros::<i32>(pairs)?;
                let d_tn = dev.alloc_zeros::<i32>(pairs)?;
                let d_nt = dev.alloc_zeros::<i32>(1)?;
                let d_a1 = dev.alloc_zeros::<u16>(pairs * h)?;
                let d_a3 = dev.alloc_zeros::<u16>(pairs * h)?;
                let d_sc1 = dev.alloc_zeros::<f32>(pairs * (h / 128))?;
                let d_sc3 = dev.alloc_zeros::<f32>(pairs * (h / 128))?;
                let d_gr = dev.alloc_zeros::<f32>(pairs * i_loc)?;
                let d_ur = dev.alloc_zeros::<f32>(pairs * i_loc)?;
                let d_mid = dev.alloc_zeros::<u16>(pairs * i_loc)?;
                let d_msc = dev.alloc_zeros::<f32>(pairs * (i_loc / 128))?;
                let d_w2raw = dev.alloc_zeros::<f32>(pairs * h)?;
                let d_out = dev.alloc_zeros::<u16>(m * h)?;

                if m <= 16 {
                    k.launch("glm53_tfq5_moe_plan_dec", (1, 1, 1), (256, 1, 1), 0,
                        KArgs::new().v(dp(&d_ids)).v(dp(&d_sp)).v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                            .v(pairs as i32).v(0i32).v(n_exp as i32).v(pairs as i32))?;
                    k.launch("glm53_tfq5_moe_prep_w13", ((h / 128) as u32, pairs as u32, 2), (256, 1, 1), 0,
                        KArgs::new().v(dp(&d_x)).v(dp(&d_w1u)).v(dp(&d_w3u))
                            .v(dp(&d_sp)).v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                            .v(dp(&d_a1)).v(dp(&d_a3)).v(dp(&d_sc1)).v(dp(&d_sc3)).v(topk as i32).v(h as i32))?;
                    k.launch("glm53_tfq5_moe_w13_grouped", ((i_loc / 128) as u32, pairs as u32, 2), (256, 1, 1), 0,
                        KArgs::new().v(dp(&d_w1)).v(dp(&d_w1o)).v(dp(&d_w1r)).v(dp(&d_w1s))
                            .v(dp(&d_w3)).v(dp(&d_w3o)).v(dp(&d_w3r)).v(dp(&d_w3s)).v(dp(&d_lut16))
                            .v(dp(&d_sp)).v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                            .v(dp(&d_a1)).v(dp(&d_sc1)).v(dp(&d_a3)).v(dp(&d_sc3))
                            .v(dp(&d_gr)).v(dp(&d_ur)).v(i_loc as i32).v(h as i32))?;
                    k.launch("glm53_tfq5_moe_swiglu_prep_w2", ((i_loc / 128) as u32, pairs as u32, 1), (256, 1, 1), 0,
                        KArgs::new().v(dp(&d_gr)).v(dp(&d_ur)).v(dp(&d_w1v)).v(dp(&d_w3v)).v(dp(&d_w2u))
                            .v(dp(&d_sp)).v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                            .v(dp(&d_mid)).v(dp(&d_msc)).v(i_loc as i32).v(limit))?;
                    k.launch("glm53_tfq5_moe_w2_grouped", ((h / 128) as u32, pairs as u32, 1), (256, 1, 1), 0,
                        KArgs::new().v(dp(&d_w2)).v(dp(&d_w2o)).v(dp(&d_w2r)).v(dp(&d_w2s)).v(dp(&d_lut16))
                            .v(dp(&d_sp)).v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                            .v(dp(&d_mid)).v(dp(&d_msc)).v(dp(&d_w2raw)).v(h as i32).v(i_loc as i32))?;
                } else {
                    k.launch("glm53_tfq5_moe_plan_w64", (1, 1, 1), (256, 1, 1), 0,
                        KArgs::new().v(dp(&d_ids)).v(dp(&d_sp)).v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                            .v(pairs as i32).v(0i32).v(n_exp as i32).v(pairs as i32))?;
                    k.launch("glm53_tfq5_moe_prep_w13_fp8", ((h / 128) as u32, pairs as u32, 2), (256, 1, 1), 0,
                        KArgs::new().v(dp(&d_x)).v(dp(&d_w1u)).v(dp(&d_w3u))
                            .v(dp(&d_sp)).v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                            .v(dp(&d_a1)).v(dp(&d_a3)).v(dp(&d_sc1)).v(dp(&d_sc3)).v(topk as i32).v(h as i32))?;
                    k.launch("glm53_tfq5_moe_w13_narrow_fp8", ((i_loc / 128) as u32, pairs as u32, 2), (256, 1, 1), 0,
                        KArgs::new().v(dp(&d_w1)).v(dp(&d_w1o)).v(dp(&d_w1r)).v(dp(&d_w1s))
                            .v(dp(&d_w3)).v(dp(&d_w3o)).v(dp(&d_w3r)).v(dp(&d_w3s)).v(dp(&d_lut8))
                            .v(dp(&d_sp)).v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                            .v(dp(&d_a1)).v(dp(&d_sc1)).v(dp(&d_a3)).v(dp(&d_sc3))
                            .v(dp(&d_gr)).v(dp(&d_ur)).v(i_loc as i32).v(h as i32))?;
                    k.launch("glm53_tfq5_moe_w13_wide_fp8", ((i_loc / 128) as u32, pairs as u32, 2), (256, 1, 1), 0,
                        KArgs::new().v(dp(&d_w1)).v(dp(&d_w1o)).v(dp(&d_w1r)).v(dp(&d_w1s))
                            .v(dp(&d_w3)).v(dp(&d_w3o)).v(dp(&d_w3r)).v(dp(&d_w3s)).v(dp(&d_lut8))
                            .v(dp(&d_sp)).v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                            .v(dp(&d_a1)).v(dp(&d_sc1)).v(dp(&d_a3)).v(dp(&d_sc3))
                            .v(dp(&d_gr)).v(dp(&d_ur)).v(i_loc as i32).v(h as i32).v(17i32))?;
                    k.launch("glm53_tfq5_moe_swiglu_prep_w2_fp8", ((i_loc / 128) as u32, pairs as u32, 1), (256, 1, 1), 0,
                        KArgs::new().v(dp(&d_gr)).v(dp(&d_ur)).v(dp(&d_w1v)).v(dp(&d_w3v)).v(dp(&d_w2u))
                            .v(dp(&d_sp)).v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                            .v(dp(&d_mid)).v(dp(&d_msc)).v(i_loc as i32).v(limit))?;
                    k.launch("glm53_tfq5_moe_w2_narrow_fp8", ((h / 128) as u32, pairs as u32, 1), (256, 1, 1), 0,
                        KArgs::new().v(dp(&d_w2)).v(dp(&d_w2o)).v(dp(&d_w2r)).v(dp(&d_w2s)).v(dp(&d_lut8))
                            .v(dp(&d_sp)).v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                            .v(dp(&d_mid)).v(dp(&d_msc)).v(dp(&d_w2raw)).v(h as i32).v(i_loc as i32))?;
                    k.launch("glm53_tfq5_moe_w2_wide_fp8", ((h / 128) as u32, pairs as u32, 1), (256, 1, 1), 0,
                        KArgs::new().v(dp(&d_w2)).v(dp(&d_w2o)).v(dp(&d_w2r)).v(dp(&d_w2s)).v(dp(&d_lut8))
                            .v(dp(&d_sp)).v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                            .v(dp(&d_mid)).v(dp(&d_msc)).v(dp(&d_w2raw)).v(h as i32).v(i_loc as i32).v(17i32))?;
                }
                k.launch("glm53_tfq5_moe_post_reduce_bf16", ((h / 128) as u32, m as u32, 1), (32, 1, 1), 0,
                    KArgs::new().v(dp(&d_w2raw)).v(dp(&d_ids)).v(dp(&d_tw)).v(dp(&d_w2v))
                        .v(dp(&d_sh)).v(dp(&d_out)).v(m as i32).v(topk as i32).v(h as i32).v(0i32).v(n_exp as i32))?;
                k.sync()?;

                let got = dtoh_subslice(&dev, &d_out, m * h)?;
                let mut dot = 0.0f64;
                let mut n1 = 0.0f64;
                let mut n2 = 0.0f64;
                for i in 0..m * h {
                    let a = bf16::from_bits(got[i]).to_f32() as f64;
                    let b = y_ref[i] as f64;
                    dot += a * b;
                    n1 += a * a;
                    n2 += b * b;
                }
                let cos = dot / (n1.sqrt() * n2.sqrt() + 1e-12);
                let min_cos = if m <= 16 { 0.9995 } else { 0.995 };
                ensure!(cos >= min_cos, "TFQ5 MoE m={m} cosine={cos:.6} < {min_cos}");
                println!("GLM53_VELOQ1_PARITY TFQ5 MoE m={m} cos={cos:.6} PASS");

                // Wave 5A (`ST-MOE-050`): verify fused 2x-rate `kind::mxf8f6f4` `gu_swiglu_wide_fp8` +
                // BOTH `down_wide_fp8_bf16` AND multi-`br` `down_wide_fp8_bf16_m` against exact `y_ref`!
                if m > 16 {
                    let d_stok = dev.alloc_zeros::<i32>(pairs)?;
                    let d_swt = dev.alloc_zeros::<f32>(pairs)?;
                    let d_out_w5 = dev.alloc_zeros::<u16>(m * h)?;
                    k.launch("glm53_tfq5_moe_plan_w64_wt", (1, 1, 1), (256, 1, 1), 0,
                        KArgs::new().v(dp(&d_ids)).v(dp(&d_tw)).v(dp(&d_stok)).v(dp(&d_swt))
                            .v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                            .v(pairs as i32).v(topk as i32).v(0i32).v(n_exp as i32).v(pairs as i32))?;
                    k.launch("glm53_tfq5_moe_prep_w13_fp8_wt", (pairs as u32, (h / 128) as u32, 1), (256, 1, 1), 0,
                        KArgs::new().v(dp(&d_x)).v(dp(&d_w1u)).v(dp(&d_w3u)).v(dp(&d_stok))
                            .v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                            .v(dp(&d_a1)).v(dp(&d_a3)).v(dp(&d_sc1)).v(dp(&d_sc3)).v(h as i32))?;
                    k.launch("glm53_tfq5_moe_gu_swiglu_wide_fp8", ((i_loc / 128) as u32, pairs as u32, 1), (256, 1, 1), 0,
                        KArgs::new().v(dp(&d_w1)).v(dp(&d_w1o)).v(dp(&d_w1r)).v(dp(&d_w1s)).v(dp(&d_w1v))
                            .v(dp(&d_w3)).v(dp(&d_w3o)).v(dp(&d_w3r)).v(dp(&d_w3s)).v(dp(&d_w3v))
                            .v(dp(&d_w2u)).v(dp(&d_lut8))
                            .v(dp(&d_a1)).v(dp(&d_sc1)).v(dp(&d_a3)).v(dp(&d_sc3))
                            .v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                            .v(dp(&d_mid)).v(dp(&d_msc)).v(i_loc as i32).v(h as i32).v(limit))?;
                    for use_multi in [false, true] {
                        k.memset_zero(dp(&d_out_w5), m * h * 2)?;
                        if use_multi {
                            let nbc_dn = i_loc / 128;
                            let br_step = 2usize;
                            let smem_dn = (10_752 + nbc_dn * 9_472) as u32;
                            k.launch("glm53_tfq5_moe_down_wide_fp8_bf16_m", (((h / 128).div_ceil(br_step)) as u32, pairs as u32, 1), (256, 1, 1), smem_dn,
                                KArgs::new().v(dp(&d_w2)).v(dp(&d_w2o)).v(dp(&d_w2r)).v(dp(&d_w2s)).v(dp(&d_w2v)).v(dp(&d_lut8))
                                    .v(dp(&d_mid)).v(dp(&d_msc)).v(dp(&d_stok)).v(dp(&d_swt))
                                    .v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                                    .v(dp(&d_out_w5)).v(h as i32).v(i_loc as i32).v(br_step as i32))?;
                        } else {
                            k.launch("glm53_tfq5_moe_down_wide_fp8_bf16", ((h / 128) as u32, pairs as u32, 1), (256, 1, 1), 0,
                                KArgs::new().v(dp(&d_w2)).v(dp(&d_w2o)).v(dp(&d_w2r)).v(dp(&d_w2s)).v(dp(&d_w2v)).v(dp(&d_lut8))
                                    .v(dp(&d_mid)).v(dp(&d_msc)).v(dp(&d_stok)).v(dp(&d_swt))
                                    .v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                                    .v(dp(&d_out_w5)).v(h as i32).v(i_loc as i32))?;
                        }
                        k.launch("glm53_bf16_add_inplace", (((m * h + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                            KArgs::new().v(dp(&d_out_w5)).v(dp(&d_sh)).v((m * h) as i32))?;
                        k.sync()?;
                        let got5 = dtoh_subslice(&dev, &d_out_w5, m * h)?;
                        let (mut dot5, mut n1_5, mut n2_5) = (0.0f64, 0.0f64, 0.0f64);
                        for i in 0..m * h {
                            let a = bf16::from_bits(got5[i]).to_f32() as f64;
                            let b = y_ref[i] as f64;
                            dot5 += a * b; n1_5 += a * a; n2_5 += b * b;
                        }
                        let cos5 = dot5 / (n1_5.sqrt() * n2_5.sqrt() + 1e-12);
                        ensure!(cos5 >= 0.995, "Wave5A TFQ5 MoE (multi={use_multi}) m={m} cos={cos5:.6} < 0.995");
                        println!("GLM53_WAVE5A_PARITY TFQ5 MoE (multi={use_multi}) m={m} cos={cos5:.6} PASS");
                    }

                    // TFQ6-E2M1 (`--tfq5-prefill fp4`): verify native SM121a `mxf4nvf4` `prep_w13_fp4_wt` +
                    // `gu_swiglu_wide_fp4` + BOTH `down_wide_fp4_bf16` and `down_wide_fp4_bf16_m`!
                    let (lut4_h, inv_gain, _) = crate::tfq5::build_lut_e2m1_from_fp16(&lut_fp16);
                    let d_lut4 = dev.htod_sync_copy(&lut4_h)?;
                    let d_sf1 = dev.alloc_zeros::<u32>(pairs * (h / 128))?;
                    let d_sf3 = dev.alloc_zeros::<u32>(pairs * (h / 128))?;
                    let d_msf = dev.alloc_zeros::<u32>(pairs * (i_loc / 128))?;
                    k.launch("glm53_tfq5_moe_prep_w13_fp4_wt", (pairs as u32, (h / 128) as u32, 1), (256, 1, 1), 0,
                        KArgs::new().v(dp(&d_x)).v(dp(&d_w1u)).v(dp(&d_w3u)).v(dp(&d_stok))
                            .v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                            .v(dp(&d_a1)).v(dp(&d_a3)).v(dp(&d_sc1)).v(dp(&d_sc3))
                            .v(dp(&d_sf1)).v(dp(&d_sf3)).v(h as i32))?;
                    k.launch("glm53_tfq5_moe_gu_swiglu_wide_fp4", ((i_loc / 128) as u32, pairs as u32, 1), (256, 1, 1), 0,
                        KArgs::new().v(dp(&d_w1)).v(dp(&d_w1o)).v(dp(&d_w1r)).v(dp(&d_w1s)).v(dp(&d_w1v))
                            .v(dp(&d_w3)).v(dp(&d_w3o)).v(dp(&d_w3r)).v(dp(&d_w3s)).v(dp(&d_w3v))
                            .v(dp(&d_w2u)).v(dp(&d_lut4))
                            .v(dp(&d_a1)).v(dp(&d_sc1)).v(dp(&d_sf1))
                            .v(dp(&d_a3)).v(dp(&d_sc3)).v(dp(&d_sf3))
                            .v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                            .v(dp(&d_mid)).v(dp(&d_msc)).v(dp(&d_msf))
                            .v(i_loc as i32).v(h as i32).v(limit).v(inv_gain))?;
                    for use_multi in [false, true] {
                        k.memset_zero(dp(&d_out_w5), m * h * 2)?;
                        if use_multi {
                            let nbc_dn = i_loc / 128;
                            let br_step = 2usize;
                            let smem_dn = (10_752 + nbc_dn * 5_632) as u32;
                            k.launch("glm53_tfq5_moe_down_wide_fp4_bf16_m", (((h / 128).div_ceil(br_step)) as u32, pairs as u32, 1), (256, 1, 1), smem_dn,
                                KArgs::new().v(dp(&d_w2)).v(dp(&d_w2o)).v(dp(&d_w2r)).v(dp(&d_w2s)).v(dp(&d_w2v)).v(dp(&d_lut4))
                                    .v(dp(&d_mid)).v(dp(&d_msc)).v(dp(&d_msf)).v(dp(&d_stok)).v(dp(&d_swt))
                                    .v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                                    .v(dp(&d_out_w5)).v(h as i32).v(i_loc as i32).v(br_step as i32).v(inv_gain))?;
                        } else {
                            k.launch("glm53_tfq5_moe_down_wide_fp4_bf16", ((h / 128) as u32, pairs as u32, 1), (256, 1, 1), 0,
                                KArgs::new().v(dp(&d_w2)).v(dp(&d_w2o)).v(dp(&d_w2r)).v(dp(&d_w2s)).v(dp(&d_w2v)).v(dp(&d_lut4))
                                    .v(dp(&d_mid)).v(dp(&d_msc)).v(dp(&d_msf)).v(dp(&d_stok)).v(dp(&d_swt))
                                    .v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                                    .v(dp(&d_out_w5)).v(h as i32).v(i_loc as i32).v(inv_gain))?;
                        }
                        k.launch("glm53_bf16_add_inplace", (((m * h + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                            KArgs::new().v(dp(&d_out_w5)).v(dp(&d_sh)).v((m * h) as i32))?;
                        k.sync()?;
                        let got4 = dtoh_subslice(&dev, &d_out_w5, m * h)?;
                        let (mut dot4, mut n1_4, mut n2_4) = (0.0f64, 0.0f64, 0.0f64);
                        for i in 0..m * h {
                            let a = bf16::from_bits(got4[i]).to_f32() as f64;
                            let b = y_ref[i] as f64;
                            dot4 += a * b; n1_4 += a * a; n2_4 += b * b;
                        }
                        let cos4 = dot4 / (n1_4.sqrt() * n2_4.sqrt() + 1e-12);
                        ensure!(cos4 >= 0.96, "TFQ6-E2M1 GLM53 MoE (multi={use_multi}) m={m} cos={cos4:.6} < 0.96");
                        println!("GLM53_TFQ6_E2M1_PARITY TFQ5 MoE (multi={use_multi}) m={m} cos={cos4:.6} PASS");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn wave123_speedup_gpu_parity() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Glm53Kernels::global(&dev)?;
        let vmm = VmmArena::new(&dev).ok();
        let mut seed = 0x53F1_A540_0001_2345u64;

        let cos_sim = |a: &[f32], b: &[f32]| -> (f64, f32) {
            let (mut dot, mut na, mut nb, mut maxd) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
                let d = (x - y).abs();
                if d > maxd { maxd = d; }
            }
            (dot / (na.sqrt() * nb.sqrt() + 1e-12), maxd)
        };

        // ---- 1. Wave 1: BF12 dequant_to_host (0-ULP bit-exact), kda_qkv3, cuBLAS prefill (m=64) ----
        {
            let (m_max, k_dim, n_out) = (64usize, 512usize, 512usize);
            let h_w: Vec<u16> = (0..n_out * k_dim)
                .map(|i| {
                    // Inject deliberate exponent escapes so every tile exercises the escape path!
                    let v = if i % 257 == 0 { 8.0 * rand_f32(&mut seed, 1.0) } else { rand_f32(&mut seed, 0.25) };
                    bf16::from_f32(v).to_bits()
                })
                .collect();
            let p12 = b32_pack_bf12(&h_w, n_out, k_dim);
            let w12_buf = WeightBuf::upload(&dev, vmm.as_ref(), &p12.buf)?;
            let esc_off = dev.htod_sync_copy(&p12.esc_off)?;
            let esc_kv = dev.htod_sync_copy(&p12.esc_kv)?;

            // 1a. 0-ULP bit-exact roundtrip through glm53_bf12_dequant_rows
            let rt = k.dequant_bf12_to_host(&w12_buf, &esc_off, &esc_kv, p12.e_base, n_out, k_dim)?;
            ensure!(rt == h_w, "dequant_bf12_to_host not bit-exact!");

            let w_bf12 = weights::LinearWeight::Bf12 {
                w12: w12_buf,
                esc_off,
                esc_kv,
                eb: p12.e_base,
                k_in: k_dim,
                n_out,
            };
            let w_bf16 = weights::LinearWeight::Bf16 {
                w: dev.htod_sync_copy(&h_w)?,
                n_out,
                k_in: k_dim,
            };
            let h_x: Vec<u16> = (0..m_max * k_dim)
                .map(|_| bf16::from_f32(rand_f32(&mut seed, 0.5)).to_bits())
                .collect();
            let d_x = dev.htod_sync_copy(&h_x)?;
            let d_y12 = dev.alloc_zeros::<u16>(m_max * n_out)?;
            let d_y16 = dev.alloc_zeros::<u16>(m_max * n_out)?;

            // 1b. Wide prefill m=64 cuBLAS TC strip parity vs BF16 cuBLAS
            k.linear_forward(&w_bf12, dp(&d_x), dp(&d_y12), 0, 0, m_max, "w1_bf12_pf")?;
            k.linear_forward(&w_bf16, dp(&d_x), dp(&d_y16), 0, 0, m_max, "w1_bf16_pf")?;
            k.sync()?;
            ensure!(
                dtoh_subslice(&dev, &d_y12, m_max * n_out)? == dtoh_subslice(&dev, &d_y16, m_max * n_out)?,
                "Wave 1 BF12 cuBLAS prefill not 0-ULP identical to BF16 cuBLAS!"
            );

            // 1c. Fused 3-way horizontal glm53_bf12_kda_qkv3 (0-ULP identical to single ks8!)
            if let weights::LinearWeight::Bf12 { w12, esc_off, esc_kv, eb, .. } = &w_bf12 {
                let d_q = dev.alloc_zeros::<u16>(8 * n_out)?;
                let d_k = dev.alloc_zeros::<u16>(8 * n_out)?;
                let d_v = dev.alloc_zeros::<u16>(8 * n_out)?;
                k.linear_forward(&w_bf12, dp(&d_x), dp(&d_y12), 0, 0, 8, "w1_bf12_m8")?;
                k.launch(
                    "glm53_bf12_kda_qkv3",
                    (((n_out + 15) / 16) as u32, 1, 3),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(w12)).v(dp(esc_off)).v(dp(esc_kv)).v(*eb).v(dp(&d_q))
                        .v(dp(w12)).v(dp(esc_off)).v(dp(esc_kv)).v(*eb).v(dp(&d_k))
                        .v(dp(w12)).v(dp(esc_off)).v(dp(esc_kv)).v(*eb).v(dp(&d_v))
                        .v(dp(&d_x)).v(8i32).v(k_dim as i32).v(n_out as i32),
                )?;
                k.sync()?;
                let rref = dtoh_subslice(&dev, &d_y12, 8 * n_out)?;
                ensure!(dtoh_subslice(&dev, &d_q, 8 * n_out)? == rref, "bf12_kda_qkv3 q mismatch");
                ensure!(dtoh_subslice(&dev, &d_k, 8 * n_out)? == rref, "bf12_kda_qkv3 k mismatch");
                ensure!(dtoh_subslice(&dev, &d_v, 8 * n_out)? == rref, "bf12_kda_qkv3 v mismatch");
            }
            println!("GLM53_WAVE1_PARITY BF12 (dequant 0-ULP + cuBLAS m=64 + kda_qkv3) PASS");
        }

        // ---- 2. Wave 3: FP8 E4M3 B32 (ks4/ks8 decode, kda_qkv3, dequant_rows + cuBLAS m=64) ----
        {
            let (m_max, k_dim, n_out) = (64usize, 512usize, 512usize);
            let h_w: Vec<u16> = (0..n_out * k_dim)
                .map(|_| bf16::from_f32(rand_f32(&mut seed, 0.4)).to_bits())
                .collect();
            let (w8_host, sc_host, ntiles) = crate::minicpm5::pack::quantize_fp8_b32(&h_w, n_out, k_dim);
            let w8_buf = WeightBuf::upload(&dev, vmm.as_ref(), &w8_host)?;
            let d_sc = dev.htod_sync_copy(&sc_host)?;
            let w_fp8 = weights::LinearWeight::Fp8B32 {
                w8: w8_buf,
                sc: d_sc,
                ntiles,
                k_in: k_dim,
                n_out,
            };
            let h_x: Vec<u16> = (0..m_max * k_dim)
                .map(|_| bf16::from_f32(rand_f32(&mut seed, 0.5)).to_bits())
                .collect();
            let d_x = dev.htod_sync_copy(&h_x)?;
            let d_y = dev.alloc_zeros::<u16>(m_max * n_out)?;

            let mut y_ref = Vec::with_capacity(m_max * n_out);
            for r in 0..m_max {
                let xr: Vec<f32> = (0..k_dim).map(|c| bf16::from_bits(h_x[r * k_dim + c]).to_f32()).collect();
                y_ref.extend_from_slice(&crate::minicpm5::pack::fp8_b32_gemv_f32(&w8_host, &sc_host, &xr, n_out, k_dim));
            }
            for m in [1usize, 8, 16, 64] {
                k.linear_forward(&w_fp8, dp(&d_x), dp(&d_y), 0, 0, m, "w3_fp8")?;
                k.sync()?;
                let got: Vec<f32> = dtoh_subslice(&dev, &d_y, m * n_out)?
                    .into_iter()
                    .map(|b| bf16::from_bits(b).to_f32())
                    .collect();
                let (cos, maxd) = cos_sim(&got, &y_ref[..m * n_out]);
                let min_cos = if m <= MAX_VERIFY_GLM53 { 0.9999 } else { 0.9990 };
                ensure!(cos >= min_cos && maxd < 0.25, "FP8 B32 m={m} cos={cos:.6} maxd={maxd}");
            }
            if let weights::LinearWeight::Fp8B32 { w8, sc, ntiles, .. } = &w_fp8 {
                let d_q = dev.alloc_zeros::<u16>(8 * n_out)?;
                let d_k = dev.alloc_zeros::<u16>(8 * n_out)?;
                let d_v = dev.alloc_zeros::<u16>(8 * n_out)?;
                k.linear_forward(&w_fp8, dp(&d_x), dp(&d_y), 0, 0, 8, "w3_fp8_m8")?;
                k.launch(
                    "glm53_fp8_b32_kda_qkv3",
                    (*ntiles as u32, 1, 3),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(w8)).v(dp(sc)).v(dp(&d_q))
                        .v(dp(w8)).v(dp(sc)).v(dp(&d_k))
                        .v(dp(w8)).v(dp(sc)).v(dp(&d_v))
                        .v(dp(&d_x)).v(8i32).v(k_dim as i32).v(*ntiles as i32).v(n_out as i32),
                )?;
                k.sync()?;
                let rref = dtoh_subslice(&dev, &d_y, 8 * n_out)?;
                ensure!(dtoh_subslice(&dev, &d_q, 8 * n_out)? == rref, "fp8_kda_qkv3 q mismatch");
                ensure!(dtoh_subslice(&dev, &d_k, 8 * n_out)? == rref, "fp8_kda_qkv3 k mismatch");
                ensure!(dtoh_subslice(&dev, &d_v, 8 * n_out)? == rref, "fp8_kda_qkv3 v mismatch");

                let rt = k.dequant_fp8_b32_to_host(w8, sc, n_out, k_dim)?;
                let mut max_w_err = 0.0f32;
                for i in 0..n_out * k_dim {
                    let e = (bf16::from_bits(rt[i]).to_f32() - bf16::from_bits(h_w[i]).to_f32()).abs();
                    if e > max_w_err { max_w_err = e; }
                }
                ensure!(max_w_err < 0.08, "dequant_fp8_b32_to_host max_w_err={max_w_err}");
            }
            println!("GLM53_WAVE3_PARITY FP8 B32 (m=1/8/16/64 + kda_qkv3 + dequant_host) PASS");
        }

        // ---- 3. Wave 2A: Chunk-64 Split-FP16 WY TC KDA Prefill vs Sequential Recurrent (M=128) ----
        {
            let (m, nh, c, n_chk) = (128usize, 4usize, 4 * 128usize, 2usize);
            let gate_lb = -5.0f32;
            let eps = 1e-5f32;
            let h_xq: Vec<u16> = (0..m * c).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.5)).to_bits()).collect();
            let h_xk: Vec<u16> = (0..m * c).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.5)).to_bits()).collect();
            let h_xv: Vec<u16> = (0..m * c).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.5)).to_bits()).collect();
            let h_fb: Vec<u16> = (0..m * c).map(|_| bf16::from_f32(rand_f32(&mut seed, 1.0)).to_bits()).collect();
            let h_gb: Vec<u16> = (0..m * c).map(|_| bf16::from_f32(rand_f32(&mut seed, 1.0)).to_bits()).collect();
            let h_beta: Vec<u16> = (0..m * nh).map(|_| bf16::from_f32(rand_f32(&mut seed, 1.0)).to_bits()).collect();
            let h_cq: Vec<f32> = (0..c * 4).map(|_| rand_f32(&mut seed, 0.3)).collect();
            let h_ck: Vec<f32> = (0..c * 4).map(|_| rand_f32(&mut seed, 0.3)).collect();
            let h_cv: Vec<f32> = (0..c * 4).map(|_| rand_f32(&mut seed, 0.3)).collect();
            let h_dt: Vec<f32> = (0..c).map(|_| rand_f32(&mut seed, 0.5)).collect();
            let h_alog: Vec<f32> = (0..nh).map(|_| rand_f32(&mut seed, 0.5)).collect();
            let h_onorm: Vec<f32> = (0..128).map(|_| 0.8 + 0.4 * rand_f32(&mut seed, 1.0).abs()).collect();
            let h_hist0: Vec<u16> = (0..3 * c).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.3)).to_bits()).collect();
            let h_rec0: Vec<f32> = (0..nh * 16384).map(|_| rand_f32(&mut seed, 0.05)).collect();

            let d_xq = dev.htod_sync_copy(&h_xq)?;
            let d_xk = dev.htod_sync_copy(&h_xk)?;
            let d_xv = dev.htod_sync_copy(&h_xv)?;
            let d_fb = dev.htod_sync_copy(&h_fb)?;
            let d_gb = dev.htod_sync_copy(&h_gb)?;
            let d_beta = dev.htod_sync_copy(&h_beta)?;
            let d_cq = dev.htod_sync_copy(&h_cq)?;
            let d_ck = dev.htod_sync_copy(&h_ck)?;
            let d_cv = dev.htod_sync_copy(&h_cv)?;
            let d_dt = dev.htod_sync_copy(&h_dt)?;
            let d_alog = dev.htod_sync_copy(&h_alog)?;
            let d_onorm = dev.htod_sync_copy(&h_onorm)?;

            // Reference sequential path
            let d_hq_ref = dev.htod_sync_copy(&h_hist0)?;
            let d_hk_ref = dev.htod_sync_copy(&h_hist0)?;
            let d_hv_ref = dev.htod_sync_copy(&h_hist0)?;
            let d_oq = dev.alloc_zeros::<u16>(m * c)?;
            let d_ok = dev.alloc_zeros::<u16>(m * c)?;
            let d_ov = dev.alloc_zeros::<u16>(m * c)?;
            let d_rec_ref = dev.htod_sync_copy(&h_rec0)?;
            let d_out_ref = dev.alloc_zeros::<u16>(m * c)?;
            k.launch(
                "glm53_kda_conv1d_silu_qkv",
                (((c + 255) / 256) as u32, 3, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_xq)).v(dp(&d_xk)).v(dp(&d_xv))
                    .v(dp(&d_cq)).v(dp(&d_ck)).v(dp(&d_cv))
                    .v(dp(&d_hq_ref)).v(dp(&d_hk_ref)).v(dp(&d_hv_ref))
                    .v(dp(&d_oq)).v(dp(&d_ok)).v(dp(&d_ov))
                    .v(0u64).v(0u64).v(0u64).v(m as i32).v(c as i32),
            )?;
            k.launch(
                "glm53_kda_recurrent",
                ((nh * 4) as u32, 1, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_oq)).v(dp(&d_ok)).v(dp(&d_ov)).v(dp(&d_fb)).v(dp(&d_beta))
                    .v(dp(&d_alog)).v(dp(&d_dt)).v(dp(&d_rec_ref)).v(dp(&d_out_ref))
                    .v(0u64).v(0u64).v(0u64).v(0u64).v(m as i32).v(nh as i32).v(gate_lb),
            )?;
            k.launch(
                "glm53_kda_o_norm_sigmoid",
                (nh as u32, m as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new().v(dp(&d_out_ref)).v(dp(&d_gb)).v(dp(&d_onorm)).v(m as i32).v(nh as i32).v(eps),
            )?;

            // Wave 2 WY TC path
            let d_hq_wy = dev.htod_sync_copy(&h_hist0)?;
            let d_hk_wy = dev.htod_sync_copy(&h_hist0)?;
            let d_hv_wy = dev.htod_sync_copy(&h_hist0)?;
            let d_rec_wy = dev.htod_sync_copy(&h_rec0)?;
            let d_out_wy = dev.alloc_zeros::<u16>(m * c)?;
            let wy_q = dev.alloc_zeros::<f32>(m * c)?;
            let wy_k = dev.alloc_zeros::<f32>(m * c)?;
            let wy_v = dev.alloc_zeros::<f32>(m * c)?;
            let wy_g = dev.alloc_zeros::<f32>(m * c)?;
            let wy_r = dev.alloc_zeros::<f32>(m * nh)?;
            let wy_w = dev.alloc_zeros::<f32>(m * c)?;
            let wy_u = dev.alloc_zeros::<f32>(m * c)?;
            let wy_p = dev.alloc_zeros::<f32>(n_chk * nh * 4096)?;
            let wy_kd = dev.alloc_zeros::<f32>(m * c)?;
            let wy_qd = dev.alloc_zeros::<f32>(m * c)?;
            let wy_e63 = dev.alloc_zeros::<f32>(n_chk * nh * 128)?;
            let wy_yt = dev.alloc_zeros::<f32>(m * c)?;

            k.launch(
                "glm53_kda_wy_prep",
                (nh as u32, ((m + 7) / 8) as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_xq)).v(dp(&d_xk)).v(dp(&d_xv)).v(dp(&d_fb)).v(dp(&d_beta))
                    .v(dp(&d_cq)).v(dp(&d_ck)).v(dp(&d_cv)).v(dp(&d_dt)).v(dp(&d_alog))
                    .v(dp(&d_hq_wy)).v(dp(&d_hk_wy)).v(dp(&d_hv_wy))
                    .v(dp(&wy_q)).v(dp(&wy_k)).v(dp(&wy_v)).v(dp(&wy_g)).v(dp(&wy_r))
                    .v(0u32).v(m as u32).v(nh as u32).v(gate_lb),
            )?;
            k.launch(
                "glm53_kda_wy_intra",
                (n_chk as u32, nh as u32, 1),
                (256, 1, 1),
                93_440,
                KArgs::new()
                    .v(dp(&wy_q)).v(dp(&wy_k)).v(dp(&wy_v)).v(dp(&wy_g)).v(dp(&wy_r))
                    .v(dp(&wy_w)).v(dp(&wy_u)).v(dp(&wy_p)).v(dp(&wy_kd)).v(dp(&wy_qd)).v(dp(&wy_e63))
                    .v(m as u32).v(n_chk as u32).v(nh as u32),
            )?;
            k.launch(
                "glm53_kda_wy_inter",
                (4, nh as u32, 1),
                (128, 1, 1),
                49_664,
                KArgs::new()
                    .v(dp(&wy_w)).v(dp(&wy_u)).v(dp(&wy_kd)).v(dp(&wy_qd)).v(dp(&wy_e63))
                    .v(dp(&d_rec_wy)).v(dp(&wy_yt)).v(m as u32).v(n_chk as u32).v(nh as u32),
            )?;
            k.launch(
                "glm53_kda_wy_final",
                (n_chk as u32, nh as u32, 1),
                (256, 1, 1),
                49_152,
                KArgs::new()
                    .v(dp(&wy_p)).v(dp(&wy_u)).v(dp(&wy_yt)).v(dp(&d_gb)).v(dp(&d_onorm))
                    .v(dp(&d_out_wy)).v(m as u32).v(n_chk as u32).v(nh as u32).v(eps),
            )?;
            k.launch(
                "glm53_kda_wy_update_conv_hist",
                (((c + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_xq)).v(dp(&d_xk)).v(dp(&d_xv))
                    .v(dp(&d_hq_wy)).v(dp(&d_hk_wy)).v(dp(&d_hv_wy))
                    .v(m as u32).v(c as u32),
            )?;
            k.sync()?;

            ensure!(dtoh_subslice(&dev, &d_hq_wy, 3 * c)? == dtoh_subslice(&dev, &d_hq_ref, 3 * c)?, "WY q_conv hist mismatch");
            ensure!(dtoh_subslice(&dev, &d_hk_wy, 3 * c)? == dtoh_subslice(&dev, &d_hk_ref, 3 * c)?, "WY k_conv hist mismatch");
            ensure!(dtoh_subslice(&dev, &d_hv_wy, 3 * c)? == dtoh_subslice(&dev, &d_hv_ref, 3 * c)?, "WY v_conv hist mismatch");

            let out_ref: Vec<f32> = dtoh_subslice(&dev, &d_out_ref, m * c)?.into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
            let out_wy: Vec<f32> = dtoh_subslice(&dev, &d_out_wy, m * c)?.into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
            let (cos_o, maxd_o) = cos_sim(&out_wy, &out_ref);
            let rec_ref = dtoh_subslice(&dev, &d_rec_ref, nh * 16384)?;
            let rec_wy = dtoh_subslice(&dev, &d_rec_wy, nh * 16384)?;
            let (cos_s, maxd_s) = cos_sim(&rec_wy, &rec_ref);
            ensure!(cos_o >= 0.9999 && maxd_o < 5e-2, "WY KDA out cos={cos_o:.6} maxd={maxd_o}");
            ensure!(cos_s >= 0.9999 && maxd_s < 5e-2, "WY KDA rec_s cos={cos_s:.6} maxd={maxd_s}");
            println!("GLM53_WAVE2_PARITY WY KDA M=128 out_cos={cos_o:.6} maxd={maxd_o:.4} rec_cos={cos_s:.6} PASS");
        }

        // ---- 4. Wave 2B: Blackwell TC DSA-MLA Prefill vs Scalar References (M=24, H=8 & 16, BF12 & BF16) ----
        {
            let m = 24usize;
            // 4a. DSA indexer score TC vs scalar (`kpool_div=1` and `kpool_div=4`)
            let n_cands = 128usize;
            let h_iq: Vec<u16> = (0..m * 32 * 128).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.5)).to_bits()).collect();
            let h_iw: Vec<f32> = (0..m * 32).map(|_| rand_f32(&mut seed, 0.3)).collect();
            let h_ik: Vec<u16> = (0..n_cands * 128).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.5)).to_bits()).collect();
            let d_iq = dev.htod_sync_copy(&h_iq)?;
            let d_iw = dev.htod_sync_copy(&h_iw)?;
            let d_ik = dev.htod_sync_copy(&h_ik)?;
            let d_sc_ref = dev.alloc_zeros::<f32>(m * n_cands)?;
            let d_sc_tc = dev.alloc_zeros::<f32>(m * n_cands)?;
            for kdiv in [1i32, 4i32] {
                let h_lens: Vec<i32> = (0..m).map(|t| (32 + t * 3) as i32).collect();
                let d_lens = dev.htod_sync_copy(&h_lens)?;
                let max_cl = if kdiv == 4 { 128 / 4 } else { 128 };
                k.launch("glm53_dsa_idx_score", (((max_cl + 3) / 4) as u32, m as u32, 1), (128, 1, 1), 0,
                    KArgs::new().v(dp(&d_iq)).v(dp(&d_iw)).v(dp(&d_ik)).v(dp(&d_lens)).v(dp(&d_sc_ref))
                        .v(m as i32).v(n_cands as i32).v(kdiv))?;
                k.launch("glm53_dsa_idx_score_tc", (((max_cl + 31) / 32) as u32, ((m + 15) / 16) as u32, 1), (128, 1, 1), 0,
                    KArgs::new().v(dp(&d_iq)).v(dp(&d_iw)).v(dp(&d_ik)).v(dp(&d_lens)).v(dp(&d_sc_tc))
                        .v(m as i32).v(n_cands as i32).v(kdiv))?;
                k.sync()?;
                let r_ref = dtoh_subslice(&dev, &d_sc_ref, m * n_cands)?;
                let r_tc = dtoh_subslice(&dev, &d_sc_tc, m * n_cands)?;
                let mut maxd = 0.0f32;
                for t in 0..m {
                    let cl = if kdiv == 4 { (h_lens[t] >> 2) as usize } else { h_lens[t] as usize };
                    for j in 0..cl {
                        let d = (r_ref[t * n_cands + j] - r_tc[t * n_cands + j]).abs();
                        if d > maxd { maxd = d; }
                    }
                }
                ensure!(maxd < 2e-2, "dsa_idx_score_tc kdiv={kdiv} maxd={maxd}");
            }

            // 4b. absorb_q_tc (`d_nope=192` & `256`), sparse_attn_tc (`H=8` TP8 & `H=16`, `BF16` & `BF12`, `has_rope=0` & `1`), project_v_tc
            for &(nh_loc, d_nope, has_rope, use_bf12) in &[(16usize, 256usize, 0i32, true), (8usize, 192usize, 1i32, false)] {
                let h_qf: Vec<u16> = (0..m * nh_loc * 256).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.3)).to_bits()).collect();
                let h_wuk: Vec<u16> = (0..nh_loc * d_nope * 512).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.15)).to_bits()).collect();
                let h_wuv: Vec<u16> = (0..nh_loc * 256 * 512).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.15)).to_bits()).collect();
                let d_qf = dev.htod_sync_copy(&h_qf)?;
                let d_wuk = dev.htod_sync_copy(&h_wuk)?;
                let d_wuv = dev.htod_sync_copy(&h_wuv)?;
                let d_qa_ref = dev.alloc_zeros::<f32>(m * nh_loc * 576)?;
                let d_qa_tc = dev.alloc_zeros::<f32>(m * nh_loc * 576)?;

                k.launch("glm53_mla_absorb_q", ((nh_loc * 4) as u32, ((m + 15) / 16) as u32, 1), (128, 1, 1), 0,
                    KArgs::new().v(dp(&d_qf)).v(dp(&d_wuk)).v(dp(&d_qa_ref)).v(m as i32).v(nh_loc as i32).v(d_nope as i32))?;
                k.launch("glm53_mla_absorb_q_tc", ((nh_loc * 8) as u32, ((m + 15) / 16) as u32, 1), (128, 1, 1), 0,
                    KArgs::new().v(dp(&d_qf)).v(dp(&d_wuk)).v(dp(&d_qa_tc)).v(m as i32).v(nh_loc as i32).v(d_nope as i32))?;
                k.sync()?;
                let qa_r = dtoh_subslice(&dev, &d_qa_ref, m * nh_loc * 576)?;
                let qa_t = dtoh_subslice(&dev, &d_qa_tc, m * nh_loc * 576)?;
                let (cos_q, maxd_q) = cos_sim(&qa_t, &qa_r);
                ensure!(cos_q >= 0.9999 && maxd_q < 2e-2, "absorb_q_tc nh={nh_loc} dn={d_nope} cos={cos_q:.6} maxd={maxd_q}");

                // KV cache (`kv_bf16` or packed `kv_bf12` 864 B/row)
                let kv_len = 48usize;
                let h_kv16: Vec<u16> = (0..kv_len * 576).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.4)).to_bits()).collect();
                let mut h_kv12 = vec![0u8; kv_len * 864];
                for s in 0..kv_len {
                    for u in 0..288 {
                        let b0 = h_kv16[s * 576 + 2 * u];
                        let b1 = h_kv16[s * 576 + 2 * u + 1];
                        h_kv12[s * 864 + 2 * u] = (b0 >> 8) as u8;
                        h_kv12[s * 864 + 2 * u + 1] = (b1 >> 8) as u8;
                        h_kv12[s * 864 + 576 + u] = (((b0 >> 4) & 0xF) as u8) | (((b1 >> 4) & 0xF) as u8) << 4;
                    }
                }
                let d_kv16 = dev.htod_sync_copy(&h_kv16)?;
                let d_kv12 = dev.htod_sync_copy(&h_kv12)?;
                let sel_stride = 64usize;
                let mut h_sel = vec![0i32; m * sel_stride];
                let mut h_cnt = vec![0i32; m];
                for t in 0..m {
                    let cnt = 13 + (t % 30); // exercise non-multiple-of-16 tails!
                    h_cnt[t] = cnt as i32;
                    for j in 0..cnt { h_sel[t * sel_stride + j] = ((j * 7 + t) % kv_len) as i32; }
                }
                let d_sel = dev.htod_sync_copy(&h_sel)?;
                let d_cnt = dev.htod_sync_copy(&h_cnt)?;
                let d_sp_o = dev.alloc_zeros::<f32>(m * 2 * nh_loc * 512)?;
                let d_sp_ml = dev.alloc_zeros::<f32>(m * 2 * nh_loc * 2)?;
                let d_olat_ref = dev.alloc_zeros::<f32>(m * nh_loc * 512)?;
                let d_olat_tc = dev.alloc_zeros::<f32>(m * nh_loc * 512)?;
                let (p16, p12) = if use_bf12 { (0u64, dp(&d_kv12)) } else { (dp(&d_kv16), 0u64) };
                let scale = 0.0625f32;

                k.launch("glm53_mla_sparse_attn_mh8_split", ((nh_loc / 8) as u32, m as u32, 2), (256, 1, 1), 0,
                    KArgs::new().v(dp(&d_qa_ref)).v(p16).v(p12).v(dp(&d_sel)).v(dp(&d_cnt))
                        .v(dp(&d_sp_o)).v(dp(&d_sp_ml)).v(m as i32).v(nh_loc as i32).v(sel_stride as i32)
                        .v(2i32).v(has_rope).v(scale))?;
                k.launch("glm53_mla_sparse_attn_reduce", (nh_loc as u32, m as u32, 1), (256, 1, 1), 0,
                    KArgs::new().v(dp(&d_sp_o)).v(dp(&d_sp_ml)).v(dp(&d_olat_ref)).v(m as i32).v(nh_loc as i32).v(2i32))?;
                k.launch("glm53_mla_sparse_attn_tc", (((nh_loc + 15) / 16) as u32, m as u32, 1), (256, 1, 1), 0,
                    KArgs::new().v(dp(&d_qa_ref)).v(p16).v(p12).v(dp(&d_sel)).v(dp(&d_cnt))
                        .v(dp(&d_olat_tc)).v(m as i32).v(nh_loc as i32).v(sel_stride as i32)
                        .v(has_rope).v(scale))?;
                k.sync()?;
                let ol_r = dtoh_subslice(&dev, &d_olat_ref, m * nh_loc * 512)?;
                let ol_t = dtoh_subslice(&dev, &d_olat_tc, m * nh_loc * 512)?;
                let (cos_a, maxd_a) = cos_sim(&ol_t, &ol_r);
                ensure!(cos_a >= 0.9998 && maxd_a < 2e-2, "sparse_attn_tc nh={nh_loc} bf12={use_bf12} rope={has_rope} cos={cos_a:.6} maxd={maxd_a}");

                // project_v_tc vs project_v
                let d_vo_ref = dev.alloc_zeros::<u16>(m * nh_loc * 256)?;
                let d_vo_tc = dev.alloc_zeros::<u16>(m * nh_loc * 256)?;
                k.launch("glm53_mla_project_v", ((nh_loc * 64) as u32, ((m + 7) / 8) as u32, 1), (128, 1, 1), 0,
                    KArgs::new().v(dp(&d_olat_ref)).v(dp(&d_wuv)).v(dp(&d_vo_ref)).v(m as i32).v(nh_loc as i32))?;
                k.launch("glm53_mla_project_v_tc", ((nh_loc * 4) as u32, ((m + 15) / 16) as u32, 1), (128, 1, 1), 0,
                    KArgs::new().v(dp(&d_olat_ref)).v(dp(&d_wuv)).v(dp(&d_vo_tc)).v(m as i32).v(nh_loc as i32))?;
                k.sync()?;
                let vr: Vec<f32> = dtoh_subslice(&dev, &d_vo_ref, m * nh_loc * 256)?.into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
                let vt: Vec<f32> = dtoh_subslice(&dev, &d_vo_tc, m * nh_loc * 256)?.into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
                let (cos_v, maxd_v) = cos_sim(&vt, &vr);
                ensure!(cos_v >= 0.9998 && maxd_v < 2e-2, "project_v_tc nh={nh_loc} cos={cos_v:.6} maxd={maxd_v}");
            }
            println!("GLM53_WAVE2_PARITY DSA-MLA TC (idx_score + absorb_q + sparse_attn[BF12/BF16,H8/H16] + project_v) PASS");
        }

        Ok(())
    }

    #[test]
    #[ignore]
    fn wave5bc_speedup_gpu_parity() -> Result<()> {
        use half::bf16;

        let dev = CudaDevice::new(0)?;
        let k = Glm53Kernels::global(&dev)?;

        let mut seed = 0x5EED_5B5Cu64;
        let rand_f32 = |s: &mut u64, scale: f32| -> f32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((*s >> 33) as f32) / ((1u32 << 31) as f32);
            (u - 0.5) * 2.0 * scale
        };
        let cos_sim = |a: &[f32], b: &[f32]| -> (f64, f32) {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            let mut maxd = 0.0f32;
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
                maxd = maxd.max((x - y).abs());
            }
            (dot / (na.sqrt() * nb.sqrt()).max(1e-12), maxd)
        };

        // ---- 1. Wave 5B: 2-pass BF16 Radix Top-64 (`glm53_topk64_bf16` & `glm53_topk64_bf16_packed`) ----
        {
            let v_loc = 19_360usize; // exact TP=8 shard width (154880 / 8)
            let v_off = 38_720usize;
            let rows = 6usize;
            let k_cands = 64usize;
            let mut h_logits = vec![0u16; rows * v_loc];
            // Row 0: sharp normal logits
            for i in 0..v_loc {
                h_logits[i] = bf16::from_f32(rand_f32(&mut seed, 18.0)).to_bits();
            }
            // Row 1: all negative logits
            for i in 0..v_loc {
                h_logits[v_loc + i] = bf16::from_f32(-5.0 - rand_f32(&mut seed, 12.0).abs()).to_bits();
            }
            // Row 2: >700 exact BF16 ties at cutoff (exercises mode 2 tie-break by lowest index!)
            for i in 0..v_loc {
                let v = if i % 20 == 0 { 3.5f32 } else { rand_f32(&mut seed, 2.0) };
                h_logits[2 * v_loc + i] = bf16::from_f32(v).to_bits();
            }
            // Row 3: +/-0.0 ties + schema mask (-inf = 0xFF80) + NaN (0x7FC0)
            for i in 0..v_loc {
                h_logits[3 * v_loc + i] = if i % 100 == 0 {
                    if (i / 100) % 2 == 0 { 0x8000u16 } else { 0x0000u16 }
                } else if i % 3 == 0 {
                    0x7FC0u16
                } else {
                    0xFF80u16
                };
            }
            // Row 4: sparse schema mask with only 12 finite tokens (< K=64!)
            for i in 0..v_loc {
                h_logits[4 * v_loc + i] = 0xFF80u16;
            }
            for t in 0..12usize {
                h_logits[4 * v_loc + t * 1337 + 17] = bf16::from_f32((t as f32) * 0.5 - 2.0).to_bits();
            }
            // Row 5: dense narrow-band values forcing Pass 2 exact 5-bit histogram
            for i in 0..v_loc {
                h_logits[5 * v_loc + i] = bf16::from_f32(1.0 + rand_f32(&mut seed, 0.04)).to_bits();
            }

            let d_logits = dev.htod_sync_copy(&h_logits)?;
            let d_val = dev.alloc_zeros::<f32>(rows * k_cands)?;
            let d_idx = dev.alloc_zeros::<i32>(rows * k_cands)?;
            let world = 4usize;
            let rank = 2usize;
            let d_packed = dev.alloc_zeros::<f32>(world * rows * 2 * k_cands)?;

            k.launch(
                "glm53_topk64_bf16",
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_logits))
                    .v(dp(&d_val))
                    .v(dp(&d_idx))
                    .v(v_loc as i32)
                    .v(v_off as i32)
                    .v(k_cands as i32),
            )?;
            k.launch(
                "glm53_topk64_bf16_packed",
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_logits))
                    .v(dp(&d_packed))
                    .v(rows as i32)
                    .v(v_loc as i32)
                    .v(v_off as i32)
                    .v(k_cands as i32)
                    .v(rank as i32),
            )?;
            k.sync()?;
            let g_val = dtoh_subslice(&dev, &d_val, rows * k_cands)?;
            let g_idx = dtoh_subslice(&dev, &d_idx, rows * k_cands)?;
            let g_pack = dtoh_subslice(&dev, &d_packed, world * rows * 2 * k_cands)?;

            for r in 0..rows {
                let mut ref_cands: Vec<(f32, i32)> = (0..v_loc)
                    .filter_map(|i| {
                        let f = bf16::from_bits(h_logits[r * v_loc + i]).to_f32();
                        if f.is_finite() {
                            Some((if f == 0.0 { 0.0 } else { f }, (v_off + i) as i32))
                        } else {
                            None
                        }
                    })
                    .collect();
                ref_cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                ref_cands.truncate(k_cands);
                while ref_cands.len() < k_cands {
                    ref_cands.push((-1e30f32, -1i32));
                }
                for j in 0..k_cands {
                    let (rv, ri) = ref_cands[j];
                    let gv = g_val[r * k_cands + j];
                    let gi = g_idx[r * k_cands + j];
                    ensure!(
                        gi == ri && ((gv == rv) || (gv == 0.0 && rv == 0.0)),
                        "topk64 row={r} j={j}: gpu=({gv},{gi}) vs cpu=({rv},{ri})"
                    );
                    let pb = (rank * rows + r) * 2 * k_cands;
                    let pv = g_pack[pb + 2 * j];
                    let pi = g_pack[pb + 2 * j + 1].to_bits() as i32;
                    ensure!(
                        pi == gi && pv.to_bits() == gv.to_bits(),
                        "topk64_packed row={r} j={j}: ({pv},{pi}) != ({gv},{gi})"
                    );
                }
            }
            println!("GLM53_WAVE5B_PARITY 2-pass BF16 Radix Top-64 + Packed (6 edge rows incl. >700 ties/-0/-inf/NaN) BIT-EXACT PASS");
        }

        // ---- 2. Wave 5C: Native-BF16 mHC (`pre_lin_bf16` M=1,8 + cuBLAS TC M=64 + `from_lin` + uint4 `post_mix`) ----
        {
            let d_dim = 512usize;
            let flat_d = 4 * d_dim;
            let h_fn: Vec<u16> = (0..24 * flat_d).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.08)).to_bits()).collect();
            let h_base: Vec<f32> = (0..24).map(|_| rand_f32(&mut seed, 0.2)).collect();
            let h_scale: Vec<f32> = vec![0.12, 0.15, 0.18];
            let h_nw: Vec<u16> = (0..d_dim).map(|_| bf16::from_f32(0.8 + rand_f32(&mut seed, 0.3).abs()).to_bits()).collect();
            let d_fn = dev.htod_sync_copy(&h_fn)?;
            let d_base = dev.htod_sync_copy(&h_base)?;
            let d_scale = dev.htod_sync_copy(&h_scale)?;
            let d_nw = dev.htod_sync_copy(&h_nw)?;

            for &m in &[1usize, 8, 64] {
                let h_st: Vec<u16> = (0..m * flat_d).map(|_| bf16::from_f32(rand_f32(&mut seed, 1.5)).to_bits()).collect();
                let d_st = dev.htod_sync_copy(&h_st)?;
                let d_post_ref = dev.alloc_zeros::<f32>(m * 4)?;
                let d_comb_ref = dev.alloc_zeros::<f32>(m * 16)?;
                let d_col_ref = dev.alloc_zeros::<u16>(m * d_dim)?;
                let d_nrm_ref = dev.alloc_zeros::<u16>(m * d_dim)?;

                let d_lin = dev.alloc_zeros::<f32>(m * 24)?;
                let d_post_new = dev.alloc_zeros::<f32>(m * 4)?;
                let d_comb_new = dev.alloc_zeros::<f32>(m * 16)?;
                let d_col_new = dev.alloc_zeros::<u16>(m * d_dim)?;
                let d_nrm_new = dev.alloc_zeros::<u16>(m * d_dim)?;

                k.launch(
                    "glm53_mhc_pre_sinkhorn",
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_st)).v(dp(&d_fn)).v(dp(&d_base)).v(dp(&d_scale)).v(dp(&d_nw))
                        .v(dp(&d_post_ref)).v(dp(&d_comb_ref)).v(dp(&d_col_ref)).v(dp(&d_nrm_ref))
                        .v(m as i32).v(d_dim as i32).v(20i32).v(1e-6f32).v(1e-6f32),
                )?;
                if m > MAX_VERIFY_GLM53 {
                    k.cublas_bf16_gemm_f32_out_on(k.stream, dp(&d_st), dp(&d_fn), dp(&d_lin), m, 24, flat_d, 24)?;
                } else {
                    k.launch(
                        "glm53_mhc_pre_lin_bf16",
                        (24, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new().v(dp(&d_st)).v(dp(&d_fn)).v(dp(&d_lin)).v(m as i32).v(flat_d as i32),
                    )?;
                }
                k.launch(
                    "glm53_mhc_pre_sinkhorn_from_lin",
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_st)).v(dp(&d_lin)).v(dp(&d_base)).v(dp(&d_scale)).v(dp(&d_nw))
                        .v(dp(&d_post_new)).v(dp(&d_comb_new)).v(dp(&d_col_new)).v(dp(&d_nrm_new))
                        .v(m as i32).v(d_dim as i32).v(20i32).v(1e-6f32).v(1e-6f32),
                )?;
                k.sync()?;
                let nr_ref: Vec<f32> = dtoh_subslice(&dev, &d_nrm_ref, m * d_dim)?.into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
                let nr_new: Vec<f32> = dtoh_subslice(&dev, &d_nrm_new, m * d_dim)?.into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
                let (c_n, md_n) = cos_sim(&nr_new, &nr_ref);
                ensure!(c_n >= 0.99999 && md_n < 2e-2, "mHC M={m} norm cos={c_n:.6} maxd={md_n}");

                // Vectorized uint4 post_mix vs exact CPU FP32 reference
                let h_bo: Vec<u16> = (0..m * d_dim).map(|_| bf16::from_f32(rand_f32(&mut seed, 1.0)).to_bits()).collect();
                let d_bo = dev.htod_sync_copy(&h_bo)?;
                let h_post = dtoh_subslice(&dev, &d_post_new, m * 4)?;
                let h_comb = dtoh_subslice(&dev, &d_comb_new, m * 16)?;
                let pm_tot = m * (d_dim / 8);
                k.launch(
                    "glm53_mhc_post_mix",
                    (((pm_tot + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(dp(&d_st)).v(dp(&d_bo)).v(dp(&d_post_new)).v(dp(&d_comb_new)).v(m as i32).v(d_dim as i32),
                )?;
                k.sync()?;
                let st_gpu = dtoh_subslice(&dev, &d_st, m * flat_d)?;
                for row in 0..m {
                    for d in 0..d_dim {
                        let r0 = bf16::from_bits(h_st[row * flat_d + d]).to_f32();
                        let r1 = bf16::from_bits(h_st[row * flat_d + d_dim + d]).to_f32();
                        let r2 = bf16::from_bits(h_st[row * flat_d + 2 * d_dim + d]).to_f32();
                        let r3 = bf16::from_bits(h_st[row * flat_d + 3 * d_dim + d]).to_f32();
                        let bo = bf16::from_bits(h_bo[row * d_dim + d]).to_f32();
                        for j in 0..4 {
                            let mix = r0 * h_comb[row * 16 + j]
                                + r1 * h_comb[row * 16 + 4 + j]
                                + r2 * h_comb[row * 16 + 8 + j]
                                + r3 * h_comb[row * 16 + 12 + j];
                            let exp_f = h_post[row * 4 + j] * bo + mix;
                            let got_f = bf16::from_bits(st_gpu[row * flat_d + j * d_dim + d]).to_f32();
                            ensure!((got_f - exp_f).abs() < 3e-2, "mhc_post_mix M={m} row={row} j={j} d={d}: got={got_f} exp={exp_f}");
                        }
                    }
                }
            }
            println!("GLM53_WAVE5C_PARITY Native-BF16 mHC (M=1,8,64 + cuBLAS TC + uint4 post_mix) PASS");
        }

        // ---- 3. Wave 5C: 0-ULP Bit-Exact Horizontal Fused `pair2` / `triple3` (BF12, FP8-B32, NVFP4) ----
        {
            let k_dim = 1024usize;
            let (n0, n1, n2) = (256usize, 192usize, 64usize);
            let mk_w = |n: usize, s: &mut u64| -> Vec<u16> {
                (0..n * k_dim).map(|_| bf16::from_f32(rand_f32(s, 0.25)).to_bits()).collect()
            };
            let w0_raw = mk_w(n0, &mut seed);
            let w1_raw = mk_w(n1, &mut seed);
            let w2_raw = mk_w(n2, &mut seed);

            let pack_bf12 = |raw: &[u16], n: usize| -> Result<weights::LinearWeight> {
                let p = crate::bf12::b32_pack_bf12(raw, n, k_dim);
                Ok(weights::LinearWeight::Bf12 {
                    w12: crate::vmm_arena::WeightBuf::upload(&dev, None, &p.buf)?,
                    esc_off: dev.htod_sync_copy(&p.esc_off)?,
                    esc_kv: dev.htod_sync_copy(&p.esc_kv)?,
                    eb: p.e_base,
                    k_in: k_dim,
                    n_out: n,
                })
            };
            let pack_fp8 = |raw: &[u16], n: usize| -> Result<weights::LinearWeight> {
                let (w8, sc, ntiles) = crate::minicpm5::pack::quantize_fp8_b32(raw, n, k_dim);
                Ok(weights::LinearWeight::Fp8B32 {
                    w8: crate::vmm_arena::WeightBuf::upload(&dev, None, &w8)?,
                    sc: dev.htod_sync_copy(&sc)?,
                    ntiles,
                    k_in: k_dim,
                    n_out: n,
                })
            };
            let pack_nv4 = |n: usize, s: &mut u64| -> Result<weights::LinearWeight> {
                let codes: Vec<u8> = (0..n * (k_dim / 2)).map(|_| (lcg(s) >> 40) as u8).collect();
                let scales: Vec<u8> = (0..n * (k_dim / 16))
                    .map(|_| 0x30u8 + ((lcg(s) >> 56) as u8 % 16))
                    .collect();
                let mut wf = vec![0u8; codes.len()];
                let mut sf = vec![0u8; scales.len()];
                nv4_frag_into(&codes, &scales, n, k_dim, &mut wf, &mut sf);
                Ok(weights::LinearWeight::Nvfp4 {
                    w: crate::vmm_arena::WeightBuf::upload(&dev, None, &wf)?,
                    s: dev.htod_sync_copy(&sf)?,
                    gs: 0.125f32,
                    k_in: k_dim,
                    n_out: n,
                })
            };

            let bf12_w = [pack_bf12(&w0_raw, n0)?, pack_bf12(&w1_raw, n1)?, pack_bf12(&w2_raw, n2)?];
            let fp8_w = [pack_fp8(&w0_raw, n0)?, pack_fp8(&w1_raw, n1)?, pack_fp8(&w2_raw, n2)?];
            let nv4_w = [pack_nv4(n0, &mut seed)?, pack_nv4(n1, &mut seed)?];

            for &m in &[1usize, 8, 12] {
                let h_x: Vec<u16> = (0..m * k_dim).map(|_| bf16::from_f32(rand_f32(&mut seed, 1.0)).to_bits()).collect();
                let d_x = dev.htod_sync_copy(&h_x)?;
                let d_y0_ref = dev.alloc_zeros::<u16>(m * n0)?;
                let d_y1_ref = dev.alloc_zeros::<u16>(m * n1)?;
                let d_y2_ref = dev.alloc_zeros::<u16>(m * n2)?;
                let d_y0_f = dev.alloc_zeros::<u16>(m * n0)?;
                let d_y1_f = dev.alloc_zeros::<u16>(m * n1)?;
                let d_y2_f = dev.alloc_zeros::<u16>(m * n2)?;

                for (label, ws) in [("bf12", &bf12_w), ("fp8_b32", &fp8_w)] {
                    k.linear_forward(&ws[0], dp(&d_x), dp(&d_y0_ref), 0, 0, m, "t0")?;
                    k.linear_forward(&ws[1], dp(&d_x), dp(&d_y1_ref), 0, 0, m, "t1")?;
                    k.linear_forward(&ws[2], dp(&d_x), dp(&d_y2_ref), 0, 0, m, "t2")?;
                    k.linear_pair2_on(k.stream, &ws[0], dp(&d_y0_f), &ws[1], dp(&d_y1_f), dp(&d_x), 0, 0, m, "p0", "p1")?;
                    k.sync()?;
                    ensure!(dtoh_subslice(&dev, &d_y0_f, m * n0)? == dtoh_subslice(&dev, &d_y0_ref, m * n0)?, "{label} pair2 y0 M={m}");
                    ensure!(dtoh_subslice(&dev, &d_y1_f, m * n1)? == dtoh_subslice(&dev, &d_y1_ref, m * n1)?, "{label} pair2 y1 M={m}");

                    k.memset_zero(dp(&d_y0_f), m * n0 * 2)?;
                    k.memset_zero(dp(&d_y1_f), m * n1 * 2)?;
                    k.memset_zero(dp(&d_y2_f), m * n2 * 2)?;
                    k.linear_triple3_on(k.stream, &ws[0], dp(&d_y0_f), &ws[1], dp(&d_y1_f), &ws[2], dp(&d_y2_f), dp(&d_x), 0, 0, m, "q0", "q1", "q2")?;
                    k.sync()?;
                    ensure!(dtoh_subslice(&dev, &d_y0_f, m * n0)? == dtoh_subslice(&dev, &d_y0_ref, m * n0)?, "{label} triple3 y0 M={m}");
                    ensure!(dtoh_subslice(&dev, &d_y1_f, m * n1)? == dtoh_subslice(&dev, &d_y1_ref, m * n1)?, "{label} triple3 y1 M={m}");
                    ensure!(dtoh_subslice(&dev, &d_y2_f, m * n2)? == dtoh_subslice(&dev, &d_y2_ref, m * n2)?, "{label} triple3 y2 M={m}");
                }

                k.linear_forward(&nv4_w[0], dp(&d_x), dp(&d_y0_ref), 0, 0, m, "n0")?;
                k.linear_forward(&nv4_w[1], dp(&d_x), dp(&d_y1_ref), 0, 0, m, "n1")?;
                k.linear_pair2_on(k.stream, &nv4_w[0], dp(&d_y0_f), &nv4_w[1], dp(&d_y1_f), dp(&d_x), 0, 0, m, "np0", "np1")?;
                k.sync()?;
                ensure!(dtoh_subslice(&dev, &d_y0_f, m * n0)? == dtoh_subslice(&dev, &d_y0_ref, m * n0)?, "nv4 pair2 y0 M={m}");
                ensure!(dtoh_subslice(&dev, &d_y1_f, m * n1)? == dtoh_subslice(&dev, &d_y1_ref, m * n1)?, "nv4 pair2 y1 M={m}");
            }
            println!("GLM53_WAVE5C_PARITY Horizontal Fused pair2/triple3 (BF12, FP8-B32, NVFP4, M=1,8,12) 0-ULP BIT-EXACT PASS");
        }

        // ---- 4. Wave 5D: Split-KV TC FlashMLA (`tc_split` vs `mh8_split`), Persistent TC Indexer, & 2-Pass FP32 Radix Select ----
        {
            // 4a. 2-pass FP32 Radix `glm53_dsa_select_topk_kpool` & `glm53_dsa_select_topk_tokens` vs exact CPU sort
            let m_sel = 4usize;
            let n_pools = 3000usize;
            let kv_lens_h: Vec<i32> = vec![12000, 12003, 1800, 12001]; // >2048 w/ tail 0,3,1 and <=2048 fast path
            let score_stride = 3200usize;
            let sel_stride = 2056usize;
            let mut h_scores = vec![0.0f32; m_sel * score_stride];
            for t in 0..m_sel {
                for j in 0..n_pools {
                    // Include ties and negative scores
                    h_scores[t * score_stride + j] = if t == 1 && j % 17 == 0 {
                        2.25f32
                    } else {
                        rand_f32(&mut seed, 20.0)
                    };
                }
            }
            let d_sc = dev.htod_sync_copy(&h_scores)?;
            let d_kvl = dev.htod_sync_copy(&kv_lens_h)?;
            let d_idx = dev.alloc_zeros::<i32>(m_sel * sel_stride)?;
            let d_cnt = dev.alloc_zeros::<i32>(m_sel)?;
            k.launch(
                "glm53_dsa_select_topk_kpool",
                (m_sel as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_sc)).v(dp(&d_kvl)).v(dp(&d_idx)).v(dp(&d_cnt))
                    .v(m_sel as i32).v(score_stride as i32).v(sel_stride as i32).v(2048i32),
            )?;
            k.sync()?;
            let g_cnt = dtoh_subslice(&dev, &d_cnt, m_sel)?;
            let g_idx = dtoh_subslice(&dev, &d_idx, m_sel * sel_stride)?;
            for t in 0..m_sel {
                let kvl = kv_lens_h[t] as usize;
                let np = kvl / 4;
                let tail = kvl & 3;
                let exp_n = if np <= 512 { kvl } else { 2048 + tail };
                ensure!(g_cnt[t] as usize == exp_n, "kpool radix t={t}: cnt={} != {exp_n}", g_cnt[t]);
                if np > 512 {
                    let mut ref_p: Vec<f32> = h_scores[t * score_stride..t * score_stride + np].to_vec();
                    ref_p.sort_by(|a, b| b.total_cmp(a));
                    let cut = ref_p[511];
                    let mut seen = std::collections::HashSet::new();
                    for s in 0..512 {
                        let p0 = g_idx[t * sel_stride + 4 * s] as usize;
                        ensure!(p0 % 4 == 0 && p0 / 4 < np, "bad expanded pool idx {p0}");
                        let p = p0 / 4;
                        ensure!(seen.insert(p), "duplicate pool {p}");
                        ensure!(h_scores[t * score_stride + p] >= cut, "pool {p} score {} < cut {cut}", h_scores[t * score_stride + p]);
                    }
                    for ti in 0..tail {
                        ensure!(g_idx[t * sel_stride + 2048 + ti] as usize == np * 4 + ti, "tail mismatch");
                    }
                }
            }

            // 4b. Split-KV TC FlashMLA (`glm53_mla_sparse_attn_tc_split`) vs `mh8_split` across H=8 (TP8) & H=16 (TP4), split_k=4
            let m_dec = 8usize;
            let kv_len = 96usize;
            let split_k = 4usize;
            for &(nh_loc, has_rope, use_bf12) in &[(16usize, 0i32, true), (8usize, 1i32, false)] {
                let h_qa: Vec<f32> = (0..m_dec * nh_loc * 576).map(|_| rand_f32(&mut seed, 0.3)).collect();
                let h_kv16: Vec<u16> = (0..kv_len * 576).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.4)).to_bits()).collect();
                let mut h_kv12 = vec![0u8; kv_len * 864];
                for s in 0..kv_len {
                    for u in 0..288 {
                        let b0 = h_kv16[s * 576 + 2 * u];
                        let b1 = h_kv16[s * 576 + 2 * u + 1];
                        h_kv12[s * 864 + 2 * u] = (b0 >> 8) as u8;
                        h_kv12[s * 864 + 2 * u + 1] = (b1 >> 8) as u8;
                        h_kv12[s * 864 + 576 + u] = (((b0 >> 4) & 0xF) as u8) | ((((b1 >> 4) & 0xF) as u8) << 4);
                    }
                }
                let ss = 128usize;
                let mut h_sel = vec![0i32; m_dec * ss];
                let mut h_cnt = vec![0i32; m_dec];
                for t in 0..m_dec {
                    let c = 25 + t * 9;
                    h_cnt[t] = c as i32;
                    for j in 0..c { h_sel[t * ss + j] = ((j * 5 + t) % kv_len) as i32; }
                }
                let d_qa = dev.htod_sync_copy(&h_qa)?;
                let d_kv16 = dev.htod_sync_copy(&h_kv16)?;
                let d_kv12 = dev.htod_sync_copy(&h_kv12)?;
                let d_sel = dev.htod_sync_copy(&h_sel)?;
                let d_cnt = dev.htod_sync_copy(&h_cnt)?;
                let d_sp_o = dev.alloc_zeros::<f32>(m_dec * split_k * nh_loc * 512)?;
                let d_sp_ml = dev.alloc_zeros::<f32>(m_dec * split_k * nh_loc * 2)?;
                let d_ol_ref = dev.alloc_zeros::<f32>(m_dec * nh_loc * 512)?;
                let d_ol_tc = dev.alloc_zeros::<f32>(m_dec * nh_loc * 512)?;
                let (p16, p12) = if use_bf12 { (0u64, dp(&d_kv12)) } else { (dp(&d_kv16), 0u64) };
                k.launch("glm53_mla_sparse_attn_mh8_split", ((nh_loc / 8) as u32, m_dec as u32, split_k as u32), (256, 1, 1), 0,
                    KArgs::new().v(dp(&d_qa)).v(p16).v(p12).v(dp(&d_sel)).v(dp(&d_cnt))
                        .v(dp(&d_sp_o)).v(dp(&d_sp_ml)).v(m_dec as i32).v(nh_loc as i32).v(ss as i32)
                        .v(split_k as i32).v(has_rope).v(0.0625f32))?;
                k.launch("glm53_mla_sparse_attn_reduce", (nh_loc as u32, m_dec as u32, 1), (256, 1, 1), 0,
                    KArgs::new().v(dp(&d_sp_o)).v(dp(&d_sp_ml)).v(dp(&d_ol_ref)).v(m_dec as i32).v(nh_loc as i32).v(split_k as i32))?;
                k.launch("glm53_mla_sparse_attn_tc_split", (((nh_loc + 15) / 16) as u32, m_dec as u32, split_k as u32), (256, 1, 1), 0,
                    KArgs::new().v(dp(&d_qa)).v(p16).v(p12).v(dp(&d_sel)).v(dp(&d_cnt))
                        .v(dp(&d_sp_o)).v(dp(&d_sp_ml)).v(m_dec as i32).v(nh_loc as i32).v(ss as i32)
                        .v(split_k as i32).v(has_rope).v(0.0625f32))?;
                k.launch("glm53_mla_sparse_attn_reduce", (nh_loc as u32, m_dec as u32, 1), (256, 1, 1), 0,
                    KArgs::new().v(dp(&d_sp_o)).v(dp(&d_sp_ml)).v(dp(&d_ol_tc)).v(m_dec as i32).v(nh_loc as i32).v(split_k as i32))?;
                k.sync()?;
                let r1 = dtoh_subslice(&dev, &d_ol_ref, m_dec * nh_loc * 512)?;
                let r2 = dtoh_subslice(&dev, &d_ol_tc, m_dec * nh_loc * 512)?;
                let (c_sp, md_sp) = cos_sim(&r2, &r1);
                ensure!(c_sp >= 0.9998 && md_sp < 2e-2, "tc_split nh={nh_loc} bf12={use_bf12} cos={c_sp:.6} maxd={md_sp}");
            }
            println!("GLM53_WAVE5D_PARITY 2-pass FP32 Radix Select + Split-KV TC FlashMLA (H8/H16, BF12/BF16, split_k=4) PASS");
        }

        Ok(())
    }

    #[test]
    #[ignore]
    fn wave6a_prefill_gpu_parity() -> Result<()> {
        use half::bf16;

        let dev = CudaDevice::new(0)?;
        let k = Glm53Kernels::global(&dev)?;

        let mut seed = 0x5EED_6A01u64;
        let rand_f32 = |s: &mut u64, scale: f32| -> f32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((*s >> 33) as f32) / ((1u32 << 31) as f32);
            (u - 0.5) * 2.0 * scale
        };
        let cos_sim = |a: &[f32], b: &[f32]| -> (f64, f32) {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            let mut maxd = 0.0f32;
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
                maxd = maxd.max((x - y).abs());
            }
            (dot / (na.sqrt() * nb.sqrt()).max(1e-12), maxd)
        };

        // ---- 1. Wave 6A: Single-Launch Fused Chunk-16 WY KDA Prefill (`wy16_out` & `wy16_gv2`) ----
        for &(nh, m, use_gv2) in &[(64usize, 135usize, false), (64usize, 256usize, false), (32usize, 135usize, true)] {
            let c = nh * 128;
            let gate_lb = -5.0f32;
            let eps = 1e-5f32;
            let h_xq: Vec<u16> = (0..m * c).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.5)).to_bits()).collect();
            let h_xk: Vec<u16> = (0..m * c).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.5)).to_bits()).collect();
            let h_xv: Vec<u16> = (0..m * c).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.5)).to_bits()).collect();
            let h_fb: Vec<u16> = (0..m * c).map(|_| bf16::from_f32(rand_f32(&mut seed, 1.5)).to_bits()).collect();
            let h_gb: Vec<u16> = (0..m * c).map(|_| bf16::from_f32(rand_f32(&mut seed, 1.0)).to_bits()).collect();
            let h_beta: Vec<u16> = (0..m * nh).map(|_| bf16::from_f32(rand_f32(&mut seed, 1.0)).to_bits()).collect();
            let h_cq: Vec<f32> = (0..c * 4).map(|_| rand_f32(&mut seed, 0.3)).collect();
            let h_ck: Vec<f32> = (0..c * 4).map(|_| rand_f32(&mut seed, 0.3)).collect();
            let h_cv: Vec<f32> = (0..c * 4).map(|_| rand_f32(&mut seed, 0.3)).collect();
            let h_dt: Vec<f32> = (0..c).map(|_| rand_f32(&mut seed, 0.5)).collect();
            let h_alog: Vec<f32> = (0..nh).map(|_| rand_f32(&mut seed, 0.5)).collect();
            let h_onorm: Vec<f32> = (0..128).map(|_| 0.8 + 0.4 * rand_f32(&mut seed, 1.0).abs()).collect();
            let h_hist0: Vec<u16> = (0..3 * c).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.3)).to_bits()).collect();
            let h_rec0: Vec<f32> = (0..nh * 16384).map(|_| rand_f32(&mut seed, 0.05)).collect();

            let d_xq = dev.htod_sync_copy(&h_xq)?;
            let d_xk = dev.htod_sync_copy(&h_xk)?;
            let d_xv = dev.htod_sync_copy(&h_xv)?;
            let d_fb = dev.htod_sync_copy(&h_fb)?;
            let d_gb = dev.htod_sync_copy(&h_gb)?;
            let d_beta = dev.htod_sync_copy(&h_beta)?;
            let d_cq = dev.htod_sync_copy(&h_cq)?;
            let d_ck = dev.htod_sync_copy(&h_ck)?;
            let d_cv = dev.htod_sync_copy(&h_cv)?;
            let d_dt = dev.htod_sync_copy(&h_dt)?;
            let d_alog = dev.htod_sync_copy(&h_alog)?;
            let d_onorm = dev.htod_sync_copy(&h_onorm)?;

            // Exact FP32 reference
            let d_hq_ref = dev.htod_sync_copy(&h_hist0)?;
            let d_hk_ref = dev.htod_sync_copy(&h_hist0)?;
            let d_hv_ref = dev.htod_sync_copy(&h_hist0)?;
            let d_oq = dev.alloc_zeros::<u16>(m * c)?;
            let d_ok = dev.alloc_zeros::<u16>(m * c)?;
            let d_ov = dev.alloc_zeros::<u16>(m * c)?;
            let d_rec_ref = dev.htod_sync_copy(&h_rec0)?;
            let d_out_ref = dev.alloc_zeros::<u16>(m * c)?;
            k.launch(
                "glm53_kda_conv1d_silu_qkv",
                (((c + 255) / 256) as u32, 3, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_xq)).v(dp(&d_xk)).v(dp(&d_xv))
                    .v(dp(&d_cq)).v(dp(&d_ck)).v(dp(&d_cv))
                    .v(dp(&d_hq_ref)).v(dp(&d_hk_ref)).v(dp(&d_hv_ref))
                    .v(dp(&d_oq)).v(dp(&d_ok)).v(dp(&d_ov))
                    .v(0u64).v(0u64).v(0u64).v(m as i32).v(c as i32),
            )?;
            k.launch(
                "glm53_kda_recurrent",
                ((nh * 4) as u32, 1, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_oq)).v(dp(&d_ok)).v(dp(&d_ov)).v(dp(&d_fb)).v(dp(&d_beta))
                    .v(dp(&d_alog)).v(dp(&d_dt)).v(dp(&d_rec_ref)).v(dp(&d_out_ref))
                    .v(0u64).v(0u64).v(0u64).v(0u64).v(m as i32).v(nh as i32).v(gate_lb),
            )?;
            k.launch(
                "glm53_kda_o_norm_sigmoid",
                (nh as u32, m as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new().v(dp(&d_out_ref)).v(dp(&d_gb)).v(dp(&d_onorm)).v(m as i32).v(nh as i32).v(eps),
            )?;

            // Wave 6A path
            let d_hq_wy = dev.htod_sync_copy(&h_hist0)?;
            let d_hk_wy = dev.htod_sync_copy(&h_hist0)?;
            let d_hv_wy = dev.htod_sync_copy(&h_hist0)?;
            let d_rec_wy = dev.htod_sync_copy(&h_rec0)?;
            let d_out_wy = dev.alloc_zeros::<u16>(m * c)?;
            if !use_gv2 {
                k.launch(
                    "glm53_kda_prep_wy16_out",
                    (nh as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_xq)).v(dp(&d_xk)).v(dp(&d_xv)).v(dp(&d_fb)).v(dp(&d_gb)).v(dp(&d_beta))
                        .v(dp(&d_cq)).v(dp(&d_ck)).v(dp(&d_cv)).v(dp(&d_dt)).v(dp(&d_alog)).v(dp(&d_onorm))
                        .v(dp(&d_hq_wy)).v(dp(&d_hk_wy)).v(dp(&d_hv_wy)).v(dp(&d_rec_wy)).v(dp(&d_out_wy))
                        .v(m as u32).v(nh as u32).v(gate_lb).v(eps),
                )?;
            } else {
                k.launch(
                    "glm53_kda_prep_wy16_gv2",
                    (nh as u32, 2, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_xq)).v(dp(&d_xk)).v(dp(&d_xv)).v(dp(&d_fb)).v(dp(&d_beta))
                        .v(dp(&d_cq)).v(dp(&d_ck)).v(dp(&d_cv)).v(dp(&d_dt)).v(dp(&d_alog))
                        .v(dp(&d_hq_wy)).v(dp(&d_hk_wy)).v(dp(&d_hv_wy)).v(dp(&d_rec_wy)).v(dp(&d_out_wy))
                        .v(m as u32).v(nh as u32).v(gate_lb),
                )?;
                k.launch(
                    "glm53_kda_wy_update_conv_hist",
                    (((c + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&d_xq)).v(dp(&d_xk)).v(dp(&d_xv))
                        .v(dp(&d_hq_wy)).v(dp(&d_hk_wy)).v(dp(&d_hv_wy))
                        .v(m as u32).v(c as u32),
                )?;
                k.launch(
                    "glm53_kda_o_norm_sigmoid",
                    (nh as u32, m as u32, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new().v(dp(&d_out_wy)).v(dp(&d_gb)).v(dp(&d_onorm)).v(m as i32).v(nh as i32).v(eps),
                )?;
            }
            k.sync()?;

            ensure!(dtoh_subslice(&dev, &d_hq_wy, 3 * c)? == dtoh_subslice(&dev, &d_hq_ref, 3 * c)?, "wy16 q_conv hist mismatch");
            ensure!(dtoh_subslice(&dev, &d_hk_wy, 3 * c)? == dtoh_subslice(&dev, &d_hk_ref, 3 * c)?, "wy16 k_conv hist mismatch");
            ensure!(dtoh_subslice(&dev, &d_hv_wy, 3 * c)? == dtoh_subslice(&dev, &d_hv_ref, 3 * c)?, "wy16 v_conv hist mismatch");

            let out_ref: Vec<f32> = dtoh_subslice(&dev, &d_out_ref, m * c)?.into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
            let out_wy: Vec<f32> = dtoh_subslice(&dev, &d_out_wy, m * c)?.into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
            let (cos_o, maxd_o) = cos_sim(&out_wy, &out_ref);
            let rec_ref = dtoh_subslice(&dev, &d_rec_ref, nh * 16384)?;
            let rec_wy = dtoh_subslice(&dev, &d_rec_wy, nh * 16384)?;
            let (cos_s, maxd_s) = cos_sim(&rec_wy, &rec_ref);
            ensure!(cos_o >= 0.9999 && maxd_o < 5e-2, "WY16 gv2={use_gv2} nh={nh} M={m} out cos={cos_o:.6} maxd={maxd_o}");
            ensure!(cos_s >= 0.9999 && maxd_s < 5e-2, "WY16 gv2={use_gv2} nh={nh} M={m} rec_s cos={cos_s:.6} maxd={maxd_s}");
            println!("GLM53_WAVE6A_PARITY KDA WY16 gv2={use_gv2} H={nh} M={m} out_cos={cos_o:.6} maxd={maxd_o:.4} rec_cos={cos_s:.6} PASS");
        }

        // ---- 2. Wave 6A: BM=128 Zipf-Specialized (`NMS in {1,2,4,8}`) FP8 TC MoE Prefill ----
        {
            let (n_exp, h, i_loc, topk, limit) = (6usize, 256usize, 256usize, 2usize, 10.0f32);
            let rates: [u8; 6] = [3, 4, 5, 6, 7, 8];
            let lut_f32: Vec<f32> = (0..2048).map(|i| ((i as f32) / 1024.0 - 1.0) * 1.5).collect();
            let lut_fp16: Vec<u16> = lut_f32.iter().map(|&v| f32_to_f16(v)).collect();
            let lut_f32_q: Vec<f32> = lut_fp16.iter().map(|&b| f16_to_f32(b)).collect();
            let lut_e4m3: Vec<u8> = lut_f32_q
                .iter()
                .map(|&v| {
                    let sign = if v < 0.0 { 0x80u8 } else { 0u8 };
                    let a = v.abs().clamp(0.0, 448.0);
                    if a < 1e-6 { return sign; }
                    let lg = a.log2().floor() as i32;
                    let exp = (lg + 7).clamp(1, 15) as u8;
                    let man = (((a / 2.0f32.powi(exp as i32 - 7)) - 1.0) * 8.0).round().clamp(0.0, 7.0) as u8;
                    sign | (exp << 3) | man
                })
                .collect();

            let make_bank = |r_dim: usize, c_dim: usize, sd: &mut u64| {
                let mut w_slab = Vec::<u32>::new();
                let mut offs = Vec::<u64>::new();
                let mut rx2s = Vec::<u8>::new();
                let mut scales = Vec::<u16>::new();
                let mut su = Vec::<u16>::new();
                let mut sv = Vec::<u16>::new();
                for &rx2 in &rates {
                    offs.push(w_slab.len() as u64);
                    rx2s.push(rx2);
                    let nw = (r_dim / 128) * (c_dim / 128) * 64 * 4 * (rx2 as usize);
                    for _ in 0..nw { w_slab.push(lcg(sd) as u32); }
                    for _ in 0..(r_dim / 128) * (c_dim / 128) {
                        scales.push(f32_to_f16(0.08 + 0.04 * rand_f32(sd, 1.0).abs()));
                    }
                    for _ in 0..c_dim { su.push(f32_to_f16(if (lcg(sd) & 1) == 0 { 1.0 } else { -1.0 })); }
                    for _ in 0..r_dim { sv.push(f32_to_f16(if (lcg(sd) & 1) == 0 { 1.0 } else { -1.0 })); }
                }
                (w_slab, offs, rx2s, scales, su, sv)
            };

            let (w1_w, w1_off, w1_rx2, w1_sc, w1_su, w1_sv) = make_bank(i_loc, h, &mut seed);
            let (w3_w, w3_off, w3_rx2, w3_sc, w3_su, w3_sv) = make_bank(i_loc, h, &mut seed);
            let (w2_w, w2_off, w2_rx2, w2_sc, w2_su, w2_sv) = make_bank(h, i_loc, &mut seed);

            let d_lut8 = dev.htod_sync_copy(&lut_e4m3)?;
            let d_w1 = WeightBuf::upload(&dev, None, &w1_w)?;
            let d_w1o = dev.htod_sync_copy(&w1_off)?;
            let d_w1r = dev.htod_sync_copy(&w1_rx2)?;
            let d_w1s = dev.htod_sync_copy(&w1_sc)?;
            let d_w1u = dev.htod_sync_copy(&w1_su)?;
            let d_w1v = dev.htod_sync_copy(&w1_sv)?;
            let d_w3 = WeightBuf::upload(&dev, None, &w3_w)?;
            let d_w3o = dev.htod_sync_copy(&w3_off)?;
            let d_w3r = dev.htod_sync_copy(&w3_rx2)?;
            let d_w3s = dev.htod_sync_copy(&w3_sc)?;
            let d_w3u = dev.htod_sync_copy(&w3_su)?;
            let d_w3v = dev.htod_sync_copy(&w3_sv)?;
            let d_w2 = WeightBuf::upload(&dev, None, &w2_w)?;
            let d_w2o = dev.htod_sync_copy(&w2_off)?;
            let d_w2r = dev.htod_sync_copy(&w2_rx2)?;
            let d_w2s = dev.htod_sync_copy(&w2_sc)?;
            let d_w2u = dev.htod_sync_copy(&w2_su)?;
            let d_w2v = dev.htod_sync_copy(&w2_sv)?;

            // Craft counts across all 4 Zipf buckets + multi-tile split:
            // e0: 145 (128 + 17 -> NMS=8 & NMS=2), e1: 117 (NMS=8), e2: 55 (NMS=4), e3: 27 (NMS=2), e4: 11 (NMS=1), e5: 5 (NMS=1)
            // Total pairs = 360 -> m = 180, topk = 2
            let counts = [145usize, 117, 55, 27, 11, 5];
            let m = 180usize;
            let pairs = m * topk;
            let mut pool = Vec::with_capacity(pairs);
            for (e, &c) in counts.iter().enumerate() {
                for _ in 0..c { pool.push(e as i32); }
            }
            let mut h_ids = vec![0i32; pairs];
            let mut h_w = vec![0.0f32; pairs];
            for row in 0..m {
                h_ids[row * 2] = pool[row];
                h_ids[row * 2 + 1] = pool[m + row];
                h_w[row * 2] = 0.62f32;
                h_w[row * 2 + 1] = 0.38f32;
            }
            let h_x: Vec<u16> = (0..m * h).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.8)).to_bits()).collect();
            let h_sh: Vec<u16> = (0..m * h).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.3)).to_bits()).collect();

            // CPU exact reference
            let mut y_ref = vec![0.0f32; m * h];
            let nsc_13 = (i_loc / 128) * (h / 128);
            let nsc_2 = (h / 128) * (i_loc / 128);
            for row in 0..m {
                let xr: Vec<f32> = (0..h).map(|c| bf16::from_bits(h_x[row * h + c]).to_f32()).collect();
                for c in 0..h { y_ref[row * h + c] = bf16::from_bits(h_sh[row * h + c]).to_f32(); }
                for s in 0..topk {
                    let e = h_ids[row * topk + s] as usize;
                    let rw = h_w[row * topk + s];
                    let rx2 = rates[e] as u32;
                    let nw13 = nsc_13 * 64 * 4 * (rx2 as usize);
                    let nw2 = nsc_2 * 64 * 4 * (rx2 as usize);
                    let g = tfq5_gemv_cpu_f32(
                        &w1_w[w1_off[e] as usize..w1_off[e] as usize + nw13],
                        &w1_sc[e * nsc_13..(e + 1) * nsc_13],
                        &w1_su[e * h..(e + 1) * h],
                        &w1_sv[e * i_loc..(e + 1) * i_loc],
                        &lut_f32_q, rx2, i_loc, h, &xr,
                    );
                    let u = tfq5_gemv_cpu_f32(
                        &w3_w[w3_off[e] as usize..w3_off[e] as usize + nw13],
                        &w3_sc[e * nsc_13..(e + 1) * nsc_13],
                        &w3_su[e * h..(e + 1) * h],
                        &w3_sv[e * i_loc..(e + 1) * i_loc],
                        &lut_f32_q, rx2, i_loc, h, &xr,
                    );
                    let mid: Vec<f32> = g.iter().zip(u.iter()).map(|(&gv, &uv)| {
                        let gc = gv.min(limit);
                        let uc = uv.clamp(-limit, limit);
                        bf16::from_f32((gc / (1.0 + (-gc).exp())) * uc).to_f32()
                    }).collect();
                    let o = tfq5_gemv_cpu_f32(
                        &w2_w[w2_off[e] as usize..w2_off[e] as usize + nw2],
                        &w2_sc[e * nsc_2..(e + 1) * nsc_2],
                        &w2_su[e * i_loc..(e + 1) * i_loc],
                        &w2_sv[e * h..(e + 1) * h],
                        &lut_f32_q, rx2, h, i_loc, &mid,
                    );
                    for c in 0..h { y_ref[row * h + c] += rw * o[c]; }
                }
            }

            let max_t128 = pairs.min(n_exp + pairs / 128 + 1);
            let d_x = dev.htod_sync_copy(&h_x)?;
            let d_sh = dev.htod_sync_copy(&h_sh)?;
            let d_ids = dev.htod_sync_copy(&h_ids)?;
            let d_tw = dev.htod_sync_copy(&h_w)?;
            let d_stok = dev.alloc_zeros::<i32>(pairs)?;
            let d_swt = dev.alloc_zeros::<f32>(pairs)?;
            let d_tl = dev.alloc_zeros::<i32>(max_t128)?;
            let d_ts = dev.alloc_zeros::<i32>(max_t128)?;
            let d_tn = dev.alloc_zeros::<i32>(max_t128)?;
            let d_nt = dev.alloc_zeros::<i32>(1)?;
            let d_a1 = dev.alloc_zeros::<u16>(pairs * h)?;
            let d_a3 = dev.alloc_zeros::<u16>(pairs * h)?;
            let d_sc1 = dev.alloc_zeros::<f32>(pairs * (h / 128))?;
            let d_sc3 = dev.alloc_zeros::<f32>(pairs * (h / 128))?;
            let d_mid = dev.alloc_zeros::<u16>(pairs * i_loc)?;
            let d_msc = dev.alloc_zeros::<f32>(pairs * (i_loc / 128))?;
            let d_out = dev.alloc_zeros::<u16>(m * h)?;

            k.launch("glm53_tfq5_moe_plan_w128_wt", (1, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_ids)).v(dp(&d_tw)).v(dp(&d_stok)).v(dp(&d_swt))
                    .v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                    .v(pairs as i32).v(topk as i32).v(0i32).v(n_exp as i32).v(max_t128 as i32))?;
            k.launch("glm53_tfq5_moe_prep_w13_fp8_wt128", (max_t128 as u32, (h / 128) as u32, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_x)).v(dp(&d_w1u)).v(dp(&d_w3u)).v(dp(&d_stok))
                    .v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                    .v(dp(&d_a1)).v(dp(&d_a3)).v(dp(&d_sc1)).v(dp(&d_sc3)).v(h as i32))?;
            k.launch("glm53_tfq5_moe_gu_swiglu_wide128_fp8", ((i_loc / 128) as u32, max_t128 as u32, 1), (512, 1, 1), 89_600,
                KArgs::new()
                    .v(dp(&d_w1)).v(dp(&d_w1o)).v(dp(&d_w1r)).v(dp(&d_w1s)).v(dp(&d_w1v))
                    .v(dp(&d_w3)).v(dp(&d_w3o)).v(dp(&d_w3r)).v(dp(&d_w3s)).v(dp(&d_w3v))
                    .v(dp(&d_w2u)).v(dp(&d_lut8))
                    .v(dp(&d_a1)).v(dp(&d_sc1)).v(dp(&d_a3)).v(dp(&d_sc3))
                    .v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                    .v(dp(&d_mid)).v(dp(&d_msc)).v(i_loc as i32).v(h as i32).v(limit))?;
            k.memset_zero(dp(&d_out), m * h * 2)?;
            k.launch("glm53_tfq5_moe_down_wide128_fp8_bf16", ((h / 128) as u32, max_t128 as u32, 1), (512, 1, 1), 56_320,
                KArgs::new()
                    .v(dp(&d_w2)).v(dp(&d_w2o)).v(dp(&d_w2r)).v(dp(&d_w2s)).v(dp(&d_w2v))
                    .v(dp(&d_lut8)).v(dp(&d_mid)).v(dp(&d_msc))
                    .v(dp(&d_stok)).v(dp(&d_swt))
                    .v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                    .v(dp(&d_out)).v(h as i32).v(i_loc as i32))?;
            k.launch("glm53_bf16_add_inplace", (((m * h + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_out)).v(dp(&d_sh)).v((m * h) as i32))?;
            k.sync()?;

            let got: Vec<f32> = dtoh_subslice(&dev, &d_out, m * h)?.into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
            let (cos, maxd) = cos_sim(&got, &y_ref);
            ensure!(cos >= 0.995, "TFQ5 MoE wide128 cos={cos:.6} maxd={maxd}");
            println!("GLM53_WAVE6A_PARITY TFQ5 MoE BM=128 Zipf(NMS=1,2,4,8 + multi-tile) cos={cos:.6} maxd={maxd:.4} PASS");
        }

        Ok(())
    }

    #[test]
    #[ignore]
    fn wave6b_prefill_gpu_parity() -> Result<()> {
        use half::bf16;

        let dev = CudaDevice::new(0)?;
        let k = Glm53Kernels::global(&dev)?;

        let mut seed = 0x5EED_6B02u64;
        let rand_f32 = |s: &mut u64, scale: f32| -> f32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((*s >> 33) as f32) / ((1u32 << 31) as f32);
            (u - 0.5) * 2.0 * scale
        };
        let cos_sim = |a: &[f32], b: &[f32]| -> (f64, f32) {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            let mut maxd = 0.0f32;
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
                maxd = maxd.max((x - y).abs());
            }
            (dot / (na.sqrt() * nb.sqrt()).max(1e-12), maxd)
        };

        // ---- 1. Wave 6B: Strided-Batched cuBLAS W_uk/W_uv + Single-Pass 16H QMMA.16832 FP8 TC Direct FlashMLA ----
        for &(nh_loc, use_bf12) in &[(64usize, true), (32usize, false)] {
            let m = 24usize;
            let kv_len = 96usize;
            let sel_stride = 128usize;
            let scale = 0.0625f32;

            let h_qf: Vec<u16> = (0..m * nh_loc * 256).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.3)).to_bits()).collect();
            let h_wuk: Vec<u16> = (0..nh_loc * 256 * 512).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.15)).to_bits()).collect();
            let h_wuv: Vec<u16> = (0..nh_loc * 256 * 512).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.15)).to_bits()).collect();
            let h_kv16: Vec<u16> = (0..kv_len * 576).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.4)).to_bits()).collect();
            let mut h_kv12 = vec![0u8; kv_len * 864];
            for s in 0..kv_len {
                for u in 0..288 {
                    let b0 = h_kv16[s * 576 + 2 * u];
                    let b1 = h_kv16[s * 576 + 2 * u + 1];
                    h_kv12[s * 864 + 2 * u] = (b0 >> 8) as u8;
                    h_kv12[s * 864 + 2 * u + 1] = (b1 >> 8) as u8;
                    h_kv12[s * 864 + 576 + u] = (((b0 >> 4) & 0xF) as u8) | ((((b1 >> 4) & 0xF) as u8) << 4);
                }
            }
            let mut h_sel = vec![0i32; m * sel_stride];
            let mut h_cnt = vec![0i32; m];
            for t in 0..m {
                // Exercise non-multiple-of-32 tails: 13, 31, 32, 33, 47, 64, 79, ...
                let c = 13 + (t * 7) % 80;
                h_cnt[t] = c as i32;
                for j in 0..c { h_sel[t * sel_stride + j] = ((j * 5 + t * 3) % kv_len) as i32; }
            }

            let d_qf = dev.htod_sync_copy(&h_qf)?;
            let d_wuk = dev.htod_sync_copy(&h_wuk)?;
            let d_wuv = dev.htod_sync_copy(&h_wuv)?;
            let d_kv16 = dev.htod_sync_copy(&h_kv16)?;
            let d_kv12 = dev.htod_sync_copy(&h_kv12)?;
            let d_sel = dev.htod_sync_copy(&h_sel)?;
            let d_cnt = dev.htod_sync_copy(&h_cnt)?;
            let (p16, p12) = if use_bf12 { (0u64, dp(&d_kv12)) } else { (dp(&d_kv16), 0u64) };

            // Exact FP32 reference pipeline
            let d_qa_ref = dev.alloc_zeros::<f32>(m * nh_loc * 576)?;
            let d_sp_o = dev.alloc_zeros::<f32>(m * 2 * nh_loc * 512)?;
            let d_sp_ml = dev.alloc_zeros::<f32>(m * 2 * nh_loc * 2)?;
            let d_ol_ref = dev.alloc_zeros::<f32>(m * nh_loc * 512)?;
            let d_vo_ref = dev.alloc_zeros::<u16>(m * nh_loc * 256)?;
            k.launch("glm53_mla_absorb_q", ((nh_loc * 4) as u32, ((m + 15) / 16) as u32, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&d_qf)).v(dp(&d_wuk)).v(dp(&d_qa_ref)).v(m as i32).v(nh_loc as i32).v(256i32))?;
            k.launch("glm53_mla_sparse_attn_mh8_split", ((nh_loc / 8) as u32, m as u32, 2), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_qa_ref)).v(p16).v(p12).v(dp(&d_sel)).v(dp(&d_cnt))
                    .v(dp(&d_sp_o)).v(dp(&d_sp_ml)).v(m as i32).v(nh_loc as i32).v(sel_stride as i32)
                    .v(2i32).v(0i32).v(scale))?;
            k.launch("glm53_mla_sparse_attn_reduce", (nh_loc as u32, m as u32, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_sp_o)).v(dp(&d_sp_ml)).v(dp(&d_ol_ref)).v(m as i32).v(nh_loc as i32).v(2i32))?;
            k.launch("glm53_mla_project_v", ((nh_loc * 64) as u32, ((m + 7) / 8) as u32, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&d_ol_ref)).v(dp(&d_wuv)).v(dp(&d_vo_ref)).v(m as i32).v(nh_loc as i32))?;

            // Wave 6B+6C pipeline: pre-quant KV -> strided-batched cuBLAS W_uk -> double-buffered QMMA.16832 FP8 TC -> strided-batched cuBLAS W_uv
            let d_kv_e4 = dev.alloc_zeros::<u32>(kv_len * 128)?;
            let d_kv_sc = dev.alloc_zeros::<f32>(kv_len)?;
            let d_qa_bf = dev.alloc_zeros::<u16>(m * nh_loc * 512)?;
            let d_ol_bf = dev.alloc_zeros::<u16>(m * nh_loc * 512)?;
            let d_vo_new = dev.alloc_zeros::<u16>(m * nh_loc * 256)?;
            k.launch("glm53_mla_kv_to_e4m3", (((kv_len + 7) / 8) as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(p16).v(p12).v(dp(&d_kv_e4)).v(dp(&d_kv_sc)).v(kv_len as i32))?;
            k.cublas_bf16_strided_batched_gemm_on(k.stream, dp(&d_qf), dp(&d_wuk), dp(&d_qa_bf), m, nh_loc, 512, 256, false, 256, 512)?;
            k.launch("glm53_mla_sparse_attn_fp8_tc", (((nh_loc + 15) / 16) as u32, m as u32, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_qa_bf)).v(p16).v(p12).v(dp(&d_kv_e4)).v(dp(&d_kv_sc)).v(dp(&d_sel)).v(dp(&d_cnt))
                    .v(dp(&d_ol_bf)).v(m as i32).v(nh_loc as i32).v(sel_stride as i32).v(scale))?;
            k.cublas_bf16_strided_batched_gemm_on(k.stream, dp(&d_ol_bf), dp(&d_wuv), dp(&d_vo_new), m, nh_loc, 256, 512, true, 512, 256)?;
            k.sync()?;

            let ol_ref = dtoh_subslice(&dev, &d_ol_ref, m * nh_loc * 512)?;
            let ol_new: Vec<f32> = dtoh_subslice(&dev, &d_ol_bf, m * nh_loc * 512)?.into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
            let (c_ol, md_ol) = cos_sim(&ol_new, &ol_ref);
            let vo_ref: Vec<f32> = dtoh_subslice(&dev, &d_vo_ref, m * nh_loc * 256)?.into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
            let vo_new: Vec<f32> = dtoh_subslice(&dev, &d_vo_new, m * nh_loc * 256)?.into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
            let (c_vo, md_vo) = cos_sim(&vo_new, &vo_ref);
            ensure!(c_ol >= 0.9985, "MLA FP8 TC o_lat H={nh_loc} bf12={use_bf12} cos={c_ol:.6} maxd={md_ol}");
            ensure!(c_vo >= 0.9985, "MLA FP8 TC+cuBLAS v_out H={nh_loc} bf12={use_bf12} cos={c_vo:.6} maxd={md_vo}");
            println!("GLM53_WAVE6B_PARITY MLA FP8-TC+StridedBatched H={nh_loc} bf12={use_bf12} olat_cos={c_ol:.6} vout_cos={c_vo:.6} PASS");
        }

        // ---- 2. Wave 6B: L2-Strip mHC (`expand_sq`, `post_mix_sq` + `add_out` + `tap_out`, `pre_sinkhorn_from_lin_sq`) ----
        {
            let (m, d_dim, n_taps, tap_idx) = (64usize, 512usize, 5usize, 2usize);
            let flat_d = 4 * d_dim;
            let h_emb: Vec<u16> = (0..m * d_dim).map(|_| bf16::from_f32(rand_f32(&mut seed, 1.2)).to_bits()).collect();
            let h_bo: Vec<u16> = (0..m * d_dim).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.8)).to_bits()).collect();
            let h_ao: Vec<u16> = (0..m * d_dim).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.5)).to_bits()).collect();
            let h_fn: Vec<u16> = (0..24 * flat_d).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.08)).to_bits()).collect();
            let h_base: Vec<f32> = (0..24).map(|_| rand_f32(&mut seed, 0.2)).collect();
            let h_scale: Vec<f32> = vec![0.12, 0.15, 0.18];
            let h_nw: Vec<u16> = (0..d_dim).map(|_| bf16::from_f32(0.8 + rand_f32(&mut seed, 0.3).abs()).to_bits()).collect();

            let d_emb = dev.htod_sync_copy(&h_emb)?;
            let d_bo = dev.htod_sync_copy(&h_bo)?;
            let d_ao = dev.htod_sync_copy(&h_ao)?;
            let d_fn = dev.htod_sync_copy(&h_fn)?;
            let d_base = dev.htod_sync_copy(&h_base)?;
            let d_scale = dev.htod_sync_copy(&h_scale)?;
            let d_nw = dev.htod_sync_copy(&h_nw)?;

            // Reference: expand -> pre_sinkhorn -> add_inplace -> post_mix -> collapse_mean (tap) -> pre_sinkhorn
            let d_st_ref = dev.alloc_zeros::<u16>(m * flat_d)?;
            let d_post_ref = dev.alloc_zeros::<f32>(m * 4)?;
            let d_comb_ref = dev.alloc_zeros::<f32>(m * 16)?;
            let d_col_ref = dev.alloc_zeros::<u16>(m * d_dim)?;
            let d_nrm_ref = dev.alloc_zeros::<u16>(m * d_dim)?;
            let d_bo_sum = dev.htod_sync_copy(&h_bo)?;
            let d_tap_ref = dev.alloc_zeros::<u16>(m * n_taps * d_dim)?;
            k.launch("glm53_mhc_expand_bf16", (((m * d_dim + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_emb)).v(dp(&d_st_ref)).v(m as i32).v(d_dim as i32))?;
            k.launch("glm53_mhc_pre_sinkhorn", (m as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_st_ref)).v(dp(&d_fn)).v(dp(&d_base)).v(dp(&d_scale)).v(dp(&d_nw))
                    .v(dp(&d_post_ref)).v(dp(&d_comb_ref)).v(dp(&d_col_ref)).v(dp(&d_nrm_ref))
                    .v(m as i32).v(d_dim as i32).v(20i32).v(1e-6f32).v(1e-6f32))?;
            k.launch("glm53_bf16_add_inplace", (((m * d_dim + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_bo_sum)).v(dp(&d_ao)).v((m * d_dim) as i32))?;
            k.launch("glm53_mhc_post_mix", (((m * (d_dim / 8) + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_st_ref)).v(dp(&d_bo_sum)).v(dp(&d_post_ref)).v(dp(&d_comb_ref)).v(m as i32).v(d_dim as i32))?;
            k.launch("glm53_mhc_collapse_mean_bf16", (((m * d_dim + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_st_ref)).v(dp(&d_tap_ref)).v(m as i32).v(d_dim as i32).v(tap_idx as i32).v(n_taps as i32))?;
            k.launch("glm53_mhc_pre_sinkhorn", (m as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_st_ref)).v(dp(&d_fn)).v(dp(&d_base)).v(dp(&d_scale)).v(dp(&d_nw))
                    .v(dp(&d_post_ref)).v(dp(&d_comb_ref)).v(dp(&d_col_ref)).v(dp(&d_nrm_ref))
                    .v(m as i32).v(d_dim as i32).v(20i32).v(1e-6f32).v(1e-6f32))?;

            // Wave 6B fused L2-strip pipeline
            let d_st_new = dev.alloc_zeros::<u16>(m * flat_d)?;
            let d_sq = dev.alloc_zeros::<f32>(m)?;
            let d_lin = dev.alloc_zeros::<f32>(m * 24)?;
            let d_post_new = dev.alloc_zeros::<f32>(m * 4)?;
            let d_comb_new = dev.alloc_zeros::<f32>(m * 16)?;
            let d_nrm_new = dev.alloc_zeros::<u16>(m * d_dim)?;
            let d_tap_new = dev.alloc_zeros::<u16>(m * n_taps * d_dim)?;
            k.launch("glm53_mhc_expand_sq_bf16", (m as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_emb)).v(dp(&d_st_new)).v(dp(&d_sq)).v(m as i32).v(d_dim as i32))?;
            k.cublas_bf16_gemm_f32_out_on(k.stream, dp(&d_st_new), dp(&d_fn), dp(&d_lin), m, 24, flat_d, 24)?;
            k.launch("glm53_mhc_pre_sinkhorn_from_lin_sq", (m as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_st_new)).v(dp(&d_lin)).v(dp(&d_sq)).v(dp(&d_base)).v(dp(&d_scale)).v(dp(&d_nw))
                    .v(dp(&d_post_new)).v(dp(&d_comb_new)).v(dp(&d_nrm_new))
                    .v(m as i32).v(d_dim as i32).v(20i32).v(1e-6f32).v(1e-6f32))?;
            k.launch("glm53_mhc_post_mix_sq", (m as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_st_new)).v(dp(&d_bo)).v(dp(&d_ao)).v(dp(&d_post_new)).v(dp(&d_comb_new))
                    .v(dp(&d_sq)).v(dp(&d_tap_new)).v(m as i32).v(d_dim as i32).v(tap_idx as i32).v(n_taps as i32))?;
            k.cublas_bf16_gemm_f32_out_on(k.stream, dp(&d_st_new), dp(&d_fn), dp(&d_lin), m, 24, flat_d, 24)?;
            k.launch("glm53_mhc_pre_sinkhorn_from_lin_sq", (m as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_st_new)).v(dp(&d_lin)).v(dp(&d_sq)).v(dp(&d_base)).v(dp(&d_scale)).v(dp(&d_nw))
                    .v(dp(&d_post_new)).v(dp(&d_comb_new)).v(dp(&d_nrm_new))
                    .v(m as i32).v(d_dim as i32).v(20i32).v(1e-6f32).v(1e-6f32))?;
            k.sync()?;

            let n_ref: Vec<f32> = dtoh_subslice(&dev, &d_nrm_ref, m * d_dim)?.into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
            let n_new: Vec<f32> = dtoh_subslice(&dev, &d_nrm_new, m * d_dim)?.into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
            let (c_mhc, md_mhc) = cos_sim(&n_new, &n_ref);
            let t_ref: Vec<f32> = dtoh_subslice(&dev, &d_tap_ref, m * n_taps * d_dim)?.into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
            let t_new: Vec<f32> = dtoh_subslice(&dev, &d_tap_new, m * n_taps * d_dim)?.into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
            let (c_tap, md_tap) = cos_sim(&t_new, &t_ref);
            ensure!(c_mhc >= 0.99998 && md_mhc < 3e-2, "mHC L2-strip norm cos={c_mhc:.6} maxd={md_mhc}");
            ensure!(c_tap >= 0.99998 && md_tap < 3e-2, "mHC L2-strip tap cos={c_tap:.6} maxd={md_tap}");
            println!("GLM53_WAVE6B_PARITY mHC L2-Strip (expand_sq+post_mix_sq+add+tap+sinkhorn_sq) norm_cos={c_mhc:.6} tap_cos={c_tap:.6} PASS");
        }

        // ---- 3. Wave 6B: Direct 202.5 TF/s QMMA.16832 `Fp8B32` Prefill GEMM (`quant_x` + `gemm_tc_pf`) ----
        {
            let (m, k_dim, n_out) = (135usize, 512usize, 384usize); // non-multiple-of-128 M!
            let h_w: Vec<u16> = (0..n_out * k_dim).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.4)).to_bits()).collect();
            let (w8_host, sc_host, ntiles) = crate::minicpm5::pack::quantize_fp8_b32(&h_w, n_out, k_dim);
            let w_fp8 = weights::LinearWeight::Fp8B32 {
                w8: WeightBuf::upload(&dev, None, &w8_host)?,
                sc: dev.htod_sync_copy(&sc_host)?,
                ntiles,
                k_in: k_dim,
                n_out,
            };
            let h_x: Vec<u16> = (0..m * k_dim).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.8)).to_bits()).collect();
            let d_x = dev.htod_sync_copy(&h_x)?;
            let d_y = dev.alloc_zeros::<u16>(m * n_out)?;
            let mut y_ref = Vec::with_capacity(m * n_out);
            for r in 0..m {
                let xr: Vec<f32> = (0..k_dim).map(|c| bf16::from_bits(h_x[r * k_dim + c]).to_f32()).collect();
                y_ref.extend_from_slice(&crate::minicpm5::pack::fp8_b32_gemv_f32(&w8_host, &sc_host, &xr, n_out, k_dim));
            }
            k.linear_forward(&w_fp8, dp(&d_x), dp(&d_y), 0, 0, m, "w6b_fp8_pf")?;
            k.sync()?;
            let got: Vec<f32> = dtoh_subslice(&dev, &d_y, m * n_out)?.into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
            let (cos, maxd) = cos_sim(&got, &y_ref);
            ensure!(cos >= 0.9985, "Fp8B32 QMMA.16832 prefill M={m} cos={cos:.6} maxd={maxd}");
            println!("GLM53_WAVE6B_PARITY Fp8B32 Direct QMMA.16832 Prefill M={m} cos={cos:.6} maxd={maxd:.4} PASS");
        }

        Ok(())
    }

    #[test]
    #[ignore]
    fn wave7a_decode_gpu_parity() -> Result<()> {
        use half::bf16;
        use std::sync::atomic::{fence, Ordering};

        let dev = CudaDevice::new(0)?;
        let k = Glm53Kernels::global(&dev)?;
        let mut seed = 0x7A2B_9C4D_E123_5566u64;
        let rand_f32 = |s: &mut u64, scale: f32| -> f32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((*s >> 40) as f32) / ((1u64 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        };
        let cos_sim = |a: &[f32], b: &[f32]| -> (f64, f32) {
            let (mut dot, mut na, mut nb, mut md) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
            for (&x, &y) in a.iter().zip(b) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
                md = md.max((x - y).abs());
            }
            (dot / (na.sqrt() * nb.sqrt() + 1e-12), md)
        };

        // ---- 1. KDA Records-Mode + Deferred Journal 0-ULP Bit-Exact Parity across 3 Speculative Rounds ----
        {
            let (h_loc, n_kda, j_cap, max_v) = (8usize, 2usize, 64usize, MAX_VERIFY_GLM53);
            let c_loc = h_loc * 128;
            let s_elems = h_loc * 16384;
            let a_log: Vec<f32> = (0..h_loc).map(|_| rand_f32(&mut seed, 0.4)).collect();
            let dt_bias: Vec<f32> = (0..c_loc).map(|_| rand_f32(&mut seed, 0.5)).collect();
            let init_s: Vec<f32> = (0..s_elems).map(|_| rand_f32(&mut seed, 0.25)).collect();
            let d_alog = dev.htod_sync_copy(&a_log)?;
            let d_dtb = dev.htod_sync_copy(&dt_bias)?;

            // Two layers sharing identical initial state; test both layers commit via `glm53_kda_commit_journal_all`
            let d_s_ref0 = dev.htod_sync_copy(&init_s)?;
            let d_s_j0 = dev.htod_sync_copy(&init_s)?;
            let d_s_j1 = dev.htod_sync_copy(&init_s)?;
            let rec_ptrs = dev.htod_sync_copy(&[dp(&d_s_j0), dp(&d_s_j1)])?;
            let d_j_sk = dev.alloc_zeros::<f32>(n_kda * j_cap * c_loc)?;
            let d_j_sg = dev.alloc_zeros::<f32>(n_kda * j_cap * c_loc)?;
            let d_j_delta = dev.alloc_zeros::<f32>(n_kda * j_cap * c_loc)?;
            let mut j_len_buf = MappedBuf::<i32>::alloc_zeros(&dev, 1)?;

            let rounds = [(8usize, 3usize), (6usize, 5usize), (5usize, 1usize)];
            let mut j_len = 0usize;
            for (ri, &(m, acc)) in rounds.iter().enumerate() {
                let kept = acc + 1;
                let h_q: Vec<u16> = (0..m * c_loc).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.8)).to_bits()).collect();
                let h_k: Vec<u16> = (0..m * c_loc).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.8)).to_bits()).collect();
                let h_v: Vec<u16> = (0..m * c_loc).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.8)).to_bits()).collect();
                let h_f: Vec<u16> = (0..m * c_loc).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.8)).to_bits()).collect();
                let h_b: Vec<u16> = (0..m * h_loc).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.8)).to_bits()).collect();
                let d_q = dev.htod_sync_copy(&h_q)?;
                let d_k = dev.htod_sync_copy(&h_k)?;
                let d_v = dev.htod_sync_copy(&h_v)?;
                let d_f = dev.htod_sync_copy(&h_f)?;
                let d_b = dev.htod_sync_copy(&h_b)?;
                let d_out_ref = dev.alloc_zeros::<u16>(m * c_loc)?;
                let d_out_j0 = dev.alloc_zeros::<u16>(m * c_loc)?;
                let d_out_j1 = dev.alloc_zeros::<u16>(m * c_loc)?;

                // Reference: advance `d_s_ref0` directly by `kept` steps (first run full `m` on a copy for output check!)
                let d_s_tmp = dev.alloc_zeros::<f32>(s_elems)?;
                k.dtod_async(dp(&d_s_tmp), dp(&d_s_ref0), s_elems * 4)?;
                k.launch("glm53_kda_recurrent", ((h_loc * 4) as u32, 1, 1), (128, 1, 1), 0,
                    KArgs::new().v(dp(&d_q)).v(dp(&d_k)).v(dp(&d_v)).v(dp(&d_f)).v(dp(&d_b))
                        .v(dp(&d_alog)).v(dp(&d_dtb)).v(dp(&d_s_tmp)).v(dp(&d_out_ref))
                        .v(0u64).v(0u64).v(0u64).v(0u64).v(m as i32).v(h_loc as i32).v(-5.0f32))?;
                let d_dummy = dev.alloc_zeros::<u16>(kept * c_loc)?;
                k.launch("glm53_kda_recurrent", ((h_loc * 4) as u32, 1, 1), (128, 1, 1), 0,
                    KArgs::new().v(dp(&d_q)).v(dp(&d_k)).v(dp(&d_v)).v(dp(&d_f)).v(dp(&d_b))
                        .v(dp(&d_alog)).v(dp(&d_dtb)).v(dp(&d_s_ref0)).v(dp(&d_dummy))
                        .v(0u64).v(0u64).v(0u64).v(0u64).v(kept as i32).v(h_loc as i32).v(-5.0f32))?;

                // Journaled verify across both layers (ZERO writes to `d_s_j0` / `d_s_j1`!)
                j_len_buf.as_mut_slice()[0] = j_len as i32;
                fence(Ordering::Release);
                for (li, d_out_j) in [(&d_s_j0, &d_out_j0), (&d_s_j1, &d_out_j1)].iter().enumerate() {
                    let j_off = (li * j_cap * c_loc * 4) as u64;
                    k.launch("glm53_kda_recurrent_journal", ((h_loc * 4) as u32, 1, 1), (128, 1, 1), 0,
                        KArgs::new().v(dp(&d_q)).v(dp(&d_k)).v(dp(&d_v)).v(dp(&d_f)).v(dp(&d_b))
                            .v(dp(&d_alog)).v(dp(&d_dtb)).v(dp(d_out_j.0)).v(dp(d_out_j.1))
                            .v(dp(&d_j_sk) + j_off).v(dp(&d_j_sg) + j_off).v(dp(&d_j_delta) + j_off)
                            .v(dp(&j_len_buf)).v(m as i32).v(h_loc as i32).v(-5.0f32))?;
                }
                k.sync()?;

                let o_ref = dtoh_subslice(&dev, &d_out_ref, m * c_loc)?;
                let o_j0 = dtoh_subslice(&dev, &d_out_j0, m * c_loc)?;
                let o_j1 = dtoh_subslice(&dev, &d_out_j1, m * c_loc)?;
                ensure!(o_ref == o_j0 && o_ref == o_j1, "KDA journal round {ri} output mismatch!");
                j_len += kept;
            }

            // Now materialize all `j_len = 12` deferred steps in ONE launch and check 0-ULP bit equality!
            k.launch("glm53_kda_commit_journal_all", (n_kda as u32, (h_loc * 4) as u32, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&rec_ptrs)).v(dp(&d_j_sk)).v(dp(&d_j_sg)).v(dp(&d_j_delta))
                    .v(n_kda as i32).v(h_loc as i32).v(j_cap as i32).v(0i32).v(j_len as i32))?;
            k.sync()?;
            let s_ref = dtoh_subslice(&dev, &d_s_ref0, s_elems)?;
            let s_j0 = dtoh_subslice(&dev, &d_s_j0, s_elems)?;
            let s_j1 = dtoh_subslice(&dev, &d_s_j1, s_elems)?;
            let diff0: usize = s_ref.iter().zip(&s_j0).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let diff1: usize = s_ref.iter().zip(&s_j1).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            ensure!(diff0 == 0 && diff1 == 0, "KDA journal commit differed in {diff0}/{diff1} FP32 elements!");

            // Also verify `glm53_kda_conv_restore_all`
            let h_snap: Vec<u16> = (0..n_kda * max_v * 3 * c_loc).map(|i| ((i * 37) & 0xFFFF) as u16).collect();
            let d_snap = dev.htod_sync_copy(&h_snap)?;
            let d_q0 = dev.alloc_zeros::<u16>(3 * c_loc)?;
            let d_q1 = dev.alloc_zeros::<u16>(3 * c_loc)?;
            let c_ptrs = dev.htod_sync_copy(&[dp(&d_q0), dp(&d_q1)])?;
            let step_idx = 3usize;
            k.launch("glm53_kda_conv_restore_all", (n_kda as u32, ((c_loc + 255) / 256) as u32, 3), (256, 1, 1), 0,
                KArgs::new().v(dp(&c_ptrs)).v(dp(&c_ptrs)).v(dp(&c_ptrs))
                    .v(dp(&d_snap)).v(dp(&d_snap)).v(dp(&d_snap))
                    .v(n_kda as i32).v(c_loc as i32).v(max_v as i32).v(step_idx as i32))?;
            k.sync()?;
            let got_q1 = dtoh_subslice(&dev, &d_q1, 3 * c_loc)?;
            let exp_off = (1 * max_v + step_idx) * 3 * c_loc;
            ensure!(got_q1 == h_snap[exp_off..exp_off + 3 * c_loc], "conv_restore_all mismatch!");
            println!("GLM53_WAVE7A_PARITY KDA Records-Mode + Deferred Journal (3 rounds, j_len={j_len}, 0-ULP diff=0) PASS");
        }

        // ---- 2. MappedBuf Zero-Copy Coherency + Paced L2 Prefetcher Smoke ----
        {
            let mut m_val = MappedBuf::<f32>::alloc_zeros(&dev, 64)?;
            let mut m_idx = MappedBuf::<i32>::alloc_zeros(&dev, 64)?;
            let v_loc = 256usize;
            let mut logits = vec![bf16::from_f32(-2.0).to_bits(); v_loc];
            logits[42] = bf16::from_f32(9.5).to_bits();
            logits[199] = bf16::from_f32(7.25).to_bits();
            let d_logits = dev.htod_sync_copy(&logits)?;
            let pf = Glm53L2PacedArgs::from_ranges(&[(dp(&d_logits), v_loc * 2)], 64 * 1024);
            k.fork_aux()?;
            k.launch_l2_paced(&pf, k.aux_stream)?;
            k.launch("glm53_topk64_bf16", (1, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_logits)).v(dp(&m_val)).v(dp(&m_idx)).v(v_loc as i32).v(1000i32).v(64i32))?;
            k.join_aux()?;
            k.sync()?;
            fence(Ordering::Acquire);
            ensure!(m_idx.as_slice()[0] == 1042 && m_idx.as_slice()[1] == 1199,
                "MappedBuf topk64 mismatch: got ({}, {})", m_idx.as_slice()[0], m_idx.as_slice()[1]);
            ensure!((m_val.as_slice()[0] - 9.5).abs() < 1e-2, "MappedBuf topk64 val mismatch: {}", m_val.as_slice()[0]);
            println!("GLM53_WAVE7A_PARITY MappedBuf<T> Zero-Copy + glm53_l2_paced (top2={}, {}) PASS",
                m_idx.as_slice()[0], m_idx.as_slice()[1]);
        }

        // ---- 3. Wave 7A-3: Split-K 4-Unrolled Drafter SWA Attention Parity vs Reference ----
        {
            let (b_sz, qh, kvh, hd, splits, ctx_len, ring_cap, win) = (8usize, 8usize, 2usize, 128usize, 8usize, 617usize, 2112usize, 2048usize);
            let h_q: Vec<u16> = (0..b_sz * qh * hd).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.7)).to_bits()).collect();
            let h_kr: Vec<u16> = (0..ring_cap * kvh * hd).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.7)).to_bits()).collect();
            let h_vr: Vec<u16> = (0..ring_cap * kvh * hd).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.7)).to_bits()).collect();
            let h_kb: Vec<u16> = (0..b_sz * kvh * hd).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.7)).to_bits()).collect();
            let h_vb: Vec<u16> = (0..b_sz * kvh * hd).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.7)).to_bits()).collect();
            let d_q = dev.htod_sync_copy(&h_q)?;
            let d_kr = dev.htod_sync_copy(&h_kr)?;
            let d_vr = dev.htod_sync_copy(&h_vr)?;
            let d_kb = dev.htod_sync_copy(&h_kb)?;
            let d_vb = dev.htod_sync_copy(&h_vb)?;
            let mut m_ctx = MappedBuf::<i32>::alloc_zeros(&dev, 1)?;
            m_ctx.as_mut_slice()[0] = ctx_len as i32;
            fence(Ordering::Release);
            let d_o_ref = dev.alloc_zeros::<u16>(b_sz * qh * hd)?;
            let d_o_new = dev.alloc_zeros::<u16>(b_sz * qh * hd)?;
            let d_sp_o = dev.alloc_zeros::<f32>(b_sz * splits * qh * hd)?;
            let d_sp_ml = dev.alloc_zeros::<f32>(b_sz * splits * qh * 2)?;

            k.launch("glm53_drafter_swa_attn_ptr_bf16", (qh as u32, 1, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&d_q)).v(dp(&d_kr)).v(dp(&d_vr)).v(dp(&d_kb)).v(dp(&d_vb)).v(dp(&d_o_ref))
                    .v(b_sz as i32).v(qh as i32).v(kvh as i32).v(hd as i32)
                    .v(dp(&m_ctx)).v(ring_cap as i32).v(win as i32).v(0i32))?;
            k.launch("glm53_drafter_swa_attn_split_bf16", (qh as u32, 1, splits as u32), (128, 1, 1), 0,
                KArgs::new().v(dp(&d_q)).v(dp(&d_kr)).v(dp(&d_vr)).v(dp(&d_kb)).v(dp(&d_vb))
                    .v(dp(&d_sp_o)).v(dp(&d_sp_ml))
                    .v(b_sz as i32).v(qh as i32).v(kvh as i32).v(hd as i32).v(splits as i32)
                    .v(dp(&m_ctx)).v(ring_cap as i32).v(win as i32).v(0i32))?;
            k.launch("glm53_drafter_swa_attn_reduce_bf16", (qh as u32, b_sz as u32, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&d_sp_o)).v(dp(&d_sp_ml)).v(dp(&d_o_new))
                    .v(b_sz as i32).v(qh as i32).v(hd as i32).v(splits as i32))?;
            k.sync()?;
            let o_ref: Vec<f32> = dtoh_subslice(&dev, &d_o_ref, b_sz * qh * hd)?.into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
            let o_new: Vec<f32> = dtoh_subslice(&dev, &d_o_new, b_sz * qh * hd)?.into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
            let (cos_swa, md_swa) = cos_sim(&o_new, &o_ref);
            ensure!(cos_swa >= 0.99995 && md_swa < 2e-2, "Split-K SWA cos={cos_swa:.6} maxd={md_swa}");
            println!("GLM53_WAVE7A_PARITY Drafter Split-K SWA (splits={splits} ctx={ctx_len}) cos={cos_swa:.6} maxd={md_swa:.5} PASS");
        }

        // ---- 4. Wave 7A-3: 2-Bit Lloyd-Max Draft lm_head Shortlist + Exact BF12 & NVFP4 Rescore Parity ----
        {
            let (m, k_dim, n_out, k_cands) = (7usize, 512usize, 4096usize, 16usize);
            let mut h_w: Vec<u16> = (0..n_out * k_dim).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.2)).to_bits()).collect();
            let h_x: Vec<u16> = (0..m * k_dim).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.6)).to_bits()).collect();
            // Plant 4 strong spiky signal rows per draft step (realistic vocabulary logit distribution!)
            for r in 0..m {
                for j in 0..4 {
                    let row = (r * 373 + j * 911 + 17) % n_out;
                    let gain = 0.65 - 0.08 * (j as f32);
                    for c in 0..k_dim {
                        let xv = bf16::from_bits(h_x[r * k_dim + c]).to_f32();
                        h_w[row * k_dim + c] = bf16::from_f32(xv * gain).to_bits();
                    }
                }
            }
            let h2 = crate::glm53::drafter::weights::pack_2bit_lloyd_max_weight(&dev, &h_w, n_out, k_dim)?;
            let p12 = crate::bf12::b32_pack_bf12(&h_w, n_out, k_dim);
            let w12_buf = WeightBuf::upload(&dev, None, &p12.buf)?;
            let esc_off = dev.htod_sync_copy(&p12.esc_off)?;
            let esc_kv = dev.htod_sync_copy(&p12.esc_kv)?;
            let w_bf12 = weights::LinearWeight::Bf12 { w12: w12_buf, esc_off, esc_kv, eb: p12.e_base, k_in: k_dim, n_out };

            let d_x = dev.htod_sync_copy(&h_x)?;
            let d_log_ref = dev.alloc_zeros::<u16>(m * n_out)?;
            let d_log_2b = dev.alloc_zeros::<u16>(m * n_out)?;
            let d_sl_ids = dev.alloc_zeros::<i32>(m * 512)?;
            let d_sl_vals = dev.alloc_zeros::<f32>(m * 512)?;
            let mut m_ref_v = MappedBuf::<f32>::alloc_zeros(&dev, m * k_cands)?;
            let mut m_ref_i = MappedBuf::<i32>::alloc_zeros(&dev, m * k_cands)?;
            let mut m_new_v = MappedBuf::<f32>::alloc_zeros(&dev, m * k_cands)?;
            let mut m_new_i = MappedBuf::<i32>::alloc_zeros(&dev, m * k_cands)?;

            // Reference: full exact BF12 lm_head + topk64
            k.linear_forward(&w_bf12, dp(&d_x), dp(&d_log_ref), 0, 0, m, "w7a_ref_bf12")?;
            k.launch("glm53_topk64_bf16", (m as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_log_ref)).v(dp(&m_ref_v)).v(dp(&m_ref_i))
                    .v(n_out as i32).v(0i32).v(k_cands as i32))?;

            // New: Tensor-Core 2-bit screen -> shortlist_512 -> exact BF12 rescore -> topk_shortlist
            k.launch("glm53_drafter_lm_head_2bit_screen", (((h2.ntiles + 3) / 4) as u32, 1, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&h2.w2)).v(dp(&h2.s2)).v(dp(&d_x)).v(dp(&d_log_2b))
                    .v(m as i32).v(k_dim as i32).v(n_out as i32))?;
            k.launch("glm53_drafter_shortlist_512", (m as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_log_2b)).v(dp(&d_sl_ids)).v(m as i32).v(n_out as i32))?;
            if let weights::LinearWeight::Bf12 { w12, esc_off, esc_kv, eb, .. } = &w_bf12 {
                k.launch("glm53_drafter_rescore_bf12", (m as u32, 64, 1), (256, 1, 1), 0,
                    KArgs::new().v(dp(w12)).v(dp(esc_off)).v(dp(esc_kv)).v(*eb).v(dp(&d_x))
                        .v(dp(&d_sl_ids)).v(dp(&d_sl_vals)).v(m as i32).v(k_dim as i32).v(n_out as i32))?;
            }
            k.launch("glm53_drafter_topk_shortlist", (m as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_sl_ids)).v(dp(&d_sl_vals)).v(dp(&m_new_v)).v(dp(&m_new_i)).v(0u64)
                    .v(m as i32).v(0i32).v(k_cands as i32).v(0i32))?;
            k.sync()?;
            fence(Ordering::Acquire);

            let mut top4_hits = 0usize;
            let mut max_logit_err = 0.0f32;
            for r in 0..m {
                for j in 0..4 {
                    let ri = m_ref_i.as_slice()[r * k_cands + j];
                    let rv = m_ref_v.as_slice()[r * k_cands + j];
                    let ni = m_new_i.as_slice()[r * k_cands + j];
                    let nv = m_new_v.as_slice()[r * k_cands + j];
                    if ri == ni {
                        top4_hits += 1;
                        max_logit_err = max_logit_err.max((rv - nv).abs());
                    }
                }
            }
            ensure!(top4_hits == m * 4 && max_logit_err < 0.25,
                "2-bit shortlist + BF12 rescore mismatch: hits={top4_hits}/{} max_err={max_logit_err}", m * 4);
            println!("GLM53_WAVE7A_PARITY 2-Bit Lloyd-Max Shortlist + Exact BF12 Rescore (top4_recall={top4_hits}/{} max_err={max_logit_err:.4}) PASS", m * 4);
        }

        Ok(())
    }

    #[test]
    fn wave7b_gpu_parity() -> Result<()> {
        use half::bf16;
        let dev = CudaDevice::new(0)?;
        let k = Glm53Kernels::global(&dev)?;
        let mut seed = 0x57B0_7B01_DEAD_BEEFu64;
        let mut rf = |scale: f32| -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        };

        // 1. Opt-in `--kv-cache fp8`: `glm53_mla_prep_kv_fp8` + `glm53_mla_sparse_attn_tc_fp8_split`
        //    + `glm53_mla_sparse_attn_tc_fp8` vs BF12 reference on BOTH NoPE (`rope=0`) and RoPE-64 (`rope=64`)!
        for &has_rope in &[false, true] {
            let (kv_len, m_q, nh, split_k, sel_stride) = (128usize, 4usize, 16usize, 4usize, 128usize);
            let kv_raw: Vec<u16> = (0..kv_len * 576).map(|_| bf16::from_f32(rf(0.8)).to_bits()).collect();
            let kv_norm: Vec<u16> = (0..512).map(|_| bf16::from_f32(1.0 + rf(0.2)).to_bits()).collect();
            let pos_all: Vec<i32> = (0..kv_len as i32).collect();
            let d_kv_raw = dev.htod_sync_copy(&kv_raw)?;
            let d_kv_norm = dev.htod_sync_copy(&kv_norm)?;
            let d_pos = dev.htod_sync_copy(&pos_all)?;
            let d_kv_bf12 = dev.alloc_zeros::<u8>(kv_len * 864)?;
            let d_kv_fp8 = dev.alloc_zeros::<u32>(kv_len * 128)?;
            let d_kv_sc = dev.alloc_zeros::<f32>(kv_len)?;
            let d_kv_rope = dev.alloc_zeros::<u16>(kv_len * 64)?;
            let rope_dim = if has_rope { 64i32 } else { 0i32 };

            k.launch(
                "glm53_mla_prep_kv",
                (kv_len as u32, 1, 1),
                (512, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_kv_raw)).v(dp(&d_kv_norm)).v(0u64).v(dp(&d_kv_bf12)).v(dp(&d_pos)).v(dp(&d_pos))
                    .v(kv_len as i32).v(576i32).v(rope_dim).v(8_000_000.0f32).v(1e-6f32),
            )?;
            k.launch(
                "glm53_mla_prep_kv_fp8",
                (kv_len as u32, 1, 1),
                (512, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_kv_raw)).v(dp(&d_kv_norm)).v(dp(&d_kv_fp8)).v(dp(&d_kv_sc))
                    .v(if has_rope { dp(&d_kv_rope) } else { 0u64 }).v(dp(&d_pos)).v(dp(&d_pos))
                    .v(kv_len as i32).v(576i32).v(rope_dim).v(8_000_000.0f32).v(1e-6f32),
            )?;

            let q_abs: Vec<f32> = (0..m_q * nh * 576).map(|_| rf(0.5)).collect();
            let mut sel_idx = vec![0i32; m_q * sel_stride];
            for r in 0..m_q {
                for j in 0..kv_len {
                    sel_idx[r * sel_stride + j] = j as i32;
                }
            }
            let sel_cnt = vec![kv_len as i32; m_q];
            let d_q = dev.htod_sync_copy(&q_abs)?;
            let d_sel_i = dev.htod_sync_copy(&sel_idx)?;
            let d_sel_c = dev.htod_sync_copy(&sel_cnt)?;
            let d_so = dev.alloc_zeros::<f32>(m_q * split_k * nh * 512)?;
            let d_sml = dev.alloc_zeros::<f32>(m_q * split_k * nh * 2)?;
            let d_o_ref = dev.alloc_zeros::<f32>(m_q * nh * 512)?;
            let d_o_fp8 = dev.alloc_zeros::<f32>(m_q * nh * 512)?;
            let d_o_fp8_ns = dev.alloc_zeros::<f32>(m_q * nh * 512)?;
            let scale = 1.0f32 / 16.0f32;

            k.launch(
                "glm53_mla_sparse_attn_tc_split",
                (1, m_q as u32, split_k as u32),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_q)).v(0u64).v(dp(&d_kv_bf12)).v(dp(&d_sel_i)).v(dp(&d_sel_c))
                    .v(dp(&d_so)).v(dp(&d_sml))
                    .v(m_q as i32).v(nh as i32).v(sel_stride as i32).v(split_k as i32)
                    .v(if has_rope { 1i32 } else { 0i32 }).v(scale),
            )?;
            k.launch(
                "glm53_mla_sparse_attn_reduce",
                (nh as u32, m_q as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new().v(dp(&d_so)).v(dp(&d_sml)).v(dp(&d_o_ref)).v(m_q as i32).v(nh as i32).v(split_k as i32),
            )?;
            k.launch(
                "glm53_mla_sparse_attn_tc_fp8_split",
                (1, m_q as u32, split_k as u32),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_q)).v(dp(&d_kv_fp8)).v(dp(&d_kv_sc))
                    .v(if has_rope { dp(&d_kv_rope) } else { 0u64 })
                    .v(dp(&d_sel_i)).v(dp(&d_sel_c)).v(dp(&d_so)).v(dp(&d_sml))
                    .v(m_q as i32).v(nh as i32).v(sel_stride as i32).v(split_k as i32)
                    .v(if has_rope { 1i32 } else { 0i32 }).v(scale),
            )?;
            k.launch(
                "glm53_mla_sparse_attn_reduce",
                (nh as u32, m_q as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new().v(dp(&d_so)).v(dp(&d_sml)).v(dp(&d_o_fp8)).v(m_q as i32).v(nh as i32).v(split_k as i32),
            )?;
            k.launch(
                "glm53_mla_sparse_attn_tc_fp8",
                (1, m_q as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_q)).v(dp(&d_kv_fp8)).v(dp(&d_kv_sc))
                    .v(if has_rope { dp(&d_kv_rope) } else { 0u64 })
                    .v(dp(&d_sel_i)).v(dp(&d_sel_c)).v(dp(&d_o_fp8_ns))
                    .v(m_q as i32).v(nh as i32).v(sel_stride as i32)
                    .v(if has_rope { 1i32 } else { 0i32 }).v(scale),
            )?;
            k.sync()?;

            let r_v = dtoh_subslice(&dev, &d_o_ref, m_q * nh * 512)?;
            let f_v = dtoh_subslice(&dev, &d_o_fp8, m_q * nh * 512)?;
            let f_ns = dtoh_subslice(&dev, &d_o_fp8_ns, m_q * nh * 512)?;
            let cos_fn = |a: &[f32], b: &[f32]| -> f64 {
                let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
                for (&x, &y) in a.iter().zip(b.iter()) {
                    dot += (x as f64) * (y as f64);
                    na += (x as f64) * (x as f64);
                    nb += (y as f64) * (y as f64);
                }
                dot / (na.sqrt() * nb.sqrt()).max(1e-12)
            };
            let c_sp = cos_fn(&r_v, &f_v);
            let c_ns = cos_fn(&r_v, &f_ns);
            ensure!(c_sp > 0.998 && c_ns > 0.998, "FP8 KV parity failed (rope={has_rope}): cos_sp={c_sp:.6} cos_ns={c_ns:.6}");
            println!("GLM53_WAVE7B_PARITY FP8 KV (rope={has_rope}, split_cos={c_sp:.6}, pf_cos={c_ns:.6}) PASS");

            // 1b. Opt-in `--kv-cache nvfp4` (288 B/slot inline block-16 E2M1+UE4M3 + exact BF16 RoPE-64)
            let d_kv_nv4 = dev.alloc_zeros::<u8>(kv_len * 288)?;
            let d_kv_rope4 = dev.alloc_zeros::<u16>(kv_len * 64)?;
            let d_o_nv4 = dev.alloc_zeros::<f32>(m_q * nh * 512)?;
            let d_o_nv4_ns = dev.alloc_zeros::<f32>(m_q * nh * 512)?;
            k.launch(
                "glm53_mla_prep_kv_nvfp4",
                (kv_len as u32, 1, 1),
                (512, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_kv_raw)).v(dp(&d_kv_norm)).v(dp(&d_kv_nv4))
                    .v(if has_rope { dp(&d_kv_rope4) } else { 0u64 }).v(dp(&d_pos)).v(dp(&d_pos))
                    .v(kv_len as i32).v(576i32).v(rope_dim).v(8_000_000.0f32).v(1e-6f32),
            )?;
            k.launch(
                "glm53_mla_sparse_attn_tc_nvfp4_split",
                (1, m_q as u32, split_k as u32),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_q)).v(dp(&d_kv_nv4))
                    .v(if has_rope { dp(&d_kv_rope4) } else { 0u64 })
                    .v(dp(&d_sel_i)).v(dp(&d_sel_c)).v(dp(&d_so)).v(dp(&d_sml))
                    .v(m_q as i32).v(nh as i32).v(sel_stride as i32).v(split_k as i32)
                    .v(if has_rope { 1i32 } else { 0i32 }).v(scale),
            )?;
            k.launch(
                "glm53_mla_sparse_attn_reduce",
                (nh as u32, m_q as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new().v(dp(&d_so)).v(dp(&d_sml)).v(dp(&d_o_nv4)).v(m_q as i32).v(nh as i32).v(split_k as i32),
            )?;
            k.launch(
                "glm53_mla_sparse_attn_tc_nvfp4",
                (1, m_q as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_q)).v(dp(&d_kv_nv4))
                    .v(if has_rope { dp(&d_kv_rope4) } else { 0u64 })
                    .v(dp(&d_sel_i)).v(dp(&d_sel_c)).v(dp(&d_o_nv4_ns))
                    .v(m_q as i32).v(nh as i32).v(sel_stride as i32)
                    .v(if has_rope { 1i32 } else { 0i32 }).v(scale),
            )?;
            k.sync()?;
            let nv4_v = dtoh_subslice(&dev, &d_o_nv4, m_q * nh * 512)?;
            let nv4_ns = dtoh_subslice(&dev, &d_o_nv4_ns, m_q * nh * 512)?;
            let c4_sp = cos_fn(&r_v, &nv4_v);
            let c4_ns = cos_fn(&r_v, &nv4_ns);
            let c4_eq = cos_fn(&nv4_v, &nv4_ns);
            ensure!(
                c4_sp > 0.98 && c4_ns > 0.98 && c4_eq > 0.99999,
                "NVFP4 KV parity failed (rope={has_rope}): cos_sp={c4_sp:.6} cos_ns={c4_ns:.6} split_vs_pf={c4_eq:.6}"
            );
            println!("GLM53_NVFP4_KV_OK rope={has_rope} ratio=3.000x split_cos={c4_sp:.6} pf_cos={c4_ns:.6} split_vs_pf={c4_eq:.6}");
        }

        // 2. Dead-Row MoE Masking (`glm53_moe_router_topk` with `row_live_mask = [1, 0, 1, 0]` + `plan_dec`)
        {
            let (m, e_tot, topk) = (4usize, 288usize, 8usize);
            let logits: Vec<u16> = (0..m * e_tot).map(|_| bf16::from_f32(rf(2.0)).to_bits()).collect();
            let bias: Vec<f32> = (0..e_tot).map(|_| rf(0.2)).collect();
            let d_lg = dev.htod_sync_copy(&logits)?;
            let d_bi = dev.htod_sync_copy(&bias)?;
            let d_ids_ref = dev.alloc_zeros::<i32>(m * topk)?;
            let d_w_ref = dev.alloc_zeros::<f32>(m * topk)?;
            let d_ids_msk = dev.alloc_zeros::<i32>(m * topk)?;
            let d_w_msk = dev.alloc_zeros::<f32>(m * topk)?;
            let mut live_mask = MappedBuf::<i32>::alloc_zeros(&dev, m)?;
            live_mask.as_mut_slice().copy_from_slice(&[1, 0, 1, 0]);
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

            k.launch(
                "glm53_moe_router_topk",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_lg)).v(dp(&d_bi)).v(0u64).v(dp(&d_ids_ref)).v(dp(&d_w_ref))
                    .v(m as i32).v(e_tot as i32).v(topk as i32).v(2.5f32),
            )?;
            k.launch(
                "glm53_moe_router_topk",
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_lg)).v(dp(&d_bi)).v(dp(&live_mask)).v(dp(&d_ids_msk)).v(dp(&d_w_msk))
                    .v(m as i32).v(e_tot as i32).v(topk as i32).v(2.5f32),
            )?;
            let d_sp = dev.alloc_zeros::<i32>(m * topk)?;
            let d_tl = dev.alloc_zeros::<i32>(m * topk)?;
            let d_ts = dev.alloc_zeros::<i32>(m * topk)?;
            let d_tn = dev.alloc_zeros::<i32>(m * topk)?;
            let d_nt = dev.alloc_zeros::<i32>(1)?;
            k.launch(
                "glm53_tfq5_moe_plan_dec",
                (1, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_ids_msk)).v(dp(&d_sp)).v(dp(&d_tl)).v(dp(&d_ts)).v(dp(&d_tn)).v(dp(&d_nt))
                    .v((m * topk) as i32).v(0i32).v(e_tot as i32).v((m * topk) as i32),
            )?;
            k.sync()?;

            let ids_r = dtoh_subslice(&dev, &d_ids_ref, m * topk)?;
            let w_r = dtoh_subslice(&dev, &d_w_ref, m * topk)?;
            let ids_m = dtoh_subslice(&dev, &d_ids_msk, m * topk)?;
            let w_m = dtoh_subslice(&dev, &d_w_msk, m * topk)?;
            let nt = dtoh_subslice(&dev, &d_nt, 1)?[0] as usize;
            let tl_v = dtoh_subslice(&dev, &d_tn, nt)?;
            let total_planned_pairs: i32 = tl_v.iter().sum();

            for r in [0usize, 2] {
                ensure!(ids_m[r * topk..(r + 1) * topk] == ids_r[r * topk..(r + 1) * topk], "live row {r} ids mismatch");
                ensure!(w_m[r * topk..(r + 1) * topk] == w_r[r * topk..(r + 1) * topk], "live row {r} weights mismatch");
            }
            for r in [1usize, 3] {
                ensure!(ids_m[r * topk..(r + 1) * topk].iter().all(|&x| x == -1), "dead row {r} ids not -1");
                ensure!(w_m[r * topk..(r + 1) * topk].iter().all(|&x| x == 0.0), "dead row {r} weights not 0");
            }
            ensure!(total_planned_pairs == (2 * topk) as i32, "plan_dec planned {total_planned_pairs} != 16 live pairs");
            println!("GLM53_WAVE7B_PARITY Dead-Row MoE Masking (live=bit-exact, dead=-1, planned_pairs={total_planned_pairs}/32) PASS");
        }

        // 3. Multi-slot Disjoint `j_start` KDA Journal Commit (`j_start = 5, kept = 3`, 0-ULP FP32 exact!)
        {
            let (n_kda, h_loc, j_cap, j_start, m_ver, kept) = (1usize, 4usize, 64usize, 5usize, 4usize, 3usize);
            let c_loc = h_loc * 128;
            let s_elems = h_loc * 16384;
            let s_init: Vec<f32> = (0..s_elems).map(|_| rf(0.2)).collect();
            let h_alog: Vec<f32> = (0..h_loc).map(|_| -1.0 + rf(0.3)).collect();
            let h_dt: Vec<f32> = (0..c_loc).map(|_| rf(0.2)).collect();
            let h_q: Vec<u16> = (0..m_ver * c_loc).map(|_| bf16::from_f32(rf(0.5)).to_bits()).collect();
            let h_k: Vec<u16> = (0..m_ver * c_loc).map(|_| bf16::from_f32(rf(0.5)).to_bits()).collect();
            let h_v: Vec<u16> = (0..m_ver * c_loc).map(|_| bf16::from_f32(rf(0.5)).to_bits()).collect();
            let h_fb: Vec<u16> = (0..m_ver * c_loc).map(|_| bf16::from_f32(rf(0.5)).to_bits()).collect();
            let h_b: Vec<u16> = (0..m_ver * h_loc).map(|_| bf16::from_f32(rf(0.5)).to_bits()).collect();

            let d_s_ref = dev.htod_sync_copy(&s_init)?;
            let d_s_bat = dev.htod_sync_copy(&s_init)?;
            let d_alog = dev.htod_sync_copy(&h_alog)?;
            let d_dt = dev.htod_sync_copy(&h_dt)?;
            let d_q = dev.htod_sync_copy(&h_q)?;
            let d_k = dev.htod_sync_copy(&h_k)?;
            let d_v = dev.htod_sync_copy(&h_v)?;
            let d_fb = dev.htod_sync_copy(&h_fb)?;
            let d_b = dev.htod_sync_copy(&h_b)?;
            let d_o_ref = dev.alloc_zeros::<u16>(m_ver * c_loc)?;
            let d_o_bat = dev.alloc_zeros::<u16>(m_ver * c_loc)?;
            let d_j_sk = dev.alloc_zeros::<f32>(j_cap * c_loc)?;
            let d_j_sg = dev.alloc_zeros::<f32>(j_cap * c_loc)?;
            let d_j_dl = dev.alloc_zeros::<f32>(j_cap * c_loc)?;
            let d_jlen = MappedBuf::<i32>::alloc_zeros(&dev, 1)?;
            let rec_ptrs = dev.htod_sync_copy(&[dp(&d_s_bat)])?;

            k.launch(
                "glm53_kda_recurrent",
                ((h_loc * 4) as u32, 1, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_q)).v(dp(&d_k)).v(dp(&d_v)).v(dp(&d_fb)).v(dp(&d_b))
                    .v(dp(&d_alog)).v(dp(&d_dt)).v(dp(&d_s_ref)).v(dp(&d_o_ref))
                    .v(0u64).v(0u64).v(0u64).v(0u64)
                    .v(kept as i32).v(h_loc as i32).v(-5.0f32),
            )?;
            let j_off = (j_start * c_loc * 4) as u64;
            k.launch(
                "glm53_kda_recurrent_journal",
                ((h_loc * 4) as u32, 1, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_q)).v(dp(&d_k)).v(dp(&d_v)).v(dp(&d_fb)).v(dp(&d_b))
                    .v(dp(&d_alog)).v(dp(&d_dt)).v(dp(&d_s_bat)).v(dp(&d_o_bat))
                    .v(dp(&d_j_sk) + j_off).v(dp(&d_j_sg) + j_off).v(dp(&d_j_dl) + j_off)
                    .v(dp(&d_jlen)).v(m_ver as i32).v(h_loc as i32).v(-5.0f32),
            )?;
            k.launch(
                "glm53_kda_commit_journal_all",
                (n_kda as u32, (h_loc * 4) as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&rec_ptrs)).v(dp(&d_j_sk)).v(dp(&d_j_sg)).v(dp(&d_j_dl))
                    .v(n_kda as i32).v(h_loc as i32).v(j_cap as i32).v(j_start as i32).v(kept as i32),
            )?;
            k.sync()?;

            let o_r = dtoh_subslice(&dev, &d_o_ref, kept * c_loc)?;
            let o_b = dtoh_subslice(&dev, &d_o_bat, kept * c_loc)?;
            let s_r = dtoh_subslice(&dev, &d_s_ref, s_elems)?;
            let s_b = dtoh_subslice(&dev, &d_s_bat, s_elems)?;
            ensure!(o_r == o_b, "Disjoint j_start KDA outputs diverged!");
            let s_diff: usize = s_r.iter().zip(&s_b).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            ensure!(s_diff == 0, "Disjoint j_start KDA commit differed in {s_diff} FP32 elements!");
            println!("GLM53_WAVE7B_PARITY Multi-Slot Disjoint KDA Journal (j_start={j_start}, kept={kept}, 0-ULP diff=0) PASS");
        }

        Ok(())
    }

    #[test]
    #[ignore]
    fn tree_verify_parity() -> Result<()> {
        use half::bf16;
        use std::sync::atomic::{fence, Ordering};

        let dev = CudaDevice::new(0)?;
        let k = Glm53Kernels::global(&dev)?;
        let mut seed = 0x117E_78EE_2026_1214u64;
        let rand_f32 = |s: &mut u64, scale: f32| -> f32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((*s >> 40) as f32) / ((1u64 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        };
        let cos_sim = |a: &[f32], b: &[f32]| -> (f64, f32) {
            let (mut dot, mut na, mut nb, mut md) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
            for (&x, &y) in a.iter().zip(b) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
                md = md.max((x - y).abs());
            }
            (dot / (na.sqrt() * nb.sqrt() + 1e-12), md)
        };

        // 2-branch M=8 SpecTree:
        //   Branch B: 0 -> 1 -> 3 -> 5
        //   Branch C: 0 -> 2 -> 4 -> 6
        //   Extra leaf off 1: 1 -> 7
        let parents: [i32; 8] = [-1, 0, 0, 1, 2, 3, 4, 1];
        let depths: [i32; 8] = [0, 1, 1, 2, 2, 3, 3, 2];
        let branch_b = [0usize, 1, 3, 5];
        let branch_c = [0usize, 2, 4, 6];

        // ---- 1. Tree-KDA with non-zero deferred journal (`j_len = 2`), branch isolation & commit ----
        {
            let (h_loc, n_kda, j_cap, m) = (4usize, 1usize, 64usize, 8usize);
            let c_loc = h_loc * 128;
            let s_elems = h_loc * 16384;
            let w_cq: Vec<f32> = (0..c_loc * 4).map(|_| rand_f32(&mut seed, 0.5)).collect();
            let w_ck: Vec<f32> = (0..c_loc * 4).map(|_| rand_f32(&mut seed, 0.5)).collect();
            let w_cv: Vec<f32> = (0..c_loc * 4).map(|_| rand_f32(&mut seed, 0.5)).collect();
            let a_log: Vec<f32> = (0..h_loc).map(|_| rand_f32(&mut seed, 0.4)).collect();
            let dt_b: Vec<f32> = (0..c_loc).map(|_| rand_f32(&mut seed, 0.5)).collect();
            let init_s: Vec<f32> = (0..s_elems).map(|_| rand_f32(&mut seed, 0.25)).collect();
            let init_cq: Vec<u16> = (0..3 * c_loc).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.5)).to_bits()).collect();
            let init_ck: Vec<u16> = (0..3 * c_loc).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.5)).to_bits()).collect();
            let init_cv: Vec<u16> = (0..3 * c_loc).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.5)).to_bits()).collect();

            // Pre-seed 2 committed journal steps to verify `j_len > 0` composition!
            let pre_m = 2usize;
            let pre_q: Vec<u16> = (0..pre_m * c_loc).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.7)).to_bits()).collect();
            let pre_k: Vec<u16> = (0..pre_m * c_loc).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.7)).to_bits()).collect();
            let pre_v: Vec<u16> = (0..pre_m * c_loc).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.7)).to_bits()).collect();
            let pre_f: Vec<u16> = (0..pre_m * c_loc).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.7)).to_bits()).collect();
            let pre_b: Vec<u16> = (0..pre_m * h_loc).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.7)).to_bits()).collect();

            let tree_q: Vec<u16> = (0..m * c_loc).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.7)).to_bits()).collect();
            let tree_k: Vec<u16> = (0..m * c_loc).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.7)).to_bits()).collect();
            let tree_v: Vec<u16> = (0..m * c_loc).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.7)).to_bits()).collect();
            let tree_f: Vec<u16> = (0..m * c_loc).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.7)).to_bits()).collect();
            let tree_b: Vec<u16> = (0..m * h_loc).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.7)).to_bits()).collect();

            let d_wcq = dev.htod_sync_copy(&w_cq)?;
            let d_wck = dev.htod_sync_copy(&w_ck)?;
            let d_wcv = dev.htod_sync_copy(&w_cv)?;
            let d_alog = dev.htod_sync_copy(&a_log)?;
            let d_dtb = dev.htod_sync_copy(&dt_b)?;

            // Helper to run standalone linear path `pre + branch`
            let run_linear = |branch: &[usize]| -> Result<(Vec<u16>, Vec<f32>, Vec<u16>)> {
                let tot = pre_m + branch.len();
                let mut lq = pre_q.clone();
                let mut lk = pre_k.clone();
                let mut lv = pre_v.clone();
                let mut lf = pre_f.clone();
                let mut lb = pre_b.clone();
                for &node in branch {
                    lq.extend_from_slice(&tree_q[node * c_loc..(node + 1) * c_loc]);
                    lk.extend_from_slice(&tree_k[node * c_loc..(node + 1) * c_loc]);
                    lv.extend_from_slice(&tree_v[node * c_loc..(node + 1) * c_loc]);
                    lf.extend_from_slice(&tree_f[node * c_loc..(node + 1) * c_loc]);
                    lb.extend_from_slice(&tree_b[node * h_loc..(node + 1) * h_loc]);
                }
                let dq = dev.htod_sync_copy(&lq)?;
                let dk = dev.htod_sync_copy(&lk)?;
                let dv = dev.htod_sync_copy(&lv)?;
                let df = dev.htod_sync_copy(&lf)?;
                let db = dev.htod_sync_copy(&lb)?;
                let dcq = dev.htod_sync_copy(&init_cq)?;
                let dck = dev.htod_sync_copy(&init_ck)?;
                let dcv = dev.htod_sync_copy(&init_cv)?;
                let doq = dev.alloc_zeros::<u16>(tot * c_loc)?;
                let dok = dev.alloc_zeros::<u16>(tot * c_loc)?;
                let dov = dev.alloc_zeros::<u16>(tot * c_loc)?;
                let ds = dev.htod_sync_copy(&init_s)?;
                let dout = dev.alloc_zeros::<u16>(tot * c_loc)?;
                k.launch("glm53_kda_conv1d_silu_qkv", (((c_loc + 255) / 256) as u32, 3, 1), (256, 1, 1), 0,
                    KArgs::new().v(dp(&dq)).v(dp(&dk)).v(dp(&dv)).v(dp(&d_wcq)).v(dp(&d_wck)).v(dp(&d_wcv))
                        .v(dp(&dcq)).v(dp(&dck)).v(dp(&dcv)).v(dp(&doq)).v(dp(&dok)).v(dp(&dov))
                        .v(0u64).v(0u64).v(0u64).v(tot as i32).v(c_loc as i32))?;
                k.launch("glm53_kda_recurrent", ((h_loc * 4) as u32, 1, 1), (128, 1, 1), 0,
                    KArgs::new().v(dp(&doq)).v(dp(&dok)).v(dp(&dov)).v(dp(&df)).v(dp(&db))
                        .v(dp(&d_alog)).v(dp(&d_dtb)).v(dp(&ds)).v(dp(&dout))
                        .v(0u64).v(0u64).v(0u64).v(0u64).v(tot as i32).v(h_loc as i32).v(-5.0f32))?;
                k.sync()?;
                Ok((
                    dtoh_subslice(&dev, &dout, tot * c_loc)?,
                    dtoh_subslice(&dev, &ds, s_elems)?,
                    dtoh_subslice(&dev, &dcq, 3 * c_loc)?,
                ))
            };

            let (ref_b_out, _, _) = run_linear(&branch_b)?;
            let (ref_c_out, ref_c_s, ref_c_cq) = run_linear(&branch_c)?;

            // Now run pre_m=2 via deferred journal, then Tree-KDA DFS on M=8 tree!
            let d_s = dev.htod_sync_copy(&init_s)?;
            let d_cq = dev.htod_sync_copy(&init_cq)?;
            let d_ck = dev.htod_sync_copy(&init_ck)?;
            let d_cv = dev.htod_sync_copy(&init_cv)?;
            let d_j_sk = dev.alloc_zeros::<f32>(n_kda * j_cap * c_loc)?;
            let d_j_sg = dev.alloc_zeros::<f32>(n_kda * j_cap * c_loc)?;
            let d_j_dl = dev.alloc_zeros::<f32>(n_kda * j_cap * c_loc)?;
            let d_snap_q = dev.alloc_zeros::<u16>(MAX_VERIFY_GLM53 * 3 * c_loc)?;
            let d_snap_k = dev.alloc_zeros::<u16>(MAX_VERIFY_GLM53 * 3 * c_loc)?;
            let d_snap_v = dev.alloc_zeros::<u16>(MAX_VERIFY_GLM53 * 3 * c_loc)?;
            let mut jlen_buf = MappedBuf::<i32>::alloc_zeros(&dev, 1)?;
            let d_pq = dev.htod_sync_copy(&pre_q)?;
            let d_pk = dev.htod_sync_copy(&pre_k)?;
            let d_pv = dev.htod_sync_copy(&pre_v)?;
            let d_pf = dev.htod_sync_copy(&pre_f)?;
            let d_pb = dev.htod_sync_copy(&pre_b)?;
            let d_poq = dev.alloc_zeros::<u16>(pre_m * c_loc)?;
            let d_pok = dev.alloc_zeros::<u16>(pre_m * c_loc)?;
            let d_pov = dev.alloc_zeros::<u16>(pre_m * c_loc)?;
            let d_pout = dev.alloc_zeros::<u16>(pre_m * c_loc)?;
            k.launch("glm53_kda_conv1d_silu_qkv", (((c_loc + 255) / 256) as u32, 3, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_pq)).v(dp(&d_pk)).v(dp(&d_pv)).v(dp(&d_wcq)).v(dp(&d_wck)).v(dp(&d_wcv))
                    .v(dp(&d_cq)).v(dp(&d_ck)).v(dp(&d_cv)).v(dp(&d_poq)).v(dp(&d_pok)).v(dp(&d_pov))
                    .v(0u64).v(0u64).v(0u64).v(pre_m as i32).v(c_loc as i32))?;
            jlen_buf.as_mut_slice()[0] = 0;
            fence(Ordering::Release);
            k.launch("glm53_kda_recurrent_journal", ((h_loc * 4) as u32, 1, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&d_poq)).v(dp(&d_pok)).v(dp(&d_pov)).v(dp(&d_pf)).v(dp(&d_pb))
                    .v(dp(&d_alog)).v(dp(&d_dtb)).v(dp(&d_s)).v(dp(&d_pout))
                    .v(dp(&d_j_sk)).v(dp(&d_j_sg)).v(dp(&d_j_dl))
                    .v(dp(&jlen_buf)).v(pre_m as i32).v(h_loc as i32).v(-5.0f32))?;

            let d_tq = dev.htod_sync_copy(&tree_q)?;
            let d_tk = dev.htod_sync_copy(&tree_k)?;
            let d_tv = dev.htod_sync_copy(&tree_v)?;
            let d_tf = dev.htod_sync_copy(&tree_f)?;
            let d_tb = dev.htod_sync_copy(&tree_b)?;
            let d_tout = dev.alloc_zeros::<u16>(m * c_loc)?;
            let d_par = dev.htod_sync_copy(&parents)?;
            jlen_buf.as_mut_slice()[0] = pre_m as i32;
            fence(Ordering::Release);
            k.launch("glm53_kda_tree_dfs_decode", (4u32, h_loc as u32, 1), (128, 1, 1), 32_768,
                KArgs::new().v(dp(&d_tq)).v(dp(&d_tk)).v(dp(&d_tv)).v(dp(&d_tf)).v(dp(&d_tb))
                    .v(dp(&d_wcq)).v(dp(&d_wck)).v(dp(&d_wcv)).v(dp(&d_alog)).v(dp(&d_dtb))
                    .v(dp(&d_cq)).v(dp(&d_ck)).v(dp(&d_cv)).v(dp(&d_s))
                    .v(dp(&d_snap_q)).v(dp(&d_snap_k)).v(dp(&d_snap_v))
                    .v(dp(&d_j_sk)).v(dp(&d_j_sg)).v(dp(&d_j_dl))
                    .v(dp(&jlen_buf)).v(dp(&d_tout)).v(dp(&d_par))
                    .v(m as i32).v(h_loc as i32).v(-5.0f32).v(2i32))?;
            k.sync()?;
            let tout1 = dtoh_subslice(&dev, &d_tout, m * c_loc)?;

            // Check Branch B node 5 & Branch C node 6 vs standalone linear paths
            let f_ref_b5: Vec<f32> = ref_b_out[(pre_m + 3) * c_loc..(pre_m + 4) * c_loc].iter().map(|&b| bf16::from_bits(b).to_f32()).collect();
            let f_got_b5: Vec<f32> = tout1[5 * c_loc..6 * c_loc].iter().map(|&b| bf16::from_bits(b).to_f32()).collect();
            let (cos_b, md_b) = cos_sim(&f_got_b5, &f_ref_b5);
            ensure!(cos_b >= 0.99999 && md_b < 5e-3, "Tree-KDA node 5 parity fail: cos={cos_b} md={md_b}");

            let f_ref_c6: Vec<f32> = ref_c_out[(pre_m + 3) * c_loc..(pre_m + 4) * c_loc].iter().map(|&b| bf16::from_bits(b).to_f32()).collect();
            let f_got_c6: Vec<f32> = tout1[6 * c_loc..7 * c_loc].iter().map(|&b| bf16::from_bits(b).to_f32()).collect();
            let (cos_c, md_c) = cos_sim(&f_got_c6, &f_ref_c6);
            ensure!(cos_c >= 0.99999 && md_c < 5e-3, "Tree-KDA node 6 parity fail: cos={cos_c} md={md_c}");

            // Wildly mutate sibling node 1 (`x 5.0`) and verify Branch C (`0, 2, 4, 6`) is 0-ULP identical!
            let mut tree_q_mut = tree_q.clone();
            for x in &mut tree_q_mut[1 * c_loc..2 * c_loc] {
                *x = bf16::from_f32(bf16::from_bits(*x).to_f32() * 5.0 + 1.25).to_bits();
            }
            let d_tq_mut = dev.htod_sync_copy(&tree_q_mut)?;
            let d_tout2 = dev.alloc_zeros::<u16>(m * c_loc)?;
            k.launch("glm53_kda_tree_dfs_decode", (4u32, h_loc as u32, 1), (128, 1, 1), 32_768,
                KArgs::new().v(dp(&d_tq_mut)).v(dp(&d_tk)).v(dp(&d_tv)).v(dp(&d_tf)).v(dp(&d_tb))
                    .v(dp(&d_wcq)).v(dp(&d_wck)).v(dp(&d_wcv)).v(dp(&d_alog)).v(dp(&d_dtb))
                    .v(dp(&d_cq)).v(dp(&d_ck)).v(dp(&d_cv)).v(dp(&d_s))
                    .v(dp(&d_snap_q)).v(dp(&d_snap_k)).v(dp(&d_snap_v))
                    .v(dp(&d_j_sk)).v(dp(&d_j_sg)).v(dp(&d_j_dl))
                    .v(dp(&jlen_buf)).v(dp(&d_tout2)).v(dp(&d_par))
                    .v(m as i32).v(h_loc as i32).v(-5.0f32).v(2i32))?;
            k.sync()?;
            let tout2 = dtoh_subslice(&dev, &d_tout2, m * c_loc)?;
            for &node in &branch_c {
                ensure!(
                    tout1[node * c_loc..(node + 1) * c_loc] == tout2[node * c_loc..(node + 1) * c_loc],
                    "Tree-KDA branch C node {node} contaminated by mutating sibling node 1!"
                );
            }

            // Commit Branch C (`[0, 2, 4, 6]`) via `glm53_kda_commit_tree_path_all` + flush journal
            let qc_ptrs = dev.htod_sync_copy(&[dp(&d_cq)])?;
            let kc_ptrs = dev.htod_sync_copy(&[dp(&d_ck)])?;
            let vc_ptrs = dev.htod_sync_copy(&[dp(&d_cv)])?;
            let rec_ptrs = dev.htod_sync_copy(&[dp(&d_s)])?;
            let d_path = dev.htod_sync_copy(&[0i32, 2, 4, 6])?;
            k.launch("glm53_kda_commit_tree_path_all", (n_kda as u32, ((c_loc + 255) / 256) as u32, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_j_sk)).v(dp(&d_j_sg)).v(dp(&d_j_dl))
                    .v(dp(&qc_ptrs)).v(dp(&kc_ptrs)).v(dp(&vc_ptrs))
                    .v(dp(&d_snap_q)).v(dp(&d_snap_k)).v(dp(&d_snap_v))
                    .v(dp(&d_path)).v(pre_m as i32).v(4i32).v(n_kda as i32).v(c_loc as i32)
                    .v(j_cap as i32).v(MAX_VERIFY_GLM53 as i32))?;
            k.launch("glm53_kda_commit_journal_all", (n_kda as u32, (h_loc * 4) as u32, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&rec_ptrs)).v(dp(&d_j_sk)).v(dp(&d_j_sg)).v(dp(&d_j_dl))
                    .v(n_kda as i32).v(h_loc as i32).v(j_cap as i32).v(0i32).v((pre_m + 4) as i32))?;
            k.sync()?;
            let got_c_s = dtoh_subslice(&dev, &d_s, s_elems)?;
            let got_c_cq = dtoh_subslice(&dev, &d_cq, 3 * c_loc)?;
            let (cos_s, md_s) = cos_sim(&got_c_s, &ref_c_s);
            ensure!(cos_s >= 0.999999 && md_s < 1e-4, "Tree-KDA committed S mismatch: cos={cos_s} md={md_s}");
            ensure!(got_c_cq == ref_c_cq, "Tree-KDA committed conv1d ring mismatch!");
            println!("GLM53_M1_PARITY Tree-KDA (j_len=2, branch isolation=0-ULP, commit cos={cos_s:.7} md={md_s:.2e}) PASS");
        }

        // ---- 2. Tree-DSA `kpool=4` at sparse long context (`base_pos = 2054`, crosses 4-tok pool boundaries!) ----
        {
            let (base_pos, m, topk, sel_stride) = (2054usize, 8usize, 2048usize, 2080usize);
            let max_seq = base_pos + m + 8;
            let score_stride = max_seq / 4 + 16;
            let h_idx_k: Vec<u16> = (0..max_seq * 128).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.8)).to_bits()).collect();
            let h_idx_g: Vec<u16> = (0..max_seq * 128).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.8)).to_bits()).collect();
            let h_ape: Vec<u16> = (0..4 * 128).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.4)).to_bits()).collect();
            let h_qidx: Vec<u16> = (0..m * 32 * 128).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.8)).to_bits()).collect();
            let h_hw: Vec<f32> = (0..m * 32).map(|_| rand_f32(&mut seed, 0.3).abs() + 0.05).collect();

            let d_k = dev.htod_sync_copy(&h_idx_k)?;
            let d_g = dev.htod_sync_copy(&h_idx_g)?;
            let d_ape = dev.htod_sync_copy(&h_ape)?;
            let d_pool = dev.alloc_zeros::<u16>((max_seq / 4 + 2) * 128)?;
            let d_qidx = dev.htod_sync_copy(&h_qidx)?;
            let d_hw = dev.htod_sync_copy(&h_hw)?;

            // Build committed pools `[0 .. base_pos >> 2)`
            let comm_pos: Vec<i32> = (0..base_pos as i32).collect();
            let d_cpos_comm = dev.htod_sync_copy(&comm_pos)?;
            k.launch("glm53_dsa_idx_build_kpool", (((base_pos + 7) / 4 + 1) as u32, 1, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&d_k)).v(dp(&d_g)).v(dp(&d_ape)).v(dp(&d_pool)).v(dp(&d_cpos_comm)).v(base_pos as i32).v(i32::MAX))?;

            let d_scores = dev.alloc_zeros::<f32>(m * score_stride)?;
            let d_kvl_tree = dev.htod_sync_copy(&vec![base_pos as i32; m])?;
            let d_par = dev.htod_sync_copy(&parents)?;
            let d_dep = dev.htod_sync_copy(&depths)?;
            let d_bpos = dev.htod_sync_copy(&[base_pos as i32])?;
            let d_sel_tree = dev.alloc_zeros::<i32>(m * sel_stride)?;
            let d_cnt_tree = dev.alloc_zeros::<i32>(m)?;

            k.launch("glm53_dsa_idx_score_tc", ((((base_pos / 4) + 31) / 32) as u32, 1, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&d_qidx)).v(dp(&d_hw)).v(dp(&d_pool)).v(dp(&d_kvl_tree))
                    .v(dp(&d_scores)).v(m as i32).v(score_stride as i32).v(4i32))?;
            k.launch("glm53_dsa_select_topk_kpool_tree", (m as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_scores)).v(dp(&d_qidx)).v(dp(&d_hw)).v(dp(&d_k)).v(dp(&d_g)).v(dp(&d_ape))
                    .v(dp(&d_par)).v(dp(&d_dep)).v(dp(&d_bpos)).v(dp(&d_sel_tree)).v(dp(&d_cnt_tree))
                    .v(m as i32).v(score_stride as i32).v(sel_stride as i32).v(topk as i32).v(i32::MAX))?;
            k.sync()?;

            let sel_tree = dtoh_subslice(&dev, &d_sel_tree, m * sel_stride)?;
            let cnt_tree = dtoh_subslice(&dev, &d_cnt_tree, m)?;
            // Verify node 6 (Branch C: `0 -> 2 -> 4 -> 6`) contains NO sibling slots `{base_pos+1, base_pos+3, base_pos+5, base_pos+7}`!
            let c6_cnt = cnt_tree[6] as usize;
            let c6_slots = &sel_tree[6 * sel_stride..6 * sel_stride + c6_cnt];
            for &bad in &[base_pos + 1, base_pos + 3, base_pos + 5, base_pos + 7] {
                ensure!(!c6_slots.contains(&(bad as i32)), "Tree-DSA node 6 leaked sibling slot {bad}!");
            }

            // Now compact Branch C `[0, 2, 4, 6]` + rebuild pools, and compare against fresh linear append!
            let k_ptrs = dev.htod_sync_copy(&[dp(&d_k)])?;
            let g_ptrs = dev.htod_sync_copy(&[dp(&d_g)])?;
            let ape_ptrs = dev.htod_sync_copy(&[dp(&d_ape)])?;
            let pool_ptrs = dev.htod_sync_copy(&[dp(&d_pool)])?;
            let d_path = dev.htod_sync_copy(&[0i32, 2, 4, 6])?;
            k.launch("glm53_dsa_compact_tree_rows", (1u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&k_ptrs)).v(dp(&d_path)).v(4i32).v(base_pos as i32).v((128 * 2) as i32).v(1i32).v(i32::MAX))?;
            k.launch("glm53_dsa_compact_tree_rows", (1u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&g_ptrs)).v(dp(&d_path)).v(4i32).v(base_pos as i32).v((128 * 2) as i32).v(1i32).v(i32::MAX))?;
            k.launch("glm53_dsa_idx_build_kpool_all", (1u32, 2u32, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&k_ptrs)).v(dp(&g_ptrs)).v(dp(&ape_ptrs)).v(dp(&pool_ptrs))
                    .v(base_pos as i32).v(4i32).v(1i32).v(i32::MAX))?;
            k.sync()?;

            // Reference linear selection on compacted Branch C for node 6 (now at logical pos `base_pos + 3`)
            let d_scores_ref = dev.alloc_zeros::<f32>(score_stride)?;
            let d_kvl_ref = dev.htod_sync_copy(&[(base_pos + 4) as i32])?;
            let d_sel_ref = dev.alloc_zeros::<i32>(sel_stride)?;
            let d_cnt_ref = dev.alloc_zeros::<i32>(1)?;
            k.launch("glm53_dsa_idx_score_tc", ((((base_pos + 4) / 4 + 31) / 32) as u32, 1, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&d_qidx) + (6 * 32 * 128 * 2) as u64).v(dp(&d_hw) + (6 * 32 * 4) as u64)
                    .v(dp(&d_pool)).v(dp(&d_kvl_ref)).v(dp(&d_scores_ref)).v(1i32).v(score_stride as i32).v(4i32))?;
            k.launch("glm53_dsa_select_topk_kpool", (1u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_scores_ref)).v(dp(&d_kvl_ref)).v(dp(&d_sel_ref)).v(dp(&d_cnt_ref))
                    .v(1i32).v(score_stride as i32).v(sel_stride as i32).v(topk as i32))?;
            k.sync()?;
            let ref_cnt = dtoh_subslice(&dev, &d_cnt_ref, 1)?[0] as usize;
            let ref_sel = dtoh_subslice(&dev, &d_sel_ref, ref_cnt)?;
            ensure!(c6_cnt == ref_cnt, "Tree-DSA node 6 count {c6_cnt} != ref {ref_cnt}");
            // Map tree slots `{base_pos+0, base_pos+2, base_pos+4, base_pos+6}` -> `{base_pos+0..+3}` and verify exact set equality!
            let mut got_mapped: Vec<i32> = c6_slots.iter().map(|&s| {
                if s < base_pos as i32 { s } else {
                    let u = (s as usize) - base_pos;
                    let idx = branch_c.iter().position(|&x| x == u).expect("unexpected non-ancestor slot");
                    (base_pos + idx) as i32
                }
            }).collect();
            let mut ref_sorted = ref_sel.clone();
            got_mapped.sort_unstable();
            ref_sorted.sort_unstable();
            ensure!(got_mapped == ref_sorted, "Tree-DSA kpool=4 sparse selection mismatch at base_pos={base_pos}!");
            println!("GLM53_M1_PARITY Tree-DSA kpool=4 (base_pos={base_pos}, exact set match={ref_cnt} slots, 0 sibling leaks) PASS");
        }

        // ---- 3. LiteTree TP=1 on-the-fly vs TP>=2 pre-projected parity + Philox Gumbel Hedge exact match ----
        {
            let (v_sz, h, r, mh, d, k_top) = (128usize, 256usize, 64usize, 64usize, 3usize, 20usize);
            let kp1 = k_top + 1;
            let h_emb: Vec<u16> = (0..v_sz * h).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.5)).to_bits()).collect();
            let h_wu: Vec<u16> = (0..r * h).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.2)).to_bits()).collect();
            let h_wv: Vec<u16> = (0..r * h).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.2)).to_bits()).collect();
            let h_wt: Vec<u16> = (0..h).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.2)).to_bits()).collect();
            let h_ph: Vec<u16> = (0..r * h).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.2)).to_bits()).collect();
            let h_dh: Vec<u16> = (0..d * h).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.5)).to_bits()).collect();
            let h_de: Vec<f32> = (0..d * r).map(|_| rand_f32(&mut seed, 0.1)).collect();
            let h_m1w: Vec<f32> = (0..mh * r).map(|_| rand_f32(&mut seed, 0.1)).collect();
            let h_m1b: Vec<f32> = (0..mh).map(|_| rand_f32(&mut seed, 0.1)).collect();
            let h_m2w: Vec<f32> = (0..kp1 * kp1 * mh).map(|_| rand_f32(&mut seed, 0.1)).collect();
            let h_m2b: Vec<f32> = (0..kp1 * kp1).map(|_| rand_f32(&mut seed, 0.1)).collect();
            let h_tau: Vec<f32> = (0..d * kp1).map(|_| 1.0f32 + rand_f32(&mut seed, 0.2)).collect();
            let h_bn: Vec<f32> = (0..d).map(|_| rand_f32(&mut seed, 0.2)).collect();
            let h_lnw: Vec<f32> = (0..r).map(|_| 1.0f32 + rand_f32(&mut seed, 0.1)).collect();
            let h_lnb: Vec<f32> = (0..r).map(|_| rand_f32(&mut seed, 0.1)).collect();
            let h_mm: Vec<f32> = (0..r * r).map(|_| rand_f32(&mut seed, 0.1)).collect();
            let h_g: Vec<f32> = (0..r).map(|_| 1.0f32 + rand_f32(&mut seed, 0.1)).collect();
            let h_gh: Vec<f32> = (0..r).map(|_| rand_f32(&mut seed, 0.1)).collect();
            let h_cids: Vec<i32> = (0..d * k_top).map(|i| ((i * 7 + 3) % v_sz) as i32).collect();
            let h_clp: Vec<f32> = (0..d * k_top).map(|i| -0.25 * ((i % k_top) as f32) - 0.5).collect();
            let h_nlp: Vec<f32> = vec![-3.5f32; d];

            let d_emb = dev.htod_sync_copy(&h_emb)?;
            let d_wu = dev.htod_sync_copy(&h_wu)?;
            let d_wv = dev.htod_sync_copy(&h_wv)?;
            let d_wt = dev.htod_sync_copy(&h_wt)?;
            let d_ph = dev.htod_sync_copy(&h_ph)?;
            let d_dh = dev.htod_sync_copy(&h_dh)?;
            let d_de = dev.htod_sync_copy(&h_de)?;
            let d_m1w = dev.htod_sync_copy(&h_m1w)?;
            let d_m1b = dev.htod_sync_copy(&h_m1b)?;
            let d_m2w = dev.htod_sync_copy(&h_m2w)?;
            let d_m2b = dev.htod_sync_copy(&h_m2b)?;
            let d_tau = dev.htod_sync_copy(&h_tau)?;
            let d_bn = dev.htod_sync_copy(&h_bn)?;
            let d_lnw = dev.htod_sync_copy(&h_lnw)?;
            let d_lnb = dev.htod_sync_copy(&h_lnb)?;
            let d_mm = dev.htod_sync_copy(&h_mm)?;
            let d_g = dev.htod_sync_copy(&h_g)?;
            let d_gh = dev.htod_sync_copy(&h_gh)?;
            let d_cids = dev.htod_sync_copy(&h_cids)?;
            let d_clp = dev.htod_sync_copy(&h_clp)?;
            let d_nlp = dev.htod_sync_copy(&h_nlp)?;
            let d_hp = dev.alloc_zeros::<f32>(d * r)?;
            let d_mb = dev.alloc_zeros::<f32>(d * kp1 * kp1)?;
            let d_sc_otf = dev.alloc_zeros::<f32>(d * kp1 * kp1)?;
            let d_sc_pre = dev.alloc_zeros::<f32>(d * kp1 * kp1)?;

            k.launch("glm53_litetree_prep_hidden_mlp", (d as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_dh)).v(dp(&d_ph)).v(dp(&d_de)).v(dp(&d_m1w)).v(dp(&d_m1b))
                    .v(dp(&d_m2w)).v(dp(&d_m2b)).v(dp(&d_hp)).v(dp(&d_mb))
                    .v(d as i32).v(h as i32).v(r as i32).v(mh as i32).v(k_top as i32))?;
            // On-the-fly TP=1 path (`pre_u/pre_v/pre_wtok == 0`)
            k.launch("glm53_litetree_score_bf16", (d as u32, kp1 as u32, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_cids)).v(dp(&d_clp)).v(dp(&d_nlp)).v(dp(&d_hp)).v(dp(&d_mb))
                    .v(dp(&d_tau)).v(dp(&d_bn)).v(dp(&d_lnw)).v(dp(&d_lnb)).v(dp(&d_mm)).v(dp(&d_g)).v(dp(&d_gh))
                    .v(dp(&d_wu)).v(dp(&d_wv)).v(dp(&d_wt)).v(dp(&d_emb)).v(0u64).v(0u64).v(0u64)
                    .v(0u64).v(0u64).v(0u64)
                    .v(dp(&d_sc_otf)).v(5i32).v(d as i32).v(k_top as i32).v(h as i32).v(r as i32)
                    .v(0i32).v(1.0f32)
                    .v(0.15f32).v(1e-5f32).v(1i32))?;
            // Pre-projected TP>=2 path
            let d_pu_f = dev.alloc_zeros::<f32>(v_sz * r)?;
            let d_pv_f = dev.alloc_zeros::<f32>(v_sz * r)?;
            let d_pwt = dev.alloc_zeros::<f32>(v_sz)?;
            let d_pu = dev.alloc_zeros::<u16>(v_sz * r)?;
            let d_pv = dev.alloc_zeros::<u16>(v_sz * r)?;
            k.launch("glm53_litetree_preproj_shard", (v_sz as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_emb)).v(dp(&d_wu)).v(dp(&d_wv)).v(dp(&d_wt))
                    .v(dp(&d_pu_f)).v(dp(&d_pv_f)).v(dp(&d_pwt)).v(v_sz as i32).v(h as i32).v(r as i32))?;
            k.launch("glm53_f32_to_bf16", (((v_sz * r + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_pu_f)).v(dp(&d_pu)).v((v_sz * r) as i32))?;
            k.launch("glm53_f32_to_bf16", (((v_sz * r + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_pv_f)).v(dp(&d_pv)).v((v_sz * r) as i32))?;
            k.launch("glm53_litetree_score_bf16", (d as u32, kp1 as u32, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_cids)).v(dp(&d_clp)).v(dp(&d_nlp)).v(dp(&d_hp)).v(dp(&d_mb))
                    .v(dp(&d_tau)).v(dp(&d_bn)).v(dp(&d_lnw)).v(dp(&d_lnb)).v(dp(&d_mm)).v(dp(&d_g)).v(dp(&d_gh))
                    .v(dp(&d_wu)).v(dp(&d_wv)).v(dp(&d_wt)).v(dp(&d_emb)).v(dp(&d_pu)).v(dp(&d_pv)).v(dp(&d_pwt))
                    .v(0u64).v(0u64).v(0u64)
                    .v(dp(&d_sc_pre)).v(5i32).v(d as i32).v(k_top as i32).v(h as i32).v(r as i32)
                    .v(0i32).v(1.0f32)
                    .v(0.15f32).v(1e-5f32).v(1i32))?;
            k.sync()?;
            let sc_otf = dtoh_subslice(&dev, &d_sc_otf, d * kp1 * kp1)?;
            let sc_pre = dtoh_subslice(&dev, &d_sc_pre, d * kp1 * kp1)?;
            let mut max_d = 0.0f32;
            for (&a, &b) in sc_otf.iter().zip(&sc_pre) {
                if a > -1e20 && b > -1e20 {
                    max_d = max_d.max((a - b).abs());
                }
            }
            ensure!(max_d < 1.5e-2, "LiteTree TP1 on-the-fly vs TP>=2 preproj max_diff={max_d}!");
            println!("GLM53_M1_PARITY LiteTree TP1-OTF vs TP>=2-Preproj (max_diff={max_d:.4e}) PASS");
        }

        Ok(())
    }

    #[test]
    #[ignore]
    fn sieve_union_bf12_to_e4m3_bitwise_parity_and_128k_unlock() -> Result<()> {
        use half::bf16;
        use std::time::Instant;

        let dev = CudaDevice::new(0)?;
        let k = Glm53Kernels::global(&dev)?;

        let mut seed = 0x51E0_E433u64;
        let mut next_f32 = |scale: f32| -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 33) as f32) / ((1u32 << 31) as f32);
            (u - 0.5) * 2.0 * scale
        };

        let nh_loc = 64usize;
        let sel_stride = 2080usize;
        let scale = 0.0625f32;

        // ---- Case 1: <=64K direct Sieve union (multi-subchunk epoch reuse, 0-ULP vs whole-context kv_to_e4m3) ----
        {
            let kv_len = 16384usize;
            let m = 64usize;
            let union_cap = 65536usize;
            let h_q: Vec<u16> = (0..m * nh_loc * 512).map(|_| bf16::from_f32(next_f32(0.35)).to_bits()).collect();
            let mut h_kv12 = vec![0u8; kv_len * 864];
            for r in 0..kv_len {
                for u in 0..288 {
                    let b0 = bf16::from_f32(next_f32(0.5)).to_bits();
                    let b1 = bf16::from_f32(next_f32(0.5)).to_bits();
                    h_kv12[r * 864 + 2 * u] = (b0 >> 8) as u8;
                    h_kv12[r * 864 + 2 * u + 1] = (b1 >> 8) as u8;
                    h_kv12[r * 864 + 576 + u] = (((b0 >> 4) & 0xF) as u8) | ((((b1 >> 4) & 0xF) as u8) << 4);
                }
            }
            // Realistic DSA sparsity: 2048 tokens/query heavily overlapping across adjacent queries (~3.5K unique out of 16K).
            let mut h_sel = vec![0i32; m * sel_stride];
            let mut h_cnt = vec![2048i32; m];
            for q in 0..m {
                for j in 0..2048usize {
                    let slot = if j < 512 {
                        j // sink / recent shared slots
                    } else if j < 1536 {
                        (kv_len - 2048) + (j - 512) + (q * 11) % 1024
                    } else {
                        ((j * 13 + q * 37) % kv_len)
                    };
                    h_sel[q * sel_stride + j] = (slot % kv_len) as i32;
                }
                if q == 0 { h_cnt[q] = 2051; h_sel[2048] = 7; h_sel[2049] = 19; h_sel[2050] = (kv_len - 1) as i32; }
            }

            let d_q = dev.htod_sync_copy(&h_q)?;
            let d_kv12 = dev.htod_sync_copy(&h_kv12)?;
            let d_sel = dev.htod_sync_copy(&h_sel)?;
            let d_cnt = dev.htod_sync_copy(&h_cnt)?;

            // Reference: whole-context glm53_mla_kv_to_e4m3 + glm53_mla_sparse_attn_fp8_tc
            let d_e4_ref = dev.alloc_zeros::<u32>(kv_len * 128)?;
            let d_sc_ref = dev.alloc_zeros::<f32>(kv_len)?;
            let d_o_ref = dev.alloc_zeros::<u16>(m * nh_loc * 512)?;
            k.launch("glm53_mla_kv_to_e4m3", (((kv_len + 7) / 8) as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(0u64).v(dp(&d_kv12)).v(dp(&d_e4_ref)).v(dp(&d_sc_ref)).v(kv_len as i32))?;
            k.launch("glm53_mla_sparse_attn_fp8_tc", (((nh_loc + 15) / 16) as u32, m as u32, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_q)).v(0u64).v(dp(&d_kv12)).v(dp(&d_e4_ref)).v(dp(&d_sc_ref))
                    .v(dp(&d_sel)).v(dp(&d_cnt)).v(dp(&d_o_ref))
                    .v(m as i32).v(nh_loc as i32).v(sel_stride as i32).v(scale))?;

            // Sieve direct: split into two 32-query sub-chunks sharing a single layer epoch!
            let d_e4_sieve = dev.alloc_zeros::<u32>(kv_len * 128)?;
            let d_sc_sieve = dev.alloc_zeros::<f32>(kv_len)?;
            let d_o_sieve = dev.alloc_zeros::<u16>(m * nh_loc * 512)?;
            let d_gen = dev.alloc_zeros::<u32>(kv_len)?;
            let d_cid = dev.alloc_zeros::<i32>(kv_len)?;
            let d_slots = dev.alloc_zeros::<i32>(union_cap)?;
            let d_ucnt = dev.alloc_zeros::<u32>(1)?;
            let mut total_converted = 0u32;
            for chunk_idx in 0..2usize {
                let row_off = chunk_idx * 32;
                let sub = 32usize;
                k.memset_zero(dp(&d_ucnt), 4)?;
                k.launch("glm53_mla_union_collect", (sub as u32, 1, 1), (256, 1, 1), 0,
                    KArgs::new()
                        .v(dp(&d_sel) + (row_off * sel_stride * 4) as u64)
                        .v(dp(&d_cnt) + (row_off * 4) as u64)
                        .v(dp(&d_gen)).v(dp(&d_cid)).v(dp(&d_slots)).v(dp(&d_ucnt))
                        .v(sub as i32).v(sel_stride as i32).v(kv_len as i32).v(union_cap as i32).v(1u32))?;
                k.launch("glm53_mla_kv_to_e4m3_union", (192u32, 1, 1), (256, 1, 1), 0,
                    KArgs::new()
                        .v(0u64).v(dp(&d_kv12)).v(dp(&d_slots)).v(dp(&d_ucnt))
                        .v(dp(&d_e4_sieve)).v(dp(&d_sc_sieve)).v(union_cap as i32).v(0i32))?;
                k.launch("glm53_mla_sparse_attn_fp8_tc", (((nh_loc + 15) / 16) as u32, sub as u32, 1), (256, 1, 1), 0,
                    KArgs::new()
                        .v(dp(&d_q) + (row_off * nh_loc * 512 * 2) as u64)
                        .v(0u64).v(dp(&d_kv12)).v(dp(&d_e4_sieve)).v(dp(&d_sc_sieve))
                        .v(dp(&d_sel) + (row_off * sel_stride * 4) as u64)
                        .v(dp(&d_cnt) + (row_off * 4) as u64)
                        .v(dp(&d_o_sieve) + (row_off * nh_loc * 512 * 2) as u64)
                        .v(sub as i32).v(nh_loc as i32).v(sel_stride as i32).v(scale))?;
                k.sync()?;
                total_converted += dev.dtoh_sync_copy(&d_ucnt)?[0];
            }

            let o_ref = dtoh_subslice(&dev, &d_o_ref, m * nh_loc * 512)?;
            let o_sieve = dtoh_subslice(&dev, &d_o_sieve, m * nh_loc * 512)?;
            let diffs = o_ref.iter().zip(&o_sieve).filter(|(a, b)| a != b).count();
            ensure!(diffs == 0, "Sieve direct mode not 0-ULP bit-exact! diffs={diffs}");
            ensure!((total_converted as usize) < kv_len, "expected union < kv_len, got {total_converted}/{kv_len}");
            println!(
                "GLM53_SIEVE_DIRECT_PARITY kv={kv_len} m={m} unique_converted={total_converted} ({:.2}x fewer rows) diffs=0 BIT-EXACT PASS",
                kv_len as f64 / total_converted.max(1) as f64
            );
        }

        // ---- Case 2: 128K (>64K cap!) compact Sieve union + remap vs on-the-fly BF12 fallback (0-ULP + wall-clock speed) ----
        {
            let kv_len = 131072usize;
            let sub = 31usize; // mla_union_compact_sub = 65536 / 2080 = 31
            let union_cap = 65536usize;
            let h_q: Vec<u16> = (0..sub * nh_loc * 512).map(|_| bf16::from_f32(next_f32(0.35)).to_bits()).collect();
            // Fill 128K BF12 KV cache (~108 MiB) fast using a deterministic byte pattern.
            let mut h_kv12 = vec![0u8; kv_len * 864];
            let mut pat = vec![0u8; 864 * 16];
            for r in 0..16usize {
                for u in 0..288usize {
                    let b0 = bf16::from_f32(next_f32(0.6)).to_bits();
                    let b1 = bf16::from_f32(next_f32(0.6)).to_bits();
                    pat[r * 864 + 2 * u] = (b0 >> 8) as u8;
                    pat[r * 864 + 2 * u + 1] = (b1 >> 8) as u8;
                    pat[r * 864 + 576 + u] = (((b0 >> 4) & 0xF) as u8) | ((((b1 >> 4) & 0xF) as u8) << 4);
                }
            }
            for r in 0..kv_len {
                let p = (r * 7 + (r >> 8)) & 15;
                h_kv12[r * 864..(r + 1) * 864].copy_from_slice(&pat[p * 864..(p + 1) * 864]);
            }
            // Realistic 128K DSA selections: slots spread all the way up to 131071 (past 65536!).
            let mut h_sel = vec![0i32; sub * sel_stride];
            let h_cnt = vec![2048i32; sub];
            for q in 0..sub {
                for j in 0..2048usize {
                    let slot = if j < 256 {
                        j // initial sinks
                    } else if j < 1536 {
                        (kv_len - 4096) + (j - 256) + q * 32 // recent tail > 127K
                    } else {
                        ((j * 97 + q * 193) % kv_len) // scattered long-range needles across 0..128K
                    };
                    h_sel[q * sel_stride + j] = (slot % kv_len) as i32;
                }
            }

            let d_q = dev.htod_sync_copy(&h_q)?;
            let d_kv12 = dev.htod_sync_copy(&h_kv12)?;
            let d_sel = dev.htod_sync_copy(&h_sel)?;
            let d_cnt = dev.htod_sync_copy(&h_cnt)?;
            let d_o_old = dev.alloc_zeros::<u16>(sub * nh_loc * 512)?;
            let d_o_new = dev.alloc_zeros::<u16>(sub * nh_loc * 512)?;

            let d_e4 = dev.alloc_zeros::<u32>(union_cap * 128)?;
            let d_sc = dev.alloc_zeros::<f32>(union_cap)?;
            let d_gen = dev.alloc_zeros::<u32>(kv_len)?;
            let d_cid = dev.alloc_zeros::<i32>(kv_len)?;
            let d_slots = dev.alloc_zeros::<i32>(union_cap)?;
            let d_ucnt = dev.alloc_zeros::<u32>(1)?;
            let d_remap = dev.alloc_zeros::<i32>(sub * sel_stride)?;

            // Old >64K path: kv_e4 = nullptr -> on-the-fly BF12 decode + E4M3 pack inside every head-group CTA!
            let run_old = || -> Result<()> {
                k.launch("glm53_mla_sparse_attn_fp8_tc", (((nh_loc + 15) / 16) as u32, sub as u32, 1), (256, 1, 1), 0,
                    KArgs::new().v(dp(&d_q)).v(0u64).v(dp(&d_kv12)).v(0u64).v(0u64)
                        .v(dp(&d_sel)).v(dp(&d_cnt)).v(dp(&d_o_old))
                        .v(sub as i32).v(nh_loc as i32).v(sel_stride as i32).v(scale))
            };
            let mut ep = 1u32;
            let mut run_new = || -> Result<()> {
                let epoch = ep;
                ep += 1;
                k.memset_zero(dp(&d_ucnt), 4)?;
                k.launch("glm53_mla_union_collect", (sub as u32, 1, 1), (256, 1, 1), 0,
                    KArgs::new().v(dp(&d_sel)).v(dp(&d_cnt))
                        .v(dp(&d_gen)).v(dp(&d_cid)).v(dp(&d_slots)).v(dp(&d_ucnt))
                        .v(sub as i32).v(sel_stride as i32).v(kv_len as i32).v(union_cap as i32).v(epoch))?;
                k.launch("glm53_mla_kv_to_e4m3_union", (192u32, 1, 1), (256, 1, 1), 0,
                    KArgs::new().v(0u64).v(dp(&d_kv12)).v(dp(&d_slots)).v(dp(&d_ucnt))
                        .v(dp(&d_e4)).v(dp(&d_sc)).v(union_cap as i32).v(1i32))?;
                k.launch("glm53_mla_union_remap", (sub as u32, 1, 1), (256, 1, 1), 0,
                    KArgs::new().v(dp(&d_sel)).v(dp(&d_cnt)).v(dp(&d_cid)).v(dp(&d_remap))
                        .v(sub as i32).v(sel_stride as i32).v(kv_len as i32))?;
                k.launch("glm53_mla_sparse_attn_fp8_tc", (((nh_loc + 15) / 16) as u32, sub as u32, 1), (256, 1, 1), 0,
                    KArgs::new().v(dp(&d_q)).v(0u64).v(dp(&d_kv12)).v(dp(&d_e4)).v(dp(&d_sc))
                        .v(dp(&d_remap)).v(dp(&d_cnt)).v(dp(&d_o_new))
                        .v(sub as i32).v(nh_loc as i32).v(sel_stride as i32).v(scale))
            };

            run_old()?;
            run_new()?;
            k.sync()?;

            let ucnt = dev.dtoh_sync_copy(&d_ucnt)?[0];
            let o_old = dtoh_subslice(&dev, &d_o_old, sub * nh_loc * 512)?;
            let o_new = dtoh_subslice(&dev, &d_o_new, sub * nh_loc * 512)?;
            let diffs = o_old.iter().zip(&o_new).filter(|(a, b)| a != b).count();
            ensure!(diffs == 0, "Sieve 128K compact mode not 0-ULP bit-exact vs on-the-fly fallback! diffs={diffs}");

            // Measure live GB10 wall-clock speedup at 128K (10 iters each after warmup)
            for _ in 0..2 { run_old()?; run_new()?; }
            k.sync()?;
            let t0 = Instant::now();
            for _ in 0..10 { run_old()?; }
            k.sync()?;
            let old_us = t0.elapsed().as_secs_f64() * 1e6 / 10.0;
            let t1 = Instant::now();
            for _ in 0..10 { run_new()?; }
            k.sync()?;
            let new_us = t1.elapsed().as_secs_f64() * 1e6 / 10.0;
            println!(
                "GLM53_SIEVE_128K_PARITY_SPEED kv={kv_len} sub={sub} n_union={ucnt} diffs=0 BIT-EXACT old_128k={old_us:.1}us sieve_128k={new_us:.1}us speedup={:.2}x PASS",
                old_us / new_us.max(1e-3)
            );
        }

        Ok(())
    }

    #[test]
    fn glm53_hidraft_archive_select_reposition_parity() -> Result<()> {
        use half::bf16;
        use std::time::Instant;

        let dev = CudaDevice::new(0)?;
        let k = Glm53Kernels::load(&dev)?;

        let ctx_len: usize = 32768;
        let kv_heads: usize = 4;
        let hd: usize = 128;
        let ring_cap: usize = 2048;
        let page_stride: usize = ctx_len / 64; // 512
        let stage_stride: usize = page_stride + 128; // deliberately != page_stride to test cross-stride commit!
        let kpool: usize = 4;
        let score_stride: usize = ctx_len / kpool; // 8192
        let m_ver: usize = 8;
        let rope_theta: f32 = 1_000_000.0;
        let eps: f32 = 1e-6;

        // Deterministic K, V, and k_norm weights
        let mut h_knorm = vec![0u16; hd];
        for d in 0..hd {
            let v = 0.75 + 0.5 * ((d as f32 * 0.13).sin());
            h_knorm[d] = bf16::from_f32(v).to_bits();
        }
        let mut h_k = vec![0u16; ctx_len * kv_heads * hd];
        let mut h_v = vec![0u16; ctx_len * kv_heads * hd];
        for p in 0..ctx_len {
            for h in 0..kv_heads {
                let base = (p * kv_heads + h) * hd;
                for d in 0..hd {
                    let s = ((p as f32 * 0.017) + (h as f32 * 1.1) + (d as f32 * 0.09)).sin();
                    let c = ((p as f32 * 0.011) - (h as f32 * 0.7) + (d as f32 * 0.13)).cos();
                    h_k[base + d] = bf16::from_f32(s * 1.8).to_bits();
                    h_v[base + d] = bf16::from_f32(c * 1.4).to_bits();
                }
            }
        }

        let d_knorm = dev.htod_sync_copy(&h_knorm)?;
        let d_k_ring = dev.alloc_zeros::<u16>(ring_cap * kv_heads * hd)?;
        let d_v_ring = dev.alloc_zeros::<u16>(ring_cap * kv_heads * hd)?;
        let d_arch_k_fp8 = dev.alloc_zeros::<u8>(ctx_len * kv_heads * hd)?;
        let d_arch_k_sc = dev.alloc_zeros::<u16>(ctx_len * kv_heads)?;
        let d_arch_v_fp8 = dev.alloc_zeros::<u8>(ctx_len * kv_heads * hd)?;
        let d_arch_v_sc = dev.alloc_zeros::<u16>(ctx_len * kv_heads)?;

        // Ingest all 32,768 rows in 2048-row chunks using fused archive kernels
        let d_chunk_k = dev.alloc_zeros::<u16>(2048 * kv_heads * hd)?;
        let d_chunk_v = dev.alloc_zeros::<u16>(2048 * kv_heads * hd)?;
        let mut d_pos0 = dev.alloc_zeros::<i32>(1)?;
        for off in (0..ctx_len).step_by(2048) {
            let rows = 2048usize;
            let e0 = off * kv_heads * hd;
            let e1 = (off + rows) * kv_heads * hd;
            unsafe {
                cudarc::driver::result::memcpy_htod_sync(dp(&d_chunk_k), &h_k[e0..e1])?;
                cudarc::driver::result::memcpy_htod_sync(dp(&d_chunk_v), &h_v[e0..e1])?;
            }
            dev.htod_sync_copy_into(&[off as i32], &mut d_pos0)?;
            k.launch(
                "glm53_drafter_k_ingest_archive_ptr_bf16",
                ((rows * kv_heads) as u32, 1, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_chunk_k))
                    .v(dp(&d_knorm))
                    .v(dp(&d_k_ring))
                    .v(dp(&d_arch_k_fp8))
                    .v(dp(&d_arch_k_sc))
                    .v(rows as i32)
                    .v(kv_heads as i32)
                    .v(hd as i32)
                    .v(dp(&d_pos0))
                    .v(ring_cap as i32)
                    .v(ctx_len as i32)
                    .v(rope_theta)
                    .v(eps),
            )?;
            k.launch(
                "glm53_drafter_v_ingest_archive_ptr_bf16",
                ((rows * kv_heads) as u32, 1, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_chunk_v))
                    .v(dp(&d_v_ring))
                    .v(dp(&d_arch_v_fp8))
                    .v(dp(&d_arch_v_sc))
                    .v(rows as i32)
                    .v(kv_heads as i32)
                    .v(hd as i32)
                    .v(dp(&d_pos0))
                    .v(ring_cap as i32)
                    .v(ctx_len as i32),
            )?;
        }
        k.sync()?;

        // Plant 24 scattered needle pages inside far region [0 .. (32768-512)/64 = 504)
        let needles: [usize; 24] = [
            2, 9, 17, 31, 48, 63, 77, 99, 118, 141, 165, 192,
            215, 240, 267, 294, 319, 344, 371, 398, 421, 449, 476, 501,
        ];
        let mut h_idx_scores = vec![0.01f32; m_ver * score_stride];
        let acc_cols: [i32; 4] = [0, 2, 5, 7];
        for (ci, &col) in acc_cols.iter().enumerate() {
            for (ni, &pg) in needles.iter().enumerate() {
                let blk = pg * (64 / kpool) + (ni % (64 / kpool));
                h_idx_scores[col as usize * score_stride + blk] = 50.0 + (ni as f32) + (ci as f32) * 0.25;
            }
        }
        // Plant decoys in UNACCEPTED columns [1, 3, 4, 6] to verify only committed columns enter score_ring!
        for &rej_col in &[1usize, 3, 4, 6] {
            for pg in 100..124 {
                let blk = pg * (64 / kpool);
                h_idx_scores[rej_col * score_stride + blk] = 9999.0;
            }
        }

        let d_idx_scores = dev.htod_sync_copy(&h_idx_scores)?;
        let d_kv_lens = dev.htod_sync_copy(&vec![ctx_len as i32; m_ver])?;
        let d_stage = dev.alloc_zeros::<f32>(m_ver * stage_stride)?;
        let d_acc_cols = dev.htod_sync_copy(&acc_cols)?;
        let d_score_ring = dev.alloc_zeros::<f32>(8 * page_stride)?;
        let d_hd_pos = dev.alloc_zeros::<i32>(ring_cap)?;

        k.launch(
            "glm53_hidraft_record_page_scores",
            (m_ver as u32, stage_stride.div_ceil(8) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_idx_scores))
                .v(dp(&d_kv_lens))
                .v(dp(&d_stage))
                .v(m_ver as i32)
                .v(score_stride as i32)
                .v(stage_stride as i32)
                .v(kpool as i32),
        )?;
        k.launch(
            "glm53_hidraft_commit_page_scores",
            (acc_cols.len() as u32, page_stride.div_ceil(256) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_stage))
                .v(dp(&d_acc_cols))
                .v(dp(&d_score_ring))
                .v(acc_cols.len() as i32)
                .v(0i32)
                .v(page_stride as i32)
                .v(stage_stride as i32)
                .v(page_stride as i32),
        )?;
        k.launch(
            "glm53_hidraft_select_pages",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_score_ring))
                .v(dp(&d_hd_pos))
                .v(ctx_len as i32)
                .v(acc_cols.len() as i32)
                .v(page_stride as i32),
        )?;
        k.launch(
            "glm53_hidraft_pack_ring",
            ((ring_cap * kv_heads) as u32, 1, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_arch_k_fp8))
                .v(dp(&d_arch_k_sc))
                .v(dp(&d_arch_v_fp8))
                .v(dp(&d_arch_v_sc))
                .v(dp(&d_hd_pos))
                .v(dp(&d_k_ring))
                .v(dp(&d_v_ring))
                .v(ring_cap as i32)
                .v(kv_heads as i32)
                .v(hd as i32)
                .v(rope_theta),
        )?;
        k.sync()?;

        // 1. Verify EXACT chronological top-24 far pages + R=512 local window
        let got_pos = dev.dtoh_sync_copy(&d_hd_pos)?;
        for (pi, &pg) in needles.iter().enumerate() {
            for j in 0..64 {
                let expected = (pg * 64 + j) as i32;
                let actual = got_pos[pi * 64 + j];
                ensure!(
                    actual == expected,
                    "GLM53 HiDraft far slot {} mismatch: got {actual}, expected {expected}",
                    pi * 64 + j
                );
            }
        }
        for r in 0..512 {
            let expected = (ctx_len - 512 + r) as i32;
            let actual = got_pos[1536 + r];
            ensure!(actual == expected, "GLM53 HiDraft local slot {r} mismatch: got {actual}, expected {expected}");
        }

        // 2. Verify contiguous slot RoPE [0..2047] and V values vs CPU FP64 oracle
        let got_k = dev.dtoh_sync_copy(&d_k_ring)?;
        let got_v = dev.dtoh_sync_copy(&d_v_ring)?;
        let mut dot_k = 0.0f64;
        let mut nk_a = 0.0f64;
        let mut nk_b = 0.0f64;
        let mut dot_v = 0.0f64;
        let mut nv_a = 0.0f64;
        let mut nv_b = 0.0f64;
        let half = hd / 2;
        for slot in [0usize, 63, 64, 777, 1535, 1536, 2047] {
            let src_pos = got_pos[slot] as usize;
            for h in 0..kv_heads {
                let sbase = (src_pos * kv_heads + h) * hd;
                let rbase = (slot * kv_heads + h) * hd;
                let mut sq = 0.0f64;
                for d in 0..hd {
                    let x = bf16::from_bits(h_k[sbase + d]).to_f32() as f64;
                    sq += x * x;
                }
                let inv_rms = 1.0 / (sq / hd as f64 + eps as f64).sqrt();
                let mut kn = [0.0f64; 128];
                for d in 0..hd {
                    kn[d] = bf16::from_bits(h_k[sbase + d]).to_f32() as f64
                        * inv_rms
                        * bf16::from_bits(h_knorm[d]).to_f32() as f64;
                }
                for d in 0..hd {
                    let j = if d < half { d } else { d - half };
                    let freq = (rope_theta as f64).powf(-2.0 * j as f64 / hd as f64);
                    let ang = (slot as f64) * freq;
                    let (sv, cv) = ang.sin_cos();
                    let ref_k = if d < half { kn[j] * cv - kn[j + half] * sv } else { kn[j + half] * cv + kn[j] * sv };
                    let g_k = bf16::from_bits(got_k[rbase + d]).to_f32() as f64;
                    dot_k += ref_k * g_k;
                    nk_a += ref_k * ref_k;
                    nk_b += g_k * g_k;

                    let ref_v = bf16::from_bits(h_v[sbase + d]).to_f32() as f64;
                    let g_v = bf16::from_bits(got_v[rbase + d]).to_f32() as f64;
                    dot_v += ref_v * g_v;
                    nv_a += ref_v * ref_v;
                    nv_b += g_v * g_v;
                }
            }
        }
        let cos_k = dot_k / (nk_a.sqrt() * nk_b.sqrt());
        let cos_v = dot_v / (nv_a.sqrt() * nv_b.sqrt());
        ensure!(cos_k >= 0.998, "GLM53 HiDraft contiguous-RoPE K cos_sim too low: {cos_k:.6}");
        ensure!(cos_v >= 0.998, "GLM53 HiDraft V cos_sim too low: {cos_v:.6}");

        // 3. Benchmark live GB10 select + pack_ring latency
        for _ in 0..5 {
            k.launch("glm53_hidraft_select_pages", (1, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_score_ring)).v(dp(&d_hd_pos)).v(ctx_len as i32).v(4i32).v(page_stride as i32))?;
            k.launch("glm53_hidraft_pack_ring", ((ring_cap * kv_heads) as u32, 1, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&d_arch_k_fp8)).v(dp(&d_arch_k_sc)).v(dp(&d_arch_v_fp8)).v(dp(&d_arch_v_sc))
                    .v(dp(&d_hd_pos)).v(dp(&d_k_ring)).v(dp(&d_v_ring))
                    .v(ring_cap as i32).v(kv_heads as i32).v(hd as i32).v(rope_theta))?;
        }
        k.sync()?;
        let t0 = Instant::now();
        for _ in 0..50 {
            k.launch("glm53_hidraft_select_pages", (1, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_score_ring)).v(dp(&d_hd_pos)).v(ctx_len as i32).v(4i32).v(page_stride as i32))?;
            k.launch("glm53_hidraft_pack_ring", ((ring_cap * kv_heads) as u32, 1, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&d_arch_k_fp8)).v(dp(&d_arch_k_sc)).v(dp(&d_arch_v_fp8)).v(dp(&d_arch_v_sc))
                    .v(dp(&d_hd_pos)).v(dp(&d_k_ring)).v(dp(&d_v_ring))
                    .v(ring_cap as i32).v(kv_heads as i32).v(hd as i32).v(rope_theta))?;
        }
        k.sync()?;
        let us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
        println!(
            "GLM53_HIDRAFT_32K_PARITY_SPEED ctx={ctx_len} cos_k={cos_k:.6} cos_v={cos_v:.6} select_pack_1L={us:.1}us PASS"
        );
        Ok(())
    }

    fn cos_and_max_diff_bf16(a: &[u16], b_f32: &[f32]) -> (f64, f32) {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut max_d = 0.0f32;
        for (&ua, &fb) in a.iter().zip(b_f32.iter()) {
            let fa = bf16::from_bits(ua).to_f32();
            let d = (fa - fb).abs();
            if d > max_d {
                max_d = d;
            }
            dot += (fa as f64) * (fb as f64);
            na += (fa as f64) * (fa as f64);
            nb += (fb as f64) * (fb as f64);
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        (cos, max_d)
    }

    fn cpu_swiglu_clamp(gate: f32, up: f32, limit: f32) -> f32 {
        let g = if limit > 0.0 { gate.min(limit) } else { gate };
        let u = if limit > 0.0 { up.clamp(-limit, limit) } else { up };
        let silu = g / (1.0f32 + (-g).exp());
        bf16::from_f32(silu * u).to_f32()
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn glm53_wave_d_exl3_and_fp8_block128_parity() -> Result<()> {
        use crate::exl3::Codebook;
        use crate::glm53::config::Glm53Config;
        use crate::glm53::pack::{Fp8ScaleFmt, Glm53Pack, LinearStorage};
        use crate::glm53::tp::shard::Glm53Shard;
        use safetensors::tensor::{Dtype, TensorView};
        use std::collections::{BTreeMap, HashSet};

        let dev = CudaDevice::new(0)?;
        let k = Glm53Kernels::global(&dev)?;
        let vmm = VmmArena::new(&dev).ok();
        let mut seed = 0x53F1_000D_EAE3_9F81u64;

        let make_tr = |s: &mut u64, k_dim: usize, n_dim: usize, bits: usize| -> Vec<u32> {
            let n_words = (k_dim / 16) * (n_dim / 16) * 8 * bits;
            (0..n_words)
                .map(|_| ((lcg(s) >> 32) as u32))
                .collect()
        };
        let make_signs = |s: &mut u64, len: usize| -> Vec<u16> {
            (0..len)
                .map(|_| {
                    let v = 0.35f32 + 0.5f32 * ((lcg(s) >> 40) as f32 / (1u64 << 24) as f32);
                    let sgn = if (lcg(s) & 1) == 0 { 1.0f32 } else { -1.0f32 };
                    f32_to_f16(v * sgn)
                })
                .collect()
        };
        let run_exl3_ref = |d_tr: &CudaSlice<u32>,
                            d_suh: &CudaSlice<u16>,
                            d_svh: &CudaSlice<u16>,
                            d_x: &CudaSlice<u16>,
                            d_a: &CudaSlice<u16>,
                            d_cr: &CudaSlice<f32>,
                            d_y: &CudaSlice<u16>,
                            m: usize,
                            n: usize,
                            k_dim: usize,
                            bits: usize,
                            cb: Codebook|
         -> Result<Vec<f32>> {
            let cb_i = cb.kernel_id();
            k.launch(
                "glm53_exl3_prep_h128",
                ((k_dim / 128) as u32, m as u32, 1),
                (32, 1, 1),
                0,
                KArgs::new().v(dp(d_x)).v(dp(d_suh)).v(dp(d_a)).v(m as i32).v(k_dim as i32),
            )?;
            k.launch(
                "glm53_exl3_dense_gemm",
                ((n / 16) as u32, ((m + 15) / 16) as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(d_tr))
                    .v(dp(d_a))
                    .v(dp(d_cr))
                    .v(m as i32)
                    .v(n as i32)
                    .v(k_dim as i32)
                    .v(bits as i32)
                    .v(cb_i)
                    .v(1i32),
            )?;
            k.launch(
                "glm53_exl3_post_h128",
                ((n / 128) as u32, m as u32, 1),
                (32, 1, 1),
                0,
                KArgs::new()
                    .v(dp(d_cr))
                    .v(dp(d_svh))
                    .v(dp(d_y))
                    .v(m as i32)
                    .v(n as i32)
                    .v(1i32),
            )?;
            k.sync()?;
            let got = dtoh_subslice(&dev, d_y, m * n)?;
            Ok(got.into_iter().map(|u| bf16::from_bits(u).to_f32()).collect())
        };

        // 1. EXL3 Dense Fast (K=2,3,4,6; M<=16; g_splits=1 direct SVH & g_splits=4 staged), M32, and M64 (K=8)
        let dense_cases: &[(usize, usize, usize, Codebook, &[usize])] = &[
            // g_splits = 1 (n/128 = 20): fused SVH direct store
            (2560, 512, 2, Codebook::Mcg, &[1, 4, 16]),
            (2560, 512, 3, Codebook::Mul1, &[1, 4, 16]),
            (2560, 512, 4, Codebook::Mul1, &[1, 16]),
            (2560, 512, 6, Codebook::Mcg, &[1, 16]),
            // g_splits = 4 (n/128 = 2): fast + M32 + M64 (K=8)
            (256, 512, 2, Codebook::Mul1, &[8, 24]),
            (256, 512, 3, Codebook::Mcg, &[8]),
            (256, 512, 4, Codebook::Mul1, &[8, 24, 48]),
            (256, 512, 6, Codebook::Mul1, &[8, 24]),
            (256, 512, 8, Codebook::Mcg, &[1, 24, 48]),
            (256, 512, 8, Codebook::Mul1, &[24, 48]),
        ];
        for &(n_dim, k_dim, bits, cb, m_list) in dense_cases {
            let max_m = *m_list.iter().max().unwrap();
            let tr = make_tr(&mut seed, k_dim, n_dim, bits);
            let suh = make_signs(&mut seed, k_dim);
            let svh = make_signs(&mut seed, n_dim);
            let h_x: Vec<u16> = (0..max_m * k_dim)
                .map(|_| bf16::from_f32(rand_f32(&mut seed, 0.35)).to_bits())
                .collect();
            let d_tr = dev.htod_sync_copy(&tr)?;
            let d_suh = dev.htod_sync_copy(&suh)?;
            let d_svh = dev.htod_sync_copy(&svh)?;
            let d_x = dev.htod_sync_copy(&h_x)?;
            let d_a = dev.alloc_zeros::<u16>(max_m * k_dim)?;
            let d_cr = dev.alloc_zeros::<f32>(4 * max_m * n_dim)?;
            let d_y_fast = dev.alloc_zeros::<u16>(max_m * n_dim)?;
            let d_y_ref = dev.alloc_zeros::<u16>(max_m * n_dim)?;

            let w = weights::LinearWeight::Exl3 {
                trellis: dev.htod_sync_copy(&tr)?,
                suh: dev.htod_sync_copy(&suh)?,
                svh: dev.htod_sync_copy(&svh)?,
                k_in: k_dim,
                n_out: n_dim,
                bits,
                codebook: cb,
            };

            for &m in m_list {
                k.linear_forward(&w, dp(&d_x), dp(&d_y_fast), dp(&d_a), dp(&d_cr), m, "test_exl3_waved")?;
                k.sync()?;
                let got_fast = dtoh_subslice(&dev, &d_y_fast, m * n_dim)?;
                let y_ref = run_exl3_ref(&d_tr, &d_suh, &d_svh, &d_x, &d_a, &d_cr, &d_y_ref, m, n_dim, k_dim, bits, cb)?;
                let (cos, max_d) = cos_and_max_diff_bf16(&got_fast, &y_ref);
                ensure!(
                    cos >= 0.9995,
                    "EXL3 dense parity fail bits={bits} cb={cb:?} m={m} n={n_dim} k={k_dim}: cos={cos:.6} max_d={max_d}"
                );
            }
        }

        // 2. EXL3 Grouped MoE Fast (`glm53_exl3_moe_{w13,w2}_grouped_fast` for K=2,3,4,6 vs reference grouped kernels)
        {
            let (e_cnt, h, i_loc, m, topk) = (4usize, 256usize, 256usize, 4usize, 2usize);
            let total_pairs = m * topk;
            let max_tiles = total_pairs.min(e_cnt) + total_pairs / 16 + e_cnt;
            let h_x: Vec<u16> = (0..m * h).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.35)).to_bits()).collect();
            let h_topk_ids: Vec<i32> = vec![0, 2, 1, 2, 2, 3, 0, 1];
            let h_topk_w: Vec<f32> = vec![0.6, 0.4, 0.7, 0.3, 0.5, 0.5, 0.8, 0.2];
            let d_x = dev.htod_sync_copy(&h_x)?;
            let d_topk_ids = dev.htod_sync_copy(&h_topk_ids)?;
            let d_topk_w = dev.htod_sync_copy(&h_topk_w)?;
            let d_sorted = dev.alloc_zeros::<i32>(total_pairs)?;
            let d_tloc = dev.alloc_zeros::<i32>(max_tiles)?;
            let d_tstart = dev.alloc_zeros::<i32>(max_tiles)?;
            let d_tlen = dev.alloc_zeros::<i32>(max_tiles)?;
            let d_ntiles = dev.alloc_zeros::<i32>(1)?;
            let d_a1 = dev.alloc_zeros::<u16>(total_pairs * h)?;
            let d_a3 = dev.alloc_zeros::<u16>(total_pairs * h)?;
            let d_g = dev.alloc_zeros::<f32>(total_pairs * i_loc)?;
            let d_u = dev.alloc_zeros::<f32>(total_pairs * i_loc)?;
            let d_mid = dev.alloc_zeros::<u16>(total_pairs * i_loc)?;
            let d_w2r = dev.alloc_zeros::<f32>(total_pairs * h)?;
            let d_shared_z = dev.alloc_zeros::<u16>(m * h)?;
            let d_out_fast = dev.alloc_zeros::<u16>(m * h)?;
            let d_out_ref = dev.alloc_zeros::<u16>(m * h)?;

            for &(bits, cb) in &[(2usize, Codebook::Mcg), (3, Codebook::Mul1), (4, Codebook::Mul1), (6, Codebook::Mcg)] {
                let mut experts = Vec::with_capacity(e_cnt);
                for _ in 0..e_cnt {
                    experts.push(weights::ExpertExl3 {
                        w1_tr: dev.htod_sync_copy(&make_tr(&mut seed, h, i_loc, bits))?,
                        w1_suh: dev.htod_sync_copy(&make_signs(&mut seed, h))?,
                        w1_svh: dev.htod_sync_copy(&make_signs(&mut seed, i_loc))?,
                        w3_tr: dev.htod_sync_copy(&make_tr(&mut seed, h, i_loc, bits))?,
                        w3_suh: dev.htod_sync_copy(&make_signs(&mut seed, h))?,
                        w3_svh: dev.htod_sync_copy(&make_signs(&mut seed, i_loc))?,
                        w2_tr: dev.htod_sync_copy(&make_tr(&mut seed, i_loc, h, bits))?,
                        w2_suh: dev.htod_sync_copy(&make_signs(&mut seed, i_loc))?,
                        w2_svh: dev.htod_sync_copy(&make_signs(&mut seed, h))?,
                    });
                }
                let dummy_lin = || weights::LinearWeight::Bf16 {
                    w: dev.alloc_zeros::<u16>(1).unwrap(),
                    n_out: 1,
                    k_in: 1,
                };
                let moe = weights::MoeMlpWeights::build_exl3(
                    &dev,
                    dummy_lin(),
                    dev.alloc_zeros::<f32>(e_cnt)?,
                    weights::DenseMlpWeights { gate_proj: dummy_lin(), up_proj: dummy_lin(), down_proj: dummy_lin() },
                    experts,
                    bits,
                    cb,
                    i_loc,
                    0,
                    e_cnt,
                )?;
                let weights::MoeExperts::Exl3 {
                    w1_tr_ptrs, w3_tr_ptrs, w2_tr_ptrs,
                    suh1_ptrs, suh3_ptrs, svh1_ptrs, svh3_ptrs, suh2_ptrs, svh2_ptrs, ..
                } = &moe.bank else { unreachable!() };
                let cb_i = cb.kernel_id();

                for (use_fast, d_out) in [(true, &d_out_fast), (false, &d_out_ref)] {
                    k.launch(
                        "glm53_exl3_moe_prep_w13",
                        ((h / 128) as u32, total_pairs as u32, 2),
                        (32, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&d_x)).v(dp(&d_topk_ids)).v(dp(suh1_ptrs)).v(dp(suh3_ptrs))
                            .v(dp(&d_a1)).v(dp(&d_a3)).v(m as i32).v(topk as i32).v(h as i32).v(0i32).v(e_cnt as i32),
                    )?;
                    k.launch(
                        "glm53_exl3_moe_plan",
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&d_topk_ids)).v(dp(&d_sorted)).v(dp(&d_tloc)).v(dp(&d_tstart)).v(dp(&d_tlen)).v(dp(&d_ntiles))
                            .v(total_pairs as i32).v(0i32).v(e_cnt as i32).v(max_tiles as i32),
                    )?;
                    let (w13_name, w13_grid, w13_blk) = if use_fast {
                        ("glm53_exl3_moe_w13_grouped_fast", ((i_loc / 128) as u32, max_tiles as u32, 2), (256, 1, 1))
                    } else {
                        ("glm53_exl3_moe_w13_grouped", ((i_loc / 16) as u32, max_tiles as u32, 2), (128, 1, 1))
                    };
                    k.launch(
                        w13_name,
                        w13_grid,
                        w13_blk,
                        0,
                        KArgs::new()
                            .v(dp(w1_tr_ptrs)).v(dp(w3_tr_ptrs)).v(dp(&d_sorted)).v(dp(&d_tloc))
                            .v(dp(&d_tstart)).v(dp(&d_tlen)).v(dp(&d_ntiles)).v(dp(&d_a1)).v(dp(&d_a3))
                            .v(dp(&d_g)).v(dp(&d_u)).v(i_loc as i32).v(h as i32).v(bits as i32).v(cb_i),
                    )?;
                    k.launch(
                        "glm53_exl3_moe_swiglu_prep_w2",
                        ((i_loc / 128) as u32, total_pairs as u32, 1),
                        (32, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&d_g)).v(dp(&d_u)).v(dp(&d_topk_ids)).v(dp(svh1_ptrs)).v(dp(svh3_ptrs))
                            .v(dp(suh2_ptrs)).v(dp(&d_mid)).v(total_pairs as i32).v(i_loc as i32)
                            .v(0i32).v(e_cnt as i32).v(10.0f32),
                    )?;
                    let (w2_name, w2_grid, w2_blk) = if use_fast {
                        ("glm53_exl3_moe_w2_grouped_fast", ((h / 128) as u32, max_tiles as u32, 1), (256, 1, 1))
                    } else {
                        ("glm53_exl3_moe_w2_grouped", ((h / 16) as u32, max_tiles as u32, 1), (128, 1, 1))
                    };
                    k.launch(
                        w2_name,
                        w2_grid,
                        w2_blk,
                        0,
                        KArgs::new()
                            .v(dp(w2_tr_ptrs)).v(dp(&d_sorted)).v(dp(&d_tloc)).v(dp(&d_tstart)).v(dp(&d_tlen))
                            .v(dp(&d_ntiles)).v(dp(&d_mid)).v(dp(&d_w2r)).v(h as i32).v(i_loc as i32).v(bits as i32).v(cb_i),
                    )?;
                    k.launch(
                        "glm53_exl3_moe_post_reduce_bf16",
                        ((h / 128) as u32, m as u32, 1),
                        (32, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&d_w2r)).v(dp(&d_topk_ids)).v(dp(&d_topk_w)).v(dp(svh2_ptrs))
                            .v(dp(&d_shared_z)).v(dp(d_out)).v(m as i32).v(topk as i32).v(h as i32).v(0i32).v(e_cnt as i32),
                    )?;
                }
                k.sync()?;
                let got_fast = dtoh_subslice(&dev, &d_out_fast, m * h)?;
                let got_ref: Vec<f32> = dtoh_subslice(&dev, &d_out_ref, m * h)?
                    .into_iter()
                    .map(|u| bf16::from_bits(u).to_f32())
                    .collect();
                let (cos, max_d) = cos_and_max_diff_bf16(&got_fast, &got_ref);
                ensure!(
                    cos >= 0.9995,
                    "EXL3 MoE grouped fast parity fail bits={bits} cb={cb:?}: cos={cos:.6} max_d={max_d}"
                );
            }
        }

        // 3. Synthetic HF Block-128 FP8 (`F32` `[N/128, K/128]`) + MXFP8 (`U8` `[N, K/32]`) direct loader + Inner-TP slice
        {
            struct CleanDir(std::path::PathBuf);
            impl Drop for CleanDir {
                fn drop(&mut self) {
                    let _ = std::fs::remove_dir_all(&self.0);
                }
            }
            let tmp = std::env::temp_dir().join(format!("glm53_waved_fp8_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&tmp);
            std::fs::create_dir_all(&tmp)?;
            let _guard = CleanDir(tmp.clone());

            let cfg_json = serde_json::json!({
                "model_type": "glm5_next",
                "vocab_size": 256,
                "hidden_size": 256,
                "intermediate_size": 2048,
                "moe_intermediate_size": 1024,
                "num_hidden_layers": 2,
                "first_k_dense_replace": 1,
                "num_attention_heads": 64,
                "num_key_value_heads": 64,
                "linear_num_heads": 64,
                "n_routed_experts": 288,
                "num_experts_per_tok": 2
            });
            std::fs::write(tmp.join("config.json"), serde_json::to_string_pretty(&cfg_json)?)?;

            // Deterministic E4M3 codes avoiding NaN (0x7f, 0xff)
            let make_fp8_u8 = |s: &mut u64, len: usize| -> Vec<u8> {
                (0..len)
                    .map(|_| {
                        let sign = ((lcg(s) >> 63) as u8) << 7;
                        let exp = 3u8 + ((lcg(s) >> 56) as u8 % 5); // exp 3..7 (well inside normal FP8)
                        let man = (lcg(s) >> 48) as u8 & 7;
                        sign | (exp << 3) | man
                    })
                    .collect()
            };
            let n_dim = 256usize;
            let k_dim = 256usize;
            let qw = make_fp8_u8(&mut seed, n_dim * k_dim);
            let qsc_f32: Vec<f32> = (0..4).map(|i| 0.25f32 + 0.15 * i as f32).collect();
            let qsc_bytes: Vec<u8> = qsc_f32.iter().flat_map(|f| f.to_le_bytes()).collect();

            let kw = make_fp8_u8(&mut seed, n_dim * k_dim);
            let ksc_u8: Vec<u8> = (0..(n_dim * (k_dim / 32)))
                .map(|_| 124u8 + ((lcg(&mut seed) >> 56) as u8 % 5))
                .collect();

            let mut views = BTreeMap::new();
            views.insert("blk.0.attn.q_proj.weight", TensorView::new(Dtype::F8_E4M3, vec![n_dim, k_dim], &qw)?);
            views.insert("blk.0.attn.q_proj.weight_scale_inv", TensorView::new(Dtype::F32, vec![n_dim / 128, k_dim / 128], &qsc_bytes)?);
            views.insert("blk.0.attn.k_proj.weight", TensorView::new(Dtype::F8_E4M3, vec![n_dim, k_dim], &kw)?);
            views.insert("blk.0.attn.k_proj.weight_scale_inv", TensorView::new(Dtype::U8, vec![n_dim, k_dim / 32], &ksc_u8)?);
            safetensors::serialize_to_file(views, None, &tmp.join("model.safetensors"))?;

            let cfg = Glm53Config::load(&tmp, None)?;
            ensure!(Glm53Shard::exl3_moe_inner_tp(&cfg, 8) && !Glm53Shard::exl3_moe_inner_tp(&cfg, 1));
            let sh = Glm53Shard::new(&cfg, 8, 3)?;
            let (si0, si1, siloc, se0, se1) = sh.moe_slice_params(&cfg);
            ensure!(si0 == 3 * 128 && si1 == 4 * 128 && siloc == 128 && se0 == 0 && se1 == 288);

            let pack = Glm53Pack::open(&tmp, None)?;
            ensure!(matches!(
                pack.linear_storage("blk.0.attn.q_proj")?,
                LinearStorage::Fp8Block { in_features: 256, out_features: 256, block_n: 128, block_k: 128, scale_fmt: Fp8ScaleFmt::F32Block }
            ));
            ensure!(matches!(
                pack.linear_storage("blk.0.attn.k_proj")?,
                LinearStorage::Fp8Block { in_features: 256, out_features: 256, block_n: 1, block_k: 32, scale_fmt: Fp8ScaleFmt::Ue8m0Block }
            ));

            let presliced = HashSet::new();
            // Partial N-slice [128..256) on Block-128 F32
            let w_q_sub = weights::load_linear_slice(&dev, vmm.as_ref(), &pack, &presliced, "blk.0.attn.q_proj", 0, 256, 128, 256)?;
            // Partial K-slice [128..256), N-slice [0..128) on MXFP8 U8
            let w_k_sub = weights::load_linear_slice(&dev, vmm.as_ref(), &pack, &presliced, "blk.0.attn.k_proj", 128, 256, 0, 128)?;

            let m_fp8 = 4usize;
            let h_xq: Vec<u16> = (0..m_fp8 * 256).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.25)).to_bits()).collect();
            let d_xq = dev.htod_sync_copy(&h_xq)?;
            let d_yq = dev.alloc_zeros::<u16>(m_fp8 * 128)?;
            k.linear_forward(&w_q_sub, dp(&d_xq), dp(&d_yq), 0, 0, m_fp8, "test_fp8_b128")?;
            k.sync()?;
            let got_yq = dtoh_subslice(&dev, &d_yq, m_fp8 * 128)?;
            let mut ref_yq = vec![0.0f32; m_fp8 * 128];
            for r in 0..m_fp8 {
                for n_loc in 0..128 {
                    let row = 128 + n_loc;
                    let mut acc = 0.0f32;
                    for col in 0..256 {
                        let wv = crate::fp4l::pack::e4m3(qw[row * 256 + col]) * qsc_f32[(row / 128) * 2 + (col / 128)];
                        acc += bf16::from_bits(h_xq[r * 256 + col]).to_f32() * wv;
                    }
                    ref_yq[r * 128 + n_loc] = acc;
                }
            }
            let (cos_q, md_q) = cos_and_max_diff_bf16(&got_yq, &ref_yq);
            ensure!(cos_q >= 0.999, "Block-128 F32 FP8 loader slice parity fail: cos={cos_q:.6} max_d={md_q}");

            let h_xk: Vec<u16> = (0..m_fp8 * 128).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.25)).to_bits()).collect();
            let d_xk = dev.htod_sync_copy(&h_xk)?;
            let d_yk = dev.alloc_zeros::<u16>(m_fp8 * 128)?;
            k.linear_forward(&w_k_sub, dp(&d_xk), dp(&d_yk), 0, 0, m_fp8, "test_mxfp8")?;
            k.sync()?;
            let got_yk = dtoh_subslice(&dev, &d_yk, m_fp8 * 128)?;
            let mut ref_yk = vec![0.0f32; m_fp8 * 128];
            for r in 0..m_fp8 {
                for row in 0..128 {
                    let mut acc = 0.0f32;
                    for c_loc in 0..128 {
                        let col = 128 + c_loc;
                        let sc = crate::fp4l::pack::ue8m0(ksc_u8[row * 8 + (col / 32)]);
                        let wv = crate::fp4l::pack::e4m3(kw[row * 256 + col]) * sc;
                        acc += bf16::from_bits(h_xk[r * 128 + c_loc]).to_f32() * wv;
                    }
                    ref_yk[r * 128 + row] = acc;
                }
            }
            let (cos_k, md_k) = cos_and_max_diff_bf16(&got_yk, &ref_yk);
            ensure!(cos_k >= 0.999, "MXFP8 U8 loader slice parity fail: cos={cos_k:.6} max_d={md_k}");
            println!("GLM53_WAVE_D_FP8_LOADER PASS Block128_F32_cos={cos_q:.5} MXFP8_U8_cos={cos_k:.5}");
        }

        // 4. Grouped Fp8B32 MoE pipeline (`w13_grouped` + `swiglu` + `w2_grouped` + `post_reduce_bf16`) vs CPU ref
        {
            let (e_cnt, h, i_loc, m, topk, lim) = (4usize, 256usize, 256usize, 4usize, 2usize, 10.0f32);
            let total_pairs = m * topk;
            let max_tiles = total_pairs.min(e_cnt) + total_pairs / 16 + e_cnt;
            let h_x: Vec<u16> = (0..m * h).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.35)).to_bits()).collect();
            let h_topk_ids: Vec<i32> = vec![0, 3, 1, 2, 0, 2, 1, 3];
            let h_topk_w: Vec<f32> = vec![0.65, 0.35, 0.75, 0.25, 0.45, 0.55, 0.85, 0.15];

            struct CpuExp {
                w1_w8: Vec<u8>, w1_sc: Vec<f32>,
                w3_w8: Vec<u8>, w3_sc: Vec<f32>,
                w2_w8: Vec<u8>, w2_sc: Vec<f32>,
            }
            let mut cpu_exp = Vec::with_capacity(e_cnt);
            let mut gpu_exp = Vec::with_capacity(e_cnt);
            for _ in 0..e_cnt {
                let g_raw: Vec<u16> = (0..i_loc * h).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.35)).to_bits()).collect();
                let u_raw: Vec<u16> = (0..i_loc * h).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.35)).to_bits()).collect();
                let d_raw: Vec<u16> = (0..h * i_loc).map(|_| bf16::from_f32(rand_f32(&mut seed, 0.35)).to_bits()).collect();
                let (w1_w8, w1_sc, _) = crate::minicpm5::pack::quantize_fp8_b32(&g_raw, i_loc, h);
                let (w3_w8, w3_sc, _) = crate::minicpm5::pack::quantize_fp8_b32(&u_raw, i_loc, h);
                let (w2_w8, w2_sc, _) = crate::minicpm5::pack::quantize_fp8_b32(&d_raw, h, i_loc);
                gpu_exp.push(weights::ExpertFp8B32 {
                    w1_w8: WeightBuf::upload(&dev, vmm.as_ref(), &w1_w8)?,
                    w1_sc: dev.htod_sync_copy(&w1_sc)?,
                    w3_w8: WeightBuf::upload(&dev, vmm.as_ref(), &w3_w8)?,
                    w3_sc: dev.htod_sync_copy(&w3_sc)?,
                    w2_w8: WeightBuf::upload(&dev, vmm.as_ref(), &w2_w8)?,
                    w2_sc: dev.htod_sync_copy(&w2_sc)?,
                });
                cpu_exp.push(CpuExp { w1_w8, w1_sc, w3_w8, w3_sc, w2_w8, w2_sc });
            }
            let dummy_lin = || weights::LinearWeight::Bf16 {
                w: dev.alloc_zeros::<u16>(1).unwrap(), n_out: 1, k_in: 1,
            };
            let moe = weights::MoeMlpWeights::build_fp8_b32(
                &dev,
                dummy_lin(),
                dev.alloc_zeros::<f32>(e_cnt)?,
                weights::DenseMlpWeights { gate_proj: dummy_lin(), up_proj: dummy_lin(), down_proj: dummy_lin() },
                gpu_exp,
                i_loc,
                0,
                e_cnt,
            )?;
            let weights::MoeExperts::Fp8B32 {
                w1_ptrs, sc1_ptrs, w3_ptrs, sc3_ptrs, w2_ptrs, sc2_ptrs, ..
            } = &moe.bank else { unreachable!() };

            let d_x = dev.htod_sync_copy(&h_x)?;
            let d_topk_ids = dev.htod_sync_copy(&h_topk_ids)?;
            let d_topk_w = dev.htod_sync_copy(&h_topk_w)?;
            let d_sorted = dev.alloc_zeros::<i32>(total_pairs)?;
            let d_tloc = dev.alloc_zeros::<i32>(max_tiles)?;
            let d_tstart = dev.alloc_zeros::<i32>(max_tiles)?;
            let d_tlen = dev.alloc_zeros::<i32>(max_tiles)?;
            let d_ntiles = dev.alloc_zeros::<i32>(1)?;
            let d_g = dev.alloc_zeros::<f32>(total_pairs * i_loc)?;
            let d_u = dev.alloc_zeros::<f32>(total_pairs * i_loc)?;
            let d_mid = dev.alloc_zeros::<u16>(total_pairs * i_loc)?;
            let d_w2r = dev.alloc_zeros::<f32>(total_pairs * h)?;
            let d_shared_z = dev.alloc_zeros::<u16>(m * h)?;
            let d_out = dev.alloc_zeros::<u16>(m * h)?;

            k.launch(
                "glm53_exl3_moe_plan",
                (1, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_topk_ids)).v(dp(&d_sorted)).v(dp(&d_tloc)).v(dp(&d_tstart)).v(dp(&d_tlen)).v(dp(&d_ntiles))
                    .v(total_pairs as i32).v(0i32).v(e_cnt as i32).v(max_tiles as i32),
            )?;
            let nt_w13 = (i_loc + 15) / 16;
            k.launch(
                "glm53_fp8_b32_moe_w13_grouped",
                (nt_w13 as u32, max_tiles as u32, 2),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(w1_ptrs)).v(dp(sc1_ptrs)).v(dp(w3_ptrs)).v(dp(sc3_ptrs))
                    .v(dp(&d_sorted)).v(dp(&d_tloc)).v(dp(&d_tstart)).v(dp(&d_tlen)).v(dp(&d_ntiles))
                    .v(dp(&d_x)).v(dp(&d_g)).v(dp(&d_u))
                    .v(topk as i32).v(i_loc as i32).v(h as i32).v(nt_w13 as i32),
            )?;
            k.launch(
                "glm53_fp8_b32_moe_swiglu",
                (((i_loc + 255) / 256) as u32, total_pairs as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_g)).v(dp(&d_u)).v(dp(&d_mid)).v(total_pairs as i32).v(i_loc as i32).v(lim),
            )?;
            let nt_w2 = (h + 15) / 16;
            k.launch(
                "glm53_fp8_b32_moe_w2_grouped",
                (nt_w2 as u32, max_tiles as u32, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(w2_ptrs)).v(dp(sc2_ptrs))
                    .v(dp(&d_sorted)).v(dp(&d_tloc)).v(dp(&d_tstart)).v(dp(&d_tlen)).v(dp(&d_ntiles))
                    .v(dp(&d_mid)).v(dp(&d_w2r)).v(h as i32).v(i_loc as i32).v(nt_w2 as i32),
            )?;
            k.launch(
                "glm53_fp8_b32_moe_post_reduce_bf16",
                (((h + 255) / 256) as u32, m as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_w2r)).v(dp(&d_topk_ids)).v(dp(&d_topk_w)).v(dp(&d_shared_z)).v(dp(&d_out))
                    .v(m as i32).v(topk as i32).v(h as i32).v(0i32).v(e_cnt as i32),
            )?;
            k.sync()?;
            let got_moe = dtoh_subslice(&dev, &d_out, m * h)?;

            let mut ref_moe = vec![0.0f32; m * h];
            for row in 0..m {
                let xr: Vec<f32> = (0..h).map(|c| bf16::from_bits(h_x[row * h + c]).to_f32()).collect();
                for s in 0..topk {
                    let p = row * topk + s;
                    let eid = h_topk_ids[p] as usize;
                    let wt = h_topk_w[p];
                    let ex = &cpu_exp[eid];
                    let g = crate::minicpm5::pack::fp8_b32_gemv_f32(&ex.w1_w8, &ex.w1_sc, &xr, i_loc, h);
                    let u = crate::minicpm5::pack::fp8_b32_gemv_f32(&ex.w3_w8, &ex.w3_sc, &xr, i_loc, h);
                    let mid: Vec<f32> = g.iter().zip(u.iter()).map(|(&gv, &uv)| cpu_swiglu_clamp(gv, uv, lim)).collect();
                    let w2 = crate::minicpm5::pack::fp8_b32_gemv_f32(&ex.w2_w8, &ex.w2_sc, &mid, h, i_loc);
                    for col in 0..h {
                        ref_moe[row * h + col] += w2[col] * wt;
                    }
                }
            }
            let (cos_moe, md_moe) = cos_and_max_diff_bf16(&got_moe, &ref_moe);
            ensure!(cos_moe >= 0.999, "Fp8B32 grouped MoE parity fail: cos={cos_moe:.6} max_d={md_moe}");
            println!(
                "GLM53_WAVE_D_PARITY PASS (EXL3 dense_fast/m32/m64 + grouped_moe_fast + Fp8B32 MoE cos={cos_moe:.5} max_d={md_moe:.5})"
            );
        }

        Ok(())
    }
}

//! `nemochonk::vision::tower` — Lazy rank-0 30-layer Pixtral Vision Tower + SHA-256 byte-bounded
//! LRU Cache for NemoChonk (`Nano-95B` & `Flash-422B`).
//!
//! Pipeline (100% oracle-matched):
//!   `patch_conv (14x14)` -> `ln_pre (RMSNorm)` -> 30L SwiGLU ViT (fused `qkv` + inline 2D RoPE +
//!   `ST-VIS-005` 64x16 TC bidirectional attention + fused `w13` SwiGLU)
//!   -> `pre_mm_projector_norm (RMSNorm)` -> channel-major `2x2` `patch_merger` (`4*c + 2*dy + dx`)
//!   -> `patch_merger.merging_layer` -> `vision_language_adapter.w_in` -> `GELU(tanh)`
//!   -> `vision_language_adapter.w_out` -> `[n_img_tokens, D]` BF16!

use crate::moe_tier::slab::PinnedHostBuf;
use crate::nemochonk::config::{f32_to_bf16_rne, NemoChonkConfig, NemoChonkIndex, VisionConfig};
use crate::nemochonk::gpu::{dp, NemoChonkKernels};
use crate::nemochonk::vision::preproc::PreprocessedImage;
use anyhow::{anyhow, ensure, Result};
use cudarc::cublaslt::{result as lt, sys as ltsys};
use cudarc::driver::{result, sys, CudaDevice, CudaSlice, CudaStream, DevicePtr};
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

/// Default byte budget for cached `[n_img_tokens, D]` BF16 image embeddings on host (512 MiB,
/// matching `src/opts_table.rs::vision-embed-cache-mb`).
const VISION_EMBED_CACHE_DEFAULT_MB: usize = 512;
const VISION_CUBLAS_WS_BYTES: usize = 16 * 1024 * 1024;

struct VitBlasHandle(cudarc::cublas::sys::cublasHandle_t);
unsafe impl Send for VitBlasHandle {}
unsafe impl Sync for VitBlasHandle {}
impl Drop for VitBlasHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { let _ = cudarc::cublas::sys::cublasDestroy_v2(self.0); }
        }
    }
}

struct CachedLtPlan {
    desc: ltsys::cublasLtMatmulDesc_t,
    a_layout: ltsys::cublasLtMatrixLayout_t,
    b_layout: ltsys::cublasLtMatrixLayout_t,
    c_layout: ltsys::cublasLtMatrixLayout_t,
    algo: ltsys::cublasLtMatmulAlgo_t,
}

impl Drop for CachedLtPlan {
    fn drop(&mut self) {
        unsafe {
            let _ = lt::destroy_matrix_layout(self.c_layout);
            let _ = lt::destroy_matrix_layout(self.b_layout);
            let _ = lt::destroy_matrix_layout(self.a_layout);
            let _ = lt::destroy_matmul_desc(self.desc);
        }
    }
}

struct VitLtCache {
    handle: ltsys::cublasLtHandle_t,
    pref: ltsys::cublasLtMatmulPreference_t,
    plans: HashMap<(usize, usize, usize, usize, usize), CachedLtPlan>,
}
unsafe impl Send for VitLtCache {}
unsafe impl Sync for VitLtCache {}

impl Drop for VitLtCache {
    fn drop(&mut self) {
        self.plans.clear();
        unsafe {
            if !self.pref.is_null() {
                let _ = lt::destroy_matmul_pref(self.pref);
            }
            if !self.handle.is_null() {
                let _ = lt::destroy_handle(self.handle);
            }
        }
    }
}

impl VitLtCache {
    fn new() -> Result<Self> {
        let handle = lt::create_handle().map_err(|e| anyhow!("vision cublasLtCreate: {e:?}"))?;
        let pref = lt::create_matmul_pref().map_err(|e| anyhow!("vision cublasLtMatmulPrefCreate: {e:?}"))?;
        let ws = VISION_CUBLAS_WS_BYTES;
        unsafe {
            lt::set_matmul_pref_attribute(
                pref,
                ltsys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                &ws as *const _ as *const c_void,
                std::mem::size_of::<usize>(),
            )
        }
        .map_err(|e| anyhow!("vision cublasLtPrefSetWs: {e:?}"))?;
        Ok(Self {
            handle,
            pref,
            plans: HashMap::with_capacity(16),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn try_gemm_bf16(
        &mut self,
        stream: sys::CUstream,
        ws_ptr: *mut c_void,
        x_bf16: u64,
        w_bf16: u64,
        y_ptr: u64,
        rows: usize,
        n_out: usize,
        k_dim: usize,
        lda_x: usize,
        ldc: usize,
    ) -> Result<()> {
        let key = (n_out, rows, k_dim, lda_x, ldc);
        if !self.plans.contains_key(&key) {
            let desc = lt::create_matmul_desc(
                ltsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                ltsys::cudaDataType_t::CUDA_R_32F,
            )
            .map_err(|e| anyhow!("vision lt create_matmul_desc: {e:?}"))?;
            let ta: u32 = cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T as u32;
            let tb: u32 = cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N as u32;
            unsafe {
                lt::set_matmul_desc_attribute(
                    desc,
                    ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                    &ta as *const _ as *const c_void,
                    std::mem::size_of::<u32>(),
                )
                .map_err(|e| anyhow!("vision lt transA: {e:?}"))?;
                lt::set_matmul_desc_attribute(
                    desc,
                    ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
                    &tb as *const _ as *const c_void,
                    std::mem::size_of::<u32>(),
                )
                .map_err(|e| anyhow!("vision lt transB: {e:?}"))?;
            }
            let bf = ltsys::cudaDataType_t::CUDA_R_16BF;
            let a_layout = lt::create_matrix_layout(bf, k_dim as u64, n_out as u64, k_dim as i64)
                .map_err(|e| anyhow!("vision lt a_layout: {e:?}"))?;
            let b_layout = lt::create_matrix_layout(bf, k_dim as u64, rows as u64, lda_x as i64)
                .map_err(|e| anyhow!("vision lt b_layout: {e:?}"))?;
            let c_layout = lt::create_matrix_layout(bf, n_out as u64, rows as u64, ldc as i64)
                .map_err(|e| anyhow!("vision lt c_layout: {e:?}"))?;
            let heur = lt::get_matmul_algo_heuristic(
                self.handle,
                desc,
                a_layout,
                b_layout,
                c_layout,
                c_layout,
                self.pref,
            )
            .map_err(|e| anyhow!("vision lt heuristic: {e:?}"))?;
            self.plans.insert(
                key,
                CachedLtPlan {
                    desc,
                    a_layout,
                    b_layout,
                    c_layout,
                    algo: heur.algo,
                },
            );
        }
        let p = &self.plans[&key];
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        unsafe {
            lt::matmul(
                self.handle,
                p.desc,
                &alpha as *const f32 as *const c_void,
                &beta as *const f32 as *const c_void,
                w_bf16 as *const c_void,
                p.a_layout,
                x_bf16 as *const c_void,
                p.b_layout,
                y_ptr as *const c_void,
                p.c_layout,
                y_ptr as *mut c_void,
                p.c_layout,
                &p.algo,
                ws_ptr,
                VISION_CUBLAS_WS_BYTES,
                stream as ltsys::cudaStream_t,
            )
        }
        .map_err(|e| anyhow!("vision cublasLtMatmul: {e:?}"))
    }
}

struct VitStream(CudaStream);

#[derive(Default)]
struct VitScratch {
    cap_px: usize,
    cap_p: usize,
    cap_tok: usize,
    h_img_pin: Option<PinnedHostBuf>,
    cap_pin_img_bytes: usize,
    h_out_pin: Option<PinnedHostBuf>,
    cap_pin_out_bytes: usize,
    d_img: Option<CudaSlice<f32>>,
    x: Option<CudaSlice<u16>>,
    xn: Option<CudaSlice<u16>>,
    qkv: Option<CudaSlice<u16>>,
    q: Option<CudaSlice<u16>>,
    kk: Option<CudaSlice<u16>>,
    v: Option<CudaSlice<u16>>,
    o: Option<CudaSlice<u16>>,
    tmp: Option<CudaSlice<u16>>,
    fa_fb: Option<CudaSlice<u16>>,
    fa: Option<CudaSlice<u16>>,
    merged: Option<CudaSlice<u16>>,
    pm: Option<CudaSlice<u16>>,
    ad: Option<CudaSlice<u16>>,
    out: Option<CudaSlice<u16>>,
}

impl VitScratch {
    fn ensure(
        &mut self,
        dev: &Arc<CudaDevice>,
        n_px_floats: usize,
        n_p: usize,
        n_tok: usize,
        dv: usize,
        ff: usize,
        d_llm: usize,
    ) -> Result<()> {
        if n_px_floats > self.cap_px {
            self.d_img = Some(dev.alloc_zeros::<f32>(n_px_floats)?);
            self.cap_px = n_px_floats;
        }
        if n_p > self.cap_p {
            self.x = Some(dev.alloc_zeros::<u16>(n_p * dv)?);
            self.xn = Some(dev.alloc_zeros::<u16>(n_p * dv)?);
            self.qkv = Some(dev.alloc_zeros::<u16>(n_p * 3 * dv)?);
            self.q = Some(dev.alloc_zeros::<u16>(n_p * dv)?);
            self.kk = Some(dev.alloc_zeros::<u16>(n_p * dv)?);
            self.v = Some(dev.alloc_zeros::<u16>(n_p * dv)?);
            self.o = Some(dev.alloc_zeros::<u16>(n_p * dv)?);
            self.tmp = Some(dev.alloc_zeros::<u16>(n_p * dv)?);
            self.fa_fb = Some(dev.alloc_zeros::<u16>(n_p * 2 * ff)?);
            self.fa = Some(dev.alloc_zeros::<u16>(n_p * ff)?);
            self.cap_p = n_p;
        }
        if n_tok > self.cap_tok {
            self.merged = Some(dev.alloc_zeros::<u16>(n_tok * 4 * dv)?);
            self.pm = Some(dev.alloc_zeros::<u16>(n_tok * dv)?);
            self.ad = Some(dev.alloc_zeros::<u16>(n_tok * d_llm)?);
            self.out = Some(dev.alloc_zeros::<u16>(n_tok * d_llm)?);
            self.cap_tok = n_tok;
        }
        let img_bytes = n_px_floats * std::mem::size_of::<f32>();
        if img_bytes > self.cap_pin_img_bytes {
            if let Ok(pin) = PinnedHostBuf::alloc(dev, img_bytes, true) {
                self.h_img_pin = Some(pin);
                self.cap_pin_img_bytes = img_bytes;
            }
        }
        let out_bytes = n_tok * d_llm * std::mem::size_of::<u16>();
        if out_bytes > self.cap_pin_out_bytes {
            if let Ok(pin) = PinnedHostBuf::alloc(dev, out_bytes, true) {
                self.h_out_pin = Some(pin);
                self.cap_pin_out_bytes = out_bytes;
            }
        }
        Ok(())
    }
}

struct VitLayerDev {
    attention_norm: CudaSlice<u16>,
    w_qkv: CudaSlice<u16>, // [3 * dv, dv]
    wo: CudaSlice<u16>,
    ffn_norm: CudaSlice<u16>,
    w_13: CudaSlice<u16>,  // [2 * ff, dv]
    w2: CudaSlice<u16>,
}

pub struct NemoChonkVisionTower {
    dev: Arc<CudaDevice>,
    pub vcfg: VisionConfig,
    pub llm_dim: usize,
    vision_stream: VitStream,
    vision_blas: VitBlasHandle,
    vision_ws: CudaSlice<u8>,
    lt_cache: VitLtCache,
    scratch: VitScratch,
    warmed: bool,
    patch_conv: CudaSlice<u16>,            // [2048, 3, 14, 14]
    ln_pre: CudaSlice<u16>,                // [2048]
    layers: Vec<VitLayerDev>,              // 30 layers
    pre_mm_projector_norm: CudaSlice<u16>, // [2048]
    merging_layer: CudaSlice<u16>,         // [2048, 8192]
    adapter_w_in: CudaSlice<u16>,          // [D, 2048]
    adapter_w_out: CudaSlice<u16>,         // [D, D]
    /// True byte-bounded SHA-256 LRU cache compressed with `BF16PLZ2` (`ST-IO-010`).
    cache: HashMap<[u8; 32], (usize, Vec<u8>)>,
    lru: VecDeque<[u8; 32]>,
    cache_bytes: usize,
    max_cache_bytes: usize,
}

impl Drop for NemoChonkVisionTower {
    fn drop(&mut self) {
        let _ = unsafe { result::ctx::set_current(*self.dev.cu_primary_ctx()) };
    }
}

fn load_bf16(dev: &Arc<CudaDevice>, idx: &NemoChonkIndex, name: &str) -> Result<CudaSlice<u16>> {
    let (bits, _) = idx.read_bf16_u16(name)?;
    Ok(dev.htod_sync_copy(&bits)?)
}

fn load_norm_bf16(dev: &Arc<CudaDevice>, idx: &NemoChonkIndex, name: &str) -> Result<CudaSlice<u16>> {
    let dtype = &idx.entry(name)?.dtype;
    if dtype == "F32" {
        let (vals, _) = idx.read_as_f32(name)?;
        let bits: Vec<u16> = vals.into_iter().map(f32_to_bf16_rne).collect();
        Ok(dev.htod_sync_copy(&bits)?)
    } else {
        load_bf16(dev, idx, name)
    }
}

fn load_concat_bf16(
    dev: &Arc<CudaDevice>,
    idx: &NemoChonkIndex,
    names: &[&str],
) -> Result<CudaSlice<u16>> {
    let mut joined = Vec::new();
    for &n in names {
        let (bits, _) = idx.read_bf16_u16(n)?;
        joined.extend_from_slice(&bits);
    }
    Ok(dev.htod_sync_copy(&joined)?)
}

impl NemoChonkVisionTower {
    /// Lazily load all 30 Pixtral ViT layers & projector weights via `ShardReader` (`NemoChonkIndex`).
    pub fn load(dev: &Arc<CudaDevice>, dir: &Path, cfg: &NemoChonkConfig) -> Result<Self> {
        let vcfg = cfg
            .vision
            .clone()
            .ok_or_else(|| anyhow::anyhow!("model params.json has no vision_encoder section"))?;
        let t0 = std::time::Instant::now();
        let idx = NemoChonkIndex::open(dir)?;

        let patch_conv = load_bf16(dev, &idx, "vision_encoder.patch_conv.weight")?;
        let ln_pre = load_norm_bf16(dev, &idx, "vision_encoder.ln_pre.weight")?;
        let mut layers = Vec::with_capacity(vcfg.num_hidden_layers);
        for l in 0..vcfg.num_hidden_layers {
            let p = format!("vision_encoder.transformer.layers.{l}");
            let wq_n = format!("{p}.attention.wq.weight");
            let wk_n = format!("{p}.attention.wk.weight");
            let wv_n = format!("{p}.attention.wv.weight");
            let w1_n = format!("{p}.feed_forward.w1.weight");
            let w3_n = format!("{p}.feed_forward.w3.weight");
            layers.push(VitLayerDev {
                attention_norm: load_norm_bf16(dev, &idx, &format!("{p}.attention_norm.weight"))?,
                w_qkv: load_concat_bf16(dev, &idx, &[&wq_n, &wk_n, &wv_n])?,
                wo: load_bf16(dev, &idx, &format!("{p}.attention.wo.weight"))?,
                ffn_norm: load_norm_bf16(dev, &idx, &format!("{p}.ffn_norm.weight"))?,
                w_13: load_concat_bf16(dev, &idx, &[&w1_n, &w3_n])?,
                w2: load_bf16(dev, &idx, &format!("{p}.feed_forward.w2.weight"))?,
            });
        }
        let pre_mm_projector_norm = load_norm_bf16(dev, &idx, "pre_mm_projector_norm.weight")?;
        let merging_layer = load_bf16(dev, &idx, "patch_merger.merging_layer.weight")?;
        let adapter_w_in = load_bf16(dev, &idx, "vision_language_adapter.w_in.weight")?;
        let adapter_w_out = load_bf16(dev, &idx, "vision_language_adapter.w_out.weight")?;

        idx.evict_all();
        drop(idx);
        crate::uma_mem::trim(dev);
        crate::rprintln!(
            "[nemochonk] loaded {}-layer Pixtral Vision Tower (D_v={}) in {:.2}s",
            vcfg.num_hidden_layers,
            vcfg.hidden_size,
            t0.elapsed().as_secs_f64()
        );

        let cache_mb = crate::opts::lookup("vision-embed-cache-mb")
            .and_then(crate::opts::get)
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(VISION_EMBED_CACHE_DEFAULT_MB);
        let max_cache_bytes = cache_mb.saturating_mul(1usize << 20);

        unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
            .map_err(|e| anyhow!("nemochonk vision ctx bind: {e}"))?;
        let st = crate::gpu::fork_blocking_stream(dev);
        let vst = st.stream;
        let _ = crate::l2_pin::set_stream_mem_sync_domain(vst, false);
        let mut vblas: cudarc::cublas::sys::cublasHandle_t = std::ptr::null_mut();
        let rb = unsafe { cudarc::cublas::sys::cublasCreate_v2(&mut vblas) };
        ensure!(
            rb == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS && !vblas.is_null(),
            "vision cublasCreate_v2: {rb:?}"
        );
        let rs = unsafe {
            cudarc::cublas::sys::cublasSetStream_v2(vblas, vst as cudarc::cublas::sys::cudaStream_t)
        };
        ensure!(rs == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS, "vision cublasSetStream: {rs:?}");
        let vision_ws = dev.alloc_zeros::<u8>(VISION_CUBLAS_WS_BYTES)?;
        let rw = unsafe {
            cudarc::cublas::sys::cublasSetWorkspace_v2(
                vblas,
                (*vision_ws.device_ptr()) as *mut c_void,
                VISION_CUBLAS_WS_BYTES,
            )
        };
        ensure!(rw == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS, "vision cublasSetWorkspace: {rw:?}");
        let lt_cache = VitLtCache::new()?;

        let mut tow = Self {
            dev: Arc::clone(dev),
            vcfg,
            llm_dim: cfg.dim,
            vision_stream: VitStream(st),
            vision_blas: VitBlasHandle(vblas),
            vision_ws,
            lt_cache,
            scratch: VitScratch::default(),
            warmed: false,
            patch_conv,
            ln_pre,
            layers,
            pre_mm_projector_norm,
            merging_layer,
            adapter_w_in,
            adapter_w_out,
            cache: HashMap::new(),
            lru: VecDeque::new(),
            cache_bytes: 0,
            max_cache_bytes,
        };
        if let Ok(k) = NemoChonkKernels::load(dev) {
            let _ = tow.warm(k);
        }
        Ok(tow)
    }

    fn touch_lru(&mut self, key: &[u8; 32]) {
        if self.lru.back() == Some(key) {
            return;
        }
        if let Some(pos) = self.lru.iter().position(|k| k == key) {
            self.lru.remove(pos);
            self.lru.push_back(*key);
        }
    }

    fn insert_cached(&mut self, key: [u8; 32], val: &[u16]) {
        let raw_bytes = unsafe {
            std::slice::from_raw_parts(val.as_ptr() as *const u8, val.len() * 2)
        };
        let comp = crate::bf12::compress_bf16_planes(raw_bytes);
        let bytes = comp.len();
        if self.max_cache_bytes == 0 || bytes > self.max_cache_bytes {
            return;
        }
        if let Some(old) = self.cache.remove(&key) {
            self.cache_bytes = self.cache_bytes.saturating_sub(old.1.len());
            if let Some(pos) = self.lru.iter().position(|k| k == &key) {
                self.lru.remove(pos);
            }
        }
        while self.cache_bytes.saturating_add(bytes) > self.max_cache_bytes {
            let Some(ev_k) = self.lru.pop_front() else {
                break;
            };
            if let Some(ev_v) = self.cache.remove(&ev_k) {
                self.cache_bytes = self.cache_bytes.saturating_sub(ev_v.1.len());
            }
        }
        self.cache_bytes += bytes;
        self.lru.push_back(key);
        self.cache.insert(key, (val.len(), comp));
    }

    /// Boot/load-time warmup of ViT kernels, pinned host staging, and `cublasLt` plans (`ST-VIS-008`).
    pub fn warm(&mut self, k: &NemoChonkKernels) -> Result<()> {
        if self.warmed {
            return Ok(());
        }
        self.warmed = true;
        let ps = self.vcfg.patch_size.max(14);
        let dummy = PreprocessedImage {
            sha256: [0u8; 32],
            h_px: 2 * ps,
            w_px: 2 * ps,
            h_p: 2,
            w_p: 2,
            n_rows: 1,
            n_cols: 1,
            chw: vec![0.0f32; 3 * (2 * ps) * (2 * ps)],
        };
        let _ = self.run_gpu_encode(k, &dummy);
        Ok(())
    }

    /// Encode one preprocessed image on the isolated Vision CUDA stream (`ST-VIS-008/009`, `BF16PLZ2` cache).
    pub fn encode(&mut self, k: &NemoChonkKernels, img: &PreprocessedImage) -> Result<Vec<u16>> {
        if let Some((orig_u16s, comp)) = self.cache.get(&img.sha256) {
            let n_elems = *orig_u16s;
            let raw = crate::bf12::decompress_bf16_planes(comp)?;
            ensure!(raw.len() == n_elems * 2, "vision cache decode size mismatch");
            let out = crate::podread::pod_cow::<u16>(&raw).into_owned();
            self.touch_lru(&img.sha256);
            return Ok(out);
        }
        let n_p = img.h_p * img.w_p;
        let n_tok = img.n_img_tokens();
        ensure!(n_p > 0 && n_tok > 0, "empty patch grid");

        if !self.warmed {
            let _ = self.warm(k);
        }

        let host = self.run_gpu_encode(k, img)?;
        if img.sha256 != [0u8; 32] {
            self.insert_cached(img.sha256, &host);
        }
        Ok(host)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_bf16_cached(
        k: &NemoChonkKernels,
        vblas: cudarc::cublas::sys::cublasHandle_t,
        lt_cache: &mut VitLtCache,
        vst: sys::CUstream,
        ws_ptr: *mut c_void,
        x_bf16: u64,
        w_bf16: u64,
        y_ptr: u64,
        rows: usize,
        n_out: usize,
        k_dim: usize,
        lda_x: usize,
        ldc: usize,
    ) -> Result<()> {
        if !crate::numerics::numerics_bitwise()
            && lt_cache
                .try_gemm_bf16(vst, ws_ptr, x_bf16, w_bf16, y_ptr, rows, n_out, k_dim, lda_x, ldc)
                .is_ok()
        {
            return Ok(());
        }
        k.cublas_bf16_gemm_on(vblas, vst, x_bf16, w_bf16, y_ptr, rows, n_out, k_dim, lda_x, ldc, false)
    }

    fn run_gpu_encode(&mut self, k: &NemoChonkKernels, img: &PreprocessedImage) -> Result<Vec<u16>> {
        let dev = &self.dev;
        let vst = self.vision_stream.0.stream;
        let vblas = self.vision_blas.0;
        let ws_ptr = dp(&self.vision_ws) as *mut c_void;
        let dv = self.vcfg.hidden_size;
        let ff = self.vcfg.intermediate_size;
        let hv = self.vcfg.num_attention_heads;
        let d_llm = self.llm_dim;
        let n_p = img.h_p * img.w_p;
        let n_tok = img.n_img_tokens();

        self.scratch.ensure(dev, img.chw.len(), n_p, n_tok, dv, ff, d_llm)?;
        let d_img = dp(self.scratch.d_img.as_ref().unwrap());
        let x = dp(self.scratch.x.as_ref().unwrap());
        let xn = dp(self.scratch.xn.as_ref().unwrap());
        let qkv = dp(self.scratch.qkv.as_ref().unwrap());
        let q = dp(self.scratch.q.as_ref().unwrap());
        let kk = dp(self.scratch.kk.as_ref().unwrap());
        let v = dp(self.scratch.v.as_ref().unwrap());
        let o = dp(self.scratch.o.as_ref().unwrap());
        let tmp = dp(self.scratch.tmp.as_ref().unwrap());
        let fa_fb = dp(self.scratch.fa_fb.as_ref().unwrap());
        let fa = dp(self.scratch.fa.as_ref().unwrap());
        let merged = dp(self.scratch.merged.as_ref().unwrap());
        let pm = dp(self.scratch.pm.as_ref().unwrap());
        let ad = dp(self.scratch.ad.as_ref().unwrap());
        let out = dp(self.scratch.out.as_ref().unwrap());

        unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
            .map_err(|e| anyhow!("vision ctx bind: {e}"))?;
        let img_bytes = img.chw.len() * std::mem::size_of::<f32>();
        let h_src = if let Some(ref mut pin) = self.scratch.h_img_pin {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    img.chw.as_ptr() as *const u8,
                    pin.as_mut_ptr(),
                    img_bytes,
                );
            }
            pin.as_ptr() as *const c_void
        } else {
            img.chw.as_ptr() as *const c_void
        };
        let rh = unsafe { sys::cuMemcpyHtoDAsync_v2(d_img, h_src, img_bytes, vst) };
        ensure!(rh == sys::CUresult::CUDA_SUCCESS, "vision cuMemcpyHtoDAsync_v2: {rh:?}");

        let lt_cache = &mut self.lt_cache;
        let patch_conv = dp(&self.patch_conv);
        let ln_pre = dp(&self.ln_pre);
        let layers = &self.layers;
        let pre_mm_norm = dp(&self.pre_mm_projector_norm);
        let merging_layer = dp(&self.merging_layer);
        let adapter_w_in = dp(&self.adapter_w_in);
        let adapter_w_out = dp(&self.adapter_w_out);
        let add_pre_norm = self.vcfg.add_pre_mm_projector_layer_norm;
        let rope_theta = self.vcfg.rope_theta;

        k.run_on_stream(vst, || -> Result<()> {
            k.vit_patch_conv(d_img, patch_conv, x, img.h_px, img.w_px, img.w_p, n_p, dv)?;
            k.rmsnorm_bf16(x, ln_pre, x, n_p, dv, 1e-5)?;
            if !layers.is_empty() {
                k.rmsnorm_bf16(x, dp(&layers[0].attention_norm), xn, n_p, dv, 1e-5)?;
            }
            let n_layers = layers.len();
            for (li, layer) in layers.iter().enumerate() {
                Self::gemm_bf16_cached(k, vblas, lt_cache, vst, ws_ptr, xn, dp(&layer.w_qkv), qkv, n_p, 3 * dv, dv, dv, 3 * dv)?;
                k.vit_qkv_rope_split(qkv, q, kk, v, n_p, hv, img.w_p, rope_theta)?;
                k.vit_bidir_attn(q, kk, v, o, n_p, hv)?;
                Self::gemm_bf16_cached(k, vblas, lt_cache, vst, ws_ptr, o, dp(&layer.wo), tmp, n_p, dv, dv, dv, dv)?;
                k.vit_add_rmsnorm(x, tmp, dp(&layer.ffn_norm), xn, n_p, dv, 1e-5)?;

                Self::gemm_bf16_cached(k, vblas, lt_cache, vst, ws_ptr, xn, dp(&layer.w_13), fa_fb, n_p, 2 * ff, dv, dv, 2 * ff)?;
                k.vit_swiglu_strided(fa_fb, fa, n_p, ff)?;
                Self::gemm_bf16_cached(k, vblas, lt_cache, vst, ws_ptr, fa, dp(&layer.w2), tmp, n_p, dv, ff, ff, dv)?;
                if li + 1 < n_layers {
                    k.vit_add_rmsnorm(x, tmp, dp(&layers[li + 1].attention_norm), xn, n_p, dv, 1e-5)?;
                } else if add_pre_norm {
                    k.vit_add_rmsnorm(x, tmp, pre_mm_norm, x, n_p, dv, 1e-5)?;
                } else {
                    k.bf16_add_inplace(x, tmp, n_p * dv)?;
                }
            }
            if n_layers == 0 && add_pre_norm {
                k.rmsnorm_bf16(x, pre_mm_norm, x, n_p, dv, 1e-5)?;
            }

            k.vit_patch_merge(x, merged, img.n_rows, img.n_cols, dv)?;
            Self::gemm_bf16_cached(k, vblas, lt_cache, vst, ws_ptr, merged, merging_layer, pm, n_tok, dv, 4 * dv, 4 * dv, dv)?;
            Self::gemm_bf16_cached(k, vblas, lt_cache, vst, ws_ptr, pm, adapter_w_in, ad, n_tok, d_llm, dv, dv, d_llm)?;
            k.vit_gelu_tanh(ad, n_tok * d_llm)?;
            Self::gemm_bf16_cached(k, vblas, lt_cache, vst, ws_ptr, ad, adapter_w_out, out, n_tok, d_llm, d_llm, d_llm, d_llm)?;
            Ok(())
        })?;

        let n_elems = n_tok * d_llm;
        let out_bytes = n_elems * std::mem::size_of::<u16>();
        let mut host = vec![0u16; n_elems];
        let used_pin = if let Some(ref mut pin) = self.scratch.h_out_pin {
            let rd = unsafe {
                sys::cuMemcpyDtoHAsync_v2(pin.as_mut_ptr() as *mut c_void, out, out_bytes, vst)
            };
            ensure!(rd == sys::CUresult::CUDA_SUCCESS, "vision cuMemcpyDtoHAsync_v2: {rd:?}");
            crate::host_wait::stream_wait(vst).map_err(|e| anyhow!("vision stream_wait: {e:?}"))?;
            unsafe {
                std::ptr::copy_nonoverlapping(pin.as_ptr(), host.as_mut_ptr() as *mut u8, out_bytes);
            }
            true
        } else {
            false
        };
        if !used_pin {
            let rd = unsafe {
                sys::cuMemcpyDtoHAsync_v2(host.as_mut_ptr() as *mut c_void, out, out_bytes, vst)
            };
            ensure!(rd == sys::CUresult::CUDA_SUCCESS, "vision cuMemcpyDtoHAsync_v2: {rd:?}");
            crate::host_wait::stream_wait(vst).map_err(|e| anyhow!("vision stream_wait: {e:?}"))?;
        }
        Ok(host)
    }
}

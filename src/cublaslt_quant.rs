//! Shared CUDA 13 Blackwell `cuBLASLt` block-scaled quantized GEMM engine (`W8A8 MXFP8` + `W4A4 NVFP4`).
//!
//! Designed for cross-family reuse (`NemoChonk`, `GLM-5.3`, `DeepSeek-V4.1`, `Qwen4`, `MiniCPM5`):
//! - Dynamically resolves `libcublasLt.so.13` (falls back gracefully to `None` on CUDA < 13).
//! - Supports:
//!   * `QuantGemmMode::Mxfp8` (`CUDA_R_8F_E4M3 = 28`, `CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 = 2`)
//!   * `QuantGemmMode::Nvfp4` (`CUDA_R_4F_E2M1 = 33`, `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 = 1`)
//! - Row-major contract `Y[M, N] = alpha * X[M, K] @ W[N, K]^T + beta * Y[M, N]` mapped to
//!   col-major `op(A=W)=T [N,K] @ op(B=X)=N [K,M] -> D [N,M]` with `BF16` or `FP32` output.
//! - Caches validated `(mode, M, N, K, out_f32)` plans and reuses a shared 32 MiB device workspace.

use anyhow::{bail, ensure, Result};
use cudarc::driver::{sys as cu_sys, CudaDevice, CudaSlice, DevicePtr};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::sync::{Arc, OnceLock};

// CUDA 13 `library_types.h` / `cublas_api.h` / `cublasLt.h` ABI constants
const CUDA_R_32F: i32 = 0;
const CUDA_R_16BF: i32 = 14;
const CUDA_R_8F_E4M3: i32 = 28;
const CUDA_R_4F_E2M1: i32 = 33;

const CUBLAS_OP_N: i32 = 0;
const CUBLAS_OP_T: i32 = 1;
const CUBLAS_COMPUTE_32F: i32 = 68;

const CUBLASLT_MATMUL_DESC_POINTER_MODE: i32 = 2;
const CUBLASLT_MATMUL_DESC_TRANSA: i32 = 3;
const CUBLASLT_MATMUL_DESC_TRANSB: i32 = 4;
const CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: i32 = 17;
const CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: i32 = 18;
const CUBLASLT_MATMUL_DESC_A_SCALE_MODE: i32 = 31;
const CUBLASLT_MATMUL_DESC_B_SCALE_MODE: i32 = 32;

const CUBLASLT_POINTER_MODE_DEVICE: i32 = 1;
const CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3: i32 = 1;
const CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0: i32 = 2;
const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: i32 = 1;

pub const CUBLASLT_QUANT_WS_BYTES: usize = 32 * 1024 * 1024;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CublasLtMatmulAlgo {
    data: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CublasLtMatmulHeuristicResult {
    algo: CublasLtMatmulAlgo,
    workspace_size: usize,
    state: i32,
    waves_count: f32,
    reserved: [i32; 4],
}

type LtHandle = *mut c_void;
type LtMatmulDesc = *mut c_void;
type LtMatrixLayout = *mut c_void;
type LtMatmulPref = *mut c_void;
type CudaStreamRaw = *mut c_void;

struct LtApi {
    create: unsafe extern "C" fn(*mut LtHandle) -> i32,
    matmul_desc_create: unsafe extern "C" fn(*mut LtMatmulDesc, i32, i32) -> i32,
    matmul_desc_destroy: unsafe extern "C" fn(LtMatmulDesc) -> i32,
    matmul_desc_set_attr: unsafe extern "C" fn(LtMatmulDesc, i32, *const c_void, usize) -> i32,
    matrix_layout_create: unsafe extern "C" fn(*mut LtMatrixLayout, i32, u64, u64, i64) -> i32,
    matrix_layout_destroy: unsafe extern "C" fn(LtMatrixLayout) -> i32,
    matmul_pref_create: unsafe extern "C" fn(*mut LtMatmulPref) -> i32,
    matmul_pref_destroy: unsafe extern "C" fn(LtMatmulPref) -> i32,
    matmul_pref_set_attr: unsafe extern "C" fn(LtMatmulPref, i32, *const c_void, usize) -> i32,
    get_heuristic: unsafe extern "C" fn(
        LtHandle,
        LtMatmulDesc,
        LtMatrixLayout,
        LtMatrixLayout,
        LtMatrixLayout,
        LtMatrixLayout,
        LtMatmulPref,
        i32,
        *mut CublasLtMatmulHeuristicResult,
        *mut i32,
    ) -> i32,
    matmul: unsafe extern "C" fn(
        LtHandle,
        LtMatmulDesc,
        *const c_void,
        *const c_void,
        LtMatrixLayout,
        *const c_void,
        LtMatrixLayout,
        *const c_void,
        *const c_void,
        LtMatrixLayout,
        *mut c_void,
        LtMatrixLayout,
        *const CublasLtMatmulAlgo,
        *mut c_void,
        usize,
        CudaStreamRaw,
    ) -> i32,
    handle: usize,
}

unsafe impl Send for LtApi {}
unsafe impl Sync for LtApi {}

fn load_lt_api() -> Option<&'static LtApi> {
    static API: OnceLock<Option<LtApi>> = OnceLock::new();
    API.get_or_init(|| unsafe {
        let mut lib: *mut c_void = std::ptr::null_mut();
        for name in [
            "libcublasLt.so.13",
            "/usr/local/cuda/targets/sbsa-linux/lib/libcublasLt.so.13",
            "/usr/local/cuda/lib64/libcublasLt.so.13",
            "libcublasLt.so",
        ] {
            let c = CString::new(name).ok()?;
            let p = libc::dlopen(c.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL);
            if !p.is_null() {
                lib = p;
                break;
            }
        }
        if lib.is_null() {
            return None;
        }
        macro_rules! sym {
            ($name:literal) => {{
                let c = CString::new($name).ok()?;
                let p = libc::dlsym(lib, c.as_ptr());
                if p.is_null() {
                    return None;
                }
                std::mem::transmute(p)
            }};
        }
        let create: unsafe extern "C" fn(*mut LtHandle) -> i32 = sym!("cublasLtCreate");
        let mut handle: LtHandle = std::ptr::null_mut();
        if create(&mut handle) != 0 || handle.is_null() {
            return None;
        }
        Some(LtApi {
            create,
            matmul_desc_create: sym!("cublasLtMatmulDescCreate"),
            matmul_desc_destroy: sym!("cublasLtMatmulDescDestroy"),
            matmul_desc_set_attr: sym!("cublasLtMatmulDescSetAttribute"),
            matrix_layout_create: sym!("cublasLtMatrixLayoutCreate"),
            matrix_layout_destroy: sym!("cublasLtMatrixLayoutDestroy"),
            matmul_pref_create: sym!("cublasLtMatmulPreferenceCreate"),
            matmul_pref_destroy: sym!("cublasLtMatmulPreferenceDestroy"),
            matmul_pref_set_attr: sym!("cublasLtMatmulPreferenceSetAttribute"),
            get_heuristic: sym!("cublasLtMatmulAlgoGetHeuristic"),
            matmul: sym!("cublasLtMatmul"),
            handle: handle as usize,
        })
    })
    .as_ref()
}

/// Block-scaled quantized GEMM precision mode supported by Blackwell `cuBLASLt` (CUDA 13+).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantGemmMode {
    /// Block-32 `E4M3` data + `UE8M0` swizzled `128x4` scales (`W8A8 MXFP8`).
    Mxfp8,
    /// Block-16 `E2M1` packed 4-bit data + `UE4M3` swizzled `128x4` scales (`W4A4 NVFP4`).
    Nvfp4,
}

impl QuantGemmMode {
    #[inline]
    pub const fn data_type(self) -> i32 {
        match self {
            Self::Mxfp8 => CUDA_R_8F_E4M3,
            Self::Nvfp4 => CUDA_R_4F_E2M1,
        }
    }

    #[inline]
    pub const fn scale_mode(self) -> i32 {
        match self {
            Self::Mxfp8 => CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0,
            Self::Nvfp4 => CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3,
        }
    }

    #[inline]
    pub const fn block_k(self) -> usize {
        match self {
            Self::Mxfp8 => 32,
            Self::Nvfp4 => 16,
        }
    }
}

/// Blackwell `128x4` swizzled scale factor buffer size in bytes for outer `rows` and inner `k`.
#[inline]
pub const fn swizzled_sf_bytes(rows: usize, k: usize, mode: QuantGemmMode) -> usize {
    let r_pad = rows.div_ceil(128) * 128;
    let k_sf = k / mode.block_k();
    let k_pad = k_sf.div_ceil(4) * 4;
    r_pad * k_pad
}

/// Exact byte index in Blackwell `128x4` swizzled scale factor layout for `(row, k_blk)`.
#[inline]
pub const fn swizzled_sf_offset(row: usize, k_blk: usize, k: usize, mode: QuantGemmMode) -> usize {
    let k_sf = k / mode.block_k();
    let k_tiles = k_sf.div_ceil(4);
    let r_tile = row / 128;
    let r_in = row % 128;
    let sub = r_in / 32;
    let row32 = r_in % 32;
    let k_tile = k_blk / 4;
    let k_in = k_blk % 4;
    (r_tile * k_tiles + k_tile) * 512 + row32 * 16 + sub * 4 + k_in
}

/// Check whether CUDA 13 `libcublasLt.so.13` block-scaled GEMMs are available on this host.
pub fn is_available() -> bool {
    load_lt_api().is_some()
}

struct CachedPlan {
    desc: usize,
    a_lay: usize,
    b_lay: usize,
    c_lay: usize,
    algo: CublasLtMatmulAlgo,
}

unsafe impl Send for CachedPlan {}

type PlanKey = (QuantGemmMode, usize, usize, usize, usize, bool, bool);

fn plan_cache() -> &'static Mutex<HashMap<PlanKey, CachedPlan>> {
    static CACHE: OnceLock<Mutex<HashMap<PlanKey, CachedPlan>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn shared_ws(dev: &Arc<CudaDevice>) -> Result<(u64, usize)> {
    static WS: OnceLock<Mutex<HashMap<usize, CudaSlice<u8>>>> = OnceLock::new();
    let map = WS.get_or_init(|| Mutex::new(HashMap::new()));
    let key = Arc::as_ptr(dev) as usize;
    let mut g = map.lock();
    let slice = match g.entry(key) {
        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
        std::collections::hash_map::Entry::Vacant(v) => {
            v.insert(dev.alloc_zeros::<u8>(CUBLASLT_QUANT_WS_BYTES)?)
        }
    };
    Ok((*slice.device_ptr(), CUBLASLT_QUANT_WS_BYTES))
}

fn build_plan(api: &LtApi, key: PlanKey, ws_bytes: usize) -> Result<CachedPlan> {
    let (mode, m, n, k, ld_y, out_f32, dev_ab) = key;
    ensure!(
        k % mode.block_k() == 0 && k % 32 == 0,
        "cublaslt_quant: k={k} must be divisible by 32 and block_k={}",
        mode.block_k()
    );
    let mut desc: LtMatmulDesc = std::ptr::null_mut();
    let mut a_lay: LtMatrixLayout = std::ptr::null_mut();
    let mut b_lay: LtMatrixLayout = std::ptr::null_mut();
    let mut c_lay: LtMatrixLayout = std::ptr::null_mut();
    let mut pref: LtMatmulPref = std::ptr::null_mut();

    unsafe {
        let rc = (api.matmul_desc_create)(&mut desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        ensure!(rc == 0, "cublasLtMatmulDescCreate failed: rc={rc}");

        let ta = CUBLAS_OP_T;
        let tb = CUBLAS_OP_N;
        let sm = mode.scale_mode();
        let mut ok = true;
        if dev_ab {
            let pm = CUBLASLT_POINTER_MODE_DEVICE;
            ok &= (api.matmul_desc_set_attr)(desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm as *const _ as *const _, 4) == 0;
        }
        ok &= (api.matmul_desc_set_attr)(desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta as *const _ as *const _, 4) == 0;
        ok &= (api.matmul_desc_set_attr)(desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb as *const _ as *const _, 4) == 0;
        ok &= (api.matmul_desc_set_attr)(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm as *const _ as *const _, 4) == 0;
        ok &= (api.matmul_desc_set_attr)(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm as *const _ as *const _, 4) == 0;
        // Dummy non-null scale pointers for heuristic query (overwritten per-call before matmul)
        let dummy: u64 = 0x1000;
        ok &= (api.matmul_desc_set_attr)(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy as *const _ as *const _, 8) == 0;
        ok &= (api.matmul_desc_set_attr)(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy as *const _ as *const _, 8) == 0;

        let dt_ab = mode.data_type();
        let dt_cd = if out_f32 { CUDA_R_32F } else { CUDA_R_16BF };
        // Col-major A[K, N] (TRANSA=T -> [N, K]), B[K, M] (TRANSB=N -> [K, M]), C/D[N, M] (= row-major [M, N], ld=ld_y)
        ok &= (api.matrix_layout_create)(&mut a_lay, dt_ab, k as u64, n as u64, k as i64) == 0;
        ok &= (api.matrix_layout_create)(&mut b_lay, dt_ab, k as u64, m as u64, k as i64) == 0;
        ok &= (api.matrix_layout_create)(&mut c_lay, dt_cd, n as u64, m as u64, ld_y as i64) == 0;
        ok &= (api.matmul_pref_create)(&mut pref) == 0;
        ok &= (api.matmul_pref_set_attr)(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes as *const _ as *const _, 8) == 0;

        if !ok {
            if !pref.is_null() { (api.matmul_pref_destroy)(pref); }
            if !c_lay.is_null() { (api.matrix_layout_destroy)(c_lay); }
            if !b_lay.is_null() { (api.matrix_layout_destroy)(b_lay); }
            if !a_lay.is_null() { (api.matrix_layout_destroy)(a_lay); }
            if !desc.is_null() { (api.matmul_desc_destroy)(desc); }
            bail!("cublaslt_quant: descriptor setup failed for {key:?}");
        }

        let mut results = [CublasLtMatmulHeuristicResult::default(); 8];
        let mut n_ret: i32 = 0;
        let hrc = (api.get_heuristic)(
            api.handle as LtHandle,
            desc,
            a_lay,
            b_lay,
            c_lay,
            c_lay,
            pref,
            results.len() as i32,
            results.as_mut_ptr(),
            &mut n_ret,
        );
        (api.matmul_pref_destroy)(pref);
        if hrc != 0 || n_ret <= 0 {
            (api.matrix_layout_destroy)(c_lay);
            (api.matrix_layout_destroy)(b_lay);
            (api.matrix_layout_destroy)(a_lay);
            (api.matmul_desc_destroy)(desc);
            bail!("cublaslt_quant: heuristic failed (rc={hrc}, n={n_ret}) for {key:?}");
        }
        let mut chosen: Option<CublasLtMatmulAlgo> = None;
        for r in &results[..(n_ret as usize).min(results.len())] {
            if r.state == 0 && r.workspace_size <= ws_bytes {
                chosen = Some(r.algo);
                break;
            }
        }
        let Some(algo) = chosen else {
            (api.matrix_layout_destroy)(c_lay);
            (api.matrix_layout_destroy)(b_lay);
            (api.matrix_layout_destroy)(a_lay);
            (api.matmul_desc_destroy)(desc);
            bail!("cublaslt_quant: no valid heuristic within {ws_bytes}B workspace for {key:?}");
        };
        Ok(CachedPlan {
            desc: desc as usize,
            a_lay: a_lay as usize,
            b_lay: b_lay as usize,
            c_lay: c_lay as usize,
            algo,
        })
    }
}

/// Execute `Y[M, N] = alpha * X[M, K] @ W[N, K]^T + beta * Y[M, N]` via Blackwell CUDA 13 `cuBLASLt`
/// (`W8A8 MXFP8` or `W4A4 NVFP4`).
///
/// - `w_ptr`, `w_sf_ptr`: quantized weights `[N, K]` (packed 4b for NVFP4, 8b for MXFP8) + `128x4` swizzled scales.
/// - `x_ptr`, `x_sf_ptr`: quantized activations `[M, K]` + `128x4` swizzled scales.
/// - `y_ptr`: output `[M, N]` (`BF16` if `!out_f32`, `FP32` if `out_f32`).
#[allow(clippy::too_many_arguments)]
pub fn quant_matmul(
    dev: &Arc<CudaDevice>,
    stream: cu_sys::CUstream,
    mode: QuantGemmMode,
    m: usize,
    n: usize,
    k: usize,
    w_ptr: u64,
    w_sf_ptr: u64,
    x_ptr: u64,
    x_sf_ptr: u64,
    y_ptr: u64,
    out_f32: bool,
    alpha: f32,
    beta: f32,
) -> Result<()> {
    quant_matmul_ex(
        dev, stream, mode, m, n, k, n, w_ptr, w_sf_ptr, x_ptr, x_sf_ptr, y_ptr, out_f32, None,
        alpha, beta,
    )
}

/// Extended block-scaled `cuBLASLt` GEMM supporting output row stride `ld_y` (strip-mining)
/// and optional zero-host-sync device-side `[alpha_f32, beta_f32]` pointer (`ab_dev_ptr`).
#[allow(clippy::too_many_arguments)]
pub fn quant_matmul_ex(
    dev: &Arc<CudaDevice>,
    stream: cu_sys::CUstream,
    mode: QuantGemmMode,
    m: usize,
    n: usize,
    k: usize,
    ld_y: usize,
    w_ptr: u64,
    w_sf_ptr: u64,
    x_ptr: u64,
    x_sf_ptr: u64,
    y_ptr: u64,
    out_f32: bool,
    ab_dev_ptr: Option<u64>,
    alpha: f32,
    beta: f32,
) -> Result<()> {
    let api = load_lt_api().ok_or_else(|| anyhow::anyhow!("libcublasLt.so.13 unavailable"))?;
    let (ws_ptr, ws_len) = shared_ws(dev)?;
    let dev_ab = ab_dev_ptr.is_some();
    let key: PlanKey = (mode, m, n, k, ld_y, out_f32, dev_ab);
    let mut cache = plan_cache().lock();
    let plan = match cache.entry(key) {
        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
        std::collections::hash_map::Entry::Vacant(v) => v.insert(build_plan(api, key, ws_len)?),
    };
    let desc = plan.desc as LtMatmulDesc;
    unsafe {
        let rc_a = (api.matmul_desc_set_attr)(
            desc,
            CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
            &w_sf_ptr as *const u64 as *const c_void,
            8,
        );
        let rc_b = (api.matmul_desc_set_attr)(
            desc,
            CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
            &x_sf_ptr as *const u64 as *const c_void,
            8,
        );
        ensure!(rc_a == 0 && rc_b == 0, "cublaslt_quant: set scale ptr failed ({rc_a}, {rc_b})");
        let (alpha_p, beta_p) = match ab_dev_ptr {
            Some(p) => (p as *const c_void, (p + 4) as *const c_void),
            None => (
                &alpha as *const f32 as *const c_void,
                &beta as *const f32 as *const c_void,
            ),
        };
        let rc = (api.matmul)(
            api.handle as LtHandle,
            desc,
            alpha_p,
            w_ptr as *const c_void,
            plan.a_lay as LtMatrixLayout,
            x_ptr as *const c_void,
            plan.b_lay as LtMatrixLayout,
            beta_p,
            y_ptr as *const c_void,
            plan.c_lay as LtMatrixLayout,
            y_ptr as *mut c_void,
            plan.c_lay as LtMatrixLayout,
            &plan.algo,
            ws_ptr as *mut c_void,
            ws_len,
            stream as CudaStreamRaw,
        );
        ensure!(rc == 0, "cublaslt_quant: cublasLtMatmul failed rc={rc} for {key:?}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires Blackwell CUDA 13 GPU"]
    fn cublaslt_quant_mxfp8_and_nvfp4_parity_and_tflops() {
        assert!(is_available(), "libcublasLt.so.13 must be available");
        let dev = CudaDevice::new(0).expect("cuda device");
        let m = 256usize;
        let n = 512usize;
        let k = 512usize;
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
        };

        // 1. Verify W8A8 MXFP8 (`VEC32_UE8M0`) with unit UE8M0 scales (0x7F = 1.0) & exact E4M3 integer values {-2,-1,0,1,2}
        let e4m3_enc = |v: f32| -> u8 {
            match v as i32 {
                0 => 0x00,
                1 => 0x38,
                2 => 0x40,
                -1 => 0xB8,
                -2 => 0xC0,
                _ => 0x00,
            }
        };
        let mut w_f = vec![0.0f32; n * k];
        let mut x_f = vec![0.0f32; m * k];
        let mut w_q = vec![0u8; n * k];
        let mut x_q = vec![0u8; m * k];
        for i in 0..w_f.len() {
            let v = ((next_f() * 2.5).round()).clamp(-2.0, 2.0);
            w_f[i] = v;
            w_q[i] = e4m3_enc(v);
        }
        for i in 0..x_f.len() {
            let v = ((next_f() * 2.5).round()).clamp(-2.0, 2.0);
            x_f[i] = v;
            x_q[i] = e4m3_enc(v);
        }
        let mut w_sf = vec![0x7Fu8; swizzled_sf_bytes(n, k, QuantGemmMode::Mxfp8)];
        let mut x_sf = vec![0x7Fu8; swizzled_sf_bytes(m, k, QuantGemmMode::Mxfp8)];
        // Give row 1 scale = 2.0 (0x80) on kb=0 to prove swizzle offset accuracy!
        w_sf[swizzled_sf_offset(1, 0, k, QuantGemmMode::Mxfp8)] = 0x80;
        x_sf[swizzled_sf_offset(3, 0, k, QuantGemmMode::Mxfp8)] = 0x80;
        for c in 0..32 {
            w_f[1 * k + c] *= 2.0;
            x_f[3 * k + c] *= 2.0;
        }
        let dw = dev.htod_sync_copy(&w_q).unwrap();
        let dws = dev.htod_sync_copy(&w_sf).unwrap();
        let dx = dev.htod_sync_copy(&x_q).unwrap();
        let dxs = dev.htod_sync_copy(&x_sf).unwrap();
        let dy = dev.alloc_zeros::<f32>(m * n).unwrap();
        quant_matmul(
            &dev,
            std::ptr::null_mut(),
            QuantGemmMode::Mxfp8,
            m, n, k,
            *dw.device_ptr(), *dws.device_ptr(),
            *dx.device_ptr(), *dxs.device_ptr(),
            *dy.device_ptr(),
            true, 1.0, 0.0,
        ).unwrap();
        dev.synchronize().unwrap();
        let hy = dev.dtoh_sync_copy(&dy).unwrap();
        let mut max_err = 0.0f32;
        for r in [0, 3, 17, 255] {
            for col in [0, 1, 33, 511] {
                let mut ref_v = 0.0f32;
                for c in 0..k {
                    ref_v += x_f[r * k + c] * w_f[col * k + c];
                }
                max_err = max_err.max((hy[r * n + col] - ref_v).abs());
            }
        }
        assert!(max_err < 1e-3, "MXFP8 cuBLASLt parity failed: max_err={max_err}");

        // 2. Verify W4A4 NVFP4 (`VEC16_UE4M3`) with exact E2M1 integer values {-2,-1,0,1,2} & UE4M3 scales (0x38 = 1.0, 0x40 = 2.0)
        let e2m1_enc = |v: f32| -> u8 {
            match v as i32 {
                0 => 0x0,
                1 => 0x2,
                2 => 0x4,
                -1 => 0xA,
                -2 => 0xC,
                _ => 0x0,
            }
        };
        let mut w4_f = vec![0.0f32; n * k];
        let mut x4_f = vec![0.0f32; m * k];
        let mut w4_q = vec![0u8; n * (k / 2)];
        let mut x4_q = vec![0u8; m * (k / 2)];
        for r in 0..n {
            for c in 0..k {
                w4_f[r * k + c] = ((next_f() * 2.5).round()).clamp(-2.0, 2.0);
            }
            for c in 0..(k / 2) {
                w4_q[r * (k / 2) + c] = e2m1_enc(w4_f[r * k + 2 * c]) | (e2m1_enc(w4_f[r * k + 2 * c + 1]) << 4);
            }
        }
        for r in 0..m {
            for c in 0..k {
                x4_f[r * k + c] = ((next_f() * 2.5).round()).clamp(-2.0, 2.0);
            }
            for c in 0..(k / 2) {
                x4_q[r * (k / 2) + c] = e2m1_enc(x4_f[r * k + 2 * c]) | (e2m1_enc(x4_f[r * k + 2 * c + 1]) << 4);
            }
        }
        let mut w4_sf = vec![0x38u8; swizzled_sf_bytes(n, k, QuantGemmMode::Nvfp4)];
        let mut x4_sf = vec![0x38u8; swizzled_sf_bytes(m, k, QuantGemmMode::Nvfp4)];
        w4_sf[swizzled_sf_offset(1, 0, k, QuantGemmMode::Nvfp4)] = 0x40;
        x4_sf[swizzled_sf_offset(3, 0, k, QuantGemmMode::Nvfp4)] = 0x40;
        for c in 0..16 {
            w4_f[1 * k + c] *= 2.0;
            x4_f[3 * k + c] *= 2.0;
        }
        let dw4 = dev.htod_sync_copy(&w4_q).unwrap();
        let dw4s = dev.htod_sync_copy(&w4_sf).unwrap();
        let dx4 = dev.htod_sync_copy(&x4_q).unwrap();
        let dx4s = dev.htod_sync_copy(&x4_sf).unwrap();
        let dy4 = dev.alloc_zeros::<f32>(m * n).unwrap();
        quant_matmul(
            &dev,
            std::ptr::null_mut(),
            QuantGemmMode::Nvfp4,
            m, n, k,
            *dw4.device_ptr(), *dw4s.device_ptr(),
            *dx4.device_ptr(), *dx4s.device_ptr(),
            *dy4.device_ptr(),
            true, 1.0, 0.0,
        ).unwrap();
        dev.synchronize().unwrap();
        let hy4 = dev.dtoh_sync_copy(&dy4).unwrap();
        let mut max_err4 = 0.0f32;
        for r in [0, 3, 17, 255] {
            for col in [0, 1, 33, 511] {
                let mut ref_v = 0.0f32;
                for c in 0..k {
                    ref_v += x4_f[r * k + c] * w4_f[col * k + c];
                }
                max_err4 = max_err4.max((hy4[r * n + col] - ref_v).abs());
            }
        }
        assert!(max_err4 < 1e-3, "NVFP4 cuBLASLt parity failed: max_err4={max_err4}");

        // 3. Benchmark 4096x4096x4096 TFLOP/s on GB10 for BOTH MXFP8 & NVFP4!
        let bm = 4096usize;
        let bn = 4096usize;
        let bk = 4096usize;
        let b_w8 = dev.alloc_zeros::<u8>(bn * bk).unwrap();
        let b_w8s = dev.htod_sync_copy(&vec![0x7Fu8; swizzled_sf_bytes(bn, bk, QuantGemmMode::Mxfp8)]).unwrap();
        let b_x8 = dev.alloc_zeros::<u8>(bm * bk).unwrap();
        let b_x8s = dev.htod_sync_copy(&vec![0x7Fu8; swizzled_sf_bytes(bm, bk, QuantGemmMode::Mxfp8)]).unwrap();
        let b_y = dev.alloc_zeros::<u16>(bm * bn).unwrap();
        for _ in 0..3 {
            quant_matmul(&dev, std::ptr::null_mut(), QuantGemmMode::Mxfp8, bm, bn, bk,
                *b_w8.device_ptr(), *b_w8s.device_ptr(), *b_x8.device_ptr(), *b_x8s.device_ptr(),
                *b_y.device_ptr(), false, 1.0, 0.0).unwrap();
        }
        dev.synchronize().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..20 {
            quant_matmul(&dev, std::ptr::null_mut(), QuantGemmMode::Mxfp8, bm, bn, bk,
                *b_w8.device_ptr(), *b_w8s.device_ptr(), *b_x8.device_ptr(), *b_x8s.device_ptr(),
                *b_y.device_ptr(), false, 1.0, 0.0).unwrap();
        }
        dev.synchronize().unwrap();
        let ms8 = t0.elapsed().as_secs_f64() * 1000.0 / 20.0;
        let tf8 = (2.0 * (bm as f64) * (bn as f64) * (bk as f64)) / (ms8 * 1e9);

        let b_w4 = dev.alloc_zeros::<u8>(bn * (bk / 2)).unwrap();
        let b_w4s = dev.htod_sync_copy(&vec![0x38u8; swizzled_sf_bytes(bn, bk, QuantGemmMode::Nvfp4)]).unwrap();
        let b_x4 = dev.alloc_zeros::<u8>(bm * (bk / 2)).unwrap();
        let b_x4s = dev.htod_sync_copy(&vec![0x38u8; swizzled_sf_bytes(bm, bk, QuantGemmMode::Nvfp4)]).unwrap();
        for _ in 0..3 {
            quant_matmul(&dev, std::ptr::null_mut(), QuantGemmMode::Nvfp4, bm, bn, bk,
                *b_w4.device_ptr(), *b_w4s.device_ptr(), *b_x4.device_ptr(), *b_x4s.device_ptr(),
                *b_y.device_ptr(), false, 1.0, 0.0).unwrap();
        }
        dev.synchronize().unwrap();
        let t1 = std::time::Instant::now();
        for _ in 0..20 {
            quant_matmul(&dev, std::ptr::null_mut(), QuantGemmMode::Nvfp4, bm, bn, bk,
                *b_w4.device_ptr(), *b_w4s.device_ptr(), *b_x4.device_ptr(), *b_x4s.device_ptr(),
                *b_y.device_ptr(), false, 1.0, 0.0).unwrap();
        }
        dev.synchronize().unwrap();
        let ms4 = t1.elapsed().as_secs_f64() * 1000.0 / 20.0;
        let tf4 = (2.0 * (bm as f64) * (bn as f64) * (bk as f64)) / (ms4 * 1e9);
        eprintln!(
            "[gpu_test] cublaslt_quant 4096^3 BF16-out: MXFP8={ms8:.2} ms ({tf8:.1} TF/s, err={max_err:.1e}) | NVFP4={ms4:.2} ms ({tf4:.1} TF/s, err={max_err4:.1e})"
        );
    }
}

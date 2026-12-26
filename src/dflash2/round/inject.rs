//! `Df2Round` ctx injection: chunk upload, the GEMM / rmsnorm / rope kernel wrappers (`klaunch!`), the
//! incremental inject (optionally graph-captured) and `prime_window`. Ring KV at true absolute positions.
//! Siblings: `draft.rs` consumes the injected ring; `mod.rs` has the map.

use super::*;

impl Df2Round {
    /// Upload `m ≤ 8` tap columns (col-major `[25600, m]`, host bf16) into the staging buffer.
    /// Only the first m columns are written; cols m..8 keep their previous bytes (their GEMM
    /// outputs are garbage columns that nothing downstream reads — column-independent math).
    pub fn upload_chunk(&mut self, cols: &[bf16], m: usize) -> Result<()> {
        use cudarc::driver::DeviceSlice;
        assert!(m <= block() && m >= 1);
        let need = tap_concat_dim() * block();
        anyhow::ensure!(need <= self.staging.len(), "upload_chunk staging too small");
        if cols.len() >= need {
            unsafe {
                cudarc::driver::result::memcpy_htod_sync(d(&self.staging), &cols[..need])
                    .context("upload tap chunk")?;
            }
        } else {
            assert!(cols.len() >= tap_concat_dim() * m,
                "upload_chunk needs >= m={m} columns, got {}", cols.len() / tap_concat_dim());
            let mut buf = vec![bf16::default(); need];
            buf[..cols.len()].copy_from_slice(cols);
            unsafe {
                cudarc::driver::result::memcpy_htod_sync(d(&self.staging), &buf)
                    .context("upload tap chunk")?;
            }
        }
        Ok(())
    }

    // ---- kernel helpers (S3F's launch shapes) --------------------------------

    /// DF2 block-16 / Dual-Block B=8 / Pass-2 B=4: `gemm_dsp_b_m8_r4` tiled for `n_cols` columns
    /// (`n_cols.div_ceil(8)` m8 tiles). Caller guarantees `out` and `x` have >= `ceil(n_cols/8)*8` cols.
    /// Pointer-destination twin of `gemm_dsp_n` (used by `NarrowSpec` `embed_proj`).
    pub(super) fn gemm_dsp_ptr_n(&self, out_ptr: u64, w: &CudaSlice<bf16>, x_ptr: u64,
                                 outn: usize, inn: usize, n_cols: usize) {
        let g = ((outn + 3) / 4) as u32; // R=4
        let tiles = n_cols.div_ceil(8).max(1);
        for t in 0..tiles {
            let ob = (outn * 8 * t * std::mem::size_of::<bf16>()) as u64;
            let xb = (inn * 8 * t * std::mem::size_of::<bf16>()) as u64;
            klaunch!(self, "gemm_dsp_b_m8_r4", (g, 1, 1), (256, 1, 1), 0,
                (out_ptr + ob, d(w), x_ptr + xb, outn as i32, inn as i32));
        }
    }

    pub(super) fn gemm_dsp_n(&self, out: &CudaSlice<bf16>, w: &CudaSlice<bf16>, x_ptr: u64,
                             outn: usize, inn: usize, n_cols: usize) {
        self.gemm_dsp_ptr_n(d(out), w, x_ptr, outn, inn, n_cols);
    }

    pub(super) fn gemm_dsp(&self, out: &CudaSlice<bf16>, w: &CudaSlice<bf16>, x_ptr: u64, outn: usize, inn: usize) {
        self.gemm_dsp_n(out, w, x_ptr, outn, inn, block());
    }

    /// Dispatch NVFP4 MMA linear across `n_cols in 1..=128` (`n <= 16` -> `gemm_mma_fp4_b`,
    /// `17..=32` -> `gemm_mma_fp4_n32_b`, `33..=64` -> `gemm_mma_fp4_n64_b`,
    /// `65..=128` -> `gemm_mma_fp4_n128_b`), with high-SM batch-invariant split-K on discrete
    /// Blackwell GPUs (`sms > 48`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_nvfp4_cols(&self, out_ptr: u64, wt_ptr: u64, st_ptr: u64, gs_ptr: u64,
                                  x_ptr: u64, m: usize, k: usize, n_cols: usize) {
        use cudarc::driver::DeviceSlice;
        let sms = crate::gpu::device_sm_count();
        // W4A16 SMEM-tiled NVFP4 GEMMs for wide batched draft (`n_cols = 33..=128`):
        // exact BF16 activations, 4x-8x less X L2 traffic vs 16-row/CTA kernels.
        // (`n_cols <= 32` and `--numerics bitwise` stay on the 0-ULP 8-warp-K path.)
        if !crate::numerics::numerics_bitwise()
            && n_cols > 32
            && n_cols <= 128
            && m % 32 == 0
            && k % 32 == 0
        {
            if m >= 16384 {
                if n_cols > 64 {
                    klaunch!(self, "gemm_mma_fp4_tile128_b", (m.div_ceil(128) as u32, 1, 1), (256, 1, 1), 31_488,
                        (out_ptr, wt_ptr, st_ptr, gs_ptr, x_ptr, m as i32, k as i32, n_cols as i32, 0u64));
                } else {
                    klaunch!(self, "gemm_mma_fp4_tile128x64_b", (m.div_ceil(128) as u32, 1, 1), (256, 1, 1), 25_600,
                        (out_ptr, wt_ptr, st_ptr, gs_ptr, x_ptr, m as i32, k as i32, n_cols as i32, 0u64));
                }
                return;
            }
            if m >= 4096 {
                if n_cols > 64 {
                    klaunch!(self, "gemm_mma_fp4_tile64x128_b", (m.div_ceil(64) as u32, 1, 1), (256, 1, 1), 28_032,
                        (out_ptr, wt_ptr, st_ptr, gs_ptr, x_ptr, m as i32, k as i32, n_cols as i32, 0u64));
                } else {
                    klaunch!(self, "gemm_mma_fp4_tile64_b", (m.div_ceil(64) as u32, 1, 1), (256, 1, 1), 20_992,
                        (out_ptr, wt_ptr, st_ptr, gs_ptr, x_ptr, m as i32, k as i32, n_cols as i32, 0u64));
                }
                return;
            }
            let ntm32 = m / 32;
            let ntn64 = n_cols.div_ceil(64);
            let base_ctas = ntm32 * ntn64;
            let nk32 = k / 32;
            let ns = if sms > 48 && base_ctas < sms && nk32 >= 32 {
                if let Some(partials) = self.splitk_partials.as_ref() {
                    let max_by_k = (nk32 / 8).min(8);
                    let max_by_buf = partials.len() / (base_ctas * 2048).max(1);
                    let cap = max_by_k.min(max_by_buf);
                    sms.div_ceil(base_ctas).min(cap).max(1)
                } else {
                    1
                }
            } else {
                1
            };
            if ns >= 2 {
                let p = d(self.splitk_partials.as_ref().unwrap());
                klaunch!(self, "gemm_mma_fp4_tile32_splitk_b", (ntm32 as u32, ntn64 as u32, ns as u32), (256, 1, 1), 18_688,
                    (p, wt_ptr, st_ptr, x_ptr, m as i32, k as i32, n_cols as i32, ns as i32));
                klaunch!(self, "gemm_mma_fp4_tile32_splitk_reduce_b", (ntm32 as u32, ntn64 as u32, 1), (256, 1, 1), 0,
                    (out_ptr, p, gs_ptr, m as i32, n_cols as i32, ns as i32, 0u64));
            } else {
                klaunch!(self, "gemm_mma_fp4_tile32_b", (ntm32 as u32, ntn64 as u32, 1), (256, 1, 1), 18_688,
                    (out_ptr, wt_ptr, st_ptr, gs_ptr, x_ptr, m as i32, k as i32, n_cols as i32, 0u64));
            }
            return;
        }
        let ntm = m / 16;
        let ns = crate::gpu::df2_fp4_nsplit(m, k);
        let cols_per_tile = if n_cols <= 16 { 256 } else if n_cols <= 32 { 512 } else if n_cols <= 64 { 1024 } else { 2048 };
        if ns > 1 {
            if let Some(partials) = self.splitk_partials.as_ref() {
                if ntm * ns * cols_per_tile <= partials.len() {
                    let p = d(partials);
                    if n_cols <= 16 {
                        let grid_x = (ntm * ns).min(sms * 6).max(1) as u32;
                        klaunch!(self, "gemm_mma_fp4_splitk_b", (grid_x, 1, 1), (256, 1, 1), 0,
                            (p, wt_ptr, st_ptr, x_ptr, m as i32, k as i32, n_cols as i32, ns as i32));
                        klaunch!(self, "gemm_mma_splitk_reduce_b", (ntm as u32, 1, 1), (256, 1, 1), 0,
                            (out_ptr, p, gs_ptr, m as i32, n_cols as i32, ns as i32, 0u64));
                    } else if n_cols <= 32 {
                        let grid_x = (ntm * ns).min(sms * 4).max(1) as u32;
                        klaunch!(self, "gemm_mma_fp4_splitk_n32_b", (grid_x, 1, 1), (256, 1, 1), 0,
                            (p, wt_ptr, st_ptr, x_ptr, m as i32, k as i32, n_cols as i32, ns as i32));
                        klaunch!(self, "gemm_mma_splitk_reduce_n32_b", (ntm as u32, 2, 1), (256, 1, 1), 0,
                            (out_ptr, p, gs_ptr, m as i32, n_cols as i32, ns as i32, 0u64));
                    } else if n_cols <= 64 {
                        let grid_x = (ntm * ns).min(sms * 2).max(1) as u32;
                        klaunch!(self, "gemm_mma_fp4_splitk_n64_b", (grid_x, 1, 1), (256, 1, 1), 0,
                            (p, wt_ptr, st_ptr, x_ptr, m as i32, k as i32, n_cols as i32, ns as i32));
                        klaunch!(self, "gemm_mma_splitk_reduce_n64_b", (ntm as u32, 4, 1), (256, 1, 1), 0,
                            (out_ptr, p, gs_ptr, m as i32, n_cols as i32, ns as i32, 0u64));
                    } else {
                        assert!(n_cols <= 128, "df2 gemm_nvfp4_cols n_cols={n_cols} > 128");
                        let grid_x = (ntm * ns).min(sms * 2).max(1) as u32;
                        klaunch!(self, "gemm_mma_fp4_splitk_n128_b", (grid_x, 1, 1), (256, 1, 1), 0,
                            (p, wt_ptr, st_ptr, x_ptr, m as i32, k as i32, n_cols as i32, ns as i32));
                        klaunch!(self, "gemm_mma_splitk_reduce_n128_b", (ntm as u32, 8, 1), (256, 1, 1), 0,
                            (out_ptr, p, gs_ptr, m as i32, n_cols as i32, ns as i32, 0u64));
                    }
                    return;
                }
            }
        }
        let persistent = (sms * 6).min(ntm).max(1) as u32;
        if n_cols <= 16 {
            klaunch!(self, "gemm_mma_fp4_b", (persistent, 1, 1), (256, 1, 1), 0,
                (out_ptr, wt_ptr, st_ptr, gs_ptr, x_ptr,
                 m as i32, k as i32, n_cols as i32, 0u64, 0i32));
        } else if n_cols <= 32 {
            klaunch!(self, "gemm_mma_fp4_n32_b", (persistent, 1, 1), (256, 1, 1), 0,
                (out_ptr, wt_ptr, st_ptr, gs_ptr, x_ptr,
                 m as i32, k as i32, n_cols as i32, 0u64));
        } else if n_cols <= 64 {
            klaunch!(self, "gemm_mma_fp4_n64_b", (persistent, 1, 1), (256, 1, 1), 0,
                (out_ptr, wt_ptr, st_ptr, gs_ptr, x_ptr,
                 m as i32, k as i32, n_cols as i32, 0u64));
        } else {
            assert!(n_cols <= 128, "df2 gemm_nvfp4_cols n_cols={n_cols} > 128");
            let grid_x = (sms * 2).min(ntm).max(1) as u32;
            klaunch!(self, "gemm_mma_fp4_n128_b", (grid_x, 1, 1), (256, 1, 1), 0,
                (out_ptr, wt_ptr, st_ptr, gs_ptr, x_ptr,
                 m as i32, k as i32, n_cols as i32, 0u64));
        }
    }

    /// Width-parameterized block-pass linear (`n_cols` in `1..=packed_col_cap()`, up to `64`).
    pub(super) fn gemm_lin_n(&self, out: &CudaSlice<bf16>, w: &Df2W, x_ptr: u64,
                             outn: usize, inn: usize, n_cols: usize) {
        match w {
            Df2W::Bf16(w) => self.gemm_dsp_n(out, w, x_ptr, outn, inn, n_cols),
            Df2W::Nvfp4(q) => {
                debug_assert_eq!(outn, q.m);
                debug_assert_eq!(inn, q.k);
                self.gemm_nvfp4_cols(d(out), d(&q.wt), d(&q.st), d(&q.gs), x_ptr, q.m, q.k, n_cols);
            }
            Df2W::Fp8(q) => {
                debug_assert_eq!(outn, q.m);
                debug_assert_eq!(inn, q.k);
                klaunch!(self, "gemm_mma_fp8_b", ((q.m / 16) as u32, n_cols.div_ceil(16) as u32, 1), (256, 1, 1), 0,
                    (d(out), d(&q.wt), d(&q.rs), x_ptr,
                     q.m as i32, q.k as i32, n_cols as i32, 0u64));
            }
        }
    }

    /// PLAN/25 §1a: dispatch one block-pass linear at full `block()` width.
    pub(super) fn gemm_lin(&self, out: &CudaSlice<bf16>, w: &Df2W, x_ptr: u64, outn: usize, inn: usize) {
        self.gemm_lin_n(out, w, x_ptr, outn, inn, block());
    }


    /// The weight `prime_window` runs fc against: the BF16 arm's own tensor, or the baked
    /// artifact's dedicated twin (`gemm_mma_fp4_b` is N≤16; prime is not).
    fn fc_prime(&self) -> &CudaSlice<bf16> {
        match &self.glob.fc {
            Df2W::Bf16(s) => s,
            Df2W::Nvfp4(_) | Df2W::Fp8(_) =>
                self.glob.fc_bf16.as_ref().expect("fc bf16 twin (baked artifact)"),
        }
    }
    /// Same for the prime path's per-layer k/v.
    fn kv_prime(&self, li: usize, which: Kv) -> &CudaSlice<bf16> {
        let l = &self.layers[li];
        let (w, twin) = match which {
            Kv::K => (&l.k_proj, &l.k_proj_bf16),
            Kv::V => (&l.v_proj, &l.v_proj_bf16),
        };
        match w {
            Df2W::Bf16(s) => s,
            Df2W::Nvfp4(_) | Df2W::Fp8(_) => twin.as_ref().expect("k/v bf16 twin (baked artifact)"),
        }
    }

    /// Large-M GEMM (cuBLAS BF16 Tensor Core for all `m >= 1`; eliminates slow 16-thread `gemm_tiled_b`
    /// on short-prompt `prime_window` calls `m < 32` while keeping `numerics_bitwise` canonical):
    /// out [outn, m] col-major = w [outn, k] row-major x x [k, m] col-major (FP32 accumulate, BF16 out).
    fn gemm_tiled(&self, out: &CudaSlice<bf16>, w: &CudaSlice<bf16>, x_ptr: u64, outn: usize, k: usize, m: usize) {
        if m >= 1 {
            if crate::numerics::numerics_bitwise() {
                use cudarc::cublaslt::sys as ltsys;
                crate::numerics::cublaslt_gemm_canonical(
                    self.stream.stream,
                    cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T,
                    cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
                    outn as i32,
                    m as i32,
                    k as i32,
                    1.0,
                    *w.device_ptr(),
                    ltsys::cudaDataType_t::CUDA_R_16BF,
                    k as i64,
                    0,
                    x_ptr,
                    ltsys::cudaDataType_t::CUDA_R_16BF,
                    k as i64,
                    0,
                    0.0,
                    *out.device_ptr(),
                    ltsys::cudaDataType_t::CUDA_R_16BF,
                    outn as i64,
                    0,
                    1,
                    ltsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                ).expect("df2 prime canonical cublasLtMatmul");
                return;
            }
            unsafe {
                let alpha: f32 = 1.0;
                let beta: f32 = 0.0;
                let st = cudarc::cublas::sys::cublasGemmEx(
                    *self.blas.handle(),
                    cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T,
                    cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
                    outn as i32,
                    m as i32,
                    k as i32,
                    &alpha as *const f32 as *const _,
                    *w.device_ptr() as *const _,
                    cudarc::cublas::sys::cudaDataType_t::CUDA_R_16BF,
                    k as i32,
                    x_ptr as *const _,
                    cudarc::cublas::sys::cudaDataType_t::CUDA_R_16BF,
                    k as i32,
                    &beta as *const f32 as *const _,
                    *out.device_ptr() as *mut _,
                    cudarc::cublas::sys::cudaDataType_t::CUDA_R_16BF,
                    outn as i32,
                    cudarc::cublas::sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    cudarc::cublas::sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                );
                assert_eq!(st, cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS,
                    "df2 prime cublasGemmEx({outn}x{m}x{k}) failed: {st:?}");
            }
            return;
        }
        let mx = ((m + 127) / 128) as u32;
        let nx = ((outn + 127) / 128) as u32;
        klaunch!(self, "gemm_tiled_b", (mx, nx, 1), (16, 16, 1), 0,
            (d(out), d(w), x_ptr, outn as i32, k as i32, m as i32));
    }

    pub(super) fn rmsnorm(&self, out: &CudaSlice<bf16>, x: &CudaSlice<bf16>, w: &CudaSlice<f32>, n: usize, b: usize) {
        klaunch!(self, "rmsnorm_b", (b as u32, 1, 1), (1024, 1, 1), 4096,
            (d(out), d(x), d(w), n as i32, b as i32, fbits(rms_eps())));
    }

    pub(super) fn rmsnorm_perhead(&self, x: &CudaSlice<bf16>, w: &CudaSlice<f32>, heads: usize, b: usize) {
        klaunch!(self, "rmsnorm_perhead_b", ((b * heads) as u32, 1, 1), (head_dim() as u32, 1, 1), (head_dim() * 4) as u32,
            (d(x), d(x), d(w), heads as i32, head_dim() as i32, b as i32, fbits(rms_eps())));
    }

    pub(super) fn rope(&self, x: &CudaSlice<bf16>, cos: &CudaSlice<f32>, sin: &CudaSlice<f32>, heads: usize, b: usize) {
        klaunch!(self, "rope_b", grid(b * heads * (head_dim() / 2)), (256, 1, 1), 0,
            (d(x), d(cos), d(sin), heads as i32, head_dim() as i32, head_dim() as i32, b as i32));
    }

    pub(super) fn gather_rope(&self, out_cos: &CudaSlice<f32>, out_sin: &CudaSlice<f32>, pos: u64, b: usize) {
        klaunch!(self, "gather_rope_b", grid(b * head_dim()), (256, 1, 1), 0,
            (d(out_cos), d(out_sin), d(&self.cos_table), d(&self.sin_table), pos, head_dim() as i32, b as i32));
    }

    pub(super) fn conv2(&self, out: &CudaSlice<bf16>, x: &CudaSlice<bf16>, dyn_all: &CudaSlice<bf16>,
             base_ptr: u64, n: usize, side: usize) {
        let dyn_side = (side * conv_kernel() * conv_groups()) as i32;
        let dyn_stride = (2 * conv_kernel() * conv_groups()) as i32;
        klaunch!(self, "conv2_dynamic_b", grid(n * hidden()), (256, 1, 1), 0,
            (d(out), d(x), d(dyn_all), base_ptr, hidden() as i32, n as i32,
             conv_groups() as i32, conv_group() as i32, dyn_side, dyn_stride));
    }

    // ---- §3.2 incremental ctx injection (M ≤ 8, gemm_dsp path) ---------------

    /// Inject `m ≤ 8` committed tap columns (read from `self.staging` cols `[0, m)` — the
    /// trunk capture's staging or an upload). Positions are ABSOLUTE `[nprev, nprev+m)`:
    /// RoPE at true positions; ring write rows `pos % ring()`. `timer` (optional) brackets the
    /// whole injection (fc + norm + 5×(k/v proj + norm + rope + write)).
    pub fn inject_dev(&mut self, m: usize, mut timer: Option<&mut EvTimer>) -> Result<()> {
        assert!(m <= block(), "inject chunk {m} > block {}", block());
        assert!(self.nprev + m <= self.max_c, "nprev {} + {m} > max_c {}", self.nprev, self.max_c);
        let n0 = self.nprev;
        let ring = ring();

        // rope positions (absolute) + ring write rows for this chunk (padded to BLOCK width:
        // htod_sync_copy_into needs equal lens; rows >= m are garbage-but-unread)
        let mut pos: Vec<i32> = (0..m).map(|j| (n0 + j) as i32).collect();
        let mut wrow: Vec<i32> = (0..m).map(|j| ((n0 + j) % ring) as i32).collect();
        pos.resize(block(), 0);
        wrow.resize(block(), 0);
        unsafe {
            cudarc::driver::result::memcpy_htod_sync(d(&self.pos_c), &pos).context("inject pos_c")?;
            cudarc::driver::result::memcpy_htod_sync(d(&self.wrow_c), &wrow).context("inject wrow_c")?;
        }
        if let Some(t) = timer.as_deref_mut() { t.mark(self.stream.stream); }

        // E0: replay the captured injection graph when this width has one (the sequence is
        // width-contingent, so the map is keyed by m). Same kernels, same order, same buffers —
        // the probe's graph-vs-eager determinism assert covers the pair. The eager call at a
        // fresh m below doubles as the warmup; the capture that follows only RECORDS.
        if self.inject_graphs.contains_key(&m) {
            if let Some(g) = self.inject_graphs.get(&m) { g.launch(); }
            if let Some(t) = timer.as_deref_mut() { t.mark(self.stream.stream); }
            self.nprev = n0 + m;
            return Ok(());
        }
        self.inject_kernels(m);
        if crate::opts::var(crate::opt!("no-df2-inject-graph")).is_err() {
            let _ = self.capture_inject_graph(m);
        }
        if let Some(t) = timer.as_deref_mut() { t.mark(self.stream.stream); }
        self.nprev = n0 + m;
        Ok(())
    }

    /// The pure-launch body of `inject_dev` (fc + hidden_norm at M=m, then per-layer
    /// k/v projections + ring writes). Eager execution and CUDA-graph capture call the SAME
    /// function — the capture records exactly the eager sequence. No allocs, no syncs, no
    /// all-reduce (kv projections are rank-local) — capture-safe by construction.
    fn inject_kernels(&self, m: usize) {
        // fc + hidden_norm at M=m (gemm_dsp; cols ≥ m are garbage-but-unread)
        self.gemm_lin(&self.th_raw, &self.glob.fc, d(&self.staging), hidden(), tap_concat_dim());
        self.rmsnorm(&self.th, &self.th_raw, &self.glob.hidden_norm, hidden(), m);

        // DWarp-v1: late-depth convergence delta at each committed position (rmsnorm(tap[last]-tap[0]) @ delta_down^T)
        if let Some(dw) = &self.dwarp {
            let dr = delta_rank();
            klaunch!(self, "dwarp_tap_delta_norm_b", (m as u32, 1, 1), (256, 1, 1), 0,
                (d(&dw.delta_raw), d(&self.staging), hidden() as i32, tap_concat_dim() as i32,
                 tap_layers().len() as i32, m as i32, fbits(rms_eps())));
            self.gemm_dsp(&dw.delta_tmp, &dw.delta_down, d(&dw.delta_raw), dr, hidden());
            klaunch!(self, "dwarp_delta_scatter_b", grid(m * dr), (256, 1, 1), 0,
                (d(&dw.delta_ring), d(&dw.delta_tmp), d(&self.wrow_c), dr as i32, m as i32));
        }

        // per-layer k/v: k = rope(k_norm(k_proj(th))) @ ring rows; v raw
        // P2: the projections run at the rank-local kv-head width (heads are independent —
        // no all-reduce; each rank writes only ITS kv-heads' ring rows).
        let nkv = self.nkv_l;
        self.gather_rope(&self.cos_c, &self.sin_c, d(&self.pos_c), m);
        for li in 0..n_layers() {
            let l = &self.layers[li];
            self.gemm_lin(&self.kc, &l.k_proj, d(&self.th), nkv * head_dim(), hidden());
            self.rmsnorm_perhead(&self.kc, &l.k_norm, nkv, m);
            self.gemm_lin(&self.vc, &l.v_proj, d(&self.th), nkv * head_dim(), hidden());
            if self.arch_cap > 0 {
                klaunch!(self, "df2_archive_kv_fp8_b", ((m * nkv) as u32, 1, 1), (128, 1, 1), 0,
                    (d(&self.kc), d(&self.vc),
                     d(&self.arch_k_fp8[li]), d(&self.arch_k_sc[li]),
                     d(&self.arch_v_fp8[li]), d(&self.arch_v_sc[li]),
                     d(&self.pos_c), m as i32, nkv as i32, head_dim() as i32, self.arch_cap as i32));
            }
            self.rope(&self.kc, &self.cos_c, &self.sin_c, nkv, m);
            klaunch!(self, "write_kv_b", grid(m * nkv * head_dim()), (256, 1, 1), 0,
                (d(&self.k_ring[li]), d(&self.v_ring[li]), d(&self.kc), d(&self.vc),
                 d(&self.wrow_c), ring_stride() as i32, nkv as i32, head_dim() as i32,
                 m as i32, d(&self.slot_c)));
        }
    }

    /// E0: capture `inject_kernels(m)` into a per-width CUDA graph (the `capture_round_graph`
    /// pattern). The DF2 stream is quiesced first (the eager inject just enqueued); the capture
    /// pass records only. Failure is non-fatal: the eager path stays.
    fn capture_inject_graph(&mut self, m: usize) -> bool {
        use cudarc::driver::sys;
        if self.dev.synchronize().is_err() { return false; }
        let stream = self.stream.stream;
        let r = unsafe { sys::cuStreamBeginCapture_v2(stream, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) };
        if r != sys::CUresult::CUDA_SUCCESS {
            crate::metrics::graph_capture_lost("df2-inject", &format!("width {m}"), &format!("BeginCapture {r:?}")); // S-B9-REL-INTEG C1
            return false;
        }
        self.inject_kernels(m);
        let mut graph: sys::CUgraph = std::ptr::null_mut();
        let r = unsafe { sys::cuStreamEndCapture(stream, &mut graph) };
        if r != sys::CUresult::CUDA_SUCCESS {
            crate::metrics::graph_capture_lost("df2-inject", &format!("width {m}"), &format!("{r:?}")); // S-B9-REL-VISIONFIX2 V2b
            return false;
        }
        let mut exec: sys::CUgraphExec = std::ptr::null_mut();
        let r = unsafe { sys::cuGraphInstantiate_v2(&mut exec, graph, std::ptr::null_mut(), std::ptr::null_mut(), 0) };
        unsafe { sys::cuGraphDestroy(graph); }
        if r != sys::CUresult::CUDA_SUCCESS {
            crate::metrics::graph_capture_lost("df2-inject", &format!("width {m}"), &format!("instantiate {r:?}")); // S-B9-REL-INTEG C1
            return false;
        }
        self.inject_graphs.insert(m, crate::gpu::CudaGraph::from_exec(exec, stream));
        true
    }

    /// S5F — engine prompt-prime: inject `n` tap columns at ONE large M (the whole prefill
    /// window) via the S3F tiled GEMM, instead of n/8 skinny-M chunks. `taps` is the prefill
    /// capture buffer `[TAP_CONCAT_DIM, n]` col-major bf16 (the same per-layer-row layout as the
    /// sink's staging), cols [0, n) = the window's taps. Positions are ABSOLUTE
    /// `[pos_start, pos_start+n)`; ring write rows `pos % ring()`. Sets `nprev = pos_start + n`.
    /// Bit-identical k/v to the probe's chunked path (same kernels, same reduction orders — the
    /// per-chunk probe asserts th/k bitwise; M only changes the GEMM tile count, not the math per
    /// element). Runs on the round's stream; the caller must have synced the capture D2Ds.
    pub fn prime_window(&mut self, taps: &CudaSlice<bf16>, n: usize, pos_start: usize) -> Result<()> {
        self.prime_window_at(taps, 0, n, pos_start)
    }

    /// Offset-aware twin of `prime_window`: primes `n` columns starting at `col_off` inside `taps`
    /// (`taps_ptr = d(taps) + col_off * tap_concat_dim() * 2`), used by packed multi-prompt short
    /// prefill to prime each prompt's DWarp ring directly from the single shared `df2_prime.taps`.
    pub fn prime_window_at(&mut self, taps: &CudaSlice<bf16>, col_off: usize, n: usize, pos_start: usize) -> Result<()> {
        assert!(n >= 1 && n <= 8192, "prime window {n} out of range (1..8192)");
        assert!(pos_start + n <= self.max_c, "prime {}..{} > max_c {}",
                pos_start, pos_start + n - 1, self.max_c);
        let ring = ring();
        let taps_ptr = d(taps) + (col_off * tap_concat_dim() * 2) as u64;

        let pos: Vec<i32> = (0..n).map(|j| (pos_start + j) as i32).collect();
        let wrow: Vec<i32> = (0..n).map(|j| ((pos_start + j) % ring) as i32).collect();
        // slot ids are ALL ZERO (single-slot ring) but `write_kv_b` indexes slot_ids[b] for
        // b in 0..B — a buffer sized for BLOCK=8 would be an OOB READ at n > 8 (the first real
        // S5F bug this session caught by the lossless gate's crash).
        let slots: Vec<i32> = vec![0i32; n];
        let pos_dev = self.dev.htod_sync_copy(&pos).context("prime pos")?;
        let wrow_dev = self.dev.htod_sync_copy(&wrow).context("prime wrow")?;
        let slot_dev = self.dev.htod_sync_copy(&slots).context("prime slots")?;
        let cos_c = self.dev.alloc_zeros::<f32>(n * head_dim()).context("prime cos")?;
        let sin_c = self.dev.alloc_zeros::<f32>(n * head_dim()).context("prime sin")?;
        self.gather_rope(&cos_c, &sin_c, d(&pos_dev), n);

        // fc + hidden_norm at M=n (one weight read for the whole window).
        let th_raw = self.dev.alloc_zeros::<bf16>(hidden() * n).context("prime th_raw")?;
        let th = self.dev.alloc_zeros::<bf16>(hidden() * n).context("prime th")?;
        self.gemm_tiled(&th_raw, self.fc_prime(), taps_ptr, hidden(), tap_concat_dim(), n);
        self.rmsnorm(&th, &th_raw, &self.glob.hidden_norm, hidden(), n);

        // DWarp-v1: prime delta_ring for positions [pos_start .. pos_start + n).
        // Reuse dead `th_raw` (`hidden * n` bf16) in-place as `d_raw` (`0 B` extra VRAM!).
        if let Some(dw) = &self.dwarp {
            let dr = delta_rank();
            let d_raw = th_raw;
            let d_tmp = self.dev.alloc_zeros::<bf16>(dr * n).context("prime dwarp delta_tmp")?;
            klaunch!(self, "dwarp_tap_delta_norm_b", (n as u32, 1, 1), (256, 1, 1), 0,
                (d(&d_raw), taps_ptr, hidden() as i32, tap_concat_dim() as i32,
                 tap_layers().len() as i32, n as i32, fbits(rms_eps())));
            self.gemm_tiled(&d_tmp, &dw.delta_down, d(&d_raw), dr, hidden(), n);
            klaunch!(self, "dwarp_delta_scatter_b", grid(n * dr), (256, 1, 1), 0,
                (d(&dw.delta_ring), d(&d_tmp), d(&wrow_dev), dr as i32, n as i32));
        } else {
            drop(th_raw);
        }

        // per-layer k/v at M=n, written at ring rows (pos_start+j) % ring().
        // P2: rank-local kv-head width (same as inject_dev).
        let nkv = self.nkv_l;
        let kc = self.dev.alloc_zeros::<bf16>(nkv * head_dim() * n).context("prime k")?;
        let vc = self.dev.alloc_zeros::<bf16>(nkv * head_dim() * n).context("prime v")?;
        for li in 0..n_layers() {
            let l = &self.layers[li];
            self.gemm_tiled(&kc, self.kv_prime(li, Kv::K), d(&th), nkv * head_dim(), hidden(), n);
            self.rmsnorm_perhead(&kc, &l.k_norm, nkv, n);
            self.gemm_tiled(&vc, self.kv_prime(li, Kv::V), d(&th), nkv * head_dim(), hidden(), n);
            if self.arch_cap > 0 {
                klaunch!(self, "df2_archive_kv_fp8_b", ((n * nkv) as u32, 1, 1), (128, 1, 1), 0,
                    (d(&kc), d(&vc),
                     d(&self.arch_k_fp8[li]), d(&self.arch_k_sc[li]),
                     d(&self.arch_v_fp8[li]), d(&self.arch_v_sc[li]),
                     d(&pos_dev), n as i32, nkv as i32, head_dim() as i32, self.arch_cap as i32));
            }
            self.rope(&kc, &cos_c, &sin_c, nkv, n);
            klaunch!(self, "write_kv_b", grid(n * nkv * head_dim()), (256, 1, 1), 0,
                (d(&self.k_ring[li]), d(&self.v_ring[li]), d(&kc), d(&vc),
                 d(&wrow_dev), ring_stride() as i32, nkv as i32, head_dim() as i32,
                 n as i32, d(&slot_dev)));
        }
        self.dsync()?;
        self.nprev = pos_start + n;
        Ok(())
    }

    // ---- §3.3/§3.4 the block pass + borrowed head + selector -----------------

}

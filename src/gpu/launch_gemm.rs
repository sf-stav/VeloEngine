//! `impl GpuModel`: kernel launch plumbing (E9 / PDL raw launches, `launch_gemm_fp4*`, `launch_gemm_mxfp4`) and `gemm_act*`,
//! the activation-GEMM dispatcher. Batch-invariant: do not change reduction orders (gate: `--probe-binv`). Map: `mod.rs`.

use super::*;

impl GpuModel {
    /// E9 raw handle for `name`, or None when the programmatic path is off: single-node, the
    /// --e9-no-fold escape, or the E9 module failed to load (graceful fallback to `blaunch!`).
    pub(super) fn e9_handle(&self, name: &str) -> Option<cudarc::driver::sys::CUfunction> {
        if self.tp_world != 2 || !e9_fold_enabled() { return None; }
        let ks = E9_KERNELS.get_or_init(e9_load_kernels);
        ks.as_ref().and_then(|k| k.get(name))
    }

    /// E9: launch `f` on the compute stream with the programmatic stream-serialization attribute —
    /// the grid may start its preamble while the PREVIOUS kernel still runs, and MUST call
    /// `griddepcontrol.wait` before consuming the previous kernel's output (every E9-marked kernel
    /// does, in its prologue). `params` is the `as_kernel_param()` array, same convention as
    /// `LaunchAsync` (temporaries live through the synchronous driver marshaling).
    pub(super) unsafe fn launch_pss(&self, f: cudarc::driver::sys::CUfunction,
                         grid: (u32, u32, u32), block: (u32, u32, u32), smem: u32,
                         params: &mut [*mut std::ffi::c_void]) {        use cudarc::driver::sys::*;
        let mut attr = CUlaunchAttribute {
            id: CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
            pad: [0; 4],
            value: CUlaunchAttributeValue { programmaticStreamSerializationAllowed: 1 },
        };
        let mut cfg = CUlaunchConfig {
            gridDimX: grid.0, gridDimY: grid.1, gridDimZ: grid.2,
            blockDimX: block.0, blockDimY: block.1, blockDimZ: block.2,
            sharedMemBytes: smem,
            hStream: self.stream.stream,
            attrs: &mut attr,
            numAttrs: 1,
        };
        let r = cuLaunchKernelEx(&mut cfg, f, params.as_mut_ptr(), std::ptr::null_mut());
        assert!(r == CUresult::CUDA_SUCCESS, "E9 PSS launch failed: {r:?}");
    }

    /// P4 B3: plain raw-handle launch (no launch attributes) for kernels whose dynamic smem
    /// needs the opt-in (gdn_chunk_prefill_b). Same convention as launch_pss minus PSS.
    pub(super) unsafe fn launch_plain_raw(&self, f: cudarc::driver::sys::CUfunction,
                               grid: (u32, u32, u32), block: (u32, u32, u32), smem: u32,
                               params: &mut [*mut std::ffi::c_void]) {
        use cudarc::driver::sys;
        let mut attr = sys::CUlaunchAttribute {
            id: sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_IGNORE,
            pad: [0; 4],
            value: sys::CUlaunchAttributeValue_union { pad: [0; 64] },
        };
        let mut cfg = sys::CUlaunchConfig {
            gridDimX: grid.0, gridDimY: grid.1, gridDimZ: grid.2,
            blockDimX: block.0, blockDimY: block.1, blockDimZ: block.2,
            sharedMemBytes: smem,
            hStream: self.stream.stream,
            attrs: &mut attr,
            numAttrs: 0,
        };
        let r = sys::cuLaunchKernelEx(&mut cfg, f, params.as_mut_ptr(), std::ptr::null_mut());
        assert!(r == sys::CUresult::CUDA_SUCCESS, "launch_plain_raw failed: {r:?}");
    }

    /// E11: raw launch of a batch-module kernel by name with an explicit param array (for kernels
    /// whose arg count exceeds the `launch_on_stream` tuple cap or that carry an extra runtime
    /// flag — the fold-pdl kernel's 13-arg launches). Same launch config convention as `blaunch!`.
    pub(super) unsafe fn launch_raw(&self, name: &str, grid: (u32, u32, u32), block: (u32, u32, u32),
                         smem: u32, params: &mut [*mut std::ffi::c_void]) {
        use cudarc::driver::sys;
        let f = e11_raw_kernels().and_then(|k| k.by_name.get(name).copied())
            .unwrap_or_else(|| panic!("e11 raw kernel {name} unavailable"));
        let mut attr = sys::CUlaunchAttribute {
            id: sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_IGNORE,
            pad: [0; 4],
            value: sys::CUlaunchAttributeValue_union { pad: [0; 64] },
        };
        let mut cfg = sys::CUlaunchConfig {
            gridDimX: grid.0, gridDimY: grid.1, gridDimZ: grid.2,
            blockDimX: block.0, blockDimY: block.1, blockDimZ: block.2,
            sharedMemBytes: smem,
            hStream: self.stream.stream,
            attrs: &mut attr,
            numAttrs: 0,
        };
        let r = sys::cuLaunchKernelEx(&mut cfg, f, params.as_mut_ptr(), std::ptr::null_mut());
        assert!(r == sys::CUresult::CUDA_SUCCESS, "launch_raw {name} failed: {r:?}");
    }

    /// The one launch site for the NVFP4 mma serving GEMM: the plain persistent-grid kernel, or —
    /// when `gemm_fp4_nsplit` says the shape pays (long K, few tiles — the FFN down-proj) — the
    /// split-K partial kernel + the fixed-order reduce over its fp32 partials. `c` and `cf` are the
    /// bf16 output and the optional FP32-preserving TP=2 partial; exactly one is nonzero (see
    /// mma_epilogue). The split/reduce pair is back-to-back on this stream, so the shared partials
    /// scratch is never aliased. Graph-safe: no alloc, no sync, fixed buffer addresses.
    pub(super) fn launch_gemm_fp4(&self, c: u64, qw: u64, sc: u64, gs: u64, x: u64,
                       outn: usize, inn: usize, batch: usize, cf: u64) {
        self.launch_gemm_fp4_s(c, qw, sc, gs, x, outn, inn, batch, cf, gemm_fp4_nsplit(outn, inn), false);
    }

    /// E9: `launch_gemm_fp4` as the programmatic-stream-serialization SECONDARY of the TP barrier
    /// chain (the qkv/GDN projection site) — `pdl=1` streams the weights before griddepcontrol.wait.
    /// Falls back to the plain launch when E9 is off (single-node / escape / load failure).
    fn launch_gemm_fp4_pdl(&self, c: u64, qw: u64, sc: u64, gs: u64, x: u64,
                           outn: usize, inn: usize, batch: usize, cf: u64) {
        self.launch_gemm_fp4_s(c, qw, sc, gs, x, outn, inn, batch, cf, gemm_fp4_nsplit(outn, inn), true);
    }

    /// `launch_gemm_fp4` with an EXPLICIT split count (probe/diagnostic use: the S sweep of
    /// `--probe-splitk` must time the same dispatch geometry production would run).
    pub(super) fn launch_gemm_fp4_s(&self, c: u64, qw: u64, sc: u64, gs: u64, x: u64,
                         outn: usize, inn: usize, batch: usize, cf: u64, ns: usize, pdl: bool) {
        // W4A16 SMEM-tiled NVFP4 GEMMs for wide concurrent forest verify (`N = 33..=128`): keeps
        // 100% exact BF16 activations while cutting X L2 traffic 4x-8x vs 16-row/CTA kernels.
        // Gated on `in_concurrent_decode` so solo verify, `--probe-binv`, and `--numerics bitwise`
        // stay 0-ULP bit-identical across all `N = 1..=128` on the 8-warp-K path.
        if self.in_concurrent_decode.load(std::sync::atomic::Ordering::Relaxed)
            && (!pdl || self.e9_handle("gemm_mma_fp4_b").is_none())
            && !crate::numerics::numerics_bitwise()
            && batch > 32
            && batch <= 128
            && outn % 32 == 0
            && inn % 32 == 0
        {
            if outn >= 16384 {
                if batch > 64 {
                    blaunch!(self, "gemm_mma_fp4_tile128_b", (outn.div_ceil(128) as u32, 1, 1), (256, 1, 1), 31_488,
                        (c, qw, sc, gs, x, outn as i32, inn as i32, batch as i32, cf));
                } else {
                    blaunch!(self, "gemm_mma_fp4_tile128x64_b", (outn.div_ceil(128) as u32, 1, 1), (256, 1, 1), 25_600,
                        (c, qw, sc, gs, x, outn as i32, inn as i32, batch as i32, cf));
                }
                return;
            }
            if outn >= 4096 {
                if batch > 64 {
                    blaunch!(self, "gemm_mma_fp4_tile64x128_b", (outn.div_ceil(64) as u32, 1, 1), (256, 1, 1), 28_032,
                        (c, qw, sc, gs, x, outn as i32, inn as i32, batch as i32, cf));
                } else {
                    blaunch!(self, "gemm_mma_fp4_tile64_b", (outn.div_ceil(64) as u32, 1, 1), (256, 1, 1), 20_992,
                        (c, qw, sc, gs, x, outn as i32, inn as i32, batch as i32, cf));
                }
                return;
            }
            let ntm32 = outn / 32;
            let ntn64 = batch.div_ceil(64);
            let base_ctas = ntm32 * ntn64;
            let nk32 = inn / 32;
            let sms = device_sm_count();
            let ns_t = if sms > 48 && base_ctas < sms && nk32 >= 32 {
                let max_by_k = (nk32 / 8).min(8);
                let max_by_buf = self.splitk_partials.len() / (base_ctas * 2048).max(1);
                let cap = max_by_k.min(max_by_buf);
                sms.div_ceil(base_ctas).min(cap).max(1)
            } else {
                1
            };
            if ns_t >= 2 {
                let p = d(&self.splitk_partials);
                blaunch!(self, "gemm_mma_fp4_tile32_splitk_b", (ntm32 as u32, ntn64 as u32, ns_t as u32), (256, 1, 1), 18_688,
                    (p, qw, sc, x, outn as i32, inn as i32, batch as i32, ns_t as i32));
                blaunch!(self, "gemm_mma_fp4_tile32_splitk_reduce_b", (ntm32 as u32, ntn64 as u32, 1), (256, 1, 1), 0,
                    (c, p, gs, outn as i32, batch as i32, ns_t as i32, cf));
            } else {
                blaunch!(self, "gemm_mma_fp4_tile32_b", (ntm32 as u32, ntn64 as u32, 1), (256, 1, 1), 18_688,
                    (c, qw, sc, gs, x, outn as i32, inn as i32, batch as i32, cf));
            }
            return;
        }
        let ntm = outn / 16;
        if ns > 1 {
            // Split-K already launches a wide multi-split grid; run it without E9 PDL preamble
            // (gemm_mma_splitk_reduce_b does not carry a griddepcontrol.wait preamble).
            let _ = pdl;
            let p = d(&self.splitk_partials);
            if batch > 64 && batch <= 128 && ntm * ns * 2048 <= self.splitk_partials.len() {
                let grid_n128 = (ntm * ns).min(device_sm_count() * 2) as u32;
                blaunch!(self, "gemm_mma_fp4_splitk_n128_b", (grid_n128, 1, 1), (256, 1, 1), 0,
                    (p, qw, sc, x, outn as i32, inn as i32, batch as i32, ns as i32));
                blaunch!(self, "gemm_mma_splitk_reduce_n128_b", (ntm as u32, 8, 1), (256, 1, 1), 0,
                    (c, p, gs, outn as i32, batch as i32, ns as i32, cf));
                return;
            }
            if batch > 32 && ntm * ns * 1024 <= self.splitk_partials.len() {
                let grid_n64 = (ntm * ns).min(device_sm_count() * 2) as u32;
                let grid_n32 = (ntm * ns).min(device_sm_count() * 4) as u32;
                let grid_n16 = (ntm * ns).min(device_sm_count() * MMA_FP4_BLOCKS_PER_SM) as u32;
                for c0 in (0..batch).step_by(64) {
                    let cb = 64usize.min(batch - c0);
                    let x_off = x + (c0 * inn) as u64 * 2;
                    let c_off = if c != 0 { c + (c0 * outn) as u64 * 2 } else { 0 };
                    let cf_off = if cf != 0 { cf + (c0 * outn) as u64 * 4 } else { 0 };
                    if cb > 32 {
                        blaunch!(self, "gemm_mma_fp4_splitk_n64_b", (grid_n64, 1, 1), (256, 1, 1), 0,
                            (p, qw, sc, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                        blaunch!(self, "gemm_mma_splitk_reduce_n64_b", (ntm as u32, 4, 1), (256, 1, 1), 0,
                            (c_off, p, gs, outn as i32, cb as i32, ns as i32, cf_off));
                    } else if cb > 16 {
                        blaunch!(self, "gemm_mma_fp4_splitk_n32_b", (grid_n32, 1, 1), (256, 1, 1), 0,
                            (p, qw, sc, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                        blaunch!(self, "gemm_mma_splitk_reduce_n32_b", (ntm as u32, 2, 1), (256, 1, 1), 0,
                            (c_off, p, gs, outn as i32, cb as i32, ns as i32, cf_off));
                    } else {
                        blaunch!(self, "gemm_mma_fp4_splitk_b", (grid_n16, 1, 1), (256, 1, 1), 0,
                            (p, qw, sc, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                        blaunch!(self, "gemm_mma_splitk_reduce_b", (ntm as u32, 1, 1), (256, 1, 1), 0,
                            (c_off, p, gs, outn as i32, cb as i32, ns as i32, cf_off));
                    }
                }
                return;
            }
            if batch > 16 && ntm * ns * 512 <= self.splitk_partials.len() {
                let grid_n32 = (ntm * ns).min(device_sm_count() * 4) as u32;
                let grid_n16 = (ntm * ns).min(device_sm_count() * MMA_FP4_BLOCKS_PER_SM) as u32;
                for c0 in (0..batch).step_by(32) {
                    let cb = 32usize.min(batch - c0);
                    let x_off = x + (c0 * inn) as u64 * 2;
                    let c_off = if c != 0 { c + (c0 * outn) as u64 * 2 } else { 0 };
                    let cf_off = if cf != 0 { cf + (c0 * outn) as u64 * 4 } else { 0 };
                    if cb > 16 {
                        blaunch!(self, "gemm_mma_fp4_splitk_n32_b", (grid_n32, 1, 1), (256, 1, 1), 0,
                            (p, qw, sc, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                        blaunch!(self, "gemm_mma_splitk_reduce_n32_b", (ntm as u32, 2, 1), (256, 1, 1), 0,
                            (c_off, p, gs, outn as i32, cb as i32, ns as i32, cf_off));
                    } else {
                        blaunch!(self, "gemm_mma_fp4_splitk_b", (grid_n16, 1, 1), (256, 1, 1), 0,
                            (p, qw, sc, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                        blaunch!(self, "gemm_mma_splitk_reduce_b", (ntm as u32, 1, 1), (256, 1, 1), 0,
                            (c_off, p, gs, outn as i32, cb as i32, ns as i32, cf_off));
                    }
                }
                return;
            }
            let grid = (ntm * ns).min(device_sm_count() * MMA_FP4_BLOCKS_PER_SM) as u32;
            // Chunk by 16 columns so N=17..=MAX_VERIFY stays 0-ULP batch-invariant with N<=16
            // using the exact same splitk_partials buffer.
            for c0 in (0..batch).step_by(16) {
                let cb = 16usize.min(batch - c0);
                let x_off = x + (c0 * inn) as u64 * 2;
                let c_off = if c != 0 { c + (c0 * outn) as u64 * 2 } else { 0 };
                let cf_off = if cf != 0 { cf + (c0 * outn) as u64 * 4 } else { 0 };
                blaunch!(self, "gemm_mma_fp4_splitk_b", (grid,1,1), (256,1,1), 0,
                    (p, qw, sc, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                blaunch!(self, "gemm_mma_splitk_reduce_b", (ntm as u32,1,1), (256,1,1), 0,
                    (c_off, p, gs, outn as i32, cb as i32, ns as i32, cf_off));
            }
            return;
        }
        // Persistent grid: one block per resident slot, each looping over 16-row tiles.
        // For N=17..=128 (forest verify), use single-weight-read multi-N kernels (`n32`/`n64`/`n128`)
        // to eliminate 2x-8x redundant DRAM weight reads while staying 0-ULP batch-invariant with N=1.
        if !pdl && batch > 16 && batch <= 128 {
            let (kname, max_blks_per_sm) = if batch <= 32 {
                ("gemm_mma_fp4_n32_b", 4usize)
            } else if batch <= 64 {
                ("gemm_mma_fp4_n64_b", 2usize)
            } else {
                ("gemm_mma_fp4_n128_b", 2usize)
            };
            let grid_x = ntm.min(device_sm_count() * max_blks_per_sm) as u32;
            blaunch!(self, kname, (grid_x, 1, 1), (256, 1, 1), 0,
                (c, qw, sc, gs, x, outn as i32, inn as i32, batch as i32, cf));
            return;
        }
        let grid_x = ntm.min(device_sm_count() * MMA_FP4_BLOCKS_PER_SM) as u32;
        let grid_y = batch.div_ceil(16) as u32;
        if pdl {
            // E9: programmatic launch — the kernel's `pdl=1` prologue streams the block's weight
            // bytes into L2, then griddepcontrol.wait gates the (barrier-reduced) activation.
            if let Some(f) = self.e9_handle("gemm_mma_fp4_b") {
                // Named locals for every expression as_kernel_param() points into — the driver
                // marshals the params during the call, so the pointees must outlive the statement.
                let (mo, ki, ba, pdl_one) = (outn as i32, inn as i32, batch as i32, 1i32);
                let mut params = [c.as_kernel_param(), qw.as_kernel_param(), sc.as_kernel_param(),
                                  gs.as_kernel_param(), x.as_kernel_param(), mo.as_kernel_param(),
                                  ki.as_kernel_param(), ba.as_kernel_param(),
                                  cf.as_kernel_param(), pdl_one.as_kernel_param()];
                unsafe { self.launch_pss(f, (grid_x, grid_y, 1), (256, 1, 1), 0, &mut params); }
                return;
            }
            // No handle (single-node / escape / load failure) — fall through to the plain launch
            // with pdl=0, which is exactly the pre-E9 kernel.
        }
        blaunch!(self, "gemm_mma_fp4_b", (grid_x, grid_y, 1), (256,1,1), 0,
            (c, qw, sc, gs, x, outn as i32, inn as i32, batch as i32, cf, 0i32));
    }

    /// Ternary Q2 MMA launch mirror of `launch_gemm_fp4_s` (fixed K-visit, 0-ULP batch-invariant).
    pub(super) fn launch_gemm_q2(
        &self, c: u64, codes: u64, scales: u64, x: u64,
        outn: usize, inn: usize, batch: usize, cf: u64,
    ) {
        let ntm = outn / 16;
        let ns = gemm_fp4_nsplit(outn, inn);
        if ns > 1 {
            let p = d(&self.splitk_partials);
            let grid = (ntm * ns) as u32;
            for c0 in (0..batch).step_by(16) {
                let cb = 16usize.min(batch - c0);
                let x_off = x + (c0 * inn) as u64 * 2;
                let c_off = if c != 0 { c + (c0 * outn) as u64 * 2 } else { 0 };
                let cf_off = if cf != 0 { cf + (c0 * outn) as u64 * 4 } else { 0 };
                let (sk_kern, red_threads) = if cb <= 8 {
                    ("gemm_mma_q2_splitk_n8_b", 128u32)
                } else {
                    ("gemm_mma_q2_splitk_b", 256u32)
                };
                blaunch!(self, sk_kern, (grid, 1, 1), (128, 1, 1), 0,
                    (p, codes, scales, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                blaunch!(self, "gemm_mma_q2_splitk_reduce_b", (ntm as u32, 1, 1), (red_threads, 1, 1), 0,
                    (c_off, p, outn as i32, cb as i32, ns as i32, cf_off));
            }
            return;
        }
        if batch > 16 && batch <= 128 {
            for c0 in (0..batch).step_by(64) {
                let cb = 64usize.min(batch - c0);
                let x_off = x + (c0 * inn) as u64 * 2;
                let c_off = if c != 0 { c + (c0 * outn) as u64 * 2 } else { 0 };
                let cf_off = if cf != 0 { cf + (c0 * outn) as u64 * 4 } else { 0 };
                if cb > 32 {
                    blaunch!(self, "gemm_mma_q2_n64_b", (ntm as u32, 1, 1), (128, 1, 1), 0,
                        (c_off, codes, scales, x_off, outn as i32, inn as i32, cb as i32, cf_off));
                } else if cb > 16 {
                    blaunch!(self, "gemm_mma_q2_n32_b", (ntm as u32, 1, 1), (128, 1, 1), 0,
                        (c_off, codes, scales, x_off, outn as i32, inn as i32, cb as i32, cf_off));
                } else {
                    let kname = if cb <= 8 { "gemm_mma_q2_n8_b" } else { "gemm_mma_q2_b" };
                    blaunch!(self, kname, (ntm as u32, 1, 1), (128, 1, 1), 0,
                        (c_off, codes, scales, x_off, outn as i32, inn as i32, cb as i32, cf_off, 0i32));
                }
            }
            return;
        }
        let kname = if batch <= 8 { "gemm_mma_q2_n8_b" } else { "gemm_mma_q2_b" };
        let grid_y = batch.div_ceil(16) as u32;
        blaunch!(self, kname, (ntm as u32, grid_y, 1), (128, 1, 1), 0,
            (c, codes, scales, x, outn as i32, inn as i32, batch as i32, cf, 0i32));
    }

    /// The MXFP4-native GEMM (`--mxfp4=on`): activation quant + the sm_121a OMMA GEMV.
    /// X is quantized once per (tensor, token batch) to E2M1 nibbles + UE4M3 per-16-block
    /// scales (per-token, per-kstep), then every 16-row weight tile consumes the SAME packed
    /// fragments — the fixed instruction sequence the batch-invariance contract requires.
    /// `st` carries the lossless weight repacks (keyed by qweight ptr) + kernel handles.
    fn launch_gemm_mxfp4(&self, c: u64, qw: &crate::vmm_arena::WeightBuf<u8>,
                         _sc: &crate::vmm_arena::WeightBuf<u8>, gs: &S, x: u64,
                         outn: usize, inn: usize, batch: usize, st: &crate::mxfp4::Mxfp4State) {
        let ptr = *qw.device_ptr() as u64;
        let (aimg, sfa) = st.w.get(&ptr).unwrap_or_else(|| {
            panic!("mxfp4 mode: tensor @{ptr:x} has no OMMA repack — the loader built the repacks \
                    only for tensors it assembled; a repack gap is a loader bug, refusing to run mixed")
        }).ptrs();
        let (ntm, nks) = (outn / 16, inn / 64);
        assert!(inn <= crate::mxfp4::MXFP4_MAX_K,
                "mxfp4: K={inn} exceeds MXFP4_MAX_K={} (scratch sized at load)",
                crate::mxfp4::MXFP4_MAX_K);
        assert!(batch <= crate::mxfp4::MXFP4_GROUPS * 8,
                "mxfp4: batch={batch} exceeds the {} 8-token groups the scratch allows",
                crate::mxfp4::MXFP4_GROUPS);
        if Self::mxfp4_fused_on() {
            // FUSED (F1 — EXPERT_FUSED_QUANT_RESPONSE.md §4.2): ONE kernel — each warp
            // quantizes its own 64-K kstep window in-block and feeds the same OMMA; byte-
            // identical C to the quant+gemv pair below (the §7 construction), grid/block/
            // k-visit order unchanged. NR by batch: 1 / 8 / 16 (9..=16 needs the second
            // 8-token group, hence the separate NR=16 instantiation).
            let (f, nr_label) = if batch <= 1 {
                (&st.gemv_fused1, "1")
            } else if batch <= 8 {
                (&st.gemv_fused8, "8")
            } else {
                (&st.gemv_fused16, "16")
            };
            let grid = (ntm.min(device_sm_count() * MMA_FP4_BLOCKS_PER_SM)) as u32;
            unsafe {
                f.clone().launch_on_stream(
                    &self.stream,
                    LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (c, aimg, sfa, d(gs), x,
                     ntm as i32, nks as i32, outn as i32, batch as i32))
                    .unwrap_or_else(|e| panic!("mxfp4_gemv_native_fused_b{nr_label} launch: {e:?}"));
            }
            return;
        }
        // 1) Quantize the activation batch: X [batch, inn] -> Bp/SFB (one 8-token group).
        unsafe {
            st.quant.clone().launch_on_stream(
                &self.stream,
                LaunchConfig { grid_dim: (nks as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (x, inn as i32, batch as i32, d(&st.bp), d(&st.sfb)))
                .unwrap_or_else(|e| panic!("mxfp4_quant_pack_b launch: {e:?}"));
        }
        // 2) The persistent-grid OMMA GEMV (same schedule family as gemm_mma_fp4_b).
        let grid = (ntm.min(device_sm_count() * MMA_FP4_BLOCKS_PER_SM)) as u32;
        unsafe {
            st.gemv.clone().launch_on_stream(
                &self.stream,
                LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (c, aimg, sfa, d(gs), d(&st.bp), d(&st.sfb),
                 ntm as i32, nks as i32, outn as i32, batch as i32))
                .unwrap_or_else(|e| panic!("mxfp4_gemv_native_b launch: {e:?}"));
        }
    }

    /// Lossless `bf12` serving GEMM dispatcher (shared by BF16 `gemm_act` and FP32 `gemm_act_f32`).
    /// Narrow-M shapes (`gemm_bf12_nsplit >= 2`) run 2-stage fixed-order split-K (`gemm_bf12_splitk_b`
    /// + `gemm_bf12_splitk_reduce[_f32]_b`) so shapes like Qwen4 `hc_down` (`outn=256, inn=8192`)
    /// saturate all SMs instead of launching 8 blocks. Wide-M shapes (`lm_head`) stay on `gemm_bf12[_n32|_n64]_b`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_gemm_bf12(
        &self,
        out_ptr: u64,
        buf_ptr: u64,
        esc_off_ptr: u64,
        esc_kv_ptr: u64,
        e_base: u32,
        x_ptr: u64,
        outn: usize,
        inn: usize,
        batch: usize,
        ntiles: usize,
        out_f32: bool,
    ) {
        let ns = gemm_bf12_nsplit(ntiles, inn);
        if ns > 1 {
            let p = d(&self.splitk_partials);
            let elem_bytes: usize = if out_f32 { 4 } else { 2 };
            let red_kern = if out_f32 { "gemm_bf12_splitk_reduce_f32_b" } else { "gemm_bf12_splitk_reduce_b" };
            let red_n32 = if out_f32 { "gemm_bf12_splitk_reduce_f32_n32_b" } else { "gemm_bf12_splitk_reduce_n32_b" };
            if batch > 16 && ntiles * ns * 512 <= self.splitk_partials.len() {
                for c0 in (0..batch).step_by(32) {
                    let cb = 32usize.min(batch - c0);
                    let x_off = x_ptr + (c0 * inn) as u64 * 2;
                    let c_off = out_ptr + (c0 * outn) as u64 * elem_bytes as u64;
                    if cb > 16 {
                        blaunch!(self, "gemm_bf12_splitk_n32_b", (ntiles as u32, ns as u32, 1), (128, 1, 1), 0,
                            (p, buf_ptr, esc_off_ptr, esc_kv_ptr, e_base, x_off,
                             inn as i32, cb as i32, ntiles as i32, ns as i32));
                        blaunch!(self, red_n32, (ntiles as u32, 2, 1), (256, 1, 1), 0,
                            (c_off, p, outn as i32, cb as i32, ns as i32));
                    } else {
                        blaunch!(self, "gemm_bf12_splitk_b", (ntiles as u32, ns as u32, 1), (128, 1, 1), 0,
                            (p, buf_ptr, esc_off_ptr, esc_kv_ptr, e_base, x_off,
                             inn as i32, cb as i32, ntiles as i32, ns as i32));
                        blaunch!(self, red_kern, (ntiles as u32, 1, 1), (256, 1, 1), 0,
                            (c_off, p, outn as i32, cb as i32, ns as i32));
                    }
                }
                return;
            }
            for c0 in (0..batch).step_by(16) {
                let cb = 16usize.min(batch - c0);
                let x_off = x_ptr + (c0 * inn) as u64 * 2;
                let c_off = out_ptr + (c0 * outn) as u64 * elem_bytes as u64;
                blaunch!(self, "gemm_bf12_splitk_b", (ntiles as u32, ns as u32, 1), (128, 1, 1), 0,
                    (p, buf_ptr, esc_off_ptr, esc_kv_ptr, e_base, x_off,
                     inn as i32, cb as i32, ntiles as i32, ns as i32));
                blaunch!(self, red_kern, (ntiles as u32, 1, 1), (256, 1, 1), 0,
                    (c_off, p, outn as i32, cb as i32, ns as i32));
            }
            return;
        }
        let grid_x = ntiles.div_ceil(2) as u32;
        let (kname, grid_y) = match (out_f32, batch) {
            (false, 0..=16)   => ("gemm_bf12_b", 1u32),
            (false, 17..=32)  => ("gemm_bf12_n32_b", 1u32),
            (false, 33..=64)  => ("gemm_bf12_n64_b", 1u32),
            (false, 65..=128) => ("gemm_bf12_n128_b", 1u32),
            (false, _)        => ("gemm_bf12_b", batch.div_ceil(16) as u32),
            (true,  0..=16)   => ("gemm_bf12_f32_b", 1u32),
            (true,  17..=32)  => ("gemm_bf12_f32_n32_b", 1u32),
            (true,  33..=64)  => ("gemm_bf12_f32_n64_b", 1u32),
            (true,  65..=128) => ("gemm_bf12_f32_n128_b", 1u32),
            (true,  _)        => ("gemm_bf12_f32_b", batch.div_ceil(16) as u32),
        };
        blaunch!(self, kname, (grid_x, grid_y, 1), (256, 1, 1), 0,
            (out_ptr, buf_ptr, esc_off_ptr, esc_kv_ptr, e_base, x_ptr,
             outn as i32, inn as i32, batch as i32, ntiles as i32));
    }

    /// Unified `INT8_g128` (`W::Int8Grp { k32: true }`) serving GEMM dispatcher (shared by BF16
    /// `gemm_act` and FP32 `gemm_act_f32`). High-SM discrete Blackwell GPUs run fixed-order split-K
    /// when `gemm_i8g128_nsplit >= 2`, and `N = 17..=32` uses single-weight-read `_n32_b` kernels.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_gemm_i8g128(
        &self,
        c: u64,
        data_ptr: u64,
        grp_scale_ptr: u64,
        x_ptr: u64,
        outn: usize,
        inn: usize,
        batch: usize,
        cf: u64,
    ) {
        // W8A16 SMEM-tiled INT8_g128 GEMMs for wide concurrent forest verify (`N = 33..=128`):
        // exact BF16 activations and exact FP32 per-128-K group scale folding, 4x-8x less X L2
        // traffic vs 16-row/CTA. Gated on `in_concurrent_decode` so solo verify, `--probe-binv`,
        // and `--numerics bitwise` stay 0-ULP bit-identical across all `N = 1..=128`.
        if self.in_concurrent_decode.load(std::sync::atomic::Ordering::Relaxed)
            && !crate::numerics::numerics_bitwise()
            && batch > 32
            && batch <= 128
            && outn % 32 == 0
            && inn % 128 == 0
        {
            if outn >= 4096 {
                if batch > 64 {
                    blaunch!(self, "gemm_mma_i8g128_k32_tile64x128_b", (outn.div_ceil(64) as u32, 1, 1), (256, 1, 1), 30_720,
                        (c, data_ptr, grp_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, cf));
                } else {
                    blaunch!(self, "gemm_mma_i8g128_k32_tile64_b", (outn.div_ceil(64) as u32, 1, 1), (256, 1, 1), 24_576,
                        (c, data_ptr, grp_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, cf));
                }
                return;
            }
            let ntm32 = outn / 32;
            let ntn64 = batch.div_ceil(64);
            let base_ctas = ntm32 * ntn64;
            let ng = inn / 128;
            let sms = device_sm_count();
            let ns = if sms > 48 && base_ctas < sms && ng >= 8 {
                let max_by_k = (ng / 2).min(8);
                let max_by_buf = self.splitk_partials.len() / (base_ctas * 2048).max(1);
                let cap = max_by_k.min(max_by_buf);
                sms.div_ceil(base_ctas).min(cap).max(1)
            } else {
                1
            };
            if ns >= 2 {
                let p = d(&self.splitk_partials);
                blaunch!(self, "gemm_mma_i8g128_k32_tile32_splitk_b", (ntm32 as u32, ntn64 as u32, ns as u32), (256, 1, 1), 20_480,
                    (p, data_ptr, grp_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, ns as i32));
                blaunch!(self, "gemm_mma_mx8_tile32_splitk_reduce_b", (ntm32 as u32, ntn64 as u32, 1), (256, 1, 1), 0,
                    (c, p, outn as i32, batch as i32, ns as i32, cf));
            } else {
                blaunch!(self, "gemm_mma_i8g128_k32_tile32_b", (ntm32 as u32, ntn64 as u32, 1), (256, 1, 1), 20_480,
                    (c, data_ptr, grp_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, cf));
            }
            return;
        }
        let ntm = outn / 16;
        let ns = gemm_i8g128_nsplit(outn, inn);
        if ns > 1 {
            let p = d(&self.splitk_partials);
            if batch > 32 && ntm * ns * 1024 <= self.splitk_partials.len() {
                for c0 in (0..batch).step_by(64) {
                    let cb = 64usize.min(batch - c0);
                    let x_off = x_ptr + (c0 * inn) as u64 * 2;
                    let c_off = if c != 0 { c + (c0 * outn) as u64 * 2 } else { 0 };
                    let cf_off = if cf != 0 { cf + (c0 * outn) as u64 * 4 } else { 0 };
                    if cb > 32 {
                        blaunch!(self, "gemm_mma_i8g128_k32_splitk_n64_b", (ntm as u32, ns as u32, 1), (256, 1, 1), 0,
                            (p, data_ptr, grp_scale_ptr, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                        blaunch!(self, "gemm_mma_splitk_reduce_n64_b", (ntm as u32, 4, 1), (256, 1, 1), 0,
                            (c_off, p, 0u64, outn as i32, cb as i32, ns as i32, cf_off));
                    } else if cb > 16 {
                        blaunch!(self, "gemm_mma_i8g128_k32_splitk_n32_b", (ntm as u32, ns as u32, 1), (256, 1, 1), 0,
                            (p, data_ptr, grp_scale_ptr, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                        blaunch!(self, "gemm_mma_splitk_reduce_n32_b", (ntm as u32, 2, 1), (256, 1, 1), 0,
                            (c_off, p, 0u64, outn as i32, cb as i32, ns as i32, cf_off));
                    } else {
                        blaunch!(self, "gemm_mma_i8g128_k32_splitk_b", (ntm as u32, ns as u32, 1), (256, 1, 1), 0,
                            (p, data_ptr, grp_scale_ptr, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                        blaunch!(self, "gemm_mma_splitk_reduce_b", (ntm as u32, 1, 1), (256, 1, 1), 0,
                            (c_off, p, 0u64, outn as i32, cb as i32, ns as i32, cf_off));
                    }
                }
                return;
            }
            if batch > 16 && ntm * ns * 512 <= self.splitk_partials.len() {
                for c0 in (0..batch).step_by(32) {
                    let cb = 32usize.min(batch - c0);
                    let x_off = x_ptr + (c0 * inn) as u64 * 2;
                    let c_off = if c != 0 { c + (c0 * outn) as u64 * 2 } else { 0 };
                    let cf_off = if cf != 0 { cf + (c0 * outn) as u64 * 4 } else { 0 };
                    if cb > 16 {
                        blaunch!(self, "gemm_mma_i8g128_k32_splitk_n32_b", (ntm as u32, ns as u32, 1), (256, 1, 1), 0,
                            (p, data_ptr, grp_scale_ptr, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                        blaunch!(self, "gemm_mma_splitk_reduce_n32_b", (ntm as u32, 2, 1), (256, 1, 1), 0,
                            (c_off, p, 0u64, outn as i32, cb as i32, ns as i32, cf_off));
                    } else {
                        blaunch!(self, "gemm_mma_i8g128_k32_splitk_b", (ntm as u32, ns as u32, 1), (256, 1, 1), 0,
                            (p, data_ptr, grp_scale_ptr, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                        blaunch!(self, "gemm_mma_splitk_reduce_b", (ntm as u32, 1, 1), (256, 1, 1), 0,
                            (c_off, p, 0u64, outn as i32, cb as i32, ns as i32, cf_off));
                    }
                }
                return;
            }
            for c0 in (0..batch).step_by(16) {
                let cb = 16usize.min(batch - c0);
                let x_off = x_ptr + (c0 * inn) as u64 * 2;
                let c_off = if c != 0 { c + (c0 * outn) as u64 * 2 } else { 0 };
                let cf_off = if cf != 0 { cf + (c0 * outn) as u64 * 4 } else { 0 };
                blaunch!(self, "gemm_mma_i8g128_k32_splitk_b", (ntm as u32, ns as u32, 1), (256, 1, 1), 0,
                    (p, data_ptr, grp_scale_ptr, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                blaunch!(self, "gemm_mma_splitk_reduce_b", (ntm as u32, 1, 1), (256, 1, 1), 0,
                    (c_off, p, 0u64, outn as i32, cb as i32, ns as i32, cf_off));
            }
            return;
        }
        if batch > 16 && batch <= 128 {
            for c0 in (0..batch).step_by(64) {
                let cb = 64usize.min(batch - c0);
                let x_off = x_ptr + (c0 * inn) as u64 * 2;
                let c_off = if c != 0 { c + (c0 * outn) as u64 * 2 } else { 0 };
                let cf_off = if cf != 0 { cf + (c0 * outn) as u64 * 4 } else { 0 };
                let kname = if cb <= 16 {
                    "gemm_mma_i8g128_k32_b"
                } else if cb <= 32 {
                    "gemm_mma_i8g128_k32_n32_b"
                } else {
                    "gemm_mma_i8g128_k32_n64_b"
                };
                blaunch!(self, kname, (ntm as u32, 1, 1), (256, 1, 1), 0,
                    (c_off, data_ptr, grp_scale_ptr, x_off, outn as i32, inn as i32, cb as i32, cf_off));
            }
        } else if batch <= 8 && outn >= 4096 && ntm % 2 == 0 && ntm >= device_sm_count() * 8 {
            blaunch!(self, "gemm_mma_i8g128_k32_t2_b", ((ntm / 2) as u32, 1, 1), (256, 1, 1), 0,
                (c, data_ptr, grp_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, cf));
        } else {
            let grid_y = batch.div_ceil(16) as u32;
            blaunch!(self, "gemm_mma_i8g128_k32_b", (ntm as u32, grid_y, 1), (256, 1, 1), 0,
                (c, data_ptr, grp_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, cf));
        }
    }

    /// Unified native OCP MXFP8 (`W::Mx8`: k32 E4M3 panels + `[M/16, K/32, 16]` UE8M0 scales) serving
    /// GEMM dispatcher (shared by BF16 `gemm_act` and FP32 `gemm_act_f32`). 0-ULP exact weights,
    /// high-SM fixed-order split-K (`gemm_fp8_nsplit`), and single-weight-read `_n32`/`_n64` kernels.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_gemm_mx8(
        &self,
        c: u64,
        data_ptr: u64,
        blk_scale_ptr: u64,
        x_ptr: u64,
        outn: usize,
        inn: usize,
        batch: usize,
        cf: u64,
    ) {
        // W8A16 SMEM-tiled OCP MXFP8 GEMMs for wide concurrent forest verify (`N = 33..=128`):
        // keeps 100% exact BF16 activations while cutting X L2 traffic 4x-8x vs 16-row/CTA.
        // Gated on `in_concurrent_decode` so solo verify, `--probe-binv`, and `--numerics bitwise`
        // stay 0-ULP bit-identical across all `N = 1..=128`.
        if self.in_concurrent_decode.load(std::sync::atomic::Ordering::Relaxed)
            && !crate::numerics::numerics_bitwise()
            && batch > 32
            && batch <= 128
            && outn % 32 == 0
            && inn % 32 == 0
        {
            if outn >= 16384 {
                if batch > 64 {
                    blaunch!(self, "gemm_mma_mx8_k32_tile128_b", (outn.div_ceil(128) as u32, 1, 1), (256, 1, 1), 37_248,
                        (c, data_ptr, blk_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, cf));
                } else {
                    blaunch!(self, "gemm_mma_mx8_k32_tile128x64_b", (outn.div_ceil(128) as u32, 1, 1), (256, 1, 1), 33_280,
                        (c, data_ptr, blk_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, cf));
                }
                return;
            }
            if outn >= 4096 {
                if batch > 64 {
                    blaunch!(self, "gemm_mma_mx8_k32_tile64x128_b", (outn.div_ceil(64) as u32, 1, 1), (256, 1, 1), 30_912,
                        (c, data_ptr, blk_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, cf));
                } else {
                    blaunch!(self, "gemm_mma_mx8_k32_tile64_b", (outn.div_ceil(64) as u32, 1, 1), (256, 1, 1), 24_832,
                        (c, data_ptr, blk_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, cf));
                }
                return;
            }
            let ntm32 = outn / 32;
            let ntn64 = batch.div_ceil(64);
            let base_ctas = ntm32 * ntn64;
            let nk32 = inn / 32;
            let sms = device_sm_count();
            // Split-K only when CTAs genuinely underfill the GPU (`base_ctas < sms`) AND K is deep
            // enough (`nk32 >= 32`, i.e. K >= 1024) to amortize the FP32 partial reduce (eliminates
            // 40 wasted reduce launches/step on `shared_down` K=512 and halves partial DRAM traffic).
            let ns = if sms > 48 && base_ctas < sms && nk32 >= 32 {
                let max_by_k = (nk32 / 8).min(8);
                let max_by_buf = self.splitk_partials.len() / (base_ctas * 2048).max(1);
                let cap = max_by_k.min(max_by_buf);
                sms.div_ceil(base_ctas).min(cap).max(1)
            } else {
                1
            };
            if ns >= 2 {
                let p = d(&self.splitk_partials);
                blaunch!(self, "gemm_mma_mx8_k32_tile32_splitk_b", (ntm32 as u32, ntn64 as u32, ns as u32), (256, 1, 1), 20_608,
                    (p, data_ptr, blk_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, ns as i32));
                blaunch!(self, "gemm_mma_mx8_tile32_splitk_reduce_b", (ntm32 as u32, ntn64 as u32, 1), (256, 1, 1), 0,
                    (c, p, outn as i32, batch as i32, ns as i32, cf));
            } else {
                blaunch!(self, "gemm_mma_mx8_k32_tile32_b", (ntm32 as u32, ntn64 as u32, 1), (256, 1, 1), 20_608,
                    (c, data_ptr, blk_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, cf));
            }
            return;
        }
        let ntm = outn / 16;
        let ns = gemm_i8g128_nsplit(outn, inn);
        if ns > 1 {
            let p = d(&self.splitk_partials);
            if batch > 64 && batch <= 128 && ntm * ns * 2048 <= self.splitk_partials.len() {
                blaunch!(self, "gemm_mma_mx8_k32_splitk_n128_b", (ntm as u32, ns as u32, 1), (256, 1, 1), 0,
                    (p, data_ptr, blk_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, ns as i32));
                blaunch!(self, "gemm_mma_splitk_reduce_n128_b", (ntm as u32, 8, 1), (256, 1, 1), 0,
                    (c, p, 0u64, outn as i32, batch as i32, ns as i32, cf));
                return;
            }
            if batch > 32 && ntm * ns * 1024 <= self.splitk_partials.len() {
                for c0 in (0..batch).step_by(64) {
                    let cb = 64usize.min(batch - c0);
                    let x_off = x_ptr + (c0 * inn) as u64 * 2;
                    let c_off = if c != 0 { c + (c0 * outn) as u64 * 2 } else { 0 };
                    let cf_off = if cf != 0 { cf + (c0 * outn) as u64 * 4 } else { 0 };
                    if cb > 32 {
                        blaunch!(self, "gemm_mma_mx8_k32_splitk_n64_b", (ntm as u32, ns as u32, 1), (256, 1, 1), 0,
                            (p, data_ptr, blk_scale_ptr, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                        blaunch!(self, "gemm_mma_splitk_reduce_n64_b", (ntm as u32, 4, 1), (256, 1, 1), 0,
                            (c_off, p, 0u64, outn as i32, cb as i32, ns as i32, cf_off));
                    } else if cb > 16 {
                        blaunch!(self, "gemm_mma_mx8_k32_splitk_n32_b", (ntm as u32, ns as u32, 1), (256, 1, 1), 0,
                            (p, data_ptr, blk_scale_ptr, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                        blaunch!(self, "gemm_mma_splitk_reduce_n32_b", (ntm as u32, 2, 1), (256, 1, 1), 0,
                            (c_off, p, 0u64, outn as i32, cb as i32, ns as i32, cf_off));
                    } else {
                        blaunch!(self, "gemm_mma_mx8_k32_splitk_b", (ntm as u32, ns as u32, 1), (256, 1, 1), 0,
                            (p, data_ptr, blk_scale_ptr, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                        blaunch!(self, "gemm_mma_splitk_reduce_b", (ntm as u32, 1, 1), (256, 1, 1), 0,
                            (c_off, p, 0u64, outn as i32, cb as i32, ns as i32, cf_off));
                    }
                }
                return;
            }
            if batch > 16 && ntm * ns * 512 <= self.splitk_partials.len() {
                for c0 in (0..batch).step_by(32) {
                    let cb = 32usize.min(batch - c0);
                    let x_off = x_ptr + (c0 * inn) as u64 * 2;
                    let c_off = if c != 0 { c + (c0 * outn) as u64 * 2 } else { 0 };
                    let cf_off = if cf != 0 { cf + (c0 * outn) as u64 * 4 } else { 0 };
                    if cb > 16 {
                        blaunch!(self, "gemm_mma_mx8_k32_splitk_n32_b", (ntm as u32, ns as u32, 1), (256, 1, 1), 0,
                            (p, data_ptr, blk_scale_ptr, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                        blaunch!(self, "gemm_mma_splitk_reduce_n32_b", (ntm as u32, 2, 1), (256, 1, 1), 0,
                            (c_off, p, 0u64, outn as i32, cb as i32, ns as i32, cf_off));
                    } else {
                        blaunch!(self, "gemm_mma_mx8_k32_splitk_b", (ntm as u32, ns as u32, 1), (256, 1, 1), 0,
                            (p, data_ptr, blk_scale_ptr, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                        blaunch!(self, "gemm_mma_splitk_reduce_b", (ntm as u32, 1, 1), (256, 1, 1), 0,
                            (c_off, p, 0u64, outn as i32, cb as i32, ns as i32, cf_off));
                    }
                }
                return;
            }
            for c0 in (0..batch).step_by(16) {
                let cb = 16usize.min(batch - c0);
                let x_off = x_ptr + (c0 * inn) as u64 * 2;
                let c_off = if c != 0 { c + (c0 * outn) as u64 * 2 } else { 0 };
                let cf_off = if cf != 0 { cf + (c0 * outn) as u64 * 4 } else { 0 };
                blaunch!(self, "gemm_mma_mx8_k32_splitk_b", (ntm as u32, ns as u32, 1), (256, 1, 1), 0,
                    (p, data_ptr, blk_scale_ptr, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                blaunch!(self, "gemm_mma_splitk_reduce_b", (ntm as u32, 1, 1), (256, 1, 1), 0,
                    (c_off, p, 0u64, outn as i32, cb as i32, ns as i32, cf_off));
            }
            return;
        }
        if batch > 16 && batch <= 128 {
            let kname = if batch <= 32 {
                "gemm_mma_mx8_k32_n32_b"
            } else if batch <= 64 {
                "gemm_mma_mx8_k32_n64_b"
            } else {
                "gemm_mma_mx8_k32_n128_b"
            };
            blaunch!(self, kname, (ntm as u32, 1, 1), (256, 1, 1), 0,
                (c, data_ptr, blk_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, cf));
        } else if batch <= 16 && outn >= 4096 && ntm % 2 == 0 && ntm >= device_sm_count() * 8 {
            blaunch!(self, "gemm_mma_mx8_k32_t2_b", ((ntm / 2) as u32, 1, 1), (256, 1, 1), 0,
                (c, data_ptr, blk_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, cf));
        } else {
            let grid_y = batch.div_ceil(16) as u32;
            blaunch!(self, "gemm_mma_mx8_k32_b", (ntm as u32, grid_y, 1), (256, 1, 1), 0,
                (c, data_ptr, blk_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, cf));
        }
    }

    /// Unified per-row `FP8` (`W::Fp8`) serving GEMM dispatcher (shared by BF16 `gemm_act` and
    /// FP32 `gemm_act_f32`). High-SM discrete Blackwell GPUs (`sms > 48`) run fixed-order split-K
    /// when `k32 && gemm_fp8_nsplit >= 2` (0.0000000 batch-invariant across N=1..=MAX_VERIFY).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_gemm_fp8(
        &self,
        c: u64,
        data_ptr: u64,
        row_scale_ptr: u64,
        k32: bool,
        x_ptr: u64,
        outn: usize,
        inn: usize,
        batch: usize,
        cf: u64,
    ) {
        // W8A16 SMEM-tiled per-row FP8 k32 GEMMs for wide concurrent forest verify (`N = 33..=128`):
        // exact BF16 activations, 4x-8x less X L2 traffic vs 16-row/CTA kernels.
        // Gated on `in_concurrent_decode` so solo verify, `--probe-binv`, and `--numerics bitwise`
        // stay 0-ULP bit-identical across all `N = 1..=128`.
        if k32
            && self.in_concurrent_decode.load(std::sync::atomic::Ordering::Relaxed)
            && !crate::numerics::numerics_bitwise()
            && batch > 32
            && batch <= 128
            && outn % 32 == 0
            && inn % 32 == 0
        {
            if outn >= 16384 {
                if batch > 64 {
                    blaunch!(self, "gemm_mma_fp8_k32_tile128_b", (outn.div_ceil(128) as u32, 1, 1), (256, 1, 1), 36_864,
                        (c, data_ptr, row_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, cf));
                } else {
                    blaunch!(self, "gemm_mma_fp8_k32_tile128x64_b", (outn.div_ceil(128) as u32, 1, 1), (256, 1, 1), 32_768,
                        (c, data_ptr, row_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, cf));
                }
                return;
            }
            if outn >= 4096 {
                if batch > 64 {
                    blaunch!(self, "gemm_mma_fp8_k32_tile64x128_b", (outn.div_ceil(64) as u32, 1, 1), (256, 1, 1), 30_720,
                        (c, data_ptr, row_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, cf));
                } else {
                    blaunch!(self, "gemm_mma_fp8_k32_tile64_b", (outn.div_ceil(64) as u32, 1, 1), (256, 1, 1), 24_576,
                        (c, data_ptr, row_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, cf));
                }
                return;
            }
            let ntm32 = outn / 32;
            let ntn64 = batch.div_ceil(64);
            let base_ctas = ntm32 * ntn64;
            let nk32 = inn / 32;
            let sms = device_sm_count();
            let ns = if sms > 48 && base_ctas < sms && nk32 >= 32 {
                let max_by_k = (nk32 / 8).min(8);
                let max_by_buf = self.splitk_partials.len() / (base_ctas * 2048).max(1);
                let cap = max_by_k.min(max_by_buf);
                sms.div_ceil(base_ctas).min(cap).max(1)
            } else {
                1
            };
            if ns >= 2 {
                let p = d(&self.splitk_partials);
                blaunch!(self, "gemm_mma_fp8_k32_tile32_splitk_b", (ntm32 as u32, ntn64 as u32, ns as u32), (256, 1, 1), 20_480,
                    (p, data_ptr, x_ptr, outn as i32, inn as i32, batch as i32, ns as i32));
                blaunch!(self, "gemm_mma_fp8_tile32_splitk_reduce_b", (ntm32 as u32, ntn64 as u32, 1), (256, 1, 1), 0,
                    (c, p, row_scale_ptr, outn as i32, batch as i32, ns as i32, cf));
            } else {
                blaunch!(self, "gemm_mma_fp8_k32_tile32_b", (ntm32 as u32, ntn64 as u32, 1), (256, 1, 1), 20_480,
                    (c, data_ptr, row_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, cf));
            }
            return;
        }
        let ntm = outn / 16;
        let ns = if k32 { gemm_fp8_nsplit(outn, inn) } else { 1 };
        if ns > 1 {
            let p = d(&self.splitk_partials);
            if batch > 64 && batch <= 128 && ntm * ns * 2048 <= self.splitk_partials.len() {
                blaunch!(self, "gemm_mma_fp8_k32_splitk_n128_b", (ntm as u32, ns as u32, 1), (256, 1, 1), 0,
                    (p, data_ptr, x_ptr, outn as i32, inn as i32, batch as i32, ns as i32));
                blaunch!(self, "gemm_mma_splitk_reduce_row_n128_b", (ntm as u32, 8, 1), (256, 1, 1), 0,
                    (c, p, row_scale_ptr, outn as i32, batch as i32, ns as i32, cf));
                return;
            }
            if batch > 32 && ntm * ns * 1024 <= self.splitk_partials.len() {
                for c0 in (0..batch).step_by(64) {
                    let cb = 64usize.min(batch - c0);
                    let x_off = x_ptr + (c0 * inn) as u64 * 2;
                    let c_off = if c != 0 { c + (c0 * outn) as u64 * 2 } else { 0 };
                    let cf_off = if cf != 0 { cf + (c0 * outn) as u64 * 4 } else { 0 };
                    if cb > 32 {
                        blaunch!(self, "gemm_mma_fp8_k32_splitk_n64_b", (ntm as u32, ns as u32, 1), (256, 1, 1), 0,
                            (p, data_ptr, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                        blaunch!(self, "gemm_mma_splitk_reduce_row_n64_b", (ntm as u32, 4, 1), (256, 1, 1), 0,
                            (c_off, p, row_scale_ptr, outn as i32, cb as i32, ns as i32, cf_off));
                    } else if cb > 16 {
                        blaunch!(self, "gemm_mma_fp8_k32_splitk_n32_b", (ntm as u32, ns as u32, 1), (256, 1, 1), 0,
                            (p, data_ptr, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                        blaunch!(self, "gemm_mma_splitk_reduce_row_n32_b", (ntm as u32, 2, 1), (256, 1, 1), 0,
                            (c_off, p, row_scale_ptr, outn as i32, cb as i32, ns as i32, cf_off));
                    } else {
                        blaunch!(self, "gemm_mma_fp8_k32_splitk_b", (ntm as u32, ns as u32, 1), (256, 1, 1), 0,
                            (p, data_ptr, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                        blaunch!(self, "gemm_mma_splitk_reduce_row_b", (ntm as u32, 1, 1), (256, 1, 1), 0,
                            (c_off, p, row_scale_ptr, outn as i32, cb as i32, ns as i32, cf_off));
                    }
                }
                return;
            }
            if batch > 16 && ntm * ns * 512 <= self.splitk_partials.len() {
                for c0 in (0..batch).step_by(32) {
                    let cb = 32usize.min(batch - c0);
                    let x_off = x_ptr + (c0 * inn) as u64 * 2;
                    let c_off = if c != 0 { c + (c0 * outn) as u64 * 2 } else { 0 };
                    let cf_off = if cf != 0 { cf + (c0 * outn) as u64 * 4 } else { 0 };
                    if cb > 16 {
                        blaunch!(self, "gemm_mma_fp8_k32_splitk_n32_b", (ntm as u32, ns as u32, 1), (256, 1, 1), 0,
                            (p, data_ptr, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                        blaunch!(self, "gemm_mma_splitk_reduce_row_n32_b", (ntm as u32, 2, 1), (256, 1, 1), 0,
                            (c_off, p, row_scale_ptr, outn as i32, cb as i32, ns as i32, cf_off));
                    } else {
                        blaunch!(self, "gemm_mma_fp8_k32_splitk_b", (ntm as u32, ns as u32, 1), (256, 1, 1), 0,
                            (p, data_ptr, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                        blaunch!(self, "gemm_mma_splitk_reduce_row_b", (ntm as u32, 1, 1), (256, 1, 1), 0,
                            (c_off, p, row_scale_ptr, outn as i32, cb as i32, ns as i32, cf_off));
                    }
                }
                return;
            }
            for c0 in (0..batch).step_by(16) {
                let cb = 16usize.min(batch - c0);
                let x_off = x_ptr + (c0 * inn) as u64 * 2;
                let c_off = if c != 0 { c + (c0 * outn) as u64 * 2 } else { 0 };
                let cf_off = if cf != 0 { cf + (c0 * outn) as u64 * 4 } else { 0 };
                blaunch!(self, "gemm_mma_fp8_k32_splitk_b", (ntm as u32, ns as u32, 1), (256, 1, 1), 0,
                    (p, data_ptr, x_off, outn as i32, inn as i32, cb as i32, ns as i32));
                blaunch!(self, "gemm_mma_splitk_reduce_row_b", (ntm as u32, 1, 1), (256, 1, 1), 0,
                    (c_off, p, row_scale_ptr, outn as i32, cb as i32, ns as i32, cf_off));
            }
            return;
        }
        if k32 && batch > 64 && batch <= 128 {
            blaunch!(self, "gemm_mma_fp8_k32_n128_b", (ntm as u32, 1, 1), (256, 1, 1), 0,
                (c, data_ptr, row_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, cf));
        } else if !k32 && batch > 64 && batch <= 128 {
            for c0 in (0..batch).step_by(64) {
                let cb = 64usize.min(batch - c0);
                let x_off = x_ptr + (c0 * inn) as u64 * 2;
                let c_off = if c != 0 { c + (c0 * outn) as u64 * 2 } else { 0 };
                let cf_off = if cf != 0 { cf + (c0 * outn) as u64 * 4 } else { 0 };
                let kname = if cb <= 16 {
                    "gemm_mma_fp8_b"
                } else if cb <= 32 {
                    "gemm_mma_fp8_n32_b"
                } else {
                    "gemm_mma_fp8_n64_b"
                };
                blaunch!(self, kname, (ntm as u32, 1, 1), (256, 1, 1), 0,
                    (c_off, data_ptr, row_scale_ptr, x_off, outn as i32, inn as i32, cb as i32, cf_off));
            }
        } else if batch > 16 && batch <= 64 {
            let kname = match (k32, batch <= 32) {
                (true,  true)  => "gemm_mma_fp8_k32_n32_b",
                (true,  false) => "gemm_mma_fp8_k32_n64_b",
                (false, true)  => "gemm_mma_fp8_n32_b",
                (false, false) => "gemm_mma_fp8_n64_b",
            };
            blaunch!(self, kname, (ntm as u32, 1, 1), (256, 1, 1), 0,
                (c, data_ptr, row_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, cf));
        } else if batch <= 8 && outn >= 4096 && ntm % 2 == 0 && ntm >= device_sm_count() * 8 {
            let kname = if k32 { "gemm_mma_fp8_k32_t2_b" } else { "gemm_mma_fp8_t2_b" };
            blaunch!(self, kname, ((ntm / 2) as u32, 1, 1), (256, 1, 1), 0,
                (c, data_ptr, row_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, cf));
        } else {
            let kname = if k32 { "gemm_mma_fp8_k32_b" } else { "gemm_mma_fp8_b" };
            let grid_y = batch.div_ceil(16) as u32;
            blaunch!(self, kname, (ntm as u32, grid_y, 1), (256, 1, 1), 0,
                (c, data_ptr, row_scale_ptr, x_ptr, outn as i32, inn as i32, batch as i32, cf));
        }
    }

    /// The single dispatcher every big matmul funnels through.
    ///
    /// For QUANTIZED weights every decode width (1..=MAX_VERIFY) runs the SAME fixed-shape tensor-core
    /// kernel with N padded to 16: it is bound by the packed-weight bytes, which do not change with N,
    /// so verify costs what decode costs and speculation finally pays. Above 16 — i.e. prefill —
    /// weights are read once per many tokens, bandwidth stops being the constraint, and it is cheaper
    /// to dequantize once into scratch and let cuBLAS's tensor cores do the work.
    pub(super) fn gemm_act(&self, w: &W, x: &B, out: &mut B, inn: usize, outn: usize, batch: usize) {
        // Per-weight activation rotation (MR-GPTQ Hadamard16 or Q2 Hadamard1024); x itself stays untouched.
        let _rot_guard;
        let x: &B = match self.rot_x_for(w, x, inn, batch) {
            Some(g) => { _rot_guard = g; &*_rot_guard }
            None => x,
        };
        self.gemm_act_inner(w, x, out, inn, outn, batch);
    }

    /// Run two sibling projections reading the exact same input activation, rotating `x` once via
    /// H1024 when both weights require Hadamard1024 rotation.
    pub(super) fn gemm_act_pair(
        &self, w1: &W, out1: &mut B, outn1: usize,
        w2: &W, out2: &mut B, outn2: usize,
        x: &B, inn: usize, batch: usize,
    ) {
        if self.is_h1024_rotated(w1) && self.is_h1024_rotated(w2) {
            let rot_guard = self.rot_x_h1024(x, inn, batch);
            self.gemm_act_inner(w1, &*rot_guard, out1, inn, outn1, batch);
            self.gemm_act_inner(w2, &*rot_guard, out2, inn, outn2, batch);
            return;
        }
        self.gemm_act(w1, x, out1, inn, outn1, batch);
        self.gemm_act(w2, x, out2, inn, outn2, batch);
    }

    fn gemm_act_inner(&self, w: &W, x: &B, out: &mut B, inn: usize, outn: usize, batch: usize) {
        // BF16 batch-invariance boundary: gemm_binv_b at EVERY verify width. The old cutoff
        // (batch <= 2) silently fell to cuBLAS at widths 3..MAX_VERIFY — cuBLAS picks a different
        // kernel per (M,N,K), so col-0 of a wide verify diverged from decode (probe-binv: bf16
        // lm_head first divergent N = 3, xor 0x8070). Latent until now because every resident
        // artifact quantizes its head; Qwen official FP8 keeps lm_head + in_proj_b/a bf16, so
        // MTP verify ran non-invariant logits. Above MAX_VERIFY (prefill) invariance is not
        // contractual and cuBLAS wins — that boundary is unchanged.
        const BINV_BATCH: usize = MAX_VERIFY;
        // P10 batch-invariance fix pinned: the binv kernel owns EVERY verify width, not
        // just N<=2. Const-asserted so a future merge cannot silently revert it (TRAP 5).
        const _: () = assert!(BINV_BATCH == MAX_VERIFY, "BINV_BATCH must stay MAX_VERIFY (P10 binv fix)");

        // Explicit EXPERIMENTAL narrow W4A4 fork. --w4a4-verify selects groups for both N=1
        // and N<=MAX_VERIFY, but the full lossless gate still fails (other batched operations
        // amplify A4 rounding). Production leaves it unset. --w4a4-lmhead-narrow remains the
        // historical head-only A/B.
        if let (Some(w4), W::Nvfp4 { qweight, m, k, .. }) = (&self.w4a4, w) {
            let ptr = *qweight.device_ptr() as u64;
            if batch <= MAX_VERIFY && w4.narrow_on(ptr) && *k == inn && *m == outn && inn % 64 == 0
                && x.len() >= batch * inn && out.len() >= batch * outn {
                self.w4a4_dense(w4, w, x, out, inn, outn, batch, w4.xgs(ptr));
                return;
            }
        }

        match w {
            W::Nvfp4 { qweight, scales, gs, .. } if batch <= MAX_VERIFY => {
                // MXFP4-native mode (--mxfp4=on): quantize X to E2M1 + UE4M3 scales, then the
                // sm_121a OMMA GEMV. Batch-invariance within the mode is by construction (N
                // padded to 8, fixed k-visit + fixed-order cross-warp reduce, no atomics).
                // Sensitive-tensor allowlist (design §8.1): allowlisted ptrs run the bf16 chain.
                if let Some(st) = &self.mxfp4 {
                    let ptr = *qweight.device_ptr() as u64;
                    if !st.allow_bf16.read().unwrap().contains(&ptr) {
                        let chunk = crate::mxfp4::MXFP4_GROUPS * 8;
                        for c0 in (0..batch).step_by(chunk) {
                            let cb = chunk.min(batch - c0);
                            self.launch_gemm_mxfp4(
                                d(out) + (c0 * outn) as u64 * 2,
                                qweight, scales, gs,
                                d(x) + (c0 * inn) as u64 * 2,
                                outn, inn, cb, st,
                            );
                        }
                        crate::dispatch_assert::record(crate::dispatch_assert::FMT_MXFP4, batch,
                            crate::dispatch_assert::ARM_MXFP4_NATIVE, MAX_VERIFY, "gemm_act/mxfp4");
                        return;
                    }
                }
                self.launch_gemm_fp4(d(out), *qweight.device_ptr() as u64, *scales.device_ptr() as u64,
                                     d(gs), d(x), outn, inn, batch, 0);
                crate::dispatch_assert::record(crate::dispatch_assert::FMT_NVFP4, batch,
                    crate::dispatch_assert::ARM_MMA, MAX_VERIFY, "gemm_act/nvfp4");
                return;
            }
            W::Fp8 { data, row_scale, k32, .. } if batch <= MAX_VERIFY => {
                self.launch_gemm_fp8(
                    d(out), *data.device_ptr() as u64, d(row_scale), *k32, d(x),
                    outn, inn, batch, 0u64,
                );
                crate::dispatch_assert::record(crate::dispatch_assert::FMT_FP8, batch,
                    crate::dispatch_assert::ARM_MMA, MAX_VERIFY, "gemm_act/fp8");
                return;
            }
            W::Fp8Blk { data, blk_scale, .. } if batch <= MAX_VERIFY => {
                // Qwen block-128 FP8: fixed-order per-128-K spans folded ×scale_inv inside the
                // kernel — same N-independent column arithmetic contract as gemm_mma_fp8_b.
                let grid_y = batch.div_ceil(16) as u32;
                blaunch!(self, "gemm_mma_fp8_blk_b", ((outn / 16) as u32, grid_y, 1), (256,1,1), 0,
                    (d(out), *data.device_ptr() as u64, d(blk_scale),
                     d(x), outn as i32, inn as i32, batch as i32, 0u64));
                crate::dispatch_assert::record(crate::dispatch_assert::FMT_FP8_BLK, batch,
                    crate::dispatch_assert::ARM_MMA, MAX_VERIFY, "gemm_act/fp8blk");
                return;
            }
            W::Bf12 { buf, esc_off, esc_kv, e_base, ntiles, .. } if batch <= MAX_VERIFY => {
                // Lossless bf12 B32-native GEMM: exact 0-ULP weights, 0.0000000 batch-invariant
                // across N=1..=MAX_VERIFY, -25.0% DRAM bandwidth vs BF16.
                self.launch_gemm_bf12(
                    d(out),
                    *buf.device_ptr() as u64,
                    *esc_off.device_ptr() as u64,
                    *esc_kv.device_ptr() as u64,
                    *e_base,
                    d(x),
                    outn,
                    inn,
                    batch,
                    *ntiles,
                    false,
                );
                crate::dispatch_assert::record(crate::dispatch_assert::FMT_BF16, batch,
                    crate::dispatch_assert::ARM_BF16_BINV, MAX_VERIFY, "gemm_act/bf12");
                return;
            }
            W::Int8Grp { data, grp_scale, k32: true, .. } if batch <= MAX_VERIFY => {
                self.launch_gemm_i8g128(
                    d(out), *data.device_ptr() as u64, d(grp_scale), d(x),
                    outn, inn, batch, 0u64,
                );
                crate::dispatch_assert::record(crate::dispatch_assert::FMT_FP8, batch,
                    crate::dispatch_assert::ARM_MMA, MAX_VERIFY, "gemm_act/i8g128");
                return;
            }
            W::Mx8 { data, blk_scale, .. } if batch <= MAX_VERIFY => {
                self.launch_gemm_mx8(
                    d(out), *data.device_ptr() as u64, *blk_scale.device_ptr() as u64, d(x),
                    outn, inn, batch, 0u64,
                );
                crate::dispatch_assert::record(crate::dispatch_assert::FMT_FP8, batch,
                    crate::dispatch_assert::ARM_MMA, MAX_VERIFY, "gemm_act/mx8");
                return;
            }
            W::Q2 { codes, scales, .. } if batch <= MAX_VERIFY => {
                self.launch_gemm_q2(d(out), *codes.device_ptr() as u64, *scales.device_ptr() as u64,
                                    d(x), outn, inn, batch, 0);
                crate::dispatch_assert::record(crate::dispatch_assert::FMT_Q2, batch,
                    crate::dispatch_assert::ARM_MMA, MAX_VERIFY, "gemm_act/q2");
                return;
            }
            W::Nvfp4 { .. } | W::Fp8 { .. } | W::Fp8Blk { .. } | W::Bf12 { .. } | W::Int8Grp { .. } | W::Mx8 { .. } | W::Q2 { .. } => {
                // F8 diagnostic (--trace-wide): a quantized GEMM reached the PREFILL branch.
                // Prints shape+caller for the first calls — catches any decode/verify-width leak.
                static WIDE_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                if crate::opts::var(crate::opt!("trace-wide")).is_ok() {
                    use std::sync::atomic::Ordering::Relaxed;
                    let c = WIDE_N.fetch_add(1, Relaxed);
                    if c < 5 || c % 200 == 0 {
                        let bt = std::backtrace::Backtrace::force_capture();
                        let frames: Vec<String> = format!("{bt}").lines()
                            .filter(|l| l.contains("gb10_inference")).map(|l| l.trim().to_string())
                            .take(6).collect();
                        eprintln!("[wide #{c}] outn={outn} inn={inn} batch={batch}\n   {}",
                                  frames.join("\n   "));
                    }
                }
                let dfmt = match w {
                    W::Nvfp4 { .. } => crate::dispatch_assert::FMT_NVFP4,
                    W::Fp8 { .. } | W::Int8Grp { .. } | W::Mx8 { .. } => crate::dispatch_assert::FMT_FP8,
                    W::Bf12 { .. } => crate::dispatch_assert::FMT_BF16,
                    W::Q2 { .. } => crate::dispatch_assert::FMT_Q2,
                    _ => crate::dispatch_assert::FMT_FP8_BLK,
                };
                crate::dispatch_assert::record(dfmt, batch,
                    crate::dispatch_assert::ARM_PREFILL, MAX_VERIFY, "gemm_act/prefill");
                self.gemm_quant_prefill(w, x, out, inn, outn, batch);
                return;
            }
            W::Nvfp4Raw { .. } => unreachable!("Nvfp4Raw is MoE-experts-only, not for gemm_act"),
            W::Bf16(b) => { self.gptq_tap_gemm(d(b), d(x), inn, batch); }
        }
        let w = match w { W::Bf16(b) => b, _ => unreachable!() };

        if batch <= BINV_BATCH {
            let use_tc_bf16 = self.in_concurrent_decode.load(std::sync::atomic::Ordering::Relaxed)
                && batch >= 8
                && inn % 16 == 0
                && !crate::numerics::numerics_bitwise();
            if use_tc_bf16 {
                blaunch!(self, "gemm_bf16_mma_det_b", (outn.div_ceil(16) as u32, batch.div_ceil(16) as u32, 1), (256, 1, 1), 0,
                    (d(out), d(w), d(x), outn as i32, inn as i32, batch as i32));
            } else if outn >= 1 && inn % 8 == 0 {
                blaunch!(self, "gemm_bf16_vec_b", (outn.div_ceil(4) as u32, batch.div_ceil(16) as u32, 1), (128,1,1), 0,
                    (d(out), d(w), d(x), outn as i32, inn as i32, batch as i32));
            } else if inn % 16 == 0 {
                blaunch!(self, "gemm_bf16_mma_det_b", (outn.div_ceil(16) as u32, batch.div_ceil(16) as u32, 1), (256,1,1), 0,
                    (d(out), d(w), d(x), outn as i32, inn as i32, batch as i32));
            } else {
                for c0 in (0..batch).step_by(16) {
                    let cb = 16usize.min(batch - c0);
                    let smem = (cb * 256 * 4) as u32;
                    blaunch!(self, "gemm_binv_b", (outn as u32,1,1), (256,1,1), smem,
                        (d(out) + (c0 * outn) as u64 * 2, d(w),
                         d(x) + (c0 * inn) as u64 * 2, outn as i32, inn as i32, cb as i32));
                }
            }
            crate::dispatch_assert::record(crate::dispatch_assert::FMT_BF16, batch,
                crate::dispatch_assert::ARM_BF16_BINV, MAX_VERIFY, "gemm_act/bf16-binv");
            return;
        }
        // Phase-8 (F9 root cause): wide bf16 GEMMs run deterministic Tensor-Core BF16 MMA
        // (`gemm_bf16_mma_det_b`, 1 launch for arbitrary batch) or per-16-col `gemm_binv_b`
        // fallback when K % 16 != 0. Address-invariant, rank-invariant across TP=1..8, and
        // 0.000000e0 batch-invariant with decode/verify. --prefill-bf16-binv=0 restores cuBLASLt.
        // Phase P0: default wide bf16 GEMMs (`batch > BINV_BATCH`) to cuBLASLt Tensor Cores
        // (10-15x faster than the 16x16 deterministic MMA kernel); `--prefill-bf16-binv=1` opts in.
        if crate::opts::var(crate::opt!("prefill-bf16-binv")).map_or(false, |v| v != "0") {
            static SLICE_MARK: std::sync::Once = std::sync::Once::new();
            SLICE_MARK.call_once(|| eprintln!("[bf16-slice] deterministic BF16 MMA (gemm_bf16_mma_det_b) ENGAGED for wide bf16 GEMMs (batch>{BINV_BATCH})"));
            if inn % 16 == 0 {
                blaunch!(self, "gemm_bf16_mma_det_b", (outn.div_ceil(16) as u32, batch.div_ceil(16) as u32, 1), (256,1,1), 0,
                    (d(out), d(w), d(x), outn as i32, inn as i32, batch as i32));
            } else {
                for c0 in (0..batch).step_by(16) {
                    let cb = 16usize.min(batch - c0);
                    let smem = (cb * 256 * 4) as u32;
                    blaunch!(self, "gemm_binv_b", (outn as u32,1,1), (256,1,1), smem,
                        (d(out) + (c0 * outn) as u64 * 2, d(w),
                         d(x) + (c0 * inn) as u64 * 2, outn as i32, inn as i32, cb as i32));
                }
            }
            crate::dispatch_assert::record(crate::dispatch_assert::FMT_BF16, batch,
                crate::dispatch_assert::ARM_BF16_SLICE, MAX_VERIFY, "gemm_act/bf16-slice");
            return;
        }
        if crate::numerics::numerics_bitwise() {
            use cudarc::cublaslt::sys as ltsys;
            crate::numerics::cublaslt_gemm_canonical(
                self.stream.stream,
                OP::CUBLAS_OP_T, OP::CUBLAS_OP_N,
                outn as i32, batch as i32, inn as i32,
                1.0,
                d(w), ltsys::cudaDataType_t::CUDA_R_16BF, inn as i64, 0,
                d(x), ltsys::cudaDataType_t::CUDA_R_16BF, inn as i64, 0,
                0.0,
                d(out), ltsys::cudaDataType_t::CUDA_R_16BF, outn as i64, 0,
                1,
                ltsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            ).expect("canonical gemm bf16 act");
            return;
        }
        let cfg = GemmConfig::<half::bf16> {
            transa: OP::CUBLAS_OP_T, transb: OP::CUBLAS_OP_N,
            m: outn as i32, n: batch as i32, k: inn as i32,
            alpha: half::bf16::from_f32(1.0), lda: inn as i32,
            ldb: inn as i32, beta: half::bf16::from_f32(0.0), ldc: outn as i32,
        };
        unsafe { self.blas.gemm(cfg, w, x, out).expect("gemm bf16 act"); }
    }

    /// E9: `gemm_act` for the FIRST consumer GEMM of a TP barrier — the attention/GDN input
    /// projections, which read the barrier-reduced hidden but whose weights do not depend on it.
    /// Only the NVFP4 serving path (batch <= MAX_VERIFY, mxfp4 off) carries the programmatic
    /// launch + `pdl=1` preamble; every other format/branch falls back to the plain `gemm_act`
    /// (byte-identical — the overlap is an fp4-serving optimization, and `launch_gemm_fp4_pdl`
    /// itself falls back when E9 is off).
    pub(super) fn gemm_act_pdl(&self, w: &W, x: &B, out: &mut B, inn: usize, outn: usize, batch: usize) {
        if let W::Nvfp4 { qweight, scales, gs, .. } = w {
            if batch <= MAX_VERIFY && self.mxfp4.is_none() {
                let _rot_guard;
                let x: &B = match self.rot_x_for(w, x, inn, batch) {
                    Some(g) => { _rot_guard = g; &*_rot_guard }
                    None => x,
                };
                self.launch_gemm_fp4_pdl(d(out), *qweight.device_ptr() as u64, *scales.device_ptr() as u64,
                                         d(gs), d(x), outn, inn, batch, 0);
                return;
            }
        }
        self.gemm_act(w, x, out, inn, outn, batch);
    }

    /// Batch-invariant bf16 matmul at EVERY serving width: forces `gemm_binv_b` (strided-k +
    /// fixed tree-reduce, N-independent column arithmetic — the same kernel decode uses) instead
    /// of `gemm_act`'s batch>2 cuBLAS arm. cuBLAS picks a different kernel per shape, so a
    /// depth≥3 verify computed ulp-different logits than a decode — which flipped top-8 expert
    /// selections on near-ties and silently broke MoE-MTP losslessness (found 2026-07-20 on the
    /// 122B: single-node d4 MISMATCH at token 25). Quantized weights already route to the
    /// batch-invariant mma kernels via `gemm_act`, so delegate there; only bf16 needs the force.
    /// Used by the MoE router and shared_gate — the bf16 tensors on the decode/verify path.
    pub(super) fn gemm_act_binv(&self, w: &W, x: &B, out: &mut B, inn: usize, outn: usize, batch: usize) {
        let w = match w {
            W::Bf16(b) if batch <= MAX_VERIFY => b,
            // prefill (batch > MAX_VERIFY) is outside the invariance contract — cuBLAS is fine
            // there; quantized weights are already batch-invariant via the mma path.
            _ => { self.gemm_act(w, x, out, inn, outn, batch); return; }
        };
        let use_tc_bf16 = self.in_concurrent_decode.load(std::sync::atomic::Ordering::Relaxed)
            && batch >= 8
            && inn % 16 == 0
            && !crate::numerics::numerics_bitwise();
        if use_tc_bf16 {
            blaunch!(self, "gemm_bf16_mma_det_b", (outn.div_ceil(16) as u32, batch.div_ceil(16) as u32, 1), (256, 1, 1), 0,
                (d(out), d(w), d(x), outn as i32, inn as i32, batch as i32));
        } else if is_discrete_blackwell_gpu()
            && outn >= 32 && outn <= 512 && inn >= 1024 && inn % 8 == 0
        {
            blaunch!(self, "gemm_bf16_vec_hi_b", (outn as u32, batch.div_ceil(8) as u32, 1), (256, 1, 1), 0,
                (d(out), d(w), d(x), outn as i32, inn as i32, batch as i32));
        } else if outn >= 1 && inn % 8 == 0 {
            blaunch!(self, "gemm_bf16_vec_b", (outn.div_ceil(4) as u32, batch.div_ceil(16) as u32, 1), (128,1,1), 0,
                (d(out), d(w), d(x), outn as i32, inn as i32, batch as i32));
        } else if inn % 16 == 0 {
            blaunch!(self, "gemm_bf16_mma_det_b", (outn.div_ceil(16) as u32, batch.div_ceil(16) as u32, 1), (256,1,1), 0,
                (d(out), d(w), d(x), outn as i32, inn as i32, batch as i32));
        } else {
            for c0 in (0..batch).step_by(16) {
                let cb = 16usize.min(batch - c0);
                let smem = (cb * 256 * 4) as u32;
                blaunch!(self, "gemm_binv_b", (outn as u32,1,1), (256,1,1), smem,
                    (d(out) + (c0 * outn) as u64 * 2, d(w),
                     d(x) + (c0 * inn) as u64 * 2, outn as i32, inn as i32, cb as i32));
            }
        }
    }
}

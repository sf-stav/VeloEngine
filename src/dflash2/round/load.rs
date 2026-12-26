//! `Df2Round` construction: weights, scratch and RoPE tables for the plain, pinned and tensor-parallel loaders.
//! Siblings: `state.rs` / `inject.rs` / `draft.rs` operate on the loaded round; `mod.rs` has the map.

use super::*;

impl Df2Round {
    /// Load the DFlash2 artifact + upload (per-tensor bf16, norms f32 w−1 — the S3F layout
    /// freeze) + allocate the ring KV + scratch. `head`/`embed` are the TRUNK's borrowed
    /// tensors in either supported dtype (`GpuModel::df2_borrow`). The pre-P2 replicated load
    /// (single-box probes and every non-sharded path).
    pub fn load(dir: &str, head: Option<BorrowedW>, embed: Option<BorrowedW>, max_c: usize)
        -> Result<Self> {
        Self::load_tp(dir, head, embed, max_c, None)
    }

    /// S9F+ (2026-08-29): load with an explicit artifact sha256 pin override.
    /// `None` = the published REAL_SHA256; `Some("off")` = no sha check (inventory/shape/
    /// dtype guard still runs); `Some(hex)` = pin to that hash. Used by the serve path so a
    /// retrained selector artifact (new sha) loads without weakening the default.
    pub fn load_pinned(dir: &str, head: Option<BorrowedW>, embed: Option<BorrowedW>, max_c: usize,
                       sha_pin: Option<&str>) -> Result<Self> {
        Self::load_tp_pinned(dir, head, embed, max_c, None, sha_pin)
    }

    /// P2 — the TP load: `load` plus an all-reduce context (`GpuModel::df2_ar_ctx`, Some only
    /// at world > 2 with `--df2-round-shard on`). When `ar` is Some the BIG per-layer weights
    /// are sliced at load (the proven trunk shard-at-load pattern) and the round carries two
    /// all-reduce sites per layer:
    ///
    /// * q/k/v_proj — HEAD-split rows (q: NUM_HEADS/world heads; k/v: NUM_KV_HEADS/world kv
    ///   heads; GQA's 4:1 ratio is preserved locally). Full-K on the replicated x_conv.
    /// * gate/up_proj — row bands (INTER/world rows), full-K on the replicated normed2.
    /// * o_proj/down_proj — K-split column bands: the rank computes a [5120×B] PARTIAL of the
    ///   true output over its input slice; the all-reduce lands the full sum.
    /// * Everything else (fc, norms, conv kp/base, head/embed borrow, selector) stays
    ///   REPLICATED: the conv coefficients are channel-group-local and the projections after
    ///   them need the full hidden — splitting them would force K-split qkv and extra
    ///   all-reduces for ~0.1 ms/layer of reads; the head must see full-dim inputs (the S9F
    ///   garbage-drafts hazard dies by construction).
    ///
    /// The ring KV shrinks to the rank's kv-heads (`[NUM_KV_HEADS/world, RING_STRIDE, hd]` —
    /// compile-time 2056×128 rows, ctx-free by construction post-S10R). Scratch buffers keep
    /// their FULL sizes (the local slices are prefixes — stale tails are never read by any
    /// consumer, same discipline as `upload_chunk`'s m-padding).
    pub fn load_tp(dir: &str, head: Option<BorrowedW>, embed: Option<BorrowedW>, max_c: usize,
                   ar: Option<Df2ArCtx>) -> Result<Self> {
        Self::load_tp_pinned(dir, head, embed, max_c, ar, None)
    }

    /// `load_tp` with an explicit artifact sha256 pin override (see `load_pinned`).
    pub fn load_tp_pinned(dir: &str, head: Option<BorrowedW>, embed: Option<BorrowedW>, max_c: usize,
                          ar: Option<Df2ArCtx>, sha_pin: Option<&str>) -> Result<Self> {
        Self::load_tp_pinned_v(dir, head, embed, max_c, ar, sha_pin, None)
    }

    /// Wave 2: `load_tp_pinned` with optional vocab-parallel borrowed trunk `lm_head` (`Df2VocabTp`).
    pub fn load_tp_pinned_v(dir: &str, head: Option<BorrowedW>, embed: Option<BorrowedW>, max_c: usize,
                            ar: Option<Df2ArCtx>, sha_pin: Option<&str>,
                            vocab_tp: Option<Df2VocabTp>) -> Result<Self> {
        // DFLASH2-GEN: install the artifact geometry (from its config.json) BEFORE anything is
        // sized, then pin it — after this point the process cannot silently re-shape the round.
        crate::dflash2::geom::install_geom_from_dir(dir)?;
        crate::dflash2::geom::pin_geom();
        let pin: Option<&str> = match sha_pin {
            Some("off") => None,
            Some(hex) => Some(hex),
            None => Some(crate::dflash2::REAL_SHA256),
        };
        // PLAN/25 §1a: a baked (NVFP4/FP8 weight-only) artifact loads through the quantized sidecar;
        // the BF16 original keeps its exact loader. PLAN/ROUND_SHARD_W2_WORKDOC.md §3 lifts the old
        // "packed-tile sharding not supported yet" refusal: the sharded branch now slices the PACKED
        // sidecar (load.rs `slice_rows`/`slice_k`) and uploads per-rank through the same
        // `upload_nvfp4`/`upload_fp8` path. The flag stays the gate; a *geometry* that cannot be
        // sharded still refuses loudly below (never a silent redundant round).
        let baked = crate::dflash2::load::is_baked(dir);
        let (art_weights, quant): (crate::dflash2::oracle::Dflash2Weights,
                                   Option<Vec<crate::dflash2::load::QuantTensor>>) = if baked {
            let (a, q) = crate::dflash2::load::load_quantized(dir)?;
            // The BF16 artifact's default pin is the source checkpoint's sha — the baked config
            // carries the same value under df2_quant_source_sha256; honor a requested pin vs it.
            if let Some(p) = pin {
                if p != "off" {
                    // Multi-pin rule (12528992): a published, owner-validated artifact must never
                    // be orphaned by re-pinning. A pin that names a KNOWN published hash accepts
                    // any KNOWN source stamp; an exotic explicit pin stays strict.
                    let pin_known = crate::dflash2::KNOWN_SHA256.iter().any(|k| p.eq_ignore_ascii_case(k));
                    let src_known = crate::dflash2::KNOWN_SHA256.iter().any(|k| q.source_sha256.eq_ignore_ascii_case(k));
                    let ok = q.source_sha256.eq_ignore_ascii_case(p) || (pin_known && src_known);
                    anyhow::ensure!(ok,
                        "baked artifact source sha {} != pin {p} (accepted: KNOWN_SHA256 when the pin is a published hash)", q.source_sha256);
                }
            }
            (a.weights, Some(q.tensors))
        } else {
            let a = crate::dflash2::load::load(dir, pin)?;
            (a.weights, None)
        };
        let w = &art_weights;
        let cfg = crate::dflash2::oracle::Dflash2Config::default();
        let max_pos = max_c + block() + 1;

        // Resolve the shard geometry ONCE (supports ALL Velo-Fabric worlds {2, 3, 4, 6, 8} via
        // KV-head replication + uneven Q-per-KV + 128-aligned MLP intermediate spans).
        let (sharded, shard_rank, world, q0_l, nq_l, kv0_l, nkv_l, ni0_l, ni_l) = match &ar {
            Some(a) => {
                let world = a.world as usize;
                let sr = a.rank as usize;
                anyhow::ensure!(world > 1, "df2 round shard: world {} <= 1", world);
                anyhow::ensure!((0..world).contains(&sr),
                    "df2 round shard: rank {} out of range for world {world}", a.rank);
                let ((q0, nq), (kv0, nkv)) = df2_attn_span(num_heads(), num_kv_heads(), sr, world)
                    .ok_or_else(|| anyhow::anyhow!(
                        "df2 round shard: world {world} cannot partition attn heads {}/{}",
                        num_heads(), num_kv_heads()))?;
                let (ni0, ni) = df2_inter_span(inter(), sr, world)
                    .ok_or_else(|| anyhow::anyhow!(
                        "df2 round shard: world {world} cannot partition inter {}", inter()))?;
                (true, sr, world, q0, nq, kv0, nkv, ni0, ni)
            }
            None => (false, 0, 1, 0, num_heads(), 0, num_kv_heads(), 0, inter()),
        };

        let dev = CudaDevice::new(crate::tp::cuda_device_ordinal()).context("CudaDevice")?;
        let stream = fork_blocking_stream(&dev);

        let bptx = Ptx::from_src(crate::ptx_embed::GPU_BATCH);
        let mut bfnames = ["rmsnorm_b", "rmsnorm_perhead_b", "rope_b", "gather_rope_b",
            "write_kv_b", "add_residual_b", "silu_mul_b", "kernel_build_id",
            "gemm_mma_fp4_b", "gemm_mma_fp4_n32_b", "gemm_mma_fp4_n64_b", "gemm_mma_fp4_n128_b",
            "gemm_mma_fp4_tile128_b", "gemm_mma_fp4_tile128x64_b", "gemm_mma_fp4_tile64x128_b",
            "gemm_mma_fp4_tile64_b", "gemm_mma_fp4_tile32_b",
            "gemm_mma_fp4_tile32_splitk_b", "gemm_mma_fp4_tile32_splitk_reduce_b",
            "gemm_mma_fp4_splitk_b", "gemm_mma_fp4_splitk_n32_b", "gemm_mma_fp4_splitk_n64_b", "gemm_mma_fp4_splitk_n128_b",
            "gemm_mma_splitk_reduce_b", "gemm_mma_splitk_reduce_n32_b", "gemm_mma_splitk_reduce_n64_b", "gemm_mma_splitk_reduce_n128_b",
            "gemm_mma_fp8_b", "gemm_mma_mx8_k32_b", "embed_gather_fp4_tiled_b", "dequant_fp4_tiled_b",
            "embed_gather_b", "gemm_binv_b", "gemm_bf16_mma_det_b", "gemm_bf16_vec_b",
            "draft_lm_head_2bit_screen_b", "draft_lm_head_2bit_screen_n32_b", "draft_lm_head_2bit_screen_n64_b",
            "draft_shortlist_512_b", "draft_rescore_nvfp4_b", "draft_rescore_bf12_b",
            "draft_rescore_fp8_b", "draft_rescore_mx8_b", "draft_rescore_bf16_b", "draft_shortlist_topk_b",
            "hidraft_commit_page_scores_b", "df2_archive_kv_fp8_b",
            "df2_hidraft_select_pages_b", "df2_hidraft_pack_ring_b",
            "dma_bypass_scatter_b", "dma_bypass_gather_b"].to_vec();
        // P2: the all-reduce handshake kernels live in gpu_batch.cu (the trunk AR path's module);
        // f32tobf16 lives in gpu_kernels.cu — it joins kfnames below (a name from the wrong
        // module is a load-time CUDA_ERROR_NOT_FOUND, caught live at the first SHARD=on boot).
        if ar.is_some() {
            bfnames.extend(["tp_gate_copy_signal", "tp_wait_add", "tp_wait_add_g",
                "tp_wait_add_4way"]);
        }
        // bf16tof32 lives in gpu_kernels.cu (next to the df2 kernels).
        dev.load_ptx(bptx, "gpu_batch", &bfnames)?;
        crate::gpu::GpuModel::assert_kernel_build_id(&dev, "gpu_batch")?;
        let kptx = Ptx::from_src(crate::ptx_embed::GPU_KERNELS);
        // S5F adds gemm_tiled_b (the S3F large-M ctx GEMM) for the prompt-prime path
        // (prime_window runs fc + per-layer k/v at M = the whole prefill window).
        let kfnames = ["gemm_dsp_b_m8_r4", "gemm_tiled_b", "gqa_attn_band_b", "gqa_attn_band_ring_b",
            "top16_b", "top16_pack_local_b", "df2_merge_top16_b",
            "top64_b", "top64_pack_local_b", "df2_pack_local_topk_b", "df2_merge_top64_b", "df2_shortlist_remap_ids_b",
            "df2_sel_walk_b", "df2_sel_walk_sample_b",
            "df2_sel_walk64_b", "df2_sel_walk64_sample_b",
            "df2_sel_walk64_cpa_b", "df2_sel_walk64_cpa_sample_b",
            "df2_rec_gi_proj_b",
            "df2_sel_walk64_rec_b", "df2_sel_walk16_rec_b",
            "df2_sel_walk64_rec_sample_b", "df2_sel_walk16_rec_sample_b",
            "df2_sel_walk64_rec_packed_b", "df2_sel_walk64_rec_ragged_b",
            "df2_ctree_build_b",
            "dwarp_block_in_b", "dwarp_tap_delta_norm_b", "dwarp_delta_scatter_b",
            "dwarp_pair_gate_mod_b", "dwarp_conf_head_b", "dwarp_pack_sample_host_b",
            "dwarp_block_in_packed_b", "conv2_dynamic_packed_b", "write_kv_packed_b",
            "gqa_attn_band_ring_packed_b", "dwarp_pack_mask_cols_b",
            "dwarp_delta_scatter_packed_b", "dwarp_pair_gate_mod_packed_b",
            "dwarp_conf_head_packed_b", "df2_sel_walk64_packed_b",
            "dwarp_block_in_ragged_b", "conv2_dynamic_ragged_b",
            "gqa_attn_band_ring_ragged_b", "dwarp_pack_mask_cols_ragged_b",
            "dwarp_pair_gate_mod_ragged_b", "dwarp_conf_head_ragged_b", "df2_sel_walk64_ragged_b",
            "bf16tof32", "conv2_dynamic_b",
            "f32tobf16", "kernel_build_id",
            // F8-CATCHUP two-stage draft head (coarse NVFP4 + exact bf16 re-rank)
            "df2_top256_b", "df2_head_rerank_b",
            // FLASHNEXT-DF2-B: the trunk's hc-mean tap capture (hyper-connection trunks)
            "df2_tap_hcmean_b"];
        dev.load_ptx(kptx, "gpu_kernels", &kfnames)?;
        crate::gpu::GpuModel::assert_kernel_build_id(&dev, "gpu_kernels")?;
        let mut bk = HashMap::new();
        for n in bfnames.iter().chain(kfnames.iter()) {
            let module = if kfnames.contains(n) { "gpu_kernels" } else { "gpu_batch" };
            bk.insert(n.to_string(), dev.get_func(module, n).with_context(|| format!("kernel {n} not in ptx"))?);
        }

        let up_b = |data: &[f32]| -> CudaSlice<bf16> {
            let b: Vec<bf16> = data.iter().map(|&x| bf16::from_f32(x)).collect();
            dev.htod_sync_copy(&b).expect("upload bf16")
        };
        let mut layers = Vec::with_capacity(n_layers());
        for (li, l) in w.layers.iter().enumerate() {
            // P2 shard-at-load (host-side slices BEFORE the bf16 upload — the trunk's proven
            // pattern). Row-major [out, in]: head/row bands are contiguous row slices; the
            // K-split (o/down) takes a per-row column band. Full-K everywhere a band is an
            // OUTPUT band; K-sliced bands produce PARTIAL outputs the all-reduce lands.
            //
            // K1 fix (2026-09-12, found by the A0s gate arm): this arm is the **bf16-domain**
            // shard and must not claim a BAKED artifact. It sliced `l.q_proj` and friends, whose
            // f32 linear fields are EMPTY for a baked draft (the quant arm below says so itself:
            // "never touch them"), so `--df2-round-shard on` + a baked draft panicked on the
            // ranks with `range start index 5242880 out of range for slice of length 0`
            // (round.rs:499) ~31 s into the boot, and the packed-domain shard below (line ~558)
            // was UNREACHABLE. Guard on `quant.is_none()` so the baked case falls through to the
            // packed-domain branch, which is what commit 000951e intended.
            if sharded && quant.is_none() {
                let rows = |v: &[f32], cols: usize, r0: usize, r1: usize| v[r0 * cols..r1 * cols].to_vec();
                let cols = |v: &[f32], rows_n: usize, cols_n: usize, c0: usize, c1: usize| -> Vec<f32> {
                    let mut o = Vec::with_capacity(rows_n * (c1 - c0));
                    for r in 0..rows_n { o.extend_from_slice(&v[r * cols_n + c0..r * cols_n + c1]); }
                    o
                };
                let (rq0, rq1) = (q0_l * head_dim(), (q0_l + nq_l) * head_dim());
                let (rk0, rk1) = (kv0_l * head_dim(), (kv0_l + nkv_l) * head_dim());
                let (ri0, ri1) = (ni0_l, ni0_l + ni_l);
                layers.push(GpuLayer {
                    q_proj: Df2W::Bf16(upload_bf16(&dev, &rows(&l.q_proj, hidden(), rq0, rq1))),
                    k_proj: Df2W::Bf16(upload_bf16(&dev, &rows(&l.k_proj, hidden(), rk0, rk1))),
                    k_proj_bf16: None,
                    v_proj: Df2W::Bf16(upload_bf16(&dev, &rows(&l.v_proj, hidden(), rk0, rk1))),
                    v_proj_bf16: None,
                    o_proj: Df2W::Bf16(upload_bf16(&dev, &cols(&l.o_proj, hidden(), num_heads() * head_dim(), rq0, rq1))),
                    gate_proj: Df2W::Bf16(upload_bf16(&dev, &rows(&l.gate_proj, hidden(), ri0, ri1))),
                    up_proj: Df2W::Bf16(upload_bf16(&dev, &rows(&l.up_proj, hidden(), ri0, ri1))),
                    down_proj: Df2W::Bf16(upload_bf16(&dev, &cols(&l.down_proj, hidden(), inter(), ri0, ri1))),
                    q_norm: upload_norm(&dev, &l.q_norm),
                    k_norm: upload_norm(&dev, &l.k_norm),
                    input_ln: upload_norm(&dev, &l.input_ln),
                    post_ln: upload_norm(&dev, &l.post_ln),
                    attn_kp: Df2W::Bf16(upload_bf16(&dev, &l.attention_conv.kernel_projection)),
                    attn_base: upload_bf16(&dev, &l.attention_conv.base_kernel),
                    mlp_kp: Df2W::Bf16(upload_bf16(&dev, &l.mlp_conv.kernel_projection)),
                    mlp_base: upload_bf16(&dev, &l.mlp_conv.base_kernel),
                });
            } else if let Some(q) = &quant {
                // PLAN/25 §1a: the 9 block linears come off the packed sidecar (MMA-repacked at
                // upload); k/v keep BF16 twins for prime_window; norms/bases come off the kept
                // bf16 side (the f32 struct's linear fields are EMPTY here — never touch them).
                // PLAN/ROUND_SHARD_W2_WORKDOC.md §3.1: when `sharded`, every packed tensor is
                // sliced in the PACKED domain first (M-band = row slice; K-band = aligned byte
                // slice) and the bf16 k/v twins are row-sliced with them (§3.2: a replicated twin
                // would still compute full k/v and throw the rest away).
                let _ = l;
                use crate::dflash2::load::QuantTensor as QT;
                let pick_opt = |name: &str| -> Option<QT> {
                    q.iter().find(|t| t.name() == name).cloned()
                };
                let up4 = |t: QT| -> Df2W {
                    match t {
                        QT::Nvfp4(p) => Df2W::Nvfp4(upload_nvfp4(&dev, &p)),
                        QT::Fp8(p) => Df2W::Fp8(upload_fp8(&dev, &p)),
                    }
                };
                let sl_rows = |t: QT, r0: usize, r1: usize| -> QT {
                    match t { QT::Nvfp4(p) => QT::Nvfp4(p.slice_rows(r0, r1)),
                              QT::Fp8(p) => QT::Fp8(p.slice_rows(r0, r1)) }
                };
                let sl_k = |t: QT, k0: usize, k1: usize| -> QT {
                    match t { QT::Nvfp4(p) => QT::Nvfp4(p.slice_k(k0, k1)),
                              QT::Fp8(p) => QT::Fp8(p.slice_k(k0, k1)) }
                };
                let rows16 = |v: &[f32], cols: usize, r0: usize, r1: usize| -> Vec<f32> {
                    assert!(r1 <= v.len() / cols, "bf16 slice {r0}..{r1} out of range (len={})", v.len());
                    v[r0 * cols..r1 * cols].to_vec()
                };
                let cols16 = |v: &[f32], rows_n: usize, cols_n: usize, c0: usize, c1: usize| -> Vec<f32> {
                    let mut o = Vec::with_capacity(rows_n * (c1 - c0));
                    for r in 0..rows_n { o.extend_from_slice(&v[r * cols_n + c0..r * cols_n + c1]); }
                    o
                };
                let ln = |sfx: &str| format!("layers.{li}.{sfx}");
                let attn_pfx = if is_dwarp_v1() { "" } else { "self_attn." };
                let mlp_pfx = if is_dwarp_v1() { "" } else { "mlp." };
                let la = |s: &str| ln(&format!("{attn_pfx}{s}"));
                let lm = |s: &str| ln(&format!("{mlp_pfx}{s}"));
                if sharded {
                    let (rq0, rq1) = (q0_l * head_dim(), (q0_l + nq_l) * head_dim());
                    let (rk0, rk1) = (kv0_l * head_dim(), (kv0_l + nkv_l) * head_dim());
                    let (ri0, ri1) = (ni0_l, ni0_l + ni_l);
                    let k_q = pick_opt(&la("k_proj.weight"));
                    let v_q = pick_opt(&la("v_proj.weight"));
                    let k_w = match k_q {
                        Some(t) => up4(sl_rows(t, rk0, rk1)),
                        None => Df2W::Bf16(upload_bf16(&dev, &rows16(&l.k_proj, hidden(), rk0, rk1))),
                    };
                    let v_w = match v_q {
                        Some(t) => up4(sl_rows(t, rk0, rk1)),
                        None => Df2W::Bf16(upload_bf16(&dev, &rows16(&l.v_proj, hidden(), rk0, rk1))),
                    };
                    let k_twin = if matches!(k_w, Df2W::Bf16(_)) { None } else { Some(upload_bf16(&dev, &rows16(&l.k_proj, hidden(), rk0, rk1))) };
                    let v_twin = if matches!(v_w, Df2W::Bf16(_)) { None } else { Some(upload_bf16(&dev, &rows16(&l.v_proj, hidden(), rk0, rk1))) };
                    layers.push(GpuLayer {
                        q_proj: match pick_opt(&la("q_proj.weight")) {
                            Some(t) => up4(sl_rows(t, rq0, rq1)),
                            None => Df2W::Bf16(upload_bf16(&dev, &rows16(&l.q_proj, hidden(), rq0, rq1))),
                        },
                        k_proj: k_w,
                        k_proj_bf16: k_twin,
                        v_proj: v_w,
                        v_proj_bf16: v_twin,
                        o_proj: match pick_opt(&la("o_proj.weight")) {
                            Some(t) => up4(sl_k(t, rq0, rq1)),
                            None => Df2W::Bf16(upload_bf16(&dev, &cols16(&l.o_proj, hidden(), num_heads() * head_dim(), rq0, rq1))),
                        },
                        gate_proj: match pick_opt(&lm("gate_proj.weight")) {
                            Some(t) => up4(sl_rows(t, ri0, ri1)),
                            None => Df2W::Bf16(upload_bf16(&dev, &rows16(&l.gate_proj, hidden(), ri0, ri1))),
                        },
                        up_proj: match pick_opt(&lm("up_proj.weight")) {
                            Some(t) => up4(sl_rows(t, ri0, ri1)),
                            None => Df2W::Bf16(upload_bf16(&dev, &rows16(&l.up_proj, hidden(), ri0, ri1))),
                        },
                        down_proj: match pick_opt(&lm("down_proj.weight")) {
                            Some(t) => up4(sl_k(t, ri0, ri1)),
                            None => Df2W::Bf16(upload_bf16(&dev, &cols16(&l.down_proj, hidden(), inter(), ri0, ri1))),
                        },
                        q_norm: upload_norm(&dev, &l.q_norm),
                        k_norm: upload_norm(&dev, &l.k_norm),
                        input_ln: upload_norm(&dev, &l.input_ln),
                        post_ln: upload_norm(&dev, &l.post_ln),
                        attn_kp: match pick_opt(&ln("attention_conv.kernel_projection.weight")) {
                            Some(t) => up4(t),
                            None => Df2W::Bf16(upload_bf16(&dev, &l.attention_conv.kernel_projection)),
                        },
                        attn_base: upload_bf16(&dev, &l.attention_conv.base_kernel),
                        mlp_kp: match pick_opt(&ln("mlp_conv.kernel_projection.weight")) {
                            Some(t) => up4(t),
                            None => Df2W::Bf16(upload_bf16(&dev, &l.mlp_conv.kernel_projection)),
                        },
                        mlp_base: upload_bf16(&dev, &l.mlp_conv.base_kernel),
                    });
                    continue;
                }
                let k_w = match pick_opt(&la("k_proj.weight")) {
                    Some(t) => up4(t),
                    None => Df2W::Bf16(upload_bf16(&dev, &l.k_proj)),
                };
                let v_w = match pick_opt(&la("v_proj.weight")) {
                    Some(t) => up4(t),
                    None => Df2W::Bf16(upload_bf16(&dev, &l.v_proj)),
                };
                let k_twin = if matches!(k_w, Df2W::Bf16(_)) { None } else { Some(up_b(&l.k_proj)) };
                let v_twin = if matches!(v_w, Df2W::Bf16(_)) { None } else { Some(up_b(&l.v_proj)) };
                layers.push(GpuLayer {
                    q_proj: match pick_opt(&la("q_proj.weight")) { Some(t) => up4(t), None => Df2W::Bf16(upload_bf16(&dev, &l.q_proj)) },
                    k_proj: k_w,
                    k_proj_bf16: k_twin,
                    v_proj: v_w,
                    v_proj_bf16: v_twin,
                    o_proj: match pick_opt(&la("o_proj.weight")) { Some(t) => up4(t), None => Df2W::Bf16(upload_bf16(&dev, &l.o_proj)) },
                    gate_proj: match pick_opt(&lm("gate_proj.weight")) { Some(t) => up4(t), None => Df2W::Bf16(upload_bf16(&dev, &l.gate_proj)) },
                    up_proj: match pick_opt(&lm("up_proj.weight")) { Some(t) => up4(t), None => Df2W::Bf16(upload_bf16(&dev, &l.up_proj)) },
                    down_proj: match pick_opt(&lm("down_proj.weight")) { Some(t) => up4(t), None => Df2W::Bf16(upload_bf16(&dev, &l.down_proj)) },
                    q_norm: upload_norm(&dev, &l.q_norm),
                    k_norm: upload_norm(&dev, &l.k_norm),
                    input_ln: upload_norm(&dev, &l.input_ln),
                    post_ln: upload_norm(&dev, &l.post_ln),
                    attn_kp: match pick_opt(&ln("attention_conv.kernel_projection.weight")) { Some(t) => up4(t), None => Df2W::Bf16(upload_bf16(&dev, &l.attention_conv.kernel_projection)) },
                    attn_base: upload_bf16(&dev, &l.attention_conv.base_kernel),
                    mlp_kp: match pick_opt(&ln("mlp_conv.kernel_projection.weight")) { Some(t) => up4(t), None => Df2W::Bf16(upload_bf16(&dev, &l.mlp_conv.kernel_projection)) },
                    mlp_base: upload_bf16(&dev, &l.mlp_conv.base_kernel),
                });
            } else {
                layers.push(GpuLayer {
                    q_proj: Df2W::Bf16(upload_bf16(&dev, &l.q_proj)),
                    k_proj: Df2W::Bf16(upload_bf16(&dev, &l.k_proj)),
                    k_proj_bf16: None,
                    v_proj: Df2W::Bf16(upload_bf16(&dev, &l.v_proj)),
                    v_proj_bf16: None,
                    o_proj: Df2W::Bf16(upload_bf16(&dev, &l.o_proj)),
                    gate_proj: Df2W::Bf16(upload_bf16(&dev, &l.gate_proj)),
                    up_proj: Df2W::Bf16(upload_bf16(&dev, &l.up_proj)),
                    down_proj: Df2W::Bf16(upload_bf16(&dev, &l.down_proj)),
                    q_norm: upload_norm(&dev, &l.q_norm),
                    k_norm: upload_norm(&dev, &l.k_norm),
                    input_ln: upload_norm(&dev, &l.input_ln),
                    post_ln: upload_norm(&dev, &l.post_ln),
                    attn_kp: Df2W::Bf16(upload_bf16(&dev, &l.attention_conv.kernel_projection)),
                    attn_base: upload_bf16(&dev, &l.attention_conv.base_kernel),
                    mlp_kp: Df2W::Bf16(upload_bf16(&dev, &l.mlp_conv.kernel_projection)),
                    mlp_base: upload_bf16(&dev, &l.mlp_conv.base_kernel),
                });
            }
        }
        let glob = match &quant {
            Some(q) => {
                if let Some(p) = q.iter().find(|t| t.name() == "fc.weight") {
                    let fc_w = match p {
                        crate::dflash2::load::QuantTensor::Nvfp4(p) => Df2W::Nvfp4(upload_nvfp4(&dev, p)),
                        crate::dflash2::load::QuantTensor::Fp8(p) => Df2W::Fp8(upload_fp8(&dev, p)),
                    };
                    GpuGlobal {
                        fc: fc_w,
                        fc_bf16: Some(up_b(&w.fc)),
                        hidden_norm: upload_norm(&dev, &w.hidden_norm),
                        norm: upload_norm(&dev, &w.norm),
                    }
                } else {
                    GpuGlobal {
                        fc: Df2W::Bf16(upload_bf16(&dev, &w.fc)),
                        fc_bf16: None,
                        hidden_norm: upload_norm(&dev, &w.hidden_norm),
                        norm: upload_norm(&dev, &w.norm),
                    }
                }
            }
            None => GpuGlobal {
                fc: Df2W::Bf16(upload_bf16(&dev, &w.fc)),
                fc_bf16: None,
                hidden_norm: upload_norm(&dev, &w.hidden_norm),
                norm: upload_norm(&dev, &w.norm),
            },
        };
        let hp_w = up_b(&w.hidden_projection);
        let pred_cb = up_b(&w.predecessor_codebook);
        let succ_cb = up_b(&w.successor_codebook);
        anyhow::ensure!(head.is_some(), "Df2Round needs the trunk's lm_head (df2_borrow)");
        anyhow::ensure!(embed.is_some(), "Df2Round needs the trunk's embed (df2_borrow)");

        let inv = crate::dflash2::mirror::inv_freq(&cfg);
        let (cos_t, sin_t) = crate::dflash2::mirror::rope_tables(&cfg, &inv, max_pos);
        let cos_table = dev.htod_sync_copy(&cos_t)?;
        let sin_table = dev.htod_sync_copy(&sin_t)?;

        let dev2 = dev.clone();
        let alloc_z = move |n: usize| dev2.alloc_zeros::<bf16>(n).expect("alloc bf16");
        let dev3 = dev.clone();
        let alloc_zf = move |n: usize| dev3.alloc_zeros::<f32>(n).expect("alloc f32");
        let dev4 = dev.clone();
        let alloc_zi = move |n: usize| dev4.alloc_zeros::<i32>(n).expect("alloc i32");
        let dev5 = dev.clone();
        let dev6 = dev.clone();
        let mut k_ring = Vec::with_capacity(n_layers());
        let mut v_ring = Vec::with_capacity(n_layers());
        // P7-TP2: the ring KV is read partially before its rows are written (block-16 decode
        // spans ahead of the ring head). alloc_zeros does NOT zero (AGENTS §2.2) — at TP=1 the
        // stale bytes were locally deterministic so every gate stayed green, but the two TP
        // ranks hold DIFFERENT stale bytes and the first mtp-round digest diverges (agree()
        // FAIL at lockstep step 8, run-varying digests = uninitialized reads). Zero the whole
        // ring at install: both ranks read identical zeros wherever a row is unwritten.
        // (~21 MB one-time boot cost.)
        let ring_zero = vec![bf16::default(); nkv_l * ring_stride() * head_dim()];
        for _ in 0..n_layers() {
            // P2: the ring holds ONLY this rank's kv-heads post-shard (heads are independent —
            // no cross-rank attention traffic; the ring rows stay compile-time 2056×128,
            // ctx-free by construction post-S10R).
            k_ring.push(dev.htod_sync_copy(&ring_zero)?);
            v_ring.push(dev.htod_sync_copy(&ring_zero)?);
        }
        // Explicit zeroing of the persistent buffers a first round might read partially
        // (AGENTS §2.2: alloc_zeros does NOT zero). Sized to `packed_col_cap()` (`MAX_VERIFY=64`)
        // so packed multi-lane DWarp-v2 covers all `c = 2..=32` concurrent lanes in ONE forward.
        let pcol = packed_col_cap();
        let pm = packed_m_cap();
        let zero8: Vec<bf16> = vec![bf16::default(); tap_concat_dim() * pcol];
        let staging = dev.htod_sync_copy(&zero8)?;
        let blk = BlkScratch {
            h: alloc_z(hidden() * pcol),
            normed: alloc_z(hidden() * pcol),
            x_conv: alloc_z(hidden() * pcol),
            dyn_attn: alloc_z(2 * conv_kernel() * conv_groups() * pcol),
            q: alloc_z(num_heads() * head_dim() * pcol),
            k: alloc_z(num_kv_heads() * head_dim() * pcol),
            v: alloc_z(num_kv_heads() * head_dim() * pcol),
            attn: alloc_z(num_heads() * head_dim() * pcol),
            attn_out: alloc_z(hidden() * pcol),
            fin: alloc_z(hidden() * pcol),
            normed2: alloc_z(hidden() * pcol),
            x_conv2: alloc_z(hidden() * pcol),
            dyn_mlp: alloc_z(2 * conv_kernel() * conv_groups() * pcol),
            gate: alloc_z(inter() * pcol),
            up: alloc_z(inter() * pcol),
            mlp_out: alloc_z(hidden() * pcol),
            fin2: alloc_z(hidden() * pcol),
            // gemm_dsp (m8) reads 8 columns starting at col 1 (Pass-1) or col 2 (Pass-2 B=4):
            // allocate `pcol + 2` zero-padded rows so col 2..10 is strictly in bounds even at block=8.
            h_final: dev6.htod_sync_copy(&vec![bf16::default(); hidden() * (pcol + 2)])
                .expect("h_final zeroed guard rows"),
            cos8: alloc_zf(pcol * head_dim()),
            sin8: alloc_zf(pcol * head_dim()),
            slot_ids: dev.htod_sync_copy(&vec![0i32; pcol])?,
        };
        let pos_blk: Vec<i32> = (0..pcol).map(|b| b as i32).collect();
        let pos_blk = dev.htod_sync_copy(&pos_blk)?;
        let wrow_blk: Vec<i32> = (0..pcol).map(|b| (ring() + b.min(block().saturating_sub(1))) as i32).collect();
        let wrow_blk = dev.htod_sync_copy(&wrow_blk)?;
        let wrow_ctl: Vec<i32> = (0..block()).map(|b| b as i32).collect();
        let wrow_ctl = dev.htod_sync_copy(&wrow_ctl)?;
        let toks_blk = dev.htod_sync_copy(&vec![0i32; pcol])?;

        dev.synchronize()?;
        if sharded {
            eprintln!("[df2] round SHARDED across {world} ranks (rank {shard_rank}): \
                       qkv/gate/up col-split ({}q/{}kv heads, {} inter rows/rank), o/down K-split, \
                       ring KV [{} x {} x {}]/layer, 2 all-reduce sites/layer on the round stream",
                      nq_l, nkv_l, ni_l, nkv_l, ring_stride(), head_dim());
        }
        let sel_k = selector_top_k();
        anyhow::ensure!(sel_k == 16 || sel_k == 64, "unsupported df2 selector_top_k={sel_k} (expected 16 or 64)");
        let dwarp: Option<DwarpDev> = if let Some(dw) = &w.dwarp {
            let h_dim = hidden();
            let r_dim = selector_rank();
            let dr_dim = delta_rank();
            // Precompute tanh(bf16(edit_gate)) matching qwen4_dwarp_model.py:351
            let gate_tanh: Vec<f32> = dw.edit_gate.iter()
                .map(|&g| bf16::from_f32(g).to_f32().tanh())
                .collect();
            // Split pair_gate.weight [R, H + DR + 16] into [R, H], [R, DR], [R, 16]
            let pg_cols = h_dim + dr_dim + 16;
            let mut pg_h_v = Vec::with_capacity(r_dim * h_dim);
            let mut pg_d_v = Vec::with_capacity(r_dim * dr_dim);
            let mut pg_s_v = Vec::with_capacity(r_dim * 16);
            for r in 0..r_dim {
                let row = &dw.pair_gate_w[r * pg_cols..(r + 1) * pg_cols];
                pg_h_v.extend_from_slice(&row[..h_dim]);
                pg_d_v.extend_from_slice(&row[h_dim..h_dim + dr_dim]);
                pg_s_v.extend_from_slice(&row[h_dim + dr_dim..pg_cols]);
            }
            let mut conf_meta_host = vec![bf16::default(); 144];
            for (idx, &v) in dw.conf_fc1_b.iter().take(64).enumerate() {
                conf_meta_host[idx] = bf16::from_f32(v);
            }
            for (idx, &v) in dw.conf_fc2_w.iter().take(64).enumerate() {
                conf_meta_host[64 + idx] = bf16::from_f32(v);
            }
            if let Some(&b2) = dw.conf_fc2_b.first() {
                conf_meta_host[128] = bf16::from_f32(b2);
            }
            let conf_hdr = [h_dim as i32, r_dim as i32, dr_dim as i32, ring() as i32, block() as i32];
            for (idx, &v) in conf_hdr.iter().enumerate() {
                let bits = v as u32;
                conf_meta_host[130 + idx * 2] = bf16::from_bits((bits & 0xFFFF) as u16);
                conf_meta_host[130 + idx * 2 + 1] = bf16::from_bits((bits >> 16) as u16);
            }
            let mut dw_dev = DwarpDev {
                slot_pos_embed: up_b(&dw.slot_pos_embed),
                commit_embed: up_b(&dw.commit_embed),
                edit_gate_tanh: up_b(&gate_tanh),
                edit_proj: up_b(&dw.edit_proj),
                delta_down: up_b(&dw.delta_down),
                pg_w_h: up_b(&pg_h_v),
                pg_w_d: up_b(&pg_d_v),
                pg_w_s: up_b(&pg_s_v),
                pg_bias: up_b(&dw.pair_gate_b),
                conf_fc1_w_dev: up_b(&dw.conf_fc1_w),
                conf_meta_dev: dev.htod_sync_copy(&conf_meta_host)?,
                conf_probs: alloc_zf(pm),
                samp_fc1_w: dw.samp_fc1_w.clone(),
                samp_fc1_b: dw.samp_fc1_b.clone(),
                samp_fc2_w: dw.samp_fc2_w.clone(),
                samp_fc2_b: dw.samp_fc2_b.clone(),
                samp_to_h: dw.samp_to_h.clone(),
                delta_ring: dev.htod_sync_copy(&vec![bf16::default(); ring() * dr_dim])?,
                delta_raw: alloc_z(h_dim * pcol),
                delta_tmp: alloc_z(dr_dim * pcol),
                carry_toks: dev.htod_sync_copy(&vec![0i32; pcol])?,
                is_carry: dev.htod_sync_copy(&vec![0i32; pcol])?,
                pass2_is_carry: dev.htod_sync_copy(&[0i32, 2, 0, 0])?,
                carry_emb: alloc_z(h_dim * pcol),
                edit_proj_out: alloc_z(h_dim * pcol),
                s16: dev.htod_sync_copy(&vec![bf16::default(); 16])?,
                samp_h: dev.htod_sync_copy(&vec![bf16::default(); h_dim])?,
                pg_h: alloc_z(r_dim * pm),
                last_samp_key: None,
                host_s16: Vec::with_capacity(16),
                host_samp_h: Vec::with_capacity(h_dim),
                host_carry_toks: vec![0i32; block()],
                host_is_carry: vec![0i32; block()],
            };
            // Pre-populate greedy (T=0.0, top_p=1.0) sampler conditioning so even unconditioned
            // probes read exact initialized device tensors.
            dw_dev.encode_sampler_host(0.0, 1.0);
            dev.htod_sync_copy_into(&dw_dev.host_s16, &mut dw_dev.s16)?;
            dev.htod_sync_copy_into(&dw_dev.host_samp_h, &mut dw_dev.samp_h)?;
            crate::reprintln!(
                "[df2] DWarp ENGAGED ({}): block={} (K={}), top-{}, delta_rank={}, edit={:?}, adapt={}, tree={}, pass2={}, dual_block={}, cpa={}, dfly2={}",
                if is_dwarp_v3() { "qwen4-dwarp-v3" } else { "qwen4-dwarp-v1" },
                block(), levels(), sel_k, dr_dim,
                crate::dflash2::dwarp_edit_mode(),
                if crate::dflash2::dwarp_adapt_enabled() { "on" } else { "off" },
                if crate::dflash2::dwarp_tree_adapt_enabled() { "on" } else { "off" },
                if crate::dflash2::dwarp_tree_pass2_enabled() { "on" } else { "off" },
                if crate::dflash2::dwarp_dual_block_enabled() { "on" } else { "off" },
                if crate::dflash2::dwarp_cpa_enabled() { "on" } else { "off" },
                if crate::dflash2::dwarp_dfly2_enabled() { "on" } else { "off" },
            );
            Some(dw_dev)
        } else {
            None
        };

        let logits_rows = vocab_tp.as_ref().map_or(vocab(), |vt| vt.v_local);
        let narrow: Option<NarrowSpecDev> = if is_narrow_spec() {
            let dw = w.dwarp.as_ref().expect("NarrowSpec requires DWarp weights");
            let d_draft = hidden();
            let d_trunk = trunk_hidden();
            anyhow::ensure!(
                dw.embed_proj.len() == d_draft * d_trunk && dw.head_proj.len() == d_trunk * d_draft,
                "NarrowSpec adapter shape mismatch: embed_proj={} head_proj={} expected {}x{}",
                dw.embed_proj.len(), dw.head_proj.len(), d_draft, d_trunk
            );
            let embed_proj = up_b(&dw.embed_proj);
            let head_proj = up_b(&dw.head_proj);
            let cols_pad = block().max(8);
            let emb_trunk_scratch = alloc_z(d_trunk * cols_pad);
            let h_up_scratch = alloc_z(d_trunk * cols_pad);
            // Load-time folded lm_head (`F = W_lm_head [v_rows, d_trunk] @ head_proj [d_trunk, d_draft]`):
            // whenever a raw BF16 trunk head is borrowed, fold it ONCE via cuBLAS so every draft step
            // reads only `d_draft / d_trunk` (e.g. 25%) of the LM-head bytes!
            let folded_head = if let Some(BorrowedW::Bf16 { ptr: w_ptr }) = head {
                let fh = dev.alloc_zeros::<bf16>(logits_rows * d_draft)?;
                let blas = cudarc::cublas::CudaBlas::new(dev.clone())?;
                if crate::numerics::numerics_bitwise() {
                    use cudarc::cublaslt::sys as ltsys;
                    crate::numerics::cublaslt_gemm_canonical(
                        stream.stream,
                        cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
                        cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
                        d_draft as i32,
                        logits_rows as i32,
                        d_trunk as i32,
                        1.0,
                        *head_proj.device_ptr(),
                        ltsys::cudaDataType_t::CUDA_R_16BF,
                        d_draft as i64,
                        0,
                        w_ptr,
                        ltsys::cudaDataType_t::CUDA_R_16BF,
                        d_trunk as i64,
                        0,
                        0.0,
                        *fh.device_ptr(),
                        ltsys::cudaDataType_t::CUDA_R_16BF,
                        d_draft as i64,
                        0,
                        1,
                        ltsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    )?;
                } else {
                    unsafe {
                        blas.set_stream(Some(&stream))?;
                        let alpha: f32 = 1.0;
                        let beta: f32 = 0.0;
                        cudarc::cublas::sys::cublasGemmEx(
                            *blas.handle(),
                            cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
                            cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
                            d_draft as i32,
                            logits_rows as i32,
                            d_trunk as i32,
                            &alpha as *const f32 as *const _,
                            *head_proj.device_ptr() as *const _,
                            cudarc::cublas::sys::cudaDataType_t::CUDA_R_16BF,
                            d_draft as i32,
                            w_ptr as *const _,
                            cudarc::cublas::sys::cudaDataType_t::CUDA_R_16BF,
                            d_trunk as i32,
                            &beta as *const f32 as *const _,
                            *fh.device_ptr() as *mut _,
                            cudarc::cublas::sys::cudaDataType_t::CUDA_R_16BF,
                            d_draft as i32,
                            cudarc::cublas::sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                            cudarc::cublas::sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                        );
                    }
                }
                dev.synchronize()?;
                Some(fh)
            } else {
                None
            };
            crate::reprintln!(
                "[df2] NarrowSpec ENGAGED (d_draft={d_draft}, d_trunk={d_trunk}, folded_head={}, v_rows={logits_rows})",
                folded_head.is_some()
            );
            Some(NarrowSpecDev {
                embed_proj,
                head_proj,
                emb_trunk_scratch,
                h_up_scratch,
                folded_head,
            })
        } else {
            None
        };
        let tp_top16_stage = vocab_tp.as_ref().map(|vt| {
            dev5.alloc_zeros::<u64>(vt.world * pm * sel_k).expect("alloc tp_top16_stage")
        });
        if let Some(vt) = &vocab_tp {
            crate::reprintln!("[df2] vocab-parallel head ENGAGED (world={}, rank={}, v_off={}, v_local={}) — 1-RTT {}B top-{} gather",
                      vt.world, vt.rank, vt.v_off, vt.v_local, levels() * sel_k * 8, sel_k);
        }
        let rec_head = load_rec_shortlist_sidecar(
            &dev5,
            dir,
            d(&pred_cb),
            d(&succ_cb),
            vocab(),
            hidden(),
            pm,
        )?;
        let blas = cudarc::cublas::CudaBlas::new(dev5.clone()).context("df2 cublas init")?;
        unsafe { blas.set_stream(Some(&stream)).context("df2 cublas set_stream")?; }
        let mut me = Self {
            dev, stream, bk, layers, glob, hp_w, pred_cb, succ_cb, head, embed,
            cos_table, sin_table, k_ring, v_ring, nprev: 0, ring_slot: None, ring_len: 0,
            slot_rings: Vec::new(),
            prompt_rings: Vec::new(),
            pending_taps: Vec::new(),
            slot_ring_bank_enabled: false,
            slot_ring_swaps: 0,
            staging,
            sink: None,
            mask_ovr_row: None,
            mask_ovr_toks: None,
            th_raw: alloc_z(hidden() * pcol),
            th: alloc_z(hidden() * pcol),
            kc: alloc_z(num_kv_heads() * head_dim() * pcol),
            vc: alloc_z(num_kv_heads() * head_dim() * pcol),
            cos_c: alloc_zf(pcol * head_dim()),
            sin_c: alloc_zf(pcol * head_dim()),
            pos_c: alloc_zi(pcol),
            wrow_c: alloc_zi(pcol),
            slot_c: dev5.htod_sync_copy(&vec![0i32; pcol])?,
            blk, pos_blk, wrow_blk, wrow_ctl, toks_blk,
            logits: alloc_z(logits_rows * pm),
            coarse_idx: dev5.alloc_zeros::<u32>(pm * 256).expect("alloc coarse_idx"),
            sl512_ids: dev5.alloc_zeros::<i32>(pm * 512).expect("alloc sl512_ids"),
            sl512_vals: dev5.alloc_zeros::<f32>(pm * 512).expect("alloc sl512_vals"),
            // [toks(B) | pos(B) | ntot(1) | anchor(1) | seeds(L+4) | carry_toks(B) | is_carry(B)]
            h2d_stage: dev5.alloc_zeros::<i32>(4 * block() + 2 + levels() + 4).expect("alloc h2d_stage"),
            out_vals: alloc_zf(pm * sel_k),
            out_ids: dev5.alloc_zeros::<u32>(pm * sel_k).expect("alloc u32"),
            hp_bf16: alloc_z(selector_rank() * pm),  // the hp GEMM is launched per m8 tile; pm cols
            hp_f32: alloc_zf(selector_rank() * pm),
            unary_ctl: alloc_zf(levels() * sel_k),
            walk_tokens: dev5.alloc_zeros::<u32>(levels()).expect("alloc u32"),
            ctl_attn_ref: alloc_z(num_heads() * head_dim() * block()),
            ctl_attn: alloc_z(num_heads() * head_dim() * block()),
            walk_scores: alloc_zf(levels() * sel_k),
            walk_out_tok: dev5.alloc_zeros::<u32>(pm + pm * sel_k).expect("alloc u32"),
            walk_out_q: alloc_zf(pm + pm * sel_k),
            walk_b_tok: dev5.alloc_zeros::<u32>(4 + 4 * sel_k).expect("alloc walk_b_tok"),
            walk_b_q: alloc_zf(4 + 4 * sel_k),
            sample_host_pack: dev5.alloc_zeros::<u32>(11 * pm + 2 * sel_k).expect("alloc sample_host_pack"),
            // slots [levels..levels+4) hold (temp_bits, top_k, top_p_bits, min_p_bits) for graphed sampled walks.
            walk_seeds: dev5.alloc_zeros::<u32>(levels() + 4).expect("alloc u32"),
            max_c,
            ntot_dev: 0,
            anchor_dev: 0,
            round_graph: None,
            round_graph_sample: None,
            round_graph_edit: None,
            round_graph_sample_edit: None,
            round_graph_b8: None,
            round_graph_b8_edit: None,
            round_graph_sample_b8: None,
            round_graph_sample_b8_edit: None,
            round_graph_b4_greedy: None,
            round_graph_b4_sample: None,
            round_graph_b4_packed: None,
            round_graph_b4_packed_edit: None,
            round_graph_sample_b4_packed: None,
            round_graph_sample_b4_packed_edit: None,
            pos_at: None,
            inject_graphs: std::collections::HashMap::new(),
            ntot_buf: None,
            anchor_buf: None,
            ar,
            nq_l,
            nkv_l,
            ni_l,
            vocab_tp,
            tp_top16_stage,
            dwarp,
            narrow,
            rec_head,
            dfly2_qsa_sel_ptr: 0,
            dfly2_qsa_pos_ptr: 0,
            ctree_tok: dev5.alloc_zeros::<i32>(32).expect("alloc ctree_tok"),
            ctree_par: dev5.alloc_zeros::<i32>(32).expect("alloc ctree_par"),
            ctree_q: dev5.alloc_zeros::<f32>(32 * 64).expect("alloc ctree_q"),
            ctree_meta: dev5.alloc_zeros::<i32>(4).expect("alloc ctree_meta"),
            ctree_ctrl: dev5.alloc_zeros::<u32>(8).expect("alloc ctree_ctrl"),
            packed: None,
            dma_ring: std::sync::OnceLock::new(),
            splitk_partials: if crate::gpu::is_discrete_blackwell_gpu() {
                Some(dev5.alloc_zeros::<f32>(1024 * 2048)?)
            } else {
                None
            },
            blas,
            arch_k_fp8: {
                let cap = crate::hidraft::archive_cap_for(max_c);
                let mut v = Vec::new();
                if cap > 0 {
                    v.reserve(n_layers());
                    for _ in 0..n_layers() {
                        v.push(dev5.alloc_zeros::<u8>(cap * nkv_l * head_dim())?);
                    }
                }
                v
            },
            arch_k_sc: {
                let cap = crate::hidraft::archive_cap_for(max_c);
                let mut v = Vec::new();
                if cap > 0 {
                    v.reserve(n_layers());
                    for _ in 0..n_layers() {
                        v.push(dev5.alloc_zeros::<u16>(cap * nkv_l)?);
                    }
                }
                v
            },
            arch_v_fp8: {
                let cap = crate::hidraft::archive_cap_for(max_c);
                let mut v = Vec::new();
                if cap > 0 {
                    v.reserve(n_layers());
                    for _ in 0..n_layers() {
                        v.push(dev5.alloc_zeros::<u8>(cap * nkv_l * head_dim())?);
                    }
                }
                v
            },
            arch_v_sc: {
                let cap = crate::hidraft::archive_cap_for(max_c);
                let mut v = Vec::new();
                if cap > 0 {
                    v.reserve(n_layers());
                    for _ in 0..n_layers() {
                        v.push(dev5.alloc_zeros::<u16>(cap * nkv_l)?);
                    }
                }
                v
            },
            arch_cap: crate::hidraft::archive_cap_for(max_c),
            hd_score_ring: {
                let cap = crate::hidraft::archive_cap_for(max_c);
                if cap > 0 {
                    let ps = crate::hidraft::pages_for(cap);
                    Some(dev5.alloc_zeros::<f32>(crate::hidraft::HIDRAFT_QUERY_WINDOW * ps)?)
                } else {
                    None
                }
            },
            hd_pos: if crate::hidraft::archive_cap_for(max_c) > 0 {
                Some(dev5.alloc_zeros::<i32>(crate::hidraft::HIDRAFT_EFFECTIVE_CTX)?)
            } else {
                None
            },
            hd_acc_cols: if crate::hidraft::archive_cap_for(max_c) > 0 {
                Some(dev5.alloc_zeros::<i32>(crate::gpu::MAX_VERIFY)?)
            } else {
                None
            },
            hd_page_stride: {
                let cap = crate::hidraft::archive_cap_for(max_c);
                if cap > 0 { crate::hidraft::pages_for(cap) } else { 0 }
            },
            hd_q_total: 0,
            hd_arch_slot: None,
            hd_arch_complete: crate::hidraft::archive_cap_for(max_c) > 0,
            hd_repacked_nprev: None,
        };
        // DFLASH2-GEN (mask sub-item): measure the trunk's quantized mask row against the
        // artifact's shipped BF16 copy ONCE at boot; logs, never fails the load.
        me.mask_row_check(dir);
        Ok(me)
    }

}

/// Load optional shortlist-restricted gated recurrent selector sidecar (`rec_shortlist_head.safetensors`).
/// Controlled by `--df2-rec-head auto|on|off` and `--df2-rec-head-path <path>`.
fn load_rec_shortlist_sidecar(
    dev: &Arc<CudaDevice>,
    draft_dir: &str,
    pred_cb_ptr: u64,
    succ_cb_ptr: u64,
    v: usize,
    h: usize,
    m_cap: usize,
) -> Result<Option<RecShortlistDev>> {
    let mode = crate::opts::var(crate::opt!("df2-rec-head")).unwrap_or_else(|_| "auto".to_string());
    if mode.eq_ignore_ascii_case("off") || mode == "0" || mode.eq_ignore_ascii_case("false") {
        return Ok(None);
    }
    let require = mode.eq_ignore_ascii_case("on") || mode == "1" || mode.eq_ignore_ascii_case("true");
    let explicit = crate::opts::var(crate::opt!("df2-rec-head-path"))
        .ok()
        .filter(|s| !s.is_empty() && s != "unset");
    let path = if let Some(p) = explicit {
        std::path::PathBuf::from(p)
    } else if !draft_dir.is_empty() {
        std::path::Path::new(draft_dir).join("rec_shortlist_head.safetensors")
    } else {
        if require {
            anyhow::bail!("--df2-rec-head on requires --df2-rec-head-path or --draft-dir");
        }
        return Ok(None);
    };
    if !path.is_file() {
        if require {
            anyhow::bail!("--df2-rec-head on: sidecar not found at {}", path.display());
        }
        return Ok(None);
    }
    use std::io::{Read, Seek, SeekFrom};
    let mut fh = std::fs::File::open(&path)
        .with_context(|| format!("open recurrent shortlist sidecar {}", path.display()))?;
    let file_len = fh.metadata().map(|m| m.len()).unwrap_or(0);
    let mut hlen_b = [0u8; 8];
    fh.read_exact(&mut hlen_b).context("read safetensors header len")?;
    let hlen = u64::from_le_bytes(hlen_b);
    anyhow::ensure!(hlen > 0 && hlen <= (64 << 20), "invalid safetensors header len {hlen}");
    let mut hbuf = vec![0u8; hlen as usize];
    fh.read_exact(&mut hbuf).context("read safetensors header")?;
    let hj: serde_json::Value = serde_json::from_slice(&hbuf).context("parse safetensors header json")?;
    let hmap = hj.as_object().context("safetensors header not a JSON object")?;
    let data_start = 8u64 + hlen;

    let mut read_tensor = |name: &str, allowed_dtypes: &[&str], expect_shape: &[usize]| -> Result<Vec<u8>> {
        let entry = hmap.get(name).with_context(|| format!("missing tensor {name}"))?;
        let dtype = entry["dtype"].as_str().unwrap_or("");
        anyhow::ensure!(
            allowed_dtypes.contains(&dtype),
            "{name}: expected dtype in {allowed_dtypes:?}, got {dtype:?}"
        );
        let shape: Vec<usize> = entry["shape"]
            .as_array()
            .context("tensor shape array")?
            .iter()
            .map(|x| x.as_u64().unwrap_or(0) as usize)
            .collect();
        anyhow::ensure!(
            shape.as_slice() == expect_shape,
            "{name}: expected shape {expect_shape:?}, got {shape:?}"
        );
        let offs = entry["data_offsets"].as_array().context("tensor data_offsets")?;
        let o0 = offs[0].as_u64().context("offset 0")?;
        let o1 = offs[1].as_u64().context("offset 1")?;
        anyhow::ensure!(o1 >= o0, "{name}: invalid offsets [{o0}, {o1})");
        fh.seek(SeekFrom::Start(data_start + o0))?;
        let mut buf = vec![0u8; (o1 - o0) as usize];
        fh.read_exact(&mut buf).with_context(|| format!("read {name}"))?;
        Ok(buf)
    };

    let meta_b = read_tensor("rec_meta", &["I32"], &[4])?;
    let meta = [
        i32::from_le_bytes(meta_b[0..4].try_into().unwrap()),
        i32::from_le_bytes(meta_b[4..8].try_into().unwrap()),
        i32::from_le_bytes(meta_b[8..12].try_into().unwrap()),
        i32::from_le_bytes(meta_b[12..16].try_into().unwrap()),
    ];
    anyhow::ensure!(meta[0] == 1, "unsupported rec_meta version {}", meta[0]);
    anyhow::ensure!(meta[1] == 256, "rec_shortlist rank must be 256, got {}", meta[1]);
    anyhow::ensure!(
        meta[3] as usize == h,
        "rec_shortlist hidden {} != draft hidden {h}", meta[3]
    );
    let additive = meta[2] != 0;

    let w_raw = read_tensor("w_gi_u", &["BF16"], &[512, h])?;
    let w_bf16: Vec<bf16> = w_raw
        .chunks_exact(2)
        .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])))
        .collect();
    let w_gi_u = dev.htod_sync_copy(&w_bf16).context("upload w_gi_u")?;
    drop(w_bf16);
    drop(w_raw);

    let b_raw = read_tensor("b_gi", &["F32"], &[512])?;
    let b_f32: Vec<f32> = b_raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let b_gi = dev.htod_sync_copy(&b_f32).context("upload b_gi")?;

    let tgi_raw = read_tensor("tok_gi_fp8", &["F8_E4M3", "U8"], &[v, 512])?;
    let tok_gi_fp8 = dev.htod_sync_copy(&tgi_raw).context("upload tok_gi_fp8")?;
    drop(tgi_raw);

    let tgis_raw = read_tensor("tok_gi_scale", &["F32"], &[v, 2])?;
    let tgis_f32: Vec<f32> = tgis_raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let tok_gi_scale = dev.htod_sync_copy(&tgis_f32).context("upload tok_gi_scale")?;

    let tout_raw = read_tensor("tok_out_fp8", &["F8_E4M3", "U8"], &[v, 256])?;
    let tok_out_fp8 = dev.htod_sync_copy(&tout_raw).context("upload tok_out_fp8")?;
    drop(tout_raw);

    let touts_raw = read_tensor("tok_out_scale", &["F32"], &[v])?;
    let touts_f32: Vec<f32> = touts_raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let tok_out_scale = dev.htod_sync_copy(&touts_f32).context("upload tok_out_scale")?;

    let mut gi_f32 = dev.alloc_zeros::<f32>(m_cap * 512).context("alloc rec gi_f32")?;
    dev.memset_zeros(&mut gi_f32).context("zero rec gi_f32")?;
    let mut s_root = dev.alloc_zeros::<f32>(256).context("alloc rec s_root")?;
    dev.memset_zeros(&mut s_root).context("zero rec s_root")?;

    let ptrs_host: [u64; 8] = [
        d(&gi_f32),
        d(&tok_gi_fp8),
        d(&tok_gi_scale),
        d(&tok_out_fp8),
        d(&tok_out_scale),
        d(&s_root),
        pred_cb_ptr,
        succ_cb_ptr,
    ];
    let rec_ptrs = dev.htod_sync_copy(&ptrs_host).context("upload rec_ptrs")?;

    let mib = file_len as f64 / (1024.0 * 1024.0);
    crate::reprintln!(
        "[df2] recurrent shortlist sidecar ENGAGED ({}: r=256, additive={additive}, {:.1} MiB FP8 tables)",
        path.display(),
        mib
    );
    Ok(Some(RecShortlistDev {
        w_gi_u,
        b_gi,
        _tok_gi_fp8: tok_gi_fp8,
        _tok_gi_scale: tok_gi_scale,
        _tok_out_fp8: tok_out_fp8,
        _tok_out_scale: tok_out_scale,
        gi_f32,
        _s_root: s_root,
        rec_ptrs,
        additive,
    }))
}

#[cfg(test)]
mod rec_shortlist_tests {
    use super::*;

    fn e4m3_to_f32_cpu(b: u8) -> f32 {
        let s = (b >> 7) as u32;
        let e = ((b >> 3) & 0xF) as u32;
        let m = (b & 0x7) as u32;
        if e == 0 {
            let v = (m as f32) * (1.0f32 / 512.0f32);
            if s != 0 { -v } else { v }
        } else {
            f32::from_bits((s << 31) | ((e + 120) << 23) | (m << 20))
        }
    }

    #[test]
    fn rec_shortlist_gpu_kernels_match_cpu_greedy_sampled_branchb_packed_ragged() {
        let dev = CudaDevice::new(0).expect("cuda device 0");
        let kptx = Ptx::from_src(crate::ptx_embed::GPU_KERNELS);
        let fnames = [
            "df2_rec_gi_proj_b",
            "df2_sel_walk64_b",
            "df2_sel_walk64_rec_b",
            "df2_sel_walk64_rec_sample_b",
            "df2_sel_walk64_rec_packed_b",
            "df2_sel_walk64_rec_ragged_b",
        ];
        dev.load_ptx(kptx, "rec_test", &fnames).expect("load rec_test ptx");
        let f = |n: &str| dev.get_func("rec_test", n).unwrap();

        let v = 128usize;
        let h = 256usize;
        let cols = 6usize;
        struct Lcg(u64);
        impl Lcg {
            fn u32(&mut self) -> u32 {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (self.0 >> 32) as u32
            }
            fn f32(&mut self, lo: f32, hi: f32) -> f32 {
                let u = (self.u32() as f32) / (u32::MAX as f32);
                lo + u * (hi - lo)
            }
            fn fp8(&mut self) -> u8 {
                loop {
                    let b = (self.u32() & 0xFF) as u8;
                    if (b & 0x7F) != 0x7F { return b; }
                }
            }
        }
        let mut rng = Lcg(0x1234_5678u64);

        let w_gi_u_h: Vec<bf16> = (0..512 * h).map(|_| bf16::from_f32(rng.f32(-0.15, 0.15))).collect();
        let b_gi_h: Vec<f32> = (0..512).map(|_| rng.f32(-0.2, 0.2)).collect();
        let h_in_h: Vec<bf16> = (0..cols * h).map(|_| bf16::from_f32(rng.f32(-0.5, 0.5))).collect();
        let tok_gi_h: Vec<u8> = (0..v * 512).map(|_| rng.fp8()).collect();
        let tok_gi_sc_h: Vec<f32> = (0..v * 2).map(|_| rng.f32(0.002, 0.01)).collect();
        let tok_out_h: Vec<u8> = (0..v * 256).map(|_| rng.fp8()).collect();
        let tok_out_sc_h: Vec<f32> = (0..v).map(|_| rng.f32(0.005, 0.02)).collect();
        let pred_cb_h: Vec<bf16> = (0..v * 256).map(|_| bf16::from_f32(rng.f32(-0.2, 0.2))).collect();
        let succ_cb_h: Vec<bf16> = (0..v * 256).map(|_| bf16::from_f32(rng.f32(-0.2, 0.2))).collect();
        let hp_h: Vec<f32> = (0..cols * 256).map(|_| rng.f32(-0.3, 0.3)).collect();
        let mut cand_h = vec![0u32; cols * 64];
        for m in 0..cols {
            for k in 0..64 {
                cand_h[m * 64 + k] = ((m * 13 + k * 2) % v) as u32;
            }
        }
        let unary_h: Vec<f32> = (0..cols * 64).map(|_| rng.f32(-2.0, 2.0)).collect();

        // CPU reference for df2_rec_gi_proj_b
        let mut gi_cpu = vec![0.0f32; cols * 512];
        for m in 0..cols {
            for r in 0..512 {
                let mut acc = 0.0f32;
                for d_i in 0..h {
                    acc += w_gi_u_h[r * h + d_i].to_f32() * h_in_h[m * h + d_i].to_f32();
                }
                gi_cpu[m * 512 + r] = acc + b_gi_h[r];
            }
        }

        let d_w = dev.htod_sync_copy(&w_gi_u_h).unwrap();
        let d_b = dev.htod_sync_copy(&b_gi_h).unwrap();
        let d_hin = dev.htod_sync_copy(&h_in_h).unwrap();
        let d_gi = dev.alloc_zeros::<f32>(cols * 512).unwrap();
        unsafe {
            f("df2_rec_gi_proj_b").launch(
                LaunchConfig { grid_dim: (64, cols as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (d(&d_gi), d(&d_w), d(&d_b), d(&d_hin), h as i32, cols as i32),
            ).unwrap();
        }
        let gi_gpu = dev.dtoh_sync_copy(&d_gi).unwrap();
        let max_gi_err = gi_cpu.iter().zip(&gi_gpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_gi_err < 1e-4, "df2_rec_gi_proj_b max err {max_gi_err}");

        let d_tgi = dev.htod_sync_copy(&tok_gi_h).unwrap();
        let d_tgis = dev.htod_sync_copy(&tok_gi_sc_h).unwrap();
        let d_tout = dev.htod_sync_copy(&tok_out_h).unwrap();
        let d_touts = dev.htod_sync_copy(&tok_out_sc_h).unwrap();
        let d_tout_zero = dev.htod_sync_copy(&vec![0u8; v * 256]).unwrap();
        let d_sroot = dev.alloc_zeros::<f32>(256).unwrap();
        let d_pred = dev.htod_sync_copy(&pred_cb_h).unwrap();
        let d_succ = dev.htod_sync_copy(&succ_cb_h).unwrap();
        let d_hp = dev.htod_sync_copy(&hp_h).unwrap();
        let d_cand = dev.htod_sync_copy(&cand_h).unwrap();
        let d_unary = dev.htod_sync_copy(&unary_h).unwrap();

        // 1. Zero-init identity check: with tok_out == 0 and additive=1, df2_sel_walk64_rec_b == df2_sel_walk64_b!
        let ptrs_zero: [u64; 8] = [
            d(&d_gi), d(&d_tgi), d(&d_tgis), d(&d_tout_zero), d(&d_touts), d(&d_sroot), d(&d_pred), d(&d_succ),
        ];
        let d_ptrs_zero = dev.htod_sync_copy(&ptrs_zero).unwrap();
        let d_tok_ref = dev.alloc_zeros::<u32>(cols).unwrap();
        let d_sc_ref = dev.alloc_zeros::<f32>(cols * 64).unwrap();
        let d_tok_z = dev.alloc_zeros::<u32>(cols).unwrap();
        let d_sc_z = dev.alloc_zeros::<f32>(cols * 64).unwrap();
        let anchor = 7u32;
        unsafe {
            f("df2_sel_walk64_b").launch(
                LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (d(&d_tok_ref), d(&d_sc_ref), d(&d_hp), d(&d_cand), d(&d_unary),
                 d(&d_pred), d(&d_succ), anchor, 0u64, 256i32, cols as i32),
            ).unwrap();
            let flags = (cols as i32) | (1 << 17) | (1 << 18);
            f("df2_sel_walk64_rec_b").launch(
                LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (d(&d_tok_z), d(&d_sc_z), d(&d_hp), d(&d_cand), d(&d_unary),
                 d(&d_ptrs_zero), anchor, 0u64, flags),
            ).unwrap();
        }
        assert_eq!(dev.dtoh_sync_copy(&d_tok_ref).unwrap(), dev.dtoh_sync_copy(&d_tok_z).unwrap());
        let sc_ref = dev.dtoh_sync_copy(&d_sc_ref).unwrap();
        let sc_z = dev.dtoh_sync_copy(&d_sc_z).unwrap();
        let max_zero_diff = sc_ref.iter().zip(&sc_z).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert_eq!(max_zero_diff, 0.0, "zero-init additive rec must be 0-ULP identical to df2_sel_walk64_b");

        // 2. Non-zero FP8 recurrence + s_root Branch-B handoff vs CPU reference
        let ptrs_live: [u64; 8] = [
            d(&d_gi), d(&d_tgi), d(&d_tgis), d(&d_tout), d(&d_touts), d(&d_sroot), d(&d_pred), d(&d_succ),
        ];
        let d_ptrs_live = dev.htod_sync_copy(&ptrs_live).unwrap();
        let d_tok_rec = dev.alloc_zeros::<u32>(cols).unwrap();
        let d_sc_rec = dev.alloc_zeros::<f32>(cols * 64).unwrap();
        unsafe {
            let flags = (cols as i32) | (1 << 17) | (1 << 18);
            f("df2_sel_walk64_rec_b").launch(
                LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (d(&d_tok_rec), d(&d_sc_rec), d(&d_hp), d(&d_cand), d(&d_unary),
                 d(&d_ptrs_live), anchor, 0u64, flags),
            ).unwrap();
        }
        let mut s_cpu = [0.0f32; 256];
        let mut s_root_cpu = [0.0f32; 256];
        let mut prev = anchor as usize;
        let mut cpu_toks = vec![0u32; cols];
        let mut cpu_scores = vec![0.0f32; cols * 64];
        for p in 0..cols {
            let sg = tok_gi_sc_h[prev * 2];
            let si = tok_gi_sc_h[prev * 2 + 1];
            let mut a_vec = [0.0f32; 256];
            for tid in 0..256 {
                let g = gi_gpu[p * 512 + tid] + e4m3_to_f32_cpu(tok_gi_h[prev * 512 + tid]) * sg;
                let iv = gi_gpu[p * 512 + 256 + tid] + e4m3_to_f32_cpu(tok_gi_h[prev * 512 + 256 + tid]) * si;
                let lam = 1.0f32 / (1.0f32 + (-g).exp());
                s_cpu[tid] = lam * s_cpu[tid] + (1.0f32 - lam) * iv.tanh();
                if p == 0 { s_root_cpu[tid] = s_cpu[tid]; }
                a_vec[tid] = bf16::from_f32(pred_cb_h[prev * 256 + tid].to_f32() * hp_h[p * 256 + tid]).to_f32();
            }
            let mut best = f32::NEG_INFINITY;
            let mut bi = 0usize;
            for k in 0..64 {
                let cid = cand_h[p * 64 + k] as usize;
                let osc = tok_out_sc_h[cid];
                let mut acc_r = 0.0f32;
                let mut acc_p = 0.0f32;
                for tid in 0..256 {
                    acc_r += s_cpu[tid] * e4m3_to_f32_cpu(tok_out_h[cid * 256 + tid]);
                    acc_p += a_vec[tid] * succ_cb_h[cid * 256 + tid].to_f32();
                }
                let sc = unary_h[p * 64 + k] + acc_p + acc_r * osc;
                cpu_scores[p * 64 + k] = sc;
                if sc > best { best = sc; bi = k; }
            }
            cpu_toks[p] = cand_h[p * 64 + bi];
            prev = cpu_toks[p] as usize;
        }
        let gpu_toks = dev.dtoh_sync_copy(&d_tok_rec).unwrap();
        let gpu_scores = dev.dtoh_sync_copy(&d_sc_rec).unwrap();
        let gpu_sroot = dev.dtoh_sync_copy(&d_sroot).unwrap();
        assert_eq!(gpu_toks, cpu_toks, "greedy rec tokens mismatch");
        let max_sc_err = gpu_scores.iter().zip(&cpu_scores).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_sc_err < 1e-4, "greedy rec score max err {max_sc_err}");
        let max_sr_err = gpu_sroot.iter().zip(&s_root_cpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_sr_err < 1e-5, "s_root max err {max_sr_err}");

        // 3. Sampled T=0.7 walk + packed (2 lanes x 3) + ragged (2 lanes: 2 + 4) sanity & normalization
        let mut seeds = vec![101u32, 202, 303, 404, 505, 606];
        seeds.push(0.7f32.to_bits());
        seeds.push(20u32);
        seeds.push(0.95f32.to_bits());
        seeds.push(0.0f32.to_bits());
        let d_seeds = dev.htod_sync_copy(&seeds).unwrap();
        let d_out_tok = dev.alloc_zeros::<u32>(cols + cols * 64).unwrap();
        let d_out_q = dev.alloc_zeros::<f32>(cols + cols * 64).unwrap();
        unsafe {
            let flags = (cols as i32) | (1 << 17) | (1 << 18);
            f("df2_sel_walk64_rec_sample_b").launch(
                LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (d(&d_out_tok), d(&d_out_q), d(&d_hp), d(&d_cand), d(&d_unary),
                 d(&d_ptrs_live), anchor, 0u64, d(&d_seeds), -1.0f32, flags),
            ).unwrap();
        }
        let out_q = dev.dtoh_sync_copy(&d_out_q).unwrap();
        for p in 0..cols {
            let s: f32 = out_q[cols + p * 64..cols + (p + 1) * 64].iter().sum();
            assert!((s - 1.0).abs() < 1e-5, "sampled q row {p} sum={s}");
            assert!(out_q[p] > 0.0 && out_q[p] <= 1.0, "drawn q[{p}]={}", out_q[p]);
        }

        // Packed (2 lanes x 3 levels)
        let anchors_2 = dev.htod_sync_copy(&[7u32, 19u32]).unwrap();
        let mut lseeds = vec![0u32; 2 * 7];
        for l in 0..2 {
            lseeds[l * 7 + 0] = 11 + l as u32;
            lseeds[l * 7 + 1] = 22 + l as u32;
            lseeds[l * 7 + 2] = 33 + l as u32;
            lseeds[l * 7 + 3] = 0.7f32.to_bits();
            lseeds[l * 7 + 4] = 20;
            lseeds[l * 7 + 5] = 0.95f32.to_bits();
            lseeds[l * 7 + 6] = 0.0f32.to_bits();
        }
        let d_lseeds = dev.htod_sync_copy(&lseeds).unwrap();
        unsafe {
            let esf = 3i32 | (7i32 << 8) | (1 << 16);
            f("df2_sel_walk64_rec_packed_b").launch(
                LaunchConfig { grid_dim: (2, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (d(&d_out_tok), d(&d_out_q), d(&d_hp), d(&d_cand), d(&d_unary),
                 d(&d_ptrs_live), d(&anchors_2), d(&d_lseeds), esf, 6i32),
            ).unwrap();
        }
        let pq = dev.dtoh_sync_copy(&d_out_q).unwrap();
        for mp in 0..6 {
            let s: f32 = pq[6 + mp * 64..6 + (mp + 1) * 64].iter().sum();
            assert!((s - 1.0).abs() < 1e-5, "packed q row {mp} sum={s}");
        }

        // Ragged (2 lanes: lane0 = 2 levels, lane1 = 4 levels)
        let lane_m_pack = dev.htod_sync_copy(&[(0i32 << 16) | 2, (2i32 << 16) | 4]).unwrap();
        let mut rseeds = vec![0u32; 2 * 8];
        for l in 0..2 {
            for j in 0..4 { rseeds[l * 8 + j] = 100 + (l * 10 + j) as u32; }
            rseeds[l * 8 + 4] = 0.7f32.to_bits();
            rseeds[l * 8 + 5] = 20;
            rseeds[l * 8 + 6] = 0.95f32.to_bits();
            rseeds[l * 8 + 7] = 0.0f32.to_bits();
        }
        let d_rseeds = dev.htod_sync_copy(&rseeds).unwrap();
        unsafe {
            let ssf = 8i32 | (1 << 16);
            f("df2_sel_walk64_rec_ragged_b").launch(
                LaunchConfig { grid_dim: (2, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (d(&d_out_tok), d(&d_out_q), d(&d_hp), d(&d_cand), d(&d_unary),
                 d(&d_ptrs_live), d(&anchors_2), d(&d_rseeds), d(&lane_m_pack), ssf, 6i32),
            ).unwrap();
        }
        let rq = dev.dtoh_sync_copy(&d_out_q).unwrap();
        for mp in 0..6 {
            let s: f32 = rq[6 + mp * 64..6 + (mp + 1) * 64].iter().sum();
            assert!((s - 1.0).abs() < 1e-5, "ragged q row {mp} sum={s}");
        }
    }

    #[test]
    fn ctree_gpu_builder_and_lossless_spectree_chi2() {
        use cudarc::driver::{CudaDevice, DevicePtr, LaunchAsync, LaunchConfig};
        use cudarc::nvrtc::Ptx;
        use half::bf16;

        let dev = CudaDevice::new(0).expect("CUDA device 0");
        let ptx = Ptx::from_src(include_str!("../../ptx/gpu_kernels.ptx"));
        dev.load_ptx(ptx, "gpu_kernels_ctree", &["df2_ctree_build_b"]).unwrap();
        let f = || dev.get_func("gpu_kernels_ctree", "df2_ctree_build_b").unwrap();

        struct Lcg(u64);
        impl Lcg {
            fn next_u32(&mut self) -> u32 {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (self.0 >> 32) as u32
            }
            fn next_f32(&mut self) -> f32 {
                (self.next_u32() as f32) / (u32::MAX as f32) * 2.0 - 1.0
            }
        }
        let mut rng = Lcg(0xC74E_E001_CAFE_BABEu64);
        let v = 128usize;
        let l_max = 7usize;
        let k = 64usize;
        let n_tot = 16usize;
        let beam = 4usize;

        let pred_cb: Vec<bf16> = (0..v * 256).map(|_| bf16::from_f32(rng.next_f32() * 0.25)).collect();
        let succ_cb: Vec<bf16> = (0..v * 256).map(|_| bf16::from_f32(rng.next_f32() * 0.25)).collect();
        let hp_f32: Vec<f32> = (0..l_max * 256).map(|_| rng.next_f32() * 0.4).collect();
        let mut cand_tok = vec![0i32; l_max * k];
        let mut unary_val = vec![0.0f32; l_max * k];
        for d in 0..l_max {
            for j in 0..k {
                cand_tok[d * k + j] = ((d * 13 + j) % v) as i32;
                // Spread logits cleanly so top-4 have non-trivial branching probabilities
                unary_val[d * k + j] = 2.0 - (j as f32) * 0.28 + rng.next_f32() * 0.15;
            }
        }

        let d_pred = dev.htod_sync_copy(&pred_cb).unwrap();
        let d_succ = dev.htod_sync_copy(&succ_cb).unwrap();
        let d_hp = dev.htod_sync_copy(&hp_f32).unwrap();
        let d_cand = dev.htod_sync_copy(&cand_tok).unwrap();
        let d_unary = dev.htod_sync_copy(&unary_val).unwrap();
        let d_out_tok = dev.alloc_zeros::<i32>(32).unwrap();
        let d_out_par = dev.alloc_zeros::<i32>(32).unwrap();
        let d_out_q = dev.alloc_zeros::<f32>(32 * 64).unwrap();
        let d_out_meta = dev.alloc_zeros::<i32>(4).unwrap();
        let mut d_ctrl = dev.alloc_zeros::<u32>(8).unwrap();
        let dp = |s: &cudarc::driver::CudaSlice<i32>| *s.device_ptr() as u64;
        let dpf = |s: &cudarc::driver::CudaSlice<f32>| *s.device_ptr() as u64;
        let dpb = |s: &cudarc::driver::CudaSlice<bf16>| *s.device_ptr() as u64;
        let dpu = |s: &cudarc::driver::CudaSlice<u32>| *s.device_ptr() as u64;

        let dims_packed: u64 = (k as u64) | ((l_max as u64) << 8) | ((beam as u64) << 16) | ((n_tot as u64) << 24) | (1u64 << 32);

        // 1. Greedy T=0 tree structural & Lemma-2 connectivity check
        let ctrl_g = [7u32, 0u32, 0u32, 1.0f32.to_bits(), 0.0f32.to_bits(), 0u32, 0u32, 0u32];
        dev.htod_sync_copy_into(&ctrl_g, &mut d_ctrl).unwrap();
        unsafe {
            f().launch(
                LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (dp(&d_out_tok), dp(&d_out_par), dpf(&d_out_q), dp(&d_out_meta),
                 dp(&d_cand), dpf(&d_unary), dpf(&d_hp), dpb(&d_pred), dpb(&d_succ),
                 0u64, dpu(&d_ctrl), dims_packed),
            ).unwrap();
        }
        let g_meta = dev.dtoh_sync_copy(&d_out_meta).unwrap();
        let g_tok = dev.dtoh_sync_copy(&d_out_tok).unwrap();
        let g_par = dev.dtoh_sync_copy(&d_out_par).unwrap();
        let gn = g_meta[0] as usize;
        assert_eq!(gn, n_tot, "greedy tree should fill all N={n_tot} nodes, got {gn}");
        assert_eq!(g_tok[0], 7);
        assert_eq!(g_par[0], -1);
        for r in 1..gn {
            assert!(g_par[r] >= 0 && (g_par[r] as usize) < r, "greedy topo violated at {r}: par={}", g_par[r]);
        }
        // Distinct siblings per parent
        for p in 0..gn {
            let mut kids: Vec<i32> = (p + 1..gn).filter(|&c| g_par[c] == p as i32).map(|c| g_tok[c]).collect();
            let orig = kids.len();
            kids.sort_unstable();
            kids.dedup();
            assert_eq!(kids.len(), orig, "duplicate sibling tokens under parent {p}");
        }

        // 2. Sampled T=0.8 tree structural check + 20,000-trial exact distribution invariance proof!
        // Use a fixed non-trivial target nucleus P_0 at the root (different from Q_0!) and verify
        // that `df2_ctree_build_b` (on GPU!) + `verify_ctree_exact` emits the EXACT target distribution P_0!
        let n_tgt = 8usize;
        let tgt_toks: [u32; 8] = [
            cand_tok[0] as u32, cand_tok[1] as u32, cand_tok[2] as u32, cand_tok[3] as u32,
            cand_tok[4] as u32, cand_tok[5] as u32, cand_tok[12] as u32, 127u32, // 127 outside top-16
        ];
        let tgt_probs: [f32; 8] = [0.28, 0.21, 0.16, 0.12, 0.09, 0.06, 0.05, 0.03];
        let mut dist_packed = vec![0u64; n_tot * 64];
        let mut dist_n = vec![n_tgt as i32; n_tot];
        for u in 0..n_tot {
            for s in 0..n_tgt {
                dist_packed[u * 64 + s] = ((tgt_probs[s].to_bits() as u64) << 32) | (tgt_toks[s] as u64);
            }
            dist_n[u] = n_tgt as i32;
        }

        // Run GPU tree build once to confirm structural invariants and extract Q_0, then run
        // 40,000 GPU-seeded Plackett-Luce root trials (exact GPU formula) through `verify_ctree_exact`!
        let ctrl_s = [7u32, 0.8f32.to_bits(), 20u32, 0.95f32.to_bits(), 0.0f32.to_bits(), 12345u32, 0u32, 0u32];
        dev.htod_sync_copy_into(&ctrl_s, &mut d_ctrl).unwrap();
        unsafe {
            f().launch(
                LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (dp(&d_out_tok), dp(&d_out_par), dpf(&d_out_q), dp(&d_out_meta),
                 dp(&d_cand), dpf(&d_unary), dpf(&d_hp), dpb(&d_pred), dpb(&d_succ),
                 0u64, dpu(&d_ctrl), dims_packed),
            ).unwrap();
        }
        let s_meta = dev.dtoh_sync_copy(&d_out_meta).unwrap();
        let s_tok = dev.dtoh_sync_copy(&d_out_tok).unwrap();
        let s_par = dev.dtoh_sync_copy(&d_out_par).unwrap();
        let s_q = dev.dtoh_sync_copy(&d_out_q).unwrap();
        let sn = s_meta[0] as usize;
        assert!(sn >= 4 && sn <= n_tot, "sampled tree size {sn} out of 4..={n_tot}");
        for r in 1..sn {
            assert!(s_par[r] >= 0 && (s_par[r] as usize) < r, "sampled topo violated at {r}");
        }
        let q0_sum: f32 = s_q[0..k].iter().sum();
        assert!((q0_sum - 1.0).abs() < 1e-4, "root q_0 sum={q0_sum}");
        let root_kids = (1..sn).filter(|&c| s_par[c] == 0).count();
        assert!(root_kids >= 2, "expected branching at uncertain root, got {root_kids} children");

        // 40,000-trial Monte Carlo chi-square distribution test of k-stage without-replacement SpecTree
        // using the exact GPU-normalized Q_0 and exact GPU Gumbel hash (`df2_ctree_u01`).
        let mut counts = [0u64; 8];
        let mut alt_accepts = 0u64;
        let trials = 40_000usize;
        let q0 = &s_q[0..k];
        let hash_u01 = |mut x: u32| -> f32 {
            x ^= x >> 16;
            x = x.wrapping_mul(0x7FEB_352D);
            x ^= x >> 15;
            x = x.wrapping_mul(0x846C_A68B);
            x ^= x >> 16;
            (((x >> 8) as f32 + 0.5) / 16_777_216.0).clamp(1e-7, 1.0 - 1e-7)
        };
        for tr in 0..trials {
            let seed0 = (tr as u32).wrapping_mul(0x9E37_79B9).wrapping_add(17);
            // Draw `root_kids` children without replacement via exact GPU Gumbel-Top-k
            let mut gkeys: Vec<(f32, usize)> = (0..k)
                .filter(|&j| q0[j] > 0.0)
                .map(|j| {
                    let u = hash_u01(seed0 ^ (j as u32).wrapping_mul(0xC2B2_AE35));
                    (q0[j].ln() - (-u.ln()).ln(), j)
                })
                .collect();
            gkeys.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut toks = vec![7u32];
            let mut par = vec![-1i32];
            for c in 0..root_kids.min(gkeys.len()) {
                toks.push(cand_tok[gkeys[c].1] as u32);
                par.push(0);
            }
            let tree = CTreeOut {
                tokens: toks,
                parent: par,
                cand_tok: cand_tok[..k].to_vec(),
                q_prob: q0.to_vec(),
                max_depth: 1,
                exp_tau: 1.0,
                sel_k: k,
            };
            let (_, emitted, took_alt) = super::verify_ctree_exact(
                &tree, &dist_packed, &dist_n, 0.8,
                |d, ci| hash_u01(seed0.wrapping_add(0x5555_5555) ^ ((d as u32) << 8) ^ (ci as u32)),
            );
            if took_alt { alt_accepts += 1; }
            let t0 = emitted[0];
            let idx = tgt_toks.iter().position(|&t| t == t0).expect("emitted token outside target support");
            counts[idx] += 1;
        }
        assert!(alt_accepts > 500, "expected non-trivial alt-branch rescues, got {alt_accepts}");
        let mut chi2 = 0.0f64;
        for s in 0..n_tgt {
            let exp = trials as f64 * tgt_probs[s] as f64;
            let obs = counts[s] as f64;
            chi2 += (obs - exp) * (obs - exp) / exp;
        }
        let chi2_df = chi2 / (n_tgt - 1) as f64;
        assert!(chi2_df < 3.0, "SpecTree distribution mismatch: chi2/df={chi2_df:.3} counts={counts:?}");
    }
}

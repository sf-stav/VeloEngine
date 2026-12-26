//! Construction, setters and the run loops of the scheduler: `new`/`with_df2`, the TP head/mirror loops and `run_spec_bench`.
//! Another `impl BatchScheduler` block (file map in `mod.rs`); the methods keep their exact text.
//! Binding invariants: greedy MTP stays bitwise lossless; spec gating is per source (AGENTS.md section 4).

use super::*;

impl BatchScheduler {
    pub fn new(gpu: GpuModel, max_batch: usize, kv_stride: usize, eos: Vec<u32>,
               rx: mpsc::UnboundedReceiver<BatchRequest>,
               mtp: MtpPolicy, prefix_cache: bool, ngram_draft: usize, tree_draft: bool, mtp_lanes: bool) -> anyhow::Result<Self> {
        BatchScheduler::with_df2(gpu, max_batch, kv_stride, eos, rx, mtp, prefix_cache,
                                 ngram_draft, tree_draft, mtp_lanes,
                                 None, None, None, None, None, None, None)
    }

    /// P11 W5a: the --prefill-sched inline escape (default false = the cursor schedule).
    pub fn set_pf_inline(&mut self, on: bool) { self.pf_inline = on; }

    /// Wave D2: install model thinking-budget markers (SPMD-synced via `TpConfig`).
    pub fn set_think_markers(&mut self, m: Option<crate::think_budget::Markers>) {
        self.think_markers = m;
    }

    /// Wave D2: install streaming loop detector config `(window, min_reps)` (SPMD-synced via `TpConfig`).
    pub fn set_loop_detect(&mut self, ld: Option<(usize, usize)>) {
        self.loop_detect = ld;
    }

    /// P3(b) L1: set the prose-lane routing (default `false` = rq sampled selector; `true` =
    /// greedy drafts for General-domain requests under `DFlash2Auto`).
    pub fn set_prose_lane_greedy(&mut self, on: bool) {
        self.prose_lane_greedy = on;
    }

    /// DF2_CARRY: `--df2-carry on|off` (default ON for DWarp, OFF for stock DFlash2). SPMD:
    /// ships on TpConfig, so every rank resolves the same value and makes the same admit choice.
    /// When `on && prefix_cache && max_batch > 1`, also enables `Df2Round`'s lazy per-slot ring
    /// bank so interleaved multi-session traffic never evicts cached DWarp rings back to MTP.
    pub fn set_df2_carry(&mut self, on: bool) {
        self.df2_carry_enabled = on;
        if on && self.prefix_cache {
            if let Some(df2) = self.df2.as_mut() {
                df2.enable_slot_ring_bank(self.max_batch.max(1));
            }
        }
    }

    /// S5F: `new` + the DFlash2 round (loaded by the caller; `None` = absent/failed artifact → the
    /// source falls back to MTP per the standing directive) and its tap-sink twins.
    pub fn with_df2(mut gpu: GpuModel, max_batch: usize, kv_stride: usize, eos: Vec<u32>,
                    rx: mpsc::UnboundedReceiver<BatchRequest>,
                    mtp: MtpPolicy, prefix_cache: bool, ngram_draft: usize, tree_draft: bool,
                    mtp_lanes: bool,
                    mut df2: Option<crate::dflash2::round::Df2Round>,
                    df2_sink: Option<std::sync::Arc<crate::dflash2::capture::Df2TapSink>>,
                    df2_prime: Option<std::sync::Arc<crate::dflash2::capture::Df2PrimeSink>>,
                    mut dspark: Option<crate::dspark::round::DsparkRound>,
                    dspark_sink: Option<std::sync::Arc<crate::dflash2::capture::Df2TapSink>>,
                    dspark_prime: Option<std::sync::Arc<crate::dflash2::capture::Df2PrimeSink>>,
                    step_dump: Option<crate::dflash2::stepdump::StepDump>) -> anyhow::Result<Self> {
        use anyhow::Context;
        let abort_tp = |res: anyhow::Result<()>| -> anyhow::Result<()> {
            if res.is_err() && gpu.tp_world() > 1 {
                crate::net::abort_link();
            }
            res
        };
        // When MTP is on, reserve one extra physical slot as a shared GDN-rollback snapshot target
        // (MTP lanes run one at a time, so a single snapshot slot suffices). It is never assigned to
        // a lane; `copy_gdn_slot(state, phys, snapshot_slot)` snapshots before verify, the reverse
        // restores on partial reject.
        // Reserve the snapshot slot whenever the model HAS an MTP head, not merely when MTP is
        // currently active: the policy can switch MTP on later and the slot must already exist.
        let mtp_has_head = mtp.head_present();
        // Size for the DEEPEST depth the policy may choose, not the one it opens at — the policy
        // re-picks depth from live acceptance every window, and a buffer sized to the initial depth
        // would be silently overrun the moment it went deeper.
        let mtp_depth = crate::gpu::MAX_AUTO_DEPTH;
        // ONE checkpoint slot per verify column we might roll back to: nacc can be 0..depth-2, so
        // we need depth-1 of them, contiguous from `mtp_snapshot_slot`. Placed AFTER live lanes +
        // optional prefix/ring/audit slots so zero-checkpoint read-only GDN verify (`gdn_ro`) can
        // omit the trailing verify-only `s_state` band while keeping identical slot indices for all
        // live, prompt-ckpt, ring-ckpt, and audit slots!
        // PLAN/25 Phase 1: the DFlash2 TREE lane can engage lazily on any scheduler that carries
        // the DF2 round (e.g. the lossless probe switches sources per job), and its verify writes
        // per-column GDN checkpoints for up to MAX_VERIFY columns — size the band for that
        // capability whenever the round is present, not just when the source is the tree.
        let src_is_tree = matches!(mtp.spec_source(), SpecSource::DFlash2Tree);
        // P14: the DFlash v1 lane (--spec-source dflash) verifies the artifact's WHOLE block — for
        // the 3.6-35B drafter that is `1 + (block-1)` = 16 columns, exactly MAX_VERIFY — and the GDN
        // scan writes one checkpoint per column at `mtp_snapshot_slot + t`, t < n-1, with no bounds
        // check (`kernels/gpu_batch.cu:1299`, `:4120`). Sized off `mtp_depth` (8 ⇒ 7 checkpoints) the
        // 16-column verify overran the band by 8 slots per GDN layer: every emitted token came back
        // token 0 (`!`) because the verify's own logits were computed from corrupted state, at ~400
        // tok/s wall — the "step speed without acceptance is not a result" signature
        // (HANDOFF 2026-09-12). Capability, not current source: the v1 lane can engage on ANY
        // scheduler that carries the artifact (the probe/harness flip sources per job), exactly the
        // rule the DF2 tree already follows. `install_dflash_lane` runs after construction, so the
        // capability is detected from the artifact's presence OR the resolved source.
        let dflash_v1 = matches!(mtp.spec_source(), SpecSource::DFlash)
            || crate::draft_dir_env().is_some();
        // The band below is sized MAX_VERIFY; a block constant WIDER than that would make the v1
        // verify overrun it. Compile-time, not a boot warning: this relation is a property of two
        // constants, and a silent runtime warning is exactly the class of notice nobody reads.
        const _: () = assert!(crate::dflash::MAX_BLOCK <= crate::gpu::MAX_VERIFY,
            "DFlash MAX_BLOCK must not exceed MAX_VERIFY: the v1 verify width is bounded by \
             MAX_VERIFY (past it the verify leaves the batch-invariant path) and the GDN \
             checkpoint band is sized MAX_VERIFY");
        // COPY27B: resolve --copy-span for this trunk boot (one line; off = None and nothing below
        // changes). A copy round verifies up to MAX_VERIFY columns, so it needs the full checkpoint band.
        let copy_arm = crate::exl3_serve::copy_span_resolve_trunk(
            (gpu.tp_world().max(1)) as usize, (mtp_has_head || df2.is_some()) && mtp.ext_active());
        // ULTRA2: --copy-span-lanes is EXL3-only; asked here = one boot line + velogb10_copy_span_lanes_state 5 and
        // the fallback counter (never a refusal). Not asked = nothing (no state, no line).
        let _ = crate::copy_lanes::resolve_other_server();
        let copy_rec = if crate::suffix_draft::enabled()
            && crate::opts::choice(crate::opt!("history-drafts")) != "off"
            && gpu.tp_world() <= 1
        {
            let ident = crate::copy_record::Identity::from_tokenizer_bytes(
                gpu.cfg().vocab_size.to_le_bytes().as_slice(),
                gpu.cfg().vocab_size as u32,
            );
            Some(crate::copy_record::CopyRecord::memory(ident, 16 << 20, false))
        } else {
            None
        };
        // Dynamic verify checkpoint sizing: `MAX_VERIFY = 128` allows 32 concurrent lanes x d=4
        // (and 16 concurrent DWarp-v2 lanes up to d=8), while low-concurrency (`max_batch <= 2`)
        // keeps `n_ckpt = 16` (or 32 for tree) so it pays ZERO extra GDN state VRAM.
        let min_verify_live = if df2.is_some() && src_is_tree {
            32usize.min(crate::gpu::MAX_VERIFY)
        } else {
            16usize.min(crate::gpu::MAX_VERIFY)
        };
        let per_lane_cap = if df2.is_some() { mtp_depth.max(8) } else { mtp_depth.max(4) };
        let discrete_20g_cap = if !crate::memwatch::is_integrated_uma()
            && gpu.tp_world() <= 1
            && crate::memwatch::device_mem_info().is_some_and(|(_, tot)| tot <= (20u64 << 30))
        {
            64usize.min(crate::gpu::MAX_VERIFY)
        } else {
            crate::gpu::MAX_VERIFY
        };
        let max_verify_live_init = if mtp_lanes || (df2.is_some() && max_batch >= 2) {
            (max_batch * per_lane_cap).clamp(min_verify_live, discrete_20g_cap)
        } else {
            min_verify_live
        };
        let uses_full_ckpt_band = df2.is_some() || dspark.is_some() || tree_draft || mtp_lanes
            || src_is_tree || dflash_v1 || copy_arm.is_some();
        let has_spec_ckpt = mtp_has_head || dflash_v1 || df2.is_some() || dspark.is_some() || copy_arm.is_some();
        let ring_ckpt_k = ring_ckpt_k_for_batch(max_batch);
        let audit_on = crate::opts::var(crate::opt!("mtp-lossless-audit")).is_ok();
        let audit_on = if audit_on && gpu.tp_world() > 1 {
            crate::reprintln!("[lossless-audit] REFUSED under TP={} — the shadow decode is single-node SPMD; run the audit at TP=1",
                      gpu.tp_world());
            false
        } else { audit_on };
        let lazy_no_gb_discrete = !crate::memwatch::is_integrated_uma()
            && gpu.tp_world() <= 1
            && !audit_on
            && crate::kv_vmm::requested_mode() == Some(crate::kv_vmm::Mode::Lazy)
            && crate::kv_vmm::pool_bytes_from_opts().is_none();
        let mut kv_pool_req = if lazy_no_gb_discrete {
            Some(crate::gpu::KvPoolRequest {
                mode: crate::kv_vmm::Mode::Lazy,
                pool_bytes: None,
            })
        } else {
            super::kv_pool::kv_pool_resolve(&gpu, audit_on)
        };
        let defer_mtp_kv = mtp_has_head
            && df2.is_some()
            && is_df2_src(mtp.spec_source());
        let boot_headroom = crate::memwatch::default_boot_headroom_bytes(gpu.tp_world() <= 1);
        // Wave 4D: Allocate `df2_sink_tree` BEFORE discrete lazy-KV sizing so its `MAX_VERIFY`-column
        // device buffer (~32 MiB) is already reflected in `device_available_bytes()`!
        let df2_sink_tree = if df2.is_some()
            && (matches!(mtp.spec_source(), SpecSource::DFlash2Tree)
                || copy_arm.is_some()
                || max_batch > 1
                || crate::opts::var(crate::opt!("df2-ctree")).map(|v| v != "off").unwrap_or(false))
        {
            Some(std::sync::Arc::new(crate::dflash2::capture::Df2TapSink::new_cols(gpu.dev(), crate::gpu::MAX_VERIFY)))
        } else { None };
        // Zero-checkpoint read-only GDN verify (`gdn_ro` + deferred rank-1 journal): covers all
        // serving chain, 2-branch Pivot-Tree, and uniform/ragged forest verify paths (DWarp-v2,
        // MTP, GaaD, copy-span, DSpark, DFlash v1), letting `s_state` omit the trailing `n_ckpt`
        // verify-only checkpoint band (`~3.84 GiB` reclaimed at `n_ckpt = 64` on 35B -> unlocks
        // full `max_verify_live = 64` packed `c=16x4` / `c=32x2` on 32 GiB discrete GPUs!).
        let s_state_ro_only = gpu.gdn_forest_replay_enabled()
            && !audit_on
            && step_dump.is_none()
            && !tree_draft
            && !src_is_tree;
        // Pre-initialize GDN read-only forest replay & deferred journal slabs (~430 MiB on 35B)
        // UPFRONT before discrete KV-pool sizing so their device footprint is already reflected
        // in `device_available_bytes()` and can never fail lazily on the first request!
        if s_state_ro_only {
            let _ = gpu.gdn_forest_replay();
        }
        // On discrete TP=1 GPUs, if eager KV allocation for `max_batch x kv_stride` overflows
        // usable VRAM (or `--kv-pool lazy` was passed without `--kv-pool-gb`), auto-size a 2 MiB-page
        // lazy VMM KV pool from the remaining VRAM budget so all 32 concurrent lanes and full 256K+
        // virtual context windows boot cleanly without eager OOM.
        if !crate::memwatch::is_integrated_uma()
            && gpu.tp_world() <= 1
            && !audit_on
            && crate::opts::var(crate::opt!("kv-pool")).ok().as_deref() != Some("off")
        {
            let need_auto_lazy = match kv_pool_req {
                Some(crate::gpu::KvPoolRequest { mode: crate::kv_vmm::Mode::Lazy, pool_bytes: None }) => true,
                None => {
                    if let Some(avail) = crate::memwatch::device_available_bytes() {
                        let usable = avail.saturating_sub(boot_headroom);
                        let n_ck = if has_spec_ckpt {
                            if uses_full_ckpt_band { max_verify_live_init } else { mtp_depth.saturating_sub(1).max(1) }
                        } else {
                            0
                        };
                        let p_slots = if prefix_cache { max_batch * (1 + ring_ckpt_k) } else { 0 };
                        let s_base = max_batch + p_slots;
                        let n_st = s_base + n_ck;
                        let n_s_st = if s_state_ro_only { s_base } else { n_st };
                        let eager_min = gpu.estimate_boot_state_bytes_split(
                            max_batch, n_st, n_s_st, kv_stride, None, mtp_has_head, defer_mtp_kv, max_batch,
                        );
                        eager_min > usable
                    } else {
                        false
                    }
                }
                _ => false,
            };
            if need_auto_lazy {
                if let Some(avail) = crate::memwatch::device_available_bytes() {
                    let usable = avail.saturating_sub(boot_headroom);
                    let n_ck = if has_spec_ckpt {
                        if uses_full_ckpt_band { max_verify_live_init } else { mtp_depth.saturating_sub(1).max(1) }
                    } else {
                        0
                    };
                    let p_slots = if prefix_cache { max_batch * (1 + ring_ckpt_k) } else { 0 };
                    let s_base = max_batch + p_slots;
                    let n_st = s_base + n_ck;
                    let n_s_st = if s_state_ro_only { s_base } else { n_st };
                    let zero_pool = Some(crate::gpu::KvPoolRequest {
                        mode: crate::kv_vmm::Mode::Lazy,
                        pool_bytes: Some(0),
                    });
                    let non_kv_b = gpu.estimate_boot_state_bytes_split(
                        max_batch, n_st, n_s_st, kv_stride, zero_pool, mtp_has_head, defer_mtp_kv, max_batch,
                    );
                    let eager_b = gpu.estimate_boot_state_bytes_split(
                        max_batch, n_st, n_s_st, kv_stride, None, mtp_has_head, defer_mtp_kv, max_batch,
                    );
                    let full_kv_only = eager_b.saturating_sub(non_kv_b);
                    // On <= 20 GiB discrete GPUs, `boot_headroom` is already 512 MiB (`Pool` is
                    // capped at 256 MiB and trimmed between prefill windows); adding 256 MiB slack
                    // reserves 768 MiB total post-KV headroom (eliminating `Pool` OOM retries across
                    // 4K prefill chunks & `c=16..32`) while giving `KvVmm` ~0.52-0.70 GiB for
                    // 45K-80K long-context prompts and `--prefix-cache` aux GDN checkpoints.
                    let is_tight_discrete = crate::memwatch::device_mem_info()
                        .map_or(false, |(_, total)| total <= (20u64 << 30));
                    let slack = if is_tight_discrete {
                        256u64 << 20
                    } else {
                        576u64 << 20
                    };
                    let budget_for_pool = usable.saturating_sub(non_kv_b).saturating_sub(slack);
                    let page = crate::kv_vmm::PAGE as u64;
                    let auto_bytes = (budget_for_pool.min(full_kv_only) / page) * page;
                    if auto_bytes >= (64u64 << 20) {
                        kv_pool_req = Some(crate::gpu::KvPoolRequest {
                            mode: crate::kv_vmm::Mode::Lazy,
                            pool_bytes: Some(auto_bytes as usize),
                        });
                        crate::boot_report::notice(&format!(
                            "discrete VRAM: auto-sized --kv-pool lazy to {:.2} GiB ({} lanes x {} ctx virtual planes; \
                             eager KV would require {:.2} GiB)",
                            auto_bytes as f64 / (1u64 << 30) as f64,
                            max_batch,
                            kv_stride,
                            full_kv_only as f64 / (1u64 << 30) as f64,
                        ));
                    }
                }
            }
        }
        let layout_for = |mv: usize| -> (usize, usize, usize, usize, usize, usize, usize, usize, u64) {
            let n_ckpt = if has_spec_ckpt {
                if uses_full_ckpt_band { mv } else { mtp_depth.saturating_sub(1).max(1) }
            } else { 0 };
            let prompt_ckpt_slot = max_batch;
            let ring_ckpt_slot = prompt_ckpt_slot + max_batch;
            let prefix_slots = if prefix_cache { max_batch * (1 + ring_ckpt_k) } else { 0 };
            let audit_slot = max_batch + prefix_slots;
            let s_base_slots = audit_slot + if audit_on { 1 } else { 0 };
            let mtp_snapshot_slot = s_base_slots;
            let n_state_slots = mtp_snapshot_slot + n_ckpt;
            let n_s_state_slots = if s_state_ro_only { s_base_slots } else { n_state_slots };
            let kv_alloc_slots = if audit_on { n_state_slots } else { max_batch };
            let need = gpu.estimate_boot_state_bytes_split(
                kv_alloc_slots,
                n_state_slots,
                n_s_state_slots,
                kv_stride,
                kv_pool_req,
                mtp_has_head,
                defer_mtp_kv,
                max_batch,
            );
            (n_ckpt, mtp_snapshot_slot, prompt_ckpt_slot, ring_ckpt_slot, n_state_slots, n_s_state_slots, audit_slot, kv_alloc_slots, need)
        };
        // On discrete GPUs, if the full 128-slot speculative checkpoint band overflows usable VRAM,
        // step `max_verify_live` down cleanly (128 -> 64 -> 32 -> 16) while preserving ALL requested
        // concurrent lanes (`max_batch` untouched) and full single/multi-lane DWarp + MTP speculation.
        // SPMD min-agreed across TP ranks.
        let mut max_verify_live = max_verify_live_init;
        if !crate::memwatch::is_integrated_uma() && uses_full_ckpt_band && max_verify_live_init > min_verify_live {
            if let Some(avail) = crate::memwatch::device_available_bytes() {
                let usable = avail.saturating_sub(boot_headroom);
                let mut local_mv = max_verify_live_init;
                for cand in [max_verify_live_init, 64, 32, min_verify_live] {
                    if cand > max_verify_live_init || cand < min_verify_live { continue; }
                    let need = layout_for(cand).8;
                    local_mv = cand;
                    if need <= usable {
                        break;
                    }
                }
                max_verify_live = Self::tp_verify_live_min_agree(&gpu, local_mv, min_verify_live)?;
                if max_verify_live < max_verify_live_init {
                    let saved_gib = layout_for(max_verify_live_init).8.saturating_sub(layout_for(max_verify_live).8) as f64 / (1024.0 * 1024.0 * 1024.0);
                    crate::boot_report::notice(&format!(
                        "discrete VRAM: sized speculative verify checkpoint band {max_verify_live_init} -> {max_verify_live} \
                         ({saved_gib:.2} GiB saved; all {max_batch} concurrent lanes preserved)"
                    ));
                }
            }
        }
        let (n_ckpt, mtp_snapshot_slot, prompt_ckpt_slot, ring_ckpt_slot, n_state_slots, n_s_state_slots, audit_slot, kv_alloc_slots, boot_need_bytes) =
            layout_for(max_verify_live);
        if s_state_ro_only && n_ckpt > 0 {
            let full_bytes = gpu.estimate_boot_state_bytes(
                kv_alloc_slots, n_state_slots, kv_stride, kv_pool_req, mtp_has_head, defer_mtp_kv, max_batch,
            );
            let saved_gib = full_bytes.saturating_sub(boot_need_bytes) as f64 / (1024.0 * 1024.0 * 1024.0);
            if saved_gib >= 0.05 {
                crate::reprintln!(
                    "[gdn-ro] zero-checkpoint read-only GDN verify ON: s_state={n_s_state_slots} slots \
                     (conv/ple={n_state_slots}, max_verify_live={max_verify_live}, net {saved_gib:.2} GiB VRAM reclaimed)"
                );
            }
        }
        if prefix_cache {
            eprintln!("[cache] prefix cache ON — prompt ckpt + ring {ring_ckpt_k}x{RING_CKPT_STRIDE} \
                       GDN checkpoints per slot ({n_s_state_slots} s_state / {n_state_slots} conv slots)");
        }
        crate::memwatch::phase(&format!("sched:pre-state slots={n_state_slots} s_slots={n_s_state_slots} kv_stride={kv_stride} max_batch={max_batch}"));
        abort_tp(crate::memwatch::check_boot_kv_fit(
            "trunk",
            max_batch,
            kv_stride,
            boot_need_bytes,
            boot_headroom,
        ))?;
        let mut state = match gpu.new_batch_state_pooled_split(kv_alloc_slots, n_state_slots, n_s_state_slots, kv_stride, kv_pool_req) {
            Ok(s) => s,
            Err(e) => {
                if gpu.tp_world() > 1 { crate::net::abort_link(); }
                return Err(e);
            }
        };
        // Report the serving allocation's KV bytes once, from the buffers that were just
        // allocated (excludes throwaway calibration/probe states). Under --kv-pool lazy,
        // report the PHYSICAL pool size (+ stock SealKV sink/tail rings) instead of the
        // reserved virtual address space.
        {
            use cudarc::driver::DeviceSlice;
            if let Some(p) = state.kv_pool.as_ref().filter(|p| p.lazy()) {
                let pool_b = p.vmm.lock().unwrap().pool_bytes() as u64;
                let rings_b: u64 = state.sealkv_layers.iter().flatten()
                    .map(|l| (l.k_sink.len() + l.v_sink.len() + l.k_tail.len() + l.v_tail.len()) as u64 * 2)
                    .sum();
                let qsa_aux_b: u64 = state.qsa_keys.iter().flatten().map(|s| s.len() as u64 * 2).sum::<u64>()
                    + state.qsa_pool_sc.iter().flatten().map(|s| s.len() as u64 * 4).sum::<u64>()
                    + state.qsa_ckpt_tail.iter().flatten().map(|s| s.len() as u64 * 2).sum::<u64>();
                crate::metrics::kv_pool_add_bytes(0, pool_b.saturating_add(rings_b));
                crate::metrics::kv_pool_add_bytes(1, qsa_aux_b);
            } else {
                let kv_bytes: u64 = state.k_cache.iter().chain(state.v_cache.iter()).flatten()
                    .map(|s| s.len() as u64 * 2).sum::<u64>()
                    + state.sealkv_layers.iter().flatten()
                        .map(|l| l.sealed_buf.len() as u64
                            + (l.k_sink.len() + l.v_sink.len() + l.k_tail.len() + l.v_tail.len()) as u64 * 2)
                        .sum::<u64>();
                let qsa_bytes: u64 = state.qsa_keys.iter().flatten().map(|s| s.len() as u64 * 2).sum::<u64>()
                    + state.qsa_pool.iter().flatten().map(|s| s.len() as u64 * 2).sum::<u64>()
                    + state.qsa_pool_q8.iter().flatten().map(|s| s.len() as u64).sum::<u64>()
                    + state.qsa_pool_sc.iter().flatten().map(|s| s.len() as u64 * 4).sum::<u64>()
                    + state.qsa_ckpt_tail.iter().flatten().map(|s| s.len() as u64 * 2).sum::<u64>();
                crate::metrics::kv_pool_add_bytes(0, kv_bytes);
                crate::metrics::kv_pool_add_bytes(1, qsa_bytes);
            }
        }
        if prefix_cache {
            gpu.enable_frontier_replay(&mut state, max_batch);
        }
        abort_tp(gpu.dev().synchronize().context("sync state allocs"))?; // ensure state allocs visible to non-blocking stream
        // Tier 2B (TP shared KV pool): verify every rank agreed on boot state + pool mode + geometry
        // (no single-rank fallback to stock) and absorb allocation/cuMemCreate latency skew BEFORE
        // `capture_decode_graph`'s first RDMA all-reduce hits the 10 s per-step watchdog.
        Self::tp_kv_pool_boot_agree(&gpu, &state, max_batch, kv_stride)?;
        let mut pool = Pool::new(gpu.dev().clone());
        let mut bufs = match gpu.new_decode_buffers(max_batch) {
            Ok(b) => b,
            Err(e) => {
                if gpu.tp_world() > 1 { crate::net::abort_link(); }
                return Err(e);
            }
        };
        crate::memwatch::phase("sched:post-state+bufs");
        // The auditor's shadow decode buffers: batch 2 like the bench's slot-1 ground truth, with
        // slot_ids preloaded so every shadow step reads/writes ONLY the audit slot's KV + GDN
        // state (mirror of bench_mtp_steps' [1, 0] preload on its slot-1 bufs2).
        let audit_bufs = if audit_on {
            let mut ab = match gpu.new_decode_buffers(2) {
                Ok(b) => b,
                Err(e) => {
                    if gpu.tp_world() > 1 { crate::net::abort_link(); }
                    return Err(e);
                }
            };
            abort_tp(gpu.dev().htod_sync_copy_into(&[audit_slot as i32, 0i32], &mut ab.slot_ids_dev)
                .context("upload audit slot_ids"))?;
            crate::reprintln!("[lossless-audit] ARMED slot={audit_slot} — one shadow decode per emitted token (throughput halves)");
            Some(ab)
        } else {
            None
        };

        // Capture decode graphs for all batch sizes, IF every kernel in the captured region fits the
        // default 48 KB/block limit.
        //
        // THIS USED TO BE `(kv_stride + head_dim) * 4`, which described the PRE-split-K attention
        // kernel: it held a kv_stride-sized score array in shared memory, so smem grew with context and
        // graphs were skipped beyond ~12K positions. The old comment even said "split-K will fix this".
        // Split-K shipped — `gqa_attn_splitk` sizes its smem by WARP COUNT, not context — but the guard
        // was never updated, so every long-context deployment silently lost CUDA graphs: 129 KB computed
        // at seq 32768 (the 122B preset), and at the 256K target envelope graphs would never capture at
        // all, on any model.
        //
        // The real requirement is the MAX over the kernels inside `forward_decode_gpu`, all of which are
        // constant in context length:
        //   GDN delta_step_b  18.4 KB  (gdn_launch: kd*(GDN_C+1) + kd + 3*GDN_C + 2*kd floats)  <- max
        //   attention splitk   8.1 KB  ((nw*hd + 2*nw) * 4, nw = hd/32)
        //   argmax_b           8.0 KB
        //   rmsnorm_b          4.0 KB
        // Capture already degrades safely (`capture_decode_graph` returns None and we fall back), so this
        // guard is belt-and-braces — but it must not be the thing that disables graphs everywhere.
        let head_dim = 256;
        let c = gpu.cfg();
        let gdn_smem = crate::gpu::gdn_launch(c.lin_k_dim, c.lin_v_dim).1 as usize;
        let attn_smem = ((head_dim / 32) * head_dim + 2 * (head_dim / 32)) * 4;
        let smem_bytes = gdn_smem.max(attn_smem).max(1024 * 8);
        // A/B switch: --no-decode-graphs=1 forces the non-graph path, so the value of capture can be
        // measured on any config without rebuilding (and gives an escape hatch if capture ever misbehaves).
        let smem_bytes = if crate::opts::var(crate::opt!("no-decode-graphs")).is_ok() { usize::MAX } else { smem_bytes };
        // qwen4_exp with the PLE table on SSD: the forward has a host round-trip (row reads) —
        // not capturable. Everything else keeps the graph path (PR #4 width/graph contract).
        let smem_bytes = if gpu.decode_graphs_supported() { smem_bytes } else {
            println!("Skipping CUDA graphs: PLE table is SSD-resident (host gather inside the forward).");
            usize::MAX
        };
        // Attach `df2_sink_tree` BEFORE `capture_decode_graph`/`capture_decode_sample_graph`
        // so Phase-B `batched_decode` CUDA graphs at `b > df2::block()` also capture causal taps!
        if let Some(ws) = &df2_sink_tree {
            gpu.set_df2_capture_tree(ws.clone());
        }
        // Phase P3: Unify all per-row `W::Fp8` weights in-place to single `k32` panels BEFORE
        // capturing decode CUDA graphs (0 B duplication, eliminates lazy `fp8e_map` ~3.1 GiB!).
        gpu.unify_fp8_k32_inplace();
        // Zero-floor lazy KV pool (`try_kv_pool`) only maps slot 0 at boot when pool headroom is
        // tight; route all boot capture warmups (`b = 1..=max_batch`) through slot 0 so warmups
        // never dereference unmapped idle slots `1..max_batch`. Restored after capture below.
        if gpu.kv_pool_lazy(&state) {
            gpu.dev().htod_sync_copy_into(&vec![0i32; max_batch], &mut bufs.slot_ids_dev)
                .context("zero slot_ids_dev for lazy-pool boot capture")?;
            gpu.dev().synchronize().context("sync slot_ids_dev before boot capture")?;
        }
        // On single-GPU discrete cards with <= 20 GiB total VRAM, instantiating 64 full-model
        // `cudaGraphExec_t` handles (`32` decode + `32` sample) consumes ~1.12 GiB of driver VRAM.
        // Capturing the 10 key concurrency buckets `[1, 2, 3, 4, 6, 8, 12, 16, 24, 32]` (plus
        // `max_batch` if distinct) cuts driver graph footprint to ~350 MiB while keeping every
        // benchmark and production concurrency bucket CUDA-graphed (`decode.rs` falls back per-step
        // to resident kernel dispatch for any intermediate ramp size).
        let selective_low_vram_graphs = gpu.tp_world() <= 1
            && !crate::memwatch::is_integrated_uma()
            && crate::memwatch::device_mem_info().is_some_and(|(_, tot)| tot <= (20u64 << 30));
        let graph_batch_buckets: Vec<usize> = if selective_low_vram_graphs && max_batch > 8 {
            let mut bs: Vec<usize> = [1usize, 2, 4, 8, 16, 32]
                .into_iter()
                .filter(|&b| b <= max_batch)
                .collect();
            if max_batch >= 1 && !bs.contains(&max_batch) {
                bs.push(max_batch);
                bs.sort_unstable();
            }
            bs
        } else {
            (1..=max_batch).collect()
        };
        let mut graphs = std::collections::HashMap::new();
        if smem_bytes <= 48 * 1024 {
            if crate::boot_report::debug() {
                print!("Attempting CUDA graph capture for {} batch size(s) (max_batch={})... ",
                       graph_batch_buckets.len(), max_batch);
            }
            let mut ok = true;
            for &b in &graph_batch_buckets {
                match gpu.capture_decode_graph(&mut pool, &mut bufs, &mut state,
                                                 kv_stride, kv_stride, b) {
                    Some(g) => { graphs.insert(b, g); }
                    None => { ok = false; break; }
                }
            }
            // Graph capture (and its warmup) advanced the stateful GDN recurrent state — reset.
            gpu.zero_state(&mut state);
            gpu.dev().synchronize().context("sync after decode graph capture")?; // ensure zeroed state visible to non-blocking stream
            if ok {
                if crate::boot_report::debug() {
                    println!("captured {} decode graph(s) (smem {} KB).", graphs.len(), smem_bytes / 1024);
                }
            } else if gpu.tp_world() <= 1 && !graphs.is_empty() {
                crate::boot_report::notice(&format!(
                    "CUDA decode graph capture stopped early under tight VRAM; keeping {} captured batch bucket(s)",
                    graphs.len()
                ));
            } else {
                graphs.clear();
                println!("unsupported (legacy stream); using non-graph decode.");
            }
        } else if smem_bytes == usize::MAX {
            // usize::MAX is the "graphs off" sentinel set above (--no-decode-graphs, or an
            // SSD-resident PLE table, which already printed its reason) — not a shared-memory size.
            if crate::opts::var(crate::opt!("no-decode-graphs")).is_ok() {
                crate::boot_report::notice("Skipping CUDA graphs: --no-decode-graphs. Using non-graph decode.");
            }
        } else {
            crate::boot_report::notice(&format!("Skipping CUDA graphs: attention smem {} KB > 48 KB. Using non-graph decode.",
                                          smem_bytes / 1024));
        }

        // When GPU sampling is enabled, also capture a decode+sample graph per captured decode bucket
        // so that sampling requests (`temperature > 0`) get the same graph speedup greedy does.
        let gpu_sample = crate::opts::var(crate::opt!("cpu-sample")).is_err();
        let mut sample_graphs: std::collections::HashMap<usize, CudaGraph> = std::collections::HashMap::new();
        if gpu_sample && !graphs.is_empty() {
            for &b in &graph_batch_buckets {
                if !graphs.contains_key(&b) { continue; }
                match gpu.capture_decode_sample_graph(&mut pool, &mut bufs, &mut state,
                                                      kv_stride, kv_stride, b) {
                    Some(g) => { sample_graphs.insert(b, g); }
                    None if gpu.tp_world() <= 1 => break,
                    None => {}
                }
            }
            gpu.zero_state(&mut state);
            gpu.dev().synchronize().context("sync after sample graph capture")?;
            if crate::boot_report::debug() {
                println!("captured {} GPU-sample graph(s).", sample_graphs.len());
            }
        }
        if !graphs.is_empty() || !sample_graphs.is_empty() {
            pool.pin_cached();
        }
        if gpu.kv_pool_lazy(&state) {
            gpu.dev().htod_sync_copy_into(&(0..max_batch as i32).collect::<Vec<_>>(), &mut bufs.slot_ids_dev)
                .context("restore slot_ids_dev after lazy-pool boot capture")?;
            gpu.dev().synchronize().context("sync slot_ids_dev after boot capture")?;
        }
        crate::memwatch::phase("sched:post-graphs");

        // Allocate per-slot MTP state when MTP is enabled. The MTP KV (`[nkv, kv_stride, hd]` bf16
        // per slot) must be zeroed: alloc_zeros is cuMemAllocAsync which does NOT zero, and stale
        // GPU garbage in unwritten MTP KV positions would yield nondeterministic drafts. Zero on the
        // COMPUTE stream (ordered with all later kernels), then sync.
        let mtp_kv_allocated = mtp_has_head && !defer_mtp_kv;
        let (mtp_kc_slab, mtp_vc_slab, mtp_qsa_slab, mtp_kv_slot_elems, mtp_qsa_slot_elems,
             mtp_h_prev, mtp_h_save, mtp_h_scratch, mtp_cur_hidden) =
            if mtp_has_head {
                let cfg = gpu.cfg();
                let h = gpu.mtp_hidden_width();
                debug_assert_eq!(h, cfg.resid_width(),
                    "MTP hidden columns must be the hc-stream (resid) width");
                let nkv = gpu.mtp_kv_heads();
                let hd = cfg.head_dim;
                let slot_kv_elems = nkv * kv_stride * hd;
                let slot_qsa_elems = gpu.mtp_kc_elems(kv_stride).saturating_sub(slot_kv_elems);
                let kv_bytes = slot_kv_elems * 2;
                let dev = gpu.dev().clone();
                let mut hp: Vec<B> = Vec::with_capacity(max_batch);
                for _ in 0..max_batch {
                    hp.push(dev.alloc_zeros::<half::bf16>(h).context("alloc mtp_h_prev")?);
                }
                let (kc_slab, vc_slab, qsa_slab) = if defer_mtp_kv {
                    let saved_gb = (max_batch as f64) * ((gpu.mtp_kc_elems(kv_stride) * 2 + kv_bytes) as f64) / (1024.0 * 1024.0 * 1024.0);
                    crate::reprintln!(
                        "[mtp] Phase P3: deferring MTP KV allocation ({saved_gb:.2} GiB saved while DWarp-v2 is active; lazy-allocates on demand)"
                    );
                    (None, None, None)
                } else {
                    let kc = dev.alloc_zeros::<half::bf16>(max_batch * slot_kv_elems)
                        .with_context(|| format!("allocate MTP kc_slab ({} B)", max_batch * slot_kv_elems * 2))?;
                    let vc = dev.alloc_zeros::<half::bf16>(max_batch * slot_kv_elems)
                        .with_context(|| format!("allocate MTP vc_slab ({} B)", max_batch * slot_kv_elems * 2))?;
                    let qs = if slot_qsa_elems > 0 {
                        let q = dev.alloc_zeros::<half::bf16>(max_batch * slot_qsa_elems)
                            .with_context(|| format!("allocate MTP qsa_slab ({} B)", max_batch * slot_qsa_elems * 2))?;
                        gpu.memset_compute_stream(*q.device_ptr(), max_batch * slot_qsa_elems * 2);
                        Some(q)
                    } else {
                        None
                    };
                    gpu.memset_compute_stream(*kc.device_ptr(), max_batch * kv_bytes);
                    gpu.memset_compute_stream(*vc.device_ptr(), max_batch * kv_bytes);
                    gpu.sync_stream();
                    // Report eagerly allocated contiguous MTP KV + optional QSA slabs (bf16).
                    crate::metrics::kv_pool_add_bytes(
                        2,
                        (max_batch * (2 * slot_kv_elems + slot_qsa_elems) * std::mem::size_of::<half::bf16>()) as u64,
                    );
                    (Some(kc), Some(vc), qs)
                };
                let save = dev.alloc_zeros::<half::bf16>(h).context("alloc mtp_h_save")?;
                let scr = dev.alloc_zeros::<half::bf16>(h).context("alloc mtp_h_scratch")?;
                let cur = dev.alloc_zeros::<half::bf16>(h).context("alloc mtp_cur_hidden")?;
                (kc_slab, vc_slab, qsa_slab, slot_kv_elems, slot_qsa_elems,
                 hp, Some(save), Some(scr), Some(cur))
            } else {
                let dev = gpu.dev().clone();
                let mut dummy: Vec<B> = Vec::with_capacity(max_batch);
                for _ in 0..max_batch {
                    dummy.push(dev.alloc_zeros::<half::bf16>(1).context("alloc mtp_h_prev dummy")?);
                }
                (None, None, None, 0usize, 0usize, dummy, None, None, None)
            };
        // Verify penalty descriptor buffers are shared across ALL speculative verifiers
        // (built-in MTP, DFlash2, DFlash v1, DSpark, copy-span). Allocate whenever any
        // speculative verify path can run even when the trunk has no built-in MTP head.
        let need_spec_pen = mtp_has_head || df2.is_some() || dspark.is_some() || dflash_v1 || copy_arm.is_some();
        let (mtp_pen_slots, mtp_pen_extra, mtp_pen_rep, mtp_pen_presence, mtp_pen_freq,
             mtp_draft_pen_tokens, mtp_draft_pen_counts, mtp_draft_pen_rep, mtp_draft_pen_presence,
             mtp_draft_pen_freq) =
            if need_spec_pen {
                let dev = gpu.dev().clone();
                let mp = crate::gpu::MAX_PEN_TOKENS;
                let pcap = crate::gpu::MAX_VERIFY;
                let pen_tokens = dev.htod_sync_copy(&vec![-1i32; pcap]).context("alloc mtp_pen_slots")?;
                let pen_counts = dev.htod_sync_copy(&vec![-1i32; pcap * crate::gpu::PEN_EXTRA]).context("alloc mtp_pen_extra")?;
                let pen_rep = dev.alloc_zeros::<f32>(pcap).context("alloc mtp_pen_rep")?;
                let pen_presence = dev.alloc_zeros::<f32>(pcap).context("alloc mtp_pen_presence")?;
                let pen_freq = dev.alloc_zeros::<f32>(pcap).context("alloc mtp_pen_freq")?;
                let dp_tokens = dev.alloc_zeros::<i32>(mp).context("alloc mtp_draft_pen_tokens")?;
                let dp_counts = dev.alloc_zeros::<i16>(mp).context("alloc mtp_draft_pen_counts")?;
                let dp_rep = dev.alloc_zeros::<f32>(1usize).context("alloc mtp_draft_pen_rep")?;
                let dp_presence = dev.alloc_zeros::<f32>(1usize).context("alloc mtp_draft_pen_presence")?;
                let dp_freq = dev.alloc_zeros::<f32>(1usize).context("alloc mtp_draft_pen_freq")?;
                (Some(pen_tokens), Some(pen_counts), Some(pen_rep), Some(pen_presence), Some(pen_freq),
                 Some(dp_tokens), Some(dp_counts), Some(dp_rep), Some(dp_presence), Some(dp_freq))
            } else {
                (None, None, None, None, None, None, None, None, None, None)
            };

        // The graph replays with per-step (anchor, nprev) written to device ints; the R13
        // volatile kernels are stable under capture (the probe asserts determinism). Env
        // --no-df2-graph=1 keeps the eager path (the captured-vs-eager measurement).
        // PLAN/25 Phase 1: `dflash2-tree` arms the WIDE (MAX_VERIFY-col) tap sink on the trunk —
        // the topo verify's n > BLOCK per-column taps land there; the accepted path is gathered
        // into the round's 8-col staging at commit. No-op for every other source.
        // WI1: arm the DSpark sinks BEFORE `gpu` moves into Self (the DF2 twins' pre-move
        // pattern), and bind the round to its sink (S5F3: keep the Arc; the lane copies the
        // sink's LIVE staging before each inject).
        crate::memwatch::phase("sched:post-mtp-state");
        if let Some(ds) = dspark.as_mut() {
            if let Some(sk) = &dspark_sink { gpu.set_dspark_capture(sk.clone()); ds.attach_sink(sk); }
            if let Some(ps) = &dspark_prime { gpu.set_dspark_prime_sink(ps.clone()); }
        }
        if max_batch > 1 {
            if let Some(d) = df2.as_mut() {
                d.enable_slot_ring_bank(max_batch);
            }
        }
        let cli_args: Vec<String> = std::env::args().collect();
        let explicit_prefill_chunk = crate::tp::tp_config()
            .and_then(|c| c.prefill_chunk)
            .or_else(|| {
                crate::arg_value(&cli_args, "--prefill-chunk")
                    .and_then(|s| s.parse::<usize>().ok())
            })
            .map(|v| v.clamp(512, PREFILL_CHUNK));
        let prefill_chunk = match explicit_prefill_chunk {
            Some(v) => v,
            None => {
                let is_uma = crate::memwatch::is_integrated_uma();
                let avail = crate::memwatch::device_available_bytes();
                let eff_avail = avail.map(|a| a.saturating_add((pool.cached_bytes() / 2) as u64));
                let local_chunk = Self::auto_prefill_chunk_for_avail_mode(
                    is_uma,
                    eff_avail,
                    gpu.has_fused_low_mem_prefill(),
                );
                let agreed = Self::tp_prefill_chunk_min_agree(&gpu, local_chunk)?;
                if agreed < PREFILL_CHUNK {
                    let avail_gb = avail.map(|b| b as f64 / (1u64 << 30) as f64).unwrap_or(0.0);
                    crate::reprintln!(
                        "[prefill] auto-sized --prefill-chunk to {agreed} (post-KV free VRAM {:.2} GiB, TP={}; pass --prefill-chunk N to override)",
                        avail_gb, gpu.tp_world()
                    );
                }
                agreed
            }
        };
        let pool_gb_req = crate::opts::ranged(crate::opt!("prefix-pool-gb"))
            .unwrap_or(32).max(0) as u64;
        let pool_floor_gb = crate::opts::ranged(crate::opt!("prefix-pool-floor-gb"))
            .unwrap_or(20).max(0) as u64;
        let host_gb_opt = crate::opts::ranged(crate::opt!("prefix-pool-host-gb"))
            .unwrap_or(-1);
        let host_floor_gb = crate::opts::ranged(crate::opt!("prefix-pool-host-floor-gb"))
            .unwrap_or(6).max(0) as u64;
        let is_uma = crate::memwatch::is_integrated_uma();
        // Phase P0 (B2): On TP=1, dynamically bound GPU `PrefixPool` by actual post-load available
        // memory (`MemAvailable` on UMA, free VRAM on discrete GPUs) minus reserve so high-concurrency
        // / 270K boots never OOM.
        let pool_gb = if gpu.tp_world() <= 1 && pool_gb_req > 0 {
            if let Some(avail_bytes) = crate::memwatch::device_available_bytes() {
                let reserve = if is_uma {
                    pool_floor_gb.max(24) << 30
                } else {
                    crate::memwatch::default_boot_headroom_bytes(true).max(pool_floor_gb << 30)
                };
                let safe_gb = avail_bytes.saturating_sub(reserve) >> 30;
                pool_gb_req.min(safe_gb)
            } else {
                pool_gb_req
            }
        } else {
            pool_gb_req
        };
        // Host-RAM Tier-2 PrefixPool: auto-enabled on discrete GPUs whenever VRAM pool < requested
        // (or explicitly requested via `--prefix-pool-host-gb N`), storing snapshots in flat pinned
        // Host-RAM slabs (`0 B` GPU VRAM/entry) restored via double-buffered 32 MiB GPU Stage-Scatter.
        let host_pool_cap_want = crate::host_kv_stage::resolve_host_prefix_pool_bytes(
            prefix_cache,
            is_uma,
            gpu.tp_world() as usize,
            pool_gb,
            pool_gb_req,
            host_gb_opt,
            host_floor_gb,
            crate::memwatch::mem_available_bytes(),
        );
        let (pool_cap, prefix_pool_host_tier) = if host_pool_cap_want > 0 {
            match gpu.host_kv_stager() {
                Ok(_) => (host_pool_cap_want, true),
                Err(e) => {
                    crate::reprintln!(
                        "[cache] Host-RAM Tier-2 prefix pool stager alloc failed ({e:#}) — falling back to GPU prefix pool"
                    );
                    (if prefix_cache && pool_gb > 0 { pool_gb << 30 } else { 0 }, false)
                }
            }
        } else {
            (if prefix_cache && pool_gb > 0 { pool_gb << 30 } else { 0 }, false)
        };
        let prefix_pool = crate::prefix_pool::Pool::<BatchPoolEntry>::new(pool_cap);
        crate::metrics::pfx_pool_state(pool_cap, 0, 0);
        if pool_cap > 0 && prefix_pool_host_tier {
            let host_gb = pool_cap >> 30;
            crate::reprintln!(
                "[cache] prefix pool Tier-2 Host-RAM ON — up to {host_gb} GiB flat pinned Host-RAM slabs + 32 MiB double-buffered GPU stage-scatter (0 B VRAM/entry, host floor {host_floor_gb} GiB on TP=1; DWarp ring carry included; --prefix-pool-host-gb 0 = off)"
            );
        } else if pool_cap > 0 {
            crate::reprintln!(
                "[cache] prefix pool ON — up to {pool_gb} GiB/box across lanes (requested {pool_gb_req} GiB, floor {pool_floor_gb} GiB on TP=1; DWarp ring carry included; --prefix-pool-gb 0 = off)"
            );
        } else if prefix_cache && pool_gb_req > 0 {
            crate::reprintln!(
                "[cache] prefix pool auto-capped to 0 GiB (available memory below reserve; live/ckpt/ring slot cache stays active)"
            );
        }
        let turn = turn_compact::BatchTurnCompact::resolve(
            max_batch,
            prefix_cache,
            gpu.tp_world().max(1) as usize,
            gpu.tp_rank() == 0,
        );
        let mut s = Self {
            dflash: None,
            gpu, pool, state, bufs, graphs, kv_stride, eos, max_batch, rx,
            lanes: (0..max_batch).map(|_| None).collect(),
            free_slots: (0..max_batch).rev().collect(),
            slot_cache: vec![Vec::new(); max_batch],
            slot_ckpt_seq: vec![Vec::new(); max_batch],
            slot_cache_images: vec![Vec::new(); max_batch],
            slot_ckpt_images: vec![Vec::new(); max_batch],
            slot_ckpt_first_tok: vec![None; max_batch],
            slot_ckpt_mtp_h: vec![None; max_batch],
            prompt_ckpt_slot,
            ring_ckpt_slot,
            ring_ckpt_k,
            slot_ring_len: vec![vec![0usize; ring_ckpt_k]; max_batch],
            ring_cursor: vec![0usize; max_batch],
            slot_dspark_len: vec![0usize; max_batch],
            prefix_cache,
            prefix_pool,
            prefix_pool_floor_bytes: pool_floor_gb << 30,
            prefix_pool_host_tier,
            prefix_pool_host_floor_bytes: host_floor_gb << 30,
            slot_segs: vec![Vec::new(); max_batch],
            slot_gen: vec![0u64; max_batch],
            next_row_gen: 1,
            ngram_draft,
            tree_draft,
            mtp_lanes,
            max_verify_live,
            pf_inline: false,
            prefill_chunk,
            gpu_sample,
            sample_graphs,
            mtp,
            mtp_kc_slab,
            mtp_vc_slab,
            mtp_qsa_slab,
            mtp_kv_slot_elems,
            mtp_qsa_slot_elems,
            mtp_kv_allocated,
            slot_mtp_primed_len: vec![0usize; max_batch],
            mtp_h_prev,
            mtp_h_save,
            mtp_h_scratch,
            mtp_cur_hidden,
            mtp_snapshot_slot,
            audit_on,
            audit_slot,
            audit_bufs,
            audit_cur: (0..max_batch).map(|_| None).collect(),
            audit_req_n: 0,
            mtp_pen_slots,
            mtp_pen_extra,
            mtp_pen_rep,
            mtp_pen_presence,
            mtp_pen_freq,
            mtp_pen_slots_host: vec![-1i32; crate::gpu::MAX_VERIFY],
            mtp_pen_extra_host: vec![-1i32; crate::gpu::MAX_VERIFY * crate::gpu::PEN_EXTRA],
            mtp_pen_rep_host: vec![1.0f32; crate::gpu::MAX_VERIFY],
            mtp_pen_presence_host: vec![0.0f32; crate::gpu::MAX_VERIFY],
            mtp_pen_freq_host: vec![0.0f32; crate::gpu::MAX_VERIFY],
            mtp_draft_pen_tokens,
            mtp_draft_pen_counts,
            mtp_draft_pen_rep,
            mtp_draft_pen_presence,
            mtp_draft_pen_freq,
            pen_const_key: None,
            pen_had: false,
            df2,
            df2_sink,
            df2_sink_tree,
            df2_prime,
            dspark,
            dspark_sink,
            dspark_prime,
            df2_fallback_logged: false,
            dflash_fallback_logged: false,
            dflash_prime_armed: false,
            dflash_prime_done: false,
            dflash_carry_logged: false,
            dspark_fallback_logged: false,
            dspark_stat_steps: 0,
            dspark_stat_drafts: 0,
            dspark_stat_accepted: 0,
            dspark_stat_emitted: 0,
            dspark_stat_published: 0,
            prose_lane_greedy: false,
            df2_carry_enabled: false,
            cov_trace: step_dump.is_some(),
            cov_req_n: 0,
            step_dump,
            mtp_stat_steps: 0,
            mtp_stat_drafts: 0,
            mtp_stat_accepted: 0,
            mtp_stat_emitted: 0,
            mtp_stat_verify_fwds: 0,
            mtp_stat_published: 0,
            df2_tree_stat_steps: 0,
            df2_tree_stat_rescues: 0,
            df2_tree_stat_nodes: 0,
            df2_tree_stat_drafts: 0,
            df2_tree_stat_accepted: 0,
            df2_tree_stat_emitted: 0,
            df2_tree_stat_published: 0,
            df2_stat_steps: 0,
            df2_stat_drafts: 0,
            df2_stat_accepted: 0,
            df2_stat_emitted: 0,
            df2_stat_published: 0,
            dwarp_cal_p0: 64.0,
            dwarp_cal_a0: 64.0,
            dwarp_cal_p: [32.0; 16],
            dwarp_cal_a: [32.0; 16],
            dflash_stat_steps: 0,
            dflash_stat_drafts: 0,
            dflash_stat_accepted: 0,
            dflash_stat_emitted: 0,
            dflash_acc_a: [0; crate::dflash::MAX_BLOCK],
            dflash_acc_n: [0; crate::dflash::MAX_BLOCK],
            spec_steps: Vec::new(),
            spec_steps_on: false,
            mtp_draft_log: crate::opts::var(crate::opt!("mtp-draft-log")).ok().and_then(|p| {
                match std::fs::File::create(&p) {
                    Ok(f) => { eprintln!("[mtp] draft log -> {}", p); Some(f) }
                    Err(e) => { eprintln!("[mtp] WARN: cannot open --mtp-draft-log {}: {}", p, e); None }
                }
            }),
            mtp_curve_path: crate::opts::var(crate::opt!("mtp-curve-file")).ok(),
            tp_serving: false,
            // Device-resident token loop: the first step must upload everything (the capture
            // warmup left stale values in token_ids_dev/pos/ring), so the state starts dirty.
            resident_dirty: true,
            pf: None,
            copy_arm,
            copy_rec,
            df2_ema_yield: 3.5,
            cadence_ema_yield: 2.0,
            cadence_cooldown: 0,
            gaad_stat_steps: 0,
            gaad_stat_forced: 0,
            tp_tokenizer_path: None,
            tp_schema_vocab: None,
            think_markers: None,
            loop_detect: None,
            kv_pool_wait_key: None,
            turn,
            slot_turn_compacted: vec![false; max_batch],
            slot_turn_base: vec![0usize; max_batch],
        };
        // COPY27B: the copy arm keeps the head's depth policy exploring (see MtpPolicy::explore_every).
        if s.copy_arm.is_some() { s.mtp.set_explore(COPY_MTP_EXPLORE_EVERY); s.mtp.open_deep(); }
        // S5F: capture the DFlash2 draft-round CUDA graph once (the MTP verify-graph pattern).
        // The graph replays with per-step (anchor, nprev) written to device ints; the R13
        // volatile kernels are stable under capture (the probe asserts determinism). Env
        // --no-df2-graph=1 keeps the eager path (the captured-vs-eager measurement).
        if crate::opts::var(crate::opt!("no-df2-graph")).is_err() {
            if let Some(df2) = s.df2.as_mut() {
                if df2.capture_round_graph() {
                    crate::reprintln!("[df2] draft-round CUDA graph captured (eager fallback via --no-df2-graph)");
                } else {
                    crate::reprintln!("[df2] draft-round graph capture unsupported — staying eager");
                }
            }
        }
        Ok(s)
    }

    /// PREHARD1 [ISSUES 104]: count over-cap arrivals since the last sample. The trunk scheduler
    /// has no VecDeque queue — requests beyond the cap wait IN the channel (plus the TP head's
    /// `pending`) — so the observable is the backlog: every request present above `max_batch`
    /// (busy lanes + in-flight cursor + waiting) is an over-cap arrival; count the NEW ones (the
    /// delta since the last sample). Called once per loop iteration from both serve loops
    /// (`run`, `run_tp_head`); the series is the same
    /// `velogb10_over_cap_arrivals_total{disposition="queued"}` the EXL3 server counts.
    fn count_over_cap_arrivals(busy: usize, waiting: usize, cap: usize, last_excess: &mut usize) {
        let excess = over_cap_excess(busy, waiting, cap);
        let d = excess.saturating_sub(*last_excess);
        if d > 0 { crate::metrics::over_cap_queued_n(d as u64); }
        *last_excess = excess;
    }

    /// Run the scheduler loop until the request channel closes and no lanes remain.
    ///
    /// PLAN/SCHEDULER_2LANE_WORKDOC.md §3.1/§3.3 — the two-lane (cursor) loop. Shape per iteration:
    ///
    ///   1. DRAIN queued requests (cheap: admission only creates a cursor),
    ///   2. BLOCK for work only when there is none — a pending cursor IS work,
    ///   3. ADVANCE at most one prefill window of the single in-flight cursor,
    ///   4. DECODE the `b` lanes that are actually eligible (a mid-prefill request is not a lane).
    ///
    /// The ONE structural difference from the pre-cursor loop is the position of the window work:
    /// it used to run to completion INSIDE `admit()` (all `ceil(plen/PREFILL_CHUNK)` windows before
    /// that iteration's `decode_step`), so a co-resident lane's next token waited for the whole
    /// prompt — measured at 25,370 ms across a 16,800-token admission (P0). Now it waits for at
    /// most one window (12.6 s), and the window formula itself is unchanged (§3.2).
    /// LOOPFIX (2026-11-06): a request taken off the server channel (single node, or the TP head —
    /// never a mirror, which replays the head's shipped WireRequest). A request without a `seed`
    /// gets a fresh random one HERE, before the head ships its `Admit`, so every rank samples the
    /// same stream (`--seedless-seed random`, the default; the EXL3 server's `entropy_seed` rule).
    /// `--seedless-seed prompt-hash` keeps the old behaviour: `admit` derives the seed from a hash
    /// of the prompt, so an identical request always returns identical text.
    fn intake(mut req: BatchRequest) -> BatchRequest {
        if req.seed.is_none() && !matches!(crate::opts::var(crate::opt!("seedless-seed")).as_deref(), Ok("prompt-hash")) {
            req.seed = Some(rand::random::<u64>());
        }
        req
    }

    /// Publish each lane's KV occupancy to `/metrics`, once per scheduler step.
    ///
    /// Trunk/Qwen4 decouples the active lane index from the physical KV slot (`Lane::phys`), so
    /// publication is ordered by physical slot: active lane -> `Lane::pos`, in-flight prefill ->
    /// `PfCursor::w0`, free slot -> `slot_cache[phys].len()`. Matches EXL3's `kv_lane_occupancy`.
    pub(super) fn publish_kv(&self) {
        let pf = self.pf.as_ref();
        crate::metrics::kv_publish((0..self.max_batch).map(|phys| {
            if let Some(l) = self.lanes.iter().flatten().find(|l| l.phys == phys) {
                (l.pos, 0)
            } else if let Some(p) = pf.filter(|p| p.phys == phys) {
                (p.w0, 0)
            } else {
                (0, self.slot_cache.get(phys).map_or(0, |c| c.len()))
            }
        }));
    }

    pub async fn run(mut self) {
        self.tp_drill_notice();   // S-B9-CF-AGREE16B (W3): a lockstep drill flag at TP=1 is INERT, said once
        let mut oc_last: usize = 0; // PREHARD1 [ISSUES 104]: over-cap arrival accounting state
        // Phase P5: default `--decode-share` = 0.0 (prefill-first with 1 decode step per 4096-tok
        // concurrent chunk): keeps live inter-token gap <= ~0.4-0.7s while admitting staggered
        // multi-user prefills ~2x faster so all streams converge into batched C=4/C=8 decode.
        // Pass `--decode-share 0.5` for legacy 50/50 wall-clock decode bias on ultra-long prompts.
        let decode_share: f64 = crate::opts::get(crate::opt!("decode-share"))
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or(0.0)
            .clamp(0.0, 0.95);
        let mut decode_owed_ns: u128 = 0;
        let mut pending: Vec<BatchRequest> = Vec::new();
        let mut closed = false;
        loop {
            self.publish_kv(); // this scheduler step's KV occupancy
            // F8 diagnosis (temporary, --loop-trace): split the wall around decode_step so the
            // serve-vs-bench per-step gap (261 vs 188 ms) can be attributed.
            let loop_trace = crate::opts::var(crate::opt!("loop-trace")).is_ok();
            let t_admit = if loop_trace { Some(std::time::Instant::now()) } else { None };
            if !closed {
                loop {
                    let projected = self.num_active() + pending.len() + usize::from(self.pf.is_some());
                    if projected >= self.max_batch || self.lanes[projected].is_some() { break; }
                    match self.rx.try_recv() {
                        Ok(req) => pending.push(Self::intake(req)),
                        Err(mpsc::error::TryRecvError::Empty) => break,
                        Err(mpsc::error::TryRecvError::Disconnected) => { closed = true; break; }
                    }
                }
                if self.num_active() == 0 && pending.is_empty() && self.pf.is_none() && !closed {
                    decode_owed_ns = 0;
                    crate::metrics::sched_idle(); // v0.7.3 gauge: about to block for work
                    let first_req: Option<BatchRequest> = if self.turn_bg_active() {
                        loop {
                            if let Ok(req) = self.rx.try_recv() {
                                break Some(req);
                            }
                            self.turn_drain_hints();
                            if self.turn_step_idle_one_chunk() {
                                // Check if a request arrived while that chunk was running.
                                match self.rx.try_recv() {
                                    Ok(req) => {
                                        crate::turn_resume::wait_sample(
                                            req.received_at.elapsed().as_micros() as u64,
                                        );
                                        break Some(req);
                                    }
                                    Err(mpsc::error::TryRecvError::Disconnected) => break None,
                                    Err(mpsc::error::TryRecvError::Empty) => continue,
                                }
                            }
                            if let Some(rem) = self.turn_next_delay() {
                                if rem.is_zero() {
                                    continue;
                                }
                                tokio::select! {
                                    biased;
                                    r = self.rx.recv() => break r,
                                    _ = tokio::time::sleep(rem) => continue,
                                }
                            } else {
                                let notified = crate::turn_resume::notify().notified();
                                tokio::pin!(notified);
                                if crate::turn_resume::pending() {
                                    continue;
                                }
                                tokio::select! {
                                    biased;
                                    r = self.rx.recv() => break r,
                                    _ = &mut notified => continue,
                                }
                            }
                        }
                    } else {
                        self.rx.recv().await
                    };
                    match first_req {
                        Some(req) => {
                            pending.push(Self::intake(req));
                            // Tiny idle-wakeup burst coalesce (3 ms) when a short packable prompt
                            // wakes an idle multi-batch server so simultaneous `C=2..8` HTTP
                            // arrivals pack 4/4 or 8/8 in ONE 40-layer sweep instead of 1 + (k-1).
                            let coalesce_us: u64 = 3000;
                            if coalesce_us > 0
                                && self.max_batch >= 2
                                && pending[0].prompt.len() <= 511
                                && !pending[0].prompt_logprobs
                            {
                                let deadline = tokio::time::Instant::now()
                                    + std::time::Duration::from_micros(coalesce_us);
                                while self.num_active() + pending.len() < self.max_batch {
                                    let projected = self.num_active() + pending.len();
                                    if self.lanes[projected].is_some() { break; }
                                    let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
                                    if rem.is_zero() { break; }
                                    match tokio::time::timeout(rem, self.rx.recv()).await {
                                        Ok(Some(r)) => pending.push(Self::intake(r)),
                                        Ok(None) => { closed = true; break; }
                                        Err(_) => break,
                                    }
                                }
                            } else {
                                tokio::task::yield_now().await;
                                loop {
                                    let projected = self.num_active() + pending.len();
                                    if projected >= self.max_batch || self.lanes[projected].is_some() { break; }
                                    match self.rx.try_recv() {
                                        Ok(r) => pending.push(Self::intake(r)),
                                        Err(mpsc::error::TryRecvError::Empty) => break,
                                        Err(mpsc::error::TryRecvError::Disconnected) => { closed = true; break; }
                                    }
                                }
                            }
                        }
                        None => closed = true,
                    }
                }
            }
            if closed && pending.is_empty() && self.num_active() == 0 && self.pf.is_none() {
                break;
            }
            // Drop already-disconnected pending requests so a dead client cannot hold the
            // shared KV pool gate at the queue head.
            pending.retain(|r| !r.tx.is_closed());
            // Admit either a packed multi-prompt short-prompt batch (`k >= 2`, one 40-layer sweep!)
            // or a single request into the prefill cursor, gated by the shared KV pool when active.
            if self.pf.is_none() && !pending.is_empty() {
                let avail_slots = self.max_batch.saturating_sub(self.num_active());
                let mut k_pack = self.count_packable_short_prefix(&pending, avail_slots);
                if k_pack >= 2 && self.kv_pool_lazy() {
                    while k_pack >= 2 && !self.kv_pool_can_admit_packed(&pending[..k_pack]) {
                        k_pack -= 1;
                    }
                }
                if k_pack >= 2 {
                    let batch: Vec<BatchRequest> = pending.drain(0..k_pack).collect();
                    self.admit_packed_short_batch(batch);
                } else {
                    let pick = crate::kelly_sched::pick_admission_idx(
                        pending.len(),
                        crate::kelly_sched::sched_policy(),
                        std::time::Instant::now(),
                        |i| (pending[i].prompt.len(), pending[i].received_at),
                    ).unwrap_or(0);
                    if self.num_active() > 0 && !self.kv_pool_can_admit(&pending[pick]) {
                        self.kv_pool_note_wait(&pending[pick]);
                    } else {
                        self.turn_flush_inline_for_prompt(&pending[pick].prompt);
                        self.admit(pending.remove(pick));
                    }
                }
            }
            // PREHARD1 [ISSUES 104]: over-cap arrival accounting (waiting = pending + channel backlog).
            Self::count_over_cap_arrivals(self.num_active() + usize::from(self.pf.is_some()),
                                          pending.len() + self.rx.len(), self.max_batch, &mut oc_last);
            // One window of the in-flight prefill (no-op when nothing is prefilling).
            let had_pf = self.pf.is_some();
            let had_dec = self.num_active() > 0;
            let t_pf = if had_pf && had_dec && decode_share > 0.0 {
                Some(std::time::Instant::now())
            } else {
                None
            };
            self.pf_advance();
            if let Some(tp0) = t_pf {
                let pf_ns = tp0.elapsed().as_nanos();
                let credit = ((pf_ns as f64) * decode_share / (1.0 - decode_share)) as u128;
                // Cap debt to 2s so a single huge chunk doesn't starve subsequent prefill chunks.
                decode_owed_ns = decode_owed_ns.saturating_add(credit).min(2_000_000_000);
            } else if !had_pf {
                decode_owed_ns = 0;
            }
            let b = self.num_active();
            let t_step = if loop_trace { Some(std::time::Instant::now()) } else { None };
            let t_yield0 = if loop_trace { Some(std::time::Instant::now()) } else { None };
            if b > 0 {
                crate::l2_pin::set_persisting_l2_phase(self.gpu.dev(), true);
                let mut steps_done = 0usize;
                loop {
                    let cur_b = self.num_active();
                    if cur_b == 0 {
                        decode_owed_ns = 0;
                        break;
                    }
                    let td0 = std::time::Instant::now();
                    self.decode_step(cur_b);
                    let dec_ns = td0.elapsed().as_nanos();
                    steps_done += 1;
                    if decode_owed_ns > 0 {
                        decode_owed_ns = decode_owed_ns.saturating_sub(dec_ns);
                    }
                    // Yield to tokio after every decode step so SSE deltas flush immediately.
                    tokio::task::yield_now().await;
                    if decode_owed_ns == 0 || self.pf.is_none() || steps_done >= 64 {
                        break;
                    }
                }
            } else {
                tokio::task::yield_now().await;
            }
            let decode_ms = t_step.map(|t0| t0.elapsed().as_secs_f32() * 1e3);
            if let (Some(t0), Some(ty0), Some(ta0), Some(dm)) = (t_step, t_yield0, t_admit, decode_ms) {
                static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                static LAST: std::sync::OnceLock<std::sync::Mutex<std::time::Instant>> =
                    std::sync::OnceLock::new();
                let last = LAST.get_or_init(|| std::sync::Mutex::new(std::time::Instant::now()));
                let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n >= 5 && n < 35 {
                    let mut prev = last.lock().unwrap();
                    let since_prev = prev.elapsed().as_secs_f32() * 1e3;
                    *prev = std::time::Instant::now();
                    let yield_ms = ty0.elapsed().as_secs_f32() * 1e3 - dm;
                    let _ = t0;
                    eprintln!("[loop-trace] step {n}: decode_step={dm:.1}ms post_yield={yield_ms:.1}ms \
                               admit_ms={:.1} since_prev_total={since_prev:.1}ms",
                              ta0.elapsed().as_secs_f32() * 1e3);
                }
            }
        }
    }

    /// Boot-time TP rendezvous for `--kv-pool full|lazy`: absorbs `cuMemCreate` latency skew
    /// under the boot deadline (before `capture_decode_graph`'s first RDMA all-reduce) and fails
    /// loud if any rank fell back to stock or reserved a different lazy-pool geometry.
    fn tp_kv_pool_boot_agree(
        gpu: &GpuModel, state: &BatchGpuState, max_batch: usize, kv_stride: usize,
    ) -> anyhow::Result<()> {
        if gpu.tp_world() <= 1
            || (crate::kv_vmm::requested_mode().is_none() && state.kv_pool.is_none())
        {
            if gpu.tp_world() > 1 {
                if let Err(e) = crate::net::boot_barrier(0x4B_5601) {
                    crate::net::abort_link();
                    return Err(e);
                }
            }
            return Ok(());
        }
        let (engaged, pool_b, res_b, free_p) = gpu.kv_pool_boot_stats(state).unwrap_or((0, 0, 0, 0));
        let mut h: u32 = 0x811c_9dc5;
        let mut mix = |x: u32| { h ^= x; h = h.wrapping_mul(0x0100_0193); };
        mix(0x4B56_5001); // "KVP\x01"
        mix(engaged as u32);
        // Under Mode::Full (engaged == 1), uneven KV shards (e.g. TP=3 [2,1,1]) are allowed so
        // pool/reserved bytes differ per rank; only verify all ranks engaged identically. Under
        // Mode::Lazy (engaged == 2), every rank's page table MUST be identical.
        if engaged == 2 {
            mix((pool_b >> 12) as u32);
            mix((pool_b >> 44) as u32);
            mix((res_b >> 12) as u32);
            mix((res_b >> 44) as u32);
            mix(free_p as u32);
            mix(max_batch as u32);
            mix(kv_stride as u32);
        }
        if gpu.tp_world() <= 2 {
            let want = crate::net::agree_word(0, h);
            match crate::net::agree_boot(0x4B_5600, h) {
                Some((_, ph)) if ph == want => {}
                Some((_, ph)) => {
                    crate::net::abort_link();
                    anyhow::bail!(
                        "TP --kv-pool boot mismatch: local engaged={engaged} (pool={} MiB, \
                         reserved={} MiB, free={free_p} pages, max_batch={max_batch}, \
                         kv_stride={kv_stride}, hash={want:#010x}) != peer ({ph:#010x}) — one rank \
                         fell back or built a different KV pool geometry; refusing to serve",
                        pool_b >> 20, res_b >> 20
                    );
                }
                None => {
                    crate::net::abort_link();
                    anyhow::bail!("TP --kv-pool boot barrier failed (link aborted or peer timeout)");
                }
            }
        } else {
            let all = crate::net::exchange_u32s_all(&[0x4B56_5001, h], 4).map_err(|e| {
                crate::net::abort_link();
                anyhow::anyhow!("TP --kv-pool boot barrier failed: {e:#}")
            })?;
            if !all.iter().all(|p| p.len() >= 2 && p[0] == 0x4B56_5001 && p[1] == h) {
                crate::net::abort_link();
                anyhow::bail!(
                    "TP --kv-pool boot mismatch across world={}: local engaged={engaged} \
                     (pool={} MiB, reserved={} MiB, free={free_p} pages, hash={h:#010x}), \
                     peers={all:?} — refusing to serve divergent page tables",
                    gpu.tp_world(), pool_b >> 20, res_b >> 20
                );
            }
        }
        crate::reprintln!(
            "[kv-vmm] TP={} boot agreement OK (mode={}, pool={:.2} GiB, reserved={:.2} GiB, free={} pages)",
            gpu.tp_world(),
            match engaged { 2 => "lazy", 1 => "full", _ => "stock" },
            pool_b as f64 / (1u64 << 30) as f64,
            res_b as f64 / (1u64 << 30) as f64,
            free_p
        );
        Ok(())
    }

    /// Phase 0 (discrete RTX): size default prefill chunk from post-KV free VRAM so tight
    /// `16–24 GB` GPUs never hit `Pool` OOM panics on `64K–192K` prompts. GB10 UMA keeps `PREFILL_CHUNK` unchanged.
    pub(crate) fn auto_prefill_chunk_for_avail(is_uma: bool, avail_bytes: Option<u64>) -> usize {
        Self::auto_prefill_chunk_for_avail_mode(is_uma, avail_bytes, false)
    }

    pub(crate) fn auto_prefill_chunk_for_avail_mode(
        is_uma: bool,
        avail_bytes: Option<u64>,
        fused_low_mem: bool,
    ) -> usize {
        if is_uma {
            return PREFILL_CHUNK;
        }
        let Some(avail) = avail_bytes else {
            return PREFILL_CHUNK;
        };
        const GIB: u64 = 1u64 << 30;
        if fused_low_mem {
            // Fused W4A4 (no `x_perm`/`h_p`/`dn_p`) and compact TFQ5 prefill use <=1.36 GiB at
            // `chunk=4096`, allowing 32 GiB discrete GPUs (`~2.0-2.5 GiB` post-KV free VRAM) to
            // keep full 4K chunks (unlocking fused `down_combine` / SMEM-cached `bf16_m_b`!).
            if avail >= 6 * GIB {
                PREFILL_CHUNK
            } else if avail >= (9 * GIB) / 5 {
                4096.min(PREFILL_CHUNK)
            } else if avail >= (5 * GIB) / 4 {
                2048.min(PREFILL_CHUNK)
            } else {
                1024.min(PREFILL_CHUNK)
            }
        } else if avail >= 8 * GIB {
            PREFILL_CHUNK
        } else if avail >= (9 * GIB) / 2 {
            4096.min(PREFILL_CHUNK)
        } else if avail >= (5 * GIB) / 2 {
            2048.min(PREFILL_CHUNK)
        } else {
            1024.min(PREFILL_CHUNK)
        }
    }

    /// SPMD min-reduction across all TP ranks for auto-sized `prefill_chunk` so every rank
    /// executes identical chunk boundaries even when rank 0/1 have slightly different free VRAM.
    fn tp_verify_live_min_agree(gpu: &GpuModel, local_mv: usize, min_mv: usize) -> anyhow::Result<usize> {
        if gpu.tp_world() <= 1 {
            return Ok(local_mv);
        }
        let lo = min_mv as u32;
        let hi = crate::gpu::MAX_VERIFY as u32;
        let local_u32 = (local_mv as u32).clamp(lo, hi);
        if gpu.tp_world() <= 2 {
            match crate::net::agree_boot(0x56_4600, local_u32) {
                Some((_, peer_word)) => {
                    let peer = (peer_word & 0x01FF_FFFF).clamp(lo, hi);
                    Ok(local_u32.min(peer) as usize)
                }
                None => {
                    crate::net::abort_link();
                    anyhow::bail!("TP verify checkpoint band boot agreement failed (link aborted or peer timeout)");
                }
            }
        } else {
            let all = crate::net::exchange_u32s_all(&[0x5646_434B, local_u32], 4).map_err(|e| {
                crate::net::abort_link();
                anyhow::anyhow!("TP verify checkpoint band boot agreement failed: {e:#}")
            })?;
            let mut min_v = local_u32;
            for p in &all {
                if p.len() >= 2 && p[0] == 0x5646_434B {
                    min_v = min_v.min(p[1].clamp(lo, hi));
                }
            }
            Ok(min_v as usize)
        }
    }

    fn tp_prefill_chunk_min_agree(gpu: &GpuModel, local_chunk: usize) -> anyhow::Result<usize> {
        if gpu.tp_world() <= 1 {
            return Ok(local_chunk);
        }
        let local_u32 = local_chunk.clamp(512, PREFILL_CHUNK) as u32;
        if gpu.tp_world() <= 2 {
            match crate::net::agree_boot(0x50_4600, local_u32) {
                Some((_, peer_word)) => {
                    let peer = (peer_word & 0x01FF_FFFF).clamp(512, PREFILL_CHUNK as u32);
                    Ok((local_u32.min(peer)) as usize)
                }
                None => {
                    crate::net::abort_link();
                    anyhow::bail!("TP prefill_chunk boot agreement failed (link aborted or peer timeout)");
                }
            }
        } else {
            let all = crate::net::exchange_u32s_all(&[0x5046_4348, local_u32], 4).map_err(|e| {
                crate::net::abort_link();
                anyhow::anyhow!("TP prefill_chunk boot agreement failed: {e:#}")
            })?;
            let mut min_c = local_u32;
            for p in &all {
                if p.len() >= 2 && p[0] == 0x5046_4348 {
                    min_c = min_c.min(p[1].clamp(512, PREFILL_CHUNK as u32));
                }
            }
            Ok(min_c as usize)
        }
    }

    /// S-B9-CF-AGREE16B (W3): one boot line per lockstep drill flag this process carries: armed, or
    /// why it is inert here (`net::drill_plan`). Called where the rank is known (the TP serve loops).
    fn tp_drill_notice(&self) {
        let tp = if self.gpu.tp_world() > 1 { Some((self.gpu.tp_rank(), self.gpu.tp_world())) } else { None };
        for l in crate::net::drill_plan(crate::opts::get(crate::opt!("tp-agree-drill")).as_deref(),
                                        crate::opts::get(crate::opt!("tp-width-drill")).as_deref(), false, tp).lines {
            crate::reprintln!("{l}");
        }
    }

    /// TP item D — per-step SPMD divergence guard. After every executed decode step, both ranks
    /// exchange `(step, cumulative emitted, state hash)` over the link's agreement channel
    /// (`net::agree`, 10 s deadline) and REFUSE to continue on mismatch or timeout. The hash folds
    /// the per-lane output state (`last_tok`, `generated`, `pos`, `mtp_pos`) plus the MTP policy
    /// decision (`active`, `depth`) — identical on both ranks by construction, so any acceptance
    /// or policy divergence flips it within one step. On mismatch: abort the link cooperatively
    /// (kernels no-op through the stream, I9) and return Err — the head's die-with-it guard exits
    /// the server and the mirror's supervisor re-arms, rather than serve one more divergent token.
    /// `--tp-agree-drill=<step>` corrupts this rank's hash at one step (the forced-divergence
    /// drill gate; a CLI flag, test-only, NVFP4 packs).
    fn tp_agree_step(&self, step: u64) -> anyhow::Result<()> {
        let mut h: u32 = 0x811c9dc5;                     // FNV-1a over the lane/policy state
        let mut mix = |x: u32| { h ^= x; h = h.wrapping_mul(0x0100_0193); };
        let mut total_generated: u64 = 0;
        for l in self.lanes.iter().flatten() {
            mix(l.last_tok);
            mix(l.generated as u32);
            mix(l.pos as u32);
            mix(l.mtp_pos as u32);
            total_generated += l.generated as u64;
        }
        // PLAN/SCHEDULER_2LANE §3.4/§3.5: a mid-prefill request is NOT a lane, so its progress is
        // folded EXPLICITLY. Without this term two ranks that advanced different window counts would
        // agree on everything visible (lanes, policy, width) while holding different prefill state —
        // the divergence would only surface as a KV/state mismatch much later.
        if let Some(c) = self.pf.as_ref() {
            mix(c.phys as u32);
            mix(c.w0 as u32);
            mix(c.plen as u32);
        }
        mix(self.mtp.active() as u32);
        mix(self.mtp.depth() as u32);
        // P11/FOREST: the pack flag changes the verify shape per step; fold it so a one-sided
        // mtp_lanes resolution (mixed builds on one link) fails LOUD at step 0, not as drift.
        mix(self.mtp_lanes as u32);
        // Tier 2B (TP lazy KV pool): fold the exact VMM page-table + PrefixPool state so any
        // cross-rank eviction, fork aliasing, COW privatization, or PrefixPool drift fails LOUD
        // on the very step it happens rather than manifesting later as a CUDA page fault.
        if self.kv_pool_lazy() {
            mix(0x4B56_4650); // "KVFP"
            mix(self.gpu.kv_pool_free_pages(&self.state).unwrap_or(0) as u32);
            mix(self.gpu.kv_pool_shared_mappings(&self.state) as u32);
            for s in 0..self.max_batch {
                mix(self.gpu.kv_pool_high_water_rows(&self.state, s) as u32);
            }
            mix(self.prefix_pool.len() as u32);
        }
        // B8/G1: k_verify (the verify WIDTH this step ran) joins the extended agree token — ranks
        // that disagree on the width execute different barrier sequences (I9 class). agree_ext
        // carries it in bits 27..31 of the token's low word; the depth IS the width for chain MTP.
        // S-B9-CF-AGREE16B (W5): the range check sees the whole usize, BEFORE the narrowing (a
        // `depth() as u8` first would turn 256 + k into k and slip past agree_ext's own check).
        let k_real: usize = if self.mtp.active() { self.mtp.depth() } else { 0 };
        let Some(k_verify) = crate::net::agree_width(k_real) else {
            crate::net::abort_link();
            anyhow::bail!("TP agree REFUSED at step {step}: verify width {k_real} does not fit the lockstep token (max {}) — \
                           link aborted instead of sending a width the peer could mistake for another",
                          crate::net::AGREE_WIDTH_MAX);
        };
        if let Ok(d) = crate::opts::var(crate::opt!("tp-agree-drill")) {
            if d.parse::<u64>().ok() == Some(step) {
                eprintln!("[tp-agree] DRILL: corrupting this rank's hash at step {step}");
                // S-B9-CF-AGREE16B (W3): rank-dependent (it was `h ^= 0xDEAD` on every rank: two armed
                // ranks corrupted alike and agreed)
                h ^= crate::net::drill_hash_flip(self.gpu.tp_rank());
            }
        }
        let count = (total_generated & 0xFF) as u8;
        // B8: agree_ext sends net::agree_word(k_verify, h) (width in bits 27..31, the digest folded to
        // 27 bits); compare against the SAME function's word. A raw-hash comparison mismatches whenever
        // MTP is active (k_verify = depth > 0) — the step-0 stall masked this.
        let (pc, ph) = match crate::net::agree_ext(step, count, k_verify, h) {
            Some(x) => x,
            None => {
                eprintln!("[tp-agree] link aborted or peer timeout at step {step} — aborting");
                crate::net::abort_link();
                anyhow::bail!("TP agree: link aborted/timeout at step {step}");
            }
        };
        // (after agree_ext: it has refused a width the word cannot carry)
        let h_ext = crate::net::agree_word(k_verify, h);
        if pc != count || ph != h_ext {
            eprintln!("[tp-agree] MISMATCH at step {step}: local (count {count}, hash {h_ext:#010x}) \
                       vs peer (count {pc}, hash {ph:#010x}) — aborting rather than serving \
                       divergent output");
            // R9 LOCALIZATION note: the per-layer xchain dump happens in net::agree (which sees the
            // mismatch on the head AND the sentinel on the nodes); this branch only runs when the
            // consensus token itself disagrees, which is a subset of that path.
            crate::net::abort_link();
            anyhow::bail!("TP AGREE MISMATCH at step {step}: local ({count}, {h_ext:#010x}) vs peer ({pc}, {ph:#010x})");
        }
        Ok(())
    }

    /// TP serving head loop (item A, N-way): the same loop shape as `run()`, plus a per-step
    /// rendezvous with EVERY node's mirror over the retained sync streams. Per step:
    ///   1. Drain admissions under the SAME capacity gate as `run()`, but DEFER the `admit()` calls
    ///      until after the Step message is sent — admission prefill runs SPMD all-reduces that the
    ///      mirror can only join once it has seen the admission, so shipping first is what keeps
    ///      the barrier sequences paired instead of deadlocked. Each drained request becomes a
    ///      `TpEvent::Admit`; `admit()` itself runs unmodified (its context-length reject is
    ///      deterministic from identical state, so the mirror rejects exactly the same requests).
    ///   2. Cancel detection: lanes whose client went away are marked `tp_cancelled` NOW (host
    ///      state, no race with decode_step's sweep) and shipped as `TpEvent::Cancel`. Indices are
    ///      the post-admission front-packed table; admissions only append past the active region,
    ///      so they cannot renumber these.
    ///   3. Send `ServingMsg::Step` — every executed step, even with an empty event list; it is the
    ///      rendezvous the mirror waits on.
    ///   4. Admit the pendings (in order), then one `decode_step` over the new front-packed table.
    /// On request-channel close (server shutdown): keep stepping until the live lanes drain, then
    /// send `ServingMsg::Shutdown` and return.
    pub async fn run_tp_head(mut self, mut streams: Vec<std::net::TcpStream>) -> anyhow::Result<()> {
        self.tp_serving = true;
        self.tp_drill_notice();
        let mut step: u64 = 0;
        let mut closed = false;
        // PERSISTENT across iterations (cursor scheduler). With one prefill cursor at a time, a
        // request can be drained while another is still prefilling; if `pending` were rebuilt every
        // iteration (as it was when admission was unconditional) that request would be DROPPED at
        // the end of the iteration — its `tx` goes with it and the client's SSE stream closes with
        // no tokens and no error. The 2-lane bar caught exactly that: lane 1 was admitted never,
        // and its client saw the body end 1.5 s in.
        let mut pending: Vec<BatchRequest> = Vec::new();
        let mut oc_last: usize = 0; // PREHARD1 [ISSUES 104]: over-cap arrival accounting state
        // Phase Q2 / Phase P5 (`--decode-share`, TP=2..8 SPMD-safe, default 0.0): rank 0 tracks
        // decode debt when `decode_share > 0` and ships `TpEvent::SkipPrefill` so all mirrors skip
        // `pf_advance()` on the exact same steps.
        let decode_share: f64 = crate::opts::get(crate::opt!("decode-share"))
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or(0.0)
            .clamp(0.0, 0.95);
        let mut decode_owed_ns: u128 = 0;
        let mut decode_burst_steps: usize = 0;
        let loop_trace = crate::opts::var(crate::opt!("loop-trace")).is_ok();
        let mut lt_prev_end = std::time::Instant::now();
        loop {
            let t_top = std::time::Instant::now();
            let gap_us = if loop_trace { t_top.duration_since(lt_prev_end).as_micros() as u64 } else { 0 };
            self.publish_kv(); // head rank reports its own share
            let mut events: Vec<crate::tp_serve::TpEvent> = Vec::new();
            if !closed {
                loop {
                    // Capacity counts the in-flight prefill cursor too (it owns a physical slot).
                    let projected = self.num_active() + pending.len() + usize::from(self.pf.is_some());
                    if projected >= self.max_batch || self.lanes[projected].is_some() { break; }
                    match self.rx.try_recv() {
                        // rejected here, before any `Admit` is shipped: the mirror would admit it
                        Ok(req) => pending.extend(Self::refuse_logprobs(Self::intake(req))),
                        Err(mpsc::error::TryRecvError::Empty) => break,
                        Err(mpsc::error::TryRecvError::Disconnected) => { closed = true; break; }
                    }
                }
                // Idle: block for the next request, exactly like run() — the mirror blocks on the
                // session stream meanwhile, so both ranks sleep in step (or run lockstep idle
                // `<think>`-strip compaction chunks when `--next-turn-prefill on` is active).
                if self.num_active() == 0 && pending.is_empty() && self.pf.is_none() && !closed {
                    crate::metrics::sched_idle(); // H3: about to block for work (busy must not stick at 1)
                    let first_req: Option<BatchRequest> = if self.turn_bg_active() {
                        loop {
                            if let Ok(req) = self.rx.try_recv() {
                                break Some(req);
                            }
                            self.turn_drain_hints();
                            if let Some(ch) = self.turn_pop_next_chunk(false, None) {
                                let ev = crate::tp_serve::TpEvent::IdleTurnChunk {
                                    phys: ch.phys,
                                    anchor: ch.anchor,
                                    base: ch.base,
                                    w0: ch.w0,
                                    tokens: ch.tokens.clone(),
                                    need_rewind: ch.need_rewind,
                                    carry_df2: ch.carry_df2,
                                };
                                let msg = crate::tp_serve::ServingMsg::Step(
                                    crate::tp_serve::StepEvents { step, events: vec![ev] },
                                );
                                for s in streams.iter_mut() {
                                    crate::tp_serve::send_serving(s, &msg)?;
                                }
                                let ok = self.turn_apply_chunk(
                                    ch.phys, ch.anchor, ch.base, ch.w0, &ch.tokens, ch.need_rewind, ch.carry_df2,
                                );
                                if !ok {
                                    if let Some(t) = self.turn.as_mut() {
                                        t.pending[ch.phys] = None;
                                    }
                                }
                                if self.kv_pool_lazy() {
                                    self.tp_agree_step(step)?;
                                }
                                step += 1;
                                match self.rx.try_recv() {
                                    Ok(req) => {
                                        crate::turn_resume::wait_sample(
                                            req.received_at.elapsed().as_micros() as u64,
                                        );
                                        break Some(req);
                                    }
                                    Err(mpsc::error::TryRecvError::Disconnected) => break None,
                                    Err(mpsc::error::TryRecvError::Empty) => continue,
                                }
                            }
                            if let Some(rem) = self.turn_next_delay() {
                                if rem.is_zero() {
                                    continue;
                                }
                                tokio::select! {
                                    biased;
                                    r = self.rx.recv() => break r,
                                    _ = tokio::time::sleep(rem) => continue,
                                }
                            } else {
                                let notified = crate::turn_resume::notify().notified();
                                tokio::pin!(notified);
                                if crate::turn_resume::pending() {
                                    continue;
                                }
                                tokio::select! {
                                    biased;
                                    r = self.rx.recv() => break r,
                                    _ = &mut notified => continue,
                                }
                            }
                        }
                    } else {
                        self.rx.recv().await
                    };
                    match first_req {
                        Some(req) => {
                            pending.extend(Self::refuse_logprobs(Self::intake(req)));
                            // Tiny idle-wakeup burst coalesce (3 ms) so simultaneous `C=2..8` HTTP
                            // arrivals pack 4/4 or 8/8 in ONE 40-layer sweep before shipping `Admit`.
                            let coalesce_us: u64 = 3000;
                            if coalesce_us > 0
                                && self.max_batch >= 2
                                && !pending.is_empty()
                                && pending[0].prompt.len() <= 511
                                && !pending[0].prompt_logprobs
                            {
                                let deadline = tokio::time::Instant::now()
                                    + std::time::Duration::from_micros(coalesce_us);
                                while self.num_active() + pending.len() < self.max_batch {
                                    let projected = self.num_active() + pending.len();
                                    if self.lanes[projected].is_some() { break; }
                                    let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
                                    if rem.is_zero() { break; }
                                    match tokio::time::timeout(rem, self.rx.recv()).await {
                                        Ok(Some(r)) => pending.extend(Self::refuse_logprobs(Self::intake(r))),
                                        Ok(None) => { closed = true; break; }
                                        Err(_) => break,
                                    }
                                }
                            } else {
                                tokio::task::yield_now().await;
                                loop {
                                    let projected = self.num_active() + pending.len();
                                    if projected >= self.max_batch || self.lanes[projected].is_some() { break; }
                                    match self.rx.try_recv() {
                                        Ok(r) => pending.extend(Self::refuse_logprobs(Self::intake(r))),
                                        Err(mpsc::error::TryRecvError::Empty) => break,
                                        Err(mpsc::error::TryRecvError::Disconnected) => { closed = true; break; }
                                    }
                                }
                            }
                        }
                        None => closed = true,
                    }
                }
            }
            // Drop already-disconnected pending requests so a dead client cannot hold the
            // shared KV pool gate at the queue head or ship a useless TpEvent::Admit.
            pending.retain(|r| !r.tx.is_closed());
            // PREHARD1 [ISSUES 104]: over-cap arrival accounting (waiting = pending + channel
            // backlog — the TP head owns both halves of the trunk queue).
            Self::count_over_cap_arrivals(self.num_active() + usize::from(self.pf.is_some()),
                                          pending.len() + self.rx.len(), self.max_batch, &mut oc_last);
            // Shutdown only when NOTHING is left — including an in-flight prefill cursor: sending
            // Shutdown while a cursor is mid-prefill would exit the mirror with a half-prefilled
            // lane on the head (§3.4's one new teardown hazard).
            if closed && pending.is_empty() && self.num_active() == 0 && self.pf.is_none() {
                for s in streams.iter_mut() {
                    crate::tp_serve::send_serving(s, &crate::tp_serve::ServingMsg::Shutdown)?;
                }
                return Ok(());
            }
            // Cancel detection runs BEFORE the KV-pool admission gate so `active_fork_candidate`
            // skips newly-cancelled lanes identically to the mirrors after `TpEvent::Cancel`.
            for i in 0..self.num_active() {
                if self.lanes[i].as_ref()
                    .map_or(false, |l| !l.tp_cancelled
                        && (l.tx.is_closed()
                            || crate::server::stream_backlog_exceeded(l.tx.len()))) { // LR-5
                    if !self.lanes[i].as_ref().map_or(false, |l| l.tx.is_closed()) {
                        crate::metrics::stream_backlog_cancel();
                        crate::reprintln!("[req] lane {i}: stream cancelled — unconsumed event backlog at the --stream-backlog-events limit (reader stalled; LR-5; Cancel shipped to the mirrors)");
                    }
                    self.lanes[i].as_mut().unwrap().tp_cancelled = true;
                    events.push(crate::tp_serve::TpEvent::Cancel { lane: i });
                }
            }
            // Admit either a packed multi-prompt short-prompt batch (`k_pack >= 2`, shipped as
            // `k_pack` `TpEvent::Admit` events in THIS step — zero wire-schema change!) or ONE
            // single request into the prefill cursor. The read-only KV-pool gate runs here BEFORE
            // shipping `TpEvent::Admit` so mirrors never desync on head-only evictions.
            let mut admit_now = self.pf.is_none() && !pending.is_empty();
            let mut k_pack = if admit_now {
                let avail_slots = self.max_batch.saturating_sub(self.num_active());
                self.count_packable_short_prefix(&pending, avail_slots)
            } else {
                0
            };
            if k_pack >= 2 && self.kv_pool_lazy() {
                while k_pack >= 2 && !self.kv_pool_can_admit_packed(&pending[..k_pack]) {
                    k_pack -= 1;
                }
            }
            let admit_pick = if admit_now && k_pack < 2 {
                crate::kelly_sched::pick_admission_idx(
                    pending.len(),
                    crate::kelly_sched::sched_policy(),
                    std::time::Instant::now(),
                    |i| (pending[i].prompt.len(), pending[i].received_at),
                ).unwrap_or(0)
            } else {
                0
            };
            if admit_now && k_pack < 2 && self.num_active() > 0
                && !self.kv_pool_can_admit(&pending[admit_pick])
            {
                self.kv_pool_note_wait(&pending[admit_pick]);
                admit_now = false;
            }
            let mut inline_turn_chunks: Vec<crate::tp_serve::TpEvent> = Vec::new();
            if k_pack >= 2 {
                for req in pending.iter().take(k_pack) {
                    events.push(crate::tp_serve::TpEvent::Admit(req.into()));
                }
            } else if admit_now {
                inline_turn_chunks = self.turn_collect_inline_tp_events(&pending[admit_pick].prompt);
                events.extend(inline_turn_chunks.iter().cloned());
                events.push(crate::tp_serve::TpEvent::Admit((&pending[admit_pick]).into()));
            }
            let will_have_pf = self.pf.is_some() || (admit_now && k_pack < 2);
            let skip_prefill = decode_share > 0.0
                && decode_owed_ns > 0
                && self.num_active() > 0
                && will_have_pf
                && decode_burst_steps < 64;
            if skip_prefill {
                events.push(crate::tp_serve::TpEvent::SkipPrefill);
            }
            // Fan the SAME per-step event list out to every node (world-1 mirrors). The head is the
            // hub; every mirror must replay an identical scheduler state at the same step index.
            let t_send0 = if loop_trace { Some(std::time::Instant::now()) } else { None };
            let msg = crate::tp_serve::ServingMsg::Step(
                crate::tp_serve::StepEvents { step, events });
            for s in streams.iter_mut() {
                crate::tp_serve::send_serving(s, &msg)?;
            }
            let send_us = t_send0.map_or(0, |t| t.elapsed().as_micros() as u64);
            let did_turn = !inline_turn_chunks.is_empty();
            for ev in inline_turn_chunks {
                if let crate::tp_serve::TpEvent::IdleTurnChunk { phys, anchor, base, w0, tokens, need_rewind, carry_df2 } = ev {
                    self.turn_apply_chunk(phys, anchor, base, w0, &tokens, need_rewind, carry_df2);
                }
            }
            let did_admit = k_pack >= 2 || admit_now;
            if k_pack >= 2 {
                let batch: Vec<BatchRequest> = pending.drain(0..k_pack).collect();
                self.admit_packed_short_batch(batch);
            } else if admit_now {
                self.admit(pending.remove(admit_pick));
            }
            // §3.5: the window advance sits at a FIXED POINT in the step — after the Step message
            // has been shipped and after admissions, before `decode_step`. When `skip_prefill` is
            // set on the wire, every rank skips `pf_advance()` together in SPMD lockstep.
            let did_pf = !skip_prefill && self.pf.is_some();
            if !skip_prefill {
                decode_burst_steps = 0;
                let had_pf = self.pf.is_some();
                let had_dec = self.num_active() > 0;
                let t_pf = if had_pf && had_dec && decode_share > 0.0 {
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                self.pf_advance();
                if let Some(tp0) = t_pf {
                    let pf_ns = tp0.elapsed().as_nanos();
                    let credit = ((pf_ns as f64) * decode_share / (1.0 - decode_share)) as u128;
                    decode_owed_ns = decode_owed_ns.saturating_add(credit).min(2_000_000_000);
                } else if !had_pf {
                    decode_owed_ns = 0;
                }
            }
            let b = self.num_active();
            if b > 0 {
                let t_l2 = if loop_trace { Some(std::time::Instant::now()) } else { None };
                crate::l2_pin::set_persisting_l2_phase(self.gpu.dev(), true);
                let l2_us = t_l2.map_or(0, |t| t.elapsed().as_micros() as u64);
                let td0 = std::time::Instant::now();
                self.decode_step(b);
                let dec_ns = td0.elapsed().as_nanos();
                if decode_owed_ns > 0 {
                    decode_owed_ns = decode_owed_ns.saturating_sub(dec_ns);
                    if skip_prefill { decode_burst_steps += 1; }
                }
                let t_ag = if loop_trace { Some(std::time::Instant::now()) } else { None };
                self.tp_agree_step(step)?;
                let ag_us = t_ag.map_or(0, |t| t.elapsed().as_micros() as u64);
                if loop_trace && step <= 40 {
                    crate::reprintln!(
                        "[tp-loop H] step={step} b={b} gap={gap_us}us send={send_us}us l2={l2_us}us dec={}us agree={ag_us}us",
                        dec_ns / 1000
                    );
                }
            } else {
                decode_owed_ns = 0;
                decode_burst_steps = 0;
                if self.kv_pool_lazy() && (did_admit || did_pf || did_turn) {
                    self.tp_agree_step(step)?;
                }
            }
            // A cursor can exist while b == 0 (the whole batch is prefilling): nothing to agree
            // about yet, but the step index advances on both ranks identically because the cursor
            // policy is a pure function of state (one cursor, one window, no wall clock).

            step += 1;
            // D3: serving-mode barrier histogram. --tp-trace already timestamps every barrier
            // (K1 duration / peer bounce / K2 wait / whole barrier / gap) and the bench path dumps
            // it at exit; this makes the same table available while SERVING, every 512 steps, so
            // the fixed per-step cost can be split sync vs read without a bench harness.
            if b > 0 && step % 512 == 0 && crate::opts::var(crate::opt!("tp-trace")).is_ok() {
                self.gpu.tp_trace_dump(&format!("serve step {step}"));
            }
            // Yield to tokio so streaming handlers can flush SSE events between decode steps.
            if loop_trace { lt_prev_end = std::time::Instant::now(); }
            tokio::task::yield_now().await;
        }
    }

    /// W2 / GaaD TP mirror: record the synced `tokenizer.json` path so the mirror can rebuild
    /// shipped `WireRequest::schema_spec` deterministically without per-step network traffic.
    pub fn set_tp_tokenizer_path(&mut self, path: std::path::PathBuf) {
        self.tp_tokenizer_path = Some(path);
    }

    /// Preload the mirror's `VocabTable` before `ServingMsg::Ready` so the first schema-constrained
    /// request pays zero build latency on the worker rank.
    pub fn preload_tp_schema_vocab(&mut self) {
        if self.tp_schema_vocab.is_some() {
            return;
        }
        let Some(path) = self.tp_tokenizer_path.as_ref() else { return; };
        // Qwen4 packs use `tiktoken.model` (no `tokenizer.json`), which `QwenTokenizer::from_file`
        // resolves automatically from `path.parent()`. Check that either file exists in the dir.
        let has_tok = path.exists()
            || path.parent().is_some_and(|d| d.join("tiktoken.model").exists());
        if !has_tok {
            return;
        }
        let t0 = std::time::Instant::now();
        match crate::tokenizer::QwenTokenizer::from_file(&path.to_string_lossy()) {
            Ok(tok) => {
                let vt = crate::json_schema::VocabTable::build(tok.vocab_pieces());
                crate::reprintln!(
                    "[schema] TP mirror vocabulary table preloaded: {} ids ({:.0} ms)",
                    vt.len(),
                    t0.elapsed().as_secs_f64() * 1000.0
                );
                self.tp_schema_vocab = Some(vt);
            }
            Err(e) => {
                eprintln!("[schema] TP mirror tokenizer preload failed for {}: {e:#}", path.display());
            }
        }
    }

    /// TP=2 serving mirror loop (node, rank 1): block on the head's per-step events, replay them in
    /// order, and run the identical `decode_step`. Scheduler state stays identical BY CONSTRUCTION —
    /// the forward's all-reduces keep both ranks bitwise in lockstep and every admission/cancel is
    /// replayed from the wire at the same step index. Tokens decode into a dummy channel whose
    /// receiver is held in `keepalive` forever, so a mirror lane's `tx.is_closed()` never fires on
    /// its own: cancels arrive exclusively as wire events (see `Lane::tp_cancelled`).
    pub async fn run_tp_mirror(mut self, mut stream: std::net::TcpStream) -> anyhow::Result<()> {
        self.tp_serving = true;
        self.tp_drill_notice();
        let mut keepalive: Vec<mpsc::UnboundedReceiver<TokEvent>> = Vec::new();
        let mut step: u64 = 0;
        let loop_trace = crate::opts::var(crate::opt!("loop-trace")).is_ok();
        let mut lt_prev_end = std::time::Instant::now();
        loop {
            let t_top = std::time::Instant::now();
            let gap_us = if loop_trace { t_top.duration_since(lt_prev_end).as_micros() as u64 } else { 0 };
            self.publish_kv(); // mirror reports the step it last applied
            let t_rx0 = if loop_trace { Some(std::time::Instant::now()) } else { None };
            let msg = match crate::tp_serve::recv_serving(&mut stream) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("[tp-mirror] session stream ended ({e:#}) — mirror exit at step {step}");
                    return Ok(());
                }
            };
            let rx_us = t_rx0.map_or(0, |t| t.elapsed().as_micros() as u64);
            match msg {
                crate::tp_serve::ServingMsg::Shutdown => {
                    eprintln!("[tp-mirror] head shut down at step {step} — mirror exit");
                    return Ok(());
                }
                crate::tp_serve::ServingMsg::Step(se) => {
                    anyhow::ensure!(se.step == step,
                        "TP step desync: head sent step {}, mirror is at step {step}", se.step);
                    let mut skip_prefill = false;
                    let mut did_turn = false;
                    let mut admits: Vec<BatchRequest> = Vec::new();
                    for ev in se.events {
                        match ev {
                            crate::tp_serve::TpEvent::Admit(w) => {
                                let (tx, rx, _bl) = crate::server::tok_channel(); // mirror keepalive; LR-5 gated off under TP
                                keepalive.push(rx);
                                if w.schema_spec.is_some() && self.tp_schema_vocab.is_none() {
                                    self.preload_tp_schema_vocab();
                                }
                                let req = w.into_request_with_schema(tx, self.tp_schema_vocab.as_ref())?;
                                admits.push(req);
                            }
                            crate::tp_serve::TpEvent::RecordClear => {} // COPYREC1: EXL3 only (never shipped here)
                            crate::tp_serve::TpEvent::SkipPrefill => { skip_prefill = true; }
                            crate::tp_serve::TpEvent::IdleTurnChunk { phys, anchor, base, w0, tokens, need_rewind, carry_df2 } => {
                                self.turn_apply_chunk(phys, anchor, base, w0, &tokens, need_rewind, carry_df2);
                                did_turn = true;
                            }
                            crate::tp_serve::TpEvent::Cancel { lane } => {
                                match self.lanes.get_mut(lane).and_then(|l| l.as_mut()) {
                                    Some(l) => l.tp_cancelled = true,
                                    None => anyhow::bail!(
                                        "TP cancel for empty lane {lane} at step {step} — state desync"),
                                }
                            }
                        }
                    }
                    let did_admit = !admits.is_empty();
                    if admits.len() >= 2 {
                        self.admit_packed_short_batch(admits);
                    } else if let Some(req) = admits.pop() {
                        self.admit(req);
                    }
                    // Symmetric with the head: replay the admissions, advance the SAME one window
                    // of the SAME cursor (unless head shipped SkipPrefill), then decode.
                    let did_pf = !skip_prefill && self.pf.is_some();
                    if !skip_prefill { self.pf_advance(); }
                    let b = self.num_active();
                    if b > 0 {
                        let t_l2 = if loop_trace { Some(std::time::Instant::now()) } else { None };
                        crate::l2_pin::set_persisting_l2_phase(self.gpu.dev(), true);
                        let l2_us = t_l2.map_or(0, |t| t.elapsed().as_micros() as u64);
                        let td0 = if loop_trace { Some(std::time::Instant::now()) } else { None };
                        self.decode_step(b);
                        let dec_us = td0.map_or(0, |t| t.elapsed().as_micros() as u64);
                        let t_ag = if loop_trace { Some(std::time::Instant::now()) } else { None };
                        self.tp_agree_step(step)?;
                        let ag_us = t_ag.map_or(0, |t| t.elapsed().as_micros() as u64);
                        if loop_trace && step <= 40 {
                            crate::reprintln!(
                                "[tp-loop N] step={step} b={b} gap={gap_us}us rx={rx_us}us l2={l2_us}us dec={dec_us}us agree={ag_us}us"
                            );
                        }
                    } else if self.kv_pool_lazy() && (did_admit || did_pf || did_turn) {
                        self.tp_agree_step(step)?;
                    }
                    step += 1;
                    if loop_trace { lt_prev_end = std::time::Instant::now(); }
                    tokio::task::yield_now().await;
                }
                other => anyhow::bail!("unexpected serving message on the step stream: {other:?}"),
            }
        }
    }

    /// True when the shared DFlash2 ring's frontier is exactly `pos` (the lane owns the ring).
    pub(super) fn df2_ring_at(&self, pos: usize) -> bool { self.df2.as_ref().map_or(false, |d| d.nprev() == pos) }

    /// The DSpark twin of `df2_ring_at`.
    pub(super) fn dspark_ring_at(&self, pos: usize) -> bool { self.dspark.as_ref().map_or(false, |d| d.nprev() == pos) }

    pub(super) fn num_active(&self) -> usize {
        self.lanes.iter().take_while(|l| l.is_some()).count()
    }

    /// S5F — record one speculation step (the τ-matrix harness's per-step telemetry). No-op
    /// unless `spec_steps_on` (set only by `run_spec_bench`).
    pub(super) fn rec_step(&mut self, r: SpecStepRec) {
        if self.spec_steps_on { self.spec_steps.push(r); }
    }

    /// S5F — the on-engine τ-matrix driver: runs the REAL scheduler loop over a list of jobs,
    /// switching the speculation source between jobs (ONE process, ONE model load — the matrix's
    /// amortization; each job is a fresh lane: admit → prefill (+ DFlash2 prime) → decode steps →
    /// finish). Exercises the exact code path the server runs (Phase A/B routing, the lane steps,
    /// EOS handling, the policy tick under a forced/pinned policy). Returns (token streams,
    /// per-step records per job) — the τ/tok-s/step-breakdown inputs.
    ///
    /// The scheduler is CONSUMED (single use, like `run()`); the tokio runtime must be a
    /// current-thread runtime (the scheduler + the round are single-task by contract).
    pub async fn run_spec_bench(mut self, jobs: Vec<SpecBenchJob>, dump_tags: &[String])
        -> (Vec<Vec<u32>>, Vec<Vec<SpecStepRec>>, Vec<f32>) {
        assert!(self.step_dump.is_none() || dump_tags.len() == jobs.len(),
                "run_spec_bench: dump_tags must align with jobs");
        let mut streams: Vec<Vec<u32>> = Vec::with_capacity(jobs.len());
        let mut step_recs: Vec<Vec<SpecStepRec>> = Vec::with_capacity(jobs.len());
        let mut walls: Vec<f32> = Vec::with_capacity(jobs.len());
        for (k, job) in jobs.into_iter().enumerate() {
            self.mtp.set_spec_source(job.source);
            self.spec_steps.clear();
            self.spec_steps_on = true;
            if let Some(d) = self.step_dump.as_mut() {
                d.job_start(&dump_tags[k], &job.prompt, self.gpu.dev());
            }
            let (tx, mut rx, bl) = crate::server::tok_channel(); // LR-5 (H6): drained counted below
            let job_t0 = std::time::Instant::now();
            let job_plen = job.prompt.len();
            self.admit(BatchRequest {
                prompt: job.prompt,
                max_new: job.max_new,
                temperature: job.temperature,
                top_p: job.top_p,
                top_k: job.top_k,
                rep_penalty: 1.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                min_p: 0.0,
                min_new: 0,
                ignore_eos: false,
                tx,
                seed: Some(job.seed),
                ckpt_at: None,
                domain: job.domain,
                received_at: std::time::Instant::now(),
                image_embeds: None,
                image_spans: Vec::new(),
                schema: None,
                thinking_budget: None,
                logprobs: None,
                prompt_logprobs: false,
            });
            // The bench harness has no scheduler loop of its own, so it drains the cursor inline —
            // the SAME window sequence (one window per call), just without interleaving. This keeps
            // `run_spec_bench` byte-equivalent to the pre-cursor inline admit.
            while self.pf.is_some() { self.pf_advance(); }
            // The prefill filled the prime sink — copy the prompt's tap rows into the dump.
            if let Some(d) = self.step_dump.as_mut() {
                d.job_prime(job_plen, self.df2_prime.as_ref(), self.gpu.dev());
            }
            // Step until the lane finishes (the admit may have REJECTED a too-long prompt — the
            // lane count stays 0 and the Finish event already carries the reason).
            loop {
                let b = self.num_active();
                if b == 0 { break; }
                self.decode_step(b);
                tokio::task::yield_now().await;
            }
            let mut toks = Vec::new();
            while let Some(ev) = crate::server::try_recv_counted(&mut rx, &bl) { // LR-5 (H6)
                match ev {
                    TokEvent::Tok(t) => toks.push(t),
                    TokEvent::Finish { .. } => {}
                    // #8.2: admission telemetry — no action for a bench drain.
                    TokEvent::Admitted { .. } => {}
                    TokEvent::StopInfo { .. } => {} // [gen]-line data only
                    TokEvent::Logprob { .. } => {} // not requested by this drain
                    TokEvent::PromptLogprobs(_) => {}
                }
            }
            // Keep the source set for the next job's ADMIT (the lane priming consults it).
            self.spec_steps_on = false;
            if let Some(d) = self.step_dump.as_mut() { d.job_end(); }
            walls.push(job_t0.elapsed().as_secs_f32());
            streams.push(toks);
            step_recs.push(std::mem::take(&mut self.spec_steps));
        }
        if let Some(d) = self.step_dump.as_mut() { d.finish(); }
        (streams, step_recs, walls)
    }

    /// Prefill `req` into a free physical slot; emits the first generated token to the client.
    ///
    /// PREFIX REUSE. OpenWebUI and opencode resend the ENTIRE conversation every turn, so without this a
    /// chat pays prefill of its whole history on every turn — per-turn TTFT grows linearly and a session
    /// costs O(T²) in total prefill. We pick the free slot whose cached sequence is the longest prefix of
    /// this prompt and prefill only the suffix.
    /// PLAN/25 Phase 0: flip the coverage-trace op sequence on a rank whose `step_dump` is None
    /// (the TP node mirror — the flag arrives via TpConfig; on the head it is implied by the dump).
    pub fn set_cov_trace(&mut self, on: bool) { self.cov_trace = on; }
}

#[cfg(test)]
mod prefill_chunk_auto_tests {
    use super::*;

    #[test]
    fn auto_prefill_chunk_preserves_uma_and_scales_discrete_vram() {
        const GIB: u64 = 1u64 << 30;
        // GB10 UMA always preserves full PREFILL_CHUNK regardless of reading.
        assert_eq!(BatchScheduler::auto_prefill_chunk_for_avail(true, Some(1 * GIB)), PREFILL_CHUNK);
        assert_eq!(BatchScheduler::auto_prefill_chunk_for_avail(true, None), PREFILL_CHUNK);
        // Discrete RTX: scales cleanly from post-KV free VRAM to prevent Pool OOM panics.
        assert_eq!(BatchScheduler::auto_prefill_chunk_for_avail(false, None), PREFILL_CHUNK);
        assert_eq!(BatchScheduler::auto_prefill_chunk_for_avail(false, Some(12 * GIB)), PREFILL_CHUNK);
        assert_eq!(BatchScheduler::auto_prefill_chunk_for_avail(false, Some(8 * GIB)), PREFILL_CHUNK);
        assert_eq!(BatchScheduler::auto_prefill_chunk_for_avail(false, Some(5 * GIB)), 4096);
        assert_eq!(BatchScheduler::auto_prefill_chunk_for_avail(false, Some(3 * GIB)), 2048);
        assert_eq!(BatchScheduler::auto_prefill_chunk_for_avail(false, Some(2 * GIB)), 1024);
        assert_eq!(BatchScheduler::auto_prefill_chunk_for_avail(false, Some(512 << 20)), 1024);
        // Fused low-memory prefill (Track A W4A4 / TFQ5) safely sustains 4K chunks at >= 1.8 GiB.
        assert_eq!(BatchScheduler::auto_prefill_chunk_for_avail_mode(false, Some(6 * GIB), true), PREFILL_CHUNK);
        assert_eq!(BatchScheduler::auto_prefill_chunk_for_avail_mode(false, Some(2 * GIB), true), 4096);
        assert_eq!(BatchScheduler::auto_prefill_chunk_for_avail_mode(false, Some((3 * GIB) / 2), true), 2048);
        assert_eq!(BatchScheduler::auto_prefill_chunk_for_avail_mode(false, Some(1 * GIB), true), 1024);
    }
}

//! `impl GpuModel`: KV-cache layout accessors, batch / slot state allocation and zeroing, KV mirrors, GDN slot copy and KV
//! compaction, hidden-column copies and memsets. GDN recurrent state lives in shared memory for the token loop (AGENTS.md section 2). Map: `mod.rs`.

use super::*;

impl GpuModel {
    /// Packed V-row size in bytes for the 4-bit (and k8v4-V) cache: hd/16 blocks × 9 B (8 B codes
    /// + 1 B scale + pad). Matches the kernels' KVQ_ROW_BYTES. The k8v4 mode reuses this q4 V
    /// layout byte-for-byte, so the assert accepts both.
    pub fn kvq_row_bytes(&self, hd: usize) -> usize {
        assert!((self.kv_quant || self.kv_k8v4) && hd % 16 == 0, "kvq layout needs hd % 16 == 0");
        // The packed readers (gqa_attn_splitk_q4 / _k8v4) dequantize DPL = hd/32 dims per lane in
        // u16 groups of 4 nibbles: hd < 128 makes that loop empty and K/V read as ZEROS silently.
        assert!(hd % 128 == 0 && hd <= 512, "the q4/k8v4 KV readers need head_dim % 128 == 0 and <= 512 (got {hd}); use --kv-cache bf16");
        (hd / 16) * 12
    }

    /// k8v4 K-row size in bytes: hd/16 blocks × 20 B (16 B int8 codes + 2 B fp16 scale + 2 B pad).
    /// Matches the kernels' KV8_ROW_BYTES. Meaningful only under [kv-k8v4].
    pub fn kv_k_row_bytes(&self, hd: usize) -> usize {
        assert!((self.kv_k8v4 || self.kv_k8v8) && hd % 16 == 0,
                "int8-block layout needs [kv-k8v4]/[kv-k8v8] and hd % 16 == 0");
        (hd / 16) * 20
    }

    /// NVFP4 KV row bytes: hd/2 + hd/16 (144 at hd 256) = KVFP4_ROW_BYTES.
    pub fn kvfp4_row_bytes(&self, hd: usize) -> usize {
        assert!(self.kv_nvfp4 && hd % 16 == 0, "nvfp4 layout needs [kv-nvfp4] and hd % 16 == 0");
        assert!(matches!(hd, 128 | 256 | 512),
                "the nvfp4 KV readers need head_dim in {{128, 256, 512}} (got {hd}); use --kv-cache bf16");
        hd / 2 + hd / 16
    }

    /// Byte width of one QSA raw-key cache row in the 4096-row raw ring (always BF16).
    pub fn qsa_key_row_bytes(&self) -> usize {
        self.cfg.indexer_head_dim * 2
    }

    #[inline]
    pub fn kv_nvfp4(&self) -> bool { self.kv_nvfp4 }

    /// TurboQuant row stride: 52 B (b=2 K, [kv-tq]=1) or 68 B (b=3 K, [kv-tq]=3) for both
    /// K and V rows; the d=128 layout — see TQ_ROW_BYTES / TQ_ROW_BYTES_B3.
    pub fn tq_row_bytes(&self) -> usize {
        assert!(self.kv_tq, "TQ row size is only meaningful under [kv-tq]");
        assert_eq!(self.cfg.head_dim, 128, "the TurboQuant layout is d=128 (Hy3) only");
        if self.kv_tq_b3 { TQ_ROW_BYTES_B3 } else { TQ_ROW_BYTES }
    }

    /// The KV cache format this GpuModel uses.
    pub fn kv_mode(&self) -> KVCacheMode {
        if self.kv_sealkv {
            if self.sealkv_trans_kv.is_some() { KVCacheMode::SealKvMixed }
            else if self.kv_sealkv_k2v2 { KVCacheMode::SealKvK2v2 }
            else { KVCacheMode::SealKvK4v2 }
        }
        else if self.kv_tq { KVCacheMode::Tq }
        else if self.kv_k8v8 { KVCacheMode::K8v8 }
        else if self.kv_nvfp4 { KVCacheMode::Nvfp4 }
        else if self.kv_k8v4 { KVCacheMode::K8v4 }
        else if self.kv_quant { KVCacheMode::Q4 }
        else { KVCacheMode::Bf16 }
    }

    /// Whether SealKV KV compression is active (`--kv-cache sealkv|sealkv-k4v2|sealkv-k2v2`).
    #[inline]
    pub fn kv_sealkv(&self) -> bool { self.kv_sealkv }
    #[inline]
    pub fn kv_sealkv_k2v2(&self) -> bool { self.kv_sealkv_k2v2 }
    #[inline]
    pub fn sealkv_mixed(&self) -> bool { self.sealkv_trans_kv.is_some() }
    #[inline]
    pub fn sealkv_blk_bytes(&self) -> usize {
        if self.kv_sealkv_k2v2 { SEALKV_K2V2_BLK_BYTES } else { SEALKV_K4V2_BLK_BYTES }
    }
    #[inline]
    pub fn sealkv_layer_k4_mask(&self, li: usize) -> u64 {
        let nkv = self.eff_num_kv_heads();
        let nsub = self.cfg.head_dim / 128;
        if let Some(ref plan) = self.sealkv_trans_kv {
            plan.local_k4_mask(li, self.eff_kv_head_start(), nkv, nsub, self.kv_sealkv_k2v2)
        } else if self.kv_sealkv_k2v2 {
            0u64
        } else {
            let n_subs = (nkv * nsub).min(64);
            if n_subs >= 64 { u64::MAX } else { (1u64 << n_subs) - 1 }
        }
    }
    #[inline]
    pub fn sealkv_layer_row_bytes(&self, li: usize) -> usize {
        let nkv = self.eff_num_kv_heads();
        let nsub = self.cfg.head_dim / 128;
        if self.sealkv_mixed() {
            crate::trans_kv::mixed_block_row_bytes(nkv, nsub, self.sealkv_layer_k4_mask(li))
        } else {
            nkv * nsub * self.sealkv_blk_bytes()
        }
    }
    #[inline]
    pub(crate) fn sealkv_dequant_kname(&self) -> &'static str {
        if self.sealkv_mixed() { "dequant_kv_sealkv_mixed_b" }
        else if self.kv_sealkv_k2v2 { "dequant_kv_sealkv_k2v2_b" }
        else { "dequant_kv_sealkv_k4v2_b" }
    }

    /// bf16 elements per K-cache position (one KV head): hd normally, or the packed byte count / 2
    /// under the packed caches. Under k8v4 the K cache diverges from the V cache for the first
    /// time (K rows 20 B/16, V rows 12 B/16) — size sites must use the per-channel halves.
    pub fn kv_k_elems_per_pos(&self) -> usize {
        if self.kv_tq { self.tq_row_bytes() / 2 }
        else if self.kv_nvfp4 { self.kvfp4_row_bytes(self.cfg.head_dim) / 2 }
        else if self.kv_k8v4 || self.kv_k8v8 { self.kv_k_row_bytes(self.cfg.head_dim) / 2 }
        else if self.kv_quant { self.kvq_row_bytes(self.cfg.head_dim) / 2 }
        else { self.cfg.head_dim }
    }

    /// bf16 elements per V-cache position (one KV head). Under k8v4 the V cache is the q4 layout;
    /// under k8v8 both channels are the int8-block layout; otherwise K and V share one size.
    pub fn kv_v_elems_per_pos(&self) -> usize {
        if self.kv_tq { self.tq_row_bytes() / 2 }
        else if self.kv_nvfp4 { self.kvfp4_row_bytes(self.cfg.head_dim) / 2 }
        else if self.kv_k8v8 { self.kv_k_row_bytes(self.cfg.head_dim) / 2 }
        else if self.kv_k8v4 || self.kv_quant { self.kvq_row_bytes(self.cfg.head_dim) / 2 }
        else { self.cfg.head_dim }
    }

    /// Whether the 4-bit KV cache is active ([kv-quant]=1 at load).
    pub fn kv_quant(&self) -> bool { self.kv_quant }
}

/// A resolved `--kv-pool` request. Construction still falls back to the stock
/// allocation if the pool cannot be built or hold the lane floors.
#[derive(Clone, Copy, Debug)]
pub struct KvPoolRequest {
    pub mode: crate::kv_vmm::Mode,
    /// Physical pool size for lazy (required there); `None` under full = cover every
    /// plane (the parity-proving mode).
    pub pool_bytes: Option<usize>,
}

fn resolve_try_kv_pool_err(
    mode: crate::kv_vmm::Mode,
    why: &str,
    err: Option<&anyhow::Error>,
) -> anyhow::Result<Option<Box<KvPool>>> {
    let mode_str = if mode == crate::kv_vmm::Mode::Lazy { "lazy" } else { "full" };
    if err.is_some_and(crate::kv_vmm::is_oom_or_budget_err) {
        anyhow::bail!(
            "--kv-pool {mode_str} failed ({why}); refusing to fall back to eager KV allocation"
        );
    }
    crate::kv_vmm::note_fallback_once(2, &format!(
        "--kv-pool {mode_str} asked on the Qwen4 path, but {why}: served with the \
         standard per-lane KV allocation; /metrics velogb10_kv_vmm_fallback"
    ));
    Ok(None)
}

impl GpuModel {
    /// Try to build the pool for `kv_slots` slots at `stride`: reserve every
    /// full-attention layer's positional planes, then (lazy) map each slot's floor.
    fn try_kv_pool(&self, kv_slots: usize, s_state_slots: usize, stride: usize, req: KvPoolRequest)
        -> anyhow::Result<Option<Box<KvPool>>>
    {
        use super::kv_pool_geom::{extent_rows, floor_extent, page_aligned_row_step,
            page_aligned_stride_blocks, RowPoolGeom, SealPoolGeom, KV_POOL_FLOOR_ROWS, KV_POOL_PAGE};
        debug_assert_eq!(KV_POOL_PAGE, crate::kv_vmm::PAGE);
        if kv_slots == 0 {
            return Ok(None);
        }
        let cfg = &self.cfg;
        let nkv = self.eff_num_kv_heads();
        let fa_layers = cfg.layer_types.iter()
            .filter(|t| matches!(t, LayerType::FullAttention)).count();
        if fa_layers == 0 {
            return Ok(None);
        }
        let qsa_on = self.qsa_enabled(stride);
        let qsa_ratio = cfg.indexer_compress_ratio.max(1);
        let qsa_blk_bytes = if qsa_on { self.qsa_pool_blk_bytes() } else { 0 };
        let nblk_plane = stride / qsa_ratio;
        let mut vmm = match crate::kv_vmm::KvVmm::new(req.mode, self.dev.ordinal(), req.pool_bytes) {
            Ok(v) => v,
            Err(e) => return resolve_try_kv_pool_err(req.mode, &format!("the pool could not be created ({e:#})"), Some(&e)),
        };
        // Fresh pages are zero-filled on map (reserve(zero=true)). Under the compact pooled-only
        // QSA indexer, `PlaneRole::Qsa` backs the unconditional pooled block plane
        // (`[kv_slots][stride/ratio][qsa_blk_bytes]`, 4.9x-9.4x smaller than legacy raw keys!).
        let qsa_bytes = kv_slots * nblk_plane * qsa_blk_bytes;
        let mut geom = if self.kv_sealkv {
            let nsub = cfg.head_dim / 128;
            let usable_blocks = sealkv_max_blocks(stride);
            // Lazy only: pad the stride to whole 2 MiB pages so a fork can alias them.
            // Full mode maps everything, so padding would cost real memory.
            let stride_blocks = if req.mode == crate::kv_vmm::Mode::Lazy {
                page_aligned_stride_blocks(usable_blocks, nsub, self.sealkv_blk_bytes())
            } else {
                usable_blocks
            };
            let mut g = SealPoolGeom {
                cap: stride,
                slots: kv_slots,
                nkv,
                nsub,
                blk_bytes: self.sealkv_blk_bytes(),
                max_blocks: stride_blocks,
                usable_blocks,
                sink_cap: SEALKV_SINK_CAP,
                blk_tokens: SEALKV_BLK_TOKENS,
                qsa_row_bytes: qsa_blk_bytes,
                qsa_ratio,
                sealed_bases: vec![0; fa_layers],
                qsa_bases: vec![0; fa_layers],
            };
            let sealed_bytes = kv_slots * nkv * g.head_stride_bytes();
            for li in 0..fa_layers {
                match vmm.reserve(sealed_bytes, true) {
                    Ok(base) => g.sealed_bases[li] = base,
                    Err(e) => return resolve_try_kv_pool_err(req.mode, &format!("a sealed plane could not be reserved ({e:#})"), Some(&e)),
                }
                if qsa_on && qsa_bytes > 0 {
                    match vmm.reserve(qsa_bytes, true) {
                        Ok(base) => g.qsa_bases[li] = base,
                        Err(e) => return resolve_try_kv_pool_err(req.mode, &format!("a QSA plane could not be reserved ({e:#})"), Some(&e)),
                    }
                }
            }
            if req.mode == crate::kv_vmm::Mode::Lazy && qsa_on && qsa_blk_bytes > 0 {
                let q_step = qsa_ratio * page_aligned_row_step(qsa_blk_bytes);
                if !stride.is_multiple_of(q_step) {
                    crate::reprintln!(
                        "[kv-vmm] note: max-seq-len {stride} is not a multiple of {q_step} rows, so the \
                         pooled QSA plane does not start on 2 MiB page boundaries ({qsa_blk_bytes} B/block): \
                         active-lane forks copy QSA instead of aliasing. Use a multiple of {q_step} for full aliasing.");
                }
            }
            g.pool_geom()
        } else {
            let mut g = RowPoolGeom {
                cap: stride,
                slots: kv_slots,
                nkv,
                k_row_bytes: self.kv_k_elems_per_pos() * 2,
                v_row_bytes: self.kv_v_elems_per_pos() * 2,
                qsa_row_bytes: qsa_blk_bytes,
                qsa_ratio,
                k_bases: vec![0; fa_layers],
                v_bases: vec![0; fa_layers],
                qsa_bases: vec![0; fa_layers],
            };
            let k_bytes = kv_slots * nkv * stride * g.k_row_bytes;
            let v_bytes = kv_slots * nkv * stride * g.v_row_bytes;
            for li in 0..fa_layers {
                match vmm.reserve(k_bytes, true) {
                    Ok(base) => g.k_bases[li] = base,
                    Err(e) => return resolve_try_kv_pool_err(req.mode, &format!("a K plane could not be reserved ({e:#})"), Some(&e)),
                }
                match vmm.reserve(v_bytes, true) {
                    Ok(base) => g.v_bases[li] = base,
                    Err(e) => return resolve_try_kv_pool_err(req.mode, &format!("a V plane could not be reserved ({e:#})"), Some(&e)),
                }
                if qsa_on && qsa_bytes > 0 {
                    match vmm.reserve(qsa_bytes, true) {
                        Ok(base) => g.qsa_bases[li] = base,
                        Err(e) => return resolve_try_kv_pool_err(req.mode, &format!("a QSA plane could not be reserved ({e:#})"), Some(&e)),
                    }
                }
            }
            // Say it at boot when the stride cannot page-align a plane: those forks
            // copy unaligned planes instead of aliasing them.
            if req.mode == crate::kv_vmm::Mode::Lazy {
                let k_step = page_aligned_row_step(g.k_row_bytes);
                let v_step = page_aligned_row_step(g.v_row_bytes);
                let q_step = if qsa_on && qsa_blk_bytes > 0 { qsa_ratio * page_aligned_row_step(qsa_blk_bytes) } else { 1 };
                let mut copies = Vec::new();
                if !stride.is_multiple_of(k_step) { copies.push("K"); }
                if !stride.is_multiple_of(v_step) { copies.push("V"); }
                if qsa_on && !stride.is_multiple_of(q_step) { copies.push("QSA"); }
                if !copies.is_empty() {
                    let step = k_step.max(v_step).max(q_step);
                    crate::reprintln!(
                        "[kv-vmm] note: max-seq-len {stride} is not a multiple of {step} rows, so the \
                         pooled {} plane(s) do not start on 2 MiB page boundaries at this row size \
                         (K {} B, V {} B, QSA {} B/blk): active-lane forks copy them instead of aliasing. \
                         Use a max-seq-len that is a multiple of {step} for full page aliasing.",
                        copies.join("/"), g.k_row_bytes, g.v_row_bytes, qsa_blk_bytes);
                }
            }
            g.pool_geom()
        };
        // On lazy VMM pools where each slot's `s_state` is an exact multiple of the 2 MiB VMM page
        // (`32 * 128 * 128 * 4 = 2 MiB`), back `s_state` (including auxiliary `--prefix-cache`
        // prompt/ring checkpoint slots `kv_slots..s_state_slots`) in the same lazy VMM pool so 31
        // idle lanes AND unpopulated prefix checkpoint slots consume 0 B of physical VRAM until
        // actively mapped (~1.82+ GiB reclaimed, unlocking `--prefix-cache` on 16 GiB discrete GPUs!).
        let mut gdn_s_pooled = 0usize;
        if req.mode == crate::kv_vmm::Mode::Lazy
            && !self.tp_head_proof()
            && s_state_slots >= kv_slots
        {
            for (li, lt) in cfg.layer_types.iter().enumerate() {
                if matches!(lt, LayerType::LinearAttention) {
                    let sb = self.gdn_s_slot_bytes(li);
                    if sb > 0 && sb.is_multiple_of(KV_POOL_PAGE) {
                        match vmm.reserve(s_state_slots * sb, true) {
                            Ok(base) => {
                                geom.push_gdn_s_plane(li, base, sb);
                                gdn_s_pooled += 1;
                            }
                            Err(e) => {
                                return resolve_try_kv_pool_err(
                                    req.mode,
                                    &format!("a GDN s_state plane could not be reserved ({e:#})"),
                                    Some(&e),
                                );
                            }
                        }
                    }
                }
            }
        }
        vmm.seal();
        let mut aux_gdn = vec![req.mode == crate::kv_vmm::Mode::Full; s_state_slots];
        let floor = floor_extent(stride);
        let (mapped_rows, high_water_rows) = if req.mode == crate::kv_vmm::Mode::Full {
            (vec![stride; kv_slots], vec![stride; kv_slots])
        } else {
            let min_boot_pages = geom.slot_pages(0, floor);
            if vmm.pool_pages() < min_boot_pages {
                anyhow::bail!(
                    "--kv-pool lazy: the {:.2} GB pool cannot hold even 1 lane's floor extent \
                     ({:.2} GiB) — raise --kv-pool-gb",
                    req.pool_bytes.unwrap_or(0) as f64 / 1e9,
                    min_boot_pages as f64 * KV_POOL_PAGE as f64 / (1u64 << 30) as f64);
            }
            let _ = self.dev.bind_to_thread();
            // Always map slot 0's floor so boot CUDA-graph warmups (`slot_ids_dev = [0, ...]`)
            // have valid backing. Only pre-map idle slots `1..kv_slots` when the pool has >= 2x
            // total floor headroom; tighter pools map slots strictly on demand so a single long
            // prompt (e.g. 192K..256K in 2 GB) isn't starved by un-evictable idle floors!
            let eager_all = vmm.pool_pages() >= geom.floor_pages().saturating_mul(2);
            let pre_slots = if eager_all { kv_slots } else { 1.min(kv_slots) };
            let mut m_rows = vec![0usize; kv_slots];
            let mut hw_rows = vec![0usize; kv_slots];
            for slot in 0..pre_slots {
                for (at, len) in geom.slot_ranges(slot, floor) {
                    if let Err(e) = vmm.ensure(at, len) {
                        return resolve_try_kv_pool_err(req.mode, &format!("the floor extent could not be mapped ({e:#})"), Some(&e));
                    }
                }
                m_rows[slot] = floor;
                hw_rows[slot] = floor;
                if slot < aux_gdn.len() {
                    aux_gdn[slot] = true;
                }
            }
            (m_rows, hw_rows)
        };
        crate::kv_vmm::note_engaged(req.mode);
        use std::sync::atomic::Ordering::Relaxed;
        crate::kv_vmm::POOL_BYTES.store(vmm.pool_bytes() as u64, Relaxed);
        crate::kv_vmm::MAPPED_BYTES.store(vmm.mapped_bytes() as u64, Relaxed);
        crate::kv_vmm::RESERVED_BYTES.store(vmm.reserved_bytes() as u64, Relaxed);
        crate::reprintln!(
            "[kv-vmm] Qwen4 {}{} position planes on CUDA virtual memory ({}: pool {:.2} GiB, \
             reserved {:.2} GiB VA, mapped {:.2} GiB, {kv_slots} lanes x {stride} rows, \
             floor {} rows/lane)",
            if self.kv_sealkv { "SealKV" } else { "row-major KV" },
            if gdn_s_pooled > 0 { " + GDN s_state" } else { "" },
            if req.mode == crate::kv_vmm::Mode::Lazy { "lazy" } else { "full" },
            vmm.pool_bytes() as f64 / (1u64 << 30) as f64,
            vmm.reserved_bytes() as f64 / (1u64 << 30) as f64,
            vmm.mapped_bytes() as f64 / (1u64 << 30) as f64,
            extent_rows(KV_POOL_FLOOR_ROWS, stride));
        Ok(Some(Box::new(KvPool {
            vmm: std::sync::Mutex::new(vmm),
            geom,
            mapped_rows,
            high_water_rows,
            aux_gdn_mapped: std::sync::Mutex::new(aux_gdn),
        })))
    }

    /// True when `slot`'s `s_state` pages are currently mapped (always true when `s_state` is not
    /// lazy-VMM pooled; checks `mapped_rows` for primary KV slots `< kv_slots` and `aux_gdn_mapped`
    /// for auxiliary `--prefix-cache` prompt/ring checkpoint slots `>= kv_slots`).
    pub fn kv_pool_gdn_slot_mapped(&self, state: &BatchGpuState, slot: usize) -> bool {
        if slot >= state.s_state_slots {
            return false;
        }
        if !state.s_state_pooled || !self.kv_pool_lazy(state) {
            return true;
        }
        let Some(p) = state.kv_pool.as_ref() else {
            return true;
        };
        if slot < p.mapped_rows.len() && p.mapped_rows[slot] > 0 {
            return true;
        }
        p.aux_gdn_mapped
            .lock()
            .unwrap()
            .get(slot)
            .copied()
            .unwrap_or(false)
    }

    /// Ensure physical 2 MiB VMM pages are mapped for `slot`'s `PlaneRole::GdnS` planes.
    /// Returns `false` cleanly (with zero partial leaks) if the lazy pool lacks free pages.
    pub fn kv_pool_ensure_aux_gdn_slot(&self, state: &BatchGpuState, slot: usize) -> bool {
        if slot >= state.s_state_slots {
            return false;
        }
        if !state.s_state_pooled || !self.kv_pool_lazy(state) {
            return true;
        }
        let Some(p) = state.kv_pool.as_ref() else {
            return true;
        };
        if slot < p.mapped_rows.len() && p.mapped_rows[slot] > 0 {
            return true;
        }
        {
            let gm = p.aux_gdn_mapped.lock().unwrap();
            if gm.get(slot).copied().unwrap_or(false) {
                return true;
            }
        }
        let ranges = p.geom.gdn_s_slot_ranges(slot);
        if ranges.is_empty() {
            return true;
        }
        let _ = self.dev.bind_to_thread();
        let mut vmm = p.vmm.lock().unwrap();
        if vmm.pages_needed_union(&ranges).unwrap_or(usize::MAX) > vmm.free_pages() {
            return false;
        }
        for &(at, len) in &ranges {
            if vmm.ensure(at, len).is_err() {
                for &(at2, len2) in &ranges {
                    let _ = vmm.drop_range(at2, len2);
                }
                crate::kv_vmm::MAPPED_BYTES.store(
                    vmm.mapped_bytes() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
                return false;
            }
        }
        crate::kv_vmm::MAPPED_BYTES.store(
            vmm.mapped_bytes() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        drop(vmm);
        let mut gm = p.aux_gdn_mapped.lock().unwrap();
        if let Some(flag) = gm.get_mut(slot) {
            *flag = true;
        }
        true
    }

    /// Unmap auxiliary `--prefix-cache` `PlaneRole::GdnS` pages for `slots` (`slot >= kv_slots`),
    /// returning freed physical 2 MiB pages back to `KvVmm`.
    pub fn kv_pool_drop_aux_gdn_slots(&self, state: &BatchGpuState, slots: &[usize]) -> usize {
        if !state.s_state_pooled || !self.kv_pool_lazy(state) || slots.is_empty() {
            return 0;
        }
        let Some(p) = state.kv_pool.as_ref() else {
            return 0;
        };
        let any_mapped = {
            let gm = p.aux_gdn_mapped.lock().unwrap();
            slots
                .iter()
                .any(|&s| s >= p.mapped_rows.len() && gm.get(s).copied().unwrap_or(false))
        };
        if !any_mapped {
            return 0;
        }
        self.sync_stream();
        let _ = self.dev.bind_to_thread();
        let mut freed = 0usize;
        let mut vmm = p.vmm.lock().unwrap();
        let mut gm = p.aux_gdn_mapped.lock().unwrap();
        for &slot in slots {
            if slot < p.mapped_rows.len() || !gm.get(slot).copied().unwrap_or(false) {
                continue;
            }
            for (at, len) in p.geom.gdn_s_slot_ranges(slot) {
                freed += vmm.drop_range(at, len).unwrap_or(0);
            }
            gm[slot] = false;
        }
        crate::kv_vmm::MAPPED_BYTES.store(
            vmm.mapped_bytes() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        freed
    }

    /// True when this state's positional planes are pool-backed and mapped on demand.
    pub fn kv_pool_lazy(&self, state: &BatchGpuState) -> bool {
        state.kv_pool.as_ref().map_or(false, |p| p.lazy())
    }

    /// Rows currently guaranteed contiguously mapped for `slot` (0 when sparse or pool off).
    pub fn kv_pool_mapped_rows(&self, state: &BatchGpuState, slot: usize) -> usize {
        state.kv_pool.as_ref()
            .and_then(|p| p.mapped_rows.get(slot).copied()).unwrap_or(0)
    }

    /// Upper bound of any row possibly mapped or aliased for `slot` (never zeroed by
    /// privatization/rollback so eviction & truncation cannot leak pages past floor).
    pub fn kv_pool_high_water_rows(&self, state: &BatchGpuState, slot: usize) -> usize {
        state.kv_pool.as_ref()
            .and_then(|p| p.high_water_rows.get(slot).copied()).unwrap_or(0)
    }

    /// Unmapped pages left in the lazy pool (None = no lazy pool).
    pub fn kv_pool_free_pages(&self, state: &BatchGpuState) -> Option<usize> {
        let p = state.kv_pool.as_ref()?;
        let g = p.vmm.lock().unwrap();
        (g.mode() == crate::kv_vmm::Mode::Lazy).then(|| g.free_pages())
    }

    /// Boot-time pool summary `(engaged, pool_bytes, reserved_bytes, free_pages)` for TP
    /// agreement (`engaged`: 1 = full, 2 = lazy; `None` = stock allocation).
    pub fn kv_pool_boot_stats(&self, state: &BatchGpuState) -> Option<(u64, usize, usize, usize)> {
        let p = state.kv_pool.as_ref()?;
        let g = p.vmm.lock().unwrap();
        let engaged = if g.mode() == crate::kv_vmm::Mode::Lazy { 2 } else { 1 };
        Some((engaged, g.pool_bytes(), g.reserved_bytes(), g.free_pages()))
    }

    /// Extra mappings beyond the first for physical pages currently aliased across lanes.
    pub fn kv_pool_shared_mappings(&self, state: &BatchGpuState) -> usize {
        let Some(p) = state.kv_pool.as_ref() else { return 0 };
        let g = p.vmm.lock().unwrap();
        if g.mode() != crate::kv_vmm::Mode::Lazy {
            return 0;
        }
        g.shared_mappings()
    }

    /// Read-only dry-run: exact physical pages freed by evicting `victims` in order all the way
    /// down to `0` rows (matching Phase 1 floor truncation + Phase 2 deep eviction, tracking
    /// cumulative refcount decrements across idle-to-idle shared pages).
    pub fn kv_pool_victims_pages_freed(&self, state: &BatchGpuState, victims: &[usize]) -> usize {
        if victims.is_empty() {
            return 0;
        }
        let Some(p) = state.kv_pool.as_ref() else { return 0 };
        let g = p.vmm.lock().unwrap();
        if g.mode() != crate::kv_vmm::Mode::Lazy {
            return 0;
        }
        let drop_lists: Vec<Vec<(u64, usize)>> = victims
            .iter()
            .map(|&slot| p.geom.slot_drop_ranges(slot, 0))
            .collect();
        g.pages_freed_seq(&drop_lists).unwrap_or(0)
    }

    /// Pages `kv_pool_ensure(slot, rows)` would map right now (dry run, union-exact).
    pub fn kv_pool_pages_needed(&self, state: &BatchGpuState, slot: usize, rows: usize) -> usize {
        let Some(p) = state.kv_pool.as_ref() else { return 0 };
        let want = super::kv_pool_geom::extent_rows(rows, p.geom.cap());
        if want <= p.mapped_rows.get(slot).copied().unwrap_or(0) {
            return 0;
        }
        let g = p.vmm.lock().unwrap();
        if g.mode() == crate::kv_vmm::Mode::Full {
            return 0;
        }
        g.pages_needed_union(&p.geom.slot_ranges(slot, want)).unwrap_or(usize::MAX)
    }

    /// Exact new pool pages a non-fork admission on `slot` for `plen` tokens (reusing
    /// `sealed_keep`/`qsa_keep`) needs: unmapped pages inside `extent(plen)` PLUS aliased
    /// pages inside `extent(plen)` past keep that privatization will unmap (returning 0
    /// pages to `free` while `refs > 1`) and `ensure` must refill privately.
    pub fn kv_pool_slot_net_pages_needed(
        &self, state: &BatchGpuState, slot: usize, plen: usize,
        sealed_keep: usize, qsa_keep: usize,
    ) -> usize {
        let Some(p) = state.kv_pool.as_ref() else { return 0 };
        let g = p.vmm.lock().unwrap();
        if g.mode() != crate::kv_vmm::Mode::Lazy {
            return 0;
        }
        let want = super::kv_pool_geom::extent_rows(plen, p.geom.cap());
        let ext_ranges = p.geom.slot_ranges(slot, want);
        let unmapped = g.pages_needed_union(&ext_ranges).unwrap_or(usize::MAX);
        // Any shared page inside `ext_ranges` that also overlaps `slot_write_ranges_past`
        // will be unmapped (0 freed) and refilled privately.
        let write_ranges = p.geom.slot_write_ranges_past(slot, sealed_keep, qsa_keep);
        let shared_in_write = g.shared_pages_touched_union(&write_ranges).unwrap_or(0);
        // Cap by total pages in `ext_ranges` (shared pages beyond `want` are unmapped and NOT refilled).
        let shared_in_ext = g.shared_pages_touched_union(&ext_ranges).unwrap_or(0);
        unmapped.saturating_add(shared_in_write.min(shared_in_ext))
    }

    /// Exact net pool pages an active-lane fork from `src` into `dst` (reusing `reuse`,
    /// extending to `plen`) needs: `total_pages(dst, extent(plen)) - shared_pages - priv_in_ext`.
    /// Accounts accurately for private pages already in `dst` (whether kept or returned to
    /// `free` by `drop_range`) without double-counting aliased pages!
    pub fn kv_pool_fork_pages_needed(
        &self, state: &BatchGpuState, src: usize, dst: usize, reuse: usize, plen: usize, seal_end: usize,
    ) -> usize {
        let Some(p) = state.kv_pool.as_ref() else { return 0 };
        let g = p.vmm.lock().unwrap();
        if g.mode() != crate::kv_vmm::Mode::Lazy {
            return 0;
        }
        let want = super::kv_pool_geom::extent_rows(plen, p.geom.cap());
        let ext_ranges = p.geom.slot_ranges(dst, want);
        let total = super::kv_pool_geom::union_pages(&ext_ranges);
        let shared = p.geom.alias_plan(src, dst, reuse, seal_end).shared_pages();
        let priv_mapped = g.private_pages_mapped_union(&ext_ranges).unwrap_or(0);
        total.saturating_sub(shared).saturating_sub(priv_mapped)
    }

    /// Distinct straddling aliased pages that `kv_pool_privatize_past_split` needs to
    /// COW-refill privately (bounded by <= number of ranges, typically <= 50).
    pub fn kv_pool_cow_pages_needed(
        &self, state: &BatchGpuState, slot: usize, sealed_keep_rows: usize, qsa_keep_rows: usize,
    ) -> usize {
        let Some(p) = state.kv_pool.as_ref() else { return 0 };
        let g = p.vmm.lock().unwrap();
        if g.mode() != crate::kv_vmm::Mode::Lazy {
            return 0;
        }
        let page = super::kv_pool_geom::KV_POOL_PAGE as u64;
        let mut seen = std::collections::HashSet::new();
        for (at, _len) in p.geom.slot_write_ranges_past(slot, sealed_keep_rows, qsa_keep_rows) {
            if at % page != 0 && g.is_shared_page(at) {
                seen.insert(at - at % page);
            }
        }
        seen.len()
    }

    /// Whether a `rows`-token lane plus every other lane's floor fits the pool at all
    /// (the admission "can this prompt ever run" test; true when the pool is off/full).
    pub fn kv_pool_fits_alone(&self, state: &BatchGpuState, rows: usize) -> bool {
        let Some(p) = state.kv_pool.as_ref() else { return true };
        let g = p.vmm.lock().unwrap();
        if g.mode() == crate::kv_vmm::Mode::Full {
            return true;
        }
        p.geom.fits_alone(rows, g.pool_pages())
    }

    /// Transactional: if the pool cannot cover the extent, nothing is mapped and the
    /// error is the `kv_vmm::is_exhausted` shape the eviction loop keys on.
    pub fn kv_pool_ensure(&self, state: &mut BatchGpuState, slot: usize, rows: usize)
        -> anyhow::Result<()>
    {
        let Some(p) = state.kv_pool.as_mut() else { return Ok(()) };
        anyhow::ensure!(slot < p.mapped_rows.len(),
            "kv-vmm: slot {slot} >= pooled slots {}", p.mapped_rows.len());
        let want = super::kv_pool_geom::extent_rows(rows, p.geom.cap());
        if want <= p.mapped_rows.get(slot).copied().unwrap_or(0) {
            return Ok(());
        }
        let ranges = p.geom.slot_ranges(slot, want);
        let mut g = p.vmm.lock().unwrap();
        if g.mode() == crate::kv_vmm::Mode::Full {
            p.mapped_rows[slot] = p.geom.cap();
            p.high_water_rows[slot] = p.geom.cap();
            return Ok(());
        }
        let need = g.pages_needed_union(&ranges)?;
        if need > g.free_pages() {
            anyhow::bail!("kv-vmm: pool exhausted (need {need} pages, {} free)", g.free_pages());
        }
        let _ = self.dev.bind_to_thread();
        // Publish high-water BEFORE mapping so a mid-loop CUDA error can still be truncated cleanly.
        p.high_water_rows[slot] = p.high_water_rows[slot].max(want);
        for (at, len) in ranges {
            g.ensure(at, len)?;
        }
        p.mapped_rows[slot] = want;
        crate::kv_vmm::MAPPED_BYTES.store(
            g.mapped_bytes() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Synchronizes first (no queued kernel may still read those rows). The caller
    /// must have archived the slot's cached prefix before this call.
    pub fn kv_pool_truncate(&self, state: &mut BatchGpuState, slot: usize, keep_rows: usize)
        -> anyhow::Result<()>
    {
        let Some(p) = state.kv_pool.as_mut() else { return Ok(()) };
        anyhow::ensure!(slot < p.mapped_rows.len(),
            "kv-vmm: slot {slot} >= pooled slots {}", p.mapped_rows.len());
        let keep = super::kv_pool_geom::extent_rows(
            keep_rows.max(super::kv_pool_geom::KV_POOL_FLOOR_ROWS), p.geom.cap());
        if keep >= p.high_water_rows[slot] && keep >= p.mapped_rows[slot] {
            return Ok(());
        }
        let ranges = p.geom.slot_drop_ranges(slot, keep);
        let mut g = p.vmm.lock().unwrap();
        if g.mode() == crate::kv_vmm::Mode::Full {
            return Ok(());
        }
        let _ = self.dev.bind_to_thread();
        self.dev.synchronize().map_err(|e| anyhow::anyhow!("kv-vmm truncate sync: {e:?}"))?;
        self.sync_stream();
        // Publish the reduced extent BEFORE the first unmap: if an unmap fails part-way,
        // the next ensure will not fast-path over rows already gone.
        p.mapped_rows[slot] = p.mapped_rows[slot].min(keep);
        for (at, len) in ranges {
            g.drop_range(at, len)?;
        }
        p.high_water_rows[slot] = keep;
        crate::kv_vmm::MAPPED_BYTES.store(
            g.mapped_bytes() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Deep-evict an idle slot all the way down to `0` mapped rows, returning 100% of its
    /// physical pages (including the floor) back to the lazy KV pool. Synchronizes first so
    /// no queued kernel may still access `slot`; next admission remaps cleanly via `kv_pool_ensure`.
    pub fn kv_pool_truncate_zero(&self, state: &mut BatchGpuState, slot: usize)
        -> anyhow::Result<()>
    {
        let Some(p) = state.kv_pool.as_mut() else { return Ok(()) };
        anyhow::ensure!(slot < p.mapped_rows.len(),
            "kv-vmm: slot {slot} >= pooled slots {}", p.mapped_rows.len());
        if p.high_water_rows[slot] == 0 && p.mapped_rows[slot] == 0 {
            return Ok(());
        }
        let ranges = p.geom.slot_drop_ranges(slot, 0);
        let mut g = p.vmm.lock().unwrap();
        if g.mode() == crate::kv_vmm::Mode::Full {
            return Ok(());
        }
        let _ = self.dev.bind_to_thread();
        self.dev.synchronize().map_err(|e| anyhow::anyhow!("kv-vmm deep-truncate sync: {e:?}"))?;
        self.sync_stream();
        p.mapped_rows[slot] = 0;
        for (at, len) in ranges {
            g.drop_range(at, len)?;
        }
        p.high_water_rows[slot] = 0;
        crate::kv_vmm::MAPPED_BYTES.store(
            g.mapped_bytes() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Zero only the currently mapped, private positional ranges of `slot` on `self.stream`
    /// (safe under `--kv-pool lazy` for `--zero-kv=1` hygiene: never touches unmapped or RO VA).
    fn kv_pool_zero_mapped_slot(&self, state: &BatchGpuState, slot: usize) {
        let Some(p) = state.kv_pool.as_ref() else { return };
        let mapped = p.mapped_rows.get(slot).copied().unwrap_or(0);
        if mapped == 0 {
            return;
        }
        let g = p.vmm.lock().unwrap();
        let ranges = p.geom.slot_ranges(slot, mapped);
        // Only zero when no page in the slot's mapped prefix is still aliased RO.
        if g.shared_pages_touched_union(&ranges).unwrap_or(1) != 0 {
            return;
        }
        let stream = self.stream.stream;
        unsafe {
            for (at, len) in ranges {
                cudarc::driver::sys::cuMemsetD8Async(
                    at as cudarc::driver::sys::CUdeviceptr, 0, len, stream);
            }
        }
    }

    /// The source slot's sealed frontier (positions below it are sealed and
    /// immutable); 0 when SealKV is off.
    pub fn sealkv_seal_end(&self, state: &BatchGpuState, slot: usize) -> usize {
        state.sealkv_seal_end_host.get(slot).copied().unwrap_or(0)
    }

    /// Unmap every aliased page `slot` would write when resuming at `keep_rows`,
    /// including the straddling page, so `kv_pool_ensure` refills them privately.
    /// Pages wholly inside the kept prefix stay shared.
    pub fn kv_pool_privatize_past(
        &self, state: &mut BatchGpuState, slot: usize, keep_rows: usize,
    ) -> anyhow::Result<usize> {
        self.kv_pool_privatize_past_split(state, slot, keep_rows, keep_rows)
    }

    /// Separate sealed/QSA keep rows: the sealed keep may be the 16-aligned boundary
    /// below the resume point, whose partial block the suffix prefill reseals.
    /// Transactional on pool headroom: checks `cow_needed <= g.free_pages()` up front
    /// before modifying any page table.
    pub fn kv_pool_privatize_past_split(
        &self, state: &mut BatchGpuState, slot: usize,
        sealed_keep_rows: usize, qsa_keep_rows: usize,
    ) -> anyhow::Result<usize> {
        let Some(p) = state.kv_pool.as_mut() else { return Ok(0) };
        anyhow::ensure!(slot < p.mapped_rows.len(),
            "kv-vmm: slot {slot} >= pooled slots {}", p.mapped_rows.len());
        let ranges = p.geom.slot_write_ranges_past(slot, sealed_keep_rows, qsa_keep_rows);
        let mut g = p.vmm.lock().unwrap();
        if g.mode() != crate::kv_vmm::Mode::Lazy {
            return Ok(0);
        }
        let shared = g.shared_pages_touched_union(&ranges)?;
        if shared == 0 {
            return Ok(0);
        }
        let page = super::kv_pool_geom::KV_POOL_PAGE as u64;
        // Transactional check: ensure enough free pages exist for every straddling COW refill
        // BEFORE unmapping a single page.
        let mut cow_pages = std::collections::HashSet::new();
        for &(at, _len) in &ranges {
            if at % page != 0 && g.is_shared_page(at) {
                cow_pages.insert(at - at % page);
            }
        }
        if cow_pages.len() > g.free_pages() {
            anyhow::bail!(
                "kv-vmm: pool exhausted (COW privatize needs {} pages, {} free)",
                cow_pages.len(), g.free_pages());
        }
        let _ = self.dev.bind_to_thread();
        self.dev.synchronize().map_err(|e| anyhow::anyhow!("kv-vmm privatize sync: {e:?}"))?;
        self.sync_stream();
        // Bookkeeping no longer describes a contiguous mapping; reset mapped_rows so the next
        // ensure rescans, while PRESERVING high_water_rows so truncation/eviction cannot leak!
        p.mapped_rows[slot] = 0;
        let stream = self.stream.stream;
        let mut n = 0usize;
        for (at, len) in ranges {
            // COW: an aliased page straddling the write start holds kept
            // prefix bytes before `at`; stage them, unmap, refill private,
            // and copy them back.
            let cow = if at % page != 0 && g.is_shared_page(at) {
                let page_at = at - at % page;
                let keep_b = (at - page_at) as usize;
                let staging = self.dev.alloc_zeros::<u8>(keep_b)
                    .map_err(|e| anyhow::anyhow!("kv-vmm privatize COW staging: {e:?}"))?;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(
                        *staging.device_ptr(), page_at, keep_b, stream)?;
                }
                self.sync_stream();
                Some((page_at, keep_b, staging))
            } else {
                None
            };
            n += g.privatize_range(at, len)?;
            if let Some((page_at, keep_b, staging)) = cow {
                g.ensure(page_at, page as usize)?;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(
                        page_at, *staging.device_ptr(), keep_b, stream)?;
                }
                self.sync_stream();
            }
        }
        crate::kv_vmm::MAPPED_BYTES.store(
            g.mapped_bytes() as u64, std::sync::atomic::Ordering::Relaxed);
        crate::kv_vmm::SHARED_PAGES.store(
            g.shared_mappings() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(n)
    }

    /// The caller archives `dst`'s cached prefix first; this privatizes whatever
    /// aliased pages `dst` still holds, then maps the shared pages (or prepares a
    /// copy-only fork when the stride is unaligned and `plan.copy_bytes() > 0`).
    pub fn kv_pool_alias_fork(
        &self, state: &mut BatchGpuState, src: usize, dst: usize, reuse: usize, seal_end: usize,
    ) -> anyhow::Result<super::kv_pool_geom::AliasPlan> {
        anyhow::ensure!(src != dst, "kv-vmm: alias fork source == destination slot {src}");
        self.kv_pool_privatize_past(state, dst, 0)?;
        let Some(p) = state.kv_pool.as_mut() else {
            anyhow::bail!("kv-vmm: alias fork without a pool");
        };
        let plan = p.geom.alias_plan(src, dst, reuse, seal_end);
        anyhow::ensure!(plan.shared_pages() > 0 || plan.copy_bytes() > 0,
            "kv-vmm: alias fork of {reuse} tokens has nothing to alias or copy");
        let mut g = p.vmm.lock().unwrap();
        anyhow::ensure!(g.mode() == crate::kv_vmm::Mode::Lazy,
            "kv-vmm: alias fork is lazy-pool only");
        let _ = self.dev.bind_to_thread();
        self.dev.synchronize().map_err(|e| anyhow::anyhow!("kv-vmm alias sync: {e:?}"))?;
        self.sync_stream();
        if plan.shared_pages() == 0 {
            // Copy-only fork (unaligned stride): no pages to alias; leave dst's existing
            // private pages intact for kv_pool_room + kv_pool_copy_fork_tail.
            return Ok(plan);
        }
        p.mapped_rows[dst] = 0;
        let reuse_ext = super::kv_pool_geom::extent_rows(reuse, p.geom.cap());
        p.high_water_rows[dst] = p.high_water_rows[dst].max(reuse_ext);
        // Slot floors are private pages and alias_range needs the destination unmapped:
        // hand them back first (privatize_past only unmaps aliased pages).
        for r in &plan.ranges {
            if r.shared_len > 0 {
                g.drop_range(r.dst_at, r.shared_len)?;
            }
        }
        let mut done: Vec<(u64, usize)> = Vec::new();
        for r in &plan.ranges {
            if r.shared_len == 0 {
                continue;
            }
            match g.alias_range(r.src_at, r.dst_at, r.shared_len) {
                Ok(_) => done.push((r.dst_at, r.shared_len)),
                Err(e) => {
                    for (at, len) in done {
                        let _ = g.drop_range(at, len);
                    }
                    crate::kv_vmm::SHARED_PAGES.store(
                        g.shared_mappings() as u64, std::sync::atomic::Ordering::Relaxed);
                    return Err(e);
                }
            }
        }
        crate::kv_vmm::SHARED_PAGES.store(
            g.shared_mappings() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(plan)
    }

    /// Drop the destination's aliased mappings; the source and the pages are untouched.
    /// Preserves `high_water_rows[dst]` so a subsequent `kv_pool_truncate` can release
    /// any private pages left past the floor.
    pub fn kv_pool_alias_rollback(
        &self, state: &mut BatchGpuState, dst: usize, plan: &super::kv_pool_geom::AliasPlan,
    ) {
        let Some(p) = state.kv_pool.as_mut() else { return };
        let mut g = p.vmm.lock().unwrap();
        if g.mode() != crate::kv_vmm::Mode::Lazy {
            return;
        }
        let _ = self.dev.bind_to_thread();
        let _ = self.dev.synchronize();
        self.sync_stream();
        p.mapped_rows[dst] = 0;
        for r in &plan.ranges {
            if r.shared_len > 0 {
                let _ = g.drop_range(r.dst_at, r.shared_len);
            }
        }
        crate::kv_vmm::SHARED_PAGES.store(
            g.shared_mappings() as u64, std::sync::atomic::Ordering::Relaxed);
    }

    /// Copy each range's partial tail, the sink/tail rings, and set the seal frontier.
    /// The GDN/PLE checkpoint copy is the caller's.
    pub fn kv_pool_copy_fork_tail(
        &self, state: &mut BatchGpuState, src: usize, dst: usize, reuse: usize,
        seal_end: usize, plan: &super::kv_pool_geom::AliasPlan,
    ) -> anyhow::Result<()> {
        let cfg = &self.cfg;
        let nkv = self.eff_num_kv_heads();
        let hd = cfg.head_dim;
        let stream = self.stream.stream;
        for r in &plan.ranges {
            if r.copy_len > 0 {
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(
                        r.dst_at + r.shared_len as u64,
                        r.src_at + r.shared_len as u64,
                        r.copy_len, stream)?;
                }
            }
        }
        // Under the compact pooled-only QSA indexer, `qsa_pool` / `qsa_pool_q8` is ALREADY a
        // VMM `PlaneRole::Qsa` plane (aliased + tail-copied by `plan.ranges` above). When Q8 is
        // active, also copy the tiny stock-allocated per-block f32 scale slice (`<= 1 MiB/layer` at 1M).
        if state.qsa_idx_dtype == QsaIdxDtype::Q8 {
            if let Some(p) = state.kv_pool.as_ref() {
                let kv_stride = p.geom.cap();
                let ratio = cfg.indexer_compress_ratio.max(1);
                let nblk_copy = reuse / ratio;
                if nblk_copy > 0 {
                    let nblk_plane = kv_stride / ratio;
                    let copy_b = nblk_copy * 4;
                    for sc in state.qsa_pool_sc.iter().flatten() {
                        let dst_p = *sc.device_ptr() + (dst * nblk_plane * 4) as u64;
                        let src_p = *sc.device_ptr() + (src * nblk_plane * 4) as u64;
                        unsafe {
                            cudarc::driver::result::memcpy_dtod_async(dst_p, src_p, copy_b, stream)?;
                        }
                    }
                }
            }
        }
        if !self.kv_sealkv {
            return Ok(());
        }
        for (li, lt) in cfg.layer_types.iter().enumerate() {
            if !matches!(lt, LayerType::FullAttention) {
                continue;
            }
            let sl = state.sealkv_layers[li].as_ref().expect("sealkv layer");
            let sink_b = nkv * SEALKV_SINK_CAP * hd * 2;
            let tail_b = nkv * SEALKV_TAIL_CAP * hd * 2;
            unsafe {
                cudarc::driver::result::memcpy_dtod_async(
                    *sl.k_sink.device_ptr() + (dst * sink_b) as u64,
                    *sl.k_sink.device_ptr() + (src * sink_b) as u64, sink_b, stream)?;
                cudarc::driver::result::memcpy_dtod_async(
                    *sl.v_sink.device_ptr() + (dst * sink_b) as u64,
                    *sl.v_sink.device_ptr() + (src * sink_b) as u64, sink_b, stream)?;
                cudarc::driver::result::memcpy_dtod_async(
                    *sl.k_tail.device_ptr() + (dst * tail_b) as u64,
                    *sl.k_tail.device_ptr() + (src * tail_b) as u64, tail_b, stream)?;
                cudarc::driver::result::memcpy_dtod_async(
                    *sl.v_tail.device_ptr() + (dst * tail_b) as u64,
                    *sl.v_tail.device_ptr() + (src * tail_b) as u64, tail_b, stream)?;
            }
        }
        // The sealed prefix stops at reuse: past it the destination's own suffix prefill
        // overwrites the copied source tail, so those blocks are not shared.
        if seal_end > reuse {
            self.sealkv_set_seal_end(state, dst, seal_end);
            self.sealkv_rewind_slot(state, dst, reuse);
        } else {
            self.sealkv_set_seal_end(state, dst, seal_end);
        }
        Ok(())
    }
}

impl GpuModel {
    /// Conservative boot memory estimate (KV + GDN + PLE + QSA + optional eager MTP slabs + decode buffers)
    /// for pre-flight [`crate::memwatch::check_boot_kv_fit`].
    pub fn estimate_boot_state_bytes(
        &self,
        kv_slots: usize,
        state_slots: usize,
        stride: usize,
        kv_pool_req: Option<KvPoolRequest>,
        mtp_has_head: bool,
        defer_mtp_kv: bool,
        max_batch: usize,
    ) -> u64 {
        self.estimate_boot_state_bytes_split(
            kv_slots, state_slots, state_slots, stride, kv_pool_req, mtp_has_head, defer_mtp_kv, max_batch,
        )
    }

    /// Split `conv_state` (`state_slots`) vs `s_state` (`s_state_slots`) boot VRAM estimate.
    /// When `s_state_slots < state_slots`, adds the `GdnForestReplay` slab footprint (`~0.38 GiB`
    /// on 35B) that replaces the `~3.84 GiB` `s_state` verify checkpoint band.
    #[allow(clippy::too_many_arguments)]
    pub fn estimate_boot_state_bytes_split(
        &self,
        kv_slots: usize,
        state_slots: usize,
        s_state_slots: usize,
        stride: usize,
        kv_pool_req: Option<KvPoolRequest>,
        mtp_has_head: bool,
        defer_mtp_kv: bool,
        max_batch: usize,
    ) -> u64 {
        let cfg = &self.cfg;
        let nkv = self.eff_num_kv_heads();
        let hd = cfg.head_dim;
        let qsa_on = self.qsa_enabled(stride);
        let qsa_dtype = self.qsa_idx_dtype();
        let qsa_ratio = cfg.indexer_compress_ratio.max(1);
        let qsa_nblk_plane = stride / qsa_ratio;
        let qsa_blk_bytes = if qsa_on { self.qsa_pool_blk_bytes() } else { 0 };
        let qsa_raw_aux_per_layer = if qsa_on {
            let ring_and_tail = (kv_slots * (QSA_RAW_RING + QSA_CKPT_TAIL_CAP) * self.qsa_raw_row_bytes()) as u64;
            let sc_b = if qsa_dtype == QsaIdxDtype::Q8 { (kv_slots * qsa_nblk_plane * 4) as u64 } else { 0 };
            ring_and_tail.saturating_add(sc_b)
        } else {
            0
        };
        let lazy_pool_bytes = kv_pool_req
            .filter(|r| r.mode == crate::kv_vmm::Mode::Lazy)
            .and_then(|r| r.pool_bytes)
            .map(|b| b as u64);

        let mut kv_bytes = lazy_pool_bytes.unwrap_or(0);
        let mut gdn_bytes = 0u64;
        let mut n_gdn = 0usize;
        for (li, lt) in cfg.layer_types.iter().enumerate() {
            match lt {
                LayerType::FullAttention => {
                    if self.kv_sealkv {
                        let sink_b = (kv_slots * nkv * SEALKV_SINK_CAP * hd * 2 * 2) as u64;
                        let tail_b = (kv_slots * nkv * SEALKV_TAIL_CAP * hd * 2 * 2) as u64;
                        kv_bytes = kv_bytes.saturating_add(sink_b).saturating_add(tail_b);
                        if lazy_pool_bytes.is_none() {
                            let max_blocks = sealkv_max_blocks(stride);
                            let sealed_b = (kv_slots * max_blocks * self.sealkv_layer_row_bytes(li)) as u64;
                            kv_bytes = kv_bytes.saturating_add(sealed_b);
                        }
                    } else if lazy_pool_bytes.is_none() {
                        let k_b = (kv_slots * nkv * stride * self.kv_k_elems_per_pos() * 2) as u64;
                        let v_b = (kv_slots * nkv * stride * self.kv_v_elems_per_pos() * 2) as u64;
                        kv_bytes = kv_bytes.saturating_add(k_b).saturating_add(v_b);
                    }
                    if qsa_on {
                        kv_bytes = kv_bytes.saturating_add(qsa_raw_aux_per_layer);
                        if lazy_pool_bytes.is_none() {
                            kv_bytes = kv_bytes.saturating_add((kv_slots * qsa_nblk_plane * qsa_blk_bytes) as u64);
                        }
                    }
                }
                LayerType::LinearAttention => {
                    n_gdn += 1;
                    let conv_b = (state_slots * self.eff_conv_dim() * cfg.conv_kernel * 4) as u64;
                    let sb = self.gdn_s_slot_bytes(li);
                    let s_pooled = lazy_pool_bytes.is_some()
                        && !self.tp_head_proof()
                        && s_state_slots >= kv_slots
                        && sb > 0
                        && sb.is_multiple_of(super::kv_pool_geom::KV_POOL_PAGE);
                    let s_b = if s_pooled {
                        0
                    } else {
                        (s_state_slots as u64).saturating_mul(sb as u64)
                    };
                    gdn_bytes = gdn_bytes.saturating_add(conv_b).saturating_add(s_b);
                }
            }
        }
        if s_state_slots < state_slots && n_gdn > 0 && self.gdn_forest_replay.get().is_none() {
            let conv_dim = self.eff_conv_dim() as u64;
            let lin_nh = self.eff_lin_v_heads() as u64;
            let verify_cols = MAX_VERIFY as u64;
            let qkv_slab = (n_gdn as u64) * verify_cols * conv_dim * 2;
            let bg_slab = (n_gdn as u64) * verify_cols * lin_nh * 2 * 4;
            let j_qkv_slab = (n_gdn as u64) * (GDN_JOURNAL_MAX_SLOTS as u64) * (GDN_JOURNAL_CAP as u64) * conv_dim * 2;
            let j_bg_slab = (n_gdn as u64) * (GDN_JOURNAL_MAX_SLOTS as u64) * (GDN_JOURNAL_CAP as u64) * lin_nh * 2 * 4;
            gdn_bytes = gdn_bytes
                .saturating_add(qkv_slab)
                .saturating_add(bg_slab)
                .saturating_add(j_qkv_slab)
                .saturating_add(j_bg_slab);
        }
        let ple_bytes = if cfg.is_q4() && cfg.ple_layer.is_some() {
            let nslot = state_slots + 1;
            let cs = (nslot * cfg.ple_conv_state_len() * cfg.resid_width() * 4) as u64;
            let ring = (nslot * cfg.ple_ngram_size.saturating_sub(1) * 4) as u64;
            cs.saturating_add(ring)
        } else {
            0
        };
        let mtp_bytes = if mtp_has_head && !defer_mtp_kv {
            let nkv_m = self.mtp_kv_heads();
            let slot_kv_elems = nkv_m * stride * hd;
            let slot_qsa_elems = self.mtp_kc_elems(stride).saturating_sub(slot_kv_elems);
            (max_batch as u64).saturating_mul(((2 * slot_kv_elems + slot_qsa_elems) * 2) as u64)
        } else {
            0
        };
        let decode_buf_bytes = (max_batch as u64).saturating_mul((cfg.vocab_size * 4) as u64);
        kv_bytes
            .saturating_add(gdn_bytes)
            .saturating_add(ple_bytes)
            .saturating_add(mtp_bytes)
            .saturating_add(decode_buf_bytes)
    }

    pub fn new_batch_state(&self, kv_slots: usize, state_slots: usize, max_seq_len: usize) -> anyhow::Result<BatchGpuState> {
        self.new_batch_state_pooled(kv_slots, state_slots, max_seq_len, None)
    }

    /// `new_batch_state` with a shared KV pool behind the positional planes (serving
    /// scheduler only; benches and probes keep the stock allocation).
    pub fn new_batch_state_pooled(&self, kv_slots: usize, state_slots: usize, max_seq_len: usize,
                                  pool_req: Option<KvPoolRequest>) -> anyhow::Result<BatchGpuState> {
        self.new_batch_state_pooled_split(kv_slots, state_slots, state_slots, max_seq_len, pool_req)
    }

    /// `new_batch_state_pooled` with an independent `s_state_slots` (`<= state_slots`) so
    /// zero-checkpoint read-only GDN verify (`gdn_ro`) omits the trailing verify-only `s_state`
    /// band (`~3.84 GiB` saved at `n_ckpt = 64` on 35B) while keeping full `conv_state` + `ple`.
    pub fn new_batch_state_pooled_split(&self, kv_slots: usize, state_slots: usize, s_state_slots: usize,
                                        max_seq_len: usize, pool_req: Option<KvPoolRequest>) -> anyhow::Result<BatchGpuState> {
        assert!(s_state_slots <= state_slots,
                "s_state_slots ({s_state_slots}) must be <= state_slots ({state_slots})");
        use anyhow::Context;
        let cfg = &self.cfg;
        let stride = max_seq_len;
        // Build the pool (reserves + floor mapping) BEFORE any plane slice exists, so a
        // non-OOM failure falls back to the stock allocation with nothing half-built, while an
        // explicit --kv-pool OOM/budget error propagates loudly.
        let kv_pool = match pool_req {
            Some(req) => self.try_kv_pool(kv_slots, s_state_slots, stride, req)?,
            None => None,
        };
        // Unwind safety: upgraded VMM pointers must NEVER be dropped via cuMemFree if a later
        // stock allocation fails cleanly (OOM). Hold them inside a small Drop guard until
        // `BatchGpuState` takes ownership.
        struct VmmSliceGuard {
            armed: bool,
            k_cache: Vec<Option<B>>,
            v_cache: Vec<Option<B>>,
            sealkv_layers: Vec<Option<SealKvLayer>>,
            qsa_pool: Vec<Option<B>>,
            qsa_pool_q8: Vec<Option<cudarc::driver::CudaSlice<u8>>>,
            s_state: Vec<Option<S>>,
            s_state_pooled: bool,
        }
        impl Drop for VmmSliceGuard {
            fn drop(&mut self) {
                if !self.armed { return; }
                for layer in self.sealkv_layers.iter_mut() {
                    if let Some(sl) = layer.take() {
                        let SealKvLayer { k_sink, v_sink, k_tail, v_tail, sealed_buf, desc_dev, .. } = sl;
                        std::mem::forget(sealed_buf);
                        drop((k_sink, v_sink, k_tail, v_tail, desc_dev));
                    }
                }
                for cache in self.k_cache.iter_mut().chain(self.v_cache.iter_mut()) {
                    if let Some(slice) = cache.take() { std::mem::forget(slice); }
                }
                for q in self.qsa_pool.iter_mut() {
                    if let Some(slice) = q.take() { std::mem::forget(slice); }
                }
                for q in self.qsa_pool_q8.iter_mut() {
                    if let Some(slice) = q.take() { std::mem::forget(slice); }
                }
                if self.s_state_pooled {
                    for s in self.s_state.iter_mut() {
                        if let Some(slice) = s.take() { std::mem::forget(slice); }
                    }
                }
            }
        }
        let mut guard = VmmSliceGuard {
            armed: kv_pool.is_some(),
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            sealkv_layers: Vec::new(),
            qsa_pool: Vec::new(),
            qsa_pool_q8: Vec::new(),
            s_state: Vec::new(),
            s_state_pooled: false,
        };
        let mut fa_ord = 0usize; // full-attention layer ordinal (pool plane index)
        let mut conv_state = vec![];
        let mut kv_mirror = vec![];
        let (sealkv_seal_end_dev, sealkv_seal_end_host) = if self.kv_sealkv {
            let init = vec![SEALKV_SINK_CAP as i32; kv_slots];
            let dev_end = self.dev.htod_sync_copy(&init).context("alloc sealkv seal_end_dev")?;
            (Some(dev_end), vec![SEALKV_SINK_CAP; kv_slots])
        } else {
            (None, Vec::new())
        };
        for (li, lt) in cfg.layer_types.iter().enumerate() {
            match lt {
                LayerType::FullAttention => {
                    if self.kv_sealkv {
                        let nkv = self.eff_num_kv_heads();
                        let hd = cfg.head_dim;
                        anyhow::ensure!(hd % 128 == 0 && hd <= 512, "SealKV needs head_dim % 128 == 0 and <= 512 (got {hd})");
                        // Pooled: the geometry's stride (page-padded under lazy).
                        let max_blocks = kv_pool.as_ref()
                            .and_then(|p| p.geom.seal_max_blocks)
                            .unwrap_or_else(|| sealkv_max_blocks(stride));
                        let blk_bytes = self.sealkv_blk_bytes();
                        let k4_sub_mask = self.sealkv_layer_k4_mask(li);
                        let sink_elems = kv_slots * nkv * SEALKV_SINK_CAP * hd;
                        let tail_elems = kv_slots * nkv * SEALKV_TAIL_CAP * hd;
                        let sealed_bytes = kv_slots * max_blocks * self.sealkv_layer_row_bytes(li);
                        let k_sink = self.dev.alloc_zeros::<half::bf16>(sink_elems)
                            .with_context(|| format!("allocate SealKV k_sink L{li} ({} B)", sink_elems * 2))?;
                        let v_sink = self.dev.alloc_zeros::<half::bf16>(sink_elems)
                            .with_context(|| format!("allocate SealKV v_sink L{li} ({} B)", sink_elems * 2))?;
                        let k_tail = self.dev.alloc_zeros::<half::bf16>(tail_elems)
                            .with_context(|| format!("allocate SealKV k_tail L{li} ({} B)", tail_elems * 2))?;
                        let v_tail = self.dev.alloc_zeros::<half::bf16>(tail_elems)
                            .with_context(|| format!("allocate SealKV v_tail L{li} ({} B)", tail_elems * 2))?;
                        // Pooled: a view over the VMM reservation (Drop leaks the handle).
                        let sealed_buf = match kv_pool.as_ref() {
                            Some(p) => unsafe {
                                self.dev.upgrade_device_ptr::<u8>(
                                    p.geom.plane_base(
                                        super::kv_pool_geom::PlaneRole::Sealed, fa_ord),
                                    sealed_bytes)
                            },
                            None => self.dev.alloc_zeros::<u8>(sealed_bytes)
                                .with_context(|| format!("allocate SealKV sealed_buf L{li} ({sealed_bytes} B)"))?,
                        };
                        let desc_host: [u64; 9] = [
                            *k_sink.device_ptr() as u64,
                            *v_sink.device_ptr() as u64,
                            *k_tail.device_ptr() as u64,
                            *v_tail.device_ptr() as u64,
                            *sealed_buf.device_ptr() as u64,
                            *sealkv_seal_end_dev.as_ref().unwrap().device_ptr() as u64,
                            *self.sealkv_lut_f16.as_ref().unwrap().device_ptr() as u64,
                            max_blocks as u64,
                            k4_sub_mask,
                        ];
                        let desc_dev = self.dev.htod_sync_copy(&desc_host)
                            .with_context(|| format!("allocate SealKV desc L{li}"))?;
                        guard.sealkv_layers.push(Some(SealKvLayer {
                            k_sink, v_sink, k_tail, v_tail, sealed_buf, desc_dev, max_blocks, blk_bytes, k4_sub_mask,
                        }));
                        guard.k_cache.push(None);
                        guard.v_cache.push(None);
                    } else {
                        let k_per_pos = self.kv_k_elems_per_pos();
                        let v_per_pos = self.kv_v_elems_per_pos();
                        let k_elems = kv_slots * self.eff_num_kv_heads() * stride * k_per_pos;
                        let v_elems = kv_slots * self.eff_num_kv_heads() * stride * v_per_pos;
                        let (k_slice, v_slice) = match kv_pool.as_ref() {
                            Some(p) => unsafe {
                                use super::kv_pool_geom::PlaneRole;
                                (self.dev.upgrade_device_ptr::<half::bf16>(
                                     p.geom.plane_base(PlaneRole::K, fa_ord), k_elems),
                                 self.dev.upgrade_device_ptr::<half::bf16>(
                                     p.geom.plane_base(PlaneRole::V, fa_ord), v_elems))
                            },
                            None => (
                                self.dev.alloc_zeros::<half::bf16>(k_elems)
                                    .with_context(|| format!("allocate K cache L{li} ({} B)", k_elems * 2))?,
                                self.dev.alloc_zeros::<half::bf16>(v_elems)
                                    .with_context(|| format!("allocate V cache L{li} ({} B)", v_elems * 2))?,
                            ),
                        };
                        guard.k_cache.push(Some(k_slice));
                        guard.v_cache.push(Some(v_slice));
                        guard.sealkv_layers.push(None);
                    }
                    conv_state.push(None); guard.s_state.push(None);
                    kv_mirror.push((0..kv_slots).map(|_| None).collect());   // E2 Fix 2: allocated per slot, lazily
                    fa_ord += 1;
                }
                LayerType::LinearAttention => {
                    // TP=2 mixer-sharded: each box holds only its half of the GDN heads, so the conv and
                    // recurrent state halve too and never cross the wire.
                    let conv_dim = self.eff_conv_dim();
                    let conv_n = state_slots * conv_dim * cfg.conv_kernel;
                    let s_n = s_state_slots * (self.gdn_s_slot_bytes(li) / 4);
                    if self.tp_head_proof() {
                        // Proof B: over-allocate to the FULL head shape and poison everything above the
                        // local range with NaN. The kernels index by local head/channel, so correct code
                        // never touches the red zone; a full-head-count launch writes straight into it.
                        anyhow::ensure!(state_slots == 1, "head-proof red zone assumes a single state slot");
                        // A distinctive BIT PATTERN, not plain NaN: the injected-fault control writes
                        // NaN into these heads (their a_log is NaN-padded by proof A), and NaN-over-NaN
                        // would be undetectable. Comparing bits catches any write at all.
                        let (cf, sf) = (conv_n * 2, s_n * 2);
                        let sent = f32::from_bits(TP_REDZONE_SENTINEL);
                        let mut cv = vec![0f32; cf]; for x in &mut cv[conv_n..] { *x = sent; }
                        let mut sv = vec![0f32; sf]; for x in &mut sv[s_n..] { *x = sent; }
                        conv_state.push(Some(self.dev.htod_sync_copy(&cv)
                            .with_context(|| format!("allocate GDN conv proof L{li} ({} B)", cf * 4))?));
                        guard.s_state.push(Some(self.dev.htod_sync_copy(&sv)
                            .with_context(|| format!("allocate GDN s proof L{li} ({} B)", sf * 4))?));
                    } else {
                        conv_state.push(Some(self.dev.alloc_zeros::<f32>(conv_n)
                            .with_context(|| format!("allocate GDN conv_state L{li} ({} B, {state_slots} slots)", conv_n * 4))?));
                        let gdn_vmm_base = kv_pool.as_ref()
                            .map(|p| p.geom.plane_base(super::kv_pool_geom::PlaneRole::GdnS, li))
                            .unwrap_or(0);
                        if gdn_vmm_base != 0 {
                            let s_slice = unsafe { self.dev.upgrade_device_ptr::<f32>(gdn_vmm_base, s_n) };
                            guard.s_state.push(Some(s_slice));
                            guard.s_state_pooled = true;
                        } else {
                            guard.s_state.push(Some(self.dev.alloc_zeros::<f32>(s_n)
                                .with_context(|| format!("allocate GDN s_state L{li} ({} B, {s_state_slots} slots)", s_n * 4))?));
                        }
                    }
                    guard.k_cache.push(None); guard.v_cache.push(None);
                    guard.sealkv_layers.push(None);
                    kv_mirror.push(vec![]);
                }
            }
        }
        // qwen4_exp PLE state: conv window + token ring per slot, plus one scratch slot (main-slot
        // commits are computed into it and copied back — the state kernel reads the old state).
        let (ple_conv_state, ple_ring) = if cfg.is_q4() && cfg.ple_layer.is_some() {
            let rw = cfg.resid_width();
            let l = cfg.ple_conv_state_len();
            let nslot = state_slots + 1;
            let ring: Vec<i32> = vec![cfg.eos_token_id as i32; nslot * (cfg.ple_ngram_size - 1)];
            let mut cs = self.dev.alloc_zeros::<f32>(nslot * l * rw)
                .with_context(|| format!("allocate PLE conv_state ({} B)", nslot * l * rw * 4))?;
            self.dev.memset_zeros(&mut cs).context("zero PLE conv_state")?;   // alloc_zeros does NOT zero
            (Some(cs), Some(self.dev.htod_sync_copy(&ring)
                .with_context(|| format!("allocate PLE ring ({} B)", ring.len() * 4))?))
        } else { (None, None) };
        // Compact pooled-only QSA indexer:
        //  - `qsa_keys`: constant `[kv_slots][QSA_RAW_RING=4096][hd_idx]` BF16 ring (10 MiB/slot, stock)
        //  - `qsa_ckpt_tail`: `[kv_slots][QSA_CKPT_TAIL_CAP=8][hd_idx]` BF16 saved partial-block tail (20 KiB/slot, stock)
        //  - `qsa_pool` (BF16: 256 B/block) OR `qsa_pool_q8` (Q8: 128 B/block) + `qsa_pool_sc` (f32: 4 B/block):
        //    UNCONDITIONAL whenever `qsa_enabled(stride)` is true (no 2 GiB cap, works for ALL KV dtypes
        //    including `--kv-cache nvfp4`, backed by `kv_pool` `PlaneRole::Qsa` when pooled).
        let qsa_idx_dtype = self.qsa_idx_dtype();
        let ratio = cfg.indexer_compress_ratio.max(1);
        let nblk_plane = (stride / ratio).max(1);
        let hdx = cfg.indexer_head_dim;
        let qsa_ring_elems = kv_slots * QSA_RAW_RING * hdx;
        let qsa_tail_elems = kv_slots * QSA_CKPT_TAIL_CAP * hdx;
        let qsa_pool_elems = kv_slots * nblk_plane * hdx;
        let qsa_sc_elems = kv_slots * nblk_plane;
        let mut qsa_keys = Vec::with_capacity(cfg.layer_types.len());
        let mut qsa_pool_sc = Vec::with_capacity(cfg.layer_types.len());
        let mut qsa_ckpt_tail = Vec::with_capacity(cfg.layer_types.len());
        let mut qsa_ord = 0usize;
        for (li, lt) in cfg.layer_types.iter().enumerate() {
            if matches!(lt, LayerType::FullAttention) {
                let ord = qsa_ord;
                qsa_ord += 1;
                if self.qsa_enabled(stride) {
                    qsa_keys.push(Some(self.dev.alloc_zeros::<half::bf16>(qsa_ring_elems)
                        .with_context(|| format!("allocate QSA raw ring L{li} ({} B)", qsa_ring_elems * 2))?));
                    qsa_ckpt_tail.push(Some(self.dev.alloc_zeros::<half::bf16>(qsa_tail_elems)
                        .with_context(|| format!("allocate QSA ckpt tail L{li} ({} B)", qsa_tail_elems * 2))?));
                    match qsa_idx_dtype {
                        QsaIdxDtype::Bf16 => {
                            let slice = match kv_pool.as_ref() {
                                Some(p) if p.geom.qsa_base(ord) != 0 => unsafe {
                                    self.dev.upgrade_device_ptr::<half::bf16>(p.geom.qsa_base(ord), qsa_pool_elems)
                                },
                                _ => self.dev.alloc_zeros::<half::bf16>(qsa_pool_elems)
                                    .with_context(|| format!("allocate QSA BF16 pool L{li} ({} B)", qsa_pool_elems * 2))?,
                            };
                            guard.qsa_pool.push(Some(slice));
                            guard.qsa_pool_q8.push(None);
                            qsa_pool_sc.push(None);
                        }
                        QsaIdxDtype::Q8 => {
                            let slice = match kv_pool.as_ref() {
                                Some(p) if p.geom.qsa_base(ord) != 0 => unsafe {
                                    self.dev.upgrade_device_ptr::<u8>(p.geom.qsa_base(ord), qsa_pool_elems)
                                },
                                _ => self.dev.alloc_zeros::<u8>(qsa_pool_elems)
                                    .with_context(|| format!("allocate QSA Q8 pool L{li} ({qsa_pool_elems} B)"))?,
                            };
                            guard.qsa_pool.push(None);
                            guard.qsa_pool_q8.push(Some(slice));
                            qsa_pool_sc.push(Some(self.dev.alloc_zeros::<f32>(qsa_sc_elems)
                                .with_context(|| format!("allocate QSA Q8 scales L{li} ({} B)", qsa_sc_elems * 4))?));
                        }
                    }
                } else {
                    qsa_keys.push(None);
                    qsa_ckpt_tail.push(None);
                    guard.qsa_pool.push(None);
                    guard.qsa_pool_q8.push(None);
                    qsa_pool_sc.push(None);
                }
            } else {
                qsa_keys.push(None);
                qsa_ckpt_tail.push(None);
                guard.qsa_pool.push(None);
                guard.qsa_pool_q8.push(None);
                qsa_pool_sc.push(None);
            }
        }
        // Disarm the unwind guard now that all fallible allocations have succeeded.
        guard.armed = false;
        let k_cache = std::mem::take(&mut guard.k_cache);
        let v_cache = std::mem::take(&mut guard.v_cache);
        let sealkv_layers = std::mem::take(&mut guard.sealkv_layers);
        let qsa_pool = std::mem::take(&mut guard.qsa_pool);
        let qsa_pool_q8 = std::mem::take(&mut guard.qsa_pool_q8);
        let s_state = std::mem::take(&mut guard.s_state);
        let s_state_pooled = guard.s_state_pooled;
        Ok(BatchGpuState {
            k_cache, v_cache, sealkv_layers, sealkv_seal_end_dev, sealkv_seal_end_host, kv_slots,
            conv_state, s_state, kv_mirror,
            graph_epoch: GRAPH_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            vision_embeds: None,
            vision_spans: Vec::new(),
            state_slots,
            s_state_slots,
            ple_conv_state, ple_ring, ple_scratch_slot: state_slots,
            qsa_keys,
            qsa_idx_dtype,
            qsa_pool,
            qsa_pool_q8,
            qsa_pool_sc,
            qsa_ckpt_tail,
            qsa_ckpt_tail_len: vec![0; kv_slots],
            frontier_replay: (0..kv_slots).map(|_| None).collect(),
            frontier_replay_slots: 0,
            gdn_j_len: vec![0i32; state_slots],
            s_state_pooled,
            kv_pool,
        })
    }

    /// Zero all GDN recurrent + conv state and KV cache. Needed after graph capture
    /// (capture advances stateful GDN state during warmup+capture passes).
    pub fn zero_state(&self, state: &mut BatchGpuState) {
        for opt in state.conv_state.iter_mut() {
            if let Some(s) = opt { self.dev.memset_zeros(s).unwrap(); }
        }
        // Lazy: mostly unmapped VA, so no whole-plane memset; fresh pages are zero on map.
        let pool_lazy = self.kv_pool_lazy(state);
        if state.s_state_pooled && pool_lazy {
            if let Some(p) = state.kv_pool.as_ref() {
                let _ = self.dev.bind_to_thread();
                let gm = p.aux_gdn_mapped.lock().unwrap().clone();
                for (li, opt) in state.s_state.iter().enumerate() {
                    if let Some(s) = opt {
                        let sb = self.gdn_s_slot_bytes(li);
                        let base = *s.device_ptr() as u64;
                        for (slot, &mr) in p.mapped_rows.iter().enumerate() {
                            if mr > 0 && sb > 0 {
                                unsafe {
                                    let _ = cudarc::driver::sys::cuMemsetD8_v2(
                                        (base + (slot * sb) as u64) as cudarc::driver::sys::CUdeviceptr,
                                        0,
                                        sb,
                                    );
                                }
                            }
                        }
                        for (slot, &mapped) in gm.iter().enumerate().skip(p.mapped_rows.len()) {
                            if mapped && sb > 0 {
                                unsafe {
                                    let _ = cudarc::driver::sys::cuMemsetD8_v2(
                                        (base + (slot * sb) as u64) as cudarc::driver::sys::CUdeviceptr,
                                        0,
                                        sb,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for opt in state.s_state.iter_mut() {
                if let Some(s) = opt { self.dev.memset_zeros(s).unwrap(); }
            }
        }
        if !pool_lazy {
            for opt in state.k_cache.iter_mut() {
                if let Some(s) = opt { self.dev.memset_zeros(s).unwrap(); }
            }
            for opt in state.v_cache.iter_mut() {
                if let Some(s) = opt { self.dev.memset_zeros(s).unwrap(); }
            }
            for opt in state.qsa_pool.iter_mut() {
                if let Some(s) = opt { self.dev.memset_zeros(s).unwrap(); }
            }
            for opt in state.qsa_pool_q8.iter_mut() {
                if let Some(s) = opt { self.dev.memset_zeros(s).unwrap(); }
            }
        }
        for opt in state.qsa_keys.iter_mut() {
            if let Some(s) = opt { self.dev.memset_zeros(s).unwrap(); }
        }
        for opt in state.qsa_pool_sc.iter_mut() {
            if let Some(s) = opt { self.dev.memset_zeros(s).unwrap(); }
        }
        for opt in state.qsa_ckpt_tail.iter_mut() {
            if let Some(s) = opt { self.dev.memset_zeros(s).unwrap(); }
        }
        state.qsa_ckpt_tail_len.fill(0);
        for opt in state.sealkv_layers.iter_mut() {
            if let Some(sl) = opt {
                self.dev.memset_zeros(&mut sl.k_sink).unwrap();
                self.dev.memset_zeros(&mut sl.v_sink).unwrap();
                self.dev.memset_zeros(&mut sl.k_tail).unwrap();
                self.dev.memset_zeros(&mut sl.v_tail).unwrap();
                if !pool_lazy {
                    self.dev.memset_zeros(&mut sl.sealed_buf).unwrap();
                }
            }
        }
        if pool_lazy {
            for s in 0..state.kv_slots {
                self.kv_pool_zero_mapped_slot(state, s);
            }
        }
        if let Some(end_dev) = state.sealkv_seal_end_dev.as_mut() {
            let n = state.sealkv_seal_end_host.len();
            state.sealkv_seal_end_host.fill(SEALKV_SINK_CAP);
            self.dev.htod_sync_copy_into(&vec![SEALKV_SINK_CAP as i32; n], end_dev).unwrap();
        }
        // E2 Fix 2: zeroed caches invalidate every dequant mirror (defensive — today zero_state
        // runs at startup before any prefill, so there is never a mirror yet).
        for ms in state.kv_mirror.iter_mut() { for m in ms.iter_mut() { *m = None; } }
        for fr in state.frontier_replay.iter_mut().flatten() {
            fr.valid_start = 0;
            fr.valid_end = 0;
        }
        state.gdn_j_len.fill(0);
        if let Some(cs) = state.ple_conv_state.as_mut() { self.dev.memset_zeros(cs).unwrap(); }
        if let Some(r) = state.ple_ring.as_mut() {
            let n = r.len();
            self.dev.htod_sync_copy_into(&vec![self.cfg.eos_token_id as i32; n], r).unwrap();
        }
    }

    /// Zero the GDN recurrent + conv state for a specific slot (when reusing a slot for a new request).
    /// Uses the compute stream (ordered with subsequent prefill kernels).
    pub fn zero_slot_state(&self, state: &mut BatchGpuState, slot: usize, kv_stride: usize) {
        let cfg = &self.cfg;
        // must match new_batch_state's (possibly TP-local) allocation, or this zeroes the wrong extent
        let conv_dim = self.eff_conv_dim();
        let ck = cfg.conv_kernel;
        let lin_nh = self.eff_lin_v_heads();
        let kd = cfg.lin_k_dim;
        let vd = cfg.lin_v_dim;
        let nkv = self.eff_num_kv_heads();
        let hd = cfg.head_dim;
        let stream = self.stream.stream;
        self.ple_zero_slot(state, slot);
        if let Some(Some(fr)) = state.frontier_replay.get_mut(slot) {
            fr.valid_start = 0;
            fr.valid_end = 0;
        }
        if slot < state.gdn_j_len.len() {
            state.gdn_j_len[slot] = 0;
        }
        if slot < state.qsa_ckpt_tail_len.len() {
            state.qsa_ckpt_tail_len[slot] = 0;
        }
        if self.kv_sealkv && slot < state.sealkv_seal_end_host.len() {
            self.sealkv_set_seal_end(state, slot, SEALKV_SINK_CAP);
        }
        for (li, lt) in cfg.layer_types.iter().enumerate() {
            match lt {
                LayerType::LinearAttention => {
                    let conv_bytes = conv_dim * ck * 4;
                    let s_bytes = self.gdn_s_slot_bytes(li);
                    unsafe {
                        if let Some(s) = state.conv_state[li].as_ref() {
                            let ptr = *s.device_ptr() as u64 + (slot * conv_bytes) as u64;
                            cudarc::driver::sys::cuMemsetD8Async(
                                ptr as cudarc::driver::sys::CUdeviceptr, 0, conv_bytes, stream);
                        }
                        if let Some(s) = state.s_state[li].as_ref() {
                            let ptr = *s.device_ptr() as u64 + (slot * s_bytes) as u64;
                            cudarc::driver::sys::cuMemsetD8Async(
                                ptr as cudarc::driver::sys::CUdeviceptr, 0, s_bytes, stream);
                        }
                    }
                }
                LayerType::FullAttention => {
                    // E2 Fix 2: a slot reuse invalidates the q4 dequant mirror (contents are
                    // request-scoped) — free it; the next long prompt re-allocates lazily.
                    // The mirror is allocated 0..kv_slots (lane + prefix-cache slots), NOT the
                    // full state-slot band: checkpoint/audit slots beyond it have no mirror and
                    // nothing to invalidate (pp.rs:140 documents the same coupling). Bound-guard
                    // so a state slot >= kv_slots (S-B16's shadow slot) does not panic here.
                    if slot < state.kv_mirror[li].len() {
                        state.kv_mirror[li][slot] = None;
                    }
                    // KV does NOT need zeroing on a cold admit: every attention consumer is
                    // read-bounded at pos/pc — gqa_attn_splitk caps keys at min(split, pc),
                    // gqa_attn_prefill uses pc = pos_start + t + 1, attn_prefill_tiled is
                    // kmax-bounded, write_kv only writes — and prefill writes 0..plen before
                    // anything reads. This memset was ~64 KB x kv_stride per layer of dead work on
                    // EVERY cold admit (~2.4 ms at 8K, ~9.4 ms at 32K of pure TTFT on 9B; ~2x on
                    // 27B), and `new_batch_state` uses alloc_zeros so this was the only zeroing.
                    // --zero-kv=1 restores it (A/B escape hatch). The GDN conv/recurrent
                    // state above DOES need zeroing — the recurrence reads it every step.
                    if zero_kv_enabled() {
                        if self.kv_sealkv {
                            if let Some(sl) = state.sealkv_layers[li].as_ref() {
                                if slot < state.kv_slots {
                                    let nsub = hd / 128;
                                    let sink_b = nkv * SEALKV_SINK_CAP * hd * 2;
                                    let tail_b = nkv * SEALKV_TAIL_CAP * hd * 2;
                                    let seal_b = nkv * sl.max_blocks * nsub * sl.blk_bytes;
                                    unsafe {
                                        cudarc::driver::sys::cuMemsetD8Async((*sl.k_sink.device_ptr() as u64 + (slot * sink_b) as u64) as cudarc::driver::sys::CUdeviceptr, 0, sink_b, stream);
                                        cudarc::driver::sys::cuMemsetD8Async((*sl.v_sink.device_ptr() as u64 + (slot * sink_b) as u64) as cudarc::driver::sys::CUdeviceptr, 0, sink_b, stream);
                                        cudarc::driver::sys::cuMemsetD8Async((*sl.k_tail.device_ptr() as u64 + (slot * tail_b) as u64) as cudarc::driver::sys::CUdeviceptr, 0, tail_b, stream);
                                        cudarc::driver::sys::cuMemsetD8Async((*sl.v_tail.device_ptr() as u64 + (slot * tail_b) as u64) as cudarc::driver::sys::CUdeviceptr, 0, tail_b, stream);
                                        if !self.kv_pool_lazy(state) {
                                            cudarc::driver::sys::cuMemsetD8Async((*sl.sealed_buf.device_ptr() as u64 + (slot * seal_b) as u64) as cudarc::driver::sys::CUdeviceptr, 0, seal_b, stream);
                                        }
                                    }
                                }
                            }
                        } else if !self.kv_pool_lazy(state) {
                        let k_bytes = nkv * kv_stride * self.kv_k_elems_per_pos() * 2;
                        let v_bytes = nkv * kv_stride * self.kv_v_elems_per_pos() * 2;
                        unsafe {
                            if let Some(s) = state.k_cache[li].as_ref() {
                                let ptr = *s.device_ptr() as u64 + (slot * k_bytes) as u64;
                                cudarc::driver::sys::cuMemsetD8Async(
                                    ptr as cudarc::driver::sys::CUdeviceptr, 0, k_bytes, stream);
                            }
                            if let Some(s) = state.v_cache[li].as_ref() {
                                let ptr = *s.device_ptr() as u64 + (slot * v_bytes) as u64;
                                cudarc::driver::sys::cuMemsetD8Async(
                                    ptr as cudarc::driver::sys::CUdeviceptr, 0, v_bytes, stream);
                            }
                        }
                        }
                    }
                }
            }
        }
        if zero_kv_enabled() && self.kv_pool_lazy(state) {
            self.kv_pool_zero_mapped_slot(state, slot);
        }
    }

    /// S-B16 (lossless auditor): zero the FULL KV extent of one slot — the unconditional mirror
    /// of zero_slot_state's `zero_kv_enabled()` branch. The auditor's shadow slot has no prefill:
    /// its first decode attends over rows [0, pos) that nothing wrote, so they must start zeroed.
    /// One memset pair per request (~ms of dead work); never on the serving path.
    pub fn zero_slot_kv(&self, state: &mut BatchGpuState, slot: usize, kv_stride: usize) {
        let nkv = self.eff_num_kv_heads();
        let hd = self.cfg.head_dim;
        let stream = self.stream.stream;
        if self.kv_sealkv {
            if slot < state.kv_slots {
                self.sealkv_set_seal_end(state, slot, SEALKV_SINK_CAP);
                let nsub = hd / 128;
                let sink_b = nkv * SEALKV_SINK_CAP * hd * 2;
                let tail_b = nkv * SEALKV_TAIL_CAP * hd * 2;
                for (li, lt) in self.cfg.layer_types.iter().enumerate() {
                    if !matches!(lt, LayerType::FullAttention) { continue; }
                    if let Some(sl) = state.sealkv_layers[li].as_ref() {
                        let seal_b = nkv * sl.max_blocks * nsub * sl.blk_bytes;
                        unsafe {
                            cudarc::driver::sys::cuMemsetD8Async((*sl.k_sink.device_ptr() as u64 + (slot * sink_b) as u64) as cudarc::driver::sys::CUdeviceptr, 0, sink_b, stream);
                            cudarc::driver::sys::cuMemsetD8Async((*sl.v_sink.device_ptr() as u64 + (slot * sink_b) as u64) as cudarc::driver::sys::CUdeviceptr, 0, sink_b, stream);
                            cudarc::driver::sys::cuMemsetD8Async((*sl.k_tail.device_ptr() as u64 + (slot * tail_b) as u64) as cudarc::driver::sys::CUdeviceptr, 0, tail_b, stream);
                            cudarc::driver::sys::cuMemsetD8Async((*sl.v_tail.device_ptr() as u64 + (slot * tail_b) as u64) as cudarc::driver::sys::CUdeviceptr, 0, tail_b, stream);
                            if !self.kv_pool_lazy(state) {
                                cudarc::driver::sys::cuMemsetD8Async((*sl.sealed_buf.device_ptr() as u64 + (slot * seal_b) as u64) as cudarc::driver::sys::CUdeviceptr, 0, seal_b, stream);
                            }
                        }
                    }
                }
                if self.kv_pool_lazy(state) {
                    self.kv_pool_zero_mapped_slot(state, slot);
                }
            }
            return;
        }
        if self.kv_pool_lazy(state) {
            self.kv_pool_zero_mapped_slot(state, slot);
            return;
        }
        for (li, lt) in self.cfg.layer_types.iter().enumerate() {
            if !matches!(lt, LayerType::FullAttention) { continue; }
            let k_bytes = nkv * kv_stride * self.kv_k_elems_per_pos() * 2;
            let v_bytes = nkv * kv_stride * self.kv_v_elems_per_pos() * 2;
            unsafe {
                if let Some(s) = state.k_cache[li].as_ref() {
                    let ptr = *s.device_ptr() as u64 + (slot * k_bytes) as u64;
                    cudarc::driver::sys::cuMemsetD8Async(
                        ptr as cudarc::driver::sys::CUdeviceptr, 0, k_bytes, stream);
                }
                if let Some(s) = state.v_cache[li].as_ref() {
                    let ptr = *s.device_ptr() as u64 + (slot * v_bytes) as u64;
                    cudarc::driver::sys::cuMemsetD8Async(
                        ptr as cudarc::driver::sys::CUdeviceptr, 0, v_bytes, stream);
                }
            }
        }
    }

    /// E2 Fix 2 — position budget of the per-(layer, slot) q4-KV dequant mirror: min(kv_stride,
    /// --kv-mirror-budget) positions (default 32768; the A/B escape). Purely LOCAL memory
    /// layout — the mirror is a rank-private cache of dequants, it never crosses the wire and no
    /// barrier count depends on it, so SPMD is unaffected by the value (both ranks share it anyway).
    pub(super) fn kv_mirror_budget(&self, kv_stride: usize) -> usize {
        static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        kv_stride.min(*B.get_or_init(|| crate::opts::var(crate::opt!("kv-mirror-budget")).ok()
            .and_then(|v| v.parse().ok()).filter(|n| *n >= 1).unwrap_or(32768)))
    }

    /// E2 Fix 2: clamp the slot's q4-KV dequant mirror watermarks to `pos` — mirror rows past `pos`
    /// are stale (prefix-cache reuse, KV compaction), rows [0, pos) stay valid. The next prefill
    /// window re-dequants only the tail past the clamp. No-op when the slot has no mirrors.
    pub fn clamp_kv_mirrors(&self, state: &mut BatchGpuState, slot: usize, pos: usize) {
        if self.kv_sealkv {
            self.sealkv_rewind_slot(state, slot, pos);
        }
        for (li, lt) in self.cfg.layer_types.iter().enumerate() {
            if !matches!(lt, LayerType::FullAttention) { continue; }
            if let Some(m) = state.kv_mirror[li][slot].as_mut() { m.up_to = m.up_to.min(pos); }
        }
    }

    /// Update `seal_end[slot]` on host and asynchronously on the compute stream (zero host-sync,
    /// zero CUDA-graph invalidation because attention reads `seal_end_dev[slot]` dynamically).
    pub fn sealkv_set_seal_end(&self, state: &mut BatchGpuState, slot: usize, new_end: usize) {
        if !self.kv_sealkv || slot >= state.sealkv_seal_end_host.len() { return; }
        state.sealkv_seal_end_host[slot] = new_end;
        if let Some(end_dev) = state.sealkv_seal_end_dev.as_ref() {
            let ptr = *end_dev.device_ptr() as u64 + (slot * 4) as u64;
            self.memset_compute_stream_u32(ptr, new_end as u32, 1);
        }
    }

    /// Launch the parallel 32-CTA Viterbi block sealer for ONE layer (`desc_ptr`) over blocks
    /// `[first_blk .. first_blk + num_new_blks)`.
    pub(crate) fn sealkv_seal_layer_range(&self, desc_ptr: u64, slot: usize, first_blk: usize, num_new_blks: usize) {
        if num_new_blks == 0 { return; }
        let nkv = self.eff_num_kv_heads();
        let hd = self.cfg.head_dim;
        let nsub = hd / 128;
        let kname = if self.sealkv_mixed() { "sealkv_seal_blocks_mixed_b" }
            else if self.kv_sealkv_k2v2 { "sealkv_seal_blocks_k2v2_b" }
            else { "sealkv_seal_blocks_k4v2_b" };
        blaunch!(self, kname, (num_new_blks as u32, (nkv * nsub) as u32, 32u32), (64, 1, 1), 0,
            (desc_ptr, slot as i32, nkv as i32, hd as i32, first_blk as i32, num_new_blks as i32));
    }

    /// Seal any newly sealable 16-token blocks for `slot` across all FullAttention layers after
    /// `committed_len` tokens have been committed (`seal_end = sealkv_target_end(committed_len)`).
    /// Fast no-op (0 GPU launches) on 15 out of 16 decode steps.
    pub fn sealkv_advance_slot(&self, state: &mut BatchGpuState, slot: usize, committed_len: usize) {
        if !self.kv_sealkv || slot >= state.sealkv_seal_end_host.len() { return; }
        let target = sealkv_target_end(committed_len);
        let old = state.sealkv_seal_end_host[slot];
        if target <= old { return; }
        let first_blk = (old - SEALKV_SINK_CAP) / SEALKV_BLK_TOKENS;
        let num_new = (target - old) / SEALKV_BLK_TOKENS;
        for opt in &state.sealkv_layers {
            if let Some(sl) = opt {
                self.sealkv_seal_layer_range(*sl.desc_dev.device_ptr() as u64, slot, first_blk, num_new);
            }
        }
        self.sealkv_set_seal_end(state, slot, target);
    }

    /// Rewind SealKV state on a prefix-cache hit (`reuse > 0`): keeps all 16-aligned sealed blocks
    /// strictly below `reuse` intact and restores any partial-block remainder `[new_end .. reuse)`
    /// (`0..15` tokens) from `sealed_buf` back into `k_tail`/`v_tail` so subsequent sealing is exact.
    pub fn sealkv_rewind_slot(&self, state: &mut BatchGpuState, slot: usize, reuse: usize) {
        if !self.kv_sealkv || slot >= state.sealkv_seal_end_host.len() { return; }
        let old = state.sealkv_seal_end_host[slot];
        if reuse >= old { return; }
        let new_end = if reuse <= SEALKV_SINK_CAP {
            SEALKV_SINK_CAP
        } else {
            SEALKV_SINK_CAP + ((reuse - SEALKV_SINK_CAP) & !(SEALKV_BLK_TOKENS - 1))
        };
        if new_end >= old { return; }
        let rem = reuse.saturating_sub(new_end);
        if rem > 0 {
            let nkv = self.eff_num_kv_heads();
            let hd = self.cfg.head_dim;
            let nsub = hd / 128;
            let kname = if self.sealkv_mixed() { "sealkv_restore_tail_mixed_b" }
                else if self.kv_sealkv_k2v2 { "sealkv_restore_tail_k2v2_b" }
                else { "sealkv_restore_tail_k4v2_b" };
            for opt in &state.sealkv_layers {
                if let Some(sl) = opt {
                    blaunch!(self, kname, ((rem * nkv * nsub) as u32, 1, 1), (32, 1, 1), 0,
                        (*sl.desc_dev.device_ptr() as u64, slot as i32, nkv as i32, hd as i32, new_end as i32, rem as i32));
                }
            }
        }
        self.sealkv_set_seal_end(state, slot, new_end);
    }
}

impl GpuModel {
    /// Device-copy all GDN-layer recurrent state (conv_state + s_state) for one slot from `src` to
    /// `dst` within the BatchGpuState buffers. Used for MTP GDN-rollback snapshots (the snapshot
    /// lives in a dedicated slot). KV cache is NOT copied: verify overwrites stale KV positions, so
    /// no KV rollback is needed.
    pub fn copy_gdn_slot(&self, state: &BatchGpuState, src: usize, dst: usize) {
        debug_assert!(
            src >= state.gdn_j_len.len() || state.gdn_j_len[src] == 0,
            "copy_gdn_slot called on unflushed GDN journal slot {src} (j_len={})",
            state.gdn_j_len.get(src).copied().unwrap_or(0)
        );
        // Slot bounds: this is a raw pointer/offset copy into the slot band, so an out-of-range slot
        // silently reads/writes a neighbouring allocation. The block lanes roll back to
        // `mtp_snapshot_slot + nacc`, whose upper bound is set by the verify WIDTH (P14: block 16 ⇒
        // nacc ≤ 14 ⇒ slot ≤ 15), so the band must be sized for the widest source too.
        assert!(src < state.s_state_slots && dst < state.s_state_slots,
                "copy_gdn_slot out of range: src {src} dst {dst}, state has {} GDN s_state slots ({} conv slots)",
                state.s_state_slots, state.state_slots);
        if !self.kv_pool_gdn_slot_mapped(state, src) || !self.kv_pool_ensure_aux_gdn_slot(state, dst) {
            return;
        }
        // Route through the COMPUTE stream (async) so the snapshot/restore is stream-ordered with
        // the verify/reverify GDN writes (all on self.stream) — no cross-stream race with the
        // device's default stream.
        //
        // E0: ONE fused kernel (`gdn_rollback_b`) replaces the per-layer host loop below — the
        // loop issued 2*n_gdn cudaMemcpyDtoDAsync driver calls per rollback (96 on the 27B: 48
        // layers x {conv_state 40,960 B, s_state 786,432 B rank-local}), and nsys showed ~25% of
        // the rollback span idle in issue gaps between them. The kernel is a PURE BYTE COPY over
        // the same rank-local strides — bit-identical to the dtod path by construction. The
        // pointer table is built once per BatchGpuState (graph_epoch keyed — same lifetime
        // discipline as `verify_graphs`). --gdn-rollback-d2d=1 restores the legacy per-layer
        // dtod path (the A/B escape and first-line repro).
        let cfg = &self.cfg;
        // TP-aware: the state slots were allocated at the LOCAL head count, so the per-slot stride must
        // match or this copies the wrong extent. Under sharding it also halves — a free win for MTP,
        // since rollback is per-rank-local (each rank owns whole heads, nothing crosses the wire).
        let conv_dim = self.eff_conv_dim(); let ck = cfg.conv_kernel;
        let cb = (conv_dim * ck) as u64 * 4;      // bytes per slot: conv_state
        let stream = self.stream.stream;
        self.ple_copy_slot(state, src, dst);
        if crate::opts::var(crate::opt!("gdn-rollback-d2d")).is_ok() {
            for (li, lt) in cfg.layer_types.iter().enumerate() {
                if matches!(lt, LayerType::LinearAttention) {
                    let sb = self.gdn_s_slot_bytes(li) as u64;
                    unsafe {
                        let cs = *state.conv_state[li].as_ref().unwrap().device_ptr();
                        let ss = *state.s_state[li].as_ref().unwrap().device_ptr();
                        cudarc::driver::result::memcpy_dtod_async(cs + dst as u64 * cb, cs + src as u64 * cb, cb as usize, stream).unwrap();
                        cudarc::driver::result::memcpy_dtod_async(ss + dst as u64 * sb, ss + src as u64 * sb, sb as usize, stream).unwrap();
                    }
                }
            }
            return;
        }
        // Under `--gdn-state ruiz|q8ef`, layer 0 and memory-length-protected `c(tau_h, W)^2`
        // layers stay FP32 while all remaining quantized GDN layers share a uniform packed stride
        // `sb_fused`. Copy FP32-protected layers directly and run `gdn_rollback_b` over the uniform
        // quantized layers (3.46x / 1.86x less rollback traffic!).
        let q8_active = GdnStateMode::from_cli() != GdnStateMode::Fp32
            && !self.tp_head_proof() && cfg.lin_k_dim == 128 && cfg.lin_v_dim % 32 == 0;
        let mut sb_fused = (self.eff_lin_v_heads() * cfg.lin_k_dim * cfg.lin_v_dim) as u64 * 4;
        if q8_active {
            let mut first_q8_sb: Option<u64> = None;
            for (li, lt) in cfg.layer_types.iter().enumerate() {
                if !matches!(lt, LayerType::LinearAttention) { continue; }
                let sb = self.gdn_s_slot_bytes(li) as u64;
                if self.gdn_layer_mode(li) == GdnStateMode::Fp32 {
                    unsafe {
                        let cs = *state.conv_state[li].as_ref().unwrap().device_ptr();
                        let ss = *state.s_state[li].as_ref().unwrap().device_ptr();
                        cudarc::driver::result::memcpy_dtod_async(cs + dst as u64 * cb, cs + src as u64 * cb, cb as usize, stream).unwrap();
                        cudarc::driver::result::memcpy_dtod_async(ss + dst as u64 * sb, ss + src as u64 * sb, sb as usize, stream).unwrap();
                    }
                } else if first_q8_sb.is_none() {
                    first_q8_sb = Some(sb);
                }
            }
            if let Some(sb_q8) = first_q8_sb {
                sb_fused = sb_q8;
            }
        }
        {
            let mut tables = self.gdn_slot_tables.lock().unwrap();
            if !tables.contains_key(&state.graph_epoch) {
                let mut conv_ptrs: Vec<u64> = Vec::new();
                let mut s_ptrs: Vec<u64> = Vec::new();
                for (li, lt) in cfg.layer_types.iter().enumerate() {
                    if matches!(lt, LayerType::LinearAttention) {
                        if q8_active && self.gdn_layer_mode(li) == GdnStateMode::Fp32 { continue; }
                        conv_ptrs.push(*state.conv_state[li].as_ref().unwrap().device_ptr() as u64);
                        s_ptrs.push(*state.s_state[li].as_ref().unwrap().device_ptr() as u64);
                    }
                }
                let n_gdn = conv_ptrs.len() as i32;
                conv_ptrs.extend_from_slice(&s_ptrs);
                let tbl = self.dev.htod_sync_copy(&conv_ptrs)
                    .expect("gdn rollback pointer table upload");
                tables.insert(state.graph_epoch, (tbl, n_gdn));
            }
            let (tbl, n_gdn) = tables.get(&state.graph_epoch).unwrap();
            if *n_gdn > 0 {
                // grid (n_gdn, 4): each layer's conv and s_state regions are independently partitioned
                // over 4 y-blocks (192 blocks at n_gdn=48 — one block per layer cannot hold the
                // bandwidth roofline at ~17% occupancy).
                blaunch!(self, "gdn_rollback_b", (*n_gdn as u32, 4, 1), (256, 1, 1), 0,
                    (*tbl.device_ptr() as u64, *n_gdn, cb, sb_fused, src as i32, dst as i32));
            }
        }
    }

    /// Wave 7 + Wave 9B: true when zero-checkpoint read-only multi-lane forest GDN verify + fused
    /// replay commit can activate (FP32 GDN state, kd == 128, vd % 32 == 0, non-proof, no state tap).
    /// Both `delta_step_prefill_ro` and `delta_step_commit_forest_b` use the register-resident
    /// 4-warp `C=32` kernel (`gdn_launch_reg`), which works across all `TP=1..8` head counts.
    pub fn gdn_forest_replay_enabled(&self) -> bool {
        let cfg = &self.cfg;
        GdnStateMode::from_cli() == GdnStateMode::Fp32
            && !self.tp_head_proof()
            && !state_tap_active()
            && cfg.lin_k_dim == 128
            && cfg.lin_v_dim > 0
            && cfg.lin_v_dim % 32 == 0
            && cfg.layer_types.iter().any(|lt| matches!(lt, LayerType::LinearAttention))
    }

    /// Wave 7 + Wave 9 (ST-ATTN-068): lazily allocate fixed-address replay & multi-round deferred
    /// GDN rank-1 journal buffers (`qkv_slab`, `bg_slab`, `j_qkv_slab`, `j_bg_slab`, `j_len_dev`,
    /// `j_descs_dev`, `append_meta`, `commit_meta`).
    pub(crate) fn gdn_forest_replay(&self) -> &GdnForestReplay {
        self.gdn_forest_replay.get_or_init(|| {
            let n_gdn = self.cfg.layer_types.iter()
                .filter(|lt| matches!(lt, LayerType::LinearAttention))
                .count();
            let conv_dim = self.eff_conv_dim();
            let lin_nh = self.eff_lin_v_heads();
            // Always size `qkv_slab` / `bg_slab` for full `MAX_VERIFY` (256 columns) across all
            // GPUs so multi-lane packed `DWarp` (`11..32` lanes, `65..256` columns) never falls
            // out of `use_forest_ro` when `s_state_ro_only` (`32` `s_state` slots) is active!
            let verify_col_cap = MAX_VERIFY;
            let qkv_layer_stride = verify_col_cap * conv_dim;
            let bg_layer_stride = verify_col_cap * lin_nh * 2;
            let j_qkv_layer_stride = GDN_JOURNAL_MAX_SLOTS * GDN_JOURNAL_CAP * conv_dim;
            let j_bg_layer_stride = GDN_JOURNAL_MAX_SLOTS * GDN_JOURNAL_CAP * lin_nh * 2;
            let qkv_slab = self.dev.alloc_zeros::<half::bf16>(n_gdn * qkv_layer_stride)
                .expect("alloc gdn_forest_replay qkv_slab");
            let bg_slab = self.dev.alloc_zeros::<f32>(n_gdn * bg_layer_stride)
                .expect("alloc gdn_forest_replay bg_slab");
            let j_qkv_slab = self.dev.alloc_zeros::<half::bf16>(n_gdn * j_qkv_layer_stride)
                .expect("alloc gdn_forest_replay j_qkv_slab");
            let j_bg_slab = self.dev.alloc_zeros::<f32>(n_gdn * j_bg_layer_stride)
                .expect("alloc gdn_forest_replay j_bg_slab");
            let j_len_dev = self.dev.htod_sync_copy(&vec![0i32; GDN_JOURNAL_MAX_SLOTS])
                .expect("alloc gdn_forest_replay j_len_dev");
            let mut descs = Vec::with_capacity(n_gdn * 4);
            let bg_base = *bg_slab.device_ptr() as u64;
            let jq_base = *j_qkv_slab.device_ptr() as u64;
            let jb_base = *j_bg_slab.device_ptr() as u64;
            let jl_ptr = *j_len_dev.device_ptr() as u64;
            for g in 0..n_gdn {
                descs.push(bg_base + ((g * bg_layer_stride) as u64) * 4);
                descs.push(jq_base + ((g * j_qkv_layer_stride) as u64) * 2);
                descs.push(jb_base + ((g * j_bg_layer_stride) as u64) * 4);
                descs.push(jl_ptr);
            }
            let j_descs_dev = self.dev.htod_sync_copy(&descs)
                .expect("upload gdn_forest_replay j_descs_dev");
            let append_meta_dev = self.dev.alloc_zeros::<i32>(MAX_VERIFY * 4)
                .expect("alloc gdn_forest_replay append_meta");
            let commit_meta_dev = self.dev.alloc_zeros::<i32>(MAX_VERIFY * 5)
                .expect("alloc gdn_forest_replay commit_meta");
            GdnForestReplay {
                qkv_slab,
                bg_slab,
                j_qkv_slab,
                j_bg_slab,
                j_len_dev,
                j_len_host: std::sync::Mutex::new(vec![0i32; GDN_JOURNAL_MAX_SLOTS]),
                j_descs_dev,
                append_meta_dev,
                append_meta_host: std::sync::Mutex::new(vec![0i32; MAX_VERIFY * 4]),
                commit_meta_dev,
                commit_meta_host: std::sync::Mutex::new(vec![0i32; MAX_VERIFY * 5]),
                n_gdn,
                verify_col_cap,
                qkv_layer_stride,
                bg_layer_stride,
                j_qkv_layer_stride,
                j_bg_layer_stride,
            }
        })
    }

    /// Wave 9: Upload active slots' pending deferred GDN journal lengths (`<= 128 B` async H2D)
    /// into `replay.j_len_dev` right before launching or replaying a read-only GDN verify graph!
    pub(super) fn sync_gdn_j_lens(&self, state: &BatchGpuState) {
        let replay = self.gdn_forest_replay();
        let n = state.gdn_j_len.len().min(GDN_JOURNAL_MAX_SLOTS);
        let mut h = replay.j_len_host.lock().unwrap();
        h[..n].copy_from_slice(&state.gdn_j_len[..n]);
        for x in &mut h[n..] { *x = 0; }
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                *replay.j_len_dev.device_ptr() as cudarc::driver::sys::CUdeviceptr,
                &h[..],
                self.stream.stream,
            ).expect("htod gdn j_lens");
        }
    }

    /// Wave 7: copy ONLY `conv_state` (1.44 MB/lane vs 61.4 MB/lane) across all GDN layers using
    /// `gdn_rollback_b` with `sb = 0`. Used after `commit_gdn_forest` on partial-accept lanes.
    pub fn copy_gdn_conv_slot(&self, state: &BatchGpuState, src: usize, dst: usize) {
        if src == dst { return; }
        let cfg = &self.cfg;
        let conv_dim = self.eff_conv_dim();
        let cb = (conv_dim * cfg.conv_kernel) as u64 * 4;
        self.ple_copy_slot(state, src, dst);
        if self.tp_head_proof() {
            let stream = self.stream.stream;
            for (li, lt) in cfg.layer_types.iter().enumerate() {
                if matches!(lt, LayerType::LinearAttention) {
                    unsafe {
                        let cs = *state.conv_state[li].as_ref().unwrap().device_ptr();
                        cudarc::driver::result::memcpy_dtod_async(cs + dst as u64 * cb, cs + src as u64 * cb, cb as usize, stream).unwrap();
                    }
                }
            }
            return;
        }
        let mut tables = self.gdn_slot_tables.lock().unwrap();
        if !tables.contains_key(&state.graph_epoch) {
            let mut conv_ptrs: Vec<u64> = Vec::new();
            let mut s_ptrs: Vec<u64> = Vec::new();
            for (li, lt) in cfg.layer_types.iter().enumerate() {
                if matches!(lt, LayerType::LinearAttention) {
                    conv_ptrs.push(*state.conv_state[li].as_ref().unwrap().device_ptr() as u64);
                    s_ptrs.push(*state.s_state[li].as_ref().unwrap().device_ptr() as u64);
                }
            }
            let n_gdn = conv_ptrs.len() as i32;
            conv_ptrs.extend_from_slice(&s_ptrs);
            let tbl = self.dev.htod_sync_copy(&conv_ptrs)
                .expect("gdn rollback pointer table upload");
            tables.insert(state.graph_epoch, (tbl, n_gdn));
        }
        let (tbl, n_gdn) = tables.get(&state.graph_epoch).unwrap();
        if *n_gdn > 0 {
            blaunch!(self, "gdn_rollback_b", (*n_gdn as u32, 1, 1), (256, 1, 1), 0,
                (*tbl.device_ptr() as u64, *n_gdn, cb, 0u64, src as i32, dst as i32));
        }
    }

    /// Wave 11: Batched multi-lane GDN `conv_state` restore — copies ALL partial-accept lanes'
    /// `conv_state` across all `n_gdn` layers in ONE kernel launch instead of `pairs.len()` launches!
    pub fn copy_gdn_conv_slots_batch(&self, state: &BatchGpuState, pairs: &[(usize, usize)]) {
        if pairs.is_empty() { return; }
        if pairs.len() == 1 || self.tp_head_proof() {
            for &(src, dst) in pairs {
                self.copy_gdn_conv_slot(state, src, dst);
            }
            return;
        }
        let cfg = &self.cfg;
        let conv_dim = self.eff_conv_dim();
        let cb = (conv_dim * cfg.conv_kernel) as u64 * 4;
        for &(src, dst) in pairs {
            self.ple_copy_slot(state, src, dst);
        }
        let replay = self.gdn_forest_replay();
        let mut tables = self.gdn_slot_tables.lock().unwrap();
        if !tables.contains_key(&state.graph_epoch) {
            let mut conv_ptrs: Vec<u64> = Vec::new();
            let mut s_ptrs: Vec<u64> = Vec::new();
            for (li, lt) in cfg.layer_types.iter().enumerate() {
                if matches!(lt, LayerType::LinearAttention) {
                    conv_ptrs.push(*state.conv_state[li].as_ref().unwrap().device_ptr() as u64);
                    s_ptrs.push(*state.s_state[li].as_ref().unwrap().device_ptr() as u64);
                }
            }
            let n_gdn = conv_ptrs.len() as i32;
            conv_ptrs.extend_from_slice(&s_ptrs);
            let tbl = self.dev.htod_sync_copy(&conv_ptrs)
                .expect("gdn rollback pointer table upload");
            tables.insert(state.graph_epoch, (tbl, n_gdn));
        }
        let (tbl, n_gdn) = tables.get(&state.graph_epoch).unwrap();
        if *n_gdn <= 0 { return; }
        let n_pairs = pairs.len().min(MAX_VERIFY * 2);
        {
            let mut hbuf = replay.append_meta_host.lock().unwrap();
            for (k, &(src, dst)) in pairs.iter().take(n_pairs).enumerate() {
                hbuf[k * 2 + 0] = src as i32;
                hbuf[k * 2 + 1] = dst as i32;
            }
            unsafe {
                cudarc::driver::result::memcpy_htod_async(
                    *replay.append_meta_dev.device_ptr() as cudarc::driver::sys::CUdeviceptr,
                    &hbuf[..n_pairs * 2],
                    self.stream.stream,
                ).expect("htod gdn conv pairs");
            }
        }
        blaunch!(self, "gdn_conv_restore_batch_b",
            (*n_gdn as u32, n_pairs as u32, 1), (256, 1, 1), 0,
            (*tbl.device_ptr() as u64, *replay.append_meta_dev.device_ptr() as u64, *n_gdn, cb));
    }

    fn launch_gdn_commit_flush(&self, state: &BatchGpuState, meta5: &[i32], num_lanes: usize) {
        if num_lanes == 0 { return; }
        debug_assert_eq!(meta5.len(), num_lanes * 5);
        let cfg = &self.cfg;
        let replay = self.gdn_forest_replay();
        let mut tables = self.gdn_slot_tables.lock().unwrap();
        if !tables.contains_key(&state.graph_epoch) {
            let mut conv_ptrs: Vec<u64> = Vec::new();
            let mut s_ptrs: Vec<u64> = Vec::new();
            for (li, lt) in cfg.layer_types.iter().enumerate() {
                if matches!(lt, LayerType::LinearAttention) {
                    conv_ptrs.push(*state.conv_state[li].as_ref().unwrap().device_ptr() as u64);
                    s_ptrs.push(*state.s_state[li].as_ref().unwrap().device_ptr() as u64);
                }
            }
            let n_gdn = conv_ptrs.len() as i32;
            conv_ptrs.extend_from_slice(&s_ptrs);
            let tbl = self.dev.htod_sync_copy(&conv_ptrs)
                .expect("gdn commit pointer table upload");
            tables.insert(state.graph_epoch, (tbl, n_gdn));
        }
        let (tbl, n_gdn) = tables.get(&state.graph_epoch).unwrap();
        if *n_gdn <= 0 { return; }
        let s_ptrs_dev = *tbl.device_ptr() as u64 + (*n_gdn as u64) * 8;
        {
            let mut hbuf = replay.commit_meta_host.lock().unwrap();
            hbuf[..meta5.len()].copy_from_slice(meta5);
            unsafe {
                cudarc::driver::result::memcpy_htod_async(
                    *replay.commit_meta_dev.device_ptr() as cudarc::driver::sys::CUdeviceptr,
                    &hbuf[..meta5.len()],
                    self.stream.stream,
                ).expect("htod gdn commit_meta");
            }
        }
        let lin_nh = self.eff_lin_v_heads();
        let kd = cfg.lin_k_dim;
        let vd = cfg.lin_v_dim;
        let (nchunk, smem) = gdn_launch_reg(kd, vd);
        let conv_dim = self.eff_conv_dim();
        let kd_vd_nkh = (kd as i32 & 0xFFF)
            | ((vd as i32 & 0xFFF) << 12)
            | ((self.eff_lin_k_heads() as i32 & 0xFF) << 24);
        blaunch!(self, "delta_step_commit_forest_b",
            ((lin_nh * nchunk) as u32, num_lanes as u32, *n_gdn as u32),
            (kd as u32, 1, 1), smem,
            (s_ptrs_dev,
             *replay.qkv_slab.device_ptr() as u64,
             *replay.bg_slab.device_ptr() as u64,
             *replay.j_qkv_slab.device_ptr() as u64,
             *replay.j_bg_slab.device_ptr() as u64,
             *replay.commit_meta_dev.device_ptr() as u64,
             conv_dim as i32,
             replay.qkv_layer_stride as i32,
             replay.bg_layer_stride as i32,
             replay.j_qkv_layer_stride as i32,
             replay.j_bg_layer_stride as i32,
             kd_vd_nkh));
    }

    /// Wave 9 (ST-ATTN-068): Multi-round deferred GDN commit/append!
    /// Each tuple is `(slot_id, t_start, new_cnt, ckpt_packed, force_flush)`.
    /// Lanes below `GDN_JOURNAL_FLUSH` with no ring checkpoint and `!force_flush` append ONLY
    /// their accepted `(qkv, beta, gt)` vectors (`~16 KB/tok/layer` vs `4 MB` S read+write!)
    /// into the per-slot journal with ZERO `s_state` reads/writes; lanes hitting the threshold
    /// flush `[0..j_old) + [t_start..t_start+new_cnt)` into `s_state` in ONE 0-ULP FP32 launch!
    pub fn commit_or_append_gdn_forest(
        &self,
        state: &mut BatchGpuState,
        lanes: &[(usize, usize, usize, i32, bool)],
    ) {
        if lanes.is_empty() { return; }
        let replay = self.gdn_forest_replay();
        if replay.n_gdn == 0 { return; }

        let mut app_meta: Vec<i32> = Vec::with_capacity(lanes.len() * 4);
        let mut flush_meta: Vec<i32> = Vec::with_capacity(lanes.len() * 5);

        let flush_thresh = GDN_JOURNAL_FLUSH;
        // Wave 11: Synchronized Batch-Flush! When ANY lane in a multi-lane forest batch hits
        // `flush_thresh`, piggyback-flush ALL lanes in the batch together in ONE balanced
        // `delta_step_commit_forest_b` launch so every lane resets to `j_len = 0` simultaneously.
        // Cuts `max_l j_len[l]` by ~2.3x in `delta_step_prefill_ro` and cuts commit launches 5.5x!
        let sync_batch_flush = lanes.len() >= 2
            && flush_thresh > 1
            && lanes.iter().any(|&(slot_id, _, new_cnt, _, _)| {
                let j_old = state.gdn_j_len.get(slot_id).copied().unwrap_or(0) as usize;
                j_old + new_cnt >= flush_thresh
            });

        for &(slot_id, t_start, new_cnt, raw_ckpt_packed, force_flush) in lanes {
            let ckpt_packed = if raw_ckpt_packed >= 0 {
                let dst_slot = (raw_ckpt_packed & 0xFFFF) as usize;
                if self.kv_pool_ensure_aux_gdn_slot(state, dst_slot) {
                    raw_ckpt_packed
                } else {
                    -1
                }
            } else {
                raw_ckpt_packed
            };
            let j_old = state.gdn_j_len.get(slot_id).copied().unwrap_or(0) as usize;
            let can_defer = !sync_batch_flush
                && !force_flush
                && ckpt_packed < 0
                && slot_id < GDN_JOURNAL_MAX_SLOTS
                && j_old + new_cnt < flush_thresh
                && j_old + new_cnt <= GDN_JOURNAL_CAP;
            if can_defer {
                app_meta.push(slot_id as i32);
                app_meta.push(j_old as i32);
                app_meta.push(t_start as i32);
                app_meta.push(new_cnt as i32);
                state.gdn_j_len[slot_id] = (j_old + new_cnt) as i32;
            } else {
                flush_meta.push(slot_id as i32);
                flush_meta.push(j_old as i32);
                flush_meta.push(t_start as i32);
                flush_meta.push(new_cnt as i32);
                flush_meta.push(ckpt_packed);
                if slot_id < state.gdn_j_len.len() {
                    state.gdn_j_len[slot_id] = 0;
                }
            }
        }

        if !app_meta.is_empty() {
            let n_app = app_meta.len() / 4;
            {
                let mut hbuf = replay.append_meta_host.lock().unwrap();
                hbuf[..app_meta.len()].copy_from_slice(&app_meta);
                unsafe {
                    cudarc::driver::result::memcpy_htod_async(
                        *replay.append_meta_dev.device_ptr() as cudarc::driver::sys::CUdeviceptr,
                        &hbuf[..app_meta.len()],
                        self.stream.stream,
                    ).expect("htod gdn append_meta");
                }
            }
            let conv_dim = self.eff_conv_dim();
            let lin_nh = self.eff_lin_v_heads();
            blaunch!(self, "gdn_journal_append_b",
                (n_app as u32, replay.n_gdn as u32, 1),
                (256, 1, 1), 0,
                (*replay.j_qkv_slab.device_ptr() as u64,
                 *replay.j_bg_slab.device_ptr() as u64,
                 *replay.qkv_slab.device_ptr() as u64,
                 *replay.bg_slab.device_ptr() as u64,
                 *replay.append_meta_dev.device_ptr() as u64,
                 conv_dim as i32,
                 replay.qkv_layer_stride as i32,
                 replay.bg_layer_stride as i32,
                 replay.j_qkv_layer_stride as i32,
                 replay.j_bg_layer_stride as i32,
                 lin_nh as i32));
        }

        if !flush_meta.is_empty() {
            let n_fl = flush_meta.len() / 5;
            self.launch_gdn_commit_flush(state, &flush_meta, n_fl);
        }
    }

    /// Light-First DFS Tree Verify companion: commit or defer-append a non-contiguous accepted
    /// tree path `path` (`path[0] == 0`, length `nacc + 1`) on `slot_id` without any `mid_s` DRAM
    /// writes! Appends ONLY the `nacc + 1` accepted `(qkv, beta, gt)` rows (~16 KB/tok/layer) via
    /// `gdn_journal_append_path_b` and amortizes `s_state` flush across `GDN_JOURNAL_FLUSH` rounds.
    /// `ckpt_rel`: optional `(k, dst_slot)` to snapshot `s_state` right after `path[k]` for ring ckpts.
    pub fn commit_or_append_gdn_tree_path(
        &self,
        state: &mut BatchGpuState,
        slot_id: usize,
        path: &[usize],
        ckpt_rel: Option<(usize, usize)>,
        force_flush: bool,
    ) {
        if path.is_empty() { return; }
        let replay = self.gdn_forest_replay();
        if replay.n_gdn == 0 { return; }

        let flush_thresh = GDN_JOURNAL_FLUSH;
        let conv_dim = self.eff_conv_dim();
        let lin_nh = self.eff_lin_v_heads();

        let mut off = 0usize;
        while off < path.len() {
            let chunk_len = (path.len() - off).min(GDN_JOURNAL_CAP);
            let chunk = &path[off..off + chunk_len];
            let is_last = off + chunk_len == path.len();
            let chunk_ckpt = ckpt_rel.and_then(|(k, dst)| {
                if k >= off && k < off + chunk_len { Some((k - off, dst)) } else { None }
            });

            let mut j_old = state.gdn_j_len.get(slot_id).copied().unwrap_or(0) as usize;
            if j_old + chunk_len > GDN_JOURNAL_CAP && j_old > 0 {
                let flush_meta = [slot_id as i32, j_old as i32, 0, 0, -1];
                self.launch_gdn_commit_flush(state, &flush_meta, 1);
                if slot_id < state.gdn_j_len.len() {
                    state.gdn_j_len[slot_id] = 0;
                }
                j_old = 0;
            }

            {
                let mut hbuf = replay.append_meta_host.lock().unwrap();
                for (idx, &col) in chunk.iter().enumerate() {
                    hbuf[idx] = col as i32;
                }
                unsafe {
                    cudarc::driver::result::memcpy_htod_async(
                        *replay.append_meta_dev.device_ptr() as cudarc::driver::sys::CUdeviceptr,
                        &hbuf[..chunk_len],
                        self.stream.stream,
                    ).expect("htod gdn tree path_cols");
                }
            }
            let slot_jold_packed = (slot_id as i32 & 0xFFFF) | ((j_old as i32) << 16);
            let count_nh_packed = (chunk_len as i32 & 0xFFFF) | ((lin_nh as i32) << 16);
            blaunch!(self, "gdn_journal_append_path_b",
                (chunk_len as u32, replay.n_gdn as u32, 1),
                (256, 1, 1), 0,
                (*replay.j_qkv_slab.device_ptr() as u64,
                 *replay.j_bg_slab.device_ptr() as u64,
                 *replay.qkv_slab.device_ptr() as u64,
                 *replay.bg_slab.device_ptr() as u64,
                 *replay.append_meta_dev.device_ptr() as u64,
                 slot_jold_packed,
                 count_nh_packed,
                 conv_dim as i32,
                 replay.qkv_layer_stride as i32,
                 replay.bg_layer_stride as i32,
                 replay.j_qkv_layer_stride as i32,
                 replay.j_bg_layer_stride as i32));

            let j_new = j_old + chunk_len;
            let need_flush = !is_last
                || force_flush
                || chunk_ckpt.is_some()
                || slot_id >= GDN_JOURNAL_MAX_SLOTS
                || j_new >= flush_thresh
                || j_new >= GDN_JOURNAL_CAP;
            if need_flush {
                let ckpt_packed = match chunk_ckpt {
                    Some((k_rel, dst_slot)) if self.kv_pool_ensure_aux_gdn_slot(state, dst_slot) => {
                        (((j_old + k_rel) as i32) << 16) | (dst_slot as i32 & 0xFFFF)
                    }
                    _ => -1,
                };
                let flush_meta = [slot_id as i32, j_new as i32, 0, 0, ckpt_packed];
                self.launch_gdn_commit_flush(state, &flush_meta, 1);
                if slot_id < state.gdn_j_len.len() {
                    state.gdn_j_len[slot_id] = 0;
                }
            } else if slot_id < state.gdn_j_len.len() {
                state.gdn_j_len[slot_id] = j_new as i32;
            }
            off += chunk_len;
        }
    }

    /// Wave 9: Materialize any pending deferred GDN journal entries for `slots` into `s_state`
    /// in ONE 0-ULP FP32 launch. Fast O(|slots|) no-op when all listed slots have `gdn_j_len == 0`.
    pub fn flush_gdn_journal_slots(&self, state: &mut BatchGpuState, slots: &[usize]) {
        if !slots.iter().any(|&s| state.gdn_j_len.get(s).copied().unwrap_or(0) > 0) {
            return;
        }
        let mut flush_meta: Vec<i32> = Vec::with_capacity(slots.len() * 5);
        for &s in slots {
            let j_old = state.gdn_j_len.get(s).copied().unwrap_or(0);
            if j_old > 0 {
                flush_meta.push(s as i32);
                flush_meta.push(j_old);
                flush_meta.push(0);
                flush_meta.push(0);
                flush_meta.push(-1);
                state.gdn_j_len[s] = 0;
            }
        }
        if !flush_meta.is_empty() {
            let n_fl = flush_meta.len() / 5;
            self.launch_gdn_commit_flush(state, &flush_meta, n_fl);
        }
    }

    /// Wave 9: Materialize ALL dirty deferred GDN journal slots into `s_state`.
    /// Fast O(32) integer scan (~15 ns) no-op when no slots are dirty.
    pub fn flush_all_gdn_journals(&self, state: &mut BatchGpuState) {
        let lim = state.gdn_j_len.len().min(GDN_JOURNAL_MAX_SLOTS);
        if !state.gdn_j_len[..lim].iter().any(|&v| v > 0) {
            return;
        }
        let dirty: Vec<usize> = (0..lim).filter(|&s| state.gdn_j_len[s] > 0).collect();
        self.flush_gdn_journal_slots(state, &dirty);
    }

    /// Compact an accepted tree path's KV into contiguous positions: for k in 0..len, move the K/V at
    /// KV position `pos_start + src_pos[k]` down to `pos_start + k`, for every full-attention layer.
    /// Two-pass gather/scatter through pooled scratch (no in-place aliasing). `src_pos` is host-side
    /// (the accepted DFS indices). A no-op when the accepted path is already contiguous (src_pos[k]==k).
    pub fn compact_kv(&self, pool: &mut Pool, state: &mut BatchGpuState, slot: usize, pos_start: usize,
                      src_pos: &[i32], kv_stride: usize) {
        let len = src_pos.len();
        if len == 0 { return; }
        if src_pos.iter().enumerate().all(|(k, &s)| s as usize == k) {
            // Tree verify skips `qsa_pool_update_ring` for non-identity branches; even when
            // the accepted path happens to be contiguous we refresh newly-completed pooled QSA
            // blocks over `[pos_start, pos_start + len)`.
            if self.qsa_enabled(kv_stride) {
                for li in 0..state.qsa_keys.len() {
                    if state.qsa_keys[li].is_some() {
                        self.qsa_pool_refresh_range(state, li, slot, kv_stride, pos_start, pos_start + len);
                    }
                }
            }
            return;
        }
        // E2 Fix 2: the compact MOVES KV content within [pos_start, pos_start+len) — the slot's
        // dequant mirrors are stale past pos_start (rows [0, pos_start) are untouched and stay
        // valid). Clamp the watermarks; the next prefill window re-dequants only the tail.
        self.clamp_kv_mirrors(state, slot, pos_start);
        // eff, not full: the KV cache is head-sharded per rank under TP (per-slot stride is
        // eff_nkv*kv_stride*hd). Reading cfg.num_kv_heads here doubled every slot's base and every
        // head extent — the same "sharding is a property of the tensor" bug class as the tiled
        // prefill fix. bench_tree_accept's host check below matches.
        let (nkv, hd) = (self.eff_num_kv_heads(), self.cfg.head_dim);
        // upload src_pos to sc_pos scratch (reused; sized MAX_VERIFY)
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                *self.sc_pos.device_ptr() as cudarc::driver::sys::CUdeviceptr,
                &src_pos[..len], self.stream.stream).expect("htod compact src");
        }
        let sp_ptr = *self.sc_pos.device_ptr() as u64;
        // qwen4_exp QSA: compact raw-key ring slots along the accepted path and refresh pooled blocks.
        if self.qsa_enabled(kv_stride) {
            let hdx = self.cfg.indexer_head_dim;
            let scratch = pool.get_bf16(len * hdx);
            for (li, keys) in state.qsa_keys.iter().enumerate() {
                let Some(keys) = keys.as_ref() else { continue; };
                for dir in 0..2i32 {
                    blaunch!(self, "qsa_compact_ring_b", grid(len * hdx), (256, 1, 1), 0,
                        (d(keys), d(&scratch), sp_ptr, len as i32, pos_start as i32, slot as i32, hdx as i32, dir));
                }
                self.qsa_pool_refresh_range(state, li, slot, kv_stride, pos_start, pos_start + len);
            }
            pool.release_bf16(scratch, len * hdx);
        }
        if self.kv_sealkv {
            assert!(pos_start < SEALKV_SINK_CAP || pos_start >= state.sealkv_seal_end_host[slot],
                    "compact_kv under SealKV touched sealed range (pos_start={pos_start}, seal_end={})",
                    state.sealkv_seal_end_host[slot]);
            let ks = pool.get_bf16(len * nkv * hd);
            let vs = pool.get_bf16(len * nkv * hd);
            let total = len * nkv * hd;
            for (li, lt) in self.cfg.layer_types.iter().enumerate() {
                if !matches!(lt, LayerType::FullAttention) { continue; }
                let (desc_ptr, _) = state.kv_ptrs(li);
                for dir in 0..2i32 {
                    blaunch!(self, "compact_kv_sealkv_b", grid(total), (256, 1, 1), 0,
                        (desc_ptr, d(&ks), d(&vs), sp_ptr, len as i32, pos_start as i32,
                         slot as i32, nkv as i32, hd as i32, dir));
                }
            }
            pool.release_bf16(ks, len * nkv * hd);
            pool.release_bf16(vs, len * nkv * hd);
            return;
        }
        if self.kv_quant || self.kv_tq || self.kv_k8v4 || self.kv_k8v8 || self.kv_nvfp4 {
            // Per-channel row sizes: k8v4 is the first mode where K and V diverge (K 20 B/16,
            // V 12 B/16) — the scratch buffers are sized per channel and the k8v4 kernel's grid
            // spans K+V bytes (the shared-rb q4/TQ kernels copy both caches per element over
            // len*nkv*rb).
            let (k_rb, v_rb) = if self.kv_tq { (self.tq_row_bytes(), self.tq_row_bytes()) }
                               else if self.kv_k8v4 { (self.kv_k_row_bytes(hd), self.kvq_row_bytes(hd)) }
                               else if self.kv_k8v8 { (self.kv_k_row_bytes(hd), self.kv_k_row_bytes(hd)) } // both channels 20 B/16
                               else if self.kv_nvfp4 { (self.kvfp4_row_bytes(hd), self.kvfp4_row_bytes(hd)) }
                               else { (self.kvq_row_bytes(hd), self.kvq_row_bytes(hd)) };
            let (total, k_scratch, v_scratch) = if self.kv_k8v4 || self.kv_k8v8 || self.kv_nvfp4 {
                (len * nkv * (k_rb + v_rb), len * nkv * k_rb / 2, len * nkv * v_rb / 2)
            } else {
                (len * nkv * k_rb, len * nkv * k_rb / 2, len * nkv * v_rb / 2)
            };
            let ks = pool.get_bf16(k_scratch);
            let vs = pool.get_bf16(v_scratch);
            let total = total as u32;
            for (li, lt) in self.cfg.layer_types.iter().enumerate() {
                if !matches!(lt, LayerType::FullAttention) { continue; }
                let kc = *state.k_cache[li].as_ref().unwrap().device_ptr();
                let vc = *state.v_cache[li].as_ref().unwrap().device_ptr();
                for dir in 0..2i32 {   // 0 = gather to scratch, 1 = scatter to contiguous
                    if self.kv_tq {
                        blaunch!(self, "compact_kv_tq", grid(total as usize), (256,1,1), 0,
                            (kc, vc, d(&ks), d(&vs), sp_ptr, len as i32, pos_start as i32,
                             slot as i32, nkv as i32, kv_stride as i32, dir));
                    } else if self.kv_k8v4 {
                        blaunch!(self, "compact_kv_k8v4", grid(total as usize), (256,1,1), 0,
                            (kc, vc, d(&ks), d(&vs), sp_ptr, len as i32, pos_start as i32,
                             slot as i32, nkv as i32, kv_stride as i32, hd as i32, dir));
                    } else if self.kv_nvfp4 {
                        blaunch!(self, "compact_kv_nvfp4", grid(total as usize), (256,1,1), 0,
                            (kc, vc, d(&ks), d(&vs), sp_ptr, len as i32, pos_start as i32,
                             slot as i32, nkv as i32, kv_stride as i32, hd as i32, dir));
                    } else if self.kv_k8v8 {
                        blaunch!(self, "compact_kv_k8v8", grid(total as usize), (256,1,1), 0,
                            (kc, vc, d(&ks), d(&vs), sp_ptr, len as i32, pos_start as i32,
                             slot as i32, nkv as i32, kv_stride as i32, hd as i32, dir));
                    } else {
                        blaunch!(self, "compact_kv_q4", grid(total as usize), (256,1,1), 0,
                            (kc, vc, d(&ks), d(&vs), sp_ptr, len as i32, pos_start as i32,
                             slot as i32, nkv as i32, kv_stride as i32, hd as i32, dir));
                    }
                }
            }
            pool.release_bf16(ks, k_scratch);
            pool.release_bf16(vs, v_scratch);
            return;
        }
        let ks = pool.get_bf16(len * nkv * hd);
        let vs = pool.get_bf16(len * nkv * hd);
        let total = (len * nkv * hd) as u32;
        for (li, lt) in self.cfg.layer_types.iter().enumerate() {
            if !matches!(lt, LayerType::FullAttention) { continue; }
            let kc = *state.k_cache[li].as_ref().unwrap().device_ptr();
            let vc = *state.v_cache[li].as_ref().unwrap().device_ptr();
            for dir in 0..2i32 {   // 0 = gather to scratch, 1 = scatter to contiguous
                blaunch!(self, "compact_kv_b", grid(total as usize), (256,1,1), 0,
                    (kc, vc, d(&ks), d(&vs), sp_ptr, len as i32, pos_start as i32,
                     slot as i32, nkv as i32, kv_stride as i32, hd as i32, dir));
            }
        }
        pool.release_bf16(ks, len * nkv * hd);
        pool.release_bf16(vs, len * nkv * hd);
    }

    /// Copy one hidden column (`col`, of `h` bf16 elems) out of an `[h, n]` column-major buffer
    /// `src` into the device pointer `dst`. Routed through the COMPUTE stream so it is stream-ordered
    /// with the kernels that produced/consume these hiddens (no cross-stream race with stream 0).
    pub fn copy_hidden_col(&self, dst_ptr: u64, src: &B, col: usize) {
        let h = self.mtp_hidden_width();
        let stream = self.stream.stream;
        unsafe {
            let src_ptr = *src.device_ptr() as u64 + (col as u64) * (h as u64) * 2;
            cudarc::driver::result::memcpy_dtod_async(dst_ptr, src_ptr, h * 2, stream).unwrap();
        }
    }

    /// Copy `ncols` CONTIGUOUS hidden columns starting at `col` out of an `[h, n]` column-major
    /// buffer into `dst` — ONE dtod for what used to be `ncols` separate `copy_hidden_col` calls
    /// (the re-prime path assembles accepted-prefix hiddens, whose verify columns are contiguous).
    pub fn copy_hidden_cols(&self, dst_ptr: u64, src: &B, col: usize, ncols: usize) {
        let h = self.mtp_hidden_width();
        let stream = self.stream.stream;
        unsafe {
            let src_ptr = *src.device_ptr() as u64 + (col as u64) * (h as u64) * 2;
            cudarc::driver::result::memcpy_dtod_async(dst_ptr, src_ptr, ncols * h * 2, stream).unwrap();
        }
    }

    /// Memset (zero) `bytes` bytes at `ptr` on the COMPUTE stream — ordered with subsequent compute
    /// kernels. Use this (NOT the device-default-stream memset) for any buffer the compute stream
    /// reads, e.g. per-lane MTP KV that must be zeroed before priming.
    pub fn memset_compute_stream(&self, ptr: u64, bytes: usize) {
        unsafe {
            cudarc::driver::sys::cuMemsetD8Async(
                ptr as cudarc::driver::sys::CUdeviceptr, 0, bytes, self.stream.stream);
        }
    }

    /// 32-bit variant (the E16 padding guard fills perm_tok with -1 = 0xFFFF_FFFF per dispatch).
    /// Same stream-ordering discipline as memset_compute_stream.
    pub(super) fn memset_compute_stream_u32(&self, ptr: u64, val: u32, count: usize) {
        unsafe {
            cudarc::driver::sys::cuMemsetD32Async(
                ptr as cudarc::driver::sys::CUdeviceptr, val, count, self.stream.stream);
        }
    }
}

impl GpuModel {
    pub fn kv_stride(&self) -> usize { self.cfg.max_position_embeddings }
}

/// Archived per-layer SealKV buffers for one `PrefixPool` entry (`[0..pos_len)`).
pub struct SealKvLayerSnap {
    pub k_sink: B,
    pub v_sink: B,
    pub k_tail: B,
    pub v_tail: B,
    pub sealed_buf: cudarc::driver::CudaSlice<u8>,
    pub nblk: usize,
}

/// Host-RAM Tier-2 positional KV + QSA chunk descriptor covering rows `[r0..r1)` stored
/// contiguously inside `HostPrefixSnap::slab` at `[slab_off .. slab_off + slab_bytes)`.
#[derive(Clone, Copy, Debug)]
pub struct HostPosChunk {
    pub r0: usize,
    pub r1: usize,
    pub slab_off: usize,
    pub slab_bytes: usize,
}

/// Logical tensor kind packed inside a recurrent or SealKV `HostBlobChunk`.
#[derive(Clone, Copy, Debug)]
pub enum HostBlobItemKind {
    GdnConv { li: usize },
    GdnS { li: usize },
    PleConv,
    PleRing,
    SealKSink { li: usize },
    SealVSink { li: usize },
    SealKTail { li: usize },
    SealVTail { li: usize },
    SealBlocks { li: usize, head: usize, nblk: usize },
    SealQsaPool { li: usize },
    SealQsaPoolSc { li: usize },
    QsaTail { li: usize, pos_len: usize, rem: usize, from_ckpt: bool },
}

/// One tensor sub-span packed inside a `HostBlobChunk`.
#[derive(Clone, Copy, Debug)]
pub struct HostBlobItem {
    pub kind: HostBlobItemKind,
    pub tensor_off: usize,
    pub stage_off: usize,
    pub n_bytes: usize,
}

/// One `<= STAGE_BUF_BYTES` contiguous Host-RAM chunk of recurrent or SealKV data.
#[derive(Clone, Debug)]
pub struct HostBlobChunk {
    pub slab_off: usize,
    pub slab_bytes: usize,
    pub items: Vec<HostBlobItem>,
}

/// Self-contained flat pinned Host-RAM backing for a `SlotPrefixSnap` (`0 B` GPU VRAM).
pub struct HostPrefixSnap {
    pub slab: std::sync::Arc<crate::moe_tier::slab::PinnedHostBuf>,
    pub pos_chunks: Vec<HostPosChunk>,
    pub end_rec_chunks: Vec<HostBlobChunk>,
    pub sealkv_chunks: Vec<HostBlobChunk>,
}

/// Phase P3: Lightweight GDN + PLE recurrent-state snapshot at an intermediate 512-grid position
/// (`pos_len < parent.pos_len`) archived alongside a `SlotPrefixSnap`, allowing any shorter prefix
/// or slightly modified suffix to hit a long archived document in `PrefixPool` without re-prefilling!
pub struct RingStateSnap {
    pub pos_len: usize,
    pub gdn_conv: Option<S>,
    pub gdn_s: Option<S>,
    pub ple_conv: Option<S>,
    pub ple_ring: Option<cudarc::driver::CudaSlice<i32>>,
    /// Host-RAM Tier-2 backing (`0 B` GPU VRAM, sharing the parent snapshot's flat `PinnedHostBuf`).
    pub host: Option<(std::sync::Arc<crate::moe_tier::slab::PinnedHostBuf>, Vec<HostBlobChunk>)>,
    pub bytes: u64,
}

/// Wave 4C: Self-contained GPU (or Host-RAM Tier-2) snapshot of one conversation's prefix `[0..pos_len)`
/// across all FullAttention KV caches (BF16/k8v4/k8v8/q4/tq/SealKV), QSA raw-key caches, GDN recurrent
/// states, and Qwen4 PLE recurrent state — enabling `crate::prefix_pool::Pool` to restore any evicted
/// conversation onto ANY free physical slot in `BatchScheduler`.
pub struct SlotPrefixSnap {
    /// PFXPOOL2: first KV/QSA row stored in this snapshot (`0` for root/SealKV entries; `share`
    /// for parent-shared non-SealKV entries whose rows `[0..row_start)` live in ancestors).
    pub row_start: usize,
    pub pos_len: usize,
    pub kv_k: Vec<Option<B>>,
    pub kv_v: Vec<Option<B>>,
    pub sealkv: Vec<SealKvLayerSnap>,
    pub sealkv_seal_end: usize,
    pub qsa_pool: Vec<Option<B>>,
    pub qsa_pool_q8: Vec<Option<cudarc::driver::CudaSlice<u8>>>,
    pub qsa_pool_sc: Vec<Option<S>>,
    pub qsa_tail: Vec<Option<B>>,
    pub gdn_conv: Option<S>,
    pub gdn_s: Option<S>,
    pub ple_conv: Option<S>,
    pub ple_ring: Option<cudarc::driver::CudaSlice<i32>>,
    pub ring_snaps: Vec<RingStateSnap>,
    /// Host-RAM Tier-2 backing (`Some` => `0 B` GPU VRAM; restored via double-buffered Stage-then-Scatter).
    pub host: Option<HostPrefixSnap>,
    pub bytes: u64,
}

impl SlotPrefixSnap {
    #[inline]
    pub fn bytes(&self) -> u64 { self.bytes }
    #[inline]
    pub fn is_host(&self) -> bool { self.host.is_some() }
}

impl GpuModel {
    /// Deterministic per-rank GPU byte footprint of archiving `[0..pos_len)` from `kv_slot` into
    /// `PrefixPool` (identical across all TP ranks for SPMD-lockstep eviction/cap checks).
    pub fn estimate_prefix_snap_bytes(&self, state: &BatchGpuState, kv_slot: usize, pos_len: usize) -> u64 {
        self.estimate_prefix_snap_bytes_range(state, kv_slot, 0, pos_len, 0)
    }

    /// PFXPOOL2: Deterministic per-rank GPU byte footprint of archiving KV/QSA rows `[row_start..pos_len)`
    /// plus recurrent GDN/PLE state and `n_rings` multi-scale ring checkpoints into `PrefixPool`.
    pub fn estimate_prefix_snap_bytes_range(
        &self,
        state: &BatchGpuState,
        kv_slot: usize,
        row_start: usize,
        pos_len: usize,
        n_rings: usize,
    ) -> u64 {
        let cfg = &self.cfg;
        let nkv = self.eff_num_kv_heads();
        let hd = cfg.head_dim;
        let nrows = pos_len.saturating_sub(row_start);
        let mut total = 0u64;
        for (li, lt) in cfg.layer_types.iter().enumerate() {
            match lt {
                LayerType::FullAttention => {
                    if self.kv_sealkv {
                        let sl = state.sealkv_layers[li].as_ref().expect("sealkv layer");
                        let seal_end = state.sealkv_seal_end_host.get(kv_slot).copied().unwrap_or(SEALKV_SINK_CAP);
                        let nblk = seal_end.saturating_sub(SEALKV_SINK_CAP) / SEALKV_BLK_TOKENS;
                        let nsub = hd / 128;
                        total += (2 * nkv * SEALKV_SINK_CAP * hd * 2) as u64;
                        total += (2 * nkv * SEALKV_TAIL_CAP * hd * 2) as u64;
                        total += (nkv * nblk * nsub * sl.blk_bytes).max(1) as u64;
                    } else {
                        total += (nkv * nrows * self.kv_k_elems_per_pos() * 2) as u64;
                        total += (nkv * nrows * self.kv_v_elems_per_pos() * 2) as u64;
                    }
                    if state.qsa_keys.get(li).and_then(|o| o.as_ref()).is_some() {
                        let ratio = cfg.indexer_compress_ratio.max(1);
                        let b0 = if self.kv_sealkv { 0 } else { row_start / ratio };
                        let b1 = pos_len / ratio;
                        let nblk = b1.saturating_sub(b0);
                        let rem = pos_len % ratio;
                        total += (nblk * self.qsa_pool_blk_bytes()) as u64;
                        if state.qsa_idx_dtype == QsaIdxDtype::Q8 {
                            total += (nblk * 4) as u64;
                        }
                        if rem > 0 {
                            total += (rem * self.qsa_raw_row_bytes()) as u64;
                        }
                    }
                }
                LayerType::LinearAttention => {
                    // Under TP > 1 with uneven GDN head splits (e.g. TP=3/6 on Qwen4-35B), charge
                    // rank-0 (max across ranks) GDN bytes so PrefixPool caps/evictions stay
                    // strictly SPMD-lockstep on every rank.
                    let conv_dim = if self.tp_world() > 1 { self.rank0_conv_dim() } else { self.eff_conv_dim() };
                    let s_bytes = if self.tp_world() > 1 {
                        self.gdn_s_slot_bytes_for_vh(li, self.rank0_lin_v_heads())
                    } else {
                        self.gdn_s_slot_bytes(li)
                    };
                    total += (conv_dim * cfg.conv_kernel * 4) as u64;
                    total += s_bytes as u64;
                }
            }
        }
        if state.ple_conv_state.is_some() {
            total += (cfg.ple_conv_state_len() * cfg.resid_width() * 4) as u64;
            total += (cfg.ple_ngram_size.saturating_sub(1) * 4) as u64;
        }
        if !self.kv_sealkv && n_rings > 0 {
            total = total.saturating_add(self.estimate_ring_state_snap_bytes(state).saturating_mul(n_rings as u64));
        }
        total.max(1)
    }

    /// Per-rank GPU byte footprint of one archived GDN + PLE recurrent-state snapshot (`RingStateSnap`).
    pub fn estimate_ring_state_snap_bytes(&self, state: &BatchGpuState) -> u64 {
        let cfg = &self.cfg;
        let mut total = 0u64;
        for (li, lt) in cfg.layer_types.iter().enumerate() {
            if matches!(lt, LayerType::LinearAttention) {
                let conv_dim = if self.tp_world() > 1 { self.rank0_conv_dim() } else { self.eff_conv_dim() };
                let s_bytes = if self.tp_world() > 1 {
                    self.gdn_s_slot_bytes_for_vh(li, self.rank0_lin_v_heads())
                } else {
                    self.gdn_s_slot_bytes(li)
                };
                total += (conv_dim * cfg.conv_kernel * 4) as u64;
                total += s_bytes as u64;
            }
        }
        if state.ple_conv_state.is_some() {
            total += (cfg.ple_conv_state_len() * cfg.resid_width() * 4) as u64;
            total += (cfg.ple_ngram_size.saturating_sub(1) * 4) as u64;
        }
        total
    }

    /// Deterministic per-rank GPU byte footprint of archiving `[0..pos_len)` plus `n_rings`
    /// multi-scale GDN/PLE ring checkpoints into `PrefixPool`.
    pub fn estimate_prefix_snap_bytes_with_rings(
        &self,
        state: &BatchGpuState,
        kv_slot: usize,
        pos_len: usize,
        n_rings: usize,
    ) -> u64 {
        let base = self.estimate_prefix_snap_bytes(state, kv_slot, pos_len);
        if self.kv_sealkv || n_rings == 0 {
            base
        } else {
            base.saturating_add(self.estimate_ring_state_snap_bytes(state).saturating_mul(n_rings as u64))
        }
    }

    /// Wave 4C: Capture a compact GPU prefix snapshot `[0..pos_len)` from `(kv_slot, state_slot)`.
    /// Syncs `self.stream` before returning so the caller may immediately reuse/overwrite the slot.
    pub fn capture_slot_prefix_snap(
        &self,
        state: &BatchGpuState,
        kv_slot: usize,
        state_slot: usize,
        kv_stride: usize,
        pos_len: usize,
    ) -> anyhow::Result<SlotPrefixSnap> {
        self.capture_slot_prefix_snap_with_rings(state, kv_slot, state_slot, kv_stride, pos_len, &[])
    }

    /// Phase P3: Capture `[0..pos_len)` plus optional multi-scale GDN/PLE ring checkpoints
    /// (`ring_entries`: `(rlen, ring_state_slot)` with `0 < rlen < pos_len`, non-SealKV only).
    pub fn capture_slot_prefix_snap_with_rings(
        &self,
        state: &BatchGpuState,
        kv_slot: usize,
        state_slot: usize,
        kv_stride: usize,
        pos_len: usize,
        ring_entries: &[(usize, usize)],
    ) -> anyhow::Result<SlotPrefixSnap> {
        self.capture_slot_prefix_snap_range(state, kv_slot, state_slot, kv_stride, 0, pos_len, ring_entries)
    }

    /// PFXPOOL2: Capture KV/QSA rows `[row_start..pos_len)` plus full recurrent GDN/PLE state at
    /// `pos_len` and optional multi-scale `ring_entries` (non-SealKV only when `row_start > 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn capture_slot_prefix_snap_range(
        &self,
        state: &BatchGpuState,
        kv_slot: usize,
        state_slot: usize,
        kv_stride: usize,
        row_start: usize,
        pos_len: usize,
        ring_entries: &[(usize, usize)],
    ) -> anyhow::Result<SlotPrefixSnap> {
        anyhow::ensure!(pos_len > 0 && pos_len <= kv_stride && row_start <= pos_len,
            "capture_slot_prefix_snap_range: range {row_start}..{pos_len} out of 0..={kv_stride}");
        anyhow::ensure!(row_start == 0 || !self.kv_sealkv,
            "capture_slot_prefix_snap_range: partial row_start={row_start} unsupported under SealKV");
        anyhow::ensure!(
            self.kv_pool_gdn_slot_mapped(state, state_slot),
            "capture_slot_prefix_snap_range: state_slot {state_slot} GdnS unmapped"
        );
        let mapped_rings: Vec<(usize, usize)> = ring_entries
            .iter()
            .copied()
            .filter(|&(_, rs)| self.kv_pool_gdn_slot_mapped(state, rs))
            .collect();
        let ring_entries: &[(usize, usize)] = &mapped_rings;
        let nrows = pos_len - row_start;
        let cfg = &self.cfg;
        let nkv = self.eff_num_kv_heads();
        let hd = cfg.head_dim;
        let stream = self.stream.stream;
        let mut kv_k = Vec::new();
        let mut kv_v = Vec::new();
        let mut sealkv = Vec::new();
        let mut qsa_pool = Vec::new();
        let mut qsa_pool_q8 = Vec::new();
        let mut qsa_pool_sc = Vec::new();
        let mut qsa_tail = Vec::new();
        let mut bytes = 0u64;
        let seal_end = if self.kv_sealkv {
            let raw = state.sealkv_seal_end_host.get(kv_slot).copied().unwrap_or(SEALKV_SINK_CAP);
            // Clamp to the 16-aligned block boundary covering `pos_len`: blocks strictly past
            // `pos_len` are discarded on rewind anyway, and clamping prevents a restore into a
            // lazy KV pool from writing past `extent_rows(pos_len)` into unmapped VA.
            let max_needed = if pos_len <= SEALKV_SINK_CAP {
                SEALKV_SINK_CAP
            } else {
                SEALKV_SINK_CAP + (pos_len - SEALKV_SINK_CAP).div_ceil(SEALKV_BLK_TOKENS) * SEALKV_BLK_TOKENS
            };
            raw.min(max_needed)
        } else {
            0
        };
        let n_gdn = cfg.layer_types.iter().filter(|lt| matches!(lt, LayerType::LinearAttention)).count();
        let conv_elems = self.eff_conv_dim() * cfg.conv_kernel;
        let acct_conv_elems = if self.tp_world() > 1 { self.rank0_conv_dim() } else { self.eff_conv_dim() } * cfg.conv_kernel;
        let total_s_bytes: usize = cfg.layer_types.iter().enumerate()
            .filter(|(_, lt)| matches!(lt, LayerType::LinearAttention))
            .map(|(li, _)| self.gdn_s_slot_bytes(li))
            .sum();
        let acct_s_bytes: usize = if self.tp_world() > 1 {
            let v0 = self.rank0_lin_v_heads();
            cfg.layer_types.iter().enumerate()
                .filter(|(_, lt)| matches!(lt, LayerType::LinearAttention))
                .map(|(li, _)| self.gdn_s_slot_bytes_for_vh(li, v0))
                .sum()
        } else {
            total_s_bytes
        };
        let gdn_conv = if n_gdn > 0 {
            let b = self.dev.alloc_zeros::<f32>(n_gdn * conv_elems)?;
            bytes += (n_gdn * acct_conv_elems * 4) as u64;
            Some(b)
        } else { None };
        let gdn_s = if total_s_bytes > 0 {
            let b = self.dev.alloc_zeros::<f32>(total_s_bytes / 4)?;
            bytes += acct_s_bytes as u64;
            Some(b)
        } else { None };
        let mut gdn_idx = 0usize;
        let mut s_snap_off = 0u64;

        for (li, lt) in cfg.layer_types.iter().enumerate() {
            match lt {
                LayerType::FullAttention => {
                    if self.kv_sealkv {
                        let sl = state.sealkv_layers[li].as_ref().expect("sealkv layer");
                        let nsub = hd / 128;
                        let nblk = seal_end.saturating_sub(SEALKV_SINK_CAP) / SEALKV_BLK_TOKENS;
                        let sink_elems = nkv * SEALKV_SINK_CAP * hd;
                        let tail_elems = nkv * SEALKV_TAIL_CAP * hd;
                        let sealed_len = (nkv * nblk * nsub * sl.blk_bytes).max(1);
                        let ks = self.dev.alloc_zeros::<half::bf16>(sink_elems)?;
                        let vs = self.dev.alloc_zeros::<half::bf16>(sink_elems)?;
                        let kt = self.dev.alloc_zeros::<half::bf16>(tail_elems)?;
                        let vt = self.dev.alloc_zeros::<half::bf16>(tail_elems)?;
                        let sb = self.dev.alloc_zeros::<u8>(sealed_len)?;
                        let sink_b = sink_elems * 2;
                        let tail_b = tail_elems * 2;
                        unsafe {
                            cudarc::driver::result::memcpy_dtod_async(
                                *ks.device_ptr(), *sl.k_sink.device_ptr() + (kv_slot * sink_b) as u64, sink_b, stream)?;
                            cudarc::driver::result::memcpy_dtod_async(
                                *vs.device_ptr(), *sl.v_sink.device_ptr() + (kv_slot * sink_b) as u64, sink_b, stream)?;
                            cudarc::driver::result::memcpy_dtod_async(
                                *kt.device_ptr(), *sl.k_tail.device_ptr() + (kv_slot * tail_b) as u64, tail_b, stream)?;
                            cudarc::driver::result::memcpy_dtod_async(
                                *vt.device_ptr(), *sl.v_tail.device_ptr() + (kv_slot * tail_b) as u64, tail_b, stream)?;
                            if nblk > 0 {
                                let head_stride_b = sl.max_blocks * nsub * sl.blk_bytes;
                                let copy_b = nblk * nsub * sl.blk_bytes;
                                for h in 0..nkv {
                                    let src = *sl.sealed_buf.device_ptr() + ((kv_slot * nkv + h) * head_stride_b) as u64;
                                    let dst = *sb.device_ptr() + (h * copy_b) as u64;
                                    cudarc::driver::result::memcpy_dtod_async(dst, src, copy_b, stream)?;
                                }
                            }
                        }
                        bytes += (2 * sink_b + 2 * tail_b + sealed_len) as u64;
                        sealkv.push(SealKvLayerSnap { k_sink: ks, v_sink: vs, k_tail: kt, v_tail: vt, sealed_buf: sb, nblk });
                    } else {
                        if nrows > 0 {
                            let kp = self.kv_k_elems_per_pos();
                            let vp = self.kv_v_elems_per_pos();
                            let kb = self.dev.alloc_zeros::<half::bf16>(nkv * nrows * kp)?;
                            let vb = self.dev.alloc_zeros::<half::bf16>(nkv * nrows * vp)?;
                            let kc_src = *state.k_cache[li].as_ref().unwrap().device_ptr();
                            let vc_src = *state.v_cache[li].as_ref().unwrap().device_ptr();
                            let k_copy_b = nrows * kp * 2;
                            let v_copy_b = nrows * vp * 2;
                            unsafe {
                                for h in 0..nkv {
                                    let ks_off = (((kv_slot * nkv + h) * kv_stride + row_start) * kp * 2) as u64;
                                    let vs_off = (((kv_slot * nkv + h) * kv_stride + row_start) * vp * 2) as u64;
                                    cudarc::driver::result::memcpy_dtod_async(
                                        *kb.device_ptr() + (h * k_copy_b) as u64, kc_src + ks_off, k_copy_b, stream)?;
                                    cudarc::driver::result::memcpy_dtod_async(
                                        *vb.device_ptr() + (h * v_copy_b) as u64, vc_src + vs_off, v_copy_b, stream)?;
                                }
                            }
                            bytes += (nkv * (k_copy_b + v_copy_b)) as u64;
                            kv_k.push(Some(kb));
                            kv_v.push(Some(vb));
                        } else {
                            kv_k.push(None);
                            kv_v.push(None);
                        }
                    }
                    if let Some(qk_src) = state.qsa_keys.get(li).and_then(|o| o.as_ref()) {
                        let ratio = cfg.indexer_compress_ratio.max(1);
                        let hdx = cfg.indexer_head_dim;
                        let nblk_plane = kv_stride / ratio;
                        let b0 = if self.kv_sealkv { 0 } else { row_start / ratio };
                        let b1 = pos_len / ratio;
                        let nblk = b1.saturating_sub(b0);
                        if nblk > 0 {
                            match state.qsa_idx_dtype {
                                QsaIdxDtype::Bf16 => {
                                    let qp_src = state.qsa_pool[li].as_ref().expect("qsa bf16 pool");
                                    let copy_b = nblk * hdx * 2;
                                    let pb = self.dev.alloc_zeros::<half::bf16>(nblk * hdx)?;
                                    let src_off = ((kv_slot * nblk_plane + b0) * hdx * 2) as u64;
                                    unsafe {
                                        cudarc::driver::result::memcpy_dtod_async(
                                            *pb.device_ptr(), *qp_src.device_ptr() + src_off, copy_b, stream)?;
                                    }
                                    bytes += copy_b as u64;
                                    qsa_pool.push(Some(pb));
                                    qsa_pool_q8.push(None);
                                    qsa_pool_sc.push(None);
                                }
                                QsaIdxDtype::Q8 => {
                                    let qp_src = state.qsa_pool_q8[li].as_ref().expect("qsa q8 pool");
                                    let sc_src = state.qsa_pool_sc[li].as_ref().expect("qsa q8 sc");
                                    let copy_b = nblk * hdx;
                                    let sc_b = nblk * 4;
                                    let pb = self.dev.alloc_zeros::<u8>(copy_b)?;
                                    let sb = self.dev.alloc_zeros::<f32>(nblk)?;
                                    let src_off = ((kv_slot * nblk_plane + b0) * hdx) as u64;
                                    let sc_off = ((kv_slot * nblk_plane + b0) * 4) as u64;
                                    unsafe {
                                        cudarc::driver::result::memcpy_dtod_async(
                                            *pb.device_ptr(), *qp_src.device_ptr() + src_off, copy_b, stream)?;
                                        cudarc::driver::result::memcpy_dtod_async(
                                            *sb.device_ptr(), *sc_src.device_ptr() + sc_off, sc_b, stream)?;
                                    }
                                    bytes += (copy_b + sc_b) as u64;
                                    qsa_pool.push(None);
                                    qsa_pool_q8.push(Some(pb));
                                    qsa_pool_sc.push(Some(sb));
                                }
                            }
                        } else {
                            qsa_pool.push(None);
                            qsa_pool_q8.push(None);
                            qsa_pool_sc.push(None);
                        }
                        let rem = pos_len % ratio;
                        if rem > 0 {
                            let row_b = self.qsa_raw_row_bytes();
                            let tail_b = rem * row_b;
                            let tb = self.dev.alloc_zeros::<half::bf16>(rem * hdx)?;
                            let from_ckpt = state_slot != kv_slot
                                && kv_slot < state.qsa_ckpt_tail_len.len()
                                && state.qsa_ckpt_tail_len[kv_slot] == pos_len;
                            let src_ptr = if from_ckpt {
                                let ct = state.qsa_ckpt_tail[li].as_ref().expect("qsa ckpt tail");
                                *ct.device_ptr() + (kv_slot * QSA_CKPT_TAIL_CAP * row_b) as u64
                            } else {
                                let start_rcol = (pos_len - rem) & (QSA_RAW_RING - 1);
                                *qk_src.device_ptr() + ((kv_slot * QSA_RAW_RING + start_rcol) * row_b) as u64
                            };
                            unsafe {
                                cudarc::driver::result::memcpy_dtod_async(*tb.device_ptr(), src_ptr, tail_b, stream)?;
                            }
                            bytes += tail_b as u64;
                            qsa_tail.push(Some(tb));
                        } else {
                            qsa_tail.push(None);
                        }
                    }
                }
                LayerType::LinearAttention => {
                    let cb = conv_elems * 4;
                    let sb = self.gdn_s_slot_bytes(li);
                    let cs_src = *state.conv_state[li].as_ref().unwrap().device_ptr() + (state_slot * cb) as u64;
                    let ss_src = *state.s_state[li].as_ref().unwrap().device_ptr() + (state_slot * sb) as u64;
                    unsafe {
                        cudarc::driver::result::memcpy_dtod_async(
                            *gdn_conv.as_ref().unwrap().device_ptr() + (gdn_idx * cb) as u64, cs_src, cb, stream)?;
                        cudarc::driver::result::memcpy_dtod_async(
                            *gdn_s.as_ref().unwrap().device_ptr() + s_snap_off, ss_src, sb, stream)?;
                    }
                    gdn_idx += 1;
                    s_snap_off += sb as u64;
                }
            }
        }

        let (ple_conv, ple_ring) = if let (Some(pcs), Some(pring)) = (&state.ple_conv_state, &state.ple_ring) {
            let sf = cfg.ple_conv_state_len() * cfg.resid_width();
            let ri = cfg.ple_ngram_size - 1;
            let pc = self.dev.alloc_zeros::<f32>(sf)?;
            let pr = self.dev.alloc_zeros::<i32>(ri)?;
            unsafe {
                cudarc::driver::result::memcpy_dtod_async(
                    *pc.device_ptr(), *pcs.device_ptr() + (state_slot * sf * 4) as u64, sf * 4, stream)?;
                cudarc::driver::result::memcpy_dtod_async(
                    *pr.device_ptr(), *pring.device_ptr() + (state_slot * ri * 4) as u64, ri * 4, stream)?;
            }
            bytes += (sf * 4 + ri * 4) as u64;
            (Some(pc), Some(pr))
        } else {
            (None, None)
        };

        let mut ring_snaps: Vec<RingStateSnap> = Vec::new();
        if !self.kv_sealkv && !ring_entries.is_empty() {
            for &(rlen, rslot) in ring_entries {
                if rlen == 0 || rlen >= pos_len || rslot >= state.state_slots {
                    continue;
                }
                let mut rbytes = 0u64;
                let r_conv = if n_gdn > 0 {
                    let b = self.dev.alloc_zeros::<f32>(n_gdn * conv_elems)?;
                    rbytes += (n_gdn * acct_conv_elems * 4) as u64;
                    Some(b)
                } else { None };
                let r_s = if total_s_bytes > 0 {
                    let b = self.dev.alloc_zeros::<f32>(total_s_bytes / 4)?;
                    rbytes += acct_s_bytes as u64;
                    Some(b)
                } else { None };
                let (mut r_gdn_idx, mut r_s_off) = (0usize, 0u64);
                for (li, lt) in cfg.layer_types.iter().enumerate() {
                    if matches!(lt, LayerType::LinearAttention) {
                        let cb = conv_elems * 4;
                        let sb = self.gdn_s_slot_bytes(li);
                        let cs_src = *state.conv_state[li].as_ref().unwrap().device_ptr() + (rslot * cb) as u64;
                        let ss_src = *state.s_state[li].as_ref().unwrap().device_ptr() + (rslot * sb) as u64;
                        unsafe {
                            cudarc::driver::result::memcpy_dtod_async(
                                *r_conv.as_ref().unwrap().device_ptr() + (r_gdn_idx * cb) as u64, cs_src, cb, stream)?;
                            cudarc::driver::result::memcpy_dtod_async(
                                *r_s.as_ref().unwrap().device_ptr() + r_s_off, ss_src, sb, stream)?;
                        }
                        r_gdn_idx += 1;
                        r_s_off += sb as u64;
                    }
                }
                let (r_ple_conv, r_ple_ring) = if let (Some(pcs), Some(pring)) = (&state.ple_conv_state, &state.ple_ring) {
                    let sf = cfg.ple_conv_state_len() * cfg.resid_width();
                    let ri = cfg.ple_ngram_size - 1;
                    let pc = self.dev.alloc_zeros::<f32>(sf)?;
                    let pr = self.dev.alloc_zeros::<i32>(ri)?;
                    unsafe {
                        cudarc::driver::result::memcpy_dtod_async(
                            *pc.device_ptr(), *pcs.device_ptr() + (rslot * sf * 4) as u64, sf * 4, stream)?;
                        cudarc::driver::result::memcpy_dtod_async(
                            *pr.device_ptr(), *pring.device_ptr() + (rslot * ri * 4) as u64, ri * 4, stream)?;
                    }
                    rbytes += (sf * 4 + ri * 4) as u64;
                    (Some(pc), Some(pr))
                } else {
                    (None, None)
                };
                bytes = bytes.saturating_add(rbytes);
                ring_snaps.push(RingStateSnap {
                    pos_len: rlen,
                    gdn_conv: r_conv,
                    gdn_s: r_s,
                    ple_conv: r_ple_conv,
                    ple_ring: r_ple_ring,
                    host: None,
                    bytes: rbytes,
                });
            }
        }

        self.sync_stream();
        Ok(SlotPrefixSnap {
            row_start, pos_len, kv_k, kv_v, sealkv, sealkv_seal_end: seal_end,
            qsa_pool, qsa_pool_q8, qsa_pool_sc, qsa_tail,
            gdn_conv, gdn_s, ple_conv, ple_ring, ring_snaps, host: None, bytes: bytes.max(1),
        })
    }

    // =========================================================================
    // Host-RAM Tier-2 PrefixPool: Flat Pinned Slab + Double-Buffered Stage-Scatter
    // =========================================================================

    fn host_pos_chunk_rows(&self, state: &BatchGpuState) -> usize {
        let nkv = self.eff_num_kv_heads();
        let kp_b = self.kv_k_elems_per_pos() * 2;
        let vp_b = self.kv_v_elems_per_pos() * 2;
        let ratio = self.cfg.indexer_compress_ratio.max(1);
        let qblk_b = self.qsa_pool_blk_bytes();
        let qsc_b = if state.qsa_idx_dtype == QsaIdxDtype::Q8 { 4usize } else { 0usize };
        let qrb_avg = (qblk_b + qsc_b).div_ceil(ratio);
        let mut row_bytes = 0usize;
        let mut n_spans = 0usize;
        for (li, lt) in self.cfg.layer_types.iter().enumerate() {
            if matches!(lt, LayerType::FullAttention) {
                row_bytes += nkv * (kp_b + vp_b);
                n_spans += nkv * 2;
                if state.qsa_keys.get(li).and_then(|o| o.as_ref()).is_some() {
                    row_bytes += qrb_avg;
                    n_spans += if state.qsa_idx_dtype == QsaIdxDtype::Q8 { 2 } else { 1 };
                }
            }
        }
        if row_bytes == 0 {
            return 2048;
        }
        let pad_budget = (n_spans + 2) * 16;
        let cap = crate::host_kv_stage::STAGE_BUF_BYTES.saturating_sub(pad_budget);
        let max_rows = (cap / row_bytes).max(1);
        // Also ensure tile count stays comfortably <= MAX_TILES_PER_CHUNK (1024).
        let max_rows_tiles = if n_spans < crate::host_kv_stage::MAX_TILES_PER_CHUNK {
            let extra_tiles = crate::host_kv_stage::MAX_TILES_PER_CHUNK - n_spans - 16;
            ((extra_tiles * crate::host_kv_stage::STAGE_TILE_BYTES) / row_bytes).max(1)
        } else {
            1
        };
        let lim = max_rows.min(max_rows_tiles);
        if lim >= 2048 { 2048 }
        else if lim >= 1024 { 1024 }
        else if lim >= 512 { 512 }
        else if lim >= 256 { 256 }
        else { lim.max(1) }
    }

    /// Deterministic positional chunk layout shared identically by capture (`sel == chunk`)
    /// and partial/full restore (`sel = [lo..hi) ∩ [chunk_r0..chunk_r1)`).
    #[allow(clippy::too_many_arguments)]
    fn host_pos_chunk_spans(
        &self,
        state: &BatchGpuState,
        kv_slot: usize,
        kv_stride: usize,
        chunk_r0: usize,
        chunk_r1: usize,
        sel_lo: usize,
        sel_hi: usize,
    ) -> (usize, Vec<crate::host_kv_stage::CopySpan>) {
        use crate::dma_bypass::align_up;
        use crate::host_kv_stage::CopySpan;
        let nrows = chunk_r1 - chunk_r0;
        let sub_lo = sel_lo - chunk_r0;
        let copy_rows = sel_hi - sel_lo;
        let nkv = self.eff_num_kv_heads();
        let kp_b = self.kv_k_elems_per_pos() * 2;
        let vp_b = self.kv_v_elems_per_pos() * 2;
        let ratio = self.cfg.indexer_compress_ratio.max(1);
        let nblk_plane = kv_stride / ratio;
        let qblk_b = self.qsa_pool_blk_bytes();
        let chunk_b0 = chunk_r0 / ratio;
        let chunk_b1 = chunk_r1 / ratio;
        let chunk_nblk = chunk_b1.saturating_sub(chunk_b0);
        let sel_b0 = sel_lo / ratio;
        let sel_b1 = sel_hi / ratio;
        let sub_b0 = sel_b0.saturating_sub(chunk_b0);
        let copy_blk = sel_b1.saturating_sub(sel_b0);
        let mut cur_off = 0usize;
        let mut spans = Vec::new();
        for (li, lt) in self.cfg.layer_types.iter().enumerate() {
            if !matches!(lt, LayerType::FullAttention) {
                continue;
            }
            let kc_base = *state.k_cache[li].as_ref().unwrap().device_ptr() as u64;
            let vc_base = *state.v_cache[li].as_ref().unwrap().device_ptr() as u64;
            for h in 0..nkv {
                let k_off = align_up(cur_off, 16);
                let k_full = nrows * kp_b;
                cur_off = k_off + k_full;
                if copy_rows > 0 {
                    let k_gpu = kc_base + (((kv_slot * nkv + h) * kv_stride + sel_lo) * kp_b) as u64;
                    spans.push(CopySpan {
                        gpu_ptr: k_gpu,
                        stage_off: k_off + sub_lo * kp_b,
                        n_bytes: copy_rows * kp_b,
                    });
                }

                let v_off = align_up(cur_off, 16);
                let v_full = nrows * vp_b;
                cur_off = v_off + v_full;
                if copy_rows > 0 {
                    let v_gpu = vc_base + (((kv_slot * nkv + h) * kv_stride + sel_lo) * vp_b) as u64;
                    spans.push(CopySpan {
                        gpu_ptr: v_gpu,
                        stage_off: v_off + sub_lo * vp_b,
                        n_bytes: copy_rows * vp_b,
                    });
                }
            }
            if state.qsa_keys.get(li).and_then(|o| o.as_ref()).is_some() && chunk_nblk > 0 {
                let q_off = align_up(cur_off, 16);
                let q_full = chunk_nblk * qblk_b;
                cur_off = q_off + q_full;
                if copy_blk > 0 {
                    let q_base = match state.qsa_idx_dtype {
                        QsaIdxDtype::Bf16 => *state.qsa_pool[li].as_ref().unwrap().device_ptr() as u64,
                        QsaIdxDtype::Q8 => *state.qsa_pool_q8[li].as_ref().unwrap().device_ptr() as u64,
                    };
                    let q_gpu = q_base + ((kv_slot * nblk_plane + sel_b0) * qblk_b) as u64;
                    spans.push(CopySpan {
                        gpu_ptr: q_gpu,
                        stage_off: q_off + sub_b0 * qblk_b,
                        n_bytes: copy_blk * qblk_b,
                    });
                }
                if state.qsa_idx_dtype == QsaIdxDtype::Q8 {
                    let sc_off = align_up(cur_off, 16);
                    let sc_full = chunk_nblk * 4;
                    cur_off = sc_off + sc_full;
                    if copy_blk > 0 {
                        let sc_base = *state.qsa_pool_sc[li].as_ref().unwrap().device_ptr() as u64;
                        let sc_gpu = sc_base + ((kv_slot * nblk_plane + sel_b0) * 4) as u64;
                        spans.push(CopySpan {
                            gpu_ptr: sc_gpu,
                            stage_off: sc_off + sub_b0 * 4,
                            n_bytes: copy_blk * 4,
                        });
                    }
                }
            }
        }
        (align_up(cur_off, 16), spans)
    }

    /// Pack arbitrary `(HostBlobItemKind, total_bytes)` tensors into `<= STAGE_BUF_BYTES`
    /// contiguous chunks inside a flat Host-RAM slab, advancing `slab_cursor`.
    fn pack_host_blob_chunks(
        specs: &[(HostBlobItemKind, usize)],
        slab_cursor: &mut usize,
    ) -> Vec<HostBlobChunk> {
        use crate::dma_bypass::align_up;
        use crate::host_kv_stage::{MAX_TILES_PER_CHUNK, STAGE_BUF_BYTES, STAGE_TILE_BYTES};
        let mut chunks: Vec<HostBlobChunk> = Vec::new();
        let mut cur_items: Vec<HostBlobItem> = Vec::new();
        let mut cur_off = 0usize;
        let mut cur_tiles = 0usize;

        let flush = |chunks: &mut Vec<HostBlobChunk>,
                     cur_items: &mut Vec<HostBlobItem>,
                     cur_off: &mut usize,
                     cur_tiles: &mut usize,
                     slab_cursor: &mut usize| {
            if cur_items.is_empty() {
                return;
            }
            let slab_bytes = align_up(*cur_off, 16);
            let slab_off = align_up(*slab_cursor, 16);
            *slab_cursor = slab_off + slab_bytes;
            chunks.push(HostBlobChunk {
                slab_off,
                slab_bytes,
                items: std::mem::take(cur_items),
            });
            *cur_off = 0;
            *cur_tiles = 0;
        };

        for &(kind, total_bytes) in specs {
            if total_bytes == 0 {
                continue;
            }
            let mut t_off = 0usize;
            while t_off < total_bytes {
                let st_off = align_up(cur_off, 16);
                let avail_bytes = STAGE_BUF_BYTES.saturating_sub(st_off);
                let avail_tiles = MAX_TILES_PER_CHUNK.saturating_sub(cur_tiles);
                if avail_bytes < 4096 || avail_tiles == 0 {
                    flush(&mut chunks, &mut cur_items, &mut cur_off, &mut cur_tiles, slab_cursor);
                    continue;
                }
                let max_by_tiles = avail_tiles * STAGE_TILE_BYTES;
                let take = (total_bytes - t_off).min(avail_bytes).min(max_by_tiles);
                let need_tiles = take.div_ceil(STAGE_TILE_BYTES);
                cur_items.push(HostBlobItem {
                    kind,
                    tensor_off: t_off,
                    stage_off: st_off,
                    n_bytes: take,
                });
                cur_off = st_off + take;
                cur_tiles += need_tiles;
                t_off += take;
                if t_off < total_bytes {
                    flush(&mut chunks, &mut cur_items, &mut cur_off, &mut cur_tiles, slab_cursor);
                }
            }
        }
        flush(&mut chunks, &mut cur_items, &mut cur_off, &mut cur_tiles, slab_cursor);
        chunks
    }

    fn host_blob_item_gpu_ptr(
        &self,
        state: &BatchGpuState,
        kv_slot: usize,
        state_slot: usize,
        kv_stride: usize,
        item: &HostBlobItem,
        for_capture: bool,
    ) -> anyhow::Result<u64> {
        let cfg = &self.cfg;
        let nkv = self.eff_num_kv_heads();
        let hd = cfg.head_dim;
        let base: u64 = match item.kind {
            HostBlobItemKind::GdnConv { li } => {
                let cb = self.eff_conv_dim() * cfg.conv_kernel * 4;
                *state.conv_state[li].as_ref().unwrap().device_ptr() as u64 + (state_slot * cb) as u64
            }
            HostBlobItemKind::GdnS { li } => {
                let sb = self.gdn_s_slot_bytes(li);
                *state.s_state[li].as_ref().unwrap().device_ptr() as u64 + (state_slot * sb) as u64
            }
            HostBlobItemKind::PleConv => {
                let sf = cfg.ple_conv_state_len() * cfg.resid_width();
                *state.ple_conv_state.as_ref().unwrap().device_ptr() as u64 + (state_slot * sf * 4) as u64
            }
            HostBlobItemKind::PleRing => {
                let ri = cfg.ple_ngram_size - 1;
                *state.ple_ring.as_ref().unwrap().device_ptr() as u64 + (state_slot * ri * 4) as u64
            }
            HostBlobItemKind::SealKSink { li } => {
                let sl = state.sealkv_layers[li].as_ref().expect("sealkv layer");
                let sink_b = nkv * SEALKV_SINK_CAP * hd * 2;
                *sl.k_sink.device_ptr() as u64 + (kv_slot * sink_b) as u64
            }
            HostBlobItemKind::SealVSink { li } => {
                let sl = state.sealkv_layers[li].as_ref().expect("sealkv layer");
                let sink_b = nkv * SEALKV_SINK_CAP * hd * 2;
                *sl.v_sink.device_ptr() as u64 + (kv_slot * sink_b) as u64
            }
            HostBlobItemKind::SealKTail { li } => {
                let sl = state.sealkv_layers[li].as_ref().expect("sealkv layer");
                let tail_b = nkv * SEALKV_TAIL_CAP * hd * 2;
                *sl.k_tail.device_ptr() as u64 + (kv_slot * tail_b) as u64
            }
            HostBlobItemKind::SealVTail { li } => {
                let sl = state.sealkv_layers[li].as_ref().expect("sealkv layer");
                let tail_b = nkv * SEALKV_TAIL_CAP * hd * 2;
                *sl.v_tail.device_ptr() as u64 + (kv_slot * tail_b) as u64
            }
            HostBlobItemKind::SealBlocks { li, head, .. } => {
                let sl = state.sealkv_layers[li].as_ref().expect("sealkv layer");
                let nsub = hd / 128;
                let head_stride_b = sl.max_blocks * nsub * sl.blk_bytes;
                *sl.sealed_buf.device_ptr() as u64 + ((kv_slot * nkv + head) * head_stride_b) as u64
            }
            HostBlobItemKind::SealQsaPool { li } => {
                let nblk_plane = kv_stride / cfg.indexer_compress_ratio.max(1);
                let blk_b = self.qsa_pool_blk_bytes();
                let base_ptr = match state.qsa_idx_dtype {
                    QsaIdxDtype::Bf16 => *state.qsa_pool[li].as_ref().expect("sealkv qsa bf16 pool").device_ptr() as u64,
                    QsaIdxDtype::Q8 => *state.qsa_pool_q8[li].as_ref().expect("sealkv qsa q8 pool").device_ptr() as u64,
                };
                base_ptr + (kv_slot * nblk_plane * blk_b) as u64
            }
            HostBlobItemKind::SealQsaPoolSc { li } => {
                let nblk_plane = kv_stride / cfg.indexer_compress_ratio.max(1);
                let sc = state.qsa_pool_sc[li].as_ref().expect("sealkv qsa q8 sc");
                *sc.device_ptr() as u64 + (kv_slot * nblk_plane * 4) as u64
            }
            HostBlobItemKind::QsaTail { li, pos_len, rem, from_ckpt } => {
                let row_b = self.qsa_raw_row_bytes();
                if for_capture && from_ckpt {
                    let ct = state.qsa_ckpt_tail[li].as_ref().expect("qsa ckpt tail");
                    *ct.device_ptr() as u64 + (kv_slot * QSA_CKPT_TAIL_CAP * row_b) as u64
                } else {
                    let qk = state.qsa_keys[li].as_ref().expect("qsa raw ring");
                    let start_rcol = (pos_len - rem) & (QSA_RAW_RING - 1);
                    *qk.device_ptr() as u64 + ((kv_slot * QSA_RAW_RING + start_rcol) * row_b) as u64
                }
            }
        };
        Ok(base + item.tensor_off as u64)
    }

    fn host_blob_chunks_to_ops(
        &self,
        state: &BatchGpuState,
        kv_slot: usize,
        state_slot: usize,
        kv_stride: usize,
        chunks: &[HostBlobChunk],
        for_capture: bool,
    ) -> anyhow::Result<Vec<crate::host_kv_stage::StageChunkOp>> {
        use crate::host_kv_stage::{CopySpan, StageChunkOp};
        let mut ops = Vec::with_capacity(chunks.len());
        for ch in chunks {
            let mut spans = Vec::with_capacity(ch.items.len());
            for item in &ch.items {
                let gpu_ptr = self.host_blob_item_gpu_ptr(state, kv_slot, state_slot, kv_stride, item, for_capture)?;
                spans.push(CopySpan {
                    gpu_ptr,
                    stage_off: item.stage_off,
                    n_bytes: item.n_bytes,
                });
            }
            ops.push(StageChunkOp {
                slab_off: ch.slab_off,
                slab_bytes: ch.slab_bytes,
                spans,
            });
        }
        Ok(ops)
    }

    fn recurrent_blob_specs(&self, state: &BatchGpuState) -> Vec<(HostBlobItemKind, usize)> {
        let cfg = &self.cfg;
        let conv_b = self.eff_conv_dim() * cfg.conv_kernel * 4;
        let mut specs = Vec::new();
        for (li, lt) in cfg.layer_types.iter().enumerate() {
            if matches!(lt, LayerType::LinearAttention) {
                specs.push((HostBlobItemKind::GdnConv { li }, conv_b));
                specs.push((HostBlobItemKind::GdnS { li }, self.gdn_s_slot_bytes(li)));
            }
        }
        if state.ple_conv_state.is_some() && state.ple_ring.is_some() {
            specs.push((
                HostBlobItemKind::PleConv,
                cfg.ple_conv_state_len() * cfg.resid_width() * 4,
            ));
            specs.push((
                HostBlobItemKind::PleRing,
                cfg.ple_ngram_size.saturating_sub(1) * 4,
            ));
        }
        specs
    }

    /// Host-RAM Tier-2 capture (`0 B` GPU VRAM): packs KV/QSA rows `[row_start..pos_len)`,
    /// end recurrent GDN/PLE state, optional SealKV slabs, and multi-scale `ring_entries`
    /// into ONE flat pinned `PinnedHostBuf` using the double-buffered 32 MiB `HostKvStager`.
    #[allow(clippy::too_many_arguments)]
    pub fn capture_slot_prefix_snap_range_host(
        &self,
        state: &BatchGpuState,
        kv_slot: usize,
        state_slot: usize,
        kv_stride: usize,
        row_start: usize,
        pos_len: usize,
        ring_entries: &[(usize, usize)],
    ) -> anyhow::Result<SlotPrefixSnap> {
        use crate::dma_bypass::align_up;
        use crate::host_kv_stage::StageChunkOp;
        anyhow::ensure!(
            pos_len > 0 && pos_len <= kv_stride && row_start <= pos_len,
            "capture_slot_prefix_snap_range_host: range {row_start}..{pos_len} out of 0..={kv_stride}"
        );
        anyhow::ensure!(
            row_start == 0 || !self.kv_sealkv,
            "capture_slot_prefix_snap_range_host: partial row_start={row_start} unsupported under SealKV"
        );
        anyhow::ensure!(
            self.kv_pool_gdn_slot_mapped(state, state_slot),
            "capture_slot_prefix_snap_range_host: state_slot {state_slot} GdnS unmapped"
        );
        let mapped_rings: Vec<(usize, usize)> = ring_entries
            .iter()
            .copied()
            .filter(|&(_, rs)| self.kv_pool_gdn_slot_mapped(state, rs))
            .collect();
        let ring_entries: &[(usize, usize)] = &mapped_rings;
        let cfg = &self.cfg;
        let nkv = self.eff_num_kv_heads();
        let hd = cfg.head_dim;
        let seal_end = if self.kv_sealkv {
            let raw = state.sealkv_seal_end_host.get(kv_slot).copied().unwrap_or(SEALKV_SINK_CAP);
            let max_needed = if pos_len <= SEALKV_SINK_CAP {
                SEALKV_SINK_CAP
            } else {
                SEALKV_SINK_CAP + (pos_len - SEALKV_SINK_CAP).div_ceil(SEALKV_BLK_TOKENS) * SEALKV_BLK_TOKENS
            };
            raw.min(max_needed)
        } else {
            0
        };

        let mut slab_cursor = 0usize;
        let mut pos_chunks: Vec<HostPosChunk> = Vec::new();
        let mut gather_ops: Vec<StageChunkOp> = Vec::new();
        let mut sealkv_chunks: Vec<HostBlobChunk> = Vec::new();

        if self.kv_sealkv {
            let nsub = hd / 128;
            let nblk = seal_end.saturating_sub(SEALKV_SINK_CAP) / SEALKV_BLK_TOKENS;
            let sink_b = nkv * SEALKV_SINK_CAP * hd * 2;
            let tail_b = nkv * SEALKV_TAIL_CAP * hd * 2;
            let mut sspecs = Vec::new();
            for (li, lt) in cfg.layer_types.iter().enumerate() {
                if !matches!(lt, LayerType::FullAttention) {
                    continue;
                }
                let sl = state.sealkv_layers[li].as_ref().expect("sealkv layer");
                sspecs.push((HostBlobItemKind::SealKSink { li }, sink_b));
                sspecs.push((HostBlobItemKind::SealVSink { li }, sink_b));
                sspecs.push((HostBlobItemKind::SealKTail { li }, tail_b));
                sspecs.push((HostBlobItemKind::SealVTail { li }, tail_b));
                if nblk > 0 {
                    let copy_b = nblk * nsub * sl.blk_bytes;
                    for head in 0..nkv {
                        sspecs.push((HostBlobItemKind::SealBlocks { li, head, nblk }, copy_b));
                    }
                }
                if state.qsa_keys.get(li).and_then(|o| o.as_ref()).is_some() {
                    let qnblk = pos_len / cfg.indexer_compress_ratio.max(1);
                    if qnblk > 0 {
                        sspecs.push((HostBlobItemKind::SealQsaPool { li }, qnblk * self.qsa_pool_blk_bytes()));
                        if state.qsa_idx_dtype == QsaIdxDtype::Q8 {
                            sspecs.push((HostBlobItemKind::SealQsaPoolSc { li }, qnblk * 4));
                        }
                    }
                }
            }
            sealkv_chunks = Self::pack_host_blob_chunks(&sspecs, &mut slab_cursor);
            gather_ops.extend(self.host_blob_chunks_to_ops(state, kv_slot, state_slot, kv_stride, &sealkv_chunks, true)?);
        } else if pos_len > row_start {
            let step_rows = self.host_pos_chunk_rows(state);
            let mut r = row_start;
            while r < pos_len {
                let r1 = (r + step_rows).min(pos_len);
                let (slab_bytes, spans) = self.host_pos_chunk_spans(state, kv_slot, kv_stride, r, r1, r, r1);
                if slab_bytes > 0 {
                    let slab_off = align_up(slab_cursor, 16);
                    slab_cursor = slab_off + slab_bytes;
                    pos_chunks.push(HostPosChunk { r0: r, r1, slab_off, slab_bytes });
                    gather_ops.push(StageChunkOp { slab_off, slab_bytes, spans });
                }
                r = r1;
            }
        }

        let rec_specs = self.recurrent_blob_specs(state);
        let mut end_specs = rec_specs.clone();
        let qsa_ratio = cfg.indexer_compress_ratio.max(1);
        let qsa_rem = pos_len % qsa_ratio;
        if qsa_rem > 0 {
            let from_ckpt = state_slot != kv_slot
                && kv_slot < state.qsa_ckpt_tail_len.len()
                && state.qsa_ckpt_tail_len[kv_slot] == pos_len;
            let tail_b = qsa_rem * self.qsa_raw_row_bytes();
            for (li, lt) in cfg.layer_types.iter().enumerate() {
                if matches!(lt, LayerType::FullAttention)
                    && state.qsa_keys.get(li).and_then(|o| o.as_ref()).is_some()
                {
                    end_specs.push((HostBlobItemKind::QsaTail { li, pos_len, rem: qsa_rem, from_ckpt }, tail_b));
                }
            }
        }
        let end_rec_chunks = Self::pack_host_blob_chunks(&end_specs, &mut slab_cursor);
        gather_ops.extend(self.host_blob_chunks_to_ops(state, kv_slot, state_slot, kv_stride, &end_rec_chunks, true)?);

        let mut ring_meta: Vec<(usize, Vec<HostBlobChunk>, u64)> = Vec::new();
        if !self.kv_sealkv && !ring_entries.is_empty() {
            let rbytes = self.estimate_ring_state_snap_bytes(state);
            for &(rlen, rslot) in ring_entries {
                if rlen == 0 || rlen >= pos_len || rslot >= state.state_slots {
                    continue;
                }
                let rchunks = Self::pack_host_blob_chunks(&rec_specs, &mut slab_cursor);
                gather_ops.extend(self.host_blob_chunks_to_ops(state, kv_slot, rslot, kv_stride, &rchunks, true)?);
                ring_meta.push((rlen, rchunks, rbytes));
            }
        }

        let slab_total = slab_cursor.max(4096);
        let mut slab = crate::moe_tier::slab::PinnedHostBuf::alloc(&self.dev, slab_total, true)?;
        {
            let mut stager = self.host_kv_stager()?.lock();
            stager.gather_to_host(&self.stream, &mut slab, &gather_ops)?;
        }
        let slab_arc = std::sync::Arc::new(slab);
        let ring_snaps: Vec<RingStateSnap> = ring_meta
            .into_iter()
            .map(|(rlen, rchunks, rbytes)| RingStateSnap {
                pos_len: rlen,
                gdn_conv: None,
                gdn_s: None,
                ple_conv: None,
                ple_ring: None,
                host: Some((std::sync::Arc::clone(&slab_arc), rchunks)),
                bytes: rbytes,
            })
            .collect();
        // Deterministic SPMD-lockstep accounting byte count (identical across uneven TP=3/6 ranks).
        let acct_bytes =
            self.estimate_prefix_snap_bytes_range(state, kv_slot, row_start, pos_len, ring_snaps.len());

        Ok(SlotPrefixSnap {
            row_start,
            pos_len,
            kv_k: Vec::new(),
            kv_v: Vec::new(),
            sealkv: Vec::new(),
            sealkv_seal_end: seal_end,
            qsa_pool: Vec::new(),
            qsa_pool_q8: Vec::new(),
            qsa_pool_sc: Vec::new(),
            qsa_tail: Vec::new(),
            gdn_conv: None,
            gdn_s: None,
            ple_conv: None,
            ple_ring: None,
            ring_snaps,
            host: Some(HostPrefixSnap {
                slab: slab_arc,
                pos_chunks,
                end_rec_chunks,
                sealkv_chunks,
            }),
            bytes: acct_bytes,
        })
    }

    /// Build `StageChunkOp`s to restore positional KV + QSA rows `[lo..hi)` from a Host-RAM snap.
    fn build_host_rows_ops<'a>(
        &self,
        state: &BatchGpuState,
        dst_kv_slot: usize,
        kv_stride: usize,
        snap: &'a SlotPrefixSnap,
        lo: usize,
        hi: usize,
    ) -> anyhow::Result<(&'a std::sync::Arc<crate::moe_tier::slab::PinnedHostBuf>, Vec<crate::host_kv_stage::StageChunkOp>)> {
        use crate::host_kv_stage::StageChunkOp;
        let hp = snap.host.as_ref().ok_or_else(|| anyhow::anyhow!("expected host snap"))?;
        let mut ops = Vec::new();
        for ch in &hp.pos_chunks {
            let ov_lo = lo.max(ch.r0);
            let ov_hi = hi.min(ch.r1);
            if ov_lo >= ov_hi {
                continue;
            }
            let (_chunk_b, spans) = self.host_pos_chunk_spans(
                state, dst_kv_slot, kv_stride, ch.r0, ch.r1, ov_lo, ov_hi,
            );
            ops.push(StageChunkOp {
                slab_off: ch.slab_off,
                slab_bytes: ch.slab_bytes,
                spans,
            });
        }
        Ok((&hp.slab, ops))
    }

    /// Zero-bubble double-buffered Host-RAM Tier-2 restore spanning `PFXPOOL2` ancestor row parts,
    /// end/ring recurrent GDN/PLE state, optional SealKV slabs, and carried multi-scale ring slots.
    ///
    /// - `overlap_on_scatter_stream == true` (`TP == 1` with active decode lanes): executes fully
    ///   off `self.stream` on `(copy_stream, scatter_stream)` so active decode lanes never stall!
    ///   Caller polls `host_restore_is_ready()` and calls `finish_host_prefix_restore(...)` when ready.
    /// - `overlap_on_scatter_stream == false`: scatters directly on `self.stream`; caller immediately
    ///   calls `finish_host_prefix_restore(...)` (no host wait).
    #[allow(clippy::too_many_arguments)]
    pub fn restore_host_prefix_plan(
        &self,
        state: &mut BatchGpuState,
        dst_kv_slot: usize,
        dst_state_slot: usize,
        kv_stride: usize,
        row_parts: &[(&SlotPrefixSnap, usize, usize)],
        target_snap: &SlotPrefixSnap,
        target_len: usize,
        ring_idx: Option<usize>,
        ring_restores: &[(usize, &RingStateSnap)],
        overlap_on_scatter_stream: bool,
    ) -> anyhow::Result<()> {
        let hp_target = target_snap
            .host
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("restore_host_prefix_plan: target is not Host-RAM backed"))?;
        self.clamp_kv_mirrors(state, dst_kv_slot, 0);
        if let Some(Some(fr)) = state.frontier_replay.get_mut(dst_kv_slot) {
            fr.valid_start = 0;
            fr.valid_end = 0;
        }

        let mut owned_batches: Vec<(&std::sync::Arc<crate::moe_tier::slab::PinnedHostBuf>, Vec<crate::host_kv_stage::StageChunkOp>)> = Vec::new();
        if self.kv_sealkv {
            let sops = self.host_blob_chunks_to_ops(
                state, dst_kv_slot, dst_state_slot, kv_stride, &hp_target.sealkv_chunks, false,
            )?;
            owned_batches.push((&hp_target.slab, sops));
        } else {
            for &(psnap, lo, hi) in row_parts {
                if lo < hi {
                    let (slab, ops) = self.build_host_rows_ops(state, dst_kv_slot, kv_stride, psnap, lo, hi)?;
                    if !ops.is_empty() {
                        owned_batches.push((slab, ops));
                    }
                }
            }
        }
        // Recurrent state at `target_len` (either end-of-snap or ring checkpoint `ring_idx`).
        if let Some(ri) = ring_idx {
            let rs = target_snap.ring_snaps.get(ri)
                .ok_or_else(|| anyhow::anyhow!("restore_host_prefix_plan: invalid ring_idx {ri}"))?;
            anyhow::ensure!(rs.pos_len == target_len, "ring_snap len {} != target_len {target_len}", rs.pos_len);
            let (rslab, rchunks) = rs.host.as_ref()
                .ok_or_else(|| anyhow::anyhow!("restore_host_prefix_plan: ring_snap not Host-RAM backed"))?;
            let rops = self.host_blob_chunks_to_ops(state, dst_kv_slot, dst_state_slot, kv_stride, rchunks, false)?;
            owned_batches.push((rslab, rops));
        } else {
            anyhow::ensure!(target_len == target_snap.pos_len, "full host restore requires target_len == pos_len");
            let rops = self.host_blob_chunks_to_ops(state, dst_kv_slot, dst_state_slot, kv_stride, &hp_target.end_rec_chunks, false)?;
            owned_batches.push((&hp_target.slab, rops));
        }
        // Carried multi-scale ring checkpoints into destination ring state slots.
        for &(dst_ring_slot, rs) in ring_restores {
            if !self.kv_pool_ensure_aux_gdn_slot(state, dst_ring_slot) {
                continue;
            }
            if let Some((rslab, rchunks)) = rs.host.as_ref() {
                let rops = self.host_blob_chunks_to_ops(state, dst_kv_slot, dst_ring_slot, kv_stride, rchunks, false)?;
                if !rops.is_empty() {
                    owned_batches.push((rslab, rops));
                }
            }
        }

        let refs: Vec<(&std::sync::Arc<crate::moe_tier::slab::PinnedHostBuf>, &[crate::host_kv_stage::StageChunkOp])> =
            owned_batches.iter().map(|(s, v)| (*s, v.as_slice())).collect();
        let mut stager = self.host_kv_stager()?.lock();
        stager.scatter_batches_from_host(&self.stream, &refs, overlap_on_scatter_stream)?;
        Ok(())
    }

    /// Non-blocking readiness poll for an overlapped Host-RAM restore on `scatter_stream`.
    pub fn host_restore_is_ready(&self) -> bool {
        let Some(st) = self.host_kv_stager_opt() else {
            return true;
        };
        st.lock().is_op_ready().unwrap_or(true)
    }

    /// Finalize a completed/ready Host-RAM restore on `self.stream` (orders `self.stream` after
    /// `scatter_stream` and applies SealKV rewind; pooled QSA blocks + partial tail are already
    /// restored directly by the scatter).
    pub fn finish_host_prefix_restore(
        &self,
        state: &mut BatchGpuState,
        dst_kv_slot: usize,
        _kv_stride: usize,
        target_len: usize,
        sealkv_seal_end: usize,
    ) -> anyhow::Result<()> {
        if let Some(st) = self.host_kv_stager_opt() {
            st.lock().wait_op_on_stream(self.stream.stream)?;
        }
        if self.kv_sealkv {
            self.sealkv_set_seal_end(state, dst_kv_slot, sealkv_seal_end);
            if sealkv_seal_end > target_len {
                self.sealkv_rewind_slot(state, dst_kv_slot, target_len);
            }
        }
        Ok(())
    }

    /// PFXPOOL2: Restore ONLY KV + pooled QSA blocks for rows `[lo..hi)` from `snap` into `dst_kv_slot` (non-SealKV).
    /// Used when reconstructing `[0..target_len)` along a `PrefixPool::row_parts` ancestor chain.
    pub fn restore_slot_prefix_snap_rows(
        &self,
        state: &BatchGpuState,
        dst_kv_slot: usize,
        kv_stride: usize,
        snap: &SlotPrefixSnap,
        lo: usize,
        hi: usize,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(!self.kv_sealkv, "restore_slot_prefix_snap_rows unsupported under SealKV");
        if lo == hi {
            return Ok(());
        }
        anyhow::ensure!(
            snap.row_start <= lo && lo < hi && hi <= snap.pos_len && hi <= kv_stride,
            "restore_slot_prefix_snap_rows: slice {lo}..{hi} outside snap {}..{} (stride {kv_stride})",
            snap.row_start, snap.pos_len
        );
        if snap.host.is_some() {
            let (slab, ops) = self.build_host_rows_ops(state, dst_kv_slot, kv_stride, snap, lo, hi)?;
            {
                let mut stager = self.host_kv_stager()?.lock();
                stager.scatter_from_host(&self.stream, slab, &ops, false)?;
                stager.wait_op_on_stream(self.stream.stream)?;
            }
            return Ok(());
        }
        let cfg = &self.cfg;
        let nkv = self.eff_num_kv_heads();
        let stream = self.stream.stream;
        let snap_rows = snap.pos_len - snap.row_start;
        let rel_lo = lo - snap.row_start;
        let copy_rows = hi - lo;
        let ratio = cfg.indexer_compress_ratio.max(1);
        let nblk_plane = kv_stride / ratio;
        let snap_b0 = snap.row_start / ratio;
        let lo_b = lo / ratio;
        let hi_b = hi / ratio;
        let copy_blk = hi_b.saturating_sub(lo_b);
        let rel_b0 = lo_b.saturating_sub(snap_b0);
        let (mut fa_idx, mut qsa_idx) = (0usize, 0usize);
        for (li, lt) in cfg.layer_types.iter().enumerate() {
            if matches!(lt, LayerType::FullAttention) {
                let kp = self.kv_k_elems_per_pos();
                let vp = self.kv_v_elems_per_pos();
                let kb = snap.kv_k[fa_idx].as_ref().ok_or_else(|| anyhow::anyhow!("missing kv_k slice"))?;
                let vb = snap.kv_v[fa_idx].as_ref().ok_or_else(|| anyhow::anyhow!("missing kv_v slice"))?;
                let kc_dst = *state.k_cache[li].as_ref().unwrap().device_ptr();
                let vc_dst = *state.v_cache[li].as_ref().unwrap().device_ptr();
                let k_src_stride_b = snap_rows * kp * 2;
                let v_src_stride_b = snap_rows * vp * 2;
                let k_src_off_b = rel_lo * kp * 2;
                let v_src_off_b = rel_lo * vp * 2;
                let k_copy_b = copy_rows * kp * 2;
                let v_copy_b = copy_rows * vp * 2;
                unsafe {
                    for h in 0..nkv {
                        let kd_off = (((dst_kv_slot * nkv + h) * kv_stride + lo) * kp * 2) as u64;
                        let vd_off = (((dst_kv_slot * nkv + h) * kv_stride + lo) * vp * 2) as u64;
                        cudarc::driver::result::memcpy_dtod_async(
                            kc_dst + kd_off, *kb.device_ptr() + (h * k_src_stride_b + k_src_off_b) as u64, k_copy_b, stream)?;
                        cudarc::driver::result::memcpy_dtod_async(
                            vc_dst + vd_off, *vb.device_ptr() + (h * v_src_stride_b + v_src_off_b) as u64, v_copy_b, stream)?;
                    }
                }
                fa_idx += 1;
                if state.qsa_keys.get(li).and_then(|o| o.as_ref()).is_some() {
                    if copy_blk > 0 {
                        let blk_b = self.qsa_pool_blk_bytes();
                        let q_copy_b = copy_blk * blk_b;
                        let q_src_off = (rel_b0 * blk_b) as u64;
                        let q_dst_off = ((dst_kv_slot * nblk_plane + lo_b) * blk_b) as u64;
                        match state.qsa_idx_dtype {
                            QsaIdxDtype::Bf16 => {
                                let pb = snap.qsa_pool[qsa_idx].as_ref().ok_or_else(|| anyhow::anyhow!("missing qsa_pool slice"))?;
                                let qp_dst = state.qsa_pool[li].as_ref().unwrap();
                                unsafe {
                                    cudarc::driver::result::memcpy_dtod_async(
                                        *qp_dst.device_ptr() + q_dst_off, *pb.device_ptr() + q_src_off, q_copy_b, stream)?;
                                }
                            }
                            QsaIdxDtype::Q8 => {
                                let pb = snap.qsa_pool_q8[qsa_idx].as_ref().ok_or_else(|| anyhow::anyhow!("missing qsa_pool_q8 slice"))?;
                                let sb = snap.qsa_pool_sc[qsa_idx].as_ref().ok_or_else(|| anyhow::anyhow!("missing qsa_pool_sc slice"))?;
                                let qp_dst = state.qsa_pool_q8[li].as_ref().unwrap();
                                let sc_dst = state.qsa_pool_sc[li].as_ref().unwrap();
                                let sc_copy_b = copy_blk * 4;
                                let sc_src_off = (rel_b0 * 4) as u64;
                                let sc_dst_off = ((dst_kv_slot * nblk_plane + lo_b) * 4) as u64;
                                unsafe {
                                    cudarc::driver::result::memcpy_dtod_async(
                                        *qp_dst.device_ptr() + q_dst_off, *pb.device_ptr() + q_src_off, q_copy_b, stream)?;
                                    cudarc::driver::result::memcpy_dtod_async(
                                        *sc_dst.device_ptr() + sc_dst_off, *sb.device_ptr() + sc_src_off, sc_copy_b, stream)?;
                                }
                            }
                        }
                    }
                    qsa_idx += 1;
                }
            }
        }
        Ok(())
    }

    /// PFXPOOL2: Restore SealKV slabs (if SealKV) plus GDN/PLE recurrent state at `target_len`
    /// (`ring_idx == None` -> end-of-snap state, `Some(ri)` -> `ring_snaps[ri]`). For non-SealKV,
    /// KV + QSA rows `[0..target_len)` are restored via [`restore_slot_prefix_snap_rows`].
    #[allow(clippy::too_many_arguments)]
    pub fn restore_slot_prefix_snap_recurrent(
        &self,
        state: &mut BatchGpuState,
        dst_kv_slot: usize,
        dst_state_slot: usize,
        kv_stride: usize,
        snap: &SlotPrefixSnap,
        target_len: usize,
        ring_idx: Option<usize>,
    ) -> anyhow::Result<()> {
        let full_len = snap.pos_len;
        let pos_len = target_len;
        anyhow::ensure!(pos_len > 0 && pos_len <= full_len && pos_len <= kv_stride,
            "restore_slot_prefix_snap_recurrent: target_len {pos_len} out of 1..={full_len} (kv_stride {kv_stride})");
        if snap.host.is_some() {
            self.restore_host_prefix_plan(
                state, dst_kv_slot, dst_state_slot, kv_stride, &[], snap, pos_len, ring_idx, &[], false,
            )?;
            if self.kv_sealkv {
                self.finish_host_prefix_restore(state, dst_kv_slot, kv_stride, pos_len, snap.sealkv_seal_end)?;
            } else if let Some(st) = self.host_kv_stager_opt() {
                st.lock().wait_op_on_stream(self.stream.stream)?;
            }
            return Ok(());
        }
        let (src_gdn_conv, src_gdn_s, src_ple_conv, src_ple_ring) = if let Some(ri) = ring_idx {
            anyhow::ensure!(!self.kv_sealkv, "restore_slot_prefix_snap_recurrent: partial ring restore unsupported under SealKV");
            let rs = snap.ring_snaps.get(ri).ok_or_else(|| anyhow::anyhow!("invalid ring_idx {ri}"))?;
            anyhow::ensure!(rs.pos_len == pos_len, "ring_snap len {} != target_len {pos_len}", rs.pos_len);
            (&rs.gdn_conv, &rs.gdn_s, &rs.ple_conv, &rs.ple_ring)
        } else {
            anyhow::ensure!(pos_len == full_len, "full restore requires target_len == snap.pos_len");
            (&snap.gdn_conv, &snap.gdn_s, &snap.ple_conv, &snap.ple_ring)
        };
        self.clamp_kv_mirrors(state, dst_kv_slot, 0);
        if let Some(Some(fr)) = state.frontier_replay.get_mut(dst_kv_slot) {
            fr.valid_start = 0;
            fr.valid_end = 0;
        }
        let cfg = &self.cfg;
        let nkv = self.eff_num_kv_heads();
        let hd = cfg.head_dim;
        let stream = self.stream.stream;
        let conv_elems = self.eff_conv_dim() * cfg.conv_kernel;
        let (mut fa_idx, mut qsa_idx, mut gdn_idx) = (0usize, 0usize, 0usize);
        let mut s_snap_off = 0u64;

        for (li, lt) in cfg.layer_types.iter().enumerate() {
            match lt {
                LayerType::FullAttention => {
                    if self.kv_sealkv {
                        let sl = state.sealkv_layers[li].as_ref().expect("sealkv layer");
                        let s_snap = &snap.sealkv[fa_idx];
                        let nsub = hd / 128;
                        let sink_b = nkv * SEALKV_SINK_CAP * hd * 2;
                        let tail_b = nkv * SEALKV_TAIL_CAP * hd * 2;
                        unsafe {
                            cudarc::driver::result::memcpy_dtod_async(
                                *sl.k_sink.device_ptr() + (dst_kv_slot * sink_b) as u64, *s_snap.k_sink.device_ptr(), sink_b, stream)?;
                            cudarc::driver::result::memcpy_dtod_async(
                                *sl.v_sink.device_ptr() + (dst_kv_slot * sink_b) as u64, *s_snap.v_sink.device_ptr(), sink_b, stream)?;
                            cudarc::driver::result::memcpy_dtod_async(
                                *sl.k_tail.device_ptr() + (dst_kv_slot * tail_b) as u64, *s_snap.k_tail.device_ptr(), tail_b, stream)?;
                            cudarc::driver::result::memcpy_dtod_async(
                                *sl.v_tail.device_ptr() + (dst_kv_slot * tail_b) as u64, *s_snap.v_tail.device_ptr(), tail_b, stream)?;
                            if s_snap.nblk > 0 {
                                let head_stride_b = sl.max_blocks * nsub * sl.blk_bytes;
                                let copy_b = s_snap.nblk * nsub * sl.blk_bytes;
                                for h in 0..nkv {
                                    let dst = *sl.sealed_buf.device_ptr() + ((dst_kv_slot * nkv + h) * head_stride_b) as u64;
                                    let src = *s_snap.sealed_buf.device_ptr() + (h * copy_b) as u64;
                                    cudarc::driver::result::memcpy_dtod_async(dst, src, copy_b, stream)?;
                                }
                            }
                        }
                        if state.qsa_keys.get(li).and_then(|o| o.as_ref()).is_some() {
                            let ratio = cfg.indexer_compress_ratio.max(1);
                            let nblk_plane = kv_stride / ratio;
                            let nblk = pos_len / ratio;
                            if nblk > 0 {
                                let blk_b = self.qsa_pool_blk_bytes();
                                let q_copy_b = nblk * blk_b;
                                let q_off = (dst_kv_slot * nblk_plane * blk_b) as u64;
                                match state.qsa_idx_dtype {
                                    QsaIdxDtype::Bf16 => {
                                        let pb = snap.qsa_pool[qsa_idx].as_ref().ok_or_else(|| anyhow::anyhow!("missing sealkv qsa_pool"))?;
                                        let qp_dst = state.qsa_pool[li].as_ref().unwrap();
                                        unsafe {
                                            cudarc::driver::result::memcpy_dtod_async(
                                                *qp_dst.device_ptr() + q_off, *pb.device_ptr(), q_copy_b, stream)?;
                                        }
                                    }
                                    QsaIdxDtype::Q8 => {
                                        let pb = snap.qsa_pool_q8[qsa_idx].as_ref().ok_or_else(|| anyhow::anyhow!("missing sealkv qsa_pool_q8"))?;
                                        let sb = snap.qsa_pool_sc[qsa_idx].as_ref().ok_or_else(|| anyhow::anyhow!("missing sealkv qsa_pool_sc"))?;
                                        let qp_dst = state.qsa_pool_q8[li].as_ref().unwrap();
                                        let sc_dst = state.qsa_pool_sc[li].as_ref().unwrap();
                                        unsafe {
                                            cudarc::driver::result::memcpy_dtod_async(
                                                *qp_dst.device_ptr() + q_off, *pb.device_ptr(), q_copy_b, stream)?;
                                            cudarc::driver::result::memcpy_dtod_async(
                                                *sc_dst.device_ptr() + (dst_kv_slot * nblk_plane * 4) as u64, *sb.device_ptr(), nblk * 4, stream)?;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if let Some(qk_dst) = state.qsa_keys.get(li).and_then(|o| o.as_ref()) {
                        let ratio = cfg.indexer_compress_ratio.max(1);
                        let rem = pos_len % ratio;
                        if ring_idx.is_none() && rem > 0 {
                            if let Some(tb) = snap.qsa_tail.get(qsa_idx).and_then(|o| o.as_ref()) {
                                let row_b = self.qsa_raw_row_bytes();
                                let start_rcol = (pos_len - rem) & (QSA_RAW_RING - 1);
                                let dst_off = ((dst_kv_slot * QSA_RAW_RING + start_rcol) * row_b) as u64;
                                unsafe {
                                    cudarc::driver::result::memcpy_dtod_async(
                                        *qk_dst.device_ptr() + dst_off, *tb.device_ptr(), rem * row_b, stream)?;
                                }
                            }
                        }
                        qsa_idx += 1;
                    }
                    fa_idx += 1;
                }
                LayerType::LinearAttention => {
                    let cb = conv_elems * 4;
                    let sb = self.gdn_s_slot_bytes(li);
                    let cs_dst = *state.conv_state[li].as_ref().unwrap().device_ptr() + (dst_state_slot * cb) as u64;
                    let ss_dst = *state.s_state[li].as_ref().unwrap().device_ptr() + (dst_state_slot * sb) as u64;
                    unsafe {
                        cudarc::driver::result::memcpy_dtod_async(
                            cs_dst, *src_gdn_conv.as_ref().unwrap().device_ptr() + (gdn_idx * cb) as u64, cb, stream)?;
                        cudarc::driver::result::memcpy_dtod_async(
                            ss_dst, *src_gdn_s.as_ref().unwrap().device_ptr() + s_snap_off, sb, stream)?;
                    }
                    gdn_idx += 1;
                    s_snap_off += sb as u64;
                }
            }
        }
        if let (Some(pcs), Some(pring), Some(pc), Some(pr)) =
            (&state.ple_conv_state, &state.ple_ring, src_ple_conv, src_ple_ring)
        {
            let sf = cfg.ple_conv_state_len() * cfg.resid_width();
            let ri = cfg.ple_ngram_size - 1;
            unsafe {
                cudarc::driver::result::memcpy_dtod_async(
                    *pcs.device_ptr() + (dst_state_slot * sf * 4) as u64, *pc.device_ptr(), sf * 4, stream)?;
                cudarc::driver::result::memcpy_dtod_async(
                    *pring.device_ptr() + (dst_state_slot * ri * 4) as u64, *pr.device_ptr(), ri * 4, stream)?;
            }
        }
        if self.kv_sealkv {
            self.sealkv_set_seal_end(state, dst_kv_slot, snap.sealkv_seal_end);
            if snap.sealkv_seal_end > pos_len {
                self.sealkv_rewind_slot(state, dst_kv_slot, pos_len);
            }
        }
        Ok(())
    }

    /// Wave 4C: Restore an archived `PrefixPool` snapshot onto `(dst_kv_slot, dst_state_slot)`.
    /// Stream-ordered async D2D on `self.stream` (no extra host sync needed before suffix prefill).
    pub fn restore_slot_prefix_snap(
        &self,
        state: &mut BatchGpuState,
        dst_kv_slot: usize,
        dst_state_slot: usize,
        kv_stride: usize,
        snap: &SlotPrefixSnap,
    ) -> anyhow::Result<()> {
        self.restore_slot_prefix_snap_at(state, dst_kv_slot, dst_state_slot, kv_stride, snap, snap.pos_len, None)
    }

    /// Phase P3: Restore either the full snapshot (`ring_idx == None`, `target_len == snap.pos_len`)
    /// or an archived multi-scale ring checkpoint (`ring_idx == Some(ri)`, `target_len <= snap.pos_len`),
    /// copying only `[0..target_len)` of KV + QSA keys and restoring that ring entry's GDN/PLE state.
    #[allow(clippy::too_many_arguments)]
    pub fn restore_slot_prefix_snap_at(
        &self,
        state: &mut BatchGpuState,
        dst_kv_slot: usize,
        dst_state_slot: usize,
        kv_stride: usize,
        snap: &SlotPrefixSnap,
        target_len: usize,
        ring_idx: Option<usize>,
    ) -> anyhow::Result<()> {
        if !self.kv_sealkv {
            self.restore_slot_prefix_snap_rows(state, dst_kv_slot, kv_stride, snap, 0, target_len)?;
        }
        self.restore_slot_prefix_snap_recurrent(state, dst_kv_slot, dst_state_slot, kv_stride, snap, target_len, ring_idx)
    }

    /// Phase P3: Restore a single `RingStateSnap` into a target GPU GDN/PLE ring state slot.
    pub fn restore_ring_state_snap_into(
        &self,
        state: &BatchGpuState,
        dst_state_slot: usize,
        rs: &RingStateSnap,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(dst_state_slot < state.state_slots, "restore_ring_state_snap_into: slot {dst_state_slot} oob");
        anyhow::ensure!(
            self.kv_pool_ensure_aux_gdn_slot(state, dst_state_slot),
            "restore_ring_state_snap_into: insufficient kv-pool pages for GdnS slot {dst_state_slot}"
        );
        if let Some((rslab, rchunks)) = rs.host.as_ref() {
            let rops = self.host_blob_chunks_to_ops(state, 0, dst_state_slot, 0, rchunks, false)?;
            let mut stager = self.host_kv_stager()?.lock();
            stager.scatter_from_host(&self.stream, rslab, &rops, false)?;
            stager.wait_op_on_stream(self.stream.stream)?;
            return Ok(());
        }
        let cfg = &self.cfg;
        let stream = self.stream.stream;
        let conv_elems = self.eff_conv_dim() * cfg.conv_kernel;
        let (mut gdn_idx, mut s_off) = (0usize, 0u64);
        for (li, lt) in cfg.layer_types.iter().enumerate() {
            if matches!(lt, LayerType::LinearAttention) {
                let cb = conv_elems * 4;
                let sb = self.gdn_s_slot_bytes(li);
                let cs_dst = *state.conv_state[li].as_ref().unwrap().device_ptr() + (dst_state_slot * cb) as u64;
                let ss_dst = *state.s_state[li].as_ref().unwrap().device_ptr() + (dst_state_slot * sb) as u64;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(
                        cs_dst, *rs.gdn_conv.as_ref().unwrap().device_ptr() + (gdn_idx * cb) as u64, cb, stream)?;
                    cudarc::driver::result::memcpy_dtod_async(
                        ss_dst, *rs.gdn_s.as_ref().unwrap().device_ptr() + s_off, sb, stream)?;
                }
                gdn_idx += 1;
                s_off += sb as u64;
            }
        }
        if let (Some(pcs), Some(pring), Some(pc), Some(pr)) =
            (&state.ple_conv_state, &state.ple_ring, &rs.ple_conv, &rs.ple_ring)
        {
            let sf = cfg.ple_conv_state_len() * cfg.resid_width();
            let ri = cfg.ple_ngram_size - 1;
            unsafe {
                cudarc::driver::result::memcpy_dtod_async(
                    *pcs.device_ptr() + (dst_state_slot * sf * 4) as u64, *pc.device_ptr(), sf * 4, stream)?;
                cudarc::driver::result::memcpy_dtod_async(
                    *pring.device_ptr() + (dst_state_slot * ri * 4) as u64, *pr.device_ptr(), ri * 4, stream)?;
            }
        }
        Ok(())
    }

    /// Phase P3: Direct slot-to-slot D2D copy of positions `0..pos_len` KV + QSA caches (async on
    /// `self.stream`). Used for zero-pool-overhead Copy-On-Short-Hit slot preservation when a short
    /// query matches a ring anchor inside a much longer live slot (e.g. copying 2K toks = 10 MB in
    /// < 0.1 ms so a 209K live slot stays completely intact in VRAM).
    pub fn copy_prefix_slot_range(
        &self,
        state: &mut BatchGpuState,
        src_kv_slot: usize,
        dst_kv_slot: usize,
        kv_stride: usize,
        pos_len: usize,
    ) -> anyhow::Result<()> {
        if src_kv_slot == dst_kv_slot || pos_len == 0 {
            return Ok(());
        }
        anyhow::ensure!(pos_len <= kv_stride, "copy_prefix_slot_range: pos_len {pos_len} > kv_stride {kv_stride}");
        let cfg = &self.cfg;
        let nkv = self.eff_num_kv_heads();
        let hd = cfg.head_dim;
        let stream = self.stream.stream;
        let src_seal_end = if self.kv_sealkv {
            state.sealkv_seal_end_host.get(src_kv_slot).copied().unwrap_or(0)
        } else {
            0
        };
        let seal_end = src_seal_end.min(pos_len);
        for (li, lt) in cfg.layer_types.iter().enumerate() {
            if !matches!(lt, LayerType::FullAttention) {
                continue;
            }
            if self.kv_sealkv {
                let sl = state.sealkv_layers[li].as_ref().expect("sealkv layer");
                let nsub = hd / 128;
                let sink_b = nkv * SEALKV_SINK_CAP * hd * 2;
                let tail_b = nkv * SEALKV_TAIL_CAP * hd * 2;
                // Ceil: include the partial block containing pos_len so the
                // rewind below can restore its remainder into the tail ring.
                let nblk = seal_end.saturating_sub(SEALKV_SINK_CAP).div_ceil(16);
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(
                        *sl.k_sink.device_ptr() + (dst_kv_slot * sink_b) as u64,
                        *sl.k_sink.device_ptr() + (src_kv_slot * sink_b) as u64, sink_b, stream)?;
                    cudarc::driver::result::memcpy_dtod_async(
                        *sl.v_sink.device_ptr() + (dst_kv_slot * sink_b) as u64,
                        *sl.v_sink.device_ptr() + (src_kv_slot * sink_b) as u64, sink_b, stream)?;
                    cudarc::driver::result::memcpy_dtod_async(
                        *sl.k_tail.device_ptr() + (dst_kv_slot * tail_b) as u64,
                        *sl.k_tail.device_ptr() + (src_kv_slot * tail_b) as u64, tail_b, stream)?;
                    cudarc::driver::result::memcpy_dtod_async(
                        *sl.v_tail.device_ptr() + (dst_kv_slot * tail_b) as u64,
                        *sl.v_tail.device_ptr() + (src_kv_slot * tail_b) as u64, tail_b, stream)?;
                    if nblk > 0 {
                        let head_stride_b = sl.max_blocks * nsub * sl.blk_bytes;
                        let copy_b = nblk * nsub * sl.blk_bytes;
                        for h in 0..nkv {
                            let dst = *sl.sealed_buf.device_ptr() + ((dst_kv_slot * nkv + h) * head_stride_b) as u64;
                            let src = *sl.sealed_buf.device_ptr() + ((src_kv_slot * nkv + h) * head_stride_b) as u64;
                            cudarc::driver::result::memcpy_dtod_async(dst, src, copy_b, stream)?;
                        }
                    }
                }
            } else {
                let kp = self.kv_k_elems_per_pos();
                let vp = self.kv_v_elems_per_pos();
                let kc = *state.k_cache[li].as_ref().unwrap().device_ptr();
                let vc = *state.v_cache[li].as_ref().unwrap().device_ptr();
                let k_copy_b = pos_len * kp * 2;
                let v_copy_b = pos_len * vp * 2;
                unsafe {
                    for h in 0..nkv {
                        let k_dst = kc + ((dst_kv_slot * nkv + h) * kv_stride * kp * 2) as u64;
                        let k_src = kc + ((src_kv_slot * nkv + h) * kv_stride * kp * 2) as u64;
                        let v_dst = vc + ((dst_kv_slot * nkv + h) * kv_stride * vp * 2) as u64;
                        let v_src = vc + ((src_kv_slot * nkv + h) * kv_stride * vp * 2) as u64;
                        cudarc::driver::result::memcpy_dtod_async(k_dst, k_src, k_copy_b, stream)?;
                        cudarc::driver::result::memcpy_dtod_async(v_dst, v_src, v_copy_b, stream)?;
                    }
                }
            }
            if let Some(qk) = state.qsa_keys.get(li).and_then(|o| o.as_ref()) {
                let ratio = cfg.indexer_compress_ratio.max(1);
                let nblk_plane = kv_stride / ratio;
                let nblk = pos_len / ratio;
                if nblk > 0 {
                    let blk_b = self.qsa_pool_blk_bytes();
                    let q_copy_b = nblk * blk_b;
                    match state.qsa_idx_dtype {
                        QsaIdxDtype::Bf16 => {
                            let qp = state.qsa_pool[li].as_ref().unwrap();
                            let q_dst = *qp.device_ptr() + (dst_kv_slot * nblk_plane * blk_b) as u64;
                            let q_src = *qp.device_ptr() + (src_kv_slot * nblk_plane * blk_b) as u64;
                            unsafe {
                                cudarc::driver::result::memcpy_dtod_async(q_dst, q_src, q_copy_b, stream)?;
                            }
                        }
                        QsaIdxDtype::Q8 => {
                            let qp = state.qsa_pool_q8[li].as_ref().unwrap();
                            let sc = state.qsa_pool_sc[li].as_ref().unwrap();
                            let q_dst = *qp.device_ptr() + (dst_kv_slot * nblk_plane * blk_b) as u64;
                            let q_src = *qp.device_ptr() + (src_kv_slot * nblk_plane * blk_b) as u64;
                            let s_dst = *sc.device_ptr() + (dst_kv_slot * nblk_plane * 4) as u64;
                            let s_src = *sc.device_ptr() + (src_kv_slot * nblk_plane * 4) as u64;
                            unsafe {
                                cudarc::driver::result::memcpy_dtod_async(q_dst, q_src, q_copy_b, stream)?;
                                cudarc::driver::result::memcpy_dtod_async(s_dst, s_src, nblk * 4, stream)?;
                            }
                        }
                    }
                }
                let rem = pos_len % ratio;
                if rem > 0 {
                    let row_b = self.qsa_raw_row_bytes();
                    let start_rcol = (pos_len - rem) & (QSA_RAW_RING - 1);
                    let use_ckpt = src_kv_slot < state.qsa_ckpt_tail_len.len()
                        && state.qsa_ckpt_tail_len[src_kv_slot] == pos_len;
                    let src_ptr = if use_ckpt {
                        let ct = state.qsa_ckpt_tail[li].as_ref().unwrap();
                        *ct.device_ptr() + (src_kv_slot * QSA_CKPT_TAIL_CAP * row_b) as u64
                    } else {
                        *qk.device_ptr() + ((src_kv_slot * QSA_RAW_RING + start_rcol) * row_b) as u64
                    };
                    let dst_ptr = *qk.device_ptr() + ((dst_kv_slot * QSA_RAW_RING + start_rcol) * row_b) as u64;
                    unsafe {
                        cudarc::driver::result::memcpy_dtod_async(dst_ptr, src_ptr, rem * row_b, stream)?;
                    }
                }
            }
        }
        if self.kv_sealkv {
            // The sealed prefix stops at pos_len; the destination's own suffix prefill
            // overwrites the copied tail. A frontier past pos_len rewinds to the
            // aligned boundary below it.
            if src_seal_end > pos_len {
                self.sealkv_set_seal_end(state, dst_kv_slot, src_seal_end);
                self.sealkv_rewind_slot(state, dst_kv_slot, pos_len);
            } else {
                self.sealkv_set_seal_end(state, dst_kv_slot, seal_end);
            }
        }
        // Invalidate destination slot's stale BF16 kv_mirror and frontier_replay ring so
        // an evicted conversation's K/V or GDN replay inputs can never leak into `dst_kv_slot`.
        self.clamp_kv_mirrors(state, dst_kv_slot, 0);
        self.frontier_clamp(state, dst_kv_slot, 0);
        Ok(())
    }

    // =========================================================================
    // Milestone 4 (Item #7): FrontierReplay (`--frontier-replay auto|on|off`)
    // =========================================================================

    /// Parse `--frontier-replay auto|on|off`.
    /// - `off`: disabled.
    /// - `on`: enabled whenever `--prefix-cache on` is active.
    /// - `auto` (default): enabled whenever `--prefix-cache on` is active and there is headroom
    ///   (on `TP > 1`, always enabled deterministically; on `TP == 1`, enabled when >= 10 GiB
    ///   available memory remains after KV/state allocation).
    pub fn frontier_replay_mode() -> &'static str {
        static MODE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        MODE.get_or_init(|| {
            crate::opts::var(crate::opt!("frontier-replay"))
                .unwrap_or_else(|_| "auto".to_string())
                .to_ascii_lowercase()
        }).as_str()
    }

    /// Enable lazy `FrontierReplay` rings on `state` (called by `BatchScheduler::with_df2` when
    /// `prefix_cache` is true). Deterministic across TP ranks.
    pub fn enable_frontier_replay(&self, state: &mut BatchGpuState, max_slots: usize) {
        let has_gdn = self.cfg.layer_types.iter().any(|lt| matches!(lt, LayerType::LinearAttention));
        if !has_gdn || max_slots == 0 {
            state.frontier_replay_slots = 0;
            return;
        }
        let mode = Self::frontier_replay_mode();
        if mode == "off" || mode == "0" || mode == "false" {
            state.frontier_replay_slots = 0;
            return;
        }
        let forced = mode == "on" || mode == "1" || mode == "true";
        let slots = if self.tp_world() > 1 {
            max_slots.min(state.kv_slots)
        } else if forced {
            max_slots.min(state.kv_slots)
        } else {
            let avail_gb = crate::memwatch::device_available_bytes()
                .map(|b| b as f64 / (1024.0 * 1024.0 * 1024.0))
                .unwrap_or(16.0);
            if avail_gb < 10.0 {
                eprintln!("[frontier-replay] auto-off: only {avail_gb:.1} GiB available (< 10 GiB); use --frontier-replay on to force");
                0
            } else if avail_gb >= 16.0 {
                max_slots.min(state.kv_slots)
            } else {
                max_slots.min(4).min(state.kv_slots)
            }
        };
        state.frontier_replay_slots = slots;
        if slots > 0 {
            let n_gdn = self.cfg.layer_types.iter().filter(|lt| matches!(lt, LayerType::LinearAttention)).count();
            let per_slot_mb = (n_gdn * FRONTIER_REPLAY_CAP * (self.eff_conv_dim() + 2 * self.eff_lin_v_heads()) * 2
                + if self.cfg.is_q4() && self.cfg.ple_layer.is_some() {
                    FRONTIER_REPLAY_CAP * self.cfg.resid_width() * 2
                } else { 0 }) as f64 / (1024.0 * 1024.0);
            eprintln!("[frontier-replay] ON (mode={mode}, up to {slots} lazy slot(s), cap={FRONTIER_REPLAY_CAP} toks, {per_slot_mb:.0} MiB/slot)");
        }
    }

    /// Lazily allocate the per-slot 512-token circular recording ring before a prefill window.
    pub(crate) fn frontier_replay_ensure_slot(&self, state: &mut BatchGpuState, slot: usize) {
        if slot >= state.frontier_replay_slots || slot >= state.frontier_replay.len() {
            return;
        }
        if state.frontier_replay[slot].is_some() {
            return;
        }
        let conv_dim = self.eff_conv_dim();
        let lin_nh = self.eff_lin_v_heads();
        let mut gdn_qkv = Vec::with_capacity(self.cfg.layer_types.len());
        let mut gdn_b = Vec::with_capacity(self.cfg.layer_types.len());
        let mut gdn_a = Vec::with_capacity(self.cfg.layer_types.len());
        for lt in &self.cfg.layer_types {
            match lt {
                LayerType::LinearAttention => {
                    let Ok(q) = self.dev.alloc_zeros::<half::bf16>(FRONTIER_REPLAY_CAP * conv_dim) else { return; };
                    let Ok(b) = self.dev.alloc_zeros::<half::bf16>(FRONTIER_REPLAY_CAP * lin_nh) else { return; };
                    let Ok(a) = self.dev.alloc_zeros::<half::bf16>(FRONTIER_REPLAY_CAP * lin_nh) else { return; };
                    gdn_qkv.push(Some(q));
                    gdn_b.push(Some(b));
                    gdn_a.push(Some(a));
                }
                LayerType::FullAttention => {
                    gdn_qkv.push(None);
                    gdn_b.push(None);
                    gdn_a.push(None);
                }
            }
        }
        let ple_gvn = if self.cfg.is_q4() && self.cfg.ple_layer.is_some() {
            match self.dev.alloc_zeros::<half::bf16>(FRONTIER_REPLAY_CAP * self.cfg.resid_width()) {
                Ok(buf) => Some(buf),
                Err(_) => return,
            }
        } else {
            None
        };
        state.frontier_replay[slot] = Some(FrontierReplaySlot {
            valid_start: 0,
            valid_end: 0,
            gdn_qkv,
            gdn_b,
            gdn_a,
            ple_gvn,
        });
    }

    /// Helper: copy the last `min(n, FRONTIER_REPLAY_CAP)` rows from `src_ptr` (row pitch
    /// `src_pitch_bytes`, active width `row_bytes`) into circular ring `ring_ptr` at positions
    /// `[(pos_start + skip) % CAP ..]`, stream-ordered on `self.stream`.
    fn frontier_ring_write_async(
        &self,
        ring_ptr: u64,
        src_ptr: u64,
        row_bytes: usize,
        src_pitch_bytes: usize,
        pos_start: usize,
        n: usize,
    ) {
        if n == 0 || row_bytes == 0 { return; }
        let keep = n.min(FRONTIER_REPLAY_CAP);
        let skip = n - keep;
        let p0 = pos_start + skip;
        let r0 = p0 % FRONTIER_REPLAY_CAP;
        let first = keep.min(FRONTIER_REPLAY_CAP - r0);
        let second = keep - first;
        let stream = self.stream.stream;
        let copy_seg = |dst: u64, src: u64, rows: usize| {
            if rows == 0 { return; }
            unsafe {
                if src_pitch_bytes == row_bytes {
                    cudarc::driver::result::memcpy_dtod_async(dst, src, rows * row_bytes, stream)
                        .expect("frontier ring dtod");
                } else {
                    let cp = cudarc::driver::sys::CUDA_MEMCPY2D_st {
                        srcXInBytes: 0,
                        srcY: 0,
                        srcMemoryType: cudarc::driver::sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                        srcHost: std::ptr::null(),
                        srcDevice: src as cudarc::driver::sys::CUdeviceptr,
                        srcArray: std::ptr::null_mut(),
                        srcPitch: src_pitch_bytes,
                        dstXInBytes: 0,
                        dstY: 0,
                        dstMemoryType: cudarc::driver::sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                        dstHost: std::ptr::null_mut(),
                        dstDevice: dst as cudarc::driver::sys::CUdeviceptr,
                        dstArray: std::ptr::null_mut(),
                        dstPitch: row_bytes,
                        WidthInBytes: row_bytes,
                        Height: rows,
                    };
                    let rc = cudarc::driver::sys::cuMemcpy2DAsync_v2(&cp, stream);
                    assert_eq!(rc, cudarc::driver::sys::CUresult::CUDA_SUCCESS, "frontier ring 2D copy failed: {rc:?}");
                }
            }
        };
        copy_seg(
            ring_ptr + (r0 * row_bytes) as u64,
            src_ptr + (skip * src_pitch_bytes) as u64,
            first,
        );
        if second > 0 {
            copy_seg(
                ring_ptr,
                src_ptr + ((skip + first) * src_pitch_bytes) as u64,
                second,
            );
        }
    }

    /// Helper: gather `m = target - reuse` contiguous rows (`1 <= m <= FRONTIER_REPLAY_CAP`) out
    /// of circular ring `ring_ptr` into contiguous device buffer `dst_ptr`, stream-ordered.
    fn frontier_ring_gather_async(
        &self,
        dst_ptr: u64,
        ring_ptr: u64,
        row_bytes: usize,
        reuse: usize,
        m: usize,
    ) {
        debug_assert!(m > 0 && m <= FRONTIER_REPLAY_CAP);
        let r0 = reuse % FRONTIER_REPLAY_CAP;
        let first = m.min(FRONTIER_REPLAY_CAP - r0);
        let second = m - first;
        let stream = self.stream.stream;
        unsafe {
            cudarc::driver::result::memcpy_dtod_async(
                dst_ptr,
                ring_ptr + (r0 * row_bytes) as u64,
                first * row_bytes,
                stream,
            ).expect("frontier gather seg0");
            if second > 0 {
                cudarc::driver::result::memcpy_dtod_async(
                    dst_ptr + (first * row_bytes) as u64,
                    ring_ptr,
                    second * row_bytes,
                    stream,
                ).expect("frontier gather seg1");
            }
        }
    }

    /// Record pre-conv GDN inputs `(qkv, b, a)` for layer `li` during prefill window `[pos_start .. pos_start + n)`.
    pub(crate) fn frontier_record_gdn(
        &self,
        state: &BatchGpuState,
        slot: usize,
        li: usize,
        pos_start: usize,
        n: usize,
        qkv_ptr: u64,
        qkv_stride: usize,
        b_ptr: u64,
        a_ptr: u64,
        ba_stride: usize,
    ) {
        let Some(Some(fr)) = state.frontier_replay.get(slot) else { return; };
        let (Some(rq), Some(rb), Some(ra)) = (&fr.gdn_qkv[li], &fr.gdn_b[li], &fr.gdn_a[li]) else { return; };
        let conv_bytes = self.eff_conv_dim() * 2;
        let qkv_pitch = qkv_stride * 2;
        let ba_bytes = self.eff_lin_v_heads() * 2;
        let ba_pitch = ba_stride * 2;
        self.frontier_ring_write_async(*rq.device_ptr() as u64, qkv_ptr, conv_bytes, qkv_pitch, pos_start, n);
        self.frontier_ring_write_async(*rb.device_ptr() as u64, b_ptr, ba_bytes, ba_pitch, pos_start, n);
        self.frontier_ring_write_async(*ra.device_ptr() as u64, a_ptr, ba_bytes, ba_pitch, pos_start, n);
    }

    /// Record Qwen4 PLE `gvn` rows during prefill window `[pos_start .. pos_start + n)`.
    pub(crate) fn frontier_record_ple(
        &self,
        state: &BatchGpuState,
        slot: usize,
        pos_start: usize,
        n: usize,
        gvn_ptr: u64,
    ) {
        let Some(Some(fr)) = state.frontier_replay.get(slot) else { return; };
        let Some(rg) = &fr.ple_gvn else { return; };
        let row_bytes = self.cfg.resid_width() * 2;
        self.frontier_ring_write_async(*rg.device_ptr() as u64, gvn_ptr, row_bytes, row_bytes, pos_start, n);
    }

    /// Commit `[pos_start .. pos_start + n)` into `state.frontier_replay[slot]`'s valid range once
    /// all layers of a prefill window have recorded their inputs.
    pub(crate) fn frontier_commit_window(&self, state: &mut BatchGpuState, slot: usize, pos_start: usize, n: usize) {
        if n == 0 { return; }
        let Some(Some(fr)) = state.frontier_replay.get_mut(slot) else { return; };
        let new_end = pos_start + n;
        if fr.valid_end == pos_start && fr.valid_end > fr.valid_start {
            fr.valid_end = new_end;
            fr.valid_start = fr.valid_start.max(new_end.saturating_sub(FRONTIER_REPLAY_CAP));
        } else {
            fr.valid_end = new_end;
            fr.valid_start = pos_start.max(new_end.saturating_sub(FRONTIER_REPLAY_CAP));
        }
    }

    /// Clamp `state.frontier_replay[slot]` to a prefix hit's `reuse` boundary so subsequent prefill
    /// windows starting at `reuse` cleanly extend the contiguous window (or reset if disjoint).
    pub fn frontier_clamp(&self, state: &mut BatchGpuState, slot: usize, reuse: usize) {
        let Some(Some(fr)) = state.frontier_replay.get_mut(slot) else { return; };
        if reuse >= fr.valid_start && reuse <= fr.valid_end && fr.valid_end > fr.valid_start {
            fr.valid_end = reuse;
        } else {
            fr.valid_start = 0;
            fr.valid_end = 0;
        }
    }

    /// Return `Some(target)` if `slot`'s `FrontierReplay` ring can advance a ring-grid hit at
    /// `reuse` forward to `target > reuse` (strictly `< plen` and `<= live`, span `<= 512`).
    pub fn frontier_replay_target(
        &self,
        state: &BatchGpuState,
        slot: usize,
        reuse: usize,
        live: usize,
        plen: usize,
    ) -> Option<usize> {
        let fr = state.frontier_replay.get(slot)?.as_ref()?;
        if fr.valid_end <= fr.valid_start || reuse < fr.valid_start || reuse >= fr.valid_end {
            return None;
        }
        let target = live.min(fr.valid_end).min(plen.saturating_sub(1));
        if target > reuse && target - reuse <= FRONTIER_REPLAY_CAP {
            Some(target)
        } else {
            None
        }
    }

    /// Replay `[reuse .. target)` state-only on `slot` (conv1d + GDN recurrence across all
    /// LinearAttention layers + Qwen4 PLE dilated conv state & token ring) from the slot's
    /// `FrontierReplay` circular ring. Zero MoE/FA/HC/LM-head compute!
    pub fn frontier_replay_slot(
        &self,
        pool: &mut Pool,
        state: &mut BatchGpuState,
        slot: usize,
        reuse: usize,
        target: usize,
        prompt_prefix: &[u32],
    ) {
        let m = target.saturating_sub(reuse);
        if m == 0 { return; }
        assert!(m <= FRONTIER_REPLAY_CAP, "frontier_replay_slot: span {m} > {FRONTIER_REPLAY_CAP}");
        assert!(prompt_prefix.len() >= target, "frontier_replay_slot: prompt_prefix len {} < target {target}", prompt_prefix.len());
        let fr = state.frontier_replay[slot].as_ref().expect("frontier_replay_slot: missing ring");
        assert!(reuse >= fr.valid_start && target <= fr.valid_end,
                "frontier_replay_slot: [{reuse}..{target}) outside valid [{}..{})", fr.valid_start, fr.valid_end);

        let cfg = &self.cfg;
        let conv_dim = self.eff_conv_dim();
        let ck = cfg.conv_kernel;
        let lin_nh = self.eff_lin_v_heads();
        let kd = cfg.lin_k_dim;
        let vd = cfg.lin_v_dim;
        let stride_pack = ((conv_dim as u32) << 15) | (lin_nh as u32);
        let n_nkh = (m as i32 & 0xFFFFFF) | ((self.eff_lin_k_heads() as i32 & 0xFF) << 24);
        let (nchunk, smem) = gdn_launch(kd, vd);
        let use_tc_v2 = Self::gdn_chunk2_prefill_on() && m >= 64 && kd == 128 && vd == 128;

        // 1. Replay Qwen4 PLE state (`ple_conv_state` + `ple_ring`) if present.
        let mut _ple_ring_upload: Option<cudarc::driver::CudaSlice<i32>> = None;
        if let (Some(ple_gvn), Some(cs), Some(ring)) = (&fr.ple_gvn, &state.ple_conv_state, &state.ple_ring) {
            let rw = cfg.resid_width();
            let l = cfg.ple_conv_state_len();
            let ri = cfg.ple_ngram_size - 1;
            let gvn_r = pool.get_bf16(m * rw);
            self.frontier_ring_gather_async(d(&gvn_r), *ple_gvn.device_ptr() as u64, rw * 2, reuse, m);
            let scratch = state.ple_scratch_slot;
            let gx = (rw * l).div_ceil(256) as u32;
            blaunch!(self, "ple_dconv_state_b", (gx, 1, 1), (256, 1, 1), 0,
                (d(cs), scratch as i32, d(cs), 0u64, slot as i32, 0u64, 1i32, d(&gvn_r), rw as i32, l as i32, m as i32, (m - 1) as i32));
            let mut rvals = vec![cfg.eos_token_id as i32; ri];
            for idx in 0..ri {
                let back = ri - 1 - idx;
                if target > back {
                    rvals[idx] = prompt_prefix[target - 1 - back] as i32;
                }
            }
            let rdev = self.dev.htod_sync_copy(&rvals).expect("frontier ple ring htod");
            unsafe {
                cudarc::driver::result::memcpy_dtod_async(
                    *ring.device_ptr() as u64 + (scratch * ri * 4) as u64,
                    *rdev.device_ptr() as u64,
                    ri * 4,
                    self.stream.stream,
                ).expect("frontier ple ring dtod");
            }
            _ple_ring_upload = Some(rdev);
            self.ple_copy_slot(state, scratch, slot);
            pool.release_bf16(gvn_r, m * rw);
        }

        // 2. Replay every LinearAttention layer's causal conv1d + GDN recurrence.
        let qkv_r = pool.get_bf16(m * conv_dim);
        let convo_r = pool.get_bf16(m * conv_dim);
        let b_r = pool.get_bf16(m * lin_nh);
        let a_r = pool.get_bf16(m * lin_nh);
        let core_r = pool.get_bf16(m * lin_nh * vd);

        for (li, layer) in self.layers.iter().enumerate() {
            if !matches!(layer.layer_type, LayerType::LinearAttention) { continue; }
            let la = layer.la.as_ref().unwrap();
            let rq = fr.gdn_qkv[li].as_ref().unwrap();
            let rb = fr.gdn_b[li].as_ref().unwrap();
            let ra = fr.gdn_a[li].as_ref().unwrap();

            self.frontier_ring_gather_async(d(&qkv_r), *rq.device_ptr() as u64, conv_dim * 2, reuse, m);
            self.frontier_ring_gather_async(d(&b_r), *rb.device_ptr() as u64, lin_nh * 2, reuse, m);
            self.frontier_ring_gather_async(d(&a_r), *ra.device_ptr() as u64, lin_nh * 2, reuse, m);

            let conv_off = (slot * conv_dim * ck * 4) as u64;
            let s_slot_b = self.gdn_s_slot_bytes(li);
            let s_off = (slot * s_slot_b) as u64;
            let conv_ptr = *state.conv_state[li].as_ref().unwrap().device_ptr() + conv_off;
            let s_ptr = *state.s_state[li].as_ref().unwrap().device_ptr() + s_off;

            blaunch!(self, "conv1d_prefill", grid(conv_dim * m), (256, 1, 1), 0,
                (d(&convo_r), d(&qkv_r), conv_ptr, d(&la.conv1d),
                 conv_dim as i32, ck as i32, m as i32, 0u64, 0u64, 0u64, conv_dim as i32));
            blaunch!(self, "conv1d_prefill_state", grid(conv_dim), (256, 1, 1), 0,
                (conv_ptr, d(&qkv_r), conv_dim as i32, ck as i32, (m - 1) as i32, m as i32, 0u64, conv_dim as i32, 0u64));

            let gdn_mode = self.gdn_layer_mode(li);
            if use_tc_v2 {
                // Use FP32-state `gdn_chunk_tc_v2_b` (never legacy v1 `gdn_chunk_tc_b` which
                // truncates recurrent `S` to 7-bit BF16 at every 32-token boundary).
                let s_tmp = if gdn_mode != GdnStateMode::Fp32 {
                    let tmp = pool.get(lin_nh * kd * vd);
                    let unpack_smem = ((kd * 33 + kd + 32) * 4) as u32;
                    blaunch!(self, "gdn_q8_unpack_slot_b", ((lin_nh * (vd / 32)) as u32, 1, 1), (kd as u32, 1, 1), unpack_smem,
                        (d(&tmp), s_ptr, lin_nh as i32, kd as i32, vd as i32, gdn_mode.kernel_mode_id()));
                    Some(tmp)
                } else {
                    None
                };
                let s_work_ptr = s_tmp.as_ref().map(|t| *t.device_ptr()).unwrap_or(s_ptr);
                let grid_v2 = (lin_nh * 4) as u32;
                let smem_v2: u32 = 31504;
                let core_p = d(&core_r);
                let qkv_p = d(&convo_r);
                let b_p = d(&b_r);
                let a_p = d(&a_r);
                let stride_i = stride_pack as i32;
                let kd_vd_i = (kd as i32) | ((vd as i32) << 16);
                let alog_p = d(&la.a_log);
                let dtb_p = d(&la.dt_bias);
                let n_nk_i = n_nkh;
                let snap_ends_ptr = 0u64;
                let snap_ptrs_ptr = 0u64;
                let snap_cnt_i = 0i32;
                let mut gdn_params: [*mut std::ffi::c_void; 13] = [
                    (&core_p as *const u64) as *mut _,
                    (&s_work_ptr as *const u64) as *mut _,
                    (&qkv_p as *const u64) as *mut _,
                    (&b_p as *const u64) as *mut _,
                    (&a_p as *const u64) as *mut _,
                    (&stride_i as *const i32) as *mut _,
                    (&kd_vd_i as *const i32) as *mut _,
                    (&alog_p as *const u64) as *mut _,
                    (&dtb_p as *const u64) as *mut _,
                    (&n_nk_i as *const i32) as *mut _,
                    (&snap_ends_ptr as *const u64) as *mut _,
                    (&snap_ptrs_ptr as *const u64) as *mut _,
                    (&snap_cnt_i as *const i32) as *mut _,
                ];
                self.tfq5_launch_raw_smem("gdn_chunk_tc_v2_b", (grid_v2, 1, 1), (256, 1, 1), smem_v2, &mut gdn_params);
                if let Some(tmp) = s_tmp {
                    let pack_smem = ((kd * 33 + kd + 32) * 4) as u32;
                    blaunch!(self, "gdn_q8_pack_slot_b", ((lin_nh * (vd / 32)) as u32, 1, 1), (kd as u32, 1, 1), pack_smem,
                        (s_ptr, d(&tmp), lin_nh as i32, kd as i32, vd as i32, gdn_mode.kernel_mode_id()));
                    pool.release(tmp, lin_nh * kd * vd);
                }
            } else {
                let kname = match gdn_mode {
                    GdnStateMode::Fp32 => "delta_step_prefill",
                    GdnStateMode::Ruiz => "delta_step_prefill_ruiz",
                    GdnStateMode::Q8Ef => "delta_step_prefill_q8ef",
                };
                blaunch!(self, kname, ((lin_nh * nchunk) as u32, 1, 1), (kd as u32, 1, 1), smem,
                    (d(&core_r), d(&convo_r), s_ptr, d(&b_r), d(&a_r), stride_pack as i32,
                     (kd as i32) | ((vd as i32) << 16), d(&la.a_log), d(&la.dt_bias), n_nkh, 0u64, 0u64));
            }
        }

        pool.release_bf16(qkv_r, m * conv_dim);
        pool.release_bf16(convo_r, m * conv_dim);
        pool.release_bf16(b_r, m * lin_nh);
        pool.release_bf16(a_r, m * lin_nh);
        pool.release_bf16(core_r, m * lin_nh * vd);
        // Sync before `_ple_ring_upload` drops (and lets the caller report accurate replay_ms).
        self.sync_stream();
    }
}

#[cfg(test)]
mod sealkv_unit_tests {
    use super::*;

    fn state_before_ref(w: u64, bits: u32, j0: usize) -> u32 {
        let mask = (1u32 << bits) - 1;
        let mut s = 0x155u32;
        for j in 0..j0 {
            let sym = ((w >> (bits * j as u32)) as u32) & mask;
            s = ((s << bits) | sym) & 0x3FF;
        }
        s
    }

    fn state_before_fast(w: u64, bits: u32, j0: usize) -> u32 {
        if j0 == 0 { return 0x155; }
        let mask = (1u32 << bits) - 1;
        if bits == 4 {
            let a = ((w >> (4 * (j0 - 3))) & 0xF) as u32;
            let b = ((w >> (4 * (j0 - 2))) & 0xF) as u32;
            let c = ((w >> (4 * (j0 - 1))) & 0xF) as u32;
            ((a << 8) | (b << 4) | c) & 0x3FF
        } else {
            let mut s = 0x155u32;
            let start = if j0 > 5 { j0 - 5 } else { 0 };
            for k in 0..5 {
                let j = start + k;
                if j < j0 {
                    let sym = ((w >> (2 * j)) as u32) & mask;
                    s = ((s << 2) | sym) & 0x3FF;
                }
            }
            s
        }
    }

    #[test]
    fn sealkv_target_end_and_blocks_progression() {
        assert_eq!(sealkv_target_end(0), 128);
        assert_eq!(sealkv_target_end(399), 128);
        assert_eq!(sealkv_target_end(400), 144);
        assert_eq!(sealkv_target_end(415), 144);
        assert_eq!(sealkv_target_end(416), 160);
        assert_eq!(sealkv_target_end(8192), 7936);
        assert_eq!(sealkv_max_blocks(128), 1);
        assert_eq!(sealkv_max_blocks(131_072), 8184);
        assert_eq!(sealkv_max_blocks(262_144), 16376);
    }

    #[test]
    fn sealkv_state_before_matches_sequential_shift_register() {
        let mut x = 0x1234_5678_9ABC_DEF0u64;
        for _ in 0..512 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            for &j0 in &[0usize, 4, 8, 12] {
                assert_eq!(state_before_fast(x, 4, j0), state_before_ref(x, 4, j0), "4-bit j0={j0}");
                assert_eq!(state_before_fast(x, 2, j0), state_before_ref(x, 2, j0), "2-bit j0={j0}");
            }
        }
    }

    #[test]
    fn sealkv_mode_flags_and_subchunk_ring_safety() {
        assert!(KVCacheMode::SealKvK4v2.is_sealkv());
        assert!(!KVCacheMode::SealKvK4v2.is_sealkv_k2v2());
        assert!(KVCacheMode::SealKvK2v2.is_sealkv());
        assert!(KVCacheMode::SealKvK2v2.is_sealkv_k2v2());
        assert!(!KVCacheMode::Bf16.is_sealkv());
        // Sub-chunk 1024 + lag 256 + alignment 15 = 1295 < SEALKV_TAIL_CAP (2048): impossible to wrap!
        assert!(1024 + SEALKV_SEAL_LAG + (SEALKV_BLK_TOKENS - 1) < SEALKV_TAIL_CAP);
    }

    #[test]
    fn try_kv_pool_propagates_oom_and_budget_errors() {
        let oom = anyhow::anyhow!("kv-vmm: cuMemCreate failed: CUDA_ERROR_OUT_OF_MEMORY");
        let err = resolve_try_kv_pool_err(crate::kv_vmm::Mode::Lazy, "oom", Some(&oom));
        assert!(err.is_err(), "OOM must propagate rather than falling back to eager allocation");

        let cap = anyhow::anyhow!("CUDA virtual memory unsupported on device");
        let ok = resolve_try_kv_pool_err(crate::kv_vmm::Mode::Lazy, "unsupported", Some(&cap));
        assert!(ok.is_ok(), "non-OOM capability failure still falls back gracefully");
    }

    #[test]
    fn gdn_q8_ruiz_and_q8ef_parity_and_binv() {
        use cudarc::driver::{CudaDevice, DevicePtr, LaunchAsync, LaunchConfig};
        use cudarc::nvrtc::Ptx;
        use half::bf16;

        let dev = CudaDevice::new(0).expect("CUDA device");
        let ptx = Ptx::from_src(crate::ptx_embed::GPU_BATCH);
        let fnames = [
            "delta_step_b", "delta_step_b_ruiz", "delta_step_b_q8ef",
            "delta_step_prefill_ruiz", "delta_step_prefill_q8ef",
            "gdn_q8_unpack_slot_b", "gdn_q8_pack_slot_b",
        ];
        dev.load_ptx(ptx, "gpu_batch_gdn_q8_t", &fnames).expect("load_ptx");
        let f = |n: &str| dev.get_func("gpu_batch_gdn_q8_t", n).unwrap();

        let (nh, nkh, kd, vd) = (4usize, 2usize, 128usize, 128usize);
        let key_dim = nkh * kd;
        let conv_dim = 2 * key_dim + nh * vd;
        let n_steps = 24usize;
        let n_ver = 8usize;
        let nchunk = vd / 32;
        let smem = ((kd * 33 + 3 * kd + 3 * 32) * 4) as u32;
        let pack_smem = ((kd * 33 + kd + 32) * 4) as u32;

        // Deterministic synthetic sequence with heavy row & column dynamic-range outliers!
        let mut rng = 0x517cc1b727220a95u64;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((rng >> 40) as f32) * (1.0 / 16777216.0) - 0.5;
            u * 2.0
        };
        let mut qkv_h = vec![bf16::from_f32(0.0); (n_steps + n_ver) * conv_dim];
        let mut b_h = vec![bf16::from_f32(0.0); (n_steps + n_ver) * nh];
        let mut a_h = vec![bf16::from_f32(0.0); (n_steps + n_ver) * nh];
        for t in 0..(n_steps + n_ver) {
            for c in 0..conv_dim {
                let mut v = next_f();
                // Inject 25x channel outlier in V and K to stress Bilateral Ruiz equilibration.
                if c % 31 == 0 { v *= 25.0; }
                if c % 17 == 3 { v *= 0.04; }
                qkv_h[t * conv_dim + c] = bf16::from_f32(v);
            }
            for h in 0..nh {
                b_h[t * nh + h] = bf16::from_f32(next_f() * 1.2);
                a_h[t * nh + h] = bf16::from_f32(-1.5 + next_f() * 0.5);
            }
        }
        let a_log_d = dev.htod_sync_copy(&vec![-1.2f32; nh]).unwrap();
        let dt_bias_d = dev.htod_sync_copy(&vec![0.1f32; nh]).unwrap();
        let qkv_d = dev.htod_sync_copy(&qkv_h).unwrap();
        let b_d = dev.htod_sync_copy(&b_h).unwrap();
        let a_d = dev.htod_sync_copy(&a_h).unwrap();
        let slot0_d = dev.htod_sync_copy(&[0i32]).unwrap();

        let nh_packed = (nh as i32) | ((nkh as i32) << 16);
        let kd_vd = ((kd as u32) << 16 | (vd as u32)) as i32;
        let stride_pack = (((conv_dim as u32) << 15) | (nh as u32)) as i32;

        // 1. Reference FP32 recurrence over `n_steps` tokens.
        let mut s_fp32 = dev.alloc_zeros::<f32>(nh * kd * vd).unwrap();
        dev.memset_zeros(&mut s_fp32).unwrap();
        let core_fp32 = dev.alloc_zeros::<bf16>(nh * vd).unwrap();
        for t in 0..n_steps {
            unsafe {
                f("delta_step_b").launch(
                    LaunchConfig { grid_dim: ((nh * nchunk) as u32, 1, 1), block_dim: (kd as u32, 1, 1), shared_mem_bytes: smem },
                    (*core_fp32.device_ptr() as u64,
                     *qkv_d.device_ptr() as u64 + (t * conv_dim * 2) as u64,
                     *s_fp32.device_ptr() as u64,
                     *b_d.device_ptr() as u64 + (t * nh * 2) as u64,
                     *a_d.device_ptr() as u64 + (t * nh * 2) as u64,
                     nh_packed, kd_vd, *a_log_d.device_ptr() as u64, *dt_bias_d.device_ptr() as u64,
                     *slot0_d.device_ptr() as u64, 0u64, stride_pack),
                ).unwrap();
            }
        }
        dev.synchronize().unwrap();
        let ref_core: Vec<f32> = dev.dtoh_sync_copy(&core_fp32).unwrap().iter().map(|x| x.to_f32()).collect();
        let ref_s: Vec<f32> = dev.dtoh_sync_copy(&s_fp32).unwrap();

        // 2. Test BOTH `ruiz` (mode=1) and `q8ef` (mode=2) for:
        //    (a) 24-step recurrent parity vs FP32,
        //    (b) pack/unpack round-trip parity vs FP32,
        //    (c) 8-step speculative verify (`delta_step_prefill_*`) vs 8 sequential decode steps (`0.0000000` binv!).
        for (mode, dk, pk, max_rec_rel, max_rt_rel) in [
            (GdnStateMode::Ruiz, "delta_step_b_ruiz", "delta_step_prefill_ruiz", 2.0e-2f64, 1.5e-2f64),
            (GdnStateMode::Q8Ef, "delta_step_b_q8ef", "delta_step_prefill_q8ef", 3.0e-4f64, 1.0e-4f64),
        ] {
            let slot_bytes = nh * nchunk * mode.tile_bytes(kd);
            // (b) Pack/unpack round-trip of `ref_s`
            let packed_rt = dev.alloc_zeros::<u8>(slot_bytes).unwrap();
            let unpacked_rt = dev.alloc_zeros::<f32>(nh * kd * vd).unwrap();
            unsafe {
                f("gdn_q8_pack_slot_b").launch(
                    LaunchConfig { grid_dim: ((nh * nchunk) as u32, 1, 1), block_dim: (kd as u32, 1, 1), shared_mem_bytes: pack_smem },
                    (*packed_rt.device_ptr() as u64, *s_fp32.device_ptr() as u64, nh as i32, kd as i32, vd as i32, mode.kernel_mode_id()),
                ).unwrap();
                f("gdn_q8_unpack_slot_b").launch(
                    LaunchConfig { grid_dim: ((nh * nchunk) as u32, 1, 1), block_dim: (kd as u32, 1, 1), shared_mem_bytes: pack_smem },
                    (*unpacked_rt.device_ptr() as u64, *packed_rt.device_ptr() as u64, nh as i32, kd as i32, vd as i32, mode.kernel_mode_id()),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let rt_h = dev.dtoh_sync_copy(&unpacked_rt).unwrap();
            let (mut dd, mut nn) = (0.0f64, 0.0f64);
            for (a, b) in rt_h.iter().zip(ref_s.iter()) {
                let d = (*a - *b) as f64;
                dd += d * d;
                nn += (*b as f64) * (*b as f64);
            }
            let rt_rel = (dd / nn.max(1e-30)).sqrt();
            assert!(rt_rel < max_rt_rel, "{mode:?} pack/unpack rel_l2={rt_rel:.3e} >= {max_rt_rel:.3e}");

            // (a) 24-step recurrent decode parity vs FP32
            let mut s_q8 = dev.alloc_zeros::<u8>(slot_bytes).unwrap();
            dev.memset_zeros(&mut s_q8).unwrap();
            let core_q8 = dev.alloc_zeros::<bf16>(nh * vd).unwrap();
            for t in 0..n_steps {
                unsafe {
                    f(dk).launch(
                        LaunchConfig { grid_dim: ((nh * nchunk) as u32, 1, 1), block_dim: (kd as u32, 1, 1), shared_mem_bytes: smem },
                        (*core_q8.device_ptr() as u64,
                         *qkv_d.device_ptr() as u64 + (t * conv_dim * 2) as u64,
                         *s_q8.device_ptr() as u64,
                         *b_d.device_ptr() as u64 + (t * nh * 2) as u64,
                         *a_d.device_ptr() as u64 + (t * nh * 2) as u64,
                         nh_packed, kd_vd, *a_log_d.device_ptr() as u64, *dt_bias_d.device_ptr() as u64,
                         *slot0_d.device_ptr() as u64, 0u64, stride_pack),
                    ).unwrap();
                }
            }
            dev.synchronize().unwrap();
            let q8_core: Vec<f32> = dev.dtoh_sync_copy(&core_q8).unwrap().iter().map(|x| x.to_f32()).collect();
            let (mut cd, mut cn) = (0.0f64, 0.0f64);
            for (a, b) in q8_core.iter().zip(ref_core.iter()) {
                let d = (*a - *b) as f64;
                cd += d * d;
                cn += (*b as f64) * (*b as f64);
            }
            let rec_rel = (cd / cn.max(1e-30)).sqrt();
            assert!(rec_rel < max_rec_rel, "{mode:?} 24-step recurrence rel_l2={rec_rel:.3e} >= {max_rec_rel:.3e}");

            // (c) Bit-exact binv check: clone `s_q8` into `s_ver`; run 8-token verify with `mid_s`
            //     vs 8 sequential decode steps on `s_q8` — EVERY output token and EVERY checkpoint
            //     byte must be 100% BIT-IDENTICAL!
            let s_start_bytes = dev.dtoh_sync_copy(&s_q8).unwrap();
            let s_ver = dev.htod_sync_copy(&s_start_bytes).unwrap();
            let mut mid_s = dev.alloc_zeros::<u8>(n_ver * slot_bytes).unwrap();
            dev.memset_zeros(&mut mid_s).unwrap();
            let core_ver = dev.alloc_zeros::<bf16>(n_ver * nh * vd).unwrap();
            let kd_vd_pf = (kd as i32) | ((vd as i32) << 16);
            let n_nkh = (n_ver as i32 & 0xFFFFFF) | ((nkh as i32 & 0xFF) << 24);
            unsafe {
                f(pk).launch(
                    LaunchConfig { grid_dim: ((nh * nchunk) as u32, 1, 1), block_dim: (kd as u32, 1, 1), shared_mem_bytes: smem },
                    (*core_ver.device_ptr() as u64,
                     *qkv_d.device_ptr() as u64 + (n_steps * conv_dim * 2) as u64,
                     *s_ver.device_ptr() as u64,
                     *b_d.device_ptr() as u64 + (n_steps * nh * 2) as u64,
                     *a_d.device_ptr() as u64 + (n_steps * nh * 2) as u64,
                     stride_pack, kd_vd_pf, *a_log_d.device_ptr() as u64, *dt_bias_d.device_ptr() as u64,
                     n_nkh, *mid_s.device_ptr() as u64, 0u64),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let ver_core_bits: Vec<u16> = dev.dtoh_sync_copy(&core_ver).unwrap().iter().map(|x| x.to_bits()).collect();
            let ver_mid_bytes = dev.dtoh_sync_copy(&mid_s).unwrap();
            let ver_end_bytes = dev.dtoh_sync_copy(&s_ver).unwrap();

            for k in 0..n_ver {
                let t = n_steps + k;
                unsafe {
                    f(dk).launch(
                        LaunchConfig { grid_dim: ((nh * nchunk) as u32, 1, 1), block_dim: (kd as u32, 1, 1), shared_mem_bytes: smem },
                        (*core_q8.device_ptr() as u64,
                         *qkv_d.device_ptr() as u64 + (t * conv_dim * 2) as u64,
                         *s_q8.device_ptr() as u64,
                         *b_d.device_ptr() as u64 + (t * nh * 2) as u64,
                         *a_d.device_ptr() as u64 + (t * nh * 2) as u64,
                         nh_packed, kd_vd, *a_log_d.device_ptr() as u64, *dt_bias_d.device_ptr() as u64,
                         *slot0_d.device_ptr() as u64, 0u64, stride_pack),
                    ).unwrap();
                }
                dev.synchronize().unwrap();
                let dec_bits: Vec<u16> = dev.dtoh_sync_copy(&core_q8).unwrap().iter().map(|x| x.to_bits()).collect();
                assert_eq!(&ver_core_bits[k * nh * vd..(k + 1) * nh * vd], &dec_bits[..],
                    "{mode:?} verify col {k} core output diverged from sequential decode!");
                let dec_s_bytes = dev.dtoh_sync_copy(&s_q8).unwrap();
                if k < n_ver - 1 {
                    assert_eq!(&ver_mid_bytes[k * slot_bytes..(k + 1) * slot_bytes], &dec_s_bytes[..],
                        "{mode:?} verify mid_s[{k}] diverged from sequential decode!");
                } else {
                    assert_eq!(&ver_end_bytes[..], &dec_s_bytes[..],
                        "{mode:?} verify final state diverged from sequential decode!");
                }
            }
            eprintln!("[gdn-q8 test] {mode:?}: rt_rel_l2={rt_rel:.3e}, 24step_rel_l2={rec_rel:.3e}, 8-col verify==decode BIT-EXACT PASS!");
        }
    }

    #[test]
    fn frontier_replay_ring_window_and_wraparound_state_exact() {
        use cudarc::driver::{CudaDevice, DevicePtr, LaunchAsync, LaunchConfig};
        use cudarc::nvrtc::Ptx;
        use half::bf16;

        // 1. Verify ring-window math across multi-chunk prefill + clamp + second-turn extension.
        let mut fr = FrontierReplaySlot {
            valid_start: 0,
            valid_end: 0,
            gdn_qkv: Vec::new(),
            gdn_b: Vec::new(),
            gdn_a: Vec::new(),
            ple_gvn: None,
        };
        let commit = |fr: &mut FrontierReplaySlot, pos_start: usize, n: usize| {
            let new_end = pos_start + n;
            if fr.valid_end == pos_start && fr.valid_end > fr.valid_start {
                fr.valid_end = new_end;
                fr.valid_start = fr.valid_start.max(new_end.saturating_sub(FRONTIER_REPLAY_CAP));
            } else {
                fr.valid_end = new_end;
                fr.valid_start = pos_start.max(new_end.saturating_sub(FRONTIER_REPLAY_CAP));
            }
        };
        let target_of = |fr: &FrontierReplaySlot, reuse: usize, live: usize, plen: usize| -> Option<usize> {
            if fr.valid_end <= fr.valid_start || reuse < fr.valid_start || reuse >= fr.valid_end {
                return None;
            }
            let target = live.min(fr.valid_end).min(plen.saturating_sub(1));
            if target > reuse && target - reuse <= FRONTIER_REPLAY_CAP { Some(target) } else { None }
        };
        commit(&mut fr, 0, 512);
        assert_eq!((fr.valid_start, fr.valid_end), (0, 512));
        commit(&mut fr, 512, 512);
        assert_eq!((fr.valid_start, fr.valid_end), (512, 1024));
        commit(&mut fr, 1024, 347);
        assert_eq!((fr.valid_start, fr.valid_end), (859, 1371));
        // Same-prompt retry (plen=1371, live=1371, reuse=1024) -> replays 1024..1370 (346 toks)!
        assert_eq!(target_of(&fr, 1024, 1371, 1371), Some(1370));
        // Multi-turn follow-up (plen=1600, live=1371, reuse=1024) -> replays 1024..1371 (347 toks)!
        assert_eq!(target_of(&fr, 1024, 1371, 1600), Some(1371));
        // Early divergence (reuse=512 < valid_start=859) -> safely refuses replay.
        assert_eq!(target_of(&fr, 512, 700, 1600), None);
        // Clamp to 1370 then extend [1370..1600) -> window advances contiguously to [1088..1600).
        fr.valid_end = 1370;
        commit(&mut fr, 1370, 230);
        assert_eq!((fr.valid_start, fr.valid_end), (1088, 1600));

        // 2. GPU check: wraparound ring write + gather + replay of conv1d + delta_step_prefill
        //    from ring checkpoint at pos=512 to pos=700 (wrapping across mod-512 ring boundary!)
        //    must match full contiguous [0..700) conv1d + delta_step_prefill BIT-FOR-BIT!
        let dev = CudaDevice::new(0).expect("CUDA device");
        let ptx = Ptx::from_src(crate::ptx_embed::GPU_BATCH);
        dev.load_ptx(
            ptx,
            "gpu_batch_fr_t",
            &["conv1d_prefill", "conv1d_prefill_state", "delta_step_prefill"],
        ).expect("load_ptx");
        let f = |n: &str| dev.get_func("gpu_batch_fr_t", n).unwrap();

        let (nh, nkh, kd, vd, ck) = (2usize, 2usize, 128usize, 128usize, 4usize);
        let key_dim = nkh * kd;
        let conv_dim = 2 * key_dim + nh * vd;
        let n_tot = 700usize;
        let reuse = 512usize;
        let m = n_tot - reuse; // 188 tokens, spanning ring indices 0..188 after wrapping from 300..512+0..188
        let (nchunk, smem) = gdn_launch(kd, vd);

        let mut rng = 0xdeadbeefcafebabeu64;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) * (1.0 / 16777216.0) - 0.5) * 0.5
        };
        let qkv_h: Vec<bf16> = (0..n_tot * conv_dim).map(|_| bf16::from_f32(next_f())).collect();
        let b_h: Vec<bf16> = (0..n_tot * nh).map(|_| bf16::from_f32(next_f())).collect();
        let a_h: Vec<bf16> = (0..n_tot * nh).map(|_| bf16::from_f32(-1.2 + next_f())).collect();
        let conv_w_h: Vec<f32> = (0..conv_dim * ck).map(|_| next_f()).collect();
        let a_log_d = dev.htod_sync_copy(&vec![-1.1f32; nh]).unwrap();
        let dt_bias_d = dev.htod_sync_copy(&vec![0.05f32; nh]).unwrap();
        let conv_w_d = dev.htod_sync_copy(&conv_w_h).unwrap();
        let qkv_d = dev.htod_sync_copy(&qkv_h).unwrap();
        let b_d = dev.htod_sync_copy(&b_h).unwrap();
        let a_d = dev.htod_sync_copy(&a_h).unwrap();

        let stride_pack = (((conv_dim as u32) << 15) | (nh as u32)) as i32;
        let kd_vd = (kd as i32) | ((vd as i32) << 16);

        // Full reference: window 1 [0..512) -> snapshot at 512 -> window 2 [512..700).
        let mut conv_ref = dev.alloc_zeros::<f32>(conv_dim * ck).unwrap();
        let mut s_ref = dev.alloc_zeros::<f32>(nh * kd * vd).unwrap();
        dev.memset_zeros(&mut conv_ref).unwrap();
        dev.memset_zeros(&mut s_ref).unwrap();
        let convo_w1 = dev.alloc_zeros::<bf16>(reuse * conv_dim).unwrap();
        let core_w1 = dev.alloc_zeros::<bf16>(reuse * nh * vd).unwrap();
        let n_nkh1 = (reuse as i32 & 0xFFFFFF) | ((nkh as i32 & 0xFF) << 24);
        unsafe {
            f("conv1d_prefill").launch(
                LaunchConfig { grid_dim: (((conv_dim * reuse).div_ceil(256)) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*convo_w1.device_ptr() as u64, *qkv_d.device_ptr() as u64, *conv_ref.device_ptr() as u64, *conv_w_d.device_ptr() as u64,
                 conv_dim as i32, ck as i32, reuse as i32, 0u64, 0u64, 0u64, conv_dim as i32),
            ).unwrap();
            f("conv1d_prefill_state").launch(
                LaunchConfig { grid_dim: ((conv_dim.div_ceil(256)) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*conv_ref.device_ptr() as u64, *qkv_d.device_ptr() as u64, conv_dim as i32, ck as i32, (reuse - 1) as i32, reuse as i32, 0u64, conv_dim as i32, 0u64),
            ).unwrap();
            f("delta_step_prefill").launch(
                LaunchConfig { grid_dim: ((nh * nchunk) as u32, 1, 1), block_dim: (kd as u32, 1, 1), shared_mem_bytes: smem },
                (*core_w1.device_ptr() as u64, *convo_w1.device_ptr() as u64, *s_ref.device_ptr() as u64,
                 *b_d.device_ptr() as u64, *a_d.device_ptr() as u64, stride_pack, kd_vd,
                 *a_log_d.device_ptr() as u64, *dt_bias_d.device_ptr() as u64, n_nkh1, 0u64, 0u64),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        // Snapshot at 512 (ring checkpoint)
        let conv_ckpt = dev.htod_sync_copy(&dev.dtoh_sync_copy(&conv_ref).unwrap()).unwrap();
        let s_ckpt = dev.htod_sync_copy(&dev.dtoh_sync_copy(&s_ref).unwrap()).unwrap();

        // Advance ref through [512..700) directly from `qkv_d + 512*conv_dim`.
        let convo_w2 = dev.alloc_zeros::<bf16>(m * conv_dim).unwrap();
        let core_w2 = dev.alloc_zeros::<bf16>(m * nh * vd).unwrap();
        let n_nkh2 = (m as i32 & 0xFFFFFF) | ((nkh as i32 & 0xFF) << 24);
        unsafe {
            f("conv1d_prefill").launch(
                LaunchConfig { grid_dim: (((conv_dim * m).div_ceil(256)) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*convo_w2.device_ptr() as u64, *qkv_d.device_ptr() as u64 + (reuse * conv_dim * 2) as u64,
                 *conv_ref.device_ptr() as u64, *conv_w_d.device_ptr() as u64,
                 conv_dim as i32, ck as i32, m as i32, 0u64, 0u64, 0u64, conv_dim as i32),
            ).unwrap();
            f("conv1d_prefill_state").launch(
                LaunchConfig { grid_dim: ((conv_dim.div_ceil(256)) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*conv_ref.device_ptr() as u64, *qkv_d.device_ptr() as u64 + (reuse * conv_dim * 2) as u64,
                 conv_dim as i32, ck as i32, (m - 1) as i32, m as i32, 0u64, conv_dim as i32, 0u64),
            ).unwrap();
            f("delta_step_prefill").launch(
                LaunchConfig { grid_dim: ((nh * nchunk) as u32, 1, 1), block_dim: (kd as u32, 1, 1), shared_mem_bytes: smem },
                (*core_w2.device_ptr() as u64, *convo_w2.device_ptr() as u64, *s_ref.device_ptr() as u64,
                 *b_d.device_ptr() as u64 + (reuse * nh * 2) as u64, *a_d.device_ptr() as u64 + (reuse * nh * 2) as u64,
                 stride_pack, kd_vd, *a_log_d.device_ptr() as u64, *dt_bias_d.device_ptr() as u64, n_nkh2, 0u64, 0u64),
            ).unwrap();
        }
        dev.synchronize().unwrap();

        // Simulate circular ring with non-zero wrap offset (write [300..512) -> 300..512, [512..700) -> 0..188,
        // then gather [480..700) wrapping across 512, and specifically [512..700)).
        let ring_q = dev.alloc_zeros::<bf16>(FRONTIER_REPLAY_CAP * conv_dim).unwrap();
        let ring_b = dev.alloc_zeros::<bf16>(FRONTIER_REPLAY_CAP * nh).unwrap();
        let ring_a = dev.alloc_zeros::<bf16>(FRONTIER_REPLAY_CAP * nh).unwrap();
        unsafe {
            cudarc::driver::result::memcpy_dtod_sync(*ring_q.device_ptr(), *qkv_d.device_ptr() + (reuse * conv_dim * 2) as u64, m * conv_dim * 2).unwrap();
            cudarc::driver::result::memcpy_dtod_sync(*ring_b.device_ptr(), *b_d.device_ptr() + (reuse * nh * 2) as u64, m * nh * 2).unwrap();
            cudarc::driver::result::memcpy_dtod_sync(*ring_a.device_ptr(), *a_d.device_ptr() + (reuse * nh * 2) as u64, m * nh * 2).unwrap();
        }
        let convo_rep = dev.alloc_zeros::<bf16>(m * conv_dim).unwrap();
        let core_rep = dev.alloc_zeros::<bf16>(m * nh * vd).unwrap();
        unsafe {
            f("conv1d_prefill").launch(
                LaunchConfig { grid_dim: (((conv_dim * m).div_ceil(256)) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*convo_rep.device_ptr() as u64, *ring_q.device_ptr() as u64, *conv_ckpt.device_ptr() as u64, *conv_w_d.device_ptr() as u64,
                 conv_dim as i32, ck as i32, m as i32, 0u64, 0u64, 0u64, conv_dim as i32),
            ).unwrap();
            f("conv1d_prefill_state").launch(
                LaunchConfig { grid_dim: ((conv_dim.div_ceil(256)) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*conv_ckpt.device_ptr() as u64, *ring_q.device_ptr() as u64, conv_dim as i32, ck as i32, (m - 1) as i32, m as i32, 0u64, conv_dim as i32, 0u64),
            ).unwrap();
            f("delta_step_prefill").launch(
                LaunchConfig { grid_dim: ((nh * nchunk) as u32, 1, 1), block_dim: (kd as u32, 1, 1), shared_mem_bytes: smem },
                (*core_rep.device_ptr() as u64, *convo_rep.device_ptr() as u64, *s_ckpt.device_ptr() as u64,
                 *ring_b.device_ptr() as u64, *ring_a.device_ptr() as u64, stride_pack, kd_vd,
                 *a_log_d.device_ptr() as u64, *dt_bias_d.device_ptr() as u64, n_nkh2, 0u64, 0u64),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        assert_eq!(dev.dtoh_sync_copy(&conv_ckpt).unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                   dev.dtoh_sync_copy(&conv_ref).unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                   "FrontierReplay conv_state must be bit-identical to full prefill");
        assert_eq!(dev.dtoh_sync_copy(&s_ckpt).unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                   dev.dtoh_sync_copy(&s_ref).unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                   "FrontierReplay s_state must be bit-identical to full prefill");
        eprintln!("[frontier-replay test] ring math + 188-token replay conv_state & s_state BIT-EXACT PASS!");
    }

    #[test]
    #[ignore]
    fn gdn_light_first_dfs_simt16_bitwise_parity_and_speed() {
        use cudarc::driver::{CudaDevice, DevicePtr, LaunchAsync, LaunchConfig};
        use half::bf16;
        use std::time::Instant;

        let dev = CudaDevice::new(0).expect("cuda");
        let ptx = cudarc::nvrtc::Ptx::from_src(crate::ptx_embed::GPU_BATCH);
        dev.load_ptx(
            ptx,
            "gdn_dfs_t",
            &[
                "delta_step_b",
                "delta_step_prefill",
                "delta_step_prefill_ro",
                "delta_step_tree_dfs_ro",
                "gdn_journal_append_path_b",
                "delta_step_commit_forest_b",
            ],
        )
        .unwrap();
        let f = |n: &str| dev.get_func("gdn_dfs_t", n).unwrap();

        let (nh, nkh, kd, vd) = (32usize, 16usize, 128usize, 128usize);
        let conv_dim = 2 * nkh * kd + nh * vd;
        let stride_pack = ((conv_dim as u32) << 15) as i32 | (nh as i32);
        let kd_vd = (kd as i32) | ((vd as i32) << 16);
        let (nchunk, smem_reg) = gdn_launch_reg(kd, vd);
        let s_elems = nh * kd * vd;

        let mut seed = 0xD1F5_16A0u64;
        let mut next_f32 = |scale: f32| -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 33) as f32) / ((1u32 << 31) as f32);
            (u - 0.5) * 2.0 * scale
        };

        let max_m = 32usize;
        let h_qkv: Vec<bf16> = (0..max_m * conv_dim).map(|_| bf16::from_f32(next_f32(0.5))).collect();
        let h_b: Vec<bf16> = (0..max_m * nh).map(|_| bf16::from_f32(next_f32(1.2))).collect();
        let h_a: Vec<bf16> = (0..max_m * nh).map(|_| bf16::from_f32(next_f32(1.2))).collect();
        let h_alog: Vec<f32> = (0..nh).map(|_| -1.5 + next_f32(0.4)).collect();
        let h_dt: Vec<f32> = (0..nh).map(|_| next_f32(0.5)).collect();
        let h_s0: Vec<f32> = (0..s_elems).map(|_| next_f32(0.25)).collect();

        let d_qkv = dev.htod_sync_copy(&h_qkv).unwrap();
        let d_b = dev.htod_sync_copy(&h_b).unwrap();
        let d_a = dev.htod_sync_copy(&h_a).unwrap();
        let d_alog = dev.htod_sync_copy(&h_alog).unwrap();
        let d_dt = dev.htod_sync_copy(&h_dt).unwrap();

        // Topologies to certify 0-ULP bit-exact:
        // 1. tree2 (M=12, 1 fork at root -> nslots=1)
        // 2. balanced multi-fork tree (M=13 -> nslots=2)
        // 3. wide deep LiteTree (M=24 -> nslots=3 via e11_raw_kernels AND nslots=2 RECOMP fallback!)
        let tree2_12: Vec<i32> = vec![-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 9, 10];
        let multi_13: Vec<i32> = vec![-1, 0, 1, 2, 1, 4, 0, 6, 7, 6, 9, 2, 7];
        let wide_24: Vec<i32> = vec![
            -1, 0, 1, 2, 3, 4, 1, 6, 7, 2, 9, 0, 11, 12, 13, 11, 15, 16, 12, 18, 6, 20, 15, 3,
        ];

        for (label, par, nslots, use_raw_optin) in [
            ("tree2_12_s1", &tree2_12, 1usize, false),
            ("multi_13_s2", &multi_13, 2usize, false),
            ("wide_24_s2_recomp", &wide_24, 2usize, false),
            ("wide_24_s3_0recomp", &wide_24, 3usize, true),
        ] {
            let m = par.len();
            let par_packed: Vec<i32> = par.iter().map(|&p| (p as u32 & 0xFFFF) as i32).collect();
            let d_par = dev.htod_sync_copy(&par_packed).unwrap();

            // Reference: delta_step_prefill with full mid_s checkpoints
            let d_s_ref = dev.htod_sync_copy(&h_s0).unwrap();
            let d_mid_s = dev.alloc_zeros::<f32>(m * s_elems).unwrap();
            let d_core_ref = dev.alloc_zeros::<bf16>(m * nh * vd).unwrap();
            let n_nkh_ref = (m as i32 & 0xFFFFFF) | ((nkh as i32 & 0xFF) << 24);
            unsafe {
                f("delta_step_prefill")
                    .launch(
                        LaunchConfig {
                            grid_dim: ((nh * nchunk) as u32, 1, 1),
                            block_dim: (kd as u32, 1, 1),
                            shared_mem_bytes: smem_reg,
                        },
                        (
                            *d_core_ref.device_ptr() as u64,
                            *d_qkv.device_ptr() as u64,
                            *d_s_ref.device_ptr() as u64,
                            *d_b.device_ptr() as u64,
                            *d_a.device_ptr() as u64,
                            stride_pack,
                            kd_vd,
                            *d_alog.device_ptr() as u64,
                            *d_dt.device_ptr() as u64,
                            n_nkh_ref,
                            *d_mid_s.device_ptr() as u64,
                            *d_par.device_ptr() as u64,
                        ),
                    )
                    .unwrap();
            }

            // Light-First DFS read-only: ZERO mid_s, ZERO mutation of d_s_ro!
            let d_s_ro = dev.htod_sync_copy(&h_s0).unwrap();
            let d_core_dfs = dev.alloc_zeros::<bf16>(m * nh * vd).unwrap();
            let smem_dfs = (2048 + nslots * 16384) as u32;
            let n_nkh_dfs = (m as i32 & 0xFFFF)
                | ((nslots as i32 & 0xFF) << 16)
                | ((nkh as i32 & 0xFF) << 24);
            if use_raw_optin {
                let rk = e11_raw_kernels().expect("e11_raw_kernels");
                let raw_fn = *rk.by_name.get("delta_step_tree_dfs_ro").expect("delta_step_tree_dfs_ro");
                let mut a0 = *d_core_dfs.device_ptr() as u64;
                let mut a1 = *d_qkv.device_ptr() as u64;
                let mut a2 = *d_s_ro.device_ptr() as u64;
                let mut a3 = *d_b.device_ptr() as u64;
                let mut a4 = *d_a.device_ptr() as u64;
                let mut a5 = stride_pack;
                let mut a6 = kd_vd;
                let mut a7 = *d_alog.device_ptr() as u64;
                let mut a8 = *d_dt.device_ptr() as u64;
                let mut a9 = n_nkh_dfs;
                let mut a10 = 0u64;
                let mut a11 = *d_par.device_ptr() as u64;
                let mut params: [*mut std::ffi::c_void; 12] = [
                    &mut a0 as *mut _ as *mut _, &mut a1 as *mut _ as *mut _,
                    &mut a2 as *mut _ as *mut _, &mut a3 as *mut _ as *mut _,
                    &mut a4 as *mut _ as *mut _, &mut a5 as *mut _ as *mut _,
                    &mut a6 as *mut _ as *mut _, &mut a7 as *mut _ as *mut _,
                    &mut a8 as *mut _ as *mut _, &mut a9 as *mut _ as *mut _,
                    &mut a10 as *mut _ as *mut _, &mut a11 as *mut _ as *mut _,
                ];
                let r = unsafe {
                    cudarc::driver::sys::cuLaunchKernel(
                        raw_fn, (nh * nchunk) as u32, 1, 1, kd as u32, 1, 1, smem_dfs,
                        std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut(),
                    )
                };
                assert_eq!(r, cudarc::driver::sys::CUresult::CUDA_SUCCESS, "raw dfs launch failed: {r:?}");
            } else {
                unsafe {
                    f("delta_step_tree_dfs_ro")
                        .launch(
                            LaunchConfig {
                                grid_dim: ((nh * nchunk) as u32, 1, 1),
                                block_dim: (kd as u32, 1, 1),
                                shared_mem_bytes: smem_dfs,
                            },
                            (
                                *d_core_dfs.device_ptr() as u64,
                                *d_qkv.device_ptr() as u64,
                                *d_s_ro.device_ptr() as u64,
                                *d_b.device_ptr() as u64,
                                *d_a.device_ptr() as u64,
                                stride_pack,
                                kd_vd,
                                *d_alog.device_ptr() as u64,
                                *d_dt.device_ptr() as u64,
                                n_nkh_dfs,
                                0u64,
                                *d_par.device_ptr() as u64,
                            ),
                        )
                        .unwrap();
                }
            }
            dev.synchronize().unwrap();

            let c_ref: Vec<u16> = dev.dtoh_sync_copy(&d_core_ref).unwrap().iter().map(|x| x.to_bits()).collect();
            let c_dfs: Vec<u16> = dev.dtoh_sync_copy(&d_core_dfs).unwrap().iter().map(|x| x.to_bits()).collect();
            let diffs = c_ref.iter().zip(&c_dfs).filter(|(a, b)| a != b).count();
            assert_eq!(diffs, 0, "{label}: Light-First DFS core not 0-ULP bit-exact! diffs={diffs}");
            let s_after = dev.dtoh_sync_copy(&d_s_ro).unwrap();
            assert_eq!(s_after, h_s0, "{label}: delta_step_tree_dfs_ro mutated read-only s_state!");
            eprintln!("GDN_DFS_PARITY {label} M={m} nslots={nslots} core_diffs=0 state_ro=OK BIT-EXACT PASS");
        }

        // ---- End-to-end Journal Replay + Non-Contiguous Path Append + Ring-Ckpt Flush vs Sequential delta_step_b ----
        {
            let j_init = 4usize;
            let tree_m = tree2_12.len(); // 12 nodes, Branch B path = [0, 8, 9, 10]
            let acc_path = [0i32, 8, 9, 10];
            let ckpt_k = 2usize; // checkpoint right after path[2] = node 9

            // Sequential oracle: run delta_step_b over j_init prefix tokens + acc_path tokens!
            let d_s_seq = dev.htod_sync_copy(&h_s0).unwrap();
            let d_slot0 = dev.htod_sync_copy(&[0i32]).unwrap();
            let d_core_1 = dev.alloc_zeros::<bf16>(nh * vd).unwrap();
            let nh_packed = (nh as i32) | ((nkh as i32) << 16);
            let run_step_b = |tok_idx: usize, s_buf: &cudarc::driver::CudaSlice<f32>| -> Vec<u16> {
                unsafe {
                    f("delta_step_b")
                        .launch(
                            LaunchConfig {
                                grid_dim: ((nh * nchunk) as u32, 1, 1),
                                block_dim: (kd as u32, 1, 1),
                                shared_mem_bytes: smem_reg,
                            },
                            (
                                *d_core_1.device_ptr() as u64,
                                *d_qkv.device_ptr() as u64 + (tok_idx * conv_dim * 2) as u64,
                                *s_buf.device_ptr() as u64,
                                *d_b.device_ptr() as u64 + (tok_idx * nh * 2) as u64,
                                *d_a.device_ptr() as u64 + (tok_idx * nh * 2) as u64,
                                nh_packed,
                                kd_vd,
                                *d_alog.device_ptr() as u64,
                                *d_dt.device_ptr() as u64,
                                *d_slot0.device_ptr() as u64,
                                0u64,
                                stride_pack,
                            ),
                        )
                        .unwrap();
                }
                dev.synchronize().unwrap();
                dev.dtoh_sync_copy(&d_core_1).unwrap().iter().map(|x| x.to_bits()).collect()
            };
            // Pre-step 0..j_init into oracle, plus collect bg for journal via delta_step_prefill_ro
            for t in 0..j_init {
                let _ = run_step_b(t, &d_s_seq);
            }
            let mut oracle_cores = Vec::new();
            let mut oracle_ckpt_s = Vec::new();
            for (k, &col) in acc_path.iter().enumerate() {
                oracle_cores.push(run_step_b(j_init + col as usize, &d_s_seq));
                if k == ckpt_k {
                    oracle_ckpt_s = dev.dtoh_sync_copy(&d_s_seq).unwrap();
                }
            }
            let oracle_final_s = dev.dtoh_sync_copy(&d_s_seq).unwrap();

            // Journal + DFS + Path-Append + Flush path (2 slots: slot 0 active, slot 1 ckpt dst)
            let mut h_s_2slots = vec![0.0f32; 2 * s_elems];
            h_s_2slots[..s_elems].copy_from_slice(&h_s0);
            let d_s_j = dev.htod_sync_copy(&h_s_2slots).unwrap();
            let d_j_qkv = dev.alloc_zeros::<bf16>(GDN_JOURNAL_CAP * conv_dim).unwrap();
            let d_j_bg = dev.alloc_zeros::<f32>(GDN_JOURNAL_CAP * nh * 2).unwrap();
            let d_bg_out = dev.alloc_zeros::<f32>(MAX_VERIFY * nh * 2).unwrap();
            let d_j_lens = dev.htod_sync_copy(&[0i32; GDN_JOURNAL_MAX_SLOTS]).unwrap();
            let d_j_desc = dev
                .htod_sync_copy(&[
                    *d_bg_out.device_ptr() as u64,
                    *d_j_qkv.device_ptr() as u64,
                    *d_j_bg.device_ptr() as u64,
                    *d_j_lens.device_ptr() as u64,
                ])
                .unwrap();

            // Step A: run delta_step_prefill_ro on tokens [0..j_init) to produce bg_out, then append to journal
            let d_core_tmp = dev.alloc_zeros::<bf16>(j_init * nh * vd).unwrap();
            let n_nkh_j = (j_init as i32 & 0xFFFFFF) | ((nkh as i32 & 0xFF) << 24);
            unsafe {
                f("delta_step_prefill_ro")
                    .launch(
                        LaunchConfig {
                            grid_dim: ((nh * nchunk) as u32, 1, 1),
                            block_dim: (kd as u32, 1, 1),
                            shared_mem_bytes: smem_reg,
                        },
                        (
                            *d_core_tmp.device_ptr() as u64,
                            *d_qkv.device_ptr() as u64,
                            *d_s_j.device_ptr() as u64,
                            *d_b.device_ptr() as u64,
                            *d_a.device_ptr() as u64,
                            stride_pack,
                            kd_vd,
                            *d_alog.device_ptr() as u64,
                            *d_dt.device_ptr() as u64,
                            n_nkh_j,
                            *d_j_desc.device_ptr() as u64,
                            0u64,
                        ),
                    )
                    .unwrap();
            }
            let d_path_init = dev.htod_sync_copy(&[0i32, 1, 2, 3]).unwrap();
            unsafe {
                f("gdn_journal_append_path_b")
                    .launch(
                        LaunchConfig { grid_dim: (j_init as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (
                            *d_j_qkv.device_ptr() as u64,
                            *d_j_bg.device_ptr() as u64,
                            *d_qkv.device_ptr() as u64,
                            *d_bg_out.device_ptr() as u64,
                            *d_path_init.device_ptr() as u64,
                            0i32,
                            (j_init as i32) | ((nh as i32) << 16),
                            conv_dim as i32,
                            (MAX_VERIFY * conv_dim) as i32,
                            (MAX_VERIFY * nh * 2) as i32,
                            (GDN_JOURNAL_CAP * conv_dim) as i32,
                            (GDN_JOURNAL_CAP * nh * 2) as i32,
                        ),
                    )
                    .unwrap();
            }
            // Now j_len[0] = j_init (4), while d_s_j[0] is STILL h_s0!
            let mut j_lens_host = vec![0i32; GDN_JOURNAL_MAX_SLOTS];
            j_lens_host[0] = j_init as i32;
            let d_j_lens_live = dev.htod_sync_copy(&j_lens_host).unwrap();
            let d_j_desc_live = dev
                .htod_sync_copy(&[
                    *d_bg_out.device_ptr() as u64,
                    *d_j_qkv.device_ptr() as u64,
                    *d_j_bg.device_ptr() as u64,
                    *d_j_lens_live.device_ptr() as u64,
                ])
                .unwrap();

            // Step B: run delta_step_tree_dfs_ro on tokens [j_init .. j_init + tree_m) WITH j_len=4!
            let par_packed: Vec<i32> = tree2_12.iter().map(|&p| (p as u32 & 0xFFFF) as i32).collect();
            let d_par = dev.htod_sync_copy(&par_packed).unwrap();
            let d_core_tree = dev.alloc_zeros::<bf16>(tree_m * nh * vd).unwrap();
            let n_nkh_tree = (tree_m as i32 & 0xFFFF) | (1i32 << 16) | ((nkh as i32 & 0xFF) << 24);
            unsafe {
                f("delta_step_tree_dfs_ro")
                    .launch(
                        LaunchConfig {
                            grid_dim: ((nh * nchunk) as u32, 1, 1),
                            block_dim: (kd as u32, 1, 1),
                            shared_mem_bytes: (2048 + 16384) as u32,
                        },
                        (
                            *d_core_tree.device_ptr() as u64,
                            *d_qkv.device_ptr() as u64 + (j_init * conv_dim * 2) as u64,
                            *d_s_j.device_ptr() as u64,
                            *d_b.device_ptr() as u64 + (j_init * nh * 2) as u64,
                            *d_a.device_ptr() as u64 + (j_init * nh * 2) as u64,
                            stride_pack,
                            kd_vd,
                            *d_alog.device_ptr() as u64,
                            *d_dt.device_ptr() as u64,
                            n_nkh_tree,
                            *d_j_desc_live.device_ptr() as u64,
                            *d_par.device_ptr() as u64,
                        ),
                    )
                    .unwrap();
            }

            // Step C: append non-contiguous Branch-B accepted path [0, 8, 9, 10] and flush with ckpt at k=2 -> slot 1!
            let d_acc_path = dev.htod_sync_copy(&acc_path).unwrap();
            unsafe {
                f("gdn_journal_append_path_b")
                    .launch(
                        LaunchConfig { grid_dim: (acc_path.len() as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (
                            *d_j_qkv.device_ptr() as u64,
                            *d_j_bg.device_ptr() as u64,
                            *d_qkv.device_ptr() as u64 + (j_init * conv_dim * 2) as u64,
                            *d_bg_out.device_ptr() as u64,
                            *d_acc_path.device_ptr() as u64,
                            (j_init as i32) << 16,
                            (acc_path.len() as i32) | ((nh as i32) << 16),
                            conv_dim as i32,
                            (MAX_VERIFY * conv_dim) as i32,
                            (MAX_VERIFY * nh * 2) as i32,
                            (GDN_JOURNAL_CAP * conv_dim) as i32,
                            (GDN_JOURNAL_CAP * nh * 2) as i32,
                        ),
                    )
                    .unwrap();
            }
            let d_s_ptrs = dev.htod_sync_copy(&[*d_s_j.device_ptr() as u64]).unwrap();
            let ckpt_packed = (((j_init + ckpt_k) as i32) << 16) | 1i32; // dst_slot = 1
            let d_cmeta = dev
                .htod_sync_copy(&[0i32, (j_init + acc_path.len()) as i32, 0, 0, ckpt_packed])
                .unwrap();
            let kd_vd_nkh = (kd as i32 & 0xFFF) | ((vd as i32 & 0xFFF) << 12) | ((nkh as i32 & 0xFF) << 24);
            unsafe {
                f("delta_step_commit_forest_b")
                    .launch(
                        LaunchConfig {
                            grid_dim: ((nh * nchunk) as u32, 1, 1),
                            block_dim: (kd as u32, 1, 1),
                            shared_mem_bytes: smem_reg,
                        },
                        (
                            *d_s_ptrs.device_ptr() as u64,
                            *d_qkv.device_ptr() as u64,
                            *d_bg_out.device_ptr() as u64,
                            *d_j_qkv.device_ptr() as u64,
                            *d_j_bg.device_ptr() as u64,
                            *d_cmeta.device_ptr() as u64,
                            conv_dim as i32,
                            (MAX_VERIFY * conv_dim) as i32,
                            (MAX_VERIFY * nh * 2) as i32,
                            (GDN_JOURNAL_CAP * conv_dim) as i32,
                            (GDN_JOURNAL_CAP * nh * 2) as i32,
                            kd_vd_nkh,
                        ),
                    )
                    .unwrap();
            }
            dev.synchronize().unwrap();

            let got_tree_core: Vec<u16> = dev.dtoh_sync_copy(&d_core_tree).unwrap().iter().map(|x| x.to_bits()).collect();
            for (k, &col) in acc_path.iter().enumerate() {
                let slice = &got_tree_core[col as usize * nh * vd..(col as usize + 1) * nh * vd];
                assert_eq!(slice, oracle_cores[k].as_slice(), "Branch-B path[{k}] (col={col}) core mismatch vs delta_step_b!");
            }
            let got_s_2slots = dev.dtoh_sync_copy(&d_s_j).unwrap();
            assert_eq!(&got_s_2slots[..s_elems], oracle_final_s.as_slice(), "Flushed final s_state mismatch vs delta_step_b!");
            assert_eq!(&got_s_2slots[s_elems..2 * s_elems], oracle_ckpt_s.as_slice(), "Mid-path ring ckpt s_state mismatch vs delta_step_b!");
            eprintln!("GDN_DFS_JOURNAL_PATH_COMMIT j_init={j_init} path={acc_path:?} ckpt_k={ckpt_k} core+s_final+s_ckpt 0-ULP BIT-EXACT PASS");
        }

        // ---- Live GB10 Wall-Clock Speedup: M=13 multi-fork tree (32 heads, 128x128) old mid_s vs Light-First DFS ----
        {
            let m = multi_13.len();
            let par_packed: Vec<i32> = multi_13.iter().map(|&p| (p as u32 & 0xFFFF) as i32).collect();
            let d_par = dev.htod_sync_copy(&par_packed).unwrap();
            let d_s_old = dev.htod_sync_copy(&h_s0).unwrap();
            let d_s_new = dev.htod_sync_copy(&h_s0).unwrap();
            let d_mid_s = dev.alloc_zeros::<f32>(m * s_elems).unwrap();
            let d_core = dev.alloc_zeros::<bf16>(m * nh * vd).unwrap();
            let n_nkh_old = (m as i32 & 0xFFFFFF) | ((nkh as i32 & 0xFF) << 24);
            let n_nkh_new = (m as i32 & 0xFFFF) | (2i32 << 16) | ((nkh as i32 & 0xFF) << 24);
            let run_old = || unsafe {
                f("delta_step_prefill")
                    .launch(
                        LaunchConfig { grid_dim: ((nh * nchunk) as u32, 1, 1), block_dim: (kd as u32, 1, 1), shared_mem_bytes: smem_reg },
                        (*d_core.device_ptr() as u64, *d_qkv.device_ptr() as u64, *d_s_old.device_ptr() as u64,
                         *d_b.device_ptr() as u64, *d_a.device_ptr() as u64, stride_pack, kd_vd,
                         *d_alog.device_ptr() as u64, *d_dt.device_ptr() as u64, n_nkh_old,
                         *d_mid_s.device_ptr() as u64, *d_par.device_ptr() as u64),
                    )
                    .unwrap();
            };
            let run_new = || unsafe {
                f("delta_step_tree_dfs_ro")
                    .launch(
                        LaunchConfig { grid_dim: ((nh * nchunk) as u32, 1, 1), block_dim: (kd as u32, 1, 1), shared_mem_bytes: (2048 + 2 * 16384) as u32 },
                        (*d_core.device_ptr() as u64, *d_qkv.device_ptr() as u64, *d_s_new.device_ptr() as u64,
                         *d_b.device_ptr() as u64, *d_a.device_ptr() as u64, stride_pack, kd_vd,
                         *d_alog.device_ptr() as u64, *d_dt.device_ptr() as u64, n_nkh_new,
                         0u64, *d_par.device_ptr() as u64),
                    )
                    .unwrap();
            };
            for _ in 0..5 { run_old(); run_new(); }
            dev.synchronize().unwrap();
            let t0 = Instant::now();
            for _ in 0..30 { run_old(); }
            dev.synchronize().unwrap();
            let old_us = t0.elapsed().as_secs_f64() * 1e6 / 30.0;
            let t1 = Instant::now();
            for _ in 0..30 { run_new(); }
            dev.synchronize().unwrap();
            let new_us = t1.elapsed().as_secs_f64() * 1e6 / 30.0;
            eprintln!(
                "GDN_DFS_SPEED_32H M={m} old_mid_s={old_us:.1}us dfs_ro={new_us:.1}us speedup={:.2}x (30-layer est: {:.2}ms -> {:.2}ms) PASS",
                old_us / new_us.max(1e-3),
                old_us * 30.0 / 1000.0,
                new_us * 30.0 / 1000.0,
            );
        }
    }

    /// Live GB10 GPU parity & speed test for Path-B Trunk + Df2Round UMA-HiDraft (`21_hidraft.cuh`):
    /// validates QSA page scoring, dense-GQA 64-tok page-mean prefill+update+scoring, cross-stride
    /// rolling Q=8 commit, deterministic chronological top-24+512 selection, pre-RoPE FP8 archive,
    /// HEAD-MAJOR contiguous-RoPE pack (`+2048`), AND native SWA modulo restore (`-2048`).
    #[test]
    fn df2_hidraft_qsa_and_mean_archive_reposition_parity() {
        use cudarc::driver::{CudaDevice, DevicePtr, LaunchAsync, LaunchConfig};
        use cudarc::nvrtc::Ptx;
        use half::bf16;
        use std::time::Instant;

        let dev = CudaDevice::new(0).expect("CUDA device 0");
        let ptx = Ptx::from_src(crate::ptx_embed::GPU_BATCH);
        dev.load_ptx(
            ptx,
            "hidraft_test",
            &[
                "hidraft_record_qsa_pages_b",
                "hidraft_k_page_mean_prefill_b",
                "hidraft_k_page_mean_update_b",
                "hidraft_score_pages_from_mean_b",
                "hidraft_commit_page_scores_b",
                "df2_archive_kv_fp8_b",
                "df2_hidraft_select_pages_b",
                "df2_hidraft_pack_ring_b",
            ],
        )
        .expect("load hidraft kernels");
        let f = |name: &str| dev.get_func("hidraft_test", name).unwrap();

        let ctx_len: usize = 32768;
        let nh: usize = 16;
        let nkv: usize = 4;
        let hd: usize = 128;
        let eff_len: usize = 2048;
        let ring_stride: usize = 2064;
        let page_stride: usize = ctx_len / 64; // 512
        let stage_stride: usize = page_stride + 64; // 576 (deliberately != page_stride)
        let needles: [usize; 24] = [
            1, 8, 19, 33, 47, 62, 81, 103, 127, 149, 173, 199,
            222, 248, 271, 297, 323, 350, 377, 404, 431, 455, 480, 502,
        ];

        // ---- (A) QSA middle-layer score reduction parity ----
        {
            let batch = 4usize;
            let ratio = 4usize;
            let nblk_stride = ctx_len / ratio;
            let mut h_qsa = vec![0.0f32; batch * nblk_stride];
            for q in 0..batch {
                for &pg in &needles {
                    for b in 0..(64 / ratio) {
                        h_qsa[q * nblk_stride + pg * (64 / ratio) + b] = 1.5 + q as f32 * 0.5;
                    }
                }
            }
            let d_qsa = dev.htod_sync_copy(&h_qsa).unwrap();
            let d_pos = dev.htod_sync_copy(&vec![(ctx_len - 1) as i32; batch]).unwrap();
            let d_stage = dev.alloc_zeros::<f32>(batch * stage_stride).unwrap();
            unsafe {
                f("hidraft_record_qsa_pages_b")
                    .launch(
                        LaunchConfig {
                            grid_dim: (batch as u32, stage_stride.div_ceil(8) as u32, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (
                            *d_qsa.device_ptr() as u64,
                            *d_pos.device_ptr() as u64,
                            *d_stage.device_ptr() as u64,
                            batch as i32,
                            nblk_stride as i32,
                            stage_stride as i32,
                            ratio as i32,
                        ),
                    )
                    .unwrap();
            }
            dev.synchronize().unwrap();
            let got_stage = dev.dtoh_sync_copy(&d_stage).unwrap();
            for q in 0..batch {
                let exp_needle = (1.5 + q as f32 * 0.5) * (64 / ratio) as f32;
                for &pg in &needles {
                    let v = got_stage[q * stage_stride + pg];
                    assert!((v - exp_needle).abs() < 1e-4, "QSA stage q={q} pg={pg} got {v} != {exp_needle}");
                }
                assert_eq!(got_stage[q * stage_stride + 0], 0.0f32);
            }
        }

        // ---- (B) Dense-GQA 64-tok page-mean prefill + incremental update + page scoring ----
        let d_k_mean = dev.alloc_zeros::<bf16>(nkv * page_stride * hd).unwrap();
        let d_stage = dev.alloc_zeros::<f32>(8 * stage_stride).unwrap();
        let d_score_ring = dev.alloc_zeros::<f32>(8 * page_stride).unwrap();
        let d_hd_pos = dev.alloc_zeros::<i32>(eff_len).unwrap();
        {
            // Prefill 32,704 tokens (pages 0..511), then incremental-update page 511 (64 tokens)
            let pf_n = ctx_len - 64;
            let mut h_k_pf = vec![bf16::ZERO; pf_n * nkv * hd];
            let mut is_needle = vec![false; page_stride];
            for &pg in &needles { is_needle[pg] = true; }
            for pos in 0..pf_n {
                let pg = pos >> 6;
                for h in 0..nkv {
                    let base = (pos * nkv + h) * hd;
                    for d in 0..hd {
                        let val = if is_needle[pg] {
                            if d == 0 { 3.0 } else { 0.05 * ((pos + d) as f32 * 0.01).sin() }
                        } else {
                            if d == 1 { 0.25 } else { 0.01 * ((pos + d) as f32 * 0.01).cos() }
                        };
                        h_k_pf[base + d] = bf16::from_f32(val);
                    }
                }
            }
            let d_k_pf = dev.htod_sync_copy(&h_k_pf).unwrap();
            let n_pg = pf_n / 64;
            unsafe {
                f("hidraft_k_page_mean_prefill_b")
                    .launch(
                        LaunchConfig { grid_dim: ((n_pg * nkv) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (*d_k_pf.device_ptr() as u64, *d_k_mean.device_ptr() as u64,
                         0i32, 0i32, pf_n as i32, nkv as i32, hd as i32, page_stride as i32, (nkv * hd) as i32),
                    )
                    .unwrap();
            }
            // Incremental update of final page 511 in 8-token chunks (verifies race-free running mean!)
            for off in (0..64).step_by(8) {
                let mut h_ku = vec![bf16::ZERO; 8 * nkv * hd];
                let mut h_pu = vec![0i32; 8];
                for c in 0..8 {
                    let pos = pf_n + off + c;
                    h_pu[c] = pos as i32;
                    for h in 0..nkv {
                        h_ku[(c * nkv + h) * hd + 2] = bf16::from_f32((off + c + 1) as f32 * 0.1);
                    }
                }
                let d_ku = dev.htod_sync_copy(&h_ku).unwrap();
                let d_pu = dev.htod_sync_copy(&h_pu).unwrap();
                let d_su = dev.htod_sync_copy(&vec![0i32; 8]).unwrap();
                unsafe {
                    f("hidraft_k_page_mean_update_b")
                        .launch(
                            LaunchConfig { grid_dim: (nkv as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                            (*d_ku.device_ptr() as u64, *d_k_mean.device_ptr() as u64,
                             *d_pu.device_ptr() as u64, *d_su.device_ptr() as u64,
                             8i32, nkv as i32, hd as i32, page_stride as i32, (nkv * hd) as i32),
                        )
                        .unwrap();
                }
            }
            dev.synchronize().unwrap();
            // Verify page 511 incremental BF16 running mean matches CPU BF16 oracle (0-ULP) and is within 3% of exact 3.25
            let got_km = dev.dtoh_sync_copy(&d_k_mean).unwrap();
            let got_p511 = got_km[511 * hd + 2].to_f32();
            let mut ref_m = bf16::ZERO;
            for r in 0..64 {
                let kv = bf16::from_f32((r + 1) as f32 * 0.1).to_f32();
                ref_m = if r == 0 {
                    bf16::from_f32(kv)
                } else {
                    let old_m = ref_m.to_f32();
                    bf16::from_f32(old_m + (kv - old_m) * (1.0f32 / (r + 1) as f32))
                };
            }
            assert_eq!(got_km[511 * hd + 2].to_bits(), ref_m.to_bits(), "Incremental page 511 BF16 running mean mismatch");
            assert!((got_p511 - 3.25).abs() < 0.15, "Incremental page 511 mean too far from 3.25: {got_p511}");

            // Score 8 query columns pointing along d=0 (aligns with the 24 needle pages!)
            let mut h_q = vec![bf16::ZERO; 8 * nh * hd];
            for col in 0..8 {
                for h in 0..nh {
                    h_q[(col * nh + h) * hd + 0] = bf16::from_f32(2.0);
                }
            }
            let d_q = dev.htod_sync_copy(&h_q).unwrap();
            let d_qp = dev.htod_sync_copy(&vec![(ctx_len - 1) as i32; 8]).unwrap();
            let d_qs = dev.htod_sync_copy(&vec![0i32; 8]).unwrap();
            let nh_nkv = ((nh as i32) << 16) | (nkv as i32);
            let q_scale = 1.0f32 / (hd as f32).sqrt();
            // `hidraft_score_pages_from_mean_b` uses `ht.page_stride` for both `k_page_mean` and `stage_scores`.
            unsafe {
                f("hidraft_score_pages_from_mean_b")
                    .launch(
                        LaunchConfig {
                            grid_dim: (8u32, page_stride.div_ceil(8) as u32, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (*d_q.device_ptr() as u64, *d_k_mean.device_ptr() as u64,
                         *d_qp.device_ptr() as u64, *d_qs.device_ptr() as u64,
                         *d_stage.device_ptr() as u64,
                         8i32, nh_nkv, hd as i32, page_stride as i32, (nh * hd) as i32, q_scale),
                    )
                    .unwrap();
            }
            let acc_cols = [0i32, 3, 6];
            let d_acc = dev.htod_sync_copy(&acc_cols).unwrap();
            unsafe {
                f("hidraft_commit_page_scores_b")
                    .launch(
                        LaunchConfig {
                            grid_dim: (acc_cols.len() as u32, page_stride.div_ceil(256) as u32, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (*d_stage.device_ptr() as u64, *d_acc.device_ptr() as u64,
                         *d_score_ring.device_ptr() as u64,
                         acc_cols.len() as i32, 0i32, page_stride as i32, page_stride as i32, page_stride as i32),
                    )
                    .unwrap();
                f("df2_hidraft_select_pages_b")
                    .launch(
                        LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (*d_score_ring.device_ptr() as u64, *d_hd_pos.device_ptr() as u64,
                         ctx_len as i32, acc_cols.len() as i32, page_stride as i32),
                    )
                    .unwrap();
            }
            dev.synchronize().unwrap();
            let got_pos = dev.dtoh_sync_copy(&d_hd_pos).unwrap();
            for (pi, &pg) in needles.iter().enumerate() {
                for j in 0..64 {
                    assert_eq!(got_pos[pi * 64 + j], (pg * 64 + j) as i32, "DF2 HiDraft needle slot mismatch");
                }
            }
            for r in 0..512 {
                assert_eq!(got_pos[1536 + r], (ctx_len - 512 + r) as i32, "DF2 HiDraft local slot mismatch");
            }
        }

        // ---- (C) Pre-RoPE FP8 archive + HEAD-MAJOR contiguous pack (+2048) + native restore (-2048) ----
        let half = hd / 2;
        let rope_theta: f64 = 1_000_000.0;
        let mut h_cos = vec![0.0f32; ctx_len * hd];
        let mut h_sin = vec![0.0f32; ctx_len * hd];
        for p in 0..ctx_len {
            for j in 0..half {
                let freq = rope_theta.powf(-2.0 * j as f64 / hd as f64);
                let (sv, cv) = ((p as f64) * freq).sin_cos();
                h_cos[p * hd + j] = cv as f32;
                h_sin[p * hd + j] = sv as f32;
            }
        }
        let d_cos = dev.htod_sync_copy(&h_cos).unwrap();
        let d_sin = dev.htod_sync_copy(&h_sin).unwrap();

        let d_arch_k_fp8 = dev.alloc_zeros::<u8>(ctx_len * nkv * hd).unwrap();
        let d_arch_k_sc = dev.alloc_zeros::<u16>(ctx_len * nkv).unwrap();
        let d_arch_v_fp8 = dev.alloc_zeros::<u8>(ctx_len * nkv * hd).unwrap();
        let d_arch_v_sc = dev.alloc_zeros::<u16>(ctx_len * nkv).unwrap();
        let d_k_ring = dev.alloc_zeros::<bf16>(nkv * ring_stride * hd).unwrap();
        let d_v_ring = dev.alloc_zeros::<bf16>(nkv * ring_stride * hd).unwrap();

        let mut h_kc = vec![bf16::ZERO; ctx_len * nkv * hd];
        let mut h_vc = vec![bf16::ZERO; ctx_len * nkv * hd];
        for p in 0..ctx_len {
            for h in 0..nkv {
                let base = (p * nkv + h) * hd;
                for d in 0..hd {
                    h_kc[base + d] = bf16::from_f32(((p as f32 * 0.013) + (h as f32 * 0.9) + (d as f32 * 0.11)).sin() * 1.5);
                    h_vc[base + d] = bf16::from_f32(((p as f32 * 0.019) - (h as f32 * 0.6) + (d as f32 * 0.07)).cos() * 1.2);
                }
            }
        }
        let d_kc_chunk = dev.alloc_zeros::<bf16>(2048 * nkv * hd).unwrap();
        let d_vc_chunk = dev.alloc_zeros::<bf16>(2048 * nkv * hd).unwrap();
        let mut d_pos_chunk = dev.alloc_zeros::<i32>(2048).unwrap();
        for off in (0..ctx_len).step_by(2048) {
            let e0 = off * nkv * hd;
            let e1 = (off + 2048) * nkv * hd;
            unsafe {
                cudarc::driver::result::memcpy_htod_sync(*d_kc_chunk.device_ptr(), &h_kc[e0..e1]).unwrap();
                cudarc::driver::result::memcpy_htod_sync(*d_vc_chunk.device_ptr(), &h_vc[e0..e1]).unwrap();
            }
            let hp: Vec<i32> = (off..off + 2048).map(|p| p as i32).collect();
            dev.htod_sync_copy_into(&hp, &mut d_pos_chunk).unwrap();
            unsafe {
                f("df2_archive_kv_fp8_b")
                    .launch(
                        LaunchConfig { grid_dim: ((2048 * nkv) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                        (*d_kc_chunk.device_ptr() as u64, *d_vc_chunk.device_ptr() as u64,
                         *d_arch_k_fp8.device_ptr() as u64, *d_arch_k_sc.device_ptr() as u64,
                         *d_arch_v_fp8.device_ptr() as u64, *d_arch_v_sc.device_ptr() as u64,
                         *d_pos_chunk.device_ptr() as u64,
                         2048i32, nkv as i32, hd as i32, ctx_len as i32),
                    )
                    .unwrap();
            }
        }

        let nkv_hd = ((nkv as i32) << 16) | (hd as i32);
        // Contiguous HiDraft pack (+2048)
        unsafe {
            f("df2_hidraft_pack_ring_b")
                .launch(
                    LaunchConfig { grid_dim: ((eff_len * nkv) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                    (*d_arch_k_fp8.device_ptr() as u64, *d_arch_k_sc.device_ptr() as u64,
                     *d_arch_v_fp8.device_ptr() as u64, *d_arch_v_sc.device_ptr() as u64,
                     *d_hd_pos.device_ptr() as u64, *d_cos.device_ptr() as u64, *d_sin.device_ptr() as u64,
                     *d_k_ring.device_ptr() as u64, *d_v_ring.device_ptr() as u64,
                     eff_len as i32, nkv_hd, ring_stride as i32),
                )
                .unwrap();
        }
        dev.synchronize().unwrap();
        let got_pos = dev.dtoh_sync_copy(&d_hd_pos).unwrap();
        let got_kr = dev.dtoh_sync_copy(&d_k_ring).unwrap();
        let got_vr = dev.dtoh_sync_copy(&d_v_ring).unwrap();
        let mut dot_k = 0.0f64; let mut nk_a = 0.0f64; let mut nk_b = 0.0f64;
        let mut dot_v = 0.0f64; let mut nv_a = 0.0f64; let mut nv_b = 0.0f64;
        for slot in [0usize, 63, 64, 512, 1535, 1536, 2047] {
            let src_pos = got_pos[slot] as usize;
            for h in 0..nkv {
                let sbase = (src_pos * nkv + h) * hd;
                let rbase = (h * ring_stride + slot) * hd; // HEAD-MAJOR!
                for d in 0..hd {
                    let j = if d < half { d } else { d - half };
                    let cv = h_cos[slot * hd + j] as f64;
                    let sv = h_sin[slot * hd + j] as f64;
                    let x1 = h_kc[sbase + j].to_f32() as f64;
                    let x2 = h_kc[sbase + j + half].to_f32() as f64;
                    let ref_k = if d < half { x1 * cv - x2 * sv } else { x2 * cv + x1 * sv };
                    let g_k = got_kr[rbase + d].to_f32() as f64;
                    dot_k += ref_k * g_k; nk_a += ref_k * ref_k; nk_b += g_k * g_k;

                    let ref_v = h_vc[sbase + d].to_f32() as f64;
                    let g_v = got_vr[rbase + d].to_f32() as f64;
                    dot_v += ref_v * g_v; nv_a += ref_v * ref_v; nv_b += g_v * g_v;
                }
            }
        }
        let cos_k = dot_k / (nk_a.sqrt() * nk_b.sqrt());
        let cos_v = dot_v / (nv_a.sqrt() * nv_b.sqrt());
        assert!(cos_k >= 0.998, "DF2 HiDraft contiguous-RoPE K cos_sim too low: {cos_k:.6}");
        assert!(cos_v >= 0.998, "DF2 HiDraft V cos_sim too low: {cos_v:.6}");

        // Native SWA modulo restore (-2048): positions [30720..32768) -> row = pos & 2047, rope = pos
        let restore_pos: Vec<i32> = ((ctx_len - eff_len)..ctx_len).map(|p| p as i32).collect();
        let d_restore_pos = dev.htod_sync_copy(&restore_pos).unwrap();
        unsafe {
            f("df2_hidraft_pack_ring_b")
                .launch(
                    LaunchConfig { grid_dim: ((eff_len * nkv) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                    (*d_arch_k_fp8.device_ptr() as u64, *d_arch_k_sc.device_ptr() as u64,
                     *d_arch_v_fp8.device_ptr() as u64, *d_arch_v_sc.device_ptr() as u64,
                     *d_restore_pos.device_ptr() as u64, *d_cos.device_ptr() as u64, *d_sin.device_ptr() as u64,
                     *d_k_ring.device_ptr() as u64, *d_v_ring.device_ptr() as u64,
                     -(eff_len as i32), nkv_hd, ring_stride as i32),
                )
                .unwrap();
        }
        dev.synchronize().unwrap();
        let got_kr_nat = dev.dtoh_sync_copy(&d_k_ring).unwrap();
        let mut dot_nat = 0.0f64; let mut nn_a = 0.0f64; let mut nn_b = 0.0f64;
        for src_pos in [30720usize, 31000, 32000, 32767] {
            let dst_row = src_pos & 2047;
            for h in 0..nkv {
                let sbase = (src_pos * nkv + h) * hd;
                let rbase = (h * ring_stride + dst_row) * hd;
                for d in 0..hd {
                    let j = if d < half { d } else { d - half };
                    let cv = h_cos[src_pos * hd + j] as f64;
                    let sv = h_sin[src_pos * hd + j] as f64;
                    let x1 = h_kc[sbase + j].to_f32() as f64;
                    let x2 = h_kc[sbase + j + half].to_f32() as f64;
                    let ref_k = if d < half { x1 * cv - x2 * sv } else { x2 * cv + x1 * sv };
                    let g_k = got_kr_nat[rbase + d].to_f32() as f64;
                    dot_nat += ref_k * g_k; nn_a += ref_k * ref_k; nn_b += g_k * g_k;
                }
            }
        }
        let cos_nat = dot_nat / (nn_a.sqrt() * nn_b.sqrt());
        assert!(cos_nat >= 0.998, "DF2 HiDraft native SWA restore K cos_sim too low: {cos_nat:.6}");

        // Benchmark live GB10 select + 5-layer pack_ring latency
        for _ in 0..5 {
            unsafe {
                f("df2_hidraft_select_pages_b")
                    .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (*d_score_ring.device_ptr() as u64, *d_hd_pos.device_ptr() as u64, ctx_len as i32, 3i32, page_stride as i32))
                    .unwrap();
                for _ in 0..5 {
                    f("df2_hidraft_pack_ring_b")
                        .launch(LaunchConfig { grid_dim: ((eff_len * nkv) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                            (*d_arch_k_fp8.device_ptr() as u64, *d_arch_k_sc.device_ptr() as u64,
                             *d_arch_v_fp8.device_ptr() as u64, *d_arch_v_sc.device_ptr() as u64,
                             *d_hd_pos.device_ptr() as u64, *d_cos.device_ptr() as u64, *d_sin.device_ptr() as u64,
                             *d_k_ring.device_ptr() as u64, *d_v_ring.device_ptr() as u64,
                             eff_len as i32, nkv_hd, ring_stride as i32))
                        .unwrap();
                }
            }
        }
        dev.synchronize().unwrap();
        let t0 = Instant::now();
        for _ in 0..50 {
            unsafe {
                f("df2_hidraft_select_pages_b")
                    .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (*d_score_ring.device_ptr() as u64, *d_hd_pos.device_ptr() as u64, ctx_len as i32, 3i32, page_stride as i32))
                    .unwrap();
                for _ in 0..5 {
                    f("df2_hidraft_pack_ring_b")
                        .launch(LaunchConfig { grid_dim: ((eff_len * nkv) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                            (*d_arch_k_fp8.device_ptr() as u64, *d_arch_k_sc.device_ptr() as u64,
                             *d_arch_v_fp8.device_ptr() as u64, *d_arch_v_sc.device_ptr() as u64,
                             *d_hd_pos.device_ptr() as u64, *d_cos.device_ptr() as u64, *d_sin.device_ptr() as u64,
                             *d_k_ring.device_ptr() as u64, *d_v_ring.device_ptr() as u64,
                             eff_len as i32, nkv_hd, ring_stride as i32))
                        .unwrap();
                }
            }
        }
        dev.synchronize().unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
        eprintln!(
            "DF2_HIDRAFT_32K_PARITY_SPEED ctx={ctx_len} cos_k={cos_k:.6} cos_v={cos_v:.6} cos_nat={cos_nat:.6} select_pack_5L={us:.1}us PASS"
        );
    }

    #[test]
    fn certunda_fa_tc_prefill_parity_and_chunk_invariance() {
        use cudarc::driver::{CudaDevice, DevicePtr};
        use cudarc::driver::sys;
        let dev = CudaDevice::new(0).expect("CUDA device 0");
        let f_fa = crate::gpu::pool::fa_tc_raw_fn().expect("attn_prefill_fa_b");

        let mut rng = 0xC327_0D4Au64;
        let mut next_f32 = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 2.0
        };

        for &hd in &[128usize, 256usize] {
            let (n_tot, nh, nkv, g) = (96usize, 8usize, 2usize, 4usize);
            let stride = n_tot;
            let q_h: Vec<half::bf16> = (0..n_tot * nh * hd).map(|_| half::bf16::from_f32(next_f32())).collect();
            let k_h: Vec<half::bf16> = (0..nkv * stride * hd).map(|_| half::bf16::from_f32(next_f32())).collect();
            let v_h: Vec<half::bf16> = (0..nkv * stride * hd).map(|_| half::bf16::from_f32(next_f32())).collect();

            let q_u16: Vec<u16> = q_h.iter().map(|x| x.to_bits()).collect();
            let k_u16: Vec<u16> = k_h.iter().map(|x| x.to_bits()).collect();
            let v_u16: Vec<u16> = v_h.iter().map(|x| x.to_bits()).collect();
            let d_q = dev.htod_sync_copy(&q_u16).unwrap();
            let d_k = dev.htod_sync_copy(&k_u16).unwrap();
            let d_v = dev.htod_sync_copy(&v_u16).unwrap();
            let d_out_full = dev.alloc_zeros::<u16>(n_tot * nh * hd).unwrap();
            let d_out_tail = dev.alloc_zeros::<u16>((n_tot / 2) * nh * hd).unwrap();

            let launch_fa = |q_ptr: u64, out_ptr: u64, n: usize, pos_start: usize| {
                let br_t = 96 / g;
                let gx = n.div_ceil(br_t) as u32;
                let gy = nkv as u32;
                let smem = (4 * 32 * hd * 2) as u32;
                let mut a_q = q_ptr;
                let mut a_k = *d_k.device_ptr() as u64;
                let mut a_v = *d_v.device_ptr() as u64;
                let mut a_o = out_ptr;
                let mut a_n = n as i32;
                let mut a_nh = nh as i32;
                let mut a_nkv = nkv as i32;
                let mut a_hd = hd as i32;
                let mut a_st = stride as i32;
                let mut a_ps = pos_start as i32;
                let mut a_g = g as i32;
                let mut params: [*mut std::ffi::c_void; 11] = [
                    &mut a_q as *mut _ as *mut _,
                    &mut a_k as *mut _ as *mut _,
                    &mut a_v as *mut _ as *mut _,
                    &mut a_o as *mut _ as *mut _,
                    &mut a_n as *mut _ as *mut _,
                    &mut a_nh as *mut _ as *mut _,
                    &mut a_nkv as *mut _ as *mut _,
                    &mut a_hd as *mut _ as *mut _,
                    &mut a_st as *mut _ as *mut _,
                    &mut a_ps as *mut _ as *mut _,
                    &mut a_g as *mut _ as *mut _,
                ];
                let r = unsafe {
                    sys::cuLaunchKernel(
                        f_fa, gx, gy, 1, 192, 1, 1, smem, std::ptr::null_mut(),
                        params.as_mut_ptr(), std::ptr::null_mut(),
                    )
                };
                assert_eq!(r, sys::CUresult::CUDA_SUCCESS, "cuLaunchKernel attn_prefill_fa_b failed");
            };

            launch_fa(*d_q.device_ptr() as u64, *d_out_full.device_ptr() as u64, n_tot, 0);
            let q_tail_ptr = (*d_q.device_ptr() as u64) + ((n_tot / 2) * nh * hd * 2) as u64;
            launch_fa(q_tail_ptr, *d_out_tail.device_ptr() as u64, n_tot / 2, n_tot / 2);
            dev.synchronize().unwrap();

            let out_full = dev.dtoh_sync_copy(&d_out_full).unwrap();
            let out_tail = dev.dtoh_sync_copy(&d_out_tail).unwrap();

            // 1. Exact bitwise chunk-split invariance: tokens 48..96 must match bit-for-bit!
            let half_off = (n_tot / 2) * nh * hd;
            assert_eq!(
                &out_full[half_off..], &out_tail[..],
                "Certunda attn_prefill_fa_b hd={hd} must be bit-identical across chunk boundaries!"
            );

            // 2. Accuracy vs exact FP64 causal attention across all 96 tokens & 8 heads
            let scale = 1.0f64 / (hd as f64).sqrt();
            let mut err2 = 0.0f64;
            let mut ref2 = 0.0f64;
            for t in 0..n_tot {
                for h in 0..nh {
                    let kvh = h / g;
                    let qb = (t * nh + h) * hd;
                    let mut scores = Vec::with_capacity(t + 1);
                    let mut mx = f64::NEG_INFINITY;
                    for s in 0..=t {
                        let kb = (kvh * stride + s) * hd;
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += (q_h[qb + d].to_f32() as f64) * (k_h[kb + d].to_f32() as f64);
                        }
                        let sc = dot * scale;
                        if sc > mx { mx = sc; }
                        scores.push(sc);
                    }
                    let mut sum = 0.0f64;
                    for sc in &mut scores { *sc = (*sc - mx).exp(); sum += *sc; }
                    for d in 0..hd {
                        let mut acc = 0.0f64;
                        for s in 0..=t {
                            let vb = (kvh * stride + s) * hd + d;
                            acc += (scores[s] / sum) * (v_h[vb].to_f32() as f64);
                        }
                        let got = half::bf16::from_bits(out_full[qb + d]).to_f32() as f64;
                        let diff = got - acc;
                        err2 += diff * diff;
                        ref2 += acc * acc;
                    }
                }
            }
            let rel_l2 = (err2 / ref2.max(1e-30)).sqrt();
            assert!(rel_l2 < 5e-3, "Certunda attn_prefill_fa_b hd={hd} rel_l2={rel_l2:.4e} >= 5e-3");
            eprintln!("CERTUNDA_FA_TC_PREFILL hd={hd} rel_l2={rel_l2:.3e} chunk_split_bitwise=OK");
        }
    }
}

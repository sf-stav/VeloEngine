//! `nemochonk::gpu::weights` — `ShardReader`-backed parallel GPU weight loader for NemoChonk
//! (`Nano-95B` & `Flash-422B`), supporting BOTH:
//!   - Stock upstream OCP `MXFP4` (`4.25 bpw`, `"mx1"` pre-interleaved m-tile slabs)
//!   - `VeloQ1` 2-matrix clamped-`ReLU²` `TFP5` v5 (`pw_v5_tables.bin` + `moe_L*.tffp5` + `moe_mtp.tffp5`)
//! with lossless `bf12` B32 dense auto-packing (`-25%` VRAM & DRAM BW, 0-ULP exact to BF16) and
//! 2 MiB-page CUDA `VmmArena` (`WeightBuf<T>`).

use crate::nemochonk::config::{
    FfnKind, MixerKind, NemoChonkConfig, NemoChonkDenseDtype, NemoChonkIndex, NemoChonkMtpPrec,
    NemoChonkPackKind,
};
use crate::nemochonk::pack::{
    compute_mxfp4_alive_mask, pack_bf12_b32, pack_dense_w2_col_bf16, pack_mxfp8_w8a16_b32,
    pack_nemochonk_mxfp4_w1, pack_nemochonk_mxfp4_w1_bp, pack_nemochonk_mxfp4_w2,
    pack_nemochonk_mxfp4_w2_col, NemoChonkExpertGeom,
};
use crate::nemochonk::tfq5::{load_pwv5_tables, tfp5_layer_path, tfp5_mtp_path};
use crate::ergo::tfq5::Tfq5LayerReader;
use crate::nemochonk::tp::shard::{NemoChonkMoeLayout, NemoChonkShard};
use crate::vmm_arena::{VmmArena, WeightBuf};
use anyhow::{anyhow, ensure, Context, Result};
use cudarc::driver::{CudaDevice, CudaSlice};
use std::path::Path;
use std::sync::Arc;

/// Device-resident dense matrix:
///   - `Bf12`: lossless 0-ULP 12-bit B32 (`-25%` VRAM & DRAM BW, hoisted zero-escape K-loop)
///   - `Bf16B32`: exact fragment-native BF16 B32 Tensor-Core (`0` escapes, auto-selected when
///     dead-neuron `ReLU^2` matrices exceed `0.15%` bf12 escapes or when `--dense bf16`)
///   - `Bf16`: row-major BF16 for tiny/unaligned matrices (`N < 32` or `K % 32 != 0`).
pub enum NemoChonkDenseDev {
    Bf12 {
        buf: WeightBuf<u8>,
        esc_off: CudaSlice<i32>,
        esc_kv: CudaSlice<u64>,
        e_base: u32,
        ntiles: usize,
        k: usize,
        n_valid: usize,
    },
    Bf16B32 {
        buf: WeightBuf<u16>,
        ntiles: usize,
        k: usize,
        n_valid: usize,
    },
    Bf16 {
        buf: WeightBuf<u16>,
        k: usize,
        n_valid: usize,
    },
    /// Opt-in W8A16 MXFP8 B32 (`528 B`/16x32 tile = `1.03 B/elem`, 1.45x less DRAM BW than bf12).
    Mxfp8 {
        buf: WeightBuf<u8>,
        ntiles: usize,
        k: usize,
        n_valid: usize,
    },
    /// Opt-in 4/6-MSE NVFP4 B32 (`288 B`/16x32 tile + `gs_row`, 2.67x less DRAM BW than bf12).
    Nvfp4 {
        buf: WeightBuf<u8>,
        gs_row: CudaSlice<f32>,
        ntiles: usize,
        k: usize,
        n_valid: usize,
    },
}

/// ST-SPEC-047 / ST-SAMP-014 Two-Stage MTP Draft LM-Head: compact 2-bit Symmetric Lloyd-Max B32
/// (`160 B/tile`, `0.25 GB` TP=1 / `0.125 GB` TP=2) or NVFP4 B32 coarse shadow paired with
/// Stage-2 exact `model.output` Top-512 shortlist re-rank!
pub struct NemoChonkDraftHeadDev {
    pub w4_buf: WeightBuf<u8>,
    pub gs_row: CudaSlice<f32>,
    pub ntiles: usize,
    pub k: usize,
    pub n_valid: usize,
    pub is_lloyd2: bool,
    pub local_out_rows: Option<CudaSlice<i32>>,
    pub fr_global_mask: Option<std::sync::Arc<Vec<u32>>>,
}

/// Default Tekken Frequency-Ranked speculative draft vocabulary target size (`ST-SPEC-047 FR-Spec`).
pub const NC_FR_VOCAB_TARGET: usize = 32_768;

/// Check whether `tok_id` belongs to the Frequency-Ranked static shortlist bitmask.
#[inline]
pub fn is_in_fr_mask(mask: &[u32], tok_id: u32) -> bool {
    let idx = tok_id as usize;
    let w = idx >> 5;
    w < mask.len() && ((mask[w] >> (idx & 31)) & 1) != 0
}

/// Track up to 64 MRU unique out-of-FR-vocab token IDs (oldest at index 0, MRU at end) for
/// lossless zero-recall-loss `DynOOV-64` injection on the draft shortlist.
pub fn track_oov_token(
    ring: &mut Vec<u32>,
    tok_id: u32,
    fr_mask: Option<&[u32]>,
    vocab_size: usize,
) {
    if (tok_id as usize) >= vocab_size {
        return;
    }
    if fr_mask.is_some_and(|m| is_in_fr_mask(m, tok_id)) {
        return;
    }
    if let Some(pos) = ring.iter().position(|&x| x == tok_id) {
        ring.remove(pos);
    } else if ring.len() >= 64 {
        ring.remove(0);
    }
    ring.push(tok_id);
}

/// Project the global `DynOOV-64` ring onto a TP vocab shard `[v0 .. v0 + vn)` (MRU-first, `-1`-padded).
pub fn extract_oov_local_rows(ring: &[u32], v0: usize, vn: usize) -> [i32; 64] {
    let mut out = [-1i32; 64];
    let v1 = v0.saturating_add(vn);
    let mut k = 0usize;
    for &gid in ring.iter().rev() {
        let g = gid as usize;
        if g >= v0 && g < v1 {
            out[k] = (g - v0) as i32;
            k += 1;
            if k >= 64 {
                break;
            }
        }
    }
    out
}

/// Build the sorted, 16-aligned Frequency-Ranked Tekken token ID subset (preserving `[0..1000)` byte/
/// special tokens, lower merge-rank BPE tokens, and `[vocab_size - 512 .. vocab_size)` control tail)
/// together with its deterministic 64-bit stage-cache fingerprint.
pub fn build_tekken_fr_rows(target: usize, vocab_size: usize) -> (Vec<u32>, u64) {
    let aligned_target = target.max(16).next_multiple_of(16).min(vocab_size);
    let rows = if vocab_size <= aligned_target {
        (0..vocab_size as u32).collect()
    } else {
        let tail_start = vocab_size.saturating_sub(512);
        let head_end = aligned_target
            .saturating_sub(vocab_size - tail_start)
            .max(1024)
            .min(tail_start);
        let mut r = Vec::with_capacity(head_end + (vocab_size - tail_start));
        for id in 0..head_end {
            r.push(id as u32);
        }
        for id in tail_start..vocab_size {
            r.push(id as u32);
        }
        let rem = r.len() % 16;
        if rem != 0 {
            let need = 16 - rem;
            let extra_lo = head_end;
            let extra_hi = (head_end + need).min(tail_start);
            r.splice(head_end..head_end, (extra_lo..extra_hi).map(|id| id as u32));
        }
        r
    };
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &id in &rows {
        h ^= id as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^= (vocab_size as u64) | ((rows.len() as u64) << 32);
    if h == 0 {
        h = 1;
    }
    (rows, h)
}

/// Resolve the active `FR-Spec` draft vocabulary subset for `vocab_size`, returning `None` under
/// `--numerics-bitwise` or tiny vocabularies (`<= 32_768`).
pub fn resolve_nemochonk_fr_vocab(vocab_size: usize) -> Option<(Vec<u32>, u64)> {
    if crate::numerics::numerics_bitwise() || vocab_size <= NC_FR_VOCAB_TARGET {
        return None;
    }
    Some(build_tekken_fr_rows(NC_FR_VOCAB_TARGET, vocab_size))
}

impl NemoChonkDraftHeadDev {
    /// Quantize `[n, k]` BF16 `output.weight` into `ST-SPEC-047` 2-bit Symmetric Lloyd-Max B32
    /// (`160 B/tile = 2.5 bpw`: 1.80x fewer bytes than NVFP4, 0 LUT shuffles, block-16 E4M3 scales).
    pub fn quantize_and_upload(
        dev: &Arc<CudaDevice>,
        arena: Option<&Arc<VmmArena>>,
        bf16_rowmajor: &[u16],
        n: usize,
        k: usize,
    ) -> Result<(Self, u64)> {
        Self::quantize_and_upload_inner(dev, arena, bf16_rowmajor, n, k, None, None)
    }

    /// Quantize and upload the shard-filtered `FR-Spec` 2-bit Lloyd-Max draft head for `[v0 .. v0 + vn)`.
    pub fn quantize_and_upload_fr(
        dev: &Arc<CudaDevice>,
        arena: Option<&Arc<VmmArena>>,
        bf16_shard: &[u16],
        v0: usize,
        vn: usize,
        k: usize,
        vocab_size: usize,
    ) -> Result<(Self, u64)> {
        ensure!(bf16_shard.len() == vn * k && k % 32 == 0, "draft head shard shape {vn}x{k}");
        if let Some((fr_rows, _)) = resolve_nemochonk_fr_vocab(vocab_size) {
            let mut fr_mask = vec![0u32; vocab_size.div_ceil(32)];
            for &g in &fr_rows {
                if (g as usize) < vocab_size {
                    fr_mask[(g as usize) >> 5] |= 1u32 << ((g as usize) & 31);
                }
            }
            let mask_arc = std::sync::Arc::new(fr_mask);
            let local_g: Vec<usize> = fr_rows
                .iter()
                .copied()
                .map(|g| g as usize)
                .filter(|&g| g >= v0 && g < v0 + vn)
                .collect();
            let mut local_out_i32 = Vec::with_capacity(local_g.len());
            let mut sub_bf16 = Vec::with_capacity(local_g.len() * k);
            for g in local_g {
                let loc = g - v0;
                local_out_i32.push(loc as i32);
                sub_bf16.extend_from_slice(&bf16_shard[loc * k..(loc + 1) * k]);
            }
            let local_out_dev = if local_out_i32.is_empty() {
                None
            } else {
                Some(dev.htod_sync_copy(&local_out_i32)?)
            };
            let n_sub = local_out_i32.len();
            return Self::quantize_and_upload_inner(
                dev,
                arena,
                &sub_bf16,
                n_sub,
                k,
                local_out_dev,
                Some(mask_arc),
            );
        }
        Self::quantize_and_upload(dev, arena, bf16_shard, vn, k)
    }

    fn quantize_and_upload_inner(
        dev: &Arc<CudaDevice>,
        arena: Option<&Arc<VmmArena>>,
        bf16_rowmajor: &[u16],
        n: usize,
        k: usize,
        local_out_rows: Option<CudaSlice<i32>>,
        fr_global_mask: Option<std::sync::Arc<Vec<u32>>>,
    ) -> Result<(Self, u64)> {
        ensure!(bf16_rowmajor.len() == n * k && k % 32 == 0, "draft head shape {n}x{k}");
        if n == 0 {
            let w4_buf = WeightBuf::upload(dev, arena, &[0u8; 4])?;
            let gs_row = dev.htod_sync_copy(&[1.0f32])?;
            return Ok((
                Self {
                    w4_buf,
                    gs_row,
                    ntiles: 0,
                    k,
                    n_valid: 0,
                    is_lloyd2: true,
                    local_out_rows,
                    fr_global_mask,
                },
                0,
            ));
        }
        let ntiles = n.div_ceil(16);
        let g_cnt = k / 32;
        let mut w2_all = vec![0u8; ntiles * g_cnt * 160];
        let mut gs_all = vec![1.0f32; ntiles * 16];
        let mut e4m3_tab = [0.0f32; 127];
        for (c, slot) in e4m3_tab.iter_mut().enumerate() {
            *slot = crate::ergo::pack::e4m3_to_f32(c as u8);
        }
        let fast_u_e4m3 = |v: f32| -> u8 {
            let a = v.clamp(0.0, 448.0);
            if a == 0.0 || a.is_nan() {
                return 0;
            }
            let mut lo = 0usize;
            let mut hi = 126usize;
            while lo < hi {
                let mid = (lo + hi) >> 1;
                if e4m3_tab[mid] < a {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            if lo == 0 {
                return 0;
            }
            let e_lo = (a - e4m3_tab[lo - 1]).abs();
            let e_hi = (e4m3_tab[lo] - a).abs();
            if e_lo < e_hi || (e_lo == e_hi && ((lo - 1) & 1) == 0) {
                (lo - 1) as u8
            } else {
                lo as u8
            }
        };
        let tile_bytes = g_cnt * 160;
        let w2_ptr = crate::host_pool::SendMutPtr(w2_all.as_mut_ptr());
        let gs_ptr = crate::host_pool::SendMutPtr(gs_all.as_mut_ptr());
        crate::host_pool::parallel_for_all_cores(ntiles, 4, 20, |t_lo, t_hi| {
            let (w2_p, gs_p) = (&w2_ptr, &gs_ptr);
            let n_blk16 = k / 16;
            let mut sigmas = vec![0.0f32; n_blk16];
            let mut row_s = vec![0u8; 16 * n_blk16];
            let mut row_c = vec![0u8; 16 * (k / 4)];
            for t in t_lo..t_hi {
                row_s.fill(0);
                row_c.fill(0);
                for r in 0..16usize {
                    let row = t * 16 + r;
                    if row >= n {
                        unsafe { *gs_p.0.add(t * 16 + r) = 1.0; }
                        continue;
                    }
                    let src = &bf16_rowmajor[row * k..(row + 1) * k];
                    let mut max_sig = 0.0f32;
                    for b in 0..n_blk16 {
                        let mut ss = 0.0f32;
                        for j in 0..16 {
                            let v = crate::nemochonk::config::bf16_to_f32(src[b * 16 + j]);
                            ss += v * v;
                        }
                        let sig = (ss * (1.0 / 16.0)).sqrt();
                        sigmas[b] = sig;
                        if sig > max_sig {
                            max_sig = sig;
                        }
                    }
                    let gs = (max_sig / 448.0).max(1e-12);
                    unsafe { *gs_p.0.add(t * 16 + r) = gs; }
                    let inv_gs = 1.0 / gs;
                    for b in 0..n_blk16 {
                        let sc_code = fast_u_e4m3(sigmas[b] * inv_gs);
                        row_s[r * n_blk16 + b] = sc_code;
                        let sc_eff = e4m3_tab[sc_code as usize] * gs;
                        let thresh = 0.9816 * sc_eff;
                        for q in 0..4usize {
                            let mut byte = 0u8;
                            for j in 0..4usize {
                                let v = crate::nemochonk::config::bf16_to_f32(src[b * 16 + q * 4 + j]);
                                let sgn = if v.is_sign_negative() { 2u8 } else { 0u8 };
                                let mag = if v.abs() >= thresh { 1u8 } else { 0u8 };
                                byte |= (sgn | mag) << (2 * j);
                            }
                            row_c[r * (k / 4) + b * 4 + q] = byte;
                        }
                    }
                }
                let t_dst = unsafe {
                    std::slice::from_raw_parts_mut(w2_p.0.add(t * tile_bytes), tile_bytes)
                };
                // Pack tile `[K/32][160 B]`: bytes 0..128 = 32 lanes x u32 (lo 16b row_a, hi 16b row_b)
                for g in 0..g_cnt {
                    let dst = &mut t_dst[g * 160..(g + 1) * 160];
                    for lane in 0..32usize {
                        let (gid, tig) = (lane >> 2, lane & 3);
                        let kb = g * 8 + tig * 2;
                        let ra = gid;
                        let rb = gid + 8;
                        let lo = u16::from_le_bytes([
                            row_c[ra * (k / 4) + kb],
                            row_c[ra * (k / 4) + kb + 1],
                        ]);
                        let hi = u16::from_le_bytes([
                            row_c[rb * (k / 4) + kb],
                            row_c[rb * (k / 4) + kb + 1],
                        ]);
                        let w32 = (lo as u32) | ((hi as u32) << 16);
                        dst[lane * 4..lane * 4 + 4].copy_from_slice(&w32.to_le_bytes());
                    }
                    for gid in 0..8usize {
                        for half in 0..2usize {
                            let off = 128 + (gid * 2 + half) * 2;
                            dst[off] = row_s[gid * n_blk16 + 2 * g + half];
                            dst[off + 1] = row_s[(gid + 8) * n_blk16 + 2 * g + half];
                        }
                    }
                }
            }
        });
        let bytes = (w2_all.len() + gs_all.len() * 4) as u64;
        let w4_buf = WeightBuf::upload(dev, arena, &w2_all)?;
        let gs_row = dev.htod_sync_copy(&gs_all)?;
        Ok((
            Self {
                w4_buf,
                gs_row,
                ntiles,
                k,
                n_valid: n,
                is_lloyd2: true,
                local_out_rows,
                fr_global_mask,
            },
            bytes,
        ))
    }
}

impl NemoChonkDenseDev {
    pub fn pack_and_upload(
        dev: &Arc<CudaDevice>,
        arena: Option<&Arc<VmmArena>>,
        bf16_rowmajor: &[u16],
        n: usize,
        k: usize,
        dtype: NemoChonkDenseDtype,
    ) -> Result<(Self, u64)> {
        Self::pack_and_upload_ex(dev, arena, bf16_rowmajor, n, k, dtype, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pack_and_upload_ex(
        dev: &Arc<CudaDevice>,
        arena: Option<&Arc<VmmArena>>,
        bf16_rowmajor: &[u16],
        n: usize,
        k: usize,
        dtype: NemoChonkDenseDtype,
        qscale_opt: Option<&[f32]>,
        nv4_gs_opt: Option<&[f32]>,
    ) -> Result<(Self, u64)> {
        ensure!(
            bf16_rowmajor.len() == n * k,
            "dense matrix len {} != {n}*{k}",
            bf16_rowmajor.len()
        );
        // Use lossless `bf12` whenever `k % 32 == 0` and `n >= 32`. If a matrix's escape rate
        // exceeds `0.15%` (e.g. early dead-ReLU^2 shared/dense FFN weights decayed to 1e-18..1e-34),
        // auto-promote to exact fragment-native `Bf16B32` TC (0 escapes, 250 GB/s, 100% 0-ULP exact!).
        let can_b32 = k % 32 == 0 && n >= 32;
        if matches!(dtype, NemoChonkDenseDtype::Mxfp8) && can_b32 {
            let (packed, ntiles) = pack_mxfp8_w8a16_b32(bf16_rowmajor, qscale_opt, n, k)?;
            let bytes = packed.len() as u64;
            let dev_m = Self::Mxfp8 {
                buf: WeightBuf::upload(dev, arena, &packed)?,
                ntiles,
                k,
                n_valid: n,
            };
            return Ok((dev_m, bytes));
        }
        if matches!(dtype, NemoChonkDenseDtype::Nvfp4Safe) && can_b32 {
            let mut w_f32 = vec![0.0f32; bf16_rowmajor.len()];
            let wf_ptr = crate::host_pool::SendMutPtr(w_f32.as_mut_ptr());
            crate::host_pool::parallel_for_all_cores(bf16_rowmajor.len(), 8192, 20, |lo, hi| {
                let wf_p = &wf_ptr;
                for idx in lo..hi {
                    unsafe {
                        *wf_p.0.add(idx) = crate::nemochonk::config::bf16_to_f32(bf16_rowmajor[idx]);
                    }
                }
            });
            let (q_rm, s_rm, gs_h) = crate::ergo::pack::quantize_nvfp4_46mse_with_gs(
                &w_f32,
                n,
                k,
                nv4_gs_opt,
                20,
            );
            let (packed, ntiles) = crate::ergo::pack::b32_pack_nvfp4(&q_rm, &s_rm, n, k);
            let bytes = (packed.len() + gs_h.len() * 4) as u64;
            let dev_m = Self::Nvfp4 {
                buf: WeightBuf::upload(dev, arena, &packed)?,
                gs_row: dev.htod_sync_copy(&gs_h)?,
                ntiles,
                k,
                n_valid: n,
            };
            return Ok((dev_m, bytes));
        }
        if matches!(dtype, NemoChonkDenseDtype::Bf12) && can_b32 {
            let p = pack_bf12_b32(bf16_rowmajor, n, k)?;
            let high_escape = (p.n_escapes as u128) * 10_000 > ((n * k) as u128) * 15;
            if !high_escape {
                let bytes = (p.buf.len() + p.esc_off.len() * 4 + p.esc_kv.len() * 8) as u64;
                let dev_m = Self::Bf12 {
                    buf: WeightBuf::upload(dev, arena, &p.buf)?,
                    esc_off: dev.htod_sync_copy(&p.esc_off)?,
                    esc_kv: dev.htod_sync_copy(&p.esc_kv)?,
                    e_base: p.e_base,
                    ntiles: p.ntiles,
                    k: p.k,
                    n_valid: n,
                };
                return Ok((dev_m, bytes));
            }
            drop(p);
        }
        if can_b32 {
            let (packed, ntiles) = crate::ergo::pack::b32_pack_bf16(bf16_rowmajor, n, k);
            let bytes = (packed.len() * 2) as u64;
            let dev_m = Self::Bf16B32 {
                buf: WeightBuf::upload(dev, arena, &packed)?,
                ntiles,
                k,
                n_valid: n,
            };
            Ok((dev_m, bytes))
        } else {
            let bytes = (bf16_rowmajor.len() * 2) as u64;
            let dev_m = Self::Bf16 {
                buf: WeightBuf::upload(dev, arena, bf16_rowmajor)?,
                k,
                n_valid: n,
            };
            Ok((dev_m, bytes))
        }
    }

    pub fn n_out(&self) -> usize {
        match self {
            Self::Bf12 { n_valid, .. }
            | Self::Bf16B32 { n_valid, .. }
            | Self::Bf16 { n_valid, .. }
            | Self::Mxfp8 { n_valid, .. }
            | Self::Nvfp4 { n_valid, .. } => *n_valid,
        }
    }

    pub fn k_in(&self) -> usize {
        match self {
            Self::Bf12 { k, .. }
            | Self::Bf16B32 { k, .. }
            | Self::Bf16 { k, .. }
            | Self::Mxfp8 { k, .. }
            | Self::Nvfp4 { k, .. } => *k,
        }
    }

    /// Device pointer + tight weight payload byte span (for L2 hardware prefetch hints).
    pub fn vram_ptr_and_bytes(&self) -> (u64, usize) {
        match self {
            Self::Bf12 { buf, ntiles, k, .. } => {
                (buf.device_ptr_u64(), ntiles * (k / 32) * 768)
            }
            Self::Bf16B32 { buf, ntiles, k, .. } => {
                (buf.device_ptr_u64(), ntiles * (k / 32) * 1024)
            }
            Self::Bf16 { buf, k, n_valid } => (buf.device_ptr_u64(), n_valid * k * 2),
            Self::Mxfp8 { buf, ntiles, k, .. } => {
                (buf.device_ptr_u64(), ntiles * (k / 32) * 528)
            }
            Self::Nvfp4 { buf, ntiles, k, .. } => {
                (buf.device_ptr_u64(), ntiles * (k / 32) * 288)
            }
        }
    }
}

/// Shared `PWV5` codebook tables (`4 KiB` FP16 + `2 KiB` E4M3FN) for VeloQ1 `TFP5` v5 packs.
pub struct NemoChonkTfq5TablesDev {
    pub lut_fp16: CudaSlice<u16>,
    pub lut_e4m3: CudaSlice<u8>,
}

/// Wide-residual read/write logits (`[3]` F32 each) for one sublayer connection.
pub struct WideConnDev {
    pub read_logit: CudaSlice<f32>,
    pub write_logit: CudaSlice<f32>,
    pub retention_logit: CudaSlice<f32>,
}

pub struct GdpMixerDev {
    /// Load-time fused `[wq; wk; wv; wo_gate]` (`[gdp_hn * 768, D]`, `ST-GEMM-031`, 0-ULP exact!).
    pub w_qkvz: NemoChonkDenseDev,
    /// Load-time fused `[w_decay; w_beta]` (`[gdp_hn * 4, D]` BF16, `ST-GEMM-031`, 0-ULP exact!).
    pub w_ab: NemoChonkDenseDev,
    pub wo: NemoChonkDenseDev,      // [D, gdp_hn * 64]
    pub q_conv1d: CudaSlice<u16>,   // [gdp_hn * 128, 4] BF16
    pub k_conv1d: CudaSlice<u16>,   // [gdp_hn * 3 * 128, 4] BF16
    pub v_conv1d: CudaSlice<u16>,   // [gdp_hn * 3 * 64, 4] BF16
    pub a_log: CudaSlice<f32>,      // [gdp_hn] F32
    pub dt_bias: CudaSlice<f32>,    // [gdp_hn] F32
    pub o_norm: CudaSlice<u16>,     // [gdp_hn * 64] BF16
}

pub struct DsaIndexerDev {
    pub q_input_norm_w: CudaSlice<u16>, // [D] BF16
    pub q_input_norm_b: CudaSlice<u16>, // [D] BF16
    pub k_norm_w: CudaSlice<u16>,       // [128] BF16
    pub k_norm_b: CudaSlice<u16>,       // [128] BF16
    pub wq_b: NemoChonkDenseDev,        // [n_I * 128, D]
    pub wk: NemoChonkDenseDev,          // [128, D]
    pub weights_proj: NemoChonkDenseDev,// [n_I, D]
}

pub struct DsaMixerDev {
    /// Load-time fused `[wq; wk; wv]` (`[(dsa_hn + 2) * 256, D]`, `ST-GEMM-031`, 0-ULP exact!).
    pub w_qkv: NemoChonkDenseDev,
    pub wo: NemoChonkDenseDev, // [D, dsa_hn * 256]
    pub indexer: Option<DsaIndexerDev>,
}

pub enum MixerDev {
    Gdp(GdpMixerDev),
    Dsa(DsaMixerDev),
}

pub struct DenseW2ColDev {
    pub buf: WeightBuf<u16>,
    pub alive_mask: CudaSlice<u32>,
    pub k: usize,
    pub n_valid: usize,
}

pub struct Mxfp4W2ColDev {
    pub w2_col: WeightBuf<u8>,
    pub s2_base: CudaSlice<u8>,
    pub s2_q2: CudaSlice<u8>,
    pub s2_esc_off: CudaSlice<i32>,
    pub s2_esc_kv: CudaSlice<u64>,
}

pub struct Mxfp4BpW1Dev {
    pub p32: WeightBuf<u32>,
    pub p1: WeightBuf<u32>,
    pub p0: WeightBuf<u32>,
    pub s1: CudaSlice<u8>,
    pub rem2: CudaSlice<u16>,
    pub rem3: CudaSlice<u16>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ColSparseLoadPolicy {
    pub alive_mask: bool,
    pub moe_w2_col: bool,
    pub moe_w1_bp: bool,
    pub dense_w2_col: bool,
}

pub(crate) fn resolve_col_sparse_policy(
    cfg: &NemoChonkConfig,
    shard: &NemoChonkShard,
    _dense_dtype: NemoChonkDenseDtype,
    load_mtp: bool,
) -> ColSparseLoadPolicy {
    if crate::numerics::numerics_bitwise() {
        return ColSparseLoadPolicy {
            alive_mask: false,
            moe_w2_col: false,
            moe_w1_bp: false,
            dense_w2_col: false,
        };
    }
    let alive_mask = !matches!(
        crate::opts::lookup("moe-w1-alive-mask").and_then(crate::opts::get).as_deref(),
        Some("off" | "0" | "false")
    );
    let is_uma = crate::memwatch::is_integrated_uma();
    let avail0 = crate::memwatch::device_available_bytes().unwrap_or(64u64 << 30);
    let n_moe = cfg.num_moe_layers + usize::from(load_mtp && cfg.mtp.is_some());
    let n_dense = cfg.num_dense_ffn_layers;
    let d_lat = cfg.moe.expert_latent_dim;
    let moe_bytes_per_layer = if cfg.pack_kind == NemoChonkPackKind::Mxfp4Native {
        (shard.n_local_experts * shard.moe_ns * d_lat) as u64
    } else {
        (shard.n_local_experts * shard.moe_ns * d_lat * 5 / 4) as u64
    };
    let dense_non_moe = (cfg.blocks.len() as u64) * ((cfg.dim * cfg.dim) as u64) * 4
        + (cfg.vocab_size * cfg.dim * 2) as u64;
    let base_est = dense_non_moe + (n_moe as u64) * moe_bytes_per_layer;
    let dense_col_est = ((n_dense * shard.ff_ns + n_moe * shard.sh_ns) * cfg.dim * 2) as u64;
    let moe_w2_col_est = (n_moe * shard.n_local_experts * shard.moe_ns * (d_lat / 2 + d_lat / 128)) as u64;
    let moe_w1_bp_est = (n_moe * shard.n_local_experts * shard.moe_ns * ((d_lat / 32) * 17 + 4)) as u64;

    let dense_w2_col = match crate::opts::lookup("dense-w2-col").and_then(crate::opts::get).as_deref() {
        Some("off" | "0" | "false") => false,
        Some("on" | "1" | "true") => true,
        _ => false,
    };
    let moe_w2_col = if cfg.pack_kind != NemoChonkPackKind::Mxfp4Native {
        false
    } else {
        match crate::opts::lookup("moe-w2-col").and_then(crate::opts::get).as_deref() {
            Some("off" | "0" | "false") => false,
            Some("dual" | "on" | "1" | "true") => true,
            _ => false,
        }
    };
    let moe_w1_bp = if cfg.pack_kind != NemoChonkPackKind::Mxfp4Native || d_lat > 1536 {
        false
    } else {
        match crate::opts::lookup("moe-w1-bp").and_then(crate::opts::get).as_deref() {
            Some("off" | "0" | "false") => false,
            Some("on" | "1" | "true") => true,
            _ => false,
        }
    };
    ColSparseLoadPolicy {
        alive_mask,
        moe_w2_col,
        moe_w1_bp,
        dense_w2_col,
    }
}

pub enum NemoChonkMoeWeightsDev {
    Mxfp4 {
        w1_mx1: WeightBuf<u8>,
        w2_mx1: WeightBuf<u8>,
        geom: NemoChonkExpertGeom,
        w1_alive_mask: Option<CudaSlice<u32>>,
        w2_col: Option<Mxfp4W2ColDev>,
        w1_bp: Option<Mxfp4BpW1Dev>,
        /// When `Some(tl)`, routed experts live in `NemoChonkModelDev.blob_tier` (`L1/L2/L3`),
        /// `w1_mx1`/`w2_mx1` are 1-byte dummies, and `up_offs`/`dn_offs` are patched by doorbell.
        tier_layer: Option<usize>,
        up_offs: Option<CudaSlice<u64>>,
        dn_offs: Option<CudaSlice<u64>>,
    },
    Tfq5 {
        up_w: WeightBuf<u32>,
        down_w: WeightBuf<u32>,
        up_scales: CudaSlice<u16>,
        down_scales: CudaSlice<u16>,
        up_su: CudaSlice<u16>,
        up_sv: CudaSlice<u16>,
        down_su: CudaSlice<u16>,
        down_sv: CudaSlice<u16>,
        up_w_stride: u64,
        dn_w_stride: u64,
        up_rate_x2: u32,
        down_rate_x2: u32,
        moe_ns: usize,
        /// When `Some(tl)`, routed experts live in `NemoChonkModelDev.moe_tier` (`L1/L2/L3`),
        /// `up_w`/`down_w` are 1-word dummies, and `up_word_offs`/`dn_word_offs` are patched by doorbell.
        tier_layer: Option<usize>,
        up_word_offs: Option<CudaSlice<u64>>,
        dn_word_offs: Option<CudaSlice<u64>>,
    },
}

pub struct ShortcutMoeDev {
    pub gate_w: NemoChonkDenseDev,           // [512, D] lossless bf12 / bf16-B32 TC (FP32 out!)
    pub router_biases: CudaSlice<f32>,       // [512] F32
    pub down_proj: NemoChonkDenseDev,        // [D_lat, D]
    pub routed_norm: CudaSlice<u16>,         // [D_lat] BF16
    pub up_proj: NemoChonkDenseDev,          // [D, lat_ns] column-sharded on TP>1 (folded into shared_w2 AR!)
    pub experts: NemoChonkMoeWeightsDev,
    pub shared_w1: NemoChonkDenseDev,        // [sh_ns, D]
    pub shared_w2: NemoChonkDenseDev,        // [D, sh_ns]
    pub shared_w2_col: Option<DenseW2ColDev>,
}

pub enum FfnDev {
    None,
    Dense {
        conn: WideConnDev,
        ffn_norm: CudaSlice<u16>,
        w1: NemoChonkDenseDev, // [ff_ns, D]
        w2: NemoChonkDenseDev, // [D, ff_ns]
        w2_col: Option<DenseW2ColDev>,
    },
    ShortcutMoe {
        conn: WideConnDev,
        ffn_norm: CudaSlice<u16>,
        shortcut_read_logit: CudaSlice<f32>,
        shortcut_pre_norm: CudaSlice<u16>,
        moe: ShortcutMoeDev,
    },
}

pub struct BlockDev {
    pub block_idx: usize,
    pub mixer_ckpt_idx: usize,
    pub gdp_idx: Option<usize>,
    pub dsa_idx: Option<usize>,
    pub attn_conn: WideConnDev,
    pub attention_norm: CudaSlice<u16>,
    pub mixer: MixerDev,
    pub ffn: FfnDev,
}

/// Bundled 1-layer MoE MTP module (`mtp_norm_e`, `mtp_norm_h`, `mtp_linear`, `mtp_layers.0`, `mtp_norm`).
pub struct MtpDev {
    pub norm_e: CudaSlice<u16>,                     // [D] BF16
    pub norm_h: CudaSlice<u16>,                     // [D] BF16
    pub linear: NemoChonkDenseDev,                  // [D, 2*D]
    pub attention_norm: CudaSlice<u16>,             // [D] BF16
    pub dsa: DsaMixerDev,
    pub ffn_norm: CudaSlice<u16>,                   // [D] BF16
    pub shortcut_pre_norm: Option<CudaSlice<u16>>,  // [D] BF16 (Some on Nano, None on Flash)
    pub moe: ShortcutMoeDev,
    pub out_norm: CudaSlice<u16>,                   // [D] BF16
}

pub struct NemoChonkModelDev {
    pub cfg: NemoChonkConfig,
    pub shard: NemoChonkShard,
    pub dense_dtype: NemoChonkDenseDtype,
    pub mtp_prec: NemoChonkMtpPrec,
    pub vmm_arena: Option<Arc<VmmArena>>,
    pub tfq5_tables: Option<NemoChonkTfq5TablesDev>,
    pub tok_embeddings: WeightBuf<u16>,      // [V, D] BF16 (replicated)
    pub readout_logit: CudaSlice<f32>,       // [3] F32 (`wide_residual_readout.read_logit`)
    pub norm: CudaSlice<u16>,                // [D] BF16
    pub output: NemoChonkDenseDev,           // [vn, D] vocab-parallel FP32-output head
    pub draft_head: Option<NemoChonkDraftHeadDev>, // ST-SPEC-047 2-bit Lloyd-Max shadow for MTP drafting
    /// Optional ST-MOE-045 Circulant EP Buddy-Mirror device tables (`Some` iff `shard.ep_mirror`).
    pub ep_slot_of_e: Option<CudaSlice<i16>>,
    pub ep_owner_of_e: Option<CudaSlice<u8>>,
    pub ep_mirror_of_e: Option<CudaSlice<u8>>,
    pub blocks: Vec<BlockDev>,
    pub mtp: Option<MtpDev>,
    pub total_weight_bytes: u64,
    pub moe_tier: Option<Arc<crate::moe_tier::MoeTierManager>>,
    pub blob_tier: Option<Arc<crate::moe_tier::BlobTierManager>>,
}

fn slice_bf16_cols(src: &[u16], rows: usize, total_cols: usize, c0: usize, cn: usize) -> Vec<u16> {
    if c0 == 0 && cn == total_cols {
        return src.to_vec();
    }
    let mut out = Vec::with_capacity(rows * cn);
    for r in 0..rows {
        let base = r * total_cols + c0;
        out.extend_from_slice(&src[base..base + cn]);
    }
    out
}

fn load_wide_conn(dev: &Arc<CudaDevice>, idx: &NemoChonkIndex, pfx: &str) -> Result<WideConnDev> {
    let (r, _) = idx.read_as_f32(&format!("{pfx}.reader.read_logit"))?;
    let (w, _) = idx.read_as_f32(&format!("{pfx}.writer.write_logit"))?;
    let (ret, _) = idx.read_as_f32(&format!("{pfx}.writer.discount.retention_logit"))?;
    ensure!(r.len() == 3 && w.len() == 3 && ret.len() == 3, "bad wide_conn len at {pfx}");
    Ok(WideConnDev {
        read_logit: dev.htod_sync_copy(&r)?,
        write_logit: dev.htod_sync_copy(&w)?,
        retention_logit: dev.htod_sync_copy(&ret)?,
    })
}

fn load_bf16_vec(dev: &Arc<CudaDevice>, idx: &NemoChonkIndex, name: &str) -> Result<CudaSlice<u16>> {
    let (bits, _) = idx.read_bf16_u16(name)?;
    Ok(dev.htod_sync_copy(&bits)?)
}

fn qscale_name_for(weight_name: &str) -> Option<String> {
    weight_name
        .strip_suffix(".weight")
        .map(|s| format!("{s}.qscale_weight"))
}

fn read_opt_qscale_rows(
    idx: &NemoChonkIndex,
    weight_name: &str,
    eff_r0: usize,
    rn: usize,
    cols: usize,
) -> Result<Option<Vec<f32>>> {
    if cols % 32 != 0 {
        return Ok(None);
    }
    let Some(qname) = qscale_name_for(weight_name) else {
        return Ok(None);
    };
    if !idx.has_tensor(&qname) {
        return Ok(None);
    }
    let (qs, qshape) = idx.read_as_f32(&qname)?;
    let nkb = cols / 32;
    ensure!(
        qshape.len() == 2 && qshape[1] == nkb,
        "unexpected qscale shape {qshape:?} for `{qname}` (expected cols={nkb})"
    );
    let q_r0 = if qshape[0] == rn { 0 } else { eff_r0 };
    ensure!(
        q_r0 + rn <= qshape[0],
        "qscale slice {q_r0}..{} out of {} for `{qname}`",
        q_r0 + rn,
        qshape[0]
    );
    Ok(Some(qs[q_r0 * nkb..(q_r0 + rn) * nkb].to_vec()))
}

fn read_opt_qscale_cols(
    idx: &NemoChonkIndex,
    weight_name: &str,
    rows: usize,
    total_cols: usize,
    c0: usize,
    cn: usize,
) -> Result<Option<Vec<f32>>> {
    if total_cols % 32 != 0 || cn % 32 != 0 || c0 % 32 != 0 {
        return Ok(None);
    }
    let Some(qname) = qscale_name_for(weight_name) else {
        return Ok(None);
    };
    if !idx.has_tensor(&qname) {
        return Ok(None);
    }
    let (qs, qshape) = idx.read_as_f32(&qname)?;
    let full_nkb = total_cols / 32;
    let slice_nkb = cn / 32;
    ensure!(qshape.len() == 2 && qshape[0] == rows, "bad qscale rows {qshape:?} for `{qname}`");
    if qshape[1] == slice_nkb {
        return Ok(Some(qs));
    }
    ensure!(qshape[1] == full_nkb, "bad qscale cols {qshape:?} for `{qname}`");
    let kb0 = c0 / 32;
    let mut out = Vec::with_capacity(rows * slice_nkb);
    for r in 0..rows {
        let base = r * full_nkb + kb0;
        out.extend_from_slice(&qs[base..base + slice_nkb]);
    }
    Ok(Some(out))
}

fn load_dense_full(
    dev: &Arc<CudaDevice>,
    arena: Option<&Arc<VmmArena>>,
    idx: &NemoChonkIndex,
    name: &str,
    dtype: NemoChonkDenseDtype,
) -> Result<(NemoChonkDenseDev, u64)> {
    let (bits, shape) = idx.read_bf16_u16(name)?;
    ensure!(shape.len() == 2, "expected 2D dense tensor `{name}`, got {shape:?}");
    let qscale = if matches!(dtype, NemoChonkDenseDtype::Mxfp8) {
        read_opt_qscale_rows(idx, name, 0, shape[0], shape[1])?
    } else {
        None
    };
    NemoChonkDenseDev::pack_and_upload_ex(
        dev,
        arena,
        &bits,
        shape[0],
        shape[1],
        dtype,
        qscale.as_deref(),
        None,
    )
}

fn load_dense_rows(
    dev: &Arc<CudaDevice>,
    arena: Option<&Arc<VmmArena>>,
    idx: &NemoChonkIndex,
    name: &str,
    r0: usize,
    rn: usize,
    dtype: NemoChonkDenseDtype,
) -> Result<(NemoChonkDenseDev, u64)> {
    let e = idx.entry(name)?;
    ensure!(e.shape.len() == 2, "expected 2D `{name}`, got {:?}", e.shape);
    let cols = e.shape[1];
    let eff_r0 = if e.shape[0] == rn { 0 } else { r0 };
    let bits = idx.read_bf16_rows_u16(name, eff_r0, eff_r0 + rn)?;
    let qscale = if matches!(dtype, NemoChonkDenseDtype::Mxfp8) {
        read_opt_qscale_rows(idx, name, eff_r0, rn, cols)?
    } else {
        None
    };
    NemoChonkDenseDev::pack_and_upload_ex(dev, arena, &bits, rn, cols, dtype, qscale.as_deref(), None)
}

fn load_dense_cols(
    dev: &Arc<CudaDevice>,
    arena: Option<&Arc<VmmArena>>,
    idx: &NemoChonkIndex,
    name: &str,
    c0: usize,
    cn: usize,
    dtype: NemoChonkDenseDtype,
) -> Result<(NemoChonkDenseDev, u64)> {
    let (bits, shape) = idx.read_bf16_u16(name)?;
    ensure!(shape.len() == 2, "expected 2D `{name}`, got {shape:?}");
    let eff_c0 = if shape[1] == cn { 0 } else { c0 };
    let nv4_gs = if matches!(dtype, NemoChonkDenseDtype::Nvfp4Safe) && shape[1] > cn {
        let full_f32: Vec<f32> = bits
            .iter()
            .map(|&u| crate::nemochonk::config::bf16_to_f32(u))
            .collect();
        Some(crate::ergo::pack::nvfp4_row_global_scales_per_row(&full_f32, shape[0], shape[1]))
    } else {
        None
    };
    let qscale = if matches!(dtype, NemoChonkDenseDtype::Mxfp8) {
        read_opt_qscale_cols(idx, name, shape[0], shape[1], c0, cn)?
    } else {
        None
    };
    let sliced = slice_bf16_cols(&bits, shape[0], shape[1], eff_c0, cn);
    NemoChonkDenseDev::pack_and_upload_ex(
        dev,
        arena,
        &sliced,
        shape[0],
        cn,
        dtype,
        qscale.as_deref(),
        nv4_gs.as_deref(),
    )
}

fn load_dense_cols_with_w2col(
    dev: &Arc<CudaDevice>,
    arena: Option<&Arc<VmmArena>>,
    idx: &NemoChonkIndex,
    name: &str,
    c0: usize,
    cn: usize,
    dtype: NemoChonkDenseDtype,
    want_col: bool,
) -> Result<(NemoChonkDenseDev, Option<DenseW2ColDev>, u64)> {
    let (bits, shape) = idx.read_bf16_u16(name)?;
    ensure!(shape.len() == 2, "expected 2D `{name}`, got {shape:?}");
    let eff_c0 = if shape[1] == cn { 0 } else { c0 };
    let nv4_gs = if matches!(dtype, NemoChonkDenseDtype::Nvfp4Safe) && shape[1] > cn {
        let full_f32: Vec<f32> = bits
            .iter()
            .map(|&u| crate::nemochonk::config::bf16_to_f32(u))
            .collect();
        Some(crate::ergo::pack::nvfp4_row_global_scales_per_row(&full_f32, shape[0], shape[1]))
    } else {
        None
    };
    let qscale = if matches!(dtype, NemoChonkDenseDtype::Mxfp8) {
        read_opt_qscale_cols(idx, name, shape[0], shape[1], c0, cn)?
    } else {
        None
    };
    let sliced = slice_bf16_cols(&bits, shape[0], shape[1], eff_c0, cn);
    let (dense, mut b) = NemoChonkDenseDev::pack_and_upload_ex(
        dev,
        arena,
        &sliced,
        shape[0],
        cn,
        dtype,
        qscale.as_deref(),
        nv4_gs.as_deref(),
    )?;
    let w2_col = if want_col && cn >= 32 {
        let col = pack_dense_w2_col_bf16(&sliced, shape[0], cn)?;
        let buf = WeightBuf::upload(dev, arena, &col.buf)?;
        let alive_mask = dev.htod_sync_copy(&col.alive_mask)?;
        b += (col.buf.len() * 2 + col.alive_mask.len() * 4) as u64;
        Some(DenseW2ColDev {
            buf,
            alive_mask,
            k: cn,
            n_valid: shape[0],
        })
    } else {
        None
    };
    Ok((dense, w2_col, b))
}

fn read_dense_rows_u16(idx: &NemoChonkIndex, name: &str, r0: usize, rn: usize) -> Result<(Vec<u16>, usize)> {
    let e = idx.entry(name)?;
    ensure!(e.shape.len() == 2, "expected 2D `{name}`, got {:?}", e.shape);
    let cols = e.shape[1];
    let eff_r0 = if e.shape[0] == rn { 0 } else { r0 };
    let bits = idx.read_bf16_rows_u16(name, eff_r0, eff_r0 + rn)?;
    Ok((bits, cols))
}

fn concat_optional_qscales(parts: &[Option<Vec<f32>>]) -> Option<Vec<f32>> {
    if parts.iter().any(Option::is_none) {
        return None;
    }
    let total: usize = parts.iter().flatten().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total);
    for p in parts.iter().flatten() {
        out.extend_from_slice(p);
    }
    Some(out)
}

fn load_dsa_mixer(
    dev: &Arc<CudaDevice>,
    arena: Option<&Arc<VmmArena>>,
    idx: &NemoChonkIndex,
    pfx: &str,
    cfg: &NemoChonkConfig,
    shard: &NemoChonkShard,
    dtype: NemoChonkDenseDtype,
    has_indexer: bool,
) -> Result<(DsaMixerDev, u64)> {
    let mut bytes = 0u64;
    let hd = cfg.head_dim;
    let nq = shard.dsa_hn * hd;
    let (wq_h, cols) = read_dense_rows_u16(idx, &format!("{pfx}.wq.weight"), shard.dsa_h0 * hd, nq)?;
    let (wk_h, wk_sh) = idx.read_bf16_u16(&format!("{pfx}.wk.weight"))?;
    let (wv_h, wv_sh) = idx.read_bf16_u16(&format!("{pfx}.wv.weight"))?;
    ensure!(wk_sh == [hd, cols] && wv_sh == [hd, cols], "bad DSA wk/wv shapes {wk_sh:?}/{wv_sh:?}");
    let mut qkv_h = Vec::with_capacity((nq + 2 * hd) * cols);
    qkv_h.extend_from_slice(&wq_h);
    qkv_h.extend_from_slice(&wk_h);
    qkv_h.extend_from_slice(&wv_h);
    let qkv_qs = if matches!(dtype, NemoChonkDenseDtype::Mxfp8) {
        let qs_q = read_opt_qscale_rows(idx, &format!("{pfx}.wq.weight"), shard.dsa_h0 * hd, nq, cols)?;
        let qs_k = read_opt_qscale_rows(idx, &format!("{pfx}.wk.weight"), 0, hd, cols)?;
        let qs_v = read_opt_qscale_rows(idx, &format!("{pfx}.wv.weight"), 0, hd, cols)?;
        concat_optional_qscales(&[qs_q, qs_k, qs_v])
    } else {
        None
    };
    let (w_qkv, b) = NemoChonkDenseDev::pack_and_upload_ex(
        dev,
        arena,
        &qkv_h,
        nq + 2 * hd,
        cols,
        dtype,
        qkv_qs.as_deref(),
        None,
    )?;
    bytes += b;
    let (wo, b) = load_dense_cols(
        dev,
        arena,
        idx,
        &format!("{pfx}.wo.weight"),
        shard.dsa_h0 * hd,
        shard.dsa_hn * hd,
        dtype,
    )?;
    bytes += b;

    let indexer = if has_indexer && idx.has_tensor(&format!("{pfx}.indexer.wq_b.weight")) {
        let q_input_norm_w = load_bf16_vec(dev, idx, &format!("{pfx}.indexer.q_input_norm.weight"))?;
        let q_input_norm_b = load_bf16_vec(dev, idx, &format!("{pfx}.indexer.q_input_norm.bias"))?;
        let k_norm_w = load_bf16_vec(dev, idx, &format!("{pfx}.indexer.k_norm.weight"))?;
        let k_norm_b = load_bf16_vec(dev, idx, &format!("{pfx}.indexer.k_norm.bias"))?;
        let (wq_b, b1) = load_dense_full(dev, arena, idx, &format!("{pfx}.indexer.wq_b.weight"), dtype)?;
        let (iwk, b2) = load_dense_full(dev, arena, idx, &format!("{pfx}.indexer.wk.weight"), dtype)?;
        let (wp, b3) = load_dense_full(
            dev,
            arena,
            idx,
            &format!("{pfx}.indexer.weights_proj.weight"),
            NemoChonkDenseDtype::Bf16,
        )?;
        bytes += b1 + b2 + b3;
        Some(DsaIndexerDev {
            q_input_norm_w,
            q_input_norm_b,
            k_norm_w,
            k_norm_b,
            wq_b,
            wk: iwk,
            weights_proj: wp,
        })
    } else {
        None
    };

    Ok((DsaMixerDev { w_qkv, wo, indexer }, bytes))
}

fn load_gdp_mixer(
    dev: &Arc<CudaDevice>,
    arena: Option<&Arc<VmmArena>>,
    idx: &NemoChonkIndex,
    pfx: &str,
    cfg: &NemoChonkConfig,
    shard: &NemoChonkShard,
    dtype: NemoChonkDenseDtype,
) -> Result<(GdpMixerDev, u64)> {
    let mut bytes = 0u64;
    let h0 = shard.gdp_h0;
    let hn = shard.gdp_hn;
    let dk = cfg.gdp.qk_head_dim;
    let dv = cfg.gdp.v_head_dim;
    let j = cfg.gdp.num_householder;

    let (wq_h, cols) = read_dense_rows_u16(idx, &format!("{pfx}.wq.weight"), h0 * dk, hn * dk)?;
    let (wk_h, _) = read_dense_rows_u16(idx, &format!("{pfx}.wk.weight"), h0 * j * dk, hn * j * dk)?;
    let (wv_h, _) = read_dense_rows_u16(idx, &format!("{pfx}.wv.weight"), h0 * j * dv, hn * j * dv)?;
    let (wz_h, _) = read_dense_rows_u16(idx, &format!("{pfx}.wo_gate.weight"), h0 * dv, hn * dv)?;
    let n_qkvz = hn * (dk + j * dk + j * dv + dv);
    let mut qkvz_h = Vec::with_capacity(n_qkvz * cols);
    qkvz_h.extend_from_slice(&wq_h);
    qkvz_h.extend_from_slice(&wk_h);
    qkvz_h.extend_from_slice(&wv_h);
    qkvz_h.extend_from_slice(&wz_h);
    let qkvz_qs = if matches!(dtype, NemoChonkDenseDtype::Mxfp8) {
        let qs_q = read_opt_qscale_rows(idx, &format!("{pfx}.wq.weight"), h0 * dk, hn * dk, cols)?;
        let qs_k = read_opt_qscale_rows(idx, &format!("{pfx}.wk.weight"), h0 * j * dk, hn * j * dk, cols)?;
        let qs_v = read_opt_qscale_rows(idx, &format!("{pfx}.wv.weight"), h0 * j * dv, hn * j * dv, cols)?;
        let qs_z = read_opt_qscale_rows(idx, &format!("{pfx}.wo_gate.weight"), h0 * dv, hn * dv, cols)?;
        concat_optional_qscales(&[qs_q, qs_k, qs_v, qs_z])
    } else {
        None
    };
    let (w_qkvz, b) = NemoChonkDenseDev::pack_and_upload_ex(
        dev,
        arena,
        &qkvz_h,
        n_qkvz,
        cols,
        dtype,
        qkvz_qs.as_deref(),
        None,
    )?;
    bytes += b;
    drop(qkvz_h);

    let (wa_h, _) = read_dense_rows_u16(idx, &format!("{pfx}.w_decay.weight"), h0, hn)?;
    let (wb_h, _) = read_dense_rows_u16(idx, &format!("{pfx}.w_beta.weight"), h0 * j, hn * j)?;
    let n_ab = hn * (1 + j);
    let mut ab_h = Vec::with_capacity(n_ab * cols);
    ab_h.extend_from_slice(&wa_h);
    ab_h.extend_from_slice(&wb_h);
    let (w_ab, b) = NemoChonkDenseDev::pack_and_upload(dev, arena, &ab_h, n_ab, cols, NemoChonkDenseDtype::Bf16)?;
    bytes += b;
    drop(ab_h);

    let (o_norm_all, _) = idx.read_bf16_u16(&format!("{pfx}.o_norm.weight"))?;
    let on_off = if o_norm_all.len() == hn * dv { 0 } else { h0 * dv };
    let o_norm_slice = &o_norm_all[on_off..on_off + hn * dv];

    // Under quantized dense formats (`nvfp4` / `mxfp8`), fold `o_norm` into `wo` columns BEFORE
    // quantization so channel variance tightens cleanly; keep strict `0-ULP` separated on `Bf12`/`Bf16`.
    let fold_onorm = matches!(
        dtype,
        NemoChonkDenseDtype::Nvfp4Safe | NemoChonkDenseDtype::Mxfp8
    );
    let (wo, b) = if fold_onorm {
        let (bits, shape) = idx.read_bf16_u16(&format!("{pfx}.wo.weight"))?;
        let cn = hn * dv;
        ensure!(shape.len() == 2 && shape[1] >= cn, "bad GDP wo shape {shape:?}");
        let eff_c0 = if shape[1] == cn { 0 } else { h0 * dv };
        let nv4_gs = if matches!(dtype, NemoChonkDenseDtype::Nvfp4Safe) && shape[1] > cn {
            let mut full_f32: Vec<f32> = bits
                .iter()
                .map(|&u| crate::nemochonk::config::bf16_to_f32(u))
                .collect();
            if o_norm_all.len() == shape[1] {
                for r in 0..shape[0] {
                    for c in 0..shape[1] {
                        full_f32[r * shape[1] + c] *= crate::nemochonk::config::bf16_to_f32(o_norm_all[c]);
                    }
                }
            }
            Some(crate::ergo::pack::nvfp4_row_global_scales_per_row(&full_f32, shape[0], shape[1]))
        } else {
            None
        };
        let mut sliced = slice_bf16_cols(&bits, shape[0], shape[1], eff_c0, cn);
        for r in 0..shape[0] {
            for c in 0..cn {
                let w_f = crate::nemochonk::config::bf16_to_f32(sliced[r * cn + c]);
                let s_f = crate::nemochonk::config::bf16_to_f32(o_norm_slice[c]);
                sliced[r * cn + c] = crate::nemochonk::config::f32_to_bf16_rne(w_f * s_f);
            }
        }
        NemoChonkDenseDev::pack_and_upload_ex(
            dev,
            arena,
            &sliced,
            shape[0],
            cn,
            dtype,
            None,
            nv4_gs.as_deref(),
        )?
    } else {
        load_dense_cols(dev, arena, idx, &format!("{pfx}.wo.weight"), h0 * dv, hn * dv, dtype)?
    };
    bytes += b;

    let q_conv_name = format!("{pfx}.q_conv1d.weight");
    let k_conv_name = format!("{pfx}.k_conv1d.weight");
    let v_conv_name = format!("{pfx}.v_conv1d.weight");
    let qr0 = if idx.entry(&q_conv_name)?.shape[0] == hn * dk { 0 } else { h0 * dk };
    let kr0 = if idx.entry(&k_conv_name)?.shape[0] == hn * j * dk { 0 } else { h0 * j * dk };
    let vr0 = if idx.entry(&v_conv_name)?.shape[0] == hn * j * dv { 0 } else { h0 * j * dv };
    let q_conv_h = idx.read_bf16_rows_u16(&q_conv_name, qr0, qr0 + hn * dk)?;
    let k_conv_h = idx.read_bf16_rows_u16(&k_conv_name, kr0, kr0 + hn * j * dk)?;
    let v_conv_h = idx.read_bf16_rows_u16(&v_conv_name, vr0, vr0 + hn * j * dv)?;
    let (a_log_all, _) = idx.read_as_f32(&format!("{pfx}.decay.A_log"))?;
    let (dt_bias_all, _) = idx.read_as_f32(&format!("{pfx}.decay.dt_bias"))?;

    let q_conv1d = dev.htod_sync_copy(&q_conv_h)?;
    let k_conv1d = dev.htod_sync_copy(&k_conv_h)?;
    let v_conv1d = dev.htod_sync_copy(&v_conv_h)?;
    let al_off = if a_log_all.len() == hn { 0 } else { h0 };
    let dt_off = if dt_bias_all.len() == hn { 0 } else { h0 };
    let a_log = dev.htod_sync_copy(&a_log_all[al_off..al_off + hn])?;
    let dt_bias = dev.htod_sync_copy(&dt_bias_all[dt_off..dt_off + hn])?;
    let o_norm = if fold_onorm {
        let ones = vec![0x3F80u16; hn * dv];
        dev.htod_sync_copy(&ones)?
    } else {
        dev.htod_sync_copy(o_norm_slice)?
    };

    bytes += ((q_conv_h.len() + k_conv_h.len() + v_conv_h.len() + hn * dv) * 2 + hn * 8) as u64;

    Ok((
        GdpMixerDev {
            w_qkvz,
            w_ab,
            wo,
            q_conv1d,
            k_conv1d,
            v_conv1d,
            a_log,
            dt_bias,
            o_norm,
        },
        bytes,
    ))
}

fn load_mxfp4_experts(
    dev: &Arc<CudaDevice>,
    arena: Option<&Arc<VmmArena>>,
    idx: &NemoChonkIndex,
    pfx: &str,
    shard: &NemoChonkShard,
    d_exp_layer: usize,
    pol: ColSparseLoadPolicy,
) -> Result<(NemoChonkMoeWeightsDev, u64)> {
    let geom = shard.expert_geom_for(d_exp_layer)?;
    geom.validate()?;
    let n_loc = shard.n_local_experts;
    let w1_eb = geom.w1_bytes();
    let w2_eb = geom.w2_bytes();
    let nkb = geom.ns / 32;
    let d_lat = geom.d_lat;
    let w1_nkb = d_lat / 32;

    let mut w1_host = vec![0u8; n_loc * w1_eb];
    let mut w2_host = vec![0u8; n_loc * w2_eb];
    let mut alive_host = if pol.alive_mask { vec![0u32; n_loc * nkb] } else { Vec::new() };

    let w2_col_eb = geom.ns * (d_lat / 2);
    let s2_b_eb = nkb * (d_lat / 32);
    let s2_q2_eb = nkb * (d_lat / 4);
    let mut w2_col_host = if pol.moe_w2_col { vec![0u8; n_loc * w2_col_eb] } else { Vec::new() };
    let mut s2_b_host = if pol.moe_w2_col { vec![0u8; n_loc * s2_b_eb] } else { Vec::new() };
    let mut s2_q2_host = if pol.moe_w2_col { vec![0u8; n_loc * s2_q2_eb] } else { Vec::new() };
    let mut s2_esc_lists: Vec<Vec<u64>> = if pol.moe_w2_col { vec![Vec::new(); n_loc] } else { Vec::new() };

    let bp_p32_eb = geom.ns * w1_nkb * 2;
    let bp_p1_eb = geom.ns * w1_nkb;
    let bp_s1_eb = geom.ns * w1_nkb;
    let mut bp_p32_host = if pol.moe_w1_bp { vec![0u32; n_loc * bp_p32_eb] } else { Vec::new() };
    let mut bp_p1_host = if pol.moe_w1_bp { vec![0u32; n_loc * bp_p1_eb] } else { Vec::new() };
    let mut bp_p0_host = if pol.moe_w1_bp { vec![0u32; n_loc * bp_p1_eb] } else { Vec::new() };
    let mut bp_s1_host = if pol.moe_w1_bp { vec![0u8; n_loc * bp_s1_eb] } else { Vec::new() };
    let mut bp_rem2_host = if pol.moe_w1_bp { vec![0u16; n_loc * geom.ns] } else { Vec::new() };
    let mut bp_rem3_host = if pol.moe_w1_bp { vec![0u16; n_loc * geom.ns] } else { Vec::new() };

    let w1_ptr = crate::host_pool::SendMutPtr(w1_host.as_mut_ptr());
    let w2_ptr = crate::host_pool::SendMutPtr(w2_host.as_mut_ptr());
    let al_ptr = crate::host_pool::SendMutPtr(alive_host.as_mut_ptr());
    let w2c_ptr = crate::host_pool::SendMutPtr(w2_col_host.as_mut_ptr());
    let s2b_ptr = crate::host_pool::SendMutPtr(s2_b_host.as_mut_ptr());
    let s2q_ptr = crate::host_pool::SendMutPtr(s2_q2_host.as_mut_ptr());
    let esc_ptr = crate::host_pool::SendMutPtr(s2_esc_lists.as_mut_ptr());
    let p32_ptr = crate::host_pool::SendMutPtr(bp_p32_host.as_mut_ptr());
    let p1_ptr = crate::host_pool::SendMutPtr(bp_p1_host.as_mut_ptr());
    let p0_ptr = crate::host_pool::SendMutPtr(bp_p0_host.as_mut_ptr());
    let s1_ptr = crate::host_pool::SendMutPtr(bp_s1_host.as_mut_ptr());
    let r2_ptr = crate::host_pool::SendMutPtr(bp_rem2_host.as_mut_ptr());
    let r3_ptr = crate::host_pool::SendMutPtr(bp_rem3_host.as_mut_ptr());

    let err_slot: std::sync::Mutex<Option<anyhow::Error>> = std::sync::Mutex::new(None);
    let has_err = std::sync::atomic::AtomicBool::new(false);
    crate::host_pool::parallel_for_all_cores(n_loc, 4, 20, |lo, hi| {
        let (w1_p, w2_p) = (&w1_ptr, &w2_ptr);
        let (al_p, w2c_p, s2b_p, s2q_p, esc_p) = (&al_ptr, &w2c_ptr, &s2b_ptr, &s2q_ptr, &esc_ptr);
        let (p32_p, p1_p, p0_p, s1_p, r2_p, r3_p) = (&p32_ptr, &p1_ptr, &p0_ptr, &s1_ptr, &r2_ptr, &r3_ptr);
        if has_err.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let mut w1_raw = Vec::new();
        let mut s1_raw = Vec::new();
        let mut w2_raw = Vec::new();
        let mut s2_raw = Vec::new();
        for local in lo..hi {
            if has_err.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }
            let gid = if !shard.ep_local_gids.is_empty() {
                shard.ep_local_gids[local]
            } else {
                shard.e_first + local
            };
            let res = (|| -> Result<()> {
                let w1_sh =
                    idx.read_u8_into(&mut w1_raw, &format!("{pfx}.experts.{gid}.w1.weight"))?;
                let _ = idx
                    .read_u8_into(&mut s1_raw, &format!("{pfx}.experts.{gid}.w1.weight_scale"))?;
                let eff_geom = if w1_sh.first().copied() == Some(geom.ns) {
                    NemoChonkExpertGeom {
                        d_lat: geom.d_lat,
                        d_exp: geom.ns,
                        i0: 0,
                        ns: geom.ns,
                    }
                } else {
                    geom
                };
                let dst1 = unsafe {
                    std::slice::from_raw_parts_mut(w1_p.0.add(local * w1_eb), w1_eb)
                };
                pack_nemochonk_mxfp4_w1(dst1, &w1_raw, &s1_raw, &eff_geom)?;
                let _ =
                    idx.read_u8_into(&mut w2_raw, &format!("{pfx}.experts.{gid}.w2.weight"))?;
                let _ = idx
                    .read_u8_into(&mut s2_raw, &format!("{pfx}.experts.{gid}.w2.weight_scale"))?;
                let dst2 = unsafe {
                    std::slice::from_raw_parts_mut(w2_p.0.add(local * w2_eb), w2_eb)
                };
                pack_nemochonk_mxfp4_w2(dst2, &w2_raw, &s2_raw, &eff_geom)?;
                if pol.alive_mask {
                    let am = compute_mxfp4_alive_mask(&w1_raw, &w2_raw, &eff_geom)?;
                    let dst_a = unsafe { std::slice::from_raw_parts_mut(al_p.0.add(local * nkb), nkb) };
                    dst_a.copy_from_slice(&am);
                }
                if pol.moe_w2_col {
                    let col = pack_nemochonk_mxfp4_w2_col(&w2_raw, &s2_raw, &eff_geom)?;
                    unsafe {
                        std::slice::from_raw_parts_mut(w2c_p.0.add(local * w2_col_eb), w2_col_eb)
                            .copy_from_slice(&col.w2_col);
                        std::slice::from_raw_parts_mut(s2b_p.0.add(local * s2_b_eb), s2_b_eb)
                            .copy_from_slice(&col.s2_base);
                        std::slice::from_raw_parts_mut(s2q_p.0.add(local * s2_q2_eb), s2_q2_eb)
                            .copy_from_slice(&col.s2_q2);
                        *esc_p.0.add(local) = col.esc_kv;
                    }
                }
                if pol.moe_w1_bp {
                    let bp = pack_nemochonk_mxfp4_w1_bp(&w1_raw, &s1_raw, &eff_geom)?;
                    unsafe {
                        std::slice::from_raw_parts_mut(p32_p.0.add(local * bp_p32_eb), bp_p32_eb)
                            .copy_from_slice(&bp.p32);
                        std::slice::from_raw_parts_mut(p1_p.0.add(local * bp_p1_eb), bp_p1_eb)
                            .copy_from_slice(&bp.p1);
                        std::slice::from_raw_parts_mut(p0_p.0.add(local * bp_p1_eb), bp_p1_eb)
                            .copy_from_slice(&bp.p0);
                        std::slice::from_raw_parts_mut(s1_p.0.add(local * bp_s1_eb), bp_s1_eb)
                            .copy_from_slice(&bp.s1);
                        std::slice::from_raw_parts_mut(r2_p.0.add(local * geom.ns), geom.ns)
                            .copy_from_slice(&bp.rem2);
                        std::slice::from_raw_parts_mut(r3_p.0.add(local * geom.ns), geom.ns)
                            .copy_from_slice(&bp.rem3);
                    }
                }
                Ok(())
            })();
            if let Err(e) = res {
                has_err.store(true, std::sync::atomic::Ordering::Relaxed);
                let mut g = err_slot.lock().unwrap();
                if g.is_none() {
                    *g = Some(e);
                }
                break;
            }
        }
    });
    if let Some(e) = err_slot.into_inner().unwrap() {
        return Err(e);
    }

    let mut bytes = (w1_host.len() + w2_host.len()) as u64;
    let w1_mx1 = WeightBuf::upload(dev, arena, &w1_host)?;
    drop(w1_host);
    let w2_mx1 = WeightBuf::upload(dev, arena, &w2_host)?;
    drop(w2_host);

    let w1_alive_mask = if pol.alive_mask {
        bytes += (alive_host.len() * 4) as u64;
        let sl = dev.htod_sync_copy(&alive_host)?;
        drop(alive_host);
        Some(sl)
    } else {
        None
    };

    let w2_col = if pol.moe_w2_col {
        let mut s2_esc_off = Vec::with_capacity(n_loc + 1);
        let mut s2_esc_kv = Vec::new();
        s2_esc_off.push(0i32);
        for v in s2_esc_lists {
            s2_esc_kv.extend_from_slice(&v);
            s2_esc_off.push(s2_esc_kv.len() as i32);
        }
        if s2_esc_kv.is_empty() {
            s2_esc_kv.push(0u64);
        }
        bytes += (w2_col_host.len() + s2_b_host.len() + s2_q2_host.len()
            + s2_esc_off.len() * 4 + s2_esc_kv.len() * 8) as u64;
        let dev_col = Mxfp4W2ColDev {
            w2_col: WeightBuf::upload(dev, arena, &w2_col_host)?,
            s2_base: dev.htod_sync_copy(&s2_b_host)?,
            s2_q2: dev.htod_sync_copy(&s2_q2_host)?,
            s2_esc_off: dev.htod_sync_copy(&s2_esc_off)?,
            s2_esc_kv: dev.htod_sync_copy(&s2_esc_kv)?,
        };
        drop(w2_col_host);
        drop(s2_b_host);
        drop(s2_q2_host);
        Some(dev_col)
    } else {
        None
    };

    let w1_bp = if pol.moe_w1_bp {
        bytes += (bp_p32_host.len() * 4 + bp_p1_host.len() * 4 + bp_p0_host.len() * 4
            + bp_s1_host.len() + bp_rem2_host.len() * 2 + bp_rem3_host.len() * 2) as u64;
        let dev_bp = Mxfp4BpW1Dev {
            p32: WeightBuf::upload(dev, arena, &bp_p32_host)?,
            p1: WeightBuf::upload(dev, arena, &bp_p1_host)?,
            p0: WeightBuf::upload(dev, arena, &bp_p0_host)?,
            s1: dev.htod_sync_copy(&bp_s1_host)?,
            rem2: dev.htod_sync_copy(&bp_rem2_host)?,
            rem3: dev.htod_sync_copy(&bp_rem3_host)?,
        };
        drop(bp_p32_host);
        drop(bp_p1_host);
        drop(bp_p0_host);
        drop(bp_s1_host);
        drop(bp_rem2_host);
        drop(bp_rem3_host);
        Some(dev_bp)
    } else {
        None
    };

    Ok((
        NemoChonkMoeWeightsDev::Mxfp4 {
            w1_mx1,
            w2_mx1,
            geom,
            w1_alive_mask,
            w2_col,
            w1_bp,
            tier_layer: None,
            up_offs: None,
            dn_offs: None,
        },
        bytes,
    ))
}

#[derive(Clone, Copy)]
struct Mxfp4TensorSpan {
    file_idx: usize,
    offset: u64,
    nbytes: usize,
}

struct Mxfp4LayerExtents {
    /// `[w1.weight, w1.weight_scale, w2.weight, w2.weight_scale]` per local expert.
    experts: Vec<[Mxfp4TensorSpan; 4]>,
    eff_geoms: Vec<NemoChonkExpertGeom>,
}

/// On-demand stock OCP MXFP4 (`w1` + `w2` pre-interleaved m-tile) reader + repacker for
/// discrete-GPU / constrained-RAM `BlobTierManager` (`L1 VRAM + L2 Host RAM + L3 NVMe`).
struct NemoChonkMxfp4BlobReader {
    files: Vec<std::fs::File>,
    layers: Vec<Mxfp4LayerExtents>,
    n_local: usize,
    w1_slot: usize,
    payload_bytes: usize,
}

impl NemoChonkMxfp4BlobReader {
    fn open(
        idx: &NemoChonkIndex,
        shard: &NemoChonkShard,
        deferred: &[(usize, String, usize)],
    ) -> Result<Self> {
        ensure!(!deferred.is_empty(), "NemoChonkMxfp4BlobReader: empty layer list");
        let n_local = shard.n_local_experts;
        let mut fmap: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        let mut files: Vec<std::fs::File> = Vec::new();
        let mut open_shard = |shard_name: &str| -> Result<usize> {
            if let Some(&i) = fmap.get(shard_name) {
                return Ok(i);
            }
            let p = idx.dir.join(shard_name);
            let f = std::fs::File::open(&p)
                .with_context(|| format!("NemoChonkMxfp4BlobReader open {}", p.display()))?;
            let i = files.len();
            files.push(f);
            fmap.insert(shard_name.to_string(), i);
            Ok(i)
        };

        let mut layers = Vec::with_capacity(deferred.len());
        let mut max_w1_eb = 0usize;
        let mut max_w2_eb = 0usize;

        for &(_, ref fpfx, d_exp_layer) in deferred {
            let geom = shard.expert_geom_for(d_exp_layer)?;
            geom.validate()?;
            let mut experts = Vec::with_capacity(n_local);
            let mut eff_geoms = Vec::with_capacity(n_local);
            for local in 0..n_local {
                let gid = if !shard.ep_local_gids.is_empty() {
                    shard.ep_local_gids[local]
                } else {
                    shard.e_first + local
                };
                let names = [
                    format!("{fpfx}.experts.{gid}.w1.weight"),
                    format!("{fpfx}.experts.{gid}.w1.weight_scale"),
                    format!("{fpfx}.experts.{gid}.w2.weight"),
                    format!("{fpfx}.experts.{gid}.w2.weight_scale"),
                ];
                let e0 = idx.entry(&names[0])?;
                let eff_geom = if e0.shape.first().copied() == Some(geom.ns) {
                    NemoChonkExpertGeom {
                        d_lat: geom.d_lat,
                        d_exp: geom.ns,
                        i0: 0,
                        ns: geom.ns,
                    }
                } else {
                    geom
                };
                eff_geom.validate()?;
                max_w1_eb = max_w1_eb.max(eff_geom.w1_bytes());
                max_w2_eb = max_w2_eb.max(eff_geom.w2_bytes());

                let mut spans = [Mxfp4TensorSpan { file_idx: 0, offset: 0, nbytes: 0 }; 4];
                for (si, nm) in names.iter().enumerate() {
                    let e = idx.entry(nm)?;
                    ensure!(e.dtype == "U8", "expected U8 for `{nm}`, got `{}`", e.dtype);
                    spans[si] = Mxfp4TensorSpan {
                        file_idx: open_shard(&e.shard)?,
                        offset: e.offset,
                        nbytes: e.nbytes,
                    };
                }
                experts.push(spans);
                eff_geoms.push(eff_geom);
            }
            layers.push(Mxfp4LayerExtents { experts, eff_geoms });
        }

        let w1_slot = max_w1_eb.next_multiple_of(256);
        let payload_bytes = (w1_slot + max_w2_eb).next_multiple_of(256);
        Ok(Self {
            files,
            layers,
            n_local,
            w1_slot,
            payload_bytes,
        })
    }
}

impl crate::moe_tier::BlobExpertReader for NemoChonkMxfp4BlobReader {
    fn format_label(&self) -> &'static str {
        "nemochonk-mxfp4"
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn experts_per_layer(&self) -> usize {
        self.n_local
    }

    fn slot_payload_bytes(&self) -> usize {
        self.payload_bytes
    }

    fn slot_sub_offs_bytes(&self) -> [u64; 3] {
        [0, 0, self.w1_slot as u64]
    }

    fn offset_elem_bytes(&self) -> u64 {
        1
    }

    fn read_expert_into(&self, layer_pos: usize, local_e: usize, dst: &mut [u8]) -> Result<()> {
        use std::os::fd::AsRawFd;
        use std::os::unix::fs::FileExt;
        ensure!(dst.len() >= self.payload_bytes, "dst len {} < {}", dst.len(), self.payload_bytes);
        let layer = &self.layers[layer_pos];
        let spans = &layer.experts[local_e];
        let eff_geom = &layer.eff_geoms[local_e];
        thread_local! {
            static BUFS: std::cell::RefCell<[Vec<u8>; 4]> =
                const { std::cell::RefCell::new([Vec::new(), Vec::new(), Vec::new(), Vec::new()]) };
        }
        BUFS.with(|cell| -> Result<()> {
            let mut bufs = cell.borrow_mut();
            for (i, span) in spans.iter().enumerate() {
                let f = &self.files[span.file_idx];
                bufs[i].resize(span.nbytes, 0);
                f.read_exact_at(&mut bufs[i][..span.nbytes], span.offset)?;
                if span.nbytes >= 256 * 1024 {
                    unsafe {
                        let _ = libc::posix_fadvise(
                            f.as_raw_fd(),
                            span.offset as libc::off_t,
                            span.nbytes as libc::off_t,
                            libc::POSIX_FADV_DONTNEED,
                        );
                    }
                }
            }
            let (d1, rest) = dst.split_at_mut(self.w1_slot);
            pack_nemochonk_mxfp4_w1(&mut d1[..eff_geom.w1_bytes()], &bufs[0], &bufs[1], eff_geom)?;
            pack_nemochonk_mxfp4_w2(&mut rest[..eff_geom.w2_bytes()], &bufs[2], &bufs[3], eff_geom)?;
            Ok(())
        })
    }
}

fn mxfp4_post_tier_vram_reserve_bytes(
    cfg: &NemoChonkConfig,
    shard: &NemoChonkShard,
    total_moe_bytes: u64,
) -> Option<u64> {
    if crate::memwatch::is_integrated_uma() {
        return None;
    }
    let cli_args: Vec<String> = std::env::args().collect();
    let kv_pool_gb = crate::opt_or_arg(&cli_args, "--kv-pool-gb")
        .or_else(|| crate::opts::lookup("kv-pool-gb").and_then(crate::opts::get))
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(4);
    let kv_bytes = kv_pool_gb << 30;
    let max_batch = crate::opt_or_arg(&cli_args, "--max-batch")
        .or_else(|| crate::opts::lookup("max-batch").and_then(crate::opts::get))
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(crate::nemochonk::serve::MAX_LANES)
        .clamp(1, crate::nemochonk::serve::MAX_LANES) as u64;
    let ng = cfg.num_gdp_layers as u64;
    let hn = shard.gdp_hn as u64;
    let gdp_per_lane = ng * hn * 64 * 128 * 4 + ng * 3 * (hn * 128 + hn * 3 * 128 + hn * 3 * 64) * 2;
    let gdp_bytes = max_batch.saturating_mul(gdp_per_lane);
    let has_draft = crate::opt_or_arg(&cli_args, "--draft-dir")
        .or_else(|| crate::opts::lookup("draft-dir").and_then(crate::opts::get))
        .is_some_and(|s| !s.trim().is_empty());
    let draft_bytes = if has_draft {
        let df2_dt = crate::opt_or_arg(&cli_args, "--df2-dtype")
            .or_else(|| crate::opts::lookup("df2-dtype").and_then(crate::opts::get))
            .unwrap_or_default();
        if df2_dt.to_ascii_lowercase().starts_with("nvfp4") {
            1536u64 << 20
        } else {
            2304u64 << 20
        }
    } else {
        0
    };
    let scratch_bytes = 1792u64 << 20;
    // `NemoChonkState::alloc_serve_slots_ex` checks `free_vram - boot_headroom >= est_kv_bytes`
    // (4 GiB on a 32 GiB GPU), which also absorbs CUDA graphs + MMU page-table overhead.
    let boot_headroom = crate::memwatch::default_boot_headroom_bytes(shard.world <= 1)
        .max((total_moe_bytes / 64).min(3u64 << 30) + (1536u64 << 20));
    Some(
        kv_bytes
            .saturating_add(gdp_bytes)
            .saturating_add(draft_bytes)
            .saturating_add(scratch_bytes)
            .saturating_add(boot_headroom),
    )
}

fn mxfp4_preflight_should_tier(
    cfg: &NemoChonkConfig,
    shard: &NemoChonkShard,
    tier_opts: &crate::moe_tier::MoeTierOpts,
) -> Result<bool> {
    if cfg.pack_kind != NemoChonkPackKind::Mxfp4Native
        || tier_opts.mode == crate::moe_tier::ExpertTierMode::Vram
        || shard.ep_mirror
        || !(shard.world == 1
            || (tier_opts.ep_enabled() && shard.moe_layout == NemoChonkMoeLayout::Ep))
    {
        return Ok(false);
    }
    if tier_opts.mode != crate::moe_tier::ExpertTierMode::Auto || tier_opts.vram_budget_bytes.is_some() {
        return Ok(true);
    }
    let mut num_layers = 0usize;
    let mut max_w1_eb = 0usize;
    let mut max_w2_eb = 0usize;
    for spec in &cfg.blocks {
        if spec.ffn == FfnKind::ShortcutMoe {
            num_layers += 1;
            let d_exp = cfg.block_expert_hidden_dim(spec.block_idx);
            let g = shard.expert_geom_for(d_exp)?;
            max_w1_eb = max_w1_eb.max(g.w1_bytes());
            max_w2_eb = max_w2_eb.max(g.w2_bytes());
        }
    }
    if num_layers == 0 || shard.n_local_experts == 0 {
        return Ok(false);
    }
    let w1_slot = max_w1_eb.next_multiple_of(256);
    let payload_bytes = (w1_slot + max_w2_eb).next_multiple_of(256);
    let slot_stride_bytes =
        crate::moe_tier::slab::align_up_usize(payload_bytes, crate::tier_io::DIRECT_ALIGN);
    let max_layer_bytes = crate::moe_tier::slab::align_up_usize(
        shard.n_local_experts * slot_stride_bytes,
        crate::tier_io::DIRECT_ALIGN,
    );
    let total_moe_bytes = (num_layers as u64) * (max_layer_bytes as u64);
    let is_uma = crate::memwatch::is_integrated_uma();
    let (free_vram, total_vram) = if is_uma {
        let av = crate::memwatch::mem_available_bytes().unwrap_or(64u64 << 30);
        (av, av)
    } else {
        crate::memwatch::device_mem_info().unwrap_or((16u64 << 30, 16u64 << 30))
    };
    let est_non_moe = if cfg.dim <= 4096 { 9u64 << 30 } else { 14u64 << 30 };
    let est_free_after_dense = free_vram.saturating_sub(est_non_moe);
    let free_host_ram = crate::memwatch::mem_available_bytes().unwrap_or(free_vram);
    let vram_res = mxfp4_post_tier_vram_reserve_bytes(cfg, shard, total_moe_bytes)
        .unwrap_or_else(|| crate::moe_tier::opts::default_vram_reserve_bytes(is_uma, total_vram));
    let inp = crate::moe_tier::opts::TierBudgetInputs {
        is_uma,
        free_vram_bytes: est_free_after_dense,
        total_vram_bytes: total_vram,
        free_host_ram_bytes: free_host_ram,
        total_moe_bytes,
        num_layers,
        experts_per_layer: shard.n_local_experts,
        slot_stride_bytes,
        max_layer_bytes,
        vram_reserve_bytes: vram_res,
        host_ram_reserve_bytes: crate::moe_tier::opts::default_host_ram_reserve_bytes(),
    };
    match crate::moe_tier::opts::check_tier_fit(tier_opts, &inp) {
        Ok(plan) => Ok(plan.is_tiered()),
        Err(_) => Ok(!is_uma),
    }
}

fn load_tfq5_experts(
    dev: &Arc<CudaDevice>,
    arena: Option<&Arc<VmmArena>>,
    tfp5_path: &Path,
    shard: &NemoChonkShard,
) -> Result<(NemoChonkMoeWeightsDev, u64)> {
    ensure!(tfp5_path.is_file(), "missing VeloQ1 TFP5 file {}", tfp5_path.display());
    let reader = Tfq5LayerReader::open(tfp5_path)?;
    ensure!(shard.d_lat % 128 == 0 && shard.moe_ns % 128 == 0 && shard.moe_i0 % 128 == 0);
    let host = match shard.moe_layout {
        NemoChonkMoeLayout::InnerTp | NemoChonkMoeLayout::Ep2d => {
            reader.load_inner_tp(shard.moe_i0, shard.moe_ns)?
        }
        NemoChonkMoeLayout::Ep => {
            let gids: Vec<usize> = if !shard.ep_local_gids.is_empty() {
                shard.ep_local_gids.clone()
            } else {
                (shard.e_first..shard.e_first + shard.n_local_experts).collect()
            };
            reader.load_experts_ep(&gids, true)?
        }
    };
    let bytes = ((host.up_w.len() + host.down_w.len()) * 4
        + (host.up_scales.len()
            + host.down_scales.len()
            + host.up_su.len()
            + host.up_sv.len()
            + host.down_su.len()
            + host.down_sv.len())
            * 2) as u64;

    Ok((
        NemoChonkMoeWeightsDev::Tfq5 {
            up_w: WeightBuf::upload(dev, arena, &host.up_w)?,
            down_w: WeightBuf::upload(dev, arena, &host.down_w)?,
            up_scales: dev.htod_sync_copy(&host.up_scales)?,
            down_scales: dev.htod_sync_copy(&host.down_scales)?,
            up_su: dev.htod_sync_copy(&host.up_su)?,
            up_sv: dev.htod_sync_copy(&host.up_sv)?,
            down_su: dev.htod_sync_copy(&host.down_su)?,
            down_sv: dev.htod_sync_copy(&host.down_sv)?,
            up_w_stride: host.up_words_per_e as u64,
            dn_w_stride: host.down_words_per_e as u64,
            up_rate_x2: host.up_rate_x2,
            down_rate_x2: host.down_rate_x2,
            moe_ns: host.moe_ns,
            tier_layer: None,
            up_word_offs: None,
            dn_word_offs: None,
        },
        bytes,
    ))
}

#[allow(clippy::too_many_arguments)]
fn load_shortcut_moe(
    dev: &Arc<CudaDevice>,
    arena: Option<&Arc<VmmArena>>,
    idx: &NemoChonkIndex,
    dir: &Path,
    pfx: &str,
    tfp5_path: Option<std::path::PathBuf>,
    cfg: &NemoChonkConfig,
    shard: &NemoChonkShard,
    dtype: NemoChonkDenseDtype,
    d_exp_layer: usize,
    defer_moe: bool,
    pol: ColSparseLoadPolicy,
) -> Result<(ShortcutMoeDev, u64)> {
    let mut bytes = 0u64;
    // Always keep tiny router `gate_w` lossless (`Bf12`) so MoE routing never drifts!
    let gate_dtype = match dtype {
        NemoChonkDenseDtype::Bf16 => NemoChonkDenseDtype::Bf16,
        _ => NemoChonkDenseDtype::Bf12,
    };
    let lat_dtype = match dtype {
        NemoChonkDenseDtype::Nvfp4Safe => NemoChonkDenseDtype::Bf12,
        other => other,
    };
    let (gate_w, bg) = load_dense_full(dev, arena, idx, &format!("{pfx}.gate.weight"), gate_dtype)?;
    let (rb_f32, _) = idx.read_as_f32(&format!("{pfx}.router_biases"))?;
    let router_biases = dev.htod_sync_copy(&rb_f32)?;
    bytes += bg + (cfg.moe.num_experts * 4) as u64;

    let (down_proj, b) = load_dense_full(dev, arena, idx, &format!("{pfx}.routed_expert_down_proj.weight"), lat_dtype)?;
    bytes += b;
    let routed_norm = load_bf16_vec(dev, idx, &format!("{pfx}.routed_expert_norm.weight"))?;
    bytes += (cfg.moe.expert_latent_dim * 2) as u64;
    let (up_proj, b) = load_dense_cols(
        dev,
        arena,
        idx,
        &format!("{pfx}.routed_expert_up_proj.weight"),
        shard.lat_i0,
        shard.lat_ns,
        lat_dtype,
    )?;
    bytes += b;

    let (experts, b) = match cfg.pack_kind {
        NemoChonkPackKind::Mxfp4Native => {
            if defer_moe {
                let geom = shard.expert_geom_for(d_exp_layer)?;
                let dummy = NemoChonkMoeWeightsDev::Mxfp4 {
                    w1_mx1: WeightBuf::upload(dev, None, &[0u8])?,
                    w2_mx1: WeightBuf::upload(dev, None, &[0u8])?,
                    geom,
                    w1_alive_mask: None,
                    w2_col: None,
                    w1_bp: None,
                    tier_layer: None,
                    up_offs: None,
                    dn_offs: None,
                };
                (dummy, 0)
            } else {
                load_mxfp4_experts(dev, arena, idx, pfx, shard, d_exp_layer, pol)?
            }
        }
        NemoChonkPackKind::Tfq5 => {
            if defer_moe {
                let dummy = NemoChonkMoeWeightsDev::Tfq5 {
                    up_w: WeightBuf::upload(dev, None, &[0u32])?,
                    down_w: WeightBuf::upload(dev, None, &[0u32])?,
                    up_scales: dev.alloc_zeros::<u16>(1)?,
                    down_scales: dev.alloc_zeros::<u16>(1)?,
                    up_su: dev.alloc_zeros::<u16>(1)?,
                    up_sv: dev.alloc_zeros::<u16>(1)?,
                    down_su: dev.alloc_zeros::<u16>(1)?,
                    down_sv: dev.alloc_zeros::<u16>(1)?,
                    up_w_stride: 0,
                    dn_w_stride: 0,
                    up_rate_x2: 5,
                    down_rate_x2: 5,
                    moe_ns: d_exp_layer,
                    tier_layer: None,
                    up_word_offs: None,
                    dn_word_offs: None,
                };
                (dummy, 0)
            } else {
                let p = tfp5_path.unwrap_or_else(|| dir.join("moe_mtp.tffp5"));
                load_tfq5_experts(dev, arena, &p, shard)?
            }
        }
    };
    bytes += b;

    let (shared_w1, b) = load_dense_rows(
        dev,
        arena,
        idx,
        &format!("{pfx}.shared_experts.w1.weight"),
        shard.sh_i0,
        shard.sh_ns,
        dtype,
    )?;
    bytes += b;
    let (shared_w2, shared_w2_col, b) = load_dense_cols_with_w2col(
        dev,
        arena,
        idx,
        &format!("{pfx}.shared_experts.w2.weight"),
        shard.sh_i0,
        shard.sh_ns,
        dtype,
        pol.dense_w2_col,
    )?;
    bytes += b;

    Ok((
        ShortcutMoeDev {
            gate_w,
            router_biases,
            down_proj,
            routed_norm,
            up_proj,
            experts,
            shared_w1,
            shared_w2,
            shared_w2_col,
        },
        bytes,
    ))
}

impl NemoChonkModelDev {
    /// Load via NVMe `stage_cache` (`stage_v1/`) when warm, else normal `ShardReader` parallel load + save!
    pub fn load_staged(
        dev: &Arc<CudaDevice>,
        dir: &Path,
        cfg: &NemoChonkConfig,
        shard: &NemoChonkShard,
        dense_dtype: NemoChonkDenseDtype,
        load_mtp: bool,
    ) -> Result<Self> {
        Self::load_staged_with_mtp_prec(dev, dir, cfg, shard, dense_dtype, NemoChonkMtpPrec::Auto, load_mtp)
    }

    pub fn load_staged_with_mtp_prec(
        dev: &Arc<CudaDevice>,
        dir: &Path,
        cfg: &NemoChonkConfig,
        shard: &NemoChonkShard,
        dense_dtype: NemoChonkDenseDtype,
        mtp_prec: NemoChonkMtpPrec,
        load_mtp: bool,
    ) -> Result<Self> {
        let tier_opts = crate::moe_tier::MoeTierOpts::from_cli()?;
        let skip_stage_for_tier = match cfg.pack_kind {
            NemoChonkPackKind::Tfq5 => {
                tier_opts.mode != crate::moe_tier::ExpertTierMode::Auto
                    || tier_opts.vram_budget_bytes.is_some()
            }
            NemoChonkPackKind::Mxfp4Native => {
                mxfp4_preflight_should_tier(cfg, shard, &tier_opts).unwrap_or(false)
            }
        };
        if !skip_stage_for_tier {
            if let Some(hit) = super::stage::try_load(dev, dir, cfg, shard, load_mtp, dense_dtype, mtp_prec)? {
                return Ok(hit);
            }
        }
        let m = Self::load_with_mtp_prec(dev, dir, cfg, shard, dense_dtype, mtp_prec, load_mtp)?;
        if m.moe_tier.is_none() && m.blob_tier.is_none() {
            if let Err(e) = super::stage::save(dev, dir, &m) {
                crate::deprintln!("[nemochonk] stage-cache save skipped: {e:#}");
            }
        }
        Ok(m)
    }

    /// Build `draft_head` (2-bit Lloyd-Max shadow over `output.weight`) on demand if not already loaded
    /// (used when external DFlash2 runs with `--mtp off` / without bundled MoE MTP weights).
    pub fn ensure_draft_head(&mut self, dev: &Arc<CudaDevice>, dir: &Path) -> Result<()> {
        if self.draft_head.is_some() {
            return Ok(());
        }
        let idx = NemoChonkIndex::open(dir)?;
        let out_e = idx.entry("output.weight")?;
        ensure!(out_e.shape.len() == 2, "expected 2D output.weight");
        let out_cols = out_e.shape[1];
        if out_cols % 32 != 0 {
            return Ok(());
        }
        let out_r0 = if out_e.shape[0] == self.shard.vn { 0 } else { self.shard.v0 };
        let out_bits = idx.read_bf16_rows_u16("output.weight", out_r0, out_r0 + self.shard.vn)?;
        let arena = VmmArena::new(dev).ok();
        let (dh, _) = NemoChonkDraftHeadDev::quantize_and_upload_fr(
            dev,
            arena.as_ref(),
            &out_bits,
            self.shard.v0,
            self.shard.vn,
            out_cols,
            self.cfg.vocab_size,
        )?;
        self.draft_head = Some(dh);
        Ok(())
    }

    pub fn load(
        dev: &Arc<CudaDevice>,
        dir: &Path,
        cfg: &NemoChonkConfig,
        shard: &NemoChonkShard,
        dense_dtype: NemoChonkDenseDtype,
        load_mtp: bool,
    ) -> Result<Self> {
        Self::load_with_mtp_prec(dev, dir, cfg, shard, dense_dtype, NemoChonkMtpPrec::Auto, load_mtp)
    }

    pub fn load_with_mtp_prec(
        dev: &Arc<CudaDevice>,
        dir: &Path,
        cfg: &NemoChonkConfig,
        shard: &NemoChonkShard,
        dense_dtype: NemoChonkDenseDtype,
        mtp_prec: NemoChonkMtpPrec,
        load_mtp: bool,
    ) -> Result<Self> {
        let t0 = std::time::Instant::now();
        let idx = NemoChonkIndex::open(dir)?;
        let arena = VmmArena::new(dev).ok();
        let col_pol = resolve_col_sparse_policy(cfg, shard, dense_dtype, load_mtp);
        let tier_opts = crate::moe_tier::MoeTierOpts::from_cli()?;
        let can_defer_tfq5 = cfg.pack_kind == NemoChonkPackKind::Tfq5
            && tier_opts.mode != crate::moe_tier::ExpertTierMode::Vram
            && !shard.ep_mirror
            && (shard.world == 1
                || (tier_opts.ep_enabled() && shard.moe_layout == NemoChonkMoeLayout::Ep));
        let mut deferred_tfq5: Vec<(usize, usize, std::path::PathBuf)> = Vec::new();
        let can_defer_mxfp4 = mxfp4_preflight_should_tier(cfg, shard, &tier_opts)?;
        let mut deferred_mxfp4: Vec<(usize, String, usize)> = Vec::new();

        let tfq5_tables = if cfg.pack_kind == NemoChonkPackKind::Tfq5 {
            let tbl = load_pwv5_tables(dir)?;
            Some(NemoChonkTfq5TablesDev {
                lut_fp16: dev.htod_sync_copy(&tbl.lut_fp16)?,
                lut_e4m3: dev.htod_sync_copy(&tbl.lut_e4m3)?,
            })
        } else {
            None
        };

        let mut total_bytes = 0u64;

        // 1. Embeddings (replicated), readout, final norm, vocab-parallel output head
        let (emb_u16, emb_shape) = idx.read_bf16_u16("tok_embeddings.weight")?;
        ensure!(emb_shape == [cfg.vocab_size, cfg.dim], "bad tok_embeddings shape {emb_shape:?}");
        total_bytes += (emb_u16.len() * 2) as u64;
        let tok_embeddings = WeightBuf::upload(dev, arena.as_ref(), &emb_u16)?;
        drop(emb_u16);

        let (ro_f32, _) = idx.read_as_f32("wide_residual_readout.read_logit")?;
        let readout_logit = dev.htod_sync_copy(&ro_f32)?;
        let norm = load_bf16_vec(dev, &idx, "norm.weight")?;
        let out_e = idx.entry("output.weight")?;
        ensure!(out_e.shape.len() == 2, "expected 2D output.weight");
        let out_cols = out_e.shape[1];
        let out_r0 = if out_e.shape[0] == shard.vn { 0 } else { shard.v0 };
        let out_bits = idx.read_bf16_rows_u16("output.weight", out_r0, out_r0 + shard.vn)?;
        // In `nvfp4-safe` keep `output.weight` and `DSA` lossless `bf12`!
        let out_dtype = match dense_dtype {
            NemoChonkDenseDtype::Nvfp4Safe => NemoChonkDenseDtype::Bf12,
            other => other,
        };
        let dsa_dtype = out_dtype;
        let (output, b_out) =
            NemoChonkDenseDev::pack_and_upload(dev, arena.as_ref(), &out_bits, shard.vn, out_cols, out_dtype)?;
        total_bytes += b_out;
        let draft_head = if load_mtp && cfg.mtp.is_some() && idx.has_tensor("mtp_linear.weight") {
            let (dh, b_dh) = NemoChonkDraftHeadDev::quantize_and_upload_fr(
                dev,
                arena.as_ref(),
                &out_bits,
                shard.v0,
                shard.vn,
                out_cols,
                cfg.vocab_size,
            )?;
            total_bytes += b_dh;
            Some(dh)
        } else {
            None
        };
        drop(out_bits);

        // 2. All logical trunk blocks (40 on Nano, 52 on Flash)
        let mut blocks = Vec::with_capacity(cfg.blocks.len());
        for spec in &cfg.blocks {
            let mpfx = format!("layers.{}", spec.mixer_ckpt_idx);
            let attn_conn = load_wide_conn(dev, &idx, &format!("{mpfx}.attention_connection"))?;
            let attention_norm = load_bf16_vec(dev, &idx, &format!("{mpfx}.attention_norm.weight"))?;

            let (mixer, bm) = match spec.mixer {
                MixerKind::Gdp => {
                    let (g, b) = load_gdp_mixer(
                        dev,
                        arena.as_ref(),
                        &idx,
                        &format!("{mpfx}.attention"),
                        cfg,
                        shard,
                        dense_dtype,
                    )?;
                    (MixerDev::Gdp(g), b)
                }
                MixerKind::Dsa => {
                    let (d, b) = load_dsa_mixer(
                        dev,
                        arena.as_ref(),
                        &idx,
                        &format!("{mpfx}.attention"),
                        cfg,
                        shard,
                        dsa_dtype,
                        spec.dsa_runs_indexer,
                    )?;
                    (MixerDev::Dsa(d), b)
                }
            };
            total_bytes += bm;

            let ffn = match spec.ffn {
                FfnKind::None => FfnDev::None,
                FfnKind::Dense => {
                    let fi = spec.ffn_ckpt_idx.ok_or_else(|| anyhow!("missing ffn_ckpt_idx"))?;
                    let fpfx = format!("layers.{fi}");
                    let conn = load_wide_conn(dev, &idx, &format!("{fpfx}.ffn_connection"))?;
                    let ffn_norm = load_bf16_vec(dev, &idx, &format!("{fpfx}.ffn_norm.weight"))?;
                    let (w1, b1) = load_dense_rows(
                        dev,
                        arena.as_ref(),
                        &idx,
                        &format!("{fpfx}.ffn.ffn.w1.weight"),
                        shard.ff_i0,
                        shard.ff_ns,
                        dense_dtype,
                    )?;
                    let (w2, w2_col, b2) = load_dense_cols_with_w2col(
                        dev,
                        arena.as_ref(),
                        &idx,
                        &format!("{fpfx}.ffn.ffn.w2.weight"),
                        shard.ff_i0,
                        shard.ff_ns,
                        dense_dtype,
                        col_pol.dense_w2_col,
                    )?;
                    total_bytes += b1 + b2;
                    FfnDev::Dense {
                        conn,
                        ffn_norm,
                        w1,
                        w2,
                        w2_col,
                    }
                }
                FfnKind::ShortcutMoe => {
                    let fi = spec.ffn_ckpt_idx.ok_or_else(|| anyhow!("missing moe ffn_ckpt_idx"))?;
                    let fpfx = format!("layers.{fi}");
                    let conn = load_wide_conn(dev, &idx, &format!("{fpfx}.ffn_connection"))?;
                    let ffn_norm = load_bf16_vec(dev, &idx, &format!("{fpfx}.ffn_norm.weight"))?;
                    let (sc_rl, _) = idx.read_as_f32(&format!("{fpfx}.shortcut_moe_reader.read_logit"))?;
                    let shortcut_read_logit = dev.htod_sync_copy(&sc_rl)?;
                    let shortcut_pre_norm =
                        load_bf16_vec(dev, &idx, &format!("{fpfx}.shortcut_moe_pre_norm.weight"))?;
                    let tfp5_p = tfp5_layer_path(dir, fi);
                    let d_exp_layer = cfg.block_expert_hidden_dim(spec.block_idx);
                    if can_defer_tfq5 {
                        deferred_tfq5.push((blocks.len(), fi, tfp5_p.clone()));
                    } else if can_defer_mxfp4 {
                        deferred_mxfp4.push((blocks.len(), fpfx.clone(), d_exp_layer));
                    }
                    let (moe, bmoe) = load_shortcut_moe(
                        dev,
                        arena.as_ref(),
                        &idx,
                        dir,
                        &fpfx,
                        Some(tfp5_p),
                        cfg,
                        shard,
                        dense_dtype,
                        d_exp_layer,
                        can_defer_tfq5 || can_defer_mxfp4,
                        col_pol,
                    )
                    .with_context(|| format!("loading MoE block {} ({fpfx}, d_exp={d_exp_layer})", spec.block_idx))?;
                    total_bytes += bmoe;
                    FfnDev::ShortcutMoe {
                        conn,
                        ffn_norm,
                        shortcut_read_logit,
                        shortcut_pre_norm,
                        moe,
                    }
                }
            };

            blocks.push(BlockDev {
                block_idx: spec.block_idx,
                mixer_ckpt_idx: spec.mixer_ckpt_idx,
                gdp_idx: spec.gdp_idx,
                dsa_idx: spec.dsa_idx,
                attn_conn,
                attention_norm,
                mixer,
                ffn,
            });
            if (spec.block_idx + 1) % 8 == 0 {
                crate::uma_mem::trim_host();
            }
        }

        // 3. Optional bundled 1-layer MoE MTP module (`--mtp-prec auto|bf12|nvfp4`!)
        let mtp_dtype = mtp_prec.resolve(dense_dtype);
        // MT-safe guard: `mtp_dtype == Nvfp4Safe` must also keep full-attention MTP DSA lossless `Bf12`.
        let mtp_dsa_dtype = match mtp_dtype {
            NemoChonkDenseDtype::Nvfp4Safe => NemoChonkDenseDtype::Bf12,
            other => other,
        };
        let mtp = if load_mtp && cfg.mtp.is_some() && idx.has_tensor("mtp_linear.weight") {
            let norm_e = load_bf16_vec(dev, &idx, "mtp_norm_e.weight")?;
            let norm_h = load_bf16_vec(dev, &idx, "mtp_norm_h.weight")?;
            let (linear, bl) = load_dense_full(dev, arena.as_ref(), &idx, "mtp_linear.weight", mtp_dtype)?;
            total_bytes += bl;
            let attention_norm = load_bf16_vec(dev, &idx, "mtp_layers.0.attention_norm.weight")?;
            let (dsa, bd) = load_dsa_mixer(
                dev,
                arena.as_ref(),
                &idx,
                "mtp_layers.0.attention",
                cfg,
                shard,
                mtp_dsa_dtype,
                true,
            )?;
            total_bytes += bd;
            let ffn_norm = load_bf16_vec(dev, &idx, "mtp_layers.0.ffn_norm.weight")?;
            let shortcut_pre_norm = if idx.has_tensor("mtp_layers.0.shortcut_moe_pre_norm.weight") {
                Some(load_bf16_vec(dev, &idx, "mtp_layers.0.shortcut_moe_pre_norm.weight")?)
            } else {
                None
            };
            let (moe, bm) = load_shortcut_moe(
                dev,
                arena.as_ref(),
                &idx,
                dir,
                "mtp_layers.0",
                Some(tfp5_mtp_path(dir)),
                cfg,
                shard,
                mtp_dtype,
                cfg.moe.expert_hidden_dim,
                false,
                col_pol,
            )?;
            total_bytes += bm;
            let out_norm = load_bf16_vec(dev, &idx, "mtp_norm.weight")?;
            Some(MtpDev {
                norm_e,
                norm_h,
                linear,
                attention_norm,
                dsa,
                ffn_norm,
                shortcut_pre_norm,
                moe,
                out_norm,
            })
        } else {
            None
        };

        let mxfp4_blob_reader = if can_defer_mxfp4 && !deferred_mxfp4.is_empty() {
            Some(Arc::new(NemoChonkMxfp4BlobReader::open(&idx, shard, &deferred_mxfp4)?))
        } else {
            None
        };

        // Drop ShardReader prefetch threads and Linux page cache for all weight shards before trimming UMA!
        idx.evict_all();
        drop(idx);
        crate::uma_mem::trim(dev);

        let mut moe_tier: Option<Arc<crate::moe_tier::MoeTierManager>> = None;
        let mut blob_tier: Option<Arc<crate::moe_tier::BlobTierManager>> = None;
        if can_defer_tfq5 && !deferred_tfq5.is_empty() {
            let layer_paths: Vec<(usize, std::path::PathBuf)> = deferred_tfq5
                .iter()
                .map(|&(blk_i, _, ref p)| (blk_i, p.clone()))
                .collect();
            let ep_range = if shard.world > 1 {
                Some((shard.e_first, shard.e_first + shard.n_local_experts))
            } else {
                None
            };
            if let Some((mgr, metas)) = crate::moe_tier::MoeTierManager::try_init_tfp5_ep_range(
                dev,
                arena.as_ref(),
                &layer_paths,
                cfg.moe.expert_latent_dim,
                0,
                cfg.moe.topk,
                None,
                ep_range,
                &tier_opts,
            )? {
                for meta in metas {
                    let blk = &mut blocks[meta.layer_idx];
                    if let FfnDev::ShortcutMoe { moe, .. } = &mut blk.ffn {
                        let meta_bytes = ((meta.up_sc.len()
                            + meta.dn_sc.len()
                            + meta.up_su.len()
                            + meta.up_sv.len()
                            + meta.dn_su.len()
                            + meta.dn_sv.len())
                            * 2
                            + (meta.up_word_offs.len() + meta.dn_word_offs.len()) * 8) as u64;
                        total_bytes += meta_bytes;
                        moe.experts = NemoChonkMoeWeightsDev::Tfq5 {
                            up_w: WeightBuf::upload(dev, None, &[0u32])?,
                            down_w: WeightBuf::upload(dev, None, &[0u32])?,
                            up_scales: dev.htod_sync_copy(&meta.up_sc)?,
                            down_scales: dev.htod_sync_copy(&meta.dn_sc)?,
                            up_su: dev.htod_sync_copy(&meta.up_su)?,
                            up_sv: dev.htod_sync_copy(&meta.up_sv)?,
                            down_su: dev.htod_sync_copy(&meta.dn_su)?,
                            down_sv: dev.htod_sync_copy(&meta.dn_sv)?,
                            up_w_stride: 0,
                            dn_w_stride: 0,
                            up_rate_x2: meta.up_rx2.first().copied().unwrap_or(5) as u32,
                            down_rate_x2: meta.dn_rx2.first().copied().unwrap_or(5) as u32,
                            moe_ns: meta.moe_ni,
                            tier_layer: Some(meta.tier_pos),
                            up_word_offs: Some(dev.htod_sync_copy(&meta.up_word_offs)?),
                            dn_word_offs: Some(dev.htod_sync_copy(&meta.dn_word_offs)?),
                        };
                    }
                }
                moe_tier = Some(mgr);
            } else {
                // Model fits in resident VRAM: load deferred TFQ5 layers normally (0% overhead).
                for &(blk_i, _, ref p) in &deferred_tfq5 {
                    let (loaded, b) = load_tfq5_experts(dev, arena.as_ref(), p, shard)?;
                    total_bytes += b;
                    if let FfnDev::ShortcutMoe { moe, .. } = &mut blocks[blk_i].ffn {
                        moe.experts = loaded;
                    }
                }
            }
        } else if let Some(rdr) = mxfp4_blob_reader {
            use crate::moe_tier::BlobExpertReader;
            let slot_stride = crate::moe_tier::slab::align_up_usize(
                rdr.slot_payload_bytes(),
                crate::tier_io::DIRECT_ALIGN,
            );
            let max_layer_bytes = crate::moe_tier::slab::align_up_usize(
                rdr.experts_per_layer() * slot_stride,
                crate::tier_io::DIRECT_ALIGN,
            );
            let total_moe_est = (rdr.num_layers() as u64) * (max_layer_bytes as u64);
            let vram_res = mxfp4_post_tier_vram_reserve_bytes(cfg, shard, total_moe_est);
            if let Some((mgr, init_offs)) = crate::moe_tier::BlobTierManager::try_init(
                dev,
                arena.as_ref(),
                rdr,
                cfg.moe.topk,
                vram_res,
                &tier_opts,
            )? {
                for (tl, &(blk_i, _, d_exp_layer)) in deferred_mxfp4.iter().enumerate() {
                    let geom = shard.expert_geom_for(d_exp_layer)?;
                    let blk = &mut blocks[blk_i];
                    if let FfnDev::ShortcutMoe { moe, .. } = &mut blk.ffn {
                        total_bytes +=
                            ((init_offs[tl].up_offs.len() + init_offs[tl].dn_offs.len()) * 8) as u64;
                        moe.experts = NemoChonkMoeWeightsDev::Mxfp4 {
                            w1_mx1: WeightBuf::upload(dev, None, &[0u8])?,
                            w2_mx1: WeightBuf::upload(dev, None, &[0u8])?,
                            geom,
                            w1_alive_mask: None,
                            w2_col: None,
                            w1_bp: None,
                            tier_layer: Some(tl),
                            up_offs: Some(dev.htod_sync_copy(&init_offs[tl].up_offs)?),
                            dn_offs: Some(dev.htod_sync_copy(&init_offs[tl].dn_offs)?),
                        };
                    }
                }
                blob_tier = Some(mgr);
            } else {
                let idx_fb = NemoChonkIndex::open(dir)?;
                for &(blk_i, ref fpfx, d_exp_layer) in &deferred_mxfp4 {
                    let (loaded, b) =
                        load_mxfp4_experts(dev, arena.as_ref(), &idx_fb, fpfx, shard, d_exp_layer, col_pol)?;
                    total_bytes += b;
                    if let FfnDev::ShortcutMoe { moe, .. } = &mut blocks[blk_i].ffn {
                        moe.experts = loaded;
                    }
                }
                idx_fb.evict_all();
            }
        }

        let avail_gb = crate::uma_mem::avail().map_or(f64::NAN, |b| b as f64 / 1e9);
        let vmm_alloc_gib = arena
            .as_ref()
            .map_or(0.0, |a| a.stats_bytes().1 as f64 / (1024.0 * 1024.0 * 1024.0));
        let pruned_tag = if cfg.has_pruned_moe() {
            format!(", pruned={} blks", cfg.moe.pruned_block_widths.len())
        } else {
            String::new()
        };
        crate::rprintln!(
            "[nemochonk] loaded {} ({}{}, dense={}, TP={}/{}, layout={}) {:.2} GiB (vmm={:.2} GiB, avail={:.1} GB) in {:.2}s{}",
            cfg.variant_label(),
            cfg.pack_kind.as_str(),
            pruned_tag,
            dense_dtype.as_str(),
            shard.rank,
            shard.world,
            shard.moe_layout.as_str(),
            total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            vmm_alloc_gib,
            avail_gb,
            t0.elapsed().as_secs_f64(),
            if mtp.is_some() { " + MTP(depth=3)" } else { "" },
        );

        let (ep_slot_of_e, ep_owner_of_e, ep_mirror_of_e) = if shard.ep_mirror {
            (
                Some(dev.htod_sync_copy(&shard.slot_of_e)?),
                Some(dev.htod_sync_copy(&shard.owner_of_e)?),
                Some(dev.htod_sync_copy(&shard.mirror_of_e)?),
            )
        } else {
            (None, None, None)
        };

        Ok(Self {
            cfg: cfg.clone(),
            shard: shard.clone(),
            dense_dtype,
            mtp_prec,
            vmm_arena: arena,
            tfq5_tables,
            tok_embeddings,
            readout_logit,
            norm,
            output,
            draft_head,
            ep_slot_of_e,
            ep_owner_of_e,
            ep_mirror_of_e,
            blocks,
            mtp,
            total_weight_bytes: total_bytes,
            moe_tier,
            blob_tier,
        })
    }
}

#[cfg(test)]
mod fr_oov_tests {
    use super::*;

    #[test]
    fn fr_vocab_tekken_preserves_specials_and_partitions_across_tp() {
        let (rows, tag) = build_tekken_fr_rows(32_768, 131_072);
        assert_eq!(rows.len() % 16, 0);
        assert!(rows.len() >= 32_768);
        assert_ne!(tag, 0);
        // Tekken specials [0..1000) & tail markers [131072-512..131072) must be preserved
        assert!(rows.binary_search(&0).is_ok());
        assert!(rows.binary_search(&35).is_ok());
        assert!(rows.binary_search(&1023).is_ok());
        assert!(rows.binary_search(&131_071).is_ok());
    }

    #[test]
    fn dyn_oov_tracks_64_mru_unique_and_skips_fr() {
        let vocab = 131_072usize;
        let (rows, _) = build_tekken_fr_rows(32_768, vocab);
        let mut mask = vec![0u32; vocab.div_ceil(32)];
        for &g in &rows {
            mask[(g as usize) >> 5] |= 1u32 << ((g as usize) & 31);
        }
        let mut ring = Vec::new();
        // Token 500 is in FR-Spec -> ignored
        track_oov_token(&mut ring, 500, Some(&mask), vocab);
        assert!(ring.is_empty());
        // 70 unique OOV tokens -> keeps most-recent 64
        for i in 0..70u32 {
            track_oov_token(&mut ring, 40_000 + i, Some(&mask), vocab);
        }
        assert_eq!(ring.len(), 64);
        assert_eq!(ring[0], 40_006);
        assert_eq!(ring[63], 40_069);

        // Project onto TP=4 Rank 1 shard [32_768 .. 65_536) -> local [7_238..7_301]
        let local = extract_oov_local_rows(&ring, 32_768, 32_768);
        assert_eq!(local[0], (40_069 - 32_768) as i32);
        assert_eq!(local[63], (40_006 - 32_768) as i32);
        // Rank 2 shard [65_536 .. 98_304) owns none of these -> all -1
        let other = extract_oov_local_rows(&ring, 65_536, 32_768);
        assert!(other.iter().all(|&x| x == -1));
    }
}

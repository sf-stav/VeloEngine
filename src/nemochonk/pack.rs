//! `nemochonk::pack` — Weight packers for NemoChonk (`Nano-95B` & `Flash-422B`):
//! - Stock OCP MXFP4 (`E2M1` + `UE8M0` block-32) pre-interleaved `"mx1"` m-tile packing
//!   for 2-matrix clamped-`ReLU²` LatentMoE (`w1 [D_exp, D_lat]`, `w2 [D_lat, D_exp]`),
//!   reusing `crate::ergo::pack::pack_ergo_mx_mtile` with Inner-TP & EP slicing.
//! - Lossless `bf12` B32 (`-25%` DRAM BW, 0-ULP exact to BF16) and exact `bf16` B32 packing
//!   for dense projections (`GDP`, `DSA`, dense FFN, shared experts, `routed_expert_{down,up}_proj`, `output`).
//! - Pre-scaled `qscale_weight` MXFP8 packer (for Nano's FP8 dense metadata when `--dense-dtype mxfp8`).

use crate::bf12;
use crate::ergo::pack::{
    e2m1_to_f32, e8m0_to_f32, f32_to_e4m3, mx_mtile_bytes, pack_ergo_mx_mtile, pow2_scale_e4m3,
};
use crate::nemochonk::config::bf16_to_f32;
use anyhow::{ensure, Result};

/// Inner-TP / EP geometry for one NemoChonk LatentMoE expert (`w1 [D_exp, D_lat]`, `w2 [D_lat, D_exp]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NemoChonkExpertGeom {
    pub d_lat: usize,
    pub d_exp: usize,
    /// Inner-TP slice along `d_exp`: `[i0 .. i0 + ns)`.
    pub i0: usize,
    pub ns: usize,
}

impl NemoChonkExpertGeom {
    pub fn full(d_lat: usize, d_exp: usize) -> Self {
        Self {
            d_lat,
            d_exp,
            i0: 0,
            ns: d_exp,
        }
    }

    /// Even 32-aligned Inner-TP slice along `d_exp` for `rank` in `0..world`.
    pub fn inner_tp(d_lat: usize, d_exp: usize, rank: usize, world: usize) -> Result<Self> {
        ensure!(world >= 1 && rank < world, "invalid TP rank {rank}/{world}");
        ensure!(d_lat % 32 == 0, "d_lat={d_lat} must be multiple of 32");
        ensure!(d_exp % 32 == 0, "d_exp={d_exp} must be multiple of 32");
        let n_blk = d_exp / 32;
        let base = n_blk / world;
        let rem = n_blk % world;
        let b0 = rank * base + rank.min(rem);
        let nb = base + usize::from(rank < rem);
        let g = Self {
            d_lat,
            d_exp,
            i0: b0 * 32,
            ns: nb * 32,
        };
        g.validate()?;
        Ok(g)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.d_lat >= 32 && self.d_lat % 32 == 0, "d_lat={} not mult of 32", self.d_lat);
        ensure!(self.d_exp >= 32 && self.d_exp % 32 == 0, "d_exp={} not mult of 32", self.d_exp);
        ensure!(self.i0 % 32 == 0 && self.ns % 32 == 0, "slice {}..+{} not 32-aligned", self.i0, self.ns);
        ensure!(self.i0 + self.ns <= self.d_exp, "slice exceeds d_exp={}", self.d_exp);
        ensure!(self.ns % 16 == 0 && self.d_lat % 16 == 0, "tile dims must be 16-aligned");
        Ok(())
    }

    #[inline]
    pub fn w1_bytes(&self) -> usize {
        (self.ns / 16) * mx_mtile_bytes(self.d_lat / 32)
    }

    #[inline]
    pub fn w2_bytes(&self) -> usize {
        (self.d_lat / 16) * mx_mtile_bytes(self.ns / 32)
    }
}

/// Pack one expert's `w1` (`[d_exp, d_lat/2]` U8 codes + `[d_exp, d_lat/32]` UE8M0 scales)
/// for slice `[geom.i0 .. geom.i0 + geom.ns)` into `"mx1"` Blackwell layout.
pub fn pack_nemochonk_mxfp4_w1(
    out: &mut [u8],
    w_raw: &[u8],
    s_raw: &[u8],
    geom: &NemoChonkExpertGeom,
) -> Result<()> {
    geom.validate()?;
    let row_cb = geom.d_lat / 2;
    let row_sb = geom.d_lat / 32;
    ensure!(out.len() == geom.w1_bytes(), "w1 out len {} != {}", out.len(), geom.w1_bytes());
    ensure!(w_raw.len() == geom.d_exp * row_cb, "w1 raw len {} != {}", w_raw.len(), geom.d_exp * row_cb);
    ensure!(s_raw.len() == geom.d_exp * row_sb, "w1 scale len {} != {}", s_raw.len(), geom.d_exp * row_sb);

    let nkb = geom.d_lat / 32;
    let tbytes = mx_mtile_bytes(nkb);
    let ntiles = geom.ns / 16;
    for t in 0..ntiles {
        let mut rows: [(&[u8], &[u8]); 16] = [(&[], &[]); 16];
        for r in 0..16 {
            let row = geom.i0 + t * 16 + r;
            rows[r] = (
                &w_raw[row * row_cb..(row + 1) * row_cb],
                &s_raw[row * row_sb..(row + 1) * row_sb],
            );
        }
        pack_ergo_mx_mtile(&mut out[t * tbytes..(t + 1) * tbytes], &rows, 0, nkb);
    }
    Ok(())
}

/// Pack one expert's `w2` (`[d_lat, d_exp/2]` U8 codes + `[d_lat, d_exp/32]` UE8M0 scales)
/// for input slice `[geom.i0 .. geom.i0 + geom.ns)` into `"mx1"` Blackwell layout.
pub fn pack_nemochonk_mxfp4_w2(
    out: &mut [u8],
    w_raw: &[u8],
    s_raw: &[u8],
    geom: &NemoChonkExpertGeom,
) -> Result<()> {
    geom.validate()?;
    let row_cb = geom.d_exp / 2;
    let row_sb = geom.d_exp / 32;
    ensure!(out.len() == geom.w2_bytes(), "w2 out len {} != {}", out.len(), geom.w2_bytes());
    ensure!(w_raw.len() == geom.d_lat * row_cb, "w2 raw len {} != {}", w_raw.len(), geom.d_lat * row_cb);
    ensure!(s_raw.len() == geom.d_lat * row_sb, "w2 scale len {} != {}", s_raw.len(), geom.d_lat * row_sb);

    let nkb = geom.ns / 32;
    let tbytes = mx_mtile_bytes(nkb);
    let ntiles = geom.d_lat / 16;
    for t in 0..ntiles {
        let mut rows: [(&[u8], &[u8]); 16] = [(&[], &[]); 16];
        for r in 0..16 {
            let row = t * 16 + r;
            rows[r] = (
                &w_raw[row * row_cb..(row + 1) * row_cb],
                &s_raw[row * row_sb..(row + 1) * row_sb],
            );
        }
        pack_ergo_mx_mtile(&mut out[t * tbytes..(t + 1) * tbytes], &rows, geom.i0, nkb);
    }
    Ok(())
}

/// Pack row-major `[n, k]` BF16 weights into lossless `bf12` B32 (`-25%` DRAM BW, 0-ULP exact).
pub fn pack_bf12_b32(bits: &[u16], n: usize, k: usize) -> Result<bf12::Bf12B32> {
    ensure!(bits.len() == n * k, "bf12 pack len {} != {n}*{k}", bits.len());
    ensure!(k % 32 == 0, "bf12 pack k={k} not mult of 32");
    Ok(bf12::b32_pack_bf12(bits, n, k))
}

/// Quantize row-major `[n, k]` BF16 weights to block-32 MXFP8 using either precomputed
/// checkpoint `qscale_weight` (`F32 [n, k/32]`, exact powers of two on Nano) or fresh amax scales.
pub fn pack_mxfp8_with_optional_qscale(
    bits: &[u16],
    qscale_opt: Option<&[f32]>,
    n: usize,
    k: usize,
) -> Result<(Vec<u8>, Vec<u8>)> {
    ensure!(bits.len() == n * k && k % 32 == 0, "mxfp8 shape mismatch {n}x{k}");
    let nkb = k / 32;
    if let Some(qs) = qscale_opt {
        ensure!(qs.len() == n * nkb, "qscale_weight len {} != {n}*{nkb}", qs.len());
    }
    let mut q = vec![0u8; n * k];
    let mut s = vec![0u8; n * nkb];
    for r in 0..n {
        for kb in 0..nkb {
            let base = r * k + kb * 32;
            let (sc, sb) = if let Some(qs) = qscale_opt {
                let sv = qs[r * nkb + kb];
                if sv > 0.0 && sv.is_finite() {
                    let sb = ((sv.to_bits() >> 23) & 0xFF) as u8;
                    (sv, sb)
                } else {
                    (1.0f32, 127u8)
                }
            } else {
                let mut amax = 0.0f32;
                for j in 0..32 {
                    amax = amax.max(bf16_to_f32(bits[base + j]).abs());
                }
                pow2_scale_e4m3(amax)
            };
            s[r * nkb + kb] = sb;
            let inv = if sc > 0.0 { 1.0f32 / sc } else { 0.0f32 };
            for j in 0..32 {
                let v = (bf16_to_f32(bits[base + j]) * inv).clamp(-448.0, 448.0);
                q[base + j] = f32_to_e4m3(v);
            }
        }
    }
    Ok((q, s))
}

/// Pack row-major `[n, k]` BF16 weights into fragment-native coalesced W8A16 MXFP8 B32 tiles
/// (`528 B` per `16×32` tile: `512 B` lane-coalesced E4M3 `{row_a[0..7], row_b[0..7]}` + `16 B` UE8M0 scales).
/// Multi-threaded over output tiles for fast load.
pub fn pack_mxfp8_w8a16_b32(
    bits: &[u16],
    qscale_opt: Option<&[f32]>,
    n: usize,
    k: usize,
) -> Result<(Vec<u8>, usize)> {
    ensure!(bits.len() == n * k && k % 32 == 0, "mxfp8 b32 shape mismatch {n}x{k}");
    let ntiles = n.div_ceil(16);
    let g_cnt = k / 32;
    if let Some(qs) = qscale_opt {
        ensure!(qs.len() == n * g_cnt, "qscale_weight len {} != {n}*{g_cnt}", qs.len());
    }
    let tile_bytes = g_cnt * 528;
    let mut out = vec![0u8; ntiles * tile_bytes];
    let out_ptr = crate::host_pool::SendMutPtr(out.as_mut_ptr());
    let chunk = if ntiles >= 32 { 2 } else { 1 };
    crate::host_pool::parallel_for_all_cores(ntiles, chunk, 20, |t_lo, t_hi| {
        let out_p = &out_ptr;
        let mut row_q = vec![0u8; 16 * k];
        let mut row_s = vec![127u8; 16 * g_cnt];
        for t in t_lo..t_hi {
            row_q.fill(0);
            row_s.fill(127);
            for r in 0..16usize {
                let row = t * 16 + r;
                if row >= n {
                    continue;
                }
                for kb in 0..g_cnt {
                    let base = row * k + kb * 32;
                    let (scale, sb) = if let Some(qs) = qscale_opt {
                        let sv = qs[row * g_cnt + kb];
                        if sv > 0.0 && sv.is_finite() {
                            (sv, ((sv.to_bits() >> 23) & 0xFF) as u8)
                        } else {
                            (1.0f32, 127u8)
                        }
                    } else {
                        let mut amax = 0.0f32;
                        for j in 0..32 {
                            amax = amax.max(bf16_to_f32(bits[base + j]).abs());
                        }
                        pow2_scale_e4m3(amax)
                    };
                    row_s[r * g_cnt + kb] = sb;
                    let inv = if scale > 0.0 { 1.0f32 / scale } else { 0.0f32 };
                    for j in 0..32 {
                        let v = (bf16_to_f32(bits[base + j]) * inv).clamp(-448.0, 448.0);
                        row_q[r * k + kb * 32 + j] = f32_to_e4m3(v);
                    }
                }
            }
            let chunk_dst = unsafe {
                std::slice::from_raw_parts_mut(out_p.0.add(t * tile_bytes), tile_bytes)
            };
            for g in 0..g_cnt {
                let dst = &mut chunk_dst[g * 528..(g + 1) * 528];
                for lane in 0..32usize {
                    let (gid, tig) = (lane >> 2, lane & 3);
                    let ra = gid;
                    let rb = gid + 8;
                    let k0 = g * 32 + tig * 8;
                    dst[lane * 16..lane * 16 + 8]
                        .copy_from_slice(&row_q[ra * k + k0..ra * k + k0 + 8]);
                    dst[lane * 16 + 8..lane * 16 + 16]
                        .copy_from_slice(&row_q[rb * k + k0..rb * k + k0 + 8]);
                }
                for r in 0..16usize {
                    dst[512 + r] = row_s[r * g_cnt + g];
                }
            }
        }
    });
    Ok((out, ntiles))
}

#[inline]
pub fn f32_to_f16_ceil(v: f32) -> u16 {
    let h = half::f16::from_f32(v);
    let mut bits = h.to_bits();
    if v.is_finite() && v > h.to_f32() && (bits & 0x7FFF) < 0x7BFF {
        bits += 1;
    }
    bits
}

/// Transposed column-major `BF16` (`W2_col [k_in, n_out]`) + static 1-bit dead-column mask
/// for non-routed `ReLU²` projections (`Shared W2`, `Dense MLP W2`, `MTP Shared W2`).
pub struct DenseW2ColHost {
    pub buf: Vec<u16>,
    pub alive_mask: Vec<u32>,
    pub n_out: usize,
    pub k_in: usize,
    pub alive_cols: usize,
}

/// Transpose row-major `[n_out, k_in]` BF16 weights into column-major `[k_in, n_out]`
/// + `[ceil(k_in / 32)]` static non-zero mask (`0-ULP` lossless).
pub fn pack_dense_w2_col_bf16(bits: &[u16], n_out: usize, k_in: usize) -> Result<DenseW2ColHost> {
    ensure!(bits.len() == n_out * k_in, "dense w2 col len {} != {n_out}*{k_in}", bits.len());
    let mut buf = vec![0u16; k_in * n_out];
    let n_words = k_in.div_ceil(32);
    let mut alive_mask = vec![0u32; n_words];
    let mut alive_cols = 0usize;
    for r in 0..n_out {
        let src_row = &bits[r * k_in..(r + 1) * k_in];
        for c in 0..k_in {
            let v = src_row[c];
            buf[c * n_out + r] = v;
        }
    }
    for c in 0..k_in {
        let col = &buf[c * n_out..(c + 1) * n_out];
        if col.iter().any(|&v| (v & 0x7FFF) != 0) {
            alive_mask[c >> 5] |= 1u32 << (c & 31);
            alive_cols += 1;
        }
    }
    Ok(DenseW2ColHost {
        buf,
        alive_mask,
        n_out,
        k_in,
        alive_cols,
    })
}

/// Build `[geom.ns / 32]` static dead-neuron mask for one local MXFP4 expert: bit `u & 31 == 1`
/// iff BOTH `W1[i0 + u, :]` AND `W2[:, i0 + u]` contain at least one non-zero E2M1 weight.
pub fn compute_mxfp4_alive_mask(
    w1_raw: &[u8],
    w2_raw: &[u8],
    geom: &NemoChonkExpertGeom,
) -> Result<Vec<u32>> {
    geom.validate()?;
    let w1_row_cb = geom.d_lat / 2;
    let w2_row_cb = geom.d_exp / 2;
    ensure!(w1_raw.len() == geom.d_exp * w1_row_cb, "w1 raw len {} != {}", w1_raw.len(), geom.d_exp * w1_row_cb);
    ensure!(w2_raw.len() == geom.d_lat * w2_row_cb, "w2 raw len {} != {}", w2_raw.len(), geom.d_lat * w2_row_cb);
    let nkb = geom.ns / 32;
    let mut mask = vec![0u32; nkb];
    for u in 0..geom.ns {
        let orig_u = geom.i0 + u;
        let r1 = &w1_raw[orig_u * w1_row_cb..(orig_u + 1) * w1_row_cb];
        let w1_nz = r1.iter().any(|&b| ((b & 0x7) != 0) || (((b >> 4) & 0x7) != 0));
        if !w1_nz {
            continue;
        }
        let col_byte = orig_u >> 1;
        let shift = (orig_u & 1) * 4;
        let mut w2_nz = false;
        for d in 0..geom.d_lat {
            let nib = (w2_raw[d * w2_row_cb + col_byte] >> shift) & 0xF;
            if (nib & 0x7) != 0 {
                w2_nz = true;
                break;
            }
        }
        if w2_nz {
            mask[u >> 5] |= 1u32 << (u & 31);
        }
    }
    Ok(mask)
}

/// Column-major MXFP4 `W2` (`w2_col [ns, d_lat/2]`) + exact lossless 2-bit relative `UE8M0` scales
/// (`s2_base [nkb, d_lat/32]`, `s2_q2 [nkb, d_lat/4]`, plus sorted exact escape tuples for `delta >= 3`).
pub struct Mxfp4W2ColHost {
    pub w2_col: Vec<u8>,
    pub s2_base: Vec<u8>,
    pub s2_q2: Vec<u8>,
    pub esc_kv: Vec<u64>,
}

pub fn pack_nemochonk_mxfp4_w2_col(
    w2_raw: &[u8],
    s2_raw: &[u8],
    geom: &NemoChonkExpertGeom,
) -> Result<Mxfp4W2ColHost> {
    geom.validate()?;
    let w2_row_cb = geom.d_exp / 2;
    let w2_row_sb = geom.d_exp / 32;
    ensure!(w2_raw.len() == geom.d_lat * w2_row_cb);
    ensure!(s2_raw.len() == geom.d_lat * w2_row_sb);

    let d_cb = geom.d_lat / 2;
    let mut w2_col = vec![0u8; geom.ns * d_cb];
    for u in 0..geom.ns {
        let orig_u = geom.i0 + u;
        let col_byte = orig_u >> 1;
        let shift = (orig_u & 1) * 4;
        let dst = &mut w2_col[u * d_cb..(u + 1) * d_cb];
        for d2 in 0..d_cb {
            let d0 = 2 * d2;
            let d1 = d0 + 1;
            let n0 = (w2_raw[d0 * w2_row_cb + col_byte] >> shift) & 0xF;
            let n1 = (w2_raw[d1 * w2_row_cb + col_byte] >> shift) & 0xF;
            dst[d2] = n0 | (n1 << 4);
        }
    }

    let nkb = geom.ns / 32;
    let b0 = geom.i0 / 32;
    let d32 = geom.d_lat / 32;
    let d_q2_stride = geom.d_lat / 4;
    let mut s2_base = vec![0u8; nkb * d32];
    let mut s2_q2 = vec![0u8; nkb * d_q2_stride];
    let mut esc_kv = Vec::new();
    for b in 0..nkb {
        let gb = b0 + b;
        for g in 0..d32 {
            let mut emax = 0u8;
            for i in 0..32 {
                let d = g * 32 + i;
                emax = emax.max(s2_raw[d * w2_row_sb + gb]);
            }
            s2_base[b * d32 + g] = emax;
            for i in 0..32 {
                let d = g * 32 + i;
                let ev = s2_raw[d * w2_row_sb + gb];
                let delta = emax - ev;
                let q = if delta <= 2 {
                    delta
                } else {
                    esc_kv.push(((b as u64) << 24) | ((d as u64) << 8) | (ev as u64));
                    3u8
                };
                s2_q2[b * d_q2_stride + (d >> 2)] |= q << ((d & 3) * 2);
            }
        }
    }
    Ok(Mxfp4W2ColHost {
        w2_col,
        s2_base,
        s2_q2,
        esc_kv,
    })
}

/// Bijective 4-bit MXFP4 Bit-Plane `W1` (`[ns, d_lat/32]`) + exact FP16 Cauchy-Schwarz remainder
/// bounds (`rem2`, `rem3`) per neuron for progressive zero-loss (`c >= 1.0`) pruning of `P1`/`P0`.
pub struct Mxfp4BpW1Host {
    pub p32: Vec<u32>,
    pub p1: Vec<u32>,
    pub p0: Vec<u32>,
    pub s1: Vec<u8>,
    pub rem2: Vec<u16>,
    pub rem3: Vec<u16>,
}

#[inline]
pub fn mxfp4_bp_w2_approx(s_bit: u32, b2_bit: u32) -> f32 {
    let mag = if b2_bit != 0 { 3.5f32 } else { 0.5f32 };
    if s_bit != 0 { -mag } else { mag }
}

#[inline]
pub fn mxfp4_bp_w3_approx(s_bit: u32, b2_bit: u32, b1_bit: u32) -> f32 {
    let idx = (b2_bit << 1) | b1_bit;
    let mag = match idx {
        0 => 0.25f32,
        1 => 1.25f32,
        2 => 2.5f32,
        _ => 5.0f32,
    };
    if s_bit != 0 { -mag } else { mag }
}

pub fn pack_nemochonk_mxfp4_w1_bp(
    w1_raw: &[u8],
    s1_raw: &[u8],
    geom: &NemoChonkExpertGeom,
) -> Result<Mxfp4BpW1Host> {
    geom.validate()?;
    let row_cb = geom.d_lat / 2;
    let row_sb = geom.d_lat / 32;
    ensure!(w1_raw.len() == geom.d_exp * row_cb);
    ensure!(s1_raw.len() == geom.d_exp * row_sb);

    let mut p32 = vec![0u32; geom.ns * row_sb * 2];
    let mut p1 = vec![0u32; geom.ns * row_sb];
    let mut p0 = vec![0u32; geom.ns * row_sb];
    let mut s1 = vec![0u8; geom.ns * row_sb];
    let mut rem2 = vec![0u16; geom.ns];
    let mut rem3 = vec![0u16; geom.ns];

    for u in 0..geom.ns {
        let orig_u = geom.i0 + u;
        let wr = &w1_raw[orig_u * row_cb..(orig_u + 1) * row_cb];
        let sr = &s1_raw[orig_u * row_sb..(orig_u + 1) * row_sb];
        let mut sq2 = 0.0f64;
        let mut sq3 = 0.0f64;
        for kb in 0..row_sb {
            let sb = sr[kb];
            let sf = e8m0_to_f32(sb);
            s1[u * row_sb + kb] = sb;
            let mut w_p3 = 0u32;
            let mut w_p2 = 0u32;
            let mut w_p1 = 0u32;
            let mut w_p0 = 0u32;
            for j in 0..32usize {
                let c = kb * 32 + j;
                let byte = wr[c >> 1];
                let q = if (c & 1) == 0 { byte & 0xF } else { (byte >> 4) & 0xF };
                let s_b = ((q >> 3) & 1) as u32;
                let b2_b = ((q >> 2) & 1) as u32;
                let b1_b = ((q >> 1) & 1) as u32;
                let b0_b = (q & 1) as u32;
                w_p3 |= s_b << j;
                w_p2 |= b2_b << j;
                w_p1 |= b1_b << j;
                w_p0 |= b0_b << j;

                let wt = e2m1_to_f32(q) * sf;
                let wa2 = mxfp4_bp_w2_approx(s_b, b2_b) * sf;
                let wa3 = mxfp4_bp_w3_approx(s_b, b2_b, b1_b) * sf;
                let d2 = (wt - wa2) as f64;
                let d3 = (wt - wa3) as f64;
                sq2 += d2 * d2;
                sq3 += d3 * d3;
            }
            p32[(u * row_sb + kb) * 2] = w_p3;
            p32[(u * row_sb + kb) * 2 + 1] = w_p2;
            p1[u * row_sb + kb] = w_p1;
            p0[u * row_sb + kb] = w_p0;
        }
        rem2[u] = f32_to_f16_ceil((sq2.sqrt() as f32) * 1.002);
        rem3[u] = f32_to_f16_ceil((sq3.sqrt() as f32) * 1.002);
    }

    Ok(Mxfp4BpW1Host {
        p32,
        p1,
        p0,
        s1,
        rem2,
        rem3,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ergo::pack::unpack_ergo_mx_mtile_f32;

    #[test]
    fn mxfp4_w1_w2_pack_roundtrip_bit_exact() {
        let d_lat = 64usize;
        let d_exp = 64usize;
        let mut w1 = vec![0u8; d_exp * (d_lat / 2)];
        let mut s1 = vec![0u8; d_exp * (d_lat / 32)];
        for (i, b) in w1.iter_mut().enumerate() {
            *b = ((i * 37 + 11) & 0xFF) as u8;
        }
        for (i, b) in s1.iter_mut().enumerate() {
            *b = (115 + (i % 12)) as u8;
        }
        let g = NemoChonkExpertGeom::inner_tp(d_lat, d_exp, 1, 2).unwrap();
        assert_eq!((g.i0, g.ns), (32, 32));
        let mut packed = vec![0u8; g.w1_bytes()];
        pack_nemochonk_mxfp4_w1(&mut packed, &w1, &s1, &g).unwrap();

        let nkb = d_lat / 32;
        let tbytes = mx_mtile_bytes(nkb);
        for t in 0..(g.ns / 16) {
            let dec = unpack_ergo_mx_mtile_f32(&packed[t * tbytes..(t + 1) * tbytes], nkb);
            for r in 0..16 {
                let orig_r = g.i0 + t * 16 + r;
                for c in 0..d_lat {
                    let byte = w1[orig_r * (d_lat / 2) + (c / 2)];
                    let nib = if (c & 1) == 0 { byte & 0xF } else { (byte >> 4) & 0xF };
                    let sc = e8m0_to_f32(s1[orig_r * (d_lat / 32) + (c / 32)]);
                    let want = e2m1_to_f32(nib) * sc;
                    assert_eq!(dec[r * d_lat + c], want, "mismatch at ({orig_r}, {c})");
                }
            }
        }
    }

    #[test]
    fn mxfp4_w2_col_s2_esc_and_alive_mask_bit_exact() {
        let d_lat = 64usize;
        let d_exp = 64usize;
        let g = NemoChonkExpertGeom::inner_tp(d_lat, d_exp, 1, 2).unwrap();
        let mut w1 = vec![0u8; d_exp * (d_lat / 2)];
        let mut s1 = vec![127u8; d_exp * (d_lat / 32)];
        let mut w2 = vec![0u8; d_lat * (d_exp / 2)];
        let mut s2 = vec![127u8; d_lat * (d_exp / 32)];
        for (i, b) in w1.iter_mut().enumerate() {
            *b = ((i * 53 + 7) & 0xFF) as u8;
        }
        for (i, b) in w2.iter_mut().enumerate() {
            *b = ((i * 41 + 3) & 0xFF) as u8;
        }
        for (i, b) in s1.iter_mut().enumerate() {
            *b = (120 + (i % 7)) as u8;
        }
        // Plant multi-decade outlier scales (delta >= 3, including delta == 8) to exercise escape lookup.
        for d in 0..d_lat {
            for b in 0..(d_exp / 32) {
                s2[d * (d_exp / 32) + b] = if d == 5 { 118 } else if d == 37 { 121 } else { 126 };
            }
        }
        // Kill neuron `orig_u = 35` in W1 (`-0.0`/`+0.0` nibbles 8/0) and `orig_u = 42` in W2.
        for j in 0..(d_lat / 2) {
            w1[35 * (d_lat / 2) + j] = 0x80;
        }
        for d in 0..d_lat {
            let idx = d * (d_exp / 2) + (42 >> 1);
            w2[idx] &= 0xF0;
        }

        let mask = compute_mxfp4_alive_mask(&w1, &w2, &g).unwrap();
        assert_eq!(mask.len(), 1);
        assert_eq!((mask[0] >> (35 - 32)) & 1, 0);
        assert_eq!((mask[0] >> (42 - 32)) & 1, 0);
        assert_eq!((mask[0] >> (36 - 32)) & 1, 1);

        let col = pack_nemochonk_mxfp4_w2_col(&w2, &s2, &g).unwrap();
        assert!(!col.esc_kv.is_empty(), "expected scale escapes when delta >= 3");

        let nkb = g.ns / 32;
        let d32 = d_lat / 32;
        let d_q2_stride = d_lat / 4;
        for u in 0..g.ns {
            let orig_u = g.i0 + u;
            let b = u / 32;
            let gb = orig_u / 32;
            for d in 0..d_lat {
                let b_w = w2[d * (d_exp / 2) + (orig_u >> 1)];
                let want_nib = (b_w >> ((orig_u & 1) * 4)) & 0xF;
                let want_e = s2[d * (d_exp / 32) + gb];
                let want = e2m1_to_f32(want_nib) * e8m0_to_f32(want_e);

                let got_byte = col.w2_col[u * (d_lat / 2) + (d >> 1)];
                let got_nib = (got_byte >> ((d & 1) * 4)) & 0xF;
                let q2 = (col.s2_q2[b * d_q2_stride + (d >> 2)] >> ((d & 3) * 2)) & 0x3;
                let got_e = if q2 < 3 {
                    col.s2_base[b * d32 + (d >> 5)] - q2
                } else {
                    let key = ((b as u64) << 16) | (d as u64);
                    let pos = col.esc_kv.binary_search_by_key(&key, |&e| e >> 8).unwrap();
                    (col.esc_kv[pos] & 0xFF) as u8
                };
                let got = e2m1_to_f32(got_nib) * e8m0_to_f32(got_e);
                assert_eq!(got, want, "w2_col mismatch at u={u} d={d}");
            }
        }
    }

    #[test]
    fn mxfp4_bitplane_w1_bijective_and_zero_false_prune() {
        let d_lat = 64usize;
        let d_exp = 32usize;
        let g = NemoChonkExpertGeom::full(d_lat, d_exp);
        let mut w1 = vec![0u8; d_exp * (d_lat / 2)];
        let mut s1 = vec![0u8; d_exp * (d_lat / 32)];
        for (i, b) in w1.iter_mut().enumerate() {
            *b = ((i * 73 + 19) & 0xFF) as u8;
        }
        for (i, b) in s1.iter_mut().enumerate() {
            *b = (122 + (i % 9)) as u8;
        }
        let bp = pack_nemochonk_mxfp4_w1_bp(&w1, &s1, &g).unwrap();
        let row_sb = d_lat / 32;
        for u in 0..d_exp {
            for kb in 0..row_sb {
                for j in 0..32 {
                    let c = kb * 32 + j;
                    let orig = (w1[u * (d_lat / 2) + (c >> 1)] >> ((c & 1) * 4)) & 0xF;
                    let p3 = (bp.p32[(u * row_sb + kb) * 2] >> j) & 1;
                    let p2 = (bp.p32[(u * row_sb + kb) * 2 + 1] >> j) & 1;
                    let p1 = (bp.p1[u * row_sb + kb] >> j) & 1;
                    let p0 = (bp.p0[u * row_sb + kb] >> j) & 1;
                    let rec = ((p3 << 3) | (p2 << 2) | (p1 << 1) | p0) as u8;
                    assert_eq!(rec, orig);
                }
            }
        }
        // Conformal c=1.008 inequality check across random adversarial inputs.
        for seed in 0..32usize {
            let mut x = vec![0.0f32; d_lat];
            let mut xnorm2 = 0.0f32;
            for c in 0..d_lat {
                let v = ((((seed * 97 + c * 31) % 79) as f32) - 39.0) * 0.1;
                x[c] = v;
                xnorm2 += v * v;
            }
            let xnorm = xnorm2.sqrt();
            for u in 0..d_exp {
                let mut exact = 0.0f32;
                let mut y2 = 0.0f32;
                let mut y3 = 0.0f32;
                for kb in 0..row_sb {
                    let sf = e8m0_to_f32(bp.s1[u * row_sb + kb]);
                    for j in 0..32 {
                        let p3 = (bp.p32[(u * row_sb + kb) * 2] >> j) & 1;
                        let p2 = (bp.p32[(u * row_sb + kb) * 2 + 1] >> j) & 1;
                        let p1 = (bp.p1[u * row_sb + kb] >> j) & 1;
                        let p0 = (bp.p0[u * row_sb + kb] >> j) & 1;
                        let q = ((p3 << 3) | (p2 << 2) | (p1 << 1) | p0) as u8;
                        let xv = x[kb * 32 + j];
                        exact += e2m1_to_f32(q) * sf * xv;
                        y2 += mxfp4_bp_w2_approx(p3, p2) * sf * xv;
                        y3 += mxfp4_bp_w3_approx(p3, p2, p1) * sf * xv;
                    }
                }
                let r2 = half::f16::from_bits(bp.rem2[u]).to_f32();
                let r3 = half::f16::from_bits(bp.rem3[u]).to_f32();
                let ub2 = y2 + 1.008 * r2 * xnorm;
                let ub3 = y3 + 1.008 * r3 * xnorm;
                if exact > 0.0 {
                    assert!(ub2 > 0.0, "false prune at stage 2: exact={exact} ub2={ub2}");
                    assert!(ub3 > 0.0, "false prune at stage 3: exact={exact} ub3={ub3}");
                }
            }
        }
    }

    #[test]
    fn dense_w2_col_bf16_roundtrip_and_zero_mask() {
        let n_out = 16usize;
        let k_in = 64usize;
        let mut w = vec![0u16; n_out * k_in];
        for r in 0..n_out {
            for c in 0..k_in {
                w[r * k_in + c] = if c == 7 {
                    0x8000 // -0.0 column
                } else if c == 40 {
                    0x0000 // +0.0 column
                } else {
                    half::bf16::from_f32(((r * 13 + c * 5) % 17) as f32 * 0.25 + 0.25).to_bits()
                };
            }
        }
        let col = pack_dense_w2_col_bf16(&w, n_out, k_in).unwrap();
        assert_eq!(col.alive_cols, 62);
        assert_eq!((col.alive_mask[0] >> 7) & 1, 0);
        assert_eq!((col.alive_mask[1] >> (40 - 32)) & 1, 0);
        assert_eq!((col.alive_mask[0] >> 6) & 1, 1);
        for r in 0..n_out {
            for c in 0..k_in {
                assert_eq!(col.buf[c * n_out + r], w[r * k_in + c]);
            }
        }
    }
}

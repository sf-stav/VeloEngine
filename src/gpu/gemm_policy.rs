//! Policy predicates for the serving GEMMs and the quantisation stay-lists: split-K selection (a function of the weight
//! shape only, so decode and verify share one geometry: batch-invariant, AGENTS.md section 2.4), `m4_*`, name classifiers. Map: `mod.rs`.

use super::*;

/// Split-K factor for the NVFP4 mma serving GEMM: 1 = the plain persistent-grid kernel, S > 1 =
/// `gemm_mma_fp4_splitk_b` partials + `gemm_mma_splitk_reduce_b`. A function of the WEIGHT SHAPE
/// (outn = M, inn = K) ONLY — never of the batch width N: decode (N=1) and verify (N<=16) see
/// identical split geometry, and the cross-split reduce is a fixed-order sum (s = 0..S-1, no
/// atomics), so column 0 stays bit-identical at every N (AGENTS.md §2.4; gate --probe-binv).
///
/// DEFAULT ON (E15, 2026-08-09 — D1 measured +6.9% e2e 27B, +15.4% hy3 down, binv/LOSSLESS
/// green, acceptance better; serving A/B +9% on matched samples). Escape: --splitk-gemm=0
/// (SPMD-safe — ships through TpConfig). --splitk-gemm=<S>=2..8 stays a diagnostics-only
/// FORCE override (single-node A/B only — it does NOT ship the value to the node).
///
/// Split where it pays: a long-K reduction (K >= 8192) with too few output tiles to fill the 288
/// resident blocks. The 27B FFN down-proj (M=5120, K=17408) gets S=4 — 34 k-blocks per warp instead
/// of 136, and 1280 work items instead of 320 tiles (1.11 waves); its TP=2 half (K=8704) gets S=2.
/// S = clamp(K/4096, 1, 8) targets ~32-64 k-blocks per warp per split.
pub(super) fn gemm_fp4_nsplit(outn: usize, inn: usize) -> usize {
    let ntm = outn / 16;
    if ntm > splitk_max_tiles() { return 1; }
    static FORCE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    if let Some(f) = FORCE.get_or_init(|| {
        crate::opts::var(crate::opt!("splitk-gemm")).ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|s| *s >= 2)
    }) {
        // Forced S is head-process env and never ships to the node: under TP the ranks would
        // pick different split geometry and the all-reduce would mix divergent partials. The
        // force is single-node diagnostics only — refuse it (loudly) when TP is live.
        if crate::tp::tp_config().is_some() {
            eprintln!("[splitk] WARNING: --splitk-gemm=<S> force ignored under TP (head-only env; ranks would desync)");
        } else {
            return (*f).clamp(2, SPLITK_MAX_S);
        }
    }
    if !splitk_gemm_enabled() { return 1; }
    let sms = device_sm_count();
    if is_discrete_blackwell_gpu() {
        // Discrete Blackwell GPUs (including 36-SM RTX 5060 Ti up to 188-SM RTX PRO 6000): split
        // whenever tile count underfills resident slots and K is wide enough to keep warps busy.
        // Pure function of (outn, inn, sms) — never of batch N (0.0000000 batch invariant).
        let target_tiles = sms * MMA_FP4_BLOCKS_PER_SM;
        if ntm < sms * 4 && inn >= 2048 {
            let min_k = if ntm < sms * 2 { 1024 } else { 2048 };
            let by_k = inn / min_k;
            let want = target_tiles.div_ceil(ntm.max(1));
            let ns = want.min(by_k).min(SPLITK_MAX_S);
            if ns >= 2 {
                return ns;
            }
        }
    }
    if inn >= 8192 { (inn / 4096).clamp(1, SPLITK_MAX_S) } else { 1 }
}

/// Split-K factor for narrow-M lossless `bf12` serving GEMMs (`gemm_bf12_splitk_b`).
/// Pure function of `(ntiles, inn, device_sm_count())` — never of batch width `N` — so
/// decode (`N=1`) and verify (`N<=16`) execute identical split geometry (0.0000000 batch-invariant).
/// Benefits both 48-SM GB10 (e.g. `hc_down` `grid=8 -> 128`) and 84..188-SM RTX GPUs (`grid=8 -> 512`).
pub(super) fn gemm_bf12_nsplit(ntiles: usize, inn: usize) -> usize {
    if ntiles == 0 || inn < 256 || inn % 32 != 0 { return 1; }
    if crate::numerics::numerics_bitwise() { return 1; }
    if splitk_gemm_disabled() { return 1; }
    let sms = device_sm_count();
    let base_blocks = ntiles.div_ceil(2);
    if base_blocks >= sms * 2 { return 1; }
    let g = inn >> 5;
    let max_s_by_k = if ntiles <= 32 { g / 4 } else { g / 8 };
    let max_s_by_buf = splitk_partials_slots() / ntiles.max(1);
    let target_blocks = sms * 4;
    let want = target_blocks.div_ceil(ntiles.max(1));
    let cap = max_s_by_k.min(max_s_by_buf).min(BF12_SPLITK_MAX_S);
    let raw = want.min(cap);
    if raw < 2 {
        return 1;
    }
    // Prefer power-of-2 split counts when >= 4 so power-of-2 K-groups divide evenly across splits.
    // Round UP only when rounding down would underfill `sms * 2` blocks (avoids doubling split-K
    // reduce traffic on medium-M shapes like `out_proj` `ntiles=128` that already fill 2.7+ waves at S=4).
    if raw >= 4 {
        let down = (1usize << (usize::BITS - 1 - raw.leading_zeros())).max(2);
        let up = raw.next_power_of_two();
        if ntiles * down < sms * 2 && up <= cap && up <= want * 2 {
            up
        } else {
            down
        }
    } else {
        raw
    }
}

/// Split-K factor for narrow-M `INT8_g128` (`W::Int8Grp { k32: true }`) serving GEMMs on high-SM
/// discrete Blackwell GPUs (`sms > 48`). Pure function of `(outn, inn, sms)` — never of batch `N` —
/// keeping decode and verify 0.0000000 batch-invariant while saturating all SMs on Qwen4 `VeloQ2`.
pub(super) fn gemm_i8g128_nsplit(outn: usize, inn: usize) -> usize {
    let ntm = outn / 16;
    if ntm == 0 || inn < 2048 || inn % 128 != 0 { return 1; }
    if !is_discrete_blackwell_gpu() || splitk_gemm_disabled() { return 1; }
    let sms = device_sm_count();
    if ntm >= sms * 2 { return 1; }
    let max_s_by_k = inn / 1024; // keep >= 1 whole 128-K group per warp across 8 warps
    let max_s_by_buf = splitk_partials_slots() / ntm.max(1);
    let want = (sms * 2).div_ceil(ntm.max(1));
    let cap = max_s_by_k.min(max_s_by_buf).min(SPLITK_MAX_S);
    let raw = want.min(cap);
    if raw < 2 {
        return 1;
    }
    // Snap >= 3 up to power-of-2 when cap allows (e.g. `out_proj` ng=32: S=3 leaves 5 idle warps on
    // a 2nd group iter, whereas S=4 assigns exactly 1 group per warp with zero tail!).
    if raw >= 3 {
        let up = raw.next_power_of_two();
        if up <= cap {
            return up;
        }
    }
    raw
}

/// Split-K factor for narrow-M unified `FP8` (`W::Fp8 { k32: true }`) serving GEMMs on high-SM
/// discrete Blackwell GPUs (`sms > 48`). Pure function of `(outn, inn, sms)` — never of batch `N` —
/// keeping decode and verify 0.0000000 batch-invariant while saturating all SMs on `out_proj`,
/// `o_proj`, `shared_expert`, and `q/k/v_proj`.
pub(super) fn gemm_fp8_nsplit(outn: usize, inn: usize) -> usize {
    let ntm = outn / 16;
    if ntm == 0 || inn < 512 || inn % 256 != 0 { return 1; }
    if !is_discrete_blackwell_gpu() || splitk_gemm_disabled() { return 1; }
    let sms = device_sm_count();
    if ntm >= sms * 2 { return 1; }
    let max_s_by_k = (inn / 256).min(SPLITK_MAX_S); // >= 1 k32-block per warp across 8 warps
    let max_s_by_buf = splitk_partials_slots() / ntm.max(1);
    let want = (sms * 2).div_ceil(ntm.max(1));
    let cap = max_s_by_k.min(max_s_by_buf);
    let raw = want.min(cap);
    if raw < 2 {
        return 1;
    }
    if raw >= 3 {
        let up = raw.next_power_of_two();
        if up <= cap {
            return up;
        }
    }
    raw
}

/// Split-K factor for `hc_down_sk_fp8[_k32]_b` hyper-connection down-projection.
/// Pure function of `(lr, rw, k32, sms)` — never of batch width `N` — keeping decode (`N=1`) and
/// verify (`N<=16`) 0.0000000 batch-invariant while scaling from `SK=6` (48-SM GB10) up to `SK=32`
/// (84..188-SM discrete Blackwell GPUs).
pub(super) fn hc_down_fp8_sk(lr: usize, rw: usize, k32: bool) -> usize {
    let nk = rw / if k32 { 32 } else { 16 };
    let sms = device_sm_count();
    if sms > GB10_SMS && !crate::numerics::numerics_bitwise() {
        let mt_n = (lr / 16).max(1);
        let max_sk = (nk / 8).max(1).min(32);
        let want = (sms * 2).div_ceil(mt_n).next_power_of_two();
        want.min(max_sk).max(6).min(nk.max(1))
    } else if nk >= 6 {
        6usize
    } else {
        1usize
    }
}

/// Split-K factor for `hc_down_sk_i8g128_k32_b` hyper-connection down-projection.
/// Pure function of `(lr, rw, sms)` — `SK=8` (128 CTAs) on 48-SM GB10, `SK=16` (256 CTAs) on
/// high-SM discrete Blackwell GPUs (`sms > 48`) when `ng = rw/128 >= 16`.
pub(super) fn hc_down_i8g128_sk(lr: usize, rw: usize) -> usize {
    let ng = rw / 128;
    let sms = device_sm_count();
    if sms > GB10_SMS && !crate::numerics::numerics_bitwise() && ng >= 16 {
        let mt_n = (lr / 16).max(1);
        let want = (sms * 2).div_ceil(mt_n).next_power_of_two();
        want.min(ng / 4).min(16).max(8)
    } else if ng >= 8 {
        8usize
    } else {
        1usize
    }
}

/// True on high-SM discrete Blackwell GPUs (`sms > 48`) when bitwise-frozen mode is off.
#[inline]
pub fn is_high_sm_gpu() -> bool {
    device_sm_count() > GB10_SMS && !crate::numerics::numerics_bitwise()
}

/// True on ANY discrete Blackwell GPU (`!is_integrated_uma()`, including 36-SM RTX 5060 Ti up to
/// 188-SM RTX PRO 6000) when bitwise-frozen mode is off. Keeps 48-SM integrated GB10 UMA unchanged.
#[inline]
pub fn is_discrete_blackwell_gpu() -> bool {
    (!crate::memwatch::is_integrated_uma() || device_sm_count() > GB10_SMS)
        && !crate::numerics::numerics_bitwise()
}

/// Split-K factor for `Df2Round` NVFP4 projections (`gemm_mma_fp4_splitk[_n32|_n64]_b`).
/// Pure function of `(m, k, sms)` — never of `n_cols` — preserving 0-ULP batch invariance across
/// `n_cols = 1..=64` while saturating 36..188-SM discrete GPUs on `k/v_proj` (16 tiles) and
/// `q/o/down_proj` (128 tiles). Fits strictly inside `DF2_SPLITK_MAX_SLOTS = 1024` tiles (4 MiB).
pub(crate) fn df2_fp4_nsplit(m: usize, k: usize) -> usize {
    if !is_discrete_blackwell_gpu() || splitk_gemm_disabled() { return 1; }
    let ntm = m / 16;
    if ntm == 0 || k < 1024 || k % 32 != 0 { return 1; }
    let sms = device_sm_count();
    if ntm >= sms * 2 { return 1; }
    let npair = k / 32;
    let warp_rounds = npair / 8;
    let max_s_by_k = warp_rounds.min(SPLITK_MAX_S);
    let max_s_by_buf = 1024 / ntm.max(1);
    let want = (sms * 4).div_ceil(ntm.max(1));
    let cap = max_s_by_k.min(max_s_by_buf);
    let raw = want.min(cap);
    if raw < 2 {
        return 1;
    }
    // Prefer the largest exact divisor of `warp_rounds` <= `raw` so all 8 warps across every
    // split finish with zero tail-iteration waste (e.g. `k=2048` -> S=4 or S=8, `k=6144` -> S=6).
    if warp_rounds > 0 && warp_rounds % raw != 0 {
        for s in (2..raw).rev() {
            if warp_rounds % s == 0 && ntm * s >= sms * 2 {
                return s;
            }
        }
    }
    raw
}

/// SPMD-safe disable check: honors both local `--splitk-gemm=0` and the head's shipped `TpConfig`.
fn splitk_gemm_disabled() -> bool {
    crate::opts::var(crate::opt!("splitk-gemm")).as_deref() == Ok("0")
        || crate::tp::tp_config().is_some_and(|c| !c.splitk_gemm)
}

/// `--splitk-gemm` (CLI) or a shipped TpConfig from a TP head. Env-first, then the shipped config,
/// then auto-on for high-SM (>48 SM) discrete GPUs; `--splitk-gemm=0` always disables (SPMD-safe).
fn splitk_gemm_enabled() -> bool {
    if splitk_gemm_disabled() { return false; }
    crate::opts::var(crate::opt!("splitk-gemm")).is_ok()
        || crate::tp::tp_config().map(|c| c.splitk_gemm).unwrap_or(false)
        || is_discrete_blackwell_gpu()
}

/// MXFP4-native design §1/§3.3 stay-list: tensors that run the bf16 chain even in native mode —
/// the LM head (its logits decide the argmax; a W4A4 head flips near-ties, measured 2026-08-07)
/// and the embed (gather-only, no activation quant; design keeps it standard). Same rule as the
/// MTP-head allowlist; the loader remembers their qweight ptrs.
pub(super) fn design_stay_list(name: &str) -> bool {
    name == "lm_head.weight" || name.ends_with(".embed_tokens.weight")
}

/// MTP-head tensor in the loader's gwn names? qwen names the head `mtp.*`; hy_v3's MTP block
/// lives at `model.layers.<num_layers>.*` (the layer-80 block). mxfp4-native mode routes
/// these to the bf16 chain — the head's logits decide draft acceptance, and a W4A4 head
/// erodes near-tie acceptance (the C4 lesson, measured on qwen). Same rule as the qwen
/// `"mtp."` prefix check it generalizes.
pub(super) fn m4_safe_on(env: &str) -> bool { env == "safe" }

/// --pf-mixer4 membership: 'all'/'1' = every mixer; 'safe' = out_proj/o_proj/qkv_proj
/// (everything but the GDN fused in_proj); otherwise a comma list of name substrings
/// ('out_proj,o_proj') for bisecting which projection family breaks the gate.
pub(super) fn m4_member(env: &str, name: &str) -> bool {
    if env == "all" || env == "1" { return true; }
    if env == "safe" { return !name.contains("in_proj"); }
    env.split(',').map(str::trim).any(|p| !p.is_empty() && name.contains(p))
}

pub(super) fn is_qkv_projection_name(name: &str) -> bool {
    // GDN/attention projection family — outputs feed the softmax or the GDN RECURRENCE
    // (a/b/z gates), both of which amplify activation-quant noise at structural
    // boundaries. in_proj_qkv/a/b/z + out_proj under linear_attn; classic q/k/v/o too.
    name.contains("in_proj") || name.contains("out_proj")
        || name.contains("q_proj") || name.contains("k_proj") || name.contains("v_proj")
        || name.contains("o_proj") || name.contains("qkv_proj")
}
pub(super) fn is_mtp_head_name(name: &str, is_hy3: bool, num_layers: usize) -> bool {
    name.starts_with("mtp.")
        || (is_hy3 && name.starts_with(&format!("model.layers.{}.", num_layers)))
}

/// Bisect knob (35B MoE binv hunt, 2026-08-07): allowlist the stacked expert weights so they run
/// the mode-off (dequant+bf16) grouped/slot kernels — proven bitwise binv on the 122B — instead
/// of the native W4A4 grouped/slot kernels. Lossless-at-depth-2 flipping on this knob pins the
/// break to the native MoE kernels vs the GDN/attention path.
pub(super) fn experts_stay_list(name: &str) -> bool {
    crate::opts::var(crate::opt!("mxfp4-allow-experts")).is_ok() && name.contains(".mlp.experts.")
}

#[cfg(test)]
mod rtx_opt_gpu_tests {
    use super::*;
    use cudarc::driver::{CudaDevice, DevicePtr, LaunchAsync, LaunchConfig};
    use cudarc::nvrtc::Ptx;
    use half::bf16;

    fn det_bf16(len: usize, seed: u64, scale: f32) -> Vec<bf16> {
        let mut s = seed;
        (0..len).map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = (((s >> 33) as f32) / ((1u64 << 31) as f32) - 0.5) * 2.0 * scale;
            bf16::from_f32(v)
        }).collect()
    }

    fn det_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..len).map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 33) as f32) / ((1u64 << 31) as f32) - 0.5) * 2.0 * scale
        }).collect()
    }

    #[test]
    fn hc_up_mix_bf12_and_norm_winj_parity_and_binv() {
        let Ok(dev) = CudaDevice::new(0) else { return; };
        let fnames = [
            "gemm_bf12_b", "gemm_bf12_splitk_b", "gemm_bf12_splitk_reduce_b",
            "hc_up_mix_bf12_b", "silu_div_b", "hc_mix_b",
            "hc_inj_norm_b", "hc_winj_b", "hc_inj_norm_winj_b",
        ];
        dev.load_ptx(Ptx::from_src(crate::ptx_embed::GPU_BATCH), "rtx_hc_test", &fnames).unwrap();
        let gf = |n: &str| dev.get_func("rtx_hc_test", n).unwrap();

        let (h, hcn, lr, max_n) = (256usize, 4usize, 64usize, 16usize);
        let rw = h * hcn;

        // 1) Verify `hc_inj_norm_winj_b` is 0-ULP bit-identical to `hc_inj_norm_b + hc_winj_b` across B=1,4,16.
        let resid0 = det_bf16(rw * max_n, 0x1111, 0.8);
        let y_prev = det_bf16(h * max_n, 0x2222, 0.5);
        let inj0 = det_f32(hcn * max_n, 0x3333, 1.5);
        let norm_w = det_f32(rw, 0x4444, 0.25);
        let winj = det_bf16(hcn * rw, 0x5555, 0.3);
        let d_y = dev.htod_sync_copy(&y_prev).unwrap();
        let d_nw = dev.htod_sync_copy(&norm_w).unwrap();
        let d_wj = dev.htod_sync_copy(&winj).unwrap();
        let eps = 1e-6f32;
        for &b in &[1usize, 4, 16] {
            let d_r_ref = dev.htod_sync_copy(&resid0[..rw * b]).unwrap();
            let d_r_fus = dev.htod_sync_copy(&resid0[..rw * b]).unwrap();
            let d_i_ref = dev.htod_sync_copy(&inj0[..hcn * b]).unwrap();
            let d_i_fus = dev.htod_sync_copy(&inj0[..hcn * b]).unwrap();
            let d_hn_ref = dev.alloc_zeros::<bf16>(rw * b).unwrap();
            let d_hn_fus = dev.alloc_zeros::<bf16>(rw * b).unwrap();
            unsafe {
                gf("hc_inj_norm_b").launch(
                    LaunchConfig { grid_dim: ((b * hcn) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*d_hn_ref.device_ptr() as u64, *d_r_ref.device_ptr() as u64, *d_y.device_ptr() as u64,
                     *d_i_ref.device_ptr() as u64, *d_nw.device_ptr() as u64, h as i32, hcn as i32, b as i32, eps.to_bits()),
                ).unwrap();
                gf("hc_winj_b").launch(
                    LaunchConfig { grid_dim: ((b * hcn) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*d_i_ref.device_ptr() as u64, *d_hn_ref.device_ptr() as u64, *d_wj.device_ptr() as u64,
                     rw as i32, hcn as i32, b as i32),
                ).unwrap();
                gf("hc_inj_norm_winj_b").launch(
                    LaunchConfig { grid_dim: (b as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*d_hn_fus.device_ptr() as u64, *d_r_fus.device_ptr() as u64, *d_y.device_ptr() as u64,
                     *d_i_fus.device_ptr() as u64, *d_nw.device_ptr() as u64, *d_wj.device_ptr() as u64,
                     h as i32, hcn as i32, b as i32, eps.to_bits()),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let hn_r = dev.dtoh_sync_copy(&d_hn_ref).unwrap();
            let hn_f = dev.dtoh_sync_copy(&d_hn_fus).unwrap();
            let r_r = dev.dtoh_sync_copy(&d_r_ref).unwrap();
            let r_f = dev.dtoh_sync_copy(&d_r_fus).unwrap();
            let i_r = dev.dtoh_sync_copy(&d_i_ref).unwrap();
            let i_f = dev.dtoh_sync_copy(&d_i_fus).unwrap();
            assert_eq!(hn_r.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                       hn_f.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                       "hc_inj_norm_winj_b hn mismatch at B={b}");
            assert_eq!(r_r.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                       r_f.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                       "hc_inj_norm_winj_b resid mismatch at B={b}");
            for (k, (&a, &c)) in i_r.iter().zip(&i_f).enumerate() {
                assert!((a - c).abs() <= 1e-6, "hc_inj_norm_winj_b inj[{k}] diff at B={b}: {a} vs {c}");
            }
        }

        // 2) Verify `hc_mix_b` gridDim.y parallelization is 0-ULP bit-identical to gridDim.y=1.
        let hn_host = det_bf16(rw * max_n, 0x6666, 0.7);
        let uu_host = det_bf16(rw * max_n, 0x7777, 1.2);
        let d_hn = dev.htod_sync_copy(&hn_host).unwrap();
        let d_uu = dev.htod_sync_copy(&uu_host).unwrap();
        let d_m1 = dev.alloc_zeros::<bf16>(h * max_n).unwrap();
        let d_m2 = dev.alloc_zeros::<bf16>(h * max_n).unwrap();
        unsafe {
            gf("hc_mix_b").launch(
                LaunchConfig { grid_dim: (max_n as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*d_m1.device_ptr() as u64, 0u64, *d_hn.device_ptr() as u64, *d_uu.device_ptr() as u64,
                 0u64, h as i32, hcn as i32, max_n as i32),
            ).unwrap();
            gf("hc_mix_b").launch(
                LaunchConfig { grid_dim: (max_n as u32, ((h >> 3).div_ceil(16)) as u32, 1), block_dim: (16, 1, 1), shared_mem_bytes: 0 },
                (*d_m2.device_ptr() as u64, 0u64, *d_hn.device_ptr() as u64, *d_uu.device_ptr() as u64,
                 0u64, h as i32, hcn as i32, max_n as i32),
            ).unwrap();
        }
        dev.synchronize().unwrap();
        assert_eq!(
            dev.dtoh_sync_copy(&d_m1).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            dev.dtoh_sync_copy(&d_m2).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "hc_mix_b gridDim.y parallelization diverged"
        );

        // 3) Verify fused `gemm_bf12_splitk_b + hc_up_mix_bf12_b` vs unfused + 0-ULP batch invariance across N=1,4,8,16.
        let w_dn_bf = det_bf16(lr * rw, 0x8888, 0.2);
        let w_up_bf = det_bf16(rw * lr, 0x9999, 0.2);
        let w_dn_u16: Vec<u16> = w_dn_bf.iter().map(|v| v.to_bits()).collect();
        let w_up_u16: Vec<u16> = w_up_bf.iter().map(|v| v.to_bits()).collect();
        let p_dn = crate::bf12::b32_pack_bf12(&w_dn_u16, lr, rw);
        let p_up = crate::bf12::b32_pack_bf12(&w_up_u16, rw, lr);
        let d_dn_b = dev.htod_sync_copy(&p_dn.buf).unwrap();
        let d_dn_eo = dev.htod_sync_copy(&p_dn.esc_off).unwrap();
        let d_dn_ek = dev.htod_sync_copy(&p_dn.esc_kv).unwrap();
        let d_up_b = dev.htod_sync_copy(&p_up.buf).unwrap();
        let d_up_eo = dev.htod_sync_copy(&p_up.esc_off).unwrap();
        let d_up_ek = dev.htod_sync_copy(&p_up.esc_kv).unwrap();
        let ns_dn = 4usize;
        let d_part = dev.alloc_zeros::<f32>(p_dn.ntiles * ns_dn * 256).unwrap();

        let mut fused_col0_n1: Option<Vec<u16>> = None;
        for &n in &[1usize, 4, 8, 16] {
            let d_dd = dev.alloc_zeros::<bf16>(lr * n).unwrap();
            let d_uu = dev.alloc_zeros::<bf16>(rw * n).unwrap();
            let d_out_ref = dev.alloc_zeros::<bf16>(h * n).unwrap();
            let d_out_fus = dev.alloc_zeros::<bf16>(h * n).unwrap();
            unsafe {
                // Split-K down into partials (shared input for both fused & unfused)
                gf("gemm_bf12_splitk_b").launch(
                    LaunchConfig { grid_dim: (p_dn.ntiles as u32, ns_dn as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                    (*d_part.device_ptr() as u64, *d_dn_b.device_ptr() as u64, *d_dn_eo.device_ptr() as u64,
                     *d_dn_ek.device_ptr() as u64, p_dn.e_base, *d_hn.device_ptr() as u64,
                     rw as i32, n as i32, p_dn.ntiles as i32, ns_dn as i32),
                ).unwrap();
                // Unfused path: reduce -> silu_div -> gemm_bf12_b -> hc_mix_b
                gf("gemm_bf12_splitk_reduce_b").launch(
                    LaunchConfig { grid_dim: (p_dn.ntiles as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*d_dd.device_ptr() as u64, *d_part.device_ptr() as u64, lr as i32, n as i32, ns_dn as i32),
                ).unwrap();
                gf("silu_div_b").launch(
                    LaunchConfig { grid_dim: ((lr * n).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*d_dd.device_ptr() as u64, hcn as f32, (lr * n) as i32),
                ).unwrap();
                gf("gemm_bf12_b").launch(
                    LaunchConfig { grid_dim: (p_up.ntiles.div_ceil(2) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*d_uu.device_ptr() as u64, *d_up_b.device_ptr() as u64, *d_up_eo.device_ptr() as u64,
                     *d_up_ek.device_ptr() as u64, p_up.e_base, *d_dd.device_ptr() as u64,
                     rw as i32, lr as i32, n as i32, p_up.ntiles as i32),
                ).unwrap();
                gf("hc_mix_b").launch(
                    LaunchConfig { grid_dim: (n as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*d_out_ref.device_ptr() as u64, 0u64, *d_hn.device_ptr() as u64, *d_uu.device_ptr() as u64,
                     0u64, h as i32, hcn as i32, n as i32),
                ).unwrap();
                // Fused path: hc_up_mix_bf12_b directly from d_part
                gf("hc_up_mix_bf12_b").launch(
                    LaunchConfig { grid_dim: ((h / 16) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: (n * lr * 2) as u32 },
                    (*d_out_fus.device_ptr() as u64, *d_up_b.device_ptr() as u64, *d_up_eo.device_ptr() as u64,
                     *d_up_ek.device_ptr() as u64, p_up.e_base, *d_hn.device_ptr() as u64,
                     *d_part.device_ptr() as u64, h as i32, lr as i32, n as i32, ns_dn as i32),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let o_ref = dev.dtoh_sync_copy(&d_out_ref).unwrap();
            let o_fus = dev.dtoh_sync_copy(&d_out_fus).unwrap();
            let mut max_diff = 0.0f32;
            for (a, b) in o_ref.iter().zip(&o_fus) {
                let d = (a.to_f32() - b.to_f32()).abs();
                if d > max_diff { max_diff = d; }
            }
            assert!(max_diff <= 1e-2, "hc_up_mix_bf12_b parity diff {max_diff} at N={n}");
            let col0: Vec<u16> = o_fus[..h].iter().map(|v| v.to_bits()).collect();
            if let Some(ref c1) = fused_col0_n1 {
                assert_eq!(c1, &col0, "hc_up_mix_bf12_b broke 0-ULP batch invariance at N={n}");
            } else {
                fused_col0_n1 = Some(col0);
            }
        }
    }

    #[test]
    fn gemm_bf12_splitk_n32_exact_0ulp_parity() {
        let Ok(dev) = CudaDevice::new(0) else { return; };
        let fnames = [
            "gemm_bf12_splitk_b", "gemm_bf12_splitk_reduce_b", "gemm_bf12_splitk_reduce_f32_b",
            "gemm_bf12_splitk_n32_b", "gemm_bf12_splitk_reduce_n32_b", "gemm_bf12_splitk_reduce_f32_n32_b",
        ];
        dev.load_ptx(Ptx::from_src(crate::ptx_embed::GPU_BATCH), "rtx_bf12_n32", &fnames).unwrap();
        let gf = |n: &str| dev.get_func("rtx_bf12_n32", n).unwrap();

        let (m, k, ns) = (128usize, 512usize, 4usize);
        let w_u16: Vec<u16> = det_bf16(m * k, 0xA101, 0.5).iter().map(|v| v.to_bits()).collect();
        let pk = crate::bf12::b32_pack_bf12(&w_u16, m, k);
        let d_b = dev.htod_sync_copy(&pk.buf).unwrap();
        let d_eo = dev.htod_sync_copy(&pk.esc_off).unwrap();
        let d_ek = dev.htod_sync_copy(&pk.esc_kv).unwrap();
        let d_x = dev.htod_sync_copy(&det_bf16(32 * k, 0xA202, 0.7)).unwrap();
        let d_p = dev.alloc_zeros::<f32>(pk.ntiles * ns * 512).unwrap();

        for &n in &[17usize, 24, 32] {
            let d_ref_b = dev.alloc_zeros::<bf16>(m * n).unwrap();
            let d_n32_b = dev.alloc_zeros::<bf16>(m * n).unwrap();
            let d_ref_f = dev.alloc_zeros::<f32>(m * n).unwrap();
            let d_n32_f = dev.alloc_zeros::<f32>(m * n).unwrap();
            unsafe {
                for c0 in (0..n).step_by(16) {
                    let cb = 16usize.min(n - c0);
                    let xp = *d_x.device_ptr() as u64 + (c0 * k * 2) as u64;
                    gf("gemm_bf12_splitk_b").launch(
                        LaunchConfig { grid_dim: (pk.ntiles as u32, ns as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                        (*d_p.device_ptr() as u64, *d_b.device_ptr() as u64, *d_eo.device_ptr() as u64,
                         *d_ek.device_ptr() as u64, pk.e_base, xp, k as i32, cb as i32, pk.ntiles as i32, ns as i32),
                    ).unwrap();
                    gf("gemm_bf12_splitk_reduce_b").launch(
                        LaunchConfig { grid_dim: (pk.ntiles as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (*d_ref_b.device_ptr() as u64 + (c0 * m * 2) as u64, *d_p.device_ptr() as u64, m as i32, cb as i32, ns as i32),
                    ).unwrap();
                    gf("gemm_bf12_splitk_reduce_f32_b").launch(
                        LaunchConfig { grid_dim: (pk.ntiles as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (*d_ref_f.device_ptr() as u64 + (c0 * m * 4) as u64, *d_p.device_ptr() as u64, m as i32, cb as i32, ns as i32),
                    ).unwrap();
                }
                gf("gemm_bf12_splitk_n32_b").launch(
                    LaunchConfig { grid_dim: (pk.ntiles as u32, ns as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                    (*d_p.device_ptr() as u64, *d_b.device_ptr() as u64, *d_eo.device_ptr() as u64,
                     *d_ek.device_ptr() as u64, pk.e_base, *d_x.device_ptr() as u64,
                     k as i32, n as i32, pk.ntiles as i32, ns as i32),
                ).unwrap();
                gf("gemm_bf12_splitk_reduce_n32_b").launch(
                    LaunchConfig { grid_dim: (pk.ntiles as u32, 2, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*d_n32_b.device_ptr() as u64, *d_p.device_ptr() as u64, m as i32, n as i32, ns as i32),
                ).unwrap();
                gf("gemm_bf12_splitk_reduce_f32_n32_b").launch(
                    LaunchConfig { grid_dim: (pk.ntiles as u32, 2, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*d_n32_f.device_ptr() as u64, *d_p.device_ptr() as u64, m as i32, n as i32, ns as i32),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            assert_eq!(
                dev.dtoh_sync_copy(&d_ref_b).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                dev.dtoh_sync_copy(&d_n32_b).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "gemm_bf12_splitk_n32_b BF16 mismatch at N={n}"
            );
            assert_eq!(
                dev.dtoh_sync_copy(&d_ref_f).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                dev.dtoh_sync_copy(&d_n32_f).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "gemm_bf12_splitk_n32_b F32 mismatch at N={n}"
            );
        }
    }

    #[test]
    fn gemm_mma_fp4_prefetch_and_splitk_n32_exact_parity() {
        let Ok(dev) = CudaDevice::new(0) else { return; };
        let fnames = [
            "gemm_mma_fp4_b", "gemm_mma_fp4_splitk_b", "gemm_mma_splitk_reduce_b",
            "gemm_mma_fp4_splitk_n32_b", "gemm_mma_splitk_reduce_n32_b",
        ];
        dev.load_ptx(Ptx::from_src(crate::ptx_embed::GPU_BATCH), "rtx_fp4_n32", &fnames).unwrap();
        let gf = |n: &str| dev.get_func("rtx_fp4_n32", n).unwrap();

        let (m, k, ns) = (128usize, 1024usize, 4usize);
        let ntm = m / 16;
        let w_bf = det_bf16(m * k, 0xB101, 0.6);
        let qt = crate::quant::quantize_nvfp4_46mse_bf16(&w_bf, m, k);
        let (wt, st) = crate::quant::repack_nvfp4_mma(&qt.qweight, &qt.scales, m, k);
        let gsv = vec![1.0f32 / qt.global_scale; ntm];
        let d_wt = dev.htod_sync_copy(&wt).unwrap();
        let d_st = dev.htod_sync_copy(&st).unwrap();
        let d_gs = dev.htod_sync_copy(&gsv).unwrap();
        let d_x = dev.htod_sync_copy(&det_bf16(32 * k, 0xB202, 0.7)).unwrap();
        let d_p = dev.alloc_zeros::<f32>(ntm * ns * 512).unwrap();

        // 1B: 0-ULP batch invariance of `gemm_mma_fp4_b` (2-deep streaming prefetch + dead-half skip).
        let mut ref_cols: Vec<Vec<u16>> = Vec::new();
        for c in 0..16 {
            let d_o1 = dev.alloc_zeros::<bf16>(m).unwrap();
            unsafe {
                gf("gemm_mma_fp4_b").launch(
                    LaunchConfig { grid_dim: (ntm as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*d_o1.device_ptr() as u64, *d_wt.device_ptr() as u64, *d_st.device_ptr() as u64,
                     *d_gs.device_ptr() as u64, *d_x.device_ptr() as u64 + (c * k * 2) as u64,
                     m as i32, k as i32, 1i32, 0u64, 0i32),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            ref_cols.push(dev.dtoh_sync_copy(&d_o1).unwrap().iter().map(|v| v.to_bits()).collect());
        }
        for &n in &[8usize, 16] {
            let d_on = dev.alloc_zeros::<bf16>(m * n).unwrap();
            unsafe {
                gf("gemm_mma_fp4_b").launch(
                    LaunchConfig { grid_dim: (ntm as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*d_on.device_ptr() as u64, *d_wt.device_ptr() as u64, *d_st.device_ptr() as u64,
                     *d_gs.device_ptr() as u64, *d_x.device_ptr() as u64,
                     m as i32, k as i32, n as i32, 0u64, 0i32),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let got: Vec<u16> = dev.dtoh_sync_copy(&d_on).unwrap().iter().map(|v| v.to_bits()).collect();
            for c in 0..n {
                assert_eq!(&got[c * m..(c + 1) * m], &ref_cols[c][..], "gemm_mma_fp4_b binv failed N={n} col={c}");
            }
        }

        // 3A: 0-ULP parity of `gemm_mma_fp4_splitk_n32_b` vs 16-col chunks for N=17, 24, 32 (BF16 + F32).
        for &n in &[17usize, 24, 32] {
            let d_ref_b = dev.alloc_zeros::<bf16>(m * n).unwrap();
            let d_n32_b = dev.alloc_zeros::<bf16>(m * n).unwrap();
            let d_ref_f = dev.alloc_zeros::<f32>(m * n).unwrap();
            let d_n32_f = dev.alloc_zeros::<f32>(m * n).unwrap();
            unsafe {
                for c0 in (0..n).step_by(16) {
                    let cb = 16usize.min(n - c0);
                    let xp = *d_x.device_ptr() as u64 + (c0 * k * 2) as u64;
                    gf("gemm_mma_fp4_splitk_b").launch(
                        LaunchConfig { grid_dim: ((ntm * ns) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (*d_p.device_ptr() as u64, *d_wt.device_ptr() as u64, *d_st.device_ptr() as u64,
                         xp, m as i32, k as i32, cb as i32, ns as i32),
                    ).unwrap();
                    gf("gemm_mma_splitk_reduce_b").launch(
                        LaunchConfig { grid_dim: (ntm as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (*d_ref_b.device_ptr() as u64 + (c0 * m * 2) as u64, *d_p.device_ptr() as u64,
                         *d_gs.device_ptr() as u64, m as i32, cb as i32, ns as i32, 0u64),
                    ).unwrap();
                    gf("gemm_mma_splitk_reduce_b").launch(
                        LaunchConfig { grid_dim: (ntm as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (0u64, *d_p.device_ptr() as u64, *d_gs.device_ptr() as u64,
                         m as i32, cb as i32, ns as i32, *d_ref_f.device_ptr() as u64 + (c0 * m * 4) as u64),
                    ).unwrap();
                }
                gf("gemm_mma_fp4_splitk_n32_b").launch(
                    LaunchConfig { grid_dim: ((ntm * ns) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*d_p.device_ptr() as u64, *d_wt.device_ptr() as u64, *d_st.device_ptr() as u64,
                     *d_x.device_ptr() as u64, m as i32, k as i32, n as i32, ns as i32),
                ).unwrap();
                gf("gemm_mma_splitk_reduce_n32_b").launch(
                    LaunchConfig { grid_dim: (ntm as u32, 2, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*d_n32_b.device_ptr() as u64, *d_p.device_ptr() as u64, *d_gs.device_ptr() as u64,
                     m as i32, n as i32, ns as i32, 0u64),
                ).unwrap();
                gf("gemm_mma_splitk_reduce_n32_b").launch(
                    LaunchConfig { grid_dim: (ntm as u32, 2, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (0u64, *d_p.device_ptr() as u64, *d_gs.device_ptr() as u64,
                     m as i32, n as i32, ns as i32, *d_n32_f.device_ptr() as u64),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            assert_eq!(
                dev.dtoh_sync_copy(&d_ref_b).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                dev.dtoh_sync_copy(&d_n32_b).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "gemm_mma_fp4_splitk_n32_b BF16 mismatch at N={n}"
            );
            assert_eq!(
                dev.dtoh_sync_copy(&d_ref_f).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                dev.dtoh_sync_copy(&d_n32_f).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "gemm_mma_fp4_splitk_n32_b F32 mismatch at N={n}"
            );
        }
    }

    #[test]
    fn gemm_mma_i8g128_n32_and_splitk_exact_parity() {
        let Ok(dev) = CudaDevice::new(0) else { return; };
        let fnames = [
            "fp8_repack_e_b", "gemm_mma_i8g128_k32_b", "gemm_mma_i8g128_k32_n32_b", "gemm_mma_i8g128_k32_n64_b",
            "gemm_mma_i8g128_k32_splitk_b", "gemm_mma_i8g128_k32_splitk_n32_b",
            "gemm_mma_splitk_reduce_b", "gemm_mma_splitk_reduce_n32_b",
        ];
        dev.load_ptx(Ptx::from_src(crate::ptx_embed::GPU_BATCH), "rtx_i8_n32", &fnames).unwrap();
        let gf = |n: &str| dev.get_func("rtx_i8_n32", n).unwrap();

        let (m, k, ns) = (128usize, 2048usize, 2usize);
        let ntm = m / 16;
        let w_bf = det_bf16(m * k, 0xC101, 0.5);
        let (qw_k16, sc, _) = crate::quant::quantize_int8_g128(&w_bf, m, k);
        let d_k16 = dev.htod_sync_copy(&qw_k16).unwrap();
        let d_k32 = dev.alloc_zeros::<u8>(m * k).unwrap();
        let d_sc = dev.htod_sync_copy(&sc).unwrap();
        let d_x = dev.htod_sync_copy(&det_bf16(32 * k, 0xC202, 0.6)).unwrap();
        let d_p = dev.alloc_zeros::<f32>(ntm * ns * 512).unwrap();
        unsafe {
            gf("fp8_repack_e_b").launch(
                LaunchConfig { grid_dim: (2048, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                (*d_k16.device_ptr() as u64, *d_k32.device_ptr() as u64, m as i32, k as i32),
            ).unwrap();
        }
        dev.synchronize().unwrap();

        for &n in &[17usize, 24, 32] {
            let d_ref = dev.alloc_zeros::<bf16>(m * n).unwrap();
            let d_n32 = dev.alloc_zeros::<bf16>(m * n).unwrap();
            let d_sk_ref = dev.alloc_zeros::<bf16>(m * n).unwrap();
            let d_sk_n32 = dev.alloc_zeros::<bf16>(m * n).unwrap();
            unsafe {
                gf("gemm_mma_i8g128_k32_b").launch(
                    LaunchConfig { grid_dim: (ntm as u32, n.div_ceil(16) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*d_ref.device_ptr() as u64, *d_k32.device_ptr() as u64, *d_sc.device_ptr() as u64,
                     *d_x.device_ptr() as u64, m as i32, k as i32, n as i32, 0u64),
                ).unwrap();
                gf("gemm_mma_i8g128_k32_n32_b").launch(
                    LaunchConfig { grid_dim: (ntm as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*d_n32.device_ptr() as u64, *d_k32.device_ptr() as u64, *d_sc.device_ptr() as u64,
                     *d_x.device_ptr() as u64, m as i32, k as i32, n as i32, 0u64),
                ).unwrap();
                for c0 in (0..n).step_by(16) {
                    let cb = 16usize.min(n - c0);
                    let xp = *d_x.device_ptr() as u64 + (c0 * k * 2) as u64;
                    gf("gemm_mma_i8g128_k32_splitk_b").launch(
                        LaunchConfig { grid_dim: (ntm as u32, ns as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (*d_p.device_ptr() as u64, *d_k32.device_ptr() as u64, *d_sc.device_ptr() as u64,
                         xp, m as i32, k as i32, cb as i32, ns as i32),
                    ).unwrap();
                    gf("gemm_mma_splitk_reduce_b").launch(
                        LaunchConfig { grid_dim: (ntm as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (*d_sk_ref.device_ptr() as u64 + (c0 * m * 2) as u64, *d_p.device_ptr() as u64,
                         0u64, m as i32, cb as i32, ns as i32, 0u64),
                    ).unwrap();
                }
                gf("gemm_mma_i8g128_k32_splitk_n32_b").launch(
                    LaunchConfig { grid_dim: (ntm as u32, ns as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*d_p.device_ptr() as u64, *d_k32.device_ptr() as u64, *d_sc.device_ptr() as u64,
                     *d_x.device_ptr() as u64, m as i32, k as i32, n as i32, ns as i32),
                ).unwrap();
                gf("gemm_mma_splitk_reduce_n32_b").launch(
                    LaunchConfig { grid_dim: (ntm as u32, 2, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*d_sk_n32.device_ptr() as u64, *d_p.device_ptr() as u64,
                     0u64, m as i32, n as i32, ns as i32, 0u64),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let v_ref = dev.dtoh_sync_copy(&d_ref).unwrap();
            let v_n32 = dev.dtoh_sync_copy(&d_n32).unwrap();
            let v_sk_ref = dev.dtoh_sync_copy(&d_sk_ref).unwrap();
            let v_sk_n32 = dev.dtoh_sync_copy(&d_sk_n32).unwrap();
            assert_eq!(v_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                       v_n32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                       "gemm_mma_i8g128_k32_n32_b mismatch at N={n}");
            assert_eq!(v_sk_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                       v_sk_n32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                       "gemm_mma_i8g128_k32_splitk_n32_b mismatch at N={n}");
            let max_d = v_ref.iter().zip(&v_sk_n32)
                .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
                .fold(0.0f32, f32::max);
            assert!(max_d <= 2e-2, "gemm_mma_i8g128_k32_splitk parity diff {max_d} at N={n}");
        }
        // Verify single-weight-read `gemm_mma_i8g128_k32_n64_b` (`N=33,48,64`) is 0-ULP bit-identical to `_k32_b`.
        let d_x64 = dev.htod_sync_copy(&det_bf16(64 * k, 0xC303, 0.6)).unwrap();
        for &n in &[33usize, 48, 64] {
            let d_ref = dev.alloc_zeros::<bf16>(m * n).unwrap();
            let d_n64 = dev.alloc_zeros::<bf16>(m * n).unwrap();
            unsafe {
                gf("gemm_mma_i8g128_k32_b").launch(
                    LaunchConfig { grid_dim: (ntm as u32, n.div_ceil(16) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*d_ref.device_ptr() as u64, *d_k32.device_ptr() as u64, *d_sc.device_ptr() as u64,
                     *d_x64.device_ptr() as u64, m as i32, k as i32, n as i32, 0u64),
                ).unwrap();
                gf("gemm_mma_i8g128_k32_n64_b").launch(
                    LaunchConfig { grid_dim: (ntm as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*d_n64.device_ptr() as u64, *d_k32.device_ptr() as u64, *d_sc.device_ptr() as u64,
                     *d_x64.device_ptr() as u64, m as i32, k as i32, n as i32, 0u64),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let v_ref = dev.dtoh_sync_copy(&d_ref).unwrap();
            let v_n64 = dev.dtoh_sync_copy(&d_n64).unwrap();
            assert_eq!(
                v_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                v_n64.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "gemm_mma_i8g128_k32_n64_b mismatch at N={n}"
            );
        }
    }

    #[test]
    fn tfq5_moe_down_splitk_parity_and_binv() {
        let Ok(dev) = CudaDevice::new(0) else { return; };
        let e11 = e11_raw_kernels().expect("e11_raw_kernels");
        let launch_raw = |name: &str, grid: (u32, u32, u32), block: (u32, u32, u32), params: &mut [*mut std::ffi::c_void]| {
            let f = *e11.by_name.get(name).unwrap_or_else(|| panic!("missing {name}"));
            unsafe {
                let r = cudarc::driver::sys::cuLaunchKernel(
                    f, grid.0, grid.1, grid.2, block.0, block.1, block.2, 0,
                    std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut(),
                );
                assert_eq!(r, cudarc::driver::sys::CUresult::CUDA_SUCCESS, "launch {name} failed");
            }
        };

        let (h, mi, ne, n_pairs) = (256usize, 512usize, 3usize, 12usize);
        let (nbr_h, nbc_mi) = (h / 128, mi / 128);
        let rx2: Vec<u8> = vec![4, 5, 6];
        let mut word_offs = Vec::with_capacity(ne);
        let mut dn_w = Vec::new();
        let mut s = 0xD101u64;
        for &r in &rx2 {
            word_offs.push(dn_w.len() as u64);
            let cnt = nbr_h * nbc_mi * 64 * 4 * (r as usize);
            for _ in 0..cnt {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                dn_w.push((s >> 32) as u32);
            }
        }
        let lut: Vec<u16> = det_f32(2048, 0xD000, 1.5).into_iter().map(|v| half::f16::from_f32(v).to_bits()).collect();
        let dn_sc: Vec<u16> = (0..ne * nbr_h * nbc_mi).map(|i| half::f16::from_f32(0.02 + 0.003 * (i % 7) as f32).to_bits()).collect();
        let dn_sv: Vec<u16> = (0..ne * h).map(|i| half::f16::from_f32(0.5 + 0.01 * (i % 13) as f32).to_bits()).collect();
        let act_rot: Vec<u16> = det_f32(n_pairs * mi, 0xD202, 200.0).iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        let act_sc = det_f32(n_pairs * nbc_mi, 0xD303, 0.01).into_iter().map(|v| v.abs() + 1e-4).collect::<Vec<_>>();
        let tile_e = vec![0i32, 1, 2];
        let tile_off = vec![0i32, 4, 8];
        let tile_cnt = vec![4i32, 4, 4];
        let total_tiles = vec![3i32];

        let d_w = dev.htod_sync_copy(&dn_w).unwrap();
        let d_sc = dev.htod_sync_copy(&dn_sc).unwrap();
        let d_sv = dev.htod_sync_copy(&dn_sv).unwrap();
        let d_lut = dev.htod_sync_copy(&lut).unwrap();
        let d_ar = dev.htod_sync_copy(&act_rot).unwrap();
        let d_as = dev.htod_sync_copy(&act_sc).unwrap();
        let d_te = dev.htod_sync_copy(&tile_e).unwrap();
        let d_to = dev.htod_sync_copy(&tile_off).unwrap();
        let d_tc = dev.htod_sync_copy(&tile_cnt).unwrap();
        let d_tt = dev.htod_sync_copy(&total_tiles).unwrap();
        let d_wo = dev.htod_sync_copy(&word_offs).unwrap();
        let d_rx = dev.htod_sync_copy(&rx2).unwrap();
        let d_yf_ref = dev.alloc_zeros::<f32>(n_pairs * h).unwrap();
        let d_yf_sk = dev.alloc_zeros::<f32>(n_pairs * h).unwrap();
        let d_part = dev.alloc_zeros::<f32>(n_pairs * 4 * h).unwrap();

        let (wp, scp, svp, lutp, arp, asp) = (*d_w.device_ptr() as u64, *d_sc.device_ptr() as u64, *d_sv.device_ptr() as u64, *d_lut.device_ptr() as u64, *d_ar.device_ptr() as u64, *d_as.device_ptr() as u64);
        let (tep, top, tcp, ttp, wop, rxp) = (*d_te.device_ptr() as u64, *d_to.device_ptr() as u64, *d_tc.device_ptr() as u64, *d_tt.device_ptr() as u64, *d_wo.device_ptr() as u64, *d_rx.device_ptr() as u64);
        let (yf_rp, yf_sp, pp) = (*d_yf_ref.device_ptr() as u64, *d_yf_sk.device_ptr() as u64, *d_part.device_ptr() as u64);
        let (h_i, mi_i) = (h as i32, mi as i32);

        launch_raw("tfq5_moe_down_b", (3, nbr_h as u32, 1), (256, 1, 1), &mut [
            (&wp as *const _ as *mut _), (&scp as *const _ as *mut _), (&svp as *const _ as *mut _),
            (&lutp as *const _ as *mut _), (&arp as *const _ as *mut _), (&asp as *const _ as *mut _),
            (&tep as *const _ as *mut _), (&top as *const _ as *mut _), (&tcp as *const _ as *mut _),
            (&ttp as *const _ as *mut _), (&yf_rp as *const _ as *mut _), (&wop as *const _ as *mut _),
            (&h_i as *const _ as *mut _), (&mi_i as *const _ as *mut _), (&rxp as *const _ as *mut _),
        ]);
        dev.synchronize().unwrap();
        let y_ref = dev.dtoh_sync_copy(&d_yf_ref).unwrap();

        for &sk_dn in &[1i32, 2, 4] {
            launch_raw("tfq5_moe_down_part_b", (3, nbr_h as u32, sk_dn as u32), (256, 1, 1), &mut [
                (&wp as *const _ as *mut _), (&scp as *const _ as *mut _), (&lutp as *const _ as *mut _),
                (&arp as *const _ as *mut _), (&asp as *const _ as *mut _), (&tep as *const _ as *mut _),
                (&top as *const _ as *mut _), (&tcp as *const _ as *mut _), (&ttp as *const _ as *mut _),
                (&pp as *const _ as *mut _), (&wop as *const _ as *mut _), (&h_i as *const _ as *mut _),
                (&mi_i as *const _ as *mut _), (&rxp as *const _ as *mut _), (&sk_dn as *const _ as *mut _),
            ]);
            launch_raw("tfq5_moe_down_epilogue_b", (3, nbr_h as u32, 1), (128, 1, 1), &mut [
                (&pp as *const _ as *mut _), (&svp as *const _ as *mut _), (&tep as *const _ as *mut _),
                (&top as *const _ as *mut _), (&tcp as *const _ as *mut _), (&ttp as *const _ as *mut _),
                (&yf_sp as *const _ as *mut _), (&h_i as *const _ as *mut _), (&sk_dn as *const _ as *mut _),
            ]);
            dev.synchronize().unwrap();
            let y_sk = dev.dtoh_sync_copy(&d_yf_sk).unwrap();
            if sk_dn == 1 {
                assert_eq!(y_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                           y_sk.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                           "tfq5_moe_down_part_b sk_dn=1 must be 0-ULP identical to tfq5_moe_down_b");
            } else {
                let (mut num, mut den) = (0.0f64, 0.0f64);
                for (&a, &b) in y_ref.iter().zip(&y_sk) {
                    assert!(b.is_finite(), "non-finite output in tfq5_moe_down_part_b sk_dn={sk_dn}");
                    let d = (a - b) as f64;
                    num += d * d;
                    den += (a as f64) * (a as f64);
                }
                let rel = (num / den.max(1e-12)).sqrt();
                assert!(rel < 1e-5, "tfq5_moe_down_part_b sk_dn={sk_dn} rel_err={rel}");
            }
        }
    }

    #[test]
    fn df2_pack_local_topk_and_merge_exact_global_topk() {
        let Ok(dev) = CudaDevice::new(0) else { return; };
        let fnames = ["df2_pack_local_topk_b", "df2_merge_top64_b", "df2_merge_top16_b"];
        dev.load_ptx(Ptx::from_src(crate::ptx_embed::GPU_KERNELS), "rtx_df2_pack", &fnames).unwrap();
        let gf = |n: &str| dev.get_func("rtx_df2_pack", n).unwrap();

        let (world, rows, v_local) = (4usize, 15usize, 62_080u32);
        for &(sel_k, merge_k, blk) in &[(64usize, "df2_merge_top64_b", 256u32), (16usize, "df2_merge_top16_b", 128u32)] {
            let d_stage = dev.alloc_zeros::<u64>(world * rows * sel_k).unwrap();
            let mut all_per_row: Vec<Vec<(u16, u32, f32)>> = vec![Vec::new(); rows];
            for r in 0..world {
                let v_off = (r as u32) * v_local;
                let vals = det_f32(rows * sel_k, 0xE100 + r as u64, 15.0);
                let mut ids = vec![0u32; rows * sel_k];
                for row in 0..rows {
                    for k in 0..sel_k {
                        let lid = ((row * 997 + k * 503 + r * 31) % (v_local as usize)) as u32;
                        ids[row * sel_k + k] = lid;
                        let bf = bf16::from_f32(vals[row * sel_k + k]);
                        let bits = bf.to_bits();
                        let canon = if bits == 0x8000 { 0x0000 } else { bits };
                        let ok = if (canon & 0x8000) != 0 { !canon } else { canon | 0x8000 };
                        all_per_row[row].push((ok, v_off + lid, bf.to_f32()));
                    }
                }
                let d_v = dev.htod_sync_copy(&vals).unwrap();
                let d_id = dev.htod_sync_copy(&ids).unwrap();
                let own_ptr = *d_stage.device_ptr() as u64 + ((r * rows * sel_k) * 8) as u64;
                let cnt = rows * sel_k;
                unsafe {
                    gf("df2_pack_local_topk_b").launch(
                        LaunchConfig { grid_dim: (cnt.div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (own_ptr, *d_v.device_ptr() as u64, *d_id.device_ptr() as u64, v_off, cnt as i32),
                    ).unwrap();
                }
            }
            let d_ov = dev.alloc_zeros::<f32>(rows * sel_k).unwrap();
            let d_oi = dev.alloc_zeros::<u32>(rows * sel_k).unwrap();
            unsafe {
                gf(merge_k).launch(
                    LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (blk, 1, 1), shared_mem_bytes: 0 },
                    (*d_ov.device_ptr() as u64, *d_oi.device_ptr() as u64, *d_stage.device_ptr() as u64,
                     world as i32, rows as i32),
                ).unwrap();
            }
            dev.synchronize().unwrap();
            let got_v = dev.dtoh_sync_copy(&d_ov).unwrap();
            let got_i = dev.dtoh_sync_copy(&d_oi).unwrap();
            for row in 0..rows {
                all_per_row[row].sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                for k in 0..sel_k {
                    let (exp_id, exp_v) = (all_per_row[row][k].1, all_per_row[row][k].2);
                    assert_eq!(got_i[row * sel_k + k], exp_id, "{merge_k} row={row} k={k} id mismatch");
                    assert_eq!(got_v[row * sel_k + k].to_bits(), exp_v.to_bits(), "{merge_k} row={row} k={k} val mismatch");
                }
            }
        }
    }

    #[test]
    fn p2_fp8_splitk_hc_hoist_qsa_persistent_moe_nvfp4_parity_and_binv() {
        let Ok(dev) = CudaDevice::new(0) else { return; };
        let fnames = [
            "fp8_repack_e_b",
            "gemm_mma_fp8_k32_b",
            "gemm_mma_fp8_k32_splitk_b",
            "gemm_mma_fp8_k32_splitk_n32_b",
            "gemm_mma_splitk_reduce_row_b",
            "gemm_mma_splitk_reduce_row_n32_b",
            "hc_up_mix_fp8_b",
            "hc_up_mix_fp8_k32_b",
            "qsa_score_fp8_b",
            "moe_nvfp4_gu_silu_b",
            "moe_nvfp4_down_b",
        ];
        dev.load_ptx(Ptx::from_src(crate::ptx_embed::GPU_BATCH), "p2_kernels_test", &fnames).unwrap();
        let gf = |n: &str| dev.get_func("p2_kernels_test", n).unwrap();

        // 1) W::Fp8 split-K (`gemm_mma_fp8_k32_splitk[_n32]_b` + `gemm_mma_splitk_reduce_row[_n32]_b`):
        //    parity vs `gemm_mma_fp8_k32_b` AND 0-ULP batch invariance across N=1,8,16,24,32.
        {
            let (m, k, ns) = (128usize, 1024usize, 4usize);
            let ntm = m / 16;
            let w_bf = det_bf16(m * k, 0xF101, 0.5);
            let fp8 = crate::quant::quantize_fp8(&w_bf, m, k);
            let qw_k16 = crate::quant::repack_fp8_mma(&fp8.qweight, m, k);
            let d_k16 = dev.htod_sync_copy(&qw_k16).unwrap();
            let d_k32 = dev.alloc_zeros::<u8>(m * k).unwrap();
            let d_rs = dev.htod_sync_copy(&fp8.row_scale).unwrap();
            let d_x = dev.htod_sync_copy(&det_bf16(32 * k, 0xF202, 0.6)).unwrap();
            let d_p = dev.alloc_zeros::<f32>(ntm * ns * 512).unwrap();
            unsafe {
                gf("fp8_repack_e_b").launch(
                    LaunchConfig { grid_dim: (2048, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*d_k16.device_ptr() as u64, *d_k32.device_ptr() as u64, m as i32, k as i32),
                ).unwrap();
            }
            dev.synchronize().unwrap();

            let mut col0_bits: Option<Vec<u16>> = None;
            for &n in &[1usize, 8, 16, 24, 32] {
                let d_ref = dev.alloc_zeros::<bf16>(m * n).unwrap();
                let d_sk_b = dev.alloc_zeros::<bf16>(m * n).unwrap();
                let d_sk_f = dev.alloc_zeros::<f32>(m * n).unwrap();
                unsafe {
                    gf("gemm_mma_fp8_k32_b").launch(
                        LaunchConfig { grid_dim: (ntm as u32, n.div_ceil(16) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (*d_ref.device_ptr() as u64, *d_k32.device_ptr() as u64, *d_rs.device_ptr() as u64,
                         *d_x.device_ptr() as u64, m as i32, k as i32, n as i32, 0u64),
                    ).unwrap();
                    if n <= 16 {
                        gf("gemm_mma_fp8_k32_splitk_b").launch(
                            LaunchConfig { grid_dim: (ntm as u32, ns as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                            (*d_p.device_ptr() as u64, *d_k32.device_ptr() as u64,
                             *d_x.device_ptr() as u64, m as i32, k as i32, n as i32, ns as i32),
                        ).unwrap();
                        gf("gemm_mma_splitk_reduce_row_b").launch(
                            LaunchConfig { grid_dim: (ntm as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                            (*d_sk_b.device_ptr() as u64, *d_p.device_ptr() as u64, *d_rs.device_ptr() as u64,
                             m as i32, n as i32, ns as i32, 0u64),
                        ).unwrap();
                        gf("gemm_mma_splitk_reduce_row_b").launch(
                            LaunchConfig { grid_dim: (ntm as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                            (0u64, *d_p.device_ptr() as u64, *d_rs.device_ptr() as u64,
                             m as i32, n as i32, ns as i32, *d_sk_f.device_ptr() as u64),
                        ).unwrap();
                    } else {
                        gf("gemm_mma_fp8_k32_splitk_n32_b").launch(
                            LaunchConfig { grid_dim: (ntm as u32, ns as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                            (*d_p.device_ptr() as u64, *d_k32.device_ptr() as u64,
                             *d_x.device_ptr() as u64, m as i32, k as i32, n as i32, ns as i32),
                        ).unwrap();
                        gf("gemm_mma_splitk_reduce_row_n32_b").launch(
                            LaunchConfig { grid_dim: (ntm as u32, 2, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                            (*d_sk_b.device_ptr() as u64, *d_p.device_ptr() as u64, *d_rs.device_ptr() as u64,
                             m as i32, n as i32, ns as i32, 0u64),
                        ).unwrap();
                        gf("gemm_mma_splitk_reduce_row_n32_b").launch(
                            LaunchConfig { grid_dim: (ntm as u32, 2, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                            (0u64, *d_p.device_ptr() as u64, *d_rs.device_ptr() as u64,
                             m as i32, n as i32, ns as i32, *d_sk_f.device_ptr() as u64),
                        ).unwrap();
                    }
                }
                dev.synchronize().unwrap();
                let v_ref = dev.dtoh_sync_copy(&d_ref).unwrap();
                let v_skb = dev.dtoh_sync_copy(&d_sk_b).unwrap();
                let v_skf = dev.dtoh_sync_copy(&d_sk_f).unwrap();
                let max_d = v_ref.iter().zip(&v_skb)
                    .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
                    .fold(0.0f32, f32::max);
                assert!(max_d <= 2e-2, "fp8 splitk parity diff {max_d} at N={n}");
                for (i, (&vb, &vf)) in v_skb.iter().zip(&v_skf).enumerate() {
                    assert_eq!(vb.to_bits(), bf16::from_f32(vf).to_bits(), "fp8 splitk cf->bf16 mismatch at i={i} N={n}");
                }
                let c0: Vec<u16> = v_skb[..m].iter().map(|v| v.to_bits()).collect();
                if let Some(ref base) = col0_bits {
                    assert_eq!(&c0, base, "fp8 splitk NOT 0-ULP batch-invariant at N={n}");
                } else {
                    col0_bits = Some(c0);
                }
            }
        }

        // 2) `hc_up_mix_fp8_k32_b` 4-stream hoisted prefetch (`hc=4, lr=256`): 0-ULP identical to `hc_up_mix_fp8_b`.
        {
            let (h, hcn, lr, sk) = (128usize, 4usize, 256usize, 6usize);
            let rw = h * hcn;
            let w_up = det_bf16(rw * lr, 0xF303, 0.4);
            let fp8_up = crate::quant::quantize_fp8(&w_up, rw, lr);
            let qw_k16 = crate::quant::repack_fp8_mma(&fp8_up.qweight, rw, lr);
            let d_k16 = dev.htod_sync_copy(&qw_k16).unwrap();
            let d_k32 = dev.alloc_zeros::<u8>(rw * lr).unwrap();
            let d_us = dev.htod_sync_copy(&fp8_up.row_scale).unwrap();
            let d_ds = dev.htod_sync_copy(&det_f32(lr, 0xF404, 0.2).into_iter().map(|v| v.abs() + 0.05).collect::<Vec<_>>()).unwrap();
            unsafe {
                gf("fp8_repack_e_b").launch(
                    LaunchConfig { grid_dim: (2048, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    (*d_k16.device_ptr() as u64, *d_k32.device_ptr() as u64, rw as i32, lr as i32),
                ).unwrap();
            }
            dev.synchronize().unwrap();

            let hn_full = det_bf16(16 * rw, 0xF505, 0.5);
            let dd_full = det_f32(sk * 16 * lr, 0xF606, 0.3);
            let mut col0_bits: Option<Vec<u16>> = None;
            for &n in &[1usize, 4, 16] {
                let d_hn = dev.htod_sync_copy(&hn_full[..n * rw]).unwrap();
                let mut dd_slice = vec![0.0f32; sk * n * lr];
                for s in 0..sk {
                    for b in 0..n {
                        dd_slice[(s * n + b) * lr..(s * n + b + 1) * lr]
                            .copy_from_slice(&dd_full[(s * 16 + b) * lr..(s * 16 + b + 1) * lr]);
                    }
                }
                let d_dd = dev.htod_sync_copy(&dd_slice).unwrap();
                let d_o16 = dev.alloc_zeros::<bf16>(n * h).unwrap();
                let d_o32 = dev.alloc_zeros::<bf16>(n * h).unwrap();
                let smem = (2048 * 4 + n * lr * 2) as u32;
                unsafe {
                    gf("hc_up_mix_fp8_b").launch(
                        LaunchConfig { grid_dim: ((h / 16) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem },
                        (*d_o16.device_ptr() as u64, *d_k16.device_ptr() as u64, *d_us.device_ptr() as u64,
                         *d_hn.device_ptr() as u64, *d_dd.device_ptr() as u64, *d_ds.device_ptr() as u64,
                         h as i32, hcn as i32, lr as i32, n as i32, sk as i32),
                    ).unwrap();
                    gf("hc_up_mix_fp8_k32_b").launch(
                        LaunchConfig { grid_dim: ((h / 16) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem },
                        (*d_o32.device_ptr() as u64, *d_k32.device_ptr() as u64, *d_us.device_ptr() as u64,
                         *d_hn.device_ptr() as u64, *d_dd.device_ptr() as u64, *d_ds.device_ptr() as u64,
                         h as i32, hcn as i32, lr as i32, n as i32, sk as i32),
                    ).unwrap();
                }
                dev.synchronize().unwrap();
                let o16 = dev.dtoh_sync_copy(&d_o16).unwrap();
                let o32 = dev.dtoh_sync_copy(&d_o32).unwrap();
                assert_eq!(
                    o16.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    o32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "hc_up_mix_fp8_k32_b hoist4 must be 0-ULP identical to hc_up_mix_fp8_b at N={n}"
                );
                let c0: Vec<u16> = o32[..h].iter().map(|v| v.to_bits()).collect();
                if let Some(ref base) = col0_bits {
                    assert_eq!(&c0, base, "hc_up_mix_fp8_k32_b NOT 0-ULP batch-invariant at N={n}");
                } else {
                    col0_bits = Some(c0);
                }
            }
        }

        // 3) `qsa_score_fp8_b` persistent-grid (`gx=16` vs full `gx=nblk.div_ceil(8)`): 0-ULP exact at nb=4 and nb=2048.
        {
            let (hd, heads, rdim, ratio, stride, batch) = (128usize, 4usize, 64usize, 4usize, 8192usize, 4usize);
            let nblk_stride = stride / ratio;
            let qk_dim = heads * hd;
            let mut cos = vec![0.0f32; stride * rdim];
            let mut sin = vec![0.0f32; stride * rdim];
            for p in 0..stride {
                for d in 0..rdim {
                    let ang = (p as f32) * 0.01 * ((d % (rdim / 2) + 1) as f32);
                    cos[p * rdim + d] = ang.cos();
                    sin[p * rdim + d] = ang.sin();
                }
            }
            let kw = det_f32(hd, 0xF707, 0.2);
            let d_cos = dev.htod_sync_copy(&cos).unwrap();
            let d_sin = dev.htod_sync_copy(&sin).unwrap();
            let d_kw = dev.htod_sync_copy(&kw).unwrap();
            let mut params = Vec::with_capacity(64);
            for p in [*d_cos.device_ptr() as u64, *d_sin.device_ptr() as u64, *d_kw.device_ptr() as u64, 0u64] {
                params.extend_from_slice(&p.to_le_bytes());
            }
            params.extend_from_slice(&1e-6f32.to_le_bytes());
            for v in [hd, heads, rdim, ratio, 512, 2051, 0] {
                params.extend_from_slice(&(v as i32).to_le_bytes());
            }
            params.extend_from_slice(&0u64.to_le_bytes());
            let d_params = dev.htod_sync_copy(&params).unwrap();
            let keys_u8: Vec<u8> = (0..stride * hd).map(|i| (((i * 37 + 13) % 120) as u8) | (((i & 1) as u8) << 7)).collect();
            let d_keys = dev.htod_sync_copy(&keys_u8).unwrap();
            let d_q = dev.htod_sync_copy(&det_bf16(batch * qk_dim, 0xF808, 0.7)).unwrap();
            let d_slots = dev.htod_sync_copy(&vec![0i32; batch]).unwrap();
            let geom = super::pack_qsa_geom(stride, qk_dim, nblk_stride);

            for &pc in &[16usize, 8192usize] {
                let nb = pc / ratio;
                let d_pos = dev.htod_sync_copy(&vec![(pc - 1) as i32; batch]).unwrap();
                let d_s_full = dev.alloc_zeros::<f32>(batch * nblk_stride).unwrap();
                let d_s_pers = dev.alloc_zeros::<f32>(batch * nblk_stride).unwrap();
                unsafe {
                    gf("qsa_score_fp8_b").launch(
                        LaunchConfig { grid_dim: (nblk_stride.div_ceil(8) as u32, batch as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (*d_s_full.device_ptr() as u64, *d_q.device_ptr() as u64, *d_keys.device_ptr() as u64,
                         *d_pos.device_ptr() as u64, *d_slots.device_ptr() as u64, 0u64, 0u64,
                         *d_params.device_ptr() as u64, geom as i64),
                    ).unwrap();
                    gf("qsa_score_fp8_b").launch(
                        LaunchConfig { grid_dim: (16u32, batch as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (*d_s_pers.device_ptr() as u64, *d_q.device_ptr() as u64, *d_keys.device_ptr() as u64,
                         *d_pos.device_ptr() as u64, *d_slots.device_ptr() as u64, 0u64, 0u64,
                         *d_params.device_ptr() as u64, geom as i64),
                    ).unwrap();
                }
                dev.synchronize().unwrap();
                let sf = dev.dtoh_sync_copy(&d_s_full).unwrap();
                let sp = dev.dtoh_sync_copy(&d_s_pers).unwrap();
                for b in 0..batch {
                    for j in 0..nb {
                        let idx = b * nblk_stride + j;
                        assert_eq!(sf[idx].to_bits(), sp[idx].to_bits(),
                            "qsa_score_fp8_b persistent mismatch at pc={pc} b={b} j={j}");
                    }
                }
            }
        }

        // 4) `moe_nvfp4_gu_silu_b` + `moe_nvfp4_down_b` L1-bypass + 2-deep prefetch:
        //    finite outputs + 0-ULP batch invariance across cnt=1,8,16.
        {
            let (h, mi) = (256usize, 128usize);
            let gu_t = crate::quant::quantize_nvfp4(&det_bf16(2 * mi * h, 0xF909, 0.5), 2 * mi, h);
            let (gu_wt, gu_st) = crate::quant::repack_nvfp4_mma(&gu_t.qweight, &gu_t.scales, 2 * mi, h);
            let dn_t = crate::quant::quantize_nvfp4(&det_bf16(h * mi, 0xFA0A, 0.5), h, mi);
            let (dn_wt, dn_st) = crate::quant::repack_nvfp4_mma(&dn_t.qweight, &dn_t.scales, h, mi);
            let d_gu_w = dev.htod_sync_copy(&gu_wt).unwrap();
            let d_gu_s = dev.htod_sync_copy(&gu_st).unwrap();
            let d_gu_g = dev.htod_sync_copy(&vec![1.0f32 / gu_t.global_scale; (2 * mi) / 16]).unwrap();
            let d_dn_w = dev.htod_sync_copy(&dn_wt).unwrap();
            let d_dn_s = dev.htod_sync_copy(&dn_st).unwrap();
            let d_dn_g = dev.htod_sync_copy(&vec![1.0f32 / dn_t.global_scale; h / 16]).unwrap();
            let d_x = dev.htod_sync_copy(&det_bf16(16 * h, 0xFB0B, 0.6)).unwrap();
            let hi_packed = ((h as u32) << 16) | (mi as u32);
            let mut row0_act: Option<Vec<u16>> = None;
            let mut row0_out: Option<Vec<u32>> = None;
            for &cnt in &[1usize, 8, 16] {
                let d_st = dev.htod_sync_copy(&(0..cnt as i32).collect::<Vec<_>>()).unwrap();
                let d_pp = dev.htod_sync_copy(&(0..cnt as i32).collect::<Vec<_>>()).unwrap();
                let d_te = dev.htod_sync_copy(&[0i32]).unwrap();
                let d_to = dev.htod_sync_copy(&[0i32]).unwrap();
                let d_tc = dev.htod_sync_copy(&[cnt as i32]).unwrap();
                let d_tt = dev.htod_sync_copy(&[1i32]).unwrap();
                let d_act = dev.alloc_zeros::<bf16>(cnt * mi).unwrap();
                let d_out = dev.alloc_zeros::<f32>(cnt * h).unwrap();
                unsafe {
                    gf("moe_nvfp4_gu_silu_b").launch(
                        LaunchConfig { grid_dim: (1, (mi / 32) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (*d_gu_w.device_ptr() as u64, *d_gu_s.device_ptr() as u64, *d_gu_g.device_ptr() as u64,
                         *d_x.device_ptr() as u64, *d_st.device_ptr() as u64, *d_te.device_ptr() as u64,
                         *d_to.device_ptr() as u64, *d_tc.device_ptr() as u64, *d_tt.device_ptr() as u64,
                         *d_act.device_ptr() as u64, hi_packed),
                    ).unwrap();
                    gf("moe_nvfp4_down_b").launch(
                        LaunchConfig { grid_dim: (1, (h / 32) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        (*d_dn_w.device_ptr() as u64, *d_dn_s.device_ptr() as u64, *d_dn_g.device_ptr() as u64,
                         *d_act.device_ptr() as u64, *d_pp.device_ptr() as u64, *d_te.device_ptr() as u64,
                         *d_to.device_ptr() as u64, *d_tc.device_ptr() as u64, *d_tt.device_ptr() as u64,
                         *d_out.device_ptr() as u64, hi_packed),
                    ).unwrap();
                }
                dev.synchronize().unwrap();
                let act = dev.dtoh_sync_copy(&d_act).unwrap();
                let out = dev.dtoh_sync_copy(&d_out).unwrap();
                assert!(out.iter().all(|v| v.is_finite()) && out.iter().any(|v| v.abs() > 1e-4),
                    "moe_nvfp4 non-finite or zero output at cnt={cnt}");
                let a0: Vec<u16> = act[..mi].iter().map(|v| v.to_bits()).collect();
                let o0: Vec<u32> = out[..h].iter().map(|v| v.to_bits()).collect();
                if let Some(ref ba) = row0_act {
                    assert_eq!(&a0, ba, "moe_nvfp4_gu_silu_b NOT 0-ULP batch-invariant at cnt={cnt}");
                    assert_eq!(&o0, row0_out.as_ref().unwrap(), "moe_nvfp4_down_b NOT 0-ULP batch-invariant at cnt={cnt}");
                } else {
                    row0_act = Some(a0);
                    row0_out = Some(o0);
                }
            }
        }
    }
}

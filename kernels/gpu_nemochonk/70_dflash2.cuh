#pragma once
// =============================================================================
// kernels/gpu_nemochonk/70_dflash2.cuh — Native SM121a DFlash2 Speculative
//   Block-Diffusion Kernels for NemoChonk (`Nano-95B` & `Flash-422B`):
//   - Generalized K-tap (`K <= 8`, `conv_kernel_size = 4`) dynamic causal conv
//     prepare & fused residual + RMSNorm epilogue (`convk_prepare`, `convk_res_norm`)
//   - Block-readout wide-residual tap capture (`block_readout` w/ or w/o final norm)
//   - Context K/V writer & packed QKV norm + optional NeoX RoPE (`no_rope_layers` support!)
//   - Tensor-Core Split-K non-causal ring/full GQA attention (`gqa = nh/nkv`, `HD = 128`)
//   - Multi-row 2-bit Lloyd-Max / NVFP4 shortlist + exact BF12/BF16-B32/MXFP8 rerank
//   - Top-K (`K <= 64`) TP merge + unified T==0/T>0 CandidateSelector walk (`nc_df2_sel_walk`)
//
// Invariants:
//   - ZERO `.local` register spills on `sm_121a`
//   - 100% Programmatic Dependent Launch (`NC_PDL_ENTRY()` in every `.entry`)
// =============================================================================

#ifndef NC_DF2_LOG2E
#define NC_DF2_LOG2E 1.44269504088896340736f
#endif

__device__ __forceinline__ unsigned long long nc_df2_splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ void nc_df2_ldm_x4(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

__device__ __forceinline__ void nc_df2_ldm_x4_trans(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

__device__ __forceinline__ void nc_df2_mma_bf16(
        float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

// =============================================================================
// 1. Capture `block_readout` tap directly from `sc.r_wide [M, 3, D]`
//    into `taps_out [M, n_taps, D]` at slot `tap_idx`.
//    When `norm_w != nullptr`, applies RMSNorm(norm_w, eps) after weighted sum.
// grid: (M, 1, 1), block: 256  (when norm_w != nullptr or vectorized scalar)
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void nc_df2_wide_read_tap_bf16(
        const __nv_bfloat16* __restrict__ R,          // [M, 3, D]
        const float* __restrict__ read_logit,         // [3] F32
        const __nv_bfloat16* __restrict__ norm_w,     // optional [D] BF16
        __nv_bfloat16* __restrict__ taps_out,         // [M, n_taps, D]
        int M, int D, int tap_idx, int n_taps, float eps) {
    NC_PDL_ENTRY();
    const int row = (int)blockIdx.x;
    if (row >= M) return;
    const int tid = (int)threadIdx.x;

    const float f0 = nc_bf16_round(nc_sigmoid(read_logit[0]));
    const float f1 = nc_bf16_round(nc_sigmoid(read_logit[1]));
    const float f2 = nc_bf16_round(nc_sigmoid(read_logit[2]));

    const __nv_bfloat16* r0 = R + ((size_t)row * 3 + 0) * D;
    const __nv_bfloat16* r1 = R + ((size_t)row * 3 + 1) * D;
    const __nv_bfloat16* r2 = R + ((size_t)row * 3 + 2) * D;
    __nv_bfloat16* dst = taps_out + ((size_t)row * n_taps + tap_idx) * D;

    if (norm_w == nullptr) {
        if ((D & 3) == 0 && ((((uintptr_t)r0) | ((uintptr_t)r1) | ((uintptr_t)r2) | ((uintptr_t)dst)) & 7u) == 0u) {
            for (int c = tid * 4; c < D; c += 256 * 4) {
                const uint2 u0 = *reinterpret_cast<const uint2*>(r0 + c);
                const uint2 u1 = *reinterpret_cast<const uint2*>(r1 + c);
                const uint2 u2 = *reinterpret_cast<const uint2*>(r2 + c);
                const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x));
                const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y));
                const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x));
                const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y));
                const float2 c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.x));
                const float2 c1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.y));
                const __nv_bfloat162 o0 = __floats2bfloat162_rn(
                    nc_bf16_round(fmaf(f2, c0.x, fmaf(f1, b0.x, f0 * a0.x))),
                    nc_bf16_round(fmaf(f2, c0.y, fmaf(f1, b0.y, f0 * a0.y))));
                const __nv_bfloat162 o1 = __floats2bfloat162_rn(
                    nc_bf16_round(fmaf(f2, c1.x, fmaf(f1, b1.x, f0 * a1.x))),
                    nc_bf16_round(fmaf(f2, c1.y, fmaf(f1, b1.y, f0 * a1.y))));
                uint2 out_u;
                out_u.x = *reinterpret_cast<const uint32_t*>(&o0);
                out_u.y = *reinterpret_cast<const uint32_t*>(&o1);
                *reinterpret_cast<uint2*>(dst + c) = out_u;
            }
        } else {
            for (int c = tid; c < D; c += 256) {
                const float v = nc_bf16_round(
                    fmaf(f2, __bfloat162float(r2[c]),
                    fmaf(f1, __bfloat162float(r1[c]), f0 * __bfloat162float(r0[c]))));
                dst[c] = __float2bfloat16_rn(v);
            }
        }
        return;
    }

    float sq = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float m = nc_bf16_round(
            fmaf(f2, __bfloat162float(r2[i]),
            fmaf(f1, __bfloat162float(r1[i]), f0 * __bfloat162float(r0[i]))));
        sq = fmaf(m, m, sq);
    }
    const float inv = nc_block256_inv_rms(sq, D, eps);
    for (int i = tid; i < D; i += 256) {
        const float m = nc_bf16_round(
            fmaf(f2, __bfloat162float(r2[i]),
            fmaf(f1, __bfloat162float(r1[i]), f0 * __bfloat162float(r0[i]))));
        dst[i] = __float2bfloat16_rn(m * inv * __bfloat162float(norm_w[i]));
    }
}

/// Copy a `[m, D]` BF16 buffer (e.g. `sc.x_attn` or `sc.h_final`) into slot `tap_idx`
/// of the interleaved tap buffer `[m, n_taps, D]`. CUDA-Graph safe, PDL-ready.
extern "C" __global__ __launch_bounds__(256) void nc_df2_copy_tap_bf16(
        const __nv_bfloat16* __restrict__ src,
        __nv_bfloat16* __restrict__ dst_taps,
        int m,
        int D,
        int tap_idx,
        int n_taps) {
    NC_PDL_ENTRY();
    const int tok = blockIdx.x;
    if (tok >= m) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* s = src + (size_t)tok * D;
    __nv_bfloat16* d = dst_taps + ((size_t)tok * n_taps + tap_idx) * D;
    if (((((uintptr_t)s | (uintptr_t)d) & 15) == 0) && ((D & 7) == 0)) {
        const uint4* s4 = reinterpret_cast<const uint4*>(s);
        uint4* d4 = reinterpret_cast<uint4*>(d);
        const int n8 = D >> 3;
        for (int i = tid; i < n8; i += 256) {
            d4[i] = s4[i];
        }
    } else {
        for (int i = tid; i < D; i += 256) {
            d[i] = s[i];
        }
    }
}

/// Reduce 3-stream `r_wide [m, 3, D]` via arithmetic mean `(s0 + s1 + s2) / 3`
/// into slot `tap_idx` of `[m, n_taps, D]`.
extern "C" __global__ __launch_bounds__(256) void nc_df2_mean_stream_tap_bf16(
        const __nv_bfloat16* __restrict__ r_wide,
        __nv_bfloat16* __restrict__ dst_taps,
        int m,
        int D,
        int tap_idx,
        int n_taps) {
    NC_PDL_ENTRY();
    const int tok = blockIdx.x;
    if (tok >= m) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* r0 = r_wide + (size_t)tok * 3 * D;
    const __nv_bfloat16* r1 = r0 + D;
    const __nv_bfloat16* r2 = r0 + 2 * D;
    __nv_bfloat16* d = dst_taps + ((size_t)tok * n_taps + tap_idx) * D;
    const float inv3 = 1.0f / 3.0f;
    for (int i = tid; i < D; i += 256) {
        const float s = __bfloat162float(r0[i]) + __bfloat162float(r1[i]) + __bfloat162float(r2[i]);
        d[i] = __float2bfloat16_rn(s * inv3);
    }
}

/// Fill non-anchor draft rows `(r % blk_len) != 0` of `x_bf16 [n_lanes * blk_len, D]`
/// with learned `mask_emb [D]` BF16 vector.
extern "C" __global__ __launch_bounds__(256) void nc_df2_fill_mask_embed(
        __nv_bfloat16* __restrict__ x_bf16,
        const __nv_bfloat16* __restrict__ mask_emb,
        int n_lanes,
        int blk_len,
        int D) {
    NC_PDL_ENTRY();
    const int r = blockIdx.x;
    if (r >= n_lanes * blk_len || (r % blk_len) == 0) return;
    const int tid = threadIdx.x;
    __nv_bfloat16* d = x_bf16 + (size_t)r * D;
    if (((((uintptr_t)d | (uintptr_t)mask_emb) & 15) == 0) && ((D & 7) == 0)) {
        const uint4* s4 = reinterpret_cast<const uint4*>(mask_emb);
        uint4* d4 = reinterpret_cast<uint4*>(d);
        const int n8 = D >> 3;
        for (int i = tid; i < n8; i += 256) {
            d4[i] = s4[i];
        }
    } else {
        for (int i = tid; i < D; i += 256) {
            d[i] = mask_emb[i];
        }
    }
}

// =============================================================================
// 2. Generalized K-Tap Dynamic Causal Grouped Convolution (`conv_k <= 8`, `gs=16`)
//    - Side 0 (Prepare): grid ((D/4 + 255)/256, B, 1), block 256
//      Reads `x_bf16 [B, D]`, `base_w [2, conv_k, D] F32`, `dyn_all [B, 2*conv_k*ng] F32`.
//      Writes `out_bf16 [B, D]`. Strictly causal inside each `blk_len` slice!
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void nc_df2_convk_prepare_vec4(
        const __nv_bfloat16* __restrict__ x_bf16,
        const float* __restrict__ base_w,
        const float* __restrict__ dyn_all,
        __nv_bfloat16* __restrict__ out_bf16,
        int B, int D, int conv_k, int gsize, int blk_len) {
    NC_PDL_ENTRY();
    const int c0 = ((int)blockIdx.x * 256 + (int)threadIdx.x) * 4;
    const int r = (int)blockIdx.y;
    if (c0 >= D || r >= B) return;

    const int ng = D / gsize;
    const int g = c0 / gsize;
    const int r_in_blk = (blk_len > 0) ? (r % blk_len) : r;
    const int max_o = (conv_k - 1 < r_in_blk) ? (conv_k - 1) : r_in_blk;
    const float* dr = dyn_all + (size_t)r * (size_t)(2 * conv_k * ng);

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int o = 0; o <= max_o; ++o) {
        const float d = dr[(size_t)o * ng + g];
        const float4 bw = *reinterpret_cast<const float4*>(base_w + (size_t)o * D + c0);
        const uint2 xu = *reinterpret_cast<const uint2*>(x_bf16 + (size_t)(r - o) * D + c0);
        const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
        const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
        acc.x = fmaf(bw.x + d, xf0.x, acc.x);
        acc.y = fmaf(bw.y + d, xf0.y, acc.y);
        acc.z = fmaf(bw.z + d, xf1.x, acc.z);
        acc.w = fmaf(bw.w + d, xf1.y, acc.w);
    }
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(acc.x, acc.y);
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 out_u;
    out_u.x = *reinterpret_cast<const uint32_t*>(&p0);
    out_u.y = *reinterpret_cast<const uint32_t*>(&p1);
    *reinterpret_cast<uint2*>(out_bf16 + (size_t)r * D + c0) = out_u;
}

// =============================================================================
// 3. Fused Conv Side-1 + Residual Add into `h` + RMSNorm -> `out_bf16`
//    grid: (B, 1, 1), block: 256
// =============================================================================
template <bool X_IS_F32>
__device__ __forceinline__ void nc_df2_convk_res_norm_body(
        const void* __restrict__ x_in,
        const float* __restrict__ base_w,
        const float* __restrict__ dyn_all,
        __nv_bfloat16* __restrict__ h,
        const __nv_bfloat16* __restrict__ norm_w,
        __nv_bfloat16* __restrict__ out_bf16,
        int B, int D, int conv_k, int gsize, int blk_len, float eps) {
    const int r = (int)blockIdx.x;
    if (r >= B) return;
    const int tid = (int)threadIdx.x;
    const int ng = D / gsize;
    const float* dr = dyn_all + (size_t)r * (size_t)(2 * conv_k * ng) + (size_t)conv_k * ng;
    const float* bw_side1 = base_w + (size_t)conv_k * D;
    const int r_in_blk = (blk_len > 0) ? (r % blk_len) : r;
    const int max_o = (conv_k - 1 < r_in_blk) ? (conv_k - 1) : r_in_blk;

    __nv_bfloat16* hr = h + (size_t)r * D;
    __nv_bfloat16* yr = out_bf16 + (size_t)r * D;

    float sq = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const int g = i / gsize;
        float csum = 0.0f;
        for (int o = 0; o <= max_o; ++o) {
            const float w = bw_side1[(size_t)o * D + i] + dr[(size_t)o * ng + g];
            float xv;
            if constexpr (X_IS_F32) {
                const float* xf = reinterpret_cast<const float*>(x_in);
                xv = __bfloat162float(__float2bfloat16_rn(xf[(size_t)(r - o) * D + i]));
            } else {
                const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(x_in);
                xv = __bfloat162float(xb[(size_t)(r - o) * D + i]);
            }
            csum = fmaf(w, xv, csum);
        }
        const float conv_r = __bfloat162float(__float2bfloat16_rn(csum));
        const __nv_bfloat16 hv = __float2bfloat16_rn(__bfloat162float(hr[i]) + conv_r);
        hr[i] = hv;
        const float hf = __bfloat162float(hv);
        sq = fmaf(hf, hf, sq);
    }
    const float inv = nc_block256_inv_rms(sq, D, eps);
    for (int i = tid; i < D; i += 256) {
        yr[i] = __float2bfloat16_rn(__bfloat162float(hr[i]) * inv * __bfloat162float(norm_w[i]));
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_df2_convk_res_norm_bf16(
        const __nv_bfloat16* __restrict__ x_in,
        const float* __restrict__ base_w,
        const float* __restrict__ dyn_all,
        __nv_bfloat16* __restrict__ h,
        const __nv_bfloat16* __restrict__ norm_w,
        __nv_bfloat16* __restrict__ out_bf16,
        int B, int D, int conv_k, int gsize, int blk_len, float eps) {
    NC_PDL_ENTRY();
    nc_df2_convk_res_norm_body<false>(x_in, base_w, dyn_all, h, norm_w, out_bf16, B, D, conv_k, gsize, blk_len, eps);
}

extern "C" __global__ __launch_bounds__(256) void nc_df2_convk_res_norm_f32(
        const float* __restrict__ x_in,
        const float* __restrict__ base_w,
        const float* __restrict__ dyn_all,
        __nv_bfloat16* __restrict__ h,
        const __nv_bfloat16* __restrict__ norm_w,
        __nv_bfloat16* __restrict__ out_bf16,
        int B, int D, int conv_k, int gsize, int blk_len, float eps) {
    NC_PDL_ENTRY();
    nc_df2_convk_res_norm_body<true>(x_in, base_w, dyn_all, h, norm_w, out_bf16, B, D, conv_k, gsize, blk_len, eps);
}

// =============================================================================
// 4. SwiGLU on concatenated [B, 2*I] BF16 -> [B, I] BF16
// grid: ((B*I + 255)/256, 1, 1), block: 256
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void nc_df2_swiglu_bf16(
        const __nv_bfloat16* __restrict__ gate_up,
        __nv_bfloat16* __restrict__ out_bf16,
        int B, int I) {
    NC_PDL_ENTRY();
    const long long idx = (long long)blockIdx.x * 256 + threadIdx.x;
    const long long tot = (long long)B * I;
    if (idx >= tot) return;
    const int r = (int)(idx / I);
    const int c = (int)(idx - (long long)r * I);
    const float g = __bfloat162float(gate_up[((size_t)r * 2 + 0) * I + c]);
    const float u = __bfloat162float(gate_up[((size_t)r * 2 + 1) * I + c]);
    const float s = g / (1.0f + expf(-g));
    out_bf16[idx] = __float2bfloat16_rn(s * u);
}

// =============================================================================
// 5. Context K/V Write & Draft QKV Norm + Optional NeoX RoPE (`no_rope` flag!)
//    Head dim = 128 (`32` threads x `4` elements `[0..32, 32..64, 64..96, 96..128]`).
// =============================================================================
__device__ __forceinline__ void nc_df2_ctx_kv_write_core(
        const __nv_bfloat16* __restrict__ kv_bf16,
        const __nv_bfloat16* __restrict__ k_norm_w,
        const float* __restrict__ inv_freq,
        __nv_bfloat16* __restrict__ kc,
        __nv_bfloat16* __restrict__ vc,
        int h, int row, int pos, int nkv, int cap, int flags, float eps) {
    const int lane = (int)threadIdx.x;
    const int total_h = 2 * nkv;
    const bool is_full = (flags & 1) != 0;
    const bool no_rope = (flags & 2) != 0;
    const int slot = is_full ? pos : (pos & (cap - 1));
    if (slot >= cap) return;

    const __nv_bfloat16* src = kv_bf16 + ((size_t)row * total_h + h) * 128;
    float r0 = __bfloat162float(src[0 * 32 + lane]);
    float r1 = __bfloat162float(src[1 * 32 + lane]);
    float r2 = __bfloat162float(src[2 * 32 + lane]);
    float r3 = __bfloat162float(src[3 * 32 + lane]);

    if (h < nkv) {
        const float ss = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, r3 * r3)));
        const float inv = rsqrtf(nc_warp_sum(ss) * (1.0f / 128.0f) + eps);
        r0 = __bfloat162float(__float2bfloat16_rn(r0 * inv * __bfloat162float(k_norm_w[0 * 32 + lane])));
        r1 = __bfloat162float(__float2bfloat16_rn(r1 * inv * __bfloat162float(k_norm_w[1 * 32 + lane])));
        r2 = __bfloat162float(__float2bfloat16_rn(r2 * inv * __bfloat162float(k_norm_w[2 * 32 + lane])));
        r3 = __bfloat162float(__float2bfloat16_rn(r3 * inv * __bfloat162float(k_norm_w[3 * 32 + lane])));

        if (!no_rope) {
            {
                const double prod0 = (double)pos * (double)inv_freq[0 * 32 + lane];
                const double t0 = nearbyint(prod0 * 0.15915494309189533577);
                const float ang0 = (float)(prod0 - t0 * 6.28318530717958647692);
                float s0, c0; __sincosf(ang0, &s0, &c0);
                const float x0 = r0, x2 = r2;
                r0 = __bfloat162float(__float2bfloat16_rn(x0 * c0 - x2 * s0));
                r2 = __bfloat162float(__float2bfloat16_rn(x2 * c0 + x0 * s0));
            }
            {
                const double prod1 = (double)pos * (double)inv_freq[1 * 32 + lane];
                const double t1 = nearbyint(prod1 * 0.15915494309189533577);
                const float ang1 = (float)(prod1 - t1 * 6.28318530717958647692);
                float s1, c1; __sincosf(ang1, &s1, &c1);
                const float x1 = r1, x3 = r3;
                r1 = __bfloat162float(__float2bfloat16_rn(x1 * c1 - x3 * s1));
                r3 = __bfloat162float(__float2bfloat16_rn(x3 * c1 + x1 * s1));
            }
        }
        __nv_bfloat16* dst = kc + ((size_t)slot * nkv + h) * 128;
        dst[0 * 32 + lane] = __float2bfloat16_rn(r0);
        dst[1 * 32 + lane] = __float2bfloat16_rn(r1);
        dst[2 * 32 + lane] = __float2bfloat16_rn(r2);
        dst[3 * 32 + lane] = __float2bfloat16_rn(r3);
    } else {
        const int kvh = h - nkv;
        __nv_bfloat16* dst = vc + ((size_t)slot * nkv + kvh) * 128;
        dst[0 * 32 + lane] = __float2bfloat16_rn(r0);
        dst[1 * 32 + lane] = __float2bfloat16_rn(r1);
        dst[2 * 32 + lane] = __float2bfloat16_rn(r2);
        dst[3 * 32 + lane] = __float2bfloat16_rn(r3);
    }
}

extern "C" __global__ __launch_bounds__(32) void nc_df2_ctx_kv_write(
        const __nv_bfloat16* __restrict__ kv_bf16,
        const __nv_bfloat16* __restrict__ k_norm_w,
        const float* __restrict__ inv_freq,
        __nv_bfloat16* __restrict__ kc,
        __nv_bfloat16* __restrict__ vc,
        const int* __restrict__ d_p0,
        int p0_imm, int rows, int nkv, int cap, int flags, float eps) {
    NC_PDL_ENTRY();
    const int h = (int)blockIdx.x, row = (int)blockIdx.y;
    if (h >= 2 * nkv || row >= rows) return;
    const int p0 = (d_p0 != nullptr) ? d_p0[0] : p0_imm;
    nc_df2_ctx_kv_write_core(kv_bf16, k_norm_w, inv_freq, kc, vc, h, row, p0 + row, nkv, cap, flags, eps);
}

// Graph-capturable batched DFlash2 context KV write across arbitrary active slots (`ST-GRAPH-010`).
extern "C" __global__ __launch_bounds__(32) void nc_df2_ctx_kv_write_batched(
        const __nv_bfloat16* __restrict__ kv_bf16,
        const __nv_bfloat16* __restrict__ k_norm_w,
        const float* __restrict__ inv_freq,
        const uint64_t* __restrict__ kc_ptrs,
        const uint64_t* __restrict__ vc_ptrs,
        const int* __restrict__ row_lane,
        const int* __restrict__ row_pos,
        const int* __restrict__ lane_caps,
        int tot_rows, int nkv, int flags, float eps) {
    NC_PDL_ENTRY();
    const int h = (int)blockIdx.x, row = (int)blockIdx.y;
    if (h >= 2 * nkv || row >= tot_rows) return;
    const int lb = row_lane[row];
    const int pos = row_pos[row];
    const int cap = lane_caps[lb];
    __nv_bfloat16* kc = reinterpret_cast<__nv_bfloat16*>(kc_ptrs[lb]);
    __nv_bfloat16* vc = reinterpret_cast<__nv_bfloat16*>(vc_ptrs[lb]);
    nc_df2_ctx_kv_write_core(kv_bf16, k_norm_w, inv_freq, kc, vc, h, row, pos, nkv, cap, flags, eps);
}

extern "C" __global__ __launch_bounds__(32) void nc_df2_qk_rope_batch(
        const __nv_bfloat16* __restrict__ qkv_bf16,
        const __nv_bfloat16* __restrict__ q_norm_w,
        const __nv_bfloat16* __restrict__ k_norm_w,
        const float* __restrict__ inv_freq,
        const uint32_t* __restrict__ d_lane_p0,
        __nv_bfloat16* __restrict__ q_out,
        __nv_bfloat16* __restrict__ bk_out,
        __nv_bfloat16* __restrict__ bv_out,
        int B_tot, int blk_len, int nh, int nkv, int no_rope, float eps) {
    NC_PDL_ENTRY();
    const int h = (int)blockIdx.x, r = (int)blockIdx.y, lane = (int)threadIdx.x;
    const int total_h = nh + 2 * nkv;
    if (h >= total_h || r >= B_tot) return;

    const int lane_b = r / blk_len;
    const int r_loc = r - lane_b * blk_len;
    const int pos = (int)d_lane_p0[lane_b] + r_loc;
    const __nv_bfloat16* src = qkv_bf16 + ((size_t)r * total_h + h) * 128;

    float r0 = __bfloat162float(src[0 * 32 + lane]);
    float r1 = __bfloat162float(src[1 * 32 + lane]);
    float r2 = __bfloat162float(src[2 * 32 + lane]);
    float r3 = __bfloat162float(src[3 * 32 + lane]);

    if (h < nh + nkv) {
        const __nv_bfloat16* nw = (h < nh) ? q_norm_w : k_norm_w;
        const float ss = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, r3 * r3)));
        const float inv = rsqrtf(nc_warp_sum(ss) * (1.0f / 128.0f) + eps);
        r0 = __bfloat162float(__float2bfloat16_rn(r0 * inv * __bfloat162float(nw[0 * 32 + lane])));
        r1 = __bfloat162float(__float2bfloat16_rn(r1 * inv * __bfloat162float(nw[1 * 32 + lane])));
        r2 = __bfloat162float(__float2bfloat16_rn(r2 * inv * __bfloat162float(nw[2 * 32 + lane])));
        r3 = __bfloat162float(__float2bfloat16_rn(r3 * inv * __bfloat162float(nw[3 * 32 + lane])));

        if (!no_rope) {
            {
                const double prod0 = (double)pos * (double)inv_freq[0 * 32 + lane];
                const double t0 = nearbyint(prod0 * 0.15915494309189533577);
                const float ang0 = (float)(prod0 - t0 * 6.28318530717958647692);
                float s0, c0; __sincosf(ang0, &s0, &c0);
                const float x0 = r0, x2 = r2;
                r0 = __bfloat162float(__float2bfloat16_rn(x0 * c0 - x2 * s0));
                r2 = __bfloat162float(__float2bfloat16_rn(x2 * c0 + x0 * s0));
            }
            {
                const double prod1 = (double)pos * (double)inv_freq[1 * 32 + lane];
                const double t1 = nearbyint(prod1 * 0.15915494309189533577);
                const float ang1 = (float)(prod1 - t1 * 6.28318530717958647692);
                float s1, c1; __sincosf(ang1, &s1, &c1);
                const float x1 = r1, x3 = r3;
                r1 = __bfloat162float(__float2bfloat16_rn(x1 * c1 - x3 * s1));
                r3 = __bfloat162float(__float2bfloat16_rn(x3 * c1 + x1 * s1));
            }
        }
        __nv_bfloat16* dst = (h < nh)
            ? (q_out  + ((size_t)r * nh  + h) * 128)
            : (bk_out + ((size_t)r * nkv + (h - nh)) * 128);
        dst[0 * 32 + lane] = __float2bfloat16_rn(r0);
        dst[1 * 32 + lane] = __float2bfloat16_rn(r1);
        dst[2 * 32 + lane] = __float2bfloat16_rn(r2);
        dst[3 * 32 + lane] = __float2bfloat16_rn(r3);
    } else {
        const int kvh = h - nh - nkv;
        __nv_bfloat16* dst = bv_out + ((size_t)r * nkv + kvh) * 128;
        dst[0 * 32 + lane] = __float2bfloat16_rn(r0);
        dst[1 * 32 + lane] = __float2bfloat16_rn(r1);
        dst[2 * 32 + lane] = __float2bfloat16_rn(r2);
        dst[3 * 32 + lane] = __float2bfloat16_rn(r3);
    }
}

// =============================================================================
// 6. Tensor-Core Split-K GQA Ring / Full Attention (supports `gqa = nh/nkv`,
//    including `gqa=3` (`24Q/8KV`) and `is_full` full-attention layer 4!).
// grid: (nkv, n_lanes * n_splits, (q_cnt + 63)/64), block: 128 (4 warps)
// =============================================================================
extern "C" __global__ __launch_bounds__(128) void nc_df2_attn_ring_tc(
        const __nv_bfloat16* __restrict__ q,
        const uint64_t* __restrict__ kc_ptrs,
        const uint64_t* __restrict__ vc_ptrs,
        const __nv_bfloat16* __restrict__ bk,
        const __nv_bfloat16* __restrict__ bv,
        const uint32_t* __restrict__ d_lane_p0,
        float* __restrict__ part_o,
        float* __restrict__ part_lse,
        __nv_bfloat16* __restrict__ out_bf16,
        int packed_dims,     // (n_lanes << 20) | (blk_len << 14) | (nh << 7) | nkv
        int packed_win_sp,   // (is_full << 30) | (is_causal << 29) | (n_splits << 20) | sliding_window
        int ring_cap,
        float scale) {
    NC_PDL_ENTRY();
    const int n_lanes = packed_dims >> 20;
    const int blk_len = (packed_dims >> 14) & 0x3F;
    const int nh      = (packed_dims >> 7) & 0x7F;
    const int nkv     = packed_dims & 0x7F;
    const bool is_full       = ((packed_win_sp >> 30) & 1) != 0;
    const bool kv_is_linear  = (((unsigned int)packed_win_sp >> 31) & 1u) != 0u;
    const bool is_causal     = ((packed_win_sp >> 29) & 1) != 0;
    const int n_splits       = (packed_win_sp >> 20) & 0x1FF;
    const int sliding_window = packed_win_sp & 0xFFFFF;

    const int kvh = (int)blockIdx.x;
    const int ls_idx = (int)blockIdx.y;
    const int q_tile = (int)blockIdx.z;
    const int lane_b = ls_idx / n_splits;
    const int sp = ls_idx - lane_b * n_splits;
    const int gqa = nh / nkv;
    if (kvh >= nkv || lane_b >= n_lanes || sp >= n_splits) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int lm = lane >> 3, lr = lane & 7;

    const __nv_bfloat16* kc = reinterpret_cast<const __nv_bfloat16*>(kc_ptrs[lane_b]);
    const __nv_bfloat16* vc = reinterpret_cast<const __nv_bfloat16*>(vc_ptrs[lane_b]);
    const int P = (int)d_lane_p0[lane_b];
    const int c_lo_min = (!is_full && sliding_window > 0 && P >= sliding_window)
        ? (P - (sliding_window - 1)) : 0;
    const int n_ctx = (P > c_lo_min) ? (P - c_lo_min) : 0;
    const int total = n_ctx + blk_len;
    const int chunk = (total + n_splits - 1) / n_splits;
    const int k0 = sp * chunk;
    const int k1 = min(total, k0 + chunk);

    const int row0_lane = lane_b * blk_len;
    const int B_tot = n_lanes * blk_len;
    const int q_cnt = blk_len * gqa;
    const int q_base = q_tile * 64;
    const int qa_qi = q_base + warp * 16 + gid;
    const int qb_qi = qa_qi + 8;
    const bool va = (qa_qi < q_cnt), vb = (qb_qi < q_cnt);
    const int qa_loc = va ? (qa_qi / gqa) : 0;
    const int qb_loc = vb ? (qb_qi / gqa) : 0;
    const int qa_glob = row0_lane + qa_loc;
    const int qb_glob = row0_lane + qb_loc;
    const int qa_h = va ? (kvh * gqa + (qa_qi - qa_loc * gqa)) : 0;
    const int qb_h = vb ? (kvh * gqa + (qb_qi - qb_loc * gqa)) : 0;

    if (k0 >= k1) {
        if (n_splits > 1 && tig == 0) {
            if (va) {
                const size_t idx = (((size_t)sp * B_tot + qa_glob) * nh + qa_h) * 2;
                part_lse[idx + 0] = -3.402823466e+38f;
                part_lse[idx + 1] = 0.0f;
            }
            if (vb) {
                const size_t idx = (((size_t)sp * B_tot + qb_glob) * nh + qb_h) * 2;
                part_lse[idx + 0] = -3.402823466e+38f;
                part_lse[idx + 1] = 0.0f;
            }
        } else if (n_splits == 1) {
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                const int col = d * 8 + 2 * tig;
                if (va) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[((size_t)qa_glob * nh + qa_h) * 128 + col]) = __floats2bfloat162_rn(0.f, 0.f);
                if (vb) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[((size_t)qb_glob * nh + qb_h) * 128 + col]) = __floats2bfloat162_rn(0.f, 0.f);
            }
        }
        return;
    }

    __shared__ __nv_bfloat16 Qs[64][136];
    __shared__ __nv_bfloat16 Ks[16][136];
    __shared__ __nv_bfloat16 Vs[16][136];

    for (int idx = tid; idx < 64 * 16; idx += 128) {
        const int ql = idx >> 4, qc = (idx & 15) * 8;
        const int q_global_i = q_base + ql;
        if (q_global_i < q_cnt) {
            const int qr = q_global_i / gqa;
            const int gr = row0_lane + qr;
            const int gh = kvh * gqa + (q_global_i - qr * gqa);
            *reinterpret_cast<uint4*>(&Qs[ql][qc]) = __ldg(
                reinterpret_cast<const uint4*>(q + ((size_t)gr * nh + gh) * 128 + qc));
        } else {
            *reinterpret_cast<uint4*>(&Qs[ql][qc]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    const float scale_l2 = scale * NC_DF2_LOG2E;
    const int ring_mask = ring_cap - 1;
    const int min_ka = (!is_full && sliding_window > 0 && (P + qa_loc) >= sliding_window)
        ? max(0, (P + qa_loc - (sliding_window - 1)) - c_lo_min) : 0;
    const int min_kb = (!is_full && sliding_window > 0 && (P + qb_loc) >= sliding_window)
        ? max(0, (P + qb_loc - (sliding_window - 1)) - c_lo_min) : 0;
    const int max_k = total - 1;
    const int max_ka = is_causal ? min(max_k, n_ctx + qa_loc) : max_k;
    const int max_kb = is_causal ? min(max_k, n_ctx + qb_loc) : max_k;

    float m_a = -3.402823466e+38f, m_b = -3.402823466e+38f;
    float l_a = 0.0f, l_b = 0.0f;
    float acc_o[16][4];
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        acc_o[d][0] = 0.f; acc_o[d][1] = 0.f; acc_o[d][2] = 0.f; acc_o[d][3] = 0.f;
    }

    for (int kb = k0; kb < k1; kb += 16) {
        const int nt = min(16, k1 - kb);
        for (int idx = tid; idx < 16 * 16; idx += 128) {
            const int ki = idx >> 4, kc_off = (idx & 15) * 8;
            if (ki < nt) {
                const int gk = kb + ki;
                const __nv_bfloat16* kp;
                const __nv_bfloat16* vp;
                if (gk < n_ctx) {
                    const int slot = (is_full || kv_is_linear) ? (c_lo_min + gk) : ((c_lo_min + gk) & ring_mask);
                    const size_t off = ((size_t)slot * nkv + kvh) * 128 + kc_off;
                    kp = kc + off; vp = vc + off;
                } else {
                    const int rb = row0_lane + (gk - n_ctx);
                    const size_t off = ((size_t)rb * nkv + kvh) * 128 + kc_off;
                    kp = bk + off; vp = bv + off;
                }
                *reinterpret_cast<uint4*>(&Ks[ki][kc_off]) = __ldg(reinterpret_cast<const uint4*>(kp));
                *reinterpret_cast<uint4*>(&Vs[ki][kc_off]) = __ldg(reinterpret_cast<const uint4*>(vp));
            } else {
                *reinterpret_cast<uint4*>(&Ks[ki][kc_off]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&Vs[ki][kc_off]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float s0[4] = {0.f, 0.f, 0.f, 0.f};
        float s1[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
            nc_df2_ldm_x4(a0, a1, a2, a3, &Qs[warp * 16 + (lm & 1) * 8 + lr][kk + (lm >> 1) * 8]);
            nc_df2_ldm_x4(b00, b01, b10, b11, &Ks[(lm >> 1) * 8 + lr][kk + (lm & 1) * 8]);
            nc_df2_mma_bf16(s0, a0, a1, a2, a3, b00, b01);
            nc_df2_mma_bf16(s1, a0, a1, a2, a3, b10, b11);
        }

        const int c00 = kb + 2 * tig, c01 = c00 + 1;
        const int c10 = kb + 8 + 2 * tig, c11 = c10 + 1;
        s0[0] = (va && c00 < k1 && c00 >= min_ka && c00 <= max_ka) ? (s0[0] * scale_l2) : -3.402823466e+38f;
        s0[1] = (va && c01 < k1 && c01 >= min_ka && c01 <= max_ka) ? (s0[1] * scale_l2) : -3.402823466e+38f;
        s1[0] = (va && c10 < k1 && c10 >= min_ka && c10 <= max_ka) ? (s1[0] * scale_l2) : -3.402823466e+38f;
        s1[1] = (va && c11 < k1 && c11 >= min_ka && c11 <= max_ka) ? (s1[1] * scale_l2) : -3.402823466e+38f;

        s0[2] = (vb && c00 < k1 && c00 >= min_kb && c00 <= max_kb) ? (s0[2] * scale_l2) : -3.402823466e+38f;
        s0[3] = (vb && c01 < k1 && c01 >= min_kb && c01 <= max_kb) ? (s0[3] * scale_l2) : -3.402823466e+38f;
        s1[2] = (vb && c10 < k1 && c10 >= min_kb && c10 <= max_kb) ? (s1[2] * scale_l2) : -3.402823466e+38f;
        s1[3] = (vb && c11 < k1 && c11 >= min_kb && c11 <= max_kb) ? (s1[3] * scale_l2) : -3.402823466e+38f;

        float rmax_a = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
        float rmax_b = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            rmax_a = fmaxf(rmax_a, __shfl_xor_sync(0xFFFFFFFFu, rmax_a, off));
            rmax_b = fmaxf(rmax_b, __shfl_xor_sync(0xFFFFFFFFu, rmax_b, off));
        }
        const float m_new_a = (rmax_a > -1e37f) ? fmaxf(m_a, ceilf(rmax_a)) : m_a;
        const float m_new_b = (rmax_b > -1e37f) ? fmaxf(m_b, ceilf(rmax_b)) : m_b;
        const float alpha_a = (m_a > -1e37f) ? exp2f(__fsub_rn(m_a, m_new_a)) : 0.f;
        const float alpha_b = (m_b > -1e37f) ? exp2f(__fsub_rn(m_b, m_new_b)) : 0.f;

        const float p00_a = (s0[0] > -1e37f) ? exp2f(__fsub_rn(s0[0], m_new_a)) : 0.f;
        const float p01_a = (s0[1] > -1e37f) ? exp2f(__fsub_rn(s0[1], m_new_a)) : 0.f;
        const float p10_a = (s1[0] > -1e37f) ? exp2f(__fsub_rn(s1[0], m_new_a)) : 0.f;
        const float p11_a = (s1[1] > -1e37f) ? exp2f(__fsub_rn(s1[1], m_new_a)) : 0.f;

        const float p00_b = (s0[2] > -1e37f) ? exp2f(__fsub_rn(s0[2], m_new_b)) : 0.f;
        const float p01_b = (s0[3] > -1e37f) ? exp2f(__fsub_rn(s0[3], m_new_b)) : 0.f;
        const float p10_b = (s1[2] > -1e37f) ? exp2f(__fsub_rn(s1[2], m_new_b)) : 0.f;
        const float p11_b = (s1[3] > -1e37f) ? exp2f(__fsub_rn(s1[3], m_new_b)) : 0.f;

        float rsum_a = p00_a + p01_a + p10_a + p11_a;
        float rsum_b = p00_b + p01_b + p10_b + p11_b;
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            rsum_a += __shfl_xor_sync(0xFFFFFFFFu, rsum_a, off);
            rsum_b += __shfl_xor_sync(0xFFFFFFFFu, rsum_b, off);
        }
        l_a = __fmaf_rn(l_a, alpha_a, rsum_a);
        l_b = __fmaf_rn(l_b, alpha_b, rsum_b);
        m_a = m_new_a; m_b = m_new_b;

        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            acc_o[d][0] *= alpha_a; acc_o[d][1] *= alpha_a;
            acc_o[d][2] *= alpha_b; acc_o[d][3] *= alpha_b;
        }
        const __nv_bfloat162 bf_a0 = __floats2bfloat162_rn(p00_a, p01_a);
        const __nv_bfloat162 bf_b0 = __floats2bfloat162_rn(p00_b, p01_b);
        const __nv_bfloat162 bf_a1 = __floats2bfloat162_rn(p10_a, p11_a);
        const __nv_bfloat162 bf_b1 = __floats2bfloat162_rn(p10_b, p11_b);
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&bf_a0);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&bf_b0);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&bf_a1);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&bf_b1);

        #pragma unroll
        for (int dp2 = 0; dp2 < 8; ++dp2) {
            uint32_t vb0a, vb1a, vb0b, vb1b;
            nc_df2_ldm_x4_trans(vb0a, vb1a, vb0b, vb1b, &Vs[(lm & 1) * 8 + lr][dp2 * 16 + (lm >> 1) * 8]);
            nc_df2_mma_bf16(acc_o[dp2 * 2 + 0], pa0, pa1, pa2, pa3, vb0a, vb1a);
            nc_df2_mma_bf16(acc_o[dp2 * 2 + 1], pa0, pa1, pa2, pa3, vb0b, vb1b);
        }
        __syncthreads();
    }

    if (n_splits == 1) {
        const float inv_la = (l_a > 0.f) ? (1.0f / l_a) : 0.f;
        const float inv_lb = (l_b > 0.f) ? (1.0f / l_b) : 0.f;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            const int col = d * 8 + 2 * tig;
            if (va) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[((size_t)qa_glob * nh + qa_h) * 128 + col]) = __floats2bfloat162_rn(acc_o[d][0] * inv_la, acc_o[d][1] * inv_la);
            if (vb) *reinterpret_cast<__nv_bfloat162*>(&out_bf16[((size_t)qb_glob * nh + qb_h) * 128 + col]) = __floats2bfloat162_rn(acc_o[d][2] * inv_lb, acc_o[d][3] * inv_lb);
        }
    } else {
        const size_t oa_base = (((size_t)sp * B_tot + qa_glob) * nh + qa_h) * 128;
        const size_t ob_base = (((size_t)sp * B_tot + qb_glob) * nh + qb_h) * 128;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            const int col = d * 8 + 2 * tig;
            if (va) *reinterpret_cast<float2*>(&part_o[oa_base + col]) = make_float2(acc_o[d][0], acc_o[d][1]);
            if (vb) *reinterpret_cast<float2*>(&part_o[ob_base + col]) = make_float2(acc_o[d][2], acc_o[d][3]);
        }
        if (tig == 0) {
            if (va) {
                const size_t idx = (((size_t)sp * B_tot + qa_glob) * nh + qa_h) * 2;
                part_lse[idx + 0] = m_a; part_lse[idx + 1] = l_a;
            }
            if (vb) {
                const size_t idx = (((size_t)sp * B_tot + qb_glob) * nh + qb_h) * 2;
                part_lse[idx + 0] = m_b; part_lse[idx + 1] = l_b;
            }
        }
    }
}

// =============================================================================
// 7. Split-K Attention Combine (`hd = 128`, 1 block = (h, r), 32 threads x 4 cols)
// grid: (nh, B_tot, 1), block: 32
// =============================================================================
extern "C" __global__ __launch_bounds__(32) void nc_df2_attn_combine(
        const float* __restrict__ part_o,
        const float* __restrict__ part_lse,
        __nv_bfloat16* __restrict__ out_bf16,
        int B_tot, int nh, int n_splits) {
    NC_PDL_ENTRY();
    const int h = (int)blockIdx.x, r = (int)blockIdx.y, d = (int)threadIdx.x;
    if (h >= nh || r >= B_tot || d >= 32) return;

    float gm = -3.402823466e+38f;
    for (int s = 0; s < n_splits; ++s) {
        const float ms = part_lse[(((size_t)s * B_tot + r) * nh + h) * 2 + 0];
        gm = fmaxf(gm, ms);
    }
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f, gl = 0.f;
    for (int s = 0; s < n_splits; ++s) {
        const size_t lidx = (((size_t)s * B_tot + r) * nh + h) * 2;
        const float ms = part_lse[lidx + 0];
        const float ls = part_lse[lidx + 1];
        if (ls <= 0.f || ms <= -1e37f) continue;
        const float alpha = exp2f(__fsub_rn(ms, gm));
        gl = __fmaf_rn(ls, alpha, gl);
        const size_t ob = (((size_t)s * B_tot + r) * nh + h) * 128;
        o0 = __fmaf_rn(part_o[ob + 0 * 32 + d], alpha, o0);
        o1 = __fmaf_rn(part_o[ob + 1 * 32 + d], alpha, o1);
        o2 = __fmaf_rn(part_o[ob + 2 * 32 + d], alpha, o2);
        o3 = __fmaf_rn(part_o[ob + 3 * 32 + d], alpha, o3);
    }
    const float inv = (gl > 0.f) ? (1.0f / gl) : 0.f;
    __nv_bfloat16* out = out_bf16 + ((size_t)r * nh + h) * 128;
    out[0 * 32 + d] = __float2bfloat16_rn(o0 * inv);
    out[1 * 32 + d] = __float2bfloat16_rn(o1 * inv);
    out[2 * 32 + d] = __float2bfloat16_rn(o2 * inv);
    out[3 * 32 + d] = __float2bfloat16_rn(o3 * inv);
}

// =============================================================================
// 8. Gather Mask Rows + Tap Row Compact Helper (1 graph-safe launch!)
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void nc_df2_gather_x_mask(
        const __nv_bfloat16* __restrict__ src,
        __nv_bfloat16* __restrict__ dst,
        int n_lanes, int blk_len, int D) {
    NC_PDL_ENTRY();
    const int l_per = blk_len - 1;
    const long long m_mask = (long long)n_lanes * l_per;
    const long long idx = (long long)blockIdx.x * 256 + threadIdx.x;
    if (idx >= m_mask * D) return;
    const long long row = idx / D;
    const int c = (int)(idx - row * D);
    const int lb = (int)(row / l_per);
    const int r_loc = (int)(row - (long long)lb * l_per);
    const int src_row = lb * blk_len + 1 + r_loc;
    dst[idx] = src[(long long)src_row * D + c];
}

extern "C" __global__ __launch_bounds__(256) void nc_df2_gather_tap_rows_bf16(
        const __nv_bfloat16* __restrict__ src,
        __nv_bfloat16* __restrict__ dst,
        int src_row0, int n_keep, int row_elems) {
    NC_PDL_ENTRY();
    const long long idx = (long long)blockIdx.x * 256 + threadIdx.x;
    const long long tot = (long long)n_keep * row_elems;
    if (idx >= tot) return;
    const long long r = idx / row_elems;
    const long long c = idx - r * row_elems;
    dst[idx] = src[((long long)src_row0 + r) * row_elems + c];
}

// =============================================================================
// 9. Multi-Row 2-Bit Screening, Strided Bucket Top-2/Top-3 Shortlist,
//    Exact 2D BF12/BF16-B32/MXFP8 Rescore, Top-K Sort & TP Rank Merge
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 4) void nc_df2_lloyd2_draft_head_multi_f32(
        const uint8_t* __restrict__ W2, const float* __restrict__ Gs,
        const uint16_t* __restrict__ X, float* __restrict__ Y_f32,
        int M, int K, int N) {
    NC_PDL_ENTRY();
    __shared__ float red[8][32][8];
    const int ntiles = (N + 15) >> 4;
    const int tile = (int)blockIdx.x;
    const int m0 = (int)blockIdx.y * 8;
    const int m_loc = (M - m0 < 8) ? (M - m0) : 8;
    if (tile >= ntiles || m_loc <= 0) return;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    const int G = K >> 5;
    const int g0 = (warp * G) >> 3;
    const int g1 = ((warp + 1) * G) >> 3;
    const int ta = m0 + min(gid, m_loc - 1);
    const uint16_t* xa = X + (size_t)ta * K + 8 * tig;
    const uint8_t* wt = W2 + (size_t)tile * G * 160;
    const int s_off = 128 + (gid * 2 + (tig >> 1)) * 2;

    if (g0 < g1) {
        const uint8_t* bg0 = wt + (size_t)g0 * 160;
        uint32_t q_cur = __ldg(reinterpret_cast<const uint32_t*>(bg0 + lane * 4));
        uint16_t sp_cur = __ldg(reinterpret_cast<const uint16_t*>(bg0 + s_off));
        for (int g = g0; g < g1; ++g) {
            uint32_t q_nxt = 0;
            uint16_t sp_nxt = 0;
            if (g + 1 < g1) {
                const uint8_t* bgn = wt + (size_t)(g + 1) * 160;
                q_nxt = __ldg(reinterpret_cast<const uint32_t*>(bgn + lane * 4));
                sp_nxt = __ldg(reinterpret_cast<const uint16_t*>(bgn + s_off));
            }
            const uint4 a = nc_lda4(xa + g * 32);
            const float sc0 = nc_ue4m3_fast(sp_cur & 0xFFu);
            const float sc1 = nc_ue4m3_fast(sp_cur >> 8);
            const uint4 b0 = nc_lloyd2_u16_to_bf16x8(q_cur & 0xFFFFu, sc0);
            const uint4 b1 = nc_lloyd2_u16_to_bf16x8(q_cur >> 16, sc1);
            nc_bf12_group_pair(acc0, acc1, a, a, b0, b1);
            q_cur = q_nxt;
            sp_cur = sp_nxt;
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        red[warp][lane][r]     = acc0[r];
        red[warp][lane][4 + r] = acc1[r];
    }
    __syncthreads();
    if (warp != 0) return;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float s0 = red[0][lane][r];
        float s1 = red[0][lane][4 + r];
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            s0 = __fadd_rn(s0, red[j][lane][r]);
            s1 = __fadd_rn(s1, red[j][lane][4 + r]);
        }
        acc0[r] = s0;
        acc1[r] = s1;
    }

    const int n0 = tile * 16 + 2 * tig;
    const float2 gs0 = *reinterpret_cast<const float2*>(Gs + n0);
    const float2 gs1 = *reinterpret_cast<const float2*>(Gs + n0 + 8);
    acc0[0] = __fmul_rn(acc0[0], gs0.x);
    acc0[1] = __fmul_rn(acc0[1], gs0.y);
    acc1[0] = __fmul_rn(acc1[0], gs1.x);
    acc1[1] = __fmul_rn(acc1[1], gs1.y);

    if (gid < m_loc) {
        const int gr = m0 + gid;
        const int n1 = n0 + 8;
        if (n0 < N)     Y_f32[(size_t)gr * N + n0]     = acc0[0];
        if (n0 + 1 < N) Y_f32[(size_t)gr * N + n0 + 1] = acc0[1];
        if (n1 < N)     Y_f32[(size_t)gr * N + n1]     = acc1[0];
        if (n1 + 1 < N) Y_f32[(size_t)gr * N + n1 + 1] = acc1[1];
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void nc_df2_nvfp4_draft_head_multi_f32(
        const uint8_t* __restrict__ W4, const float* __restrict__ Gs,
        const uint16_t* __restrict__ X, float* __restrict__ Y_f32,
        int M, int K, int N) {
    NC_PDL_ENTRY();
    __shared__ float red[8][32][8];
    const int ntiles = (N + 15) >> 4;
    const int tile = (int)blockIdx.x;
    const int m0 = (int)blockIdx.y * 8;
    const int m_loc = (M - m0 < 8) ? (M - m0) : 8;
    if (tile >= ntiles || m_loc <= 0) return;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    const float lut_reg = nc_e2m1_lut_init(lane);

    const int G = K >> 5;
    const int g0 = (warp * G) >> 3;
    const int g1 = ((warp + 1) * G) >> 3;
    const int ta = m0 + min(gid, m_loc - 1);
    const uint16_t* xa = X + (size_t)ta * K + 8 * tig;
    const uint8_t* wt = W4 + (size_t)tile * G * 288;
    const int s_off = 256 + (gid * 2 + (tig >> 1)) * 2;

    if (g0 < g1) {
        const uint8_t* bg0 = wt + (size_t)g0 * 288;
        uint2 q_cur = nc_ldw2_ef(bg0 + lane * 8);
        uint16_t sp_cur = __ldg(reinterpret_cast<const uint16_t*>(bg0 + s_off));
        for (int g = g0; g < g1; ++g) {
            uint2 q_nxt = make_uint2(0u, 0u);
            uint16_t sp_nxt = 0;
            if (g + 1 < g1) {
                const uint8_t* bgn = wt + (size_t)(g + 1) * 288;
                q_nxt = nc_ldw2_ef(bgn + lane * 8);
                sp_nxt = __ldg(reinterpret_cast<const uint16_t*>(bgn + s_off));
            }
            const uint4 a = nc_lda4(xa + g * 32);
            const float sc0 = nc_ue4m3_fast(sp_cur & 0xFFu);
            const float sc1 = nc_ue4m3_fast(sp_cur >> 8);
            const uint4 b0 = nc_nv4_u32_to_bf16x8(q_cur.x, sc0, lut_reg);
            const uint4 b1 = nc_nv4_u32_to_bf16x8(q_cur.y, sc1, lut_reg);
            nc_bf12_group_pair(acc0, acc1, a, a, b0, b1);
            q_cur = q_nxt;
            sp_cur = sp_nxt;
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        red[warp][lane][r]     = acc0[r];
        red[warp][lane][4 + r] = acc1[r];
    }
    __syncthreads();
    if (warp != 0) return;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float s0 = red[0][lane][r];
        float s1 = red[0][lane][4 + r];
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            s0 = __fadd_rn(s0, red[j][lane][r]);
            s1 = __fadd_rn(s1, red[j][lane][4 + r]);
        }
        acc0[r] = s0;
        acc1[r] = s1;
    }

    const int n0 = tile * 16 + 2 * tig;
    const float2 gs0 = *reinterpret_cast<const float2*>(Gs + n0);
    const float2 gs1 = *reinterpret_cast<const float2*>(Gs + n0 + 8);
    acc0[0] = __fmul_rn(acc0[0], gs0.x);
    acc0[1] = __fmul_rn(acc0[1], gs0.y);
    acc1[0] = __fmul_rn(acc1[0], gs1.x);
    acc1[1] = __fmul_rn(acc1[1], gs1.y);

    if (gid < m_loc) {
        const int gr = m0 + gid;
        const int n1 = n0 + 8;
        if (n0 < N)     Y_f32[(size_t)gr * N + n0]     = acc0[0];
        if (n0 + 1 < N) Y_f32[(size_t)gr * N + n0 + 1] = acc0[1];
        if (n1 < N)     Y_f32[(size_t)gr * N + n1]     = acc1[0];
        if (n1 + 1 < N) Y_f32[(size_t)gr * N + n1 + 1] = acc1[1];
    }
}

// 256-bucket top-K per bucket (`per_bkt` = 2 -> 512 cands, or 3 -> 768 cands), multi-row.
__device__ __forceinline__ void nc_df2_bucket_shortlist_body(
        const float* __restrict__ row, int* __restrict__ dst, int V, int n_cand, int tid) {
    float v0 = -3.402823466e+38f, v1 = -3.402823466e+38f, v2 = -3.402823466e+38f;
    int   i0 = -1, i1 = -1, i2 = -1;
    const int per_bkt = (n_cand >= 768) ? 3 : 2;
    for (int i = tid; i < V; i += 256) {
        const float v = row[i];
        if (v > v0) {
            v2 = v1; i2 = i1;
            v1 = v0; i1 = i0;
            v0 = v;  i0 = i;
        } else if (v > v1) {
            v2 = v1; i2 = i1;
            v1 = v;  i1 = i;
        } else if (per_bkt == 3 && v > v2) {
            v2 = v;  i2 = i;
        }
    }
    dst[tid] = i0;
    if (256 + tid < n_cand) dst[256 + tid] = i1;
    if (per_bkt == 3 && 512 + tid < n_cand) dst[512 + tid] = i2;
}

// grid: (M, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nc_df2_bucket_shortlist_multi_f32(
        const float* __restrict__ logits,
        int* __restrict__ out_cand_ids,
        int M, int V, int n_cand) {
    NC_PDL_ENTRY();
    const int r = (int)blockIdx.x;
    if (r >= M) return;
    nc_df2_bucket_shortlist_body(
        logits + (size_t)r * V, out_cand_ids + (size_t)r * n_cand, V, n_cand, (int)threadIdx.x);
}

// Strided variant (`out_stride >= n_cand`, leaving room for DynOOV-64 tail slots per row).
// grid: (M, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nc_df2_bucket_shortlist_strided_multi_f32(
        const float* __restrict__ logits,
        int* __restrict__ out_cand_ids,
        int M, int V, int n_cand, int out_stride) {
    NC_PDL_ENTRY();
    const int r = (int)blockIdx.x;
    if (r >= M) return;
    nc_df2_bucket_shortlist_body(
        logits + (size_t)r * V, out_cand_ids + (size_t)r * out_stride, V, n_cand, (int)threadIdx.x);
}

// Stage-2 Exact 2D Rerank (`grid = (n_cand, M, 1)`, block: 256) for Bf12, Bf16B32, and Mxfp8.
extern "C" __global__ __launch_bounds__(256) void nc_df2_bf12_rerank_multi_f32(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X,
        const int* __restrict__ cand_ids,
        float* __restrict__ out_vals,
        int n_cand, int K, int N, int M) {
    NC_PDL_ENTRY();
    const int ci = (int)blockIdx.x;
    const int mr = (int)blockIdx.y;
    if (ci >= n_cand || mr >= M) return;
    const int row = cand_ids[(size_t)mr * n_cand + ci];
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (row < 0 || row >= N) {
        if (tid == 0) out_vals[(size_t)mr * n_cand + ci] = -INFINITY;
        return;
    }

    const int tile = row >> 4;
    const int h = (row >> 3) & 1;
    const int gid = row & 7;
    const int tig = tid & 3;
    const int g_base = tid >> 2;
    const int w_lane = (gid << 2) | tig;
    const int G = K >> 5;
    const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
    const uint32_t eb_m1 = eb - 1u;
    const uint8_t* wt = W12 + (size_t)tile * G * 768;
    const uint16_t* xr = X + (size_t)mr * K;

    float acc = 0.0f;
    for (int g = g_base; g < G; g += 64) {
        const uint8_t* bg = wt + (size_t)g * 768;
        const uint4 sm4 = nc_ldw4_ef(bg + w_lane * 16);
        const uint2 en2 = nc_ldw2_ef(bg + 512 + w_lane * 8);
        const uint2 sm = (h == 0) ? make_uint2(sm4.x, sm4.y) : make_uint2(sm4.z, sm4.w);
        const uint32_t e_nib = (h == 0) ? en2.x : en2.y;
        const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)w_lane << 3) | ((h == 1) ? 256u : 0u);
        const uint4 w4 = (e0 == e1)
            ? nc_bf12_dec8_fast(sm, e_nib, eb_m1)
            : nc_bf12_dec8(sm, e_nib, eb_m1, esc_kv, e0, e1, kb);
        const uint4 x4 = nc_lda4(xr + g * 32 + tig * 8);
        const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.x));
        const float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.x));
        const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.y));
        const float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.y));
        const float2 xf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.z));
        const float2 wf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.z));
        const float2 xf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.w));
        const float2 wf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.w));
        acc = fmaf(xf0.x, wf0.x, acc); acc = fmaf(xf0.y, wf0.y, acc);
        acc = fmaf(xf1.x, wf1.x, acc); acc = fmaf(xf1.y, wf1.y, acc);
        acc = fmaf(xf2.x, wf2.x, acc); acc = fmaf(xf2.y, wf2.y, acc);
        acc = fmaf(xf3.x, wf3.x, acc); acc = fmaf(xf3.y, wf3.y, acc);
    }

    acc = nc_warp_sum(acc);
    __shared__ float sw[8];
    if (lane == 0) sw[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = sw[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) tot = __fadd_rn(tot, sw[w]);
        out_vals[(size_t)mr * n_cand + ci] = tot;
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_df2_bf16_b32_rerank_multi_f32(
        const uint16_t* __restrict__ W,
        const uint16_t* __restrict__ X,
        const int* __restrict__ cand_ids,
        float* __restrict__ out_vals,
        int n_cand, int K, int N, int M) {
    NC_PDL_ENTRY();
    const int ci = (int)blockIdx.x;
    const int mr = (int)blockIdx.y;
    if (ci >= n_cand || mr >= M) return;
    const int row = cand_ids[(size_t)mr * n_cand + ci];
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (row < 0 || row >= N) {
        if (tid == 0) out_vals[(size_t)mr * n_cand + ci] = -INFINITY;
        return;
    }

    const int tile = row >> 4;
    const int h = (row >> 3) & 1;
    const int gid = row & 7;
    const int tig = tid & 3;
    const int g_base = tid >> 2;
    const int w_lane = (gid << 2) | tig;
    const int G = K >> 5;
    const uint16_t* wt = W + (size_t)tile * G * 512;
    const uint16_t* xr = X + (size_t)mr * K;

    float acc = 0.0f;
    for (int g = g_base; g < G; g += 64) {
        const uint16_t* bg = wt + (size_t)g * 512;
        const uint4 w4 = nc_ldw4_ef(bg + h * 256 + w_lane * 8);
        const uint4 x4 = nc_lda4(xr + g * 32 + tig * 8);
        const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.x));
        const float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.x));
        const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.y));
        const float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.y));
        const float2 xf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.z));
        const float2 wf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.z));
        const float2 xf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.w));
        const float2 wf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.w));
        acc = fmaf(xf0.x, wf0.x, acc); acc = fmaf(xf0.y, wf0.y, acc);
        acc = fmaf(xf1.x, wf1.x, acc); acc = fmaf(xf1.y, wf1.y, acc);
        acc = fmaf(xf2.x, wf2.x, acc); acc = fmaf(xf2.y, wf2.y, acc);
        acc = fmaf(xf3.x, wf3.x, acc); acc = fmaf(xf3.y, wf3.y, acc);
    }

    acc = nc_warp_sum(acc);
    __shared__ float sw[8];
    if (lane == 0) sw[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = sw[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) tot = __fadd_rn(tot, sw[w]);
        out_vals[(size_t)mr * n_cand + ci] = tot;
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_df2_mxfp8_b32_rerank_multi_f32(
        const uint8_t* __restrict__ W8,
        const uint16_t* __restrict__ X,
        const int* __restrict__ cand_ids,
        float* __restrict__ out_vals,
        int n_cand, int K, int N, int M) {
    NC_PDL_ENTRY();
    const int ci = (int)blockIdx.x;
    const int mr = (int)blockIdx.y;
    if (ci >= n_cand || mr >= M) return;
    const int row = cand_ids[(size_t)mr * n_cand + ci];
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (row < 0 || row >= N) {
        if (tid == 0) out_vals[(size_t)mr * n_cand + ci] = -INFINITY;
        return;
    }

    const int tile = row >> 4;
    const int h = (row >> 3) & 1;
    const int gid = row & 7;
    const int tig = tid & 3;
    const int g_base = tid >> 2;
    const int w_lane = (gid << 2) | tig;
    const int G = K >> 5;
    const uint8_t* wt = W8 + (size_t)tile * G * 528;
    const uint16_t* xr = X + (size_t)mr * K;

    float acc = 0.0f;
    for (int g = g_base; g < G; g += 64) {
        const uint8_t* bg = wt + (size_t)g * 528;
        const uint4 q = nc_ldw4_ef(bg + w_lane * 16);
        const uint2 q8b = (h == 0) ? make_uint2(q.x, q.y) : make_uint2(q.z, q.w);
        const uint8_t sc = __ldg(bg + 512 + ((h == 0) ? gid : (gid + 8)));
        const uint4 w4 = nc_mxfp8_u2_to_bf16x8(q8b, sc);
        const uint4 x4 = nc_lda4(xr + g * 32 + tig * 8);
        const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.x));
        const float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.x));
        const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.y));
        const float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.y));
        const float2 xf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.z));
        const float2 wf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.z));
        const float2 xf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.w));
        const float2 wf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.w));
        acc = fmaf(xf0.x, wf0.x, acc); acc = fmaf(xf0.y, wf0.y, acc);
        acc = fmaf(xf1.x, wf1.x, acc); acc = fmaf(xf1.y, wf1.y, acc);
        acc = fmaf(xf2.x, wf2.x, acc); acc = fmaf(xf2.y, wf2.y, acc);
        acc = fmaf(xf3.x, wf3.x, acc); acc = fmaf(xf3.y, wf3.y, acc);
    }

    acc = nc_warp_sum(acc);
    __shared__ float sw[8];
    if (lane == 0) sw[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = sw[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) tot = __fadd_rn(tot, sw[w]);
        out_vals[(size_t)mr * n_cand + ci] = tot;
    }
}

// Multi-row shortlist Top-K sorter (`grid = (M, 1, 1)`, block: 256).
// On solo (`ar_pack == nullptr`): writes `[M, 64]` to `out_ids` / `out_vals`.
// On TP (`ar_pack != nullptr`): writes `[M, K_TOP]` interleaved `(gid_bits, val)` pairs into
// `ar_pack + (rank * M * K_TOP * 2)`!
extern "C" __global__ __launch_bounds__(256) void nc_df2_sort_rerank_multi_f32(
        const int* __restrict__ cand_local_ids,
        const float* __restrict__ cand_vals,
        int* __restrict__ out_ids,
        float* __restrict__ out_vals,
        float* __restrict__ ar_pack_rank0,
        int M, int n_cand, int k_top, int id_offset, int ar_stride_f32, int rank) {
    NC_PDL_ENTRY();
    const int mr = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    if (mr >= M) return;

    const int* row_ids = cand_local_ids + (size_t)mr * n_cand;
    const float* row_vals = cand_vals + (size_t)mr * n_cand;

    __shared__ float s_val[256];
    __shared__ int   s_id[256];
    __shared__ float rw_val[8];
    __shared__ int   rw_id[8];

    // Pick global top-K iteratively using parallel 256-thread max reduction (K <= 64 -> tiny!)
    for (int step = 0; step < k_top; ++step) {
        float bv = -3.402823466e+38f;
        int   bi = 0x7FFFFFFF;
        for (int i = tid; i < n_cand; i += 256) {
            const float v = row_vals[i];
            const int lid = row_ids[i];
            if (lid < 0 || !isfinite(v)) continue;
            const int gid = id_offset + lid;
            bool already = false;
            for (int p = 0; p < step; ++p) {
                if (s_id[p] == gid) { already = true; break; }
            }
            if (!already) {
                if (v > bv || (v == bv && gid < bi)) {
                    bv = v;
                    bi = gid;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { rw_val[warp] = bv; rw_id[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float fv = rw_val[0];
            int   fi = rw_id[0];
            for (int w = 1; w < 8; ++w) {
                if (rw_val[w] > fv || (rw_val[w] == fv && rw_id[w] < fi)) {
                    fv = rw_val[w]; fi = rw_id[w];
                }
            }
            s_val[step] = fv;
            s_id[step] = (fv > -1e29f) ? fi : -1;
        }
        __syncthreads();
    }

    if (ar_pack_rank0 != nullptr) {
        if (tid < k_top) {
            const size_t off = (size_t)rank * (size_t)ar_stride_f32 + ((size_t)mr * k_top + tid) * 2;
            ar_pack_rank0[off + 0] = __int_as_float(s_id[tid]);
            ar_pack_rank0[off + 1] = s_val[tid];
        }
    } else if (tid < 64) {
        if (tid < k_top) {
            out_ids[(size_t)mr * 64 + tid] = s_id[tid];
            out_vals[(size_t)mr * 64 + tid] = s_val[tid];
        } else {
            out_ids[(size_t)mr * 64 + tid] = -1;
            out_vals[(size_t)mr * 64 + tid] = -3.402823466e+38f;
        }
    }
}

// Merge gathered TP `[world, M, K_TOP]` top candidates -> global top-K in `out_ids/out_vals [M, 64]`.
// grid: (M, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nc_df2_merge_top_ranks(
        const float* __restrict__ ar_pack,
        int* __restrict__ out_ids,
        float* __restrict__ out_vals,
        int M, int k_top, int world, int ar_stride_f32, int vocab_size) {
    NC_PDL_ENTRY();
    const int mr = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    if (mr >= M) return;

    __shared__ int   s_id[64];
    __shared__ float s_val[64];
    __shared__ float rw_val[8];
    __shared__ int   rw_id[8];

    const int n_all = world * k_top;
    for (int step = 0; step < k_top; ++step) {
        float bv = -3.402823466e+38f;
        int   bi = 0x7FFFFFFF;
        for (int idx = tid; idx < n_all; idx += 256) {
            const int rk = idx / k_top;
            const int j = idx - rk * k_top;
            const size_t off = (size_t)rk * (size_t)ar_stride_f32 + ((size_t)mr * k_top + j) * 2;
            const int gid = __float_as_int(ar_pack[off + 0]);
            const float val = ar_pack[off + 1];
            if (gid < 0 || gid >= vocab_size || !isfinite(val)) continue;
            bool already = false;
            for (int p = 0; p < step; ++p) {
                if (s_id[p] == gid) { already = true; break; }
            }
            if (!already) {
                if (val > bv || (val == bv && gid < bi)) { bv = val; bi = gid; }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { rw_val[warp] = bv; rw_id[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float fv = rw_val[0];
            int   fi = rw_id[0];
            for (int w = 1; w < 8; ++w) {
                if (rw_val[w] > fv || (rw_val[w] == fv && rw_id[w] < fi)) {
                    fv = rw_val[w]; fi = rw_id[w];
                }
            }
            s_val[step] = fv;
            s_id[step] = (fv > -1e29f) ? fi : -1;
        }
        __syncthreads();
    }

    if (tid < 64) {
        if (tid < k_top) {
            out_ids[(size_t)mr * 64 + tid] = s_id[tid];
            out_vals[(size_t)mr * 64 + tid] = s_val[tid];
        } else {
            out_ids[(size_t)mr * 64 + tid] = -1;
            out_vals[(size_t)mr * 64 + tid] = -3.402823466e+38f;
        }
    }
}

// =============================================================================
// 10. Unified CandidateSelector Walk (`T == 0` greedy & `T > 0` full OpenAI
//     sampling: `top_k`, `min_p`, `top_p`, `rep/freq/pres` penalties + schema)
//     Supports `top_k_sel <= 64` (32 on NemoChonk DFlash2), outputting
//     `out_toks [n_lanes, max_L]`, `out_cands [M_mask, 64]`, `out_q [M_mask, 64]`, `out_q_len [M_mask]`.
// grid: (n_lanes, 1, 1), block: 256
//
// `d_meta` layout per lane (16 x u32):
//   [0]=p0, [1]=l_steps, [2]=temp_bits, [3]=top_p_bits, [4]=min_p_bits, [5]=samp_top_k,
//   [6]=rep_pen_bits, [7]=freq_pen_bits, [8]=pres_pen_bits, [9]=seed_lo, [10]=seed_hi,
//   [11]=flags (bit 0: use_cand_sel, bit 1: use_cand_cnts)
// =============================================================================
__device__ __forceinline__ void nc_df2_compute_pair_q(
        const __nv_bfloat16* __restrict__ pr,
        const float* __restrict__ hpr,
        const __nv_bfloat16* __restrict__ gh_row,
        const __nv_bfloat16* __restrict__ pg_p,
        const __nv_bfloat16* __restrict__ pg_o,
        float* a_vec,
        float* sh_pcb,
        float* sh_tmp,
        int rank,
        int tid) {
    for (int r = tid; r < rank; r += 256) {
        const float pv = __bfloat162float(pr[r]);
        sh_pcb[r] = pv;
        a_vec[r] = pv * hpr[r];
    }
    __syncthreads();
    if (gh_row && pg_p && pg_o) {
        for (int m = tid; m < rank; m += 256) {
            const __nv_bfloat16* prow = pg_p + (size_t)m * rank;
            float acc = 0.0f;
            for (int k = 0; k < rank; ++k) {
                acc = fmaf(sh_pcb[k], __bfloat162float(prow[k]), acc);
            }
            const float mid = __bfloat162float(gh_row[m]) * tanhf(acc);
            sh_tmp[m] = __bfloat162float(__float2bfloat16_rn(mid));
        }
        __syncthreads();
        for (int r = tid; r < rank; r += 256) {
            const __nv_bfloat16* orow = pg_o + (size_t)r * rank;
            float acc = 0.0f;
            for (int m = 0; m < rank; ++m) {
                acc = fmaf(sh_tmp[m], __bfloat162float(orow[m]), acc);
            }
            a_vec[r] += acc;
        }
        __syncthreads();
    }
}

#ifdef __CUDACC__
#include <cuda_device_runtime_api.h>
#endif

__device__ __forceinline__ float nc_df2_e4m3_to_f32(uint8_t u) {
    const uint32_t s = (u >> 7) & 1u;
    const uint32_t e = (u >> 3) & 0xFu;
    const uint32_t m = u & 7u;
    if (e == 0u) {
        const float sub = (float)m * (1.0f / 512.0f);
        return s ? -sub : sub;
    }
    return __uint_as_float((s << 31) | ((e + 120u) << 23) | (m << 20));
}

// CUDA 13 Conditional Graph predicate kernels (`IF` / `WHILE`) for zero-CPU-sync branch control.
extern "C" __global__ __launch_bounds__(32) void nc_df2_cond_set_if_any_u32(
        const uint32_t* __restrict__ flags,
        int n,
        unsigned long long cond_handle) {
    NC_PDL_ENTRY();
    unsigned int active = 0u;
    for (int i = (int)threadIdx.x; i < n; i += 32) {
        if (flags[i] != 0u) active = 1u;
    }
    active = (__any_sync(0xFFFFFFFFu, active != 0u)) ? 1u : 0u;
    if (threadIdx.x == 0 && cond_handle != 0ULL) {
        cudaGraphSetConditional((cudaGraphConditionalHandle)cond_handle, active);
    }
}

extern "C" __global__ __launch_bounds__(32) void nc_df2_cond_set_while_lt_u32(
        const uint32_t* __restrict__ step_ptr,
        uint32_t max_steps,
        const uint32_t* __restrict__ stop_flag,
        unsigned long long cond_handle) {
    NC_PDL_ENTRY();
    if (threadIdx.x == 0 && cond_handle != 0ULL) {
        const uint32_t step = step_ptr ? *step_ptr : 0u;
        const uint32_t stop = stop_flag ? *stop_flag : 0u;
        const unsigned int go = (step < max_steps && stop == 0u) ? 1u : 0u;
        cudaGraphSetConditional((cudaGraphConditionalHandle)cond_handle, go);
    }
}

// ST-SPEC-060: Shortlist-restricted gated recurrent selector sidecar input projection:
//   out_gi_f32[m, 512] = x_mask[m, H] @ w_gi_u[512, H]^T + b_gi[512]
// grid: (64, M_mask, 1), block: (32, 8, 1) -> 8 warps/block = 512 output rows per token.
extern "C" __global__ __launch_bounds__(256) void nc_df2_rec_gi_proj(
        const __nv_bfloat16* __restrict__ x_mask,
        const __nv_bfloat16* __restrict__ w_gi_u,
        const float* __restrict__ b_gi,
        float* __restrict__ out_gi_f32,
        int H) {
    NC_PDL_ENTRY();
    const int row = (int)blockIdx.x * 8 + (int)threadIdx.y;
    const int m = (int)blockIdx.y;
    const int lane = (int)threadIdx.x;
    if (row >= 512) return;

    const __nv_bfloat16* xr = x_mask + (size_t)m * (size_t)H;
    const __nv_bfloat16* wr = w_gi_u + (size_t)row * (size_t)H;
    float acc = 0.0f;
    if (((H & 7) == 0) && ((((uintptr_t)xr) & 15u) == 0u) && ((((uintptr_t)wr) & 15u) == 0u)) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        const uint4* w4 = reinterpret_cast<const uint4*>(wr);
        const int n4 = H >> 3;
        for (int c = lane; c < n4; c += 32) {
            const uint4 xv = x4[c];
            const uint4 wv = w4[c];
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 xf = __bfloat1622float2(xb[u]);
                const float2 wf = __bfloat1622float2(wb[u]);
                acc = fmaf(xf.x, wf.x, acc);
                acc = fmaf(xf.y, wf.y, acc);
            }
        }
    } else {
        for (int c = lane; c < H; c += 32) {
            acc = fmaf(__bfloat162float(xr[c]), __bfloat162float(wr[c]), acc);
        }
    }
    acc = nc_warp_sum(acc);
    if (lane == 0) {
        out_gi_f32[(size_t)m * 512u + (size_t)row] = acc + b_gi[row];
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_df2_sel_walk(
        const int* __restrict__ cand_ids,                 // [M_mask, 64]
        const float* __restrict__ base_vals,              // [M_mask, 64]
        const int* __restrict__ cand_cnts,                // optional [M_mask, 64]
        const float* __restrict__ hp,                     // [M_mask, rank]
        const __nv_bfloat16* __restrict__ pred_cb,        // [V, rank]
        const __nv_bfloat16* __restrict__ succ_cb,        // [V, rank]
        const uint32_t* __restrict__ d_blk_ids,           // [n_lanes, block_sz]
        const uint32_t* __restrict__ d_meta,              // [n_lanes, 16]
        uint32_t* __restrict__ out_toks,                  // [n_lanes * max_L]
        uint32_t* __restrict__ out_cands,                 // [M_mask * 64]
        float* __restrict__ out_q,                        // [M_mask * 64]
        int* __restrict__ out_q_len,                      // [M_mask]
        int max_L, int rank, int top_k_sel, int vocab_size,
        int block_sz, const uint32_t* __restrict__ schema_row0, int schema_nw,
        const float* __restrict__ unary_scale, const float* __restrict__ trans_scale,
        const __nv_bfloat16* __restrict__ pair_gh,
        const __nv_bfloat16* __restrict__ pair_gp,
        const __nv_bfloat16* __restrict__ pair_go,
        const uint64_t* __restrict__ rec_ptrs,
        uint32_t rec_flags) {
    NC_PDL_ENTRY();
    __shared__ float a_vec[512];
    __shared__ float sh_pcb[512];
    __shared__ float sh_tmp[512];
    __shared__ float sh_sc[64];
    __shared__ float sh_q[64];
    __shared__ int   sh_id[64];
    __shared__ float sh_warp[8];
    __shared__ float sh_rec_s[256];
    __shared__ float sh_rec_warp[8];
    __shared__ uint32_t sh_chosen[16];
    __shared__ uint32_t sh_prev;

    const int lane_b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t* lm = d_meta + (size_t)lane_b * 16;
    const int p0 = (int)lm[0];
    const int L = min(max_L, max(0, (int)lm[1]));
    const float temperature = __uint_as_float(lm[2]);
    const float top_p = __uint_as_float(lm[3]);
    const float min_p = __uint_as_float(lm[4]);
    const int samp_top_k = (int)lm[5];
    const float rep_pen = __uint_as_float(lm[6]);
    const float freq_pen = __uint_as_float(lm[7]);
    const float pres_pen = __uint_as_float(lm[8]);
    const unsigned long long seed = ((unsigned long long)lm[10] << 32) | (unsigned long long)lm[9];
    const uint32_t flags = lm[11];
    const bool use_cand_sel = (flags & 1u) != 0u;
    const bool use_rec = ((rec_flags & 1u) != 0u) && (rec_ptrs != nullptr);
    const bool rec_add = (rec_flags & 2u) != 0u;
    const bool run_pair = use_cand_sel && (!use_rec || rec_add);
    const float* rec_gi = use_rec ? (const float*)(uintptr_t)rec_ptrs[0] : nullptr;
    const uint8_t* rec_tgi_q = use_rec ? (const uint8_t*)(uintptr_t)rec_ptrs[1] : nullptr;
    const float* rec_tgi_s = use_rec ? (const float*)(uintptr_t)rec_ptrs[2] : nullptr;
    const uint8_t* rec_tout_q = use_rec ? (const uint8_t*)(uintptr_t)rec_ptrs[3] : nullptr;
    const float* rec_tout_s = use_rec ? (const float*)(uintptr_t)rec_ptrs[4] : nullptr;
    const bool has_cnts = (flags & 2u) != 0u;
    const bool has_rep = (fabsf(rep_pen - 1.0f) > 1e-6f) && (rep_pen > 0.0f);
    const bool has_fp = fabsf(freq_pen) > 1e-6f;
    const bool has_pp = fabsf(pres_pen) > 1e-6f;
    const bool any_pen = has_rep || has_fp || has_pp;
    const bool has_pg = (pair_gh != nullptr && pair_gp != nullptr && pair_go != nullptr);
    const float u_t_div = (has_pg && temperature < 1e30f) ? (1.0f / fmaxf(temperature, 0.5f)) : 1.0f;

    const size_t blk_base = (size_t)lane_b * (size_t)block_sz;
    const size_t row_off = (size_t)lane_b * (size_t)max_L;
    const uint32_t* srow = (schema_row0 && schema_nw > 0)
        ? (schema_row0 + (size_t)lane_b * (size_t)schema_nw) : nullptr;
    const int k_cap = min(64, max(1, top_k_sel));

    if (tid == 0) {
        const uint32_t a0 = d_blk_ids[blk_base];
        sh_prev = (a0 < (uint32_t)vocab_size) ? a0 : 0u;
    }
    if (use_rec) {
        sh_rec_s[tid] = 0.0f;
    }
    __syncthreads();

    for (int p = 0; p < L; ++p) {
        const uint32_t prev = sh_prev;
        const size_t row_idx = row_off + (size_t)p;
        const size_t cbase = row_idx * 64;
        const __nv_bfloat16* pr = pred_cb + (size_t)prev * rank;
        const float* hpr = hp + row_idx * rank;
        if (run_pair) {
            const __nv_bfloat16* gh_r = pair_gh ? (pair_gh + row_idx * rank) : nullptr;
            nc_df2_compute_pair_q(pr, hpr, gh_r, pair_gp, pair_go, a_vec, sh_pcb, sh_tmp, min(rank, 512), tid);
        }
        if (use_rec) {
            const float* gi_p = rec_gi + row_idx * 512u;
            const uint8_t* tgi_p = rec_tgi_q + (size_t)prev * 512u;
            const float sg = rec_tgi_s[(size_t)prev * 2u + 0u];
            const float si = rec_tgi_s[(size_t)prev * 2u + 1u];
            const float gv = gi_p[tid] + nc_df2_e4m3_to_f32(tgi_p[tid]) * sg;
            const float iv = gi_p[256 + tid] + nc_df2_e4m3_to_f32(tgi_p[256 + tid]) * si;
            const float lam = 1.0f / (1.0f + __expf(-gv));
            const float th = tanhf(iv);
            sh_rec_s[tid] = fmaf(lam, sh_rec_s[tid] - th, th);
            __syncthreads();
        }

        for (int k = 0; k < k_cap; ++k) {
            const int raw_id = cand_ids[cbase + k];
            const float bv = base_vals[cbase + k];
            const bool valid = (raw_id >= 0 && raw_id < vocab_size && isfinite(bv) && bv > -1e29f);
            float dot = 0.0f;
            if (valid && run_pair) {
                const __nv_bfloat16* sr = succ_cb + (size_t)raw_id * rank;
                const int eff_r = min(rank, 512);
                for (int r = tid; r < eff_r; r += 256) {
                    dot = __fmaf_rn(a_vec[r], __bfloat162float(sr[r]), dot);
                }
                dot = nc_warp_sum(dot);
                if (lane == 0) sh_warp[warp] = dot;
            }
            if (valid && use_rec) {
                const uint8_t* tor = rec_tout_q + (size_t)raw_id * 256u;
                float rdot = sh_rec_s[tid] * nc_df2_e4m3_to_f32(tor[tid]);
                rdot = nc_warp_sum(rdot);
                if (lane == 0) sh_rec_warp[warp] = rdot;
            }
            if (run_pair || use_rec) __syncthreads();
            if (tid == 0) {
                if (!valid) {
                    sh_sc[k] = -3.402823466e+38f;
                    sh_id[k] = -1;
                } else {
                    float sc;
                    if (run_pair) {
                        float w = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) w = __fadd_rn(w, sh_warp[i]);
                        const float us = unary_scale ? unary_scale[p] : 1.0f;
                        const float ts = trans_scale ? trans_scale[p] : 1.0f;
                        sc = fmaf(ts, w, us * bv * u_t_div);
                    } else {
                        sc = has_pg ? (bv * u_t_div) : bv;
                    }
                    if (use_rec) {
                        float rw = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) rw = __fadd_rn(rw, sh_rec_warp[i]);
                        const float rec_d = rw * rec_tout_s[raw_id];
                        const float r_div = (has_pg && temperature > 0.0f && temperature < 1e30f)
                            ? (1.0f / fmaxf(temperature, 0.5f)) : 1.0f;
                        sc = fmaf(rec_d, r_div, sc);
                    }
                    if (p == 0 && srow) {
                        const int wi = raw_id >> 5;
                        const uint32_t bit = 1u << (raw_id & 31);
                        if (wi >= schema_nw || (srow[wi] & bit) == 0u) sc = -3.402823466e+38f;
                    } else if (any_pen) {
                        int cnt = has_cnts ? cand_cnts[cbase + k] : 0;
                        for (int prev_p = 0; prev_p < p; ++prev_p) {
                            if (sh_chosen[prev_p] == (uint32_t)raw_id) ++cnt;
                        }
                        if (cnt > 0) {
                            if (has_rep) sc = (sc > 0.0f) ? (sc / rep_pen) : (sc * rep_pen);
                            if (has_fp) sc -= freq_pen * (float)cnt;
                            if (has_pp) sc -= pres_pen;
                        }
                    }
                    sh_sc[k] = sc;
                    sh_id[k] = raw_id;
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            // Sort valid candidates [0..k_cap) descending by (score, -id) in registers/smem
            for (int i = 0; i < k_cap; ++i) {
                int best = i;
                for (int j = i + 1; j < k_cap; ++j) {
                    const float vj = sh_sc[j], vb = sh_sc[best];
                    const int ij = sh_id[j], ib = sh_id[best];
                    if (ij >= 0 && (ib < 0 || vj > vb || (vj == vb && ij < ib))) {
                        best = j;
                    }
                }
                if (best != i) {
                    const float ts = sh_sc[i]; sh_sc[i] = sh_sc[best]; sh_sc[best] = ts;
                    const int ti = sh_id[i]; sh_id[i] = sh_id[best]; sh_id[best] = ti;
                }
            }

            int n_cand = 0;
            while (n_cand < k_cap && sh_id[n_cand] >= 0 && sh_sc[n_cand] > -1e37f && isfinite(sh_sc[n_cand])) {
                ++n_cand;
            }
            if (n_cand == 0) {
                const uint32_t fb = sh_prev;
                out_cands[cbase + 0] = fb;
                out_q[cbase + 0] = 1.0f;
                out_q_len[row_idx] = 1;
                out_toks[row_idx] = fb;
                if (p < 16) sh_chosen[p] = fb;
            } else if (temperature <= 0.0f) {
                const uint32_t win = (uint32_t)sh_id[0];
                out_cands[cbase + 0] = win;
                out_q[cbase + 0] = 1.0f;
                out_q_len[row_idx] = 1;
                out_toks[row_idx] = win;
                sh_prev = win;
                if (p < 16) sh_chosen[p] = win;
            } else {
                if (samp_top_k > 0 && samp_top_k < n_cand) n_cand = samp_top_k;
                const float inv_t = has_pg ? 1.0f : (1.0f / fmaxf(temperature, 1e-5f));
                const float max_l = sh_sc[0];
                float sum = 0.0f;
                for (int j = 0; j < n_cand; ++j) {
                    const float e = expf((sh_sc[j] - max_l) * inv_t);
                    sh_q[j] = isfinite(e) ? e : 0.0f;
                    sum += sh_q[j];
                }
                int keep = n_cand;
                if (sum <= 0.0f || !isfinite(sum)) {
                    keep = 1;
                    sh_q[0] = 1.0f;
                } else {
                    const float inv_s = 1.0f / sum;
                    for (int j = 0; j < n_cand; ++j) sh_q[j] *= inv_s;
                    if (min_p > 0.0f && min_p < 1.0f) {
                        const float thresh = sh_q[0] * min_p;
                        int mk = 0;
                        for (int j = 0; j < keep; ++j) {
                            if (sh_q[j] >= thresh) mk = j + 1; else break;
                        }
                        keep = (mk > 0) ? mk : 1;
                    }
                    if (top_p > 0.0f && top_p < 1.0f) {
                        float cum = 0.0f;
                        int pk = 0;
                        for (int j = 0; j < keep; ++j) {
                            cum += sh_q[j];
                            pk = j + 1;
                            if (cum >= top_p) break;
                        }
                        keep = (pk > 0) ? pk : 1;
                    }
                    float norm = 0.0f;
                    for (int j = 0; j < keep; ++j) norm += sh_q[j];
                    if (norm <= 0.0f || !isfinite(norm)) {
                        keep = 1;
                        sh_q[0] = 1.0f;
                    } else {
                        const float inv_n = 1.0f / norm;
                        for (int j = 0; j < keep; ++j) sh_q[j] *= inv_n;
                    }
                }

                const unsigned long long h = nc_df2_splitmix64(
                    seed ^ ((unsigned long long)(p0 + p) * 0xD1B54A32D192ED03ULL) ^ 0xDF205E1EC70FULL);
                const float ru = (float)(h >> 40) * (1.0f / 16777216.0f);
                float cum = 0.0f;
                int chosen_k = 0;
                for (int j = 0; j < keep; ++j) {
                    chosen_k = j;
                    cum += sh_q[j];
                    if (cum >= ru) break;
                }
                for (int j = 0; j < keep; ++j) {
                    out_cands[cbase + j] = (uint32_t)sh_id[j];
                    out_q[cbase + j] = sh_q[j];
                }
                out_q_len[row_idx] = keep;
                const uint32_t win = (uint32_t)sh_id[chosen_k];
                out_toks[row_idx] = win;
                sh_prev = win;
                if (p < 16) sh_chosen[p] = win;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float nc_df2_ctree_u01(unsigned int x) {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    const float u = ((float)(x >> 8) + 0.5f) * (1.0f / 16777216.0f);
    return fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
}

// Single-pass Conditional Beam-Search Tree Builder (`N_tot <= 32`, `top_k_sel <= 64`, `rank <= 512`).
// Reuses Stage-A Pass-1 shortlist (`cand_ids`, `base_vals`, `hp`) with ZERO second drafter pass!
// Supports BOTH UBTree (`unary_scale`, `trans_scale`, `top_k=32`) & standard DFlash2 (`top_k=16`),
// full OpenAI sampling (`T=0` Lemma-2 Top-N BFS tree & `T>0` Plackett-Luce without-replacement),
// `p==0` JSON schema mask, and per-ancestor path penalties (`cand_cnts` + tree ancestor counts).
// grid: (1, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256, 1) void nemochonk_df2_ctree_build(
        const int* __restrict__ cand_ids,                 // [L * 64]
        const float* __restrict__ base_vals,              // [L * 64]
        const int* __restrict__ cand_cnts,                // [L * 64]
        const float* __restrict__ hp,                     // [L * rank]
        const __nv_bfloat16* __restrict__ pred_cb,        // [vocab * rank]
        const __nv_bfloat16* __restrict__ succ_cb,        // [vocab * rank]
        const uint32_t* __restrict__ d_blk_ids,           // anchor at [0]
        const uint32_t* __restrict__ d_meta,              // [16] from Stage-A
        const uint32_t* __restrict__ schema_row0,         // nullable
        int schema_nw,
        const float* __restrict__ unary_scale,            // nullable [L]
        const float* __restrict__ trans_scale,            // nullable [L]
        uint32_t* __restrict__ out_tok,                   // [N_tot] u32
        int* __restrict__ out_par,                        // [N_tot] i32
        uint32_t* __restrict__ out_anc,                   // [N_tot] u32 ancestor bitmasks
        uint32_t* __restrict__ out_cands,                 // [L * k_cap] u32 compact shortlist
        float* __restrict__ out_q_prob,                   // [N_tot * k_cap] f32 normalized q_u
        int* __restrict__ out_meta,                       // [8] i32: [n_act, max_dep, f32(exp_tau), B, save_mask]
        int rank, int top_k_sel, int vocab_size, int L_in, int B_in, int N_in,
        const __nv_bfloat16* __restrict__ pair_gh,
        const __nv_bfloat16* __restrict__ pair_gp,
        const __nv_bfloat16* __restrict__ pair_go,
        const float* __restrict__ lt_x_proj,              // nullable [L, mlp_h]
        const float* __restrict__ lt_x_stats,             // nullable [L, 2] (sum, sumsq)
        const float* __restrict__ lt_w1p_w,               // nullable [mlp_h, rank]
        const float* __restrict__ lt_base_b,              // nullable [mlp_h]
        const float* __restrict__ lt_mu_slope,            // nullable [mlp_h]
        const float* __restrict__ lt_fc2_w,               // nullable [rank, mlp_h]
        const float* __restrict__ lt_fc2_b,               // nullable [rank]
        const float* __restrict__ lt_none_w,              // nullable [mlp_h]
        const float* __restrict__ lt_scales,              // nullable [1 + 2*L]: [none_b, ua[0..L], tb[0..L]]
        int lt_mlp_h, int lt_in_dim,
        const uint64_t* __restrict__ rec_ptrs,
        uint32_t rec_flags) {
    NC_PDL_ENTRY();
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int K = min(64, max(1, top_k_sel));
    const int L = min(15, max(1, L_in));
    const int B = min(8, max(1, B_in));
    const int N_tot = min(32, max(2, N_in));
    const int eff_rank = min(512, max(1, rank));

    const uint32_t a0 = d_blk_ids[0];
    const int anchor = (a0 < (uint32_t)vocab_size) ? (int)a0 : 0;
    const float temp  = __uint_as_float(d_meta[2]);
    const float top_p = __uint_as_float(d_meta[3]);
    const float min_p = __uint_as_float(d_meta[4]);
    const int topk_in = (int)d_meta[5];
    const float rep_pen  = __uint_as_float(d_meta[6]);
    const float freq_pen = __uint_as_float(d_meta[7]);
    const float pres_pen = __uint_as_float(d_meta[8]);
    const uint32_t seed0 = d_meta[9] ^ (d_meta[10] * 0x9E3779B9u);
    const uint32_t flags = d_meta[11];

    const bool use_cand_sel = (flags & 1u) != 0u;
    const bool use_rec = ((rec_flags & 1u) != 0u) && (rec_ptrs != nullptr);
    const bool rec_add = (rec_flags & 2u) != 0u;
    const bool run_pair = use_cand_sel && (!use_rec || rec_add);
    const float* rec_gi = use_rec ? (const float*)(uintptr_t)rec_ptrs[0] : nullptr;
    const uint8_t* rec_tgi_q = use_rec ? (const uint8_t*)(uintptr_t)rec_ptrs[1] : nullptr;
    const float* rec_tgi_s = use_rec ? (const float*)(uintptr_t)rec_ptrs[2] : nullptr;
    const uint8_t* rec_tout_q = use_rec ? (const uint8_t*)(uintptr_t)rec_ptrs[3] : nullptr;
    const float* rec_tout_s = use_rec ? (const float*)(uintptr_t)rec_ptrs[4] : nullptr;
    const bool has_cnts = (flags & 2u) != 0u;
    const bool has_rep = (fabsf(rep_pen - 1.0f) > 1e-6f) && (rep_pen > 0.0f);
    const bool has_fp = fabsf(freq_pen) > 1e-6f;
    const bool has_pp = fabsf(pres_pen) > 1e-6f;
    const bool any_pen = has_rep || has_fp || has_pp;
    const bool is_sample = (temp >= 1e-6f);
    const bool has_pg = (pair_gh != nullptr && pair_gp != nullptr && pair_go != nullptr);
    const bool has_lt = (lt_x_proj != nullptr && lt_x_stats != nullptr && lt_w1p_w != nullptr
        && lt_base_b != nullptr && lt_mu_slope != nullptr && lt_fc2_w != nullptr
        && lt_fc2_b != nullptr && lt_none_w != nullptr && lt_scales != nullptr
        && lt_mlp_h > 0 && lt_mlp_h <= 512 && lt_in_dim > 0);
    const float u_t_div = (is_sample && (has_lt || has_pg)) ? (1.0f / fmaxf(temp, 0.5f)) : 1.0f;

    __shared__ float a_vec[512];
    __shared__ float sh_pcb[512];
    __shared__ float sh_tmp[512];
    __shared__ float sh_inv_sqrt_r;
    __shared__ float f_keep[8];
    __shared__ float sc_buf[64];
    __shared__ float q_buf[8][64];
    __shared__ int   pool_tok[256];
    __shared__ short pool_par[256];
    __shared__ unsigned char pool_dep[256];
    __shared__ float pool_cum[256];

    __shared__ int   step_tok[64];
    __shared__ short step_par[64];
    __shared__ float step_cum[64];

    __shared__ int   beam_tok[8];
    __shared__ short beam_id[8];
    __shared__ float beam_val[8];
    __shared__ float f_qtop4[8][4];
    __shared__ int   f_npos[8];
    __shared__ int   f_kalloc[8];
    __shared__ int   sh_ord[64];
    __shared__ float sh_pr[64];
    __shared__ int   sh_sel[32];
    __shared__ short sh_map[256];
    __shared__ int   sh_ctrl[4];
    __shared__ float sh_rec_beam[8][256];
    __shared__ float sh_rec_cand[8][256];
    __shared__ int   step_src[64];
    __shared__ int   beam_src[8];

    if (tid == 0) sh_inv_sqrt_r = rsqrtf((float)eff_rank);
    // Copy compact [L * K] candidate IDs into `out_cands` so `verify_ctree_exact` reads [depth * K + k]
    for (int i = tid; i < L * K; i += 256) {
        const int dd = i / K;
        const int kk = i - dd * K;
        out_cands[i] = (uint32_t)cand_ids[(size_t)dd * 64 + kk];
    }

    auto score_depth_parent = [&](int d, int prev_tok, int par_node, int beam_idx) {
        const int pt = (prev_tok >= 0 && prev_tok < vocab_size) ? prev_tok : 0;
        const size_t cbase = (size_t)d * 64;
        if (use_rec && beam_idx >= 0 && beam_idx < 8) {
            const float* gi_d = rec_gi + (size_t)d * 512u;
            const uint8_t* tgi_p = rec_tgi_q + (size_t)pt * 512u;
            const float sg = rec_tgi_s[(size_t)pt * 2u + 0u];
            const float si = rec_tgi_s[(size_t)pt * 2u + 1u];
            const float gv = gi_d[tid] + nc_df2_e4m3_to_f32(tgi_p[tid]) * sg;
            const float iv = gi_d[256 + tid] + nc_df2_e4m3_to_f32(tgi_p[256 + tid]) * si;
            const float lam = 1.0f / (1.0f + __expf(-gv));
            const float th = tanhf(iv);
            sh_rec_cand[beam_idx][tid] = fmaf(lam, sh_rec_beam[beam_idx][tid] - th, th);
            __syncthreads();
        }
        float lt_base_lse = 0.0f;
        float lt_none_lg = -1e20f;
        if (has_lt) {
            for (int r = tid; r < eff_rank; r += 256) {
                sh_pcb[r] = __bfloat162float(pred_cb[(size_t)pt * rank + r]);
            }
            if (tid == 0) {
                float p_s1 = 0.0f, p_s2 = 0.0f;
                for (int r = 0; r < eff_rank; ++r) {
                    const float pv = sh_pcb[r];
                    p_s1 += pv;
                    p_s2 = fmaf(pv, pv, p_s2);
                }
                const float tot_s1 = lt_x_stats[(size_t)d * 2] + p_s1;
                const float tot_s2 = lt_x_stats[(size_t)d * 2 + 1] + p_s2;
                const float mu = tot_s1 / (float)lt_in_dim;
                const float var = fmaxf(tot_s2 / (float)lt_in_dim - mu * mu, 0.0f);
                sh_tmp[511] = rsqrtf(var + 1e-5f);
                sc_buf[63] = mu;
                // Compute base_lse across valid candidates for exact unary_lp calibration vs none_logit
                float mx_b = -1e30f;
                for (int k = 0; k < K; ++k) {
                    const int rid = cand_ids[cbase + k];
                    const float bv = base_vals[cbase + k];
                    if (rid >= 0 && rid < vocab_size && isfinite(bv) && bv > -1e29f) {
                        const float sv = bv * u_t_div;
                        if (sv > mx_b) mx_b = sv;
                    }
                }
                float se = 0.0f;
                for (int k = 0; k < K; ++k) {
                    const int rid = cand_ids[cbase + k];
                    const float bv = base_vals[cbase + k];
                    if (rid >= 0 && rid < vocab_size && isfinite(bv) && bv > -1e29f) {
                        se += __expf(bv * u_t_div - mx_b);
                    }
                }
                q_buf[7][63] = mx_b + __logf(fmaxf(se, 1e-30f));
            }
            __syncthreads();
            const float inv_s = sh_tmp[511];
            const float mu_tot = sc_buf[63];
            lt_base_lse = q_buf[7][63];
            const float* xp = lt_x_proj + (size_t)d * lt_mlp_h;
            for (int h = tid; h < lt_mlp_h; h += 256) {
                const float* wr = lt_w1p_w + (size_t)h * eff_rank;
                float dp = 0.0f;
                for (int r = 0; r < eff_rank; ++r) dp = fmaf(sh_pcb[r], wr[r], dp);
                const float pre = fmaf(inv_s, xp[h] + dp - mu_tot * lt_mu_slope[h], lt_base_b[h]);
                sh_tmp[h] = pre / (1.0f + __expf(-pre));
            }
            __syncthreads();
            for (int r = tid; r < eff_rank; r += 256) {
                const float* f2r = lt_fc2_w + (size_t)r * lt_mlp_h;
                float qv = lt_fc2_b[r];
                for (int h = 0; h < lt_mlp_h; ++h) qv = fmaf(sh_tmp[h], f2r[h], qv);
                a_vec[r] = qv;
            }
            if (tid == 0) {
                float nv = lt_scales[0];
                for (int h = 0; h < lt_mlp_h; ++h) nv = fmaf(sh_tmp[h], lt_none_w[h], nv);
                sc_buf[62] = nv;
            }
            __syncthreads();
            lt_none_lg = sc_buf[62];
        } else if (run_pair) {
            const __nv_bfloat16* pr = pred_cb + (size_t)pt * rank;
            const __nv_bfloat16* gh_r = pair_gh ? (pair_gh + (size_t)d * rank) : nullptr;
            if (has_pg) {
                nc_df2_compute_pair_q(pr, hp + (size_t)d * rank, gh_r, pair_gp, pair_go, a_vec, sh_pcb, sh_tmp, eff_rank, tid);
            } else {
                for (int r = tid; r < eff_rank; r += 256) {
                    const float av = __bfloat162float(pr[r]) * hp[(size_t)d * rank + r];
                    a_vec[r] = __bfloat162float(__float2bfloat16_rn(av));
                }
                __syncthreads();
            }
        }
        const float us = has_lt ? lt_scales[1 + d] : (unary_scale ? unary_scale[d] : 1.0f);
        const float ts = has_lt ? (lt_scales[1 + L + d] * sh_inv_sqrt_r) : (trans_scale ? trans_scale[d] : 1.0f);

        for (int k = warp; k < K; k += 8) {
            const int raw_id = cand_ids[cbase + k];
            const float bv = base_vals[cbase + k];
            const bool valid = (raw_id >= 0 && raw_id < vocab_size && isfinite(bv) && bv > -1e29f);
            float acc = 0.0f;
            if (valid && (run_pair || has_lt)) {
                const __nv_bfloat16* srow = succ_cb + (size_t)raw_id * rank;
                for (int r = lane; r < eff_rank; r += 32) {
                    acc = fmaf(a_vec[r], __bfloat162float(srow[r]), acc);
                }
                acc = nc_warp_sum(acc);
            }
            float rec_d = 0.0f;
            if (valid && use_rec && beam_idx >= 0 && beam_idx < 8) {
                const uint8_t* tor = rec_tout_q + (size_t)raw_id * 256u;
                float rdot = 0.0f;
                #pragma unroll 8
                for (int r = lane; r < 256; r += 32) {
                    rdot = fmaf(sh_rec_cand[beam_idx][r], nc_df2_e4m3_to_f32(tor[r]), rdot);
                }
                rdot = nc_warp_sum(rdot);
                if (lane == 0) rec_d = rdot * rec_tout_s[raw_id];
            }
            if (lane == 0) {
                if (!valid) {
                    sc_buf[k] = -3.402823466e+38f;
                } else {
                    float sc;
                    if (has_lt) {
                        const float ulp = bv * u_t_div - lt_base_lse;
                        sc = fmaf(ts, acc, us * ulp);
                    } else if (run_pair) {
                        sc = fmaf(ts, acc, us * bv * u_t_div);
                    } else {
                        sc = (is_sample && has_pg) ? (bv * u_t_div) : bv;
                    }
                    if (use_rec) {
                        const float r_div = (is_sample && (has_lt || has_pg)) ? u_t_div : 1.0f;
                        sc = fmaf(rec_d, r_div, sc);
                    }
                    if (d == 0 && schema_row0 && schema_nw > 0) {
                        const int wi = raw_id >> 5;
                        const uint32_t bit = 1u << (raw_id & 31);
                        if (wi >= schema_nw || (schema_row0[wi] & bit) == 0u) {
                            sc = -3.402823466e+38f;
                        }
                    } else if (any_pen && sc > -1e29f) {
                        int cnt = has_cnts ? cand_cnts[cbase + k] : 0;
                        // Walk ancestor tokens along this branch (<= 15 hops)
                        int cur_p = par_node;
                        if (is_sample) {
                            while (cur_p > 0) {
                                if ((int)out_tok[cur_p] == raw_id) ++cnt;
                                cur_p = out_par[cur_p];
                            }
                        } else {
                            while (cur_p >= 0) {
                                if (pool_tok[cur_p] == raw_id) ++cnt;
                                cur_p = (int)pool_par[cur_p];
                            }
                        }
                        if (cnt > 0) {
                            if (has_rep) sc = (sc > 0.0f) ? (sc / rep_pen) : (sc * rep_pen);
                            if (has_fp) sc -= freq_pen * (float)cnt;
                            if (has_pp) sc -= pres_pen;
                        }
                    }
                    sc_buf[k] = sc;
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            float keep_val = 1.0f;
            if (has_lt) {
                float mx = lt_none_lg;
                for (int k = 0; k < K; ++k) if (sc_buf[k] > mx) mx = sc_buf[k];
                float se_c = 0.0f;
                for (int k = 0; k < K; ++k) {
                    if (sc_buf[k] > -1e29f) se_c += __expf(sc_buf[k] - mx);
                }
                const float se_n = __expf(lt_none_lg - mx);
                keep_val = se_c / fmaxf(se_c + se_n, 1e-30f);
            }
            if (beam_idx >= 0 && beam_idx < 8) f_keep[beam_idx] = keep_val;
        }
        __syncthreads();
    };

    if (tid == 0) {
        out_tok[0] = (uint32_t)anchor;
        out_par[0] = -1;
        beam_tok[0] = anchor;
        beam_id[0] = is_sample ? (short)0 : (short)-1;
        beam_val[0] = is_sample ? 1.0f : 0.0f;
        sh_ctrl[0] = 1;
        sh_ctrl[1] = is_sample ? 1 : 0;
        sh_ctrl[2] = 0;
        sh_ctrl[3] = 0;
    }
    if (use_rec) {
        sh_rec_beam[0][tid] = 0.0f;
    }
    __syncthreads();

    if (!is_sample) {
        const int E_per_beam = (B < K) ? B : K;
        for (int d = 0; d < L; ++d) {
            const int b_cur = sh_ctrl[0];
            if (b_cur <= 0) break;
            if (tid == 0) sh_ctrl[3] = 0;
            __syncthreads();

            for (int e = 0; e < b_cur; ++e) {
                score_depth_parent(d, beam_tok[e], (int)beam_id[e], e);
                if (tid == 0) {
                    float mx = sc_buf[0];
                    for (int k = 1; k < K; ++k) if (sc_buf[k] > mx) mx = sc_buf[k];
                    float sum = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        const float v = sc_buf[k];
                        if (v > -1e29f) sum += __expf(v - mx);
                    }
                    const float lse = mx + __logf(fmaxf(sum, 1e-30f));

                    for (int k = 0; k < K; ++k) sh_ord[k] = k;
                    const float base_cum = beam_val[e];
                    const short par_p = beam_id[e];
                    int ns = sh_ctrl[3];
                    for (int c = 0; c < E_per_beam; ++c) {
                        int best_i = c;
                        float best_v = sc_buf[sh_ord[c]];
                        for (int j = c + 1; j < K; ++j) {
                            const float vj = sc_buf[sh_ord[j]];
                            if (vj > best_v) { best_v = vj; best_i = j; }
                        }
                        const int idx = sh_ord[best_i];
                        sh_ord[best_i] = sh_ord[c];
                        sh_ord[c] = idx;
                        if (best_v > -1e29f && cand_ids[(size_t)d * 64 + idx] >= 0 && ns < 64) {
                            const float lq = fminf(best_v - lse, 0.0f);
                            step_tok[ns] = cand_ids[(size_t)d * 64 + idx];
                            step_par[ns] = par_p;
                            step_cum[ns] = base_cum + lq;
                            step_src[ns] = e;
                            ns++;
                        }
                    }
                    sh_ctrl[3] = ns;
                }
                __syncthreads();
            }

            if (tid == 0) {
                const int ns = sh_ctrl[3];
                for (int i = 0; i < ns; ++i) sh_ord[i] = i;
                const int keep_pool = (ns < 16) ? ns : 16;
                for (int i = 0; i < keep_pool; ++i) {
                    int bi = i;
                    float bv = step_cum[sh_ord[i]];
                    for (int j = i + 1; j < ns; ++j) {
                        const float vj = step_cum[sh_ord[j]];
                        if (vj > bv) { bv = vj; bi = j; }
                    }
                    const int tmp = sh_ord[bi]; sh_ord[bi] = sh_ord[i]; sh_ord[i] = tmp;
                }
                int pn = sh_ctrl[1];
                const int b_next = (keep_pool < B) ? keep_pool : B;
                for (int i = 0; i < keep_pool && pn < 256; ++i) {
                    const int si = sh_ord[i];
                    pool_tok[pn] = step_tok[si];
                    pool_par[pn] = step_par[si];
                    pool_dep[pn] = (unsigned char)(d + 1);
                    pool_cum[pn] = step_cum[si];
                    if (i < b_next) {
                        beam_tok[i] = step_tok[si];
                        beam_id[i]  = (short)pn;
                        beam_val[i] = step_cum[si];
                        beam_src[i] = step_src[si];
                    }
                    pn++;
                }
                sh_ctrl[0] = b_next;
                sh_ctrl[1] = pn;
            }
            __syncthreads();
            if (use_rec) {
                const int bn = sh_ctrl[0];
                for (int bi = 0; bi < bn; ++bi) {
                    sh_rec_beam[bi][tid] = sh_rec_cand[beam_src[bi]][tid];
                }
                __syncthreads();
            }
        }

        if (tid == 0) {
            const int pn = sh_ctrl[1];
            const int n_draft = ((N_tot - 1) < pn) ? (N_tot - 1) : pn;
            for (int i = 0; i < pn; ++i) sh_map[i] = -1;
            for (int c = 0; c < n_draft; ++c) {
                int best = -1;
                float best_v = -1e30f;
                int best_d = 999;
                for (int i = 0; i < pn; ++i) {
                    if (sh_map[i] != -1) continue;
                    const float v = pool_cum[i];
                    const int dep = (int)pool_dep[i];
                    if (best < 0 || v > best_v + 1e-7f || (fabsf(v - best_v) <= 1e-7f && dep < best_d)) {
                        best = i; best_v = v; best_d = dep;
                    }
                }
                if (best < 0) break;
                sh_map[best] = 1;
                sh_sel[c] = best;
            }
            for (int i = 0; i < n_draft; ++i) {
                for (int j = i + 1; j < n_draft; ++j) {
                    const int a = sh_sel[i], b = sh_sel[j];
                    const bool swap_ab =
                        (pool_dep[b] < pool_dep[a]) ||
                        (pool_dep[b] == pool_dep[a] && pool_par[b] < pool_par[a]) ||
                        (pool_dep[b] == pool_dep[a] && pool_par[b] == pool_par[a] && pool_cum[b] > pool_cum[a]);
                    if (swap_ab) { sh_sel[i] = b; sh_sel[j] = a; }
                }
            }
            for (int i = 0; i < pn; ++i) sh_map[i] = -1;
            int max_dep = 0;
            float exp_tau = 1.0f;
            for (int c = 0; c < n_draft; ++c) {
                const int pi = sh_sel[c];
                const int nid = c + 1;
                sh_map[pi] = (short)nid;
                const short pp = pool_par[pi];
                const int new_par = (pp < 0) ? 0 : (int)sh_map[pp];
                out_tok[nid] = (uint32_t)pool_tok[pi];
                out_par[nid] = (new_par >= 0 && new_par < nid) ? new_par : 0;
                const int dep = (int)pool_dep[pi];
                if (dep > max_dep) max_dep = dep;
                exp_tau += __expf(pool_cum[pi]);
            }
            const int n_act = 1 + n_draft;
            unsigned int save_mask = 0u;
            out_anc[0] = 1u;
            for (int c = 1; c < n_act; ++c) {
                const int p = out_par[c];
                out_anc[c] = (c < 32 ? (1u << c) : 0u) | ((p >= 0) ? out_anc[p] : 0u);
                if (p >= 0 && p < 32 && c != p + 1) save_mask |= (1u << p);
            }
            out_meta[0] = n_act;
            out_meta[1] = max_dep;
            out_meta[2] = (int)__float_as_uint(exp_tau);
            out_meta[3] = B;
            out_meta[4] = (int)save_mask;
        }
        return;
    }

    const float c_inv_t = (has_lt || has_pg) ? 1.0f : (1.0f / temp);
    const int eff_tk = (topk_in > 0 && topk_in < K) ? topk_in : K;
    const float eff_tp = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;

    for (int d = 0; d < L; ++d) {
        const int f_cnt = sh_ctrl[0];
        const int n_nodes = sh_ctrl[1];
        if (f_cnt <= 0 || n_nodes >= N_tot) break;

        for (int e = 0; e < f_cnt; ++e) {
            score_depth_parent(d, beam_tok[e], (int)beam_id[e], e);
            if (tid == 0) {
                for (int k = 0; k < K; ++k) sh_ord[k] = k;
                int n_val = 0;
                for (int i = 0; i < K; ++i) {
                    if (sc_buf[i] > -1e29f && cand_ids[(size_t)d * 64 + i] >= 0) n_val++;
                }
                const int tk_lim = min(eff_tk, max(1, n_val));
                for (int i = 0; i < tk_lim; ++i) {
                    int bi = i;
                    float bv = sc_buf[sh_ord[i]];
                    for (int j = i + 1; j < K; ++j) {
                        const float vj = sc_buf[sh_ord[j]];
                        if (vj > bv) { bv = vj; bi = j; }
                    }
                    const int tmp = sh_ord[bi]; sh_ord[bi] = sh_ord[i]; sh_ord[i] = tmp;
                }
                const float mx = sc_buf[sh_ord[0]] * c_inv_t;
                float sum = 0.0f;
                int n_min = 0;
                for (int i = 0; i < tk_lim; ++i) {
                    const float scv = sc_buf[sh_ord[i]];
                    if (scv <= -1e29f || cand_ids[(size_t)d * 64 + sh_ord[i]] < 0) break;
                    const float p = __expf(scv * c_inv_t - mx);
                    if (i > 0 && min_p > 0.0f && p < min_p) break;
                    sh_pr[i] = p;
                    sum += p;
                    n_min = i + 1;
                }
                if (n_min < 1) { sh_pr[0] = 1.0f; sum = 1.0f; n_min = 1; }
                float cum = 0.0f;
                int nc = n_min - 1;
                for (int i = 0; i < n_min; ++i) {
                    cum += sh_pr[i];
                    if (eff_tp < 1.0f && cum >= eff_tp * sum) { nc = i; break; }
                }
                const float inv_c = 1.0f / fmaxf(cum, 1e-30f);
                const float br_k = has_lt ? fmaxf(f_keep[e], 0.70f) : 1.0f;
                for (int k = 0; k < K; ++k) q_buf[e][k] = 0.0f;
                for (int i = 0; i <= nc; ++i) {
                    const float pn = sh_pr[i] * inv_c;
                    q_buf[e][sh_ord[i]] = pn;
                    if (i < 4) f_qtop4[e][i] = pn * br_k;
                }
                for (int i = nc + 1; i < 4; ++i) f_qtop4[e][i] = 0.0f;
                f_npos[e] = nc + 1;
            }
            __syncthreads();
            if (tid < K) {
                const int u = (int)beam_id[e];
                out_q_prob[(size_t)u * K + tid] = q_buf[e][tid];
            }
            __syncthreads();
        }

        if (tid == 0) {
            const int rem_total = N_tot - n_nodes;
            const int rem_depths = L - d;
            for (int e = 0; e < f_cnt; ++e) f_kalloc[e] = 0;
            int used = 0;
            if (rem_total > 0 && f_npos[0] > 0) {
                f_kalloc[0] = 1;
                used = 1;
            }
            const int max_step = (rem_depths == 1) ? rem_total : ((B < rem_total) ? B : rem_total);
            const float top0_pn = (f_keep[0] > 1e-6f && has_lt)
                ? (f_qtop4[0][0] / fmaxf(f_keep[0], 0.70f))
                : f_qtop4[0][0];
            const float p_step = fminf(fmaxf(top0_pn, 0.45f), 0.92f);

            while (used < max_step) {
                int best_e = -1;
                float best_g = -1.0f;
                for (int e = 0; e < f_cnt; ++e) {
                    const int c = f_kalloc[e];
                    const int cap_e = (f_npos[e] < 4) ? f_npos[e] : 4;
                    if (c >= cap_e) continue;
                    const float g = beam_val[e] * f_qtop4[e][c];
                    if (g > best_g) { best_g = g; best_e = e; }
                }
                if (best_e < 0) break;
                const int rem_after = rem_total - (used + 1);
                const bool must_fill = rem_after >= (rem_depths - 1) * B;
                float tail_val = 0.0f;
                if (rem_depths > 1 && rem_after < (rem_depths - 1)) {
                    tail_val = beam_val[0] * __powf(p_step, (float)(rem_after + 1));
                }
                if (!must_fill && best_g < fmaxf(tail_val, 0.04f)) break;
                f_kalloc[best_e]++;
                used++;
            }

            int cur_n = n_nodes;
            int n_em = 0;
            for (int e = 0; e < f_cnt; ++e) {
                const int ka = f_kalloc[e];
                if (ka <= 0) continue;
                const int u = (int)beam_id[e];
                const unsigned int base_rng = seed0 ^ ((unsigned int)d * 0x9E3779B9u) ^ ((unsigned int)u * 0x85EBCA6Bu);
                int n_cand = 0;
                for (int k = 0; k < K; ++k) {
                    const float qk = q_buf[e][k];
                    if (qk <= 0.0f) continue;
                    const float u01 = nc_df2_ctree_u01(base_rng ^ ((unsigned int)k * 0xC2B2AE35u));
                    sh_ord[n_cand] = k;
                    sh_pr[n_cand]  = __logf(qk) - __logf(-__logf(u01));
                    n_cand++;
                }
                const int take = (ka < n_cand) ? ka : n_cand;
                for (int c = 0; c < take && cur_n < N_tot; ++c) {
                    int bi = c;
                    float bv = sh_pr[c];
                    for (int j = c + 1; j < n_cand; ++j) {
                        if (sh_pr[j] > bv) { bv = sh_pr[j]; bi = j; }
                    }
                    const int k_win = sh_ord[bi];
                    sh_ord[bi] = sh_ord[c]; sh_ord[c] = k_win;
                    const float g_tmp = sh_pr[bi]; sh_pr[bi] = sh_pr[c]; sh_pr[c] = g_tmp;

                    const int nid = cur_n++;
                    const int wtok = cand_ids[(size_t)d * 64 + k_win];
                    out_tok[nid] = (uint32_t)wtok;
                    out_par[nid] = u;
                    step_tok[n_em] = wtok;
                    step_par[n_em] = (short)nid;
                    step_cum[n_em] = beam_val[e] * q_buf[e][k_win];
                    step_src[n_em] = e;
                    n_em++;
                }
            }
            if (n_em > 0) sh_ctrl[2] = d + 1;
            for (int i = 0; i < n_em; ++i) sh_ord[i] = i;
            const int f_next = (n_em < B) ? n_em : B;
            for (int i = 0; i < f_next; ++i) {
                int bi = i;
                float bv = step_cum[sh_ord[i]];
                for (int j = i + 1; j < n_em; ++j) {
                    if (step_cum[sh_ord[j]] > bv) { bv = step_cum[sh_ord[j]]; bi = j; }
                }
                const int tmp = sh_ord[bi]; sh_ord[bi] = sh_ord[i]; sh_ord[i] = tmp;
                beam_tok[i] = step_tok[tmp];
                beam_id[i]  = step_par[tmp];
                beam_val[i] = step_cum[tmp];
                beam_src[i] = step_src[tmp];
            }
            sh_ctrl[0] = f_next;
            sh_ctrl[1] = cur_n;
        }
        __syncthreads();
        if (use_rec) {
            const int bn = sh_ctrl[0];
            for (int bi = 0; bi < bn; ++bi) {
                sh_rec_beam[bi][tid] = sh_rec_cand[beam_src[bi]][tid];
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        const int n_act = sh_ctrl[1];
        unsigned int save_mask = 0u;
        out_anc[0] = 1u;
        for (int c = 1; c < n_act; ++c) {
            const int p = out_par[c];
            out_anc[c] = (c < 32 ? (1u << c) : 0u) | ((p >= 0) ? out_anc[p] : 0u);
            if (p >= 0 && p < 32 && c != p + 1) save_mask |= (1u << p);
        }
        out_meta[0] = n_act;
        out_meta[1] = sh_ctrl[2];
        out_meta[2] = (int)__float_as_uint((float)n_act);
        out_meta[3] = B;
        out_meta[4] = (int)save_mask;
    }
}

// Hazard-free in-place compaction of `taps_bf16[path_nodes[k]] -> taps_bf16[k]` (`row_elems` BF16 = uint16).
// Each thread owns one uint2 column across all `k = 1..n_accept-1` (`path_nodes[k] >= k` strictly increasing).
extern "C" __global__ __launch_bounds__(256) void nemochonk_df2_compact_taps(
        uint16_t* __restrict__ taps,
        const int* __restrict__ path_nodes,
        int n_accept, int row_elems) {
    NC_PDL_ENTRY();
    if (n_accept <= 1) return;
    const int c4 = blockIdx.x * 256 + threadIdx.x;
    const int n_u2 = row_elems >> 2;
    if (c4 < n_u2) {
        for (int k = 1; k < n_accept; ++k) {
            const int src = path_nodes[k];
            if (src != k) {
                const uint2 v = *reinterpret_cast<const uint2*>(taps + (size_t)src * row_elems + c4 * 4);
                *reinterpret_cast<uint2*>(taps + (size_t)k * row_elems + c4 * 4) = v;
            }
        }
    }
    const int tail0 = n_u2 * 4;
    if (blockIdx.x == 0 && threadIdx.x < (row_elems - tail0)) {
        const int c = tail0 + threadIdx.x;
        for (int k = 1; k < n_accept; ++k) {
            const int src = path_nodes[k];
            if (src != k) {
                taps[(size_t)k * row_elems + c] = taps[(size_t)src * row_elems + c];
            }
        }
    }
}

// =============================================================================
// 11. DWarp v2.5 Kernels:
//     - nc_df2_extract_nonlocal_dsa: ordered ballot filter on trunk sparse top-k
//     - nc_df2_v25_samp_mlp:         SampCond [4 -> 256 SiLU -> D]
//     - nc_df2_v25_gather_carry_emb: GPU top-k embedding blend for SoftCarry
//     - nc_df2_v25_slot_cond:        slot_pos_embed + SampCond + SoftCarry blend
//     - nc_df2_v25_dsa_global:       Layer-2 sparse global cross-attention
//     - nc_df2_v25_scaled_add:       u_attn += tanh(gate) * dsa_o (bf16 or f32)
//     - nc_df2_v25_silu_bf16 / add:  elementwise helpers for delta_down/up & pair_gh
//     - nc_df2_v25_conf_eval:        confidence head [hp_out, top1, ent, margin, d/L]
//     - nc_df2_v25_lt_prep:          LiteTree context projection & LayerNorm stats
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void nc_df2_extract_nonlocal_dsa(
        const int* __restrict__ dsa_topk_idx,             // [M_rows, dsa_topk]
        const int* __restrict__ row_offsets,              // [n_lanes]
        const int* __restrict__ p0s,                      // [n_lanes]
        const uint64_t* __restrict__ lane_nl_ptrs,        // [n_lanes] -> int[k_g_max]
        int sliding_win, int dsa_topk, int k_g_max) {
    NC_PDL_ENTRY();
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    int* out = reinterpret_cast<int*>(lane_nl_ptrs[b]);
    if (!out) return;
    const int ro = row_offsets[b];
    const int p0 = p0s[b];
    for (int i = tid; i < k_g_max; i += 256) out[i] = -1;
    __syncthreads();
    if (ro < 0 || p0 <= sliding_win) return;

    if (tid < 32) {
        const int c_lo = p0 - (sliding_win - 1);
        const int* src = dsa_topk_idx + (size_t)ro * dsa_topk;
        int cnt = 0;
        const unsigned int pref = (tid == 0) ? 0u : ((1u << tid) - 1u);
        for (int base = 0; base < dsa_topk && cnt < k_g_max; base += 32) {
            const int j = base + tid;
            const int v = (j < dsa_topk) ? src[j] : -1;
            const bool keep = (v >= 0 && v < c_lo);
            const unsigned int mask = __ballot_sync(0xFFFFFFFFu, keep);
            if (keep) {
                const int off = cnt + __popc(mask & pref);
                if (off < k_g_max) out[off] = v;
            }
            cnt += __popc(mask);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_df2_v25_samp_mlp(
        const float* __restrict__ samp_vec,               // [n_lanes, 4]
        const float* __restrict__ fc1_w,                  // [256, 4]
        const float* __restrict__ fc1_b,                  // [256]
        const float* __restrict__ fc2_w,                  // [D, 256]
        const float* __restrict__ fc2_b,                  // [D]
        float* __restrict__ out,                          // [n_lanes, D]
        int n_lanes, int D) {
    NC_PDL_ENTRY();
    __shared__ float sh_h[256];
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (b >= n_lanes) return;
    const float* sv = samp_vec + (size_t)b * 4;
    const float* w1 = fc1_w + (size_t)tid * 4;
    const float pre = fmaf(sv[0], w1[0], fmaf(sv[1], w1[1], fmaf(sv[2], w1[2], fmaf(sv[3], w1[3], fc1_b[tid]))));
    sh_h[tid] = pre / (1.0f + __expf(-pre));
    __syncthreads();
    float* dst = out + (size_t)b * D;
    for (int d = tid; d < D; d += 256) {
        const float* w2 = fc2_w + (size_t)d * 256;
        float acc = fc2_b[d];
        #pragma unroll 8
        for (int k = 0; k < 256; ++k) acc = fmaf(sh_h[k], w2[k], acc);
        dst[d] = acc;
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_df2_v25_gather_carry_emb(
        const __nv_bfloat16* __restrict__ tok_emb,        // [V, D]
        const uint32_t* __restrict__ carry_toks,          // [m_mask, K_c]
        const float* __restrict__ carry_probs,            // [m_mask, K_c]
        const uint32_t* __restrict__ is_carry,            // [n_lanes]
        __nv_bfloat16* __restrict__ out_emb,              // [m_mask, D]
        int m_mask, int l_per, int D, int k_c, int vocab_size) {
    NC_PDL_ENTRY();
    const int row = (int)blockIdx.x;
    const int lane_b = row / l_per;
    if (row >= m_mask || !is_carry[lane_b]) return;
    const int n4 = D >> 2;
    const int c4 = (int)blockIdx.y * 256 + (int)threadIdx.x;
    if (c4 >= n4) return;
    const size_t tbase = (size_t)row * k_c;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int j = 0; j < k_c; ++j) {
        const float pj = carry_probs[tbase + j];
        if (pj <= 0.0f) continue;
        const uint32_t tk = carry_toks[tbase + j];
        if (tk >= (uint32_t)vocab_size) continue;
        const uint2 xu = *reinterpret_cast<const uint2*>(tok_emb + (size_t)tk * D + c4 * 4);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
        acc.x = fmaf(pj, f0.x, acc.x);
        acc.y = fmaf(pj, f0.y, acc.y);
        acc.z = fmaf(pj, f1.x, acc.z);
        acc.w = fmaf(pj, f1.y, acc.w);
    }
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(acc.x, acc.y);
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 out_u;
    out_u.x = *reinterpret_cast<const uint32_t*>(&p0);
    out_u.y = *reinterpret_cast<const uint32_t*>(&p1);
    *reinterpret_cast<uint2*>(out_emb + (size_t)row * D + c4 * 4) = out_u;
}

extern "C" __global__ __launch_bounds__(256) void nc_df2_v25_slot_cond(
        __nv_bfloat16* __restrict__ h_blk,                // [n_lanes, blk_len, D]
        const __nv_bfloat16* __restrict__ slot_pos,       // [L_max, D]
        const float* __restrict__ samp_out,               // nullable [n_lanes, D]
        const __nv_bfloat16* __restrict__ ce_out,         // nullable [m_mask, D]
        const float* __restrict__ edit_gate,              // nullable [D]
        const __nv_bfloat16* __restrict__ commit_emb,     // nullable [L_max, D]
        const uint32_t* __restrict__ is_carry,            // nullable [n_lanes]
        int n_lanes, int blk_len, int D) {
    NC_PDL_ENTRY();
    const int row = (int)blockIdx.x;
    const int l_per = blk_len - 1;
    const int m_mask = n_lanes * l_per;
    if (row >= m_mask) return;
    const int lane_b = row / l_per;
    const int s = row - lane_b * l_per;
    const int c4 = (int)blockIdx.y * 256 + (int)threadIdx.x;
    if (c4 >= (D >> 2)) return;
    const int d0 = c4 * 4;

    const size_t h_off = ((size_t)lane_b * blk_len + (size_t)(1 + s)) * D + d0;
    const uint2 hu = *reinterpret_cast<const uint2*>(h_blk + h_off);
    const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.x));
    const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.y));

    const uint2 su = *reinterpret_cast<const uint2*>(slot_pos + (size_t)s * D + d0);
    const float2 sp0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&su.x));
    const float2 sp1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&su.y));

    float a0 = h0.x + sp0.x, a1 = h0.y + sp0.y, a2 = h1.x + sp1.x, a3 = h1.y + sp1.y;
    if (samp_out) {
        const float4 sv = *reinterpret_cast<const float4*>(samp_out + (size_t)lane_b * D + d0);
        a0 += sv.x; a1 += sv.y; a2 += sv.z; a3 += sv.w;
    }
    if (ce_out && edit_gate && commit_emb && is_carry && is_carry[lane_b]) {
        const float4 eg = *reinterpret_cast<const float4*>(edit_gate + d0);
        const uint2 cu = *reinterpret_cast<const uint2*>(ce_out + (size_t)row * D + d0);
        const float2 c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cu.x));
        const float2 c1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cu.y));
        const uint2 mu = *reinterpret_cast<const uint2*>(commit_emb + (size_t)s * D + d0);
        const float2 m0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mu.x));
        const float2 m1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mu.y));
        a0 += (1.0f / (1.0f + __expf(-eg.x))) * c0.x + m0.x;
        a1 += (1.0f / (1.0f + __expf(-eg.y))) * c0.y + m0.y;
        a2 += (1.0f / (1.0f + __expf(-eg.z))) * c1.x + m1.x;
        a3 += (1.0f / (1.0f + __expf(-eg.w))) * c1.y + m1.y;
    }
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(a0, a1);
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(a2, a3);
    uint2 out_u;
    out_u.x = *reinterpret_cast<const uint32_t*>(&p0);
    out_u.y = *reinterpret_cast<const uint32_t*>(&p1);
    *reinterpret_cast<uint2*>(h_blk + h_off) = out_u;
}

extern "C" __global__ __launch_bounds__(32) void nc_df2_v25_dsa_global(
        const __nv_bfloat16* __restrict__ q_raw_bf16,     // [b_tot, nh, 128]
        const __nv_bfloat16* __restrict__ q_norm_w,       // [128]
        const float* __restrict__ inv_freq,               // [64]
        const uint64_t* __restrict__ d_kc_ptrs,           // [n_lanes]
        const uint64_t* __restrict__ d_vc_ptrs,           // [n_lanes]
        const uint64_t* __restrict__ d_nl_ptrs,           // [n_lanes] -> const int[k_g_max]
        const uint32_t* __restrict__ d_lane_p0,           // [n_lanes]
        __nv_bfloat16* __restrict__ o_g_bf16,             // [b_tot, nh, 128]
        int n_lanes, int blk_len, int nh, int nkv, int k_g_max, float eps, float scale) {
    NC_PDL_ENTRY();
    const int qh = (int)blockIdx.x;
    const int lane_b = (int)blockIdx.y;
    const int m = (int)blockIdx.z;
    const int lane = (int)threadIdx.x;
    if (qh >= nh || lane_b >= n_lanes || m >= blk_len) return;

    const int r = lane_b * blk_len + m;
    __nv_bfloat16* dst = o_g_bf16 + ((size_t)r * nh + qh) * 128;
    const int* nl_idx = reinterpret_cast<const int*>(d_nl_ptrs[lane_b]);
    if (!nl_idx || nl_idx[0] < 0) {
        dst[0 * 32 + lane] = __float2bfloat16(0.0f);
        dst[1 * 32 + lane] = __float2bfloat16(0.0f);
        dst[2 * 32 + lane] = __float2bfloat16(0.0f);
        dst[3 * 32 + lane] = __float2bfloat16(0.0f);
        return;
    }

    const __nv_bfloat16* qsrc = q_raw_bf16 + ((size_t)r * nh + qh) * 128;
    float q0 = __bfloat162float(qsrc[0 * 32 + lane]);
    float q1 = __bfloat162float(qsrc[1 * 32 + lane]);
    float q2 = __bfloat162float(qsrc[2 * 32 + lane]);
    float q3 = __bfloat162float(qsrc[3 * 32 + lane]);
    const float ss = fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)));
    const float inv = rsqrtf(nc_warp_sum(ss) * (1.0f / 128.0f) + eps);
    q0 = __bfloat162float(__float2bfloat16_rn(q0 * inv * __bfloat162float(q_norm_w[0 * 32 + lane])));
    q1 = __bfloat162float(__float2bfloat16_rn(q1 * inv * __bfloat162float(q_norm_w[1 * 32 + lane])));
    q2 = __bfloat162float(__float2bfloat16_rn(q2 * inv * __bfloat162float(q_norm_w[2 * 32 + lane])));
    q3 = __bfloat162float(__float2bfloat16_rn(q3 * inv * __bfloat162float(q_norm_w[3 * 32 + lane])));

    const int pos = (int)d_lane_p0[lane_b] + m;
    {
        const double prod0 = (double)pos * (double)inv_freq[0 * 32 + lane];
        const double t0 = nearbyint(prod0 * 0.15915494309189533577);
        const float ang0 = (float)(prod0 - t0 * 6.28318530717958647692);
        float s0, c0; __sincosf(ang0, &s0, &c0);
        const float x0 = q0, x2 = q2;
        q0 = __bfloat162float(__float2bfloat16_rn(x0 * c0 - x2 * s0));
        q2 = __bfloat162float(__float2bfloat16_rn(x2 * c0 + x0 * s0));
    }
    {
        const double prod1 = (double)pos * (double)inv_freq[1 * 32 + lane];
        const double t1 = nearbyint(prod1 * 0.15915494309189533577);
        const float ang1 = (float)(prod1 - t1 * 6.28318530717958647692);
        float s1, c1; __sincosf(ang1, &s1, &c1);
        const float x1 = q1, x3 = q3;
        q1 = __bfloat162float(__float2bfloat16_rn(x1 * c1 - x3 * s1));
        q3 = __bfloat162float(__float2bfloat16_rn(x3 * c1 + x1 * s1));
    }

    const int gqa = (nkv > 0) ? (nh / nkv) : 1;
    const int kvh = qh / max(1, gqa);
    const __nv_bfloat16* kc = reinterpret_cast<const __nv_bfloat16*>(d_kc_ptrs[lane_b]);
    const __nv_bfloat16* vc = reinterpret_cast<const __nv_bfloat16*>(d_vc_ptrs[lane_b]);
    const size_t kv_stride = (size_t)nkv * 128;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int j = 0; j < k_g_max; ++j) {
        const int idx = nl_idx[j];
        if (idx < 0) break;
        const size_t kv_off = (size_t)idx * kv_stride + (size_t)kvh * 128;
        const __nv_bfloat16* kr = kc + kv_off;
        const __nv_bfloat16* vr = vc + kv_off;
        const float k0 = __bfloat162float(kr[0 * 32 + lane]);
        const float k1 = __bfloat162float(kr[1 * 32 + lane]);
        const float k2 = __bfloat162float(kr[2 * 32 + lane]);
        const float k3 = __bfloat162float(kr[3 * 32 + lane]);
        const float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        const float sc = nc_warp_sum(dot) * scale;
        const float m_new = fmaxf(m_max, sc);
        const float alpha = (l_sum > 0.0f) ? __expf(m_max - m_new) : 0.0f;
        const float w = __expf(sc - m_new);
        l_sum = fmaf(l_sum, alpha, w);
        o0 = fmaf(o0, alpha, w * __bfloat162float(vr[0 * 32 + lane]));
        o1 = fmaf(o1, alpha, w * __bfloat162float(vr[1 * 32 + lane]));
        o2 = fmaf(o2, alpha, w * __bfloat162float(vr[2 * 32 + lane]));
        o3 = fmaf(o3, alpha, w * __bfloat162float(vr[3 * 32 + lane]));
        m_max = m_new;
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    dst[0 * 32 + lane] = __float2bfloat16_rn(o0 * inv_l);
    dst[1 * 32 + lane] = __float2bfloat16_rn(o1 * inv_l);
    dst[2 * 32 + lane] = __float2bfloat16_rn(o2 * inv_l);
    dst[3 * 32 + lane] = __float2bfloat16_rn(o3 * inv_l);
}

extern "C" __global__ __launch_bounds__(256) void nc_df2_v25_scaled_add(
        void* __restrict__ dst_ptr,
        const void* __restrict__ src_ptr,
        const float* __restrict__ gate_scalar,
        int n, int is_f32) {
    NC_PDL_ENTRY();
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i >= n) return;
    const float g = gate_scalar ? tanhf(*gate_scalar) : 1.0f;
    if (is_f32) {
        float* d = reinterpret_cast<float*>(dst_ptr);
        const float* s = reinterpret_cast<const float*>(src_ptr);
        d[i] = fmaf(g, s[i], d[i]);
    } else {
        __nv_bfloat16* d = reinterpret_cast<__nv_bfloat16*>(dst_ptr);
        const __nv_bfloat16* s = reinterpret_cast<const __nv_bfloat16*>(src_ptr);
        d[i] = __float2bfloat16_rn(fmaf(g, __bfloat162float(s[i]), __bfloat162float(d[i])));
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_df2_v25_silu_bf16(
        __nv_bfloat16* __restrict__ buf, int n) {
    NC_PDL_ENTRY();
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i >= n) return;
    const float x = __bfloat162float(buf[i]);
    buf[i] = __float2bfloat16_rn(x / (1.0f + __expf(-x)));
}

extern "C" __global__ __launch_bounds__(256) void nc_df2_v25_add_bf16(
        const __nv_bfloat16* __restrict__ a,
        const __nv_bfloat16* __restrict__ b,
        __nv_bfloat16* __restrict__ dst, int n) {
    NC_PDL_ENTRY();
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i >= n) return;
    dst[i] = __float2bfloat16_rn(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

extern "C" __global__ __launch_bounds__(256) void nc_df2_v25_conf_eval(
        const float* __restrict__ hp_out,                 // [M_mask, rank]
        const float* __restrict__ top_vals,               // [M_mask, 64]
        const float* __restrict__ fc1_w,                  // [64, rank + 4]
        const float* __restrict__ fc1_b,                  // [64]
        const float* __restrict__ fc2_w,                  // [64]
        const float* __restrict__ fc2_b,                  // [1]
        float* __restrict__ out_confs,                    // [M_mask]
        int m_mask, int l_per, int rank, int top_k_sel, int vocab_size) {
    NC_PDL_ENTRY();
    __shared__ float sh_s[4];
    __shared__ float sh_h[64];
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (row >= m_mask) return;
    const int k_cap = min(64, max(1, top_k_sel));

    if (tid == 0) {
        const float* tv = top_vals + (size_t)row * 64;
        float mx = -1e30f;
        for (int k = 0; k < k_cap; ++k) {
            if (isfinite(tv[k]) && tv[k] > mx) mx = tv[k];
        }
        float z = 0.0f;
        float p0 = 0.0f, p1 = 0.0f;
        for (int k = 0; k < k_cap; ++k) {
            if (!isfinite(tv[k]) || tv[k] <= -1e29f) continue;
            const float e = __expf(tv[k] - mx);
            z += e;
        }
        const float inv_z = (z > 0.0f) ? (1.0f / z) : 1.0f;
        float ent = 0.0f;
        for (int k = 0; k < k_cap; ++k) {
            if (!isfinite(tv[k]) || tv[k] <= -1e29f) continue;
            const float pk = __expf(tv[k] - mx) * inv_z;
            if (k == 0) p0 = pk;
            else if (k == 1) p1 = pk;
            if (pk > 1e-12f) ent -= pk * __logf(pk);
        }
        const float inv_lv = 1.0f / __logf((float)max(2, vocab_size));
        const int pos = row % max(1, l_per);
        sh_s[0] = p0;
        sh_s[1] = ent * inv_lv;
        sh_s[2] = p0 - p1;
        sh_s[3] = (float)pos / (float)max(1, l_per);
    }
    __syncthreads();

    if (tid < 64) {
        const float* hr = hp_out + (size_t)row * rank;
        const float* w1 = fc1_w + (size_t)tid * (rank + 4);
        float acc = fc1_b[tid];
        for (int r = 0; r < rank; ++r) acc = fmaf(hr[r], w1[r], acc);
        acc = fmaf(sh_s[0], w1[rank + 0], acc);
        acc = fmaf(sh_s[1], w1[rank + 1], acc);
        acc = fmaf(sh_s[2], w1[rank + 2], acc);
        acc = fmaf(sh_s[3], w1[rank + 3], acc);
        sh_h[tid] = acc / (1.0f + __expf(-acc));
    }
    __syncthreads();

    if (tid == 0) {
        float lg = fc2_b[0];
        for (int h = 0; h < 64; ++h) lg = fmaf(sh_h[h], fc2_w[h], lg);
        out_confs[row] = 1.0f / (1.0f + __expf(-lg));
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_df2_v25_lt_prep(
        const __nv_bfloat16* __restrict__ x_mask,         // [M_mask, D]
        const float* __restrict__ hp_out,                 // [M_mask, rank]
        const __nv_bfloat16* __restrict__ de_emb,         // [L, 64]
        const float* __restrict__ w1_xhd_f32,             // [mlp_h, rank + 64] (W1_hp_w | W1_de_w)
        float* __restrict__ x_proj,                       // [M_mask, mlp_h] (already holds x_mask @ W1_x_w)
        float* __restrict__ x_stats,                      // [M_mask, 2]
        int m_mask, int l_per, int D, int rank, int mlp_h) {
    NC_PDL_ENTRY();
    __shared__ float sh_s1[8];
    __shared__ float sh_s2[8];
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    if (row >= m_mask) return;
    const int d_pos = row % max(1, l_per);
    const __nv_bfloat16* xr = x_mask + (size_t)row * D;
    const float* hr = hp_out + (size_t)row * rank;
    const __nv_bfloat16* der = de_emb + (size_t)d_pos * 64;

    float s1 = 0.0f, s2 = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = __bfloat162float(xr[i]);
        s1 += v; s2 = fmaf(v, v, s2);
    }
    for (int i = tid; i < rank; i += 256) {
        const float v = hr[i];
        s1 += v; s2 = fmaf(v, v, s2);
    }
    if (tid < 64) {
        const float v = __bfloat162float(der[tid]);
        s1 += v; s2 = fmaf(v, v, s2);
    }
    s1 = nc_warp_sum(s1);
    s2 = nc_warp_sum(s2);
    if (lane == 0) { sh_s1[warp] = s1; sh_s2[warp] = s2; }
    __syncthreads();
    if (tid == 0) {
        float ts1 = 0.0f, ts2 = 0.0f;
        for (int w = 0; w < 8; ++w) { ts1 += sh_s1[w]; ts2 += sh_s2[w]; }
        x_stats[(size_t)row * 2] = ts1;
        x_stats[(size_t)row * 2 + 1] = ts2;
    }

    const int stride = rank + 64;
    float* xp = x_proj + (size_t)row * mlp_h;
    for (int h = tid; h < mlp_h; h += 256) {
        const float* wr = w1_xhd_f32 + (size_t)h * stride;
        float acc = xp[h];
        for (int r = 0; r < rank; ++r) acc = fmaf(hr[r], wr[r], acc);
        for (int k = 0; k < 64; ++k) acc = fmaf(__bfloat162float(der[k]), wr[rank + k], acc);
        xp[h] = acc;
    }
}

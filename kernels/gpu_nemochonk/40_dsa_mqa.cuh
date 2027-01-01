#pragma once
// =============================================================================
// kernels/gpu_nemochonk/40_dsa_mqa.cuh — DSA Sparse NoPE MQA Attention
// (`n_kv_heads = 1`, `head_dim = 256`, softmax scale = `1/16 = 0.0625`, `topk = 2048`):
//   - Multi-format KV write & decode supporting ALL 4 KV modes:
//       kv_mode == 0 : Upstream exact per-128 power-of-2 FP8 E4M3 (528 B/tok)
//       kv_mode == 1 : Exact BF16 (1024 B/tok; also used by MTP!)
//       kv_mode == 2 : Compact BF12 (792 B/tok)
//       kv_mode == 3 : Inline NVFP4 E2M1 + UE4M3 block-16 (288 B/tok; Guard 12!)
//   - FP8 Lightning Indexer (`k_fp8 [128B] + sk [4B] = 132 B/tok`), persistent
//     grid-stride score kernel for full-context CUDA graphs, causal top-2048 selection
//   - Split-K Flash-Decoding MQA attention + log-sum-exp combine across all 4 KV modes.
// =============================================================================

#define NC_KV_FP8   0
#define NC_KV_BF16  1
#define NC_KV_BF12  2
#define NC_KV_NVFP4 3

#define NC_KV_STRIDE_FP8   528
#define NC_KV_STRIDE_BF16  1024
#define NC_KV_STRIDE_BF12  800  // 2 * (384B + 16B hdr) = 800B (16B aligned)
#define NC_KV_STRIDE_NVFP4 296  // 2 * (128B e2m1 + 16B e4m3 + 4B gs) = 296B

__device__ __forceinline__ int nc_kv_stride(int kv_mode) {
    if (kv_mode == NC_KV_FP8)   return NC_KV_STRIDE_FP8;
    if (kv_mode == NC_KV_BF16)  return NC_KV_STRIDE_BF16;
    if (kv_mode == NC_KV_BF12)  return NC_KV_STRIDE_BF12;
    return NC_KV_STRIDE_NVFP4;
}

__device__ __forceinline__ float nc_e2m1_decode(uint8_t nibble) {
    uint32_t h2;
    const uint16_t packed = (uint16_t)(nibble & 0xFu);
    asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }"
        : "=r"(h2) : "h"(packed));
    return __half2float(*reinterpret_cast<const __half*>(&h2));
}

// ST-PTX-029: Hardware-native Blackwell `cvt.rn.satfinite.e2m1x2.f32` (replaces software ladder!)
__device__ __forceinline__ uint8_t nc_f32x2_to_e2m1x2_rn(float a, float b) {
    uint16_t packed;
    asm("{ .reg .b8 out; cvt.rn.satfinite.e2m1x2.f32 out, %2, %1; mov.b16 %0, {out, out}; }"
        : "=h"(packed) : "f"(a), "f"(b));
    return (uint8_t)(packed & 0xFFu);
}

__device__ __forceinline__ uint8_t nc_f32_to_e2m1_rn(float v) {
    return nc_f32x2_to_e2m1x2_rn(v, 0.0f) & 0xFu;
}

#define NC_SCALE2 (0.0625f * 1.4426950408889634074f)

__device__ __forceinline__ float nc_pow2_nonpos(float d) {
    if (d <= -126.0f) return 0.0f;
    const int k = __float2int_rn(d);
    return __uint_as_float((unsigned)(127 + k) << 23);
}

__device__ __forceinline__ float nc_exp2_fast(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t nc_pack_bf16x2_u32(float a, float b) {
    return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a))
         | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(b)) << 16);
}

__device__ __forceinline__ int nc_helix_local_count(int slen, int kv_rank, int kv_world) {
    if (kv_world <= 1) return slen;
    const int period = kv_world << 4;
    const int full = slen / period;
    const int rem = slen - full * period;
    const int extra = min(max(rem - (kv_rank << 4), 0), 16);
    return (full << 4) + extra;
}

__device__ __forceinline__ int nc_helix_local_to_global(int lpos, int kv_rank, int kv_world) {
    if (kv_world <= 1) return lpos;
    return ((lpos >> 4) * kv_world + kv_rank) * 16 + (lpos & 15);
}

__device__ __forceinline__ int nc_helix_global_owner(int gpos, int kv_world) {
    return (gpos >> 4) % kv_world;
}

__device__ __forceinline__ int nc_helix_global_to_local(int gpos, int kv_world) {
    const int blk = (gpos >> 4) / kv_world;
    return (blk << 4) | (gpos & 15);
}

__device__ __forceinline__ void nc_dsa_kv_write_row(
        const __nv_bfloat16* __restrict__ k_row,
        const __nv_bfloat16* __restrict__ v_row,
        const __nv_bfloat16* __restrict__ k_idx_row,
        uint8_t* __restrict__ dst,
        uint8_t* __restrict__ dst2,
        uint8_t* __restrict__ idst,
        uint8_t* __restrict__ idst2,
        int kv_mode, int tid) {
    const float kv = __bfloat162float(k_row[tid]);
    const float vv = __bfloat162float(v_row[tid]);

    if (kv_mode == NC_KV_BF16) {
        if (dst != nullptr) {
            __nv_bfloat16* d16 = reinterpret_cast<__nv_bfloat16*>(dst);
            d16[tid]       = k_row[tid];
            d16[256 + tid] = v_row[tid];
        }
        if (dst2 != nullptr) {
            __nv_bfloat16* d16 = reinterpret_cast<__nv_bfloat16*>(dst2);
            d16[tid]       = k_row[tid];
            d16[256 + tid] = v_row[tid];
        }
    } else if (kv_mode == NC_KV_FP8) {
        // 4 groups of 128 elems: K0 (0..127), K1 (128..255), V0 (0..127), V1 (128..255)
        const int half = tid >> 7;
        const int warp = (tid >> 5) & 3;
        const int lane = tid & 31;
        __shared__ float smax_k[2][4];
        __shared__ float smax_v[2][4];
        const float mk = nc_warp_max(fabsf(kv));
        const float mv = nc_warp_max(fabsf(vv));
        if (lane == 0) {
            smax_k[half][warp] = mk;
            smax_v[half][warp] = mv;
        }
        __syncthreads();
        const float amax_k = fmaxf(fmaxf(smax_k[half][0], smax_k[half][1]), fmaxf(smax_k[half][2], smax_k[half][3]));
        const float amax_v = fmaxf(fmaxf(smax_v[half][0], smax_v[half][1]), fmaxf(smax_v[half][2], smax_v[half][3]));
        const float sk = nc_pow2_scale_e4m3(amax_k);
        const float sv = nc_pow2_scale_e4m3(amax_v);
        const uint8_t kq = nc_cvt_e4m3(kv, sk);
        const uint8_t vq = nc_cvt_e4m3(vv, sv);
        auto emit_fp8 = [&](uint8_t* p) {
            p[tid] = kq;
            p[256 + tid] = vq;
            if ((tid & 127) == 0) {
                float* scales = reinterpret_cast<float*>(p + 512);
                scales[half]     = sk;
                scales[2 + half] = sv;
            }
        };
        if (dst != nullptr) emit_fp8(dst);
        if (dst2 != nullptr) emit_fp8(dst2);
    } else if (kv_mode == NC_KV_BF12) {
        // Compact per-half 12-bit exponent-coded K and V (384B payload + 16B header per 256 elems)
        __shared__ uint16_t sk16[256], sv16[256];
        sk16[tid] = __bfloat16_as_ushort(k_row[tid]);
        sv16[tid] = __bfloat16_as_ushort(v_row[tid]);
        __syncthreads();
        if (tid < 128) {
            const uint16_t a0 = sk16[2 * tid] >> 4;
            const uint16_t a1 = sk16[2 * tid + 1] >> 4;
            const uint16_t b0 = sv16[2 * tid] >> 4;
            const uint16_t b1 = sv16[2 * tid + 1] >> 4;
            const uint8_t k0 = (uint8_t)(a0 & 0xFFu);
            const uint8_t k1 = (uint8_t)(((a0 >> 8) & 0x0Fu) | ((a1 & 0x0Fu) << 4));
            const uint8_t k2 = (uint8_t)((a1 >> 4) & 0xFFu);
            const uint8_t v0 = (uint8_t)(b0 & 0xFFu);
            const uint8_t v1 = (uint8_t)(((b0 >> 8) & 0x0Fu) | ((b1 & 0x0Fu) << 4));
            const uint8_t v2 = (uint8_t)((b1 >> 4) & 0xFFu);
            auto emit_bf12 = [&](uint8_t* p) {
                p[3 * tid + 0] = k0; p[3 * tid + 1] = k1; p[3 * tid + 2] = k2;
                uint8_t* vp = p + 400;
                vp[3 * tid + 0] = v0; vp[3 * tid + 1] = v1; vp[3 * tid + 2] = v2;
            };
            if (dst != nullptr) emit_bf12(dst);
            if (dst2 != nullptr) emit_bf12(dst2);
        }
    } else {
        // NC_KV_NVFP4: 148 B for K + 148 B for V
        const int warp = tid >> 5;
        const int lane = tid & 31;
        __shared__ float sg_k[8], sg_v[8];
        __shared__ float sk_f[256], sv_f[256];
        sk_f[tid] = kv;
        sv_f[tid] = vv;
        const float mk = nc_warp_max(fabsf(kv));
        const float mv = nc_warp_max(fabsf(vv));
        if (lane == 0) { sg_k[warp] = mk; sg_v[warp] = mv; }
        __syncthreads();
        if (tid == 0) {
            float ak = 0.0f, av = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { ak = fmaxf(ak, sg_k[w]); av = fmaxf(av, sg_v[w]); }
            const float gsk = fmaxf(ak / (6.0f * 448.0f), 1e-12f);
            const float gsv = fmaxf(av / (6.0f * 448.0f), 1e-12f);
            sg_k[0] = gsk;
            sg_v[0] = gsv;
            if (dst != nullptr) {
                *reinterpret_cast<float*>(dst + 144)       = gsk;
                *reinterpret_cast<float*>(dst + 148 + 144) = gsv;
            }
            if (dst2 != nullptr) {
                *reinterpret_cast<float*>(dst2 + 144)       = gsk;
                *reinterpret_cast<float*>(dst2 + 148 + 144) = gsv;
            }
        }
        __syncthreads();
        const float gsk = sg_k[0], gsv = sg_v[0];
        if (tid < 32) {
            const bool is_v = (tid >= 16);
            const int blk = tid & 15;
            const float* src_f = is_v ? sv_f : sk_f;
            const float gs = is_v ? gsv : gsk;
            float bmax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) bmax = fmaxf(bmax, fabsf(src_f[blk * 16 + j]));
            const float raw_sc = fminf(fmaxf(bmax / (6.0f * gs), 1e-6f), 448.0f);
            const uint8_t sc_u8 = (uint8_t)__nv_cvt_float_to_fp8(raw_sc, __NV_SATFINITE, __NV_E4M3);
            const float eff = fmaxf(nc_e4m3_to_f32(sc_u8) * gs, 1e-12f);
            const float inv = 1.0f / eff;
            uint8_t nib[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                nib[j] = nc_f32x2_to_e2m1x2_rn(
                    src_f[blk * 16 + 2 * j] * inv,
                    src_f[blk * 16 + 2 * j + 1] * inv);
            }
            auto emit_nvfp4 = [&](uint8_t* p) {
                uint8_t* base = is_v ? (p + 148) : p;
                base[128 + blk] = sc_u8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) base[blk * 8 + j] = nib[j];
            };
            if (dst != nullptr) emit_nvfp4(dst);
            if (dst2 != nullptr) emit_nvfp4(dst2);
        }
    }

    if (k_idx_row != nullptr && (idst != nullptr || idst2 != nullptr) && tid < 128) {
        const float ki = __bfloat162float(k_idx_row[tid]);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        __shared__ float sim[4];
        const float mi = nc_warp_max(fabsf(ki));
        if (lane == 0) sim[warp] = mi;
        __syncthreads();
        const float am = fmaxf(fmaxf(sim[0], sim[1]), fmaxf(sim[2], sim[3]));
        const float si = nc_pow2_scale_e4m3(am);
        const uint8_t iq = nc_cvt_e4m3(ki, si);
        if (idst != nullptr) {
            idst[tid] = iq;
            if (tid == 0) *reinterpret_cast<float*>(idst + 128) = si;
        }
        if (idst2 != nullptr) {
            idst2[tid] = iq;
            if (tid == 0) *reinterpret_cast<float*>(idst2 + 128) = si;
        }
    }
}

// 1. Write K [M, 256] + V [M, 256] into PlanePool KV cache (all 4 modes) + optional FP8 indexer K [M, 128].
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_kv_write(
        const __nv_bfloat16* __restrict__ K_in,       // [M, k_stride] (starting at K col offset)
        const __nv_bfloat16* __restrict__ V_in,       // [M, v_stride] (starting at V col offset)
        const __nv_bfloat16* __restrict__ K_idx_in,   // nullable [M, 128] (post k_norm)
        uint8_t* __restrict__ kv_cache,               // [cap, kv_stride]
        uint8_t* __restrict__ idx_k_cache,            // nullable [cap, 132]
        const int* __restrict__ pos_ptr,              // nullable device start_pos (for CUDA Graphs!)
        int M, int start_pos, int kv_mode, int k_stride, int v_stride) {
    NC_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int sp0 = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    const int pos = sp0 + t;
    const __nv_bfloat16* k_row = K_in + (size_t)t * k_stride;
    const __nv_bfloat16* v_row = V_in + (size_t)t * v_stride;
    const __nv_bfloat16* ki_row = (K_idx_in != nullptr) ? (K_idx_in + (size_t)t * 128) : nullptr;
    uint8_t* dst = kv_cache + (size_t)pos * nc_kv_stride(kv_mode);
    uint8_t* idst = (idx_k_cache != nullptr) ? (idx_k_cache + (size_t)pos * 132) : nullptr;
    nc_dsa_kv_write_row(k_row, v_row, ki_row, dst, nullptr, idst, nullptr, kv_mode, tid);
}

// 2. Prepare FP8 Indexer Q + folded head weights (`w_eff = w_proj * sq / sqrt(128 * n_I)`).
// grid: (M * n_I, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void nemochonk_dsa_idx_prep_q(
        const __nv_bfloat16* __restrict__ q_in,       // [M, n_I, 128]
        const __nv_bfloat16* __restrict__ w_proj,     // [M, n_I]
        uint8_t* __restrict__ q_fp8,                  // [M, n_I, 128]
        float* __restrict__ w_eff,                    // [M, n_I]
        int M, int n_I, float inv_sqrt_dim_heads) {
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M * n_I) return;
    const int tid = threadIdx.x; // 0..127
    const float qv = __bfloat162float(q_in[(size_t)row * 128 + tid]);
    const int warp = tid >> 5, lane = tid & 31;
    __shared__ float sm[4];
    const float wm = nc_warp_max(fabsf(qv));
    if (lane == 0) sm[warp] = wm;
    __syncthreads();
    const float am = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    const float sq = nc_pow2_scale_e4m3(am);
    q_fp8[(size_t)row * 128 + tid] = nc_cvt_e4m3(qv, sq);
    if (tid == 0) {
        w_eff[row] = __bfloat162float(w_proj[row]) * sq * inv_sqrt_dim_heads;
    }
}

#define NC_HIST_BINS      256
#define NC_HIST_CAND_CAP  4096
#define NC_HIST_TOPK_MAX  2048

// Order-preserving IEEE-754 float -> uint32 key (monotone across negative, -0/+0, +inf).
__device__ __forceinline__ uint32_t nc_float_to_ord(float sv) {
    if (sv == 0.0f) sv = 0.0f;
    const uint32_t fb = __float_as_uint(sv);
    return (fb & 0x80000000u) ? ~fb : (fb ^ 0x80000000u);
}

__device__ __forceinline__ float nc_ord_to_float(uint32_t u) {
    const uint32_t fb = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    return __uint_as_float(fb);
}

// Monotone 256-bin projection preserving 1/8-octave resolution over [+2^-14, +2^16]
// while cleanly keeping negative scores and sub-2^-14 scores in monotone lower bins.
__device__ __forceinline__ int nc_ord_bin(uint32_t ord) {
    const int u = (int)(ord >> 20);
    if (u < 2048) return u >> 8;
    if (u < 2944) return 8 + ((u - 2048) >> 7);
    if (u < 3183) return 16 + (u - 2944);
    return 255;
}

// 1024-thread (32-warp) exact exclusive prefix sum in SMEM (`wsum` has >= 33 ints).
__device__ __forceinline__ void nc_exscan_1024(int flag, int& pref, int& tot, int* wsum) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const unsigned m = __ballot_sync(0xFFFFFFFFu, flag != 0);
    const int lpref = __popc(m & ((1u << lane) - 1u));
    if (lane == 0) wsum[warp] = __popc(m);
    __syncthreads();
    if (warp == 0) {
        const int x = wsum[lane];
        int run = x;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFu, run, off);
            if (lane >= off) run += y;
        }
        wsum[lane] = run - x;
        if (lane == 31) wsum[32] = run;
    }
    __syncthreads();
    pref = wsum[warp] + lpref;
    tot = wsum[32];
}

// 3. Persistent grid-stride FP8 Lightning Indexer scorer (works at ALL context lengths inside CUDA graphs!).
//    Computes I(t, s) = sk[s] * sum_{h=0..n_I-1} w_eff[t, h] * ReLU(dot(q_fp8[t, h], k_fp8[s])),
//    and optionally accumulates a 256-bin monotone histogram in `hist_g` (`ST-ATTN-076`).
// grid: (min(ceil(S_len/8), 256), M), block: 256 (8 warps = 8 keys per grid-stride step)
__device__ __forceinline__ bool nc_dsa_tree_ok(
        int s, int sp0, int ql, const uint32_t* __restrict__ tree_anc_mask) {
    if (tree_anc_mask == nullptr) return true;
    if (s < sp0) return true;
    const int rel = s - sp0;
    return (rel <= ql) && (rel < 32) && (((tree_anc_mask[ql] >> rel) & 1u) != 0u);
}

__device__ __forceinline__ void nc_dsa_idx_score_body(
        const uint8_t* __restrict__ q_fp8,            // [M, n_I, 128]
        const float* __restrict__ w_eff,              // [M, n_I]
        const uint8_t* __restrict__ idx_k_cache,      // [S_len, 132]
        float* __restrict__ scores,                   // [M, S_stride]
        uint32_t* __restrict__ hist_g,                // nullable [M, 256]
        const int* __restrict__ pos_ptr,              // nullable device start_pos (for CUDA Graphs!)
        int M, int n_I, int start_pos, int S_len, int S_stride,
        const uint32_t* __restrict__ tree_anc_mask = nullptr) {
    const int t = blockIdx.y;
    if (t >= M) return;
    const int sp0 = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    const int slen = (pos_ptr != nullptr) ? (sp0 + M) : S_len;
    const int q_pos = sp0 + t;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int step = gridDim.x * 8;

    __shared__ uint32_t s_hist[256];
    if (hist_g != nullptr) {
        s_hist[tid] = 0u;
        __syncthreads();
    }

    for (int s = blockIdx.x * 8 + warp; s < slen; s += step) {
        if (s > q_pos || !nc_dsa_tree_ok(s, sp0, t, tree_anc_mask)) {
            if (lane == 0) scores[(size_t)t * S_stride + s] = -INFINITY;
            continue;
        }
        const uint8_t* kc = idx_k_cache + (size_t)s * 132;
        const float sk = *reinterpret_cast<const float*>(kc + 128);
        const uint32_t k4 = *reinterpret_cast<const uint32_t*>(kc + lane * 4);
        const float k0 = nc_e4m3_to_f32((uint8_t)(k4 & 0xFFu));
        const float k1 = nc_e4m3_to_f32((uint8_t)((k4 >> 8) & 0xFFu));
        const float k2 = nc_e4m3_to_f32((uint8_t)((k4 >> 16) & 0xFFu));
        const float k3 = nc_e4m3_to_f32((uint8_t)((k4 >> 24) & 0xFFu));

        float total = 0.0f;
        for (int h = 0; h < n_I; ++h) {
            const uint8_t* qc = q_fp8 + ((size_t)t * n_I + h) * 128;
            const uint32_t q4 = *reinterpret_cast<const uint32_t*>(qc + lane * 4);
            float dot = nc_e4m3_to_f32((uint8_t)(q4 & 0xFFu)) * k0;
            dot = fmaf(nc_e4m3_to_f32((uint8_t)((q4 >> 8) & 0xFFu)), k1, dot);
            dot = fmaf(nc_e4m3_to_f32((uint8_t)((q4 >> 16) & 0xFFu)), k2, dot);
            dot = fmaf(nc_e4m3_to_f32((uint8_t)((q4 >> 24) & 0xFFu)), k3, dot);
            dot = nc_warp_sum(dot);
            if (lane == 0 && dot > 0.0f) {
                total = fmaf(w_eff[(size_t)t * n_I + h], dot, total);
            }
        }
        if (lane == 0) {
            const float val = total * sk;
            scores[(size_t)t * S_stride + s] = val;
            if (hist_g != nullptr) {
                atomicAdd(&s_hist[nc_ord_bin(nc_float_to_ord(val))], 1u);
            }
        }
    }
    if (hist_g != nullptr) {
        __syncthreads();
        const uint32_t c = s_hist[tid];
        if (c != 0u) atomicAdd(hist_g + (size_t)t * 256 + tid, c);
    }
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_idx_score(
        const uint8_t* __restrict__ q_fp8,
        const float* __restrict__ w_eff,
        const uint8_t* __restrict__ idx_k_cache,
        float* __restrict__ scores,
        uint32_t* __restrict__ hist_g,
        const int* __restrict__ pos_ptr,
        int M, int n_I, int start_pos, int S_len, int S_stride) {
    NC_PDL_ENTRY();
    nc_dsa_idx_score_body(q_fp8, w_eff, idx_k_cache, scores, hist_g, pos_ptr, M, n_I, start_pos, S_len, S_stride);
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_idx_score_tree(
        const uint8_t* __restrict__ q_fp8,
        const float* __restrict__ w_eff,
        const uint8_t* __restrict__ idx_k_cache,
        float* __restrict__ scores,
        uint32_t* __restrict__ hist_g,
        const int* __restrict__ pos_ptr,
        int M, int n_I, int start_pos, int S_len, int S_stride,
        const uint32_t* __restrict__ tree_anc_mask) {
    NC_PDL_ENTRY();
    nc_dsa_idx_score_body(q_fp8, w_eff, idx_k_cache, scores, hist_g, pos_ptr, M, n_I, start_pos, S_len, S_stride, tree_anc_mask);
}

// 4. Unified Histogram-Guided Causal Top-K (`topk <= 2048`, `ST-ATTN-076`):
//    - If `len <= topk`: writes dense `[0..len-1]` + `-1` padding in O(topk / 1024).
//    - If `hist_g != nullptr && inbin <= 4096`: 1-pass coalesced `float4` scan of `scores`
//      + SMEM radix select + lowest-ID tie-break + ascending SMEM bitonic sort!
//    - Fallback (`hist_g == nullptr` or `inbin > 4096`): vectorized `float4` 4-pass radix select
//      + prefix-scan tie-break extraction + ascending SMEM bitonic sort.
__device__ __forceinline__ void nc_zero_hist_row(uint32_t* hist_g, int t, int tid) {
    if (hist_g != nullptr && tid < 256) {
        hist_g[(size_t)t * 256 + tid] = 0u;
    }
}

__device__ __forceinline__ void nc_dsa_select_topk_hist_body(
        const float* __restrict__ scores,             // [M, S_stride]
        uint32_t* __restrict__ hist_g,                // nullable [M, 256] (cleared on exit)
        int* __restrict__ topk_idx,                   // [M, topk]
        int t, int len, int S_stride, int topk, bool skip_sort, bool approx_u8 = false) {
    const int tid = threadIdx.x;
    int* out = topk_idx + (size_t)t * topk;

    if (len <= topk) {
        for (int i = tid; i < topk; i += 1024) {
            out[i] = (i < len) ? i : -1;
        }
        nc_zero_hist_row(hist_g, t, tid);
        return;
    }

    __shared__ int s_win[NC_HIST_TOPK_MAX];
    __shared__ union {
        struct {
            uint32_t cand_sc[NC_HIST_CAND_CAP];
            uint32_t cand_id[NC_HIST_CAND_CAP];
        } c;
        uint32_t rhist16[16][256];
    } s_u;
    uint32_t* s_cand_sc = s_u.c.cand_sc;
    uint32_t* s_cand_id = s_u.c.cand_id;
    __shared__ uint32_t s_rhist[256];
    __shared__ int s_wsum[33];
    __shared__ int s_bcut, s_inbin, s_wcnt, s_ccnt, s_eqcnt, s_kp, s_bin;

    if (topk <= NC_HIST_TOPK_MAX) {
        for (int i = tid; i < topk; i += blockDim.x) {
            s_win[i] = (i < len) ? i : 0;
        }
    } else {
        for (int i = tid; i < topk; i += blockDim.x) {
            out[i] = (i < len) ? i : 0;
        }
    }
    __syncthreads();

    const float* sc_row = scores + (size_t)t * S_stride;
    const bool use_hist = (hist_g != nullptr) && (topk <= NC_HIST_TOPK_MAX);

    if (use_hist) {
        if (tid == 0) {
            const uint32_t* hrow = hist_g + (size_t)t * 256;
            int above = 0, bcut = 0, inbin = len;
            for (int bn = 255; bn >= 0; --bn) {
                const int c = (int)hrow[bn];
                if (above + c >= topk) {
                    bcut = bn;
                    inbin = c;
                    break;
                }
                above += c;
            }
            s_bcut = bcut;
            s_inbin = inbin;
            s_wcnt = 0;
            s_ccnt = 0;
        }
    } else if (tid == 0) {
        s_bcut = -1;
        s_inbin = len + 1;
        s_wcnt = 0;
        s_ccnt = 0;
    }
    __syncthreads();

    const int bcut = s_bcut;
    const int inbin = s_inbin;

    if (use_hist && inbin <= NC_HIST_CAND_CAP) {
        auto filter_one = [&](int j, float sv) {
            const uint32_t ord = nc_float_to_ord(sv);
            const int bn = nc_ord_bin(ord);
            if (bn > bcut) {
                const int dst = atomicAdd(&s_wcnt, 1);
                if (dst < topk) s_win[dst] = j;
            } else if (bn == bcut) {
                const int dst = atomicAdd(&s_ccnt, 1);
                if (dst < NC_HIST_CAND_CAP) {
                    s_cand_sc[dst] = ord;
                    s_cand_id[dst] = (uint32_t)j;
                }
            }
        };
        if ((((uintptr_t)sc_row) & 15u) == 0u) {
            const int len4 = len >> 2;
            const float4* sc4 = reinterpret_cast<const float4*>(sc_row);
            for (int j4 = tid; j4 < len4; j4 += 1024) {
                const float4 v = __ldg(sc4 + j4);
                const int j0 = j4 << 2;
                filter_one(j0,     v.x);
                filter_one(j0 + 1, v.y);
                filter_one(j0 + 2, v.z);
                filter_one(j0 + 3, v.w);
            }
            const int j_rem = (len4 << 2) + tid;
            if (j_rem < len) filter_one(j_rem, __ldg(sc_row + j_rem));
        } else {
            for (int j = tid; j < len; j += 1024) {
                filter_one(j, __ldg(sc_row + j));
            }
        }
        __syncthreads();

        const int need = topk - s_wcnt;
        const int ccnt = min(s_ccnt, NC_HIST_CAND_CAP);
        if (need > 0) {
            if (ccnt <= need) {
                for (int i = tid; i < ccnt; i += 1024) {
                    if (s_wcnt + i < topk) s_win[s_wcnt + i] = (int)s_cand_id[i];
                }
                __syncthreads();
            } else {
                uint32_t prefix = 0u, mask = 0u;
                int kp = need;
                for (int pass = 3; pass >= 0; --pass) {
                    const int shift = pass * 8;
                    if (tid < 256) s_rhist[tid] = 0u;
                    __syncthreads();
                    for (int i = tid; i < ccnt; i += 1024) {
                        const uint32_t key = s_cand_sc[i];
                        if ((key & mask) == prefix) atomicAdd(&s_rhist[(key >> shift) & 255u], 1u);
                    }
                    __syncthreads();
                    if (tid == 0) {
                        int cum = 0, bin = 0, rem = kp;
                        for (int i = 255; i >= 0; --i) {
                            const int c = (int)s_rhist[i];
                            if (cum + c >= kp) { bin = i; rem = kp - cum; break; }
                            cum += c;
                        }
                        s_bin = bin;
                        s_kp = rem;
                    }
                    __syncthreads();
                    prefix |= ((uint32_t)s_bin) << shift;
                    mask |= 0xFFu << shift;
                    kp = s_kp;
                    __syncthreads();
                }
                const uint32_t T_final = prefix;
                if (tid == 0) s_eqcnt = 0;
                __syncthreads();
                for (int i = tid; i < ccnt; i += 1024) {
                    const uint32_t sc = s_cand_sc[i];
                    if (sc > T_final) {
                        const int dst = atomicAdd(&s_wcnt, 1);
                        if (dst < topk) s_win[dst] = (int)s_cand_id[i];
                    } else if (sc == T_final) {
                        atomicAdd(&s_eqcnt, 1);
                    }
                }
                __syncthreads();
                if (s_eqcnt <= kp) {
                    for (int i = tid; i < ccnt; i += 1024) {
                        if (s_cand_sc[i] == T_final) {
                            const int dst = atomicAdd(&s_wcnt, 1);
                            if (dst < topk) s_win[dst] = (int)s_cand_id[i];
                        }
                    }
                    __syncthreads();
                } else {
                    uint32_t iprefix = 0u, imask = 0u;
                    int irem = kp;
                    for (int pass = 3; pass >= 0; --pass) {
                        const int shift = pass * 8;
                        if (tid < 256) s_rhist[tid] = 0u;
                        __syncthreads();
                        for (int i = tid; i < ccnt; i += 1024) {
                            if (s_cand_sc[i] == T_final) {
                                const uint32_t id = s_cand_id[i];
                                if ((id & imask) == iprefix) atomicAdd(&s_rhist[(id >> shift) & 255u], 1u);
                            }
                        }
                        __syncthreads();
                        if (tid == 0) {
                            int cum = 0, bin = 0, rem = irem;
                            for (int i = 0; i < 256; ++i) {
                                const int c = (int)s_rhist[i];
                                if (cum + c >= irem) { bin = i; rem = irem - cum; break; }
                                cum += c;
                            }
                            s_bin = bin;
                            s_kp = rem;
                        }
                        __syncthreads();
                        iprefix |= ((uint32_t)s_bin) << shift;
                        imask |= 0xFFu << shift;
                        irem = s_kp;
                        __syncthreads();
                    }
                    const uint32_t id_cut = iprefix;
                    for (int i = tid; i < ccnt; i += 1024) {
                        if (s_cand_sc[i] == T_final && s_cand_id[i] <= id_cut) {
                            const int dst = atomicAdd(&s_wcnt, 1);
                            if (dst < topk) s_win[dst] = (int)s_cand_id[i];
                        }
                    }
                    __syncthreads();
                }
            }
        }
    } else {
        int above = 0;
        if (bcut >= 0) {
            const uint32_t* hrow = hist_g + (size_t)t * 256;
            for (int bn = 255; bn > bcut; --bn) above += (int)hrow[bn];
        }
        uint32_t prefix = 0u, mask = 0u;
        int kp = topk - above;
        const int hcopy = (tid >> 6) & 15; // 16-copy privatized SMEM histogram (64 threads/copy, 0 extra SMEM!)
        const int min_pass = approx_u8 ? 2 : 0; // Opt-in prefill 16-bit float rank skips low-byte DRAM scans!
        for (int pass = 3; pass >= min_pass; --pass) {
            const int shift = pass * 8;
            #pragma unroll
            for (int z = 0; z < 4; ++z) {
                const int idx = z * 1024 + tid;
                s_u.rhist16[idx >> 8][idx & 255] = 0u;
            }
            __syncthreads();
            auto bump_key = [&](float sv) {
                const uint32_t ord = nc_float_to_ord(sv);
                if ((bcut < 0 || nc_ord_bin(ord) == bcut) && (ord & mask) == prefix) {
                    atomicAdd(&s_u.rhist16[hcopy][(ord >> shift) & 255u], 1u);
                }
            };
            if ((((uintptr_t)sc_row) & 15u) == 0u) {
                const int len4 = len >> 2;
                const float4* sc4 = reinterpret_cast<const float4*>(sc_row);
                for (int j4 = tid; j4 < len4; j4 += 1024) {
                    const float4 v = __ldg(sc4 + j4);
                    bump_key(v.x); bump_key(v.y); bump_key(v.z); bump_key(v.w);
                }
                const int j_rem = (len4 << 2) + tid;
                if (j_rem < len) bump_key(__ldg(sc_row + j_rem));
            } else {
                for (int j = tid; j < len; j += 1024) bump_key(__ldg(sc_row + j));
            }
            __syncthreads();
            if (tid < 256) {
                uint32_t sum = 0u;
                #pragma unroll
                for (int c = 0; c < 16; ++c) sum += s_u.rhist16[c][tid];
                s_rhist[tid] = sum;
            }
            __syncthreads();
            if (tid == 0) {
                int cum = 0, bin = 0, rem = kp;
                for (int i = 255; i >= 0; --i) {
                    const int c = (int)s_rhist[i];
                    if (cum + c >= kp) { bin = i; rem = kp - cum; break; }
                    cum += c;
                }
                s_bin = bin;
                s_kp = rem;
            }
            __syncthreads();
            prefix |= ((uint32_t)s_bin) << shift;
            mask |= 0xFFu << shift;
            kp = s_kp;
            __syncthreads();
        }
        const uint32_t T_final = prefix;
        const uint32_t ord_mask = approx_u8 ? 0xFFFF0000u : 0xFFFFFFFFu;
        int run_sel = 0, run_eq = 0;
        for (int base = 0; base < len; base += 1024) {
            const int j = base + tid;
            bool gt = false, eq = false;
            if (j < len) {
                const uint32_t ord = nc_float_to_ord(__ldg(sc_row + j));
                const uint32_t ord_c = ord & ord_mask;
                if (bcut >= 0) {
                    const int bn = nc_ord_bin(ord);
                    gt = (bn > bcut) || (bn == bcut && ord_c > T_final);
                    eq = (bn == bcut && ord_c == T_final);
                } else {
                    gt = (ord_c > T_final);
                    eq = (ord_c == T_final);
                }
            }
            int p_eq, t_eq, p_sel, t_sel;
            nc_exscan_1024(eq ? 1 : 0, p_eq, t_eq, s_wsum);
            const bool selected = gt || (eq && (run_eq + p_eq) < kp);
            nc_exscan_1024(selected ? 1 : 0, p_sel, t_sel, s_wsum);
            if (selected) {
                const int dst = run_sel + p_sel;
                if (dst < topk) {
                    if (topk <= NC_HIST_TOPK_MAX) s_win[dst] = j;
                    else out[dst] = j;
                }
            }
            run_sel += t_sel;
            run_eq += t_eq;
        }
        __syncthreads();
        nc_zero_hist_row(hist_g, t, tid);
        if (topk > NC_HIST_TOPK_MAX || skip_sort) {
            if (skip_sort && topk <= NC_HIST_TOPK_MAX) {
                for (int i = tid; i < topk; i += 1024) {
                    const int idx = s_win[i];
                    out[i] = (idx >= 0 && idx < len) ? idx : 0;
                }
            }
            return;
        }
    }
    nc_zero_hist_row(hist_g, t, tid);

    int n_pow2 = 1;
    while (n_pow2 < topk && n_pow2 < NC_HIST_TOPK_MAX) n_pow2 <<= 1;
    for (int i = tid; i < n_pow2; i += 1024) {
        if (i >= topk) s_win[i] = 0x7FFFFFFF;
    }
    __syncthreads();
    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n_pow2; i += 1024) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const int a = s_win[i], b_id = s_win[ixj];
                    const bool asc = ((i & k) == 0);
                    if ((asc && a > b_id) || (!asc && a < b_id)) {
                        s_win[i] = b_id;
                        s_win[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < topk; i += 1024) {
        const int idx = s_win[i];
        out[i] = (idx >= 0 && idx < len) ? idx : 0;
    }
}

// grid: (M, 1), block: 1024
extern "C" __global__ __launch_bounds__(1024, 1) void nemochonk_dsa_select_topk_hist(
        const float* __restrict__ scores,             // [M, S_stride]
        uint32_t* __restrict__ hist_g,                // nullable [M, 256]
        int* __restrict__ topk_idx,                   // [M, topk]
        const int* __restrict__ pos_ptr,              // nullable device start_pos (contiguous mode)
        const int* __restrict__ row_pos,              // nullable [M] per-lane q_pos (batched mode)
        int M, int start_pos, int S_stride, int topk, int approx_u8) {
    NC_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int q_pos = (row_pos != nullptr)
        ? row_pos[t]
        : (((pos_ptr != nullptr) ? *pos_ptr : start_pos) + t);
    nc_dsa_select_topk_hist_body(scores, hist_g, topk_idx, t, q_pos + 1, S_stride, topk, false, approx_u8 != 0);
}

// Helper: vectorized contiguous 8-element K/V load across all 4 KV modes (`d0 = lane * 8`).
__device__ __forceinline__ void nc_kv_load8(
        const uint8_t* __restrict__ row, int lane, bool is_v, int kv_mode, float (&out)[8]) {
    if (kv_mode == NC_KV_BF16) {
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(row) + (is_v ? 256 : 0) + lane * 8;
        const uint4 raw = *reinterpret_cast<const uint4*>(p);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(b2[i]);
            out[2 * i]     = f.x;
            out[2 * i + 1] = f.y;
        }
    } else if (kv_mode == NC_KV_FP8) {
        const uint2 q2 = *reinterpret_cast<const uint2*>(row + (is_v ? 256 : 0) + lane * 8);
        const float* scales = reinterpret_cast<const float*>(row + 512);
        const float s = scales[(is_v ? 2 : 0) + (lane >> 4)];
        const uint32_t words[2] = { q2.x, q2.y };
        #pragma unroll
        for (int w = 0; w < 2; ++w) {
            const uint16_t lo = (uint16_t)(words[w] & 0xFFFFu);
            const uint16_t hi = (uint16_t)(words[w] >> 16);
            uint32_t h01, h23;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(lo));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23) : "h"(hi));
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
            out[w * 4 + 0] = f0.x * s;
            out[w * 4 + 1] = f0.y * s;
            out[w * 4 + 2] = f1.x * s;
            out[w * 4 + 3] = f1.y * s;
        }
    } else if (kv_mode == NC_KV_BF12) {
        const uint8_t* base = is_v ? (row + 400) : row;
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(base + lane * 12);
        const uint32_t u0 = p32[0], u1 = p32[1], u2 = p32[2];
        const uint32_t w0 = u0 & 0xFFFFFFu;
        const uint32_t w1 = (u0 >> 24) | ((u1 & 0xFFFFu) << 8);
        const uint32_t w2 = (u1 >> 16) | ((u2 & 0xFFu) << 16);
        const uint32_t w3 = u2 >> 8;
        const uint32_t ws[4] = { w0, w1, w2, w3 };
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t u_lo = (uint16_t)((ws[i] & 0xFFFu) << 4);
            const uint16_t u_hi = (uint16_t)(((ws[i] >> 12) & 0xFFFu) << 4);
            const __nv_bfloat162 b2 = __halves2bfloat162(__ushort_as_bfloat16(u_lo), __ushort_as_bfloat16(u_hi));
            const float2 f = __bfloat1622float2(b2);
            out[2 * i]     = f.x;
            out[2 * i + 1] = f.y;
        }
    } else {
        const uint8_t* base = is_v ? (row + 148) : row;
        const uint32_t packed = *reinterpret_cast<const uint32_t*>(base + lane * 4);
        const float sc = nc_e4m3_to_f32(base[128 + (lane >> 1)]);
        const float gs = *reinterpret_cast<const float*>(base + 144);
        const float eff = sc * gs;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint16_t in_b = (uint16_t)((packed >> (p * 8)) & 0xFFu);
            uint32_t h2;
            asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }"
                : "=r"(h2) : "h"(in_b));
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
            out[2 * p]     = f.x * eff;
            out[2 * p + 1] = f.y * eff;
        }
    }
}

// Shared warp-parallel zero-inner-barrier Split-K MQA body (`8 warps = 1 warp/key`, 8 contiguous dims/lane).
__device__ __forceinline__ void nc_dsa_mqa_attn_split_warp_body(
        const __nv_bfloat16* __restrict__ q_head,
        const uint8_t* __restrict__ kv_cache,
        const int* __restrict__ idx_row,
        float* __restrict__ partial_out,
        float* __restrict__ partial_m,
        float* __restrict__ partial_l,
        int q_pos, int i0, int i1, int kv_mode, size_t sp_idx) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    float qv[8];
    {
        const uint4 qraw = *reinterpret_cast<const uint4*>(q_head + lane * 8);
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qraw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(q2[i]);
            qv[2 * i]     = f.x * NC_SCALE2;
            qv[2 * i + 1] = f.y * NC_SCALE2;
        }
    }

    const int stride = nc_kv_stride(kv_mode);
    float m_w = -INFINITY;
    float l_w = 0.0f;
    float acc_w[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int ii = i0 + warp; ii < i1; ii += 8) {
        const int pos = (idx_row != nullptr) ? idx_row[ii] : ii;
        if (pos < 0 || pos > q_pos) continue;
        // Lookahead prefetch for next key row (`ST-ATTN-044`).
        if (ii + 8 < i1) {
            const int npos = (idx_row != nullptr) ? idx_row[ii + 8] : (ii + 8);
            if (npos >= 0 && npos <= q_pos) {
                const uint8_t* nkv = kv_cache + (size_t)npos * stride;
                if (lane == 0) asm volatile("prefetch.global.L2 [%0];" :: "l"(nkv));
            }
        }
        const uint8_t* kv_row = kv_cache + (size_t)pos * stride;
        float kvec[8], vvec[8];
        nc_kv_load8(kv_row, lane, false, kv_mode, kvec);
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dot = fmaf(qv[j], kvec[j], dot);
        const float score = nc_warp_sum(dot);
        nc_kv_load8(kv_row, lane, true, kv_mode, vvec);

        const float m_new = (score > -1e29f) ? fmaxf(m_w, ceilf(score)) : m_w;
        const float p_old = (m_w == -INFINITY) ? 0.0f : nc_pow2_nonpos(m_w - m_new);
        const float p_cur = (score > -1e29f) ? nc_exp2_fast(score - m_new) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc_w[j] = fmaf(acc_w[j], p_old, p_cur * vvec[j]);
        l_w = fmaf(l_w, p_old, p_cur);
        m_w = m_new;
    }

    __shared__ float s_m[8], s_l[8];
    __shared__ float s_acc[8][256];
    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    __syncthreads();

    float m_all = -INFINITY;
    #pragma unroll
    for (int w = 0; w < 8; ++w) m_all = fmaxf(m_all, s_m[w]);

    const float w_scale = (m_w == -INFINITY) ? 0.0f : nc_exp2_fast(m_w - m_all);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        s_acc[warp][lane * 8 + j] = acc_w[j] * w_scale;
    }
    __syncthreads();

    float acc_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) acc_tot += s_acc[w][tid];
    partial_out[sp_idx * 256 + tid] = acc_tot;

    if (tid == 0) {
        float l_all = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_m[w] != -INFINITY) l_all += s_l[w] * nc_exp2_fast(s_m[w] - m_all);
        }
        partial_m[sp_idx] = m_all;
        partial_l[sp_idx] = l_all;
    }
}

// Helper: load one K or V scalar from any of the 4 KV modes at slot `pos`, element `d` (0..255).
__device__ __forceinline__ float nc_kv_load_elem(
        const uint8_t* __restrict__ row, int d, bool is_v, int kv_mode) {
    if (kv_mode == NC_KV_BF16) {
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(row);
        return __bfloat162float(p[(is_v ? 256 : 0) + d]);
    } else if (kv_mode == NC_KV_FP8) {
        const uint8_t q = row[(is_v ? 256 : 0) + d];
        const float* sc = reinterpret_cast<const float*>(row + 512);
        const float s = sc[(is_v ? 2 : 0) + (d >> 7)];
        return nc_e4m3_to_f32(q) * s;
    } else if (kv_mode == NC_KV_BF12) {
        const uint8_t* base = is_v ? (row + 400) : row;
        const int pair = d >> 1;
        const uint8_t b0 = base[3 * pair + 0];
        const uint8_t b1 = base[3 * pair + 1];
        const uint8_t b2 = base[3 * pair + 2];
        const uint16_t top12 = ((d & 1) == 0)
            ? (uint16_t)(b0 | ((b1 & 0x0Fu) << 8))
            : (uint16_t)(((b1 >> 4) & 0x0Fu) | (b2 << 4));
        return __bfloat162float(__ushort_as_bfloat16((uint16_t)(top12 << 4)));
    } else {
        const uint8_t* base = is_v ? (row + 148) : row;
        const uint8_t byte = base[d >> 1];
        const uint8_t nib = ((d & 1) == 0) ? (byte & 0xFu) : ((byte >> 4) & 0xFu);
        const float sc = nc_e4m3_to_f32(base[128 + (d >> 4)]);
        const float gs = *reinterpret_cast<const float*>(base + 144);
        return nc_e2m1_decode(nib) * sc * gs;
    }
}

// 5. Vectorized Zero-Inner-Barrier Split-K Sparse NoPE MQA Attention (`head_dim = 256`, `scale = 0.0625`).
// grid: (n_heads_local, n_splits, M), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_mqa_attn_split(
        const __nv_bfloat16* __restrict__ Q,          // [M, n_heads_local, 256]
        const uint8_t* __restrict__ kv_cache,         // [cap, kv_stride]
        const int* __restrict__ topk_idx,             // [M, topk] (or nullptr -> dense 0..start_pos+t)
        float* __restrict__ partial_out,              // [M, n_heads_local, n_splits, 256]
        float* __restrict__ partial_m,                // [M, n_heads_local, n_splits]
        float* __restrict__ partial_l,                // [M, n_heads_local, n_splits]
        const int* __restrict__ pos_ptr,              // nullable device start_pos (for CUDA Graphs!)
        int M, int n_heads_local, int start_pos, int topk, int n_splits, int kv_mode, int q_stride) {
    NC_PDL_ENTRY();
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int t = blockIdx.z;
    if (h >= n_heads_local || sp >= n_splits || t >= M) return;

    const int sp0 = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    const int q_pos = sp0 + t;
    const int n_cand = (topk_idx != nullptr) ? topk : (q_pos + 1);
    const int chunk = (n_cand + n_splits - 1) / n_splits;
    const int i0 = sp * chunk;
    const int i1 = min(i0 + chunk, n_cand);
    const int* idx_row = (topk_idx != nullptr) ? (topk_idx + (size_t)t * topk) : nullptr;
    const size_t sp_idx = ((size_t)t * n_heads_local + h) * n_splits + sp;
    const __nv_bfloat16* q_head = Q + (size_t)t * q_stride + (size_t)h * 256;

    nc_dsa_mqa_attn_split_warp_body(
        q_head, kv_cache, idx_row, partial_out, partial_m, partial_l,
        q_pos, i0, i1, kv_mode, sp_idx);
}

// 6. Combine split-K partial attention outputs -> BF16 [M, n_heads_local * 256].
// grid: (n_heads_local, M), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_mqa_attn_reduce(
        const float* __restrict__ partial_out,        // [M, n_heads_local, n_splits, 256]
        const float* __restrict__ partial_m,          // [M, n_heads_local, n_splits]
        const float* __restrict__ partial_l,          // [M, n_heads_local, n_splits]
        __nv_bfloat16* __restrict__ out,              // [M, n_heads_local, 256]
        int M, int n_heads_local, int n_splits) {
    NC_PDL_ENTRY();
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= n_heads_local || t >= M) return;
    const int tid = threadIdx.x;
    const size_t base = ((size_t)t * n_heads_local + h) * n_splits;

    float gm = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        gm = fmaxf(gm, partial_m[base + s]);
    }
    float gl = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ms = partial_m[base + s];
        const float ls = partial_l[base + s];
        if (ls > 0.0f && isfinite(ms)) {
            const float scale = nc_exp2_fast(ms - gm);
            gl = fmaf(ls, scale, gl);
            acc = fmaf(partial_out[(base + s) * 256 + tid], scale, acc);
        }
    }
    const float val = (gl > 0.0f) ? (acc / gl) : 0.0f;
    out[((size_t)t * n_heads_local + h) * 256 + tid] = __float2bfloat16_rn(val);
}

// =============================================================================
// 7. Multi-Lane Continuous Batching DSA Kernels (`ST-SERV-001`, `B = 2..32`, `M_tot <= 32`):
//    Each row `t` maps to `(lane = row_lane[t], pos = row_pos[t])` across per-lane KV pointers!
// =============================================================================

// 7a. Batched KV + FP8 indexer K write (`grid = (M_tot, 1)`, `block = 256`).
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_kv_write_batched(
        const __nv_bfloat16* __restrict__ K_in,
        const __nv_bfloat16* __restrict__ V_in,
        const __nv_bfloat16* __restrict__ K_idx_in,
        const uint64_t* __restrict__ kv_ptrs,         // [B] -> [cap, kv_stride]
        const uint64_t* __restrict__ idx_k_ptrs,      // nullable [B] -> [cap, 132]
        const int* __restrict__ row_lane,             // [M_tot]
        const int* __restrict__ row_pos,              // [M_tot]
        int M_tot, int kv_mode, int k_stride, int v_stride) {
    NC_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M_tot) return;
    const int tid = threadIdx.x;
    const int lane_b = row_lane[t];
    const int pos = row_pos[t];
    const __nv_bfloat16* k_row = K_in + (size_t)t * k_stride;
    const __nv_bfloat16* v_row = V_in + (size_t)t * v_stride;
    const __nv_bfloat16* ki_row = (K_idx_in != nullptr) ? (K_idx_in + (size_t)t * 128) : nullptr;
    uint8_t* kv_cache = reinterpret_cast<uint8_t*>(kv_ptrs[lane_b]);
    uint8_t* dst = kv_cache + (size_t)pos * nc_kv_stride(kv_mode);
    uint8_t* idst = nullptr;
    if (idx_k_ptrs != nullptr) {
        uint8_t* ic = reinterpret_cast<uint8_t*>(idx_k_ptrs[lane_b]);
        if (ic != nullptr) idst = ic + (size_t)pos * 132;
    }
    nc_dsa_kv_write_row(k_row, v_row, ki_row, dst, nullptr, idst, nullptr, kv_mode, tid);
}

// 7b. Batched FP8 Indexer scorer (`grid = (min(ceil(max_slen/8), 256), M_tot)`, `block = 256`).
//     Skips rows with `row_pos[t] + 1 <= topk` cleanly!
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_idx_score_batched(
        const uint8_t* __restrict__ q_fp8,
        const float* __restrict__ w_eff,
        const uint64_t* __restrict__ idx_k_ptrs,      // [B] -> [cap, 132]
        float* __restrict__ scores,                   // [M_tot, S_stride]
        uint32_t* __restrict__ hist_g,                // nullable [M_tot, 256]
        const int* __restrict__ row_lane,             // [M_tot]
        const int* __restrict__ row_pos,              // [M_tot]
        int M_tot, int n_I, int topk, int S_stride) {
    NC_PDL_ENTRY();
    const int t = blockIdx.y;
    if (t >= M_tot) return;
    const int q_pos = row_pos[t];
    if (q_pos + 1 <= topk) return;
    const uint8_t* idx_k_cache = reinterpret_cast<const uint8_t*>(idx_k_ptrs[row_lane[t]]);
    const int slen = q_pos + 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int step = gridDim.x * 8;

    __shared__ uint32_t s_hist[256];
    if (hist_g != nullptr) {
        s_hist[tid] = 0u;
        __syncthreads();
    }

    for (int s = blockIdx.x * 8 + warp; s < slen; s += step) {
        const uint8_t* kc = idx_k_cache + (size_t)s * 132;
        const float sk = *reinterpret_cast<const float*>(kc + 128);
        const uint32_t k4 = *reinterpret_cast<const uint32_t*>(kc + lane * 4);
        const float k0 = nc_e4m3_to_f32((uint8_t)(k4 & 0xFFu));
        const float k1 = nc_e4m3_to_f32((uint8_t)((k4 >> 8) & 0xFFu));
        const float k2 = nc_e4m3_to_f32((uint8_t)((k4 >> 16) & 0xFFu));
        const float k3 = nc_e4m3_to_f32((uint8_t)((k4 >> 24) & 0xFFu));

        float total = 0.0f;
        for (int h = 0; h < n_I; ++h) {
            const uint8_t* qc = q_fp8 + ((size_t)t * n_I + h) * 128;
            const uint32_t q4 = *reinterpret_cast<const uint32_t*>(qc + lane * 4);
            float dot = nc_e4m3_to_f32((uint8_t)(q4 & 0xFFu)) * k0;
            dot = fmaf(nc_e4m3_to_f32((uint8_t)((q4 >> 8) & 0xFFu)), k1, dot);
            dot = fmaf(nc_e4m3_to_f32((uint8_t)((q4 >> 16) & 0xFFu)), k2, dot);
            dot = fmaf(nc_e4m3_to_f32((uint8_t)((q4 >> 24) & 0xFFu)), k3, dot);
            dot = nc_warp_sum(dot);
            if (lane == 0 && dot > 0.0f) total = fmaf(w_eff[(size_t)t * n_I + h], dot, total);
        }
        if (lane == 0) {
            const float val = total * sk;
            scores[(size_t)t * S_stride + s] = val;
            if (hist_g != nullptr) {
                atomicAdd(&s_hist[nc_ord_bin(nc_float_to_ord(val))], 1u);
            }
        }
    }
    if (hist_g != nullptr) {
        __syncthreads();
        const uint32_t c = s_hist[tid];
        if (c != 0u) atomicAdd(hist_g + (size_t)t * 256 + tid, c);
    }
}

// 7d. Vectorized Zero-Inner-Barrier Batched Split-K MQA Attention (`grid = (n_heads_local, n_splits, M_tot)`).
//     Handles mixed short-context (dense) + long-context (sparse topk) lanes in ONE launch!
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_mqa_attn_split_batched(
        const __nv_bfloat16* __restrict__ Q,
        const uint64_t* __restrict__ kv_ptrs,         // [B] -> [cap, kv_stride]
        const int* __restrict__ topk_idx,             // nullable [M_tot, topk]
        float* __restrict__ partial_out,
        float* __restrict__ partial_m,
        float* __restrict__ partial_l,
        const int* __restrict__ row_lane,             // [M_tot]
        const int* __restrict__ row_pos,              // [M_tot]
        int M_tot, int n_heads_local, int topk, int n_splits, int kv_mode, int q_stride) {
    NC_PDL_ENTRY();
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int t = blockIdx.z;
    if (h >= n_heads_local || sp >= n_splits || t >= M_tot) return;

    const int q_pos = row_pos[t];
    const uint8_t* kv_cache = reinterpret_cast<const uint8_t*>(kv_ptrs[row_lane[t]]);
    const bool use_tk = (topk_idx != nullptr) && (q_pos + 1 > topk);
    const int n_cand = use_tk ? topk : (q_pos + 1);
    const int chunk = (n_cand + n_splits - 1) / n_splits;
    const int i0 = sp * chunk;
    const int i1 = min(i0 + chunk, n_cand);
    const int* idx_row = use_tk ? (topk_idx + (size_t)t * topk) : nullptr;
    const size_t sp_idx = ((size_t)t * n_heads_local + h) * n_splits + sp;
    const __nv_bfloat16* q_head = Q + (size_t)t * q_stride + (size_t)h * 256;

    nc_dsa_mqa_attn_split_warp_body(
        q_head, kv_cache, idx_row, partial_out, partial_m, partial_l,
        q_pos, i0, i1, kv_mode, sp_idx);
}

// =============================================================================
// 8. Wave 3C Tensor-Core Prefill Kernels (`ST-ATTN-019/064`, `ST-PF-014/017`):
//    8a. `nemochonk_dsa_sparse_mqa_tc`: Head-as-M BF16 TC FlashAttention-2 for BOTH
//        dense (`<= topk`) AND sparse (`2048..262144`) DSA MQA prefill across all 4 KV modes!
//        16x less KV DRAM bandwidth, ZERO partial_out scratch, 0 `.local` spills, 100% PDL!
//    8b. `nemochonk_dsa_idx_score_tc`: Blackwell FP8 `mma.m16n8k32.e4m3.e4m3` Tensor-Core
//        Lightning Indexer scorer (`n_I = 8` Nano & `n_I = 16` Flash, 0 `.local` spills, 100% PDL)!
// =============================================================================

// 4-wide Blackwell hardware E4M3 -> scaled BF16 unpack (exact 0-ULP vs nc_e4m3_to_f32!)
__device__ __forceinline__ void nc_e4m3x4_to_bf16x4(uint32_t q4, float sc, uint16_t* dst) {
    uint32_t h01, h23;
    const uint16_t lo = (uint16_t)(q4 & 0xFFFFu);
    const uint16_t hi = (uint16_t)(q4 >> 16);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(lo));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23) : "h"(hi));
    const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    uint2 out;
    out.x = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a01.x * sc))
          | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a01.y * sc)) << 16);
    out.y = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a23.x * sc))
          | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a23.y * sc)) << 16);
    *reinterpret_cast<uint2*>(dst) = out;
}

// Legacy combined KV dequant retained for `nemochonk_dsa_mqa_hydragen_prefix` (`__forceinline__`).
__device__ __forceinline__ void nc_dequant_16x256_kv_to_smem(
        const uint8_t* __restrict__ kv_cache,
        const int* __restrict__ s_pos,
        const float (*s_kv_sc)[4],
        int kv_mode,
        int tid,
        uint16_t (*s_K)[264],
        uint16_t (*s_V)[264]) {
    if (kv_mode == NC_KV_FP8) {
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int idx = iter * 128 + tid;
            const int j = idx >> 6, d4 = idx & 63, half = d4 >> 5;
            const int pos = s_pos[j];
            if (pos >= 0) {
                const uint8_t* kv_row = kv_cache + (size_t)pos * NC_KV_STRIDE_FP8;
                nc_e4m3x4_to_bf16x4(*reinterpret_cast<const uint32_t*>(kv_row + d4 * 4), s_kv_sc[j][half], &s_K[j][d4 * 4]);
                nc_e4m3x4_to_bf16x4(*reinterpret_cast<const uint32_t*>(kv_row + 256 + d4 * 4), s_kv_sc[j][2 + half], &s_V[j][d4 * 4]);
            } else {
                *reinterpret_cast<uint2*>(&s_K[j][d4 * 4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&s_V[j][d4 * 4]) = make_uint2(0u, 0u);
            }
        }
    } else if (kv_mode == NC_KV_BF16) {
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int idx = iter * 128 + tid;
            const int j = idx >> 6, d4 = idx & 63;
            const int pos = s_pos[j];
            if (pos >= 0) {
                const uint16_t* kv_row = reinterpret_cast<const uint16_t*>(kv_cache + (size_t)pos * NC_KV_STRIDE_BF16);
                *reinterpret_cast<uint2*>(&s_K[j][d4 * 4]) = *reinterpret_cast<const uint2*>(kv_row + d4 * 4);
                *reinterpret_cast<uint2*>(&s_V[j][d4 * 4]) = *reinterpret_cast<const uint2*>(kv_row + 256 + d4 * 4);
            } else {
                *reinterpret_cast<uint2*>(&s_K[j][d4 * 4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&s_V[j][d4 * 4]) = make_uint2(0u, 0u);
            }
        }
    } else if (kv_mode == NC_KV_BF12) {
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = iter * 128 + tid;
            const int j = idx >> 5, d8 = idx & 31;
            const int pos = s_pos[j];
            if (pos >= 0) {
                const uint8_t* kv_row = kv_cache + (size_t)pos * NC_KV_STRIDE_BF12;
                auto unpack_bf12x8 = [&](const uint8_t* src, uint16_t* dst) {
                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(src + d8 * 12);
                    const uint32_t u0 = p32[0], u1 = p32[1], u2 = p32[2];
                    const uint32_t ws[4] = {
                        u0 & 0xFFFFFFu,
                        (u0 >> 24) | ((u1 & 0xFFFFu) << 8),
                        (u1 >> 16) | ((u2 & 0xFFu) << 16),
                        u2 >> 8
                    };
                    uint4 o;
                    o.x = ((ws[0] & 0xFFFu) << 4) | (((ws[0] >> 12) & 0xFFFu) << 20);
                    o.y = ((ws[1] & 0xFFFu) << 4) | (((ws[1] >> 12) & 0xFFFu) << 20);
                    o.z = ((ws[2] & 0xFFFu) << 4) | (((ws[2] >> 12) & 0xFFFu) << 20);
                    o.w = ((ws[3] & 0xFFFu) << 4) | (((ws[3] >> 12) & 0xFFFu) << 20);
                    *reinterpret_cast<uint4*>(dst) = o;
                };
                unpack_bf12x8(kv_row, &s_K[j][d8 * 8]);
                unpack_bf12x8(kv_row + 400, &s_V[j][d8 * 8]);
            } else {
                *reinterpret_cast<uint4*>(&s_K[j][d8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_V[j][d8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    } else {
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = iter * 128 + tid;
            const int j = idx >> 5, d8 = idx & 31;
            const int pos = s_pos[j];
            if (pos >= 0) {
                const uint8_t* kv_row = kv_cache + (size_t)pos * NC_KV_STRIDE_NVFP4;
                auto unpack_fp4x8 = [&](const uint8_t* base, float gs, uint16_t* dst) {
                    const uint32_t packed = *reinterpret_cast<const uint32_t*>(base + d8 * 4);
                    const float eff = nc_e4m3_to_f32(base[128 + (d8 >> 1)]) * gs;
                    uint4 o;
                    uint32_t* ow[4] = { &o.x, &o.y, &o.z, &o.w };
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const uint16_t in_b = (uint16_t)((packed >> (p * 8)) & 0xFFu);
                        uint32_t h2;
                        asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }"
                            : "=r"(h2) : "h"(in_b));
                        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                        *ow[p] = nc_pack_bf16x2_u32(f.x * eff, f.y * eff);
                    }
                    *reinterpret_cast<uint4*>(dst) = o;
                };
                unpack_fp4x8(kv_row,       s_kv_sc[j][0], &s_K[j][d8 * 8]);
                unpack_fp4x8(kv_row + 148, s_kv_sc[j][1], &s_V[j][d8 * 8]);
            } else {
                *reinterpret_cast<uint4*>(&s_K[j][d8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_V[j][d8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}

// Split K-only & transposed-V coalesced 16x256 4-mode KV dequant (`0-ULP` bit-exact!):
// - Unions `s_K[16][264]` and bank-free transposed `s_Vt[256][24]` (cuts SMEM 22.3 -> 19.2 KiB -> 5 CTAs/SM!)
// - Coalesces `NC_KV_BF12` 384B/row reads into 3 contiguous warp `LDG.32` transactions (3x fewer memory ops!)
// - Transposes V on store so `P @ Vt` uses single bank-free 32-bit `LDS.U32` (0 `LDS.U16`, 0 shifts/ORs!).
__device__ __forceinline__ void nc_dequant_16x256_k_to_smem(
        const uint8_t* __restrict__ kv_cache,
        const int* __restrict__ s_pos,
        const float (*s_kv_sc)[4],
        int kv_mode,
        int tid,
        uint16_t (*s_K)[264],
        uint32_t (*s_bf12)[96]) {
    if (kv_mode == NC_KV_FP8) {
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int idx = iter * 128 + tid;
            const int j = idx >> 6, d4 = idx & 63, half = d4 >> 5;
            const int pos = s_pos[j];
            if (pos >= 0) {
                const uint8_t* kv_row = kv_cache + (size_t)pos * NC_KV_STRIDE_FP8;
                const uint32_t k4 = *reinterpret_cast<const uint32_t*>(kv_row + d4 * 4);
                nc_e4m3x4_to_bf16x4(k4, s_kv_sc[j][half], &s_K[j][d4 * 4]);
            } else {
                *reinterpret_cast<uint2*>(&s_K[j][d4 * 4]) = make_uint2(0u, 0u);
            }
        }
    } else if (kv_mode == NC_KV_BF16) {
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int idx = iter * 128 + tid;
            const int j = idx >> 6, d4 = idx & 63;
            const int pos = s_pos[j];
            if (pos >= 0) {
                const uint16_t* kv_row = reinterpret_cast<const uint16_t*>(kv_cache + (size_t)pos * NC_KV_STRIDE_BF16);
                *reinterpret_cast<uint2*>(&s_K[j][d4 * 4]) = *reinterpret_cast<const uint2*>(kv_row + d4 * 4);
            } else {
                *reinterpret_cast<uint2*>(&s_K[j][d4 * 4]) = make_uint2(0u, 0u);
            }
        }
    } else if (kv_mode == NC_KV_BF12) {
        const int warp = tid >> 5, lane = tid & 31;
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int j = iter * 4 + warp;
            const int pos = s_pos[j];
            if (pos >= 0) {
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(kv_cache + (size_t)pos * NC_KV_STRIDE_BF12);
                s_bf12[warp][lane]      = __ldg(p32 + lane);
                s_bf12[warp][lane + 32] = __ldg(p32 + lane + 32);
                s_bf12[warp][lane + 64] = __ldg(p32 + lane + 64);
                __syncwarp();
                const uint32_t u0 = s_bf12[warp][lane * 3 + 0];
                const uint32_t u1 = s_bf12[warp][lane * 3 + 1];
                const uint32_t u2 = s_bf12[warp][lane * 3 + 2];
                const uint32_t w0 = u0 & 0xFFFFFFu;
                const uint32_t w1 = (u0 >> 24) | ((u1 & 0xFFFFu) << 8);
                const uint32_t w2 = (u1 >> 16) | ((u2 & 0xFFu) << 16);
                const uint32_t w3 = u2 >> 8;
                uint4 o;
                o.x = ((w0 & 0xFFFu) << 4) | (((w0 >> 12) & 0xFFFu) << 20);
                o.y = ((w1 & 0xFFFu) << 4) | (((w1 >> 12) & 0xFFFu) << 20);
                o.z = ((w2 & 0xFFFu) << 4) | (((w2 >> 12) & 0xFFFu) << 20);
                o.w = ((w3 & 0xFFFu) << 4) | (((w3 >> 12) & 0xFFFu) << 20);
                *reinterpret_cast<uint4*>(&s_K[j][lane * 8]) = o;
            } else {
                *reinterpret_cast<uint4*>(&s_K[j][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    } else {
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = iter * 128 + tid;
            const int j = idx >> 5, d8 = idx & 31;
            const int pos = s_pos[j];
            if (pos >= 0) {
                const uint8_t* base = kv_cache + (size_t)pos * NC_KV_STRIDE_NVFP4;
                const uint32_t packed = *reinterpret_cast<const uint32_t*>(base + d8 * 4);
                const float eff = nc_e4m3_to_f32(base[128 + (d8 >> 1)]) * s_kv_sc[j][0];
                uint4 o;
                uint32_t* ow[4] = { &o.x, &o.y, &o.z, &o.w };
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint16_t in_b = (uint16_t)((packed >> (p * 8)) & 0xFFu);
                    uint32_t h2;
                    asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }"
                        : "=r"(h2) : "h"(in_b));
                    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                    *ow[p] = nc_pack_bf16x2_u32(f.x * eff, f.y * eff);
                }
                *reinterpret_cast<uint4*>(&s_K[j][d8 * 8]) = o;
            } else {
                *reinterpret_cast<uint4*>(&s_K[j][d8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}

__device__ __forceinline__ void nc_dequant_16x256_v_to_smem_t(
        const uint8_t* __restrict__ kv_cache,
        const int* __restrict__ s_pos,
        const float (*s_kv_sc)[4],
        int kv_mode,
        int tid,
        uint16_t (*s_Vt)[24],
        uint32_t (*s_bf12)[96]) {
    if (kv_mode == NC_KV_FP8) {
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int idx = iter * 128 + tid;
            const int j = idx >> 6, d4 = idx & 63, half = d4 >> 5;
            const int pos = s_pos[j];
            if (pos >= 0) {
                const uint8_t* kv_row = kv_cache + (size_t)pos * NC_KV_STRIDE_FP8;
                const uint32_t v4 = *reinterpret_cast<const uint32_t*>(kv_row + 256 + d4 * 4);
                uint32_t h01, h23;
                const uint16_t lo = (uint16_t)(v4 & 0xFFFFu), hi = (uint16_t)(v4 >> 16);
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(lo));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23) : "h"(hi));
                const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
                const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
                const float sc = s_kv_sc[j][2 + half];
                s_Vt[d4 * 4 + 0][j] = __bfloat16_as_ushort(__float2bfloat16_rn(a01.x * sc));
                s_Vt[d4 * 4 + 1][j] = __bfloat16_as_ushort(__float2bfloat16_rn(a01.y * sc));
                s_Vt[d4 * 4 + 2][j] = __bfloat16_as_ushort(__float2bfloat16_rn(a23.x * sc));
                s_Vt[d4 * 4 + 3][j] = __bfloat16_as_ushort(__float2bfloat16_rn(a23.y * sc));
            } else {
                s_Vt[d4 * 4 + 0][j] = 0u; s_Vt[d4 * 4 + 1][j] = 0u;
                s_Vt[d4 * 4 + 2][j] = 0u; s_Vt[d4 * 4 + 3][j] = 0u;
            }
        }
    } else if (kv_mode == NC_KV_BF16) {
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int idx = iter * 128 + tid;
            const int j = idx >> 6, d4 = idx & 63;
            const int pos = s_pos[j];
            if (pos >= 0) {
                const uint16_t* kv_row = reinterpret_cast<const uint16_t*>(kv_cache + (size_t)pos * NC_KV_STRIDE_BF16);
                const uint2 v2 = *reinterpret_cast<const uint2*>(kv_row + 256 + d4 * 4);
                s_Vt[d4 * 4 + 0][j] = (uint16_t)(v2.x & 0xFFFFu);
                s_Vt[d4 * 4 + 1][j] = (uint16_t)(v2.x >> 16);
                s_Vt[d4 * 4 + 2][j] = (uint16_t)(v2.y & 0xFFFFu);
                s_Vt[d4 * 4 + 3][j] = (uint16_t)(v2.y >> 16);
            } else {
                s_Vt[d4 * 4 + 0][j] = 0u; s_Vt[d4 * 4 + 1][j] = 0u;
                s_Vt[d4 * 4 + 2][j] = 0u; s_Vt[d4 * 4 + 3][j] = 0u;
            }
        }
    } else if (kv_mode == NC_KV_BF12) {
        const int warp = tid >> 5, lane = tid & 31;
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int j = iter * 4 + warp;
            const int pos = s_pos[j];
            if (pos >= 0) {
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(kv_cache + (size_t)pos * NC_KV_STRIDE_BF12 + 400);
                s_bf12[warp][lane]      = __ldg(p32 + lane);
                s_bf12[warp][lane + 32] = __ldg(p32 + lane + 32);
                s_bf12[warp][lane + 64] = __ldg(p32 + lane + 64);
                __syncwarp();
                const uint32_t u0 = s_bf12[warp][lane * 3 + 0];
                const uint32_t u1 = s_bf12[warp][lane * 3 + 1];
                const uint32_t u2 = s_bf12[warp][lane * 3 + 2];
                const uint32_t w0 = u0 & 0xFFFFFFu;
                const uint32_t w1 = (u0 >> 24) | ((u1 & 0xFFFFu) << 8);
                const uint32_t w2 = (u1 >> 16) | ((u2 & 0xFFu) << 16);
                const uint32_t w3 = u2 >> 8;
                const int d0 = lane * 8;
                s_Vt[d0 + 0][j] = (uint16_t)((w0 & 0xFFFu) << 4);
                s_Vt[d0 + 1][j] = (uint16_t)(((w0 >> 12) & 0xFFFu) << 4);
                s_Vt[d0 + 2][j] = (uint16_t)((w1 & 0xFFFu) << 4);
                s_Vt[d0 + 3][j] = (uint16_t)(((w1 >> 12) & 0xFFFu) << 4);
                s_Vt[d0 + 4][j] = (uint16_t)((w2 & 0xFFFu) << 4);
                s_Vt[d0 + 5][j] = (uint16_t)(((w2 >> 12) & 0xFFFu) << 4);
                s_Vt[d0 + 6][j] = (uint16_t)((w3 & 0xFFFu) << 4);
                s_Vt[d0 + 7][j] = (uint16_t)(((w3 >> 12) & 0xFFFu) << 4);
            } else {
                const int d0 = lane * 8;
                #pragma unroll
                for (int k = 0; k < 8; ++k) s_Vt[d0 + k][j] = 0u;
            }
        }
    } else {
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = iter * 128 + tid;
            const int j = idx >> 5, d8 = idx & 31;
            const int pos = s_pos[j];
            if (pos >= 0) {
                const uint8_t* base = kv_cache + (size_t)pos * NC_KV_STRIDE_NVFP4 + 148;
                const uint32_t packed = *reinterpret_cast<const uint32_t*>(base + d8 * 4);
                const float eff = nc_e4m3_to_f32(base[128 + (d8 >> 1)]) * s_kv_sc[j][1];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint16_t in_b = (uint16_t)((packed >> (p * 8)) & 0xFFu);
                    uint32_t h2;
                    asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }"
                        : "=r"(h2) : "h"(in_b));
                    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                    s_Vt[d8 * 8 + 2 * p + 0][j] = __bfloat16_as_ushort(__float2bfloat16_rn(f.x * eff));
                    s_Vt[d8 * 8 + 2 * p + 1][j] = __bfloat16_as_ushort(__float2bfloat16_rn(f.y * eff));
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) s_Vt[d8 * 8 + k][j] = 0u;
            }
        }
    }
}

// Shared Head-as-M (`HG=16`) BF16 Tensor-Core MQA Attention + Certunda base-2 online softmax.
// Single-pass fused K+V load (1 scattered gather/row, 4 CTAs/SM) + skip-1.0f rescale (`0-ULP` exact!).
template <bool IS_SPLIT>
__device__ __forceinline__ void nc_dsa_mqa_tc_core(
        const __nv_bfloat16* __restrict__ q_tok,      // points to Q[t, h0, 0]
        const uint8_t* __restrict__ kv_cache,
        const int* __restrict__ idx_row,              // nullable [topk]
        __nv_bfloat16* __restrict__ out,              // nullable when IS_SPLIT
        float* __restrict__ partial_out,              // nullable when !IS_SPLIT
        float* __restrict__ partial_m,
        float* __restrict__ partial_l,
        int t, int h0, int h_cnt, int n_heads_local,
        int q_pos, int i0, int i1, int kv_mode, int sp, int n_splits,
        int sp0_tree = 0, const uint32_t* __restrict__ tree_anc_mask = nullptr,
        int q_tok_stride = 256, int kv_rank = 0, int kv_world = 1) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    // 22.3 KiB bank-conflict-free static SMEM (register-cached Q -> 4 CTAs/SM!)
    __shared__ uint16_t s_K[16][264];
    __shared__ uint16_t s_V[16][264];
    __shared__ float    s_S[4][16][17];
    __shared__ uint16_t s_P[16][24];
    __shared__ int      s_pos[16];
    __shared__ uint8_t  s_valid[16];
    __shared__ float    s_kv_sc[16][4];
    __shared__ float    s_m[16];
    __shared__ float    s_l[16];
    __shared__ float    s_resc[16];

    // Load & pre-scale Q[t, h0..h0+15, 0..255] * (0.0625 * LOG2E) directly into 16 u32 regs/thread (0-ULP exact!)
    uint32_t q_reg[4][4];
    const int k_start = warp * 64;
    {
        auto load_q2 = [&](int row, int col) -> uint32_t {
            if (row >= h_cnt) return 0u;
            const uint32_t raw = *reinterpret_cast<const uint32_t*>(q_tok + (size_t)row * q_tok_stride + col);
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
            return nc_pack_bf16x2_u32(f.x * NC_SCALE2, f.y * NC_SCALE2);
        };
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            const int kc = k_start + ki * 16;
            q_reg[ki][0] = load_q2(gid,     kc + 2 * tig);
            q_reg[ki][1] = load_q2(gid + 8, kc + 2 * tig);
            q_reg[ki][2] = load_q2(gid,     kc + 8 + 2 * tig);
            q_reg[ki][3] = load_q2(gid + 8, kc + 8 + 2 * tig);
        }
    }
    if (tid < 16) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_resc[tid] = 1.0f;
    }
    __syncthreads();

    const int d_base = warp * 64;
    float o_acc[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        o_acc[ni][0] = 0.f; o_acc[ni][1] = 0.f; o_acc[ni][2] = 0.f; o_acc[ni][3] = 0.f;
    }

    for (int ii_hi = i1; ii_hi > i0; ii_hi -= 16) {
        const int ii = max(i0, ii_hi - 16);
        if (tid < 16) {
            const int idx_pos = ii + tid;
            const int pos = (idx_pos < ii_hi) ? ((idx_row != nullptr) ? idx_row[idx_pos] : idx_pos) : -1;
            const int g_pos = (pos >= 0) ? nc_helix_local_to_global(pos, kv_rank, kv_world) : -1;
            const bool ok = (pos >= 0 && g_pos <= q_pos) && nc_dsa_tree_ok(g_pos, sp0_tree, t, tree_anc_mask);
            s_pos[tid] = ok ? pos : -1;
            s_valid[tid] = ok ? 1u : 0u;
            if (ok && kv_mode == NC_KV_FP8) {
                const float4 sc4 = *reinterpret_cast<const float4*>(kv_cache + (size_t)pos * NC_KV_STRIDE_FP8 + 512);
                s_kv_sc[tid][0] = sc4.x; s_kv_sc[tid][1] = sc4.y;
                s_kv_sc[tid][2] = sc4.z; s_kv_sc[tid][3] = sc4.w;
            } else if (ok && kv_mode == NC_KV_NVFP4) {
                const uint8_t* kr = kv_cache + (size_t)pos * NC_KV_STRIDE_NVFP4;
                s_kv_sc[tid][0] = *reinterpret_cast<const float*>(kr + 144);
                s_kv_sc[tid][1] = *reinterpret_cast<const float*>(kr + 148 + 144);
            }
        } else if (tid < 32 && ii > i0) {
            const int nxt_i = max(i0, ii - 16) + (tid - 16);
            if (nxt_i < ii) {
                const int npos = (idx_row != nullptr) ? idx_row[nxt_i] : nxt_i;
                if (npos >= 0) {
                    const uint8_t* nkv = kv_cache + (size_t)npos * nc_kv_stride(kv_mode);
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(nkv));
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(nkv + 256));
                }
            }
        }
        __syncthreads();

        nc_dequant_16x256_kv_to_smem(kv_cache, s_pos, s_kv_sc, kv_mode, tid, s_K, s_V);
        __syncthreads();

        // Split K=256 across 4 warps (64 cols/warp) for S = Q @ K^T [16, 16] from register-cached q_reg!
        float p0[4] = {0.f, 0.f, 0.f, 0.f};
        float p1[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            const int kc = k_start + ki * 16;
            const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_K[gid][kc + 2 * tig]);
            const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_K[gid][kc + 8 + 2 * tig]);
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_K[8 + gid][kc + 2 * tig]);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_K[8 + gid][kc + 8 + 2 * tig]);
            nc_mma_bf16(p0, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b00, b01);
            nc_mma_bf16(p1, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b10, b11);
        }
        s_S[warp][gid][2 * tig]             = p0[0];
        s_S[warp][gid][2 * tig + 1]         = p0[1];
        s_S[warp][gid + 8][2 * tig]         = p0[2];
        s_S[warp][gid + 8][2 * tig + 1]     = p0[3];
        s_S[warp][gid][8 + 2 * tig]         = p1[0];
        s_S[warp][gid][8 + 2 * tig + 1]     = p1[1];
        s_S[warp][gid + 8][8 + 2 * tig]     = p1[2];
        s_S[warp][gid + 8][8 + 2 * tig + 1] = p1[3];
        __syncthreads();

        // Certunda integer ceiling base-2 online softmax across 16 Q-heads (`0-ULP` exact!)
        if (tid < 16) {
            const int r = tid;
            float sc[16];
            float tmax = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (s_valid[j]) {
                    const float v = (s_S[0][r][j] + s_S[1][r][j]) + (s_S[2][r][j] + s_S[3][r][j]);
                    sc[j] = v;
                    tmax = fmaxf(tmax, v);
                } else {
                    sc[j] = -INFINITY;
                }
            }
            const float m_old = s_m[r];
            const float m_new = (tmax > -1e29f) ? fmaxf(m_old, ceilf(tmax)) : m_old;
            const float resc = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : nc_pow2_nonpos(m_old - m_new);
            float tsum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float pj = (s_valid[j] && sc[j] > -1e29f) ? nc_exp2_fast(sc[j] - m_new) : 0.0f;
                tsum += pj;
                s_P[r][j] = __bfloat16_as_ushort(__float2bfloat16_rn(pj));
            }
            s_m[r] = m_new;
            s_l[r] = fmaf(s_l[r], resc, tsum);
            s_resc[r] = resc;
        }
        __syncthreads();

        // Rescale O (skipping no-op *1.0f ~95% of blocks!) & accumulate O += P @ V
        const float ra = s_resc[gid];
        const float rb = s_resc[gid + 8];
        if (ra != 1.0f) {
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) { o_acc[ni][0] *= ra; o_acc[ni][1] *= ra; }
        }
        if (rb != 1.0f) {
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) { o_acc[ni][2] *= rb; o_acc[ni][3] *= rb; }
        }
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_P[gid][2 * tig]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_P[gid + 8][2 * tig]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_P[gid][8 + 2 * tig]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_P[gid + 8][8 + 2 * tig]);
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int col = d_base + ni * 8 + gid;
            const uint32_t vb0 = (uint32_t)s_V[2 * tig][col] | ((uint32_t)s_V[2 * tig + 1][col] << 16);
            const uint32_t vb1 = (uint32_t)s_V[8 + 2 * tig][col] | ((uint32_t)s_V[8 + 2 * tig + 1][col] << 16);
            nc_mma_bf16(o_acc[ni], pa0, pa1, pa2, pa3, vb0, vb1);
        }
        if (ii > i0) __syncthreads();
    }

    if constexpr (IS_SPLIT) {
        const size_t sp_base_a = (((size_t)t * n_heads_local + (h0 + gid)) * n_splits + sp) * 256 + d_base;
        const size_t sp_base_b = (((size_t)t * n_heads_local + (h0 + gid + 8)) * n_splits + sp) * 256 + d_base;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = ni * 8 + 2 * tig;
            if (gid < h_cnt) {
                partial_out[sp_base_a + c0]     = o_acc[ni][0];
                partial_out[sp_base_a + c0 + 1] = o_acc[ni][1];
            }
            if (gid + 8 < h_cnt) {
                partial_out[sp_base_b + c0]     = o_acc[ni][2];
                partial_out[sp_base_b + c0 + 1] = o_acc[ni][3];
            }
        }
        if (tid < h_cnt) {
            const size_t ml_idx = ((size_t)t * n_heads_local + (h0 + tid)) * n_splits + sp;
            partial_m[ml_idx] = s_m[tid];
            partial_l[ml_idx] = s_l[tid];
        }
    } else {
        const float inv_a = (s_l[gid] > 0.0f) ? (1.0f / s_l[gid]) : 0.0f;
        const float inv_b = (s_l[gid + 8] > 0.0f) ? (1.0f / s_l[gid + 8]) : 0.0f;
        const size_t o_base_a = ((size_t)t * n_heads_local + (h0 + gid)) * 256 + d_base;
        const size_t o_base_b = ((size_t)t * n_heads_local + (h0 + gid + 8)) * 256 + d_base;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = ni * 8 + 2 * tig;
            if (gid < h_cnt) {
                out[o_base_a + c0]     = __float2bfloat16_rn(o_acc[ni][0] * inv_a);
                out[o_base_a + c0 + 1] = __float2bfloat16_rn(o_acc[ni][1] * inv_a);
            }
            if (gid + 8 < h_cnt) {
                out[o_base_b + c0]     = __float2bfloat16_rn(o_acc[ni][2] * inv_b);
                out[o_base_b + c0 + 1] = __float2bfloat16_rn(o_acc[ni][3] * inv_b);
            }
        }
    }
}

// 8a. Head-as-M BF16 TC MQA FlashAttention-2 (`grid = (M, ceil(n_heads_local / 16), 1)`, `block = 128`, 4 CTAs/SM!).
extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_dsa_sparse_mqa_tc(
        const __nv_bfloat16* __restrict__ Q,          // [M, q_stride] BF16
        const uint8_t* __restrict__ kv_cache,         // [cap, kv_stride]
        const int* __restrict__ topk_idx,             // nullable [M, topk]
        __nv_bfloat16* __restrict__ out,              // [M, n_heads_local, 256] BF16
        const int* __restrict__ pos_ptr,              // nullable device start_pos
        int M, int n_heads_local, int start_pos, int topk, int kv_mode, int q_stride) {
    NC_PDL_ENTRY();
    const int t = blockIdx.x;
    const int h0 = blockIdx.y * 16;
    if (t >= M || h0 >= n_heads_local) return;
    const int h_cnt = min(16, n_heads_local - h0);
    const int sp0 = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    const int q_pos = sp0 + t;
    const int* idx_row = (topk_idx != nullptr) ? (topk_idx + (size_t)t * topk) : nullptr;
    const int n_cand = (idx_row != nullptr) ? topk : (q_pos + 1);
    const __nv_bfloat16* q_tok = Q + (size_t)t * q_stride + (size_t)h0 * 256;
    nc_dsa_mqa_tc_core<false>(
        q_tok, kv_cache, idx_row, out, nullptr, nullptr, nullptr,
        t, h0, h_cnt, n_heads_local, q_pos, 0, n_cand, kv_mode, 0, 1);
}

// 8a-bk32. 2-Warp-Group `BK=32` (`256`-thread, `42.2 KiB` SMEM -> `2` CTAs/SM = `512` threads/SM!)
//          Head-as-M BF16 TC MQA FlashAttention-2 for wide prefill (`2x` fewer barriers, softmaxes & rescales!).
extern "C" __global__ __launch_bounds__(256, 2) void nemochonk_dsa_sparse_mqa_tc_bk32(
        const __nv_bfloat16* __restrict__ Q,          // [M, q_stride] BF16
        const uint8_t* __restrict__ kv_cache,         // [cap, kv_stride]
        const int* __restrict__ topk_idx,             // nullable [M, topk]
        __nv_bfloat16* __restrict__ out,              // [M, n_heads_local, 256] BF16
        const int* __restrict__ pos_ptr,              // nullable device start_pos
        int M, int n_heads_local, int start_pos, int topk, int kv_mode, int q_stride) {
    NC_PDL_ENTRY();
    const int t = blockIdx.x;
    const int h0 = blockIdx.y * 16;
    if (t >= M || h0 >= n_heads_local) return;
    const int h_cnt = min(16, n_heads_local - h0);
    const int sp0 = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    const int q_pos = sp0 + t;
    const int* idx_row = (topk_idx != nullptr) ? (topk_idx + (size_t)t * topk) : nullptr;
    const int i1 = (idx_row != nullptr) ? topk : (q_pos + 1);
    const __nv_bfloat16* q_tok = Q + (size_t)t * q_stride + (size_t)h0 * 256;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int wg = warp >> 2;   // 0..1 (keys 0..15 vs 16..31)
    const int w4 = warp & 3;    // 0..3 (dims 0..63, 64..127, ...)
    const int ltid = tid & 127;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    // 42.9 KiB static SMEM (< 48 KiB default -> 2 CTAs/SM = 512 threads/SM!)
    __shared__ union {
        uint16_t s_K[32][264];       // 16,896 B
        float    s_O1[16][256];      // 16,384 B (final wg=1 -> wg=0 merge!)
    } s_k;
    __shared__ uint16_t s_V[32][264];// 16,896 B
    __shared__ float    s_S[4][16][33]; // 8,448 B
    __shared__ uint16_t s_P[16][36]; //  1,152 B
    __shared__ int      s_pos[32];
    __shared__ uint8_t  s_valid[32];
    __shared__ float    s_kv_sc[32][4];
    __shared__ float    s_m[16];
    __shared__ float    s_l[16];
    __shared__ float    s_resc[16];

    uint32_t q_reg[4][4];
    const int k_start = w4 * 64;
    {
        auto load_q2 = [&](int row, int col) -> uint32_t {
            if (row >= h_cnt) return 0u;
            const uint32_t raw = *reinterpret_cast<const uint32_t*>(q_tok + (size_t)row * 256 + col);
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
            return nc_pack_bf16x2_u32(f.x * NC_SCALE2, f.y * NC_SCALE2);
        };
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            const int kc = k_start + ki * 16;
            q_reg[ki][0] = load_q2(gid,     kc + 2 * tig);
            q_reg[ki][1] = load_q2(gid + 8, kc + 2 * tig);
            q_reg[ki][2] = load_q2(gid,     kc + 8 + 2 * tig);
            q_reg[ki][3] = load_q2(gid + 8, kc + 8 + 2 * tig);
        }
    }
    if (tid < 16) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_resc[tid] = 1.0f;
    }
    __syncthreads();

    const int d_base = w4 * 64;
    float o_acc[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        o_acc[ni][0] = 0.f; o_acc[ni][1] = 0.f; o_acc[ni][2] = 0.f; o_acc[ni][3] = 0.f;
    }

    for (int ii_hi = i1; ii_hi > 0; ii_hi -= 32) {
        const int ii = max(0, ii_hi - 32);
        if (tid < 32) {
            const int idx_pos = ii + tid;
            const int pos = (idx_pos < ii_hi) ? ((idx_row != nullptr) ? idx_row[idx_pos] : idx_pos) : -1;
            const bool ok = (pos >= 0 && pos <= q_pos);
            s_pos[tid] = ok ? pos : -1;
            s_valid[tid] = ok ? 1u : 0u;
            if (ok && kv_mode == NC_KV_FP8) {
                const float4 sc4 = *reinterpret_cast<const float4*>(kv_cache + (size_t)pos * NC_KV_STRIDE_FP8 + 512);
                s_kv_sc[tid][0] = sc4.x; s_kv_sc[tid][1] = sc4.y;
                s_kv_sc[tid][2] = sc4.z; s_kv_sc[tid][3] = sc4.w;
            } else if (ok && kv_mode == NC_KV_NVFP4) {
                const uint8_t* kr = kv_cache + (size_t)pos * NC_KV_STRIDE_NVFP4;
                s_kv_sc[tid][0] = *reinterpret_cast<const float*>(kr + 144);
                s_kv_sc[tid][1] = *reinterpret_cast<const float*>(kr + 148 + 144);
            }
        } else if (tid < 64 && ii > 0) {
            const int nxt_i = max(0, ii - 32) + (tid - 32);
            if (nxt_i < ii) {
                const int npos = (idx_row != nullptr) ? idx_row[nxt_i] : nxt_i;
                if (npos >= 0) {
                    const uint8_t* nkv = kv_cache + (size_t)npos * nc_kv_stride(kv_mode);
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(nkv));
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(nkv + 256));
                }
            }
        }
        __syncthreads();

        // Both warp-groups unpack 16 keys each in parallel (32 keys total in 1 fused K+V pass!)
        nc_dequant_16x256_kv_to_smem(
            kv_cache, s_pos + wg * 16, s_kv_sc + wg * 16, kv_mode, ltid,
            s_k.s_K + wg * 16, s_V + wg * 16);
        __syncthreads();

        // Both warp-groups compute Q @ K^T [16, 16] in parallel -> s_S[w4][0..15][0..31]
        float p0[4] = {0.f, 0.f, 0.f, 0.f};
        float p1[4] = {0.f, 0.f, 0.f, 0.f};
        const int k_off = wg * 16;
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            const int kc = k_start + ki * 16;
            const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_k.s_K[k_off + gid][kc + 2 * tig]);
            const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_k.s_K[k_off + gid][kc + 8 + 2 * tig]);
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_k.s_K[k_off + 8 + gid][kc + 2 * tig]);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_k.s_K[k_off + 8 + gid][kc + 8 + 2 * tig]);
            nc_mma_bf16(p0, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b00, b01);
            nc_mma_bf16(p1, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b10, b11);
        }
        s_S[w4][gid][k_off + 2 * tig]             = p0[0];
        s_S[w4][gid][k_off + 2 * tig + 1]         = p0[1];
        s_S[w4][gid + 8][k_off + 2 * tig]         = p0[2];
        s_S[w4][gid + 8][k_off + 2 * tig + 1]     = p0[3];
        s_S[w4][gid][k_off + 8 + 2 * tig]         = p1[0];
        s_S[w4][gid][k_off + 8 + 2 * tig + 1]     = p1[1];
        s_S[w4][gid + 8][k_off + 8 + 2 * tig]     = p1[2];
        s_S[w4][gid + 8][k_off + 8 + 2 * tig + 1] = p1[3];
        __syncthreads();

        // 256-thread parallel softmax across 32 keys (16 threads/head, 2 keys/thread, 4 shuffles!)
        {
            const int r = tid >> 4;
            const int l16 = tid & 15;
            const int j0 = l16 * 2, j1 = j0 + 1;
            const bool v0 = (s_valid[j0] != 0u), v1 = (s_valid[j1] != 0u);
            const float sc0 = v0 ? ((s_S[0][r][j0] + s_S[1][r][j0]) + (s_S[2][r][j0] + s_S[3][r][j0])) : -INFINITY;
            const float sc1 = v1 ? ((s_S[0][r][j1] + s_S[1][r][j1]) + (s_S[2][r][j1] + s_S[3][r][j1])) : -INFINITY;
            float tmax = fmaxf(sc0, sc1);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 8));
            const float m_old = s_m[r];
            const float m_new = (tmax > -1e29f) ? fmaxf(m_old, ceilf(tmax)) : m_old;
            const float resc = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : nc_pow2_nonpos(m_old - m_new);
            const float pj0 = (v0 && sc0 > -1e29f) ? nc_exp2_fast(sc0 - m_new) : 0.0f;
            const float pj1 = (v1 && sc1 > -1e29f) ? nc_exp2_fast(sc1 - m_new) : 0.0f;
            *reinterpret_cast<uint32_t*>(&s_P[r][j0]) = nc_pack_bf16x2_u32(pj0, pj1);
            float tsum = pj0 + pj1;
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 8);
            if (l16 == 0) {
                s_m[r] = m_new;
                s_l[r] = fmaf(s_l[r], resc, tsum);
                s_resc[r] = resc;
            }
        }
        __syncthreads();

        // Both warp-groups rescale & accumulate their 16-key half into their own o_acc (merged ONCE at exit!)
        const float ra = s_resc[gid];
        const float rb = s_resc[gid + 8];
        if (ra != 1.0f) {
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) { o_acc[ni][0] *= ra; o_acc[ni][1] *= ra; }
        }
        if (rb != 1.0f) {
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) { o_acc[ni][2] *= rb; o_acc[ni][3] *= rb; }
        }
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_P[gid][k_off + 2 * tig]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_P[gid + 8][k_off + 2 * tig]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_P[gid][k_off + 8 + 2 * tig]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_P[gid + 8][k_off + 8 + 2 * tig]);
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int col = d_base + ni * 8 + gid;
            const uint32_t vb0 = (uint32_t)s_V[k_off + 2 * tig][col] | ((uint32_t)s_V[k_off + 2 * tig + 1][col] << 16);
            const uint32_t vb1 = (uint32_t)s_V[k_off + 8 + 2 * tig][col] | ((uint32_t)s_V[k_off + 8 + 2 * tig + 1][col] << 16);
            nc_mma_bf16(o_acc[ni], pa0, pa1, pa2, pa3, vb0, vb1);
        }
        __syncthreads();
    }

    // Single final merge: wg=1 writes o_acc into dead s_k.s_O1[16][256], wg=0 adds & normalizes!
    if (wg == 1) {
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = d_base + ni * 8 + 2 * tig;
            s_k.s_O1[gid][c0]         = o_acc[ni][0];
            s_k.s_O1[gid][c0 + 1]     = o_acc[ni][1];
            s_k.s_O1[gid + 8][c0]     = o_acc[ni][2];
            s_k.s_O1[gid + 8][c0 + 1] = o_acc[ni][3];
        }
    }
    __syncthreads();
    if (wg == 0) {
        const float inv_a = (s_l[gid] > 0.0f) ? (1.0f / s_l[gid]) : 0.0f;
        const float inv_b = (s_l[gid + 8] > 0.0f) ? (1.0f / s_l[gid + 8]) : 0.0f;
        const size_t o_base_a = ((size_t)t * n_heads_local + (h0 + gid)) * 256 + d_base;
        const size_t o_base_b = ((size_t)t * n_heads_local + (h0 + gid + 8)) * 256 + d_base;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = ni * 8 + 2 * tig;
            const int gc = d_base + c0;
            if (gid < h_cnt) {
                out[o_base_a + c0]     = __float2bfloat16_rn((o_acc[ni][0] + s_k.s_O1[gid][gc]) * inv_a);
                out[o_base_a + c0 + 1] = __float2bfloat16_rn((o_acc[ni][1] + s_k.s_O1[gid][gc + 1]) * inv_a);
            }
            if (gid + 8 < h_cnt) {
                out[o_base_b + c0]     = __float2bfloat16_rn((o_acc[ni][2] + s_k.s_O1[gid + 8][gc]) * inv_b);
                out[o_base_b + c0 + 1] = __float2bfloat16_rn((o_acc[ni][3] + s_k.s_O1[gid + 8][gc + 1]) * inv_b);
            }
        }
    }
}

// 8a-tree. Head-as-M BF16 TC Tree-DFlash2 MQA Attention (`tree_anc_mask != nullptr`).
extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_dsa_sparse_mqa_tc_tree(
        const __nv_bfloat16* __restrict__ Q,
        const uint8_t* __restrict__ kv_cache,
        const int* __restrict__ topk_idx,
        __nv_bfloat16* __restrict__ out,
        const int* __restrict__ pos_ptr,
        int M, int n_heads_local, int start_pos, int topk, int kv_mode, int q_stride,
        const uint32_t* __restrict__ tree_anc_mask) {
    NC_PDL_ENTRY();
    const int t = blockIdx.x;
    const int h0 = blockIdx.y * 16;
    if (t >= M || h0 >= n_heads_local) return;
    const int h_cnt = min(16, n_heads_local - h0);
    const int sp0 = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    const int q_pos = sp0 + t;
    const int* idx_row = (topk_idx != nullptr) ? (topk_idx + (size_t)t * topk) : nullptr;
    const int n_cand = (idx_row != nullptr) ? topk : (q_pos + 1);
    const __nv_bfloat16* q_tok = Q + (size_t)t * q_stride + (size_t)h0 * 256;
    nc_dsa_mqa_tc_core<false>(
        q_tok, kv_cache, idx_row, out, nullptr, nullptr, nullptr,
        t, h0, h_cnt, n_heads_local, q_pos, 0, n_cand, kv_mode, 0, 1, sp0, tree_anc_mask);
}

// 8a-2. L2-coherent Head-as-M (`HG=16`) TC Split-K MQA Decode & Verify (`ST-ATTN-049/028/055/053/044/070`).
//       `blockIdx.x = t` innermost so verify columns cluster in L2!
//       grid = (M, n_splits, ceil(n_heads_local / 16)), block = 128
extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_dsa_mqa_tc_split(
        const __nv_bfloat16* __restrict__ Q,          // [M, q_stride] BF16
        const uint8_t* __restrict__ kv_cache,         // [cap, kv_stride]
        const int* __restrict__ topk_idx,             // nullable [M, topk]
        float* __restrict__ partial_out,              // [M, n_heads_local, n_splits, 256]
        float* __restrict__ partial_m,                // [M, n_heads_local, n_splits]
        float* __restrict__ partial_l,                // [M, n_heads_local, n_splits]
        const int* __restrict__ pos_ptr,              // nullable device start_pos
        int M, int n_heads_local, int start_pos, int topk, int n_splits, int kv_mode, int q_stride) {
    NC_PDL_ENTRY();
    const int t = blockIdx.x;
    const int sp = blockIdx.y;
    const int h0 = blockIdx.z * 16;
    if (t >= M || sp >= n_splits || h0 >= n_heads_local) return;
    const int h_cnt = min(16, n_heads_local - h0);
    const int sp0 = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    const int q_pos = sp0 + t;
    const int* idx_row = (topk_idx != nullptr) ? (topk_idx + (size_t)t * topk) : nullptr;
    const int n_cand = (idx_row != nullptr) ? topk : (q_pos + 1);
    const int chunk = (n_cand + n_splits - 1) / n_splits;
    const int i0 = sp * chunk;
    const int i1 = min(i0 + chunk, n_cand);
    const __nv_bfloat16* q_tok = Q + (size_t)t * q_stride + (size_t)h0 * 256;
    nc_dsa_mqa_tc_core<true>(
        q_tok, kv_cache, idx_row, nullptr, partial_out, partial_m, partial_l,
        t, h0, h_cnt, n_heads_local, q_pos, i0, i1, kv_mode, sp, n_splits);
}

// 8a-2tree. Split-K Head-as-M BF16 TC Tree-DFlash2 MQA Attention (`tree_anc_mask != nullptr`).
extern "C" __global__ __launch_bounds__(128, 3) void nemochonk_dsa_mqa_tc_split_tree(
        const __nv_bfloat16* __restrict__ Q,
        const uint8_t* __restrict__ kv_cache,
        const int* __restrict__ topk_idx,
        float* __restrict__ partial_out,
        float* __restrict__ partial_m,
        float* __restrict__ partial_l,
        const int* __restrict__ pos_ptr,
        int M, int n_heads_local, int start_pos, int topk, int n_splits, int kv_mode, int q_stride,
        const uint32_t* __restrict__ tree_anc_mask) {
    NC_PDL_ENTRY();
    const int t = blockIdx.x;
    const int sp = blockIdx.y;
    const int h0 = blockIdx.z * 16;
    if (t >= M || sp >= n_splits || h0 >= n_heads_local) return;
    const int h_cnt = min(16, n_heads_local - h0);
    const int sp0 = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    const int q_pos = sp0 + t;
    const int* idx_row = (topk_idx != nullptr) ? (topk_idx + (size_t)t * topk) : nullptr;
    const int n_cand = (idx_row != nullptr) ? topk : (q_pos + 1);
    const int chunk = (n_cand + n_splits - 1) / n_splits;
    const int i0 = sp * chunk;
    const int i1 = min(i0 + chunk, n_cand);
    const __nv_bfloat16* q_tok = Q + (size_t)t * q_stride + (size_t)h0 * 256;
    nc_dsa_mqa_tc_core<true>(
        q_tok, kv_cache, idx_row, nullptr, partial_out, partial_m, partial_l,
        t, h0, h_cnt, n_heads_local, q_pos, i0, i1, kv_mode, sp, n_splits, sp0, tree_anc_mask);
}

// 8a-3. Batched L2-coherent Head-as-M (`HG=16`) TC Split-K MQA (`grid = (M_tot, n_splits, ceil(n_heads_local / 16))`).
extern "C" __global__ __launch_bounds__(128, 3) void nemochonk_dsa_mqa_tc_split_batched(
        const __nv_bfloat16* __restrict__ Q,          // [M_tot, q_stride] BF16
        const uint64_t* __restrict__ kv_ptrs,         // [B] -> [cap, kv_stride]
        const int* __restrict__ topk_idx,             // nullable [M_tot, topk]
        float* __restrict__ partial_out,              // [M_tot, n_heads_local, n_splits, 256]
        float* __restrict__ partial_m,                // [M_tot, n_heads_local, n_splits]
        float* __restrict__ partial_l,                // [M_tot, n_heads_local, n_splits]
        const int* __restrict__ row_lane,             // [M_tot]
        const int* __restrict__ row_pos,              // [M_tot]
        int M_tot, int n_heads_local, int topk, int n_splits, int kv_mode, int q_stride) {
    NC_PDL_ENTRY();
    const int t = blockIdx.x;
    const int sp = blockIdx.y;
    const int h0 = blockIdx.z * 16;
    if (t >= M_tot || sp >= n_splits || h0 >= n_heads_local) return;
    const int h_cnt = min(16, n_heads_local - h0);
    const int q_pos = row_pos[t];
    const uint8_t* kv_cache = reinterpret_cast<const uint8_t*>(kv_ptrs[row_lane[t]]);
    const bool use_tk = (topk_idx != nullptr) && (q_pos + 1 > topk);
    const int n_cand = use_tk ? topk : (q_pos + 1);
    const int chunk = (n_cand + n_splits - 1) / n_splits;
    const int i0 = sp * chunk;
    const int i1 = min(i0 + chunk, n_cand);
    const int* idx_row = use_tk ? (topk_idx + (size_t)t * topk) : nullptr;
    const __nv_bfloat16* q_tok = Q + (size_t)t * q_stride + (size_t)h0 * 256;
    nc_dsa_mqa_tc_core<true>(
        q_tok, kv_cache, idx_row, nullptr, partial_out, partial_m, partial_l,
        t, h0, h_cnt, n_heads_local, q_pos, i0, i1, kv_mode, sp, n_splits);
}

// 8b. Blackwell FP8 `mma.m16n8k32.e4m3.e4m3` Tensor-Core Lightning Indexer scorer (`n_I == 4`, `8`, or `16`)!
//     Each CTA scores `q_per_cta = 16 / n_I` queries (`4` on Nano, `2` on Flash, `1` on 16-head) against
//     persistent 64-key blocks with 2- or 3-shuffle register head reduction (0 barriers after K load!).
// grid: (min(ceil(S_len / 64), 256), ceil(M / (16 / n_I)), 1), block: 128
__device__ __forceinline__ void nc_dsa_idx_score_tc_body(
        const uint8_t* __restrict__ q_fp8,            // [M, n_I, 128] E4M3
        const float* __restrict__ w_eff,              // [M, n_I] F32
        const uint8_t* __restrict__ idx_k_cache,      // [S_len, 132]
        float* __restrict__ scores,                   // [M, S_stride]
        uint32_t* __restrict__ hist_g,                // nullable [M, 256]
        const int* __restrict__ pos_ptr,              // nullable device start_pos
        int M, int n_I, int start_pos, int S_len, int S_stride,
        const uint32_t* __restrict__ tree_anc_mask = nullptr,
        int kv_rank = 0, int kv_world = 1) {
    const int q_per_cta = (n_I == 4) ? 4 : ((n_I == 8) ? 2 : 1);
    const int t0 = blockIdx.y * q_per_cta;
    if (t0 >= M) return;
    const int t_cnt = min(q_per_cta, M - t0);
    const int n_qrows = t_cnt * n_I; // <= 16
    const int sp0 = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    const int g_slen = (pos_ptr != nullptr) ? (sp0 + M) : S_len;
    const int slen = nc_helix_local_count(g_slen, kv_rank, kv_world);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    // Stride 36 (+4 uint32_t pad) -> 0-way SMEM bank conflicts across all 32 warp lanes!
    __shared__ uint32_t s_Q[16][36];
    __shared__ float    s_w[16];
    __shared__ uint32_t s_K[64][36];
    __shared__ float    s_sk[64];
    __shared__ uint32_t s_hist[4][256];

    // Load Q rows (`n_qrows <= 16`) once per CTA + zero histogram bins before shared sync!
    for (int idx = tid; idx < 16 * 32; idx += 128) {
        const int r = idx >> 5;
        const int w4 = idx & 31;
        if (r < n_qrows) {
            const uint8_t* qr = q_fp8 + ((size_t)t0 * n_I + r) * 128;
            s_Q[r][w4] = *reinterpret_cast<const uint32_t*>(qr + w4 * 4);
        } else {
            s_Q[r][w4] = 0u;
        }
    }
    if (tid < 16) {
        s_w[tid] = (tid < n_qrows) ? w_eff[(size_t)t0 * n_I + tid] : 0.0f;
    }
    if (hist_g != nullptr) {
        for (int i = tid; i < t_cnt * 256; i += 128) (&s_hist[0][0])[i] = 0u;
    }
    __syncthreads();

    const float wa = s_w[gid];
    const float wb = s_w[gid + 8];
    const int step = gridDim.x * 64;

    for (int s0 = blockIdx.x * 64; s0 < slen; s0 += step) {
        // Cooperative load of 64 FP8 keys (`2048` uint32_t = 16/thread)
        for (int idx = tid; idx < 64 * 32; idx += 128) {
            const int k = idx >> 5;
            const int w4 = idx & 31;
            const int s = s0 + k;
            if (s < slen) {
                const uint8_t* kc = idx_k_cache + (size_t)s * 132;
                s_K[k][w4] = *reinterpret_cast<const uint32_t*>(kc + w4 * 4);
            } else {
                s_K[k][w4] = 0u;
            }
        }
        if (tid < 64) {
            const int s = s0 + tid;
            s_sk[tid] = (s < slen) ? *reinterpret_cast<const float*>(idx_k_cache + (size_t)s * 132 + 128) : 0.0f;
        }
        __syncthreads();

        // Each warp handles 16 keys (`k_lo = warp * 16`, `k_hi = k_lo + 8`) via 8 FP8 m16n8k32 MMAs!
        const int k_lo = warp * 16;
        const int k_hi = k_lo + 8;
        float d0[4] = {0.f, 0.f, 0.f, 0.f};
        float d1[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            const uint32_t a0 = s_Q[gid][kk + tig];
            const uint32_t a1 = s_Q[gid + 8][kk + tig];
            const uint32_t a2 = s_Q[gid][kk + 4 + tig];
            const uint32_t a3 = s_Q[gid + 8][kk + 4 + tig];
            const uint32_t b00 = s_K[k_lo + gid][kk + tig];
            const uint32_t b01 = s_K[k_lo + gid][kk + 4 + tig];
            const uint32_t b10 = s_K[k_hi + gid][kk + tig];
            const uint32_t b11 = s_K[k_hi + gid][kk + 4 + tig];
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
                : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]),
                  "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01), "r"(b10), "r"(b11)
            );
        }

        // Apply ReLU * w_eff and reduce across heads in registers!
        float v00 = fmaxf(d0[0], 0.0f) * wa;
        float v01 = fmaxf(d0[1], 0.0f) * wa;
        float v02 = fmaxf(d0[2], 0.0f) * wb;
        float v03 = fmaxf(d0[3], 0.0f) * wb;
        float v10 = fmaxf(d1[0], 0.0f) * wa;
        float v11 = fmaxf(d1[1], 0.0f) * wa;
        float v12 = fmaxf(d1[2], 0.0f) * wb;
        float v13 = fmaxf(d1[3], 0.0f) * wb;
        #pragma unroll
        for (int mask = 4; mask <= 8; mask <<= 1) {
            v00 += __shfl_xor_sync(0xFFFFFFFFu, v00, mask);
            v01 += __shfl_xor_sync(0xFFFFFFFFu, v01, mask);
            v02 += __shfl_xor_sync(0xFFFFFFFFu, v02, mask);
            v03 += __shfl_xor_sync(0xFFFFFFFFu, v03, mask);
            v10 += __shfl_xor_sync(0xFFFFFFFFu, v10, mask);
            v11 += __shfl_xor_sync(0xFFFFFFFFu, v11, mask);
            v12 += __shfl_xor_sync(0xFFFFFFFFu, v12, mask);
            v13 += __shfl_xor_sync(0xFFFFFFFFu, v13, mask);
        }
        if (n_I >= 8) {
            v00 += __shfl_xor_sync(0xFFFFFFFFu, v00, 16);
            v01 += __shfl_xor_sync(0xFFFFFFFFu, v01, 16);
            v02 += __shfl_xor_sync(0xFFFFFFFFu, v02, 16);
            v03 += __shfl_xor_sync(0xFFFFFFFFu, v03, 16);
            v10 += __shfl_xor_sync(0xFFFFFFFFu, v10, 16);
            v11 += __shfl_xor_sync(0xFFFFFFFFu, v11, 16);
            v12 += __shfl_xor_sync(0xFFFFFFFFu, v12, 16);
            v13 += __shfl_xor_sync(0xFFFFFFFFu, v13, 16);
        }

        const int s_a0 = s0 + k_lo + 2 * tig;
        const int s_a1 = s_a0 + 1;
        const int s_b0 = s0 + k_hi + 2 * tig;
        const int s_b1 = s_b0 + 1;
        const float ska0 = s_sk[k_lo + 2 * tig];
        const float ska1 = s_sk[k_lo + 2 * tig + 1];
        const float skb0 = s_sk[k_hi + 2 * tig];
        const float skb1 = s_sk[k_hi + 2 * tig + 1];

        auto emit_tc = [&](int ql, int sc_idx, int qp, float val) {
            if (sc_idx < slen) {
                const int g_pos = nc_helix_local_to_global(sc_idx, kv_rank, kv_world);
                const bool causal = (g_pos <= qp) && nc_dsa_tree_ok(g_pos, sp0, t0 + ql, tree_anc_mask);
                scores[(size_t)(t0 + ql) * S_stride + sc_idx] = causal ? val : -INFINITY;
                if (causal && hist_g != nullptr) {
                    atomicAdd(&s_hist[ql][nc_ord_bin(nc_float_to_ord(val))], 1u);
                }
            }
        };

        if (n_I == 4) {
            if (gid == 0 || gid == 4) {
                const int q_lo = (gid >> 2);      // 0 or 1
                const int q_hi = q_lo + 2;        // 2 or 3
                if (q_lo < t_cnt) {
                    const int qpa = sp0 + t0 + q_lo;
                    emit_tc(q_lo, s_a0, qpa, v00 * ska0);
                    emit_tc(q_lo, s_a1, qpa, v01 * ska1);
                    emit_tc(q_lo, s_b0, qpa, v10 * skb0);
                    emit_tc(q_lo, s_b1, qpa, v11 * skb1);
                }
                if (q_hi < t_cnt) {
                    const int qpb = sp0 + t0 + q_hi;
                    emit_tc(q_hi, s_a0, qpb, v02 * ska0);
                    emit_tc(q_hi, s_a1, qpb, v03 * ska1);
                    emit_tc(q_hi, s_b0, qpb, v12 * skb0);
                    emit_tc(q_hi, s_b1, qpb, v13 * skb1);
                }
            }
        } else if (gid == 0) {
            if (n_I == 8) {
                const int qp0 = sp0 + t0;
                emit_tc(0, s_a0, qp0, v00 * ska0);
                emit_tc(0, s_a1, qp0, v01 * ska1);
                emit_tc(0, s_b0, qp0, v10 * skb0);
                emit_tc(0, s_b1, qp0, v11 * skb1);
                if (t_cnt == 2) {
                    const int qp1 = sp0 + t0 + 1;
                    emit_tc(1, s_a0, qp1, v02 * ska0);
                    emit_tc(1, s_a1, qp1, v03 * ska1);
                    emit_tc(1, s_b0, qp1, v12 * skb0);
                    emit_tc(1, s_b1, qp1, v13 * skb1);
                }
            } else {
                const int qp0 = sp0 + t0;
                emit_tc(0, s_a0, qp0, (v00 + v02) * ska0);
                emit_tc(0, s_a1, qp0, (v01 + v03) * ska1);
                emit_tc(0, s_b0, qp0, (v10 + v12) * skb0);
                emit_tc(0, s_b1, qp0, (v11 + v13) * skb1);
            }
        }
        __syncthreads();
    }
    if (hist_g != nullptr) {
        __syncthreads();
        for (int i = tid; i < t_cnt * 256; i += 128) {
            const int ql = i >> 8, bn = i & 255;
            const uint32_t c = s_hist[ql][bn];
            if (c != 0u) atomicAdd(hist_g + (size_t)(t0 + ql) * 256 + bn, c);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_dsa_idx_score_tc(
        const uint8_t* __restrict__ q_fp8,
        const float* __restrict__ w_eff,
        const uint8_t* __restrict__ idx_k_cache,
        float* __restrict__ scores,
        uint32_t* __restrict__ hist_g,
        const int* __restrict__ pos_ptr,
        int M, int n_I, int start_pos, int S_len, int S_stride) {
    NC_PDL_ENTRY();
    nc_dsa_idx_score_tc_body(q_fp8, w_eff, idx_k_cache, scores, hist_g, pos_ptr, M, n_I, start_pos, S_len, S_stride);
}

extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_dsa_idx_score_tc_tree(
        const uint8_t* __restrict__ q_fp8,
        const float* __restrict__ w_eff,
        const uint8_t* __restrict__ idx_k_cache,
        float* __restrict__ scores,
        uint32_t* __restrict__ hist_g,
        const int* __restrict__ pos_ptr,
        int M, int n_I, int start_pos, int S_len, int S_stride,
        const uint32_t* __restrict__ tree_anc_mask) {
    NC_PDL_ENTRY();
    nc_dsa_idx_score_tc_body(q_fp8, w_eff, idx_k_cache, scores, hist_g, pos_ptr, M, n_I, start_pos, S_len, S_stride, tree_anc_mask);
}

// 8c. Wave-4 Wide FP8 `mma.m16n8k32.e4m3.e4m3` Prefill Lightning Indexer (`BQ = 16` queries/CTA!).
//     Loads `s_K[64][36]` ONCE per 16 queries x `NI` heads -> 4x (Nano n_I=4) / 8x (Flash n_I=8) / 16x less DRAM BW,
//     stride-36 bank-conflict-free SMEM, ZERO inner-loop barriers, ZERO inter-lane shuffles, 0 `.local` spills, 100% PDL!
template <int NI>
__device__ __forceinline__ void nc_dsa_idx_score_tc_wide_body(
        const uint8_t* __restrict__ q_fp8,            // [M, NI, 128] E4M3
        const float* __restrict__ w_eff,              // [M, NI] F32
        const uint8_t* __restrict__ idx_k_cache,      // [S_len, 132]
        float* __restrict__ scores,                   // [M, S_stride]
        uint32_t* __restrict__ hist_g,                // nullable [M, 256] (enabled for NI <= 8)
        int M, int start_pos, int S_len, int S_stride,
        const int* __restrict__ pos_ptr = nullptr,
        const uint32_t* __restrict__ tree_anc_mask = nullptr) {
    const int t0 = blockIdx.y * 16;
    if (t0 >= M) return;
    const int t_cnt = min(16, M - t0);
    const int eff_sp = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    const int eff_slen = (pos_ptr != nullptr) ? (eff_sp + M) : S_len;
    const int max_qp = eff_sp + t0 + t_cnt - 1;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    // Static SMEM with bank-conflict-free stride 36:
    //   NI=4 -> 18.9 + 16 = 34.9 KiB | NI=8 -> 28.4 + 16 = 44.4 KiB | NI=16 -> 47.3 KiB (all < 48 KiB!)
    __shared__ uint32_t s_Q[NI][16][36];
    __shared__ float    s_w[NI][16];
    __shared__ uint32_t s_K[64][36];
    __shared__ float    s_sk[64];
    __shared__ uint32_t s_hist[(NI <= 8) ? 16 : 1][(NI <= 8) ? 256 : 1];

    // Load Q[t0..t0+15, 0..NI-1, 0..127] coalesced & transpose into s_Q[h][r][w4] once per CTA!
    for (int idx = tid; idx < NI * 16 * 32; idx += 128) {
        const int w4 = idx & 31;
        const int hr = idx >> 5;
        const int r = hr / NI;
        const int h = hr - r * NI;
        if (r < t_cnt) {
            const uint8_t* qr = q_fp8 + ((size_t)(t0 + r) * NI + h) * 128;
            s_Q[h][r][w4] = *reinterpret_cast<const uint32_t*>(qr + w4 * 4);
        } else {
            s_Q[h][r][w4] = 0u;
        }
    }
    for (int idx = tid; idx < NI * 16; idx += 128) {
        const int r = idx / NI;
        const int h = idx - r * NI;
        s_w[h][r] = (r < t_cnt) ? w_eff[(size_t)(t0 + r) * NI + h] : 0.0f;
    }
    if constexpr (NI <= 8) {
        if (hist_g != nullptr) {
            for (int idx = tid; idx < t_cnt * 256; idx += 128) (&s_hist[0][0])[idx] = 0u;
        }
    }
    __syncthreads();

    const int k_lo = warp * 16;
    const int k_hi = k_lo + 8;
    const int step = gridDim.x * 64;
    const int ta = t0 + gid;
    const int tb = t0 + gid + 8;

    for (int s0 = blockIdx.x * 64; s0 < eff_slen; s0 += step) {
        // Fast causal skip for strictly upper-triangular K tiles (s0 > max_qp)
        if (s0 > max_qp) {
            const int s_end = min(s0 + 64, eff_slen);
            const int s_cnt = s_end - s0;
            for (int idx = tid; idx < t_cnt * s_cnt; idx += 128) {
                const int r = idx / s_cnt;
                const int ds = idx - r * s_cnt;
                scores[(size_t)(t0 + r) * S_stride + (s0 + ds)] = -INFINITY;
            }
            continue;
        }

        // Cooperative load of 64 FP8 keys ONCE across all 16 queries x NI heads!
        for (int idx = tid; idx < 64 * 32; idx += 128) {
            const int k = idx >> 5;
            const int w4 = idx & 31;
            const int s = s0 + k;
            if (s < eff_slen) {
                const uint8_t* kc = idx_k_cache + (size_t)s * 132;
                s_K[k][w4] = *reinterpret_cast<const uint32_t*>(kc + w4 * 4);
            } else {
                s_K[k][w4] = 0u;
            }
        }
        if (tid < 64) {
            const int s = s0 + tid;
            s_sk[tid] = (s < eff_slen) ? *reinterpret_cast<const float*>(idx_k_cache + (size_t)s * 132 + 128) : 0.0f;
        }
        __syncthreads();

        float tot0[4] = {0.f, 0.f, 0.f, 0.f};
        float tot1[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll 1
        for (int h = 0; h < NI; ++h) {
            float d0[4] = {0.f, 0.f, 0.f, 0.f};
            float d1[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {
                const uint32_t a0 = s_Q[h][gid][kk + tig];
                const uint32_t a1 = s_Q[h][gid + 8][kk + tig];
                const uint32_t a2 = s_Q[h][gid][kk + 4 + tig];
                const uint32_t a3 = s_Q[h][gid + 8][kk + 4 + tig];
                const uint32_t b00 = s_K[k_lo + gid][kk + tig];
                const uint32_t b01 = s_K[k_lo + gid][kk + 4 + tig];
                const uint32_t b10 = s_K[k_hi + gid][kk + tig];
                const uint32_t b11 = s_K[k_hi + gid][kk + 4 + tig];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
                    : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]),
                      "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01), "r"(b10), "r"(b11)
                );
            }
            const float wa = s_w[h][gid];
            const float wb = s_w[h][gid + 8];
            tot0[0] = fmaf(fmaxf(d0[0], 0.0f), wa, tot0[0]);
            tot0[1] = fmaf(fmaxf(d0[1], 0.0f), wa, tot0[1]);
            tot0[2] = fmaf(fmaxf(d0[2], 0.0f), wb, tot0[2]);
            tot0[3] = fmaf(fmaxf(d0[3], 0.0f), wb, tot0[3]);
            tot1[0] = fmaf(fmaxf(d1[0], 0.0f), wa, tot1[0]);
            tot1[1] = fmaf(fmaxf(d1[1], 0.0f), wa, tot1[1]);
            tot1[2] = fmaf(fmaxf(d1[2], 0.0f), wb, tot1[2]);
            tot1[3] = fmaf(fmaxf(d1[3], 0.0f), wb, tot1[3]);
        }

        const int s_a0 = s0 + k_lo + 2 * tig;
        const int s_a1 = s_a0 + 1;
        const int s_b0 = s0 + k_hi + 2 * tig;
        const int s_b1 = s_b0 + 1;
        const float ska0 = s_sk[k_lo + 2 * tig];
        const float ska1 = s_sk[k_lo + 2 * tig + 1];
        const float skb0 = s_sk[k_hi + 2 * tig];
        const float skb1 = s_sk[k_hi + 2 * tig + 1];

        auto emit_w = [&](int ql, int sc_idx, int qp, float val) {
            if (sc_idx < eff_slen) {
                const bool causal = (sc_idx <= qp) && nc_dsa_tree_ok(sc_idx, eff_sp, t0 + ql, tree_anc_mask);
                scores[(size_t)(t0 + ql) * S_stride + sc_idx] = causal ? val : -INFINITY;
                if (causal && hist_g != nullptr) {
                    const int bn = nc_ord_bin(nc_float_to_ord(val));
                    if constexpr (NI <= 8) {
                        atomicAdd(&s_hist[ql][bn], 1u);
                    } else {
                        atomicAdd(hist_g + (size_t)(t0 + ql) * 256 + bn, 1u);
                    }
                }
            }
        };

        if (gid < t_cnt) {
            const int qpa = eff_sp + ta;
            emit_w(gid, s_a0, qpa, tot0[0] * ska0);
            emit_w(gid, s_a1, qpa, tot0[1] * ska1);
            emit_w(gid, s_b0, qpa, tot1[0] * skb0);
            emit_w(gid, s_b1, qpa, tot1[1] * skb1);
        }
        if (gid + 8 < t_cnt) {
            const int qpb = eff_sp + tb;
            emit_w(gid + 8, s_a0, qpb, tot0[2] * ska0);
            emit_w(gid + 8, s_a1, qpb, tot0[3] * ska1);
            emit_w(gid + 8, s_b0, qpb, tot1[2] * skb0);
            emit_w(gid + 8, s_b1, qpb, tot1[3] * skb1);
        }
        __syncthreads();
    }
    if constexpr (NI <= 8) {
        if (hist_g != nullptr) {
            __syncthreads();
            for (int idx = tid; idx < t_cnt * 256; idx += 128) {
                const int ql = idx >> 8, bn = idx & 255;
                const uint32_t c = s_hist[ql][bn];
                if (c != 0u) atomicAdd(hist_g + (size_t)(t0 + ql) * 256 + bn, c);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_dsa_idx_score_tc_wide_h4(
        const uint8_t* __restrict__ q_fp8,
        const float* __restrict__ w_eff,
        const uint8_t* __restrict__ idx_k_cache,
        float* __restrict__ scores,
        uint32_t* __restrict__ hist_g,
        int M, int start_pos, int S_len, int S_stride) {
    NC_PDL_ENTRY();
    nc_dsa_idx_score_tc_wide_body<4>(q_fp8, w_eff, idx_k_cache, scores, hist_g, M, start_pos, S_len, S_stride);
}

extern "C" __global__ __launch_bounds__(128, 3) void nemochonk_dsa_idx_score_tc_wide_h8(
        const uint8_t* __restrict__ q_fp8,
        const float* __restrict__ w_eff,
        const uint8_t* __restrict__ idx_k_cache,
        float* __restrict__ scores,
        uint32_t* __restrict__ hist_g,
        int M, int start_pos, int S_len, int S_stride) {
    NC_PDL_ENTRY();
    nc_dsa_idx_score_tc_wide_body<8>(q_fp8, w_eff, idx_k_cache, scores, hist_g, M, start_pos, S_len, S_stride);
}

extern "C" __global__ __launch_bounds__(128, 1) void nemochonk_dsa_idx_score_tc_wide_h16(
        const uint8_t* __restrict__ q_fp8,
        const float* __restrict__ w_eff,
        const uint8_t* __restrict__ idx_k_cache,
        float* __restrict__ scores,
        uint32_t* __restrict__ hist_g,
        int M, int start_pos, int S_len, int S_stride) {
    NC_PDL_ENTRY();
    nc_dsa_idx_score_tc_wide_body<16>(q_fp8, w_eff, idx_k_cache, scores, hist_g, M, start_pos, S_len, S_stride);
}

extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_dsa_idx_score_tc_wide_tree_h4(
        const uint8_t* __restrict__ q_fp8,
        const float* __restrict__ w_eff,
        const uint8_t* __restrict__ idx_k_cache,
        float* __restrict__ scores,
        uint32_t* __restrict__ hist_g,
        const int* __restrict__ pos_ptr,
        int M, int start_pos, int S_len, int S_stride,
        const uint32_t* __restrict__ tree_anc_mask) {
    NC_PDL_ENTRY();
    nc_dsa_idx_score_tc_wide_body<4>(
        q_fp8, w_eff, idx_k_cache, scores, hist_g, M, start_pos, S_len, S_stride, pos_ptr, tree_anc_mask);
}

extern "C" __global__ __launch_bounds__(128, 3) void nemochonk_dsa_idx_score_tc_wide_tree_h8(
        const uint8_t* __restrict__ q_fp8,
        const float* __restrict__ w_eff,
        const uint8_t* __restrict__ idx_k_cache,
        float* __restrict__ scores,
        uint32_t* __restrict__ hist_g,
        const int* __restrict__ pos_ptr,
        int M, int start_pos, int S_len, int S_stride,
        const uint32_t* __restrict__ tree_anc_mask) {
    NC_PDL_ENTRY();
    nc_dsa_idx_score_tc_wide_body<8>(
        q_fp8, w_eff, idx_k_cache, scores, hist_g, M, start_pos, S_len, S_stride, pos_ptr, tree_anc_mask);
}

extern "C" __global__ __launch_bounds__(128, 1) void nemochonk_dsa_idx_score_tc_wide_tree_h16(
        const uint8_t* __restrict__ q_fp8,
        const float* __restrict__ w_eff,
        const uint8_t* __restrict__ idx_k_cache,
        float* __restrict__ scores,
        uint32_t* __restrict__ hist_g,
        const int* __restrict__ pos_ptr,
        int M, int start_pos, int S_len, int S_stride,
        const uint32_t* __restrict__ tree_anc_mask) {
    NC_PDL_ENTRY();
    nc_dsa_idx_score_tc_wide_body<16>(
        q_fp8, w_eff, idx_k_cache, scores, hist_g, M, start_pos, S_len, S_stride, pos_ptr, tree_anc_mask);
}

// 8d. Same-lane Wide Batched FP8 TC Indexer (`ST-ATTN-043`):
//     Scores contiguous verify/prefill rows `[r0 .. r0 + rlen)` within lane `b` (`idx_k_ptrs[b]`),
//     sharing `s_K[64][36]` across up to 16 tokens in one CTA! grid = (gx, B, 1), block = 128
template <int NI>
__device__ __forceinline__ void nc_dsa_idx_score_tc_batched_lane_body(
        const uint8_t* __restrict__ q_fp8,
        const float* __restrict__ w_eff,
        const uint64_t* __restrict__ idx_k_ptrs,
        float* __restrict__ scores,
        uint32_t* __restrict__ hist_g,
        const int* __restrict__ lane_starts,
        const int* __restrict__ lane_lens,
        const int* __restrict__ row_pos,
        int B, int topk, int s0_start, int S_stride) {
    const int b = blockIdx.y;
    if (b >= B) return;
    const int r0 = lane_starts[b];
    const int rlen = lane_lens[b];
    if (rlen <= 0) return;
    const int end_qp = row_pos[r0 + rlen - 1];
    if (end_qp + 1 <= topk) return;
    const int slen = end_qp + 1;
    if (s0_start >= slen) return;
    const uint8_t* idx_k_cache = reinterpret_cast<const uint8_t*>(idx_k_ptrs[b]);
    if (idx_k_cache == nullptr) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int k_lo = warp * 16;
    const int k_hi = k_lo + 8;
    const int step = gridDim.x * 64;

    __shared__ uint32_t s_Q[NI][16][36];
    __shared__ float    s_w[NI][16];
    __shared__ int      s_qp[16];
    __shared__ uint32_t s_K[64][36];
    __shared__ float    s_sk[64];
    __shared__ uint32_t s_hist[(NI <= 8) ? 16 : 1][(NI <= 8) ? 256 : 1];

    for (int sub = 0; sub < rlen; sub += 16) {
        const int t0 = r0 + sub;
        const int t_cnt = min(16, rlen - sub);
        const int max_qp = row_pos[t0 + t_cnt - 1];
        if (max_qp + 1 <= topk || s0_start >= max_qp + 1) continue;

        for (int idx = tid; idx < NI * 16 * 32; idx += 128) {
            const int w4 = idx & 31;
            const int hr = idx >> 5;
            const int r = hr / NI;
            const int h = hr - r * NI;
            if (r < t_cnt) {
                const uint8_t* qr = q_fp8 + ((size_t)(t0 + r) * NI + h) * 128;
                s_Q[h][r][w4] = *reinterpret_cast<const uint32_t*>(qr + w4 * 4);
            } else {
                s_Q[h][r][w4] = 0u;
            }
        }
        for (int idx = tid; idx < NI * 16; idx += 128) {
            const int r = idx / NI;
            const int h = idx - r * NI;
            s_w[h][r] = (r < t_cnt) ? w_eff[(size_t)(t0 + r) * NI + h] : 0.0f;
        }
        if (tid < 16) s_qp[tid] = (tid < t_cnt) ? row_pos[t0 + tid] : -1;
        if constexpr (NI <= 8) {
            if (hist_g != nullptr) {
                for (int idx = tid; idx < t_cnt * 256; idx += 128) (&s_hist[0][0])[idx] = 0u;
            }
        }
        __syncthreads();

        const int local_slen = max_qp + 1;
        for (int s0 = s0_start + blockIdx.x * 64; s0 < local_slen; s0 += step) {
            for (int idx = tid; idx < 64 * 32; idx += 128) {
                const int k = idx >> 5;
                const int w4 = idx & 31;
                const int s = s0 + k;
                if (s < local_slen) {
                    const uint8_t* kc = idx_k_cache + (size_t)s * 132;
                    s_K[k][w4] = *reinterpret_cast<const uint32_t*>(kc + w4 * 4);
                } else {
                    s_K[k][w4] = 0u;
                }
            }
            if (tid < 64) {
                const int s = s0 + tid;
                s_sk[tid] = (s < local_slen) ? *reinterpret_cast<const float*>(idx_k_cache + (size_t)s * 132 + 128) : 0.0f;
            }
            __syncthreads();

            float tot0[4] = {0.f, 0.f, 0.f, 0.f};
            float tot1[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll 1
            for (int h = 0; h < NI; ++h) {
                float d0[4] = {0.f, 0.f, 0.f, 0.f};
                float d1[4] = {0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int kk = 0; kk < 32; kk += 8) {
                    const uint32_t a0 = s_Q[h][gid][kk + tig];
                    const uint32_t a1 = s_Q[h][gid + 8][kk + tig];
                    const uint32_t a2 = s_Q[h][gid][kk + 4 + tig];
                    const uint32_t a3 = s_Q[h][gid + 8][kk + 4 + tig];
                    const uint32_t b00 = s_K[k_lo + gid][kk + tig];
                    const uint32_t b01 = s_K[k_lo + gid][kk + 4 + tig];
                    const uint32_t b10 = s_K[k_hi + gid][kk + tig];
                    const uint32_t b11 = s_K[k_hi + gid][kk + 4 + tig];
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
                        : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]),
                          "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01), "r"(b10), "r"(b11)
                    );
                }
                const float wa = s_w[h][gid];
                const float wb = s_w[h][gid + 8];
                tot0[0] = fmaf(fmaxf(d0[0], 0.0f), wa, tot0[0]);
                tot0[1] = fmaf(fmaxf(d0[1], 0.0f), wa, tot0[1]);
                tot0[2] = fmaf(fmaxf(d0[2], 0.0f), wb, tot0[2]);
                tot0[3] = fmaf(fmaxf(d0[3], 0.0f), wb, tot0[3]);
                tot1[0] = fmaf(fmaxf(d1[0], 0.0f), wa, tot1[0]);
                tot1[1] = fmaf(fmaxf(d1[1], 0.0f), wa, tot1[1]);
                tot1[2] = fmaf(fmaxf(d1[2], 0.0f), wb, tot1[2]);
                tot1[3] = fmaf(fmaxf(d1[3], 0.0f), wb, tot1[3]);
            }

            const int s_a0 = s0 + k_lo + 2 * tig;
            const int s_a1 = s_a0 + 1;
            const int s_b0 = s0 + k_hi + 2 * tig;
            const int s_b1 = s_b0 + 1;
            const float ska0 = s_sk[k_lo + 2 * tig];
            const float ska1 = s_sk[k_lo + 2 * tig + 1];
            const float skb0 = s_sk[k_hi + 2 * tig];
            const float skb1 = s_sk[k_hi + 2 * tig + 1];

            auto emit_bl = [&](int ql, int sc_idx, int qp, float val) {
                if (qp + 1 > topk && sc_idx <= qp) {
                    scores[(size_t)(t0 + ql) * S_stride + sc_idx] = val;
                    if (hist_g != nullptr) {
                        const int bn = nc_ord_bin(nc_float_to_ord(val));
                        if constexpr (NI <= 8) {
                            atomicAdd(&s_hist[ql][bn], 1u);
                        } else {
                            atomicAdd(hist_g + (size_t)(t0 + ql) * 256 + bn, 1u);
                        }
                    }
                } else if (sc_idx < local_slen && qp + 1 > topk) {
                    scores[(size_t)(t0 + ql) * S_stride + sc_idx] = -INFINITY;
                }
            };
            if (gid < t_cnt) {
                const int qpa = s_qp[gid];
                emit_bl(gid, s_a0, qpa, tot0[0] * ska0);
                emit_bl(gid, s_a1, qpa, tot0[1] * ska1);
                emit_bl(gid, s_b0, qpa, tot1[0] * skb0);
                emit_bl(gid, s_b1, qpa, tot1[1] * skb1);
            }
            if (gid + 8 < t_cnt) {
                const int qpb = s_qp[gid + 8];
                emit_bl(gid + 8, s_a0, qpb, tot0[2] * ska0);
                emit_bl(gid + 8, s_a1, qpb, tot0[3] * ska1);
                emit_bl(gid + 8, s_b0, qpb, tot1[2] * skb0);
                emit_bl(gid + 8, s_b1, qpb, tot1[3] * skb1);
            }
            __syncthreads();
        }
        if constexpr (NI <= 8) {
            if (hist_g != nullptr) {
                __syncthreads();
                for (int idx = tid; idx < t_cnt * 256; idx += 128) {
                    const int ql = idx >> 8, bn = idx & 255;
                    const uint32_t c = s_hist[ql][bn];
                    if (c != 0u) atomicAdd(hist_g + (size_t)(t0 + ql) * 256 + bn, c);
                }
                __syncthreads();
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_dsa_idx_score_tc_batched_lane_h4(
        const uint8_t* __restrict__ q_fp8, const float* __restrict__ w_eff,
        const uint64_t* __restrict__ idx_k_ptrs, float* __restrict__ scores,
        uint32_t* __restrict__ hist_g, const int* __restrict__ lane_starts,
        const int* __restrict__ lane_lens, const int* __restrict__ row_pos,
        int B, int topk, int s0_start, int S_stride) {
    NC_PDL_ENTRY();
    nc_dsa_idx_score_tc_batched_lane_body<4>(
        q_fp8, w_eff, idx_k_ptrs, scores, hist_g, lane_starts, lane_lens, row_pos, B, topk, s0_start, S_stride);
}

extern "C" __global__ __launch_bounds__(128, 3) void nemochonk_dsa_idx_score_tc_batched_lane_h8(
        const uint8_t* __restrict__ q_fp8, const float* __restrict__ w_eff,
        const uint64_t* __restrict__ idx_k_ptrs, float* __restrict__ scores,
        uint32_t* __restrict__ hist_g, const int* __restrict__ lane_starts,
        const int* __restrict__ lane_lens, const int* __restrict__ row_pos,
        int B, int topk, int s0_start, int S_stride) {
    NC_PDL_ENTRY();
    nc_dsa_idx_score_tc_batched_lane_body<8>(
        q_fp8, w_eff, idx_k_ptrs, scores, hist_g, lane_starts, lane_lens, row_pos, B, topk, s0_start, S_stride);
}

extern "C" __global__ __launch_bounds__(128, 1) void nemochonk_dsa_idx_score_tc_batched_lane_h16(
        const uint8_t* __restrict__ q_fp8, const float* __restrict__ w_eff,
        const uint64_t* __restrict__ idx_k_ptrs, float* __restrict__ scores,
        uint32_t* __restrict__ hist_g, const int* __restrict__ lane_starts,
        const int* __restrict__ lane_lens, const int* __restrict__ row_pos,
        int B, int topk, int s0_start, int S_stride) {
    NC_PDL_ENTRY();
    nc_dsa_idx_score_tc_batched_lane_body<16>(
        q_fp8, w_eff, idx_k_ptrs, scores, hist_g, lane_starts, lane_lens, row_pos, B, topk, s0_start, S_stride);
}

// =============================================================================
// 9. Phase 1 Persistent FP8 TC Batched Indexer, Hydragen Shared-Prefix Sweep,
//    & Certified Lossless Box + Cauchy-Schwarz Ball Page Pruning (`ST-ATTN-034/035/041/075`)
// =============================================================================

#define NC_DSA_PAGE_SIZE 256
#define NC_DSA_BND_STRIDE 512
#define NC_DSA_N_SEED 16

// Shared core scoring one 64-key chunk `s0` for `t_cnt <= 16/n_I` contiguous rows sharing `idx_k_cache`
__device__ __forceinline__ void nc_dsa_idx_score_tc_chunk_row(
        const uint32_t (*s_Q)[36],
        const uint32_t (*s_K)[36],
        const float* __restrict__ s_sk,
        float wa, float wb, int s0, int slen, int n_I,
        const int* __restrict__ q_pos_arr, int t0, int t_cnt,
        float* __restrict__ scores, int S_stride,
        uint32_t (*s_hist)[256], uint32_t* __restrict__ hist_g, int tid_row_mode) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int k_lo = warp * 16;
    const int k_hi = k_lo + 8;

    float d0[4] = {0.f, 0.f, 0.f, 0.f};
    float d1[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {
        const uint32_t a0 = s_Q[gid][kk + tig];
        const uint32_t a1 = s_Q[gid + 8][kk + tig];
        const uint32_t a2 = s_Q[gid][kk + 4 + tig];
        const uint32_t a3 = s_Q[gid + 8][kk + 4 + tig];
        const uint32_t b00 = s_K[k_lo + gid][kk + tig];
        const uint32_t b01 = s_K[k_lo + gid][kk + 4 + tig];
        const uint32_t b10 = s_K[k_hi + gid][kk + tig];
        const uint32_t b11 = s_K[k_hi + gid][kk + 4 + tig];
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
            : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]),
              "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01), "r"(b10), "r"(b11)
        );
    }

    float v00 = fmaxf(d0[0], 0.0f) * wa;
    float v01 = fmaxf(d0[1], 0.0f) * wa;
    float v02 = fmaxf(d0[2], 0.0f) * wb;
    float v03 = fmaxf(d0[3], 0.0f) * wb;
    float v10 = fmaxf(d1[0], 0.0f) * wa;
    float v11 = fmaxf(d1[1], 0.0f) * wa;
    float v12 = fmaxf(d1[2], 0.0f) * wb;
    float v13 = fmaxf(d1[3], 0.0f) * wb;
    #pragma unroll
    for (int mask = 4; mask <= 8; mask <<= 1) {
        v00 += __shfl_xor_sync(0xFFFFFFFFu, v00, mask);
        v01 += __shfl_xor_sync(0xFFFFFFFFu, v01, mask);
        v02 += __shfl_xor_sync(0xFFFFFFFFu, v02, mask);
        v03 += __shfl_xor_sync(0xFFFFFFFFu, v03, mask);
        v10 += __shfl_xor_sync(0xFFFFFFFFu, v10, mask);
        v11 += __shfl_xor_sync(0xFFFFFFFFu, v11, mask);
        v12 += __shfl_xor_sync(0xFFFFFFFFu, v12, mask);
        v13 += __shfl_xor_sync(0xFFFFFFFFu, v13, mask);
    }
    if (n_I >= 8) {
        v00 += __shfl_xor_sync(0xFFFFFFFFu, v00, 16);
        v01 += __shfl_xor_sync(0xFFFFFFFFu, v01, 16);
        v02 += __shfl_xor_sync(0xFFFFFFFFu, v02, 16);
        v03 += __shfl_xor_sync(0xFFFFFFFFu, v03, 16);
        v10 += __shfl_xor_sync(0xFFFFFFFFu, v10, 16);
        v11 += __shfl_xor_sync(0xFFFFFFFFu, v11, 16);
        v12 += __shfl_xor_sync(0xFFFFFFFFu, v12, 16);
        v13 += __shfl_xor_sync(0xFFFFFFFFu, v13, 16);
    }

    const int s_a0 = s0 + k_lo + 2 * tig;
    const int s_a1 = s_a0 + 1;
    const int s_b0 = s0 + k_hi + 2 * tig;
    const int s_b1 = s_b0 + 1;
    const float ska0 = s_sk[k_lo + 2 * tig];
    const float ska1 = s_sk[k_lo + 2 * tig + 1];
    const float skb0 = s_sk[k_hi + 2 * tig];
    const float skb1 = s_sk[k_hi + 2 * tig + 1];

    auto emit_tc = [&](int ql, int sc_idx, int qp, float val) {
        if (sc_idx < slen) {
            const bool causal = (sc_idx <= qp);
            scores[(size_t)(t0 + ql) * S_stride + sc_idx] = causal ? val : -INFINITY;
            if (causal && hist_g != nullptr && s_hist != nullptr) {
                atomicAdd(&s_hist[ql][nc_ord_bin(nc_float_to_ord(val))], 1u);
            }
        }
    };

    if (tid_row_mode) {
        // Single-query batched row (`t_cnt == 1`): handle n_I=4, 8, or 16
        if (gid == 0) {
            const int qp = q_pos_arr[0];
            if (n_I <= 8) {
                emit_tc(0, s_a0, qp, v00 * ska0);
                emit_tc(0, s_a1, qp, v01 * ska1);
                emit_tc(0, s_b0, qp, v10 * skb0);
                emit_tc(0, s_b1, qp, v11 * skb1);
            } else {
                emit_tc(0, s_a0, qp, (v00 + v02) * ska0);
                emit_tc(0, s_a1, qp, (v01 + v03) * ska1);
                emit_tc(0, s_b0, qp, (v10 + v12) * skb0);
                emit_tc(0, s_b1, qp, (v11 + v13) * skb1);
            }
        }
    } else if (n_I == 4) {
        if (gid == 0 || gid == 4) {
            const int q_lo = (gid >> 2);
            const int q_hi = q_lo + 2;
            if (q_lo < t_cnt) {
                const int qpa = q_pos_arr[q_lo];
                emit_tc(q_lo, s_a0, qpa, v00 * ska0);
                emit_tc(q_lo, s_a1, qpa, v01 * ska1);
                emit_tc(q_lo, s_b0, qpa, v10 * skb0);
                emit_tc(q_lo, s_b1, qpa, v11 * skb1);
            }
            if (q_hi < t_cnt) {
                const int qpb = q_pos_arr[q_hi];
                emit_tc(q_hi, s_a0, qpb, v02 * ska0);
                emit_tc(q_hi, s_a1, qpb, v03 * ska1);
                emit_tc(q_hi, s_b0, qpb, v12 * skb0);
                emit_tc(q_hi, s_b1, qpb, v13 * skb1);
            }
        }
    } else if (gid == 0) {
        if (n_I == 8) {
            emit_tc(0, s_a0, q_pos_arr[0], v00 * ska0);
            emit_tc(0, s_a1, q_pos_arr[0], v01 * ska1);
            emit_tc(0, s_b0, q_pos_arr[0], v10 * skb0);
            emit_tc(0, s_b1, q_pos_arr[0], v11 * skb1);
            if (t_cnt == 2) {
                emit_tc(1, s_a0, q_pos_arr[1], v02 * ska0);
                emit_tc(1, s_a1, q_pos_arr[1], v03 * ska1);
                emit_tc(1, s_b0, q_pos_arr[1], v12 * skb0);
                emit_tc(1, s_b1, q_pos_arr[1], v13 * skb1);
            }
        } else {
            emit_tc(0, s_a0, q_pos_arr[0], (v00 + v02) * ska0);
            emit_tc(0, s_a1, q_pos_arr[0], (v01 + v03) * ska1);
            emit_tc(0, s_b0, q_pos_arr[0], (v10 + v12) * skb0);
            emit_tc(0, s_b1, q_pos_arr[0], (v11 + v13) * skb1);
        }
    }
}

// 9a. Persistent FP8 `m16n8k32` TC Batched Indexer (`ST-ATTN-035`, `ST-ATTN-075`, supports `s0_start` for Hydragen suffix!).
//     grid = (gx_persist, M_tot, 1), block = 128
extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_dsa_idx_score_tc_batched(
        const uint8_t* __restrict__ q_fp8,            // [M_tot, n_I, 128]
        const float* __restrict__ w_eff,              // [M_tot, n_I]
        const uint64_t* __restrict__ idx_k_ptrs,      // [B] -> [cap, 132]
        float* __restrict__ scores,                   // [M_tot, S_stride]
        uint32_t* __restrict__ hist_g,                // nullable [M_tot, 256]
        const int* __restrict__ row_lane,             // [M_tot]
        const int* __restrict__ row_pos,              // [M_tot]
        int M_tot, int n_I, int topk, int s0_start, int S_stride) {
    NC_PDL_ENTRY();
    const int t = blockIdx.y;
    if (t >= M_tot) return;
    const int q_pos = row_pos[t];
    if (q_pos + 1 <= topk) return;
    const int slen = q_pos + 1;
    if (s0_start >= slen) return;
    const uint8_t* idx_k_cache = reinterpret_cast<const uint8_t*>(idx_k_ptrs[row_lane[t]]);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int gid = lane >> 2;

    __shared__ uint32_t s_Q[16][36];
    __shared__ float    s_w[16];
    __shared__ uint32_t s_K[64][36];
    __shared__ float    s_sk[64];
    __shared__ uint32_t s_hist[1][256];

    for (int idx = tid; idx < n_I * 32; idx += 128) {
        const int r = idx >> 5;
        const int w4 = idx & 31;
        const uint8_t* qr = q_fp8 + ((size_t)t * n_I + r) * 128;
        s_Q[r][w4] = *reinterpret_cast<const uint32_t*>(qr + w4 * 4);
    }
    if (n_I < 16) {
        for (int idx = tid + n_I * 32; idx < 16 * 32; idx += 128) {
            s_Q[idx >> 5][idx & 31] = 0u;
        }
    }
    if (tid < 16) s_w[tid] = (tid < n_I) ? w_eff[(size_t)t * n_I + tid] : 0.0f;
    if (hist_g != nullptr) {
        for (int i = tid; i < 256; i += 128) s_hist[0][i] = 0u;
    }
    __syncthreads();

    const float wa = s_w[gid];
    const float wb = s_w[gid + 8];
    const int step = gridDim.x * 64;

    for (int s0 = s0_start + blockIdx.x * 64; s0 < slen; s0 += step) {
        for (int idx = tid; idx < 64 * 32; idx += 128) {
            const int k = idx >> 5;
            const int w4 = idx & 31;
            const int s = s0 + k;
            if (s < slen) {
                const uint8_t* kc = idx_k_cache + (size_t)s * 132;
                s_K[k][w4] = *reinterpret_cast<const uint32_t*>(kc + w4 * 4);
            } else {
                s_K[k][w4] = 0u;
            }
        }
        if (tid < 64) {
            const int s = s0 + tid;
            s_sk[tid] = (s < slen) ? *reinterpret_cast<const float*>(idx_k_cache + (size_t)s * 132 + 128) : 0.0f;
        }
        __syncthreads();

        nc_dsa_idx_score_tc_chunk_row(
            s_Q, s_K, s_sk, wa, wb, s0, slen, n_I,
            &q_pos, t, 1, scores, S_stride, s_hist, hist_g, 1);
        __syncthreads();
    }
    if (hist_g != nullptr) {
        __syncthreads();
        for (int i = tid; i < 256; i += 128) {
            const uint32_t c = s_hist[0][i];
            if (c != 0u) atomicAdd(hist_g + (size_t)t * 256 + i, c);
        }
    }
}

// 9b. Hydragen Wide Shared-Prefix Batched Indexer (`ST-ATTN-041`):
//     Sweeps `[0 .. shared_len)` ONCE across up to `BQ=16` queries sharing bitwise-identical prefix `idx_k_cache`!
template <int NI>
__device__ __forceinline__ void nc_dsa_idx_score_tc_wide_shared_body(
        const uint8_t* __restrict__ q_fp8,
        const float* __restrict__ w_eff,
        const uint8_t* __restrict__ shared_idx_k_cache,
        float* __restrict__ scores,
        uint32_t* __restrict__ hist_g,
        const int* __restrict__ row_pos,
        int M_tot, int topk, int shared_len, int S_stride) {
    const int t0 = blockIdx.y * 16;
    if (t0 >= M_tot) return;
    const int t_cnt = min(16, M_tot - t0);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    __shared__ uint32_t s_Q[NI][16][36];
    __shared__ float    s_w[NI][16];
    __shared__ uint32_t s_K[64][36];
    __shared__ float    s_sk[64];
    __shared__ int      s_rpos[16];
    __shared__ uint32_t s_hist[(NI <= 8) ? 16 : 1][(NI <= 8) ? 256 : 1];

    if (tid < 16) s_rpos[tid] = (tid < t_cnt) ? row_pos[t0 + tid] : -1;
    for (int idx = tid; idx < NI * 16 * 32; idx += 128) {
        const int w4 = idx & 31;
        const int hr = idx >> 5;
        const int r = hr / NI;
        const int h = hr - r * NI;
        if (r < t_cnt && row_pos[t0 + r] + 1 > topk) {
            const uint8_t* qr = q_fp8 + ((size_t)(t0 + r) * NI + h) * 128;
            s_Q[h][r][w4] = *reinterpret_cast<const uint32_t*>(qr + w4 * 4);
        } else {
            s_Q[h][r][w4] = 0u;
        }
    }
    for (int idx = tid; idx < NI * 16; idx += 128) {
        const int r = idx / NI;
        const int h = idx - r * NI;
        s_w[h][r] = (r < t_cnt && row_pos[t0 + r] + 1 > topk) ? w_eff[(size_t)(t0 + r) * NI + h] : 0.0f;
    }
    if constexpr (NI <= 8) {
        if (hist_g != nullptr) {
            for (int idx = tid; idx < t_cnt * 256; idx += 128) (&s_hist[0][0])[idx] = 0u;
        }
    }
    __syncthreads();

    const int k_lo = warp * 16;
    const int k_hi = k_lo + 8;
    const int step = gridDim.x * 64;

    for (int s0 = blockIdx.x * 64; s0 < shared_len; s0 += step) {
        for (int idx = tid; idx < 64 * 32; idx += 128) {
            const int k = idx >> 5;
            const int w4 = idx & 31;
            const int s = s0 + k;
            if (s < shared_len) {
                const uint8_t* kc = shared_idx_k_cache + (size_t)s * 132;
                s_K[k][w4] = *reinterpret_cast<const uint32_t*>(kc + w4 * 4);
            } else {
                s_K[k][w4] = 0u;
            }
        }
        if (tid < 64) {
            const int s = s0 + tid;
            s_sk[tid] = (s < shared_len) ? *reinterpret_cast<const float*>(shared_idx_k_cache + (size_t)s * 132 + 128) : 0.0f;
        }
        __syncthreads();

        float tot0[4] = {0.f, 0.f, 0.f, 0.f};
        float tot1[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll 1
        for (int h = 0; h < NI; ++h) {
            float d0[4] = {0.f, 0.f, 0.f, 0.f};
            float d1[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {
                const uint32_t a0 = s_Q[h][gid][kk + tig];
                const uint32_t a1 = s_Q[h][gid + 8][kk + tig];
                const uint32_t a2 = s_Q[h][gid][kk + 4 + tig];
                const uint32_t a3 = s_Q[h][gid + 8][kk + 4 + tig];
                const uint32_t b00 = s_K[k_lo + gid][kk + tig];
                const uint32_t b01 = s_K[k_lo + gid][kk + 4 + tig];
                const uint32_t b10 = s_K[k_hi + gid][kk + tig];
                const uint32_t b11 = s_K[k_hi + gid][kk + 4 + tig];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
                    : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]),
                      "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01), "r"(b10), "r"(b11)
                );
            }
            const float wa = s_w[h][gid];
            const float wb = s_w[h][gid + 8];
            tot0[0] = fmaf(fmaxf(d0[0], 0.0f), wa, tot0[0]);
            tot0[1] = fmaf(fmaxf(d0[1], 0.0f), wa, tot0[1]);
            tot0[2] = fmaf(fmaxf(d0[2], 0.0f), wb, tot0[2]);
            tot0[3] = fmaf(fmaxf(d0[3], 0.0f), wb, tot0[3]);
            tot1[0] = fmaf(fmaxf(d1[0], 0.0f), wa, tot1[0]);
            tot1[1] = fmaf(fmaxf(d1[1], 0.0f), wa, tot1[1]);
            tot1[2] = fmaf(fmaxf(d1[2], 0.0f), wb, tot1[2]);
            tot1[3] = fmaf(fmaxf(d1[3], 0.0f), wb, tot1[3]);
        }

        const int s_a0 = s0 + k_lo + 2 * tig;
        const int s_a1 = s_a0 + 1;
        const int s_b0 = s0 + k_hi + 2 * tig;
        const int s_b1 = s_b0 + 1;
        const float ska0 = s_sk[k_lo + 2 * tig];
        const float ska1 = s_sk[k_lo + 2 * tig + 1];
        const float skb0 = s_sk[k_hi + 2 * tig];
        const float skb1 = s_sk[k_hi + 2 * tig + 1];

        auto emit_ws = [&](int ql, int sc_idx, int qp, float val) {
            if (sc_idx < shared_len && qp + 1 > topk) {
                const bool causal = (sc_idx <= qp);
                scores[(size_t)(t0 + ql) * S_stride + sc_idx] = causal ? val : -INFINITY;
                if (causal && hist_g != nullptr) {
                    const int bn = nc_ord_bin(nc_float_to_ord(val));
                    if constexpr (NI <= 8) atomicAdd(&s_hist[ql][bn], 1u);
                    else atomicAdd(hist_g + (size_t)(t0 + ql) * 256 + bn, 1u);
                }
            }
        };

        if (gid < t_cnt) {
            const int qpa = s_rpos[gid];
            emit_ws(gid, s_a0, qpa, tot0[0] * ska0);
            emit_ws(gid, s_a1, qpa, tot0[1] * ska1);
            emit_ws(gid, s_b0, qpa, tot1[0] * skb0);
            emit_ws(gid, s_b1, qpa, tot1[1] * skb1);
        }
        if (gid + 8 < t_cnt) {
            const int qpb = s_rpos[gid + 8];
            emit_ws(gid + 8, s_a0, qpb, tot0[2] * ska0);
            emit_ws(gid + 8, s_a1, qpb, tot0[3] * ska1);
            emit_ws(gid + 8, s_b0, qpb, tot1[2] * skb0);
            emit_ws(gid + 8, s_b1, qpb, tot1[3] * skb1);
        }
        __syncthreads();
    }
    if constexpr (NI <= 8) {
        if (hist_g != nullptr) {
            __syncthreads();
            for (int idx = tid; idx < t_cnt * 256; idx += 128) {
                const int ql = idx >> 8, bn = idx & 255;
                const uint32_t c = s_hist[ql][bn];
                if (c != 0u) atomicAdd(hist_g + (size_t)(t0 + ql) * 256 + bn, c);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_dsa_idx_score_tc_wide_shared_h4(
        const uint8_t* __restrict__ q_fp8, const float* __restrict__ w_eff,
        const uint8_t* __restrict__ shared_single, const uint64_t* __restrict__ idx_k_ptrs,
        float* __restrict__ scores, uint32_t* __restrict__ hist_g, const int* __restrict__ row_pos,
        int M_tot, int topk, int shared_len, int S_stride) {
    NC_PDL_ENTRY();
    const uint8_t* shared_idx_k_cache = (idx_k_ptrs != nullptr)
        ? reinterpret_cast<const uint8_t*>(idx_k_ptrs[0])
        : shared_single;
    nc_dsa_idx_score_tc_wide_shared_body<4>(q_fp8, w_eff, shared_idx_k_cache, scores, hist_g, row_pos, M_tot, topk, shared_len, S_stride);
}

extern "C" __global__ __launch_bounds__(128, 3) void nemochonk_dsa_idx_score_tc_wide_shared_h8(
        const uint8_t* __restrict__ q_fp8, const float* __restrict__ w_eff,
        const uint8_t* __restrict__ shared_single, const uint64_t* __restrict__ idx_k_ptrs,
        float* __restrict__ scores, uint32_t* __restrict__ hist_g, const int* __restrict__ row_pos,
        int M_tot, int topk, int shared_len, int S_stride) {
    NC_PDL_ENTRY();
    const uint8_t* shared_idx_k_cache = (idx_k_ptrs != nullptr)
        ? reinterpret_cast<const uint8_t*>(idx_k_ptrs[0])
        : shared_single;
    nc_dsa_idx_score_tc_wide_shared_body<8>(q_fp8, w_eff, shared_idx_k_cache, scores, hist_g, row_pos, M_tot, topk, shared_len, S_stride);
}

extern "C" __global__ __launch_bounds__(128, 1) void nemochonk_dsa_idx_score_tc_wide_shared_h16(
        const uint8_t* __restrict__ q_fp8, const float* __restrict__ w_eff,
        const uint8_t* __restrict__ shared_single, const uint64_t* __restrict__ idx_k_ptrs,
        float* __restrict__ scores, uint32_t* __restrict__ hist_g, const int* __restrict__ row_pos,
        int M_tot, int topk, int shared_len, int S_stride) {
    NC_PDL_ENTRY();
    const uint8_t* shared_idx_k_cache = (idx_k_ptrs != nullptr)
        ? reinterpret_cast<const uint8_t*>(idx_k_ptrs[0])
        : shared_single;
    nc_dsa_idx_score_tc_wide_shared_body<16>(q_fp8, w_eff, shared_idx_k_cache, scores, hist_g, row_pos, M_tot, topk, shared_len, S_stride);
}

// 9c. Certified Lossless Box + Cauchy-Schwarz Ball Page Bounds Builder (`ST-ATTN-034`, E4M3 native).
//     Builds `[k_min[128], k_max[128], center[128], radius, tag0, tag1]` in `[max_pages, 512]` F32.
//     Supports static prefill range (`first_page >= 0`) & dynamic CUDA-graph mode (`first_page < 0`).
//     The dynamic mode builds every page the pass completes (the Top-K of the same pass already reads them),
//     per lane, plus the page before it. A page the pass completes is always built: the tags in its row
//     may belong to an earlier conversation of the slot.
//     grid = (num_pages or B, 1 or pages per lane + 1, 1), block = 128
extern "C" __global__ __launch_bounds__(128) void nemochonk_dsa_page_bounds_build(
        const uint8_t* __restrict__ idx_k_cache,
        float* __restrict__ page_bounds,
        const int* __restrict__ pos_ptr,
        const uint64_t* __restrict__ idx_k_ptrs,
        const uint64_t* __restrict__ pb_ptrs,
        const int* __restrict__ row_starts,
        const int* __restrict__ row_pos,
        int first_page, int max_pages, int n_rows, int batch_b) {
    NC_PDL_ENTRY();
    const uint8_t* kc = idx_k_cache;
    float* pb = page_bounds;
    int p;
    if (idx_k_ptrs != nullptr) {
        const int b = blockIdx.x;
        kc = reinterpret_cast<const uint8_t*>(idx_k_ptrs[b]);
        pb = reinterpret_cast<float*>(pb_ptrs[b]);
        if (kc == nullptr || pb == nullptr) return;
        const int r0 = row_starts[b];
        const int r1 = (b + 1 < batch_b) ? row_starts[b + 1] : n_rows;
        if (r1 <= r0) return;
        p = (row_pos[r0] >> 8) - 1 + (int)blockIdx.y;
        if (p >= ((row_pos[r1 - 1] + 1) >> 8)) return;
    } else if (first_page >= 0) {
        p = first_page + (int)blockIdx.x;
    } else {
        const int sp0 = *pos_ptr;
        p = (sp0 >> 8) - 1 + (int)blockIdx.y;
        if (p >= ((sp0 + n_rows) >> 8)) return;
    }
    if (p < 0 || p >= max_pages || kc == nullptr || pb == nullptr) return;

    const int j0 = p * NC_DSA_PAGE_SIZE;
    const uint8_t* kc_first = kc + (size_t)j0 * 132;
    const uint8_t* kc_last  = kc + (size_t)(j0 + NC_DSA_PAGE_SIZE - 1) * 132;
    const uint32_t tag0 = (*reinterpret_cast<const uint32_t*>(kc_first)
                         ^ *reinterpret_cast<const uint32_t*>(kc_last + 128)
                         ^ 0x4E434231u) | 1u;
    const uint32_t tag1 = *reinterpret_cast<const uint32_t*>(kc_last)
                        ^ *reinterpret_cast<const uint32_t*>(kc_first + 128)
                        ^ 0x9E3779B9u;
    float* dst = pb + (size_t)p * NC_DSA_BND_STRIDE;
    if (first_page < 0 && blockIdx.y == 0) {
        const uint32_t cur0 = *reinterpret_cast<const uint32_t*>(&dst[385]);
        const uint32_t cur1 = *reinterpret_cast<const uint32_t*>(&dst[386]);
        if (cur0 == tag0 && cur1 == tag1) return;
    }

    const int d = threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;
    float mn = 1e30f;
    float mx = -1e30f;
    float sum = 0.0f;
    for (int k = 0; k < NC_DSA_PAGE_SIZE; ++k) {
        const uint8_t* row = kc + (size_t)(j0 + k) * 132;
        const float sk = *reinterpret_cast<const float*>(row + 128);
        const float v = nc_e4m3_to_f32(row[d]) * sk;
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
        sum += v;
    }
    const float mu = sum * (1.0f / (float)NC_DSA_PAGE_SIZE);
    dst[d]       = mn;
    dst[128 + d] = mx;
    dst[256 + d] = mu;

    __shared__ float sm_red[4];
    __shared__ float sm_r2_max;
    if (d == 0) sm_r2_max = 0.0f;
    __syncthreads();
    for (int k = 0; k < NC_DSA_PAGE_SIZE; ++k) {
        const uint8_t* row = kc + (size_t)(j0 + k) * 132;
        const float sk = *reinterpret_cast<const float*>(row + 128);
        const float diff = nc_e4m3_to_f32(row[d]) * sk - mu;
        const float wsq = nc_warp_sum(diff * diff);
        if (lane == 0) sm_red[warp] = wsq;
        __syncthreads();
        if (warp == 0) {
            const float tot = nc_warp_sum((lane < 4) ? sm_red[lane] : 0.0f);
            if (lane == 0) sm_r2_max = fmaxf(sm_r2_max, tot);
        }
        __syncthreads();
    }
    if (d == 0) {
        dst[384] = sqrtf(sm_r2_max) * 1.0002f + 1e-5f;
        *reinterpret_cast<uint32_t*>(&dst[385]) = tag0;
        *reinterpret_cast<uint32_t*>(&dst[386]) = tag1;
    }
}

// 9d. Certified Box + Ball Per-Page Score Upper Bound (`ST-ATTN-034`).
//     grid = (ceil(max_pages / 4), M, 1), block = 128 (4 warps x 1 page/warp)
extern "C" __global__ __launch_bounds__(128) void nemochonk_dsa_page_ub(
        const uint8_t* __restrict__ q_fp8,
        const float* __restrict__ w_eff,
        const float* __restrict__ idx_pb_single,
        const uint64_t* __restrict__ idx_pb_ptrs,
        const int* __restrict__ row_lane,
        const int* __restrict__ pos_ptr,
        const int* __restrict__ row_pos,
        float* __restrict__ page_ub,
        int M, int n_I, int start_pos, int topk, int max_pages) {
    NC_PDL_ENTRY();
    const int t = blockIdx.y;
    if (t >= M) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int p = (int)blockIdx.x * 4 + warp;

    const int q_pos = (row_pos != nullptr)
        ? row_pos[t]
        : (((pos_ptr != nullptr) ? *pos_ptr : start_pos) + t);
    const int kv_len = q_pos + 1;
    const int n_pages = (kv_len + NC_DSA_PAGE_SIZE - 1) >> 8;
    if (p >= n_pages || kv_len <= topk) return;

    const int sp_safe = (row_pos != nullptr)
        ? kv_len
        : (((pos_ptr != nullptr) ? *pos_ptr : start_pos) + t + 1);
    const int n_full = min(kv_len >> 8, sp_safe >> 8);
    const float* pb_base = (idx_pb_ptrs != nullptr)
        ? reinterpret_cast<const float*>(idx_pb_ptrs[row_lane[t]])
        : idx_pb_single;
    if (pb_base == nullptr || p >= n_full) {
        if (lane == 0) page_ub[(size_t)t * max_pages + p] = 1e30f;
        return;
    }
    const float* pb = pb_base + (size_t)p * NC_DSA_BND_STRIDE;
    const uint32_t tag0 = *reinterpret_cast<const uint32_t*>(&pb[385]);
    const uint32_t tag1 = *reinterpret_cast<const uint32_t*>(&pb[386]);
    if (tag0 == 0u && tag1 == 0u) {
        if (lane == 0) page_ub[(size_t)t * max_pages + p] = 1e30f;
        return;
    }

    const float kmin0 = pb[lane +   0], kmin1 = pb[lane +  32], kmin2 = pb[lane +  64], kmin3 = pb[lane +  96];
    const float kmax0 = pb[128 + lane], kmax1 = pb[160 + lane], kmax2 = pb[192 + lane], kmax3 = pb[224 + lane];
    const float ctr0  = pb[256 + lane], ctr1  = pb[288 + lane], ctr2  = pb[320 + lane], ctr3  = pb[352 + lane];
    const float radius = pb[384];

    const uint8_t* qt = q_fp8 + (size_t)t * n_I * 128;
    const float* wt = w_eff + (size_t)t * n_I;
    float ub = 0.0f;
    for (int h = 0; h < n_I; ++h) {
        const uint8_t* qh = qt + (size_t)h * 128;
        const float q0 = nc_e4m3_to_f32(qh[lane +  0]);
        const float q1 = nc_e4m3_to_f32(qh[lane + 32]);
        const float q2 = nc_e4m3_to_f32(qh[lane + 64]);
        const float q3 = nc_e4m3_to_f32(qh[lane + 96]);
        float box_max = fmaf(q0, (q0 >= 0.0f) ? kmax0 : kmin0,
                        fmaf(q1, (q1 >= 0.0f) ? kmax1 : kmin1,
                        fmaf(q2, (q2 >= 0.0f) ? kmax2 : kmin2,
                             q3 * ((q3 >= 0.0f) ? kmax3 : kmin3))));
        float box_min = fmaf(q0, (q0 >= 0.0f) ? kmin0 : kmax0,
                        fmaf(q1, (q1 >= 0.0f) ? kmin1 : kmax1,
                        fmaf(q2, (q2 >= 0.0f) ? kmin2 : kmax2,
                             q3 * ((q3 >= 0.0f) ? kmin3 : kmax3))));
        float dot_c   = fmaf(q0, ctr0, fmaf(q1, ctr1, fmaf(q2, ctr2, q3 * ctr3)));
        float q_sq    = fmaf(q0, q0,   fmaf(q1, q1,   fmaf(q2, q2,   q3 * q3)));
        box_max = nc_warp_sum(box_max);
        box_min = nc_warp_sum(box_min);
        dot_c   = nc_warp_sum(dot_c);
        q_sq    = nc_warp_sum(q_sq);
        if (lane == 0) {
            const float q_norm = sqrtf(q_sq) * 1.0002f + 1e-6f;
            const float dmax = fminf(box_max, fmaf(q_norm, radius, dot_c));
            const float dmin = fmaxf(box_min, fmaf(-q_norm, radius, dot_c));
            const float wh = wt[h];
            if (wh >= 0.0f) {
                if (dmax > 0.0f) ub = fmaf(wh, dmax, ub);
            } else {
                if (dmin > 0.0f) ub = fmaf(wh, dmin, ub);
            }
        }
    }
    if (lane == 0) {
        page_ub[(size_t)t * max_pages + p] = ub + 1e-3f * (1.0f + fabsf(ub));
    }
}

// 9e. Pick Top-16 Seed Pages per row (`ST-ATTN-034`). grid = (M, 1, 1), block = 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_page_pick_seeds(
        const float* __restrict__ page_ub,
        const int* __restrict__ pos_ptr,
        const int* __restrict__ row_pos,
        int* __restrict__ seed_pages,
        uint8_t* __restrict__ seed_mask,
        int M, int start_pos, int topk, int max_pages) {
    NC_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int q_pos = (row_pos != nullptr)
        ? row_pos[t]
        : (((pos_ptr != nullptr) ? *pos_ptr : start_pos) + t);
    const int kv_len = q_pos + 1;
    if (kv_len <= topk) return;
    const int n_pages = (kv_len + NC_DSA_PAGE_SIZE - 1) >> 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* ub_row = page_ub + (size_t)t * max_pages;
    uint8_t* mask_row = seed_mask + (size_t)t * max_pages;
    int* dst_seed = seed_pages + (size_t)t * NC_DSA_N_SEED;

    for (int p = tid; p < n_pages; p += 256) mask_row[p] = 0u;
    if (tid < NC_DSA_N_SEED) dst_seed[tid] = -1;
    __syncthreads();

    __shared__ float s_val[8];
    __shared__ int s_idx[8];

    const int n_pick = (n_pages < NC_DSA_N_SEED) ? n_pages : NC_DSA_N_SEED;
    for (int s = 0; s < n_pick; ++s) {
        float best_v = -1e35f;
        int best_p = -1;
        for (int p = tid; p < n_pages; p += 256) {
            if (mask_row[p] == 0u) {
                const float v = ub_row[p];
                if (v > best_v || (v == best_v && p > best_p)) {
                    best_v = v;
                    best_p = p;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            const int op = __shfl_xor_sync(0xFFFFFFFFu, best_p, off);
            if (ov > best_v || (ov == best_v && op > best_p)) {
                best_v = ov;
                best_p = op;
            }
        }
        if (lane == 0) {
            s_val[warp] = best_v;
            s_idx[warp] = best_p;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = s_val[0];
            int gp = s_idx[0];
            for (int w = 1; w < 8; ++w) {
                if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] > gp)) {
                    gv = s_val[w];
                    gp = s_idx[w];
                }
            }
            dst_seed[s] = gp;
            if (gp >= 0) mask_row[gp] = 1u;
        }
        __syncthreads();
    }
}

// 9f. Score ONLY the 16 Seed Pages via FP8 `m16n8k32` TC -> `scores` + compact `seed_scores`.
//     grid = (16 * 4 = 64, M, 1), block = 128
extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_dsa_idx_score_tc_seeds(
        const uint8_t* __restrict__ q_fp8,
        const float* __restrict__ w_eff,
        const uint8_t* __restrict__ idx_k_single,
        const uint64_t* __restrict__ idx_k_ptrs,
        const int* __restrict__ row_lane,
        const int* __restrict__ pos_ptr,
        const int* __restrict__ row_pos,
        const int* __restrict__ seed_pages,
        float* __restrict__ scores,
        float* __restrict__ seed_scores,
        int M, int n_I, int start_pos, int topk, int S_stride) {
    NC_PDL_ENTRY();
    const int t = blockIdx.y;
    if (t >= M) return;
    const int q_pos = (row_pos != nullptr)
        ? row_pos[t]
        : (((pos_ptr != nullptr) ? *pos_ptr : start_pos) + t);
    const int kv_len = q_pos + 1;
    if (kv_len <= topk) return;

    const int s_tile = blockIdx.x;
    const int seed_idx = s_tile >> 2;
    const int sub64 = s_tile & 3;
    const int p = seed_pages[(size_t)t * NC_DSA_N_SEED + seed_idx];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    const int ss_slot_base = seed_idx * NC_DSA_PAGE_SIZE + sub64 * 64;
    if (p < 0 || (p * NC_DSA_PAGE_SIZE + sub64 * 64) >= kv_len) {
        if (tid < 64) seed_scores[(size_t)t * (NC_DSA_N_SEED * NC_DSA_PAGE_SIZE) + ss_slot_base + tid] = -1e30f;
        return;
    }

    const uint8_t* idx_k_cache = (idx_k_ptrs != nullptr)
        ? reinterpret_cast<const uint8_t*>(idx_k_ptrs[row_lane[t]])
        : idx_k_single;
    const int j_base = p * NC_DSA_PAGE_SIZE + sub64 * 64;

    __shared__ uint32_t s_Q[16][36];
    __shared__ float    s_w[16];
    __shared__ uint32_t s_K[64][36];
    __shared__ float    s_sk[64];

    for (int idx = tid; idx < n_I * 32; idx += 128) {
        const int r = idx >> 5;
        const int w4 = idx & 31;
        s_Q[r][w4] = *reinterpret_cast<const uint32_t*>(q_fp8 + ((size_t)t * n_I + r) * 128 + w4 * 4);
    }
    if (n_I < 16) {
        for (int idx = tid + n_I * 32; idx < 16 * 32; idx += 128) s_Q[idx >> 5][idx & 31] = 0u;
    }
    if (tid < 16) s_w[tid] = (tid < n_I) ? w_eff[(size_t)t * n_I + tid] : 0.0f;

    for (int idx = tid; idx < 64 * 32; idx += 128) {
        const int k = idx >> 5;
        const int w4 = idx & 31;
        const int s = j_base + k;
        s_K[k][w4] = (s < kv_len)
            ? *reinterpret_cast<const uint32_t*>(idx_k_cache + (size_t)s * 132 + w4 * 4)
            : 0u;
    }
    if (tid < 64) {
        const int s = j_base + tid;
        s_sk[tid] = (s < kv_len) ? *reinterpret_cast<const float*>(idx_k_cache + (size_t)s * 132 + 128) : 0.0f;
    }
    __syncthreads();

    const float wa = s_w[gid];
    const float wb = s_w[gid + 8];
    const int k_lo = warp * 16;
    const int k_hi = k_lo + 8;
    float d0[4] = {0.f, 0.f, 0.f, 0.f};
    float d1[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {
        const uint32_t a0 = s_Q[gid][kk + tig];
        const uint32_t a1 = s_Q[gid + 8][kk + tig];
        const uint32_t a2 = s_Q[gid][kk + 4 + tig];
        const uint32_t a3 = s_Q[gid + 8][kk + 4 + tig];
        const uint32_t b00 = s_K[k_lo + gid][kk + tig];
        const uint32_t b01 = s_K[k_lo + gid][kk + 4 + tig];
        const uint32_t b10 = s_K[k_hi + gid][kk + tig];
        const uint32_t b11 = s_K[k_hi + gid][kk + 4 + tig];
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
            : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]),
              "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01), "r"(b10), "r"(b11)
        );
    }
    float v00 = fmaxf(d0[0], 0.0f) * wa, v01 = fmaxf(d0[1], 0.0f) * wa;
    float v02 = fmaxf(d0[2], 0.0f) * wb, v03 = fmaxf(d0[3], 0.0f) * wb;
    float v10 = fmaxf(d1[0], 0.0f) * wa, v11 = fmaxf(d1[1], 0.0f) * wa;
    float v12 = fmaxf(d1[2], 0.0f) * wb, v13 = fmaxf(d1[3], 0.0f) * wb;
    #pragma unroll
    for (int mask = 4; mask <= 8; mask <<= 1) {
        v00 += __shfl_xor_sync(0xFFFFFFFFu, v00, mask); v01 += __shfl_xor_sync(0xFFFFFFFFu, v01, mask);
        v02 += __shfl_xor_sync(0xFFFFFFFFu, v02, mask); v03 += __shfl_xor_sync(0xFFFFFFFFu, v03, mask);
        v10 += __shfl_xor_sync(0xFFFFFFFFu, v10, mask); v11 += __shfl_xor_sync(0xFFFFFFFFu, v11, mask);
        v12 += __shfl_xor_sync(0xFFFFFFFFu, v12, mask); v13 += __shfl_xor_sync(0xFFFFFFFFu, v13, mask);
    }
    if (n_I >= 8) {
        v00 += __shfl_xor_sync(0xFFFFFFFFu, v00, 16); v01 += __shfl_xor_sync(0xFFFFFFFFu, v01, 16);
        v02 += __shfl_xor_sync(0xFFFFFFFFu, v02, 16); v03 += __shfl_xor_sync(0xFFFFFFFFu, v03, 16);
        v10 += __shfl_xor_sync(0xFFFFFFFFu, v10, 16); v11 += __shfl_xor_sync(0xFFFFFFFFu, v11, 16);
        v12 += __shfl_xor_sync(0xFFFFFFFFu, v12, 16); v13 += __shfl_xor_sync(0xFFFFFFFFu, v13, 16);
    }
    if (gid == 0) {
        const float sa0 = ((n_I <= 8) ? v00 : (v00 + v02)) * s_sk[k_lo + 2 * tig];
        const float sa1 = ((n_I <= 8) ? v01 : (v01 + v03)) * s_sk[k_lo + 2 * tig + 1];
        const float sb0 = ((n_I <= 8) ? v10 : (v10 + v12)) * s_sk[k_hi + 2 * tig];
        const float sb1 = ((n_I <= 8) ? v11 : (v11 + v13)) * s_sk[k_hi + 2 * tig + 1];
        const int ja0 = j_base + k_lo + 2 * tig, ja1 = ja0 + 1;
        const int jb0 = j_base + k_hi + 2 * tig, jb1 = jb0 + 1;
        const size_t ss_b = (size_t)t * (NC_DSA_N_SEED * NC_DSA_PAGE_SIZE) + ss_slot_base;
        if (ja0 < kv_len) scores[(size_t)t * S_stride + ja0] = sa0;
        if (ja1 < kv_len) scores[(size_t)t * S_stride + ja1] = sa1;
        if (jb0 < kv_len) scores[(size_t)t * S_stride + jb0] = sb0;
        if (jb1 < kv_len) scores[(size_t)t * S_stride + jb1] = sb1;
        seed_scores[ss_b + k_lo + 2 * tig]     = (ja0 < kv_len) ? sa0 : -1e30f;
        seed_scores[ss_b + k_lo + 2 * tig + 1] = (ja1 < kv_len) ? sa1 : -1e30f;
        seed_scores[ss_b + k_hi + 2 * tig]     = (jb0 < kv_len) ? sb0 : -1e30f;
        seed_scores[ss_b + k_hi + 2 * tig + 1] = (jb1 < kv_len) ? sb1 : -1e30f;
    }
}

// 9g. Certify lower bound tau from seed_scores and mark page_state in {0=pruned, 1=score, 2=seed_done}.
//     grid = (M, 1, 1), block = 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_page_certify_prune(
        const float* __restrict__ seed_scores,
        const float* __restrict__ page_ub,
        const uint8_t* __restrict__ seed_mask,
        const int* __restrict__ pos_ptr,
        const int* __restrict__ row_pos,
        uint8_t* __restrict__ page_state,
        int M, int start_pos, int max_pages, int topk) {
    NC_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int q_pos = (row_pos != nullptr)
        ? row_pos[t]
        : (((pos_ptr != nullptr) ? *pos_ptr : start_pos) + t);
    const int kv_len = q_pos + 1;
    const int n_pages = (kv_len + NC_DSA_PAGE_SIZE - 1) >> 8;
    const float* ub_row = page_ub + (size_t)t * max_pages;
    const uint8_t* sm_row = seed_mask + (size_t)t * max_pages;
    uint8_t* ps_row = page_state + (size_t)t * max_pages;

    if (kv_len <= topk) {
        for (int p = tid; p < n_pages; p += 256) ps_row[p] = 1u;
        return;
    }

    const int target = topk;
    const float* ss = seed_scores + (size_t)t * (NC_DSA_N_SEED * NC_DSA_PAGE_SIZE);
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_b1;
    __shared__ int s_above1;
    __shared__ float s_tau;

    #pragma unroll
    for (int i = 0; i < 8; ++i) s_hist[tid + i * 256] = 0u;
    __syncthreads();
    for (int i = tid; i < NC_DSA_N_SEED * NC_DSA_PAGE_SIZE; i += 256) {
        atomicAdd(&s_hist[nc_float_to_ord(ss[i]) >> 21], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        int above = 0;
        uint32_t b1 = 0u;
        for (int b = 2047; b >= 0; --b) {
            const int c = (int)s_hist[b];
            if (above + c >= target) { b1 = (uint32_t)b; break; }
            above += c;
        }
        s_b1 = b1;
        s_above1 = above;
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 8; ++i) s_hist[tid + i * 256] = 0u;
    __syncthreads();
    const uint32_t b1 = s_b1;
    for (int i = tid; i < NC_DSA_N_SEED * NC_DSA_PAGE_SIZE; i += 256) {
        const uint32_t u = nc_float_to_ord(ss[i]);
        if ((u >> 21) == b1) atomicAdd(&s_hist[(u >> 10) & 2047u], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        const int rem = target - s_above1;
        int above = 0;
        uint32_t b2 = 0u;
        for (int b = 2047; b >= 0; --b) {
            const int c = (int)s_hist[b];
            if (above + c >= rem) { b2 = (uint32_t)b; break; }
            above += c;
        }
        s_tau = nc_ord_to_float((b1 << 21) | (b2 << 10));
    }
    __syncthreads();

    const float tau = s_tau;
    for (int p = tid; p < n_pages; p += 256) {
        if (sm_row[p] != 0u) {
            ps_row[p] = 2u;
        } else if (ub_row[p] >= tau) {
            ps_row[p] = 1u;
        } else {
            ps_row[p] = 0u;
        }
    }
}

// 9h. Persistent SM-scaled Pruned FP8 `m16n8k32` TC Indexer: skips pruned (`0`) & seed (`2`) pages cleanly!
//     grid = (gx_persist, M, 1), block = 128
extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_dsa_idx_score_tc_pruned(
        const uint8_t* __restrict__ q_fp8,
        const float* __restrict__ w_eff,
        const uint8_t* __restrict__ idx_k_single,
        const uint64_t* __restrict__ idx_k_ptrs,
        const int* __restrict__ row_lane,
        const int* __restrict__ pos_ptr,
        const int* __restrict__ row_pos,
        const uint8_t* __restrict__ page_state,
        float* __restrict__ scores,
        int M, int n_I, int start_pos, int topk, int S_stride, int max_pages) {
    NC_PDL_ENTRY();
    const int t = blockIdx.y;
    if (t >= M) return;
    const int q_pos = (row_pos != nullptr)
        ? row_pos[t]
        : (((pos_ptr != nullptr) ? *pos_ptr : start_pos) + t);
    const int kv_len = q_pos + 1;
    if (kv_len <= topk) return;

    const uint8_t* idx_k_cache = (idx_k_ptrs != nullptr)
        ? reinterpret_cast<const uint8_t*>(idx_k_ptrs[row_lane[t]])
        : idx_k_single;
    const uint8_t* ps = page_state + (size_t)t * max_pages;
    const int n_pages = (kv_len + NC_DSA_PAGE_SIZE - 1) >> 8;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int gid = lane >> 2;

    __shared__ uint32_t s_Q[16][36];
    __shared__ float    s_w[16];
    __shared__ uint32_t s_K[64][36];
    __shared__ float    s_sk[64];

    for (int idx = tid; idx < n_I * 32; idx += 128) {
        const int r = idx >> 5;
        const int w4 = idx & 31;
        s_Q[r][w4] = *reinterpret_cast<const uint32_t*>(q_fp8 + ((size_t)t * n_I + r) * 128 + w4 * 4);
    }
    if (n_I < 16) {
        for (int idx = tid + n_I * 32; idx < 16 * 32; idx += 128) s_Q[idx >> 5][idx & 31] = 0u;
    }
    if (tid < 16) s_w[tid] = (tid < n_I) ? w_eff[(size_t)t * n_I + tid] : 0.0f;
    __syncthreads();

    const float wa = s_w[gid];
    const float wb = s_w[gid + 8];
    const int step = gridDim.x * 64;

    for (int s0 = blockIdx.x * 64; s0 < kv_len; s0 += step) {
        const int p = s0 >> 8;
        if (p >= n_pages || ps[p] != 1u) continue;

        for (int idx = tid; idx < 64 * 32; idx += 128) {
            const int k = idx >> 5;
            const int w4 = idx & 31;
            const int s = s0 + k;
            s_K[k][w4] = (s < kv_len)
                ? *reinterpret_cast<const uint32_t*>(idx_k_cache + (size_t)s * 132 + w4 * 4)
                : 0u;
        }
        if (tid < 64) {
            const int s = s0 + tid;
            s_sk[tid] = (s < kv_len) ? *reinterpret_cast<const float*>(idx_k_cache + (size_t)s * 132 + 128) : 0.0f;
        }
        __syncthreads();

        nc_dsa_idx_score_tc_chunk_row(
            s_Q, s_K, s_sk, wa, wb, s0, kv_len, n_I,
            &q_pos, t, 1, scores, S_stride, nullptr, nullptr, 1);
        __syncthreads();
    }
}

// 9i. Page-Pruned 2-pass 11-bit Radix Top-K + Ascending Bitonic Sort (`ZERO` reads on pruned pages!).
//     grid = (M, 1, 1), block = 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_select_topk_radix_pruned(
        const float* __restrict__ scores,
        const int* __restrict__ pos_ptr,
        const int* __restrict__ row_pos,
        const uint8_t* __restrict__ page_state,
        int* __restrict__ out_indices,
        int M, int start_pos, int S_stride, int max_pages, int topk) {
    NC_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int q_pos = (row_pos != nullptr)
        ? row_pos[t]
        : (((pos_ptr != nullptr) ? *pos_ptr : start_pos) + t);
    const int kv_len = q_pos + 1;
    int* dst = out_indices + (size_t)t * topk;

    if (kv_len <= topk) {
        for (int j = tid; j < topk; j += 256) dst[j] = (j < kv_len) ? j : -1;
        return;
    }

    const int N = kv_len;
    const int n_pages = (kv_len + NC_DSA_PAGE_SIZE - 1) >> 8;
    const int target = topk;
    const float* sc = scores + (size_t)t * S_stride;
    const uint8_t* ps = page_state + (size_t)t * max_pages;

    __shared__ uint32_t s_hist[2048];
    __shared__ int s_ties[512];
    __shared__ int s_cnt;
    __shared__ int s_tie_cnt;
    __shared__ uint32_t s_b1;
    __shared__ uint32_t s_b2;
    __shared__ int s_need_p2;

    #pragma unroll
    for (int i = 0; i < 8; ++i) s_hist[tid + i * 256] = 0u;
    for (int j = tid; j < topk; j += 256) dst[j] = (j < N) ? j : 0;
    __syncthreads();

    for (int p = 0; p < n_pages; ++p) {
        if (ps[p] == 0u) continue;
        const int j = (p << 8) + tid;
        if (j < N) atomicAdd(&s_hist[nc_float_to_ord(__ldg(&sc[j])) >> 21], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        int above = 0;
        uint32_t b1 = 0u;
        int need_p2 = 0;
        for (int b = 2047; b >= 0; --b) {
            const int c = (int)s_hist[b];
            if (above + c >= target) {
                b1 = (uint32_t)b;
                need_p2 = (above + c > target) ? 1 : 0;
                break;
            }
            above += c;
        }
        s_b1 = b1;
        s_need_p2 = need_p2;
        s_cnt = 0;
        s_tie_cnt = 0;
    }
    __syncthreads();

    const uint32_t b1 = s_b1;
    if (s_need_p2 == 0) {
        for (int p = 0; p < n_pages; ++p) {
            if (ps[p] == 0u) continue;
            const int j = (p << 8) + tid;
            if (j < N && (nc_float_to_ord(__ldg(&sc[j])) >> 21) >= b1) {
                const int pos = atomicAdd(&s_cnt, 1);
                if (pos < topk) dst[pos] = j;
            }
        }
        __syncthreads();
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_hist[tid + i * 256] = 0u;
        __syncthreads();

        for (int p = 0; p < n_pages; ++p) {
            if (ps[p] == 0u) continue;
            const int j = (p << 8) + tid;
            if (j < N) {
                const uint32_t u = nc_float_to_ord(__ldg(&sc[j]));
                const uint32_t hi = u >> 21;
                if (hi > b1) {
                    const int pos = atomicAdd(&s_cnt, 1);
                    if (pos < topk) dst[pos] = j;
                } else if (hi == b1) {
                    atomicAdd(&s_hist[(u >> 10) & 2047u], 1u);
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            const int rem = topk - s_cnt;
            int above = 0;
            uint32_t b2 = 0u;
            for (int b = 2047; b >= 0; --b) {
                const int c = (int)s_hist[b];
                if (above + c >= rem) { b2 = (uint32_t)b; break; }
                above += c;
            }
            s_b2 = b2;
        }
        __syncthreads();

        const uint32_t cut_prefix = (b1 << 11) | s_b2;
        for (int p = 0; p < n_pages; ++p) {
            if (ps[p] == 0u) continue;
            const int j = (p << 8) + tid;
            if (j < N) {
                const uint32_t u = nc_float_to_ord(__ldg(&sc[j]));
                if ((u >> 21) == b1) {
                    const uint32_t p22 = u >> 10;
                    if (p22 > cut_prefix) {
                        const int pos = atomicAdd(&s_cnt, 1);
                        if (pos < topk) dst[pos] = j;
                    } else if (p22 == cut_prefix) {
                        const int tp = atomicAdd(&s_tie_cnt, 1);
                        if (tp < 512) s_ties[tp] = j;
                    }
                }
            }
        }
        __syncthreads();

        const int cur_cnt = s_cnt;
        const int rem_ties = topk - cur_cnt;
        if (rem_ties > 0) {
            if (s_tie_cnt <= rem_ties) {
                if (s_tie_cnt <= 512) {
                    for (int i = tid; i < s_tie_cnt; i += 256) dst[cur_cnt + i] = s_ties[i];
                    __syncthreads();
                    if (tid == 0) s_cnt = cur_cnt + s_tie_cnt;
                } else {
                    // > 512 ties with `u >> 10 == cut_prefix`: scan unpruned pages directly so we
                    // never read past `s_ties[512]` (fixes OOB SMEM read / Xid 13 on long MTP prompts).
                    for (int p = 0; p < n_pages; ++p) {
                        if (ps[p] == 0u) continue;
                        const int j = (p << 8) + tid;
                        if (j < N) {
                            const uint32_t u = nc_float_to_ord(__ldg(&sc[j]));
                            if ((u >> 10) == cut_prefix) {
                                const int pos = atomicAdd(&s_cnt, 1);
                                if (pos < topk) dst[pos] = j;
                            }
                        }
                    }
                }
                __syncthreads();
            } else {
                // Pass 3 (low 10 bits -> exact 32-bit FP32 comparison across cut_prefix!)
                #pragma unroll
                for (int i = 0; i < 4; ++i) s_hist[tid + i * 256] = 0u;
                __syncthreads();
                if (s_tie_cnt <= 512) {
                    for (int i = tid; i < s_tie_cnt; i += 256) {
                        const uint32_t u = nc_float_to_ord(__ldg(&sc[s_ties[i]]));
                        atomicAdd(&s_hist[u & 1023u], 1u);
                    }
                } else {
                    for (int p = 0; p < n_pages; ++p) {
                        if (ps[p] == 0u) continue;
                        const int j = (p << 8) + tid;
                        if (j < N) {
                            const uint32_t u = nc_float_to_ord(__ldg(&sc[j]));
                            if ((u >> 10) == cut_prefix) atomicAdd(&s_hist[u & 1023u], 1u);
                        }
                    }
                }
                __syncthreads();
                __shared__ uint32_t s_b3;
                if (tid == 0) {
                    int above = 0;
                    uint32_t b3 = 0u;
                    for (int b = 1023; b >= 0; --b) {
                        const int c = (int)s_hist[b];
                        if (above + c >= rem_ties) { b3 = (uint32_t)b; break; }
                        above += c;
                    }
                    s_b3 = b3;
                }
                __syncthreads();
                const uint32_t b3 = s_b3;
                if (s_tie_cnt <= 512) {
                    for (int i = tid; i < s_tie_cnt; i += 256) {
                        const int j = s_ties[i];
                        if ((nc_float_to_ord(__ldg(&sc[j])) & 1023u) > b3) {
                            const int pos = atomicAdd(&s_cnt, 1);
                            if (pos < topk) dst[pos] = j;
                        }
                    }
                    __syncthreads();
                    for (int i = tid; i < s_tie_cnt; i += 256) {
                        const int j = s_ties[i];
                        if ((nc_float_to_ord(__ldg(&sc[j])) & 1023u) == b3) {
                            const int pos = atomicAdd(&s_cnt, 1);
                            if (pos < topk) dst[pos] = j;
                        }
                    }
                    __syncthreads();
                } else {
                    for (int p = 0; p < n_pages; ++p) {
                        if (ps[p] == 0u) continue;
                        const int j = (p << 8) + tid;
                        if (j < N) {
                            const uint32_t u = nc_float_to_ord(__ldg(&sc[j]));
                            if ((u >> 10) == cut_prefix && (u & 1023u) > b3) {
                                const int pos = atomicAdd(&s_cnt, 1);
                                if (pos < topk) dst[pos] = j;
                            }
                        }
                    }
                    __syncthreads();
                    for (int p = 0; p < n_pages; ++p) {
                        if (ps[p] == 0u) continue;
                        const int j = (p << 8) + tid;
                        if (j < N) {
                            const uint32_t u = nc_float_to_ord(__ldg(&sc[j]));
                            if ((u >> 10) == cut_prefix && (u & 1023u) == b3) {
                                const int pos = atomicAdd(&s_cnt, 1);
                                if (pos < topk) dst[pos] = j;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }

    // Union s_hist -> s_win[2048] and sort selected indices ascending for L2 locality!
    if (topk <= NC_HIST_TOPK_MAX) {
        int* s_win = reinterpret_cast<int*>(s_hist);
        int n_pow2 = 1;
        while (n_pow2 < topk && n_pow2 < NC_HIST_TOPK_MAX) n_pow2 <<= 1;
        for (int i = tid; i < n_pow2; i += 256) {
            if (i < topk) {
                const int raw = dst[i];
                s_win[i] = (raw >= 0 && raw < N) ? raw : 0;
            } else {
                s_win[i] = 0x7FFFFFFF;
            }
        }
        __syncthreads();
        for (int k = 2; k <= n_pow2; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = tid; i < n_pow2; i += 256) {
                    const int ixj = i ^ j;
                    if (ixj > i) {
                        const int a = s_win[i], b_id = s_win[ixj];
                        const bool asc = ((i & k) == 0);
                        if ((asc && a > b_id) || (!asc && a < b_id)) {
                            s_win[i] = b_id;
                            s_win[ixj] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }
        for (int i = tid; i < topk; i += 256) {
            const int idx = s_win[i];
            dst[i] = (idx >= 0 && idx < N) ? idx : 0;
        }
    } else {
        for (int i = tid; i < topk; i += 256) {
            const int raw = dst[i];
            if (raw < 0 || raw >= N) dst[i] = 0;
        }
    }
}

// 10. Single-launch Tree-DFlash2 DSA KV & Indexer-K compaction across all `num_dsa` layers:
//     Copies `[pre_pos + path_nodes[k]] -> [pre_pos + k]` for `k = 1 .. n_accept - 1`.
//     Because `path_nodes` is topological (`path_nodes[k] >= k` and strictly increasing), sequential
//     ascending copy per layer is 100% hazard-free in-place.
//     grid: (1, num_dsa, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_compact_tree_all(
        const uint64_t* __restrict__ kv_ptrs,         // [num_dsa]
        const uint64_t* __restrict__ idx_k_ptrs,      // [num_dsa] (0 entries skipped)
        const int* __restrict__ path_nodes,           // [n_accept]
        int pre_pos, int n_accept, int kv_stride, int num_dsa) {
    NC_PDL_ENTRY();
    const int layer = blockIdx.y;
    if (layer >= num_dsa || n_accept <= 1) return;
    const int tid = threadIdx.x;
    uint8_t* kv = reinterpret_cast<uint8_t*>(kv_ptrs[layer]);
    uint8_t* idx = reinterpret_cast<uint8_t*>(idx_k_ptrs[layer]);

    const int kv_u32 = kv_stride >> 2;
    const bool kv_aligned = ((kv_stride & 3) == 0);
    for (int k = 1; k < n_accept; ++k) {
        const int src_rel = path_nodes[k];
        if (src_rel == k) continue;
        const int src_pos = pre_pos + src_rel;
        const int dst_pos = pre_pos + k;
        if (kv != nullptr) {
            if (kv_aligned) {
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(kv + (size_t)src_pos * kv_stride);
                uint32_t* d32 = reinterpret_cast<uint32_t*>(kv + (size_t)dst_pos * kv_stride);
                for (int w = tid; w < kv_u32; w += 256) d32[w] = s32[w];
            } else {
                const uint8_t* sb = kv + (size_t)src_pos * kv_stride;
                uint8_t* db = kv + (size_t)dst_pos * kv_stride;
                for (int b = tid; b < kv_stride; b += 256) db[b] = sb[b];
            }
        }
        if (idx != nullptr) {
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(idx + (size_t)src_pos * 132);
            uint32_t* d32 = reinterpret_cast<uint32_t*>(idx + (size_t)dst_pos * 132);
            if (tid < 33) d32[tid] = s32[tid];
        }
        __syncthreads();
    }
}

// =============================================================================
// 11. ST-TP-026 Helix KV Parallelism (`16`-token striped DSA KV + Indexer K, TP=2..8)
// =============================================================================

// 11a. Helix KV write: writes only tokens owned by `kv_rank`, plus optional local `tree_stage` `[32, kv_stride + 132]`
//      for 0-network-traffic Tree-DFlash2 verify compaction across stripe boundaries.
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_kv_write_helix(
        const __nv_bfloat16* __restrict__ K_in,
        const __nv_bfloat16* __restrict__ V_in,
        const __nv_bfloat16* __restrict__ K_idx_in,
        uint8_t* __restrict__ kv_cache,
        uint8_t* __restrict__ idx_k_cache,
        uint8_t* __restrict__ tree_stage,             // nullable [32, kv_stride + 132] for this layer
        const int* __restrict__ pos_ptr,
        int M, int start_pos, int kv_mode, int k_stride, int v_stride, int kv_rank, int kv_world) {
    NC_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int sp0 = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    const int pos = sp0 + t;
    const bool is_mine = (nc_helix_global_owner(pos, kv_world) == kv_rank);
    const bool need_stage = (tree_stage != nullptr) && (t < 32);
    if (!is_mine && !need_stage) return;

    const int kv_stride = nc_kv_stride(kv_mode);
    const int lpos = nc_helix_global_to_local(pos, kv_world);
    const __nv_bfloat16* k_row = K_in + (size_t)t * k_stride;
    const __nv_bfloat16* v_row = V_in + (size_t)t * v_stride;
    const __nv_bfloat16* ki_row = (K_idx_in != nullptr) ? (K_idx_in + (size_t)t * 128) : nullptr;
    uint8_t* dst1 = is_mine ? (kv_cache + (size_t)lpos * kv_stride) : nullptr;
    uint8_t* dst2 = need_stage ? (tree_stage + (size_t)t * (kv_stride + 132)) : nullptr;
    uint8_t* idst1 = (is_mine && idx_k_cache != nullptr) ? (idx_k_cache + (size_t)lpos * 132) : nullptr;
    uint8_t* idst2 = (need_stage && K_idx_in != nullptr) ? (dst2 + kv_stride) : nullptr;
    nc_dsa_kv_write_row(k_row, v_row, ki_row, dst1, dst2, idst1, idst2, kv_mode, tid);
}

// 11b. Helix Batched KV write (`grid = (M_tot, 1)`, `block = 256`).
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_kv_write_batched_helix(
        const __nv_bfloat16* __restrict__ K_in,
        const __nv_bfloat16* __restrict__ V_in,
        const __nv_bfloat16* __restrict__ K_idx_in,
        const uint64_t* __restrict__ kv_ptrs,
        const uint64_t* __restrict__ idx_k_ptrs,
        const int* __restrict__ row_lane,
        const int* __restrict__ row_pos,
        int M_tot, int kv_mode, int k_stride, int v_stride, int kv_rank, int kv_world) {
    NC_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M_tot) return;
    const int pos = row_pos[t];
    if (nc_helix_global_owner(pos, kv_world) != kv_rank) return;
    const int tid = threadIdx.x;
    const int lane_b = row_lane[t];
    const int lpos = nc_helix_global_to_local(pos, kv_world);
    const __nv_bfloat16* k_row = K_in + (size_t)t * k_stride;
    const __nv_bfloat16* v_row = V_in + (size_t)t * v_stride;
    const __nv_bfloat16* ki_row = (K_idx_in != nullptr) ? (K_idx_in + (size_t)t * 128) : nullptr;
    uint8_t* kv_cache = reinterpret_cast<uint8_t*>(kv_ptrs[lane_b]);
    uint8_t* dst = kv_cache + (size_t)lpos * nc_kv_stride(kv_mode);
    uint8_t* idst = nullptr;
    if (idx_k_ptrs != nullptr) {
        uint8_t* ic = reinterpret_cast<uint8_t*>(idx_k_ptrs[lane_b]);
        if (ic != nullptr) idst = ic + (size_t)lpos * 132;
    }
    nc_dsa_kv_write_row(k_row, v_row, ki_row, dst, nullptr, idst, nullptr, kv_mode, tid);
}

// 11c. Helix Tree-DFlash2 compaction across all DSA layers (`0` cross-GPU traffic via `tree_stage_base`).
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_compact_tree_helix(
        const uint64_t* __restrict__ kv_ptrs,         // [num_dsa]
        const uint64_t* __restrict__ idx_k_ptrs,      // [num_dsa]
        const uint8_t* __restrict__ tree_stage_base,  // [num_dsa, 32, kv_stride + 132]
        int stage_layer_stride,
        const int* __restrict__ path_nodes,
        int pre_pos, int n_accept, int kv_stride, int num_dsa, int kv_rank, int kv_world) {
    NC_PDL_ENTRY();
    const int layer = blockIdx.y;
    if (layer >= num_dsa || n_accept <= 1) return;
    const int tid = threadIdx.x;
    uint8_t* kv = reinterpret_cast<uint8_t*>(kv_ptrs[layer]);
    uint8_t* idx = reinterpret_cast<uint8_t*>(idx_k_ptrs[layer]);
    const uint8_t* stage = tree_stage_base + (size_t)layer * stage_layer_stride;
    const int kv_u32 = kv_stride >> 2;
    const bool kv_aligned = ((kv_stride & 3) == 0);
    const int row_stage_bytes = kv_stride + 132;

    for (int k = 1; k < n_accept; ++k) {
        const int src_rel = path_nodes[k];
        if (src_rel == k) continue;
        const int dst_gpos = pre_pos + k;
        if (nc_helix_global_owner(dst_gpos, kv_world) != kv_rank) continue;
        const int dst_lpos = nc_helix_global_to_local(dst_gpos, kv_world);
        const uint8_t* s_row = stage + (size_t)src_rel * row_stage_bytes;
        if (kv != nullptr) {
            if (kv_aligned) {
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(s_row);
                uint32_t* d32 = reinterpret_cast<uint32_t*>(kv + (size_t)dst_lpos * kv_stride);
                for (int w = tid; w < kv_u32; w += 256) d32[w] = s32[w];
            } else {
                uint8_t* db = kv + (size_t)dst_lpos * kv_stride;
                for (int b = tid; b < kv_stride; b += 256) db[b] = s_row[b];
            }
        }
        if (idx != nullptr) {
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(s_row + kv_stride);
            uint32_t* d32 = reinterpret_cast<uint32_t*>(idx + (size_t)dst_lpos * 132);
            if (tid < 33) d32[tid] = s32[tid];
        }
    }
}

// 11d. Pack rank-local Q `[M, q_stride]` into head-major `[H_ALL, M, 256]` for 1-RTT `all_gather_bytes`.
//      grid = (div_ceil(M * nh_local, 8), 1, 1), block = 256 (1 warp = 1 [256] BF16 row).
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_pack_q_hm(
        const __nv_bfloat16* __restrict__ Q,          // [M, q_stride]
        __nv_bfloat16* __restrict__ q_hm,             // [H_ALL, M, 256]
        int M, int nh_local, int h0, int q_stride) {
    NC_PDL_ENTRY();
    const int tid = threadIdx.x;
    const int row = blockIdx.x * 8 + (tid >> 5);
    if (row >= M * nh_local) return;
    const int lane = tid & 31;
    const int t = row / nh_local;
    const int h = row - t * nh_local;
    *reinterpret_cast<uint4*>(q_hm + (((size_t)(h0 + h) * M + t) * 256 + lane * 8)) =
        *reinterpret_cast<const uint4*>(Q + (size_t)t * q_stride + (size_t)h * 256 + lane * 8);
}

// 11e. Helix FP8 Tensor-Core Lightning Indexer scorer (Single & Tree).
extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_dsa_idx_score_helix_tc(
        const uint8_t* __restrict__ q_fp8,
        const float* __restrict__ w_eff,
        const uint8_t* __restrict__ idx_k_cache,
        float* __restrict__ scores,
        uint32_t* __restrict__ hist_g,
        const int* __restrict__ pos_ptr,
        int M, int n_I, int start_pos, int S_len, int S_stride,
        int kv_rank, int kv_world,
        const uint32_t* __restrict__ tree_anc_mask) {
    NC_PDL_ENTRY();
    nc_dsa_idx_score_tc_body(
        q_fp8, w_eff, idx_k_cache, scores, hist_g, pos_ptr,
        M, n_I, start_pos, S_len, S_stride, tree_anc_mask, kv_rank, kv_world);
}

// 11f. Helix Batched FP8 Tensor-Core Lightning Indexer (`grid = (gx, M_tot, 1)`, `block = 128`).
extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_dsa_idx_score_helix_tc_batched(
        const uint8_t* __restrict__ q_fp8,
        const float* __restrict__ w_eff,
        const uint64_t* __restrict__ idx_k_ptrs,
        float* __restrict__ scores,
        uint32_t* __restrict__ hist_g,
        const int* __restrict__ row_lane,
        const int* __restrict__ row_pos,
        int M_tot, int n_I, int topk, int S_stride, int kv_rank, int kv_world) {
    NC_PDL_ENTRY();
    const int t = blockIdx.y;
    if (t >= M_tot) return;
    const int q_pos = row_pos[t];
    if (q_pos + 1 <= topk) return;
    const int slen = nc_helix_local_count(q_pos + 1, kv_rank, kv_world);
    if (slen <= 0) return;
    const uint8_t* idx_k_cache = reinterpret_cast<const uint8_t*>(idx_k_ptrs[row_lane[t]]);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int gid = lane >> 2;

    __shared__ uint32_t s_Q[16][36];
    __shared__ float    s_w[16];
    __shared__ uint32_t s_K[64][36];
    __shared__ float    s_sk[64];
    __shared__ uint32_t s_hist[1][256];

    for (int idx = tid; idx < n_I * 32; idx += 128) {
        const int r = idx >> 5;
        const int w4 = idx & 31;
        const uint8_t* qr = q_fp8 + ((size_t)t * n_I + r) * 128;
        s_Q[r][w4] = *reinterpret_cast<const uint32_t*>(qr + w4 * 4);
    }
    if (n_I < 16) {
        for (int idx = tid + n_I * 32; idx < 16 * 32; idx += 128) {
            s_Q[idx >> 5][idx & 31] = 0u;
        }
    }
    if (tid < 16) s_w[tid] = (tid < n_I) ? w_eff[(size_t)t * n_I + tid] : 0.0f;
    if (hist_g != nullptr) {
        for (int i = tid; i < 256; i += 128) s_hist[0][i] = 0u;
    }
    __syncthreads();

    const float wa = s_w[gid];
    const float wb = s_w[gid + 8];
    const int step = gridDim.x * 64;

    for (int s0 = blockIdx.x * 64; s0 < slen; s0 += step) {
        for (int idx = tid; idx < 64 * 32; idx += 128) {
            const int k = idx >> 5;
            const int w4 = idx & 31;
            const int s = s0 + k;
            if (s < slen) {
                const uint8_t* kc = idx_k_cache + (size_t)s * 132;
                s_K[k][w4] = *reinterpret_cast<const uint32_t*>(kc + w4 * 4);
            } else {
                s_K[k][w4] = 0u;
            }
        }
        if (tid < 64) {
            const int s = s0 + tid;
            s_sk[tid] = (s < slen) ? *reinterpret_cast<const float*>(idx_k_cache + (size_t)s * 132 + 128) : 0.0f;
        }
        __syncthreads();

        // Every local index `0 <= s < slen` maps strictly to `g_pos <= q_pos`, so passing `&slen` is exact!
        nc_dsa_idx_score_tc_chunk_row(
            s_Q, s_K, s_sk, wa, wb, s0, slen, n_I,
            &slen, t, 1, scores, S_stride, s_hist, hist_g, 1);
        __syncthreads();
    }
    if (hist_g != nullptr) {
        __syncthreads();
        for (int i = tid; i < 256; i += 128) {
            const uint32_t c = s_hist[0][i];
            if (c != 0u) atomicAdd(hist_g + (size_t)t * 256 + i, c);
        }
    }
}

// 11g. Helix local Top-K selector (single/tree/batched, unsorted before global merge).
//      grid = (M, 1), block = 1024
extern "C" __global__ __launch_bounds__(1024, 1) void nemochonk_dsa_select_topk_helix(
        const float* __restrict__ scores,
        uint32_t* __restrict__ hist_g,
        int* __restrict__ topk_idx,
        const int* __restrict__ pos_ptr,
        const int* __restrict__ row_pos,
        int M, int start_pos, int S_stride, int topk, int kv_rank, int kv_world) {
    NC_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int q_pos = (row_pos != nullptr)
        ? row_pos[t]
        : (((pos_ptr != nullptr) ? *pos_ptr : start_pos) + t);
    const int local_len = nc_helix_local_count(q_pos + 1, kv_rank, kv_world);
    nc_dsa_select_topk_hist_body(scores, hist_g, topk_idx, t, local_len, S_stride, topk, true);
}

// 11h. Pack local Top-K into `u64 = (ord << 32) | (0xFFFFFFFFu - g_pos)` (`0ull` = empty/non-causal).
//      grid = (M, 1), block = 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_helix_pack_topk(
        const float* __restrict__ scores,
        const int* __restrict__ local_topk_idx,
        uint64_t* __restrict__ out_packed,
        const int* __restrict__ pos_ptr,
        const int* __restrict__ row_pos,
        int M, int start_pos, int S_stride, int topk, int kv_rank, int kv_world) {
    NC_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int q_pos = (row_pos != nullptr)
        ? row_pos[t]
        : (((pos_ptr != nullptr) ? *pos_ptr : start_pos) + t);
    uint64_t* dst = out_packed + (size_t)t * topk;
    if (q_pos + 1 <= topk) {
        for (int j = tid; j < topk; j += 256) dst[j] = 0ull;
        return;
    }
    const float* sc = scores + (size_t)t * S_stride;
    const int* loc = local_topk_idx + (size_t)t * topk;
    for (int j = tid; j < topk; j += 256) {
        const int lpos = loc[j];
        if (lpos < 0) {
            dst[j] = 0ull;
        } else {
            const float sv = __ldg(sc + lpos);
            if (!isfinite(sv)) {
                dst[j] = 0ull;
            } else {
                const int g_pos = nc_helix_local_to_global(lpos, kv_rank, kv_world);
                const uint32_t ord = nc_float_to_ord(sv);
                dst[j] = ((uint64_t)ord << 32) | (uint64_t)(0xFFFFFFFFu - (uint32_t)g_pos);
            }
        }
    }
}

// 11i. Exact 8-pass MSB radix Top-K merge across `[kv_world, M, topk]` `u64` entries!
//      Emits local indices belonging to `kv_rank` + `out_ncand[t]`. Works with 0 SMEM overflow for W=2..8!
//      grid = (M, 1), block = 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_helix_topk_merge(
        const uint64_t* __restrict__ gathered,        // [kv_world, M, topk]
        int* __restrict__ out_topk_idx,               // [M, topk]
        int* __restrict__ out_ncand,                  // [M]
        const int* __restrict__ pos_ptr,
        const int* __restrict__ row_pos,
        int M, int start_pos, int topk, int kv_rank, int kv_world) {
    NC_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_pos = (row_pos != nullptr)
        ? row_pos[t]
        : (((pos_ptr != nullptr) ? *pos_ptr : start_pos) + t);
    int* out = out_topk_idx + (size_t)t * topk;

    if (q_pos + 1 <= topk) {
        const int nl = nc_helix_local_count(q_pos + 1, kv_rank, kv_world);
        for (int j = tid; j < topk; j += 256) out[j] = (j < nl) ? j : -1;
        if (tid == 0) out_ncand[t] = nl;
        return;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ int s_wcnt[8];
    __shared__ int s_tot;
    __shared__ int s_bin;
    __shared__ int s_kp;
    __shared__ int s_my_cnt;

    const int tot_slots = kv_world * topk;
    int loc_valid = 0;
    for (int u = tid; u < tot_slots; u += 256) {
        const int r = u / topk;
        const int j = u - r * topk;
        if (__ldg(gathered + ((size_t)r * M + t) * topk + j) != 0ull) ++loc_valid;
    }
    for (int off = 16; off > 0; off >>= 1) loc_valid += __shfl_down_sync(0xFFFFFFFFu, loc_valid, off);
    if (lane == 0) s_wcnt[warp] = loc_valid;
    __syncthreads();
    if (tid == 0) {
        int sum = 0;
        for (int w = 0; w < 8; ++w) sum += s_wcnt[w];
        s_tot = sum;
        s_my_cnt = 0;
    }
    __syncthreads();

    uint64_t t_cut = 1ull;
    if (s_tot > topk) {
        uint64_t prefix = 0ull, mask = 0ull;
        int kp = topk;
        for (int pass = 7; pass >= 0; --pass) {
            const int shift = pass * 8;
            s_hist[tid] = 0u;
            __syncthreads();
            for (int u = tid; u < tot_slots; u += 256) {
                const int r = u / topk;
                const int j = u - r * topk;
                const uint64_t key = __ldg(gathered + ((size_t)r * M + t) * topk + j);
                if (key != 0ull && (key & mask) == prefix) {
                    atomicAdd(&s_hist[(int)((key >> shift) & 0xFFull)], 1u);
                }
            }
            __syncthreads();
            if (tid == 0) {
                int cum = 0, bin = 0, rem = kp;
                for (int b = 255; b >= 0; --b) {
                    const int c = (int)s_hist[b];
                    if (cum + c >= kp) { bin = b; rem = kp - cum; break; }
                    cum += c;
                }
                s_bin = bin;
                s_kp = rem;
            }
            __syncthreads();
            prefix |= ((uint64_t)s_bin) << shift;
            mask |= 0xFFull << shift;
            kp = s_kp;
            __syncthreads();
        }
        t_cut = prefix;
    }

    const uint64_t* my_g = gathered + ((size_t)kv_rank * M + t) * topk;
    for (int j = tid; j < topk; j += 256) {
        const uint64_t key = __ldg(my_g + j);
        if (key != 0ull && key >= t_cut) {
            const int g_pos = (int)(0xFFFFFFFFu - (uint32_t)key);
            const int lpos = nc_helix_global_to_local(g_pos, kv_world);
            const int dst = atomicAdd(&s_my_cnt, 1);
            if (dst < topk) out[dst] = lpos;
        }
    }
    __syncthreads();

    const int my_cnt = min(s_my_cnt, topk);
    for (int j = my_cnt + tid; j < topk; j += 256) out[j] = -1;
    if (tid == 0) out_ncand[t] = my_cnt;
}

// 11j. Helix Split-K Head-as-M BF16 TC MQA Attention across all `H_ALL` heads (`q_hm [H_ALL, M, 256]`).
//      grid = (M, n_splits, div_ceil(H_ALL, 16)), block = 128
extern "C" __global__ __launch_bounds__(128, 3) void nemochonk_dsa_mqa_helix_split(
        const __nv_bfloat16* __restrict__ q_hm,       // [H_ALL, M, 256]
        const uint8_t* __restrict__ kv_cache,
        const int* __restrict__ topk_idx,             // nullable [M, topk]
        const int* __restrict__ helix_ncand,          // nullable [M]
        float* __restrict__ partial_out,              // [M, H_ALL, n_splits, 256]
        float* __restrict__ partial_m,                // [M, H_ALL, n_splits]
        float* __restrict__ partial_l,                // [M, H_ALL, n_splits]
        const int* __restrict__ pos_ptr,
        int M, int n_heads_all, int start_pos, int topk, int n_splits, int kv_mode,
        int kv_rank, int kv_world,
        const uint32_t* __restrict__ tree_anc_mask) {
    NC_PDL_ENTRY();
    const int t = blockIdx.x;
    const int sp = blockIdx.y;
    const int h0 = blockIdx.z * 16;
    if (t >= M || sp >= n_splits || h0 >= n_heads_all) return;
    const int h_cnt = min(16, n_heads_all - h0);
    const int sp0 = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    const int q_pos = sp0 + t;
    const int* idx_row = (topk_idx != nullptr) ? (topk_idx + (size_t)t * topk) : nullptr;
    const int n_cand = (idx_row != nullptr)
        ? ((helix_ncand != nullptr) ? helix_ncand[t] : topk)
        : nc_helix_local_count(q_pos + 1, kv_rank, kv_world);
    const int chunk = (n_cand + n_splits - 1) / n_splits;
    const int i0 = sp * chunk;
    const int i1 = min(i0 + chunk, n_cand);
    const __nv_bfloat16* q_tok = q_hm + ((size_t)h0 * M + t) * 256;
    nc_dsa_mqa_tc_core<true>(
        q_tok, kv_cache, idx_row, nullptr, partial_out, partial_m, partial_l,
        t, h0, h_cnt, n_heads_all, q_pos, i0, i1, kv_mode, sp, n_splits,
        sp0, tree_anc_mask, M * 256, kv_rank, kv_world);
}

// 11k. Helix Batched Split-K Head-as-M BF16 TC MQA Attention (`grid = (M_tot, n_splits, div_ceil(H_ALL, 16))`).
extern "C" __global__ __launch_bounds__(128, 3) void nemochonk_dsa_mqa_helix_split_batched(
        const __nv_bfloat16* __restrict__ q_hm,
        const uint64_t* __restrict__ kv_ptrs,
        const int* __restrict__ topk_idx,
        const int* __restrict__ helix_ncand,
        float* __restrict__ partial_out,
        float* __restrict__ partial_m,
        float* __restrict__ partial_l,
        const int* __restrict__ row_lane,
        const int* __restrict__ row_pos,
        int M_tot, int n_heads_all, int topk, int n_splits, int kv_mode, int kv_rank, int kv_world) {
    NC_PDL_ENTRY();
    const int t = blockIdx.x;
    const int sp = blockIdx.y;
    const int h0 = blockIdx.z * 16;
    if (t >= M_tot || sp >= n_splits || h0 >= n_heads_all) return;
    const int h_cnt = min(16, n_heads_all - h0);
    const int q_pos = row_pos[t];
    const uint8_t* kv_cache = reinterpret_cast<const uint8_t*>(kv_ptrs[row_lane[t]]);
    const bool use_tk = (topk_idx != nullptr) && (q_pos + 1 > topk);
    const int n_cand = use_tk
        ? ((helix_ncand != nullptr) ? helix_ncand[t] : topk)
        : nc_helix_local_count(q_pos + 1, kv_rank, kv_world);
    const int chunk = (n_cand + n_splits - 1) / n_splits;
    const int i0 = sp * chunk;
    const int i1 = min(i0 + chunk, n_cand);
    const int* idx_row = use_tk ? (topk_idx + (size_t)t * topk) : nullptr;
    const __nv_bfloat16* q_tok = q_hm + ((size_t)h0 * M_tot + t) * 256;
    nc_dsa_mqa_tc_core<true>(
        q_tok, kv_cache, idx_row, nullptr, partial_out, partial_m, partial_l,
        t, h0, h_cnt, n_heads_all, q_pos, i0, i1, kv_mode, sp, n_splits,
        0, nullptr, M_tot * 256, kv_rank, kv_world);
}

// 11l. Reduce split-K partials & pack `(O, m, l)` into `a2a_src[dst_r, t, dst_hl, 260]` (`h_dst[h] = (dst_r << 16) | dst_hl`).
//      grid = (H_ALL, M), block = 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_helix_pack_oml(
        const float* __restrict__ partial_out,        // [M, H_ALL, n_splits, 256]
        const float* __restrict__ partial_m,          // [M, H_ALL, n_splits]
        const float* __restrict__ partial_l,          // [M, H_ALL, n_splits]
        float* __restrict__ a2a_src,                  // [W, M, h_max, 260]
        const uint32_t* __restrict__ h_dst,           // [H_ALL]
        int M, int H_ALL, int n_splits, int h_max) {
    NC_PDL_ENTRY();
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= H_ALL || t >= M) return;
    const int tid = threadIdx.x;
    const size_t base = ((size_t)t * H_ALL + h) * n_splits;

    float gm = -INFINITY;
    for (int s = 0; s < n_splits; ++s) gm = fmaxf(gm, partial_m[base + s]);
    float gl = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ms = partial_m[base + s];
        const float ls = partial_l[base + s];
        if (ls > 0.0f && isfinite(ms)) {
            const float scale = nc_exp2_fast(ms - gm);
            gl = fmaf(ls, scale, gl);
            acc = fmaf(partial_out[(base + s) * 256 + tid], scale, acc);
        }
    }
    const uint32_t hd = h_dst[h];
    const int dst_r = (int)(hd >> 16);
    const int dst_hl = (int)(hd & 0xFFFFu);
    float* dst = a2a_src + ((((size_t)dst_r * M + t) * h_max + dst_hl) * 260);
    dst[tid] = acc;
    if (tid == 0) {
        dst[256] = gm;
        dst[257] = gl;
        dst[258] = 0.0f;
        dst[259] = 0.0f;
    }
}

// 11m. Merge `(O, m, l)` received via 1-RTT All-to-All across all `kv_world` ranks -> BF16 `[M, nh_local, 256]`.
//      grid = (nh_local, M), block = 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_helix_merge(
        const float* __restrict__ a2a_dst,            // [W, M, h_max, 260]
        __nv_bfloat16* __restrict__ out,              // [M, nh_local, 256]
        int M, int nh_local, int kv_world, int h_max) {
    NC_PDL_ENTRY();
    const int hl = blockIdx.x;
    const int t = blockIdx.y;
    if (hl >= nh_local || t >= M) return;
    const int tid = threadIdx.x;

    float gm = -INFINITY;
    for (int r = 0; r < kv_world; ++r) {
        const float* src = a2a_dst + ((((size_t)r * M + t) * h_max + hl) * 260);
        gm = fmaxf(gm, src[256]);
    }
    float gl = 0.0f;
    float acc = 0.0f;
    for (int r = 0; r < kv_world; ++r) {
        const float* src = a2a_dst + ((((size_t)r * M + t) * h_max + hl) * 260);
        const float ms = src[256];
        const float ls = src[257];
        if (ls > 0.0f && isfinite(ms)) {
            const float scale = nc_exp2_fast(ms - gm);
            gl = fmaf(ls, scale, gl);
            acc = fmaf(src[tid], scale, acc);
        }
    }
    const float val = (gl > 0.0f) ? (acc / gl) : 0.0f;
    out[((size_t)t * nh_local + hl) * 256 + tid] = __float2bfloat16_rn(val);
}

// =============================================================================
// 12. Phase F4 Upgrades:
//     - ST-ATTN-027 2-Split Certified Streaming Top-2048 Prefill Indexer (zero O(M*S) DRAM)
//     - ST-ATTN-041 Hydragen Shared-Prefix Batched Dense MQA & Suffix Split
//     - First-2048 / G=2 Union Sparse MQA + Cascade-DSA Shared-Prefix KV Dedup (`nh <= 8`)
// =============================================================================

template <int NI>
__device__ __forceinline__ void nc_dsa_idx_score_tc_wide_win_body(
        const uint8_t* __restrict__ q_fp8,            // [M, NI, 128] E4M3
        const float* __restrict__ w_eff,              // [M, NI] F32
        const uint8_t* __restrict__ idx_k_cache,      // [win_k1, 132]
        float* __restrict__ win_scores,               // [M, win_stride]
        uint32_t* __restrict__ hist_g,                // nullable [M, 256]
        int M, int start_pos, int win_k0, int win_k1, int win_stride) {
    const int t0 = blockIdx.y * 16;
    if (t0 >= M) return;
    const int t_cnt = min(16, M - t0);
    const int max_qp = start_pos + t0 + t_cnt - 1;
    const int w_end = min(win_k1, max_qp + 1);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    __shared__ uint32_t s_Q[NI][16][36];
    __shared__ float    s_w[NI][16];
    __shared__ uint32_t s_K[64][36];
    __shared__ float    s_sk[64];
    __shared__ uint32_t s_hist[(NI <= 8) ? 16 : 1][(NI <= 8) ? 256 : 1];

    for (int idx = tid; idx < NI * 16 * 32; idx += 128) {
        const int w4 = idx & 31;
        const int hr = idx >> 5;
        const int r = hr / NI;
        const int h = hr - r * NI;
        if (r < t_cnt) {
            const uint8_t* qr = q_fp8 + ((size_t)(t0 + r) * NI + h) * 128;
            s_Q[h][r][w4] = *reinterpret_cast<const uint32_t*>(qr + w4 * 4);
        } else {
            s_Q[h][r][w4] = 0u;
        }
    }
    for (int idx = tid; idx < NI * 16; idx += 128) {
        const int r = idx / NI;
        const int h = idx - r * NI;
        s_w[h][r] = (r < t_cnt) ? w_eff[(size_t)(t0 + r) * NI + h] : 0.0f;
    }
    if constexpr (NI <= 8) {
        if (hist_g != nullptr) {
            for (int idx = tid; idx < t_cnt * 256; idx += 128) (&s_hist[0][0])[idx] = 0u;
        }
    }
    __syncthreads();

    const int k_lo = warp * 16;
    const int k_hi = k_lo + 8;
    const int step = gridDim.x * 64;

    for (int s0 = win_k0 + blockIdx.x * 64; s0 < w_end; s0 += step) {
        for (int idx = tid; idx < 64 * 32; idx += 128) {
            const int k = idx >> 5;
            const int w4 = idx & 31;
            const int s = s0 + k;
            s_K[k][w4] = (s < w_end)
                ? *reinterpret_cast<const uint32_t*>(idx_k_cache + (size_t)s * 132 + w4 * 4)
                : 0u;
        }
        if (tid < 64) {
            const int s = s0 + tid;
            s_sk[tid] = (s < w_end)
                ? *reinterpret_cast<const float*>(idx_k_cache + (size_t)s * 132 + 128)
                : 0.0f;
        }
        __syncthreads();

        float tot0[4] = {0.f, 0.f, 0.f, 0.f};
        float tot1[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll 1
        for (int h = 0; h < NI; ++h) {
            float d0[4] = {0.f, 0.f, 0.f, 0.f};
            float d1[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {
                const uint32_t a0 = s_Q[h][gid][kk + tig];
                const uint32_t a1 = s_Q[h][gid + 8][kk + tig];
                const uint32_t a2 = s_Q[h][gid][kk + 4 + tig];
                const uint32_t a3 = s_Q[h][gid + 8][kk + 4 + tig];
                const uint32_t b00 = s_K[k_lo + gid][kk + tig];
                const uint32_t b01 = s_K[k_lo + gid][kk + 4 + tig];
                const uint32_t b10 = s_K[k_hi + gid][kk + tig];
                const uint32_t b11 = s_K[k_hi + gid][kk + 4 + tig];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
                    : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]),
                      "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01), "r"(b10), "r"(b11)
                );
            }
            const float wa = s_w[h][gid];
            const float wb = s_w[h][gid + 8];
            tot0[0] = fmaf(fmaxf(d0[0], 0.0f), wa, tot0[0]);
            tot0[1] = fmaf(fmaxf(d0[1], 0.0f), wa, tot0[1]);
            tot0[2] = fmaf(fmaxf(d0[2], 0.0f), wb, tot0[2]);
            tot0[3] = fmaf(fmaxf(d0[3], 0.0f), wb, tot0[3]);
            tot1[0] = fmaf(fmaxf(d1[0], 0.0f), wa, tot1[0]);
            tot1[1] = fmaf(fmaxf(d1[1], 0.0f), wa, tot1[1]);
            tot1[2] = fmaf(fmaxf(d1[2], 0.0f), wb, tot1[2]);
            tot1[3] = fmaf(fmaxf(d1[3], 0.0f), wb, tot1[3]);
        }

        const int s_a0 = s0 + k_lo + 2 * tig, s_a1 = s_a0 + 1;
        const int s_b0 = s0 + k_hi + 2 * tig, s_b1 = s_b0 + 1;
        const float ska0 = s_sk[k_lo + 2 * tig], ska1 = s_sk[k_lo + 2 * tig + 1];
        const float skb0 = s_sk[k_hi + 2 * tig], skb1 = s_sk[k_hi + 2 * tig + 1];
        auto emit_win = [&](int ql, int gs, float val) {
            const int qp = start_pos + t0 + ql;
            if (gs < win_k1 && gs <= qp) {
                win_scores[(size_t)(t0 + ql) * win_stride + (gs - win_k0)] = val;
                if (hist_g != nullptr) {
                    const int bn = nc_ord_bin(nc_float_to_ord(val));
                    if constexpr (NI <= 8) {
                        atomicAdd(&s_hist[ql][bn], 1u);
                    } else {
                        atomicAdd(hist_g + (size_t)(t0 + ql) * 256 + bn, 1u);
                    }
                }
            } else if (gs < win_k1) {
                win_scores[(size_t)(t0 + ql) * win_stride + (gs - win_k0)] = -INFINITY;
            }
        };
        if (gid < t_cnt) {
            emit_win(gid, s_a0, tot0[0] * ska0);
            emit_win(gid, s_a1, tot0[1] * ska1);
            emit_win(gid, s_b0, tot1[0] * skb0);
            emit_win(gid, s_b1, tot1[1] * skb1);
        }
        if (gid + 8 < t_cnt) {
            emit_win(gid + 8, s_a0, tot0[2] * ska0);
            emit_win(gid + 8, s_a1, tot0[3] * ska1);
            emit_win(gid + 8, s_b0, tot1[2] * skb0);
            emit_win(gid + 8, s_b1, tot1[3] * skb1);
        }
        __syncthreads();
    }
    if constexpr (NI <= 8) {
        if (hist_g != nullptr) {
            for (int idx = tid; idx < t_cnt * 256; idx += 128) {
                const int ql = idx >> 8, bn = idx & 255;
                const uint32_t c = s_hist[ql][bn];
                if (c != 0u) atomicAdd(hist_g + (size_t)(t0 + ql) * 256 + bn, c);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_dsa_idx_score_tc_wide_win_h4(
        const uint8_t* __restrict__ q_fp8, const float* __restrict__ w_eff,
        const uint8_t* __restrict__ idx_k_cache, float* __restrict__ win_scores,
        uint32_t* __restrict__ hist_g, int M, int start_pos, int win_k0, int win_k1, int win_stride) {
    NC_PDL_ENTRY();
    nc_dsa_idx_score_tc_wide_win_body<4>(q_fp8, w_eff, idx_k_cache, win_scores, hist_g, M, start_pos, win_k0, win_k1, win_stride);
}

extern "C" __global__ __launch_bounds__(128, 3) void nemochonk_dsa_idx_score_tc_wide_win_h8(
        const uint8_t* __restrict__ q_fp8, const float* __restrict__ w_eff,
        const uint8_t* __restrict__ idx_k_cache, float* __restrict__ win_scores,
        uint32_t* __restrict__ hist_g, int M, int start_pos, int win_k0, int win_k1, int win_stride) {
    NC_PDL_ENTRY();
    nc_dsa_idx_score_tc_wide_win_body<8>(q_fp8, w_eff, idx_k_cache, win_scores, hist_g, M, start_pos, win_k0, win_k1, win_stride);
}

extern "C" __global__ __launch_bounds__(128, 1) void nemochonk_dsa_idx_score_tc_wide_win_h16(
        const uint8_t* __restrict__ q_fp8, const float* __restrict__ w_eff,
        const uint8_t* __restrict__ idx_k_cache, float* __restrict__ win_scores,
        uint32_t* __restrict__ hist_g, int M, int start_pos, int win_k0, int win_k1, int win_stride) {
    NC_PDL_ENTRY();
    nc_dsa_idx_score_tc_wide_win_body<16>(q_fp8, w_eff, idx_k_cache, win_scores, hist_g, M, start_pos, win_k0, win_k1, win_stride);
}

// 12b. ST-ATTN-027 Windowed Radix Extractor + Associative Merge (`<= 4096` pairs in SMEM!).
//      Eliminates O(M * S) global DRAM scores matrix while matching global radix tie-break exactness.
//      grid = (M, 1, 1), block = 1024
extern "C" __global__ __launch_bounds__(1024, 1) void nemochonk_dsa_idx_stream_select_merge(
        const float* __restrict__ win_scores,         // [M, win_stride]
        uint32_t* __restrict__ hist_g,                // nullable [M, 256]
        float* __restrict__ acc_vals,                 // [M, topk]
        int* __restrict__ acc_idx,                    // [M, topk]
        int* __restrict__ out_topk,                   // [M, topk]
        int M, int start_pos, int win_k0, int win_k1, int win_stride,
        int topk, int is_first, int is_last) {
    NC_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M || topk > NC_HIST_TOPK_MAX) return;
    const int tid = threadIdx.x;
    const int q_pos = start_pos + t;
    const int q_k_end = min(win_k1, q_pos + 1);
    const int w_len = max(0, q_k_end - win_k0);

    __shared__ uint32_t s_rhist[256];
    __shared__ int      s_wsum[33];
    __shared__ int      s_bin;
    __shared__ int      s_kp;
    __shared__ int      s_win_idx[NC_HIST_TOPK_MAX];
    __shared__ float    s_win_val[NC_HIST_TOPK_MAX];
    __shared__ int      s_acc_idx[NC_HIST_TOPK_MAX];
    __shared__ float    s_acc_val[NC_HIST_TOPK_MAX];

    auto sort_and_write_acc = [&](const int* src_idx) {
        int* dst = out_topk + (size_t)t * topk;
        for (int i = tid; i < NC_HIST_TOPK_MAX; i += 1024) {
            s_acc_idx[i] = (i < topk) ? src_idx[i] : 0x7FFFFFFF;
        }
        __syncthreads();
        int n_pow2 = 1;
        while (n_pow2 < topk && n_pow2 < NC_HIST_TOPK_MAX) n_pow2 <<= 1;
        for (int k = 2; k <= n_pow2; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = tid; i < n_pow2; i += 1024) {
                    const int ixj = i ^ j;
                    if (ixj > i) {
                        const int a = s_acc_idx[i], b_id = s_acc_idx[ixj];
                        const bool asc = ((i & k) == 0);
                        if ((asc && a > b_id) || (!asc && a < b_id)) {
                            s_acc_idx[i] = b_id;
                            s_acc_idx[ixj] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }
        for (int i = tid; i < topk; i += 1024) dst[i] = s_acc_idx[i];
    };

    if (w_len <= 0) {
        nc_zero_hist_row(hist_g, t, tid);
        if (!is_first && is_last) {
            for (int i = tid; i < topk; i += 1024) s_win_idx[i] = acc_idx[(size_t)t * topk + i];
            __syncthreads();
            sort_and_write_acc(s_win_idx);
        }
        return;
    }

    // 1. Extract Top-n_take = min(topk, w_len) from win_scores[t, 0..w_len)
    const int n_take = min(topk, w_len);
    const float* sc_row = win_scores + (size_t)t * win_stride;
    if (w_len <= topk) {
        for (int i = tid; i < topk; i += 1024) {
            if (i < w_len) {
                s_win_idx[i] = win_k0 + i;
                s_win_val[i] = __ldg(sc_row + i);
            } else {
                s_win_idx[i] = 0x7FFFFFFF;
                s_win_val[i] = -INFINITY;
            }
        }
        nc_zero_hist_row(hist_g, t, tid);
        __syncthreads();
    } else {
        if (tid < 256) {
            s_rhist[tid] = (hist_g != nullptr) ? hist_g[(size_t)t * 256 + tid] : 0u;
        }
        __syncthreads();
        if (hist_g == nullptr) {
            for (int base = 0; base < w_len; base += 1024) {
                const int j = base + tid;
                if (j < w_len) {
                    const uint32_t ord = nc_float_to_ord(__ldg(sc_row + j));
                    atomicAdd(&s_rhist[nc_ord_bin(ord)], 1u);
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            int cum = 0, b = 0, rem = n_take;
            for (int i = 255; i >= 0; --i) {
                const int c = (int)s_rhist[i];
                if (cum + c >= n_take) { b = i; rem = n_take - cum; break; }
                cum += c;
            }
            s_bin = b;
            s_kp = rem;
        }
        __syncthreads();
        const int bcut = s_bin;
        int kp = s_kp;
        // `nc_ord_bin` bins are not the top byte of `ord`: refine over all 32 bits inside the cut bin.
        uint32_t prefix = 0u;
        uint32_t mask = 0u;
        #pragma unroll
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (tid < 256) s_rhist[tid] = 0u;
            __syncthreads();
            for (int base = 0; base < w_len; base += 1024) {
                const int j = base + tid;
                if (j < w_len) {
                    const uint32_t ord = nc_float_to_ord(__ldg(sc_row + j));
                    if (nc_ord_bin(ord) == bcut && (ord & mask) == prefix) atomicAdd(&s_rhist[(ord >> shift) & 0xFFu], 1u);
                }
            }
            __syncthreads();
            if (tid == 0) {
                int cum = 0, bin = 0, rem = kp;
                for (int i = 255; i >= 0; --i) {
                    const int c = (int)s_rhist[i];
                    if (cum + c >= kp) { bin = i; rem = kp - cum; break; }
                    cum += c;
                }
                s_bin = bin;
                s_kp = rem;
            }
            __syncthreads();
            prefix |= ((uint32_t)s_bin) << shift;
            mask |= 0xFFu << shift;
            kp = s_kp;
            __syncthreads();
        }
        const uint32_t T_final = prefix;
        int run_sel = 0, run_eq = 0;
        for (int base = 0; base < w_len; base += 1024) {
            const int j = base + tid;
            bool gt = false, eq = false;
            float sv = -INFINITY;
            if (j < w_len) {
                sv = __ldg(sc_row + j);
                const uint32_t ord = nc_float_to_ord(sv);
                const int bn = nc_ord_bin(ord);
                gt = (bn > bcut) || (bn == bcut && ord > T_final);
                eq = (bn == bcut && ord == T_final);
            }
            int p_eq, t_eq, p_sel, t_sel;
            nc_exscan_1024(eq ? 1 : 0, p_eq, t_eq, s_wsum);
            const bool selected = gt || (eq && (run_eq + p_eq) < kp);
            nc_exscan_1024(selected ? 1 : 0, p_sel, t_sel, s_wsum);
            if (selected) {
                const int dst = run_sel + p_sel;
                if (dst < topk) {
                    s_win_idx[dst] = win_k0 + j;
                    s_win_val[dst] = sv;
                }
            }
            run_sel += t_sel;
            run_eq += t_eq;
        }
        nc_zero_hist_row(hist_g, t, tid);
        __syncthreads();
    }

    if (is_first) {
        if (is_last) {
            sort_and_write_acc(s_win_idx);
        } else {
            float* dst_v = acc_vals + (size_t)t * topk;
            int* dst_i = acc_idx + (size_t)t * topk;
            for (int i = tid; i < topk; i += 1024) {
                dst_v[i] = s_win_val[i];
                dst_i[i] = s_win_idx[i];
            }
        }
        return;
    }

    // 2. Load prior acc_vals/acc_idx and select Top-topk across n_tot <= 2 * topk in SMEM!
    const int* g_ai = acc_idx + (size_t)t * topk;
    const float* g_av = acc_vals + (size_t)t * topk;
    for (int i = tid; i < topk; i += 1024) {
        s_acc_idx[i] = g_ai[i];
        s_acc_val[i] = g_av[i];
    }
    __syncthreads();

    // Notice n_tot = 2 * topk items: indices [0..topk) = acc (< win_k0), [topk..2*topk) = win (>= win_k0)
    const int n_tot = 2 * topk;
    if (tid < 256) s_rhist[tid] = 0u;
    __syncthreads();
    for (int idx = tid; idx < n_tot; idx += 1024) {
        const float v = (idx < topk) ? s_acc_val[idx] : s_win_val[idx - topk];
        const int kid = (idx < topk) ? s_acc_idx[idx] : s_win_idx[idx - topk];
        if (kid < 0x7FFFFFFF) {
            atomicAdd(&s_rhist[nc_ord_bin(nc_float_to_ord(v))], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int cum = 0, b = 0, rem = topk;
        for (int i = 255; i >= 0; --i) {
            const int c = (int)s_rhist[i];
            if (cum + c >= topk) { b = i; rem = topk - cum; break; }
            cum += c;
        }
        s_bin = b;
        s_kp = rem;
    }
    __syncthreads();
    const int bcut2 = s_bin;
    int kp2 = s_kp;
    uint32_t prefix2 = 0u;
    uint32_t mask2 = 0u;
    #pragma unroll
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) s_rhist[tid] = 0u;
        __syncthreads();
        for (int idx = tid; idx < n_tot; idx += 1024) {
            const int kid = (idx < topk) ? s_acc_idx[idx] : s_win_idx[idx - topk];
            if (kid < 0x7FFFFFFF) {
                const float v = (idx < topk) ? s_acc_val[idx] : s_win_val[idx - topk];
                const uint32_t ord = nc_float_to_ord(v);
                if (nc_ord_bin(ord) == bcut2 && (ord & mask2) == prefix2) atomicAdd(&s_rhist[(ord >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int cum = 0, bin = 0, rem = kp2;
            for (int i = 255; i >= 0; --i) {
                const int c = (int)s_rhist[i];
                if (cum + c >= kp2) { bin = i; rem = kp2 - cum; break; }
                cum += c;
            }
            s_bin = bin;
            s_kp = rem;
        }
        __syncthreads();
        prefix2 |= ((uint32_t)s_bin) << shift;
        mask2 |= 0xFFu << shift;
        kp2 = s_kp;
        __syncthreads();
    }
    const uint32_t Tf2 = prefix2;
    int r_sel = 0, r_eq = 0;
    float* out_v = acc_vals + (size_t)t * topk;
    int* out_i = acc_idx + (size_t)t * topk;
    // Scanning base = 0 (< topk = acc < win_k0) before base = 1024 (>= topk = win) prefers smaller global id!
    for (int base = 0; base < n_tot; base += 1024) {
        const int idx = base + tid;
        const int kid = (idx < topk) ? s_acc_idx[idx] : s_win_idx[idx - topk];
        const float sv = (idx < topk) ? s_acc_val[idx] : s_win_val[idx - topk];
        bool gt = false, eq = false;
        if (kid < 0x7FFFFFFF) {
            const uint32_t ord = nc_float_to_ord(sv);
            const int bn = nc_ord_bin(ord);
            gt = (bn > bcut2) || (bn == bcut2 && ord > Tf2);
            eq = (bn == bcut2 && ord == Tf2);
        }
        int p_eq, t_eq, p_sel, t_sel;
        nc_exscan_1024(eq ? 1 : 0, p_eq, t_eq, s_wsum);
        const bool selected = gt || (eq && (r_eq + p_eq) < kp2);
        nc_exscan_1024(selected ? 1 : 0, p_sel, t_sel, s_wsum);
        if (selected) {
            const int dst = r_sel + p_sel;
            if (dst < topk) {
                out_i[dst] = kid;
                out_v[dst] = sv;
            }
        }
        r_sel += t_sel;
        r_eq += t_eq;
    }
    __syncthreads();
    if (is_last) {
        for (int i = tid; i < topk; i += 1024) s_acc_idx[i] = out_i[i];
        __syncthreads();
        sort_and_write_acc(s_acc_idx);
    }
}

// 12c. ST-ATTN-041 Hydragen Shared-Prefix Batched Dense MQA Kernel:
//      Processes `<= 16` queries against shared `KV[0..shared_prefix)` ONCE per head x split!
//      grid = (ceil(M_tot / 16), n_pref_splits, n_heads_local), block = 128
extern "C" __global__ __launch_bounds__(128, 3) void nemochonk_dsa_mqa_hydragen_prefix(
        const __nv_bfloat16* __restrict__ Q,          // [M_tot, q_stride]
        const uint64_t* __restrict__ kv_ptrs,         // [B] (reads shared kv_ptrs[0])
        float* __restrict__ partial_out,              // [M_tot, n_heads_local, n_tot_splits, 256]
        float* __restrict__ partial_m,                // [M_tot, n_heads_local, n_tot_splits]
        float* __restrict__ partial_l,                // [M_tot, n_heads_local, n_tot_splits]
        int M_tot, int n_heads_local, int shared_prefix,
        int n_pref_splits, int n_tot_splits, int kv_mode, int q_stride) {
    NC_PDL_ENTRY();
    const int q0 = blockIdx.x * 16;
    const int sp = blockIdx.y;
    const int h = blockIdx.z;
    if (q0 >= M_tot || sp >= n_pref_splits || h >= n_heads_local) return;
    const int q_cnt = min(16, M_tot - q0);
    const uint8_t* kv_cache = reinterpret_cast<const uint8_t*>(kv_ptrs[0]);

    const int chunk = (shared_prefix + n_pref_splits - 1) / n_pref_splits;
    const int i0 = sp * chunk;
    const int i1 = min(i0 + chunk, shared_prefix);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    __shared__ uint16_t s_Q[16][264];
    __shared__ uint16_t s_K[16][264];
    __shared__ uint16_t s_V[16][264];
    __shared__ float    s_S[4][16][17];
    __shared__ uint16_t s_P[16][24];
    __shared__ int      s_pos[16];
    __shared__ uint8_t  s_valid[16];
    __shared__ float    s_kv_sc[16][4];
    __shared__ float    s_m[16];
    __shared__ float    s_l[16];
    __shared__ float    s_resc[16];

    for (int idx = tid; idx < 16 * 32; idx += 128) {
        const int r = idx >> 5;
        const int d8 = idx & 31;
        if (r < q_cnt) {
            const uint4 qr = *reinterpret_cast<const uint4*>(
                Q + (size_t)(q0 + r) * q_stride + (size_t)h * 256 + d8 * 8);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&qr);
            uint4 qo;
            uint32_t* qow[4] = { &qo.x, &qo.y, &qo.z, &qo.w };
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(b2[i]);
                *qow[i] = nc_pack_bf16x2_u32(f.x * NC_SCALE2, f.y * NC_SCALE2);
            }
            *reinterpret_cast<uint4*>(&s_Q[r][d8 * 8]) = qo;
        } else {
            *reinterpret_cast<uint4*>(&s_Q[r][d8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid < 16) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_resc[tid] = 1.0f;
    }
    __syncthreads();

    const int d_base = warp * 64;
    float o_acc[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        o_acc[ni][0] = 0.f; o_acc[ni][1] = 0.f; o_acc[ni][2] = 0.f; o_acc[ni][3] = 0.f;
    }

    for (int ii_hi = i1; ii_hi > i0; ii_hi -= 16) {
        const int ii = max(i0, ii_hi - 16);
        if (tid < 16) {
            const int pos = ii + tid;
            const bool ok = (pos < ii_hi);
            s_pos[tid] = ok ? pos : -1;
            s_valid[tid] = ok ? 1u : 0u;
            if (ok && kv_mode == NC_KV_FP8) {
                const float4 sc4 = *reinterpret_cast<const float4*>(kv_cache + (size_t)pos * NC_KV_STRIDE_FP8 + 512);
                s_kv_sc[tid][0] = sc4.x; s_kv_sc[tid][1] = sc4.y;
                s_kv_sc[tid][2] = sc4.z; s_kv_sc[tid][3] = sc4.w;
            } else if (ok && kv_mode == NC_KV_NVFP4) {
                const uint8_t* kr = kv_cache + (size_t)pos * NC_KV_STRIDE_NVFP4;
                s_kv_sc[tid][0] = *reinterpret_cast<const float*>(kr + 144);
                s_kv_sc[tid][1] = *reinterpret_cast<const float*>(kr + 148 + 144);
            }
        }
        __syncthreads();

        nc_dequant_16x256_kv_to_smem(kv_cache, s_pos, s_kv_sc, kv_mode, tid, s_K, s_V);
        __syncthreads();

        float p0[4] = {0.f, 0.f, 0.f, 0.f};
        float p1[4] = {0.f, 0.f, 0.f, 0.f};
        const int k_start = warp * 64;
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            const int kc = k_start + kk;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[gid][kc + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[gid + 8][kc + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[gid][kc + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[gid + 8][kc + 8 + 2 * tig]);
            const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_K[gid][kc + 2 * tig]);
            const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_K[gid][kc + 8 + 2 * tig]);
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_K[8 + gid][kc + 2 * tig]);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_K[8 + gid][kc + 8 + 2 * tig]);
            nc_mma_bf16(p0, a0, a1, a2, a3, b00, b01);
            nc_mma_bf16(p1, a0, a1, a2, a3, b10, b11);
        }
        s_S[warp][gid][2 * tig]             = p0[0];
        s_S[warp][gid][2 * tig + 1]         = p0[1];
        s_S[warp][gid + 8][2 * tig]         = p0[2];
        s_S[warp][gid + 8][2 * tig + 1]     = p0[3];
        s_S[warp][gid][8 + 2 * tig]         = p1[0];
        s_S[warp][gid][8 + 2 * tig + 1]     = p1[1];
        s_S[warp][gid + 8][8 + 2 * tig]     = p1[2];
        s_S[warp][gid + 8][8 + 2 * tig + 1] = p1[3];
        __syncthreads();

        if (tid < 16) {
            const int r = tid;
            float sc[16];
            float tmax = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (s_valid[j]) {
                    const float v = (s_S[0][r][j] + s_S[1][r][j]) + (s_S[2][r][j] + s_S[3][r][j]);
                    sc[j] = v;
                    tmax = fmaxf(tmax, v);
                } else {
                    sc[j] = -INFINITY;
                }
            }
            const float m_old = s_m[r];
            const float m_new = (tmax > -1e29f) ? fmaxf(m_old, ceilf(tmax)) : m_old;
            const float resc = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : nc_pow2_nonpos(m_old - m_new);
            float tsum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float pj = (s_valid[j] && sc[j] > -1e29f) ? nc_exp2_fast(sc[j] - m_new) : 0.0f;
                tsum += pj;
                s_P[r][j] = __bfloat16_as_ushort(__float2bfloat16_rn(pj));
            }
            s_m[r] = m_new;
            s_l[r] = fmaf(s_l[r], resc, tsum);
            s_resc[r] = resc;
        }
        __syncthreads();

        const float ra = s_resc[gid];
        const float rb = s_resc[gid + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_P[gid][2 * tig]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_P[gid + 8][2 * tig]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_P[gid][8 + 2 * tig]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_P[gid + 8][8 + 2 * tig]);
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            o_acc[ni][0] *= ra; o_acc[ni][1] *= ra;
            o_acc[ni][2] *= rb; o_acc[ni][3] *= rb;
            const int col = d_base + ni * 8 + gid;
            const uint32_t vb0 = (uint32_t)s_V[2 * tig][col] | ((uint32_t)s_V[2 * tig + 1][col] << 16);
            const uint32_t vb1 = (uint32_t)s_V[8 + 2 * tig][col] | ((uint32_t)s_V[8 + 2 * tig + 1][col] << 16);
            nc_mma_bf16(o_acc[ni], pa0, pa1, pa2, pa3, vb0, vb1);
        }
        __syncthreads();
    }

    const size_t sp_base_a = (((size_t)(q0 + gid) * n_heads_local + h) * n_tot_splits + sp) * 256 + d_base;
    const size_t sp_base_b = (((size_t)(q0 + gid + 8) * n_heads_local + h) * n_tot_splits + sp) * 256 + d_base;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int c0 = ni * 8 + 2 * tig;
        if (gid < q_cnt) {
            partial_out[sp_base_a + c0]     = o_acc[ni][0];
            partial_out[sp_base_a + c0 + 1] = o_acc[ni][1];
        }
        if (gid + 8 < q_cnt) {
            partial_out[sp_base_b + c0]     = o_acc[ni][2];
            partial_out[sp_base_b + c0 + 1] = o_acc[ni][3];
        }
    }
    if (tid < q_cnt) {
        const size_t ml_idx = ((size_t)(q0 + tid) * n_heads_local + h) * n_tot_splits + sp;
        partial_m[ml_idx] = s_m[tid];
        partial_l[ml_idx] = s_l[tid];
    }
}

// 12d. Batched Hydragen Dense Suffix Split (`[shared_prefix .. q_pos]`, slots splits `[n_pref .. n_tot)`).
//      grid = (M_tot, n_suf_splits, ceil(n_heads_local / 16)), block = 128
extern "C" __global__ __launch_bounds__(128, 3) void nemochonk_dsa_mqa_tc_split_batched_suf(
        const __nv_bfloat16* __restrict__ Q,
        const uint64_t* __restrict__ kv_ptrs,
        float* __restrict__ partial_out,
        float* __restrict__ partial_m,
        float* __restrict__ partial_l,
        const int* __restrict__ row_lane,
        const int* __restrict__ row_pos,
        int M_tot, int n_heads_local, int shared_prefix,
        int n_pref_splits, int n_suf_splits, int kv_mode, int q_stride) {
    NC_PDL_ENTRY();
    const int t = blockIdx.x;
    const int sp_local = blockIdx.y;
    const int h0 = blockIdx.z * 16;
    if (t >= M_tot || sp_local >= n_suf_splits || h0 >= n_heads_local) return;
    const int h_cnt = min(16, n_heads_local - h0);
    const int q_pos = row_pos[t];
    const uint8_t* kv_cache = reinterpret_cast<const uint8_t*>(kv_ptrs[row_lane[t]]);
    const int suf_len = max(0, q_pos + 1 - shared_prefix);
    const int chunk = max(1, (suf_len + n_suf_splits - 1) / n_suf_splits);
    const int i0 = shared_prefix + sp_local * chunk;
    const int i1 = min(i0 + chunk, q_pos + 1);
    const int sp_out = n_pref_splits + sp_local;
    const int n_tot_splits = n_pref_splits + n_suf_splits;
    const __nv_bfloat16* q_tok = Q + (size_t)t * q_stride + (size_t)h0 * 256;
    nc_dsa_mqa_tc_core<true>(
        q_tok, kv_cache, nullptr, nullptr, partial_out, partial_m, partial_l,
        t, h0, h_cnt, n_heads_local, q_pos, i0, i1, kv_mode, sp_out, n_tot_splits);
}

// 12e. G=2 Union Sparse MQA + Cascade-DSA Shared-Prefix Pair Deduplication (`n_heads_local <= 8`)!
//      Packs two adjacent sparse queries `(t0 = 2*g, t1 = 2*g+1)` into rows `[0..nh-1]` and `[8..8+nh-1]`
//      of one 16-row BF16 MMA tile, cutting shared/same-lane KV DRAM reads by ~45% with 0-ULP exactness!
//      Supports BOTH solo verify (`kv_ptrs == nullptr`) AND batched (`Cascade-DSA`, `shared_prefix >= 512`).
//      grid = (ceil(M / 2), n_splits, 1), block = 128
extern "C" __global__ __launch_bounds__(128, 3) void nemochonk_dsa_mqa_tc_split_union_g2(
        const __nv_bfloat16* __restrict__ Q,          // [M, q_stride]
        const uint8_t* __restrict__ kv_single,        // solo KV ptr
        const uint64_t* __restrict__ kv_ptrs,         // nullable [B] batched KV ptrs
        const int* __restrict__ topk_idx,             // [M, topk] (sorted ascending per row)
        float* __restrict__ partial_out,              // [M, n_heads_local, n_splits, 256]
        float* __restrict__ partial_m,                // [M, n_heads_local, n_splits]
        float* __restrict__ partial_l,                // [M, n_heads_local, n_splits]
        const int* __restrict__ pos_ptr,              // nullable device start_pos (solo graph)
        const int* __restrict__ row_lane,             // nullable [M]
        const int* __restrict__ row_pos,              // nullable [M]
        int M, int n_heads_local, int start_pos, int topk,
        int shared_prefix, int n_splits, int kv_mode, int q_stride) {
    NC_PDL_ENTRY();
    const int t0 = blockIdx.x * 2;
    const int t1 = t0 + 1;
    const int sp = blockIdx.y;
    if (t0 >= M || sp >= n_splits || n_heads_local > 8) return;

    const bool has_t1 = (t1 < M);
    const int sp0_solo = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    const int qp0 = (row_pos != nullptr) ? row_pos[t0] : (sp0_solo + t0);
    const int qp1 = has_t1 ? ((row_pos != nullptr) ? row_pos[t1] : (sp0_solo + t1)) : -1;

    const uint8_t* kv0 = (kv_ptrs != nullptr)
        ? reinterpret_cast<const uint8_t*>(kv_ptrs[row_lane[t0]])
        : kv_single;
    const uint8_t* kv1 = (kv_ptrs != nullptr && has_t1)
        ? reinterpret_cast<const uint8_t*>(kv_ptrs[row_lane[t1]])
        : kv0;
    const int eff_shared = (kv0 == kv1) ? 0x7FFFFFFF : shared_prefix;

    const int* idx0 = topk_idx + (size_t)t0 * topk;
    const int* idx1 = has_t1 ? (topk_idx + (size_t)t1 * topk) : nullptr;
    const int chunk = (topk + n_splits - 1) / n_splits;
    const int a0 = min(sp * chunk, topk);
    const int a1 = min((sp + 1) * chunk, topk);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    __shared__ uint16_t s_Q[16][256];
    __shared__ uint16_t s_K[16][256];
    __shared__ uint16_t s_V[16][256];
    __shared__ float    s_S[4][16][16];
    __shared__ uint16_t s_P[16][16];
    __shared__ int      s_pos[16];
    __shared__ uint8_t  s_vmask[16];
    __shared__ uint8_t  s_kv_src[16];
    __shared__ float    s_kv_sc[16][4];
    __shared__ int      s_bnds[4]; // [p0, p0_end, p1, p1_end]
    __shared__ float    s_m[16];
    __shared__ float    s_l[16];
    __shared__ float    s_resc[16];

    for (int idx = tid; idx < 16 * 32; idx += 128) {
        const int r = idx >> 5;
        const int d8 = idx & 31;
        const int src_t = (r < 8) ? t0 : t1;
        const int src_h = r & 7;
        const bool active = ((r < 8) || has_t1) && (src_h < n_heads_local);
        if (active) {
            const uint4 qr = *reinterpret_cast<const uint4*>(
                Q + (size_t)src_t * q_stride + (size_t)src_h * 256 + d8 * 8);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&qr);
            uint4 qo;
            uint32_t* qow[4] = { &qo.x, &qo.y, &qo.z, &qo.w };
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(b2[i]);
                *qow[i] = nc_pack_bf16x2_u32(f.x * NC_SCALE2, f.y * NC_SCALE2);
            }
            *reinterpret_cast<uint4*>(&s_Q[r][d8 * 8]) = qo;
        } else {
            *reinterpret_cast<uint4*>(&s_Q[r][d8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid == 0) {
        int b0 = a0, e0 = a1;
        const int lo_k = (sp == 0) ? 0 : ((a0 < topk) ? idx0[a0] : 0x7FFFFFFF);
        const int hi_k = (sp + 1 == n_splits || a1 >= topk) ? 0x7FFFFFFF : idx0[a1];
        int b1 = 0, e1 = 0;
        if (has_t1 && idx1 != nullptr) {
            auto lb = [&](int target) -> int {
                int lo = 0, hi = topk;
                while (lo < hi) {
                    const int mid = (lo + hi) >> 1;
                    if (idx1[mid] < target) lo = mid + 1; else hi = mid;
                }
                return lo;
            };
            b1 = lb(lo_k);
            e1 = (hi_k == 0x7FFFFFFF) ? topk : lb(hi_k);
        }
        s_bnds[0] = b0; s_bnds[1] = e0;
        s_bnds[2] = b1; s_bnds[3] = e1;
    }
    if (tid < 16) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_resc[tid] = 1.0f;
    }
    __syncthreads();

    const int d_base = warp * 64;
    float o_acc[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        o_acc[ni][0] = 0.f; o_acc[ni][1] = 0.f; o_acc[ni][2] = 0.f; o_acc[ni][3] = 0.f;
    }

    while (s_bnds[0] < s_bnds[1] || s_bnds[2] < s_bnds[3]) {
        if (tid == 0) {
            int p0 = s_bnds[0], e0 = s_bnds[1];
            int p1 = s_bnds[2], e1 = s_bnds[3];
            int cnt = 0;
            while (cnt < 16 && (p0 < e0 || p1 < e1)) {
                const int k0 = (p0 < e0) ? idx0[p0] : 0x7FFFFFFF;
                const int k1 = (p1 < e1) ? idx1[p1] : 0x7FFFFFFF;
                if (k0 < k1) {
                    s_pos[cnt] = k0;
                    s_vmask[cnt] = (k0 <= qp0) ? 1u : 0u;
                    s_kv_src[cnt] = 0u;
                    p0++;
                } else if (k1 < k0) {
                    s_pos[cnt] = k1;
                    s_vmask[cnt] = (k1 <= qp1) ? 2u : 0u;
                    s_kv_src[cnt] = 1u;
                    p1++;
                } else if (k0 < eff_shared) {
                    s_pos[cnt] = k0;
                    s_vmask[cnt] = (uint8_t)(((k0 <= qp0) ? 1u : 0u) | ((k0 <= qp1) ? 2u : 0u));
                    s_kv_src[cnt] = 0u;
                    p0++;
                    p1++;
                } else {
                    s_pos[cnt] = k0;
                    s_vmask[cnt] = (k0 <= qp0) ? 1u : 0u;
                    s_kv_src[cnt] = 0u;
                    p0++;
                }
                cnt++;
            }
            for (int j = cnt; j < 16; ++j) {
                s_pos[j] = -1;
                s_vmask[j] = 0u;
                s_kv_src[j] = 0u;
            }
            s_bnds[0] = p0;
            s_bnds[2] = p1;
        }
        __syncthreads();

        if (tid < 16) {
            const int pos = s_pos[tid];
            if (pos >= 0 && s_vmask[tid] != 0u) {
                const uint8_t* kv_cache = (s_kv_src[tid] == 0u) ? kv0 : kv1;
                if (kv_mode == NC_KV_FP8) {
                    const float4 sc4 = *reinterpret_cast<const float4*>(kv_cache + (size_t)pos * NC_KV_STRIDE_FP8 + 512);
                    s_kv_sc[tid][0] = sc4.x; s_kv_sc[tid][1] = sc4.y;
                    s_kv_sc[tid][2] = sc4.z; s_kv_sc[tid][3] = sc4.w;
                } else if (kv_mode == NC_KV_NVFP4) {
                    const uint8_t* kr = kv_cache + (size_t)pos * NC_KV_STRIDE_NVFP4;
                    s_kv_sc[tid][0] = *reinterpret_cast<const float*>(kr + 144);
                    s_kv_sc[tid][1] = *reinterpret_cast<const float*>(kr + 148 + 144);
                }
            } else {
                s_pos[tid] = -1;
            }
        }
        __syncthreads();

        // Dequantize mixed kv0/kv1 slots using clean helper logic
        if (kv_mode == NC_KV_FP8) {
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int idx = iter * 128 + tid;
                const int j = idx >> 5;
                const int d8 = idx & 31;
                const int pos = s_pos[j];
                if (pos >= 0) {
                    const uint8_t* kvc = (s_kv_src[j] == 0u) ? kv0 : kv1;
                    const uint8_t* kv_row = kvc + (size_t)pos * NC_KV_STRIDE_FP8;
                    const int sb = d8 >> 3;
                    const float ks = s_kv_sc[j][sb], vs = s_kv_sc[j][2 + (sb & 1)];
                    auto dq = [&](const uint8_t* p, float sc, uint16_t* dst) {
                        const uint2 p8 = *reinterpret_cast<const uint2*>(p + d8 * 8);
                        const uint32_t words[2] = { p8.x, p8.y };
                        uint4 o;
                        uint32_t* ow[4] = { &o.x, &o.y, &o.z, &o.w };
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const uint32_t b2 = (words[q >> 1] >> ((q & 1) * 16)) & 0xFFFFu;
                            const float f0 = nc_e4m3_to_f32((uint8_t)(b2 & 0xFFu)) * sc;
                            const float f1 = nc_e4m3_to_f32((uint8_t)(b2 >> 8)) * sc;
                            *ow[q] = nc_pack_bf16x2_u32(f0, f1);
                        }
                        *reinterpret_cast<uint4*>(dst) = o;
                    };
                    dq(kv_row, ks, &s_K[j][d8 * 8]);
                    dq(kv_row + 256, vs, &s_V[j][d8 * 8]);
                } else {
                    *reinterpret_cast<uint4*>(&s_K[j][d8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&s_V[j][d8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else if (kv_mode == NC_KV_BF16) {
            #pragma unroll
            for (int iter = 0; iter < 8; ++iter) {
                const int idx = iter * 128 + tid;
                const int j = idx >> 6;
                const int d4 = idx & 63;
                const int pos = s_pos[j];
                if (pos >= 0) {
                    const uint8_t* kvc = (s_kv_src[j] == 0u) ? kv0 : kv1;
                    const uint16_t* kv_row = reinterpret_cast<const uint16_t*>(kvc + (size_t)pos * NC_KV_STRIDE_BF16);
                    *reinterpret_cast<uint2*>(&s_K[j][d4 * 4]) = *reinterpret_cast<const uint2*>(kv_row + d4 * 4);
                    *reinterpret_cast<uint2*>(&s_V[j][d4 * 4]) = *reinterpret_cast<const uint2*>(kv_row + 256 + d4 * 4);
                } else {
                    *reinterpret_cast<uint2*>(&s_K[j][d4 * 4]) = make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&s_V[j][d4 * 4]) = make_uint2(0u, 0u);
                }
            }
        } else if (kv_mode == NC_KV_BF12) {
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int idx = iter * 128 + tid;
                const int j = idx >> 5;
                const int d8 = idx & 31;
                const int pos = s_pos[j];
                if (pos >= 0) {
                    const uint8_t* kvc = (s_kv_src[j] == 0u) ? kv0 : kv1;
                    const uint8_t* kv_row = kvc + (size_t)pos * NC_KV_STRIDE_BF12;
                    auto unpack_bf12x8 = [&](const uint8_t* src, uint16_t* dst) {
                        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(src + d8 * 12);
                        const uint32_t u0 = p32[0], u1 = p32[1], u2 = p32[2];
                        const uint32_t ws[4] = {
                            u0 & 0xFFFFFFu,
                            (u0 >> 24) | ((u1 & 0xFFFFu) << 8),
                            (u1 >> 16) | ((u2 & 0xFFu) << 16),
                            u2 >> 8
                        };
                        uint4 o;
                        o.x = ((ws[0] & 0xFFFu) << 4) | (((ws[0] >> 12) & 0xFFFu) << 20);
                        o.y = ((ws[1] & 0xFFFu) << 4) | (((ws[1] >> 12) & 0xFFFu) << 20);
                        o.z = ((ws[2] & 0xFFFu) << 4) | (((ws[2] >> 12) & 0xFFFu) << 20);
                        o.w = ((ws[3] & 0xFFFu) << 4) | (((ws[3] >> 12) & 0xFFFu) << 20);
                        *reinterpret_cast<uint4*>(dst) = o;
                    };
                    unpack_bf12x8(kv_row, &s_K[j][d8 * 8]);
                    unpack_bf12x8(kv_row + 400, &s_V[j][d8 * 8]);
                } else {
                    *reinterpret_cast<uint4*>(&s_K[j][d8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&s_V[j][d8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int idx = iter * 128 + tid;
                const int j = idx >> 5;
                const int d8 = idx & 31;
                const int pos = s_pos[j];
                if (pos >= 0) {
                    const uint8_t* kvc = (s_kv_src[j] == 0u) ? kv0 : kv1;
                    const uint8_t* kv_row = kvc + (size_t)pos * NC_KV_STRIDE_NVFP4;
                    auto unpack_fp4x8 = [&](const uint8_t* base, float gs, uint16_t* dst) {
                        const uint32_t packed = *reinterpret_cast<const uint32_t*>(base + d8 * 4);
                        const float eff = nc_e4m3_to_f32(base[128 + (d8 >> 1)]) * gs;
                        uint4 o;
                        uint32_t* ow[4] = { &o.x, &o.y, &o.z, &o.w };
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const uint16_t in_b = (uint16_t)((packed >> (p * 8)) & 0xFFu);
                            uint32_t h2;
                            asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }"
                                : "=r"(h2) : "h"(in_b));
                            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                            *ow[p] = nc_pack_bf16x2_u32(f.x * eff, f.y * eff);
                        }
                        *reinterpret_cast<uint4*>(dst) = o;
                    };
                    unpack_fp4x8(kv_row,       s_kv_sc[j][0], &s_K[j][d8 * 8]);
                    unpack_fp4x8(kv_row + 148, s_kv_sc[j][1], &s_V[j][d8 * 8]);
                } else {
                    *reinterpret_cast<uint4*>(&s_K[j][d8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&s_V[j][d8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        float p0[4] = {0.f, 0.f, 0.f, 0.f};
        float p1[4] = {0.f, 0.f, 0.f, 0.f};
        const int k_start = warp * 64;
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            const int kc = k_start + kk;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[gid][kc + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[gid + 8][kc + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[gid][kc + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[gid + 8][kc + 8 + 2 * tig]);
            const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_K[gid][kc + 2 * tig]);
            const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_K[gid][kc + 8 + 2 * tig]);
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_K[8 + gid][kc + 2 * tig]);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_K[8 + gid][kc + 8 + 2 * tig]);
            nc_mma_bf16(p0, a0, a1, a2, a3, b00, b01);
            nc_mma_bf16(p1, a0, a1, a2, a3, b10, b11);
        }
        s_S[warp][gid][2 * tig]             = p0[0];
        s_S[warp][gid][2 * tig + 1]         = p0[1];
        s_S[warp][gid + 8][2 * tig]         = p0[2];
        s_S[warp][gid + 8][2 * tig + 1]     = p0[3];
        s_S[warp][gid][8 + 2 * tig]         = p1[0];
        s_S[warp][gid][8 + 2 * tig + 1]     = p1[1];
        s_S[warp][gid + 8][8 + 2 * tig]     = p1[2];
        s_S[warp][gid + 8][8 + 2 * tig + 1] = p1[3];
        __syncthreads();

        if (tid < 16) {
            const int r = tid;
            const uint8_t want_bit = (r < 8) ? 1u : 2u;
            float sc[16];
            float tmax = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if ((s_vmask[j] & want_bit) != 0u && s_pos[j] >= 0) {
                    const float v = (s_S[0][r][j] + s_S[1][r][j]) + (s_S[2][r][j] + s_S[3][r][j]);
                    sc[j] = v;
                    tmax = fmaxf(tmax, v);
                } else {
                    sc[j] = -INFINITY;
                }
            }
            const float m_old = s_m[r];
            const float m_new = (tmax > -1e29f) ? fmaxf(m_old, ceilf(tmax)) : m_old;
            const float resc = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : nc_pow2_nonpos(m_old - m_new);
            float tsum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float pj = (sc[j] > -1e29f) ? nc_exp2_fast(sc[j] - m_new) : 0.0f;
                tsum += pj;
                s_P[r][j] = __bfloat16_as_ushort(__float2bfloat16_rn(pj));
            }
            s_m[r] = m_new;
            s_l[r] = fmaf(s_l[r], resc, tsum);
            s_resc[r] = resc;
        }
        __syncthreads();

        const float ra = s_resc[gid];
        const float rb = s_resc[gid + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_P[gid][2 * tig]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_P[gid + 8][2 * tig]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_P[gid][8 + 2 * tig]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_P[gid + 8][8 + 2 * tig]);
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            o_acc[ni][0] *= ra; o_acc[ni][1] *= ra;
            o_acc[ni][2] *= rb; o_acc[ni][3] *= rb;
            const int col = d_base + ni * 8 + gid;
            const uint32_t vb0 = (uint32_t)s_V[2 * tig][col] | ((uint32_t)s_V[2 * tig + 1][col] << 16);
            const uint32_t vb1 = (uint32_t)s_V[8 + 2 * tig][col] | ((uint32_t)s_V[8 + 2 * tig + 1][col] << 16);
            nc_mma_bf16(o_acc[ni], pa0, pa1, pa2, pa3, vb0, vb1);
        }
        __syncthreads();
    }

    const int ha = gid, hb = gid + 8;
    const int ha_loc = ha & 7, hb_loc = hb & 7;
    const size_t sp_base_a = (((size_t)t0 * n_heads_local + ha_loc) * n_splits + sp) * 256 + d_base;
    const size_t sp_base_b = (((size_t)t1 * n_heads_local + hb_loc) * n_splits + sp) * 256 + d_base;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int c0 = ni * 8 + 2 * tig;
        if (ha_loc < n_heads_local) {
            partial_out[sp_base_a + c0]     = o_acc[ni][0];
            partial_out[sp_base_a + c0 + 1] = o_acc[ni][1];
        }
        if (has_t1 && hb_loc < n_heads_local) {
            partial_out[sp_base_b + c0]     = o_acc[ni][2];
            partial_out[sp_base_b + c0 + 1] = o_acc[ni][3];
        }
    }
    if (tid < 8 && tid < n_heads_local) {
        const size_t ma = ((size_t)t0 * n_heads_local + tid) * n_splits + sp;
        partial_m[ma] = s_m[tid];
        partial_l[ma] = s_l[tid];
    }
    if (tid >= 8 && (tid - 8) < n_heads_local && has_t1) {
        const size_t mb = ((size_t)t1 * n_heads_local + (tid - 8)) * n_splits + sp;
        partial_m[mb] = s_m[tid];
        partial_l[mb] = s_l[tid];
    }
}

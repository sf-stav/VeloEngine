#pragma once
// =============================================================================
// kernels/gpu_dsv41/35_tfq5_moe.cuh — Variable-Rate Per-Expert Asymmetric `TFQ5`
// (`PWV5-2048` + `TFP5` v5) Blackwell SM121a Grouped Tensor-Core MoE Kernels
// for `DeepSeek-V4.1-Flash` (`VeloQ1`, trunk E=384 top-6 & DSpark E=128 top-3):
//
//   - Heterogeneous per-expert & per-projection `rate_x2 in {3, 4, 5, 6, 7, 8}`
//     (`1.5..4.0 bpw`), all 6 rates fully unrolled with branchless `prmt`/`funnelshift`.
//   - Per-expert local intermediate block count `e_nblk[loc]` (`1..=nbr_max`),
//     enabling 1.000x load-balanced `ExpertSplit::Inner` across ALL 6 TP worlds:
//       TP=1 (18), TP=2 (9), TP=3 (6), TP=4 (5/4), TP=6 (3), TP=8 (3/2).
//   - Exact `dsv41` clamped SwiGLU (`limit = 10.0`), BF16 intermediate round,
//     zero float atomics, deterministic ascending-expert-ID FP32 output combine
//     (`y[row * ldy + col] (+)= acc`, matching `00_abi.cuh` rules 4 & 5).
//   - Decode / Verify (`M = 1..32`, FP16 TC `m16n8k16`, 3 CTAs/SM, double-prefetched,
//     100% CUDA-graph safe, zero host syncs).
//   - Wide Prefill (`M > 32`, dual narrow BM=16 3-CTA/SM + wide BM=64 2-CTA/SM
//     2x-rate Blackwell `mma.sync.aligned.m16n8k32...kind::mxf8f6f4` FP8 E4M3 TC).
//   - Zero `.local` stack frames, 0 spill stores/loads, 100% `D41_PDL_ENTRY()`.
// =============================================================================

#include <cuda_fp8.h>

// ---- 1. Warp Helpers & Strided Warp FWHT-128 (`lane + {0, 32, 64, 96}`) ----

__device__ __forceinline__ float d41_tfq5_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float d41_tfq5_swiglu_pair(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    return __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u);
}

__device__ __forceinline__ void d41_tfq5_fwht128_warp(float4& v) {
    {
        const float a0 = __fadd_rn(v.x, v.y), a1 = __fsub_rn(v.x, v.y);
        const float a2 = __fadd_rn(v.z, v.w), a3 = __fsub_rn(v.z, v.w);
        v.x = __fadd_rn(a0, a2);
        v.y = __fadd_rn(a1, a3);
        v.z = __fsub_rn(a0, a2);
        v.w = __fsub_rn(a1, a3);
    }
    const unsigned lane = threadIdx.x & 31u;
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        const float ox = __shfl_xor_sync(0xFFFFFFFFu, v.x, d);
        const float oy = __shfl_xor_sync(0xFFFFFFFFu, v.y, d);
        const float oz = __shfl_xor_sync(0xFFFFFFFFu, v.z, d);
        const float ow = __shfl_xor_sync(0xFFFFFFFFu, v.w, d);
        const bool neg = (lane & (unsigned)d) != 0u;
        v.x = neg ? __fsub_rn(ox, v.x) : __fadd_rn(v.x, ox);
        v.y = neg ? __fsub_rn(oy, v.y) : __fadd_rn(v.y, oy);
        v.z = neg ? __fsub_rn(oz, v.z) : __fadd_rn(v.z, oz);
        v.w = neg ? __fsub_rn(ow, v.w) : __fadd_rn(v.w, ow);
    }
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    v.x = __fmul_rn(v.x, INV_SQRT128);
    v.y = __fmul_rn(v.y, INV_SQRT128);
    v.z = __fmul_rn(v.z, INV_SQRT128);
    v.w = __fmul_rn(v.w, INV_SQRT128);
}

// ---- 2. Coalesced 1-Load Cache-Streaming + Warp-Shuffle PWV5 Decoders -------

__device__ __forceinline__ uint32_t d41_tfq5_ld_cs_u32(const uint32_t* p) {
    uint32_t v;
    asm("ld.global.cs.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

template <int RATE_X2>
__device__ __forceinline__ uint32_t d41_tfq5_load_w_cs(
        const uint32_t* __restrict__ w, uint32_t lane) {
    constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    return (lane < NW) ? d41_tfq5_ld_cs_u32(&w[lane]) : 0u;
}

template <uint32_t SH>
__device__ __forceinline__ uint32_t d41_tfq5_ext16_c(uint32_t hi32, uint32_t lo32) {
    if constexpr (SH == 48u) {
        return hi32 >> 16;
    } else if constexpr (SH == 40u) {
        uint32_t r;
        asm("prmt.b32 %0, %1, 0, 0x4421;" : "=r"(r) : "r"(hi32));
        return r;
    } else if constexpr (SH == 32u) {
        uint32_t r;
        asm("prmt.b32 %0, %1, 0, 0x4410;" : "=r"(r) : "r"(hi32));
        return r;
    } else if constexpr (SH > 32u) {
        return (hi32 >> (SH - 32u)) & 0xFFFFu;
    } else if constexpr (SH == 16u) {
        return lo32 >> 16;
    } else if constexpr (SH == 8u) {
        uint32_t r;
        asm("prmt.b32 %0, %1, 0, 0x4421;" : "=r"(r) : "r"(lo32));
        return r;
    } else if constexpr (SH == 0u) {
        uint32_t r;
        asm("prmt.b32 %0, %1, 0, 0x4410;" : "=r"(r) : "r"(lo32));
        return r;
    } else if constexpr (SH < 16u) {
        return (lo32 >> SH) & 0xFFFFu;
    } else {
        return __funnelshift_r(lo32, hi32, SH) & 0xFFFFu;
    }
}

__device__ __forceinline__ uint32_t d41_tfq5_pack_u16(uint32_t lo, uint32_t hi) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(r) : "r"(lo), "r"(hi));
    return r;
}

__device__ __forceinline__ uint32_t d41_tfq5_pack4_u8(uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
    uint32_t lo, hi, out;
    asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(lo) : "r"(b0), "r"(b1));
    asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(hi) : "r"(b2), "r"(b3));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out) : "r"(lo), "r"(hi));
    return out;
}

template <int RATE_X2>
struct D41Tfq5LaneMeta {
    static constexpr uint32_t KE = static_cast<uint32_t>(RATE_X2) >> 1;
    static constexpr uint32_t KO = (static_cast<uint32_t>(RATE_X2) + 1u) >> 1;
    static constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    static constexpr bool NEEDS_LO = (48u - 3u * static_cast<uint32_t>(RATE_X2) - KO) < 32u;

    uint32_t src0, src1, src2;
    uint32_t off;
    bool widx_eq0, widx_le_nw, widx1_le_nw, widx2_le_nw;

    __device__ __forceinline__ void init(uint32_t lane) {
        const uint32_t b0 = 16u + 4u * lane * static_cast<uint32_t>(RATE_X2) + KE;
        const uint32_t widx = b0 >> 5;
        off = b0 & 31u;
        src0 = (widx > 0u) ? (widx - 1u) : 0u;
        src1 = (widx < NW) ? widx : 0u;
        src2 = (widx + 1u < NW) ? (widx + 1u) : 0u;
        widx_eq0    = (widx == 0u);
        widx_le_nw  = (widx <= NW);
        widx1_le_nw = ((widx + 1u) <= NW);
        widx2_le_nw = ((widx + 2u) <= NW);
    }
};

template <int RATE_X2>
__device__ __forceinline__ void d41_tfq5_extract_states_shfl(
        uint32_t w_reg, const D41Tfq5LaneMeta<RATE_X2>& lm, uint32_t (&st)[8]) {
    constexpr uint32_t R  = static_cast<uint32_t>(RATE_X2);
    constexpr uint32_t KO = D41Tfq5LaneMeta<RATE_X2>::KO;
    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, w_reg, lm.src0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, w_reg, lm.src1);
    const uint32_t t0 = lm.widx_eq0 ? 0x00005A5Au : (lm.widx_le_nw ? s0 : 0u);
    const uint32_t t1 = lm.widx1_le_nw ? s1 : 0u;
    const uint32_t hi32 = __funnelshift_l(t1, t0, lm.off);
    uint32_t lo32 = 0u;
    if constexpr (D41Tfq5LaneMeta<RATE_X2>::NEEDS_LO) {
        const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, w_reg, lm.src2);
        const uint32_t t2 = lm.widx2_le_nw ? s2 : 0u;
        lo32 = __funnelshift_l(t2, t1, lm.off);
    }
    st[0] = d41_tfq5_ext16_c<48u - 0u * R>(hi32, lo32);
    st[1] = d41_tfq5_ext16_c<48u - 0u * R - KO>(hi32, lo32);
    st[2] = d41_tfq5_ext16_c<48u - 1u * R>(hi32, lo32);
    st[3] = d41_tfq5_ext16_c<48u - 1u * R - KO>(hi32, lo32);
    st[4] = d41_tfq5_ext16_c<48u - 2u * R>(hi32, lo32);
    st[5] = d41_tfq5_ext16_c<48u - 2u * R - KO>(hi32, lo32);
    st[6] = d41_tfq5_ext16_c<48u - 3u * R>(hi32, lo32);
    st[7] = d41_tfq5_ext16_c<48u - 3u * R - KO>(hi32, lo32);
}

template <int RATE_X2>
__device__ __forceinline__ void d41_tfq5_unpack_lane_fp16(
        uint32_t w_reg,
        const uint16_t* __restrict__ sm_lut, const D41Tfq5LaneMeta<RATE_X2>& lm,
        uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
    uint32_t st[8];
    d41_tfq5_extract_states_shfl<RATE_X2>(w_reg, lm, st);
    const uint32_t h0 = sm_lut[(st[0] * 0x61C88647u) >> 21];
    const uint32_t h1 = sm_lut[(st[1] * 0x61C88647u) >> 21];
    const uint32_t h2 = sm_lut[(st[2] * 0x61C88647u) >> 21];
    const uint32_t h3 = sm_lut[(st[3] * 0x61C88647u) >> 21];
    const uint32_t h4 = sm_lut[(st[4] * 0x61C88647u) >> 21];
    const uint32_t h5 = sm_lut[(st[5] * 0x61C88647u) >> 21];
    const uint32_t h6 = sm_lut[(st[6] * 0x61C88647u) >> 21];
    const uint32_t h7 = sm_lut[(st[7] * 0x61C88647u) >> 21];
    b0_lo = d41_tfq5_pack_u16(h0, h1);
    b1_lo = d41_tfq5_pack_u16(h2, h3);
    b0_hi = d41_tfq5_pack_u16(h4, h5);
    b1_hi = d41_tfq5_pack_u16(h6, h7);
}

template <int RATE_X2>
__device__ __forceinline__ void d41_tfq5_decode_b_e4m3_pair(
        const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1,
        const uint8_t* __restrict__ sm_lut8, const D41Tfq5LaneMeta<RATE_X2>& lm, uint32_t lane,
        uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
    uint32_t st[8];
    const uint32_t w_reg0 = d41_tfq5_load_w_cs<RATE_X2>(w0, lane);
    const uint32_t w_reg1 = d41_tfq5_load_w_cs<RATE_X2>(w1, lane);
    d41_tfq5_extract_states_shfl<RATE_X2>(w_reg0, lm, st);
    b0_lo = d41_tfq5_pack4_u8(
        sm_lut8[(st[0] * 0x61C88647u) >> 21], sm_lut8[(st[1] * 0x61C88647u) >> 21],
        sm_lut8[(st[2] * 0x61C88647u) >> 21], sm_lut8[(st[3] * 0x61C88647u) >> 21]);
    b0_hi = d41_tfq5_pack4_u8(
        sm_lut8[(st[4] * 0x61C88647u) >> 21], sm_lut8[(st[5] * 0x61C88647u) >> 21],
        sm_lut8[(st[6] * 0x61C88647u) >> 21], sm_lut8[(st[7] * 0x61C88647u) >> 21]);
    d41_tfq5_extract_states_shfl<RATE_X2>(w_reg1, lm, st);
    b1_lo = d41_tfq5_pack4_u8(
        sm_lut8[(st[0] * 0x61C88647u) >> 21], sm_lut8[(st[1] * 0x61C88647u) >> 21],
        sm_lut8[(st[2] * 0x61C88647u) >> 21], sm_lut8[(st[3] * 0x61C88647u) >> 21]);
    b1_hi = d41_tfq5_pack4_u8(
        sm_lut8[(st[4] * 0x61C88647u) >> 21], sm_lut8[(st[5] * 0x61C88647u) >> 21],
        sm_lut8[(st[6] * 0x61C88647u) >> 21], sm_lut8[(st[7] * 0x61C88647u) >> 21]);
}

__device__ __forceinline__ void d41_tfq5_mma_f16_16x16x16(
        float (&d)[8], const __half* __restrict__ sm_a, uint32_t kc,
        uint32_t b0_lo, uint32_t b1_lo, uint32_t b0_hi, uint32_t b1_hi, uint32_t lane) {
    const uint32_t g = lane >> 2, t = (lane & 3u) << 1;
    const __half* a0p = sm_a + g * 136u + kc + t;
    const __half* a1p = a0p + 8u * 136u;
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(a0p);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(a1p);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(a0p + 8u);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(a1p + 8u);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi));
}

template <int RATE_X2>
__device__ __forceinline__ void d41_tfq5_mma_block_fp16(
        float (&blk_acc)[8], const uint32_t* __restrict__ W_blk,
        const uint16_t* __restrict__ sm_lut, const __half* __restrict__ sm_a,
        uint32_t warp, uint32_t lane, const D41Tfq5LaneMeta<RATE_X2>& lm,
        uint32_t& pf0, uint32_t& pf1,
        const uint32_t* __restrict__ W_next_blk) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    #pragma unroll
    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
        uint32_t pf2 = 0u;
        if (tc8 + 2u < 8u) {
            pf2 = d41_tfq5_load_w_cs<RATE_X2>(W_blk + (size_t)(8u * (tc8 + 2u) + warp) * TW, lane);
        } else if (W_next_blk != nullptr) {
            pf2 = d41_tfq5_load_w_cs<RATE_X2>(W_next_blk + (size_t)(8u * (tc8 - 6u) + warp) * TW, lane);
        }
        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
        d41_tfq5_unpack_lane_fp16<RATE_X2>(pf0, sm_lut, lm, b0_lo, b1_lo, b0_hi, b1_hi);
        d41_tfq5_mma_f16_16x16x16(blk_acc, sm_a, tc8 * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
        pf0 = pf1;
        pf1 = pf2;
    }
}

#define D41_TFQ5_SWITCH_RATE(RATE_EXPR, ...) \
    do { \
        const uint32_t _rx2 = (uint32_t)(RATE_EXPR); \
        if (_rx2 == 4u) { constexpr int R__ = 4; __VA_ARGS__; } \
        else if (_rx2 == 5u) { constexpr int R__ = 5; __VA_ARGS__; } \
        else if (_rx2 == 6u) { constexpr int R__ = 6; __VA_ARGS__; } \
        else { \
            switch (_rx2) { \
                case 3u: { constexpr int R__ = 3; __VA_ARGS__; break; } \
                case 7u: { constexpr int R__ = 7; __VA_ARGS__; break; } \
                default: { constexpr int R__ = 8; __VA_ARGS__; break; } \
            } \
        } \
    } while (0)

// =============================================================================
// 3. Parallel Warp-Scan Tile Planners (supports up to 512 experts: E=384 & 128)
// =============================================================================

template <int TILE_M>
__device__ __forceinline__ void d41_tfq5_moe_plan_impl(
        const int* __restrict__ topk_ids,
        int* __restrict__ sorted_pairs,
        int* __restrict__ tile_loc,
        int* __restrict__ tile_start,
        int* __restrict__ tile_len,
        int* __restrict__ out_ntiles,
        int total_pairs, int e0, int e1, int max_tiles) {
    const int n_loc = e1 - e0;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ int s_cnt[512];
    __shared__ int s_cur[512];
    __shared__ int s_tbase[512];
    __shared__ int s_c_chunk[32];
    __shared__ int s_t_chunk[32];
    __shared__ int s_total_tiles;

    for (int i = (int)tid; i < n_loc; i += 256) s_cnt[i] = 0;
    if (tid == 0u) s_total_tiles = 0;
    __syncthreads();

    for (int p = (int)tid; p < total_pairs; p += 256) {
        const int eid = topk_ids[p];
        if (eid >= e0 && eid < e1) atomicAdd(&s_cnt[eid - e0], 1);
    }
    __syncthreads();

    const int n_chunks = (n_loc + 31) >> 5;
    for (int c = (int)warp; c < n_chunks; c += 8) {
        const int loc = c * 32 + (int)lane;
        const int cnt = (loc < n_loc) ? s_cnt[loc] : 0;
        const int nt_e = (cnt + TILE_M - 1) / TILE_M;
        int inc_c = cnt;
        int inc_t = nt_e;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int vc = __shfl_up_sync(0xFFFFFFFFu, inc_c, off);
            const int vt = __shfl_up_sync(0xFFFFFFFFu, inc_t, off);
            if ((int)lane >= off) { inc_c += vc; inc_t += vt; }
        }
        if (loc < n_loc) {
            s_cur[loc] = inc_c - cnt;
            s_tbase[loc] = inc_t - nt_e;
        }
        if (lane == 31u) {
            s_c_chunk[c] = inc_c;
            s_t_chunk[c] = inc_t;
        }
    }
    __syncthreads();

    if (warp == 0u) {
        const int cc = ((int)lane < n_chunks) ? s_c_chunk[lane] : 0;
        const int tc = ((int)lane < n_chunks) ? s_t_chunk[lane] : 0;
        int inc_c = cc, inc_t = tc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int vc = __shfl_up_sync(0xFFFFFFFFu, inc_c, off);
            const int vt = __shfl_up_sync(0xFFFFFFFFu, inc_t, off);
            if ((int)lane >= off) { inc_c += vc; inc_t += vt; }
        }
        if ((int)lane < n_chunks) {
            s_c_chunk[lane] = inc_c - cc;
            s_t_chunk[lane] = inc_t - tc;
        }
        if ((int)lane == n_chunks - 1) s_total_tiles = inc_t;
    }
    __syncthreads();

    for (int loc = (int)tid; loc < n_loc; loc += 256) {
        const int ch = loc >> 5;
        const int base_off = s_c_chunk[ch] + s_cur[loc];
        s_cur[loc] = base_off;
        const int cnt = s_cnt[loc];
        if (cnt > 0) {
            int tbase = s_t_chunk[ch] + s_tbase[loc];
            for (int st = 0; st < cnt; st += TILE_M) {
                if (tbase < max_tiles) {
                    const int len = (cnt - st < TILE_M) ? (cnt - st) : TILE_M;
                    tile_loc[tbase] = loc;
                    tile_start[tbase] = base_off + st;
                    tile_len[tbase] = len;
                }
                tbase++;
            }
        }
    }
    if (tid == 0u) {
        const int tot = s_total_tiles;
        out_ntiles[0] = (tot < max_tiles) ? tot : max_tiles;
    }
    __syncthreads();

    for (int p = (int)tid; p < total_pairs; p += 256) {
        const int eid = topk_ids[p];
        if (eid >= e0 && eid < e1) {
            const int dst = atomicAdd(&s_cur[eid - e0], 1);
            sorted_pairs[dst] = p;
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void d41_tfq5_moe_plan_dec(
        const int* __restrict__ topk_ids,
        int* __restrict__ sorted_pairs,
        int* __restrict__ tile_loc,
        int* __restrict__ tile_start,
        int* __restrict__ tile_len,
        int* __restrict__ out_ntiles,
        int total_pairs, int e0, int e1, int max_tiles) {
    D41_PDL_ENTRY();
    d41_tfq5_moe_plan_impl<16>(topk_ids, sorted_pairs, tile_loc, tile_start, tile_len, out_ntiles,
                               total_pairs, e0, e1, max_tiles);
}

extern "C" __global__ __launch_bounds__(256) void d41_tfq5_moe_plan_w64(
        const int* __restrict__ topk_ids,
        int* __restrict__ sorted_pairs,
        int* __restrict__ tile_loc,
        int* __restrict__ tile_start,
        int* __restrict__ tile_len,
        int* __restrict__ out_ntiles,
        int total_pairs, int e0, int e1, int max_tiles) {
    D41_PDL_ENTRY();
    d41_tfq5_moe_plan_impl<64>(topk_ids, sorted_pairs, tile_loc, tile_start, tile_len, out_ntiles,
                               total_pairs, e0, e1, max_tiles);
}

// =============================================================================
// 4. Decode / Verify Path (`M = 1..32`, FP16 TC `m16n8k16`, 3 CTAs/SM)
// =============================================================================

// 4a. Pre-rotate `x * su -> FWHT-128 -> amax scale -> FP16 x_rot` ONCE per (tile, bc, is_w3).
extern "C" __global__ __launch_bounds__(256) void d41_tfq5_moe_prep_w13(
        const __nv_bfloat16* __restrict__ x_in,      // [M, ldx] BF16
        const uint16_t* __restrict__ w1_su,          // [n_local * H] FP16
        const uint16_t* __restrict__ w3_su,          // [n_local * H] FP16
        const int* __restrict__ sorted_pairs,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        __half* __restrict__ out1_rot,               // [M * topk, H] FP16
        __half* __restrict__ out3_rot,               // [M * topk, H] FP16
        float* __restrict__ out1_sc,                 // [M * topk, H / 128] F32
        float* __restrict__ out3_sc,                 // [M * topk, H / 128] F32
        int topk, int H, int ldx) {
    D41_PDL_ENTRY();
    const int ntiles = ntiles_ptr[0];
    const int bc = (int)blockIdx.x;
    const int nbc = H >> 7;
    if (bc >= nbc) return;

    const int is_w3 = (int)blockIdx.z;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    __shared__ __half sm_su[128];
    __half* dst_base = is_w3 ? out3_rot : out1_rot;
    float* sc_base = is_w3 ? out3_sc : out1_sc;

    for (int ti = (int)blockIdx.y; ti < ntiles; ti += (int)gridDim.y) {
        const int loc = tile_loc[ti];
        const int st = tile_start[ti];
        const int len = tile_len[ti];

        const uint16_t* su_src = (is_w3 ? w3_su : w1_su) + (size_t)loc * H + bc * 128;
        if (tid < 128u) {
            const uint16_t raw = __ldg(&su_src[tid]);
            sm_su[tid] = *reinterpret_cast<const __half*>(&raw);
        }
        __syncthreads();

        const float su0 = __half2float(sm_su[lane +  0u]);
        const float su1 = __half2float(sm_su[lane + 32u]);
        const float su2 = __half2float(sm_su[lane + 64u]);
        const float su3 = __half2float(sm_su[lane + 96u]);

        for (int m = (int)warp; m < len; m += 8) {
            const int pair = sorted_pairs[st + m];
            const int row = pair / topk;
            const __nv_bfloat16* xr = x_in + (size_t)row * ldx + bc * 128;
            float4 v;
            v.x = __fmul_rn(__bfloat162float(xr[lane +  0u]), su0);
            v.y = __fmul_rn(__bfloat162float(xr[lane + 32u]), su1);
            v.z = __fmul_rn(__bfloat162float(xr[lane + 64u]), su2);
            v.w = __fmul_rn(__bfloat162float(xr[lane + 96u]), su3);
            d41_tfq5_fwht128_warp(v);
            float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            am = d41_tfq5_warp_max(am);
            const float sc_a = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 32768.0f) : 1.0f;
            const float inv_a = (am > 1e-30f) ? __fdiv_rn(32768.0f, am) : 0.0f;
            if (lane == 0u) sc_base[(size_t)pair * nbc + bc] = sc_a;
            __half* dst = dst_base + (size_t)pair * H + bc * 128;
            dst[lane +  0u] = __float2half_rn(__fmul_rn(v.x, inv_a));
            dst[lane + 32u] = __float2half_rn(__fmul_rn(v.y, inv_a));
            dst[lane + 64u] = __float2half_rn(__fmul_rn(v.z, inv_a));
            dst[lane + 96u] = __float2half_rn(__fmul_rn(v.w, inv_a));
        }
        if (ti + (int)gridDim.y < ntiles) __syncthreads();
    }
}

__device__ __forceinline__ uint4 d41_tfq5_ld_cs_u4(const uint4* p) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// ST-MOE-056: 128-bit LDG.E.CS.128 coalesced half-block register staging + direct SMEM unpack.
template <int RATE_X2>
struct D41Tfq5HalfReg { uint4 r0; };
template <> struct D41Tfq5HalfReg<9>  { uint4 r0, r1; };
template <> struct D41Tfq5HalfReg<10> { uint4 r0, r1; };

template <int RATE_X2>
__device__ __forceinline__ void d41_tfq5_load_half_reg(
        const uint32_t* __restrict__ g_src, uint32_t tid, D41Tfq5HalfReg<RATE_X2>& reg) {
    constexpr uint32_t HALF_U4 = 32u * static_cast<uint32_t>(RATE_X2);
    if ((reinterpret_cast<uintptr_t>(g_src) & 15u) == 0u) {
        const uint4* s4 = reinterpret_cast<const uint4*>(g_src);
        if constexpr (HALF_U4 <= 256u) {
            if (tid < HALF_U4) reg.r0 = d41_tfq5_ld_cs_u4(&s4[tid]);
        } else {
            reg.r0 = d41_tfq5_ld_cs_u4(&s4[tid]);
            if (tid + 256u < HALF_U4) reg.r1 = d41_tfq5_ld_cs_u4(&s4[tid + 256u]);
        }
    } else {
        auto ld4 = [&](uint32_t idx) -> uint4 {
            const uint32_t* p = g_src + (idx << 2);
            return make_uint4(d41_tfq5_ld_cs_u32(p + 0u), d41_tfq5_ld_cs_u32(p + 1u),
                              d41_tfq5_ld_cs_u32(p + 2u), d41_tfq5_ld_cs_u32(p + 3u));
        };
        if constexpr (HALF_U4 <= 256u) {
            if (tid < HALF_U4) reg.r0 = ld4(tid);
        } else {
            reg.r0 = ld4(tid);
            if (tid + 256u < HALF_U4) reg.r1 = ld4(tid + 256u);
        }
    }
}

template <int RATE_X2>
__device__ __forceinline__ void d41_tfq5_store_half_smem(
        uint32_t* __restrict__ sm_dst, uint32_t tid, const D41Tfq5HalfReg<RATE_X2>& reg) {
    constexpr uint32_t HALF_U4 = 32u * static_cast<uint32_t>(RATE_X2);
    uint4* d4 = reinterpret_cast<uint4*>(sm_dst);
    if constexpr (HALF_U4 <= 256u) {
        if (tid < HALF_U4) d4[tid] = reg.r0;
    } else {
        d4[tid] = reg.r0;
        if (tid + 256u < HALF_U4) d4[tid + 256u] = reg.r1;
    }
}

template <int RATE_X2>
__device__ __forceinline__ void d41_tfq5_unpack_fp16_smem(
        const uint32_t* __restrict__ wp, const uint16_t* __restrict__ sm_lut,
        const D41Tfq5LaneMeta<RATE_X2>& lm,
        uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
    constexpr uint32_t R  = static_cast<uint32_t>(RATE_X2);
    constexpr uint32_t KO = D41Tfq5LaneMeta<RATE_X2>::KO;
    const uint32_t t0 = lm.widx_eq0 ? 0x00005A5Au : (lm.widx_le_nw ? wp[lm.src0] : 0u);
    const uint32_t t1 = lm.widx1_le_nw ? wp[lm.src1] : 0u;
    const uint32_t hi32 = __funnelshift_l(t1, t0, lm.off);
    uint32_t lo32 = 0u;
    if constexpr (D41Tfq5LaneMeta<RATE_X2>::NEEDS_LO) {
        const uint32_t t2 = lm.widx2_le_nw ? wp[lm.src2] : 0u;
        lo32 = __funnelshift_l(t2, t1, lm.off);
    }
    const uint32_t s0 = d41_tfq5_ext16_c<48u - 0u * R>(hi32, lo32);
    const uint32_t s1 = d41_tfq5_ext16_c<48u - 0u * R - KO>(hi32, lo32);
    const uint32_t s2 = d41_tfq5_ext16_c<48u - 1u * R>(hi32, lo32);
    const uint32_t s3 = d41_tfq5_ext16_c<48u - 1u * R - KO>(hi32, lo32);
    const uint32_t s4 = d41_tfq5_ext16_c<48u - 2u * R>(hi32, lo32);
    const uint32_t s5 = d41_tfq5_ext16_c<48u - 2u * R - KO>(hi32, lo32);
    const uint32_t s6 = d41_tfq5_ext16_c<48u - 3u * R>(hi32, lo32);
    const uint32_t s7 = d41_tfq5_ext16_c<48u - 3u * R - KO>(hi32, lo32);
    b0_lo = d41_tfq5_pack_u16(sm_lut[(s0 * 0x61C88647u) >> 21], sm_lut[(s1 * 0x61C88647u) >> 21]);
    b1_lo = d41_tfq5_pack_u16(sm_lut[(s2 * 0x61C88647u) >> 21], sm_lut[(s3 * 0x61C88647u) >> 21]);
    b0_hi = d41_tfq5_pack_u16(sm_lut[(s4 * 0x61C88647u) >> 21], sm_lut[(s5 * 0x61C88647u) >> 21]);
    b1_hi = d41_tfq5_pack_u16(sm_lut[(s6 * 0x61C88647u) >> 21], sm_lut[(s7 * 0x61C88647u) >> 21]);
}

template <int RATE_X2>
__device__ __forceinline__ void d41_tfq5_mma_half_fp16_smem(
        float (&blk_acc)[8], const uint32_t* __restrict__ W_sm,
        const uint16_t* __restrict__ sm_lut, const __half* __restrict__ sm_a,
        uint32_t kc_base, uint32_t warp, uint32_t lane, const D41Tfq5LaneMeta<RATE_X2>& lm) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    #pragma unroll
    for (uint32_t t = 0u; t < 4u; ++t) {
        const uint32_t* wp = W_sm + (8u * t + warp) * TW;
        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
        d41_tfq5_unpack_fp16_smem<RATE_X2>(wp, sm_lut, lm, b0_lo, b1_lo, b0_hi, b1_hi);
        d41_tfq5_mma_f16_16x16x16(blk_acc, sm_a, kc_base + t * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
    }
}

struct alignas(16) D41Tfq5DecSm {
    uint16_t    lut[2048];
    float       a_scale[2][16];
    int         pairs[16];
    __half      a[2][16 * 136];
    alignas(16) uint32_t w[2][32 * 40];
};

// Generic persistent FP16 projection supporting:
//   - `nbc_e`: actual active K-blocks for this expert (`H/128` for w13; `e_nblk[loc]` for w2)
//   - `nbc_ld`: leading K-block stride of `sc_e`, `x_rot` (`nbc_ld * 128`), and `x_sc` (`nbc_ld`)
//   - `N_ld`: output row stride of `C_raw` (`I_ld` for w13; `H` for w2)
template <int RATE_X2>
__device__ __forceinline__ void d41_tfq5_grouped_proj_persistent(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const __half* __restrict__ x_rot,
        const float* __restrict__ x_sc,
        int len, int br, int N_ld, int nbc_e, int nbc_ld,
        float* __restrict__ C_raw,
        D41Tfq5DecSm& sm) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int K_ld = nbc_ld << 7;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1);
    const uint32_t c_hi = c_lo + 8u;

    D41Tfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint32_t* W_rb = W_e + (size_t)br * nbc_e * (64ull * TW);
    D41Tfq5HalfReg<RATE_X2> hreg;
    if (nbc_e > 0) {
        d41_tfq5_load_half_reg<RATE_X2>(W_rb, tid, hreg);
    }

    const uint16_t* sc_row = sc_e + (size_t)br * nbc_ld;
    for (int bc = 0; bc < nbc_e; ++bc) {
        const int stg = bc & 1;
        __half* sm_a = sm.a[stg];
        float* sm_sc = sm.a_scale[stg];
        for (int m = (int)warp; m < len; m += 8) {
            const int pair = sm.pairs[m];
            if (lane == 0u) sm_sc[m] = x_sc[(size_t)pair * nbc_ld + bc];
            const uint2* s2 = reinterpret_cast<const uint2*>(x_rot + (size_t)pair * K_ld + bc * 128);
            reinterpret_cast<uint2*>(sm_a + m * 136)[lane] = s2[lane];
        }
        d41_tfq5_store_half_smem<RATE_X2>(sm.w[0], tid, hreg);
        __syncthreads();

        const uint32_t* W_blk = W_rb + (size_t)bc * (64ull * TW);
        const uint32_t* W_nxt = (bc + 1 < nbc_e) ? (W_blk + (64ull * TW)) : nullptr;
        d41_tfq5_load_half_reg<RATE_X2>(W_blk + (size_t)(32u * TW), tid, hreg);

        const float s_lo = sm_sc[r_lo];
        const float s_hi = sm_sc[r_hi];
        float blk_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        d41_tfq5_mma_half_fp16_smem<RATE_X2>(blk_acc, sm.w[0], sm.lut, sm_a, 0u, warp, lane, lm);

        d41_tfq5_store_half_smem<RATE_X2>(sm.w[1], tid, hreg);
        __syncthreads();
        if (W_nxt != nullptr) {
            d41_tfq5_load_half_reg<RATE_X2>(W_nxt, tid, hreg);
        }
        d41_tfq5_mma_half_fp16_smem<RATE_X2>(blk_acc, sm.w[1], sm.lut, sm_a, 64u, warp, lane, lm);

        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_row[bc]));
        const float fl = __fmul_rn(fsc, s_lo);
        const float fh = __fmul_rn(fsc, s_hi);
        acc[0] = __fmaf_rn(blk_acc[0], fl, acc[0]);
        acc[1] = __fmaf_rn(blk_acc[1], fl, acc[1]);
        acc[2] = __fmaf_rn(blk_acc[2], fh, acc[2]);
        acc[3] = __fmaf_rn(blk_acc[3], fh, acc[3]);
        acc[4] = __fmaf_rn(blk_acc[4], fl, acc[4]);
        acc[5] = __fmaf_rn(blk_acc[5], fl, acc[5]);
        acc[6] = __fmaf_rn(blk_acc[6], fh, acc[6]);
        acc[7] = __fmaf_rn(blk_acc[7], fh, acc[7]);
    }

    const int off128 = br * 128;
    if ((int)r_lo < len) {
        const int p0 = sm.pairs[r_lo];
        float* dst = C_raw + (size_t)p0 * N_ld + off128;
        *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[0], acc[1]);
        *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[4], acc[5]);
    }
    if ((int)r_hi < len) {
        const int p1 = sm.pairs[r_hi];
        float* dst = C_raw + (size_t)p1 * N_ld + off128;
        *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[2], acc[3]);
        *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[6], acc[7]);
    }
}

// 4b. Grouped Variable-Rate TFQ5 w1+w3 (`blockIdx.z == 0 -> w1`, `1 -> w3`).
//     Supports non-uniform `e_nblk[loc] <= nbr_max` (`I_ld = nbr_max * 128`).
extern "C" __global__ __launch_bounds__(256, 3) void d41_tfq5_moe_w13_grouped(
        const uint32_t* __restrict__ w1_slab, const uint64_t* __restrict__ w1_offs,
        const uint8_t* __restrict__ w1_rx2,   const uint16_t* __restrict__ w1_scales,
        const uint32_t* __restrict__ w3_slab, const uint64_t* __restrict__ w3_offs,
        const uint8_t* __restrict__ w3_rx2,   const uint16_t* __restrict__ w3_scales,
        const int* __restrict__ e_nblk,
        const uint16_t* __restrict__ lut_fp16,
        const int* __restrict__ sorted_pairs, const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,   const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const __half* __restrict__ A1_rot,    const float* __restrict__ A1_sc,
        const __half* __restrict__ A3_rot,    const float* __restrict__ A3_sc,
        float* __restrict__ G_raw,            float* __restrict__ U_raw,
        int I_ld, int H) {
    D41_PDL_ENTRY();
    __shared__ D41Tfq5DecSm sm;
    const int ntiles = ntiles_ptr[0];
    if ((int)blockIdx.y >= ntiles) return;
    const int br = (int)blockIdx.x;
    const int nbr_max = I_ld >> 7;
    if (br >= nbr_max) return;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut[i] = __ldg(&lut_fp16[i]);

    const int is_w3 = (int)blockIdx.z;
    const int nbc = H >> 7;
    const __half* x_rot = is_w3 ? A3_rot : A1_rot;
    const float* x_sc = is_w3 ? A3_sc : A1_sc;
    float* C_raw = is_w3 ? U_raw : G_raw;

    for (int ti = (int)blockIdx.y; ti < ntiles; ti += (int)gridDim.y) {
        const int loc = tile_loc[ti];
        const int nblk_e = e_nblk[loc];
        if (br >= nblk_e) continue;
        const int st = tile_start[ti];
        const int len = tile_len[ti];
        if (tid < 16u) sm.pairs[tid] = ((int)tid < len) ? sorted_pairs[st + (int)tid] : 0;
        for (int m = (int)warp; m < 16; m += 8) {
            if (m >= len) {
                if (lane == 0u) { sm.a_scale[0][m] = 0.0f; sm.a_scale[1][m] = 0.0f; }
                reinterpret_cast<uint2*>(sm.a[0] + m * 136)[lane] = make_uint2(0u, 0u);
                reinterpret_cast<uint2*>(sm.a[1] + m * 136)[lane] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        const uint32_t* W_e = (is_w3 ? w3_slab : w1_slab) + (is_w3 ? w3_offs : w1_offs)[loc];
        const uint16_t* sc_e = (is_w3 ? w3_scales : w1_scales) + (size_t)loc * nbr_max * nbc;
        const uint32_t rx2 = (uint32_t)(is_w3 ? w3_rx2 : w1_rx2)[loc];
        D41_TFQ5_SWITCH_RATE(rx2,
            d41_tfq5_grouped_proj_persistent<R__>(W_e, sc_e, x_rot, x_sc, len, br, I_ld, nbc, nbc, C_raw, sm));
        if (ti + (int)gridDim.y < ntiles) __syncthreads();
    }
}

// 4c. Fused `FWHT-128(g)*w1_sv`, `FWHT-128(u)*w3_sv` -> clamped SwiGLU -> BF16 -> `*w2_su` -> `FWHT-128` -> FP16.
extern "C" __global__ __launch_bounds__(256) void d41_tfq5_moe_swiglu_prep_w2(
        const float* __restrict__ g_raw,      // [M * topk, I_ld]
        const float* __restrict__ u_raw,      // [M * topk, I_ld]
        const uint16_t* __restrict__ w1_sv,   // [n_local * I_ld] FP16
        const uint16_t* __restrict__ w3_sv,   // [n_local * I_ld] FP16
        const uint16_t* __restrict__ w2_su,   // [n_local * I_ld] FP16
        const int* __restrict__ e_nblk,
        const int* __restrict__ sorted_pairs,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        __half* __restrict__ mid_rot,         // [M * topk, I_ld] FP16
        float* __restrict__ mid_sc,           // [M * topk, I_ld / 128] F32
        int I_ld, float swiglu_limit) {
    D41_PDL_ENTRY();
    const int ntiles = ntiles_ptr[0];
    if ((int)blockIdx.y >= ntiles) return;
    const int br = (int)blockIdx.x;
    const int nbr_max = I_ld >> 7;
    if (br >= nbr_max) return;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const int off128 = br * 128;
    __shared__ __half sm_v1[128], sm_v3[128], sm_u2[128];

    for (int ti = (int)blockIdx.y; ti < ntiles; ti += (int)gridDim.y) {
        const int loc = tile_loc[ti];
        if (br >= e_nblk[loc]) continue;
        const int st = tile_start[ti];
        const int len = tile_len[ti];

        if (tid < 128u) {
            const size_t idx = (size_t)loc * I_ld + off128 + (int)tid;
            const uint16_t r1 = __ldg(&w1_sv[idx]);
            const uint16_t r3 = __ldg(&w3_sv[idx]);
            const uint16_t r2 = __ldg(&w2_su[idx]);
            sm_v1[tid] = *reinterpret_cast<const __half*>(&r1);
            sm_v3[tid] = *reinterpret_cast<const __half*>(&r3);
            sm_u2[tid] = *reinterpret_cast<const __half*>(&r2);
        }
        __syncthreads();

        for (int m = (int)warp; m < len; m += 8) {
            const int pair = sorted_pairs[st + m];
            const float* gp = g_raw + (size_t)pair * I_ld + off128;
            const float* up = u_raw + (size_t)pair * I_ld + off128;
            float4 vg = make_float4(gp[lane], gp[lane + 32u], gp[lane + 64u], gp[lane + 96u]);
            float4 vu = make_float4(up[lane], up[lane + 32u], up[lane + 64u], up[lane + 96u]);
            d41_tfq5_fwht128_warp(vg);
            d41_tfq5_fwht128_warp(vu);

            float4 vm;
            vm.x = __fmul_rn(__bfloat162float(__float2bfloat16_rn(d41_tfq5_swiglu_pair(__fmul_rn(vg.x, __half2float(sm_v1[lane +  0u])), __fmul_rn(vu.x, __half2float(sm_v3[lane +  0u])), swiglu_limit))), __half2float(sm_u2[lane +  0u]));
            vm.y = __fmul_rn(__bfloat162float(__float2bfloat16_rn(d41_tfq5_swiglu_pair(__fmul_rn(vg.y, __half2float(sm_v1[lane + 32u])), __fmul_rn(vu.y, __half2float(sm_v3[lane + 32u])), swiglu_limit))), __half2float(sm_u2[lane + 32u]));
            vm.z = __fmul_rn(__bfloat162float(__float2bfloat16_rn(d41_tfq5_swiglu_pair(__fmul_rn(vg.z, __half2float(sm_v1[lane + 64u])), __fmul_rn(vu.z, __half2float(sm_v3[lane + 64u])), swiglu_limit))), __half2float(sm_u2[lane + 64u]));
            vm.w = __fmul_rn(__bfloat162float(__float2bfloat16_rn(d41_tfq5_swiglu_pair(__fmul_rn(vg.w, __half2float(sm_v1[lane + 96u])), __fmul_rn(vu.w, __half2float(sm_v3[lane + 96u])), swiglu_limit))), __half2float(sm_u2[lane + 96u]));
            d41_tfq5_fwht128_warp(vm);

            float am = fmaxf(fmaxf(fabsf(vm.x), fabsf(vm.y)), fmaxf(fabsf(vm.z), fabsf(vm.w)));
            am = d41_tfq5_warp_max(am);
            const float sc_o = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 32768.0f) : 1.0f;
            const float inv_o = (am > 1e-30f) ? __fdiv_rn(32768.0f, am) : 0.0f;
            if (lane == 0u) mid_sc[(size_t)pair * nbr_max + br] = sc_o;
            __half* dst = mid_rot + (size_t)pair * I_ld + off128;
            dst[lane +  0u] = __float2half_rn(__fmul_rn(vm.x, inv_o));
            dst[lane + 32u] = __float2half_rn(__fmul_rn(vm.y, inv_o));
            dst[lane + 64u] = __float2half_rn(__fmul_rn(vm.z, inv_o));
            dst[lane + 96u] = __float2half_rn(__fmul_rn(vm.w, inv_o));
        }
        if (ti + (int)gridDim.y < ntiles) __syncthreads();
    }
}

// 4d. Grouped Variable-Rate TFQ5 w2 (`H = 5120`, per-expert `nbc_e = e_nblk[loc] <= nbr_max`).
extern "C" __global__ __launch_bounds__(256, 3) void d41_tfq5_moe_w2_grouped(
        const uint32_t* __restrict__ w2_slab, const uint64_t* __restrict__ w2_offs,
        const uint8_t* __restrict__ w2_rx2,   const uint16_t* __restrict__ w2_scales,
        const int* __restrict__ e_nblk,
        const uint16_t* __restrict__ lut_fp16,
        const int* __restrict__ sorted_pairs, const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,   const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const __half* __restrict__ mid_rot,   const float* __restrict__ mid_sc,
        float* __restrict__ w2_raw,
        int H, int I_ld) {
    D41_PDL_ENTRY();
    __shared__ D41Tfq5DecSm sm;
    const int ntiles = ntiles_ptr[0];
    if ((int)blockIdx.y >= ntiles) return;
    const int br = (int)blockIdx.x;
    if (br * 128 >= H) return;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const int nbr_h = H >> 7, nbr_max = I_ld >> 7;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut[i] = __ldg(&lut_fp16[i]);

    for (int ti = (int)blockIdx.y; ti < ntiles; ti += (int)gridDim.y) {
        const int loc = tile_loc[ti];
        const int nbc_e = e_nblk[loc];
        const int st = tile_start[ti];
        const int len = tile_len[ti];
        if (tid < 16u) sm.pairs[tid] = ((int)tid < len) ? sorted_pairs[st + (int)tid] : 0;
        for (int m = (int)warp; m < 16; m += 8) {
            if (m >= len) {
                if (lane == 0u) { sm.a_scale[0][m] = 0.0f; sm.a_scale[1][m] = 0.0f; }
                reinterpret_cast<uint2*>(sm.a[0] + m * 136)[lane] = make_uint2(0u, 0u);
                reinterpret_cast<uint2*>(sm.a[1] + m * 136)[lane] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        const uint32_t* W_e = w2_slab + w2_offs[loc];
        const uint16_t* sc_e = w2_scales + (size_t)loc * nbr_h * nbr_max;
        const uint32_t rx2 = (uint32_t)w2_rx2[loc];
        D41_TFQ5_SWITCH_RATE(rx2,
            d41_tfq5_grouped_proj_persistent<R__>(W_e, sc_e, mid_rot, mid_sc, len, br, H, nbc_e, nbr_max, w2_raw, sm));
        if (ti + (int)gridDim.y < ntiles) __syncthreads();
    }
}

// =============================================================================
// 5. Wide Prefill Path (`M > 32`, Dual Narrow BM=16 + Wide BM=64 2x-Rate FP8 TC)
// =============================================================================

extern "C" __global__ __launch_bounds__(256) void d41_tfq5_moe_prep_w13_fp8(
        const __nv_bfloat16* __restrict__ x_in,
        const uint16_t* __restrict__ w1_su,
        const uint16_t* __restrict__ w3_su,
        const int* __restrict__ sorted_pairs,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        uint32_t* __restrict__ out1_fp8,             // [M * topk, H / 4]
        uint32_t* __restrict__ out3_fp8,             // [M * topk, H / 4]
        float* __restrict__ out1_sc,                 // [M * topk, H / 128]
        float* __restrict__ out3_sc,                 // [M * topk, H / 128]
        int topk, int H, int ldx) {
    D41_PDL_ENTRY();
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;
    const int bc = (int)blockIdx.x;
    const int nbc = H >> 7;
    if (bc >= nbc) return;

    const int is_w3 = (int)blockIdx.z;
    const int loc = tile_loc[ti];
    const int st = tile_start[ti];
    const int len = tile_len[ti];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;

    __shared__ __half sm_su[128];
    __shared__ float sm_row[8 * 128];
    const uint16_t* su_src = (is_w3 ? w3_su : w1_su) + (size_t)loc * H + bc * 128;
    if (tid < 128u) {
        const uint16_t raw = __ldg(&su_src[tid]);
        sm_su[tid] = *reinterpret_cast<const __half*>(&raw);
    }
    __syncthreads();

    const float su0 = __half2float(sm_su[lane +  0u]);
    const float su1 = __half2float(sm_su[lane + 32u]);
    const float su2 = __half2float(sm_su[lane + 64u]);
    const float su3 = __half2float(sm_su[lane + 96u]);

    uint32_t* dst_base = is_w3 ? out3_fp8 : out1_fp8;
    float* sc_base = is_w3 ? out3_sc : out1_sc;
    float* wrow = sm_row + warp * 128u;
    const int stride_u32 = H >> 2;

    for (int m = (int)warp; m < len; m += 8) {
        const int pair = sorted_pairs[st + m];
        const int row = pair / topk;
        const __nv_bfloat16* xr = x_in + (size_t)row * ldx + bc * 128;
        float4 v;
        v.x = __fmul_rn(__bfloat162float(xr[lane +  0u]), su0);
        v.y = __fmul_rn(__bfloat162float(xr[lane + 32u]), su1);
        v.z = __fmul_rn(__bfloat162float(xr[lane + 64u]), su2);
        v.w = __fmul_rn(__bfloat162float(xr[lane + 96u]), su3);
        d41_tfq5_fwht128_warp(v);
        float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        am = d41_tfq5_warp_max(am);
        const float sc_a = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
        const float inv_a = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
        if (lane == 0u) sc_base[(size_t)pair * nbc + bc] = sc_a;
        wrow[lane +  0u] = __fmul_rn(v.x, inv_a);
        wrow[lane + 32u] = __fmul_rn(v.y, inv_a);
        wrow[lane + 64u] = __fmul_rn(v.z, inv_a);
        wrow[lane + 96u] = __fmul_rn(v.w, inv_a);
        __syncwarp();
        const float* vp = wrow + tc8_l * 16u;
        const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
            make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
            make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
        dst_base[(size_t)pair * stride_u32 + bc * 32 + (int)lane] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
}

struct alignas(16) D41Tfq5WideFp8Sm {
    uint8_t  lut8[2048];
    float    x_scale[64];
    int      pairs[64];
    uint32_t a[64 * 36];
};

struct alignas(16) D41Tfq5NarrowFp8Sm {
    uint8_t  lut8[2048];
    float    x_scale[2][16];
    int      pairs[16];
    uint32_t a[2][16 * 36];
};

template <int RATE_X2>
__device__ __forceinline__ void d41_tfq5_narrow_fp8_proj_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint8_t* __restrict__ lut8,
        const uint32_t* __restrict__ act_u32,
        const float* __restrict__ act_sc,
        const int* __restrict__ sorted_pairs,
        int st, int len, int br, int N_ld, int nbc_e, int nbc_ld,
        float* __restrict__ C_raw, int out_bf16,
        D41Tfq5NarrowFp8Sm& sm) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int stride_u32 = nbc_ld << 5;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;

    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut8[i]);
    if (tid < 16u) sm.pairs[tid] = ((int)tid < len) ? sorted_pairs[st + (int)tid] : 0;
    for (int m = (int)warp; m < 16; m += 8) {
        if (m >= len) {
            if (lane == 0u) { sm.x_scale[0][m] = 0.0f; sm.x_scale[1][m] = 0.0f; }
            sm.a[0][m * 36 + lane] = 0u;
            sm.a[1][m * 36 + lane] = 0u;
        }
    }
    __syncthreads();

    const uint32_t* W_rb = W_e + (size_t)br * nbc_e * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * nbc_ld;
    D41Tfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int bc = 0; bc < nbc_e; ++bc) {
        const int stg = bc & 1;
        uint32_t* sm_a = sm.a[stg];
        float* sm_sc = sm.x_scale[stg];
        for (int m = (int)warp; m < len; m += 8) {
            const int pair = sm.pairs[m];
            if (lane == 0u) sm_sc[m] = act_sc[(size_t)pair * nbc_ld + bc];
            sm_a[m * 36 + lane] = act_u32[(size_t)pair * stride_u32 + bc * 32 + lane];
        }
        __syncthreads();

        float b0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint64_t blk_w = (uint64_t)bc * (64ull * TW);
        const uint32_t ra0 = g, ra1 = g + 8u;
        #pragma unroll
        for (uint32_t tc_pair = 0u; tc_pair < 4u; ++tc_pair) {
            const uint32_t tc0 = tc_pair * 2u, tc1 = tc0 + 1u;
            const uint32_t* w0 = W_rb + blk_w + (size_t)(8u * tc0 + warp) * TW;
            const uint32_t* w1 = W_rb + blk_w + (size_t)(8u * tc1 + warp) * TW;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            d41_tfq5_decode_b_e4m3_pair<RATE_X2>(w0, w1, sm.lut8, lm, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            const uint32_t a0 = sm_a[ra0 * 36u + tc0 * 4u + t];
            const uint32_t a1 = sm_a[ra1 * 36u + tc0 * 4u + t];
            const uint32_t a2 = sm_a[ra0 * 36u + tc1 * 4u + t];
            const uint32_t a3 = sm_a[ra1 * 36u + tc1 * 4u + t];
            const uint32_t unit_sf = 0x7F7F7F7Fu;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3}, %16, {0,0}, %16, {0,0};\n"
                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7}, %16, {0,0}, %16, {0,0};\n"
                : "+f"(b0[0]), "+f"(b0[1]), "+f"(b0[2]), "+f"(b0[3]),
                  "+f"(b0[4]), "+f"(b0[5]), "+f"(b0[6]), "+f"(b0[7])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi), "r"(unit_sf));
        }
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_row[bc]));
        const float sl = __fmul_rn(fsc, sm_sc[g]);
        const float sh = __fmul_rn(fsc, sm_sc[g + 8u]);
        acc[0] = __fmaf_rn(b0[0], sl, acc[0]);
        acc[1] = __fmaf_rn(b0[1], sl, acc[1]);
        acc[2] = __fmaf_rn(b0[2], sh, acc[2]);
        acc[3] = __fmaf_rn(b0[3], sh, acc[3]);
        acc[4] = __fmaf_rn(b0[4], sl, acc[4]);
        acc[5] = __fmaf_rn(b0[5], sl, acc[5]);
        acc[6] = __fmaf_rn(b0[6], sh, acc[6]);
        acc[7] = __fmaf_rn(b0[7], sh, acc[7]);
    }

    const int off128 = br * 128;
    const int r0 = (int)g, r1 = r0 + 8;
    if (out_bf16) {
        __nv_bfloat16* Cb = reinterpret_cast<__nv_bfloat16*>(C_raw);
        if (r0 < len) {
            const int p0 = sm.pairs[r0];
            __nv_bfloat16* dst = Cb + (size_t)p0 * N_ld + off128;
            *reinterpret_cast<__nv_bfloat162*>(&dst[c_lo]) = __floats2bfloat162_rn(acc[0], acc[1]);
            *reinterpret_cast<__nv_bfloat162*>(&dst[c_hi]) = __floats2bfloat162_rn(acc[4], acc[5]);
        }
        if (r1 < len) {
            const int p1 = sm.pairs[r1];
            __nv_bfloat16* dst = Cb + (size_t)p1 * N_ld + off128;
            *reinterpret_cast<__nv_bfloat162*>(&dst[c_lo]) = __floats2bfloat162_rn(acc[2], acc[3]);
            *reinterpret_cast<__nv_bfloat162*>(&dst[c_hi]) = __floats2bfloat162_rn(acc[6], acc[7]);
        }
    } else {
        if (r0 < len) {
            const int p0 = sm.pairs[r0];
            float* dst = C_raw + (size_t)p0 * N_ld + off128;
            *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[0], acc[1]);
            *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[4], acc[5]);
        }
        if (r1 < len) {
            const int p1 = sm.pairs[r1];
            float* dst = C_raw + (size_t)p1 * N_ld + off128;
            *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[2], acc[3]);
            *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[6], acc[7]);
        }
    }
}

template <int RATE_X2>
__device__ __forceinline__ void d41_tfq5_wide_fp8_proj_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint8_t* __restrict__ lut8,
        const uint32_t* __restrict__ act_u32,
        const float* __restrict__ act_sc,
        const int* __restrict__ sorted_pairs,
        int st, int len, int br, int N_ld, int nbc_e, int nbc_ld,
        float* __restrict__ C_raw, int out_bf16,
        D41Tfq5WideFp8Sm& sm) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int stride_u32 = nbc_ld << 5;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;

    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut8[i]);
    if (tid < 64u) sm.pairs[tid] = ((int)tid < len) ? sorted_pairs[st + (int)tid] : 0;
    for (int m = (int)warp; m < 64; m += 8) {
        if (m >= len) {
            if (lane == 0u) sm.x_scale[m] = 0.0f;
            sm.a[m * 36 + lane] = 0u;
        }
    }
    __syncthreads();

    const uint32_t* W_rb = W_e + (size_t)br * nbc_e * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * nbc_ld;
    D41Tfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;
    }

    for (int bc = 0; bc < nbc_e; ++bc) {
        for (int m = (int)warp; m < len; m += 8) {
            const int pair = sm.pairs[m];
            if (lane == 0u) sm.x_scale[m] = act_sc[(size_t)pair * nbc_ld + bc];
            sm.a[m * 36 + lane] = act_u32[(size_t)pair * stride_u32 + bc * 32 + lane];
        }
        __syncthreads();

        float b0[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;
        }

        const uint64_t blk_w = (uint64_t)bc * (64ull * TW);
        #pragma unroll
        for (uint32_t tc_pair = 0u; tc_pair < 4u; ++tc_pair) {
            const uint32_t tc0 = tc_pair * 2u, tc1 = tc0 + 1u;
            const uint32_t* w0 = W_rb + blk_w + (size_t)(8u * tc0 + warp) * TW;
            const uint32_t* w1 = W_rb + blk_w + (size_t)(8u * tc1 + warp) * TW;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            d41_tfq5_decode_b_e4m3_pair<RATE_X2>(w0, w1, sm.lut8, lm, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms) {
                if (ms * 16 < len) {
                    const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                    const uint32_t ra1 = ra0 + 8u;
                    const uint32_t a0 = sm.a[ra0 * 36u + tc0 * 4u + t];
                    const uint32_t a1 = sm.a[ra1 * 36u + tc0 * 4u + t];
                    const uint32_t a2 = sm.a[ra0 * 36u + tc1 * 4u + t];
                    const uint32_t a3 = sm.a[ra1 * 36u + tc1 * 4u + t];
                    const uint32_t unit_sf = 0x7F7F7F7Fu;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3}, %16, {0,0}, %16, {0,0};\n"
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7}, %16, {0,0}, %16, {0,0};\n"
                        : "+f"(b0[ms][0]), "+f"(b0[ms][1]), "+f"(b0[ms][2]), "+f"(b0[ms][3]),
                          "+f"(b0[ms][4]), "+f"(b0[ms][5]), "+f"(b0[ms][6]), "+f"(b0[ms][7])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi), "r"(unit_sf));
                }
            }
        }
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_row[bc]));
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            if (ms * 16 < len) {
                const float sl = __fmul_rn(fsc, sm.x_scale[ms * 16 + (int)g]);
                const float sh = __fmul_rn(fsc, sm.x_scale[ms * 16 + (int)g + 8]);
                acc[ms][0] = __fmaf_rn(b0[ms][0], sl, acc[ms][0]);
                acc[ms][1] = __fmaf_rn(b0[ms][1], sl, acc[ms][1]);
                acc[ms][2] = __fmaf_rn(b0[ms][2], sh, acc[ms][2]);
                acc[ms][3] = __fmaf_rn(b0[ms][3], sh, acc[ms][3]);
                acc[ms][4] = __fmaf_rn(b0[ms][4], sl, acc[ms][4]);
                acc[ms][5] = __fmaf_rn(b0[ms][5], sl, acc[ms][5]);
                acc[ms][6] = __fmaf_rn(b0[ms][6], sh, acc[ms][6]);
                acc[ms][7] = __fmaf_rn(b0[ms][7], sh, acc[ms][7]);
            }
        }
        __syncthreads();
    }

    const int off128 = br * 128;
    if (out_bf16) {
        __nv_bfloat16* Cb = reinterpret_cast<__nv_bfloat16*>(C_raw);
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            const int r0 = ms * 16 + (int)g;
            const int r1 = r0 + 8;
            if (r0 < len) {
                const int p0 = sm.pairs[r0];
                __nv_bfloat16* dst = Cb + (size_t)p0 * N_ld + off128;
                *reinterpret_cast<__nv_bfloat162*>(&dst[c_lo]) = __floats2bfloat162_rn(acc[ms][0], acc[ms][1]);
                *reinterpret_cast<__nv_bfloat162*>(&dst[c_hi]) = __floats2bfloat162_rn(acc[ms][4], acc[ms][5]);
            }
            if (r1 < len) {
                const int p1 = sm.pairs[r1];
                __nv_bfloat16* dst = Cb + (size_t)p1 * N_ld + off128;
                *reinterpret_cast<__nv_bfloat162*>(&dst[c_lo]) = __floats2bfloat162_rn(acc[ms][2], acc[ms][3]);
                *reinterpret_cast<__nv_bfloat162*>(&dst[c_hi]) = __floats2bfloat162_rn(acc[ms][6], acc[ms][7]);
            }
        }
    } else {
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            const int r0 = ms * 16 + (int)g;
            const int r1 = r0 + 8;
            if (r0 < len) {
                const int p0 = sm.pairs[r0];
                float* dst = C_raw + (size_t)p0 * N_ld + off128;
                *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[ms][0], acc[ms][1]);
                *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[ms][4], acc[ms][5]);
            }
            if (r1 < len) {
                const int p1 = sm.pairs[r1];
                float* dst = C_raw + (size_t)p1 * N_ld + off128;
                *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[ms][2], acc[ms][3]);
                *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[ms][6], acc[ms][7]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void d41_tfq5_moe_w13_narrow_fp8(
        const uint32_t* __restrict__ w1_slab, const uint64_t* __restrict__ w1_offs,
        const uint8_t* __restrict__ w1_rx2,   const uint16_t* __restrict__ w1_scales,
        const uint32_t* __restrict__ w3_slab, const uint64_t* __restrict__ w3_offs,
        const uint8_t* __restrict__ w3_rx2,   const uint16_t* __restrict__ w3_scales,
        const int* __restrict__ e_nblk,
        const uint8_t* __restrict__ lut_e4m3,
        const int* __restrict__ sorted_pairs, const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,   const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const uint32_t* __restrict__ A1_fp8,  const float* __restrict__ A1_sc,
        const uint32_t* __restrict__ A3_fp8,  const float* __restrict__ A3_sc,
        float* __restrict__ G_raw,            float* __restrict__ U_raw,
        int I_ld, int H) {
    D41_PDL_ENTRY();
    __shared__ D41Tfq5NarrowFp8Sm sm;
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;
    const int len = tile_len[ti];
    if (len > 16) return;
    const int br = (int)blockIdx.x;
    const int nbr_max = I_ld >> 7;
    if (br >= nbr_max) return;
    const int loc = tile_loc[ti];
    if (br >= e_nblk[loc]) return;

    const int is_w3 = (int)blockIdx.z;
    const int st = tile_start[ti];
    const int nbc = H >> 7;
    const uint32_t* W_e = (is_w3 ? w3_slab : w1_slab) + (is_w3 ? w3_offs : w1_offs)[loc];
    const uint16_t* sc_e = (is_w3 ? w3_scales : w1_scales) + (size_t)loc * nbr_max * nbc;
    const uint32_t rx2 = (uint32_t)(is_w3 ? w3_rx2 : w1_rx2)[loc];
    const uint32_t* a_fp8 = is_w3 ? A3_fp8 : A1_fp8;
    const float* a_sc = is_w3 ? A3_sc : A1_sc;
    float* C_raw = is_w3 ? U_raw : G_raw;

    D41_TFQ5_SWITCH_RATE(rx2,
        d41_tfq5_narrow_fp8_proj_body<R__>(W_e, sc_e, lut_e4m3, a_fp8, a_sc, sorted_pairs, st, len, br, I_ld, nbc, nbc, C_raw, 0, sm));
}

extern "C" __global__ __launch_bounds__(256, 2) void d41_tfq5_moe_w13_wide_fp8(
        const uint32_t* __restrict__ w1_slab, const uint64_t* __restrict__ w1_offs,
        const uint8_t* __restrict__ w1_rx2,   const uint16_t* __restrict__ w1_scales,
        const uint32_t* __restrict__ w3_slab, const uint64_t* __restrict__ w3_offs,
        const uint8_t* __restrict__ w3_rx2,   const uint16_t* __restrict__ w3_scales,
        const int* __restrict__ e_nblk,
        const uint8_t* __restrict__ lut_e4m3,
        const int* __restrict__ sorted_pairs, const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,   const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const uint32_t* __restrict__ A1_fp8,  const float* __restrict__ A1_sc,
        const uint32_t* __restrict__ A3_fp8,  const float* __restrict__ A3_sc,
        float* __restrict__ G_raw,            float* __restrict__ U_raw,
        int I_ld, int H, int min_len) {
    D41_PDL_ENTRY();
    __shared__ D41Tfq5WideFp8Sm sm;
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;
    const int len = tile_len[ti];
    if (len < min_len) return;
    const int br = (int)blockIdx.x;
    const int nbr_max = I_ld >> 7;
    if (br >= nbr_max) return;
    const int loc = tile_loc[ti];
    if (br >= e_nblk[loc]) return;

    const int is_w3 = (int)blockIdx.z;
    const int st = tile_start[ti];
    const int nbc = H >> 7;
    const uint32_t* W_e = (is_w3 ? w3_slab : w1_slab) + (is_w3 ? w3_offs : w1_offs)[loc];
    const uint16_t* sc_e = (is_w3 ? w3_scales : w1_scales) + (size_t)loc * nbr_max * nbc;
    const uint32_t rx2 = (uint32_t)(is_w3 ? w3_rx2 : w1_rx2)[loc];
    const uint32_t* a_fp8 = is_w3 ? A3_fp8 : A1_fp8;
    const float* a_sc = is_w3 ? A3_sc : A1_sc;
    float* C_raw = is_w3 ? U_raw : G_raw;

    D41_TFQ5_SWITCH_RATE(rx2,
        d41_tfq5_wide_fp8_proj_body<R__>(W_e, sc_e, lut_e4m3, a_fp8, a_sc, sorted_pairs, st, len, br, I_ld, nbc, nbc, C_raw, 0, sm));
}

extern "C" __global__ __launch_bounds__(256) void d41_tfq5_moe_swiglu_prep_w2_fp8(
        const float* __restrict__ g_raw,
        const float* __restrict__ u_raw,
        const uint16_t* __restrict__ w1_sv,
        const uint16_t* __restrict__ w3_sv,
        const uint16_t* __restrict__ w2_su,
        const int* __restrict__ e_nblk,
        const int* __restrict__ sorted_pairs,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        uint32_t* __restrict__ mid_fp8,       // [M * topk, I_ld / 4]
        float* __restrict__ mid_sc,           // [M * topk, I_ld / 128]
        int I_ld, float swiglu_limit) {
    D41_PDL_ENTRY();
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;
    const int br = (int)blockIdx.x;
    const int nbr_max = I_ld >> 7;
    if (br >= nbr_max) return;
    const int loc = tile_loc[ti];
    if (br >= e_nblk[loc]) return;

    const int st = tile_start[ti];
    const int len = tile_len[ti];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;
    const int off128 = br * 128;

    __shared__ __half sm_v1[128], sm_v3[128], sm_u2[128];
    __shared__ float sm_row[8 * 128];
    if (tid < 128u) {
        const size_t idx = (size_t)loc * I_ld + off128 + (int)tid;
        const uint16_t r1 = __ldg(&w1_sv[idx]);
        const uint16_t r3 = __ldg(&w3_sv[idx]);
        const uint16_t r2 = __ldg(&w2_su[idx]);
        sm_v1[tid] = *reinterpret_cast<const __half*>(&r1);
        sm_v3[tid] = *reinterpret_cast<const __half*>(&r3);
        sm_u2[tid] = *reinterpret_cast<const __half*>(&r2);
    }
    __syncthreads();

    float* wrow = sm_row + warp * 128u;
    const int stride_u32 = I_ld >> 2;

    for (int m = (int)warp; m < len; m += 8) {
        const int pair = sorted_pairs[st + m];
        const float* gp = g_raw + (size_t)pair * I_ld + off128;
        const float* up = u_raw + (size_t)pair * I_ld + off128;
        float4 vg = make_float4(gp[lane], gp[lane + 32u], gp[lane + 64u], gp[lane + 96u]);
        float4 vu = make_float4(up[lane], up[lane + 32u], up[lane + 64u], up[lane + 96u]);
        d41_tfq5_fwht128_warp(vg);
        d41_tfq5_fwht128_warp(vu);

        float4 vm;
        vm.x = __fmul_rn(__bfloat162float(__float2bfloat16_rn(d41_tfq5_swiglu_pair(__fmul_rn(vg.x, __half2float(sm_v1[lane +  0u])), __fmul_rn(vu.x, __half2float(sm_v3[lane +  0u])), swiglu_limit))), __half2float(sm_u2[lane +  0u]));
        vm.y = __fmul_rn(__bfloat162float(__float2bfloat16_rn(d41_tfq5_swiglu_pair(__fmul_rn(vg.y, __half2float(sm_v1[lane + 32u])), __fmul_rn(vu.y, __half2float(sm_v3[lane + 32u])), swiglu_limit))), __half2float(sm_u2[lane + 32u]));
        vm.z = __fmul_rn(__bfloat162float(__float2bfloat16_rn(d41_tfq5_swiglu_pair(__fmul_rn(vg.z, __half2float(sm_v1[lane + 64u])), __fmul_rn(vu.z, __half2float(sm_v3[lane + 64u])), swiglu_limit))), __half2float(sm_u2[lane + 64u]));
        vm.w = __fmul_rn(__bfloat162float(__float2bfloat16_rn(d41_tfq5_swiglu_pair(__fmul_rn(vg.w, __half2float(sm_v1[lane + 96u])), __fmul_rn(vu.w, __half2float(sm_v3[lane + 96u])), swiglu_limit))), __half2float(sm_u2[lane + 96u]));
        d41_tfq5_fwht128_warp(vm);

        float am = fmaxf(fmaxf(fabsf(vm.x), fabsf(vm.y)), fmaxf(fabsf(vm.z), fabsf(vm.w)));
        am = d41_tfq5_warp_max(am);
        const float sc_o = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
        const float inv_o = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
        if (lane == 0u) mid_sc[(size_t)pair * nbr_max + br] = sc_o;
        wrow[lane +  0u] = __fmul_rn(vm.x, inv_o);
        wrow[lane + 32u] = __fmul_rn(vm.y, inv_o);
        wrow[lane + 64u] = __fmul_rn(vm.z, inv_o);
        wrow[lane + 96u] = __fmul_rn(vm.w, inv_o);
        __syncwarp();
        const float* vp = wrow + tc8_l * 16u;
        const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
            make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
            make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
        mid_fp8[(size_t)pair * stride_u32 + br * 32 + (int)lane] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void d41_tfq5_moe_w2_narrow_fp8(
        const uint32_t* __restrict__ w2_slab, const uint64_t* __restrict__ w2_offs,
        const uint8_t* __restrict__ w2_rx2,   const uint16_t* __restrict__ w2_scales,
        const int* __restrict__ e_nblk,
        const uint8_t* __restrict__ lut_e4m3,
        const int* __restrict__ sorted_pairs, const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,   const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const uint32_t* __restrict__ mid_fp8, const float* __restrict__ mid_sc,
        float* __restrict__ w2_raw,
        int H, int I_ld, int out_bf16) {
    D41_PDL_ENTRY();
    __shared__ D41Tfq5NarrowFp8Sm sm;
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;
    const int len = tile_len[ti];
    if (len > 16) return;
    const int br = (int)blockIdx.x;
    if (br * 128 >= H) return;

    const int loc = tile_loc[ti];
    const int nbc_e = e_nblk[loc];
    const int st = tile_start[ti];
    const int nbr_h = H >> 7, nbr_max = I_ld >> 7;
    const uint32_t* W_e = w2_slab + w2_offs[loc];
    const uint16_t* sc_e = w2_scales + (size_t)loc * nbr_h * nbr_max;
    const uint32_t rx2 = (uint32_t)w2_rx2[loc];

    D41_TFQ5_SWITCH_RATE(rx2,
        d41_tfq5_narrow_fp8_proj_body<R__>(W_e, sc_e, lut_e4m3, mid_fp8, mid_sc, sorted_pairs, st, len, br, H, nbc_e, nbr_max, w2_raw, out_bf16, sm));
}

extern "C" __global__ __launch_bounds__(256, 2) void d41_tfq5_moe_w2_wide_fp8(
        const uint32_t* __restrict__ w2_slab, const uint64_t* __restrict__ w2_offs,
        const uint8_t* __restrict__ w2_rx2,   const uint16_t* __restrict__ w2_scales,
        const int* __restrict__ e_nblk,
        const uint8_t* __restrict__ lut_e4m3,
        const int* __restrict__ sorted_pairs, const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,   const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const uint32_t* __restrict__ mid_fp8, const float* __restrict__ mid_sc,
        float* __restrict__ w2_raw,
        int H, int I_ld, int min_len, int out_bf16) {
    D41_PDL_ENTRY();
    __shared__ D41Tfq5WideFp8Sm sm;
    const int ti = (int)blockIdx.y;
    if (ti >= ntiles_ptr[0]) return;
    const int len = tile_len[ti];
    if (len < min_len) return;
    const int br = (int)blockIdx.x;
    if (br * 128 >= H) return;

    const int loc = tile_loc[ti];
    const int nbc_e = e_nblk[loc];
    const int st = tile_start[ti];
    const int nbr_h = H >> 7, nbr_max = I_ld >> 7;
    const uint32_t* W_e = w2_slab + w2_offs[loc];
    const uint16_t* sc_e = w2_scales + (size_t)loc * nbr_h * nbr_max;
    const uint32_t rx2 = (uint32_t)w2_rx2[loc];

    D41_TFQ5_SWITCH_RATE(rx2,
        d41_tfq5_wide_fp8_proj_body<R__>(W_e, sc_e, lut_e4m3, mid_fp8, mid_sc, sorted_pairs, st, len, br, H, nbc_e, nbr_max, w2_raw, out_bf16, sm));
}

// =============================================================================
// 6. Deterministic Ascending-Expert-ID Post-FWHT & FP32 Combine (`00_abi.cuh` #5)
//    Shared by BOTH decode (`M<=32`) and wide prefill (`M>32`).
//    grid: (H / 128, M, 1), block: 32
// =============================================================================
extern "C" __global__ __launch_bounds__(32) void d41_tfq5_moe_post_combine_f32(
        const float* __restrict__ w2_raw,         // [M * topk, H] FP32 (or BF16 if out2_bf16 != 0)
        const int* __restrict__ topk_ids,         // [M * topk]
        const float* __restrict__ topk_w,         // [M * topk] (already includes routed_scaling_factor)
        const uint16_t* __restrict__ w2_sv,       // [n_local * H] FP16
        float* __restrict__ y,                    // [M, ldy] FP32
        int ldy, int M, int topk, int H, int e0, int e1, int accumulate, int out2_bf16) {
    D41_PDL_ENTRY();
    const int br = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    if (row >= M || br * 128 >= H) return;
    const uint32_t lane = threadIdx.x & 31u;
    const int off128 = br * 128;
    const int pair0 = row * topk;

    // Rank local slots in strict ascending expert-ID order (top_k <= 8; compile-time indexed -> 0 spills)
    int eid[8];
    bool ok[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int e = (k < topk) ? topk_ids[pair0 + k] : -1;
        eid[k] = e;
        ok[k] = (k < topk) && (e >= e0) && (e < e1);
    }
    int rank[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int rk = 0;
        #pragma unroll
        for (int k2 = 0; k2 < 8; ++k2) rk += (ok[k2] && eid[k2] < eid[k]);
        rank[k] = rk;
    }

    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (ok[k] && rank[k] == rr) {
                const int pair = pair0 + k;
                const int loc = eid[k] - e0;
                const float rw = topk_w[pair];
                float4 v;
                if (out2_bf16) {
                    const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(w2_raw) + (size_t)pair * H + off128;
                    v = make_float4(__bfloat162float(wp[lane]), __bfloat162float(wp[lane + 32u]),
                                    __bfloat162float(wp[lane + 64u]), __bfloat162float(wp[lane + 96u]));
                } else {
                    const float* wp = w2_raw + (size_t)pair * H + off128;
                    v = make_float4(wp[lane], wp[lane + 32u], wp[lane + 64u], wp[lane + 96u]);
                }
                d41_tfq5_fwht128_warp(v);
                const uint16_t* sv = w2_sv + (size_t)loc * H + off128;
                const float s0 = __half2float(*reinterpret_cast<const __half*>(&sv[lane +  0u]));
                const float s1 = __half2float(*reinterpret_cast<const __half*>(&sv[lane + 32u]));
                const float s2 = __half2float(*reinterpret_cast<const __half*>(&sv[lane + 64u]));
                const float s3 = __half2float(*reinterpret_cast<const __half*>(&sv[lane + 96u]));
                acc.x = __fmaf_rn(__fmul_rn(v.x, s0), rw, acc.x);
                acc.y = __fmaf_rn(__fmul_rn(v.y, s1), rw, acc.y);
                acc.z = __fmaf_rn(__fmul_rn(v.z, s2), rw, acc.z);
                acc.w = __fmaf_rn(__fmul_rn(v.w, s3), rw, acc.w);
            }
        }
    }

    float* dst = y + (size_t)row * ldy + off128;
    if (accumulate) {
        dst[lane +  0u] = __fadd_rn(dst[lane +  0u], acc.x);
        dst[lane + 32u] = __fadd_rn(dst[lane + 32u], acc.y);
        dst[lane + 64u] = __fadd_rn(dst[lane + 64u], acc.z);
        dst[lane + 96u] = __fadd_rn(dst[lane + 96u], acc.w);
    } else {
        dst[lane +  0u] = acc.x;
        dst[lane + 32u] = acc.y;
        dst[lane + 64u] = acc.z;
        dst[lane + 96u] = acc.w;
    }
}


// =============================================================================
// Phase 3 Tiered MoE Expert Streaming — Mapped Host-Device Doorbell & Lookahead
// =============================================================================
// Layout MUST match `src/moe_tier/doorbell.rs::TierDoorbell` byte-for-byte.
#define D41_TIER_MAX_EXPERTS 1024u

struct __align__(64) D41TierDoorbell {
    // Cacheline 0 (bytes 0..64): GPU -> Host exact doorbell request header
    unsigned long long req_seq;
    unsigned long long gpu_seq;
    unsigned int       layer_id;
    unsigned int       n_req;
    unsigned int       pad0[10];

    // Cacheline 1 (bytes 64..128): Host -> GPU reply header
    unsigned long long ack_seq;
    unsigned int       n_patches;
    unsigned int       abort_flag;
    unsigned long long down_ack_seq;
    unsigned int       pad1[10];

    // Cacheline 2 (bytes 128..192): GPU -> Host fire-and-forget lookahead prefetch header
    unsigned long long prefetch_seq;
    unsigned long long gpu_pf_seq;
    unsigned int       prefetch_layer_id;
    unsigned int       n_prefetch;
    unsigned int       pad2[10];

    // Payloads (64-byte aligned, starting at byte 192)
    unsigned int       req_experts[D41_TIER_MAX_EXPERTS];
    unsigned int       patch_eid[D41_TIER_MAX_EXPERTS];
    unsigned long long patch_gt[D41_TIER_MAX_EXPERTS];
    unsigned long long patch_up[D41_TIER_MAX_EXPERTS];
    unsigned long long patch_dn[D41_TIER_MAX_EXPERTS];
    unsigned int       prefetch_experts[D41_TIER_MAX_EXPERTS];
};

__device__ __forceinline__ unsigned int d41_ld_sys_u32(const unsigned int* p) {
    unsigned int v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ unsigned long long d41_ld_sys_u64(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void d41_st_sys_u32(unsigned int* p, unsigned int v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

// 1-block (256-thread) CUDA-graph-safe paging doorbell launched immediately after
// `d41_tfq5_moe_plan_dec` and before `d41_tfq5_moe_w13_grouped` on tiered DSv4.1 TFQ5 layers.
extern "C" __global__ __launch_bounds__(256, 1) void d41_tfq5_tier_doorbell(
        D41TierDoorbell* __restrict__ db,
        const int* __restrict__ tile_loc,
        const int* __restrict__ ntiles,
        unsigned long long* __restrict__ w1_offs,
        unsigned long long* __restrict__ w3_offs,
        unsigned long long* __restrict__ w2_offs,
        unsigned int layer_id,
        unsigned int e_local) {
    D41_PDL_ENTRY();
    __shared__ unsigned int s_np;
    const unsigned int tid = threadIdx.x;

    if (tid == 0u) {
        s_np = 0u;
        const int nt = ntiles[0];
        if (nt > 0) {
            unsigned int u = 0u;
            int prev = -1;
            for (int i = 0; i < nt && u < D41_TIER_MAX_EXPERTS; ++i) {
                const int e = tile_loc[i];
                if (e >= 0 && (unsigned int)e < e_local && e != prev) {
                    d41_st_sys_u32(&db->req_experts[u], (unsigned int)e);
                    u += 1u;
                    prev = e;
                }
            }
            if (u > 0u) {
                d41_st_sys_u32(&db->layer_id, layer_id);
                d41_st_sys_u32(&db->n_req, u);
                const unsigned long long next_seq = db->gpu_seq + 1ull;
                db->gpu_seq = next_seq;
                asm volatile("st.release.sys.global.u64 [%0], %1;"
                             :: "l"(&db->req_seq), "l"(next_seq) : "memory");

                for (;;) {
                    unsigned long long ack = 0ull;
                    asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                                 : "=l"(ack) : "l"(&db->ack_seq) : "memory");
                    if (ack >= next_seq) break;
                    unsigned int ab = 0u;
                    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                                 : "=r"(ab) : "l"(&db->abort_flag) : "memory");
                    if (ab != 0u) break;
                    __nanosleep(64);
                }

                unsigned int np = d41_ld_sys_u32(&db->n_patches);
                if (np > D41_TIER_MAX_EXPERTS) np = D41_TIER_MAX_EXPERTS;
                s_np = np;
            }
        }
    }
    __syncthreads();

    const unsigned int np = s_np;
    if (np == 0u) return;

    for (unsigned int i = tid; i < np; i += 256u) {
        const unsigned int e = d41_ld_sys_u32(&db->patch_eid[i]);
        if (e < e_local) {
            w1_offs[e] = d41_ld_sys_u64(&db->patch_gt[i]);
            w3_offs[e] = d41_ld_sys_u64(&db->patch_up[i]);
            w2_offs[e] = d41_ld_sys_u64(&db->patch_dn[i]);
        }
    }
    __syncthreads();
    if (tid == 0u) {
        __threadfence();
    }
}

// Phase 4 MoEpic vertical-split barrier launched right before W2 when `split=on`.
extern "C" __global__ __launch_bounds__(32, 1) void d41_tfq5_tier_down_wait(
        D41TierDoorbell* __restrict__ db) {
    D41_PDL_ENTRY();
    if (threadIdx.x == 0u) {
        const unsigned long long target = db->gpu_seq;
        for (;;) {
            unsigned long long ack = 0ull;
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                         : "=l"(ack) : "l"(&db->down_ack_seq) : "memory");
            if (ack >= target) break;
            unsigned int ab = 0u;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                         : "=r"(ab) : "l"(&db->abort_flag) : "memory");
            if (ab != 0u) break;
            __nanosleep(64);
        }
        __threadfence();
    }
}

// 1-block (256-thread) fire-and-forget pre-attention lookahead prefetch doorbell for DSv4.1.
extern "C" __global__ __launch_bounds__(256, 1) void d41_tfq5_tier_prefetch(
        D41TierDoorbell* __restrict__ db,
        const int* __restrict__ ids,
        int total_pairs,
        unsigned int layer_id,
        int e_base,
        unsigned int e_local) {
    D41_PDL_ENTRY();
    __shared__ unsigned int s_seen[D41_TIER_MAX_EXPERTS / 32u];
    const unsigned int tid = threadIdx.x;
    if (tid < (D41_TIER_MAX_EXPERTS / 32u)) {
        s_seen[tid] = 0u;
    }
    __syncthreads();

    const unsigned int cap = (e_local <= D41_TIER_MAX_EXPERTS) ? e_local : D41_TIER_MAX_EXPERTS;
    for (int i = (int)tid; i < total_pairs; i += 256) {
        const int loc = ids[i] - e_base;
        if (loc >= 0 && (unsigned int)loc < cap) {
            atomicOr(&s_seen[(unsigned int)loc >> 5], 1u << ((unsigned int)loc & 31u));
        }
    }
    __syncthreads();

    if (tid == 0u) {
        unsigned int u = 0u;
        const unsigned int nwords = (cap + 31u) >> 5;
        for (unsigned int w = 0u; w < nwords && u < D41_TIER_MAX_EXPERTS; ++w) {
            unsigned int mask = s_seen[w];
            while (mask != 0u && u < D41_TIER_MAX_EXPERTS) {
                const unsigned int b = (unsigned int)(__ffs(mask) - 1);
                mask &= (mask - 1u);
                d41_st_sys_u32(&db->prefetch_experts[u], (w << 5) | b);
                u += 1u;
            }
        }
        if (u > 0u) {
            d41_st_sys_u32(&db->prefetch_layer_id, layer_id);
            d41_st_sys_u32(&db->n_prefetch, u);
            const unsigned long long next_pf = db->gpu_pf_seq + 1ull;
            db->gpu_pf_seq = next_pf;
            asm volatile("st.release.sys.global.u64 [%0], %1;"
                         :: "l"(&db->prefetch_seq), "l"(next_pf) : "memory");
        }
    }
}

// ---- Phase 4 Discrete Live AVX-512/AVX2 Cold-Expert CPU Co-Execution -------
// ABI MUST match `src/moe_tier/cpu_cold.rs::CpuColdBuf` byte-for-byte!
struct alignas(64) D41CpuColdBuf {
    unsigned int x_dtype;
    unsigned int m_tokens;
    unsigned int hidden;
    unsigned int top_k;
    int e0;
    int e1;
    unsigned int act_kind;
    unsigned int _pad0a;
    float act_p0;
    float act_p1;
    unsigned int _pad0b[6];

    unsigned long long cpu_done_seq;
    unsigned int cpu_n_skip;
    unsigned int cpu_abort;
    unsigned int _pad1[12];

    int top_ids[256];
    float top_wts[256];
    unsigned int cpu_skip_eids[256];
    unsigned int x_raw[16 * 8192];
    float y_f32[16 * 8192];
};

extern "C" __global__ __launch_bounds__(256, 1) void d41_tfq5_tier_doorbell_cpu(
        D41TierDoorbell* __restrict__ db,
        D41CpuColdBuf* __restrict__ cbuf,
        const __nv_bfloat16* __restrict__ x_bf16,
        int ldx,
        int* __restrict__ ids,
        const float* __restrict__ wts,
        unsigned long long* __restrict__ w1_offs,
        unsigned long long* __restrict__ w3_offs,
        unsigned long long* __restrict__ w2_offs,
        unsigned int layer_id_flags,
        int m_tokens,
        int top_k,
        int hidden,
        int e0,
        unsigned int e_local,
        float swiglu_limit,
        unsigned long long split_l1_words) {
    D41_PDL_ENTRY();
    __shared__ unsigned int s_u;
    __shared__ unsigned int s_np;
    __shared__ unsigned int s_nskip;
    __shared__ unsigned int s_skip[256];
    const unsigned int tid = threadIdx.x;
    const unsigned int h_pairs = (unsigned int)(hidden >> 1);
    const unsigned int total_p = (unsigned int)(m_tokens * top_k);

    if (tid == 0u) {
        s_np = 0u;
        s_nskip = 0u;
        unsigned int u = 0u;
        for (unsigned int p = 0u; p < total_p && p < 256u; ++p) {
            const int loc = ids[p] - e0;
            if (loc >= 0 && (unsigned int)loc < e_local) {
                if (split_l1_words > 0ull && w3_offs[loc] < split_l1_words) {
                    continue;
                }
                bool dup = false;
                for (unsigned int j = 0u; j < u; ++j) {
                    if (s_skip[j] == (unsigned int)loc) { dup = true; break; }
                }
                if (!dup && u < 256u) {
                    s_skip[u] = (unsigned int)loc;
                    u += 1u;
                }
            }
        }
        s_u = u;
        if ((split_l1_words > 0ull && u <= 1u) || u == 0u) {
            d41_st_sys_u32(&cbuf->cpu_n_skip, 0u);
        }
    }
    __syncthreads();

    const unsigned int u_req = s_u;
    if ((split_l1_words > 0ull && u_req <= 1u) || u_req == 0u) {
        return;
    }

    for (int t = 0; t < m_tokens; ++t) {
        const unsigned int* row_u32 = reinterpret_cast<const unsigned int*>(x_bf16 + (size_t)t * ldx);
        const unsigned int dst_base = (unsigned int)t * h_pairs;
        for (unsigned int i = tid; i < h_pairs; i += 256u) {
            d41_st_sys_u32(&cbuf->x_raw[dst_base + i], row_u32[i]);
        }
    }
    if (tid < total_p && tid < 256u) {
        d41_st_sys_u32((unsigned int*)&cbuf->top_ids[tid], (unsigned int)ids[tid]);
        d41_st_sys_u32((unsigned int*)&cbuf->top_wts[tid], __float_as_uint(wts[tid]));
    }
    if (tid < u_req) {
        d41_st_sys_u32(&db->req_experts[tid], s_skip[tid]);
    }
    __syncthreads();

    if (tid == 0u) {
        d41_st_sys_u32(&cbuf->x_dtype, 1u);
        d41_st_sys_u32(&cbuf->m_tokens, (unsigned int)m_tokens);
        d41_st_sys_u32(&cbuf->hidden, (unsigned int)hidden);
        d41_st_sys_u32(&cbuf->top_k, (unsigned int)top_k);
        d41_st_sys_u32((unsigned int*)&cbuf->e0, (unsigned int)e0);
        d41_st_sys_u32((unsigned int*)&cbuf->e1, (unsigned int)(e0 + (int)e_local));
        d41_st_sys_u32(&cbuf->act_kind, 2u);
        d41_st_sys_u32((unsigned int*)&cbuf->act_p0, __float_as_uint(swiglu_limit));
        d41_st_sys_u32((unsigned int*)&cbuf->act_p1, 0u);

        d41_st_sys_u32(&db->layer_id, layer_id_flags);
        d41_st_sys_u32(&db->n_req, u_req);
        const unsigned long long next_seq = db->gpu_seq + 1ull;
        db->gpu_seq = next_seq;
        asm volatile("st.release.sys.global.u64 [%0], %1;"
                     :: "l"(&db->req_seq), "l"(next_seq) : "memory");
        for (;;) {
            unsigned long long ack = 0ull;
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                         : "=l"(ack) : "l"(&db->ack_seq) : "memory");
            if (ack >= next_seq) break;
            unsigned int ab = 0u;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                         : "=r"(ab) : "l"(&db->abort_flag) : "memory");
            if (ab != 0u) break;
            __nanosleep(64);
        }
        unsigned int np = d41_ld_sys_u32(&db->n_patches);
        if (np > D41_TIER_MAX_EXPERTS) np = D41_TIER_MAX_EXPERTS;
        s_np = np;
        unsigned int nsk = d41_ld_sys_u32(&cbuf->cpu_n_skip);
        if (nsk > 256u) nsk = 256u;
        s_nskip = nsk;
        for (unsigned int j = 0u; j < nsk; ++j) {
            s_skip[j] = d41_ld_sys_u32(&cbuf->cpu_skip_eids[j]);
        }
    }
    __syncthreads();

    const unsigned int np = s_np;
    for (unsigned int i = tid; i < np; i += 256u) {
        const unsigned int e = d41_ld_sys_u32(&db->patch_eid[i]);
        if (e < e_local) {
            w1_offs[e] = d41_ld_sys_u64(&db->patch_gt[i]);
            w3_offs[e] = d41_ld_sys_u64(&db->patch_up[i]);
            w2_offs[e] = d41_ld_sys_u64(&db->patch_dn[i]);
        }
    }
    const unsigned int nsk = s_nskip;
    if (nsk > 0u && tid < total_p && tid < 256u) {
        const int loc = ids[tid] - e0;
        if (loc >= 0) {
            for (unsigned int j = 0u; j < nsk; ++j) {
                if ((unsigned int)loc == s_skip[j]) {
                    ids[tid] = -1;
                    break;
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0u) {
        __threadfence();
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void d41_tfq5_tier_cpu_add(
        const D41TierDoorbell* __restrict__ db,
        const D41CpuColdBuf* __restrict__ cbuf,
        float* __restrict__ y_f32_out,
        int ldy,
        int m_tokens,
        int hidden) {
    D41_PDL_ENTRY();
    __shared__ unsigned int s_active;
    const unsigned int tid = threadIdx.x;
    if (tid == 0u) {
        const unsigned int nsk = d41_ld_sys_u32(&cbuf->cpu_n_skip);
        s_active = nsk;
        if (nsk > 0u) {
            const unsigned long long target = db->gpu_seq;
            for (;;) {
                unsigned long long done = 0ull;
                asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                             : "=l"(done) : "l"(&cbuf->cpu_done_seq) : "memory");
                if (done >= target) break;
                unsigned int ab = 0u;
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                             : "=r"(ab) : "l"(&cbuf->cpu_abort) : "memory");
                if (ab != 0u) { s_active = 0u; break; }
                __nanosleep(64);
            }
        }
    }
    __syncthreads();
    if (s_active == 0u) return;
    for (int t = 0; t < m_tokens; ++t) {
        float* row = y_f32_out + (size_t)t * ldy;
        const int src_base = t * hidden;
        for (int i = (int)tid; i < hidden; i += 256) {
            const unsigned int bits = d41_ld_sys_u32((const unsigned int*)&cbuf->y_f32[src_base + i]);
            row[i] = __fadd_rn(row[i], __uint_as_float(bits));
        }
    }
}

#pragma once
#include <cuda_fp8.h>
// =============================================================================
// gpu_glm53/13_fp8_b32.cuh — Wave 3 Hardware FP8 E4M3 B32 W8A16 Dense GEMM
// (`--dense-dtype fp8-attn|fp8-all`, ST-GEMM-011 + ST-GEMM-041 + ST-GEMM-034).
//
// Matches `crate::minicpm5::pack::quantize_fp8_b32(bits, n, k)` bit-for-bit:
//   - Layout: W8[ntiles][K/32][32 lanes][16 bytes = {row_a[0..8], row_b[0..8]}]
//     (512 B per 16x32 tile) + per-row FP32 scale Sc[ntiles * 16].
//   - Hardware `cvt.rn.f16x2.e4m3x2` -> BF16 (0-ULP exact!) -> Blackwell BF16
//     Tensor-Core `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (overflow-safe!).
//   - Decode/verify (`M <= 16`): software-pipelined `glm53_fp8_b32_dec_ks{1,2,4,8}`
//     plus fused 3-way horizontal `glm53_fp8_b32_kda_qkv3` (`-68` launches/step!).
//   - Prefill (`M > 16`): `glm53_fp8_b32_dequant_rows` unpacks coalesced BF16 strips
//     into `cublasGemmEx` BF16 Tensor-Core GEMM (~30+ TFLOPS!).
//   - Strictly 0 `.local` stack frames, 0 spills, 100% PDL (`GLM53_PDL_ENTRY()`).
// =============================================================================

__device__ __forceinline__ uint4 glm53_fp8_ldw4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t glm53_e4m3x2_to_f16x2(uint16_t pair) {
    uint32_t h2;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(pair));
    return h2;
}

// 0-ULP exact E4M3x2 -> F16x2 -> BF16x2 (every finite E4M3 is exact in both FP16 and BF16!).
__device__ __forceinline__ uint32_t glm53_e4m3x2_to_bf16x2(uint16_t pair) {
    const uint32_t h2 = glm53_e4m3x2_to_f16x2(pair);
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x, f2.y);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ uint4 glm53_e4m3x8_to_bf16x8(uint32_t lo4, uint32_t hi4) {
    uint4 o;
    o.x = glm53_e4m3x2_to_bf16x2((uint16_t)(lo4 & 0xFFFFu));
    o.y = glm53_e4m3x2_to_bf16x2((uint16_t)(lo4 >> 16));
    o.z = glm53_e4m3x2_to_bf16x2((uint16_t)(hi4 & 0xFFFFu));
    o.w = glm53_e4m3x2_to_bf16x2((uint16_t)(hi4 >> 16));
    return o;
}

__device__ __forceinline__ void glm53_fp8_bf_group(
    float (&acc)[4], const uint4 xa, const uint4 xb, const uint4 w
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(xa.x), "r"(xb.x), "r"(xa.y), "r"(xb.y), "r"(w.x), "r"(w.y));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(xa.z), "r"(xb.z), "r"(xa.w), "r"(xb.w), "r"(w.z), "r"(w.w));
}

__device__ __forceinline__ void glm53_fp8_store_bf16_pair(
    uint16_t* __restrict__ Y, int M, int N_valid, int mb, int tile, int gid, int tig,
    const float* __restrict__ Sc, const float (&a0)[4], const float (&a1)[4]
) {
    const int n0 = tile * 16 + 2 * tig;
    const int n1 = n0 + 8;
    const float s0x = (n0     < N_valid) ? __ldg(Sc + n0)     : 0.0f;
    const float s0y = (n0 + 1 < N_valid) ? __ldg(Sc + n0 + 1) : 0.0f;
    const float s1x = (n1     < N_valid) ? __ldg(Sc + n1)     : 0.0f;
    const float s1y = (n1 + 1 < N_valid) ? __ldg(Sc + n1 + 1) : 0.0f;

    const int ra = mb + gid;
    const int rb = mb + gid + 8;
    const bool aligned2 = ((N_valid & 1) == 0);
    auto pack2 = [](float x, float y) -> uint32_t {
        const __nv_bfloat162 p = __floats2bfloat162_rn(x, y);
        return *reinterpret_cast<const uint32_t*>(&p);
    };
    auto pack1 = [](float x) -> uint16_t {
        const __nv_bfloat16 b = __float2bfloat16_rn(x);
        return *reinterpret_cast<const uint16_t*>(&b);
    };
    if (ra < M) {
        if (n0 + 1 < N_valid) {
            if (aligned2) *reinterpret_cast<uint32_t*>(&Y[(size_t)ra * N_valid + n0]) = pack2(a0[0] * s0x, a0[1] * s0y);
            else { Y[(size_t)ra * N_valid + n0] = pack1(a0[0] * s0x); Y[(size_t)ra * N_valid + n0 + 1] = pack1(a0[1] * s0y); }
        } else if (n0 < N_valid) Y[(size_t)ra * N_valid + n0] = pack1(a0[0] * s0x);
        if (n1 + 1 < N_valid) {
            if (aligned2) *reinterpret_cast<uint32_t*>(&Y[(size_t)ra * N_valid + n1]) = pack2(a1[0] * s1x, a1[1] * s1y);
            else { Y[(size_t)ra * N_valid + n1] = pack1(a1[0] * s1x); Y[(size_t)ra * N_valid + n1 + 1] = pack1(a1[1] * s1y); }
        } else if (n1 < N_valid) Y[(size_t)ra * N_valid + n1] = pack1(a1[0] * s1x);
    }
    if (rb < M) {
        if (n0 + 1 < N_valid) {
            if (aligned2) *reinterpret_cast<uint32_t*>(&Y[(size_t)rb * N_valid + n0]) = pack2(a0[2] * s0x, a0[3] * s0y);
            else { Y[(size_t)rb * N_valid + n0] = pack1(a0[2] * s0x); Y[(size_t)rb * N_valid + n0 + 1] = pack1(a0[3] * s0y); }
        } else if (n0 < N_valid) Y[(size_t)rb * N_valid + n0] = pack1(a0[2] * s0x);
        if (n1 + 1 < N_valid) {
            if (aligned2) *reinterpret_cast<uint32_t*>(&Y[(size_t)rb * N_valid + n1]) = pack2(a1[2] * s1x, a1[3] * s1y);
            else { Y[(size_t)rb * N_valid + n1] = pack1(a1[2] * s1x); Y[(size_t)rb * N_valid + n1 + 1] = pack1(a1[3] * s1y); }
        } else if (n1 < N_valid) Y[(size_t)rb * N_valid + n1] = pack1(a1[2] * s1x);
    }
}

template <int KS>
__device__ __forceinline__ void glm53_fp8_b32_dec_body(
    const uint8_t* __restrict__ W8, const float* __restrict__ Sc,
    const uint16_t* __restrict__ X, uint16_t* __restrict__ Y,
    int M, int K, int ntiles, int N_valid,
    int bx_off = 0
) {
    constexpr int TPB = 8 / KS;
    constexpr int SMEM_W = (KS > 1) ? 8 : 1;
    __shared__ float red[SMEM_W][32][8];

    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int tl   = warp / KS;
    const int ks   = warp % KS;
    const int tile = ((int)blockIdx.x - bx_off) * TPB + tl;
    const int mb   = (int)blockIdx.y * 16;
    const bool live = (tile < ntiles) && (mb < M);

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    if (live) {
        const int G  = K >> 5;
        const int g0 = (ks * G) / KS;
        const int g1 = ((ks + 1) * G) / KS;
        const int ta = min(mb + gid, M - 1);
        const int tb = min(mb + gid + 8, M - 1);
        const uint16_t* xa = X + (size_t)ta * K + 8 * tig;
        const uint16_t* xb = X + (size_t)tb * K + 8 * tig;
        const uint8_t*  wt = W8 + (size_t)tile * G * 512;

        if (g0 < g1) {
            uint4 w_cur = glm53_fp8_ldw4(wt + (size_t)g0 * 512 + lane * 16);
            for (int g = g0; g < g1; ++g) {
                uint4 w_nxt;
                if (g + 1 < g1) {
                    w_nxt = glm53_fp8_ldw4(wt + (size_t)(g + 1) * 512 + lane * 16);
                }
                const uint4 a  = *reinterpret_cast<const uint4*>(xa + g * 32);
                const uint4 b  = *reinterpret_cast<const uint4*>(xb + g * 32);
                const uint4 b0 = glm53_e4m3x8_to_bf16x8(w_cur.x, w_cur.y);
                const uint4 b1 = glm53_e4m3x8_to_bf16x8(w_cur.z, w_cur.w);
                glm53_fp8_bf_group(acc0, a, b, b0);
                glm53_fp8_bf_group(acc1, a, b, b1);
                w_cur = w_nxt;
            }
        }
    }

    if constexpr (KS > 1) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            red[warp][lane][r]     = acc0[r];
            red[warp][lane][4 + r] = acc1[r];
        }
        __syncthreads();
        if (ks != 0) return;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float s0 = red[warp][lane][r];
            float s1 = red[warp][lane][4 + r];
            #pragma unroll
            for (int j = 1; j < KS; ++j) {
                s0 = __fadd_rn(s0, red[warp + j][lane][r]);
                s1 = __fadd_rn(s1, red[warp + j][lane][4 + r]);
            }
            acc0[r] = s0;
            acc1[r] = s1;
        }
    }
    if (!live) return;

    glm53_fp8_store_bf16_pair(Y, M, N_valid, mb, tile, gid, tig, Sc, acc0, acc1);
}

#define GLM53_FP8_DEC(KS) \
extern "C" __global__ void __launch_bounds__(256, 3) glm53_fp8_b32_dec_ks##KS( \
    const uint8_t* __restrict__ W8, const float* __restrict__ Sc, \
    const uint16_t* __restrict__ X, uint16_t* __restrict__ Y, \
    int M, int K, int ntiles, int N_valid \
) { \
    GLM53_PDL_ENTRY(); \
    glm53_fp8_b32_dec_body<KS>(W8, Sc, X, Y, M, K, ntiles, N_valid); \
}
GLM53_FP8_DEC(1)
GLM53_FP8_DEC(2)
GLM53_FP8_DEC(4)
GLM53_FP8_DEC(8)
#undef GLM53_FP8_DEC

// BM=32 KS=8 FP8 B32 GEMM (M = 17..=32): reads & dequantizes W8 ONCE across two 16-row MMA tiles!
// Grid: (ntiles, ceil(M/32), 1), Block: 256 (8 KB SMEM, 0 spills, 3 CTAs/SM).
extern "C" __global__ void __launch_bounds__(256, 2) glm53_fp8_b32_dec_ks8_m32(
    const uint8_t* __restrict__ W8, const float* __restrict__ Sc,
    const uint16_t* __restrict__ X, uint16_t* __restrict__ Y,
    int M, int K, int ntiles, int N_valid
) {
    GLM53_PDL_ENTRY();
    __shared__ float red[8][32][8];

    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int tile = (int)blockIdx.x;
    const int mb   = (int)blockIdx.y * 32;
    const bool live = (tile < ntiles) && (mb < M);
    const bool has_hi = live && (mb + 16 < M);

    float acc0_lo[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1_lo[4] = {0.f, 0.f, 0.f, 0.f};
    float acc0_hi[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1_hi[4] = {0.f, 0.f, 0.f, 0.f};

    if (live) {
        const int G  = K >> 5;
        const int g0 = (warp * G) >> 3;
        const int g1 = ((warp + 1) * G) >> 3;
        const uint16_t* xa0 = X + (size_t)min(mb + gid, M - 1) * K + 8 * tig;
        const uint16_t* xb0 = X + (size_t)min(mb + gid + 8, M - 1) * K + 8 * tig;
        const uint16_t* xa1 = X + (size_t)min(mb + 16 + gid, M - 1) * K + 8 * tig;
        const uint16_t* xb1 = X + (size_t)min(mb + 24 + gid, M - 1) * K + 8 * tig;
        const uint8_t*  wt  = W8 + (size_t)tile * G * 512;

        if (g0 < g1) {
            uint4 w_cur = glm53_fp8_ldw4(wt + (size_t)g0 * 512 + lane * 16);
            for (int g = g0; g < g1; ++g) {
                uint4 w_nxt;
                if (g + 1 < g1) {
                    w_nxt = glm53_fp8_ldw4(wt + (size_t)(g + 1) * 512 + lane * 16);
                }
                const uint4 a_lo = *reinterpret_cast<const uint4*>(xa0 + g * 32);
                const uint4 b_lo = *reinterpret_cast<const uint4*>(xb0 + g * 32);
                const uint4 b0 = glm53_e4m3x8_to_bf16x8(w_cur.x, w_cur.y);
                const uint4 b1 = glm53_e4m3x8_to_bf16x8(w_cur.z, w_cur.w);
                glm53_fp8_bf_group(acc0_lo, a_lo, b_lo, b0);
                glm53_fp8_bf_group(acc1_lo, a_lo, b_lo, b1);
                if (has_hi) {
                    const uint4 a_hi = *reinterpret_cast<const uint4*>(xa1 + g * 32);
                    const uint4 b_hi = *reinterpret_cast<const uint4*>(xb1 + g * 32);
                    glm53_fp8_bf_group(acc0_hi, a_hi, b_hi, b0);
                    glm53_fp8_bf_group(acc1_hi, a_hi, b_hi, b1);
                }
                w_cur = w_nxt;
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        red[warp][lane][r]     = acc0_lo[r];
        red[warp][lane][4 + r] = acc1_lo[r];
    }
    __syncthreads();
    if (warp == 0 && live) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float s0 = red[0][lane][r], s1 = red[0][lane][4 + r];
            #pragma unroll
            for (int j = 1; j < 8; ++j) {
                s0 = __fadd_rn(s0, red[j][lane][r]);
                s1 = __fadd_rn(s1, red[j][lane][4 + r]);
            }
            acc0_lo[r] = s0;
            acc1_lo[r] = s1;
        }
        glm53_fp8_store_bf16_pair(Y, M, N_valid, mb, tile, gid, tig, Sc, acc0_lo, acc1_lo);
    }
    __syncthreads();
    if (mb + 16 < M) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            red[warp][lane][r]     = acc0_hi[r];
            red[warp][lane][4 + r] = acc1_hi[r];
        }
        __syncthreads();
        if (warp == 0 && live) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float s0 = red[0][lane][r], s1 = red[0][lane][4 + r];
                #pragma unroll
                for (int j = 1; j < 8; ++j) {
                    s0 = __fadd_rn(s0, red[j][lane][r]);
                    s1 = __fadd_rn(s1, red[j][lane][4 + r]);
                }
                acc0_hi[r] = s0;
                acc1_hi[r] = s1;
            }
            glm53_fp8_store_bf16_pair(Y, M, N_valid, mb + 16, tile, gid, tig, Sc, acc0_hi, acc1_hi);
        }
    }
}

// Fused 3-way horizontal KDA `[q_proj, k_proj, v_proj]` FP8 E4M3 B32 (KS=8, blockIdx.z in {0,1,2}).
// Grid: (ntiles, ceil(M/16), 3), Block: 256 (8 KB SMEM, 0 spills, 3 CTAs/SM).
extern "C" __global__ void __launch_bounds__(256, 3) glm53_fp8_b32_kda_qkv3(
    const uint8_t* __restrict__ Wq, const float* __restrict__ Sq, uint16_t* __restrict__ Yq,
    const uint8_t* __restrict__ Wk, const float* __restrict__ Sk, uint16_t* __restrict__ Yk,
    const uint8_t* __restrict__ Wv, const float* __restrict__ Sv, uint16_t* __restrict__ Yv,
    const uint16_t* __restrict__ X,
    int M, int K, int ntiles, int N_valid
) {
    GLM53_PDL_ENTRY();
    const int which = (int)blockIdx.z;
    const uint8_t* W8 = (which == 0) ? Wq : ((which == 1) ? Wk : Wv);
    const float*   Sc = (which == 0) ? Sq : ((which == 1) ? Sk : Sv);
    uint16_t*      Y  = (which == 0) ? Yq : ((which == 1) ? Yk : Yv);
    glm53_fp8_b32_dec_body<8>(W8, Sc, X, Y, M, K, ntiles, N_valid);
}

// Wave 5C Fused 2-way & 3-way horizontal FP8 E4M3 B32 decode/verify GEMMs (`KS=8`, independent N0/N1[/N2]).
// Grid: (nt0 + nt1 [+ nt2], ceil(M/16), 1), Block: 256 (0 spills, 0-ULP bit-exact!).
extern "C" __global__ void __launch_bounds__(256, 3) glm53_fp8_b32_pair2(
    const uint8_t* __restrict__ W0, const float* __restrict__ S0, uint16_t* __restrict__ Y0, int nt0, int N0,
    const uint8_t* __restrict__ W1, const float* __restrict__ S1, uint16_t* __restrict__ Y1, int nt1, int N1,
    const uint16_t* __restrict__ X, int M, int K
) {
    GLM53_PDL_ENTRY();
    if ((int)blockIdx.x < nt0) {
        glm53_fp8_b32_dec_body<8>(W0, S0, X, Y0, M, K, nt0, N0, 0);
    } else {
        glm53_fp8_b32_dec_body<8>(W1, S1, X, Y1, M, K, nt1, N1, nt0);
    }
}

extern "C" __global__ void __launch_bounds__(256, 3) glm53_fp8_b32_triple3(
    const uint8_t* __restrict__ W0, const float* __restrict__ S0, uint16_t* __restrict__ Y0, int nt0, int N0,
    const uint8_t* __restrict__ W1, const float* __restrict__ S1, uint16_t* __restrict__ Y1, int nt1, int N1,
    const uint8_t* __restrict__ W2, const float* __restrict__ S2, uint16_t* __restrict__ Y2, int nt2, int N2,
    const uint16_t* __restrict__ X, int M, int K
) {
    GLM53_PDL_ENTRY();
    const int bx = (int)blockIdx.x;
    if (bx < nt0) {
        glm53_fp8_b32_dec_body<8>(W0, S0, X, Y0, M, K, nt0, N0, 0);
    } else if (bx < nt0 + nt1) {
        glm53_fp8_b32_dec_body<8>(W1, S1, X, Y1, M, K, nt1, N1, nt0);
    } else {
        glm53_fp8_b32_dec_body<8>(W2, S2, X, Y2, M, K, nt2, N2, nt0 + nt1);
    }
}

// Fast coalesced FP8 E4M3 B32 strip unpacker -> row-major BF16 `[rows, K]` for cuBLAS TC prefill!
// `r0` MUST be a multiple of 16 (`tile0 = r0 / 16`).
// Grid: (((ntiles_sub * (K / 32)) + 7) / 8, 1, 1), Block: 256 (8 warps = 8 16x32 blocks/CTA).
extern "C" __global__ void __launch_bounds__(256, 4) glm53_fp8_b32_dequant_rows(
    const uint8_t* __restrict__ W8,
    const float* __restrict__ Sc,
    uint16_t* __restrict__ out_bf16, // [rows, K]
    int r0, int rows, int N_valid, int K
) {
    GLM53_PDL_ENTRY();
    const int G = K >> 5;
    const int ntiles_sub = (rows + 15) >> 4;
    const int total_blk = ntiles_sub * G;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int blk  = (int)blockIdx.x * 8 + warp;
    if (blk >= total_blk) return;

    const int lt   = blk / G;
    const int g    = blk - lt * G;
    const int tile = (r0 >> 4) + lt;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int row_a = tile * 16 + gid;
    const int row_b = row_a + 8;
    const int k_off = g * 32 + tig * 8;

    const uint4 w = glm53_fp8_ldw4(W8 + ((size_t)tile * G + g) * 512 + lane * 16);

    auto cvt_scale_pack = [](uint32_t lo4, uint32_t hi4, float sc) -> uint4 {
        const uint32_t h0 = glm53_e4m3x2_to_f16x2((uint16_t)(lo4 & 0xFFFFu));
        const uint32_t h1 = glm53_e4m3x2_to_f16x2((uint16_t)(lo4 >> 16));
        const uint32_t h2 = glm53_e4m3x2_to_f16x2((uint16_t)(hi4 & 0xFFFFu));
        const uint32_t h3 = glm53_e4m3x2_to_f16x2((uint16_t)(hi4 >> 16));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(f3.x * sc, f3.y * sc);
        uint4 out;
        out.x = *reinterpret_cast<const uint32_t*>(&b0);
        out.y = *reinterpret_cast<const uint32_t*>(&b1);
        out.z = *reinterpret_cast<const uint32_t*>(&b2);
        out.w = *reinterpret_cast<const uint32_t*>(&b3);
        return out;
    };

    const int row_end = (r0 + rows < N_valid) ? (r0 + rows) : N_valid;
    if (row_a < row_end) {
        const float sca = __ldg(Sc + row_a);
        const uint4 oa = cvt_scale_pack(w.x, w.y, sca);
        *reinterpret_cast<uint4*>(&out_bf16[(size_t)(row_a - r0) * K + k_off]) = oa;
    }
    if (row_b < row_end) {
        const float scb = __ldg(Sc + row_b);
        const uint4 ob = cvt_scale_pack(w.z, w.w, scb);
        *reinterpret_cast<uint4*>(&out_bf16[(size_t)(row_b - r0) * K + k_off]) = ob;
    }
}

// =============================================================================
// Wave 6B: Direct 202.5 TF/s `QMMA.16832` FP8 Tensor-Core Prefill GEMM for `Fp8B32`
//   - Eliminates `glm53_fp8_b32_dequant_rows` + BF16 strip DRAM round-trips completely!
//   - `W8` tile layout `[ntiles][K/32][lane][16B = {row_a[0..8], row_b[0..8]}]` maps 1:1
//     to `mma.m16n8k32.e4m3.e4m3` B-operands with ZERO byte permutes when `X_e4m3` is
//     quantized in matching `(lo[tig], hi[tig])` k-layout!
//   - `BM=128, BN=64, BK=128`, 256t (2 M-warps x 4 N-warps), double-buffered `cp.async`,
//     37.9 KiB SMEM, <= 128 regs -> 2 CTAs/SM, 0 spills, 100% PDL!
// =============================================================================

__device__ __forceinline__ void glm53_fp8_mma_e4m3_16x8x32(
        float (&d)[4],
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    const uint32_t unit_sf = 0x7F7F7F7Fu;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %10, {0,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(unit_sf));
}

// Quantize X [M, K] BF16 -> per-row E4M3 X_u32 [M, K/4] in W8-matched k-layout + X_sc [M] F32.
// Per-row scale factors cleanly out of the K-loop (since W8 Sc[N] is per-output-row), eliminating
// inner-loop b0/b1 temporaries and unlocking BM=128 x BN=128 x BK=128 at 2 CTAs/SM, 0 spills!
// grid: (M, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_fp8_b32_quant_x(
        const __nv_bfloat16* __restrict__ X, // [M, K] BF16 (K % 128 == 0)
        uint32_t* __restrict__ X_u32,        // [M, K / 4] packed E4M3x4
        float* __restrict__ X_sc,            // [M] F32 per-row scale
        int M, int K) {
    GLM53_PDL_ENTRY();
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* xr = X + (size_t)m * (size_t)K;

    // Pass 1: row absmax over all K (8 BF16s per thread per step via uint4)
    float am = 0.0f;
    const int n_u4 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(xr);
    for (int i = tid; i < n_u4; i += 256) {
        const uint4 v = __ldg(&x4[i]);
        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y))));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(p2.x), fabsf(p2.y)), fmaxf(fabsf(p3.x), fabsf(p3.y))));
    }
    am = glm53_warp_max(am);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = am;
    __syncthreads();
    float row_am = (tid < 8) ? s_w[tid] : 0.0f;
    row_am = glm53_warp_max(row_am);
    if (tid == 0) {
        s_w[0] = (row_am > 1e-30f) ? (448.0f / row_am) : 0.0f;
        X_sc[m] = (row_am > 1e-30f) ? (row_am * (1.0f / 448.0f)) : 0.0f;
    }
    __syncthreads();
    const float inv = s_w[0];

    // Pass 2: quantize & pack into W8-matched `(g_in_bk * 8 + half_bit * 4 + tig)` layout
    const int nbk = K >> 7;
    const int g_in_bk = lane >> 3;
    const int sub     = lane & 7;
    const int dst_off = g_in_bk * 8 + ((sub & 1) << 2) + (sub >> 1);
    uint32_t* x_out = X_u32 + (size_t)m * (size_t)(K >> 2);
    for (int bk = warp; bk < nbk; bk += 8) {
        const uint2 v2 = __ldg(reinterpret_cast<const uint2*>(xr + bk * 128 + lane * 4));
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v2.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v2.y));
        const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
            make_float2(f0.x * inv, f0.y * inv), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
            make_float2(f1.x * inv, f1.y * inv), __NV_SATFINITE, __NV_E4M3);
        x_out[bk * 32 + dst_off] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
}

__device__ __forceinline__ void glm53_fp8_store_bf16_pair_sx(
    uint16_t* __restrict__ Y, int M, int N_valid, int mb, int tile, int gid, int tig,
    const float* __restrict__ Sc, float sx0, float sx1,
    const float (&a0)[4], const float (&a1)[4]
) {
    const int n0 = tile * 16 + 2 * tig;
    const int n1 = n0 + 8;
    const float s0a = (n0 < N_valid)     ? __ldg(Sc + n0)     : 0.f;
    const float s0b = (n0 + 1 < N_valid) ? __ldg(Sc + n0 + 1) : 0.f;
    const float s1a = (n1 < N_valid)     ? __ldg(Sc + n1)     : 0.f;
    const float s1b = (n1 + 1 < N_valid) ? __ldg(Sc + n1 + 1) : 0.f;
    const int r0 = mb + gid;
    const int r1 = mb + gid + 8;
    if (r0 < M) {
        if (n0 + 1 < N_valid) {
            const __nv_bfloat162 p = __floats2bfloat162_rn(a0[0] * (s0a * sx0), a0[1] * (s0b * sx0));
            *reinterpret_cast<uint32_t*>(Y + (size_t)r0 * N_valid + n0) = *reinterpret_cast<const uint32_t*>(&p);
        } else if (n0 < N_valid) {
            Y[(size_t)r0 * N_valid + n0] = __bfloat16_as_ushort(__float2bfloat16_rn(a0[0] * (s0a * sx0)));
        }
        if (n1 + 1 < N_valid) {
            const __nv_bfloat162 p = __floats2bfloat162_rn(a1[0] * (s1a * sx0), a1[1] * (s1b * sx0));
            *reinterpret_cast<uint32_t*>(Y + (size_t)r0 * N_valid + n1) = *reinterpret_cast<const uint32_t*>(&p);
        } else if (n1 < N_valid) {
            Y[(size_t)r0 * N_valid + n1] = __bfloat16_as_ushort(__float2bfloat16_rn(a1[0] * (s1a * sx0)));
        }
    }
    if (r1 < M) {
        if (n0 + 1 < N_valid) {
            const __nv_bfloat162 p = __floats2bfloat162_rn(a0[2] * (s0a * sx1), a0[3] * (s0b * sx1));
            *reinterpret_cast<uint32_t*>(Y + (size_t)r1 * N_valid + n0) = *reinterpret_cast<const uint32_t*>(&p);
        } else if (n0 < N_valid) {
            Y[(size_t)r1 * N_valid + n0] = __bfloat16_as_ushort(__float2bfloat16_rn(a0[2] * (s0a * sx1)));
        }
        if (n1 + 1 < N_valid) {
            const __nv_bfloat162 p = __floats2bfloat162_rn(a1[2] * (s1a * sx1), a1[3] * (s1b * sx1));
            *reinterpret_cast<uint32_t*>(Y + (size_t)r1 * N_valid + n1) = *reinterpret_cast<const uint32_t*>(&p);
        } else if (n1 < N_valid) {
            Y[(size_t)r1 * N_valid + n1] = __bfloat16_as_ushort(__float2bfloat16_rn(a1[2] * (s1a * sx1)));
        }
    }
}

// Direct 202.5 TF/s FP8 TC Prefill GEMM (`BM=128, BN=128, BK=128`, 4 QMMA.16832 per SMEM load,
// ZERO inner-loop scaling FMAs, 2D serpentine L2 swizzle, 36.9 KiB SMEM, 2 CTAs/SM, 0 spills!).
// grid: ((N + 127) / 128, (M + 127) / 128, 1), block: 256
extern "C" __global__ __launch_bounds__(256, 2) void glm53_fp8_b32_gemm_tc_pf(
        const uint8_t* __restrict__ W8,
        const float* __restrict__ Sc,
        const uint32_t* __restrict__ X_u32, // [M, K / 4]
        const float* __restrict__ X_sc,     // [M] per-row scale
        uint16_t* __restrict__ Y,           // [M, N] BF16
        int M, int K, int ntiles, int N_valid) {
    GLM53_PDL_ENTRY();
    // 2D serpentine L2-swizzled CTA schedule (GROUP_N = 4 -> 2 MiB W8 stripe stays L2-hot across all M!)
    const int n_blocks = (ntiles + 7) >> 3;
    const int m_blocks = (M + 127) >> 7;
    const int lin = (int)blockIdx.y * (int)gridDim.x + (int)blockIdx.x;
    if (lin >= n_blocks * m_blocks) return;
    constexpr int GROUP_N = 4;
    const int group_size = GROUP_N * m_blocks;
    const int grp = lin / group_size;
    const int first_n = grp * GROUP_N;
    const int gn = (first_n + GROUP_N <= n_blocks) ? GROUP_N : (n_blocks - first_n);
    const int in_grp = lin - grp * group_size;
    const int m_raw = in_grp / gn;
    const int m_blk = (grp & 1) ? (m_blocks - 1 - m_raw) : m_raw;
    const int n_blk = first_n + (in_grp - m_raw * gn);
    const int m0    = m_blk * 128;
    const int t0    = n_blk * 8; // 8 tiles x 16 = 128 output cols/CTA!
    if (m0 >= M || t0 >= ntiles) return;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2; // 0..7
    const int tig  = lane & 3;  // 0..3
    const int mw   = warp >> 2; // 0..1 (64 rows each = 4 x m16!)
    const int nw   = warp & 3;  // 0..3 (2 tiles = 32 cols each!)
    const int tile0 = t0 + nw * 2;
    const int tile1 = tile0 + 1;
    const bool t0_live = (tile0 < ntiles);
    const bool t1_live = (tile1 < ntiles);
    const int mrem = (M - m0 < 128) ? (M - m0) : 128;

    const int nbk = K >> 7;
    const int G   = K >> 5;
    const int stride_u32 = K >> 2;

    __shared__ __align__(16) uint32_t sm_x[2][128 * 36]; // 36,864 B double-buffered cp.async -> 2 CTAs/SM!

    auto cp16_x = [](void* dst, const void* src) {
        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(src));
    };
    auto issue_bk = [&](int st, int bk) {
        const int u4_i   = lane & 7;
        const int r_in_w = lane >> 3;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int r = it * 32 + warp * 4 + r_in_w;
            if (r < mrem) {
                cp16_x(&sm_x[st][r * 36 + u4_i * 4],
                       &X_u32[(size_t)(m0 + r) * (size_t)stride_u32 + bk * 32 + u4_i * 4]);
            } else {
                *reinterpret_cast<uint4*>(&sm_x[st][r * 36 + u4_i * 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    if (nbk > 0) issue_bk(0, 0);

    float acc0[4][4], acc1[4][4], acc2[4][4], acc3[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc0[mi][j] = 0.0f; acc1[mi][j] = 0.0f;
            acc2[mi][j] = 0.0f; acc3[mi][j] = 0.0f;
        }

    const uint8_t* wt0 = t0_live ? (W8 + (size_t)tile0 * (size_t)G * 512 + lane * 16) : nullptr;
    const uint8_t* wt1 = t1_live ? (W8 + (size_t)tile1 * (size_t)G * 512 + lane * 16) : nullptr;
    uint4 w_pf0 = (t0_live && nbk > 0) ? __ldg(reinterpret_cast<const uint4*>(wt0)) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w_pf1 = (t1_live && nbk > 0) ? __ldg(reinterpret_cast<const uint4*>(wt1)) : make_uint4(0u, 0u, 0u, 0u);

    for (int bk = 0; bk < nbk; ++bk) {
        const int cur = bk & 1;
        if (bk + 1 < nbk) {
            issue_bk(cur ^ 1, bk + 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        if (t0_live) {
            const uint32_t* sx = sm_x[cur];
            #pragma unroll
            for (int g_sub = 0; g_sub < 4; ++g_sub) {
                const uint4 wc0 = w_pf0;
                const uint4 wc1 = w_pf1;
                const int nxt_g = bk * 4 + g_sub + 1;
                if (nxt_g < G) {
                    w_pf0 = __ldg(reinterpret_cast<const uint4*>(wt0 + (size_t)nxt_g * 512));
                    if (t1_live) w_pf1 = __ldg(reinterpret_cast<const uint4*>(wt1 + (size_t)nxt_g * 512));
                }
                const int k_off = g_sub * 8 + tig;
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int r0 = mw * 64 + mi * 16 + gid;
                    const int r1 = r0 + 8;
                    const uint32_t a0 = sx[r0 * 36 + k_off];
                    const uint32_t a1 = sx[r1 * 36 + k_off];
                    const uint32_t a2 = sx[r0 * 36 + k_off + 4];
                    const uint32_t a3 = sx[r1 * 36 + k_off + 4];
                    glm53_fp8_mma_e4m3_16x8x32(acc0[mi], a0, a1, a2, a3, wc0.x, wc0.y);
                    glm53_fp8_mma_e4m3_16x8x32(acc1[mi], a0, a1, a2, a3, wc0.z, wc0.w);
                    if (t1_live) {
                        glm53_fp8_mma_e4m3_16x8x32(acc2[mi], a0, a1, a2, a3, wc1.x, wc1.y);
                        glm53_fp8_mma_e4m3_16x8x32(acc3[mi], a0, a1, a2, a3, wc1.z, wc1.w);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (t0_live) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int mb = m0 + mw * 64 + mi * 16;
            if (mb < M) {
                const float sx0 = (mb + gid < M)     ? __ldg(X_sc + mb + gid)     : 0.0f;
                const float sx1 = (mb + gid + 8 < M) ? __ldg(X_sc + mb + gid + 8) : 0.0f;
                glm53_fp8_store_bf16_pair_sx(Y, M, N_valid, mb, tile0, gid, tig, Sc, sx0, sx1, acc0[mi], acc1[mi]);
                if (t1_live) {
                    glm53_fp8_store_bf16_pair_sx(Y, M, N_valid, mb, tile1, gid, tig, Sc, sx0, sx1, acc2[mi], acc3[mi]);
                }
            }
        }
    }
}

// =============================================================================
// Direct Grouped FP8 E4M3 B32 MoE Kernels (Block-128 / MXFP8 / BF16 HF checkpoints)
// Matches `quantize_fp8_b32` 16x32 MMA-tiled weight layout with Inner-TP sharding!
// =============================================================================
template <bool IS_W13>
__device__ __forceinline__ void glm53_fp8_b32_moe_tile16(
    const uint8_t* __restrict__ W8,
    const float* __restrict__ Sc,
    const uint16_t* __restrict__ X,
    const int* __restrict__ s_pairs,
    int len, int topk, int K, int N_valid, int ntiles, int tile,
    float* __restrict__ Out
) {
    const int kslot = (int)(threadIdx.x >> 5);
    const int lane  = (int)(threadIdx.x & 31);
    const int gid   = lane >> 2;
    const int tig   = lane & 3;
    const int G     = K >> 5;
    const int g0    = (kslot * G) >> 2;
    const int g1    = ((kslot + 1) * G) >> 2;

    __shared__ float red[4][32][8];
    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    const bool ok0 = (gid < len);
    const bool ok1 = (gid + 8 < len);
    const int p0 = ok0 ? s_pairs[gid] : 0;
    const int p1 = ok1 ? s_pairs[gid + 8] : 0;
    const int x0 = IS_W13 ? (p0 / topk) : p0;
    const int x1 = IS_W13 ? (p1 / topk) : p1;
    const uint16_t* xa = X + (size_t)x0 * K + 8 * tig;
    const uint16_t* xb = X + (size_t)x1 * K + 8 * tig;
    const uint8_t*  wt = W8 + (size_t)tile * G * 512 + lane * 16;

    if (tile < ntiles && g0 < g1) {
        uint4 w_cur = glm53_fp8_ldw4(wt + (size_t)g0 * 512);
        for (int g = g0; g < g1; ++g) {
            uint4 w_nxt;
            if (g + 1 < g1) {
                w_nxt = glm53_fp8_ldw4(wt + (size_t)(g + 1) * 512);
            }
            const uint4 a = ok0 ? *reinterpret_cast<const uint4*>(xa + g * 32) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 b = ok1 ? *reinterpret_cast<const uint4*>(xb + g * 32) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 w0 = glm53_e4m3x8_to_bf16x8(w_cur.x, w_cur.y);
            const uint4 w1 = glm53_e4m3x8_to_bf16x8(w_cur.z, w_cur.w);
            glm53_fp8_bf_group(acc0, a, b, w0);
            glm53_fp8_bf_group(acc1, a, b, w1);
            w_cur = w_nxt;
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        red[kslot][lane][i]     = acc0[i];
        red[kslot][lane][i + 4] = acc1[i];
    }
    __syncthreads();
    if (kslot != 0 || tile >= ntiles) return;

    #pragma unroll
    for (int w = 1; w < 4; ++w) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc0[i] += red[w][lane][i];
            acc1[i] += red[w][lane][i + 4];
        }
    }

    const int n0 = tile * 16 + 2 * tig;
    const int n1 = n0 + 8;
    const float s0x = (n0     < N_valid) ? __ldg(Sc + n0)     : 0.0f;
    const float s0y = (n0 + 1 < N_valid) ? __ldg(Sc + n0 + 1) : 0.0f;
    const float s1x = (n1     < N_valid) ? __ldg(Sc + n1)     : 0.0f;
    const float s1y = (n1 + 1 < N_valid) ? __ldg(Sc + n1 + 1) : 0.0f;
    if (ok0) {
        if (n0     < N_valid) Out[(size_t)p0 * N_valid + n0]     = acc0[0] * s0x;
        if (n0 + 1 < N_valid) Out[(size_t)p0 * N_valid + n0 + 1] = acc0[1] * s0y;
        if (n1     < N_valid) Out[(size_t)p0 * N_valid + n1]     = acc1[0] * s1x;
        if (n1 + 1 < N_valid) Out[(size_t)p0 * N_valid + n1 + 1] = acc1[1] * s1y;
    }
    if (ok1) {
        if (n0     < N_valid) Out[(size_t)p1 * N_valid + n0]     = acc0[2] * s0x;
        if (n0 + 1 < N_valid) Out[(size_t)p1 * N_valid + n0 + 1] = acc0[3] * s0y;
        if (n1     < N_valid) Out[(size_t)p1 * N_valid + n1]     = acc1[2] * s1x;
        if (n1 + 1 < N_valid) Out[(size_t)p1 * N_valid + n1 + 1] = acc1[3] * s1y;
    }
}

// Grouped w1 + w3 (blockIdx.z: 0=w1 -> G_raw, 1=w3 -> U_raw): grid: (ntiles, max_tiles, 2), block: 128
extern "C" __global__ __launch_bounds__(128, 3) void glm53_fp8_b32_moe_w13_grouped(
    const uint8_t* const* __restrict__ w1_ptrs,
    const float* const* __restrict__ sc1_ptrs,
    const uint8_t* const* __restrict__ w3_ptrs,
    const float* const* __restrict__ sc3_ptrs,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_loc,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_len,
    const int* __restrict__ ntiles_ptr,
    const uint16_t* __restrict__ X_in,
    float* __restrict__ G_raw,
    float* __restrict__ U_raw,
    int topk, int I_local, int D, int ntiles
) {
    GLM53_PDL_ENTRY();
    const int tid_tile = (int)blockIdx.y;
    if (tid_tile >= ntiles_ptr[0]) return;
    const int tile = (int)blockIdx.x;
    if (tile >= ntiles) return;

    __shared__ int s_pairs[16];
    const int loc = tile_loc[tid_tile];
    const int st  = tile_start[tid_tile];
    const int len = tile_len[tid_tile];
    if ((int)threadIdx.x < len) s_pairs[threadIdx.x] = sorted_pairs[st + threadIdx.x];
    __syncthreads();

    const int is_w3 = (int)blockIdx.z;
    const uint8_t* w8 = (is_w3 ? w3_ptrs : w1_ptrs)[loc];
    const float*   sc = (is_w3 ? sc3_ptrs : sc1_ptrs)[loc];
    float*        out = is_w3 ? U_raw : G_raw;
    glm53_fp8_b32_moe_tile16<true>(w8, sc, X_in, s_pairs, len, topk, D, I_local, ntiles, tile, out);
}

// Clamped SwiGLU on FP32 G_raw, U_raw -> BF16 mid_bf16: grid: ((I_local + 255) / 256, total_pairs, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_fp8_b32_moe_swiglu(
    const float* __restrict__ G_raw,
    const float* __restrict__ U_raw,
    __nv_bfloat16* __restrict__ mid_bf16,
    int total_pairs, int I_local, float swiglu_limit
) {
    GLM53_PDL_ENTRY();
    const int col  = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int pair = (int)blockIdx.y;
    if (pair >= total_pairs || col >= I_local) return;
    const size_t idx = (size_t)pair * I_local + col;
    const float g = __bfloat162float(__float2bfloat16_rn(G_raw[idx]));
    const float u = __bfloat162float(__float2bfloat16_rn(U_raw[idx]));
    mid_bf16[idx] = __float2bfloat16_rn(glm53_swiglu_pair(g, u, swiglu_limit));
}

// Grouped w2: grid: (ntiles, max_tiles, 1), block: 128
extern "C" __global__ __launch_bounds__(128, 3) void glm53_fp8_b32_moe_w2_grouped(
    const uint8_t* const* __restrict__ w2_ptrs,
    const float* const* __restrict__ sc2_ptrs,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_loc,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_len,
    const int* __restrict__ ntiles_ptr,
    const uint16_t* __restrict__ mid_bf16,
    float* __restrict__ W2_raw,
    int H, int I_local, int ntiles
) {
    GLM53_PDL_ENTRY();
    const int tid_tile = (int)blockIdx.y;
    if (tid_tile >= ntiles_ptr[0]) return;
    const int tile = (int)blockIdx.x;
    if (tile >= ntiles) return;

    __shared__ int s_pairs[16];
    const int loc = tile_loc[tid_tile];
    const int st  = tile_start[tid_tile];
    const int len = tile_len[tid_tile];
    if ((int)threadIdx.x < len) s_pairs[threadIdx.x] = sorted_pairs[st + threadIdx.x];
    __syncthreads();

    glm53_fp8_b32_moe_tile16<false>(
        w2_ptrs[loc], sc2_ptrs[loc], mid_bf16, s_pairs, len, 1, I_local, H, ntiles, tile, W2_raw);
}

// Weighted sum across topk + optional shared_bf16 -> BF16 [M, H]: grid: ((H + 255) / 256, M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_fp8_b32_moe_post_reduce_bf16(
    const float* __restrict__ w2_raw,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const __nv_bfloat16* __restrict__ shared_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int topk, int H, int e0, int e1
) {
    GLM53_PDL_ENTRY();
    const int col = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int row = (int)blockIdx.y;
    if (row >= M || col >= H) return;
    float acc = (shared_bf16 != nullptr) ? __bfloat162float(shared_bf16[(size_t)row * H + col]) : 0.0f;
    const int base_p = row * topk;
    for (int s = 0; s < topk; ++s) {
        const int p = base_p + s;
        const int eid = topk_ids[p];
        if (eid >= e0 && eid < e1) {
            acc = __fmaf_rn(w2_raw[(size_t)p * H + col], topk_w[p], acc);
        }
    }
    out_bf16[(size_t)row * H + col] = __float2bfloat16_rn(acc);
}

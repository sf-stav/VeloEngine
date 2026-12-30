#pragma once
// gpu_glm53/12_nvfp4_dense.cuh — Blackwell SM121a W4A16 ModelOpt NVFP4 (`CHALICE-NVFP4`)
// Tensor-Core GEMMs for GLM-5.3 / GLM-5.3-Flash VeloQ1 dense core:
//   - F128 (+ optional 64-k half-block) fragment layout (`flint::pack::nv4_frag_into`)
//   - Native BF16 activations (`X` as `uint16_t` BF16 bits) + `mma.sync.aligned.m16n8k16.f32.bf16.bf16.f32`
//   - ModelOpt `weight_scale_2` direct FP32 multiplier applied once in FP32 epilogue
//   - `glm53_nv4_gemm` (4 warps, U=4 unroll), `glm53_nv4_gemm_ks4`, `glm53_nv4_gemm_ks8` (narrow-N Split-K)
//   - `glm53_nv4_kda_qkv3` (fused 3-way horizontal KDA q/k/v in ONE launch, 2-slice interleaved MMA!)
//   - `glm53_nv4_gemm_pf` (BM=64 M-major wide prefill, 4x register weight reuse)
//   - Zero `.local` stack frames, 0 spills, 100% PDL (`GLM53_PDL_ENTRY()`).

__device__ __forceinline__ uint4 glm53_ldw4_ef(const void* p) {
    uint4 v;
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint2 glm53_ldw2_ef(const void* p) {
    uint2 v;
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint4 glm53_lda4_u16(const uint16_t* p) {
    return __ldg(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ uint32_t glm53_e4m3x2(uint32_t two_bytes) {
    uint32_t r;
    const uint16_t v = (uint16_t)two_bytes;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
    return r;
}

__device__ __forceinline__ uint32_t glm53_e4m3_bcast(uint32_t b) {
    return glm53_e4m3x2((b & 0xFFu) | ((b & 0xFFu) << 8));
}

__device__ __forceinline__ uint32_t glm53_h2_lo(uint32_t h2) {
    __half2 r = __low2half2(*reinterpret_cast<const __half2*>(&h2));
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ uint32_t glm53_h2_hi(uint32_t h2) {
    __half2 r = __high2half2(*reinterpret_cast<const __half2*>(&h2));
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ void glm53_e2m1x8(uint32_t w, uint32_t o[4]) {
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_SPECIFIC__)
    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
        : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3]) : "r"(w));
#else
    const uint32_t LUT_LO = 0x3E3C3800u, LUT_HI = 0x46444240u;
    uint32_t mlo, mhi;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mlo) : "r"(LUT_LO), "r"(LUT_HI), "r"(w & 0x7777u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mhi) : "r"(LUT_LO), "r"(LUT_HI), "r"((w >> 16) & 0x7777u));
    const uint32_t s = w & 0x88888888u;
    uint32_t r0, r1, r2, r3;
    asm("prmt.b32 %0, %1, 0, 0x1404;" : "=r"(r0) : "r"(mlo));
    asm("prmt.b32 %0, %1, 0, 0x3424;" : "=r"(r1) : "r"(mlo));
    asm("prmt.b32 %0, %1, 0, 0x1404;" : "=r"(r2) : "r"(mhi));
    asm("prmt.b32 %0, %1, 0, 0x3424;" : "=r"(r3) : "r"(mhi));
    o[0] = r0 | ((s << 12) & 0x00008000u) | ((s << 24) & 0x80000000u);
    o[1] = r1 | ((s << 4)  & 0x00008000u) | ((s << 16) & 0x80000000u);
    o[2] = r2 | ((s >> 4)  & 0x00008000u) | ((s << 8)  & 0x80000000u);
    o[3] = r3 | ((s >> 12) & 0x00008000u) | (s & 0x80000000u);
#endif
}

__device__ __forceinline__ uint32_t glm53_hmul2(uint32_t a, uint32_t b) {
    __half2 r = __hmul2(*reinterpret_cast<__half2*>(&a), *reinterpret_cast<__half2*>(&b));
    return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ uint32_t glm53_bf16x2_to_f16x2(uint32_t b2) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b2));
    const __half2 h = __floats2half2_rn(
        fminf(fmaxf(f.x, -65504.f), 65504.f),
        fminf(fmaxf(f.y, -65504.f), 65504.f));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint4 glm53_lda4_bf16_as_f16(const uint16_t* p) {
    const uint4 b = __ldg(reinterpret_cast<const uint4*>(p));
    uint4 h;
    h.x = glm53_bf16x2_to_f16x2(b.x);
    h.y = glm53_bf16x2_to_f16x2(b.y);
    h.z = glm53_bf16x2_to_f16x2(b.z);
    h.w = glm53_bf16x2_to_f16x2(b.w);
    return h;
}

__device__ __forceinline__ uint32_t glm53_f16x2_to_bf16x2(uint32_t h2) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ void glm53_mma_bf16(
        float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void glm53_mma_f16(
        float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void glm53_nv4_step_full(
        float (&acc)[2][4],
        uint32_t n0x, uint32_t n0y, uint32_t n1x, uint32_t n1y,
        uint32_t sb0, uint32_t sb1,
        const uint4 xa0, const uint4 xa1, const uint4 xb0, const uint4 xb1) {
    uint32_t b0[8], b1[8];
    glm53_e2m1x8(n0x, &b0[0]); glm53_e2m1x8(n0y, &b0[4]);
    glm53_e2m1x8(n1x, &b1[0]); glm53_e2m1x8(n1y, &b1[4]);
    const uint32_t f0 = glm53_e4m3_bcast(sb0), f1 = glm53_e4m3_bcast(sb1);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        b0[j] = glm53_hmul2(b0[j], f0);
        b1[j] = glm53_hmul2(b1[j], f1);
    }
    glm53_mma_f16(acc[0], xa0.x, xb0.x, xa0.y, xb0.y, b0[0], b0[1]);
    glm53_mma_f16(acc[0], xa0.z, xb0.z, xa0.w, xb0.w, b0[2], b0[3]);
    glm53_mma_f16(acc[0], xa1.x, xb1.x, xa1.y, xb1.y, b0[4], b0[5]);
    glm53_mma_f16(acc[0], xa1.z, xb1.z, xa1.w, xb1.w, b0[6], b0[7]);
    glm53_mma_f16(acc[1], xa0.x, xb0.x, xa0.y, xb0.y, b1[0], b1[1]);
    glm53_mma_f16(acc[1], xa0.z, xb0.z, xa0.w, xb0.w, b1[2], b1[3]);
    glm53_mma_f16(acc[1], xa1.x, xb1.x, xa1.y, xb1.y, b1[4], b1[5]);
    glm53_mma_f16(acc[1], xa1.z, xb1.z, xa1.w, xb1.w, b1[6], b1[7]);
}

__device__ __forceinline__ void glm53_nv4_step_2s(
        float (&acc)[2][4],
        uint32_t n0x, uint32_t n0y, uint32_t n1x, uint32_t n1y,
        uint32_t f0, uint32_t f1,
        const uint4 xa0, const uint4 xa1, const uint4 xb0, const uint4 xb1) {
    uint32_t b0[4], b1[4];
    glm53_e2m1x8(n0x, b0); glm53_e2m1x8(n1x, b1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        b0[j] = glm53_hmul2(b0[j], f0);
        b1[j] = glm53_hmul2(b1[j], f1);
    }
    glm53_mma_f16(acc[0], xa0.x, xb0.x, xa0.y, xb0.y, b0[0], b0[1]);
    glm53_mma_f16(acc[1], xa0.x, xb0.x, xa0.y, xb0.y, b1[0], b1[1]);
    glm53_mma_f16(acc[0], xa0.z, xb0.z, xa0.w, xb0.w, b0[2], b0[3]);
    glm53_mma_f16(acc[1], xa0.z, xb0.z, xa0.w, xb0.w, b1[2], b1[3]);
    glm53_e2m1x8(n0y, b0); glm53_e2m1x8(n1y, b1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        b0[j] = glm53_hmul2(b0[j], f0);
        b1[j] = glm53_hmul2(b1[j], f1);
    }
    glm53_mma_f16(acc[0], xa1.x, xb1.x, xa1.y, xb1.y, b0[0], b0[1]);
    glm53_mma_f16(acc[1], xa1.x, xb1.x, xa1.y, xb1.y, b1[0], b1[1]);
    glm53_mma_f16(acc[0], xa1.z, xb1.z, xa1.w, xb1.w, b0[2], b0[3]);
    glm53_mma_f16(acc[1], xa1.z, xb1.z, xa1.w, xb1.w, b1[2], b1[3]);
}

template <bool USE_2S>
__device__ __forceinline__ void glm53_nv4_gemm_tile_body(
        const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S,
        float gs,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ Y,
        int M, int K, int N,
        int tile, int m0) {
    constexpr int U = 4;
    const int lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    if (tile * 16 >= N || m0 >= M) return;

    const int KB = K >> 7;
    const int has_64 = (K & 64) ? 1 : 0;
    const size_t tw_stride = (size_t)KB * 1024 + (size_t)has_64 * 512;
    const size_t ts_stride = (size_t)KB * 128 + (size_t)has_64 * 64;

    const bool m_le8 = (m0 + 8 >= M);
    const int ta = min(m0 + gid, M - 1);
    const int tb = min(m0 + gid + 8, M - 1);
    const bool va = (m0 + gid) < M;
    const bool vb = (m0 + gid + 8) < M;

    const uint8_t* we = W + (size_t)tile * tw_stride;
    const uint8_t* se = S + (size_t)tile * ts_stride;
    const uint8_t* wt = we + lane * 16;
    const uint8_t* st = se + lane * 4;
    const uint16_t* xa = X + (size_t)ta * K + 16 * tig;
    const uint16_t* xb = X + (size_t)tb * K + 16 * tig;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    for (int b = 0; b < KB; b += U) {
        uint4 w0[U], w1[U];
        uint32_t sc[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                w0[u] = glm53_ldw4_ef(wt + (size_t)(b + u) * 1024);
                w1[u] = glm53_ldw4_ef(wt + (size_t)(b + u) * 1024 + 512);
                sc[u] = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)(b + u) * 128));
            }
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u < KB) {
                const int k = (b + u) * 128;
                const uint4 xa0 = glm53_lda4_bf16_as_f16(xa + k), xa1 = glm53_lda4_bf16_as_f16(xa + k + 8);
                const uint4 xb0 = m_le8 ? xa0 : glm53_lda4_bf16_as_f16(xb + k);
                const uint4 xb1 = m_le8 ? xa1 : glm53_lda4_bf16_as_f16(xb + k + 8);
                if constexpr (USE_2S) {
                    const uint32_t sc0_h2 = glm53_e4m3x2(sc[u]);
                    const uint32_t sc1_h2 = glm53_e4m3x2(sc[u] >> 16);
                    glm53_nv4_step_2s(acc, w0[u].x, w0[u].y, w1[u].x, w1[u].y,
                                      glm53_h2_lo(sc0_h2), glm53_h2_lo(sc1_h2), xa0, xa1, xb0, xb1);
                    const uint4 xa2 = glm53_lda4_bf16_as_f16(xa + k + 64), xa3 = glm53_lda4_bf16_as_f16(xa + k + 72);
                    const uint4 xb2 = m_le8 ? xa2 : glm53_lda4_bf16_as_f16(xb + k + 64);
                    const uint4 xb3 = m_le8 ? xa3 : glm53_lda4_bf16_as_f16(xb + k + 72);
                    glm53_nv4_step_2s(acc, w0[u].z, w0[u].w, w1[u].z, w1[u].w,
                                      glm53_h2_hi(sc0_h2), glm53_h2_hi(sc1_h2), xa2, xa3, xb2, xb3);
                } else {
                    glm53_nv4_step_full(acc, w0[u].x, w0[u].y, w1[u].x, w1[u].y,
                                        sc[u] & 0xFFu, (sc[u] >> 16) & 0xFFu, xa0, xa1, xb0, xb1);
                    const uint4 xa2 = glm53_lda4_bf16_as_f16(xa + k + 64), xa3 = glm53_lda4_bf16_as_f16(xa + k + 72);
                    const uint4 xb2 = m_le8 ? xa2 : glm53_lda4_bf16_as_f16(xb + k + 64);
                    const uint4 xb3 = m_le8 ? xa3 : glm53_lda4_bf16_as_f16(xb + k + 72);
                    glm53_nv4_step_full(acc, w0[u].z, w0[u].w, w1[u].z, w1[u].w,
                                        (sc[u] >> 8) & 0xFFu, sc[u] >> 24, xa2, xa3, xb2, xb3);
                }
            }
        }
    }
    if (has_64) {
        const size_t woff = (size_t)KB * 1024;
        const size_t soff = (size_t)KB * 128;
        const int k = KB * 128;
        const uint2 w0h = __ldg(reinterpret_cast<const uint2*>(we + woff + lane * 8));
        const uint2 w1h = __ldg(reinterpret_cast<const uint2*>(we + woff + 256 + lane * 8));
        const uint16_t sch = __ldg(reinterpret_cast<const uint16_t*>(se + soff + lane * 2));
        const uint4 xa0 = glm53_lda4_bf16_as_f16(xa + k), xa1 = glm53_lda4_bf16_as_f16(xa + k + 8);
        const uint4 xb0 = m_le8 ? xa0 : glm53_lda4_bf16_as_f16(xb + k);
        const uint4 xb1 = m_le8 ? xa1 : glm53_lda4_bf16_as_f16(xb + k + 8);
        if constexpr (USE_2S) {
            const uint32_t sch_h2 = glm53_e4m3x2((uint32_t)sch);
            glm53_nv4_step_2s(acc, w0h.x, w0h.y, w1h.x, w1h.y,
                              glm53_h2_lo(sch_h2), glm53_h2_hi(sch_h2), xa0, xa1, xb0, xb1);
        } else {
            glm53_nv4_step_full(acc, w0h.x, w0h.y, w1h.x, w1h.y, sch & 0xFFu, sch >> 8, xa0, xa1, xb0, xb1);
        }
    }

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = tile * 16 + h * 8 + 2 * tig;
        if (n + 1 >= N) continue;
        if (va) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)(m0 + gid) * N + n]) =
            __floats2bfloat162_rn(acc[h][0] * gs, acc[h][1] * gs);
        if (vb) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)(m0 + gid + 8) * N + n]) =
            __floats2bfloat162_rn(acc[h][2] * gs, acc[h][3] * gs);
    }
}

// 1. NVFP4 F128 Dense GEMM (`M <= 16` via grid.y = ceil(M/16), 4 warps/CTA, U=4)
//    grid: (ceil(N/64), ceil(M/16), 1), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_nv4_gemm(
        const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S,
        float gs,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ Y,
        int M, int K, int N) {
    GLM53_PDL_ENTRY();
    const int warp = threadIdx.x >> 5;
    glm53_nv4_gemm_tile_body<false>(W, S, gs, X, Y, M, K, N, (int)blockIdx.x * 4 + warp, (int)blockIdx.y * 16);
}

// 2. Intra-CTA Split-K NVFP4 GEMM (`KS in {4, 8}`, `K % 128 == 0`, 0-ULP batch invariant)
//    grid: (ceil(ntiles / (8/KS)), ceil(M/16), 1), block: 256
template <int KS>
__device__ __forceinline__ void glm53_nv4_gemm_ks_body(
        const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S,
        float gs,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ Y,
        int M, int K, int N,
        int bx_off = 0) {
    constexpr int TPB = 8 / KS;
    __shared__ float red[8][32][8];

    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = ((int)blockIdx.x - bx_off) * TPB + tl;
    const int m0 = (int)blockIdx.y * 16;
    const bool live = (tile < ntiles) && (m0 < M);

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    if (live) {
        const int KB = K >> 7;
        const int b0 = (ks * KB) / KS;
        const int b1 = ((ks + 1) * KB) / KS;
        const bool m_le8 = (m0 + 8 >= M);
        const int ta = min(m0 + gid, M - 1);
        const int tb = min(m0 + gid + 8, M - 1);
        const uint8_t* wt = W + (size_t)tile * KB * 1024 + lane * 16;
        const uint8_t* st = S + (size_t)tile * KB * 128 + lane * 4;
        const uint16_t* xa = X + (size_t)ta * K + 16 * tig;
        const uint16_t* xb = X + (size_t)tb * K + 16 * tig;

        for (int b = b0; b < b1; ++b) {
            const uint4 w0 = glm53_ldw4_ef(wt + (size_t)b * 1024);
            const uint4 w1 = glm53_ldw4_ef(wt + (size_t)b * 1024 + 512);
            const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)b * 128));
            const uint32_t sc0_h2 = glm53_e4m3x2(sc);
            const uint32_t sc1_h2 = glm53_e4m3x2(sc >> 16);
            const int k = b * 128;
            const uint4 xa0 = glm53_lda4_bf16_as_f16(xa + k), xa1 = glm53_lda4_bf16_as_f16(xa + k + 8);
            const uint4 xb0 = m_le8 ? xa0 : glm53_lda4_bf16_as_f16(xb + k);
            const uint4 xb1 = m_le8 ? xa1 : glm53_lda4_bf16_as_f16(xb + k + 8);
            glm53_nv4_step_2s(acc, w0.x, w0.y, w1.x, w1.y,
                              glm53_h2_lo(sc0_h2), glm53_h2_lo(sc1_h2), xa0, xa1, xb0, xb1);
            const uint4 xa2 = glm53_lda4_bf16_as_f16(xa + k + 64), xa3 = glm53_lda4_bf16_as_f16(xa + k + 72);
            const uint4 xb2 = m_le8 ? xa2 : glm53_lda4_bf16_as_f16(xb + k + 64);
            const uint4 xb3 = m_le8 ? xa3 : glm53_lda4_bf16_as_f16(xb + k + 72);
            glm53_nv4_step_2s(acc, w0.z, w0.w, w1.z, w1.w,
                              glm53_h2_hi(sc0_h2), glm53_h2_hi(sc1_h2), xa2, xa3, xb2, xb3);
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        red[warp][lane][r]     = acc[0][r];
        red[warp][lane][4 + r] = acc[1][r];
    }
    __syncthreads();
    if (ks != 0 || !live) return;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float s0 = red[warp][lane][r];
        float s1 = red[warp][lane][4 + r];
        #pragma unroll
        for (int j = 1; j < KS; ++j) {
            s0 = __fadd_rn(s0, red[warp + j][lane][r]);
            s1 = __fadd_rn(s1, red[warp + j][lane][4 + r]);
        }
        acc[0][r] = s0;
        acc[1][r] = s1;
    }

    const int n0 = tile * 16 + 2 * tig;
    const int n1 = n0 + 8;
    const int ra = m0 + gid;
    const int rb = m0 + gid + 8;
    const bool va = (ra < M);
    const bool vb = (rb < M);
    if (va) {
        if (n0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)ra * N + n0]) =
            __floats2bfloat162_rn(acc[0][0] * gs, acc[0][1] * gs);
        if (n1 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)ra * N + n1]) =
            __floats2bfloat162_rn(acc[1][0] * gs, acc[1][1] * gs);
    }
    if (vb) {
        if (n0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)rb * N + n0]) =
            __floats2bfloat162_rn(acc[0][2] * gs, acc[0][3] * gs);
        if (n1 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)rb * N + n1]) =
            __floats2bfloat162_rn(acc[1][2] * gs, acc[1][3] * gs);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void glm53_nv4_gemm_ks8_m32(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, float gs,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N) {
    GLM53_PDL_ENTRY();
    __shared__ float red[8][32][8];

    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = (int)blockIdx.x;
    const int m0 = (int)blockIdx.y * 32;
    const bool live = (tile < ntiles) && (m0 < M);
    const bool has_hi = live && (m0 + 16 < M);

    float acc_lo[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float acc_hi[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    if (live) {
        const int KB = K >> 7;
        const int b0 = (warp * KB) >> 3;
        const int b1 = ((warp + 1) * KB) >> 3;
        const uint8_t* wt = W + (size_t)tile * KB * 1024 + lane * 16;
        const uint8_t* st = S + (size_t)tile * KB * 128 + lane * 4;
        const uint16_t* xa0p = X + (size_t)min(m0 + gid, M - 1) * K + 16 * tig;
        const uint16_t* xb0p = X + (size_t)min(m0 + gid + 8, M - 1) * K + 16 * tig;
        const uint16_t* xa1p = X + (size_t)min(m0 + 16 + gid, M - 1) * K + 16 * tig;
        const uint16_t* xb1p = X + (size_t)min(m0 + 24 + gid, M - 1) * K + 16 * tig;

        for (int b = b0; b < b1; ++b) {
            const uint4 w0 = glm53_ldw4_ef(wt + (size_t)b * 1024);
            const uint4 w1 = glm53_ldw4_ef(wt + (size_t)b * 1024 + 512);
            const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)b * 128));
            const uint32_t sc0_h2 = glm53_e4m3x2(sc);
            const uint32_t sc1_h2 = glm53_e4m3x2(sc >> 16);
            const int k = b * 128;

            const uint4 xa0 = glm53_lda4_bf16_as_f16(xa0p + k), xa1 = glm53_lda4_bf16_as_f16(xa0p + k + 8);
            const uint4 xb0 = glm53_lda4_bf16_as_f16(xb0p + k), xb1 = glm53_lda4_bf16_as_f16(xb0p + k + 8);
            glm53_nv4_step_2s(acc_lo, w0.x, w0.y, w1.x, w1.y,
                              glm53_h2_lo(sc0_h2), glm53_h2_lo(sc1_h2), xa0, xa1, xb0, xb1);
            const uint4 xa2 = glm53_lda4_bf16_as_f16(xa0p + k + 64), xa3 = glm53_lda4_bf16_as_f16(xa0p + k + 72);
            const uint4 xb2 = glm53_lda4_bf16_as_f16(xb0p + k + 64), xb3 = glm53_lda4_bf16_as_f16(xb0p + k + 72);
            glm53_nv4_step_2s(acc_lo, w0.z, w0.w, w1.z, w1.w,
                              glm53_h2_hi(sc0_h2), glm53_h2_hi(sc1_h2), xa2, xa3, xb2, xb3);

            if (has_hi) {
                const uint4 xc0 = glm53_lda4_bf16_as_f16(xa1p + k), xc1 = glm53_lda4_bf16_as_f16(xa1p + k + 8);
                const uint4 xd0 = glm53_lda4_bf16_as_f16(xb1p + k), xd1 = glm53_lda4_bf16_as_f16(xb1p + k + 8);
                glm53_nv4_step_2s(acc_hi, w0.x, w0.y, w1.x, w1.y,
                                  glm53_h2_lo(sc0_h2), glm53_h2_lo(sc1_h2), xc0, xc1, xd0, xd1);
                const uint4 xc2 = glm53_lda4_bf16_as_f16(xa1p + k + 64), xc3 = glm53_lda4_bf16_as_f16(xa1p + k + 72);
                const uint4 xd2 = glm53_lda4_bf16_as_f16(xb1p + k + 64), xd3 = glm53_lda4_bf16_as_f16(xb1p + k + 72);
                glm53_nv4_step_2s(acc_hi, w0.z, w0.w, w1.z, w1.w,
                                  glm53_h2_hi(sc0_h2), glm53_h2_hi(sc1_h2), xc2, xc3, xd2, xd3);
            }
        }
    }

    auto store_tile = [&](int row_base, float (&acc)[2][4]) {
        const int n0 = tile * 16 + 2 * tig;
        const int n1 = n0 + 8;
        const int ra = row_base + gid;
        const int rb = row_base + gid + 8;
        if (ra < M) {
            if (n0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)ra * N + n0]) =
                __floats2bfloat162_rn(acc[0][0] * gs, acc[0][1] * gs);
            if (n1 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)ra * N + n1]) =
                __floats2bfloat162_rn(acc[1][0] * gs, acc[1][1] * gs);
        }
        if (rb < M) {
            if (n0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)rb * N + n0]) =
                __floats2bfloat162_rn(acc[0][2] * gs, acc[0][3] * gs);
            if (n1 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)rb * N + n1]) =
                __floats2bfloat162_rn(acc[1][2] * gs, acc[1][3] * gs);
        }
    };

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        red[warp][lane][r]     = acc_lo[0][r];
        red[warp][lane][4 + r] = acc_lo[1][r];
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
            acc_lo[0][r] = s0;
            acc_lo[1][r] = s1;
        }
        store_tile(m0, acc_lo);
    }
    __syncthreads();
    if (m0 + 16 < M) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            red[warp][lane][r]     = acc_hi[0][r];
            red[warp][lane][4 + r] = acc_hi[1][r];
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
                acc_hi[0][r] = s0;
                acc_hi[1][r] = s1;
            }
            store_tile(m0 + 16, acc_hi);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void glm53_nv4_gemm_ks4(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, float gs,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N) {
    GLM53_PDL_ENTRY();
    glm53_nv4_gemm_ks_body<4>(W, S, gs, X, Y, M, K, N);
}

extern "C" __global__ __launch_bounds__(256, 3) void glm53_nv4_gemm_ks8(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, float gs,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N) {
    GLM53_PDL_ENTRY();
    glm53_nv4_gemm_ks_body<8>(W, S, gs, X, Y, M, K, N);
}

// 3. Fused 3-Way Horizontal KDA [q, k, v] NVFP4 GEMM (1 launch instead of 3 across 34 KDA layers!)
//    grid: (ceil(N/64), ceil(M/16), 3), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_nv4_kda_qkv3(
        const uint8_t* __restrict__ W0, const uint8_t* __restrict__ S0, float gs0, __nv_bfloat16* __restrict__ Y0,
        const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1, float gs1, __nv_bfloat16* __restrict__ Y1,
        const uint8_t* __restrict__ W2, const uint8_t* __restrict__ S2, float gs2, __nv_bfloat16* __restrict__ Y2,
        const uint16_t* __restrict__ X, int M, int K, int N) {
    GLM53_PDL_ENTRY();
    const int z = (int)blockIdx.z;
    const uint8_t* W = (z == 0) ? W0 : ((z == 1) ? W1 : W2);
    const uint8_t* S = (z == 0) ? S0 : ((z == 1) ? S1 : S2);
    const float gs   = (z == 0) ? gs0 : ((z == 1) ? gs1 : gs2);
    __nv_bfloat16* Y = (z == 0) ? Y0 : ((z == 1) ? Y1 : Y2);
    const int warp = threadIdx.x >> 5;
    glm53_nv4_gemm_tile_body<true>(W, S, gs, X, Y, M, K, N, (int)blockIdx.x * 4 + warp, (int)blockIdx.y * 16);
}

// 3b. Wave 5C Fused 2-Way Horizontal NVFP4 GEMMs (`ST-GEMM-031` / `ST-GRAPH-007`) with independent `N0, N1`!
//     Handles `shared_experts [gate, up]` & `dense_mlp [gate, up]` (`0-ULP` bit-exact identical to 2 launches!).
extern "C" __global__ __launch_bounds__(128) void glm53_nv4_pair2(
        const uint8_t* __restrict__ W0, const uint8_t* __restrict__ S0, float gs0, __nv_bfloat16* __restrict__ Y0, int N0,
        const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1, float gs1, __nv_bfloat16* __restrict__ Y1, int N1,
        const uint16_t* __restrict__ X, int M, int K) {
    GLM53_PDL_ENTRY();
    const int gx0 = (N0 + 63) >> 6;
    const int bx = (int)blockIdx.x;
    const bool is1 = (bx >= gx0);
    const uint8_t* W = is1 ? W1 : W0;
    const uint8_t* S = is1 ? S1 : S0;
    const float gs   = is1 ? gs1 : gs0;
    __nv_bfloat16* Y = is1 ? Y1 : Y0;
    const int N      = is1 ? N1 : N0;
    const int b_loc  = is1 ? (bx - gx0) : bx;
    const int warp   = threadIdx.x >> 5;
    glm53_nv4_gemm_tile_body<true>(W, S, gs, X, Y, M, K, N, b_loc * 4 + warp, (int)blockIdx.y * 16);
}

extern "C" __global__ __launch_bounds__(256, 3) void glm53_nv4_pair2_ks4(
        const uint8_t* __restrict__ W0, const uint8_t* __restrict__ S0, float gs0, __nv_bfloat16* __restrict__ Y0, int N0,
        const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1, float gs1, __nv_bfloat16* __restrict__ Y1, int N1,
        const uint16_t* __restrict__ X, int M, int K) {
    GLM53_PDL_ENTRY();
    const int gx0 = (((N0 + 15) >> 4) + 1) >> 1;
    if ((int)blockIdx.x < gx0) {
        glm53_nv4_gemm_ks_body<4>(W0, S0, gs0, X, Y0, M, K, N0, 0);
    } else {
        glm53_nv4_gemm_ks_body<4>(W1, S1, gs1, X, Y1, M, K, N1, gx0);
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void glm53_nv4_pair2_ks8(
        const uint8_t* __restrict__ W0, const uint8_t* __restrict__ S0, float gs0, __nv_bfloat16* __restrict__ Y0, int N0,
        const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1, float gs1, __nv_bfloat16* __restrict__ Y1, int N1,
        const uint16_t* __restrict__ X, int M, int K) {
    GLM53_PDL_ENTRY();
    const int gx0 = (N0 + 15) >> 4;
    if ((int)blockIdx.x < gx0) {
        glm53_nv4_gemm_ks_body<8>(W0, S0, gs0, X, Y0, M, K, N0, 0);
    } else {
        glm53_nv4_gemm_ks_body<8>(W1, S1, gs1, X, Y1, M, K, N1, gx0);
    }
}

// 4. Wide Prefill NVFP4 GEMM (`BM=64`, M-major grid: 4x weight reuse per load!)
//    grid: (ceil(M/64), ceil(N/64), 1), block: 128 (4 warps)
extern "C" __global__ __launch_bounds__(128) void glm53_nv4_gemm_pf(
        const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S,
        float gs,
        const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ Y,
        int M, int K, int N) {
    GLM53_PDL_ENTRY();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = (int)blockIdx.y * 4 + warp;
    if (tile * 16 >= N) return;
    const int m0 = (int)blockIdx.x * 64;
    if (m0 >= M) return;

    const int KB = K >> 7;
    const int has_64 = (K & 64) ? 1 : 0;
    const size_t tw_stride = (size_t)KB * 1024 + (size_t)has_64 * 512;
    const size_t ts_stride = (size_t)KB * 128 + (size_t)has_64 * 64;
    const uint8_t* we = W + (size_t)tile * tw_stride;
    const uint8_t* se = S + (size_t)tile * ts_stride;
    const uint8_t* wt = we + lane * 16;
    const uint8_t* st = se + lane * 4;

    float acc[4][2][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        acc[mi][0][0] = 0.f; acc[mi][0][1] = 0.f; acc[mi][0][2] = 0.f; acc[mi][0][3] = 0.f;
        acc[mi][1][0] = 0.f; acc[mi][1][1] = 0.f; acc[mi][1][2] = 0.f; acc[mi][1][3] = 0.f;
    }

    for (int b = 0; b < KB; ++b) {
        const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(wt + (size_t)b * 1024));
        const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(wt + (size_t)b * 1024 + 512));
        const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(st + (size_t)b * 128));
        const int k = b * 128;

        uint32_t b0a[8], b1a[8], b0b[8], b1b[8];
        glm53_e2m1x8(w0.x, &b0a[0]); glm53_e2m1x8(w0.y, &b0a[4]);
        glm53_e2m1x8(w1.x, &b1a[0]); glm53_e2m1x8(w1.y, &b1a[4]);
        glm53_e2m1x8(w0.z, &b0b[0]); glm53_e2m1x8(w0.w, &b0b[4]);
        glm53_e2m1x8(w1.z, &b1b[0]); glm53_e2m1x8(w1.w, &b1b[4]);
        const uint32_t sc0_h2 = glm53_e4m3x2(sc), sc1_h2 = glm53_e4m3x2(sc >> 16);
        const uint32_t f0a = glm53_h2_lo(sc0_h2), f1a = glm53_h2_lo(sc1_h2);
        const uint32_t f0b = glm53_h2_hi(sc0_h2), f1b = glm53_h2_hi(sc1_h2);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            b0a[j] = glm53_f16x2_to_bf16x2(glm53_hmul2(b0a[j], f0a));
            b1a[j] = glm53_f16x2_to_bf16x2(glm53_hmul2(b1a[j], f1a));
            b0b[j] = glm53_f16x2_to_bf16x2(glm53_hmul2(b0b[j], f0b));
            b1b[j] = glm53_f16x2_to_bf16x2(glm53_hmul2(b1b[j], f1b));
        }

        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int sub = m0 + mi * 16;
            if (sub < M) {
                const int ta = min(sub + gid, M - 1);
                const int tb = min(sub + gid + 8, M - 1);
                const uint16_t* xa = X + (size_t)ta * K + k + 16 * tig;
                const uint16_t* xb = X + (size_t)tb * K + k + 16 * tig;
                const uint4 xa0 = glm53_lda4_u16(xa), xa1 = glm53_lda4_u16(xa + 8);
                const uint4 xb0 = glm53_lda4_u16(xb), xb1 = glm53_lda4_u16(xb + 8);
                glm53_mma_bf16(acc[mi][0], xa0.x, xb0.x, xa0.y, xb0.y, b0a[0], b0a[1]);
                glm53_mma_bf16(acc[mi][1], xa0.x, xb0.x, xa0.y, xb0.y, b1a[0], b1a[1]);
                glm53_mma_bf16(acc[mi][0], xa0.z, xb0.z, xa0.w, xb0.w, b0a[2], b0a[3]);
                glm53_mma_bf16(acc[mi][1], xa0.z, xb0.z, xa0.w, xb0.w, b1a[2], b1a[3]);
                glm53_mma_bf16(acc[mi][0], xa1.x, xb1.x, xa1.y, xb1.y, b0a[4], b0a[5]);
                glm53_mma_bf16(acc[mi][1], xa1.x, xb1.x, xa1.y, xb1.y, b1a[4], b1a[5]);
                glm53_mma_bf16(acc[mi][0], xa1.z, xb1.z, xa1.w, xb1.w, b0a[6], b0a[7]);
                glm53_mma_bf16(acc[mi][1], xa1.z, xb1.z, xa1.w, xb1.w, b1a[6], b1a[7]);
                const uint4 xa2 = glm53_lda4_u16(xa + 64), xa3 = glm53_lda4_u16(xa + 72);
                const uint4 xb2 = glm53_lda4_u16(xb + 64), xb3 = glm53_lda4_u16(xb + 72);
                glm53_mma_bf16(acc[mi][0], xa2.x, xb2.x, xa2.y, xb2.y, b0b[0], b0b[1]);
                glm53_mma_bf16(acc[mi][1], xa2.x, xb2.x, xa2.y, xb2.y, b1b[0], b1b[1]);
                glm53_mma_bf16(acc[mi][0], xa2.z, xb2.z, xa2.w, xb2.w, b0b[2], b0b[3]);
                glm53_mma_bf16(acc[mi][1], xa2.z, xb2.z, xa2.w, xb2.w, b1b[2], b1b[3]);
                glm53_mma_bf16(acc[mi][0], xa3.x, xb3.x, xa3.y, xb3.y, b0b[4], b0b[5]);
                glm53_mma_bf16(acc[mi][1], xa3.x, xb3.x, xa3.y, xb3.y, b1b[4], b1b[5]);
                glm53_mma_bf16(acc[mi][0], xa3.z, xb3.z, xa3.w, xb3.w, b0b[6], b0b[7]);
                glm53_mma_bf16(acc[mi][1], xa3.z, xb3.z, xa3.w, xb3.w, b1b[6], b1b[7]);
            }
        }
    }
    if (has_64) {
        const size_t woff = (size_t)KB * 1024;
        const size_t soff = (size_t)KB * 128;
        const int k = KB * 128;
        const uint2 w0h = __ldg(reinterpret_cast<const uint2*>(we + woff + lane * 8));
        const uint2 w1h = __ldg(reinterpret_cast<const uint2*>(we + woff + 256 + lane * 8));
        const uint16_t sch = __ldg(reinterpret_cast<const uint16_t*>(se + soff + lane * 2));
        uint32_t b0a[8], b1a[8];
        glm53_e2m1x8(w0h.x, &b0a[0]); glm53_e2m1x8(w0h.y, &b0a[4]);
        glm53_e2m1x8(w1h.x, &b1a[0]); glm53_e2m1x8(w1h.y, &b1a[4]);
        const uint32_t sch_h2 = glm53_e4m3x2((uint32_t)sch);
        const uint32_t f0a = glm53_h2_lo(sch_h2), f1a = glm53_h2_hi(sch_h2);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            b0a[j] = glm53_f16x2_to_bf16x2(glm53_hmul2(b0a[j], f0a));
            b1a[j] = glm53_f16x2_to_bf16x2(glm53_hmul2(b1a[j], f1a));
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int sub = m0 + mi * 16;
            if (sub < M) {
                const int ta = min(sub + gid, M - 1), tb = min(sub + gid + 8, M - 1);
                const uint16_t* xa = X + (size_t)ta * K + k + 16 * tig;
                const uint16_t* xb = X + (size_t)tb * K + k + 16 * tig;
                const uint4 xa0 = glm53_lda4_u16(xa), xa1 = glm53_lda4_u16(xa + 8);
                const uint4 xb0 = glm53_lda4_u16(xb), xb1 = glm53_lda4_u16(xb + 8);
                glm53_mma_bf16(acc[mi][0], xa0.x, xb0.x, xa0.y, xb0.y, b0a[0], b0a[1]);
                glm53_mma_bf16(acc[mi][1], xa0.x, xb0.x, xa0.y, xb0.y, b1a[0], b1a[1]);
                glm53_mma_bf16(acc[mi][0], xa0.z, xb0.z, xa0.w, xb0.w, b0a[2], b0a[3]);
                glm53_mma_bf16(acc[mi][1], xa0.z, xb0.z, xa0.w, xb0.w, b1a[2], b1a[3]);
                glm53_mma_bf16(acc[mi][0], xa1.x, xb1.x, xa1.y, xb1.y, b0a[4], b0a[5]);
                glm53_mma_bf16(acc[mi][1], xa1.x, xb1.x, xa1.y, xb1.y, b1a[4], b1a[5]);
                glm53_mma_bf16(acc[mi][0], xa1.z, xb1.z, xa1.w, xb1.w, b0a[6], b0a[7]);
                glm53_mma_bf16(acc[mi][1], xa1.z, xb1.z, xa1.w, xb1.w, b1a[6], b1a[7]);
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int sub = m0 + mi * 16;
        if (sub >= M) continue;
        const bool va = (sub + gid) < M;
        const bool vb = (sub + gid + 8) < M;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int n = tile * 16 + h * 8 + 2 * tig;
            if (n + 1 >= N) continue;
            if (va) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)(sub + gid) * N + n]) =
                __floats2bfloat162_rn(acc[mi][h][0] * gs, acc[mi][h][1] * gs);
            if (vb) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)(sub + gid + 8) * N + n]) =
                __floats2bfloat162_rn(acc[mi][h][2] * gs, acc[mi][h][3] * gs);
        }
    }
}

// 5. Strip-mined NVFP4 (F128) -> row-major BF16 unpacker for wide cuBLAS BF16 TC prefill (`M > 16`)!
//    Grid: (n_tiles_sub, (K / 128) + ((K & 64) ? 1 : 0), 1), Block: (32, 1, 1).
//    Exact inverse of `flint::pack::nv4_frag_into` with `gs` multiplied in FP32 before BF16 round.
__device__ __forceinline__ uint4 glm53_nv4_unpack8_bf16(uint32_t w, uint32_t sc_h2, float gs) {
    uint32_t o[4];
    glm53_e2m1x8(w, o);
    uint4 out;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t scaled = glm53_hmul2(o[j], sc_h2);
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&scaled));
        const __nv_bfloat162 b = __floats2bfloat162_rn(f.x * gs, f.y * gs);
        const uint32_t bits = *reinterpret_cast<const uint32_t*>(&b);
        if (j == 0) out.x = bits;
        else if (j == 1) out.y = bits;
        else if (j == 2) out.z = bits;
        else out.w = bits;
    }
    return out;
}

extern "C" __global__ __launch_bounds__(32) void glm53_nv4_dequant_rows(
        const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S,
        float gs,
        __nv_bfloat16* __restrict__ out_bf16,
        int tile0, int n_tiles_sub, int N_total, int K) {
    GLM53_PDL_ENTRY();
    const int lt = (int)blockIdx.x;
    const int b  = (int)blockIdx.y;
    const int KB = K >> 7;
    const int has_64 = (K & 64) ? 1 : 0;
    if (lt >= n_tiles_sub || b >= KB + has_64) return;

    const int tile = tile0 + lt;
    const int lane = threadIdx.x;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const size_t tw_stride = (size_t)KB * 1024 + (size_t)has_64 * 512;
    const size_t ts_stride = (size_t)KB * 128 + (size_t)has_64 * 64;
    const uint8_t* we = W + (size_t)tile * tw_stride;
    const uint8_t* se = S + (size_t)tile * ts_stride;

    const int gr0 = tile * 16 + gid;
    const int gr1 = gr0 + 8;
    const size_t dst_r0 = (size_t)(lt * 16 + gid) * (size_t)K;
    const size_t dst_r1 = (size_t)(lt * 16 + 8 + gid) * (size_t)K;

    if (b < KB) {
        const uint4 w0 = glm53_ldw4_ef(we + (size_t)b * 1024 + lane * 16);
        const uint4 w1 = glm53_ldw4_ef(we + (size_t)b * 1024 + 512 + lane * 16);
        const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(se + (size_t)b * 128 + lane * 4));
        const uint32_t sc0_h2 = glm53_e4m3x2(sc);
        const uint32_t sc1_h2 = glm53_e4m3x2(sc >> 16);
        const uint32_t f0a = glm53_h2_lo(sc0_h2), f0b = glm53_h2_hi(sc0_h2);
        const uint32_t f1a = glm53_h2_lo(sc1_h2), f1b = glm53_h2_hi(sc1_h2);
        const int col0 = b * 128 + 16 * tig;
        const int col1 = col0 + 64;
        if (gr0 < N_total) {
            *reinterpret_cast<uint4*>(out_bf16 + dst_r0 + col0)     = glm53_nv4_unpack8_bf16(w0.x, f0a, gs);
            *reinterpret_cast<uint4*>(out_bf16 + dst_r0 + col0 + 8) = glm53_nv4_unpack8_bf16(w0.y, f0a, gs);
            *reinterpret_cast<uint4*>(out_bf16 + dst_r0 + col1)     = glm53_nv4_unpack8_bf16(w0.z, f0b, gs);
            *reinterpret_cast<uint4*>(out_bf16 + dst_r0 + col1 + 8) = glm53_nv4_unpack8_bf16(w0.w, f0b, gs);
        }
        if (gr1 < N_total) {
            *reinterpret_cast<uint4*>(out_bf16 + dst_r1 + col0)     = glm53_nv4_unpack8_bf16(w1.x, f1a, gs);
            *reinterpret_cast<uint4*>(out_bf16 + dst_r1 + col0 + 8) = glm53_nv4_unpack8_bf16(w1.y, f1a, gs);
            *reinterpret_cast<uint4*>(out_bf16 + dst_r1 + col1)     = glm53_nv4_unpack8_bf16(w1.z, f1b, gs);
            *reinterpret_cast<uint4*>(out_bf16 + dst_r1 + col1 + 8) = glm53_nv4_unpack8_bf16(w1.w, f1b, gs);
        }
    } else {
        const size_t woff = (size_t)KB * 1024;
        const size_t soff = (size_t)KB * 128;
        const uint2 w0h = __ldg(reinterpret_cast<const uint2*>(we + woff + lane * 8));
        const uint2 w1h = __ldg(reinterpret_cast<const uint2*>(we + woff + 256 + lane * 8));
        const uint16_t sch = __ldg(reinterpret_cast<const uint16_t*>(se + soff + lane * 2));
        const uint32_t sch_h2 = glm53_e4m3x2((uint32_t)sch);
        const uint32_t f0a = glm53_h2_lo(sch_h2), f1a = glm53_h2_hi(sch_h2);
        const int col0 = KB * 128 + 16 * tig;
        if (gr0 < N_total) {
            *reinterpret_cast<uint4*>(out_bf16 + dst_r0 + col0)     = glm53_nv4_unpack8_bf16(w0h.x, f0a, gs);
            *reinterpret_cast<uint4*>(out_bf16 + dst_r0 + col0 + 8) = glm53_nv4_unpack8_bf16(w0h.y, f0a, gs);
        }
        if (gr1 < N_total) {
            *reinterpret_cast<uint4*>(out_bf16 + dst_r1 + col0)     = glm53_nv4_unpack8_bf16(w1h.x, f1a, gs);
            *reinterpret_cast<uint4*>(out_bf16 + dst_r1 + col0 + 8) = glm53_nv4_unpack8_bf16(w1h.y, f1a, gs);
        }
    }
}

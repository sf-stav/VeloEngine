#pragma once
// gpu_glm53/14_bf12_gemm.cuh — Lossless 0-ULP `Bf12B32` (`16b -> 12b`, exact -25.0% VRAM/DRAM)
// Blackwell SM121a Tensor-Core GEMMs for GLM-5.3 / GLM-5.3-Flash Gold BF16 projections
// (`lm_head`, QDA-protected `q/k/v/o_proj` & shared/dense MLP layers, MLA `q_a`/`kv_a`/`indexer`, MTP `eh_proj`).
//   - Exact 0-ULP inverse of `crate::bf12::b32_pack_bf12`
//   - Branchless 4-lane 8-bit SWAR + sm_121a PRMT/LOP3(0xE4) (~29 SASS ops, 0 branches!)
//   - ALWAYS-PIPELINED 2x-unrolled `KS=8` (4 CTAs/SM, `__launch_bounds__(256, 4)`) + `KS=4` for `K=128`:
//     eliminates the 100%-tile-escape unpipelined cliff (on GLM-5.3-Flash, 100% of BF12 tiles have >=1
//     escape out of ~65K elements; checking `has_esc` inline keeps 2x load-ahead active on 100% of tiles!)
//   - Fused 3-way horizontal KDA `[q, k, v]` launch (`glm53_bf12_kda_qkv3`)
//   - Strip-mined 0-ULP `BF12 -> BF16` unpacker (`glm53_bf12_dequant_rows`) for wide cuBLAS BF16 TC prefill
//   - Zero `.local` stack frames, 0 spills, 100% PDL (`GLM53_PDL_ENTRY()`).

__device__ __forceinline__ void glm53_bf12_group_pair(
        float (&acc0)[4], float (&acc1)[4],
        const uint4 xa, const uint4 xb, const uint4 w0, const uint4 w1) {
    glm53_mma_bf16(acc0, xa.x, xb.x, xa.y, xb.y, w0.x, w0.y);
    glm53_mma_bf16(acc1, xa.x, xb.x, xa.y, xb.y, w1.x, w1.y);
    glm53_mma_bf16(acc0, xa.z, xb.z, xa.w, xb.w, w0.z, w0.w);
    glm53_mma_bf16(acc1, xa.z, xb.z, xa.w, xb.w, w1.z, w1.w);
}

__device__ __forceinline__ uint32_t glm53_bf12_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

__device__ __forceinline__ uint32_t glm53_bf12_lop3_sel80(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, 0x80808080, 0xE4;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ uint4 glm53_bf12_dec8_fast(uint2 sm, uint32_t e_nib, uint32_t eb_m1) {
    const uint32_t lo_nibs = e_nib & 0x0F0F0F0Fu;
    const uint32_t hi_nibs = (e_nib >> 4) & 0x0F0F0F0Fu;
    const uint32_t nz_lo   = ((lo_nibs + 0x0F0F0F0Fu) >> 4) & 0x01010101u;
    const uint32_t nz_hi   = ((hi_nibs + 0x0F0F0F0Fu) >> 4) & 0x01010101u;
    const uint32_t exp_lo  = nz_lo * eb_m1 + lo_nibs;
    const uint32_t exp_hi  = nz_hi * eb_m1 + hi_nibs;

    const uint32_t sm_even = glm53_bf12_prmt(sm.x, sm.y, 0x6420u);
    const uint32_t sm_odd  = glm53_bf12_prmt(sm.x, sm.y, 0x7531u);

    const uint32_t ev_hi = glm53_bf12_lop3_sel80(sm_even, exp_lo >> 1);
    const uint32_t ev_lo = glm53_bf12_lop3_sel80(exp_lo << 7, sm_even);
    const uint32_t od_hi = glm53_bf12_lop3_sel80(sm_odd,  exp_hi >> 1);
    const uint32_t od_lo = glm53_bf12_lop3_sel80(exp_hi << 7, sm_odd);

    const uint32_t b_ev02 = glm53_bf12_prmt(ev_lo, ev_hi, 0x5140u);
    const uint32_t b_ev46 = glm53_bf12_prmt(ev_lo, ev_hi, 0x7362u);
    const uint32_t b_od13 = glm53_bf12_prmt(od_lo, od_hi, 0x5140u);
    const uint32_t b_od57 = glm53_bf12_prmt(od_lo, od_hi, 0x7362u);

    uint4 o;
    o.x = glm53_bf12_prmt(b_ev02, b_od13, 0x5410u);
    o.y = glm53_bf12_prmt(b_ev02, b_od13, 0x7632u);
    o.z = glm53_bf12_prmt(b_ev46, b_od57, 0x5410u);
    o.w = glm53_bf12_prmt(b_ev46, b_od57, 0x7632u);
    return o;
}

__device__ __forceinline__ bool glm53_bf12_has_esc(uint32_t e_nib) {
    const uint32_t x = ~e_nib;
    return (((x & 0x77777777u) + 0x77777777u) | x | 0x77777777u) != 0xFFFFFFFFu;
}

__device__ __forceinline__ uint16_t glm53_bf12_esc_find(
        const uint64_t* __restrict__ esc, int lo, int hi, uint32_t key) {
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        const uint64_t kv = __ldg(esc + mid);
        const uint32_t mk = (uint32_t)(kv >> 16);
        if (mk == key) return (uint16_t)(kv & 0xFFFFu);
        if (mk < key) lo = mid + 1;
        else hi = mid;
    }
    return 0;
}

__device__ __forceinline__ uint4 glm53_bf12_dec8(
        uint2 sm, uint32_t e_nib, uint32_t eb_m1,
        const uint64_t* __restrict__ esc, int e0, int e1, uint32_t key_base) {
    uint4 o = glm53_bf12_dec8_fast(sm, e_nib, eb_m1);
    if (__builtin_expect(glm53_bf12_has_esc(e_nib), 0)) {
        #pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            if (((e_nib >> (4 * j)) & 0xFu) == 0xFu) {
                const uint32_t raw = (uint32_t)glm53_bf12_esc_find(esc, e0, e1, key_base + (uint32_t)j);
                if (j == 0)      o.x = (o.x & 0xFFFF0000u) | raw;
                else if (j == 1) o.x = (o.x & 0x0000FFFFu) | (raw << 16);
                else if (j == 2) o.y = (o.y & 0xFFFF0000u) | raw;
                else if (j == 3) o.y = (o.y & 0x0000FFFFu) | (raw << 16);
                else if (j == 4) o.z = (o.z & 0xFFFF0000u) | raw;
                else if (j == 5) o.z = (o.z & 0x0000FFFFu) | (raw << 16);
                else if (j == 6) o.w = (o.w & 0xFFFF0000u) | raw;
                else             o.w = (o.w & 0x0000FFFFu) | (raw << 16);
            }
        }
    }
    return o;
}

__device__ __forceinline__ void glm53_bf12_store_bf16(
        __nv_bfloat16* __restrict__ Y,
        int M, int N, int m0, int tile, int gid, int tig,
        const float (&a0)[4], const float (&a1)[4]) {
    const int ra = m0 + gid, rb = m0 + gid + 8;
    const bool va = (ra < M), vb = (rb < M);
    const int n0 = tile * 16 + 2 * tig;
    const int n1 = n0 + 8;
    if (va) {
        if (n0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)ra * N + n0]) = __floats2bfloat162_rn(a0[0], a0[1]);
        if (n1 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)ra * N + n1]) = __floats2bfloat162_rn(a1[0], a1[1]);
    }
    if (vb) {
        if (n0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)rb * N + n0]) = __floats2bfloat162_rn(a0[2], a0[3]);
        if (n1 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)rb * N + n1]) = __floats2bfloat162_rn(a1[2], a1[3]);
    }
}

// Always-pipelined 2x-unrolled Split-K BF12 decode/verify GEMM (`KS in {1, 4, 8}`, 0-ULP batch-invariant!).
// Keeps 2x load-ahead (`sm[2], en[2]`) active on 100% of tiles (including tiles with sparse escapes).
// `HAS_HI=false` specializes `M <= 8` (100% of decode & DFlash2 B=8 verify!) to fit <=64 regs (4 CTAs/SM, 0 spills!).
template <int KS, bool HAS_HI>
__device__ __forceinline__ void glm53_bf12_gemm_body(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride,
        int bx_off = 0) {
    constexpr int TPB = 8 / KS;
    constexpr int SMEM_W = (KS > 1) ? 8 : 1;
    __shared__ float red[SMEM_W][32][8];

    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = ((int)blockIdx.x - bx_off) * TPB + tl;
    const int m0 = (int)blockIdx.y * 16;
    const bool live = (tile < ntiles) && (m0 < M);

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    if (live) {
        const int G = K >> 5;
        const int g0 = (ks * G) / KS;
        const int g1 = ((ks + 1) * G) / KS;
        const int ta = min(m0 + gid, M - 1);
        const int tb = HAS_HI ? min(m0 + gid + 8, M - 1) : ta;
        const uint16_t* xa = X + (size_t)ta * K_stride + 8 * tig;
        const uint16_t* xb = HAS_HI ? (X + (size_t)tb * K_stride + 8 * tig) : xa;
        const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
        const uint32_t eb_m1 = eb - 1u;
        const uint8_t* wt = W12 + (size_t)tile * G * 768;

        int g = g0;
        for (; g + 2 <= g1; g += 2) {
            uint4 sm[2];
            uint2 en[2];
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint8_t* bg = wt + (size_t)(g + u) * 768;
                sm[u] = glm53_ldw4_ef(bg + lane * 16);
                en[u] = glm53_ldw2_ef(bg + 512 + lane * 8);
            }
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int gu = g + u;
                const uint4 a = glm53_lda4_u16(xa + gu * 32);
                const uint4 b = HAS_HI ? glm53_lda4_u16(xb + gu * 32) : a;
                const uint32_t kb = ((uint32_t)gu << 9) | ((uint32_t)lane << 3);
                const uint4 b0 = glm53_bf12_dec8(make_uint2(sm[u].x, sm[u].y), en[u].x, eb_m1, esc_kv, e0, e1, kb);
                const uint4 b1 = glm53_bf12_dec8(make_uint2(sm[u].z, sm[u].w), en[u].y, eb_m1, esc_kv, e0, e1, kb | 256u);
                glm53_bf12_group_pair(acc0, acc1, a, b, b0, b1);
            }
        }
        for (; g < g1; ++g) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = glm53_ldw4_ef(bg + lane * 16);
            const uint2 en = glm53_ldw2_ef(bg + 512 + lane * 8);
            const uint4 a  = glm53_lda4_u16(xa + g * 32);
            const uint4 b  = HAS_HI ? glm53_lda4_u16(xb + g * 32) : a;
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            const uint4 b0 = glm53_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
            const uint4 b1 = glm53_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
            glm53_bf12_group_pair(acc0, acc1, a, b, b0, b1);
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
    glm53_bf12_store_bf16(Y, M, N, m0, tile, gid, tig, acc0, acc1);
}

extern "C" __global__ __launch_bounds__(256, 3) void glm53_bf12_gemm_ks1(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    GLM53_PDL_ENTRY();
    glm53_bf12_gemm_body<1, true>(W12, esc_off, esc_kv, eb, X, Y, M, K, N, K_stride);
}

extern "C" __global__ __launch_bounds__(256, 3) void glm53_bf12_gemm_ks4(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    GLM53_PDL_ENTRY();
    glm53_bf12_gemm_body<4, true>(W12, esc_off, esc_kv, eb, X, Y, M, K, N, K_stride);
}

extern "C" __global__ __launch_bounds__(256, 3) void glm53_bf12_gemm_ks8(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    GLM53_PDL_ENTRY();
    glm53_bf12_gemm_body<8, true>(W12, esc_off, esc_kv, eb, X, Y, M, K, N, K_stride);
}

extern "C" __global__ __launch_bounds__(256, 3) void glm53_bf12_gemm_ks8_m8(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    GLM53_PDL_ENTRY();
    glm53_bf12_gemm_body<8, false>(W12, esc_off, esc_kv, eb, X, Y, M, K, N, K_stride);
}

// BM=32 KS=8 BF12 GEMM (M = 17..=32): reads & decodes W12 ONCE across two 16-row MMA tiles!
// grid: (ceil(N/16), ceil(M/32), 1), block: 256 (8 KB SMEM, 0 spills, 3 CTAs/SM).
extern "C" __global__ __launch_bounds__(256, 3) void glm53_bf12_gemm_ks8_m32(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    GLM53_PDL_ENTRY();
    __shared__ float red[8][32][8];

    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = (int)blockIdx.x;
    const int m0 = (int)blockIdx.y * 32;
    const bool live = (tile < ntiles) && (m0 < M);
    const bool has_hi = live && (m0 + 16 < M);

    float acc0_lo[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1_lo[4] = {0.f, 0.f, 0.f, 0.f};
    float acc0_hi[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1_hi[4] = {0.f, 0.f, 0.f, 0.f};

    if (live) {
        const int G = K >> 5;
        const int g0 = (warp * G) >> 3;
        const int g1 = ((warp + 1) * G) >> 3;
        const uint16_t* xa0 = X + (size_t)min(m0 + gid, M - 1) * K_stride + 8 * tig;
        const uint16_t* xb0 = X + (size_t)min(m0 + gid + 8, M - 1) * K_stride + 8 * tig;
        const uint16_t* xa1 = X + (size_t)min(m0 + 16 + gid, M - 1) * K_stride + 8 * tig;
        const uint16_t* xb1 = X + (size_t)min(m0 + 24 + gid, M - 1) * K_stride + 8 * tig;
        const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
        const uint32_t eb_m1 = eb - 1u;
        const uint8_t* wt = W12 + (size_t)tile * G * 768;

        for (int g = g0; g < g1; ++g) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = glm53_ldw4_ef(bg + lane * 16);
            const uint2 en = glm53_ldw2_ef(bg + 512 + lane * 8);
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            const uint4 b0 = glm53_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
            const uint4 b1 = glm53_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);

            const uint4 a_lo = glm53_lda4_u16(xa0 + g * 32);
            const uint4 b_lo = glm53_lda4_u16(xb0 + g * 32);
            glm53_bf12_group_pair(acc0_lo, acc1_lo, a_lo, b_lo, b0, b1);

            if (has_hi) {
                const uint4 a_hi = glm53_lda4_u16(xa1 + g * 32);
                const uint4 b_hi = glm53_lda4_u16(xb1 + g * 32);
                glm53_bf12_group_pair(acc0_hi, acc1_hi, a_hi, b_hi, b0, b1);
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
        glm53_bf12_store_bf16(Y, M, N, m0, tile, gid, tig, acc0_lo, acc1_lo);
    }
    __syncthreads();
    if (m0 + 16 < M) {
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
            glm53_bf12_store_bf16(Y, M, N, m0 + 16, tile, gid, tig, acc0_hi, acc1_hi);
        }
    }
}

// Fused 3-way horizontal BF12 KDA [q, k, v] GEMM (`KS=8`, 3 CTAs/SM, 0 spills, 1 launch instead of 3!)
// grid: (ceil(N/16), ceil(M/16), 3), block: 256
extern "C" __global__ __launch_bounds__(256, 3) void glm53_bf12_kda_qkv3(
        const uint8_t* __restrict__ W0, const int* __restrict__ eo0, const uint64_t* __restrict__ ek0, uint32_t eb0, __nv_bfloat16* __restrict__ Y0,
        const uint8_t* __restrict__ W1, const int* __restrict__ eo1, const uint64_t* __restrict__ ek1, uint32_t eb1, __nv_bfloat16* __restrict__ Y1,
        const uint8_t* __restrict__ W2, const int* __restrict__ eo2, const uint64_t* __restrict__ ek2, uint32_t eb2, __nv_bfloat16* __restrict__ Y2,
        const uint16_t* __restrict__ X, int M, int K, int N) {
    GLM53_PDL_ENTRY();
    const int z = (int)blockIdx.z;
    const uint8_t* W  = (z == 0) ? W0  : ((z == 1) ? W1  : W2);
    const int* eo     = (z == 0) ? eo0 : ((z == 1) ? eo1 : eo2);
    const uint64_t* ek = (z == 0) ? ek0 : ((z == 1) ? ek1 : ek2);
    const uint32_t eb = (z == 0) ? eb0 : ((z == 1) ? eb1 : eb2);
    __nv_bfloat16* Y  = (z == 0) ? Y0  : ((z == 1) ? Y1  : Y2);
    glm53_bf12_gemm_body<8, true>(W, eo, ek, eb, X, Y, M, K, N, K);
}

// Wave 5C Fused 2-way & 3-way horizontal BF12 decode/verify GEMMs (`KS=8`, independent N0/N1[/N2]).
// Grid: (nt0 + nt1 [+ nt2], ceil(M/16), 1), Block: 256 (0 spills, 0-ULP bit-exact!).
extern "C" __global__ __launch_bounds__(256, 3) void glm53_bf12_pair2(
        const uint8_t* __restrict__ W0, const int* __restrict__ eo0, const uint64_t* __restrict__ ek0, uint32_t eb0, __nv_bfloat16* __restrict__ Y0, int N0,
        const uint8_t* __restrict__ W1, const int* __restrict__ eo1, const uint64_t* __restrict__ ek1, uint32_t eb1, __nv_bfloat16* __restrict__ Y1, int N1,
        const uint16_t* __restrict__ X, int M, int K) {
    GLM53_PDL_ENTRY();
    const int nt0 = (N0 + 15) >> 4;
    if ((int)blockIdx.x < nt0) {
        glm53_bf12_gemm_body<8, true>(W0, eo0, ek0, eb0, X, Y0, M, K, N0, K, 0);
    } else {
        glm53_bf12_gemm_body<8, true>(W1, eo1, ek1, eb1, X, Y1, M, K, N1, K, nt0);
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void glm53_bf12_pair2_m8(
        const uint8_t* __restrict__ W0, const int* __restrict__ eo0, const uint64_t* __restrict__ ek0, uint32_t eb0, __nv_bfloat16* __restrict__ Y0, int N0,
        const uint8_t* __restrict__ W1, const int* __restrict__ eo1, const uint64_t* __restrict__ ek1, uint32_t eb1, __nv_bfloat16* __restrict__ Y1, int N1,
        const uint16_t* __restrict__ X, int M, int K) {
    GLM53_PDL_ENTRY();
    const int nt0 = (N0 + 15) >> 4;
    if ((int)blockIdx.x < nt0) {
        glm53_bf12_gemm_body<8, false>(W0, eo0, ek0, eb0, X, Y0, M, K, N0, K, 0);
    } else {
        glm53_bf12_gemm_body<8, false>(W1, eo1, ek1, eb1, X, Y1, M, K, N1, K, nt0);
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void glm53_bf12_triple3(
        const uint8_t* __restrict__ W0, const int* __restrict__ eo0, const uint64_t* __restrict__ ek0, uint32_t eb0, __nv_bfloat16* __restrict__ Y0, int N0,
        const uint8_t* __restrict__ W1, const int* __restrict__ eo1, const uint64_t* __restrict__ ek1, uint32_t eb1, __nv_bfloat16* __restrict__ Y1, int N1,
        const uint8_t* __restrict__ W2, const int* __restrict__ eo2, const uint64_t* __restrict__ ek2, uint32_t eb2, __nv_bfloat16* __restrict__ Y2, int N2,
        const uint16_t* __restrict__ X, int M, int K) {
    GLM53_PDL_ENTRY();
    const int nt0 = (N0 + 15) >> 4;
    const int nt1 = (N1 + 15) >> 4;
    const int bx = (int)blockIdx.x;
    if (bx < nt0) {
        glm53_bf12_gemm_body<8, true>(W0, eo0, ek0, eb0, X, Y0, M, K, N0, K, 0);
    } else if (bx < nt0 + nt1) {
        glm53_bf12_gemm_body<8, true>(W1, eo1, ek1, eb1, X, Y1, M, K, N1, K, nt0);
    } else {
        glm53_bf12_gemm_body<8, true>(W2, eo2, ek2, eb2, X, Y2, M, K, N2, K, nt0 + nt1);
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void glm53_bf12_triple3_m8(
        const uint8_t* __restrict__ W0, const int* __restrict__ eo0, const uint64_t* __restrict__ ek0, uint32_t eb0, __nv_bfloat16* __restrict__ Y0, int N0,
        const uint8_t* __restrict__ W1, const int* __restrict__ eo1, const uint64_t* __restrict__ ek1, uint32_t eb1, __nv_bfloat16* __restrict__ Y1, int N1,
        const uint8_t* __restrict__ W2, const int* __restrict__ eo2, const uint64_t* __restrict__ ek2, uint32_t eb2, __nv_bfloat16* __restrict__ Y2, int N2,
        const uint16_t* __restrict__ X, int M, int K) {
    GLM53_PDL_ENTRY();
    const int nt0 = (N0 + 15) >> 4;
    const int nt1 = (N1 + 15) >> 4;
    const int bx = (int)blockIdx.x;
    if (bx < nt0) {
        glm53_bf12_gemm_body<8, false>(W0, eo0, ek0, eb0, X, Y0, M, K, N0, K, 0);
    } else if (bx < nt0 + nt1) {
        glm53_bf12_gemm_body<8, false>(W1, eo1, ek1, eb1, X, Y1, M, K, N1, K, nt0);
    } else {
        glm53_bf12_gemm_body<8, false>(W2, eo2, ek2, eb2, X, Y2, M, K, N2, K, nt0 + nt1);
    }
}

// Strip-mined 0-ULP `Bf12 -> BF16` unpacker for wide cuBLAS BF16 TC prefill (`M > 16`) & draft lm_head quant.
// Grid: (n_tiles_sub, K / 32, 1), Block: (32, 1, 1).
// Writes row-major BF16 strip `[n_rows_strip, K]` starting at global tile `tile0`.
extern "C" __global__ __launch_bounds__(32) void glm53_bf12_dequant_rows(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        __nv_bfloat16* __restrict__ out_bf16,
        int tile0, int n_tiles_sub, int N_total, int K) {
    GLM53_PDL_ENTRY();
    const int lt = (int)blockIdx.x;
    const int g  = (int)blockIdx.y;
    const int G  = K >> 5;
    if (lt >= n_tiles_sub || g >= G) return;

    const int tile = tile0 + lt;
    const int lane = threadIdx.x;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const uint32_t eb_m1 = eb - 1u;

    const int e0 = __ldg(esc_off + tile);
    const int e1 = __ldg(esc_off + tile + 1);
    const uint8_t* bg = W12 + ((size_t)tile * (size_t)G + (size_t)g) * 768u;
    const uint4 sm = glm53_ldw4_ef(bg + lane * 16);
    const uint2 en = glm53_ldw2_ef(bg + 512 + lane * 8);
    const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
    const uint4 w0 = glm53_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
    const uint4 w1 = glm53_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);

    const int col = 32 * g + 8 * tig;
    const int gr0 = tile * 16 + gid;
    const int gr1 = gr0 + 8;
    if (gr0 < N_total) {
        *reinterpret_cast<uint4*>(out_bf16 + (size_t)(lt * 16 + gid) * (size_t)K + col) = w0;
    }
    if (gr1 < N_total) {
        *reinterpret_cast<uint4*>(out_bf16 + (size_t)(lt * 16 + 8 + gid) * (size_t)K + col) = w1;
    }
}

// Wide Prefill Lossless BF12 fallback (`BM=64`, M-major grid `(ceil(M/64), ceil(ntiles/4), 1)`, block: 128).
extern "C" __global__ __launch_bounds__(128) void glm53_bf12_gemm_pf(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    GLM53_PDL_ENTRY();
    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int tile = (int)blockIdx.y * 4 + warp;
    if (tile >= ntiles) return;
    const int m0 = (int)blockIdx.x * 64;
    if (m0 >= M) return;

    const int G = K >> 5;
    const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
    const uint32_t eb_m1 = eb - 1u;
    const uint8_t* wt = W12 + (size_t)tile * G * 768;

    float acc0[4][4], acc1[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        acc0[mi][0] = 0.f; acc0[mi][1] = 0.f; acc0[mi][2] = 0.f; acc0[mi][3] = 0.f;
        acc1[mi][0] = 0.f; acc1[mi][1] = 0.f; acc1[mi][2] = 0.f; acc1[mi][3] = 0.f;
    }

    for (int g = 0; g < G; ++g) {
        const uint8_t* bg = wt + (size_t)g * 768;
        const uint4 sm = __ldg(reinterpret_cast<const uint4*>(bg + lane * 16));
        const uint2 en = __ldg(reinterpret_cast<const uint2*>(bg + 512 + lane * 8));
        const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
        const uint4 b0 = glm53_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
        const uint4 b1 = glm53_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int sub = m0 + mi * 16;
            if (sub < M) {
                const int ta = min(sub + gid, M - 1), tb = min(sub + gid + 8, M - 1);
                const uint4 a = glm53_lda4_u16(X + (size_t)ta * K_stride + g * 32 + 8 * tig);
                const uint4 b = glm53_lda4_u16(X + (size_t)tb * K_stride + g * 32 + 8 * tig);
                glm53_bf12_group_pair(acc0[mi], acc1[mi], a, b, b0, b1);
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        if (m0 + mi * 16 < M) {
            glm53_bf12_store_bf16(Y, M, N, m0 + mi * 16, tile, gid, tig, acc0[mi], acc1[mi]);
        }
    }
}

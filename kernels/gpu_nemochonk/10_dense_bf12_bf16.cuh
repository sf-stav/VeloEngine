#pragma once
// =============================================================================
// kernels/gpu_nemochonk/10_dense_bf12_bf16.cuh — Lossless 0-ULP Bf12B32,
// Fragment-Native Bf16B32 Tensor-Core GEMMs (with hoisted zero-escape K-loop,
// fused clamped_relu2 epilogue, and direct FP32 / FP32-add outputs for TP>1),
// plus Two-Stage NVFP4 Draft LM-Head + Exact BF12/BF16-B32 Shortlist Re-Rank.
// Zero `.local` stack frames, 100% PDL (`NC_PDL_ENTRY()`).
// =============================================================================

__device__ __forceinline__ void nc_bf12_group_pair(
        float (&acc0)[4], float (&acc1)[4],
        const uint4 xa, const uint4 xb, const uint4 w0, const uint4 w1) {
    nc_mma_bf16(acc0, xa.x, xb.x, xa.y, xb.y, w0.x, w0.y);
    nc_mma_bf16(acc1, xa.x, xb.x, xa.y, xb.y, w1.x, w1.y);
    nc_mma_bf16(acc0, xa.z, xb.z, xa.w, xb.w, w0.z, w0.w);
    nc_mma_bf16(acc1, xa.z, xb.z, xa.w, xb.w, w1.z, w1.w);
}

__device__ __forceinline__ uint32_t nc_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

__device__ __forceinline__ uint32_t nc_lop3_sel80(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, 0x80808080, 0xE4;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ uint4 nc_bf12_dec8_fast(uint2 sm, uint32_t e_nib, uint32_t eb_m1) {
    const uint32_t lo_nibs = e_nib & 0x0F0F0F0Fu;
    const uint32_t hi_nibs = (e_nib >> 4) & 0x0F0F0F0Fu;
    const uint32_t nz_lo   = ((lo_nibs + 0x0F0F0F0Fu) >> 4) & 0x01010101u;
    const uint32_t nz_hi   = ((hi_nibs + 0x0F0F0F0Fu) >> 4) & 0x01010101u;
    const uint32_t exp_lo  = nz_lo * eb_m1 + lo_nibs;
    const uint32_t exp_hi  = nz_hi * eb_m1 + hi_nibs;

    const uint32_t sm_even = nc_prmt(sm.x, sm.y, 0x6420u);
    const uint32_t sm_odd  = nc_prmt(sm.x, sm.y, 0x7531u);

    const uint32_t ev_hi = nc_lop3_sel80(sm_even, exp_lo >> 1);
    const uint32_t ev_lo = nc_lop3_sel80(exp_lo << 7, sm_even);
    const uint32_t od_hi = nc_lop3_sel80(sm_odd,  exp_hi >> 1);
    const uint32_t od_lo = nc_lop3_sel80(exp_hi << 7, sm_odd);

    const uint32_t b_ev02 = nc_prmt(ev_lo, ev_hi, 0x5140u);
    const uint32_t b_ev46 = nc_prmt(ev_lo, ev_hi, 0x7362u);
    const uint32_t b_od13 = nc_prmt(od_lo, od_hi, 0x5140u);
    const uint32_t b_od57 = nc_prmt(od_lo, od_hi, 0x7362u);

    uint4 o;
    o.x = nc_prmt(b_ev02, b_od13, 0x5410u);
    o.y = nc_prmt(b_ev02, b_od13, 0x7632u);
    o.z = nc_prmt(b_ev46, b_od57, 0x5410u);
    o.w = nc_prmt(b_ev46, b_od57, 0x7632u);
    return o;
}

__device__ __forceinline__ bool nc_bf12_has_esc(uint32_t e_nib) {
    const uint32_t x = ~e_nib;
    return (((x & 0x77777777u) + 0x77777777u) | x | 0x77777777u) != 0xFFFFFFFFu;
}

__device__ __forceinline__ uint16_t nc_bf12_esc_find(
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

__device__ __forceinline__ uint4 nc_bf12_dec8(
        uint2 sm, uint32_t e_nib, uint32_t eb_m1,
        const uint64_t* __restrict__ esc, int e0, int e1, uint32_t key_base) {
    uint4 o = nc_bf12_dec8_fast(sm, e_nib, eb_m1);
    if (__builtin_expect(nc_bf12_has_esc(e_nib), 0)) {
        #pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            if (((e_nib >> (4 * j)) & 0xFu) == 0xFu) {
                const uint32_t raw = (uint32_t)nc_bf12_esc_find(esc, e0, e1, key_base + (uint32_t)j);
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

// Unified dense output store epilogue:
//   OUT_MODE == 0: BF16 store
//   OUT_MODE == 1: FP32 store
//   OUT_MODE == 2: Fused clamped_relu2 -> BF16 store (`clamp_c`)
//   OUT_MODE == 3: FP32 add-inplace (`Y[idx] += acc`) for TP>1 folded `up_proj + shared_w2`
template <int OUT_MODE, bool HAS_HI>
__device__ __forceinline__ void nc_dense_store_pair(
        void* __restrict__ Y_raw, int M, int N, int m0, int gid, int n0,
        const float (&acc0)[4], const float (&acc1)[4], float clamp_c) {
    const int ra = m0 + gid, rb = m0 + gid + 8;
    const bool va = (ra < M), vb = HAS_HI && (rb < M);
    const int n1 = n0 + 8;
    if constexpr (OUT_MODE == 1) {
        float* Y = reinterpret_cast<float*>(Y_raw);
        if (va) {
            if (n0 < N) Y[(size_t)ra * N + n0] = acc0[0];
            if (n0 + 1 < N) Y[(size_t)ra * N + n0 + 1] = acc0[1];
            if (n1 < N) Y[(size_t)ra * N + n1] = acc1[0];
            if (n1 + 1 < N) Y[(size_t)ra * N + n1 + 1] = acc1[1];
        }
        if (vb) {
            if (n0 < N) Y[(size_t)rb * N + n0] = acc0[2];
            if (n0 + 1 < N) Y[(size_t)rb * N + n0 + 1] = acc0[3];
            if (n1 < N) Y[(size_t)rb * N + n1] = acc1[2];
            if (n1 + 1 < N) Y[(size_t)rb * N + n1 + 1] = acc1[3];
        }
    } else if constexpr (OUT_MODE == 3) {
        float* Y = reinterpret_cast<float*>(Y_raw);
        if (va) {
            if (n0 < N) Y[(size_t)ra * N + n0] = __fadd_rn(Y[(size_t)ra * N + n0], acc0[0]);
            if (n0 + 1 < N) Y[(size_t)ra * N + n0 + 1] = __fadd_rn(Y[(size_t)ra * N + n0 + 1], acc0[1]);
            if (n1 < N) Y[(size_t)ra * N + n1] = __fadd_rn(Y[(size_t)ra * N + n1], acc1[0]);
            if (n1 + 1 < N) Y[(size_t)ra * N + n1 + 1] = __fadd_rn(Y[(size_t)ra * N + n1 + 1], acc1[1]);
        }
        if (vb) {
            if (n0 < N) Y[(size_t)rb * N + n0] = __fadd_rn(Y[(size_t)rb * N + n0], acc0[2]);
            if (n0 + 1 < N) Y[(size_t)rb * N + n0 + 1] = __fadd_rn(Y[(size_t)rb * N + n0 + 1], acc0[3]);
            if (n1 < N) Y[(size_t)rb * N + n1] = __fadd_rn(Y[(size_t)rb * N + n1], acc1[2]);
            if (n1 + 1 < N) Y[(size_t)rb * N + n1 + 1] = __fadd_rn(Y[(size_t)rb * N + n1 + 1], acc1[3]);
        }
    } else if constexpr (OUT_MODE == 2) {
        __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_raw);
        if (va) {
            const float r0 = nc_clamped_relu2(nc_bf16_round(acc0[0]), clamp_c);
            const float r1 = nc_clamped_relu2(nc_bf16_round(acc0[1]), clamp_c);
            const float r2 = nc_clamped_relu2(nc_bf16_round(acc1[0]), clamp_c);
            const float r3 = nc_clamped_relu2(nc_bf16_round(acc1[1]), clamp_c);
            if (n0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)ra * N + n0]) = __floats2bfloat162_rn(r0, r1);
            else if (n0 < N) Y[(size_t)ra * N + n0] = __float2bfloat16_rn(r0);
            if (n1 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)ra * N + n1]) = __floats2bfloat162_rn(r2, r3);
            else if (n1 < N) Y[(size_t)ra * N + n1] = __float2bfloat16_rn(r2);
        }
        if (vb) {
            const float r0 = nc_clamped_relu2(nc_bf16_round(acc0[2]), clamp_c);
            const float r1 = nc_clamped_relu2(nc_bf16_round(acc0[3]), clamp_c);
            const float r2 = nc_clamped_relu2(nc_bf16_round(acc1[2]), clamp_c);
            const float r3 = nc_clamped_relu2(nc_bf16_round(acc1[3]), clamp_c);
            if (n0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)rb * N + n0]) = __floats2bfloat162_rn(r0, r1);
            else if (n0 < N) Y[(size_t)rb * N + n0] = __float2bfloat16_rn(r0);
            if (n1 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)rb * N + n1]) = __floats2bfloat162_rn(r2, r3);
            else if (n1 < N) Y[(size_t)rb * N + n1] = __float2bfloat16_rn(r2);
        }
    } else {
        __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_raw);
        if (va) {
            if (n0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)ra * N + n0]) = __floats2bfloat162_rn(acc0[0], acc0[1]);
            else if (n0 < N) Y[(size_t)ra * N + n0] = __float2bfloat16_rn(acc0[0]);
            if (n1 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)ra * N + n1]) = __floats2bfloat162_rn(acc1[0], acc1[1]);
            else if (n1 < N) Y[(size_t)ra * N + n1] = __float2bfloat16_rn(acc1[0]);
        }
        if (vb) {
            if (n0 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)rb * N + n0]) = __floats2bfloat162_rn(acc0[2], acc0[3]);
            else if (n0 < N) Y[(size_t)rb * N + n0] = __float2bfloat16_rn(acc0[2]);
            if (n1 + 1 < N) *reinterpret_cast<__nv_bfloat162*>(&Y[(size_t)rb * N + n1]) = __floats2bfloat162_rn(acc1[2], acc1[3]);
            else if (n1 < N) Y[(size_t)rb * N + n1] = __float2bfloat16_rn(acc1[2]);
        }
    }
}

// Store 16x16 FP32 Split-K partial into `[mb, tile, sp, bm_rows, 16]` for deterministic combine (`ST-GEMM-036/058`).
template <bool HAS_HI = true>
__device__ __forceinline__ void nc_dense_store_splitk_part(
        float* __restrict__ part, int mb, int tile, int ntiles, int sp, int splits,
        int bm_rows, int row_off, int gid, int tig,
        const float (&acc0)[4], const float (&acc1)[4]) {
    const size_t base = (((size_t)mb * ntiles + tile) * splits + sp) * ((size_t)bm_rows * 16);
    float* p = part + base;
    const int ra = row_off + gid, rb = ra + 8;
    *reinterpret_cast<float2*>(&p[(size_t)ra * 16 + 2 * tig])     = make_float2(acc0[0], acc0[1]);
    *reinterpret_cast<float2*>(&p[(size_t)ra * 16 + 8 + 2 * tig]) = make_float2(acc1[0], acc1[1]);
    if constexpr (HAS_HI) {
        *reinterpret_cast<float2*>(&p[(size_t)rb * 16 + 2 * tig])     = make_float2(acc0[2], acc0[3]);
        *reinterpret_cast<float2*>(&p[(size_t)rb * 16 + 8 + 2 * tig]) = make_float2(acc1[2], acc1[3]);
    }
}

// =============================================================================
// 1. Lossless 0-ULP Bf12B32 GEMM with hoisted `e0 == e1` zero-escape fast loop!
// =============================================================================
template <int KS, bool HAS_HI, int OUT_MODE>
__device__ __forceinline__ void nc_bf12_gemm_body(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, void* __restrict__ Y_raw,
        int M, int K, int N, int K_stride, float clamp_c) {
    constexpr int TPB = 8 / KS;
    constexpr int SMEM_W = (KS > 1) ? 8 : 1;
    __shared__ float red[SMEM_W][32][8];

    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = (int)blockIdx.x * TPB + tl;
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
        if (e0 == e1) {
            // ST-GEMM-032: Hoisted zero-escape fast loop (zero escape checks, zero esc_kv regs!)
            for (; g + 2 <= g1; g += 2) {
                uint4 sm[2];
                uint2 en[2];
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const uint8_t* bg = wt + (size_t)(g + u) * 768;
                    sm[u] = nc_ldw4_ef(bg + lane * 16);
                    en[u] = nc_ldw2_ef(bg + 512 + lane * 8);
                }
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int gu = g + u;
                    const uint4 a = nc_lda4(xa + gu * 32);
                    const uint4 b = HAS_HI ? nc_lda4(xb + gu * 32) : a;
                    const uint4 b0 = nc_bf12_dec8_fast(make_uint2(sm[u].x, sm[u].y), en[u].x, eb_m1);
                    const uint4 b1 = nc_bf12_dec8_fast(make_uint2(sm[u].z, sm[u].w), en[u].y, eb_m1);
                    nc_bf12_group_pair(acc0, acc1, a, b, b0, b1);
                }
            }
            for (; g < g1; ++g) {
                const uint8_t* bg = wt + (size_t)g * 768;
                const uint4 sm = nc_ldw4_ef(bg + lane * 16);
                const uint2 en = nc_ldw2_ef(bg + 512 + lane * 8);
                const uint4 a  = nc_lda4(xa + g * 32);
                const uint4 b  = HAS_HI ? nc_lda4(xb + g * 32) : a;
                const uint4 b0 = nc_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1);
                const uint4 b1 = nc_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1);
                nc_bf12_group_pair(acc0, acc1, a, b, b0, b1);
            }
        } else {
            for (; g + 2 <= g1; g += 2) {
                uint4 sm[2];
                uint2 en[2];
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const uint8_t* bg = wt + (size_t)(g + u) * 768;
                    sm[u] = nc_ldw4_ef(bg + lane * 16);
                    en[u] = nc_ldw2_ef(bg + 512 + lane * 8);
                }
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int gu = g + u;
                    const uint4 a = nc_lda4(xa + gu * 32);
                    const uint4 b = HAS_HI ? nc_lda4(xb + gu * 32) : a;
                    const uint32_t kb = ((uint32_t)gu << 9) | ((uint32_t)lane << 3);
                    const uint4 b0 = nc_bf12_dec8(make_uint2(sm[u].x, sm[u].y), en[u].x, eb_m1, esc_kv, e0, e1, kb);
                    const uint4 b1 = nc_bf12_dec8(make_uint2(sm[u].z, sm[u].w), en[u].y, eb_m1, esc_kv, e0, e1, kb | 256u);
                    nc_bf12_group_pair(acc0, acc1, a, b, b0, b1);
                }
            }
            for (; g < g1; ++g) {
                const uint8_t* bg = wt + (size_t)g * 768;
                const uint4 sm = nc_ldw4_ef(bg + lane * 16);
                const uint2 en = nc_ldw2_ef(bg + 512 + lane * 8);
                const uint4 a  = nc_lda4(xa + g * 32);
                const uint4 b  = HAS_HI ? nc_lda4(xb + g * 32) : a;
                const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
                const uint4 b0 = nc_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
                const uint4 b1 = nc_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
                nc_bf12_group_pair(acc0, acc1, a, b, b0, b1);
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

    nc_dense_store_pair<OUT_MODE, HAS_HI>(Y_raw, M, N, m0, gid, tile * 16 + 2 * tig, acc0, acc1, clamp_c);
}

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_bf12_gemm_ks1(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_bf12_gemm_body<1, true, 0>(W12, esc_off, esc_kv, eb, X, Y, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_bf12_gemm_ks4(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_bf12_gemm_body<4, true, 0>(W12, esc_off, esc_kv, eb, X, Y, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_bf12_gemm_ks8(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_bf12_gemm_body<8, true, 0>(W12, esc_off, esc_kv, eb, X, Y, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 4) void nemochonk_bf12_gemm_ks8_m8(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_bf12_gemm_body<8, false, 0>(W12, esc_off, esc_kv, eb, X, Y, M, K, N, K_stride, 0.0f);
}

// Fused BF12 GEMM + clamped ReLU^2 -> BF16 (eliminates standalone activation launch + DRAM round-trip!)
extern "C" __global__ __launch_bounds__(256, 4) void nemochonk_bf12_gemm_relu2_ks8_m8(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride, float clamp_c) {
    NC_PDL_ENTRY();
    nc_bf12_gemm_body<8, false, 2>(W12, esc_off, esc_kv, eb, X, Y, M, K, N, K_stride, clamp_c);
}

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_bf12_gemm_relu2_ks4(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride, float clamp_c) {
    NC_PDL_ENTRY();
    nc_bf12_gemm_body<4, true, 2>(W12, esc_off, esc_kv, eb, X, Y, M, K, N, K_stride, clamp_c);
}

// FP32-output BF12 GEMM (used for LM head, bf12 TC router, AND direct-FP32 TP>1 wo/w2 -> ar_f32!)
extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_bf12_lm_head_f32(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, float* __restrict__ Y_f32,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_bf12_gemm_body<8, true, 1>(W12, esc_off, esc_kv, eb, X, Y_f32, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 4) void nemochonk_bf12_lm_head_f32_m8(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, float* __restrict__ Y_f32,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_bf12_gemm_body<8, false, 1>(W12, esc_off, esc_kv, eb, X, Y_f32, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 4) void nemochonk_bf12_gemm_f32_add_m8(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, float* __restrict__ Y_f32,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_bf12_gemm_body<8, false, 3>(W12, esc_off, esc_kv, eb, X, Y_f32, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_bf12_gemm_f32_add_m16(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, float* __restrict__ Y_f32,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_bf12_gemm_body<8, true, 3>(W12, esc_off, esc_kv, eb, X, Y_f32, M, K, N, K_stride, 0.0f);
}

// Strip-mined 0-ULP BF12 -> row-major BF16 unpacker for wide cuBLAS TC prefill (`M > 16`).
extern "C" __global__ __launch_bounds__(256) void nemochonk_bf12_dequant_rows(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        __nv_bfloat16* __restrict__ out_rm,
        int tile_start, int n_rows_strip, int K) {
    NC_PDL_ENTRY();
    const int lt = blockIdx.x;
    const int tile = tile_start + lt;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int G = K >> 5;
    const int g = blockIdx.y * 8 + warp;
    if (g >= G) return;

    const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
    const uint32_t eb_m1 = eb - 1u;
    const uint8_t* bg = W12 + ((size_t)tile * G + g) * 768;
    const uint4 sm = nc_ldw4_ef(bg + lane * 16);
    const uint2 en = nc_ldw2_ef(bg + 512 + lane * 8);
    const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
    const uint4 b0 = (e0 == e1)
        ? nc_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1)
        : nc_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
    const uint4 b1 = (e0 == e1)
        ? nc_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1)
        : nc_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);

    const int r0 = lt * 16 + gid;
    const int r1 = r0 + 8;
    const int col = g * 32 + tig * 8;
    if (r0 < n_rows_strip) {
        *reinterpret_cast<uint4*>(out_rm + (size_t)r0 * K + col) = b0;
    }
    if (r1 < n_rows_strip) {
        *reinterpret_cast<uint4*>(out_rm + (size_t)r1 * K + col) = b1;
    }
}

// =============================================================================
// 2. Fragment-Native Exact BF16 B32 Tensor-Core GEMM (0 escapes, ~250 GB/s!)
//    Auto-selected for dead-neuron ReLU^2 matrices where bf12 esc > 0.15%.
//    Layout (`b32_pack_bf16`): `[ntiles][K/32][2][32][8]` u16 = 1 KiB per 16x32 tile.
// =============================================================================
template <int KS, bool HAS_HI, int OUT_MODE>
__device__ __forceinline__ void nc_bf16_b32_gemm_body(
        const uint16_t* __restrict__ W,
        const uint16_t* __restrict__ X, void* __restrict__ Y_raw,
        int M, int K, int N, int K_stride, float clamp_c) {
    constexpr int TPB = 8 / KS;
    constexpr int SMEM_W = (KS > 1) ? 8 : 1;
    __shared__ float red[SMEM_W][32][8];

    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = (int)blockIdx.x * TPB + tl;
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
        const uint16_t* wt = W + (size_t)tile * G * 512;

        if (g0 < g1) {
            const uint16_t* bg0 = wt + (size_t)g0 * 512;
            uint4 b0_cur = nc_ldw4_ef(bg0 + lane * 8);
            uint4 b1_cur = nc_ldw4_ef(bg0 + 256 + lane * 8);
            for (int g = g0; g < g1; ++g) {
                uint4 b0_nxt, b1_nxt;
                if (g + 1 < g1) {
                    const uint16_t* bgn = wt + (size_t)(g + 1) * 512;
                    b0_nxt = nc_ldw4_ef(bgn + lane * 8);
                    b1_nxt = nc_ldw4_ef(bgn + 256 + lane * 8);
                }
                const uint4 a = nc_lda4(xa + g * 32);
                const uint4 b = HAS_HI ? nc_lda4(xb + g * 32) : a;
                nc_bf12_group_pair(acc0, acc1, a, b, b0_cur, b1_cur);
                b0_cur = b0_nxt;
                b1_cur = b1_nxt;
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

    nc_dense_store_pair<OUT_MODE, HAS_HI>(Y_raw, M, N, m0, gid, tile * 16 + 2 * tig, acc0, acc1, clamp_c);
}

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_bf16_b32_gemm_ks1(
        const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_bf16_b32_gemm_body<1, true, 0>(W, X, Y, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_bf16_b32_gemm_ks4(
        const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_bf16_b32_gemm_body<4, true, 0>(W, X, Y, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_bf16_b32_gemm_ks8(
        const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_bf16_b32_gemm_body<8, true, 0>(W, X, Y, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 4) void nemochonk_bf16_b32_gemm_ks8_m8(
        const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_bf16_b32_gemm_body<8, false, 0>(W, X, Y, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 4) void nemochonk_bf16_b32_gemm_relu2_ks8_m8(
        const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride, float clamp_c) {
    NC_PDL_ENTRY();
    nc_bf16_b32_gemm_body<8, false, 2>(W, X, Y, M, K, N, K_stride, clamp_c);
}

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_bf16_b32_gemm_relu2_ks4(
        const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride, float clamp_c) {
    NC_PDL_ENTRY();
    nc_bf16_b32_gemm_body<4, true, 2>(W, X, Y, M, K, N, K_stride, clamp_c);
}

extern "C" __global__ __launch_bounds__(256, 4) void nemochonk_bf16_b32_gemm_f32_m8(
        const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, float* __restrict__ Y_f32,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_bf16_b32_gemm_body<8, false, 1>(W, X, Y_f32, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_bf16_b32_gemm_f32_m16(
        const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, float* __restrict__ Y_f32,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_bf16_b32_gemm_body<8, true, 1>(W, X, Y_f32, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 4) void nemochonk_bf16_b32_gemm_f32_add_m8(
        const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, float* __restrict__ Y_f32,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_bf16_b32_gemm_body<8, false, 3>(W, X, Y_f32, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_bf16_b32_gemm_f32_add_m16(
        const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, float* __restrict__ Y_f32,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_bf16_b32_gemm_body<8, true, 3>(W, X, Y_f32, M, K, N, K_stride, 0.0f);
}

// Strip-mined Bf16B32 -> row-major BF16 unpacker for wide cuBLAS TC prefill (`M > 16`).
extern "C" __global__ __launch_bounds__(256) void nemochonk_bf16_b32_unpack_rows(
        const uint16_t* __restrict__ W,
        __nv_bfloat16* __restrict__ out_rm,
        int tile_start, int n_rows_strip, int K) {
    NC_PDL_ENTRY();
    const int lt = blockIdx.x;
    const int tile = tile_start + lt;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int G = K >> 5;
    const int g = blockIdx.y * 8 + warp;
    if (g >= G) return;

    const uint16_t* bg = W + ((size_t)tile * G + g) * 512;
    const uint4 b0 = nc_ldw4_ef(bg + lane * 8);
    const uint4 b1 = nc_ldw4_ef(bg + 256 + lane * 8);
    const int r0 = lt * 16 + gid;
    const int r1 = r0 + 8;
    const int col = g * 32 + tig * 8;
    if (r0 < n_rows_strip) {
        *reinterpret_cast<uint4*>(out_rm + (size_t)r0 * K + col) = b0;
    }
    if (r1 < n_rows_strip) {
        *reinterpret_cast<uint4*>(out_rm + (size_t)r1 * K + col) = b1;
    }
}

// =============================================================================
// 3. ST-SAMP-014 Two-Stage MTP Draft LM-Head:
//    Stage 1: Coarse NVFP4 B32 (`b32_pack_nvfp4`, 0.45 GB TP=1 / 0.22 GB TP=2)
//    Stage 2: Exact BF12 / BF16-B32 Re-Rank on Top-256 shortlist (~0.04 ms!)
// =============================================================================
__device__ __forceinline__ float nc_e2m1_lut_init(int lane) {
    const int k = lane & 7;
    const float mag = (k == 0) ? 0.0f : (k == 1) ? 0.5f : (k == 2) ? 1.0f : (k == 3) ? 1.5f
                    : (k == 4) ? 2.0f : (k == 5) ? 3.0f : (k == 6) ? 4.0f : 6.0f;
    return (lane & 8) ? -mag : mag;
}

__device__ __forceinline__ float nc_ue4m3_fast(unsigned c) {
    c &= 0x7Fu;
    return (c < 8u) ? ((float)c * 0.001953125f) : __uint_as_float((c << 20) + 0x3C000000u);
}

__device__ __forceinline__ uint32_t nc_nv4_pair_to_bf16x2(unsigned byte_val, float sc, float lut_reg) {
    const float v0 = __fmul_rn(__shfl_sync(0xFFFFFFFFu, lut_reg, (int)(byte_val & 0xFu)), sc);
    const float v1 = __fmul_rn(__shfl_sync(0xFFFFFFFFu, lut_reg, (int)((byte_val >> 4) & 0xFu)), sc);
    const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
    return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ uint4 nc_nv4_u32_to_bf16x8(uint32_t q4b, float sc, float lut_reg) {
    uint4 o;
    o.x = nc_nv4_pair_to_bf16x2( q4b        & 0xFFu, sc, lut_reg);
    o.y = nc_nv4_pair_to_bf16x2((q4b >>  8) & 0xFFu, sc, lut_reg);
    o.z = nc_nv4_pair_to_bf16x2((q4b >> 16) & 0xFFu, sc, lut_reg);
    o.w = nc_nv4_pair_to_bf16x2((q4b >> 24) & 0xFFu, sc, lut_reg);
    return o;
}

// Coarse NVFP4 B32 LM-Head for MTP draft shortlist (M <= 8, KS=8, 4 CTAs/SM, ~240 GB/s).
// grid: (ntiles, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256, 4) void nemochonk_nvfp4_draft_head_f32(
        const uint8_t* __restrict__ W4, const float* __restrict__ Gs,
        const uint16_t* __restrict__ X, float* __restrict__ Y_f32,
        int M, int K, int N) {
    NC_PDL_ENTRY();
    __shared__ float red[8][32][8];
    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x;
    if (tile >= ntiles || M <= 0) return;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    const float lut_reg = nc_e2m1_lut_init(lane);

    const int G = K >> 5;
    const int g0 = (warp * G) >> 3;
    const int g1 = ((warp + 1) * G) >> 3;
    const int ta = min(gid, M - 1);
    const uint16_t* xa = X + (size_t)ta * K + 8 * tig;
    const uint8_t* wt = W4 + (size_t)tile * G * 288;
    const int s_off = 256 + (gid * 2 + (tig >> 1)) * 2;

    if (g0 < g1) {
        const uint8_t* bg0 = wt + (size_t)g0 * 288;
        uint2 q_cur = nc_ldw2_ef(bg0 + lane * 8);
        uint16_t sp_cur = __ldg(reinterpret_cast<const uint16_t*>(bg0 + s_off));
        for (int g = g0; g < g1; ++g) {
            uint2 q_nxt;
            uint16_t sp_nxt;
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

    if (gid < M) {
        const int n1 = n0 + 8;
        if (n0 < N)     Y_f32[(size_t)gid * N + n0]     = acc0[0];
        if (n0 + 1 < N) Y_f32[(size_t)gid * N + n0 + 1] = acc0[1];
        if (n1 < N)     Y_f32[(size_t)gid * N + n1]     = acc1[0];
        if (n1 + 1 < N) Y_f32[(size_t)gid * N + n1 + 1] = acc1[1];
    }
}

// =============================================================================
// 3b. ST-SPEC-047 2-Bit Symmetric Lloyd-Max Draft LM-Head (160 B/tile = 2.5 bpw!)
//     1.80x fewer DRAM bytes than NVFP4, 0 LUT shuffles, 0 multiplies in dequant!
//     Layout: `[ntiles][K/32][160 B]`:
//       bytes 0..128   : 32 lanes x u32 (lo 16b = 8x2b row_a, hi 16b = 8x2b row_b)
//       bytes 128..160 : 32 B E4M3 block-16 scales (same `[gid*2 + half]*2` as NVFP4)
//     Levels: `c & 1 ? 1.5104f : 0.4528f`, negated if `c & 2`.
// =============================================================================
__device__ __forceinline__ uint32_t nc_lloyd2_pair_bf16x2(unsigned nib4, float s_lo, float s_hi) {
    float v0 = (nib4 & 1u) ? s_hi : s_lo;
    if (nib4 & 2u) v0 = -v0;
    float v1 = (nib4 & 4u) ? s_hi : s_lo;
    if (nib4 & 8u) v1 = -v1;
    const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
    return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ uint4 nc_lloyd2_u16_to_bf16x8(unsigned q16, float sc) {
    const float s_lo = __fmul_rn(0.4528f, sc);
    const float s_hi = __fmul_rn(1.5104f, sc);
    uint4 o;
    o.x = nc_lloyd2_pair_bf16x2( q16        & 0xFu, s_lo, s_hi);
    o.y = nc_lloyd2_pair_bf16x2((q16 >>  4) & 0xFu, s_lo, s_hi);
    o.z = nc_lloyd2_pair_bf16x2((q16 >>  8) & 0xFu, s_lo, s_hi);
    o.w = nc_lloyd2_pair_bf16x2((q16 >> 12) & 0xFu, s_lo, s_hi);
    return o;
}

// Coarse 2-Bit Symmetric Lloyd-Max B32 LM-Head for MTP draft shortlist (M <= 8, KS=8, 4 CTAs/SM).
// grid: (ntiles, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256, 4) void nemochonk_lloyd2_draft_head_f32(
        const uint8_t* __restrict__ W2, const float* __restrict__ Gs,
        const uint16_t* __restrict__ X, float* __restrict__ Y_f32,
        int M, int K, int N) {
    NC_PDL_ENTRY();
    __shared__ float red[8][32][8];
    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tile = blockIdx.x;
    if (tile >= ntiles || M <= 0) return;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    const int G = K >> 5;
    const int g0 = (warp * G) >> 3;
    const int g1 = ((warp + 1) * G) >> 3;
    const int ta = min(gid, M - 1);
    const uint16_t* xa = X + (size_t)ta * K + 8 * tig;
    const uint8_t* wt = W2 + (size_t)tile * G * 160;
    const int s_off = 128 + (gid * 2 + (tig >> 1)) * 2;

    if (g0 < g1) {
        const uint8_t* bg0 = wt + (size_t)g0 * 160;
        uint32_t q_cur = __ldg(reinterpret_cast<const uint32_t*>(bg0 + lane * 4));
        uint16_t sp_cur = __ldg(reinterpret_cast<const uint16_t*>(bg0 + s_off));
        for (int g = g0; g < g1; ++g) {
            uint32_t q_nxt;
            uint16_t sp_nxt;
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

    if (gid < M) {
        const int n1 = n0 + 8;
        if (n0 < N)     Y_f32[(size_t)gid * N + n0]     = acc0[0];
        if (n0 + 1 < N) Y_f32[(size_t)gid * N + n0 + 1] = acc0[1];
        if (n1 < N)     Y_f32[(size_t)gid * N + n1]     = acc1[0];
        if (n1 + 1 < N) Y_f32[(size_t)gid * N + n1 + 1] = acc1[1];
    }
}

// Stage-2 Exact BF12 Shortlist Re-Rank (`n_cand <= 256` local row indices -> exact FP32 logits!).
// Each CTA (256 threads = 64 groups of 4 threads) computes 1 candidate row dot product in ~30 us.
// grid: (n_cand, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_bf12_rerank_f32(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X,       // [B, K] BF16
        const int* __restrict__ cand_ids,     // [B, n_cand] local row indices in [0..N)
        float* __restrict__ out_vals,         // [B, n_cand] exact FP32 logits
        int n_cand, int K, int N) {
    NC_PDL_ENTRY();
    const int ci = blockIdx.x;
    const int b = blockIdx.y;
    if (ci >= n_cand) return;
    X += (size_t)b * K;
    cand_ids += (size_t)b * n_cand;
    out_vals += (size_t)b * n_cand;
    const int row = cand_ids[ci];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (row < 0 || row >= N) {
        if (tid == 0) out_vals[ci] = -INFINITY;
        return;
    }

    const int tile = row >> 4;
    const int h = (row >> 3) & 1;
    const int gid = row & 7;
    const int tig = tid & 3;
    const int g_base = tid >> 2; // 0..63
    const int w_lane = (gid << 2) | tig;
    const int G = K >> 5;
    const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
    const uint32_t eb_m1 = eb - 1u;
    const uint8_t* wt = W12 + (size_t)tile * G * 768;

    float acc = 0.0f;
    for (int g = g_base; g < G; g += 64) {
        const uint8_t* bg = wt + (size_t)g * 768;
        const uint2 sm = *reinterpret_cast<const uint2*>(bg + w_lane * 16 + h * 8);
        const uint32_t en = *reinterpret_cast<const uint32_t*>(bg + 512 + w_lane * 8 + h * 4);
        const uint4 w4 = (e0 == e1)
            ? nc_bf12_dec8_fast(sm, en, eb_m1)
            : nc_bf12_dec8(sm, en, eb_m1, esc_kv, e0, e1, ((uint32_t)g << 9) | ((uint32_t)h << 8) | ((uint32_t)w_lane << 3));
        const uint4 x4 = nc_lda4(X + g * 32 + tig * 8);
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
        out_vals[ci] = tot;
    }
}

// Stage-2 Exact BF16-B32 Shortlist Re-Rank (when `--dense bf16` is selected).
extern "C" __global__ __launch_bounds__(256) void nemochonk_bf16_b32_rerank_f32(
        const uint16_t* __restrict__ W,
        const uint16_t* __restrict__ X,
        const int* __restrict__ cand_ids,
        float* __restrict__ out_vals,
        int n_cand, int K, int N) {
    NC_PDL_ENTRY();
    const int ci = blockIdx.x;
    const int b = blockIdx.y;
    if (ci >= n_cand) return;
    X += (size_t)b * K;
    cand_ids += (size_t)b * n_cand;
    out_vals += (size_t)b * n_cand;
    const int row = cand_ids[ci];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (row < 0 || row >= N) {
        if (tid == 0) out_vals[ci] = -INFINITY;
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

    float acc = 0.0f;
    for (int g = g_base; g < G; g += 64) {
        const uint16_t* bg = wt + (size_t)g * 512;
        const uint4 w4 = nc_ldw4_ef(bg + h * 256 + w_lane * 8);
        const uint4 x4 = nc_lda4(X + g * 32 + tig * 8);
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
        out_vals[ci] = tot;
    }
}

// =============================================================================
// 4. Reference row-major BF16 GEMV/GEMM (tiny/unaligned matrices like w_ab, weights_proj).
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void nemochonk_bf16_gemm(
        const __nv_bfloat16* __restrict__ X,
        const __nv_bfloat16* __restrict__ W,
        __nv_bfloat16* __restrict__ Y_bf16,
        float* __restrict__ Y_f32,
        int M, int K, int N) {
    NC_PDL_ENTRY();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;

    const __nv_bfloat16* xr = X + (size_t)m * K;
    const __nv_bfloat16* wr = W + (size_t)n * K;
    float acc = 0.0f;
    if ((K & 7) == 0) {
        for (int c = lane * 8; c < K; c += 256) {
            const uint4 x4 = nc_lda4(xr + c);
            const uint4 w4 = nc_ldw4_ef(wr + c);
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.x));
            const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.y));
            const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.y));
            const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.z));
            const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.z));
            const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.w));
            const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.w));
            acc = fmaf(x0.x, w0.x, acc);
            acc = fmaf(x0.y, w0.y, acc);
            acc = fmaf(x1.x, w1.x, acc);
            acc = fmaf(x1.y, w1.y, acc);
            acc = fmaf(x2.x, w2.x, acc);
            acc = fmaf(x2.y, w2.y, acc);
            acc = fmaf(x3.x, w3.x, acc);
            acc = fmaf(x3.y, w3.y, acc);
        }
    } else {
        for (int c = lane; c < K; c += 32) {
            acc = fmaf(__bfloat162float(xr[c]), __bfloat162float(wr[c]), acc);
        }
    }
    acc = nc_warp_sum(acc);
    if (lane == 0) {
        if (Y_f32) Y_f32[(size_t)m * N + n] = acc;
        if (Y_bf16) Y_bf16[(size_t)m * N + n] = __float2bfloat16_rn(acc);
    }
}

// =============================================================================
// 5. Opt-In MXFP8 W8A16 B32 Dense GEMM (`--dense-dtype mxfp8`, `528 B` / 16x32 tile:
//    `512 B` lane-coalesced E4M3 `{row_a[0..7], row_b[0..7]}` + `16 B` UE8M0 scales).
//    1.45x less DRAM BW than bf12, ZERO activation quantization error, 0 `.local` spills, 100% PDL!
// =============================================================================
__device__ __forceinline__ uint32_t nc_e4m3x2_to_bf16x2_sc(uint16_t pair, float sc) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const __nv_bfloat162 b = __floats2bfloat162_rn(__fmul_rn(f.x, sc), __fmul_rn(f.y, sc));
    return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ uint4 nc_mxfp8_u2_to_bf16x8(uint2 q8b, uint8_t ue8m0_sc) {
    const float sc = __uint_as_float((uint32_t)ue8m0_sc << 23);
    uint4 o;
    o.x = nc_e4m3x2_to_bf16x2_sc((uint16_t)(q8b.x & 0xFFFFu), sc);
    o.y = nc_e4m3x2_to_bf16x2_sc((uint16_t)(q8b.x >> 16), sc);
    o.z = nc_e4m3x2_to_bf16x2_sc((uint16_t)(q8b.y & 0xFFFFu), sc);
    o.w = nc_e4m3x2_to_bf16x2_sc((uint16_t)(q8b.y >> 16), sc);
    return o;
}

template <int KS, bool HAS_HI, int OUT_MODE>
__device__ __forceinline__ void nc_mxfp8_b32_gemm_body(
        const uint8_t* __restrict__ W8,
        const uint16_t* __restrict__ X, void* __restrict__ Y_raw,
        int M, int K, int N, int K_stride, float clamp_c) {
    constexpr int TPB = 8 / KS;
    constexpr int SMEM_W = (KS > 1) ? 8 : 1;
    __shared__ float red[SMEM_W][32][8];

    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = (int)blockIdx.x * TPB + tl;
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
        const uint8_t* wt = W8 + (size_t)tile * G * 528;

        if (g0 < g1) {
            const uint8_t* bg0 = wt + (size_t)g0 * 528;
            uint4 q_cur = nc_ldw4_ef(bg0 + lane * 16);
            uint8_t sa_cur = __ldg(bg0 + 512 + gid);
            uint8_t sb_cur = __ldg(bg0 + 512 + gid + 8);
            for (int g = g0; g < g1; ++g) {
                uint4 q_nxt;
                uint8_t sa_nxt = 0, sb_nxt = 0;
                if (g + 1 < g1) {
                    const uint8_t* bgn = wt + (size_t)(g + 1) * 528;
                    q_nxt = nc_ldw4_ef(bgn + lane * 16);
                    sa_nxt = __ldg(bgn + 512 + gid);
                    sb_nxt = __ldg(bgn + 512 + gid + 8);
                }
                const uint4 a = nc_lda4(xa + g * 32);
                const uint4 b = HAS_HI ? nc_lda4(xb + g * 32) : a;
                const uint4 w0 = nc_mxfp8_u2_to_bf16x8(make_uint2(q_cur.x, q_cur.y), sa_cur);
                const uint4 w1 = nc_mxfp8_u2_to_bf16x8(make_uint2(q_cur.z, q_cur.w), sb_cur);
                nc_bf12_group_pair(acc0, acc1, a, b, w0, w1);
                q_cur = q_nxt; sa_cur = sa_nxt; sb_cur = sb_nxt;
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
            acc0[r] = s0;
            acc1[r] = s1;
        }
    } else if (!live) {
        return;
    }

    const int n0 = tile * 16 + 2 * tig;
    nc_dense_store_pair<OUT_MODE, HAS_HI>(Y_raw, M, N, m0, gid, n0, acc0, acc1, clamp_c);
}

extern "C" __global__ __launch_bounds__(256, 4) void nemochonk_mxfp8_b32_gemm_ks8_m8(
        const uint8_t* __restrict__ W8, const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ Y, int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_mxfp8_b32_gemm_body<8, false, 0>(W8, X, Y, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_mxfp8_b32_gemm_ks4(
        const uint8_t* __restrict__ W8, const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ Y, int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_mxfp8_b32_gemm_body<4, true, 0>(W8, X, Y, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 4) void nemochonk_mxfp8_b32_gemm_relu2_ks8_m8(
        const uint8_t* __restrict__ W8, const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ Y, int M, int K, int N, int K_stride, float clamp_c) {
    NC_PDL_ENTRY();
    nc_mxfp8_b32_gemm_body<8, false, 2>(W8, X, Y, M, K, N, K_stride, clamp_c);
}

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_mxfp8_b32_gemm_relu2_ks4(
        const uint8_t* __restrict__ W8, const uint16_t* __restrict__ X,
        __nv_bfloat16* __restrict__ Y, int M, int K, int N, int K_stride, float clamp_c) {
    NC_PDL_ENTRY();
    nc_mxfp8_b32_gemm_body<4, true, 2>(W8, X, Y, M, K, N, K_stride, clamp_c);
}

extern "C" __global__ __launch_bounds__(256, 4) void nemochonk_mxfp8_b32_gemm_f32_m8(
        const uint8_t* __restrict__ W8, const uint16_t* __restrict__ X,
        float* __restrict__ Y, int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_mxfp8_b32_gemm_body<8, false, 1>(W8, X, Y, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_mxfp8_b32_gemm_f32_m16(
        const uint8_t* __restrict__ W8, const uint16_t* __restrict__ X,
        float* __restrict__ Y, int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_mxfp8_b32_gemm_body<4, true, 1>(W8, X, Y, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 4) void nemochonk_mxfp8_b32_gemm_f32_add_m8(
        const uint8_t* __restrict__ W8, const uint16_t* __restrict__ X,
        float* __restrict__ Y, int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_mxfp8_b32_gemm_body<8, false, 3>(W8, X, Y, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_mxfp8_b32_gemm_f32_add_m16(
        const uint8_t* __restrict__ W8, const uint16_t* __restrict__ X,
        float* __restrict__ Y, int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_mxfp8_b32_gemm_body<4, true, 3>(W8, X, Y, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_mxfp8_b32_unpack_rows(
        const uint8_t* __restrict__ W8,
        uint16_t* __restrict__ out_bf16,
        int tile0, int n_rows, int K) {
    NC_PDL_ENTRY();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int G = K >> 5;
    const int g = (int)blockIdx.y * 8 + warp;
    if (g >= G) return;
    const int lt = (int)blockIdx.x;
    const int tile = tile0 + lt;
    const uint8_t* bg = W8 + ((size_t)tile * G + g) * 528;
    const uint4 q = nc_ldw4_ef(bg + lane * 16);
    const uint4 w0 = nc_mxfp8_u2_to_bf16x8(make_uint2(q.x, q.y), __ldg(bg + 512 + gid));
    const uint4 w1 = nc_mxfp8_u2_to_bf16x8(make_uint2(q.z, q.w), __ldg(bg + 512 + gid + 8));
    const int ra = lt * 16 + gid;
    const int rb = ra + 8;
    const int k_off = g * 32 + tig * 8;
    if (ra < n_rows) *reinterpret_cast<uint4*>(out_bf16 + (size_t)ra * K + k_off) = w0;
    if (rb < n_rows) *reinterpret_cast<uint4*>(out_bf16 + (size_t)rb * K + k_off) = w1;
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_mxfp8_b32_rerank_f32(
        const uint8_t* __restrict__ W8,
        const uint16_t* __restrict__ X,
        const int* __restrict__ cand_ids,
        float* __restrict__ out_vals,
        int n_cand, int K, int N) {
    NC_PDL_ENTRY();
    const int ci = blockIdx.x;
    const int b = blockIdx.y;
    if (ci >= n_cand) return;
    X += (size_t)b * K;
    cand_ids += (size_t)b * n_cand;
    out_vals += (size_t)b * n_cand;
    const int row = cand_ids[ci];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (row < 0 || row >= N) {
        if (tid == 0) out_vals[ci] = -INFINITY;
        return;
    }
    const int tile = row >> 4, h = (row >> 3) & 1, gid = row & 7;
    const int tig = tid & 3, g_base = tid >> 2, w_lane = (gid << 2) | tig;
    const int G = K >> 5;
    const uint8_t* wt = W8 + (size_t)tile * G * 528;
    float acc = 0.0f;
    for (int g = g_base; g < G; g += 64) {
        const uint8_t* bg = wt + (size_t)g * 528;
        const uint2 q2 = *reinterpret_cast<const uint2*>(bg + w_lane * 16 + h * 8);
        const uint4 w4 = nc_mxfp8_u2_to_bf16x8(q2, __ldg(bg + 512 + h * 8 + gid));
        const uint4 x4 = nc_lda4(X + g * 32 + tig * 8);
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
        out_vals[ci] = tot;
    }
}

// =============================================================================
// 6. Opt-In 4/6-MSE NVFP4 B32 Dense GEMM (`--dense-dtype nvfp4-safe` & `--mtp-prec nvfp4`,
//    `288 B` / 16x32 tile + per-row `Gs[ntiles*16]`, 2.67x less DRAM BW than bf12!).
// =============================================================================
template <int KS, bool HAS_HI, int OUT_MODE>
__device__ __forceinline__ void nc_nvfp4_b32_gemm_body(
        const uint8_t* __restrict__ W4, const float* __restrict__ Gs,
        const uint16_t* __restrict__ X, void* __restrict__ Y_raw,
        int M, int K, int N, int K_stride, float clamp_c) {
    constexpr int TPB = 8 / KS;
    constexpr int SMEM_W = (KS > 1) ? 8 : 1;
    __shared__ float red[SMEM_W][32][8];

    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tl = warp / KS, ks = warp % KS;
    const int tile = (int)blockIdx.x * TPB + tl;
    const int m0 = (int)blockIdx.y * 16;
    const bool live = (tile < ntiles) && (m0 < M);

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    const float lut_reg = nc_e2m1_lut_init(lane);

    if (live) {
        const int G = K >> 5;
        const int g0 = (ks * G) / KS;
        const int g1 = ((ks + 1) * G) / KS;
        const int ta = min(m0 + gid, M - 1);
        const int tb = HAS_HI ? min(m0 + gid + 8, M - 1) : ta;
        const uint16_t* xa = X + (size_t)ta * K_stride + 8 * tig;
        const uint16_t* xb = HAS_HI ? (X + (size_t)tb * K_stride + 8 * tig) : xa;
        const uint8_t* wt = W4 + (size_t)tile * G * 288;
        const int s_off = 256 + (gid * 2 + (tig >> 1)) * 2;

        if (g0 < g1) {
            const uint8_t* bg0 = wt + (size_t)g0 * 288;
            uint2 q_cur = nc_ldw2_ef(bg0 + lane * 8);
            uint16_t sp_cur = __ldg(reinterpret_cast<const uint16_t*>(bg0 + s_off));
            for (int g = g0; g < g1; ++g) {
                uint2 q_nxt;
                uint16_t sp_nxt = 0;
                if (g + 1 < g1) {
                    const uint8_t* bgn = wt + (size_t)(g + 1) * 288;
                    q_nxt = nc_ldw2_ef(bgn + lane * 8);
                    sp_nxt = __ldg(reinterpret_cast<const uint16_t*>(bgn + s_off));
                }
                const uint4 a = nc_lda4(xa + g * 32);
                const uint4 b = HAS_HI ? nc_lda4(xb + g * 32) : a;
                const uint4 w0 = nc_nv4_u32_to_bf16x8(q_cur.x, nc_ue4m3_fast(sp_cur & 0xFFu), lut_reg);
                const uint4 w1 = nc_nv4_u32_to_bf16x8(q_cur.y, nc_ue4m3_fast(sp_cur >> 8), lut_reg);
                nc_bf12_group_pair(acc0, acc1, a, b, w0, w1);
                q_cur = q_nxt; sp_cur = sp_nxt;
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
            acc0[r] = s0;
            acc1[r] = s1;
        }
    } else if (!live) {
        return;
    }

    const int n0 = tile * 16 + 2 * tig;
    const float2 gs0 = *reinterpret_cast<const float2*>(Gs + n0);
    const float2 gs1 = *reinterpret_cast<const float2*>(Gs + n0 + 8);
    acc0[0] = __fmul_rn(acc0[0], gs0.x); acc0[1] = __fmul_rn(acc0[1], gs0.y);
    acc0[2] = __fmul_rn(acc0[2], gs0.x); acc0[3] = __fmul_rn(acc0[3], gs0.y);
    acc1[0] = __fmul_rn(acc1[0], gs1.x); acc1[1] = __fmul_rn(acc1[1], gs1.y);
    acc1[2] = __fmul_rn(acc1[2], gs1.x); acc1[3] = __fmul_rn(acc1[3], gs1.y);
    nc_dense_store_pair<OUT_MODE, HAS_HI>(Y_raw, M, N, m0, gid, n0, acc0, acc1, clamp_c);
}

extern "C" __global__ __launch_bounds__(256, 4) void nemochonk_nvfp4_b32_gemm_ks8_m8(
        const uint8_t* __restrict__ W4, const float* __restrict__ Gs,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_nvfp4_b32_gemm_body<8, false, 0>(W4, Gs, X, Y, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_nvfp4_b32_gemm_ks4(
        const uint8_t* __restrict__ W4, const float* __restrict__ Gs,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_nvfp4_b32_gemm_body<4, true, 0>(W4, Gs, X, Y, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 4) void nemochonk_nvfp4_b32_gemm_relu2_ks8_m8(
        const uint8_t* __restrict__ W4, const float* __restrict__ Gs,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride, float clamp_c) {
    NC_PDL_ENTRY();
    nc_nvfp4_b32_gemm_body<8, false, 2>(W4, Gs, X, Y, M, K, N, K_stride, clamp_c);
}

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_nvfp4_b32_gemm_relu2_ks4(
        const uint8_t* __restrict__ W4, const float* __restrict__ Gs,
        const uint16_t* __restrict__ X, __nv_bfloat16* __restrict__ Y,
        int M, int K, int N, int K_stride, float clamp_c) {
    NC_PDL_ENTRY();
    nc_nvfp4_b32_gemm_body<4, true, 2>(W4, Gs, X, Y, M, K, N, K_stride, clamp_c);
}

extern "C" __global__ __launch_bounds__(256, 4) void nemochonk_nvfp4_b32_gemm_f32_m8(
        const uint8_t* __restrict__ W4, const float* __restrict__ Gs,
        const uint16_t* __restrict__ X, float* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_nvfp4_b32_gemm_body<8, false, 1>(W4, Gs, X, Y, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_nvfp4_b32_gemm_f32_m16(
        const uint8_t* __restrict__ W4, const float* __restrict__ Gs,
        const uint16_t* __restrict__ X, float* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_nvfp4_b32_gemm_body<4, true, 1>(W4, Gs, X, Y, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 4) void nemochonk_nvfp4_b32_gemm_f32_add_m8(
        const uint8_t* __restrict__ W4, const float* __restrict__ Gs,
        const uint16_t* __restrict__ X, float* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_nvfp4_b32_gemm_body<8, false, 3>(W4, Gs, X, Y, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_nvfp4_b32_gemm_f32_add_m16(
        const uint8_t* __restrict__ W4, const float* __restrict__ Gs,
        const uint16_t* __restrict__ X, float* __restrict__ Y,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY();
    nc_nvfp4_b32_gemm_body<4, true, 3>(W4, Gs, X, Y, M, K, N, K_stride, 0.0f);
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_nvfp4_b32_unpack_rows(
        const uint8_t* __restrict__ W4, const float* __restrict__ Gs,
        uint16_t* __restrict__ out_bf16,
        int tile0, int n_rows, int K) {
    NC_PDL_ENTRY();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int G = K >> 5;
    const int g = (int)blockIdx.y * 8 + warp;
    if (g >= G) return;
    const int lt = (int)blockIdx.x;
    const int tile = tile0 + lt;
    const float lut_reg = nc_e2m1_lut_init(lane);
    const uint8_t* bg = W4 + ((size_t)tile * G + g) * 288;
    const int s_off = 256 + (gid * 2 + (tig >> 1)) * 2;
    const uint2 q = nc_ldw2_ef(bg + lane * 8);
    const uint16_t sp = __ldg(reinterpret_cast<const uint16_t*>(bg + s_off));
    const float gsa = __ldg(Gs + tile * 16 + gid);
    const float gsb = __ldg(Gs + tile * 16 + gid + 8);
    const uint4 w0 = nc_nv4_u32_to_bf16x8(q.x, __fmul_rn(nc_ue4m3_fast(sp & 0xFFu), gsa), lut_reg);
    const uint4 w1 = nc_nv4_u32_to_bf16x8(q.y, __fmul_rn(nc_ue4m3_fast(sp >> 8), gsb), lut_reg);
    const int ra = lt * 16 + gid;
    const int rb = ra + 8;
    const int k_off = g * 32 + tig * 8;
    if (ra < n_rows) *reinterpret_cast<uint4*>(out_bf16 + (size_t)ra * K + k_off) = w0;
    if (rb < n_rows) *reinterpret_cast<uint4*>(out_bf16 + (size_t)rb * K + k_off) = w1;
}

// =============================================================================
// 7. Phase 2 High-ROI Dense Kernels:
//    - ST-GEMM-057: BM=32 (M=17..32) single-fetch weight-reuse across all 4 B32 dtypes
//    - ST-GEMM-058/059/061/062/042/036 & ST-PTX-026: Fixed-order cross-CTA Split-K + combine
//    - ST-GEMM-060/044/043: Skinny BF16 Split-K vec (weights_proj, w_ab)
//    - ST-GEMM-027 & ST-PTX-013: Inline-unpack BF12 TC prefill (`BM=128 x BN=64`) w/ 2D swizzle
// =============================================================================

template <int OUT_MODE, bool SPLITK>
__device__ __forceinline__ void nc_dense_reduce8_and_emit_m32(
        float (&red)[8][32][16], bool live, int warp, int lane, int ks, int KS,
        int mb, int tile, int ntiles, int sp, int splits, int m0, int gid, int tig,
        int M, int N, void* __restrict__ Y_raw, float* __restrict__ part,
        float clamp_c, float gs0_x, float gs0_y, float gs1_x, float gs1_y, bool apply_gs,
        float (&acc0)[4], float (&acc1)[4], float (&acc2)[4], float (&acc3)[4]) {
    if (KS > 1) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            red[warp][lane][r]      = acc0[r];
            red[warp][lane][4 + r]  = acc1[r];
            red[warp][lane][8 + r]  = acc2[r];
            red[warp][lane][12 + r] = acc3[r];
        }
        __syncthreads();
        if constexpr (SPLITK) {
            if (ks == 0 && live) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float s0 = red[warp][lane][r];
                    float s1 = red[warp][lane][4 + r];
                    float s2 = red[warp][lane][8 + r];
                    float s3 = red[warp][lane][12 + r];
                    for (int j = 1; j < KS; ++j) {
                        s0 = __fadd_rn(s0, red[warp + j][lane][r]);
                        s1 = __fadd_rn(s1, red[warp + j][lane][4 + r]);
                        s2 = __fadd_rn(s2, red[warp + j][lane][8 + r]);
                        s3 = __fadd_rn(s3, red[warp + j][lane][12 + r]);
                    }
                    acc0[r] = s0; acc1[r] = s1; acc2[r] = s2; acc3[r] = s3;
                }
                nc_dense_store_splitk_part(part, mb, tile, ntiles, sp, splits, 32, 0, gid, tig, acc0, acc1);
                nc_dense_store_splitk_part(part, mb, tile, ntiles, sp, splits, 32, 16, gid, tig, acc2, acc3);
            }
            return;
        }
        if (ks != 0 || !live) return;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float s0 = red[warp][lane][r];
            float s1 = red[warp][lane][4 + r];
            float s2 = red[warp][lane][8 + r];
            float s3 = red[warp][lane][12 + r];
            for (int j = 1; j < KS; ++j) {
                s0 = __fadd_rn(s0, red[warp + j][lane][r]);
                s1 = __fadd_rn(s1, red[warp + j][lane][4 + r]);
                s2 = __fadd_rn(s2, red[warp + j][lane][8 + r]);
                s3 = __fadd_rn(s3, red[warp + j][lane][12 + r]);
            }
            acc0[r] = s0; acc1[r] = s1; acc2[r] = s2; acc3[r] = s3;
        }
    } else if (!live) {
        return;
    }
    if constexpr (!SPLITK) {
        if (apply_gs) {
            acc0[0] = __fmul_rn(acc0[0], gs0_x); acc0[1] = __fmul_rn(acc0[1], gs0_y);
            acc0[2] = __fmul_rn(acc0[2], gs0_x); acc0[3] = __fmul_rn(acc0[3], gs0_y);
            acc1[0] = __fmul_rn(acc1[0], gs1_x); acc1[1] = __fmul_rn(acc1[1], gs1_y);
            acc1[2] = __fmul_rn(acc1[2], gs1_x); acc1[3] = __fmul_rn(acc1[3], gs1_y);
            acc2[0] = __fmul_rn(acc2[0], gs0_x); acc2[1] = __fmul_rn(acc2[1], gs0_y);
            acc2[2] = __fmul_rn(acc2[2], gs0_x); acc2[3] = __fmul_rn(acc2[3], gs0_y);
            acc3[0] = __fmul_rn(acc3[0], gs1_x); acc3[1] = __fmul_rn(acc3[1], gs1_y);
            acc3[2] = __fmul_rn(acc3[2], gs1_x); acc3[3] = __fmul_rn(acc3[3], gs1_y);
        }
        const int n0 = tile * 16 + 2 * tig;
        nc_dense_store_pair<OUT_MODE, true>(Y_raw, M, N, m0, gid, n0, acc0, acc1, clamp_c);
        nc_dense_store_pair<OUT_MODE, true>(Y_raw, M, N, m0 + 16, gid, n0, acc2, acc3, clamp_c);
    }
}

template <int OUT_MODE>
__device__ __forceinline__ void nc_emit_scalar_out(
        void* __restrict__ Y_raw, int row, int col, int N, float val, float clamp_c) {
    if constexpr (OUT_MODE == 1) {
        reinterpret_cast<float*>(Y_raw)[(size_t)row * N + col] = val;
    } else if constexpr (OUT_MODE == 3) {
        float* p = reinterpret_cast<float*>(Y_raw) + (size_t)row * N + col;
        *p = __fadd_rn(*p, val);
    } else if constexpr (OUT_MODE == 2) {
        const float r = nc_clamped_relu2(nc_bf16_round(val), clamp_c);
        reinterpret_cast<__nv_bfloat16*>(Y_raw)[(size_t)row * N + col] = __float2bfloat16_rn(r);
    } else {
        reinterpret_cast<__nv_bfloat16*>(Y_raw)[(size_t)row * N + col] = __float2bfloat16_rn(val);
    }
}

// Deterministic fixed-order Split-K epilogue combiner across `sp = 0..splits-1` (`ST-PTX-026`, zero atomics).
// grid: (ntiles, ceil(M / bm_rows), 1), block: 256
template <int OUT_MODE>
__device__ __forceinline__ void nc_dense_splitk_combine_body(
        const float* __restrict__ part, void* __restrict__ Y_raw, const float* __restrict__ Gs,
        int M, int N, int ntiles, int splits, int bm_rows, float clamp_c) {
    const int tile = (int)blockIdx.x;
    const int mb = (int)blockIdx.y;
    if (tile >= ntiles) return;
    const int tid = threadIdx.x;
    const int r0 = tid >> 4;
    const int c = tid & 15;
    const int col = tile * 16 + c;
    if (col < N) {
        const float gs = (Gs != nullptr) ? __ldg(Gs + col) : 1.0f;
        const size_t base = ((size_t)mb * ntiles + tile) * splits * ((size_t)bm_rows * 16);
        const size_t sp_stride = (size_t)bm_rows * 16;

        const int mr0 = mb * bm_rows + r0;
        if (r0 < bm_rows && mr0 < M) {
            float acc = part[base + tid];
            for (int sp = 1; sp < splits; ++sp) {
                acc = __fadd_rn(acc, part[base + (size_t)sp * sp_stride + tid]);
            }
            if (Gs != nullptr) acc = __fmul_rn(acc, gs);
            nc_emit_scalar_out<OUT_MODE>(Y_raw, mr0, col, N, acc, clamp_c);
        }
        if (bm_rows == 32) {
            const int r1 = r0 + 16;
            const int mr1 = mb * 32 + r1;
            if (mr1 < M) {
                float acc = part[base + r1 * 16 + c];
                for (int sp = 1; sp < splits; ++sp) {
                    acc = __fadd_rn(acc, part[base + (size_t)sp * sp_stride + r1 * 16 + c]);
                }
                if (Gs != nullptr) acc = __fmul_rn(acc, gs);
                nc_emit_scalar_out<OUT_MODE>(Y_raw, mr1, col, N, acc, clamp_c);
            }
        }
    }
}

__device__ __forceinline__ void nc_dense_splitk_f13_finish(
        float* __restrict__ part, void* __restrict__ Y_raw, const float* __restrict__ Gs,
        int* __restrict__ sk_done,
        int M, int N, int mb, int tile, int ntiles, int splits, int bm_rows,
        int out_mode, float clamp_c) {
    const int tid = threadIdx.x;
    __syncthreads();
    __threadfence();
    __shared__ int sm_last;
    if (tid == 0) {
        const size_t idx = (size_t)mb * ntiles + tile;
        const int prev = atomicAdd(sk_done + idx, 1);
        const int last = (prev + 1 == splits) ? 1 : 0;
        if (last) sk_done[idx] = 0;
        sm_last = last;
    }
    __syncthreads();
    if (!sm_last) return;

    switch (out_mode) {
    case 1: nc_dense_splitk_combine_body<1>(part, Y_raw, Gs, M, N, ntiles, splits, bm_rows, clamp_c); break;
    case 2: nc_dense_splitk_combine_body<2>(part, Y_raw, Gs, M, N, ntiles, splits, bm_rows, clamp_c); break;
    case 3: nc_dense_splitk_combine_body<3>(part, Y_raw, Gs, M, N, ntiles, splits, bm_rows, clamp_c); break;
    default: nc_dense_splitk_combine_body<0>(part, Y_raw, Gs, M, N, ntiles, splits, bm_rows, clamp_c); break;
    }
    __syncthreads();
    const size_t base = ((size_t)mb * ntiles + tile) * splits * ((size_t)bm_rows * 16);
    const size_t total_floats = (size_t)splits * bm_rows * 16;
    if (tid * 32 < (int)total_floats) {
        for (size_t off = (size_t)tid * 32; off < total_floats; off += 256u * 32u) {
            nc_l2_discard_128b(part + base + off);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_dense_splitk_combine_bf16(
        const float* __restrict__ part, __nv_bfloat16* __restrict__ Y, const float* __restrict__ Gs,
        int M, int N, int ntiles, int splits, int bm_rows) {
    NC_PDL_ENTRY();
    nc_dense_splitk_combine_body<0>(part, Y, Gs, M, N, ntiles, splits, bm_rows, 0.0f);
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_dense_splitk_combine_f32(
        const float* __restrict__ part, float* __restrict__ Y, const float* __restrict__ Gs,
        int M, int N, int ntiles, int splits, int bm_rows) {
    NC_PDL_ENTRY();
    nc_dense_splitk_combine_body<1>(part, Y, Gs, M, N, ntiles, splits, bm_rows, 0.0f);
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_dense_splitk_combine_relu2(
        const float* __restrict__ part, __nv_bfloat16* __restrict__ Y, const float* __restrict__ Gs,
        int M, int N, int ntiles, int splits, int bm_rows, float clamp_c) {
    NC_PDL_ENTRY();
    nc_dense_splitk_combine_body<2>(part, Y, Gs, M, N, ntiles, splits, bm_rows, clamp_c);
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_dense_splitk_combine_f32_add(
        const float* __restrict__ part, float* __restrict__ Y, const float* __restrict__ Gs,
        int M, int N, int ntiles, int splits, int bm_rows) {
    NC_PDL_ENTRY();
    nc_dense_splitk_combine_body<3>(part, Y, Gs, M, N, ntiles, splits, bm_rows, 0.0f);
}

// 7a. BF12 BM=32 single-fetch & Cross-CTA Split-K (`BM=8, 16, 32`).
template <int KS, int OUT_MODE, bool SPLITK>
__device__ __forceinline__ void nc_bf12_gemm_m32_body(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, void* __restrict__ Y_raw, float* __restrict__ part,
        int M, int K, int N, int K_stride, float clamp_c) {
    constexpr int TPB = SPLITK ? 1 : (8 / KS);
    __shared__ float red[8][32][16];
    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tl = SPLITK ? 0 : (warp / KS), ks = SPLITK ? warp : (warp % KS);
    const int eff_ks = SPLITK ? 8 : KS;
    const int tile = (int)blockIdx.x * TPB + tl;
    const int mb = (int)blockIdx.y;
    const int sp = SPLITK ? (int)blockIdx.z : 0;
    const int splits = SPLITK ? (int)gridDim.z : 1;
    const int m0 = mb * 32;
    const bool live = (tile < ntiles) && (m0 < M);

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    float acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f};
    if (live) {
        const int G = K >> 5;
        const int gc0 = (sp * G) / splits;
        const int gc1 = ((sp + 1) * G) / splits;
        const int glen = gc1 - gc0;
        const int g0 = gc0 + (ks * glen) / eff_ks;
        const int g1 = gc0 + ((ks + 1) * glen) / eff_ks;
        const uint16_t* xa = X + (size_t)min(m0 + gid, M - 1) * K_stride + 8 * tig;
        const uint16_t* xb = X + (size_t)min(m0 + 8 + gid, M - 1) * K_stride + 8 * tig;
        const uint16_t* xc = X + (size_t)min(m0 + 16 + gid, M - 1) * K_stride + 8 * tig;
        const uint16_t* xd = X + (size_t)min(m0 + 24 + gid, M - 1) * K_stride + 8 * tig;
        const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
        const uint32_t eb_m1 = eb - 1u;
        const uint8_t* wt = W12 + (size_t)tile * G * 768;
        if (e0 == e1) {
            for (int g = g0; g < g1; ++g) {
                const uint8_t* bg = wt + (size_t)g * 768;
                const uint4 sm = nc_ldw4_ef(bg + lane * 16);
                const uint2 en = nc_ldw2_ef(bg + 512 + lane * 8);
                const uint4 b0 = nc_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1);
                const uint4 b1 = nc_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1);
                nc_bf12_group_pair(acc0, acc1, nc_lda4(xa + g * 32), nc_lda4(xb + g * 32), b0, b1);
                nc_bf12_group_pair(acc2, acc3, nc_lda4(xc + g * 32), nc_lda4(xd + g * 32), b0, b1);
            }
        } else {
            for (int g = g0; g < g1; ++g) {
                const uint8_t* bg = wt + (size_t)g * 768;
                const uint4 sm = nc_ldw4_ef(bg + lane * 16);
                const uint2 en = nc_ldw2_ef(bg + 512 + lane * 8);
                const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
                const uint4 b0 = nc_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
                const uint4 b1 = nc_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
                nc_bf12_group_pair(acc0, acc1, nc_lda4(xa + g * 32), nc_lda4(xb + g * 32), b0, b1);
                nc_bf12_group_pair(acc2, acc3, nc_lda4(xc + g * 32), nc_lda4(xd + g * 32), b0, b1);
            }
        }
    }
    nc_dense_reduce8_and_emit_m32<OUT_MODE, SPLITK>(
        red, live, warp, lane, ks, eff_ks, mb, tile, ntiles, sp, splits, m0, gid, tig,
        M, N, Y_raw, part, clamp_c, 1.f, 1.f, 1.f, 1.f, false, acc0, acc1, acc2, acc3);
    if constexpr (SPLITK) {
        __syncthreads();
    }
}

template <bool HAS_HI>
__device__ __forceinline__ void nc_bf12_splitk_m16_body(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, float* __restrict__ part,
        int M, int K, int N, int K_stride) {
    __shared__ float red[8][32][8];
    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tile = (int)blockIdx.x;
    const int mb = (int)blockIdx.y;
    const int sp = (int)blockIdx.z;
    const int splits = (int)gridDim.z;
    const int m0 = mb * 16;
    const bool live = (tile < ntiles) && (m0 < M);
    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    if (live) {
        const int G = K >> 5;
        const int gc0 = (sp * G) / splits, gc1 = ((sp + 1) * G) / splits;
        const int glen = gc1 - gc0;
        const int g0 = gc0 + (warp * glen) / 8, g1 = gc0 + ((warp + 1) * glen) / 8;
        const uint16_t* xa = X + (size_t)min(m0 + gid, M - 1) * K_stride + 8 * tig;
        const uint16_t* xb = HAS_HI ? (X + (size_t)min(m0 + 8 + gid, M - 1) * K_stride + 8 * tig) : xa;
        const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
        const uint32_t eb_m1 = eb - 1u;
        const uint8_t* wt = W12 + (size_t)tile * G * 768;
        if (e0 == e1) {
            for (int g = g0; g < g1; ++g) {
                const uint8_t* bg = wt + (size_t)g * 768;
                const uint4 sm = nc_ldw4_ef(bg + lane * 16);
                const uint2 en = nc_ldw2_ef(bg + 512 + lane * 8);
                const uint4 a = nc_lda4(xa + g * 32);
                const uint4 b = HAS_HI ? nc_lda4(xb + g * 32) : a;
                nc_bf12_group_pair(acc0, acc1, a, b,
                    nc_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1),
                    nc_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1));
            }
        } else {
            for (int g = g0; g < g1; ++g) {
                const uint8_t* bg = wt + (size_t)g * 768;
                const uint4 sm = nc_ldw4_ef(bg + lane * 16);
                const uint2 en = nc_ldw2_ef(bg + 512 + lane * 8);
                const uint4 a = nc_lda4(xa + g * 32);
                const uint4 b = HAS_HI ? nc_lda4(xb + g * 32) : a;
                const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
                nc_bf12_group_pair(acc0, acc1, a, b,
                    nc_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb),
                    nc_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u));
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) { red[warp][lane][r] = acc0[r]; red[warp][lane][4 + r] = acc1[r]; }
    __syncthreads();
    if (warp == 0 && live) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float s0 = red[0][lane][r], s1 = red[0][lane][4 + r];
            #pragma unroll
            for (int j = 1; j < 8; ++j) { s0 = __fadd_rn(s0, red[j][lane][r]); s1 = __fadd_rn(s1, red[j][lane][4 + r]); }
            acc0[r] = s0; acc1[r] = s1;
        }
        nc_dense_store_splitk_part<HAS_HI>(
            part, mb, tile, ntiles, sp, splits, HAS_HI ? 16 : 8, 0, gid, tig, acc0, acc1);
    }
}

// 7b. Bf16B32 BM=32 & Cross-CTA Split-K
template <int KS, int OUT_MODE, bool SPLITK>
__device__ __forceinline__ void nc_bf16_b32_gemm_m32_body(
        const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, void* __restrict__ Y_raw,
        float* __restrict__ part, int M, int K, int N, int K_stride, float clamp_c) {
    constexpr int TPB = SPLITK ? 1 : (8 / KS);
    __shared__ float red[8][32][16];
    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tl = SPLITK ? 0 : (warp / KS), ks = SPLITK ? warp : (warp % KS);
    const int eff_ks = SPLITK ? 8 : KS;
    const int tile = (int)blockIdx.x * TPB + tl;
    const int mb = (int)blockIdx.y;
    const int sp = SPLITK ? (int)blockIdx.z : 0;
    const int splits = SPLITK ? (int)gridDim.z : 1;
    const int m0 = mb * 32;
    const bool live = (tile < ntiles) && (m0 < M);
    float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
    float acc2[4] = {0.f, 0.f, 0.f, 0.f}, acc3[4] = {0.f, 0.f, 0.f, 0.f};
    if (live) {
        const int G = K >> 5;
        const int gc0 = (sp * G) / splits, gc1 = ((sp + 1) * G) / splits;
        const int glen = gc1 - gc0;
        const int g0 = gc0 + (ks * glen) / eff_ks, g1 = gc0 + ((ks + 1) * glen) / eff_ks;
        const uint16_t* xa = X + (size_t)min(m0 + gid, M - 1) * K_stride + 8 * tig;
        const uint16_t* xb = X + (size_t)min(m0 + 8 + gid, M - 1) * K_stride + 8 * tig;
        const uint16_t* xc = X + (size_t)min(m0 + 16 + gid, M - 1) * K_stride + 8 * tig;
        const uint16_t* xd = X + (size_t)min(m0 + 24 + gid, M - 1) * K_stride + 8 * tig;
        const uint16_t* wt = W + (size_t)tile * G * 512;
        for (int g = g0; g < g1; ++g) {
            const uint16_t* bg = wt + (size_t)g * 512;
            const uint4 b0 = nc_ldw4_ef(bg + lane * 8);
            const uint4 b1 = nc_ldw4_ef(bg + 256 + lane * 8);
            nc_bf12_group_pair(acc0, acc1, nc_lda4(xa + g * 32), nc_lda4(xb + g * 32), b0, b1);
            nc_bf12_group_pair(acc2, acc3, nc_lda4(xc + g * 32), nc_lda4(xd + g * 32), b0, b1);
        }
    }
    nc_dense_reduce8_and_emit_m32<OUT_MODE, SPLITK>(
        red, live, warp, lane, ks, eff_ks, mb, tile, ntiles, sp, splits, m0, gid, tig,
        M, N, Y_raw, part, clamp_c, 1.f, 1.f, 1.f, 1.f, false, acc0, acc1, acc2, acc3);
    if constexpr (SPLITK) {
        __syncthreads();
    }
}

template <bool HAS_HI>
__device__ __forceinline__ void nc_bf16_b32_splitk_m16_body(
        const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, float* __restrict__ part,
        int M, int K, int N, int K_stride) {
    __shared__ float red[8][32][8];
    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tile = (int)blockIdx.x, mb = (int)blockIdx.y, sp = (int)blockIdx.z, splits = (int)gridDim.z;
    const int m0 = mb * 16;
    const bool live = (tile < ntiles) && (m0 < M);
    float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
    if (live) {
        const int G = K >> 5;
        const int gc0 = (sp * G) / splits, gc1 = ((sp + 1) * G) / splits;
        const int glen = gc1 - gc0;
        const int g0 = gc0 + (warp * glen) / 8, g1 = gc0 + ((warp + 1) * glen) / 8;
        const uint16_t* xa = X + (size_t)min(m0 + gid, M - 1) * K_stride + 8 * tig;
        const uint16_t* xb = HAS_HI ? (X + (size_t)min(m0 + 8 + gid, M - 1) * K_stride + 8 * tig) : xa;
        const uint16_t* wt = W + (size_t)tile * G * 512;
        for (int g = g0; g < g1; ++g) {
            const uint16_t* bg = wt + (size_t)g * 512;
            const uint4 a = nc_lda4(xa + g * 32);
            const uint4 b = HAS_HI ? nc_lda4(xb + g * 32) : a;
            nc_bf12_group_pair(acc0, acc1, a, b, nc_ldw4_ef(bg + lane * 8), nc_ldw4_ef(bg + 256 + lane * 8));
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) { red[warp][lane][r] = acc0[r]; red[warp][lane][4 + r] = acc1[r]; }
    __syncthreads();
    if (warp == 0 && live) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float s0 = red[0][lane][r], s1 = red[0][lane][4 + r];
            #pragma unroll
            for (int j = 1; j < 8; ++j) { s0 = __fadd_rn(s0, red[j][lane][r]); s1 = __fadd_rn(s1, red[j][lane][4 + r]); }
            acc0[r] = s0; acc1[r] = s1;
        }
        nc_dense_store_splitk_part<HAS_HI>(
            part, mb, tile, ntiles, sp, splits, HAS_HI ? 16 : 8, 0, gid, tig, acc0, acc1);
    }
}

// 7c. Mxfp8 BM=32 & Cross-CTA Split-K
template <int KS, int OUT_MODE, bool SPLITK>
__device__ __forceinline__ void nc_mxfp8_b32_gemm_m32_body(
        const uint8_t* __restrict__ W8, const uint16_t* __restrict__ X, void* __restrict__ Y_raw,
        float* __restrict__ part, int M, int K, int N, int K_stride, float clamp_c) {
    constexpr int TPB = SPLITK ? 1 : (8 / KS);
    __shared__ float red[8][32][16];
    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tl = SPLITK ? 0 : (warp / KS), ks = SPLITK ? warp : (warp % KS);
    const int eff_ks = SPLITK ? 8 : KS;
    const int tile = (int)blockIdx.x * TPB + tl;
    const int mb = (int)blockIdx.y;
    const int sp = SPLITK ? (int)blockIdx.z : 0;
    const int splits = SPLITK ? (int)gridDim.z : 1;
    const int m0 = mb * 32;
    const bool live = (tile < ntiles) && (m0 < M);
    float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
    float acc2[4] = {0.f, 0.f, 0.f, 0.f}, acc3[4] = {0.f, 0.f, 0.f, 0.f};
    if (live) {
        const int G = K >> 5;
        const int gc0 = (sp * G) / splits, gc1 = ((sp + 1) * G) / splits;
        const int glen = gc1 - gc0;
        const int g0 = gc0 + (ks * glen) / eff_ks, g1 = gc0 + ((ks + 1) * glen) / eff_ks;
        const uint16_t* xa = X + (size_t)min(m0 + gid, M - 1) * K_stride + 8 * tig;
        const uint16_t* xb = X + (size_t)min(m0 + 8 + gid, M - 1) * K_stride + 8 * tig;
        const uint16_t* xc = X + (size_t)min(m0 + 16 + gid, M - 1) * K_stride + 8 * tig;
        const uint16_t* xd = X + (size_t)min(m0 + 24 + gid, M - 1) * K_stride + 8 * tig;
        const uint8_t* wt = W8 + (size_t)tile * G * 528;
        for (int g = g0; g < g1; ++g) {
            const uint8_t* bg = wt + (size_t)g * 528;
            const uint4 q = nc_ldw4_ef(bg + lane * 16);
            const uint4 w0 = nc_mxfp8_u2_to_bf16x8(make_uint2(q.x, q.y), __ldg(bg + 512 + gid));
            const uint4 w1 = nc_mxfp8_u2_to_bf16x8(make_uint2(q.z, q.w), __ldg(bg + 512 + gid + 8));
            nc_bf12_group_pair(acc0, acc1, nc_lda4(xa + g * 32), nc_lda4(xb + g * 32), w0, w1);
            nc_bf12_group_pair(acc2, acc3, nc_lda4(xc + g * 32), nc_lda4(xd + g * 32), w0, w1);
        }
    }
    nc_dense_reduce8_and_emit_m32<OUT_MODE, SPLITK>(
        red, live, warp, lane, ks, eff_ks, mb, tile, ntiles, sp, splits, m0, gid, tig,
        M, N, Y_raw, part, clamp_c, 1.f, 1.f, 1.f, 1.f, false, acc0, acc1, acc2, acc3);
    if constexpr (SPLITK) {
        __syncthreads();
    }
}

template <bool HAS_HI>
__device__ __forceinline__ void nc_mxfp8_b32_splitk_m16_body(
        const uint8_t* __restrict__ W8, const uint16_t* __restrict__ X, float* __restrict__ part,
        int M, int K, int N, int K_stride) {
    __shared__ float red[8][32][8];
    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tile = (int)blockIdx.x, mb = (int)blockIdx.y, sp = (int)blockIdx.z, splits = (int)gridDim.z;
    const int m0 = mb * 16;
    const bool live = (tile < ntiles) && (m0 < M);
    float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
    if (live) {
        const int G = K >> 5;
        const int gc0 = (sp * G) / splits, gc1 = ((sp + 1) * G) / splits;
        const int glen = gc1 - gc0;
        const int g0 = gc0 + (warp * glen) / 8, g1 = gc0 + ((warp + 1) * glen) / 8;
        const uint16_t* xa = X + (size_t)min(m0 + gid, M - 1) * K_stride + 8 * tig;
        const uint16_t* xb = HAS_HI ? (X + (size_t)min(m0 + 8 + gid, M - 1) * K_stride + 8 * tig) : xa;
        const uint8_t* wt = W8 + (size_t)tile * G * 528;
        for (int g = g0; g < g1; ++g) {
            const uint8_t* bg = wt + (size_t)g * 528;
            const uint4 q = nc_ldw4_ef(bg + lane * 16);
            const uint4 a = nc_lda4(xa + g * 32);
            const uint4 b = HAS_HI ? nc_lda4(xb + g * 32) : a;
            nc_bf12_group_pair(acc0, acc1, a, b,
                nc_mxfp8_u2_to_bf16x8(make_uint2(q.x, q.y), __ldg(bg + 512 + gid)),
                nc_mxfp8_u2_to_bf16x8(make_uint2(q.z, q.w), __ldg(bg + 512 + gid + 8)));
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) { red[warp][lane][r] = acc0[r]; red[warp][lane][4 + r] = acc1[r]; }
    __syncthreads();
    if (warp == 0 && live) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float s0 = red[0][lane][r], s1 = red[0][lane][4 + r];
            #pragma unroll
            for (int j = 1; j < 8; ++j) { s0 = __fadd_rn(s0, red[j][lane][r]); s1 = __fadd_rn(s1, red[j][lane][4 + r]); }
            acc0[r] = s0; acc1[r] = s1;
        }
        nc_dense_store_splitk_part<HAS_HI>(
            part, mb, tile, ntiles, sp, splits, HAS_HI ? 16 : 8, 0, gid, tig, acc0, acc1);
    }
}

// 7d. Nvfp4 BM=32 & Cross-CTA Split-K (`ST-GEMM-042/057/059`)
template <int KS, int OUT_MODE, bool SPLITK>
__device__ __forceinline__ void nc_nvfp4_b32_gemm_m32_body(
        const uint8_t* __restrict__ W4, const float* __restrict__ Gs,
        const uint16_t* __restrict__ X, void* __restrict__ Y_raw, float* __restrict__ part,
        int M, int K, int N, int K_stride, float clamp_c) {
    constexpr int TPB = SPLITK ? 1 : (8 / KS);
    __shared__ float red[8][32][16];
    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tl = SPLITK ? 0 : (warp / KS), ks = SPLITK ? warp : (warp % KS);
    const int eff_ks = SPLITK ? 8 : KS;
    const int tile = (int)blockIdx.x * TPB + tl;
    const int mb = (int)blockIdx.y;
    const int sp = SPLITK ? (int)blockIdx.z : 0;
    const int splits = SPLITK ? (int)gridDim.z : 1;
    const int m0 = mb * 32;
    const bool live = (tile < ntiles) && (m0 < M);
    float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
    float acc2[4] = {0.f, 0.f, 0.f, 0.f}, acc3[4] = {0.f, 0.f, 0.f, 0.f};
    const float lut_reg = nc_e2m1_lut_init(lane);
    if (live) {
        const int G = K >> 5;
        const int gc0 = (sp * G) / splits, gc1 = ((sp + 1) * G) / splits;
        const int glen = gc1 - gc0;
        const int g0 = gc0 + (ks * glen) / eff_ks, g1 = gc0 + ((ks + 1) * glen) / eff_ks;
        const uint16_t* xa = X + (size_t)min(m0 + gid, M - 1) * K_stride + 8 * tig;
        const uint16_t* xb = X + (size_t)min(m0 + 8 + gid, M - 1) * K_stride + 8 * tig;
        const uint16_t* xc = X + (size_t)min(m0 + 16 + gid, M - 1) * K_stride + 8 * tig;
        const uint16_t* xd = X + (size_t)min(m0 + 24 + gid, M - 1) * K_stride + 8 * tig;
        const uint8_t* wt = W4 + (size_t)tile * G * 288;
        const int s_off = 256 + (gid * 2 + (tig >> 1)) * 2;
        for (int g = g0; g < g1; ++g) {
            const uint8_t* bg = wt + (size_t)g * 288;
            const uint2 q = nc_ldw2_ef(bg + lane * 8);
            const uint16_t spr = __ldg(reinterpret_cast<const uint16_t*>(bg + s_off));
            const uint4 w0 = nc_nv4_u32_to_bf16x8(q.x, nc_ue4m3_fast(spr & 0xFFu), lut_reg);
            const uint4 w1 = nc_nv4_u32_to_bf16x8(q.y, nc_ue4m3_fast(spr >> 8), lut_reg);
            nc_bf12_group_pair(acc0, acc1, nc_lda4(xa + g * 32), nc_lda4(xb + g * 32), w0, w1);
            nc_bf12_group_pair(acc2, acc3, nc_lda4(xc + g * 32), nc_lda4(xd + g * 32), w0, w1);
        }
    }
    const int n0 = tile * 16 + 2 * tig;
    const float2 gs0 = (live && !SPLITK) ? *reinterpret_cast<const float2*>(Gs + n0)     : make_float2(1.f, 1.f);
    const float2 gs1 = (live && !SPLITK) ? *reinterpret_cast<const float2*>(Gs + n0 + 8) : make_float2(1.f, 1.f);
    nc_dense_reduce8_and_emit_m32<OUT_MODE, SPLITK>(
        red, live, warp, lane, ks, eff_ks, mb, tile, ntiles, sp, splits, m0, gid, tig,
        M, N, Y_raw, part, clamp_c, gs0.x, gs0.y, gs1.x, gs1.y, !SPLITK, acc0, acc1, acc2, acc3);
}

template <bool HAS_HI>
__device__ __forceinline__ void nc_nvfp4_b32_splitk_m16_body(
        const uint8_t* __restrict__ W4, const uint16_t* __restrict__ X, float* __restrict__ part,
        int M, int K, int N, int K_stride) {
    __shared__ float red[8][32][8];
    const int ntiles = (N + 15) >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tile = (int)blockIdx.x, mb = (int)blockIdx.y, sp = (int)blockIdx.z, splits = (int)gridDim.z;
    const int m0 = mb * 16;
    const bool live = (tile < ntiles) && (m0 < M);
    float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
    const float lut_reg = nc_e2m1_lut_init(lane);
    if (live) {
        const int G = K >> 5;
        const int gc0 = (sp * G) / splits, gc1 = ((sp + 1) * G) / splits;
        const int glen = gc1 - gc0;
        const int g0 = gc0 + (warp * glen) / 8, g1 = gc0 + ((warp + 1) * glen) / 8;
        const uint16_t* xa = X + (size_t)min(m0 + gid, M - 1) * K_stride + 8 * tig;
        const uint16_t* xb = HAS_HI ? (X + (size_t)min(m0 + 8 + gid, M - 1) * K_stride + 8 * tig) : xa;
        const uint8_t* wt = W4 + (size_t)tile * G * 288;
        const int s_off = 256 + (gid * 2 + (tig >> 1)) * 2;
        for (int g = g0; g < g1; ++g) {
            const uint8_t* bg = wt + (size_t)g * 288;
            const uint2 q = nc_ldw2_ef(bg + lane * 8);
            const uint16_t spr = __ldg(reinterpret_cast<const uint16_t*>(bg + s_off));
            const uint4 a = nc_lda4(xa + g * 32);
            const uint4 b = HAS_HI ? nc_lda4(xb + g * 32) : a;
            nc_bf12_group_pair(acc0, acc1, a, b,
                nc_nv4_u32_to_bf16x8(q.x, nc_ue4m3_fast(spr & 0xFFu), lut_reg),
                nc_nv4_u32_to_bf16x8(q.y, nc_ue4m3_fast(spr >> 8), lut_reg));
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) { red[warp][lane][r] = acc0[r]; red[warp][lane][4 + r] = acc1[r]; }
    __syncthreads();
    if (warp == 0 && live) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float s0 = red[0][lane][r], s1 = red[0][lane][4 + r];
            #pragma unroll
            for (int j = 1; j < 8; ++j) { s0 = __fadd_rn(s0, red[j][lane][r]); s1 = __fadd_rn(s1, red[j][lane][4 + r]); }
            acc0[r] = s0; acc1[r] = s1;
        }
        nc_dense_store_splitk_part<HAS_HI>(
            part, mb, tile, ntiles, sp, splits, HAS_HI ? 16 : 8, 0, gid, tig, acc0, acc1);
    }
}

// Kernel entry points for BM=32 (`KS=4`) and Cross-CTA Split-K (`M8`, `M16`, `M32`)
#define NC_BF12_M32_AND_SPLITK(TAG, MODE) \
extern "C" __global__ __launch_bounds__(256, 2) void nemochonk_bf12_gemm_##TAG##_m32( \
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off, const uint64_t* __restrict__ esc_kv, \
        uint32_t eb, const uint16_t* __restrict__ X, void* __restrict__ Y, \
        int M, int K, int N, int K_stride, float clamp_c) { \
    NC_PDL_ENTRY(); \
    nc_bf12_gemm_m32_body<4, MODE, false>(W12, esc_off, esc_kv, eb, X, Y, nullptr, M, K, N, K_stride, clamp_c); \
}
NC_BF12_M32_AND_SPLITK(bf16, 0)
NC_BF12_M32_AND_SPLITK(f32, 1)
NC_BF12_M32_AND_SPLITK(relu2, 2)
NC_BF12_M32_AND_SPLITK(f32_add, 3)
#undef NC_BF12_M32_AND_SPLITK

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_bf12_splitk_m8(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off, const uint64_t* __restrict__ esc_kv,
        uint32_t eb, const uint16_t* __restrict__ X, float* __restrict__ part, int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY(); nc_bf12_splitk_m16_body<false>(W12, esc_off, esc_kv, eb, X, part, M, K, N, K_stride);
}
extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_bf12_splitk_m16(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off, const uint64_t* __restrict__ esc_kv,
        uint32_t eb, const uint16_t* __restrict__ X, float* __restrict__ part, int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY(); nc_bf12_splitk_m16_body<true>(W12, esc_off, esc_kv, eb, X, part, M, K, N, K_stride);
}
extern "C" __global__ __launch_bounds__(256, 2) void nemochonk_bf12_splitk_m32(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off, const uint64_t* __restrict__ esc_kv,
        uint32_t eb, const uint16_t* __restrict__ X, float* __restrict__ part, int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY(); nc_bf12_gemm_m32_body<8, 1, true>(W12, esc_off, esc_kv, eb, X, nullptr, part, M, K, N, K_stride, 0.f);
}

#define NC_BF16B32_M32(TAG, MODE) \
extern "C" __global__ __launch_bounds__(256, 2) void nemochonk_bf16_b32_gemm_##TAG##_m32( \
        const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, void* __restrict__ Y, \
        int M, int K, int N, int K_stride, float clamp_c) { \
    NC_PDL_ENTRY(); nc_bf16_b32_gemm_m32_body<4, MODE, false>(W, X, Y, nullptr, M, K, N, K_stride, clamp_c); \
}
NC_BF16B32_M32(bf16, 0)
NC_BF16B32_M32(f32, 1)
NC_BF16B32_M32(relu2, 2)
NC_BF16B32_M32(f32_add, 3)
#undef NC_BF16B32_M32

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_bf16_b32_splitk_m8(
        const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, float* __restrict__ part,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY(); nc_bf16_b32_splitk_m16_body<false>(W, X, part, M, K, N, K_stride);
}
extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_bf16_b32_splitk_m16(
        const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, float* __restrict__ part,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY(); nc_bf16_b32_splitk_m16_body<true>(W, X, part, M, K, N, K_stride);
}
extern "C" __global__ __launch_bounds__(256, 2) void nemochonk_bf16_b32_splitk_m32(
        const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, float* __restrict__ part,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY(); nc_bf16_b32_gemm_m32_body<8, 1, true>(W, X, nullptr, part, M, K, N, K_stride, 0.f);
}

#define NC_MX8_M32(TAG, MODE) \
extern "C" __global__ __launch_bounds__(256, 2) void nemochonk_mxfp8_b32_gemm_##TAG##_m32( \
        const uint8_t* __restrict__ W8, const uint16_t* __restrict__ X, void* __restrict__ Y, \
        int M, int K, int N, int K_stride, float clamp_c) { \
    NC_PDL_ENTRY(); nc_mxfp8_b32_gemm_m32_body<4, MODE, false>(W8, X, Y, nullptr, M, K, N, K_stride, clamp_c); \
}
NC_MX8_M32(bf16, 0)
NC_MX8_M32(f32, 1)
NC_MX8_M32(relu2, 2)
NC_MX8_M32(f32_add, 3)
#undef NC_MX8_M32

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_mxfp8_b32_splitk_m8(
        const uint8_t* __restrict__ W8, const uint16_t* __restrict__ X, float* __restrict__ part,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY(); nc_mxfp8_b32_splitk_m16_body<false>(W8, X, part, M, K, N, K_stride);
}
extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_mxfp8_b32_splitk_m16(
        const uint8_t* __restrict__ W8, const uint16_t* __restrict__ X, float* __restrict__ part,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY(); nc_mxfp8_b32_splitk_m16_body<true>(W8, X, part, M, K, N, K_stride);
}
extern "C" __global__ __launch_bounds__(256, 2) void nemochonk_mxfp8_b32_splitk_m32(
        const uint8_t* __restrict__ W8, const uint16_t* __restrict__ X, float* __restrict__ part,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY(); nc_mxfp8_b32_gemm_m32_body<8, 1, true>(W8, X, nullptr, part, M, K, N, K_stride, 0.f);
}

#define NC_NV4_M32(TAG, MODE) \
extern "C" __global__ __launch_bounds__(256, 2) void nemochonk_nvfp4_b32_gemm_##TAG##_m32( \
        const uint8_t* __restrict__ W4, const float* __restrict__ Gs, const uint16_t* __restrict__ X, \
        void* __restrict__ Y, int M, int K, int N, int K_stride, float clamp_c) { \
    NC_PDL_ENTRY(); nc_nvfp4_b32_gemm_m32_body<4, MODE, false>(W4, Gs, X, Y, nullptr, M, K, N, K_stride, clamp_c); \
}
NC_NV4_M32(bf16, 0)
NC_NV4_M32(f32, 1)
NC_NV4_M32(relu2, 2)
NC_NV4_M32(f32_add, 3)
#undef NC_NV4_M32

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_nvfp4_b32_splitk_m8(
        const uint8_t* __restrict__ W4, const uint16_t* __restrict__ X, float* __restrict__ part,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY(); nc_nvfp4_b32_splitk_m16_body<false>(W4, X, part, M, K, N, K_stride);
}
extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_nvfp4_b32_splitk_m16(
        const uint8_t* __restrict__ W4, const uint16_t* __restrict__ X, float* __restrict__ part,
        int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY(); nc_nvfp4_b32_splitk_m16_body<true>(W4, X, part, M, K, N, K_stride);
}
extern "C" __global__ __launch_bounds__(256, 2) void nemochonk_nvfp4_b32_splitk_m32(
        const uint8_t* __restrict__ W4, const uint16_t* __restrict__ X,
        float* __restrict__ part, int M, int K, int N, int K_stride) {
    NC_PDL_ENTRY(); nc_nvfp4_b32_gemm_m32_body<8, 1, true>(W4, nullptr, X, nullptr, part, M, K, N, K_stride, 0.f);
}

// Single-launch F13 deterministic last-CTA Split-K (`ST-GEMM-036`/`ST-PTX-026`, zero 2nd combine launch!)
extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_bf12_splitk_f13_m8(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off, const uint64_t* __restrict__ esc_kv,
        uint32_t eb, const uint16_t* __restrict__ X, float* __restrict__ part,
        void* __restrict__ Y_final, const float* __restrict__ Gs, int* __restrict__ sk_done,
        int M, int K, int N, int K_stride, int out_mode, float clamp_c) {
    NC_PDL_ENTRY();
    nc_bf12_splitk_m16_body<false>(W12, esc_off, esc_kv, eb, X, part, M, K, N, K_stride);
    __syncthreads();
    nc_dense_splitk_f13_finish(part, Y_final, Gs, sk_done, M, N, (int)blockIdx.y, (int)blockIdx.x, (N + 15) >> 4, (int)gridDim.z, 8, out_mode, clamp_c);
}
extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_bf12_splitk_f13_m16(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off, const uint64_t* __restrict__ esc_kv,
        uint32_t eb, const uint16_t* __restrict__ X, float* __restrict__ part,
        void* __restrict__ Y_final, const float* __restrict__ Gs, int* __restrict__ sk_done,
        int M, int K, int N, int K_stride, int out_mode, float clamp_c) {
    NC_PDL_ENTRY();
    nc_bf12_splitk_m16_body<true>(W12, esc_off, esc_kv, eb, X, part, M, K, N, K_stride);
    __syncthreads();
    nc_dense_splitk_f13_finish(part, Y_final, Gs, sk_done, M, N, (int)blockIdx.y, (int)blockIdx.x, (N + 15) >> 4, (int)gridDim.z, 16, out_mode, clamp_c);
}
extern "C" __global__ __launch_bounds__(256, 2) void nemochonk_bf12_splitk_f13_m32(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off, const uint64_t* __restrict__ esc_kv,
        uint32_t eb, const uint16_t* __restrict__ X, float* __restrict__ part,
        void* __restrict__ Y_final, const float* __restrict__ Gs, int* __restrict__ sk_done,
        int M, int K, int N, int K_stride, int out_mode, float clamp_c) {
    NC_PDL_ENTRY();
    nc_bf12_gemm_m32_body<8, 1, true>(W12, esc_off, esc_kv, eb, X, nullptr, part, M, K, N, K_stride, 0.f);
    nc_dense_splitk_f13_finish(part, Y_final, Gs, sk_done, M, N, (int)blockIdx.y, (int)blockIdx.x, (N + 15) >> 4, (int)gridDim.z, 32, out_mode, clamp_c);
}

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_bf16_b32_splitk_f13_m8(
        const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, float* __restrict__ part,
        void* __restrict__ Y_final, const float* __restrict__ Gs, int* __restrict__ sk_done,
        int M, int K, int N, int K_stride, int out_mode, float clamp_c) {
    NC_PDL_ENTRY();
    nc_bf16_b32_splitk_m16_body<false>(W, X, part, M, K, N, K_stride);
    __syncthreads();
    nc_dense_splitk_f13_finish(part, Y_final, Gs, sk_done, M, N, (int)blockIdx.y, (int)blockIdx.x, (N + 15) >> 4, (int)gridDim.z, 8, out_mode, clamp_c);
}
extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_bf16_b32_splitk_f13_m16(
        const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, float* __restrict__ part,
        void* __restrict__ Y_final, const float* __restrict__ Gs, int* __restrict__ sk_done,
        int M, int K, int N, int K_stride, int out_mode, float clamp_c) {
    NC_PDL_ENTRY();
    nc_bf16_b32_splitk_m16_body<true>(W, X, part, M, K, N, K_stride);
    __syncthreads();
    nc_dense_splitk_f13_finish(part, Y_final, Gs, sk_done, M, N, (int)blockIdx.y, (int)blockIdx.x, (N + 15) >> 4, (int)gridDim.z, 16, out_mode, clamp_c);
}
extern "C" __global__ __launch_bounds__(256, 2) void nemochonk_bf16_b32_splitk_f13_m32(
        const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, float* __restrict__ part,
        void* __restrict__ Y_final, const float* __restrict__ Gs, int* __restrict__ sk_done,
        int M, int K, int N, int K_stride, int out_mode, float clamp_c) {
    NC_PDL_ENTRY();
    nc_bf16_b32_gemm_m32_body<8, 1, true>(W, X, nullptr, part, M, K, N, K_stride, 0.f);
    nc_dense_splitk_f13_finish(part, Y_final, Gs, sk_done, M, N, (int)blockIdx.y, (int)blockIdx.x, (N + 15) >> 4, (int)gridDim.z, 32, out_mode, clamp_c);
}

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_mxfp8_b32_splitk_f13_m8(
        const uint8_t* __restrict__ W8, const uint16_t* __restrict__ X, float* __restrict__ part,
        void* __restrict__ Y_final, const float* __restrict__ Gs, int* __restrict__ sk_done,
        int M, int K, int N, int K_stride, int out_mode, float clamp_c) {
    NC_PDL_ENTRY();
    nc_mxfp8_b32_splitk_m16_body<false>(W8, X, part, M, K, N, K_stride);
    __syncthreads();
    nc_dense_splitk_f13_finish(part, Y_final, Gs, sk_done, M, N, (int)blockIdx.y, (int)blockIdx.x, (N + 15) >> 4, (int)gridDim.z, 8, out_mode, clamp_c);
}
extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_mxfp8_b32_splitk_f13_m16(
        const uint8_t* __restrict__ W8, const uint16_t* __restrict__ X, float* __restrict__ part,
        void* __restrict__ Y_final, const float* __restrict__ Gs, int* __restrict__ sk_done,
        int M, int K, int N, int K_stride, int out_mode, float clamp_c) {
    NC_PDL_ENTRY();
    nc_mxfp8_b32_splitk_m16_body<true>(W8, X, part, M, K, N, K_stride);
    __syncthreads();
    nc_dense_splitk_f13_finish(part, Y_final, Gs, sk_done, M, N, (int)blockIdx.y, (int)blockIdx.x, (N + 15) >> 4, (int)gridDim.z, 16, out_mode, clamp_c);
}
extern "C" __global__ __launch_bounds__(256, 2) void nemochonk_mxfp8_b32_splitk_f13_m32(
        const uint8_t* __restrict__ W8, const uint16_t* __restrict__ X, float* __restrict__ part,
        void* __restrict__ Y_final, const float* __restrict__ Gs, int* __restrict__ sk_done,
        int M, int K, int N, int K_stride, int out_mode, float clamp_c) {
    NC_PDL_ENTRY();
    nc_mxfp8_b32_gemm_m32_body<8, 1, true>(W8, X, nullptr, part, M, K, N, K_stride, 0.f);
    nc_dense_splitk_f13_finish(part, Y_final, Gs, sk_done, M, N, (int)blockIdx.y, (int)blockIdx.x, (N + 15) >> 4, (int)gridDim.z, 32, out_mode, clamp_c);
}

extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_nvfp4_b32_splitk_f13_m8(
        const uint8_t* __restrict__ W4, const uint16_t* __restrict__ X, float* __restrict__ part,
        void* __restrict__ Y_final, const float* __restrict__ Gs, int* __restrict__ sk_done,
        int M, int K, int N, int K_stride, int out_mode, float clamp_c) {
    NC_PDL_ENTRY();
    nc_nvfp4_b32_splitk_m16_body<false>(W4, X, part, M, K, N, K_stride);
    __syncthreads();
    nc_dense_splitk_f13_finish(part, Y_final, Gs, sk_done, M, N, (int)blockIdx.y, (int)blockIdx.x, (N + 15) >> 4, (int)gridDim.z, 8, out_mode, clamp_c);
}
extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_nvfp4_b32_splitk_f13_m16(
        const uint8_t* __restrict__ W4, const uint16_t* __restrict__ X, float* __restrict__ part,
        void* __restrict__ Y_final, const float* __restrict__ Gs, int* __restrict__ sk_done,
        int M, int K, int N, int K_stride, int out_mode, float clamp_c) {
    NC_PDL_ENTRY();
    nc_nvfp4_b32_splitk_m16_body<true>(W4, X, part, M, K, N, K_stride);
    __syncthreads();
    nc_dense_splitk_f13_finish(part, Y_final, Gs, sk_done, M, N, (int)blockIdx.y, (int)blockIdx.x, (N + 15) >> 4, (int)gridDim.z, 16, out_mode, clamp_c);
}
extern "C" __global__ __launch_bounds__(256, 2) void nemochonk_nvfp4_b32_splitk_f13_m32(
        const uint8_t* __restrict__ W4, const uint16_t* __restrict__ X, float* __restrict__ part,
        void* __restrict__ Y_final, const float* __restrict__ Gs, int* __restrict__ sk_done,
        int M, int K, int N, int K_stride, int out_mode, float clamp_c) {
    NC_PDL_ENTRY();
    nc_nvfp4_b32_gemm_m32_body<8, 1, true>(W4, nullptr, X, nullptr, part, M, K, N, K_stride, 0.f);
    nc_dense_splitk_f13_finish(part, Y_final, Gs, sk_done, M, N, (int)blockIdx.y, (int)blockIdx.x, (N + 15) >> 4, (int)gridDim.z, 32, out_mode, clamp_c);
}

// 7d2. Small-M Row-Major BF16 Tensor-Core GEMM (`BM=16 x BN=16`, m=5..16, `gemm_m16_bf16_tc`).
// grid: (ceil(N/16), ceil(M/16), 1), block: 256 (8 K-warps)
extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_bf16_gemm_m16_tc(
        const __nv_bfloat16* __restrict__ X,
        const __nv_bfloat16* __restrict__ W,
        void* __restrict__ Y_raw,
        int M, int K, int N, int K_stride, int out_f32, int add_inplace) {
    NC_PDL_ENTRY();
    __shared__ float red[8][32][8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int n0 = (int)blockIdx.x * 16;
    const int m0 = (int)blockIdx.y * 16;
    if (n0 >= N || m0 >= M) return;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
    const uint16_t* xu = reinterpret_cast<const uint16_t*>(X);
    const uint16_t* wu = reinterpret_cast<const uint16_t*>(W);
    const int ra_idx = min(m0 + gid, M - 1);
    const int rb_idx = min(m0 + 8 + gid, M - 1);
    const int na_idx = min(n0 + gid, N - 1);
    const int nb_idx = min(n0 + 8 + gid, N - 1);

    for (int k0 = warp * 16; k0 < K; k0 += 8 * 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(xu + (size_t)ra_idx * K_stride + k0 + 2 * tig);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(xu + (size_t)rb_idx * K_stride + k0 + 2 * tig);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(xu + (size_t)ra_idx * K_stride + k0 + 8 + 2 * tig);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(xu + (size_t)rb_idx * K_stride + k0 + 8 + 2 * tig);
        const uint32_t b00 = (n0 + gid < N) ? __ldg(reinterpret_cast<const uint32_t*>(wu + (size_t)na_idx * K + k0 + 2 * tig)) : 0u;
        const uint32_t b01 = (n0 + gid < N) ? __ldg(reinterpret_cast<const uint32_t*>(wu + (size_t)na_idx * K + k0 + 8 + 2 * tig)) : 0u;
        const uint32_t b10 = (n0 + 8 + gid < N) ? __ldg(reinterpret_cast<const uint32_t*>(wu + (size_t)nb_idx * K + k0 + 2 * tig)) : 0u;
        const uint32_t b11 = (n0 + 8 + gid < N) ? __ldg(reinterpret_cast<const uint32_t*>(wu + (size_t)nb_idx * K + k0 + 8 + 2 * tig)) : 0u;
        nc_mma_bf16(acc0, a0, a1, a2, a3, b00, b01);
        nc_mma_bf16(acc1, a0, a1, a2, a3, b10, b11);
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) { red[warp][lane][r] = acc0[r]; red[warp][lane][4 + r] = acc1[r]; }
    __syncthreads();
    if (warp != 0) return;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float s0 = red[0][lane][r], s1 = red[0][lane][4 + r];
        #pragma unroll
        for (int j = 1; j < 8; ++j) { s0 = __fadd_rn(s0, red[j][lane][r]); s1 = __fadd_rn(s1, red[j][lane][4 + r]); }
        acc0[r] = s0; acc1[r] = s1;
    }
    if (out_f32 && add_inplace) {
        nc_dense_store_pair<3, true>(Y_raw, M, N, m0, gid, n0 + 2 * tig, acc0, acc1, 0.f);
    } else if (out_f32) {
        nc_dense_store_pair<1, true>(Y_raw, M, N, m0, gid, n0 + 2 * tig, acc0, acc1, 0.f);
    } else {
        nc_dense_store_pair<0, true>(Y_raw, M, N, m0, gid, n0 + 2 * tig, acc0, acc1, 0.f);
    }
}

// 7e. Skinny unaligned BF16 Split-K vector GEMV (`N <= 128, M <= 16`, e.g. w_ab / weights_proj) (`ST-GEMM-060/044`).
//     Single-launch F13 self-resetting combine when `sk_done != nullptr` (`grid: (N, M, splits)`).
extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_bf16_gemv_splitk_f13(
        const __nv_bfloat16* __restrict__ X,
        const __nv_bfloat16* __restrict__ W,
        __nv_bfloat16* __restrict__ Y_bf16,
        float* __restrict__ Y_f32,
        float* __restrict__ part,
        int* __restrict__ sk_done,
        int M, int K, int N, int add_inplace) {
    NC_PDL_ENTRY();
    const int n = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int sp = (int)blockIdx.z;
    const int splits = (int)gridDim.z;
    if (n >= N || m >= M) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const __nv_bfloat16* xr = X + (size_t)m * K;
    const __nv_bfloat16* wr = W + (size_t)n * K;
    const int c0 = (((sp * K) / splits) & ~7);
    const int c1 = (sp + 1 == splits) ? K : ((((sp + 1) * K) / splits) & ~7);

    float acc = 0.0f;
    if ((K & 7) == 0) {
        for (int c = c0 + tid * 8; c < c1; c += 128 * 8) {
            const uint4 x4 = nc_lda4(xr + c);
            const uint4 w4 = nc_ldw4_ef(wr + c);
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.x));
            const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.y));
            const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.y));
            const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.z));
            const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.z));
            const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.w));
            const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.w));
            acc = fmaf(x0.x, w0.x, acc); acc = fmaf(x0.y, w0.y, acc);
            acc = fmaf(x1.x, w1.x, acc); acc = fmaf(x1.y, w1.y, acc);
            acc = fmaf(x2.x, w2.x, acc); acc = fmaf(x2.y, w2.y, acc);
            acc = fmaf(x3.x, w3.x, acc); acc = fmaf(x3.y, w3.y, acc);
        }
    } else {
        const int s0 = (sp * K) / splits;
        const int s1 = ((sp + 1) * K) / splits;
        for (int c = s0 + tid; c < s1; c += 128) {
            acc = fmaf(__bfloat162float(xr[c]), __bfloat162float(wr[c]), acc);
        }
    }
    acc = nc_warp_sum(acc);
    __shared__ float sw[4];
    if (lane == 0) sw[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = __fadd_rn(__fadd_rn(sw[0], sw[1]), __fadd_rn(sw[2], sw[3]));
        if (splits == 1) {
            if (Y_f32) Y_f32[(size_t)m * N + n] = add_inplace ? __fadd_rn(Y_f32[(size_t)m * N + n], tot) : tot;
            if (Y_bf16) Y_bf16[(size_t)m * N + n] = __float2bfloat16_rn(tot);
        } else {
            const size_t idx = (size_t)m * N + n;
            part[idx * splits + sp] = tot;
            if (sk_done != nullptr) {
                __threadfence();
                if (atomicAdd(sk_done + idx, 1) + 1 == splits) {
                    sk_done[idx] = 0;
                    const float* row_p = part + idx * splits;
                    float sum = row_p[0];
                    for (int ksp = 1; ksp < splits; ++ksp) sum = __fadd_rn(sum, row_p[ksp]);
                    if (Y_f32) Y_f32[idx] = add_inplace ? __fadd_rn(Y_f32[idx], sum) : sum;
                    if (Y_bf16) Y_bf16[idx] = __float2bfloat16_rn(sum);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_bf16_gemv_splitk(
        const __nv_bfloat16* __restrict__ X,
        const __nv_bfloat16* __restrict__ W,
        __nv_bfloat16* __restrict__ Y_bf16,
        float* __restrict__ Y_f32,
        float* __restrict__ part,
        int M, int K, int N, int add_inplace) {
    NC_PDL_ENTRY();
    const int n = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int sp = (int)blockIdx.z;
    const int splits = (int)gridDim.z;
    if (n >= N || m >= M) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const __nv_bfloat16* xr = X + (size_t)m * K;
    const __nv_bfloat16* wr = W + (size_t)n * K;
    const int c0 = (((sp * K) / splits) & ~7);
    const int c1 = (sp + 1 == splits) ? K : ((((sp + 1) * K) / splits) & ~7);

    float acc = 0.0f;
    if ((K & 7) == 0) {
        for (int c = c0 + tid * 8; c < c1; c += 128 * 8) {
            const uint4 x4 = nc_lda4(xr + c);
            const uint4 w4 = nc_ldw4_ef(wr + c);
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.x));
            const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.y));
            const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.y));
            const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.z));
            const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.z));
            const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.w));
            const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.w));
            acc = fmaf(x0.x, w0.x, acc); acc = fmaf(x0.y, w0.y, acc);
            acc = fmaf(x1.x, w1.x, acc); acc = fmaf(x1.y, w1.y, acc);
            acc = fmaf(x2.x, w2.x, acc); acc = fmaf(x2.y, w2.y, acc);
            acc = fmaf(x3.x, w3.x, acc); acc = fmaf(x3.y, w3.y, acc);
        }
    } else {
        const int s0 = (sp * K) / splits;
        const int s1 = ((sp + 1) * K) / splits;
        for (int c = s0 + tid; c < s1; c += 128) {
            acc = fmaf(__bfloat162float(xr[c]), __bfloat162float(wr[c]), acc);
        }
    }
    acc = nc_warp_sum(acc);
    __shared__ float sw[4];
    if (lane == 0) sw[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = __fadd_rn(__fadd_rn(sw[0], sw[1]), __fadd_rn(sw[2], sw[3]));
        if (splits == 1) {
            if (Y_f32) Y_f32[(size_t)m * N + n] = add_inplace ? __fadd_rn(Y_f32[(size_t)m * N + n], tot) : tot;
            if (Y_bf16) Y_bf16[(size_t)m * N + n] = __float2bfloat16_rn(tot);
        } else {
            part[((size_t)m * N + n) * splits + sp] = tot;
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void nemochonk_bf16_splitk_combine(
        const float* __restrict__ part, __nv_bfloat16* __restrict__ Y_bf16, float* __restrict__ Y_f32,
        int M, int N, int splits, int add_inplace) {
    NC_PDL_ENTRY();
    const int n = blockIdx.x * 128 + threadIdx.x;
    const int m = (int)blockIdx.y;
    if (n >= N || m >= M) return;
    const float* row_p = part + ((size_t)m * N + n) * splits;
    float acc = row_p[0];
    for (int sp = 1; sp < splits; ++sp) acc = __fadd_rn(acc, row_p[sp]);
    if (Y_f32) Y_f32[(size_t)m * N + n] = add_inplace ? __fadd_rn(Y_f32[(size_t)m * N + n], acc) : acc;
    if (Y_bf16) Y_bf16[(size_t)m * N + n] = __float2bfloat16_rn(acc);
}

// 7f. Inline-Unpack Lossless Bf12B32 TC Prefill (`BM=128 x BN=64`, double-buffered cp.async.cg,
//     2D CTA swizzling, 0 DRAM strip_bf16 bounce!) (`ST-GEMM-027`, `ST-PTX-013`).
#define NC_PF_AROW 80
__device__ __forceinline__ void nc_cp16_pred(void* smem, const void* src, bool pred) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(smem);
    const int nb = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sa), "l"(src), "r"(nb));
}

template <int OUT_MODE>
__device__ __forceinline__ void nc_bf12_prefill_tc_body(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, void* __restrict__ Y_raw,
        int M, int K, int N, int K_stride, float clamp_c) {
    const int ntiles = (N + 15) >> 4;
    const int m_blks = (M + 127) >> 7;
    const int n_blks = (ntiles + 3) >> 2;
    const int linear = (int)blockIdx.y * (int)gridDim.x + (int)blockIdx.x;
    constexpr int SW_N = 4;
    const int grp_sz = m_blks * SW_N;
    const int grp = linear / grp_sz;
    const int rem = linear - grp * grp_sz;
    const int first_n = grp * SW_N;
    const int w_n = min(SW_N, n_blks - first_n);
    const int m_blk = rem / w_n;
    const int n_blk = first_n + (rem - m_blk * w_n);
    const int r0 = m_blk * 128;
    const int tile0 = n_blk * 4;
    if (r0 >= M || tile0 >= ntiles) return;

    // 26.0 KiB static SMEM (`2 x (10 KiB A + 3 KiB W12)`) -> 2 CTAs/SM
    __shared__ __align__(16) uint8_t sA[2][128 * NC_PF_AROW];
    __shared__ __align__(16) uint8_t sB[2][4 * 768];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int wm = warp >> 2;   // 0..1 -> 64 rows each (4 x m16)
    const int wn = warp & 3;    // 0..3 -> 16 cols (`tile0 + wn`)
    const int tile = tile0 + wn;
    const bool valid_tile = (tile < ntiles);
    const int e0 = valid_tile ? __ldg(esc_off + tile) : 0;
    const int e1 = valid_tile ? __ldg(esc_off + tile + 1) : 0;
    const uint32_t eb_m1 = eb - 1u;
    const int G = K >> 5;

    auto issue = [&](int g, int stg) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = tid + 256 * i;
            const int r = c >> 2, part = c & 3;
            const int row = min(r0 + r, M - 1);
            nc_cp16_pred(sA[stg] + r * NC_PF_AROW + part * 16, X + (size_t)row * K_stride + g * 32 + part * 8, true);
        }
        if (tid < 192) {
            const int tl = tid / 48;
            const int off16 = tid - tl * 48;
            const bool vt = (tile0 + tl) < ntiles;
            const uint8_t* src = vt ? (W12 + ((size_t)(tile0 + tl) * G + g) * 768 + off16 * 16) : W12;
            nc_cp16_pred(sB[stg] + tl * 768 + off16 * 16, src, vt);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float acc[4][2][4];
    #pragma unroll
    for (int a = 0; a < 4; ++a)
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[a][h][r] = 0.0f;

    if (G > 0) issue(0, 0);
    for (int g = 0; g < G; ++g) {
        const int stg = g & 1;
        if (g + 1 < G) {
            issue(g + 1, stg ^ 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        if (valid_tile) {
            const uint8_t* bp = sB[stg] + wn * 768;
            const uint4 sm = *reinterpret_cast<const uint4*>(bp + lane * 16);
            const uint2 en = *reinterpret_cast<const uint2*>(bp + 512 + lane * 8);
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            const uint4 b0 = (e0 == e1)
                ? nc_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1)
                : nc_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
            const uint4 b1 = (e0 == e1)
                ? nc_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1)
                : nc_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                const int ra = wm * 64 + 16 * a + gid;
                const uint4 xa = *reinterpret_cast<const uint4*>(sA[stg] + ra * NC_PF_AROW + tig * 16);
                const uint4 xb = *reinterpret_cast<const uint4*>(sA[stg] + (ra + 8) * NC_PF_AROW + tig * 16);
                nc_bf12_group_pair(acc[a][0], acc[a][1], xa, xb, b0, b1);
            }
        }
        __syncthreads();
    }

    if (!valid_tile) return;
    const int n0 = tile * 16 + 2 * tig;
    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        nc_dense_store_pair<OUT_MODE, true>(
            Y_raw, M, N, r0 + wm * 64 + 16 * a, gid, n0, acc[a][0], acc[a][1], clamp_c);
    }
}

#define NC_BF12_PF_TC(TAG, MODE) \
extern "C" __global__ __launch_bounds__(256, 2) void nemochonk_bf12_prefill_tc_##TAG( \
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off, \
        const uint64_t* __restrict__ esc_kv, uint32_t eb, \
        const uint16_t* __restrict__ X, void* __restrict__ Y, \
        int M, int K, int N, int K_stride, float clamp_c) { \
    NC_PDL_ENTRY(); \
    nc_bf12_prefill_tc_body<MODE>(W12, esc_off, esc_kv, eb, X, Y, M, K, N, K_stride, clamp_c); \
}
NC_BF12_PF_TC(bf16, 0)
NC_BF12_PF_TC(f32, 1)
NC_BF12_PF_TC(relu2, 2)
NC_BF12_PF_TC(f32_add, 3)
#undef NC_BF12_PF_TC

// 7g. Mid-Batch `M = 33..64` Inline-Unpack Bf12B32 TC (`BM=64 x BN=64`, 16.0 KiB SMEM -> 3 CTAs/SM!) (`ST-GEMM-026`).
template <int OUT_MODE>
__device__ __forceinline__ void nc_bf12_prefill_tc_m64_body(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, void* __restrict__ Y_raw,
        int M, int K, int N, int K_stride, float clamp_c) {
    const int ntiles = (N + 15) >> 4;
    const int m_blk = (int)blockIdx.y;
    const int n_blk = (int)blockIdx.x;
    const int r0 = m_blk * 64;
    const int tile0 = n_blk * 4;
    if (r0 >= M || tile0 >= ntiles) return;

    __shared__ __align__(16) uint8_t sA[2][64 * NC_PF_AROW];
    __shared__ __align__(16) uint8_t sB[2][4 * 768];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int wm = warp >> 2;   // 0..1 -> 32 rows each (2 x m16)
    const int wn = warp & 3;    // 0..3 -> 16 cols (`tile0 + wn`)
    const int tile = tile0 + wn;
    const bool valid_tile = (tile < ntiles);
    const int e0 = valid_tile ? __ldg(esc_off + tile) : 0;
    const int e1 = valid_tile ? __ldg(esc_off + tile + 1) : 0;
    const uint32_t eb_m1 = eb - 1u;
    const int G = K >> 5;

    auto issue = [&](int g, int stg) {
        const int r = tid >> 2, part = tid & 3;
        const int row = min(r0 + r, M - 1);
        nc_cp16_pred(sA[stg] + r * NC_PF_AROW + part * 16, X + (size_t)row * K_stride + g * 32 + part * 8, true);
        if (tid < 192) {
            const int tl = tid / 48;
            const int off16 = tid - tl * 48;
            const bool vt = (tile0 + tl) < ntiles;
            const uint8_t* src = vt ? (W12 + ((size_t)(tile0 + tl) * G + g) * 768 + off16 * 16) : W12;
            nc_cp16_pred(sB[stg] + tl * 768 + off16 * 16, src, vt);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float acc[2][2][4];
    #pragma unroll
    for (int a = 0; a < 2; ++a)
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[a][h][r] = 0.0f;

    if (G > 0) issue(0, 0);
    for (int g = 0; g < G; ++g) {
        const int stg = g & 1;
        if (g + 1 < G) {
            issue(g + 1, stg ^ 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        if (valid_tile) {
            const uint8_t* bp = sB[stg] + wn * 768;
            const uint4 sm = *reinterpret_cast<const uint4*>(bp + lane * 16);
            const uint2 en = *reinterpret_cast<const uint2*>(bp + 512 + lane * 8);
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            const uint4 b0 = (e0 == e1)
                ? nc_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1)
                : nc_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
            const uint4 b1 = (e0 == e1)
                ? nc_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1)
                : nc_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
            #pragma unroll
            for (int a = 0; a < 2; ++a) {
                const int ra = wm * 32 + 16 * a + gid;
                const uint4 xa = *reinterpret_cast<const uint4*>(sA[stg] + ra * NC_PF_AROW + tig * 16);
                const uint4 xb = *reinterpret_cast<const uint4*>(sA[stg] + (ra + 8) * NC_PF_AROW + tig * 16);
                nc_bf12_group_pair(acc[a][0], acc[a][1], xa, xb, b0, b1);
            }
        }
        __syncthreads();
    }

    if (!valid_tile) return;
    const int n0 = tile * 16 + 2 * tig;
    #pragma unroll
    for (int a = 0; a < 2; ++a) {
        nc_dense_store_pair<OUT_MODE, true>(
            Y_raw, M, N, r0 + wm * 32 + 16 * a, gid, n0, acc[a][0], acc[a][1], clamp_c);
    }
}

#define NC_BF12_PF_M64(TAG, MODE) \
extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_bf12_prefill_tc_m64_##TAG( \
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off, \
        const uint64_t* __restrict__ esc_kv, uint32_t eb, \
        const uint16_t* __restrict__ X, void* __restrict__ Y, \
        int M, int K, int N, int K_stride, float clamp_c) { \
    NC_PDL_ENTRY(); \
    nc_bf12_prefill_tc_m64_body<MODE>(W12, esc_off, esc_kv, eb, X, Y, M, K, N, K_stride, clamp_c); \
}
NC_BF12_PF_M64(bf16, 0)
NC_BF12_PF_M64(f32, 1)
NC_BF12_PF_M64(relu2, 2)
NC_BF12_PF_M64(f32_add, 3)
#undef NC_BF12_PF_M64

// =============================================================================
// 8. Exact 0-ULP 16-Segment Cauchy-Schwarz Bf12 Greedy LM Head (`ST-SAMP-002`)
//    - Build table once at init from W12: [ntiles, 16 rows, 16 segments] FP16 ceil
//      upper bounds (`8 MiB` at V=262144 -> fits comfortably in L2/VRAM).
//    - Runtime `M <= 4` pure greedy (`T=0`, no logprobs/penalties/schema/eos):
//      seed common tokens (tiles 0..seed_tiles-1), reduce seed max + compute
//      `x_seg[M, 16]`, then skip ~85-95% of tiles with exact Cauchy-Schwarz
//      guarantee (`argmax` is 0-ULP identical to brute force!).
// =============================================================================
__device__ __forceinline__ unsigned int nc_f32_to_ord(float f) {
    unsigned int u = __float_as_uint(f);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}
__device__ __forceinline__ float nc_ord_to_f32(unsigned int u) {
    u = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : (~u);
    return __uint_as_float(u);
}
__device__ __forceinline__ unsigned long long nc_cs_pack(float v, uint32_t gid) {
    return ((unsigned long long)nc_f32_to_ord(v) << 32) | (unsigned long long)(~gid & 0xFFFFFFFFu);
}
__device__ __forceinline__ uint32_t nc_cs_unpack_id(unsigned long long p) {
    return (uint32_t)(~(uint32_t)(p & 0xFFFFFFFFu));
}
__device__ __forceinline__ float nc_cs_unpack_val(unsigned long long p) {
    return nc_ord_to_f32((unsigned int)(p >> 32));
}

// Build [ntiles, 16 rows, 16 segs] FP16 ceil norms from packed Bf12 W12.
// grid: (ntiles, 16, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_bf12_build_cs_table(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        __half* __restrict__ cs_norms, int K, int N) {
    NC_PDL_ENTRY();
    const int tile = (int)blockIdx.x;
    const int seg = (int)blockIdx.y;
    const int ntiles = (N + 15) >> 4;
    if (tile >= ntiles || seg >= 16) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int G = K >> 5;
    const int g0 = (seg * G) >> 4;
    const int g1 = ((seg + 1) * G) >> 4;
    const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
    const uint32_t eb_m1 = eb - 1u;
    const uint8_t* wt = W12 + (size_t)tile * G * 768;

    float sq_lo = 0.0f, sq_hi = 0.0f;
    for (int g = g0 + warp; g < g1; g += 8) {
        const uint8_t* bg = wt + (size_t)g * 768;
        const uint4 sm = nc_ldw4_ef(bg + lane * 16);
        const uint2 en = nc_ldw2_ef(bg + 512 + lane * 8);
        const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
        const uint4 b0 = (e0 == e1)
            ? nc_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1)
            : nc_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
        const uint4 b1 = (e0 == e1)
            ? nc_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1)
            : nc_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u);
        auto sum_sq = [&](uint4 q) {
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&q);
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(p[i]);
                s = fmaf(f.x, f.x, s); s = fmaf(f.y, f.y, s);
            }
            return s;
        };
        sq_lo += sum_sq(b0);
        sq_hi += sum_sq(b1);
    }
    sq_lo += __shfl_xor_sync(0xFFFFFFFFu, sq_lo, 1);
    sq_lo += __shfl_xor_sync(0xFFFFFFFFu, sq_lo, 2);
    sq_hi += __shfl_xor_sync(0xFFFFFFFFu, sq_hi, 1);
    sq_hi += __shfl_xor_sync(0xFFFFFFFFu, sq_hi, 2);

    __shared__ float s_w[8][16];
    if (tig == 0) {
        s_w[warp][gid]     = sq_lo;
        s_w[warp][gid + 8] = sq_hi;
    }
    __syncthreads();
    if (tid < 16) {
        float tot = s_w[0][tid];
        #pragma unroll
        for (int w = 1; w < 8; ++w) tot += s_w[w][tid];
        const float nrm = sqrtf(tot) * 1.0005f;
        __half h = __float2half_rn(nrm);
        unsigned short bits = __half_as_ushort(h);
        if (__half2float(h) < nrm && (bits & 0x7FFFu) < 0x7BFFu) {
            bits += 1;
        }
        const int r_abs = tile * 16 + tid;
        cs_norms[(size_t)tile * 256 + tid * 16 + seg] = (r_abs < N) ? __ushort_as_half(bits) : __float2half_rn(0.0f);
    }
}

__device__ __forceinline__ void nc_bf12_tile_argmax_commit(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X, int tile, int M, int K, int N,
        unsigned long long* __restrict__ dst_u64, int dst_stride, bool is_seed) {
    __shared__ float red[8][32][8];
    __shared__ unsigned long long sm_pack[4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int G = K >> 5;
    const int g0 = (warp * G) >> 3, g1 = ((warp + 1) * G) >> 3;
    const int ta = min(gid, M - 1);
    const uint16_t* xa = X + (size_t)ta * K + 8 * tig;
    const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
    const uint32_t eb_m1 = eb - 1u;
    const uint8_t* wt = W12 + (size_t)tile * G * 768;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
    if (e0 == e1) {
        for (int g = g0; g < g1; ++g) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = nc_ldw4_ef(bg + lane * 16);
            const uint2 en = nc_ldw2_ef(bg + 512 + lane * 8);
            const uint4 a = nc_lda4(xa + g * 32);
            nc_bf12_group_pair(acc0, acc1, a, a,
                nc_bf12_dec8_fast(make_uint2(sm.x, sm.y), en.x, eb_m1),
                nc_bf12_dec8_fast(make_uint2(sm.z, sm.w), en.y, eb_m1));
        }
    } else {
        for (int g = g0; g < g1; ++g) {
            const uint8_t* bg = wt + (size_t)g * 768;
            const uint4 sm = nc_ldw4_ef(bg + lane * 16);
            const uint2 en = nc_ldw2_ef(bg + 512 + lane * 8);
            const uint4 a = nc_lda4(xa + g * 32);
            const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)lane << 3);
            nc_bf12_group_pair(acc0, acc1, a, a,
                nc_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb),
                nc_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u));
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) { red[warp][lane][r] = acc0[r]; red[warp][lane][4 + r] = acc1[r]; }
    __syncthreads();
    if (warp == 0) {
        float s0 = red[0][lane][0], s1 = red[0][lane][1], s2 = red[0][lane][4], s3 = red[0][lane][5];
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            s0 = __fadd_rn(s0, red[j][lane][0]); s1 = __fadd_rn(s1, red[j][lane][1]);
            s2 = __fadd_rn(s2, red[j][lane][4]); s3 = __fadd_rn(s3, red[j][lane][5]);
        }
        const int n0 = tile * 16 + 2 * tig;
        const int n1 = n0 + 8;
        float bv = -INFINITY; uint32_t bi = 0xFFFFFFFFu;
        auto chk = [&](float v, int col) {
            if (col < N && (v > bv || (v == bv && (uint32_t)col < bi))) { bv = v; bi = (uint32_t)col; }
        };
        chk(s0, n0); chk(s1, n0 + 1); chk(s2, n1); chk(s3, n1 + 1);
        #pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (tig == 0 && gid < M) {
            sm_pack[gid] = nc_cs_pack(bv, bi);
        }
    }
    __syncthreads();
    const int tid = (int)threadIdx.x;
    if (tid < M) {
        const unsigned long long cand = sm_pack[tid];
        if (is_seed) {
            dst_u64[(size_t)tile * dst_stride + tid] = cand;
        } else {
            if (cand > *reinterpret_cast<const volatile unsigned long long*>(&dst_u64[tid])) {
                atomicMax(&dst_u64[tid], cand);
            }
        }
    }
}

// Step 1: seed first `seed_tiles` (`<= 128`) tiles + compute `x_seg[M, 16]` upper-bound norms.
// grid: (seed_tiles, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_bf12_cs_seed(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const uint16_t* __restrict__ X,
        unsigned long long* __restrict__ seed_part, // [seed_tiles, M]
        float* __restrict__ g_x_seg,                // [M, 16]
        int seed_tiles, int M, int K, int N) {
    NC_PDL_ENTRY();
    const int tile = (int)blockIdx.x;
    if (tile >= seed_tiles) return;
    if (tile == 0) {
        // Compute x_seg[m, seg] in warp `m` / seg
        const int tid = threadIdx.x;
        const int G = K >> 5;
        const uint16_t* xu = reinterpret_cast<const uint16_t*>(X);
        if (tid < M * 16) {
            const int m = tid >> 4, seg = tid & 15;
            const int k0 = ((seg * G) >> 4) * 32;
            const int k1 = (((seg + 1) * G) >> 4) * 32;
            float sq = 0.0f;
            for (int k = k0; k < k1; ++k) {
                const float v = __bfloat162float(__ushort_as_bfloat16(xu[(size_t)m * K + k]));
                sq = fmaf(v, v, sq);
            }
            g_x_seg[m * 16 + seg] = sqrtf(sq) * 1.001f + 1e-4f;
        }
    }
    nc_bf12_tile_argmax_commit(W12, esc_off, esc_kv, eb, X, tile, M, K, N, seed_part, M, true);
}

// Step 2: reduce `seed_tiles` into initialized `g_best_u64[M]`.
// grid: (1, 1, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void nemochonk_bf12_cs_seed_reduce(
        const unsigned long long* __restrict__ seed_part,
        unsigned long long* __restrict__ g_best_u64,
        int seed_tiles, int M) {
    NC_PDL_ENTRY();
    const int tid = threadIdx.x;
    for (int m = 0; m < M; ++m) {
        unsigned long long best = 0ull;
        if (tid < seed_tiles) {
            best = seed_part[(size_t)tid * M + m];
        } else {
            best = nc_cs_pack(-INFINITY, 0xFFFFFFFFu);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const unsigned long long ov = __shfl_xor_sync(0xFFFFFFFFu, best, o);
            if (ov > best) best = ov;
        }
        __shared__ unsigned long long sw[4];
        if ((tid & 31) == 0) sw[tid >> 5] = best;
        __syncthreads();
        if (tid == 0) {
            unsigned long long g = sw[0];
            for (int w = 1; w < 4; ++w) if (sw[w] > g) g = sw[w];
            g_best_u64[m] = g;
        }
        __syncthreads();
    }
}

// Step 3: Prune & scan remaining tiles with strict 0-ULP Cauchy-Schwarz guarantee + unpack argmax.
// grid: (ntiles - seed_tiles, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_bf12_cs_prune_argmax(
        const uint8_t* __restrict__ W12, const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv, uint32_t eb,
        const __half* __restrict__ cs_norms,
        const uint16_t* __restrict__ X,
        const float* __restrict__ g_x_seg,
        unsigned long long* __restrict__ g_best_u64,
        int seed_tiles, int M, int K, int N) {
    NC_PDL_ENTRY();
    const int tile = seed_tiles + (int)blockIdx.x;
    const int ntiles = (N + 15) >> 4;
    if (tile >= ntiles) return;

    const int tid = threadIdx.x;
    const int r = tid >> 4;
    const int seg = tid & 15;
    const float w_cs = __half2float(__ldg(&cs_norms[(size_t)tile * 256 + tid]));

    __shared__ int sm_need;
    if (tid == 0) sm_need = 0;
    __syncthreads();

    bool row_live = false;
    for (int m = 0; m < M; ++m) {
        const unsigned long long gb = *reinterpret_cast<const volatile unsigned long long*>(&g_best_u64[m]);
        const float best_v = nc_cs_unpack_val(gb);
        float ub = w_cs * __ldg(&g_x_seg[m * 16 + seg]);
        ub += __shfl_xor_sync(0xFFFFFFFFu, ub, 1);
        ub += __shfl_xor_sync(0xFFFFFFFFu, ub, 2);
        ub += __shfl_xor_sync(0xFFFFFFFFu, ub, 4);
        ub += __shfl_xor_sync(0xFFFFFFFFu, ub, 8);
        if (seg == 0 && (tile * 16 + r) < N && (ub * 1.0002f + 1e-3f) >= best_v) {
            row_live = true;
        }
    }
    if (__any_sync(0xFFFFFFFFu, row_live)) {
        atomicExch(&sm_need, 1);
    }
    __syncthreads();
    if (sm_need == 0) return;

    nc_bf12_tile_argmax_commit(W12, esc_off, esc_kv, eb, X, tile, M, K, N, g_best_u64, 0, false);
}

extern "C" __global__ __launch_bounds__(32) void nemochonk_bf12_cs_unpack_argmax(
        const unsigned long long* __restrict__ g_best_u64,
        int32_t* __restrict__ out_ids,
        float* __restrict__ out_vals,
        uint32_t* __restrict__ ar_pack_dst,
        int M, int v0_solo) {
    NC_PDL_ENTRY();
    const int tid = threadIdx.x;
    if (tid < M) {
        const unsigned long long p = g_best_u64[tid];
        const uint32_t gid = nc_cs_unpack_id(p) + (uint32_t)v0_solo;
        const float val = nc_cs_unpack_val(p);
        if (out_ids) out_ids[tid] = (int32_t)gid;
        if (out_vals) out_vals[tid] = val;
        if (ar_pack_dst) {
            ar_pack_dst[2 * tid] = gid;
            ar_pack_dst[2 * tid + 1] = __float_as_uint(val);
        }
    }
}

// =============================================================================
// 9. Sites 2/3/4: Dense / Shared / MTP ReLU^2 == 0 Col-Sparse W2 (BF16 col-major)
//    Zero-atomic F13 split-K (`grid: (ceil(N / 128), 1, splits)`, `block: 128`).
// =============================================================================
template <int MAX_M, int OUT_MODE>
__device__ __forceinline__ void nc_dense_w2_col_sparse_body(
        const uint16_t* __restrict__ W2_col,
        const uint32_t* __restrict__ alive_mask,
        const __nv_bfloat16* __restrict__ X,
        void* __restrict__ Y_raw,
        float* __restrict__ part,
        int* __restrict__ sk_done,
        int M, int K, int N) {
    __shared__ uint16_t s_x[MAX_M][256];
    __shared__ uint16_t s_live[256];
    __shared__ int s_nlive;
    __shared__ float s_wred[4][128];

    const int tile = (int)blockIdx.x;
    const int ntiles = (N + 127) >> 7;
    const int n0 = tile * 128;
    const int sp = (int)blockIdx.z;
    const int splits = (int)gridDim.z;
    if (tile >= ntiles || n0 >= N) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int k_beg = (sp * K) / splits;
    const int k_end = ((sp + 1) * K) / splits;

    float acc0[MAX_M], acc1[MAX_M], acc2[MAX_M], acc3[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc0[m] = 0.0f; acc1[m] = 0.0f; acc2[m] = 0.0f; acc3[m] = 0.0f;
    }

    const uint16_t* xu = reinterpret_cast<const uint16_t*>(X);
    const int c_off = lane * 4;
    const bool col_full = (n0 + c_off + 3) < N;
    const bool col_any  = (n0 + c_off) < N;

    for (int k0 = k_beg; k0 < k_end; k0 += 256) {
        const int ck = min(256, k_end - k0);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            for (int c = tid; c < ck; c += 128) {
                s_x[m][c] = __ldg(xu + (size_t)m * K + k0 + c);
            }
        }
        if (tid == 0) s_nlive = 0;
        __syncthreads();

        // Compact non-zero columns in [k0, k0 + ck) cooperatively across the 4 warps
        for (int idx = tid; idx < ck; idx += 128) {
            const int gk = k0 + idx;
            const uint32_t aw = alive_mask ? __ldg(alive_mask + (gk >> 5)) : 0xFFFFFFFFu;
            bool nz = ((aw >> (gk & 31)) & 1u) != 0u;
            if (nz) {
                bool any_m = false;
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M && (s_x[m][idx] & 0x7FFFu) != 0u) any_m = true;
                }
                nz = any_m;
            }
            if (nz) {
                const int pos = atomicAdd(&s_nlive, 1);
                s_live[pos] = (uint16_t)idx;
            }
        }
        __syncthreads();
        const int nlive = s_nlive;

        if (col_full) {
            for (int i = warp; i < nlive; i += 4) {
                const int c_loc = (int)s_live[i];
                const int k_abs = k0 + c_loc;
                const uint2 w4 = nc_ldw2_ef(W2_col + (size_t)k_abs * N + n0 + c_off);
                const float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.x));
                const float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.y));
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m >= M) break;
                    const float hv = __bfloat162float(__ushort_as_bfloat16(s_x[m][c_loc]));
                    acc0[m] = fmaf(hv, wf0.x, acc0[m]);
                    acc1[m] = fmaf(hv, wf0.y, acc1[m]);
                    acc2[m] = fmaf(hv, wf1.x, acc2[m]);
                    acc3[m] = fmaf(hv, wf1.y, acc3[m]);
                }
            }
        } else if (col_any) {
            for (int i = warp; i < nlive; i += 4) {
                const int c_loc = (int)s_live[i];
                const int k_abs = k0 + c_loc;
                const uint16_t* wr = W2_col + (size_t)k_abs * N + n0 + c_off;
                const float w0 = ((n0 + c_off + 0) < N) ? __bfloat162float(__ushort_as_bfloat16(__ldg(wr + 0))) : 0.0f;
                const float w1 = ((n0 + c_off + 1) < N) ? __bfloat162float(__ushort_as_bfloat16(__ldg(wr + 1))) : 0.0f;
                const float w2 = ((n0 + c_off + 2) < N) ? __bfloat162float(__ushort_as_bfloat16(__ldg(wr + 2))) : 0.0f;
                const float w3 = ((n0 + c_off + 3) < N) ? __bfloat162float(__ushort_as_bfloat16(__ldg(wr + 3))) : 0.0f;
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m >= M) break;
                    const float hv = __bfloat162float(__ushort_as_bfloat16(s_x[m][c_loc]));
                    acc0[m] = fmaf(hv, w0, acc0[m]);
                    acc1[m] = fmaf(hv, w1, acc1[m]);
                    acc2[m] = fmaf(hv, w2, acc2[m]);
                    acc3[m] = fmaf(hv, w3, acc3[m]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        s_wred[warp][c_off + 0] = acc0[m];
        s_wred[warp][c_off + 1] = acc1[m];
        s_wred[warp][c_off + 2] = acc2[m];
        s_wred[warp][c_off + 3] = acc3[m];
        __syncthreads();
        if (tid < 128 && (n0 + tid) < N) {
            const float sum = __fadd_rn(
                __fadd_rn(s_wred[0][tid], s_wred[1][tid]),
                __fadd_rn(s_wred[2][tid], s_wred[3][tid]));
            if (splits == 1) {
                nc_emit_scalar_out<OUT_MODE>(Y_raw, m, n0 + tid, N, sum, 0.0f);
            } else {
                const size_t p_idx = ((size_t)tile * splits + sp) * ((size_t)MAX_M * 128) + (size_t)m * 128 + tid;
                part[p_idx] = sum;
            }
        }
        __syncthreads();
    }
    if (splits <= 1) return;

    __threadfence();
    __shared__ int sm_last;
    if (tid == 0) {
        const int prev = atomicAdd(sk_done + tile, 1);
        const int last = (prev + 1 == splits) ? 1 : 0;
        if (last) sk_done[tile] = 0;
        sm_last = last;
    }
    __syncthreads();
    if (!sm_last) return;

    if ((n0 + tid) < N) {
        const size_t stride_sp = (size_t)MAX_M * 128;
        const size_t base = (size_t)tile * splits * stride_sp + tid;
        for (int m = 0; m < M; ++m) {
            float tot = part[base + (size_t)m * 128];
            for (int ssp = 1; ssp < splits; ++ssp) {
                tot = __fadd_rn(tot, part[base + (size_t)ssp * stride_sp + (size_t)m * 128]);
            }
            nc_emit_scalar_out<OUT_MODE>(Y_raw, m, n0 + tid, N, tot, 0.0f);
        }
    }
    __syncthreads();
    const size_t tile_base = (size_t)tile * splits * ((size_t)MAX_M * 128);
    const size_t total_floats = (size_t)splits * MAX_M * 128;
    for (size_t off = (size_t)tid * 32; off < total_floats; off += 128u * 32u) {
        nc_l2_discard_128b(part + tile_base + off);
    }
}

#define NC_DENSE_W2_COL_INST(MM, TAG, MODE) \
extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_dense_w2_col_sparse_m##MM##_##TAG( \
        const uint16_t* __restrict__ W2_col, \
        const uint32_t* __restrict__ alive_mask, \
        const __nv_bfloat16* __restrict__ X, \
        void* __restrict__ Y_raw, \
        float* __restrict__ part, \
        int* __restrict__ sk_done, \
        int M, int K, int N) { \
    NC_PDL_ENTRY(); \
    nc_dense_w2_col_sparse_body<MM, MODE>(W2_col, alive_mask, X, Y_raw, part, sk_done, M, K, N); \
}
NC_DENSE_W2_COL_INST(1, bf16, 0)
NC_DENSE_W2_COL_INST(1, f32, 1)
NC_DENSE_W2_COL_INST(1, f32_add, 3)
NC_DENSE_W2_COL_INST(4, bf16, 0)
NC_DENSE_W2_COL_INST(4, f32, 1)
NC_DENSE_W2_COL_INST(4, f32_add, 3)
NC_DENSE_W2_COL_INST(8, bf16, 0)
NC_DENSE_W2_COL_INST(8, f32, 1)
NC_DENSE_W2_COL_INST(8, f32_add, 3)
#undef NC_DENSE_W2_COL_INST

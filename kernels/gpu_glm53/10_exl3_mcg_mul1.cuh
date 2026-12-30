#pragma once
// gpu_glm53/10_exl3_mcg_mul1.cuh — EXL3 Trellis GEMV/GEMM & Grouped K4 MoE + BF16 GEMM for GLM-5.3 & GLM-5.3-Flash.
//
// Supports BOTH EXL3 codebooks via `cb` parameter:
//   - cb = 1: MCG  (0xCBAC1FED, wrldsuksgo2mars/GLM-5.3-EXL3-K4-MC)
//   - cb = 2: MUL1 (0x83DCD12D, wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-MUL1)

#define G53X_MCG  0xCBAC1FEDu
#define G53X_MUL1 0x83DCD12Du

template <int CB>
__device__ __forceinline__ uint16_t g53x_dq_val(unsigned idx) {
    if constexpr (CB == 1) {
        unsigned x = idx * G53X_MCG;
        asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x));
        const __half lo = __ushort_as_half((unsigned short)(x & 0xFFFFu));
        const __half hi = __ushort_as_half((unsigned short)(x >> 16));
        return (uint16_t)__half_as_ushort(__hadd(lo, hi));
    } else {
        const unsigned sum = __dp4a(idx * G53X_MUL1, 0x01010101u, 0x00006400u);
        const __half h = __ushort_as_half((unsigned short)sum);
        return (uint16_t)__half_as_ushort(
            __hfma(h, __ushort_as_half((unsigned short)0x1EEE), __ushort_as_half((unsigned short)0xC931)));
    }
}

__device__ __forceinline__ unsigned g53x_dq_idx(unsigned lo, unsigned hi, int sf) {
    return __funnelshift_r(lo, hi, (unsigned)sf) & 0xFFFFu;
}

__device__ __forceinline__ void g53x_had128(float v[4], int lane) {
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int len = 1 << s;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if ((r & len) == 0) {
                const float a = v[r], b = v[r + len];
                v[r] = __fadd_rn(a, b);
                v[r + len] = __fsub_rn(a, b);
            }
        }
    }
    #pragma unroll
    for (int s = 2; s < 7; ++s) {
        const unsigned mask = 1u << (s - 2);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float t = __shfl_xor_sync(0xFFFFFFFFu, v[r], mask);
            v[r] = (lane & mask) ? __fsub_rn(t, v[r]) : __fadd_rn(t, v[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) v[r] = __fmul_rn(v[r], 0.08838834764831845f);
}

__device__ __forceinline__ void g53x_cp16(unsigned dst_smem, const void* src_glob) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_smem), "l"(src_glob) : "memory");
}

__device__ __forceinline__ unsigned g53x_ld_cg(const uint32_t* p) {
    unsigned v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

// 1a. EXL3 input Hadamard-128 prep: out_f16[row, k] = fp16(H128(x_bf16[row, :] * suh_f16[:]))
// grid: (K / 128, M), block: 32
extern "C" __global__ __launch_bounds__(32) void glm53_exl3_prep_h128(
        const __nv_bfloat16* __restrict__ x,
        const __half* __restrict__ suh,
        __half* __restrict__ out,
        int M, int K) {
    GLM53_PDL_ENTRY();
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    if (row >= M) return;
    const int lane = threadIdx.x;
    const int base = blk * 128 + lane * 4;
    const __nv_bfloat16* xr = x + (size_t)row * K + base;
    float v[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        v[r] = __fmul_rn(__bfloat162float(xr[r]), __half2float(suh[base + r]));
    }
    g53x_had128(v, lane);
    __half* yr = out + (size_t)row * K + base;
    #pragma unroll
    for (int r = 0; r < 4; ++r) yr[r] = __float2half_rn(v[r]);
}

// 1b. EXL3 output Hadamard-128 + svh post (with grid split-K plane reduction):
// grid: (N / 128, M), block: 32
extern "C" __global__ __launch_bounds__(32) void glm53_exl3_post_h128(
        const float* __restrict__ y_raw,
        const __half* __restrict__ svh,
        __nv_bfloat16* __restrict__ out,
        int M, int N, int g_splits) {
    GLM53_PDL_ENTRY();
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    if (row >= M) return;
    const int lane = threadIdx.x;
    const int base = blk * 128 + lane * 4;
    const size_t plane_stride = (size_t)M * N;
    const size_t off = (size_t)row * N + base;
    float v[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) v[r] = y_raw[off + r];
    for (int g = 1; g < g_splits; ++g) {
        const float* yg = y_raw + (size_t)g * plane_stride + off;
        #pragma unroll
        for (int r = 0; r < 4; ++r) v[r] = __fadd_rn(v[r], yg[r]);
    }
    g53x_had128(v, lane);
    __nv_bfloat16* dst = out + off;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        dst[r] = __float2bfloat16_rn(__fmul_rn(v[r], __half2float(svh[base + r])));
    }
}

struct G53xSlots { int i0[8]; int i1[8]; int sf[8]; };

template <int KA>
__device__ __forceinline__ void g53x_slots(int lane, G53xSlots& S) {
    constexpr int WR = 8 * KA;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r = 2 * (lane & 3) + (s & 1) + 8 * (s >> 1);
            const int c = 8 * h + (lane >> 2);
            const int l = 8 * ((c >> 1) & 3) + ((r & 7) >> 1);
            const int t = 8 * l + (r & 1) + 2 * ((r >> 3) & 1) + 4 * (c >> 3) + 32 * (c & 1);
            const int b1 = (t + 257) * KA;
            const int i0 = (b1 - 16) >> 5;
            const int i1 = (b1 - 1) >> 5;
            S.i0[h * 4 + s] = i0 % WR;
            S.i1[h * 4 + s] = i1 % WR;
            S.sf[h * 4 + s] = ((i1 + 1) << 5) - b1;
        }
    }
}

template <int KA, int CB>
__device__ __forceinline__ void g53x_gemm_tile16_sk(
        const uint32_t* __restrict__ trellis_u32,
        const __half* __restrict__ A,
        float* __restrict__ C,
        float* __restrict__ s_red,
        int M, int N, int K, int m0, int n_tile, int g_idx, int g_splits) {
    const int kslot = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int nb = N >> 4;
    const int nkb = K >> 4;
    constexpr int WR = 8 * KA;
    const size_t kstride = (size_t)nb * WR;

    const int g_chunk = (nkb + g_splits - 1) / g_splits;
    const int g0 = g_idx * g_chunk;
    const int g1 = (g0 + g_chunk < nkb) ? (g0 + g_chunk) : nkb;
    const int g_len = (g1 > g0) ? (g1 - g0) : 0;

    const int w_chunk = (g_len + 3) >> 2;
    const int k0 = g0 + kslot * w_chunk;
    const int k1 = (k0 + w_chunk < g1) ? (k0 + w_chunk) : g1;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    const int r0 = m0 + gid;
    const int r1 = m0 + gid + 8;
    const bool ok0 = (r0 < M);
    const bool ok1 = (r1 < M);

    if (n_tile < nb && k0 < k1) {
        G53xSlots S;
        g53x_slots<KA>(lane, S);

        const uint32_t* ring = trellis_u32 + ((size_t)k0 * nb + n_tile) * WR;
        const __half* ap0 = A + (size_t)(ok0 ? r0 : 0) * K + tig * 2;
        const __half* ap1 = A + (size_t)(ok1 ? r1 : 0) * K + tig * 2;

        int kb = k0;
        for (; kb + 1 < k1; kb += 2) {
            unsigned lo0[8], hi0[8], lo1[8], hi1[8];
            const uint32_t* ring1 = ring + kstride;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                lo0[q] = g53x_ld_cg(&ring[S.i1[q]]);
                hi0[q] = g53x_ld_cg(&ring[S.i0[q]]);
            }
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                lo1[q] = g53x_ld_cg(&ring1[S.i1[q]]);
                hi1[q] = g53x_ld_cg(&ring1[S.i0[q]]);
            }
            ring = ring1 + kstride;

            unsigned bf0[2][2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned w0 = g53x_dq_val<CB>(g53x_dq_idx(lo0[h * 4 + 0], hi0[h * 4 + 0], S.sf[h * 4 + 0]));
                const unsigned w1 = g53x_dq_val<CB>(g53x_dq_idx(lo0[h * 4 + 1], hi0[h * 4 + 1], S.sf[h * 4 + 1]));
                const unsigned w2 = g53x_dq_val<CB>(g53x_dq_idx(lo0[h * 4 + 2], hi0[h * 4 + 2], S.sf[h * 4 + 2]));
                const unsigned w3 = g53x_dq_val<CB>(g53x_dq_idx(lo0[h * 4 + 3], hi0[h * 4 + 3], S.sf[h * 4 + 3]));
                bf0[h][0] = w0 | (w1 << 16);
                bf0[h][1] = w2 | (w3 << 16);
            }
            const int koff0 = kb << 4;
            const uint32_t a0 = ok0 ? *(const uint32_t*)(ap0 + koff0) : 0u;
            const uint32_t a1 = ok1 ? *(const uint32_t*)(ap1 + koff0) : 0u;
            const uint32_t a2 = ok0 ? *(const uint32_t*)(ap0 + koff0 + 8) : 0u;
            const uint32_t a3 = ok1 ? *(const uint32_t*)(ap1 + koff0 + 8) : 0u;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[h][0]), "+f"(acc[h][1]), "+f"(acc[h][2]), "+f"(acc[h][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bf0[h][0]), "r"(bf0[h][1]));
            }

            unsigned bf1[2][2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned w0 = g53x_dq_val<CB>(g53x_dq_idx(lo1[h * 4 + 0], hi1[h * 4 + 0], S.sf[h * 4 + 0]));
                const unsigned w1 = g53x_dq_val<CB>(g53x_dq_idx(lo1[h * 4 + 1], hi1[h * 4 + 1], S.sf[h * 4 + 1]));
                const unsigned w2 = g53x_dq_val<CB>(g53x_dq_idx(lo1[h * 4 + 2], hi1[h * 4 + 2], S.sf[h * 4 + 2]));
                const unsigned w3 = g53x_dq_val<CB>(g53x_dq_idx(lo1[h * 4 + 3], hi1[h * 4 + 3], S.sf[h * 4 + 3]));
                bf1[h][0] = w0 | (w1 << 16);
                bf1[h][1] = w2 | (w3 << 16);
            }
            const int koff1 = (kb + 1) << 4;
            const uint32_t b0 = ok0 ? *(const uint32_t*)(ap0 + koff1) : 0u;
            const uint32_t b1 = ok1 ? *(const uint32_t*)(ap1 + koff1) : 0u;
            const uint32_t b2 = ok0 ? *(const uint32_t*)(ap0 + koff1 + 8) : 0u;
            const uint32_t b3 = ok1 ? *(const uint32_t*)(ap1 + koff1 + 8) : 0u;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[h][0]), "+f"(acc[h][1]), "+f"(acc[h][2]), "+f"(acc[h][3])
                    : "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(bf1[h][0]), "r"(bf1[h][1]));
            }
        }
        if (kb < k1) {
            unsigned lo[8], hi[8];
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                lo[q] = g53x_ld_cg(&ring[S.i1[q]]);
                hi[q] = g53x_ld_cg(&ring[S.i0[q]]);
            }
            unsigned bf[2][2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned w0 = g53x_dq_val<CB>(g53x_dq_idx(lo[h * 4 + 0], hi[h * 4 + 0], S.sf[h * 4 + 0]));
                const unsigned w1 = g53x_dq_val<CB>(g53x_dq_idx(lo[h * 4 + 1], hi[h * 4 + 1], S.sf[h * 4 + 1]));
                const unsigned w2 = g53x_dq_val<CB>(g53x_dq_idx(lo[h * 4 + 2], hi[h * 4 + 2], S.sf[h * 4 + 2]));
                const unsigned w3 = g53x_dq_val<CB>(g53x_dq_idx(lo[h * 4 + 3], hi[h * 4 + 3], S.sf[h * 4 + 3]));
                bf[h][0] = w0 | (w1 << 16);
                bf[h][1] = w2 | (w3 << 16);
            }
            const int koff = kb << 4;
            const uint32_t a0 = ok0 ? *(const uint32_t*)(ap0 + koff) : 0u;
            const uint32_t a1 = ok1 ? *(const uint32_t*)(ap1 + koff) : 0u;
            const uint32_t a2 = ok0 ? *(const uint32_t*)(ap0 + koff + 8) : 0u;
            const uint32_t a3 = ok1 ? *(const uint32_t*)(ap1 + koff + 8) : 0u;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[h][0]), "+f"(acc[h][1]), "+f"(acc[h][2]), "+f"(acc[h][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bf[h][0]), "r"(bf[h][1]));
            }
        }
    }

    const int base_off = (kslot * 8) * 32 + lane;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) s_red[base_off + (h * 4 + r) * 32] = acc[h][r];
    }
    __syncthreads();
    if (kslot != 0 || n_tile >= nb) return;
    #pragma unroll
    for (int j = 1; j < 4; ++j) {
        const int w_off = (j * 8) * 32 + lane;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[h][r] = __fadd_rn(acc[h][r], s_red[w_off + (h * 4 + r) * 32]);
        }
    }

    float* Cg = C + (size_t)g_idx * M * N;
    const int cbase = n_tile * 16 + tig * 2;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int col = cbase + h * 8;
        if (ok0) {
            Cg[(size_t)r0 * N + col + 0] = acc[h][0];
            Cg[(size_t)r0 * N + col + 1] = acc[h][1];
        }
        if (ok1) {
            Cg[(size_t)r1 * N + col + 0] = acc[h][2];
            Cg[(size_t)r1 * N + col + 1] = acc[h][3];
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void glm53_exl3_dense_gemm_k6(
        const uint32_t* __restrict__ trellis_u32,
        const __half* __restrict__ A_h128,
        float* __restrict__ C_raw,
        int M, int N, int K, int cb, int g_splits) {
    GLM53_PDL_ENTRY();
    __shared__ float s_red[4 * 8 * 32];
    const int n_tile = blockIdx.x;
    const int m0 = blockIdx.y * 16;
    const int g_idx = blockIdx.z;
    if (n_tile * 16 >= N || m0 >= M || g_idx >= g_splits) return;
    if (cb == 1) {
        g53x_gemm_tile16_sk<6, 1>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits);
    } else {
        g53x_gemm_tile16_sk<6, 2>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits);
    }
}

// BM=32 single-fetch split-K EXL3 Dense GEMM (M = 17..=32): reads trellis ONCE across two 16-row tiles!
template <int KA, int CB>
__device__ __forceinline__ void g53x_gemm_tile16_sk_m32(
        const uint32_t* __restrict__ trellis_u32,
        const __half* __restrict__ A,
        float* __restrict__ C,
        float* __restrict__ s_red_lo,
        float* __restrict__ s_red_hi,
        int M, int N, int K, int m0, int n_tile, int g_idx, int g_splits) {
    const int kslot = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int nb = N >> 4;
    const int nkb = K >> 4;
    constexpr int WR = 8 * KA;
    const size_t kstride = (size_t)nb * WR;

    const int g_chunk = (nkb + g_splits - 1) / g_splits;
    const int g0 = g_idx * g_chunk;
    const int g1 = (g0 + g_chunk < nkb) ? (g0 + g_chunk) : nkb;
    const int g_len = (g1 > g0) ? (g1 - g0) : 0;

    const int w_chunk = (g_len + 3) >> 2;
    const int k0 = g0 + kslot * w_chunk;
    const int k1 = (k0 + w_chunk < g1) ? (k0 + w_chunk) : g1;

    float acc_lo[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float acc_hi[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    const int r0 = m0 + gid;
    const int r1 = m0 + gid + 8;
    const int r2 = m0 + 16 + gid;
    const int r3 = m0 + 24 + gid;
    const bool ok0 = (r0 < M), ok1 = (r1 < M);
    const bool has_hi = (m0 + 16 < M);
    const bool ok2 = (r2 < M), ok3 = (r3 < M);

    if (n_tile < nb && k0 < k1) {
        G53xSlots S;
        g53x_slots<KA>(lane, S);
        const uint32_t* ring = trellis_u32 + ((size_t)k0 * nb + n_tile) * WR;
        const __half* ap0 = A + (size_t)(ok0 ? r0 : 0) * K + tig * 2;
        const __half* ap1 = A + (size_t)(ok1 ? r1 : 0) * K + tig * 2;
        const __half* ap2 = A + (size_t)(ok2 ? r2 : 0) * K + tig * 2;
        const __half* ap3 = A + (size_t)(ok3 ? r3 : 0) * K + tig * 2;

        for (int kb = k0; kb < k1; ++kb, ring += kstride) {
            unsigned lo[8], hi[8];
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                lo[q] = g53x_ld_cg(&ring[S.i1[q]]);
                hi[q] = g53x_ld_cg(&ring[S.i0[q]]);
            }
            unsigned bf[2][2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned w0 = g53x_dq_val<CB>(g53x_dq_idx(lo[h * 4 + 0], hi[h * 4 + 0], S.sf[h * 4 + 0]));
                const unsigned w1 = g53x_dq_val<CB>(g53x_dq_idx(lo[h * 4 + 1], hi[h * 4 + 1], S.sf[h * 4 + 1]));
                const unsigned w2 = g53x_dq_val<CB>(g53x_dq_idx(lo[h * 4 + 2], hi[h * 4 + 2], S.sf[h * 4 + 2]));
                const unsigned w3 = g53x_dq_val<CB>(g53x_dq_idx(lo[h * 4 + 3], hi[h * 4 + 3], S.sf[h * 4 + 3]));
                bf[h][0] = w0 | (w1 << 16);
                bf[h][1] = w2 | (w3 << 16);
            }
            const int koff = kb << 4;
            const uint32_t a0 = ok0 ? *(const uint32_t*)(ap0 + koff) : 0u;
            const uint32_t a1 = ok1 ? *(const uint32_t*)(ap1 + koff) : 0u;
            const uint32_t a2 = ok0 ? *(const uint32_t*)(ap0 + koff + 8) : 0u;
            const uint32_t a3 = ok1 ? *(const uint32_t*)(ap1 + koff + 8) : 0u;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc_lo[h][0]), "+f"(acc_lo[h][1]), "+f"(acc_lo[h][2]), "+f"(acc_lo[h][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bf[h][0]), "r"(bf[h][1]));
            }
            if (has_hi) {
                const uint32_t b0 = ok2 ? *(const uint32_t*)(ap2 + koff) : 0u;
                const uint32_t b1 = ok3 ? *(const uint32_t*)(ap3 + koff) : 0u;
                const uint32_t b2 = ok2 ? *(const uint32_t*)(ap2 + koff + 8) : 0u;
                const uint32_t b3 = ok3 ? *(const uint32_t*)(ap3 + koff + 8) : 0u;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc_hi[h][0]), "+f"(acc_hi[h][1]), "+f"(acc_hi[h][2]), "+f"(acc_hi[h][3])
                        : "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(bf[h][0]), "r"(bf[h][1]));
                }
            }
        }
    }

    const int base_off = (kslot * 8) * 32 + lane;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s_red_lo[base_off + (h * 4 + r) * 32] = acc_lo[h][r];
            s_red_hi[base_off + (h * 4 + r) * 32] = acc_hi[h][r];
        }
    }
    __syncthreads();
    if (kslot != 0 || n_tile >= nb) return;
    #pragma unroll
    for (int j = 1; j < 4; ++j) {
        const int w_off = (j * 8) * 32 + lane;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc_lo[h][r] = __fadd_rn(acc_lo[h][r], s_red_lo[w_off + (h * 4 + r) * 32]);
                acc_hi[h][r] = __fadd_rn(acc_hi[h][r], s_red_hi[w_off + (h * 4 + r) * 32]);
            }
        }
    }

    float* Cg = C + (size_t)g_idx * M * N;
    const int cbase = n_tile * 16 + tig * 2;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int col = cbase + h * 8;
        if (ok0) { Cg[(size_t)r0 * N + col + 0] = acc_lo[h][0]; Cg[(size_t)r0 * N + col + 1] = acc_lo[h][1]; }
        if (ok1) { Cg[(size_t)r1 * N + col + 0] = acc_lo[h][2]; Cg[(size_t)r1 * N + col + 1] = acc_lo[h][3]; }
        if (ok2) { Cg[(size_t)r2 * N + col + 0] = acc_hi[h][0]; Cg[(size_t)r2 * N + col + 1] = acc_hi[h][1]; }
        if (ok3) { Cg[(size_t)r3 * N + col + 0] = acc_hi[h][2]; Cg[(size_t)r3 * N + col + 1] = acc_hi[h][3]; }
    }
}

extern "C" __global__ __launch_bounds__(128, 3) void glm53_exl3_dense_gemm_m32(
        const uint32_t* __restrict__ trellis_u32,
        const __half* __restrict__ A_h128,
        float* __restrict__ C_raw,
        int M, int N, int K, int bits, int cb, int g_splits) {
    GLM53_PDL_ENTRY();
    __shared__ float s_red_lo[4 * 8 * 32];
    __shared__ float s_red_hi[4 * 8 * 32];
    const int n_tile = blockIdx.x;
    const int m0 = blockIdx.y * 32;
    const int g_idx = blockIdx.z;
    if (n_tile * 16 >= N || m0 >= M || g_idx >= g_splits) return;
    if (cb == 1) {
        switch (bits) {
            case 2: g53x_gemm_tile16_sk_m32<2, 1>(trellis_u32, A_h128, C_raw, s_red_lo, s_red_hi, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 3: g53x_gemm_tile16_sk_m32<3, 1>(trellis_u32, A_h128, C_raw, s_red_lo, s_red_hi, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 4: g53x_gemm_tile16_sk_m32<4, 1>(trellis_u32, A_h128, C_raw, s_red_lo, s_red_hi, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 5: g53x_gemm_tile16_sk_m32<5, 1>(trellis_u32, A_h128, C_raw, s_red_lo, s_red_hi, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 6: g53x_gemm_tile16_sk_m32<6, 1>(trellis_u32, A_h128, C_raw, s_red_lo, s_red_hi, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 8: g53x_gemm_tile16_sk_m32<8, 1>(trellis_u32, A_h128, C_raw, s_red_lo, s_red_hi, M, N, K, m0, n_tile, g_idx, g_splits); break;
            default: break;
        }
    } else {
        switch (bits) {
            case 2: g53x_gemm_tile16_sk_m32<2, 2>(trellis_u32, A_h128, C_raw, s_red_lo, s_red_hi, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 3: g53x_gemm_tile16_sk_m32<3, 2>(trellis_u32, A_h128, C_raw, s_red_lo, s_red_hi, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 4: g53x_gemm_tile16_sk_m32<4, 2>(trellis_u32, A_h128, C_raw, s_red_lo, s_red_hi, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 5: g53x_gemm_tile16_sk_m32<5, 2>(trellis_u32, A_h128, C_raw, s_red_lo, s_red_hi, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 6: g53x_gemm_tile16_sk_m32<6, 2>(trellis_u32, A_h128, C_raw, s_red_lo, s_red_hi, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 8: g53x_gemm_tile16_sk_m32<8, 2>(trellis_u32, A_h128, C_raw, s_red_lo, s_red_hi, M, N, K, m0, n_tile, g_idx, g_splits); break;
            default: break;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 3) void glm53_exl3_dense_gemm(
        const uint32_t* __restrict__ trellis_u32,
        const __half* __restrict__ A_h128,
        float* __restrict__ C_raw,
        int M, int N, int K, int bits, int cb, int g_splits) {
    GLM53_PDL_ENTRY();
    __shared__ float s_red[4 * 8 * 32];
    const int n_tile = blockIdx.x;
    const int m0 = blockIdx.y * 16;
    const int g_idx = blockIdx.z;
    if (n_tile * 16 >= N || m0 >= M || g_idx >= g_splits) return;
    if (cb == 1) {
        switch (bits) {
            case 2: g53x_gemm_tile16_sk<2, 1>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 3: g53x_gemm_tile16_sk<3, 1>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 4: g53x_gemm_tile16_sk<4, 1>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 5: g53x_gemm_tile16_sk<5, 1>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 6: g53x_gemm_tile16_sk<6, 1>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 8: g53x_gemm_tile16_sk<8, 1>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            default: break;
        }
    } else {
        switch (bits) {
            case 2: g53x_gemm_tile16_sk<2, 2>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 3: g53x_gemm_tile16_sk<3, 2>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 4: g53x_gemm_tile16_sk<4, 2>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 5: g53x_gemm_tile16_sk<5, 2>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 6: g53x_gemm_tile16_sk<6, 2>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            case 8: g53x_gemm_tile16_sk<8, 2>(trellis_u32, A_h128, C_raw, s_red, M, N, K, m0, n_tile, g_idx, g_splits); break;
            default: break;
        }
    }
}

// =============================================================================
// High-bandwidth coalesced cp.async.cg 128-col EXL3 Dense GEMM (`M <= 16`, K=2,3,4,6)
// with fused H128 * svh -> BF16 epilogue when `g_splits == 1`!
// =============================================================================
union G53xDenseK6Smem {
    uint32_t tr[2][2 * 384];
    float out[16][128];
};

template <int KA, int CB>
__device__ __forceinline__ void g53x_dense_fast_body(
        const uint32_t* __restrict__ trellis_u32,
        const __half* __restrict__ A_h128,
        const __half* __restrict__ svh,
        float* __restrict__ C_raw,
        __nv_bfloat16* __restrict__ Y_bf16,
        G53xDenseK6Smem& smem,
        int M, int N, int K, int blk, int g_idx, int g_splits) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int nb = N >> 4;
    const int nkb = K >> 4;
    constexpr int WR = 8 * KA;
    constexpr int STEP_U32 = 8 * WR;
    constexpr int CPN = 16 * KA; // 16B chunks per kb-step
    const size_t kstride_bytes = (size_t)nb * (size_t)(WR * 4);
    const unsigned char* tr_base = reinterpret_cast<const unsigned char*>(trellis_u32)
        + (size_t)(blk * 8) * (size_t)(WR * 4);

    const int g_chunk = (nkb + g_splits - 1) / g_splits;
    const int k0 = g_idx * g_chunk;
    const int k1 = (k0 + g_chunk < nkb) ? (k0 + g_chunk) : nkb;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    const int r0 = gid;
    const int r1 = gid + 8;
    const bool ok0 = (r0 < M);
    const bool ok1 = (r1 < M);
    const __half* ap0 = A_h128 + (size_t)(ok0 ? r0 : 0) * K + tig * 2;
    const __half* ap1 = A_h128 + (size_t)(ok1 ? r1 : 0) * K + tig * 2;

    if (k0 < k1) {
        G53xSlots S;
        g53x_slots<KA>(lane, S);

        const int kk_cp = (tid >= CPN) ? 1 : 0;
        const int cc_cp = tid - kk_cp * CPN;
        const unsigned smem_base0 = (unsigned)__cvta_generic_to_shared(&smem.tr[0][0]);
        const unsigned smem_base1 = (unsigned)__cvta_generic_to_shared(&smem.tr[1][0]);

        if (tid < 2 * CPN && k0 + kk_cp < k1) {
            const unsigned char* src = tr_base + (size_t)(k0 + kk_cp) * kstride_bytes + (size_t)cc_cp * 16;
            g53x_cp16(smem_base0 + (unsigned)(tid * 16), src);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        int cur = 0;
        for (int kb = k0; kb < k1; kb += 2) {
            const int nxt = cur ^ 1;
            const bool has_nxt = (kb + 2 < k1);
            if (has_nxt) {
                if (tid < 2 * CPN && kb + 2 + kk_cp < k1) {
                    const unsigned char* src = tr_base + (size_t)(kb + 2 + kk_cp) * kstride_bytes + (size_t)cc_cp * 16;
                    g53x_cp16((nxt ? smem_base1 : smem_base0) + (unsigned)(tid * 16), src);
                }
                asm volatile("cp.async.commit_group;\n" ::: "memory");
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();

            const uint32_t* ring0 = &smem.tr[cur][warp * WR];
            unsigned bf0[2][2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned w0 = g53x_dq_val<CB>(g53x_dq_idx(ring0[S.i1[h * 4 + 0]], ring0[S.i0[h * 4 + 0]], S.sf[h * 4 + 0]));
                const unsigned w1 = g53x_dq_val<CB>(g53x_dq_idx(ring0[S.i1[h * 4 + 1]], ring0[S.i0[h * 4 + 1]], S.sf[h * 4 + 1]));
                const unsigned w2 = g53x_dq_val<CB>(g53x_dq_idx(ring0[S.i1[h * 4 + 2]], ring0[S.i0[h * 4 + 2]], S.sf[h * 4 + 2]));
                const unsigned w3 = g53x_dq_val<CB>(g53x_dq_idx(ring0[S.i1[h * 4 + 3]], ring0[S.i0[h * 4 + 3]], S.sf[h * 4 + 3]));
                bf0[h][0] = w0 | (w1 << 16);
                bf0[h][1] = w2 | (w3 << 16);
            }
            const int koff0 = kb << 4;
            const uint32_t a0 = ok0 ? *(const uint32_t*)(ap0 + koff0) : 0u;
            const uint32_t a1 = ok1 ? *(const uint32_t*)(ap1 + koff0) : 0u;
            const uint32_t a2 = ok0 ? *(const uint32_t*)(ap0 + koff0 + 8) : 0u;
            const uint32_t a3 = ok1 ? *(const uint32_t*)(ap1 + koff0 + 8) : 0u;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[h][0]), "+f"(acc[h][1]), "+f"(acc[h][2]), "+f"(acc[h][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bf0[h][0]), "r"(bf0[h][1]));
            }

            if (kb + 1 < k1) {
                const uint32_t* ring1 = &smem.tr[cur][STEP_U32 + warp * WR];
                unsigned bf1[2][2];
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const unsigned w0 = g53x_dq_val<CB>(g53x_dq_idx(ring1[S.i1[h * 4 + 0]], ring1[S.i0[h * 4 + 0]], S.sf[h * 4 + 0]));
                    const unsigned w1 = g53x_dq_val<CB>(g53x_dq_idx(ring1[S.i1[h * 4 + 1]], ring1[S.i0[h * 4 + 1]], S.sf[h * 4 + 1]));
                    const unsigned w2 = g53x_dq_val<CB>(g53x_dq_idx(ring1[S.i1[h * 4 + 2]], ring1[S.i0[h * 4 + 2]], S.sf[h * 4 + 2]));
                    const unsigned w3 = g53x_dq_val<CB>(g53x_dq_idx(ring1[S.i1[h * 4 + 3]], ring1[S.i0[h * 4 + 3]], S.sf[h * 4 + 3]));
                    bf1[h][0] = w0 | (w1 << 16);
                    bf1[h][1] = w2 | (w3 << 16);
                }
                const int koff1 = (kb + 1) << 4;
                const uint32_t b0 = ok0 ? *(const uint32_t*)(ap0 + koff1) : 0u;
                const uint32_t b1 = ok1 ? *(const uint32_t*)(ap1 + koff1) : 0u;
                const uint32_t b2 = ok0 ? *(const uint32_t*)(ap0 + koff1 + 8) : 0u;
                const uint32_t b3 = ok1 ? *(const uint32_t*)(ap1 + koff1 + 8) : 0u;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[h][0]), "+f"(acc[h][1]), "+f"(acc[h][2]), "+f"(acc[h][3])
                        : "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(bf1[h][0]), "r"(bf1[h][1]));
                }
            }
            __syncthreads();
            cur = nxt;
        }
    }

    if (g_splits == 1) {
        const int cbase = warp * 16 + tig * 2;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = cbase + h * 8;
            if (ok0) {
                smem.out[r0][col + 0] = acc[h][0];
                smem.out[r0][col + 1] = acc[h][1];
            }
            if (ok1) {
                smem.out[r1][col + 0] = acc[h][2];
                smem.out[r1][col + 1] = acc[h][3];
            }
        }
        __syncthreads();
        const int out_base = blk * 128 + lane * 4;
        for (int row = warp; row < M; row += 8) {
            float v[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) v[r] = smem.out[row][lane * 4 + r];
            g53x_had128(v, lane);
            __nv_bfloat16* dst = Y_bf16 + (size_t)row * N + out_base;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                dst[r] = __float2bfloat16_rn(__fmul_rn(v[r], __half2float(svh[out_base + r])));
            }
        }
    } else {
        float* Cg = C_raw + (size_t)g_idx * M * N;
        const int cbase = blk * 128 + warp * 16 + tig * 2;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = cbase + h * 8;
            if (ok0) {
                Cg[(size_t)r0 * N + col + 0] = acc[h][0];
                Cg[(size_t)r0 * N + col + 1] = acc[h][1];
            }
            if (ok1) {
                Cg[(size_t)r1 * N + col + 0] = acc[h][2];
                Cg[(size_t)r1 * N + col + 1] = acc[h][3];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void glm53_exl3_dense_fast(
        const uint32_t* __restrict__ trellis_u32,
        const __half* __restrict__ A_h128,
        const __half* __restrict__ svh,
        float* __restrict__ C_raw,
        __nv_bfloat16* __restrict__ Y_bf16,
        int M, int N, int K, int bits, int cb, int g_splits) {
    GLM53_PDL_ENTRY();
    __shared__ __align__(16) G53xDenseK6Smem smem;
    const int blk = blockIdx.x;
    const int g_idx = blockIdx.z;
    if (blk * 128 >= N || g_idx >= g_splits) return;
    if (cb == 1) {
        switch (bits) {
            case 2: g53x_dense_fast_body<2, 1>(trellis_u32, A_h128, svh, C_raw, Y_bf16, smem, M, N, K, blk, g_idx, g_splits); break;
            case 3: g53x_dense_fast_body<3, 1>(trellis_u32, A_h128, svh, C_raw, Y_bf16, smem, M, N, K, blk, g_idx, g_splits); break;
            case 4: g53x_dense_fast_body<4, 1>(trellis_u32, A_h128, svh, C_raw, Y_bf16, smem, M, N, K, blk, g_idx, g_splits); break;
            case 6: g53x_dense_fast_body<6, 1>(trellis_u32, A_h128, svh, C_raw, Y_bf16, smem, M, N, K, blk, g_idx, g_splits); break;
            default: break;
        }
    } else {
        switch (bits) {
            case 2: g53x_dense_fast_body<2, 2>(trellis_u32, A_h128, svh, C_raw, Y_bf16, smem, M, N, K, blk, g_idx, g_splits); break;
            case 3: g53x_dense_fast_body<3, 2>(trellis_u32, A_h128, svh, C_raw, Y_bf16, smem, M, N, K, blk, g_idx, g_splits); break;
            case 4: g53x_dense_fast_body<4, 2>(trellis_u32, A_h128, svh, C_raw, Y_bf16, smem, M, N, K, blk, g_idx, g_splits); break;
            case 6: g53x_dense_fast_body<6, 2>(trellis_u32, A_h128, svh, C_raw, Y_bf16, smem, M, N, K, blk, g_idx, g_splits); break;
            default: break;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void glm53_exl3_dense_k6_fast(
        const uint32_t* __restrict__ trellis_u32,
        const __half* __restrict__ A_h128,
        const __half* __restrict__ svh,
        float* __restrict__ C_raw,
        __nv_bfloat16* __restrict__ Y_bf16,
        int M, int N, int K, int cb, int g_splits) {
    GLM53_PDL_ENTRY();
    __shared__ __align__(16) G53xDenseK6Smem smem;
    const int blk = blockIdx.x;
    const int g_idx = blockIdx.z;
    if (blk * 128 >= N || g_idx >= g_splits) return;
    if (cb == 1) {
        g53x_dense_fast_body<6, 1>(trellis_u32, A_h128, svh, C_raw, Y_bf16, smem, M, N, K, blk, g_idx, g_splits);
    } else {
        g53x_dense_fast_body<6, 2>(trellis_u32, A_h128, svh, C_raw, Y_bf16, smem, M, N, K, blk, g_idx, g_splits);
    }
}

// =============================================================================
// Horizontal Fused-3 KDA Q/K/V EXL3-K6 (`q_proj`, `k_proj`, `v_proj` on GLM-5.3-Flash):
//   Collapses 3 preps + 3 GEMMs + 3 posts = 9 kernel launches/layer into 2 launches/layer!
// =============================================================================
extern "C" __global__ __launch_bounds__(32) void glm53_exl3_prep_h128_qkv3(
        const __nv_bfloat16* __restrict__ x,
        const __half* __restrict__ suh_q,
        const __half* __restrict__ suh_k,
        const __half* __restrict__ suh_v,
        __half* __restrict__ out3, // [3, M, K]
        int M, int K) {
    GLM53_PDL_ENTRY();
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    if (row >= M) return;
    const int lane = threadIdx.x;
    const int base = blk * 128 + lane * 4;
    const __nv_bfloat16* xr = x + (size_t)row * K + base;
    float xv[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) xv[r] = __bfloat162float(xr[r]);

    const size_t plane = (size_t)M * K;
    const size_t off = (size_t)row * K + base;

    float vq[4], vk[4], vv[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        vq[r] = __fmul_rn(xv[r], __half2float(suh_q[base + r]));
        vk[r] = __fmul_rn(xv[r], __half2float(suh_k[base + r]));
        vv[r] = __fmul_rn(xv[r], __half2float(suh_v[base + r]));
    }
    g53x_had128(vq, lane);
    g53x_had128(vk, lane);
    g53x_had128(vv, lane);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        out3[0 * plane + off + r] = __float2half_rn(vq[r]);
        out3[1 * plane + off + r] = __float2half_rn(vk[r]);
        out3[2 * plane + off + r] = __float2half_rn(vv[r]);
    }
}

// grid: (N_each / 128, 3, 1), block: 256 (M <= 16, g_splits == 1 fused epilogue!)
extern "C" __global__ __launch_bounds__(256, 3) void glm53_exl3_dense_k6_fast_qkv3(
        const uint32_t* __restrict__ tr_q,
        const uint32_t* __restrict__ tr_k,
        const uint32_t* __restrict__ tr_v,
        const __half* __restrict__ A_qkv3, // [3, M, K]
        const __half* __restrict__ svh_q,
        const __half* __restrict__ svh_k,
        const __half* __restrict__ svh_v,
        __nv_bfloat16* __restrict__ Y_q,
        __nv_bfloat16* __restrict__ Y_k,
        __nv_bfloat16* __restrict__ Y_v,
        int M, int N_each, int K, int cb) {
    GLM53_PDL_ENTRY();
    __shared__ __align__(16) G53xDenseK6Smem smem;
    const int blk = blockIdx.x;
    const int which = blockIdx.y; // 0, 1, 2
    if (blk * 128 >= N_each || which >= 3) return;

    const uint32_t* tr = (which == 0) ? tr_q : ((which == 1) ? tr_k : tr_v);
    const __half* svh = (which == 0) ? svh_q : ((which == 1) ? svh_k : svh_v);
    __nv_bfloat16* y_dst = (which == 0) ? Y_q : ((which == 1) ? Y_k : Y_v);
    const __half* a_src = A_qkv3 + (size_t)which * (size_t)M * (size_t)K;

    if (cb == 1) {
        g53x_dense_fast_body<6, 1>(tr, a_src, svh, nullptr, y_dst, smem, M, N_each, K, blk, 0, 1);
    } else {
        g53x_dense_fast_body<6, 2>(tr, a_src, svh, nullptr, y_dst, smem, M, N_each, K, blk, 0, 1);
    }
}

// =============================================================================
// Multi-row M=64 EXL3 Dense GEMM for prefill (`M >= 32`): 4x weight reuse!
// grid: ((N/16 + 3)/4, (M + 63)/64), block: 128
// =============================================================================
template <int KA, int CB>
__device__ __forceinline__ void g53x_gemm_m64(
        const uint32_t* __restrict__ trellis_u32,
        const __half* __restrict__ A,
        float* __restrict__ C,
        int M, int N, int K, int m0, int n_tile) {
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int nb = N >> 4;
    const int nkb = K >> 4;
    constexpr int WR = 8 * KA;
    const size_t kstride = (size_t)nb * WR;

    float acc[4][2][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt)
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[mt][h][r] = 0.0f;

    G53xSlots S;
    g53x_slots<KA>(lane, S);
    const uint32_t* ring = trellis_u32 + (size_t)n_tile * WR;

    for (int kb = 0; kb < nkb; ++kb, ring += kstride) {
        unsigned lo[8], hi[8];
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            lo[q] = g53x_ld_cg(&ring[S.i1[q]]);
            hi[q] = g53x_ld_cg(&ring[S.i0[q]]);
        }
        unsigned bf[2][2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const unsigned w0 = g53x_dq_val<CB>(g53x_dq_idx(lo[h * 4 + 0], hi[h * 4 + 0], S.sf[h * 4 + 0]));
            const unsigned w1 = g53x_dq_val<CB>(g53x_dq_idx(lo[h * 4 + 1], hi[h * 4 + 1], S.sf[h * 4 + 1]));
            const unsigned w2 = g53x_dq_val<CB>(g53x_dq_idx(lo[h * 4 + 2], hi[h * 4 + 2], S.sf[h * 4 + 2]));
            const unsigned w3 = g53x_dq_val<CB>(g53x_dq_idx(lo[h * 4 + 3], hi[h * 4 + 3], S.sf[h * 4 + 3]));
            bf[h][0] = w0 | (w1 << 16);
            bf[h][1] = w2 | (w3 << 16);
        }
        const int koff = (kb << 4) + tig * 2;
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int r0 = m0 + mt * 16 + gid;
            const int r1 = r0 + 8;
            const uint32_t a0 = (r0 < M) ? *(const uint32_t*)(A + (size_t)r0 * K + koff) : 0u;
            const uint32_t a1 = (r1 < M) ? *(const uint32_t*)(A + (size_t)r1 * K + koff) : 0u;
            const uint32_t a2 = (r0 < M) ? *(const uint32_t*)(A + (size_t)r0 * K + koff + 8) : 0u;
            const uint32_t a3 = (r1 < M) ? *(const uint32_t*)(A + (size_t)r1 * K + koff + 8) : 0u;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[mt][h][0]), "+f"(acc[mt][h][1]), "+f"(acc[mt][h][2]), "+f"(acc[mt][h][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bf[h][0]), "r"(bf[h][1]));
            }
        }
    }

    const int cbase = n_tile * 16 + tig * 2;
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int r0 = m0 + mt * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = cbase + h * 8;
            if (r0 < M) {
                C[(size_t)r0 * N + col + 0] = acc[mt][h][0];
                C[(size_t)r0 * N + col + 1] = acc[mt][h][1];
            }
            if (r1 < M) {
                C[(size_t)r1 * N + col + 0] = acc[mt][h][2];
                C[(size_t)r1 * N + col + 1] = acc[mt][h][3];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void glm53_exl3_dense_gemm_m64(
        const uint32_t* __restrict__ trellis_u32,
        const __half* __restrict__ A_h128,
        float* __restrict__ C_raw,
        int M, int N, int K, int bits, int cb) {
    GLM53_PDL_ENTRY();
    const int warp = threadIdx.x >> 5;
    const int n_tile = blockIdx.x * 4 + warp;
    const int m0 = blockIdx.y * 64;
    if (n_tile * 16 >= N || m0 >= M) return;
    if (cb == 1) {
        switch (bits) {
            case 2: g53x_gemm_m64<2, 1>(trellis_u32, A_h128, C_raw, M, N, K, m0, n_tile); break;
            case 3: g53x_gemm_m64<3, 1>(trellis_u32, A_h128, C_raw, M, N, K, m0, n_tile); break;
            case 4: g53x_gemm_m64<4, 1>(trellis_u32, A_h128, C_raw, M, N, K, m0, n_tile); break;
            case 5: g53x_gemm_m64<5, 1>(trellis_u32, A_h128, C_raw, M, N, K, m0, n_tile); break;
            case 6: g53x_gemm_m64<6, 1>(trellis_u32, A_h128, C_raw, M, N, K, m0, n_tile); break;
            case 8: g53x_gemm_m64<8, 1>(trellis_u32, A_h128, C_raw, M, N, K, m0, n_tile); break;
            default: break;
        }
    } else {
        switch (bits) {
            case 2: g53x_gemm_m64<2, 2>(trellis_u32, A_h128, C_raw, M, N, K, m0, n_tile); break;
            case 3: g53x_gemm_m64<3, 2>(trellis_u32, A_h128, C_raw, M, N, K, m0, n_tile); break;
            case 4: g53x_gemm_m64<4, 2>(trellis_u32, A_h128, C_raw, M, N, K, m0, n_tile); break;
            case 5: g53x_gemm_m64<5, 2>(trellis_u32, A_h128, C_raw, M, N, K, m0, n_tile); break;
            case 6: g53x_gemm_m64<6, 2>(trellis_u32, A_h128, C_raw, M, N, K, m0, n_tile); break;
            case 8: g53x_gemm_m64<8, 2>(trellis_u32, A_h128, C_raw, M, N, K, m0, n_tile); break;
            default: break;
        }
    }
}

// =============================================================================
// EXL3 Routed MoE Kernels (EP-sharded experts [e0, e1), E=256/288, topk=8):
//   - Fused w1 + w3 input Hadamard prep (`glm53_exl3_moe_prep_w13`)
//   - Single-token decode projections (`glm53_exl3_moe_w13_proj`, `glm53_exl3_moe_proj`)
//   - Expert-centric deduplicated routing compaction (`glm53_exl3_moe_plan`)
//   - High-bandwidth coalesced cp.async.cg 128-col EXL3-K4 Grouped MoE (`glm53_exl3_moe_w13_grouped_k4`,
//     `glm53_exl3_moe_w2_grouped_k4`) + generic `bits=2..6` grouped fallback
//   - Fused SwiGLU (with `swiglu_limit`) + w2 input Hadamard prep (`glm53_exl3_moe_swiglu_prep_w2`)
//   - Deterministic zero-atomic output reduction directly to BF16 (`glm53_exl3_moe_post_reduce_bf16`)
// =============================================================================

// grid: (D / 128, M * topk, 2), block: 32
extern "C" __global__ __launch_bounds__(32) void glm53_exl3_moe_prep_w13(
        const __nv_bfloat16* __restrict__ x_in,
        const int* __restrict__ topk_ids,
        const __half* const* __restrict__ suh1_ptrs,
        const __half* const* __restrict__ suh3_ptrs,
        __half* __restrict__ out1_h128,
        __half* __restrict__ out3_h128,
        int M, int topk, int D, int e0, int e1) {
    GLM53_PDL_ENTRY();
    const int blk = blockIdx.x;
    const int pair = blockIdx.y;
    const int is_w3 = blockIdx.z;
    if (pair >= M * topk) return;
    const int eid = topk_ids[pair];
    if (eid < e0 || eid >= e1) return;
    const int row = pair / topk;
    const int lane = threadIdx.x;
    const int base = blk * 128 + lane * 4;
    const __half* suh = (is_w3 ? suh3_ptrs : suh1_ptrs)[eid - e0];
    const __nv_bfloat16* xr = x_in + (size_t)row * D + base;
    float v[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) v[r] = __fmul_rn(__bfloat162float(xr[r]), __half2float(suh[base + r]));
    g53x_had128(v, lane);
    __half* yr = (is_w3 ? out3_h128 : out1_h128) + (size_t)pair * D + base;
    #pragma unroll
    for (int r = 0; r < 4; ++r) yr[r] = __float2half_rn(v[r]);
}

// Single-token decode w1+w3 projection (`M = 1`): grid: (I / 16, total_pairs, 2), block: 128
extern "C" __global__ __launch_bounds__(128, 3) void glm53_exl3_moe_w13_proj(
        const uint32_t* const* __restrict__ w1_tr_ptrs,
        const uint32_t* const* __restrict__ w3_tr_ptrs,
        const int* __restrict__ topk_ids,
        const __half* __restrict__ A1_h128,
        const __half* __restrict__ A3_h128,
        float* __restrict__ G_raw,
        float* __restrict__ U_raw,
        int total_pairs, int I, int D, int e0, int e1, int bits, int cb) {
    GLM53_PDL_ENTRY();
    __shared__ float s_red[4 * 8 * 32];
    const int n_tile = blockIdx.x;
    const int pair = blockIdx.y;
    const int is_w3 = blockIdx.z;
    if (n_tile * 16 >= I || pair >= total_pairs) return;
    const int eid = topk_ids[pair];
    if (eid < e0 || eid >= e1) return;
    const uint32_t* tr = (is_w3 ? w3_tr_ptrs : w1_tr_ptrs)[eid - e0];
    const __half* ap = (is_w3 ? A3_h128 : A1_h128) + (size_t)pair * D;
    float* cp = (is_w3 ? U_raw : G_raw) + (size_t)pair * I;
    if (cb == 1) {
        switch (bits) {
            case 2: g53x_gemm_tile16_sk<2, 1>(tr, ap, cp, s_red, 1, I, D, 0, n_tile, 0, 1); break;
            case 3: g53x_gemm_tile16_sk<3, 1>(tr, ap, cp, s_red, 1, I, D, 0, n_tile, 0, 1); break;
            case 4: g53x_gemm_tile16_sk<4, 1>(tr, ap, cp, s_red, 1, I, D, 0, n_tile, 0, 1); break;
            case 5: g53x_gemm_tile16_sk<5, 1>(tr, ap, cp, s_red, 1, I, D, 0, n_tile, 0, 1); break;
            case 6: g53x_gemm_tile16_sk<6, 1>(tr, ap, cp, s_red, 1, I, D, 0, n_tile, 0, 1); break;
            default: break;
        }
    } else {
        switch (bits) {
            case 2: g53x_gemm_tile16_sk<2, 2>(tr, ap, cp, s_red, 1, I, D, 0, n_tile, 0, 1); break;
            case 3: g53x_gemm_tile16_sk<3, 2>(tr, ap, cp, s_red, 1, I, D, 0, n_tile, 0, 1); break;
            case 4: g53x_gemm_tile16_sk<4, 2>(tr, ap, cp, s_red, 1, I, D, 0, n_tile, 0, 1); break;
            case 5: g53x_gemm_tile16_sk<5, 2>(tr, ap, cp, s_red, 1, I, D, 0, n_tile, 0, 1); break;
            case 6: g53x_gemm_tile16_sk<6, 2>(tr, ap, cp, s_red, 1, I, D, 0, n_tile, 0, 1); break;
            default: break;
        }
    }
}

// Single-token decode w2 projection (`M = 1`): grid: (D / 16, total_pairs), block: 128
extern "C" __global__ __launch_bounds__(128, 3) void glm53_exl3_moe_proj(
        const uint32_t* const* __restrict__ trellis_ptrs,
        const int* __restrict__ topk_ids,
        const __half* __restrict__ A_h128,
        float* __restrict__ C_raw,
        int total_pairs, int N, int K, int e0, int e1, int bits, int cb) {
    GLM53_PDL_ENTRY();
    __shared__ float s_red[4 * 8 * 32];
    const int n_tile = blockIdx.x;
    const int pair = blockIdx.y;
    if (n_tile * 16 >= N || pair >= total_pairs) return;
    const int eid = topk_ids[pair];
    if (eid < e0 || eid >= e1) return;
    const uint32_t* tr = trellis_ptrs[eid - e0];
    const __half* ap = A_h128 + (size_t)pair * K;
    float* cp = C_raw + (size_t)pair * N;
    if (cb == 1) {
        switch (bits) {
            case 2: g53x_gemm_tile16_sk<2, 1>(tr, ap, cp, s_red, 1, N, K, 0, n_tile, 0, 1); break;
            case 3: g53x_gemm_tile16_sk<3, 1>(tr, ap, cp, s_red, 1, N, K, 0, n_tile, 0, 1); break;
            case 4: g53x_gemm_tile16_sk<4, 1>(tr, ap, cp, s_red, 1, N, K, 0, n_tile, 0, 1); break;
            case 5: g53x_gemm_tile16_sk<5, 1>(tr, ap, cp, s_red, 1, N, K, 0, n_tile, 0, 1); break;
            case 6: g53x_gemm_tile16_sk<6, 1>(tr, ap, cp, s_red, 1, N, K, 0, n_tile, 0, 1); break;
            default: break;
        }
    } else {
        switch (bits) {
            case 2: g53x_gemm_tile16_sk<2, 2>(tr, ap, cp, s_red, 1, N, K, 0, n_tile, 0, 1); break;
            case 3: g53x_gemm_tile16_sk<3, 2>(tr, ap, cp, s_red, 1, N, K, 0, n_tile, 0, 1); break;
            case 4: g53x_gemm_tile16_sk<4, 2>(tr, ap, cp, s_red, 1, N, K, 0, n_tile, 0, 1); break;
            case 5: g53x_gemm_tile16_sk<5, 2>(tr, ap, cp, s_red, 1, N, K, 0, n_tile, 0, 1); break;
            case 6: g53x_gemm_tile16_sk<6, 2>(tr, ap, cp, s_red, 1, N, K, 0, n_tile, 0, 1); break;
            default: break;
        }
    }
}

// CUDA-graph-safe routing compaction (n_loc <= 512): 1 block x 256 threads
extern "C" __global__ __launch_bounds__(256) void glm53_exl3_moe_plan(
        const int* __restrict__ topk_ids,
        int* __restrict__ sorted_pairs,
        int* __restrict__ tile_loc,
        int* __restrict__ tile_start,
        int* __restrict__ tile_len,
        int* __restrict__ out_ntiles,
        int total_pairs, int e0, int e1, int max_tiles) {
    GLM53_PDL_ENTRY();
    const int n_loc = e1 - e0;
    __shared__ int s_cnt[512];
    __shared__ int s_cur[512];
    const int tid = threadIdx.x;
    for (int i = tid; i < n_loc; i += 256) s_cnt[i] = 0;
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int eid = topk_ids[p];
        if (eid >= e0 && eid < e1) atomicAdd(&s_cnt[eid - e0], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        int nt = 0;
        for (int loc = 0; loc < n_loc; ++loc) {
            const int c = s_cnt[loc];
            s_cur[loc] = off;
            if (c > 0) {
                for (int st = 0; st < c; st += 16) {
                    if (nt < max_tiles) {
                        const int len = (c - st < 16) ? (c - st) : 16;
                        tile_loc[nt] = loc;
                        tile_start[nt] = off + st;
                        tile_len[nt] = len;
                        nt++;
                    }
                }
                off += c;
            }
        }
        out_ntiles[0] = nt;
    }
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int eid = topk_ids[p];
        if (eid >= e0 && eid < e1) {
            const int dst = atomicAdd(&s_cur[eid - e0], 1);
            sorted_pairs[dst] = p;
        }
    }
}

// Coalesced cp.async.cg 128-col EXL3 Grouped MoE body (`KA in {2, 3, 4, 6}`, `WR = 8 * KA` u32/tile):
template <int KA, int CB>
__device__ __forceinline__ void g53x_moe_fast_body(
        const uint32_t* __restrict__ trellis_u32,
        const __half* __restrict__ A_pairs,
        float* __restrict__ C_pairs,
        const int* __restrict__ s_pairs,
        uint32_t (&s_tr)[2][2 * 384],
        int len, int N, int K, int blk) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int nb = N >> 4;
    const int nkb = K >> 4;
    constexpr int WR = 8 * KA;
    constexpr int STEP_U32 = 8 * WR;
    constexpr int CPN = 16 * KA;
    const size_t kstride_bytes = (size_t)nb * (size_t)(WR * 4);
    const unsigned char* tr_base = reinterpret_cast<const unsigned char*>(trellis_u32)
        + (size_t)(blk * 8) * (size_t)(WR * 4);

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    const bool ok0 = (gid < len);
    const bool ok1 = (gid + 8 < len);
    const int p0 = ok0 ? s_pairs[gid] : 0;
    const int p1 = ok1 ? s_pairs[gid + 8] : 0;
    const __half* ap0 = A_pairs + (size_t)p0 * K + tig * 2;
    const __half* ap1 = A_pairs + (size_t)p1 * K + tig * 2;

    if (nkb > 0) {
        G53xSlots S;
        g53x_slots<KA>(lane, S);

        const int kk_cp = (tid >= CPN) ? 1 : 0;
        const int cc_cp = tid - kk_cp * CPN;
        const unsigned smem_base0 = (unsigned)__cvta_generic_to_shared(&s_tr[0][0]);
        const unsigned smem_base1 = (unsigned)__cvta_generic_to_shared(&s_tr[1][0]);

        if (tid < 2 * CPN && kk_cp < nkb) {
            const unsigned char* src = tr_base + (size_t)kk_cp * kstride_bytes + (size_t)cc_cp * 16;
            g53x_cp16(smem_base0 + (unsigned)(tid * 16), src);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        int cur = 0;
        for (int kb = 0; kb < nkb; kb += 2) {
            const int nxt = cur ^ 1;
            const bool has_nxt = (kb + 2 < nkb);
            if (has_nxt) {
                if (tid < 2 * CPN && kb + 2 + kk_cp < nkb) {
                    const unsigned char* src = tr_base + (size_t)(kb + 2 + kk_cp) * kstride_bytes + (size_t)cc_cp * 16;
                    g53x_cp16((nxt ? smem_base1 : smem_base0) + (unsigned)(tid * 16), src);
                }
                asm volatile("cp.async.commit_group;\n" ::: "memory");
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                if (kb + s < nkb) {
                    const uint32_t* ring = &s_tr[cur][s * STEP_U32 + warp * WR];
                    unsigned bf[2][2];
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const unsigned w0 = g53x_dq_val<CB>(g53x_dq_idx(ring[S.i1[h * 4 + 0]], ring[S.i0[h * 4 + 0]], S.sf[h * 4 + 0]));
                        const unsigned w1 = g53x_dq_val<CB>(g53x_dq_idx(ring[S.i1[h * 4 + 1]], ring[S.i0[h * 4 + 1]], S.sf[h * 4 + 1]));
                        const unsigned w2 = g53x_dq_val<CB>(g53x_dq_idx(ring[S.i1[h * 4 + 2]], ring[S.i0[h * 4 + 2]], S.sf[h * 4 + 2]));
                        const unsigned w3 = g53x_dq_val<CB>(g53x_dq_idx(ring[S.i1[h * 4 + 3]], ring[S.i0[h * 4 + 3]], S.sf[h * 4 + 3]));
                        bf[h][0] = w0 | (w1 << 16);
                        bf[h][1] = w2 | (w3 << 16);
                    }
                    const int koff = (kb + s) << 4;
                    const uint32_t a0 = ok0 ? *(const uint32_t*)(ap0 + koff) : 0u;
                    const uint32_t a1 = ok1 ? *(const uint32_t*)(ap1 + koff) : 0u;
                    const uint32_t a2 = ok0 ? *(const uint32_t*)(ap0 + koff + 8) : 0u;
                    const uint32_t a3 = ok1 ? *(const uint32_t*)(ap1 + koff + 8) : 0u;
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[h][0]), "+f"(acc[h][1]), "+f"(acc[h][2]), "+f"(acc[h][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bf[h][0]), "r"(bf[h][1]));
                    }
                }
            }
            __syncthreads();
            cur = nxt;
        }
    }

    const int cbase = blk * 128 + warp * 16 + tig * 2;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int col = cbase + h * 8;
        if (ok0) {
            C_pairs[(size_t)p0 * N + col + 0] = acc[h][0];
            C_pairs[(size_t)p0 * N + col + 1] = acc[h][1];
        }
        if (ok1) {
            C_pairs[(size_t)p1 * N + col + 0] = acc[h][2];
            C_pairs[(size_t)p1 * N + col + 1] = acc[h][3];
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void glm53_exl3_moe_w13_grouped_fast(
        const uint32_t* const* __restrict__ w1_tr_ptrs,
        const uint32_t* const* __restrict__ w3_tr_ptrs,
        const int* __restrict__ sorted_pairs,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const __half* __restrict__ A1_h128,
        const __half* __restrict__ A3_h128,
        float* __restrict__ G_raw,
        float* __restrict__ U_raw,
        int I, int D, int bits, int cb) {
    GLM53_PDL_ENTRY();
    const int tid_tile = blockIdx.y;
    const int ntiles = ntiles_ptr[0];
    if (tid_tile >= ntiles) return;
    const int blk = blockIdx.x;
    if (blk * 128 >= I) return;

    __shared__ __align__(16) uint32_t s_tr[2][2 * 384];
    __shared__ int s_pairs[16];
    const int loc = tile_loc[tid_tile];
    const int st = tile_start[tid_tile];
    const int len = tile_len[tid_tile];
    if (threadIdx.x < len) s_pairs[threadIdx.x] = sorted_pairs[st + threadIdx.x];
    __syncthreads();

    const int is_w3 = blockIdx.z;
    const uint32_t* tr = (is_w3 ? w3_tr_ptrs : w1_tr_ptrs)[loc];
    const __half* ap = is_w3 ? A3_h128 : A1_h128;
    float* cp = is_w3 ? U_raw : G_raw;
    if (cb == 1) {
        switch (bits) {
            case 2: g53x_moe_fast_body<2, 1>(tr, ap, cp, s_pairs, s_tr, len, I, D, blk); break;
            case 3: g53x_moe_fast_body<3, 1>(tr, ap, cp, s_pairs, s_tr, len, I, D, blk); break;
            case 4: g53x_moe_fast_body<4, 1>(tr, ap, cp, s_pairs, s_tr, len, I, D, blk); break;
            case 6: g53x_moe_fast_body<6, 1>(tr, ap, cp, s_pairs, s_tr, len, I, D, blk); break;
            default: break;
        }
    } else {
        switch (bits) {
            case 2: g53x_moe_fast_body<2, 2>(tr, ap, cp, s_pairs, s_tr, len, I, D, blk); break;
            case 3: g53x_moe_fast_body<3, 2>(tr, ap, cp, s_pairs, s_tr, len, I, D, blk); break;
            case 4: g53x_moe_fast_body<4, 2>(tr, ap, cp, s_pairs, s_tr, len, I, D, blk); break;
            case 6: g53x_moe_fast_body<6, 2>(tr, ap, cp, s_pairs, s_tr, len, I, D, blk); break;
            default: break;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void glm53_exl3_moe_w2_grouped_fast(
        const uint32_t* const* __restrict__ w2_tr_ptrs,
        const int* __restrict__ sorted_pairs,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const __half* __restrict__ A_h128,
        float* __restrict__ C_raw,
        int D, int I, int bits, int cb) {
    GLM53_PDL_ENTRY();
    const int tid_tile = blockIdx.y;
    const int ntiles = ntiles_ptr[0];
    if (tid_tile >= ntiles) return;
    const int blk = blockIdx.x;
    if (blk * 128 >= D) return;

    __shared__ __align__(16) uint32_t s_tr[2][2 * 384];
    __shared__ int s_pairs[16];
    const int loc = tile_loc[tid_tile];
    const int st = tile_start[tid_tile];
    const int len = tile_len[tid_tile];
    if (threadIdx.x < len) s_pairs[threadIdx.x] = sorted_pairs[st + threadIdx.x];
    __syncthreads();

    const uint32_t* tr = w2_tr_ptrs[loc];
    if (cb == 1) {
        switch (bits) {
            case 2: g53x_moe_fast_body<2, 1>(tr, A_h128, C_raw, s_pairs, s_tr, len, D, I, blk); break;
            case 3: g53x_moe_fast_body<3, 1>(tr, A_h128, C_raw, s_pairs, s_tr, len, D, I, blk); break;
            case 4: g53x_moe_fast_body<4, 1>(tr, A_h128, C_raw, s_pairs, s_tr, len, D, I, blk); break;
            case 6: g53x_moe_fast_body<6, 1>(tr, A_h128, C_raw, s_pairs, s_tr, len, D, I, blk); break;
            default: break;
        }
    } else {
        switch (bits) {
            case 2: g53x_moe_fast_body<2, 2>(tr, A_h128, C_raw, s_pairs, s_tr, len, D, I, blk); break;
            case 3: g53x_moe_fast_body<3, 2>(tr, A_h128, C_raw, s_pairs, s_tr, len, D, I, blk); break;
            case 4: g53x_moe_fast_body<4, 2>(tr, A_h128, C_raw, s_pairs, s_tr, len, D, I, blk); break;
            case 6: g53x_moe_fast_body<6, 2>(tr, A_h128, C_raw, s_pairs, s_tr, len, D, I, blk); break;
            default: break;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void glm53_exl3_moe_w13_grouped_k4(
        const uint32_t* const* __restrict__ w1_tr_ptrs,
        const uint32_t* const* __restrict__ w3_tr_ptrs,
        const int* __restrict__ sorted_pairs,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const __half* __restrict__ A1_h128,
        const __half* __restrict__ A3_h128,
        float* __restrict__ G_raw,
        float* __restrict__ U_raw,
        int I, int D, int cb) {
    GLM53_PDL_ENTRY();
    const int tid_tile = blockIdx.y;
    const int ntiles = ntiles_ptr[0];
    if (tid_tile >= ntiles) return;
    const int blk = blockIdx.x;
    if (blk * 128 >= I) return;

    __shared__ __align__(16) uint32_t s_tr[2][2 * 384];
    __shared__ int s_pairs[16];
    const int loc = tile_loc[tid_tile];
    const int st = tile_start[tid_tile];
    const int len = tile_len[tid_tile];
    if (threadIdx.x < len) s_pairs[threadIdx.x] = sorted_pairs[st + threadIdx.x];
    __syncthreads();

    const int is_w3 = blockIdx.z;
    const uint32_t* tr = (is_w3 ? w3_tr_ptrs : w1_tr_ptrs)[loc];
    const __half* ap = is_w3 ? A3_h128 : A1_h128;
    float* cp = is_w3 ? U_raw : G_raw;
    if (cb == 1) {
        g53x_moe_fast_body<4, 1>(tr, ap, cp, s_pairs, s_tr, len, I, D, blk);
    } else {
        g53x_moe_fast_body<4, 2>(tr, ap, cp, s_pairs, s_tr, len, I, D, blk);
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void glm53_exl3_moe_w2_grouped_k4(
        const uint32_t* const* __restrict__ w2_tr_ptrs,
        const int* __restrict__ sorted_pairs,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const __half* __restrict__ A_h128,
        float* __restrict__ C_raw,
        int D, int I, int cb) {
    GLM53_PDL_ENTRY();
    const int tid_tile = blockIdx.y;
    const int ntiles = ntiles_ptr[0];
    if (tid_tile >= ntiles) return;
    const int blk = blockIdx.x;
    if (blk * 128 >= D) return;

    __shared__ __align__(16) uint32_t s_tr[2][2 * 384];
    __shared__ int s_pairs[16];
    const int loc = tile_loc[tid_tile];
    const int st = tile_start[tid_tile];
    const int len = tile_len[tid_tile];
    if (threadIdx.x < len) s_pairs[threadIdx.x] = sorted_pairs[st + threadIdx.x];
    __syncthreads();

    const uint32_t* tr = w2_tr_ptrs[loc];
    if (cb == 1) {
        g53x_moe_fast_body<4, 1>(tr, A_h128, C_raw, s_pairs, s_tr, len, D, I, blk);
    } else {
        g53x_moe_fast_body<4, 2>(tr, A_h128, C_raw, s_pairs, s_tr, len, D, I, blk);
    }
}

// Generic bits=2..6 grouped fallback for third-party EXL3 packs (e.g. K2/K3/K5/K6 experts)
template <int KA, int CB>
__device__ __forceinline__ void g53x_gemm_tile16_sk_grouped(
        const uint32_t* __restrict__ trellis_u32,
        const __half* __restrict__ A_pairs,
        float* __restrict__ C_pairs,
        const int* __restrict__ s_pairs,
        float* __restrict__ s_red,
        int len, int N, int K, int n_tile) {
    const int kslot = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int nb = N >> 4;
    const int nkb = K >> 4;
    constexpr int WR = 8 * KA;
    const size_t kstride = (size_t)nb * WR;

    const int w_chunk = (nkb + 3) >> 2;
    const int k0 = kslot * w_chunk;
    const int k1 = (k0 + w_chunk < nkb) ? (k0 + w_chunk) : nkb;

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    const bool ok0 = (gid < len);
    const bool ok1 = (gid + 8 < len);
    const int p0 = ok0 ? s_pairs[gid] : 0;
    const int p1 = ok1 ? s_pairs[gid + 8] : 0;

    if (n_tile < nb && k0 < k1) {
        G53xSlots S;
        g53x_slots<KA>(lane, S);
        const uint32_t* ring = trellis_u32 + ((size_t)k0 * nb + n_tile) * WR;
        const __half* ap0 = A_pairs + (size_t)p0 * K + tig * 2;
        const __half* ap1 = A_pairs + (size_t)p1 * K + tig * 2;
        for (int kb = k0; kb < k1; ++kb, ring += kstride) {
            unsigned lo[8], hi[8];
            #pragma unroll
            for (int q = 0; q < 8; ++q) { lo[q] = g53x_ld_cg(&ring[S.i1[q]]); hi[q] = g53x_ld_cg(&ring[S.i0[q]]); }
            unsigned bf[2][2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned w0 = g53x_dq_val<CB>(g53x_dq_idx(lo[h * 4 + 0], hi[h * 4 + 0], S.sf[h * 4 + 0]));
                const unsigned w1 = g53x_dq_val<CB>(g53x_dq_idx(lo[h * 4 + 1], hi[h * 4 + 1], S.sf[h * 4 + 1]));
                const unsigned w2 = g53x_dq_val<CB>(g53x_dq_idx(lo[h * 4 + 2], hi[h * 4 + 2], S.sf[h * 4 + 2]));
                const unsigned w3 = g53x_dq_val<CB>(g53x_dq_idx(lo[h * 4 + 3], hi[h * 4 + 3], S.sf[h * 4 + 3]));
                bf[h][0] = w0 | (w1 << 16);
                bf[h][1] = w2 | (w3 << 16);
            }
            const int koff = kb << 4;
            const uint32_t a0 = ok0 ? *(const uint32_t*)(ap0 + koff) : 0u;
            const uint32_t a1 = ok1 ? *(const uint32_t*)(ap1 + koff) : 0u;
            const uint32_t a2 = ok0 ? *(const uint32_t*)(ap0 + koff + 8) : 0u;
            const uint32_t a3 = ok1 ? *(const uint32_t*)(ap1 + koff + 8) : 0u;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[h][0]), "+f"(acc[h][1]), "+f"(acc[h][2]), "+f"(acc[h][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bf[h][0]), "r"(bf[h][1]));
            }
        }
    }

    const int base_off = (kslot * 8) * 32 + lane;
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int r = 0; r < 4; ++r) s_red[base_off + (h * 4 + r) * 32] = acc[h][r];
    __syncthreads();
    if (kslot != 0 || n_tile >= nb) return;
    #pragma unroll
    for (int j = 1; j < 4; ++j) {
        const int w_off = (j * 8) * 32 + lane;
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[h][r] = __fadd_rn(acc[h][r], s_red[w_off + (h * 4 + r) * 32]);
    }
    const int cbase = n_tile * 16 + tig * 2;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int col = cbase + h * 8;
        if (ok0) { C_pairs[(size_t)p0 * N + col + 0] = acc[h][0]; C_pairs[(size_t)p0 * N + col + 1] = acc[h][1]; }
        if (ok1) { C_pairs[(size_t)p1 * N + col + 0] = acc[h][2]; C_pairs[(size_t)p1 * N + col + 1] = acc[h][3]; }
    }
}

extern "C" __global__ __launch_bounds__(128, 3) void glm53_exl3_moe_w13_grouped(
        const uint32_t* const* __restrict__ w1_tr_ptrs,
        const uint32_t* const* __restrict__ w3_tr_ptrs,
        const int* __restrict__ sorted_pairs,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const __half* __restrict__ A1_h128,
        const __half* __restrict__ A3_h128,
        float* __restrict__ G_raw,
        float* __restrict__ U_raw,
        int I, int D, int bits, int cb) {
    GLM53_PDL_ENTRY();
    const int tid_tile = blockIdx.y;
    const int ntiles = ntiles_ptr[0];
    if (tid_tile >= ntiles) return;
    const int n_tile = blockIdx.x;
    if (n_tile * 16 >= I) return;
    __shared__ float s_red[4 * 8 * 32];
    __shared__ int s_pairs[16];
    const int loc = tile_loc[tid_tile];
    const int st = tile_start[tid_tile];
    const int len = tile_len[tid_tile];
    if (threadIdx.x < len) s_pairs[threadIdx.x] = sorted_pairs[st + threadIdx.x];
    __syncthreads();
    const int is_w3 = blockIdx.z;
    const uint32_t* tr = (is_w3 ? w3_tr_ptrs : w1_tr_ptrs)[loc];
    const __half* ap = is_w3 ? A3_h128 : A1_h128;
    float* cp = is_w3 ? U_raw : G_raw;
    if (cb == 1) {
        switch (bits) {
            case 2: g53x_gemm_tile16_sk_grouped<2, 1>(tr, ap, cp, s_pairs, s_red, len, I, D, n_tile); break;
            case 3: g53x_gemm_tile16_sk_grouped<3, 1>(tr, ap, cp, s_pairs, s_red, len, I, D, n_tile); break;
            case 4: g53x_gemm_tile16_sk_grouped<4, 1>(tr, ap, cp, s_pairs, s_red, len, I, D, n_tile); break;
            case 5: g53x_gemm_tile16_sk_grouped<5, 1>(tr, ap, cp, s_pairs, s_red, len, I, D, n_tile); break;
            case 6: g53x_gemm_tile16_sk_grouped<6, 1>(tr, ap, cp, s_pairs, s_red, len, I, D, n_tile); break;
            default: break;
        }
    } else {
        switch (bits) {
            case 2: g53x_gemm_tile16_sk_grouped<2, 2>(tr, ap, cp, s_pairs, s_red, len, I, D, n_tile); break;
            case 3: g53x_gemm_tile16_sk_grouped<3, 2>(tr, ap, cp, s_pairs, s_red, len, I, D, n_tile); break;
            case 4: g53x_gemm_tile16_sk_grouped<4, 2>(tr, ap, cp, s_pairs, s_red, len, I, D, n_tile); break;
            case 5: g53x_gemm_tile16_sk_grouped<5, 2>(tr, ap, cp, s_pairs, s_red, len, I, D, n_tile); break;
            case 6: g53x_gemm_tile16_sk_grouped<6, 2>(tr, ap, cp, s_pairs, s_red, len, I, D, n_tile); break;
            default: break;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 3) void glm53_exl3_moe_w2_grouped(
        const uint32_t* const* __restrict__ w2_tr_ptrs,
        const int* __restrict__ sorted_pairs,
        const int* __restrict__ tile_loc,
        const int* __restrict__ tile_start,
        const int* __restrict__ tile_len,
        const int* __restrict__ ntiles_ptr,
        const __half* __restrict__ A_h128,
        float* __restrict__ C_raw,
        int D, int I, int bits, int cb) {
    GLM53_PDL_ENTRY();
    const int tid_tile = blockIdx.y;
    const int ntiles = ntiles_ptr[0];
    if (tid_tile >= ntiles) return;
    const int n_tile = blockIdx.x;
    if (n_tile * 16 >= D) return;
    __shared__ float s_red[4 * 8 * 32];
    __shared__ int s_pairs[16];
    const int loc = tile_loc[tid_tile];
    const int st = tile_start[tid_tile];
    const int len = tile_len[tid_tile];
    if (threadIdx.x < len) s_pairs[threadIdx.x] = sorted_pairs[st + threadIdx.x];
    __syncthreads();
    const uint32_t* tr = w2_tr_ptrs[loc];
    if (cb == 1) {
        switch (bits) {
            case 2: g53x_gemm_tile16_sk_grouped<2, 1>(tr, A_h128, C_raw, s_pairs, s_red, len, D, I, n_tile); break;
            case 3: g53x_gemm_tile16_sk_grouped<3, 1>(tr, A_h128, C_raw, s_pairs, s_red, len, D, I, n_tile); break;
            case 4: g53x_gemm_tile16_sk_grouped<4, 1>(tr, A_h128, C_raw, s_pairs, s_red, len, D, I, n_tile); break;
            case 5: g53x_gemm_tile16_sk_grouped<5, 1>(tr, A_h128, C_raw, s_pairs, s_red, len, D, I, n_tile); break;
            case 6: g53x_gemm_tile16_sk_grouped<6, 1>(tr, A_h128, C_raw, s_pairs, s_red, len, D, I, n_tile); break;
            default: break;
        }
    } else {
        switch (bits) {
            case 2: g53x_gemm_tile16_sk_grouped<2, 2>(tr, A_h128, C_raw, s_pairs, s_red, len, D, I, n_tile); break;
            case 3: g53x_gemm_tile16_sk_grouped<3, 2>(tr, A_h128, C_raw, s_pairs, s_red, len, D, I, n_tile); break;
            case 4: g53x_gemm_tile16_sk_grouped<4, 2>(tr, A_h128, C_raw, s_pairs, s_red, len, D, I, n_tile); break;
            case 5: g53x_gemm_tile16_sk_grouped<5, 2>(tr, A_h128, C_raw, s_pairs, s_red, len, D, I, n_tile); break;
            case 6: g53x_gemm_tile16_sk_grouped<6, 2>(tr, A_h128, C_raw, s_pairs, s_red, len, D, I, n_tile); break;
            default: break;
        }
    }
}

// Fused H128+svh on gate & up -> SwiGLU (with optional swiglu_limit = 10.0) -> suh2 + H128 prep for w2!
// grid: (I / 128, M * topk), block: 32
extern "C" __global__ __launch_bounds__(32) void glm53_exl3_moe_swiglu_prep_w2(
        const float* __restrict__ g_raw,
        const float* __restrict__ u_raw,
        const int* __restrict__ topk_ids,
        const __half* const* __restrict__ svh1_ptrs,
        const __half* const* __restrict__ svh3_ptrs,
        const __half* const* __restrict__ suh2_ptrs,
        __half* __restrict__ mid_h128,
        int total_pairs, int I, int e0, int e1, float swiglu_limit) {
    GLM53_PDL_ENTRY();
    const int blk = blockIdx.x;
    const int pair = blockIdx.y;
    if (pair >= total_pairs) return;
    const int eid = topk_ids[pair];
    if (eid < e0 || eid >= e1) return;
    const int loc = eid - e0;
    const int lane = threadIdx.x;
    const int base = blk * 128 + lane * 4;
    const __half* svh1 = svh1_ptrs[loc];
    const __half* svh3 = svh3_ptrs[loc];
    const __half* suh2 = suh2_ptrs[loc];

    float vg[4], vu[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        vg[r] = g_raw[(size_t)pair * I + base + r];
        vu[r] = u_raw[(size_t)pair * I + base + r];
    }
    g53x_had128(vg, lane);
    g53x_had128(vu, lane);
    float vm[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float g = __bfloat162float(__float2bfloat16_rn(__fmul_rn(vg[r], __half2float(svh1[base + r]))));
        const float u = __bfloat162float(__float2bfloat16_rn(__fmul_rn(vu[r], __half2float(svh3[base + r]))));
        const float act = __bfloat162float(__float2bfloat16_rn(glm53_swiglu_pair(g, u, swiglu_limit)));
        vm[r] = __fmul_rn(act, __half2float(suh2[base + r]));
    }
    g53x_had128(vm, lane);
    __half* dst = mid_h128 + (size_t)pair * I + base;
    #pragma unroll
    for (int r = 0; r < 4; ++r) dst[r] = __float2half_rn(vm[r]);
}

// Deterministic, zero-atomic, zero-memset MoE w2 post-reduction directly to BF16 (+ optional shared_expert add!):
//   When `shared_bf16 != nullptr`, fuses `+ shared_bf16[row, base + r]` right into the epilogue!
// grid: (D / 128, M), block: 32
extern "C" __global__ __launch_bounds__(32) void glm53_exl3_moe_post_reduce_bf16(
        const float* __restrict__ w2_raw,
        const int* __restrict__ topk_ids,
        const float* __restrict__ topk_w,
        const __half* const* __restrict__ svh2_ptrs,
        const __nv_bfloat16* __restrict__ shared_bf16, // optional [M, D] BF16 (nullptr = 0)
        __nv_bfloat16* __restrict__ out_bf16,          // [M, D] BF16
        int M, int topk, int D, int e0, int e1) {
    GLM53_PDL_ENTRY();
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    if (row >= M) return;
    const int lane = threadIdx.x;
    const int base = blk * 128 + lane * 4;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (shared_bf16 != nullptr) {
        const __nv_bfloat16* sh = shared_bf16 + (size_t)row * D + base;
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[r] = __bfloat162float(sh[r]);
    }
    const int pair0 = row * topk;
    for (int s = 0; s < topk; ++s) {
        const int pair = pair0 + s;
        const int eid = topk_ids[pair];
        if (eid < e0 || eid >= e1) continue;
        const __half* svh2 = svh2_ptrs[eid - e0];
        const float rw = topk_w[pair];
        float v[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) v[r] = w2_raw[(size_t)pair * D + base + r];
        g53x_had128(v, lane);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float eb = __bfloat162float(__float2bfloat16_rn(__fmul_rn(v[r], __half2float(svh2[base + r]))));
            acc[r] = fmaf(eb, rw, acc[r]);
        }
    }
    __nv_bfloat16* dst = out_bf16 + (size_t)row * D + base;
    #pragma unroll
    for (int r = 0; r < 4; ++r) dst[r] = __float2bfloat16_rn(acc[r]);
}

// =============================================================================
// Plain BF16 Dense GEMV / Multi-row GEMM (Y = X @ W^T)
// =============================================================================
__device__ __forceinline__ float g53_fma_bf162_u32(uint32_t xa, uint32_t wa, float acc) {
    const __nv_bfloat162 xb = __halves2bfloat162(__ushort_as_bfloat16((unsigned short)(xa & 0xFFFFu)),
                                                 __ushort_as_bfloat16((unsigned short)(xa >> 16)));
    const __nv_bfloat162 wb = __halves2bfloat162(__ushort_as_bfloat16((unsigned short)(wa & 0xFFFFu)),
                                                 __ushort_as_bfloat16((unsigned short)(wa >> 16)));
    const float2 xf = __bfloat1622float2(xb);
    const float2 wf = __bfloat1622float2(wb);
    return fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
}

// grid: ((N + 3) / 4, M), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_bf16_gemm(
        const __nv_bfloat16* __restrict__ X,
        const __nv_bfloat16* __restrict__ W,
        __nv_bfloat16* __restrict__ Y,
        int M, int N, int K) {
    GLM53_PDL_ENTRY();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;

    const __nv_bfloat16* xr = X + (size_t)m * K;
    const __nv_bfloat16* wr = W + (size_t)n * K;
    float sum = 0.0f;
    if ((K & 7) == 0) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        const uint4* w4 = reinterpret_cast<const uint4*>(wr);
        const int K8 = K >> 3;
        for (int k = lane; k < K8; k += 32) {
            const uint4 xv = x4[k];
            const uint4 wv = w4[k];
            sum = g53_fma_bf162_u32(xv.x, wv.x, sum);
            sum = g53_fma_bf162_u32(xv.y, wv.y, sum);
            sum = g53_fma_bf162_u32(xv.z, wv.z, sum);
            sum = g53_fma_bf162_u32(xv.w, wv.w, sum);
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            sum = fmaf(__bfloat162float(xr[k]), __bfloat162float(wr[k]), sum);
        }
    }
    sum = glm53_warp_sum(sum);
    if (lane == 0) Y[(size_t)m * N + n] = __float2bfloat16_rn(sum);
}

// 8-row weight-stationary BF16 GEMM (verify / drafter block M=2..8): reads W ONCE for up to 8 rows!
// grid: ((N + 3) / 4, (M + 7) / 8), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_bf16_gemm_m8(
        const __nv_bfloat16* __restrict__ X,
        const __nv_bfloat16* __restrict__ W,
        __nv_bfloat16* __restrict__ Y,
        int M, int N, int K) {
    GLM53_PDL_ENTRY();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    const int m0 = blockIdx.y * 8;
    if (n >= N || m0 >= M) return;

    const int k8 = K >> 3;
    const int mrem = M - m0;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)n * K);
    const uint4* x0 = reinterpret_cast<const uint4*>(X + (size_t)((m0 + 0 < M) ? (m0 + 0) : 0) * K);
    const uint4* x1 = reinterpret_cast<const uint4*>(X + (size_t)((m0 + 1 < M) ? (m0 + 1) : 0) * K);
    const uint4* x2 = reinterpret_cast<const uint4*>(X + (size_t)((m0 + 2 < M) ? (m0 + 2) : 0) * K);
    const uint4* x3 = reinterpret_cast<const uint4*>(X + (size_t)((m0 + 3 < M) ? (m0 + 3) : 0) * K);
    const uint4* x4 = reinterpret_cast<const uint4*>(X + (size_t)((m0 + 4 < M) ? (m0 + 4) : 0) * K);
    const uint4* x5 = reinterpret_cast<const uint4*>(X + (size_t)((m0 + 5 < M) ? (m0 + 5) : 0) * K);
    const uint4* x6 = reinterpret_cast<const uint4*>(X + (size_t)((m0 + 6 < M) ? (m0 + 6) : 0) * K);
    const uint4* x7 = reinterpret_cast<const uint4*>(X + (size_t)((m0 + 7 < M) ? (m0 + 7) : 0) * K);

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

    #define G53_ACC_ROW(acc_v, xv_expr) do { \
        const uint4 _xv = (xv_expr); \
        acc_v = g53_fma_bf162_u32(_xv.x, wvx, acc_v); \
        acc_v = g53_fma_bf162_u32(_xv.y, wvy, acc_v); \
        acc_v = g53_fma_bf162_u32(_xv.z, wvz, acc_v); \
        acc_v = g53_fma_bf162_u32(_xv.w, wvw, acc_v); \
    } while (0)
    if (mrem >= 8) {
        for (int i = lane; i < k8; i += 32) {
            const uint4 wv = w4[i];
            const uint32_t wvx = wv.x, wvy = wv.y, wvz = wv.z, wvw = wv.w;
            G53_ACC_ROW(a0, x0[i]); G53_ACC_ROW(a1, x1[i]);
            G53_ACC_ROW(a2, x2[i]); G53_ACC_ROW(a3, x3[i]);
            G53_ACC_ROW(a4, x4[i]); G53_ACC_ROW(a5, x5[i]);
            G53_ACC_ROW(a6, x6[i]); G53_ACC_ROW(a7, x7[i]);
        }
    } else {
        for (int i = lane; i < k8; i += 32) {
            const uint4 wv = w4[i];
            const uint32_t wvx = wv.x, wvy = wv.y, wvz = wv.z, wvw = wv.w;
            if (mrem > 0) { G53_ACC_ROW(a0, x0[i]); }
            if (mrem > 1) { G53_ACC_ROW(a1, x1[i]); }
            if (mrem > 2) { G53_ACC_ROW(a2, x2[i]); }
            if (mrem > 3) { G53_ACC_ROW(a3, x3[i]); }
            if (mrem > 4) { G53_ACC_ROW(a4, x4[i]); }
            if (mrem > 5) { G53_ACC_ROW(a5, x5[i]); }
            if (mrem > 6) { G53_ACC_ROW(a6, x6[i]); }
        }
    }
    #undef G53_ACC_ROW

    a0 = glm53_warp_sum(a0); if (lane == 0 && mrem > 0) Y[(size_t)(m0 + 0) * N + n] = __float2bfloat16_rn(a0);
    a1 = glm53_warp_sum(a1); if (lane == 0 && mrem > 1) Y[(size_t)(m0 + 1) * N + n] = __float2bfloat16_rn(a1);
    a2 = glm53_warp_sum(a2); if (lane == 0 && mrem > 2) Y[(size_t)(m0 + 2) * N + n] = __float2bfloat16_rn(a2);
    a3 = glm53_warp_sum(a3); if (lane == 0 && mrem > 3) Y[(size_t)(m0 + 3) * N + n] = __float2bfloat16_rn(a3);
    a4 = glm53_warp_sum(a4); if (lane == 0 && mrem > 4) Y[(size_t)(m0 + 4) * N + n] = __float2bfloat16_rn(a4);
    a5 = glm53_warp_sum(a5); if (lane == 0 && mrem > 5) Y[(size_t)(m0 + 5) * N + n] = __float2bfloat16_rn(a5);
    a6 = glm53_warp_sum(a6); if (lane == 0 && mrem > 6) Y[(size_t)(m0 + 6) * N + n] = __float2bfloat16_rn(a6);
    a7 = glm53_warp_sum(a7); if (lane == 0 && mrem > 7) Y[(size_t)(m0 + 7) * N + n] = __float2bfloat16_rn(a7);
}

// 16-row weight-stationary BF16 GEMM (prefill / ViT M > 8): reads W ONCE for up to 16 rows!
// grid: ((N + 3) / 4, (M + 15) / 16), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_bf16_gemm_m16(
        const __nv_bfloat16* __restrict__ X,
        const __nv_bfloat16* __restrict__ W,
        __nv_bfloat16* __restrict__ Y,
        int M, int N, int K) {
    GLM53_PDL_ENTRY();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    const int m0 = blockIdx.y * 16;
    if (n >= N || m0 >= M) return;

    const int k8 = K >> 3;
    const int mrem = M - m0;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)n * K);
    const uint4* x4_base = reinterpret_cast<const uint4*>(X + (size_t)m0 * K);

    float acc[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;

    if (mrem >= 16) {
        for (int i = lane; i < k8; i += 32) {
            const uint4 wv = w4[i];
            const uint32_t wvx = wv.x, wvy = wv.y, wvz = wv.z, wvw = wv.w;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                const uint4 xv = x4_base[(size_t)r * k8 + i];
                acc[r] = g53_fma_bf162_u32(xv.x, wvx, acc[r]);
                acc[r] = g53_fma_bf162_u32(xv.y, wvy, acc[r]);
                acc[r] = g53_fma_bf162_u32(xv.z, wvz, acc[r]);
                acc[r] = g53_fma_bf162_u32(xv.w, wvw, acc[r]);
            }
        }
    } else {
        for (int i = lane; i < k8; i += 32) {
            const uint4 wv = w4[i];
            const uint32_t wvx = wv.x, wvy = wv.y, wvz = wv.z, wvw = wv.w;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                if (r < mrem) {
                    const uint4 xv = x4_base[(size_t)r * k8 + i];
                    acc[r] = g53_fma_bf162_u32(xv.x, wvx, acc[r]);
                    acc[r] = g53_fma_bf162_u32(xv.y, wvy, acc[r]);
                    acc[r] = g53_fma_bf162_u32(xv.z, wvz, acc[r]);
                    acc[r] = g53_fma_bf162_u32(xv.w, wvw, acc[r]);
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const float v = glm53_warp_sum(acc[r]);
        if (lane == 0 && r < mrem) {
            Y[(size_t)(m0 + r) * N + n] = __float2bfloat16_rn(v);
        }
    }
}

// 32-row weight-stationary BF16 GEMM (M = 17..=32): reads W ONCE for up to 32 rows!
// grid: ((N + 3) / 4, (M + 31) / 32), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_bf16_gemm_m32(
        const __nv_bfloat16* __restrict__ X,
        const __nv_bfloat16* __restrict__ W,
        __nv_bfloat16* __restrict__ Y,
        int M, int N, int K) {
    GLM53_PDL_ENTRY();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    const int m0 = blockIdx.y * 32;
    if (n >= N || m0 >= M) return;

    const int k8 = K >> 3;
    const int mrem = min(32, M - m0);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)n * K);
    const uint4* x4_base = reinterpret_cast<const uint4*>(X + (size_t)m0 * K);

    float acc[32];
    #pragma unroll
    for (int r = 0; r < 32; ++r) acc[r] = 0.0f;

    if (mrem == 32) {
        for (int i = lane; i < k8; i += 32) {
            const uint4 wv = w4[i];
            const uint32_t wvx = wv.x, wvy = wv.y, wvz = wv.z, wvw = wv.w;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                const uint4 xv = x4_base[(size_t)r * k8 + i];
                acc[r] = g53_fma_bf162_u32(xv.x, wvx, acc[r]);
                acc[r] = g53_fma_bf162_u32(xv.y, wvy, acc[r]);
                acc[r] = g53_fma_bf162_u32(xv.z, wvz, acc[r]);
                acc[r] = g53_fma_bf162_u32(xv.w, wvw, acc[r]);
            }
        }
    } else {
        for (int i = lane; i < k8; i += 32) {
            const uint4 wv = w4[i];
            const uint32_t wvx = wv.x, wvy = wv.y, wvz = wv.z, wvw = wv.w;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                if (r < mrem) {
                    const uint4 xv = x4_base[(size_t)r * k8 + i];
                    acc[r] = g53_fma_bf162_u32(xv.x, wvx, acc[r]);
                    acc[r] = g53_fma_bf162_u32(xv.y, wvy, acc[r]);
                    acc[r] = g53_fma_bf162_u32(xv.z, wvz, acc[r]);
                    acc[r] = g53_fma_bf162_u32(xv.w, wvw, acc[r]);
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        const float v = glm53_warp_sum(acc[r]);
        if (lane == 0 && r < mrem) {
            Y[(size_t)(m0 + r) * N + n] = __float2bfloat16_rn(v);
        }
    }
}

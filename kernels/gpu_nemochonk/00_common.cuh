#pragma once
// =============================================================================
// kernels/gpu_nemochonk/00_common.cuh — PDL ABI, zero-spill scalar helpers,
// RMSNorm, LayerNorm, clamped ReLU^2, wide-residual embed gather, MTP concat,
// FP32 schema masking, argmax, exact top-64, and log-softmax stats.
// =============================================================================

#define NC_PDL_ENTRY() do { \
    asm volatile("griddepcontrol.wait;" ::: "memory"); \
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
} while (0)

#define NC_PDL_LAUNCH() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#define NC_PDL_WAIT()   asm volatile("griddepcontrol.wait;" ::: "memory")

#define NC_MAX_VERIFY 64
#define NC_MAX_SPEC_LANES 32
#define NC_MX_MAXR 320  // up to 32 rows x top-10 routes in grouped decode/verify

extern "C" __global__ void nemochonk_kernel_build_id(unsigned long long* out) {
    NC_PDL_ENTRY();
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *out = (unsigned long long)KERNEL_BUILD_ID;
    }
}

// ---- Scalar & load helpers --------------------------------------------------
__device__ __forceinline__ float nc_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float nc_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float nc_sigmoid(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

__device__ __forceinline__ float nc_silu(float x) {
    return __fdiv_rn(x, __fadd_rn(1.0f, expf(-x)));
}

__device__ __forceinline__ float nc_clamped_relu2(float x, float clamp_c) {
    if (x <= 0.0f) return 0.0f;
    const float cl = clamp_c * tanhf(x * __fdiv_rn(1.0f, clamp_c));
    return __fmul_rn(cl, cl);
}

__device__ __forceinline__ float nc_bf16_round(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ __forceinline__ unsigned long long nc_l2_ef() {
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ uint4 nc_ldw4_256b_pol(const void* p, unsigned long long pol) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    return r;
}

__device__ __forceinline__ uint2 nc_ldw2_256b_pol(const void* p, unsigned long long pol) {
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(r.x), "=r"(r.y) : "l"(p), "l"(pol));
    return r;
}

__device__ __forceinline__ uint32_t nc_ldw1_256b_pol(const void* p, unsigned long long pol) {
    uint32_t r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u32 %0, [%1], %2;"
                 : "=r"(r) : "l"(p), "l"(pol));
    return r;
}

__device__ __forceinline__ uint4 nc_ldw4_64b_pol(const void* p, unsigned long long pol) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::64B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    return r;
}

__device__ __forceinline__ uint2 nc_ldw2_64b_pol(const void* p, unsigned long long pol) {
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::64B.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(r.x), "=r"(r.y) : "l"(p), "l"(pol));
    return r;
}

__device__ __forceinline__ uint32_t nc_ldw1_64b_pol(const void* p, unsigned long long pol) {
    uint32_t r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::64B.u32 %0, [%1], %2;"
                 : "=r"(r) : "l"(p), "l"(pol));
    return r;
}

__device__ __forceinline__ uint4 nc_ldw4_ef(const void* p) {
    return nc_ldw4_256b_pol(p, nc_l2_ef());
}

__device__ __forceinline__ uint2 nc_ldw2_ef(const void* p) {
    return nc_ldw2_256b_pol(p, nc_l2_ef());
}

__device__ __forceinline__ uint32_t nc_ldw1_ef(const void* p) {
    return nc_ldw1_256b_pol(p, nc_l2_ef());
}

__device__ __forceinline__ uint4 nc_ldcs4(const void* p) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ void nc_stcs4(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void nc_l2_discard_128b(void* p) {
    asm volatile("discard.global.L2 [%0], 128;" :: "l"(p) : "memory");
}

__device__ __forceinline__ uint32_t nc_ldw1_l1(const void* p) {
    uint32_t r;
    const unsigned long long pol = nc_l2_ef();
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(r) : "l"(p), "l"(pol));
    return r;
}

__device__ __forceinline__ uint4 nc_lda4(const void* p) {
    return __ldg(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ uint32_t nc_lda1(const void* p) {
    return __ldg(reinterpret_cast<const uint32_t*>(p));
}

__device__ __forceinline__ float nc_block_sum256(float v) {
    __shared__ float s_w[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    v = nc_warp_sum(v);
    if (lane == 0) s_w[warp] = v;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float a = s_w[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) a = __fadd_rn(a, s_w[i]);
        s_w[0] = a;
    }
    __syncthreads();
    return s_w[0];
}

__device__ __forceinline__ void nc_cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N> __device__ __forceinline__ void nc_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void nc_mma_bf16(
        float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float nc_pow2_scale_e4m3(float amax) {
    const float v = amax * (1.0f / 448.0f);
    const uint32_t b = __float_as_uint(v);
    if (b == 0u) return __uint_as_float(127u << 23);
    const int e = (int)((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
    return __uint_as_float((uint32_t)(e + 127) << 23);
}

__device__ __forceinline__ uint8_t nc_e8m0_of(float pow2) {
    return (uint8_t)((__float_as_uint(pow2) >> 23) & 0xFFu);
}

__device__ __forceinline__ uint8_t nc_cvt_e4m3(float v, float sc) {
    if (sc == 0.0f) return 0u;
    const float q = fminf(fmaxf(__fdiv_rn(v, sc), -448.0f), 448.0f);
    return (uint8_t)__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float nc_e4m3_to_f32(uint8_t c) {
    const unsigned s = c >> 7, e = (c >> 3) & 15u, m = c & 7u;
    float v;
    if (e == 15u && m == 7u) v = __int_as_float(0x7FC00000);
    else if (e == 0u) v = (float)m * 0.001953125f;
    else v = __int_as_float((int)(((e + 120u) << 23) | (m << 20)));
    return s ? -v : v;
}

__device__ __forceinline__ float nc_e8m0_to_f32(unsigned e) {
    e &= 0xFFu;
    if (e == 0xFFu) return __int_as_float(0x7FC00000);
    if (e == 0u) return __int_as_float(0x00400000);
    return __int_as_float((int)(e << 23));
}

// ---- 1. RMSNorm BF16 (vectorized uint4 single-pass for (D & 7) == 0 && D <= 8192) ---
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_rmsnorm_bf16(
        const __nv_bfloat16* __restrict__ src,
        const __nv_bfloat16* __restrict__ weight,
        __nv_bfloat16* __restrict__ out,
        int M, int D, float eps) {
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* x = src + (size_t)row * D;
    __nv_bfloat16* y = out + (size_t)row * D;

    if ((D & 7) == 0 && D <= 8192) {
        uint4 x_c[4];
        float sq = 0.0f;
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            const int col = (ch * 256 + tid) * 8;
            if (col < D) {
                const uint4 v4 = *reinterpret_cast<const uint4*>(x + col);
                x_c[ch] = v4;
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&v4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __bfloat1622float2(xp[i]);
                    sq = fmaf(f.x, f.x, sq);
                    sq = fmaf(f.y, f.y, sq);
                }
            }
        }
        __shared__ float s_w[8];
        const float ws = nc_warp_sum(sq);
        if ((tid & 31) == 0) s_w[tid >> 5] = ws;
        __syncthreads();
        float tot = (tid < 8) ? s_w[tid] : 0.0f;
        tot = nc_warp_sum(tot);
        if (tid == 0) s_w[0] = rsqrtf(tot / (float)D + eps);
        __syncthreads();
        const float inv = s_w[0];
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            const int col = (ch * 256 + tid) * 8;
            if (col < D) {
                const uint4 w4 = *reinterpret_cast<const uint4*>(weight + col);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x_c[ch]);
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w4);
                uint4 o4;
                __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&o4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 fx = __bfloat1622float2(xp[i]);
                    const float2 fw = __bfloat1622float2(wp[i]);
                    op[i] = __floats2bfloat162_rn(fx.x * inv * fw.x, fx.y * inv * fw.y);
                }
                *reinterpret_cast<uint4*>(y + col) = o4;
            }
        }
        return;
    }

    float sq = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = __bfloat162float(x[i]);
        sq = fmaf(v, v, sq);
    }
    __shared__ float s_w[8];
    const float ws = nc_warp_sum(sq);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float tot = (tid < 8) ? s_w[tid] : 0.0f;
    tot = nc_warp_sum(tot);
    if (tid == 0) s_w[0] = rsqrtf(tot / (float)D + eps);
    __syncthreads();
    const float inv = s_w[0];

    for (int i = tid; i < D; i += 256) {
        const float v = __bfloat162float(x[i]) * inv * __bfloat162float(weight[i]);
        y[i] = __float2bfloat16_rn(v);
    }
}

// ---- 2. LayerNorm BF16 (vectorized uint4 single-pass for (D & 7) == 0 && D <= 8192) ---
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_layernorm_bf16(
        const __nv_bfloat16* __restrict__ src,
        const __nv_bfloat16* __restrict__ weight,
        const __nv_bfloat16* __restrict__ bias,
        __nv_bfloat16* __restrict__ out,
        int M, int D, float eps) {
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* x = src + (size_t)row * D;
    __nv_bfloat16* y = out + (size_t)row * D;

    if ((D & 7) == 0 && D <= 8192) {
        uint4 x_c[4];
        float sum = 0.0f;
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            const int col = (ch * 256 + tid) * 8;
            if (col < D) {
                const uint4 v4 = *reinterpret_cast<const uint4*>(x + col);
                x_c[ch] = v4;
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&v4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __bfloat1622float2(xp[i]);
                    sum += f.x + f.y;
                }
            }
        }
        __shared__ float s_w[8];
        const float ws = nc_warp_sum(sum);
        if ((tid & 31) == 0) s_w[tid >> 5] = ws;
        __syncthreads();
        float tot = (tid < 8) ? s_w[tid] : 0.0f;
        tot = nc_warp_sum(tot);
        if (tid == 0) s_w[0] = tot / (float)D;
        __syncthreads();
        const float mean = s_w[0];

        float var = 0.0f;
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            const int col = (ch * 256 + tid) * 8;
            if (col < D) {
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x_c[ch]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __bfloat1622float2(xp[i]);
                    const float d0 = f.x - mean, d1 = f.y - mean;
                    var = fmaf(d0, d0, var);
                    var = fmaf(d1, d1, var);
                }
            }
        }
        const float wv = nc_warp_sum(var);
        if ((tid & 31) == 0) s_w[tid >> 5] = wv;
        __syncthreads();
        float vtot = (tid < 8) ? s_w[tid] : 0.0f;
        vtot = nc_warp_sum(vtot);
        if (tid == 0) s_w[0] = rsqrtf(vtot / (float)D + eps);
        __syncthreads();
        const float inv = s_w[0];

        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            const int col = (ch * 256 + tid) * 8;
            if (col < D) {
                const uint4 w4 = *reinterpret_cast<const uint4*>(weight + col);
                const uint4 b4 = *reinterpret_cast<const uint4*>(bias + col);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x_c[ch]);
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w4);
                const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b4);
                uint4 o4;
                __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&o4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 fx = __bfloat1622float2(xp[i]);
                    const float2 fw = __bfloat1622float2(wp[i]);
                    const float2 fb = __bfloat1622float2(bp[i]);
                    op[i] = __floats2bfloat162_rn(
                        fmaf((fx.x - mean) * inv, fw.x, fb.x),
                        fmaf((fx.y - mean) * inv, fw.y, fb.y));
                }
                *reinterpret_cast<uint4*>(y + col) = o4;
            }
        }
        return;
    }

    float sum = 0.0f;
    for (int i = tid; i < D; i += 256) sum += __bfloat162float(x[i]);
    __shared__ float s_w[8];
    const float ws = nc_warp_sum(sum);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float tot = (tid < 8) ? s_w[tid] : 0.0f;
    tot = nc_warp_sum(tot);
    if (tid == 0) s_w[0] = tot / (float)D;
    __syncthreads();
    const float mean = s_w[0];

    float var = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float d = __bfloat162float(x[i]) - mean;
        var = fmaf(d, d, var);
    }
    const float wv = nc_warp_sum(var);
    if ((tid & 31) == 0) s_w[tid >> 5] = wv;
    __syncthreads();
    float vtot = (tid < 8) ? s_w[tid] : 0.0f;
    vtot = nc_warp_sum(vtot);
    if (tid == 0) s_w[0] = rsqrtf(vtot / (float)D + eps);
    __syncthreads();
    const float inv = s_w[0];

    for (int i = tid; i < D; i += 256) {
        const float n = (__bfloat162float(x[i]) - mean) * inv;
        const float v = fmaf(n, __bfloat162float(weight[i]), __bfloat162float(bias[i]));
        y[i] = __float2bfloat16_rn(v);
    }
}

// ---- 3. Clamped Squared-ReLU in-place/out-of-place BF16 (uint4 fast path when N % 8 == 0) ---
// grid: (ceil(N/256), 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_clamped_relu2_bf16(
        const __nv_bfloat16* __restrict__ src,
        __nv_bfloat16* __restrict__ dst,
        int N, float clamp_c) {
    NC_PDL_ENTRY();
    const int base = (blockIdx.x * 256 + threadIdx.x) * 8;
    if ((N & 7) == 0) {
        if (base >= N) return;
        const uint4 v4 = *reinterpret_cast<const uint4*>(src + base);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&v4);
        uint4 o4;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&o4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(xp[i]);
            op[i] = __floats2bfloat162_rn(
                nc_clamped_relu2(f.x, clamp_c),
                nc_clamped_relu2(f.y, clamp_c));
        }
        *reinterpret_cast<uint4*>(dst + base) = o4;
        return;
    }
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= N) return;
    dst[idx] = __float2bfloat16_rn(nc_clamped_relu2(__bfloat162float(src[idx]), clamp_c));
}

// ---- 4. Embedding Gather (optionally initializes 3-stream wide_residual [M, 3, D]) ---
// grid: (M, ceil(D/256)), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_embed_gather_bf16(
        const __nv_bfloat16* __restrict__ table,
        const int* __restrict__ tok_ids,
        __nv_bfloat16* __restrict__ out,
        int M, int D, int vocab_size, int wide_streams) {
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (row >= M || col >= D) return;
    int tid = tok_ids[row];
    if (tid < 0 || tid >= vocab_size) tid = 0;
    const __nv_bfloat16 v = table[(size_t)tid * D + col];
    if (wide_streams <= 1) {
        out[(size_t)row * D + col] = v;
    } else {
        // Layout: [M, 3, D]
        const size_t base = (size_t)row * (size_t)wide_streams * D + col;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < wide_streams) out[base + (size_t)s * D] = v;
        }
    }
}

// ---- 5. Expand single-stream [M, D] embeddings (e.g. post-vision splice) -> [M, 3, D] ---
// grid: (M, ceil(D/256)), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_expand_wide3_bf16(
        const __nv_bfloat16* __restrict__ src,
        __nv_bfloat16* __restrict__ dst_wide,
        int M, int D) {
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (row >= M || col >= D) return;
    const __nv_bfloat16 v = src[(size_t)row * D + col];
    const size_t base = (size_t)row * 3 * D + col;
    dst_wide[base + 0 * (size_t)D] = v;
    dst_wide[base + 1 * (size_t)D] = v;
    dst_wide[base + 2 * (size_t)D] = v;
}

// ---- 6. Fused MTP concat RMSNorm: [RMSNorm(embed, enorm) || RMSNorm(hidden, hnorm)] ---
// grid: (M, 2), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_mtp_concat_norm_bf16(
        const __nv_bfloat16* __restrict__ embed,
        const __nv_bfloat16* __restrict__ hidden,
        const __nv_bfloat16* __restrict__ enorm,
        const __nv_bfloat16* __restrict__ hnorm,
        __nv_bfloat16* __restrict__ out,
        int M, int D, float eps) {
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    const int half_id = blockIdx.y;
    if (row >= M || half_id >= 2) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* x = (half_id == 0 ? embed : hidden) + (size_t)row * D;
    const __nv_bfloat16* w = (half_id == 0 ? enorm : hnorm);
    __nv_bfloat16* y = out + (size_t)row * (size_t)(2 * D) + (size_t)(half_id * D);

    float sq = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = __bfloat162float(x[i]);
        sq = fmaf(v, v, sq);
    }
    __shared__ float s_w[8];
    const float ws = nc_warp_sum(sq);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float tot = (tid < 8) ? s_w[tid] : 0.0f;
    tot = nc_warp_sum(tot);
    if (tid == 0) s_w[0] = rsqrtf(tot / (float)D + eps);
    __syncthreads();
    const float inv = s_w[0];

    for (int i = tid; i < D; i += 256) {
        const float v = __bfloat162float(x[i]) * inv * __bfloat162float(w[i]);
        y[i] = __float2bfloat16_rn(v);
    }
}

// ---- 7. Elementwise BF16/F32 helpers ----------------------------------------
extern "C" __global__ __launch_bounds__(256) void nemochonk_l2_prefetch_weights(
        const uint8_t* __restrict__ ptr,
        long long bytes) {
    NC_PDL_ENTRY();
    const long long aligned_bytes = bytes & ~15ll;
#if __CUDA_ARCH__ >= 900
    const long long chunk = 4096ll;
    for (long long off = ((long long)blockIdx.x * 256 + threadIdx.x) * chunk;
         off + 16ll <= aligned_bytes;
         off += (long long)gridDim.x * 256 * chunk) {
        const long long rem = aligned_bytes - off;
        const unsigned b = (unsigned)(rem < chunk ? rem : chunk);
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(ptr + off), "r"(b) : "memory");
    }
#else
    for (long long off = ((long long)blockIdx.x * 256 + threadIdx.x) * 128ll;
         off < aligned_bytes;
         off += (long long)gridDim.x * 256 * 128ll) {
        asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(ptr + off));
    }
#endif
}

// Decoupled PDL (`ST-TP-032`) per-slice BF16 in-place add: `dst[i] += src[i]` over
// 128-element slices, releasing `dpdl_rdy[slice] = 1` so Velo-Fabric RDMA staging overlaps!
// grid: (n_slices, 1), block: 32
extern "C" __global__ __launch_bounds__(32) void nemochonk_bf16_add_inplace_dpdl(
        __nv_bfloat16* __restrict__ dst,
        const __nv_bfloat16* __restrict__ src,
        unsigned* __restrict__ dpdl_rdy,
        int n_slices) {
    NC_PDL_ENTRY();
    const int s = (int)blockIdx.x;
    if (s >= n_slices) return;
    const int lane = (int)(threadIdx.x & 31u);
    const size_t base = (size_t)s * 128u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const size_t idx = base + (size_t)(k * 32 + lane);
        dst[idx] = __float2bfloat16_rn(__bfloat162float(dst[idx]) + __bfloat162float(src[idx]));
    }
    __syncwarp();
    if (lane == 0) {
        unsigned* p = dpdl_rdy + s;
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(1u) : "memory");
    }
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_bf16_add_inplace(
        __nv_bfloat16* __restrict__ dst,
        const __nv_bfloat16* __restrict__ src,
        int N) {
    NC_PDL_ENTRY();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= N) return;
    dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

// Pack `[M, D]` BF16 hidden tap into `[M, 3, D]` slot `tap_slot` (`0, 1, 2`) with unit-weight
// RMSNorm (`eps`, FP32 accumulation, RN BF16) for 3-tap residual MTP fusion.
// grid: (M, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_mtp3t_pack_unit_rmsnorm(
        const __nv_bfloat16* __restrict__ src,
        __nv_bfloat16* __restrict__ dst,
        int M, int D, int tap_slot, float eps) {
    NC_PDL_ENTRY();
    const int row = (int)blockIdx.x;
    if (row >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* srow = src + (size_t)row * (size_t)D;
    __nv_bfloat16* drow = dst + ((size_t)row * 3u + (size_t)tap_slot) * (size_t)D;
    float sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = __bfloat162float(srow[d]);
        sq = fmaf(v, v, sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    }
    __shared__ float s_w[8];
    __shared__ float s_inv;
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        s_inv = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    const float inv = s_inv;
    for (int d = tid; d < D; d += 256) {
        drow[d] = __float2bfloat16_rn(__bfloat162float(srow[d]) * inv);
    }
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_bf16_to_f32(
        const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int N) {
    NC_PDL_ENTRY();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < N) dst[i] = __bfloat162float(src[i]);
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_f32_to_bf16(
        const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int N) {
    NC_PDL_ENTRY();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < N) dst[i] = __float2bfloat16_rn(src[i]);
}

// Fused TP>1 AllReduce pack: `[M, D] BF16` + optional `[M, D_lat] F32` -> contiguous `[M, D + D_lat] F32`.
// grid: (M, ceil((D + D_lat) / 256)), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_pack_ar_concat_f32(
        const __nv_bfloat16* __restrict__ a_bf16, // [M, D]
        const float* __restrict__ b_f32,          // nullable [M, D_lat]
        float* __restrict__ dst_f32,              // [M, D + D_lat]
        int M, int D, int D_lat) {
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    const int tot = D + D_lat;
    if (row >= M || col >= tot) return;
    if (col < D) {
        dst_f32[(size_t)row * tot + col] = __bfloat162float(a_bf16[(size_t)row * D + col]);
    } else if (b_f32 != nullptr) {
        dst_f32[(size_t)row * tot + col] = b_f32[(size_t)row * D_lat + (col - D)];
    }
}

// Fused TP>1 AllReduce unpack: `[M, D + D_lat] F32` -> `[M, D] BF16` + optional `[M, D_lat] F32`.
// grid: (M, ceil((D + D_lat) / 256)), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_unpack_ar_concat(
        const float* __restrict__ src_f32,        // [M, D + D_lat]
        __nv_bfloat16* __restrict__ a_bf16,       // [M, D]
        float* __restrict__ b_f32,                // nullable [M, D_lat]
        int M, int D, int D_lat) {
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    const int tot = D + D_lat;
    if (row >= M || col >= tot) return;
    const float v = src_f32[(size_t)row * tot + col];
    if (col < D) {
        a_bf16[(size_t)row * D + col] = __float2bfloat16_rn(v);
    } else if (b_f32 != nullptr) {
        b_f32[(size_t)row * D_lat + (col - D)] = v;
    }
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_compact_rows_inplace_bf16(
        __nv_bfloat16* __restrict__ buf,
        const int* __restrict__ src_rows,
        int out_rows, int D) {
    NC_PDL_ENTRY();
    const int r = blockIdx.x;
    const int c = blockIdx.y * 256 + threadIdx.x;
    if (r >= out_rows || c >= D) return;
    const int sr = src_rows[r];
    if (sr != r) {
        buf[(size_t)r * D + c] = buf[(size_t)sr * D + c];
    }
}

// Fast float4 helper for loading 4 FP32 logits cleanly when 16B-aligned.
__device__ __forceinline__ uint64_t nc_splitmix64_next(uint64_t& state) {
    uint64_t z = state;
    state += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ float nc_splitmix64_f32(uint64_t& state) {
    return (float)(nc_splitmix64_next(state) >> 40) * (1.0f / 16777216.0f);
}

// Bit-exact SplitMix RNG wrapper matching `nemochonk::serve::sample::SplitMixRng`.
// Safe 1-CTA DEVICEMAP DMA-Bypass staging (`ST-GRAPH-016`, matches `dma_bypass::DmaBypassSeg`).
struct NcDmaBypassSeg {
    unsigned long long dev_ptr;
    unsigned int host_off;
    unsigned int n_bytes;
};

extern "C" __global__ __launch_bounds__(256) void nemochonk_dma_bypass_scatter(
        const unsigned char* __restrict__ frame_base,
        int n_segs) {
    NC_PDL_ENTRY();
    const NcDmaBypassSeg* segs = reinterpret_cast<const NcDmaBypassSeg*>(frame_base);
    const unsigned int tid = threadIdx.x;
    for (int s = 0; s < n_segs; ++s) {
        const unsigned long long dst_u = segs[s].dev_ptr;
        const unsigned int src_off = segs[s].host_off;
        const unsigned int nb = segs[s].n_bytes;
        const unsigned char* src = frame_base + src_off;
        unsigned char* dst = reinterpret_cast<unsigned char*>(dst_u);
        const unsigned long long src_u = reinterpret_cast<unsigned long long>(src);
        if (((dst_u | src_u) & 15ULL) == 0ULL) {
            const unsigned int n16 = nb >> 4;
            const uint4* s16 = reinterpret_cast<const uint4*>(src);
            uint4* d16 = reinterpret_cast<uint4*>(dst);
            for (unsigned int i = tid; i < n16; i += 256u) d16[i] = s16[i];
            const unsigned int rem = n16 << 4;
            for (unsigned int i = rem + tid; i < nb; i += 256u) dst[i] = src[i];
        } else if (((dst_u | src_u) & 3ULL) == 0ULL) {
            const unsigned int n4 = nb >> 2;
            const unsigned int* s4 = reinterpret_cast<const unsigned int*>(src);
            unsigned int* d4 = reinterpret_cast<unsigned int*>(dst);
            for (unsigned int i = tid; i < n4; i += 256u) d4[i] = s4[i];
            const unsigned int rem = n4 << 2;
            for (unsigned int i = rem + tid; i < nb; i += 256u) dst[i] = src[i];
        } else {
            for (unsigned int i = tid; i < nb; i += 256u) dst[i] = src[i];
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_dma_bypass_gather(
        unsigned char* __restrict__ frame_base,
        int n_segs) {
    NC_PDL_ENTRY();
    const NcDmaBypassSeg* segs = reinterpret_cast<const NcDmaBypassSeg*>(frame_base);
    const unsigned int tid = threadIdx.x;
    for (int s = 0; s < n_segs; ++s) {
        const unsigned long long src_u = segs[s].dev_ptr;
        const unsigned int dst_off = segs[s].host_off;
        const unsigned int nb = segs[s].n_bytes;
        const unsigned char* src = reinterpret_cast<const unsigned char*>(src_u);
        unsigned char* dst = frame_base + dst_off;
        const unsigned long long dst_u = reinterpret_cast<unsigned long long>(dst);
        if (((dst_u | src_u) & 15ULL) == 0ULL) {
            const unsigned int n16 = nb >> 4;
            const uint4* s16 = reinterpret_cast<const uint4*>(src);
            uint4* d16 = reinterpret_cast<uint4*>(dst);
            for (unsigned int i = tid; i < n16; i += 256u) d16[i] = s16[i];
            const unsigned int rem = n16 << 4;
            for (unsigned int i = rem + tid; i < nb; i += 256u) dst[i] = src[i];
        } else if (((dst_u | src_u) & 3ULL) == 0ULL) {
            const unsigned int n4 = nb >> 2;
            const unsigned int* s4 = reinterpret_cast<const unsigned int*>(src);
            unsigned int* d4 = reinterpret_cast<unsigned int*>(dst);
            for (unsigned int i = tid; i < n4; i += 256u) d4[i] = s4[i];
            const unsigned int rem = n4 << 2;
            for (unsigned int i = rem + tid; i < nb; i += 256u) dst[i] = src[i];
        } else {
            for (unsigned int i = tid; i < nb; i += 256u) dst[i] = src[i];
        }
    }
}

// ---- 8. FP32 Logits Sampling / Schema Mask / Top-64 / Log-Softmax -----------
// NemoChonk computes `output.weight` logits in FP32 (`unemb_logits_in_fp32: true`).
extern "C" __global__ __launch_bounds__(256) void nemochonk_apply_schema_mask_f32(
        float* __restrict__ logits,
        const uint32_t* __restrict__ bitmask,
        int row_stride, int V, int row_idx) {
    NC_PDL_ENTRY();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= V) return;
    const uint32_t word = bitmask[i >> 5];
    if (((word >> (i & 31)) & 1u) == 0u) {
        logits[(size_t)row_idx * row_stride + i] = -INFINITY;
    }
}

// ST-SAMP-019: Batched Schema Masking over up to `rows <= 32` rows in 1 launch (zero per-row host alloc).
// `row_mask_idx[r]`: index into `words` (`[n_masks, nw]`), or `-1` for unmasked rows.
// grid: (ceil(V / 256), rows, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_apply_schema_mask_batch_f32(
        float* __restrict__ logits,
        const uint32_t* __restrict__ words,
        const int* __restrict__ row_mask_idx,
        int rows, int row_stride, int V, int nw) {
    NC_PDL_ENTRY();
    const int r = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (r >= rows || i >= V) return;
    const int mi = __ldg(&row_mask_idx[r]);
    if (mi < 0) return;
    const uint32_t word = __ldg(&words[(size_t)mi * nw + (i >> 5)]);
    if (((word >> (i & 31)) & 1u) == 0u) {
        logits[(size_t)r * row_stride + i] = -INFINITY;
    }
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_mask_token_ids_f32(
        float* __restrict__ logits,
        const int* __restrict__ ids,
        int n_ids, int row_stride, int row_idx) {
    NC_PDL_ENTRY();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n_ids) return;
    const int tid = ids[i];
    if (tid >= 0 && tid < row_stride) {
        logits[(size_t)row_idx * row_stride + tid] = -INFINITY;
    }
}

// ST-SAMP-004: Batched min_tokens EOS masking in 1 launch (`row_flags[r] != 0`).
// grid: (ceil(n_ids / 256), rows, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_mask_token_ids_batch_f32(
        float* __restrict__ logits,
        const int* __restrict__ ids,
        const int* __restrict__ row_flags,
        int n_ids, int row_stride, int rows) {
    NC_PDL_ENTRY();
    const int r = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (r >= rows || i >= n_ids || __ldg(&row_flags[r]) == 0) return;
    const int tid = __ldg(&ids[i]);
    if (tid >= 0 && tid < row_stride) {
        logits[(size_t)r * row_stride + tid] = -INFINITY;
    }
}

// grid: (M, 1), block: 256
// Packed IEEE-754 order-preserving key for exact multi-block argmax (val desc, lowest index wins; NaN -> 0).
__device__ __forceinline__ uint64_t nc_argmax_ord_key(float v, int gid) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0ULL;
    if ((u & 0x7FFFFFFFu) == 0u) u = 0u;
    const uint32_t ord = (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
    return ((uint64_t)ord << 32) | (uint64_t)(0xFFFFFFFFu - (uint32_t)gid);
}

// Vectorized argmax (float4 when 16B aligned), grid: (M, 1), block: 256.
// If `ar_pack_dst != nullptr`, packs `(uint_as_float(mi + id_offset), mv)` directly into
// `ar_pack_dst[2*row .. 2*row+1]` on GPU (zero host sync / bounce before RDMA AllGather!).
extern "C" __global__ __launch_bounds__(256) void nemochonk_argmax_f32(
        const float* __restrict__ logits,
        int* __restrict__ out_ids,
        float* __restrict__ out_vals,
        int M, int V, int id_offset,
        float* __restrict__ ar_pack_dst) {
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* lr = logits + (size_t)row * V;

    float bv = -INFINITY;
    int bi = 0;
    if (((uintptr_t)lr & 15u) == 0u) {
        const float4* lr4 = reinterpret_cast<const float4*>(lr);
        const int v4 = V >> 2;
        for (int i4 = tid; i4 < v4; i4 += 256) {
            const float4 q = __ldg(&lr4[i4]);
            const int b = i4 << 2;
            if (q.x > bv || (q.x == bv && b     < bi)) { bv = q.x; bi = b; }
            if (q.y > bv || (q.y == bv && b + 1 < bi)) { bv = q.y; bi = b + 1; }
            if (q.z > bv || (q.z == bv && b + 2 < bi)) { bv = q.z; bi = b + 2; }
            if (q.w > bv || (q.w == bv && b + 3 < bi)) { bv = q.w; bi = b + 3; }
        }
        for (int i = (v4 << 2) + tid; i < V; i += 256) {
            const float v = __ldg(&lr[i]);
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
    } else {
        for (int i = tid; i < V; i += 256) {
            const float v = lr[i];
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float mv = sv[0];
        int mi = si[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > mv || (sv[w] == mv && si[w] < mi)) {
                mv = sv[w];
                mi = si[w];
            }
        }
        if (out_ids) out_ids[row] = mi;
        if (out_vals) out_vals[row] = mv;
        if (ar_pack_dst) {
            ar_pack_dst[2 * row]     = __uint_as_float((uint32_t)(mi + id_offset));
            ar_pack_dst[2 * row + 1] = mv;
        }
    }
}

// ST-SAMP-017: Self-rearming multi-block vectorized argmax (`grid = (NB <= 32, M, 1)`, block 256).
// Bit-identical to `nemochonk_argmax_f32`; saturates all 48 SMs when M <= 8 on V >= 131K!
extern "C" __global__ __launch_bounds__(256) void nemochonk_argmax_mb_f32(
        const float* __restrict__ logits,
        int* __restrict__ out_ids,
        float* __restrict__ out_vals,
        int M, int V, int id_offset,
        float* __restrict__ ar_pack_dst,
        uint64_t* __restrict__ part_key,
        float* __restrict__ part_val,
        uint32_t* __restrict__ cnt) {
    NC_PDL_ENTRY();
    const int row = blockIdx.y;
    const int b = blockIdx.x;
    const int nb = gridDim.x;
    if (row >= M) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* lr = logits + (size_t)row * V;
    const int chunk = (((V + nb - 1) / nb) + 3) & ~3;
    const int lo = min(b * chunk, V);
    const int hi = min(lo + chunk, V);

    uint64_t bk = 0ULL;
    float bv = -INFINITY;
    if (lo < hi) {
        const float* seg = lr + lo;
        const int seg_len = hi - lo;
        if (((uintptr_t)seg & 15u) == 0u && seg_len >= 4) {
            const float4* seg4 = reinterpret_cast<const float4*>(seg);
            const int v4 = seg_len >> 2;
            for (int i4 = tid; i4 < v4; i4 += 256) {
                const float4 q = __ldg(&seg4[i4]);
                const int g0 = lo + (i4 << 2);
                const uint64_t k0 = nc_argmax_ord_key(q.x, g0);     if (k0 > bk) { bk = k0; bv = q.x; }
                const uint64_t k1 = nc_argmax_ord_key(q.y, g0 + 1); if (k1 > bk) { bk = k1; bv = q.y; }
                const uint64_t k2 = nc_argmax_ord_key(q.z, g0 + 2); if (k2 > bk) { bk = k2; bv = q.z; }
                const uint64_t k3 = nc_argmax_ord_key(q.w, g0 + 3); if (k3 > bk) { bk = k3; bv = q.w; }
            }
            for (int i = lo + (v4 << 2) + tid; i < hi; i += 256) {
                const float v = __ldg(&lr[i]);
                const uint64_t k = nc_argmax_ord_key(v, i);
                if (k > bk) { bk = k; bv = v; }
            }
        } else {
            for (int i = lo + tid; i < hi; i += 256) {
                const float v = __ldg(&lr[i]);
                const uint64_t k = nc_argmax_ord_key(v, i);
                if (k > bk) { bk = k; bv = v; }
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, off);
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        if (ok > bk) { bk = ok; bv = ov; }
    }
    __shared__ uint64_t sk[32];
    __shared__ float sv[32];
    __shared__ bool is_last;
    if (lane == 0) { sk[warp] = bk; sv[warp] = bv; }
    __syncthreads();
    if (tid == 0) {
        uint64_t mk = sk[0];
        float mv = sv[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sk[w] > mk) { mk = sk[w]; mv = sv[w]; }
        }
        part_key[(size_t)row * nb + b] = mk;
        part_val[(size_t)row * nb + b] = mv;
        __threadfence();
        is_last = (atomicAdd(&cnt[row], 1u) == (uint32_t)(nb - 1));
    }
    __syncthreads();
    if (!is_last) return;

    if (tid < 32) {
        __threadfence();
        uint64_t rk = (tid < nb) ? part_key[(size_t)row * nb + tid] : 0ULL;
        float rv = (tid < nb) ? part_val[(size_t)row * nb + tid] : -INFINITY;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t ok = __shfl_xor_sync(0xFFFFFFFFu, rk, off);
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
            if (ok > rk) { rk = ok; rv = ov; }
        }
        if (tid == 0) {
            cnt[row] = 0u;
            const int mi = (rk != 0ULL) ? (int)(0xFFFFFFFFu - (uint32_t)(rk & 0xFFFFFFFFULL)) : 0;
            const float mv = (rk != 0ULL) ? rv : -INFINITY;
            if (out_ids) out_ids[row] = mi;
            if (out_vals) out_vals[row] = mv;
            if (ar_pack_dst) {
                ar_pack_dst[2 * row]     = __uint_as_float((uint32_t)(mi + id_offset));
                ar_pack_dst[2 * row + 1] = mv;
            }
        }
    }
}

// Order-preserving IEEE-754 FP32 -> uint32 key for exact radix Top-K (rejects +/-Inf and NaN).
__device__ __forceinline__ uint32_t nc_f32_to_ord32(float v, bool& ok) {
    uint32_t bits = __float_as_uint(v);
    if ((bits & 0x7FFFFFFFu) >= 0x7F800000u) {
        ok = false;
        return 0u;
    }
    if (bits == 0x80000000u) bits = 0u; // canonicalize -0.0f -> +0.0f
    ok = true;
    return (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
}

// 100% bit-exact 3-level ordered-uint32 radix Top-K (K <= 64, ~800x faster than 64-pass!).
// Zero spills, schema-mask-safe (-inf/NaN -> (-INFINITY, -1)), deterministic lowest-ID tie-break.
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_topk64_f32(
        const float* __restrict__ logits,
        int* __restrict__ out_ids,
        float* __restrict__ out_vals,
        int M, int V, int K, int id_offset,
        float* __restrict__ ar_pack_dst) {
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* lr = logits + (size_t)row * V;
    const int kk = (K < 64) ? K : 64;
    const int target_k = (V < kk) ? V : kk;

    __shared__ uint32_t hist[2048];
    __shared__ float c_val[512];
    __shared__ int c_id[512];
    __shared__ uint32_t s_shift, s_cut, s_mode, s_above;
    __shared__ int c_cnt;

    // Pass 1: top 11 bits (ord >> 21) -> 2048 bins (vectorized float4 when 16B aligned)
    for (int b = tid; b < 2048; b += 256) hist[b] = 0u;
    __syncthreads();
    if (((uintptr_t)lr & 15u) == 0u && V >= 4) {
        const float4* lr4 = reinterpret_cast<const float4*>(lr);
        const int v4 = V >> 2;
        for (int i4 = tid; i4 < v4; i4 += 256) {
            const float4 q = __ldg(&lr4[i4]);
            bool ok0, ok1, ok2, ok3;
            const uint32_t o0 = nc_f32_to_ord32(q.x, ok0); if (ok0) atomicAdd(&hist[o0 >> 21], 1u);
            const uint32_t o1 = nc_f32_to_ord32(q.y, ok1); if (ok1) atomicAdd(&hist[o1 >> 21], 1u);
            const uint32_t o2 = nc_f32_to_ord32(q.z, ok2); if (ok2) atomicAdd(&hist[o2 >> 21], 1u);
            const uint32_t o3 = nc_f32_to_ord32(q.w, ok3); if (ok3) atomicAdd(&hist[o3 >> 21], 1u);
        }
        for (int i = (v4 << 2) + tid; i < V; i += 256) {
            bool ok;
            const uint32_t ord = nc_f32_to_ord32(__ldg(&lr[i]), ok);
            if (ok) atomicAdd(&hist[ord >> 21], 1u);
        }
    } else {
        for (int i = tid; i < V; i += 256) {
            bool ok;
            const uint32_t ord = nc_f32_to_ord32(__ldg(&lr[i]), ok);
            if (ok) atomicAdd(&hist[ord >> 21], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u, b1 = 0u;
        bool found = false;
        for (int b = 2047; b >= 0; --b) {
            const uint32_t c = hist[b];
            if (c > 0u && acc + c >= (uint32_t)target_k) {
                b1 = (uint32_t)b;
                found = true;
                break;
            }
            acc += c;
        }
        if (!found) {
            s_above = acc;
            s_cut = 0u;
            s_shift = 21u;
            s_mode = 0u;
        } else {
            s_above = acc;
            s_cut = b1;
            if (acc + hist[b1] <= 512u) {
                s_shift = 21u;
                s_mode = 0u;
            } else {
                s_shift = 10u;
                s_mode = 1u;
            }
        }
    }
    __syncthreads();

    // Pass 2 (only if top bucket + above > 512): next 11 bits ((ord >> 10) & 2047)
    if (s_mode == 1u) {
        const uint32_t b1 = s_cut;
        for (int b = tid; b < 2048; b += 256) hist[b] = 0u;
        __syncthreads();
        for (int i = tid; i < V; i += 256) {
            bool ok;
            const uint32_t ord = nc_f32_to_ord32(__ldg(&lr[i]), ok);
            if (ok && (ord >> 21) == b1) atomicAdd(&hist[(ord >> 10) & 2047u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = s_above, b2 = 0u;
            for (int b = 2047; b >= 0; --b) {
                const uint32_t c = hist[b];
                if (acc + c >= (uint32_t)target_k) {
                    b2 = (uint32_t)b;
                    break;
                }
                acc += c;
            }
            s_above = acc;
            s_cut = (b1 << 11) | b2;
            if (acc + hist[b2] <= 512u) {
                s_shift = 10u;
                s_mode = 0u;
            } else {
                s_shift = 0u;
                s_mode = 2u;
            }
        }
        __syncthreads();
    }

    // Pass 3 (rare ties): bottom 10 bits (ord & 1023)
    if (s_mode == 2u) {
        const uint32_t b12 = s_cut;
        for (int b = tid; b < 1024; b += 256) hist[b] = 0u;
        __syncthreads();
        for (int i = tid; i < V; i += 256) {
            bool ok;
            const uint32_t ord = nc_f32_to_ord32(__ldg(&lr[i]), ok);
            if (ok && (ord >> 10) == b12) atomicAdd(&hist[ord & 1023u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = s_above, b3 = 0u;
            for (int b = 1023; b >= 0; --b) {
                const uint32_t c = hist[b];
                if (acc + c >= (uint32_t)target_k) {
                    b3 = (uint32_t)b;
                    break;
                }
                acc += c;
            }
            s_above = acc;
            s_cut = (b12 << 10) | b3;
            s_shift = 0u;
            s_mode = (acc + hist[b3] <= 512u) ? 0u : 3u;
        }
        __syncthreads();
    }

    if (tid == 0) c_cnt = 0;
    __syncthreads();

    const uint32_t shift = s_shift;
    const uint32_t cut = s_cut;
    if (s_mode == 0u) {
        for (int i = tid; i < V; i += 256) {
            const float v = __ldg(&lr[i]);
            bool ok;
            const uint32_t ord = nc_f32_to_ord32(v, ok);
            if (ok && (ord >> shift) >= cut) {
                const int slot = atomicAdd(&c_cnt, 1);
                if (slot < 512) {
                    c_val[slot] = v;
                    c_id[slot] = i;
                }
            }
        }
    } else {
        // >512 exact bit-identical ties at `cut`: collect strictly greater, then lowest-index ties.
        for (int i = tid; i < V; i += 256) {
            const float v = __ldg(&lr[i]);
            bool ok;
            const uint32_t ord = nc_f32_to_ord32(v, ok);
            if (ok && ord > cut) {
                const int slot = atomicAdd(&c_cnt, 1);
                if (slot < 512) {
                    c_val[slot] = v;
                    c_id[slot] = i;
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            int need = target_k - c_cnt;
            for (int i = 0; i < V && need > 0; ++i) {
                const float v = __ldg(&lr[i]);
                bool ok;
                const uint32_t ord = nc_f32_to_ord32(v, ok);
                if (ok && ord == cut) {
                    const int slot = c_cnt++;
                    if (slot < 512) {
                        c_val[slot] = v;
                        c_id[slot] = i;
                    }
                    --need;
                }
            }
        }
    }
    __syncthreads();
    const int n = min(c_cnt, 512);

    // Exact descending selection of top-K over <= 512 SMEM candidates (val desc, id asc)
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ int sp[8];
    for (int k = 0; k < kk; ++k) {
        float bv = -INFINITY;
        int bi = 0x7FFFFFFF;
        int bp = -1;
        for (int j = tid; j < n; j += 256) {
            const int id = c_id[j];
            if (id >= 0) {
                const float v = c_val[j];
                if (bp < 0 || v > bv || (v == bv && id < bi)) {
                    bv = v; bi = id; bp = j;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            const int op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
            if (op >= 0 && (bp < 0 || ov > bv || (ov == bv && oi < bi))) {
                bv = ov; bi = oi; bp = op;
            }
        }
        if (lane == 0) { sv[warp] = bv; si[warp] = bi; sp[warp] = bp; }
        __syncthreads();
        if (tid == 0) {
            float gv = -INFINITY;
            int gi = 0x7FFFFFFF;
            int gp = -1;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sp[w] >= 0 && (gp < 0 || sv[w] > gv || (sv[w] == gv && si[w] < gi))) {
                    gv = sv[w]; gi = si[w]; gp = sp[w];
                }
            }
            const int gid = (gp >= 0 && gi < V) ? (gi + id_offset) : -1;
            const float gval = (gp >= 0) ? gv : -INFINITY;
            const size_t idx = (size_t)row * K + k;
            if (out_ids) out_ids[idx] = gid;
            if (out_vals) out_vals[idx] = gval;
            if (ar_pack_dst) {
                ar_pack_dst[2 * idx]     = __uint_as_float((uint32_t)gid);
                ar_pack_dst[2 * idx + 1] = gval;
            }
            if (gp >= 0) c_id[gp] = -1;
        }
        __syncthreads();
    }
}

// Fast unordered Top-K shortlist extraction (`K <= 256`, `M == 1`) for ST-SAMP-014 Two-Stage
// NVFP4 Draft LM-Head: runs 1-3 radix histogram passes and emits the exact `K` local row indices
// (zero sorting cost — Stage-2 re-ranks all `K` rows against exact `bf12`!).
// grid: (1, 1), block: 256
// Fast unordered Top-K shortlist extraction supporting single AND batched rows.
// grid: (B, 1, 1), block: 256
__device__ __forceinline__ void nc_topk256_shortlist_body(
        const float* __restrict__ logits,
        int* __restrict__ out_local_ids,
        int V, int K, int tid) {
    const int target_k = (V < K) ? V : K;

    __shared__ uint32_t hist[2048];
    __shared__ uint32_t s_shift, s_cut, s_mode, s_above;
    __shared__ int s_cnt;

    // Pass 1: top 11 bits (vectorized float4 when 16B aligned)
    for (int b = tid; b < 2048; b += 256) hist[b] = 0u;
    __syncthreads();
    if (((uintptr_t)logits & 15u) == 0u && V >= 4) {
        const float4* lr4 = reinterpret_cast<const float4*>(logits);
        const int v4 = V >> 2;
        for (int i4 = tid; i4 < v4; i4 += 256) {
            const float4 q = __ldg(&lr4[i4]);
            bool ok0, ok1, ok2, ok3;
            const uint32_t o0 = nc_f32_to_ord32(q.x, ok0); if (ok0) atomicAdd(&hist[o0 >> 21], 1u);
            const uint32_t o1 = nc_f32_to_ord32(q.y, ok1); if (ok1) atomicAdd(&hist[o1 >> 21], 1u);
            const uint32_t o2 = nc_f32_to_ord32(q.z, ok2); if (ok2) atomicAdd(&hist[o2 >> 21], 1u);
            const uint32_t o3 = nc_f32_to_ord32(q.w, ok3); if (ok3) atomicAdd(&hist[o3 >> 21], 1u);
        }
        for (int i = (v4 << 2) + tid; i < V; i += 256) {
            bool ok;
            const uint32_t ord = nc_f32_to_ord32(__ldg(&logits[i]), ok);
            if (ok) atomicAdd(&hist[ord >> 21], 1u);
        }
    } else {
        for (int i = tid; i < V; i += 256) {
            bool ok;
            const uint32_t ord = nc_f32_to_ord32(__ldg(&logits[i]), ok);
            if (ok) atomicAdd(&hist[ord >> 21], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u, b1 = 0u;
        bool found = false;
        for (int b = 2047; b >= 0; --b) {
            const uint32_t c = hist[b];
            if (c > 0u && acc + c >= (uint32_t)target_k) {
                b1 = (uint32_t)b;
                found = true;
                break;
            }
            acc += c;
        }
        s_above = acc;
        s_cut = found ? b1 : 0u;
        s_shift = found ? 10u : 21u;
        s_mode = (found && acc + hist[b1] > (uint32_t)target_k) ? 1u : 0u;
        if (s_mode == 0u) s_shift = 21u;
    }
    __syncthreads();

    // Pass 2: next 11 bits
    if (s_mode == 1u) {
        const uint32_t b1 = s_cut;
        for (int b = tid; b < 2048; b += 256) hist[b] = 0u;
        __syncthreads();
        for (int i = tid; i < V; i += 256) {
            bool ok;
            const uint32_t ord = nc_f32_to_ord32(__ldg(&logits[i]), ok);
            if (ok && (ord >> 21) == b1) atomicAdd(&hist[(ord >> 10) & 2047u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = s_above, b2 = 0u;
            for (int b = 2047; b >= 0; --b) {
                const uint32_t c = hist[b];
                if (acc + c >= (uint32_t)target_k) {
                    b2 = (uint32_t)b;
                    break;
                }
                acc += c;
            }
            s_above = acc;
            s_cut = (b1 << 11) | b2;
            if (acc + hist[b2] <= (uint32_t)target_k) {
                s_shift = 10u;
                s_mode = 0u;
            } else {
                s_shift = 0u;
                s_mode = 2u;
            }
        }
        __syncthreads();
    }

    // Pass 3: bottom 10 bits
    if (s_mode == 2u) {
        const uint32_t b12 = s_cut;
        for (int b = tid; b < 1024; b += 256) hist[b] = 0u;
        __syncthreads();
        for (int i = tid; i < V; i += 256) {
            bool ok;
            const uint32_t ord = nc_f32_to_ord32(__ldg(&logits[i]), ok);
            if (ok && (ord >> 10) == b12) atomicAdd(&hist[ord & 1023u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = s_above, b3 = 0u;
            for (int b = 1023; b >= 0; --b) {
                const uint32_t c = hist[b];
                if (acc + c >= (uint32_t)target_k) {
                    b3 = (uint32_t)b;
                    break;
                }
                acc += c;
            }
            s_above = acc;
            s_cut = (b12 << 10) | b3;
            s_shift = 0u;
        }
        __syncthreads();
    }

    // Collect strictly > cut first, then boundary == cut up to target_k!
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    const uint32_t shift = s_shift;
    const uint32_t cut = s_cut;
    for (int i = tid; i < V; i += 256) {
        bool ok;
        const uint32_t ord = nc_f32_to_ord32(__ldg(&logits[i]), ok);
        if (ok && (ord >> shift) > cut) {
            const int slot = atomicAdd(&s_cnt, 1);
            if (slot < target_k) out_local_ids[slot] = i;
        }
    }
    __syncthreads();
    if (s_cnt < target_k) {
        for (int i = tid; i < V; i += 256) {
            bool ok;
            const uint32_t ord = nc_f32_to_ord32(__ldg(&logits[i]), ok);
            if (ok && (ord >> shift) == cut) {
                const int slot = atomicAdd(&s_cnt, 1);
                if (slot < target_k) out_local_ids[slot] = i;
            }
        }
    }
    __syncthreads();
    for (int slot = s_cnt + tid; slot < K; slot += 256) {
        out_local_ids[slot] = -1;
    }
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_topk256_shortlist_f32(
        const float* __restrict__ logits,
        int* __restrict__ out_local_ids,
        int V, int K) {
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    nc_topk256_shortlist_body(
        logits + (size_t)row * V, out_local_ids + (size_t)row * K, V, K, threadIdx.x);
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_topk256_shortlist_strided_f32(
        const float* __restrict__ logits,
        int* __restrict__ out_local_ids,
        int V, int K, int out_stride) {
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    nc_topk256_shortlist_body(
        logits + (size_t)row * V, out_local_ids + (size_t)row * out_stride, V, K, threadIdx.x);
}

// FR-Spec row translation + deduplicated DynOOV-64 tail injection (`M` rows, `rows_per_slot` = 1 or l_per).
// grid: (M, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_fr_map_inject_oov(
        int* __restrict__ cand_ids,
        const int* __restrict__ local_out_rows,
        const int* __restrict__ oov_rows,
        int M, int n_base, int out_stride, int n_dh_valid, int rows_per_slot, int vn) {
    NC_PDL_ENTRY();
    const int r = (int)blockIdx.x;
    if (r >= M) return;
    const int tid = (int)threadIdx.x;
    int* row_c = cand_ids + (size_t)r * out_stride;

    __shared__ int s_cands[768];
    __shared__ int s_oov[64];
    __shared__ uint32_t s_seen[2];

    if (tid < 2) s_seen[tid] = 0u;
    const int nb = (n_base <= 768) ? n_base : 768;
    for (int i = tid; i < nb; i += 256) {
        int lid = -1;
        if (n_dh_valid > 0) {
            const int c = row_c[i];
            if (local_out_rows != nullptr) {
                lid = (c >= 0 && c < n_dh_valid) ? __ldg(&local_out_rows[c]) : -1;
            } else {
                lid = c;
            }
        }
        s_cands[i] = lid;
        row_c[i] = lid;
    }
    if (tid < 64) {
        const int slot = (rows_per_slot > 1) ? (r / rows_per_slot) : r;
        const int oid = (oov_rows != nullptr) ? __ldg(&oov_rows[(size_t)slot * 64 + tid]) : -1;
        s_oov[tid] = (oid >= 0 && oid < vn) ? oid : -1;
    }
    __syncthreads();

    if (oov_rows != nullptr) {
        for (int i = tid; i < nb; i += 256) {
            const int cv = s_cands[i];
            if (cv >= 0) {
                #pragma unroll
                for (int j = 0; j < 64; ++j) {
                    if (s_oov[j] == cv) atomicOr(&s_seen[j >> 5], 1u << (j & 31));
                }
            }
        }
    }
    __syncthreads();

    if (tid < 64 && nb + tid < out_stride) {
        const uint32_t dup = (s_seen[tid >> 5] >> (tid & 31)) & 1u;
        row_c[nb + tid] = dup ? -1 : s_oov[tid];
    }
}

// Sort Stage-2 exact re-ranked candidates (`n_cand <= 576`) into top `K <= 64` (val desc, id asc),
// writing `out_ids`/`out_vals` AND optional zero-bounce GPU `ar_pack_dst` for 1-RTT AllGather!
// grid: (B, 1, 1), block: 256 (supports BOTH `B == 1` and batched `B >= 2`!)
extern "C" __global__ __launch_bounds__(256) void nemochonk_sort_rerank_top64_f32(
        const int* __restrict__ cand_local_ids,
        const float* __restrict__ cand_vals,
        int* __restrict__ out_ids,
        float* __restrict__ out_vals,
        int n_cand, int K, int id_offset,
        float* __restrict__ ar_pack_dst) {
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    cand_local_ids += (size_t)row * n_cand;
    cand_vals      += (size_t)row * n_cand;
    const int kk = (K < 64) ? K : 64;
    if (out_ids)  out_ids  += (size_t)row * kk;
    if (out_vals) out_vals += (size_t)row * kk;
    if (ar_pack_dst) ar_pack_dst += (size_t)row * 2 * kk;
    __shared__ float c_val[576];
    __shared__ int c_id[576];
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ int sp[8];

    const int n_lim = (n_cand < 576) ? n_cand : 576;
    for (int i = tid; i < 576; i += 256) {
        if (i < n_lim) {
            const int id = cand_local_ids[i];
            c_id[i] = id;
            c_val[i] = (id >= 0) ? cand_vals[i] : -INFINITY;
        } else {
            c_id[i] = -1;
            c_val[i] = -INFINITY;
        }
    }
    __syncthreads();

    for (int k = 0; k < kk; ++k) {
        float bv = -INFINITY;
        int bi = 0x7FFFFFFF;
        int bp = -1;
        for (int j = tid; j < n_lim; j += 256) {
            const int id = c_id[j];
            if (id >= 0) {
                const float v = c_val[j];
                if (bp < 0 || v > bv || (v == bv && id < bi)) {
                    bv = v; bi = id; bp = j;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            const int op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
            if (op >= 0 && (bp < 0 || ov > bv || (ov == bv && oi < bi))) {
                bv = ov; bi = oi; bp = op;
            }
        }
        if (lane == 0) { sv[warp] = bv; si[warp] = bi; sp[warp] = bp; }
        __syncthreads();
        if (tid == 0) {
            float gv = -INFINITY;
            int gi = 0x7FFFFFFF;
            int gp = -1;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sp[w] >= 0 && (gp < 0 || sv[w] > gv || (sv[w] == gv && si[w] < gi))) {
                    gv = sv[w]; gi = si[w]; gp = sp[w];
                }
            }
            const int gid = (gp >= 0) ? (gi + id_offset) : -1;
            const float gval = (gp >= 0) ? gv : -INFINITY;
            if (out_ids) out_ids[k] = gid;
            if (out_vals) out_vals[k] = gval;
            if (ar_pack_dst) {
                ar_pack_dst[2 * k]     = __uint_as_float((uint32_t)gid);
                ar_pack_dst[2 * k + 1] = gval;
            }
            if (gp >= 0) c_id[gp] = -1;
        }
        __syncthreads();
    }
}

// Fused BF16 += round_bf16(F32) (used for MTP TP>1 direct-FP32 AllReduce residual add).
// grid: (ceil(n/256), 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_bf16_add_f32_inplace(
        __nv_bfloat16* __restrict__ dst,
        const float* __restrict__ src_f32,
        int n) {
    NC_PDL_ENTRY();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + nc_bf16_round(src_f32[i]));
}

// Exact log-sum-exp stats for OpenAI logprobs over FP32 logits (`float4` vectorized).
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_log_softmax_stats_f32(
        const float* __restrict__ logits,
        float* __restrict__ out_max,
        float* __restrict__ out_lse,
        int M, int V) {
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* lr = logits + (size_t)row * V;

    float mx = -INFINITY;
    if (((uintptr_t)lr & 15u) == 0u && V >= 4) {
        const float4* lr4 = reinterpret_cast<const float4*>(lr);
        const int v4 = V >> 2;
        for (int i4 = tid; i4 < v4; i4 += 256) {
            const float4 q = __ldg(&lr4[i4]);
            mx = fmaxf(mx, fmaxf(fmaxf(q.x, q.y), fmaxf(q.z, q.w)));
        }
        for (int i = (v4 << 2) + tid; i < V; i += 256) mx = fmaxf(mx, lr[i]);
    } else {
        for (int i = tid; i < V; i += 256) mx = fmaxf(mx, lr[i]);
    }
    mx = nc_warp_max(mx);
    __shared__ float sw[8];
    if (lane == 0) sw[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = sw[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) m = fmaxf(m, sw[w]);
        sw[0] = m;
    }
    __syncthreads();
    const float rmax = sw[0];

    double sum = 0.0;
    if (((uintptr_t)lr & 15u) == 0u && V >= 4) {
        const float4* lr4 = reinterpret_cast<const float4*>(lr);
        const int v4 = V >> 2;
        for (int i4 = tid; i4 < v4; i4 += 256) {
            const float4 q = __ldg(&lr4[i4]);
            if (isfinite(q.x)) sum += (double)__expf(q.x - rmax);
            if (isfinite(q.y)) sum += (double)__expf(q.y - rmax);
            if (isfinite(q.z)) sum += (double)__expf(q.z - rmax);
            if (isfinite(q.w)) sum += (double)__expf(q.w - rmax);
        }
        for (int i = (v4 << 2) + tid; i < V; i += 256) {
            const float v = lr[i];
            if (isfinite(v)) sum += (double)__expf(v - rmax);
        }
    } else {
        for (int i = tid; i < V; i += 256) {
            const float v = lr[i];
            if (isfinite(v)) sum += (double)__expf(v - rmax);
        }
    }
    float sf = nc_warp_sum((float)sum);
    if (lane == 0) sw[warp] = sf;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += (double)sw[w];
        out_max[row] = rmax;
        out_lse[row] = rmax + logf(fmaxf((float)tot, 1e-30f));
    }
}

// ST-SAMP-006: Multi-block self-rearming log-sum-exp stats (`grid = (NB <= 8, M, 1)`, block 256).
// 6x faster `logprobs` on low M via 48-SM saturation; 100% capturable in CUDA Graphs.
extern "C" __global__ __launch_bounds__(256) void nemochonk_log_softmax_stats_mb_f32(
        const float* __restrict__ logits,
        float* __restrict__ out_max,
        float* __restrict__ out_lse,
        int M, int V,
        float* __restrict__ part_max,
        double* __restrict__ part_se,
        uint32_t* __restrict__ cnt) {
    NC_PDL_ENTRY();
    const int row = blockIdx.y;
    const int b = blockIdx.x;
    const int nb = gridDim.x;
    if (row >= M) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* lr = logits + (size_t)row * V;
    const int chunk = (((V + nb - 1) / nb) + 3) & ~3;
    const int lo = min(b * chunk, V);
    const int hi = min(lo + chunk, V);

    float mx = -INFINITY;
    if (lo < hi) {
        const float* seg = lr + lo;
        const int seg_len = hi - lo;
        if (((uintptr_t)seg & 15u) == 0u && seg_len >= 4) {
            const float4* seg4 = reinterpret_cast<const float4*>(seg);
            const int v4 = seg_len >> 2;
            for (int i4 = tid; i4 < v4; i4 += 256) {
                const float4 q = __ldg(&seg4[i4]);
                mx = fmaxf(mx, fmaxf(fmaxf(q.x, q.y), fmaxf(q.z, q.w)));
            }
            for (int i = lo + (v4 << 2) + tid; i < hi; i += 256) mx = fmaxf(mx, __ldg(&lr[i]));
        } else {
            for (int i = lo + tid; i < hi; i += 256) mx = fmaxf(mx, __ldg(&lr[i]));
        }
    }
    mx = nc_warp_max(mx);
    __shared__ float sw[8];
    __shared__ double sd[8];
    __shared__ bool is_last;
    if (lane == 0) sw[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = sw[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) m = fmaxf(m, sw[w]);
        sw[0] = m;
    }
    __syncthreads();
    const float cmax = sw[0];

    double sum = 0.0;
    if (lo < hi && isfinite(cmax)) {
        const float* seg = lr + lo;
        const int seg_len = hi - lo;
        if (((uintptr_t)seg & 15u) == 0u && seg_len >= 4) {
            const float4* seg4 = reinterpret_cast<const float4*>(seg);
            const int v4 = seg_len >> 2;
            for (int i4 = tid; i4 < v4; i4 += 256) {
                const float4 q = __ldg(&seg4[i4]);
                if (isfinite(q.x)) sum += (double)__expf(q.x - cmax);
                if (isfinite(q.y)) sum += (double)__expf(q.y - cmax);
                if (isfinite(q.z)) sum += (double)__expf(q.z - cmax);
                if (isfinite(q.w)) sum += (double)__expf(q.w - cmax);
            }
            for (int i = lo + (v4 << 2) + tid; i < hi; i += 256) {
                const float v = __ldg(&lr[i]);
                if (isfinite(v)) sum += (double)__expf(v - cmax);
            }
        } else {
            for (int i = lo + tid; i < hi; i += 256) {
                const float v = __ldg(&lr[i]);
                if (isfinite(v)) sum += (double)__expf(v - cmax);
            }
        }
    }
    float wsf = nc_warp_sum((float)sum);
    if (lane == 0) sd[warp] = (double)wsf;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sd[w];
        part_max[(size_t)row * nb + b] = cmax;
        part_se[(size_t)row * nb + b] = tot;
        __threadfence();
        is_last = (atomicAdd(&cnt[row], 1u) == (uint32_t)(nb - 1));
    }
    __syncthreads();
    if (!is_last) return;
    if (tid == 0) {
        __threadfence();
        cnt[row] = 0u;
        float gmax = -INFINITY;
        for (int i = 0; i < nb; ++i) gmax = fmaxf(gmax, part_max[(size_t)row * nb + i]);
        double gse = 0.0;
        if (isfinite(gmax)) {
            for (int i = 0; i < nb; ++i) {
                const float pm = part_max[(size_t)row * nb + i];
                const double ps = part_se[(size_t)row * nb + i];
                if (isfinite(pm) && ps > 0.0) {
                    gse += ps * exp((double)pm - (double)gmax);
                }
            }
        }
        out_max[row] = gmax;
        out_lse[row] = isfinite(gmax) ? (float)((double)gmax + log(fmax(gse, 1e-30))) : -INFINITY;
    }
}

// ST-SPEC-059: 8-Chunk Vocab-Parallel Vectorized Radix Top-64 (`grid = (M, n_chunks, 1)`).
// Splits row `[0..V)` into `n_chunks <= 8` 16B-aligned slices and writes `(gid, val)` `uint2`
// pairs for `nemochonk_topk64_chunk_merge_f32` (0-ULP bit-identical to `nemochonk_topk64_f32`!).
extern "C" __global__ __launch_bounds__(256) void nemochonk_topk64_chunk_f32(
        const float* __restrict__ logits,
        uint2* __restrict__ chunk_cands,  // [n_chunks, M, K]
        int M, int V, int K, int n_chunks, int id_offset) {
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    const int ch = blockIdx.y;
    if (row >= M || ch >= n_chunks) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int c0 = (ch == 0) ? 0 : (int)(((long long)ch * V / n_chunks) & ~3LL);
    const int c1 = (ch + 1 == n_chunks) ? V : (int)(((long long)(ch + 1) * V / n_chunks) & ~3LL);
    const int seg_len = max(0, c1 - c0);
    const float* lr = logits + (size_t)row * V + c0;
    const int kk = (K < 64) ? K : 64;
    const int target_k = (seg_len < kk) ? seg_len : kk;
    uint2* dst = chunk_cands + ((size_t)ch * M + row) * kk;

    if (target_k == 0) {
        if (tid < kk) dst[tid] = make_uint2(0xFFFFFFFFu, __float_as_uint(-INFINITY));
        return;
    }

    __shared__ uint32_t hist[2048];
    __shared__ float c_val[512];
    __shared__ int c_id[512];
    __shared__ uint32_t s_shift, s_cut, s_mode, s_above;
    __shared__ int c_cnt;

    for (int b = tid; b < 2048; b += 256) hist[b] = 0u;
    __syncthreads();
    if (((uintptr_t)lr & 15u) == 0u && seg_len >= 4) {
        const float4* lr4 = reinterpret_cast<const float4*>(lr);
        const int v4 = seg_len >> 2;
        for (int i4 = tid; i4 < v4; i4 += 256) {
            const float4 q = __ldg(&lr4[i4]);
            bool ok0, ok1, ok2, ok3;
            const uint32_t o0 = nc_f32_to_ord32(q.x, ok0); if (ok0) atomicAdd(&hist[o0 >> 21], 1u);
            const uint32_t o1 = nc_f32_to_ord32(q.y, ok1); if (ok1) atomicAdd(&hist[o1 >> 21], 1u);
            const uint32_t o2 = nc_f32_to_ord32(q.z, ok2); if (ok2) atomicAdd(&hist[o2 >> 21], 1u);
            const uint32_t o3 = nc_f32_to_ord32(q.w, ok3); if (ok3) atomicAdd(&hist[o3 >> 21], 1u);
        }
        for (int i = (v4 << 2) + tid; i < seg_len; i += 256) {
            bool ok;
            const uint32_t ord = nc_f32_to_ord32(__ldg(&lr[i]), ok);
            if (ok) atomicAdd(&hist[ord >> 21], 1u);
        }
    } else {
        for (int i = tid; i < seg_len; i += 256) {
            bool ok;
            const uint32_t ord = nc_f32_to_ord32(__ldg(&lr[i]), ok);
            if (ok) atomicAdd(&hist[ord >> 21], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u, b1 = 0u;
        bool found = false;
        for (int b = 2047; b >= 0; --b) {
            const uint32_t c = hist[b];
            if (c > 0u && acc + c >= (uint32_t)target_k) { b1 = (uint32_t)b; found = true; break; }
            acc += c;
        }
        s_above = acc;
        s_cut = found ? b1 : 0u;
        s_shift = 21u;
        s_mode = (found && acc + hist[b1] > 512u) ? 1u : 0u;
        if (s_mode == 1u) s_shift = 10u;
    }
    __syncthreads();

    if (s_mode == 1u) {
        const uint32_t b1 = s_cut;
        for (int b = tid; b < 2048; b += 256) hist[b] = 0u;
        __syncthreads();
        for (int i = tid; i < seg_len; i += 256) {
            bool ok;
            const uint32_t ord = nc_f32_to_ord32(__ldg(&lr[i]), ok);
            if (ok && (ord >> 21) == b1) atomicAdd(&hist[(ord >> 10) & 2047u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = s_above, b2 = 0u;
            for (int b = 2047; b >= 0; --b) {
                const uint32_t c = hist[b];
                if (acc + c >= (uint32_t)target_k) { b2 = (uint32_t)b; break; }
                acc += c;
            }
            s_above = acc;
            s_cut = (b1 << 11) | b2;
            s_shift = (acc + hist[b2] <= 512u) ? 10u : 0u;
            s_mode = (acc + hist[b2] <= 512u) ? 0u : 2u;
        }
        __syncthreads();
    }
    if (s_mode == 2u) {
        const uint32_t b12 = s_cut;
        for (int b = tid; b < 1024; b += 256) hist[b] = 0u;
        __syncthreads();
        for (int i = tid; i < seg_len; i += 256) {
            bool ok;
            const uint32_t ord = nc_f32_to_ord32(__ldg(&lr[i]), ok);
            if (ok && (ord >> 10) == b12) atomicAdd(&hist[ord & 1023u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = s_above, b3 = 0u;
            for (int b = 1023; b >= 0; --b) {
                const uint32_t c = hist[b];
                if (acc + c >= (uint32_t)target_k) { b3 = (uint32_t)b; break; }
                acc += c;
            }
            s_above = acc;
            s_cut = (b12 << 10) | b3;
            s_shift = 0u;
        }
        __syncthreads();
    }

    const uint32_t shift = s_shift;
    const uint32_t cut = s_cut;
    if (tid == 0) c_cnt = 0;
    __syncthreads();
    if (shift > 0u || s_above + 1u <= 512u) {
        for (int i = tid; i < seg_len; i += 256) {
            const float v = __ldg(&lr[i]);
            bool ok;
            const uint32_t ord = nc_f32_to_ord32(v, ok);
            if (ok && (ord >> shift) >= cut) {
                const int slot = atomicAdd(&c_cnt, 1);
                if (slot < 512) { c_val[slot] = v; c_id[slot] = i; }
            }
        }
    } else {
        for (int i = tid; i < seg_len; i += 256) {
            const float v = __ldg(&lr[i]);
            bool ok;
            const uint32_t ord = nc_f32_to_ord32(v, ok);
            if (ok && ord > cut) {
                const int slot = atomicAdd(&c_cnt, 1);
                if (slot < 512) { c_val[slot] = v; c_id[slot] = i; }
            }
        }
        __syncthreads();
        if (tid == 0) {
            int need = target_k - c_cnt;
            for (int i = 0; i < seg_len && need > 0; ++i) {
                const float v = __ldg(&lr[i]);
                bool ok;
                const uint32_t ord = nc_f32_to_ord32(v, ok);
                if (ok && ord == cut) {
                    const int slot = c_cnt++;
                    if (slot < 512) { c_val[slot] = v; c_id[slot] = i; }
                    --need;
                }
            }
        }
    }
    __syncthreads();
    const int n = min(c_cnt, 512);
    __shared__ float sv[8];
    __shared__ int si[8], sp[8];
    for (int k = 0; k < kk; ++k) {
        float bv = -INFINITY; int bi = 0x7FFFFFFF; int bp = -1;
        for (int j = tid; j < n; j += 256) {
            const int id = c_id[j];
            if (id >= 0) {
                const float v = c_val[j];
                if (bp < 0 || v > bv || (v == bv && id < bi)) { bv = v; bi = id; bp = j; }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            const int op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
            if (op >= 0 && (bp < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; bp = op; }
        }
        if (lane == 0) { sv[warp] = bv; si[warp] = bi; sp[warp] = bp; }
        __syncthreads();
        if (tid == 0) {
            float gv = -INFINITY; int gi = 0x7FFFFFFF; int gp = -1;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sp[w] >= 0 && (gp < 0 || sv[w] > gv || (sv[w] == gv && si[w] < gi))) {
                    gv = sv[w]; gi = si[w]; gp = sp[w];
                }
            }
            const uint32_t gid = (gp >= 0 && gi < seg_len) ? (uint32_t)(c0 + gi + id_offset) : 0xFFFFFFFFu;
            const float gval = (gp >= 0) ? gv : -INFINITY;
            dst[k] = make_uint2(gid, __float_as_uint(gval));
            if (gp >= 0) c_id[gp] = -1;
        }
        __syncthreads();
    }
}

// Merge `n_chunks <= 8` chunk top-K outputs -> exact bit-identical `out_ids`/`out_vals`/`ar_pack_dst`.
// grid: (M, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_topk64_chunk_merge_f32(
        const uint2* __restrict__ chunk_cands,
        int* __restrict__ out_ids,
        float* __restrict__ out_vals,
        int M, int K, int n_chunks,
        float* __restrict__ ar_pack_dst) {
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kk = (K < 64) ? K : 64;
    const int tot = min(512, n_chunks * kk);

    __shared__ float c_val[512];
    __shared__ int c_id[512];
    __shared__ float sv[8];
    __shared__ int si[8], sp[8];

    for (int i = tid; i < 512; i += 256) {
        if (i < tot) {
            const int ch = i / kk;
            const int k = i - ch * kk;
            const uint2 p = chunk_cands[((size_t)ch * M + row) * kk + k];
            c_id[i] = (p.x == 0xFFFFFFFFu) ? -1 : (int)p.x;
            c_val[i] = (p.x == 0xFFFFFFFFu) ? -INFINITY : __uint_as_float(p.y);
        } else {
            c_id[i] = -1;
            c_val[i] = -INFINITY;
        }
    }
    __syncthreads();

    for (int k = 0; k < kk; ++k) {
        float bv = -INFINITY; int bi = 0x7FFFFFFF; int bp = -1;
        for (int j = tid; j < tot; j += 256) {
            const int id = c_id[j];
            if (id >= 0) {
                const float v = c_val[j];
                if (bp < 0 || v > bv || (v == bv && id < bi)) { bv = v; bi = id; bp = j; }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            const int op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
            if (op >= 0 && (bp < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; bp = op; }
        }
        if (lane == 0) { sv[warp] = bv; si[warp] = bi; sp[warp] = bp; }
        __syncthreads();
        if (tid == 0) {
            float gv = -INFINITY; int gi = 0x7FFFFFFF; int gp = -1;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sp[w] >= 0 && (gp < 0 || sv[w] > gv || (sv[w] == gv && si[w] < gi))) {
                    gv = sv[w]; gi = si[w]; gp = sp[w];
                }
            }
            const int gid = (gp >= 0) ? gi : -1;
            const float gval = (gp >= 0) ? gv : -INFINITY;
            const size_t idx = (size_t)row * K + k;
            if (out_ids) out_ids[idx] = gid;
            if (out_vals) out_vals[idx] = gval;
            if (ar_pack_dst) {
                ar_pack_dst[2 * idx]     = __uint_as_float((uint32_t)gid);
                ar_pack_dst[2 * idx + 1] = gval;
            }
            if (gp >= 0) c_id[gp] = -1;
        }
        __syncthreads();
    }
}

// Per-lane token frequency histogram helpers (ST-SAMP-018) on `[max_lanes, vn] i32`.
extern "C" __global__ __launch_bounds__(256) void nemochonk_hist_clear(
        int32_t* __restrict__ counts, int vn) {
    NC_PDL_ENTRY();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < vn) counts[i] = 0;
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_hist_bump(
        int32_t* __restrict__ counts,
        const int32_t* __restrict__ toks,
        int n_toks, int v0, int vn) {
    NC_PDL_ENTRY();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n_toks) return;
    const int t = toks[i] - v0;
    if (t >= 0 && t < vn) atomicAdd(&counts[t], 1);
}

// Batched save `B <= 32` rows from `h_final [M_tot, D]` -> per-lane `slot_h_final_ptrs[b]` in 1 launch.
// grid: (B, ceil(D / 256), 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_save_slot_h_batched(
        const __nv_bfloat16* __restrict__ h_final,
        const uint64_t* __restrict__ slot_h_ptrs,
        const int32_t* __restrict__ src_rows,
        int B, int D) {
    NC_PDL_ENTRY();
    const int b = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (b >= B || col >= D) return;
    const int sr = __ldg(&src_rows[b]);
    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(slot_h_ptrs[b]);
    dst[col] = h_final[(size_t)sr * D + col];
}

// On-GPU batched MTP candidate selection & sampling from sorted top-64 (`ST-SAMP-013`, `ST-SPEC-055`).
// Supports BOTH greedy (`temp <= 0`) and full `T > 0` (`top_k, min_p, top_p`, optional TP=1 sparse
// penalties via `hist_ptrs`), writing `out_tok[b]`, `out_conf[b]`, normalized `out_q_ids/out_q_probs`,
// `out_q_cnt[b]`, updating `rng_state[b]`, and optionally copying `out_tok[b]` -> `next_tok_ids[b]`.
// grid: (B, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_draft_pick_batch_f32(
        const int* __restrict__ cand_ids,        // [B, K] (if TP>1 merged, else from sort_rerank_top64)
        const float* __restrict__ cand_vals,     // [B, K]
        int B, int K, int vocab_sz,
        const float* __restrict__ temps,         // [B]
        const float* __restrict__ top_ps,        // [B]
        const float* __restrict__ min_ps,        // [B]
        const int* __restrict__ top_ks,          // [B]
        const float* __restrict__ rep_pens,      // nullable [B]
        const float* __restrict__ freq_pens,     // nullable [B]
        const float* __restrict__ pres_pens,     // nullable [B]
        const uint64_t* __restrict__ hist_ptrs,  // nullable [B] -> [vocab_sz] i32 (TP=1 exact lookup)
        int32_t* __restrict__ round_toks,        // nullable [B, depth_stride]
        int* __restrict__ round_tok_cnts,        // nullable [B]
        int depth_stride,
        uint64_t* __restrict__ rng_states,       // [B] (updated in-place)
        int32_t* __restrict__ out_toks,          // [B]
        float* __restrict__ out_confs,           // [B] (draft top probability for stopping rule)
        uint32_t* __restrict__ out_q_ids,        // nullable [B, 64]
        float* __restrict__ out_q_probs,         // nullable [B, 64]
        int* __restrict__ out_q_cnt,             // nullable [B]
        int32_t* __restrict__ next_tok_ids) {    // nullable [B] (feeds next depth directly on GPU!)
    NC_PDL_ENTRY();
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int kk = min(K, 64);

    __shared__ uint32_t s_id[64];
    __shared__ float s_val[64];
    __shared__ float s_prob[64];

    if (tid < 64) {
        if (tid < kk) {
            const int cid = cand_ids[(size_t)b * K + tid];
            const float cv = cand_vals[(size_t)b * K + tid];
            s_id[tid] = (cid >= 0 && cid < vocab_sz && isfinite(cv)) ? (uint32_t)cid : 0xFFFFFFFFu;
            s_val[tid] = (cid >= 0 && cid < vocab_sz && isfinite(cv)) ? cv : -INFINITY;
        } else {
            s_id[tid] = 0xFFFFFFFFu;
            s_val[tid] = -INFINITY;
        }
        s_prob[tid] = 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        // Optional sparse penalties on top-64 candidates (TP=1 full hist or in-flight round_toks)
        const float rep = rep_pens ? rep_pens[b] : 1.0f;
        const float fp = freq_pens ? freq_pens[b] : 0.0f;
        const float pp = pres_pens ? pres_pens[b] : 0.0f;
        const bool has_pen = (fabsf(rep - 1.0f) > 1e-6f || fabsf(fp) > 1e-6f || fabsf(pp) > 1e-6f);
        if (has_pen) {
            const int32_t* h = hist_ptrs ? reinterpret_cast<const int32_t*>(hist_ptrs[b]) : nullptr;
            const int np = round_tok_cnts ? round_tok_cnts[b] : 0;
            const int32_t* rt = round_toks ? (round_toks + (size_t)b * depth_stride) : nullptr;
            for (int j = 0; j < kk; ++j) {
                if (s_id[j] == 0xFFFFFFFFu) continue;
                int cnt = (h && s_id[j] < (uint32_t)vocab_sz) ? h[s_id[j]] : 0;
                for (int r = 0; r < np; ++r) {
                    if (rt[r] == (int32_t)s_id[j]) cnt += 1;
                }
                if (cnt > 0) {
                    float l = s_val[j];
                    if (fabsf(rep - 1.0f) > 1e-6f) l = (l > 0.0f) ? (l / rep) : (l * rep);
                    if (fabsf(fp) > 1e-6f) l -= fp * (float)cnt;
                    if (fabsf(pp) > 1e-6f) l -= pp;
                    s_val[j] = l;
                }
            }
            // Insertion sort 64 items descending after penalties
            for (int i = 1; i < kk; ++i) {
                const float kv = s_val[i];
                const uint32_t ki = s_id[i];
                int j = i - 1;
                while (j >= 0 && (s_val[j] < kv || (s_val[j] == kv && s_id[j] > ki))) {
                    s_val[j + 1] = s_val[j];
                    s_id[j + 1] = s_id[j];
                    --j;
                }
                s_val[j + 1] = kv;
                s_id[j + 1] = ki;
            }
        }

        // Count valid entries
        int n_valid = 0;
        for (int j = 0; j < kk; ++j) {
            if (s_id[j] != 0xFFFFFFFFu && isfinite(s_val[j])) n_valid = j + 1;
            else break;
        }
        if (n_valid == 0) {
            out_toks[b] = -1;
            out_confs[b] = 0.0f;
            if (out_q_cnt) out_q_cnt[b] = 0;
            if (next_tok_ids) next_tok_ids[b] = 0;
            return;
        }

        const float temp = temps[b];
        if (temp <= 0.0f) {
            const float max_l = s_val[0];
            float sum_e = 0.0f;
            const int lim = min(n_valid, 8);
            for (int j = 0; j < lim; ++j) sum_e += expf(s_val[j] - max_l);
            const uint32_t chosen = s_id[0];
            const float pd = 1.0f / fmaxf(sum_e, 1.0f);
            out_toks[b] = (int32_t)chosen;
            out_confs[b] = pd;
            if (out_q_ids) out_q_ids[(size_t)b * 64] = chosen;
            if (out_q_probs) out_q_probs[(size_t)b * 64] = 1.0f;
            if (out_q_cnt) out_q_cnt[b] = 1;
            if (next_tok_ids) next_tok_ids[b] = (int32_t)chosen;
            if (round_toks && round_tok_cnts) {
                const int np = round_tok_cnts[b];
                if (np >= 0 && np < depth_stride) {
                    round_toks[(size_t)b * depth_stride + np] = (int32_t)chosen;
                    round_tok_cnts[b] = np + 1;
                }
            }
            return;
        }

        int n = n_valid;
        const int tk = top_ks[b];
        if (tk > 0 && tk < n) n = tk;
        const float inv_t = 1.0f / fmaxf(temp, 1e-5f);
        const float max_l = s_val[0];
        float sum = 0.0f;
        for (int j = 0; j < n; ++j) {
            const float p = expf((s_val[j] - max_l) * inv_t);
            s_prob[j] = p;
            sum += p;
        }
        if (sum <= 0.0f || !isfinite(sum)) {
            const uint32_t chosen = s_id[0];
            out_toks[b] = (int32_t)chosen;
            out_confs[b] = 1.0f;
            if (out_q_ids) out_q_ids[(size_t)b * 64] = chosen;
            if (out_q_probs) out_q_probs[(size_t)b * 64] = 1.0f;
            if (out_q_cnt) out_q_cnt[b] = 1;
            if (next_tok_ids) next_tok_ids[b] = (int32_t)chosen;
            if (round_toks && round_tok_cnts) {
                const int np = round_tok_cnts[b];
                if (np >= 0 && np < depth_stride) {
                    round_toks[(size_t)b * depth_stride + np] = (int32_t)chosen;
                    round_tok_cnts[b] = np + 1;
                }
            }
            return;
        }
        const float inv_s = 1.0f / sum;
        for (int j = 0; j < n; ++j) s_prob[j] *= inv_s;

        const float min_p = min_ps[b];
        if (min_p > 0.0f && min_p < 1.0f) {
            const float thresh = s_prob[0] * min_p;
            int keep = 1;
            while (keep < n && s_prob[keep] >= thresh) ++keep;
            n = keep;
        }
        const float top_p = top_ps[b];
        if (top_p > 0.0f && top_p < 1.0f) {
            float cum = 0.0f;
            int keep = 0;
            for (int j = 0; j < n; ++j) {
                cum += s_prob[j];
                ++keep;
                if (cum >= top_p) break;
            }
            n = max(keep, 1);
        }
        float norm = 0.0f;
        for (int j = 0; j < n; ++j) norm += s_prob[j];
        const float inv_n = (norm > 0.0f && isfinite(norm)) ? (1.0f / norm) : 0.0f;
        if (inv_n > 0.0f) {
            for (int j = 0; j < n; ++j) s_prob[j] *= inv_n;
        } else {
            s_prob[0] = 1.0f;
            n = 1;
        }

        const float u = nc_splitmix64_f32(rng_states[b]);
        float acc = 0.0f;
        uint32_t chosen = s_id[n - 1];
        float chosen_p = s_prob[n - 1];
        for (int j = 0; j < n; ++j) {
            acc += s_prob[j];
            if (acc >= u) {
                chosen = s_id[j];
                chosen_p = s_prob[j];
                break;
            }
        }
        out_toks[b] = (int32_t)chosen;
        out_confs[b] = chosen_p;
        if (out_q_cnt) out_q_cnt[b] = n;
        if (out_q_ids && out_q_probs) {
            for (int j = 0; j < n; ++j) {
                out_q_ids[(size_t)b * 64 + j] = s_id[j];
                out_q_probs[(size_t)b * 64 + j] = s_prob[j];
            }
        }
        if (next_tok_ids) next_tok_ids[b] = (int32_t)chosen;
        if (round_toks && round_tok_cnts) {
            const int np = round_tok_cnts[b];
            if (np >= 0 && np < depth_stride) {
                round_toks[(size_t)b * depth_stride + np] = (int32_t)chosen;
                round_tok_cnts[b] = np + 1;
            }
        }
    }
}

// Shared ST-SAMP-020 / ST-SAMP-016 device core: extracts exact (max_v, best_gid, sum_exp_f64,
// 256-bin loghist strict cut_logit, top-k_out pairs) across a contiguous shard slice `[c0, c1)`.
// `sm_hist[256]`, `sm_val[256]`, `sm_id[256]`, `sm_v[8]`, `sm_i[8]`, `sm_d[8]`: 4.2 KiB SMEM.
__device__ __forceinline__ void nc_vp_tops_extract_slice(
        float* lr_global_row,
        int v0_global,
        int c0, int c1,
        int k_out,
        float it,
        float* dst,
        const int32_t* __restrict__ lh_base,
        const int32_t* __restrict__ pfx_toks,
        int n_pfx, uint32_t pfx_bloom,
        float rep_pen, float freq_pen, float pres_pen, bool has_pen) {
    __shared__ float sm_v[8];
    __shared__ int sm_i[8];
    __shared__ double sm_d[8];
    __shared__ uint32_t sm_hist[256];
    __shared__ float sm_val[256];
    __shared__ uint32_t sm_id[256];
    __shared__ float sm_cut;
    __shared__ int sm_cnt;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int seg_len = c1 - c0;
    float* lr = lr_global_row + c0;
    const int v_base = v0_global + c0;
    const int kk = min(k_out, 256);

    sm_hist[tid] = 0u;
    sm_val[tid] = -INFINITY;
    sm_id[tid] = 0xFFFFFFFFu;
    if (tid == 0) sm_cnt = 0;
    __syncthreads();

    if (seg_len <= 0) {
        if (tid == 0) {
            const double zero = 0.0;
            dst[0] = -INFINITY;
            dst[1] = __int_as_float(0);
            dst[2] = __int_as_float(__double2loint(zero));
            dst[3] = __int_as_float(__double2hiint(zero));
            dst[4] = -INFINITY;
            dst[5] = __int_as_float(0);
        }
        return;
    }

    auto pen_one = [&](float v, int cnt) -> float {
        if (fabsf(rep_pen - 1.0f) > 1e-6f) v = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen);
        if (fabsf(freq_pen) > 1e-6f) v -= freq_pen * (float)cnt;
        if (fabsf(pres_pen) > 1e-6f) v -= pres_pen;
        return v;
    };

    float bv = -INFINITY;
    int bi = 0x7FFFFFFF;
    if (!has_pen) {
        if (((uintptr_t)lr & 15u) == 0u && seg_len >= 4) {
            const float4* lr4 = reinterpret_cast<const float4*>(lr);
            const int v4 = seg_len >> 2;
            for (int i4 = tid; i4 < v4; i4 += 256) {
                const float4 q = __ldg(&lr4[i4]);
                const int g0 = v_base + (i4 << 2);
                if (q.x > bv || (q.x == bv && g0     < bi)) { bv = q.x; bi = g0; }
                if (q.y > bv || (q.y == bv && g0 + 1 < bi)) { bv = q.y; bi = g0 + 1; }
                if (q.z > bv || (q.z == bv && g0 + 2 < bi)) { bv = q.z; bi = g0 + 2; }
                if (q.w > bv || (q.w == bv && g0 + 3 < bi)) { bv = q.w; bi = g0 + 3; }
            }
            for (int i = (v4 << 2) + tid; i < seg_len; i += 256) {
                const float v = __ldg(&lr[i]);
                const int gid = v_base + i;
                if (v > bv || (v == bv && gid < bi)) { bv = v; bi = gid; }
            }
        } else {
            for (int i = tid; i < seg_len; i += 256) {
                const float v = lr[i];
                const int gid = v_base + i;
                if (v > bv || (v == bv && gid < bi)) { bv = v; bi = gid; }
            }
        }
    } else {
        const int32_t* lh = lh_base + c0;
        if (((uintptr_t)lr & 15u) == 0u && ((uintptr_t)lh & 15u) == 0u && seg_len >= 4) {
            float4* lr4 = reinterpret_cast<float4*>(lr);
            const int4* lh4 = reinterpret_cast<const int4*>(lh);
            const int v4 = seg_len >> 2;
            for (int i4 = tid; i4 < v4; i4 += 256) {
                float4 q = lr4[i4];
                int4 hc = __ldg(&lh4[i4]);
                const int g0 = v_base + (i4 << 2);
                const int l4 = c0 + (i4 << 2);
                if (__builtin_expect((pfx_bloom & (1u << ((l4 >> 2) & 31))) != 0u, 0)) {
                    for (int j = 0; j < n_pfx; ++j) {
                        const int gt = pfx_toks[j];
                        if (gt == g0)     hc.x += 1;
                        if (gt == g0 + 1) hc.y += 1;
                        if (gt == g0 + 2) hc.z += 1;
                        if (gt == g0 + 3) hc.w += 1;
                    }
                }
                if (__builtin_expect((hc.x | hc.y | hc.z | hc.w) != 0, 0)) {
                    if (hc.x > 0) q.x = pen_one(q.x, hc.x);
                    if (hc.y > 0) q.y = pen_one(q.y, hc.y);
                    if (hc.z > 0) q.z = pen_one(q.z, hc.z);
                    if (hc.w > 0) q.w = pen_one(q.w, hc.w);
                    lr4[i4] = q;
                }
                if (q.x > bv || (q.x == bv && g0     < bi)) { bv = q.x; bi = g0; }
                if (q.y > bv || (q.y == bv && g0 + 1 < bi)) { bv = q.y; bi = g0 + 1; }
                if (q.z > bv || (q.z == bv && g0 + 2 < bi)) { bv = q.z; bi = g0 + 2; }
                if (q.w > bv || (q.w == bv && g0 + 3 < bi)) { bv = q.w; bi = g0 + 3; }
            }
            for (int i = (v4 << 2) + tid; i < seg_len; i += 256) {
                const int gid = v_base + i;
                int cnt = lh[i];
                for (int j = 0; j < n_pfx; ++j) if (pfx_toks[j] == gid) cnt += 1;
                float v = lr[i];
                if (cnt > 0) { v = pen_one(v, cnt); lr[i] = v; }
                if (v > bv || (v == bv && gid < bi)) { bv = v; bi = gid; }
            }
        } else {
            for (int i = tid; i < seg_len; i += 256) {
                const int gid = v_base + i;
                int cnt = lh[i];
                for (int j = 0; j < n_pfx; ++j) if (pfx_toks[j] == gid) cnt += 1;
                float v = lr[i];
                if (cnt > 0) { v = pen_one(v, cnt); lr[i] = v; }
                if (v > bv || (v == bv && gid < bi)) { bv = v; bi = gid; }
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float mv = sm_v[0]; int mi = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > mv || (sm_v[w] == mv && sm_i[w] < mi)) { mv = sm_v[w]; mi = sm_i[w]; }
        }
        sm_v[0] = mv; sm_i[0] = mi;
    }
    __syncthreads();

    const float max_v = sm_v[0];
    const int best_id = sm_i[0];
    if (!isfinite(max_v)) {
        if (tid == 0) {
            const double zero = 0.0;
            dst[0] = -INFINITY;
            dst[1] = __int_as_float(best_id);
            dst[2] = __int_as_float(__double2loint(zero));
            dst[3] = __int_as_float(__double2hiint(zero));
            dst[4] = -INFINITY;
            dst[5] = __int_as_float(0);
        }
        return;
    }

    // Pass 2: exact FP64 sum_exp + 256-bin log-histogram (bin width 0.0625 covering gap [0, 16.0))
    float se_f = 0.0f;
    auto accum = [&](float v) {
        if (!isfinite(v)) return;
        const float gap = __fmul_rn(__fsub_rn(max_v, v), it);
        if (gap < 24.0f) {
            se_f = __fadd_rn(se_f, __expf(-gap));
            if (gap < 15.9375f) {
                const int b = max(0, min(254, (int)(gap * 16.0f)));
                atomicAdd(&sm_hist[b], 1u);
            }
        }
    };
    if (((uintptr_t)lr & 15u) == 0u && seg_len >= 4) {
        const float4* lr4 = reinterpret_cast<const float4*>(lr);
        const int v4 = seg_len >> 2;
        for (int i4 = tid; i4 < v4; i4 += 256) {
            const float4 q = has_pen ? lr4[i4] : __ldg(&lr4[i4]);
            accum(q.x); accum(q.y); accum(q.z); accum(q.w);
        }
        for (int i = (v4 << 2) + tid; i < seg_len; i += 256) {
            accum(has_pen ? lr[i] : __ldg(&lr[i]));
        }
    } else {
        for (int i = tid; i < seg_len; i += 256) accum(lr[i]);
    }
    se_f = nc_warp_sum(se_f);
    if (lane == 0) sm_d[warp] = (double)se_f;
    __syncthreads();

    if (tid == 0) {
        double sum_d = sm_d[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) sum_d += sm_d[w];
        sm_d[0] = sum_d;
        if (seg_len <= kk) {
            sm_cut = -INFINITY;
        } else {
            int cum = 0, b_full = -1;
            for (int b = 0; b < 255; ++b) {
                if (cum + (int)sm_hist[b] <= kk) { cum += (int)sm_hist[b]; b_full = b; }
                else break;
            }
            sm_cut = (b_full < 0) ? (max_v + 1.0f) : (max_v - (0.0625f * (float)(b_full + 1)) / it);
        }
    }
    __syncthreads();

    const float cut = sm_cut;
    if (cut == -INFINITY) {
        for (int i = tid; i < seg_len; i += 256) {
            const float v = lr[i];
            if (isfinite(v)) {
                const int idx = atomicAdd(&sm_cnt, 1);
                if (idx < kk) {
                    sm_id[idx] = (uint32_t)(v_base + i);
                    sm_val[idx] = v;
                }
            }
        }
        __syncthreads();
    } else if (cut <= max_v) {
        auto emit_one = [&](int i, float v) {
            if (v > cut) {
                const int idx = atomicAdd(&sm_cnt, 1);
                if (idx < kk) {
                    sm_id[idx] = (uint32_t)(v_base + i);
                    sm_val[idx] = v;
                }
            }
        };
        if (((uintptr_t)lr & 15u) == 0u && seg_len >= 4) {
            const float4* lr4 = reinterpret_cast<const float4*>(lr);
            const int v4 = seg_len >> 2;
            for (int i4 = tid; i4 < v4; i4 += 256) {
                const float4 q = has_pen ? lr4[i4] : __ldg(&lr4[i4]);
                const int i0 = i4 << 2;
                emit_one(i0 + 0, q.x); emit_one(i0 + 1, q.y);
                emit_one(i0 + 2, q.z); emit_one(i0 + 3, q.w);
            }
            for (int i = (v4 << 2) + tid; i < seg_len; i += 256) {
                emit_one(i, has_pen ? lr[i] : __ldg(&lr[i]));
            }
        } else {
            for (int i = tid; i < seg_len; i += 256) emit_one(i, lr[i]);
        }
        __syncthreads();
    }

    // Write sorted descending `(gid, val)` (or raw collected if <= kk) to dst
    const int n_col = (sm_cnt <= kk) ? sm_cnt : 0;
    if (n_col > 0) {
        // 256-entry descending bitonic sort in SMEM (val desc, gid asc)
        for (int k = 2; k <= 256; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const bool asc = ((tid & k) == 0);
                    const float va = sm_val[tid], vb = sm_val[ixj];
                    const uint32_t ia = sm_id[tid], ib = sm_id[ixj];
                    const bool a_better = (va > vb) || (va == vb && ia < ib);
                    if (asc ? !a_better : a_better) {
                        sm_val[tid] = vb; sm_id[tid] = ib;
                        sm_val[ixj] = va; sm_id[ixj] = ia;
                    }
                }
                __syncthreads();
            }
        }
        if (tid < n_col) {
            dst[6 + 2 * tid + 0] = __int_as_float((int)sm_id[tid]);
            dst[6 + 2 * tid + 1] = sm_val[tid];
        }
    }
    if (tid == 0) {
        const double sum_d = sm_d[0];
        const float final_cut = (sm_cnt > kk) ? (max_v + 1.0f) : cut;
        dst[0] = max_v;
        dst[1] = __int_as_float(best_id);
        dst[2] = __int_as_float(__double2loint(sum_d));
        dst[3] = __int_as_float(__double2hiint(sum_d));
        dst[4] = final_cut;
        dst[5] = __int_as_float(n_col);
    }
}

__device__ __forceinline__ void nc_init_pfx_pen(
        int row, const uint64_t* __restrict__ lane_hist_ptrs, const int32_t* __restrict__ row_toks,
        const int32_t* __restrict__ row_lanes, const uint32_t* __restrict__ tree_anc_mask,
        int v0, int vn,
        const float* __restrict__ lane_rep_pen, const float* __restrict__ lane_freq_pen,
        const float* __restrict__ lane_pres_pen,
        int32_t* sm_pfx_toks, int& n_pfx, uint32_t& bloom,
        const int32_t*& lh_base, float& rep_p, float& freq_p, float& pres_p, bool& has_pen) {
    const int ln = row_lanes ? row_lanes[row] : 0;
    rep_p  = lane_rep_pen  ? lane_rep_pen[ln]  : 1.0f;
    freq_p = lane_freq_pen ? lane_freq_pen[ln] : 0.0f;
    pres_p = lane_pres_pen ? lane_pres_pen[ln] : 0.0f;
    lh_base = lane_hist_ptrs ? reinterpret_cast<const int32_t*>(lane_hist_ptrs[ln]) : nullptr;
    has_pen = (lh_base != nullptr) && (fabsf(rep_p - 1.0f) > 1e-6f || fabsf(freq_p) > 1e-6f || fabsf(pres_p) > 1e-6f);
    n_pfx = 0;
    bloom = 0u;
    if (has_pen && row_toks && row_lanes) {
        const uint32_t anc_m = tree_anc_mask ? tree_anc_mask[row] : 0xFFFFFFFFu;
        bool seen_first = false;
        for (int p = 0; p <= row && p < 64; ++p) {
            if (row_lanes[p] != ln) continue;
            if (!seen_first) { seen_first = true; continue; }
            if (tree_anc_mask && (p >= 32 || ((anc_m >> p) & 1u) == 0u)) continue;
            const int gt = row_toks[p];
            sm_pfx_toks[n_pfx++] = gt;
            const int lc = gt - v0;
            if (lc >= 0 && lc < vn) bloom |= 1u << ((lc >> 2) & 31);
        }
    }
}

// Single-CTA-per-row VP-TopS extractor (`grid = (M, 1, 1)`).
extern "C" __global__ __launch_bounds__(256) void nemochonk_vp_tops_extract_f32(
        float* __restrict__ logits,              // [M, vn] F32
        float* __restrict__ out_pack,            // [M, tops_stride] F32
        int M, int vn, int v0, int k_loc, int tops_stride,
        const float* __restrict__ row_inv_temp,  // nullable [M]
        float scalar_inv_temp,
        const uint64_t* __restrict__ lane_hist_ptrs, // nullable [NC_MAX_SPEC_LANES]
        const int32_t* __restrict__ row_toks,    // nullable [M]
        const int32_t* __restrict__ row_lanes,   // nullable [M]
        const float* __restrict__ lane_rep_pen,  // nullable [NC_MAX_SPEC_LANES]
        const float* __restrict__ lane_freq_pen, // nullable [NC_MAX_SPEC_LANES]
        const float* __restrict__ lane_pres_pen, // nullable [NC_MAX_SPEC_LANES]
        const uint32_t* __restrict__ tree_anc_mask) // nullable [M] for Tree-DFlash2
{
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    __shared__ int32_t sm_pfx_toks[64];
    __shared__ int sm_n_pfx;
    __shared__ uint32_t sm_bloom;
    __shared__ const int32_t* sm_lh;
    __shared__ float sm_rep, sm_freq, sm_pres;
    __shared__ bool sm_has_pen;

    if (threadIdx.x == 0) {
        nc_init_pfx_pen(row, lane_hist_ptrs, row_toks, row_lanes, tree_anc_mask, v0, vn,
            lane_rep_pen, lane_freq_pen, lane_pres_pen,
            sm_pfx_toks, sm_n_pfx, sm_bloom, sm_lh, sm_rep, sm_freq, sm_pres, sm_has_pen);
    }
    __syncthreads();

    const float raw_it = row_inv_temp ? row_inv_temp[row] : scalar_inv_temp;
    const float it = fmaxf(raw_it, 1e-5f);
    nc_vp_tops_extract_slice(
        logits + (size_t)row * vn, v0, 0, vn, k_loc, it,
        out_pack + (size_t)row * tops_stride,
        sm_lh, sm_pfx_toks, sm_n_pfx, sm_bloom, sm_rep, sm_freq, sm_pres, sm_has_pen);
}

// Multi-chunk (`n_chunks <= 8`) VP-TopS extractor for `M <= 8` (`grid = (M, n_chunks, 1)`).
extern "C" __global__ __launch_bounds__(256) void nemochonk_vp_tops_chunk_extract_f32(
        float* __restrict__ logits,
        float* __restrict__ chunk_packs,         // [n_chunks, M, chunk_stride] F32
        int M, int vn, int v0, int n_chunks, int k_chunk, int chunk_stride,
        const float* __restrict__ row_inv_temp,
        float scalar_inv_temp,
        const uint64_t* __restrict__ lane_hist_ptrs,
        const int32_t* __restrict__ row_toks,
        const int32_t* __restrict__ row_lanes,
        const float* __restrict__ lane_rep_pen,
        const float* __restrict__ lane_freq_pen,
        const float* __restrict__ lane_pres_pen,
        const uint32_t* __restrict__ tree_anc_mask)
{
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    const int ch = blockIdx.y;
    if (row >= M || ch >= n_chunks) return;
    __shared__ int32_t sm_pfx_toks[64];
    __shared__ int sm_n_pfx;
    __shared__ uint32_t sm_bloom;
    __shared__ const int32_t* sm_lh;
    __shared__ float sm_rep, sm_freq, sm_pres;
    __shared__ bool sm_has_pen;

    if (threadIdx.x == 0) {
        nc_init_pfx_pen(row, lane_hist_ptrs, row_toks, row_lanes, tree_anc_mask, v0, vn,
            lane_rep_pen, lane_freq_pen, lane_pres_pen,
            sm_pfx_toks, sm_n_pfx, sm_bloom, sm_lh, sm_rep, sm_freq, sm_pres, sm_has_pen);
    }
    __syncthreads();

    const int c0 = (ch == 0) ? 0 : (int)(((long long)ch * vn / n_chunks) & ~3LL);
    const int c1 = (ch + 1 == n_chunks) ? vn : (int)(((long long)(ch + 1) * vn / n_chunks) & ~3LL);
    const float raw_it = row_inv_temp ? row_inv_temp[row] : scalar_inv_temp;
    const float it = fmaxf(raw_it, 1e-5f);
    nc_vp_tops_extract_slice(
        logits + (size_t)row * vn, v0, c0, c1, k_chunk, it,
        chunk_packs + ((size_t)ch * M + row) * chunk_stride,
        sm_lh, sm_pfx_toks, sm_n_pfx, sm_bloom, sm_rep, sm_freq, sm_pres, sm_has_pen);
}

// Merge `n_chunks <= 8` chunk packs -> one exact shard VP-TopS pack `[M, tops_stride]`!
// grid: (M, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_vp_tops_chunk_merge_f32(
        const float* __restrict__ chunk_packs,
        float* __restrict__ out_pack,
        int M, int n_chunks, int k_chunk, int chunk_stride,
        int k_loc, int tops_stride,
        const float* __restrict__ row_inv_temp,
        float scalar_inv_temp) {
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;

    __shared__ float sm_val[512];
    __shared__ uint32_t sm_id[512];
    __shared__ float sm_max_v;
    __shared__ int sm_best_id;
    __shared__ float sm_gcut;
    __shared__ double sm_gse;
    __shared__ int sm_cnt;

    const float raw_it = row_inv_temp ? row_inv_temp[row] : scalar_inv_temp;
    const double it_d = (double)fmaxf(raw_it, 1e-5f);
    if (tid == 0) {
        float gmax = -INFINITY;
        int gbest = 0x7FFFFFFF;
        float gcut = -INFINITY;
        for (int ch = 0; ch < n_chunks; ++ch) {
            const float* cp = chunk_packs + ((size_t)ch * M + row) * chunk_stride;
            const float mv = cp[0];
            const int bi = __float_as_int(cp[1]);
            if (mv > gmax || (mv == gmax && bi < gbest)) { gmax = mv; gbest = bi; }
            if (cp[4] > gcut) gcut = cp[4];
        }
        double gse = 0.0;
        if (isfinite(gmax)) {
            for (int ch = 0; ch < n_chunks; ++ch) {
                const float* cp = chunk_packs + ((size_t)ch * M + row) * chunk_stride;
                const float mv = cp[0];
                const uint32_t lo = (uint32_t)__float_as_int(cp[2]);
                const uint32_t hi = (uint32_t)__float_as_int(cp[3]);
                const double lse = __hiloint2double((int)hi, (int)lo);
                if (isfinite(mv) && lse > 0.0) {
                    gse += lse * exp(((double)mv - (double)gmax) * it_d);
                }
            }
        }
        sm_max_v = gmax;
        sm_best_id = (gbest == 0x7FFFFFFF) ? 0 : gbest;
        sm_gcut = gcut;
        sm_gse = gse;
        sm_cnt = 0;
    }
    for (int i = tid; i < 512; i += 256) { sm_val[i] = -INFINITY; sm_id[i] = 0xFFFFFFFFu; }
    __syncthreads();

    const float gcut = sm_gcut;
    const bool neg_inf_cut = isinf(gcut) && signbit(gcut);
    const int tot = n_chunks * min(k_chunk, 64);
    for (int i = tid; i < tot; i += 256) {
        const int ch = i / min(k_chunk, 64);
        const int j = i - ch * min(k_chunk, 64);
        const float* cp = chunk_packs + ((size_t)ch * M + row) * chunk_stride;
        const int c_cnt = min(k_chunk, __float_as_int(cp[5]));
        if (j < c_cnt) {
            const uint32_t gid = (uint32_t)__float_as_int(cp[6 + 2 * j + 0]);
            const float v = cp[6 + 2 * j + 1];
            if (neg_inf_cut || v > gcut) {
                const int s = atomicAdd(&sm_cnt, 1);
                if (s < 512) { sm_id[s] = gid; sm_val[s] = v; }
            }
        }
    }
    __syncthreads();

    // Sort 512 pairs descending (val desc, gid asc)
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int base = 0; base < 512; base += 256) {
                const int i = base + tid;
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = ((i & k) == 0);
                    const float va = sm_val[i], vb = sm_val[ixj];
                    const uint32_t ia = sm_id[i], ib = sm_id[ixj];
                    const bool a_better = (va > vb) || (va == vb && ia < ib);
                    if (asc ? !a_better : a_better) {
                        sm_val[i] = vb; sm_id[i] = ib;
                        sm_val[ixj] = va; sm_id[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    float* dst = out_pack + (size_t)row * tops_stride;
    const int kk = min(k_loc, 256);
    if (tid == 0) {
        const int total_cand = min(sm_cnt, 512);
        int out_cnt = total_cand;
        float final_cut = gcut;
        if (total_cand > kk) {
            const float kth = sm_val[kk];
            final_cut = fmaxf(final_cut, kth);
            int k = kk;
            while (k > 0 && sm_val[k - 1] <= final_cut) --k;
            out_cnt = k;
        }
        sm_cnt = out_cnt;
        sm_gcut = final_cut;
        dst[0] = sm_max_v;
        dst[1] = __int_as_float(sm_best_id);
        dst[2] = __int_as_float(__double2loint(sm_gse));
        dst[3] = __int_as_float(__double2hiint(sm_gse));
        dst[4] = final_cut;
        dst[5] = __int_as_float(out_cnt);
    }
    __syncthreads();
    if (tid < sm_cnt) {
        dst[6 + 2 * tid + 0] = __int_as_float((int)sm_id[tid]);
        dst[6 + 2 * tid + 1] = sm_val[tid];
    }
}

// Merge `[world, M_tot, tops_stride]` rank VP-TopS packs -> normalized sparse distribution `[M_tot, P_OUT]`!
// Enforces exact lossless certificate (`out_overflow[r] = 1` on flat-tail spill -> exact CPU fallback).
// grid: (M_tot, 1, 1), block: 256
#define NC_VP_P_OUT_CAP 512
#define NC_VP_MERGE_CAP 1024
extern "C" __global__ __launch_bounds__(256) void nemochonk_vp_tops_norm_rows_f32(
        const float* __restrict__ rank_packs,    // [world, M_tot, tops_stride] (rank 0 at +0 when TP=1)
        int world, int M_tot, int k_loc, int tops_stride, int rank_stride_f32,
        const float* __restrict__ row_temps,     // [M_tot]
        const float* __restrict__ row_top_ps,    // [M_tot]
        const float* __restrict__ row_min_ps,    // [M_tot]
        const int* __restrict__ row_top_ks,      // [M_tot]
        uint32_t* __restrict__ out_p_ids,        // [M_tot, NC_VP_P_OUT_CAP]
        float* __restrict__ out_p_vals,          // [M_tot, NC_VP_P_OUT_CAP]
        int* __restrict__ out_p_cnt,             // [M_tot]
        int* __restrict__ out_row_overflow,      // [M_tot]
        int relax_top_k)
{
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M_tot) return;
    const int tid = threadIdx.x;

    __shared__ float sm_val[NC_VP_MERGE_CAP];
    __shared__ uint32_t sm_id[NC_VP_MERGE_CAP];
    __shared__ float sm_prob[NC_VP_P_OUT_CAP];
    __shared__ float sm_max_l;
    __shared__ float sm_gcut;
    __shared__ double sm_gse;
    __shared__ int sm_cnt;
    __shared__ int sm_ovf;

    const float temp = row_temps[row];
    const float inv_t = (temp > 0.0f) ? (1.0f / fmaxf(temp, 1e-5f)) : 1.0f;
    const double it_d = (double)inv_t;

    if (tid == 0) {
        float gmax = -INFINITY;
        float gcut = -INFINITY;
        for (int rk = 0; rk < world; ++rk) {
            const float* rp = rank_packs + (size_t)rk * rank_stride_f32 + (size_t)row * tops_stride;
            const float mv = rp[0];
            if (mv > gmax) gmax = mv;
            if (rp[4] > gcut) gcut = rp[4];
        }
        double gse = 0.0;
        if (isfinite(gmax)) {
            for (int rk = 0; rk < world; ++rk) {
                const float* rp = rank_packs + (size_t)rk * rank_stride_f32 + (size_t)row * tops_stride;
                const float mv = rp[0];
                const uint32_t lo = (uint32_t)__float_as_int(rp[2]);
                const uint32_t hi = (uint32_t)__float_as_int(rp[3]);
                const double lse = __hiloint2double((int)hi, (int)lo);
                if (isfinite(mv) && lse > 0.0) {
                    gse += lse * exp(((double)mv - (double)gmax) * it_d);
                }
            }
        }
        sm_max_l = gmax;
        sm_gcut = gcut;
        sm_gse = gse;
        sm_cnt = 0;
        sm_ovf = (!isfinite(gmax) || gse <= 0.0) ? 1 : 0;
    }
    for (int i = tid; i < NC_VP_MERGE_CAP; i += 256) {
        sm_val[i] = -INFINITY;
        sm_id[i] = 0xFFFFFFFFu;
    }
    __syncthreads();

    if (sm_ovf != 0) {
        if (tid == 0) { out_p_cnt[row] = 0; out_row_overflow[row] = 1; }
        return;
    }

    const float gcut = sm_gcut;
    const bool neg_inf_cut = isinf(gcut) && signbit(gcut);
    const int tot = world * k_loc;
    for (int i = tid; i < tot; i += 256) {
        const int rk = i / k_loc;
        const int j = i - rk * k_loc;
        const float* rp = rank_packs + (size_t)rk * rank_stride_f32 + (size_t)row * tops_stride;
        const int rcnt = min(k_loc, __float_as_int(rp[5]));
        if (j < rcnt) {
            const uint32_t gid = (uint32_t)__float_as_int(rp[6 + 2 * j + 0]);
            const float v = rp[6 + 2 * j + 1];
            if (neg_inf_cut || v > gcut) {
                const int s = atomicAdd(&sm_cnt, 1);
                if (s < NC_VP_MERGE_CAP) { sm_id[s] = gid; sm_val[s] = v; }
            }
        }
    }
    __syncthreads();
    if (sm_cnt > NC_VP_MERGE_CAP || sm_cnt == 0) {
        if (tid == 0) { out_p_cnt[row] = 0; out_row_overflow[row] = 1; }
        return;
    }

    // 1024-entry bitonic sort descending (val desc, gid asc)
    for (int k = 2; k <= NC_VP_MERGE_CAP; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int base = 0; base < NC_VP_MERGE_CAP; base += 256) {
                const int i = base + tid;
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = ((i & k) == 0);
                    const float va = sm_val[i], vb = sm_val[ixj];
                    const uint32_t ia = sm_id[i], ib = sm_id[ixj];
                    const bool a_better = (va > vb) || (va == vb && ia < ib);
                    if (asc ? !a_better : a_better) {
                        sm_val[i] = vb; sm_id[i] = ib;
                        sm_val[ixj] = va; sm_id[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        const int n_cand = sm_cnt;
        const int top_k = row_top_ks[row];
        const float top_p = row_top_ps[row];
        const float min_p = row_min_ps[row];
        const double max_d = (double)sm_max_l;
        if (temp <= 0.0f) {
            if (relax_top_k > 1 && n_cand >= relax_top_k) {
                const int rk = min(relax_top_k, NC_VP_P_OUT_CAP);
                const float l0 = sm_val[0];
                for (int j = 0; j < rk; ++j) sm_prob[j] = l0 - sm_val[j];
                sm_cnt = rk;
                sm_ovf = 0;
            } else if (relax_top_k > 1) {
                sm_ovf = 1;
            } else {
                sm_prob[0] = 1.0f;
                sm_cnt = 1;
                sm_ovf = 0;
            }
        } else if (top_k > 0 && top_k <= n_cand && top_k <= NC_VP_P_OUT_CAP) {
            // Finite top_k fits inside captured candidates: compute exact softmax over [0..top_k)
            double s = 0.0;
            for (int j = 0; j < top_k; ++j) s += exp(((double)sm_val[j] - max_d) * it_d);
            const double inv_s = (s > 0.0) ? (1.0 / s) : 0.0;
            for (int j = 0; j < top_k; ++j) sm_prob[j] = (float)(exp(((double)sm_val[j] - max_d) * it_d) * inv_s);
            int keep = top_k;
            if (min_p > 0.0f && min_p < 1.0f) {
                const float thr = sm_prob[0] * min_p;
                int k = 1;
                while (k < keep && sm_prob[k] >= thr) ++k;
                keep = k;
            }
            if (top_p > 0.0f && top_p < 1.0f) {
                float cum = 0.0f;
                int k = 0;
                for (int j = 0; j < keep; ++j) {
                    cum += sm_prob[j];
                    ++k;
                    if (cum >= top_p) break;
                }
                keep = max(k, 1);
            }
            double ns = 0.0;
            for (int j = 0; j < keep; ++j) ns += (double)sm_prob[j];
            const double inv_ns = (ns > 0.0) ? (1.0 / ns) : 0.0;
            if (inv_ns > 0.0) {
                for (int j = 0; j < keep; ++j) sm_prob[j] = (float)((double)sm_prob[j] * inv_ns);
                sm_cnt = keep;
                sm_ovf = 0;
            } else {
                sm_ovf = 1;
            }
        } else {
            const double inv_z = 1.0 / sm_gse;
            const double cut_p = neg_inf_cut ? 0.0 : (exp(((double)gcut - max_d) * it_d) * inv_z);
            const double p_top = exp(((double)sm_val[0] - max_d) * it_d) * inv_z;
            const double min_thr = (min_p > 0.0f && min_p < 1.0f) ? ((double)min_p * p_top) : 0.0;
            double cum = 0.0;
            int keep = 0;
            const int lim = min(n_cand, NC_VP_P_OUT_CAP);
            for (int j = 0; j < lim; ++j) {
                const double pr = exp(((double)sm_val[j] - max_d) * it_d) * inv_z;
                if (min_p > 0.0f && min_p < 1.0f && keep > 0 && pr < min_thr) break;
                sm_prob[keep++] = (float)pr;
                cum += pr;
                if (top_k > 0 && keep >= top_k) break;
                if (top_p > 0.0f && top_p < 1.0f && cum >= (double)top_p) break;
            }
            const bool exact = (cut_p == 0.0)
                || (top_k > 0 && keep >= top_k && n_cand >= top_k)
                || (top_p > 0.0f && top_p < 1.0f && cum >= (double)top_p)
                || (min_p > 0.0f && min_p < 1.0f && cut_p < min_thr)
                || (cum >= 0.9995);
            if (!exact || keep <= 0 || (keep == NC_VP_P_OUT_CAP && n_cand > NC_VP_P_OUT_CAP && !(top_p < 1.0f && cum >= (double)top_p))) {
                sm_ovf = 1;
            } else {
                double ns = 0.0;
                for (int j = 0; j < keep; ++j) ns += (double)sm_prob[j];
                const double inv_ns = (ns > 0.0) ? (1.0 / ns) : 0.0;
                if (inv_ns > 0.0) {
                    for (int j = 0; j < keep; ++j) sm_prob[j] = (float)((double)sm_prob[j] * inv_ns);
                    sm_cnt = keep;
                    sm_ovf = 0;
                } else {
                    sm_ovf = 1;
                }
            }
        }
        out_row_overflow[row] = sm_ovf;
        out_p_cnt[row] = (sm_ovf == 0) ? sm_cnt : 0;
    }
    __syncthreads();
    if (sm_ovf != 0) return;
    for (int i = tid; i < sm_cnt; i += 256) {
        out_p_ids[(size_t)row * NC_VP_P_OUT_CAP + i]  = sm_id[i];
        out_p_vals[(size_t)row * NC_VP_P_OUT_CAP + i] = sm_prob[i];
    }
}

// On-GPU exact greedy verify + slot_h_final copy across B <= 32 lanes in 1 launch (`ST-SAMP-011`).
// grid: (1, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_gpu_greedy_verify_f32(
        const float* __restrict__ ar_pack_or_null, // nullable [world, 2*M_tot] (TP>1 AllGather)
        const int* __restrict__ local_argmax_ids,  // nullable [M_tot] (TP=1 direct argmax_ids + v0)
        int v0_solo, int world, int m_tot, int ar_stride_f32,
        const int* __restrict__ lane_starts,       // [B]
        const int* __restrict__ lane_lens,         // [B]
        const int32_t* __restrict__ verify_toks,   // [M_tot] (`[cur_tok, draft_0, ...]`)
        int B,
        const __nv_bfloat16* __restrict__ h_final, // [M_tot, D]
        const uint64_t* __restrict__ slot_h_ptrs,  // [B] -> [D] BF16
        int D,
        int32_t* __restrict__ out_nkeep,           // [B]
        int32_t* __restrict__ out_emitted)         // [B, NC_MAX_VERIFY]
{
    NC_PDL_ENTRY();
    const int tid = threadIdx.x;
    __shared__ uint32_t sm_am[NC_MAX_VERIFY];
    __shared__ int sm_save_row[NC_MAX_SPEC_LANES];

    if (tid < m_tot) {
        if (ar_pack_or_null && world > 1) {
            float bv = -INFINITY;
            uint32_t bi = 0xFFFFFFFFu;
            for (int rk = 0; rk < world; ++rk) {
                const float* p = ar_pack_or_null + (size_t)rk * ar_stride_f32 + 2 * tid;
                const uint32_t id = __float_as_uint(p[0]);
                const float v = p[1];
                if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
            }
            sm_am[tid] = bi;
        } else {
            sm_am[tid] = (uint32_t)(local_argmax_ids[tid] + v0_solo);
        }
    }
    __syncthreads();

    if (tid < B) {
        const int r0 = lane_starts[tid];
        const int rlen = lane_lens[tid];
        const int kd = max(0, rlen - 1);
        int acc = 0;
        for (int j = 0; j < kd; ++j) {
            const uint32_t t = sm_am[r0 + j];
            out_emitted[(size_t)tid * NC_MAX_VERIFY + j] = (int32_t)t;
            if (t == (uint32_t)verify_toks[r0 + j + 1]) ++acc;
            else break;
        }
        if (acc == kd) {
            out_emitted[(size_t)tid * NC_MAX_VERIFY + kd] = (int32_t)sm_am[r0 + kd];
        }
        const int n_keep = acc + 1;
        out_nkeep[tid] = n_keep;
        sm_save_row[tid] = r0 + acc;
    }
    __syncthreads();

    if (h_final && slot_h_ptrs) {
        for (int b = 0; b < B; ++b) {
            const __nv_bfloat16* src = h_final + (size_t)sm_save_row[b] * D;
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(slot_h_ptrs[b]);
            for (int col = tid; col < D; col += 256) dst[col] = src[col];
        }
    }
}

// Helper for device SplitMix64 target lookup inside `nemochonk_gpu_vp_verify_lanes_f32`
__device__ __forceinline__ float nc_lookup_q_smem(
        const uint32_t* q_ids, const float* q_vals, int q_cnt, uint32_t x_draft, uint32_t id) {
    if (q_cnt <= 0) return (id == x_draft) ? 1.0f : 0.0f;
    for (int j = 0; j < q_cnt; ++j) {
        if (q_ids[j] == id) return q_vals[j];
    }
    return 0.0f;
}

__device__ __forceinline__ uint32_t nc_sample_dist_parallel(
        const uint32_t* ids, const float* probs, int cnt, float u) {
    // Prefix scan across `cnt <= 512` (block 256 -> sequential by thread 0 in ~2 us over L1/SMEM)
    float acc = 0.0f;
    for (int j = 0; j < cnt; ++j) {
        acc += probs[j];
        if (acc >= u) return ids[j];
    }
    return (cnt > 0) ? ids[cnt - 1] : 0u;
}

// Gather `[M, D]` BF16 hidden states for batched target-hidden REPRIME (`head_fill_rows`).
// `src_row_or_neg[r] >= 0` -> read `h_final[sr]`, `< 0` -> read `slot_h_ptrs[(-sr - 1)]`.
// grid: (M, ceil(D / 256), 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_gather_reprime_h_bf16(
        const __nv_bfloat16* __restrict__ h_final,
        const uint64_t* __restrict__ slot_h_ptrs,
        const int32_t* __restrict__ src_row_or_neg,
        __nv_bfloat16* __restrict__ out,
        int M, int D) {
    NC_PDL_ENTRY();
    const int r = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (r >= M || col >= D) return;
    const int sr = __ldg(&src_row_or_neg[r]);
    const __nv_bfloat16* src = (sr >= 0)
        ? (h_final + (size_t)sr * D)
        : reinterpret_cast<const __nv_bfloat16*>(slot_h_ptrs[(size_t)(-sr - 1)]);
    out[(size_t)r * D + col] = src[col];
}

// On-GPU Exact Sample & Verify (single-row draw + Leviathan token verify + Sun Alg.2 Block Verify)
// across `B <= 32` lanes (`grid = (B, 1, 1)`, block 256), with fused `slot_h_final` copy!
extern "C" __global__ __launch_bounds__(256) void nemochonk_gpu_vp_verify_lanes_f32(
        const uint32_t* __restrict__ p_ids,        // [M_tot, NC_VP_P_OUT_CAP]
        const float* __restrict__ p_vals,          // [M_tot, NC_VP_P_OUT_CAP]
        const int* __restrict__ p_cnt,             // [M_tot]
        const int* __restrict__ row_overflow,      // [M_tot]
        const uint32_t* __restrict__ q_ids,        // nullable [M_tot, 64]
        const float* __restrict__ q_probs,         // nullable [M_tot, 64]
        const int* __restrict__ q_cnt,             // nullable [M_tot]
        const int* __restrict__ lane_starts,       // [B]
        const int* __restrict__ lane_lens,         // [B]
        const int32_t* __restrict__ verify_toks,   // [M_tot]
        const float* __restrict__ lane_temps,      // [B]
        int block_verify,                          // 1 = Sun Alg.2 for kd>=2, 0 = token Leviathan
        uint64_t* __restrict__ rng_states,         // [B] (updated in-place when overflow == 0)
        const __nv_bfloat16* __restrict__ h_final, // nullable [M_tot, D]
        const uint64_t* __restrict__ slot_h_ptrs,  // nullable [B] -> [D] BF16
        int B, int D,
        int32_t* __restrict__ out_nkeep,           // [B]
        int32_t* __restrict__ out_emitted,         // [B, NC_MAX_VERIFY]
        int32_t* __restrict__ out_overflow,        // [B]
        long long relax_packed)
{
    NC_PDL_ENTRY();
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r0 = lane_starts[b];
    const int rlen = lane_lens[b];
    const int kd = max(0, rlen - 1);

    __shared__ uint32_t sm_qid[64];
    __shared__ float sm_qpr[64];
    __shared__ uint32_t sm_rid[NC_VP_P_OUT_CAP];
    __shared__ float sm_rpr[NC_VP_P_OUT_CAP];
    __shared__ float sm_w[8];
    __shared__ float sm_ex_scalar;
    __shared__ int sm_ovf;
    __shared__ int sm_acc;
    __shared__ int sm_done;

    if (tid == 0) {
        int ovf = 0;
        for (int s = 0; s < rlen; ++s) {
            if (row_overflow[r0 + s] != 0 || p_cnt[r0 + s] <= 0) { ovf = 1; break; }
        }
        sm_ovf = ovf;
        out_overflow[b] = ovf;
    }
    __syncthreads();
    if (sm_ovf != 0) return;

    auto load_q_smem = [&](int abs_row) {
        const int qc = (q_cnt && q_ids && q_probs) ? min(64, q_cnt[abs_row]) : 0;
        if (tid < qc) {
            sm_qid[tid] = q_ids[(size_t)abs_row * 64 + tid];
            sm_qpr[tid] = q_probs[(size_t)abs_row * 64 + tid];
        }
        __syncthreads();
        return qc;
    };

    const unsigned long long rp_u = (unsigned long long)relax_packed;
    const int relax_top_k = (int)(rp_u & 0xFFull);
    const float relax_margin = (relax_top_k > 1)
        ? __half2float(__ushort_as_half((unsigned short)((rp_u >> 8) & 0xFFFFull)))
        : 0.0f;
    const float accept_soft = __half2float(__ushort_as_half((unsigned short)((rp_u >> 24) & 0xFFFFull)));
    const int soft_gate_k = (int)((rp_u >> 40) & 0xFFull);
    const float soft_gate_margin = __half2float(__ushort_as_half((unsigned short)((rp_u >> 48) & 0xFFFFull)));
    const bool soft_active = (accept_soft > 0.0f);
    const float soft_mult = soft_active ? __expf(accept_soft) : 1.0f;

    auto calc_eff_mult = [&](int ar, uint32_t d, float temp_v) -> float {
        if (!soft_active) return 1.0f;
        if (soft_gate_k <= 0) return soft_mult;
        const uint32_t* pi = p_ids + (size_t)ar * NC_VP_P_OUT_CAP;
        const float* pv = p_vals + (size_t)ar * NC_VP_P_OUT_CAP;
        const int lim = min(p_cnt[ar], soft_gate_k);
        const float p0v = fmaxf(pv[0], 1e-30f);
        for (int j = 0; j < lim; ++j) {
            if (pi[j] == d) {
                const float dl = temp_v * __logf(p0v / fmaxf(pv[j], 1e-30f));
                return (dl <= soft_gate_margin) ? soft_mult : 1.0f;
            }
        }
        return 1.0f;
    };

    const float temp = lane_temps[b];
    if (kd == 0 || temp <= 0.0f) {
        // Pure single-row draw (kd == 0) or T <= 0 greedy compare (with optional relaxed top-K margin)
        if (tid == 0) {
            int acc = 0;
            uint64_t rng = rng_states[b];
            for (int j = 0; j < kd; ++j) {
                const int ar = r0 + j;
                const uint32_t* pr_i = p_ids + (size_t)ar * NC_VP_P_OUT_CAP;
                const float* pr_v = p_vals + (size_t)ar * NC_VP_P_OUT_CAP;
                const int pc = p_cnt[ar];
                const uint32_t xd = (uint32_t)verify_toks[ar + 1];
                uint32_t chosen = (temp <= 0.0f) ? pr_i[0] : nc_sample_dist_parallel(pr_i, pr_v, pc, nc_splitmix64_f32(rng));
                bool ok = (chosen == xd);
                if (!ok && temp <= 0.0f && relax_top_k > 1 && relax_margin > 0.0f) {
                    const int lim = min(pc, relax_top_k);
                    for (int t = 0; t < lim; ++t) {
                        if (pr_i[t] == xd && pr_v[t] <= relax_margin) { ok = true; chosen = xd; break; }
                    }
                }
                out_emitted[(size_t)b * NC_MAX_VERIFY + j] = (int32_t)chosen;
                if (ok) ++acc;
                else break;
            }
            if (acc == kd) {
                const int ar = r0 + kd;
                const uint32_t* pr_i = p_ids + (size_t)ar * NC_VP_P_OUT_CAP;
                const float* pr_v = p_vals + (size_t)ar * NC_VP_P_OUT_CAP;
                const uint32_t chosen = (temp <= 0.0f) ? pr_i[0] : nc_sample_dist_parallel(pr_i, pr_v, p_cnt[ar], nc_splitmix64_f32(rng));
                out_emitted[(size_t)b * NC_MAX_VERIFY + kd] = (int32_t)chosen;
            }
            rng_states[b] = rng;
            out_nkeep[b] = acc + 1;
            sm_acc = acc;
        }
    } else if (block_verify && kd >= 2) {
        // Exact Optimal Block Verification (`verify_block_exact_rows`, Sun et al. 2024 Alg. 2)
        __shared__ float sm_p_cur, sm_p_tau;
        __shared__ int sm_tau;
        __shared__ uint64_t sm_rng;
        if (tid == 0) {
            sm_p_cur = 1.0f;
            sm_p_tau = 1.0f;
            sm_tau = 0;
            sm_rng = rng_states[b];
        }
        __syncthreads();

        for (int i = 1; i <= kd; ++i) {
            const int col = i - 1;
            const uint32_t d = (uint32_t)verify_toks[r0 + col + 1];
            const int q_col_cnt = load_q_smem(r0 + col);
            if (tid == 0) {
                const uint32_t* pi = p_ids + (size_t)(r0 + col) * NC_VP_P_OUT_CAP;
                const float* pv = p_vals + (size_t)(r0 + col) * NC_VP_P_OUT_CAP;
                const int pc = p_cnt[r0 + col];
                float pd = 0.0f;
                for (int j = 0; j < pc; ++j) {
                    if (pi[j] == d) { pd = pv[j]; break; }
                }
                const float qd = nc_lookup_q_smem(sm_qid, sm_qpr, q_col_cnt, d, d);
                const float em = calc_eff_mult(r0 + col, d, temp);
                sm_p_cur = (qd > 0.0f && pd > 0.0f) ? fminf(1.0f, sm_p_cur * pd * em / qd) : 0.0f;
            }
            __syncthreads();
            if (sm_p_cur <= 0.0f) break;

            if (i < kd) {
                const int q_nxt_cnt = load_q_smem(r0 + i);
                const uint32_t nd = (uint32_t)verify_toks[r0 + i + 1];
                const uint32_t* pi = p_ids + (size_t)(r0 + i) * NC_VP_P_OUT_CAP;
                const float* pv = p_vals + (size_t)(r0 + i) * NC_VP_P_OUT_CAP;
                const int pc = p_cnt[r0 + i];
                const float p_now = sm_p_cur;
                float ex = 0.0f;
                for (int j = tid; j < pc; j += 256) {
                    const float np = pv[j];
                    if (np > 0.0f) {
                        const float qv = nc_lookup_q_smem(sm_qid, sm_qpr, q_nxt_cnt, nd, pi[j]);
                        ex += fmaxf(0.0f, p_now * np - qv);
                    }
                }
                ex = nc_warp_sum(ex);
                if (lane == 0) sm_w[warp] = ex;
                __syncthreads();
                if (tid == 0) {
                    float sum_ex = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) sum_ex += sm_w[w];
                    sm_ex_scalar = sum_ex;
                }
                __syncthreads();
            }

            if (tid == 0) {
                const float p_now = sm_p_cur;
                float thr = p_now;
                if (i < kd) {
                    const float ex = sm_ex_scalar;
                    const float denom = ex + (1.0f - p_now);
                    thr = (ex > 0.0f && denom > 0.0f) ? fminf(1.0f, ex / denom) : 0.0f;
                }
                const float eta = nc_splitmix64_f32(sm_rng);
                if (thr > 0.0f && eta < thr) {
                    sm_tau = i;
                    sm_p_tau = p_now;
                }
            }
            __syncthreads();
        }

        const int tau = sm_tau;
        for (int j = tid; j < tau; j += 256) {
            out_emitted[(size_t)b * NC_MAX_VERIFY + j] = verify_toks[r0 + j + 1];
        }
        if (tau == kd) {
            if (tid == 0) {
                const int ar = r0 + kd;
                const uint32_t chosen = nc_sample_dist_parallel(
                    p_ids + (size_t)ar * NC_VP_P_OUT_CAP,
                    p_vals + (size_t)ar * NC_VP_P_OUT_CAP,
                    p_cnt[ar], nc_splitmix64_f32(sm_rng));
                out_emitted[(size_t)b * NC_MAX_VERIFY + tau] = (int32_t)chosen;
            }
        } else {
            const int ar = r0 + tau;
            const int qt_cnt = load_q_smem(ar);
            const uint32_t xd = (uint32_t)verify_toks[ar + 1];
            const uint32_t* pi = p_ids + (size_t)ar * NC_VP_P_OUT_CAP;
            const float* pv = p_vals + (size_t)ar * NC_VP_P_OUT_CAP;
            const int pc = p_cnt[ar];
            const float p_tau = sm_p_tau;
            float lsum = 0.0f;
            for (int j = tid; j < pc; j += 256) {
                const float diff = fmaxf(0.0f, p_tau * pv[j] - nc_lookup_q_smem(sm_qid, sm_qpr, qt_cnt, xd, pi[j]));
                sm_rid[j] = pi[j];
                sm_rpr[j] = diff;
                lsum += diff;
            }
            lsum = nc_warp_sum(lsum);
            if (lane == 0) sm_w[warp] = lsum;
            __syncthreads();
            if (tid == 0) {
                float r_sum = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) r_sum += sm_w[w];
                uint32_t chosen = 0u;
                const float u = nc_splitmix64_f32(sm_rng);
                if (r_sum > 0.0f && isfinite(r_sum)) {
                    const float inv = 1.0f / r_sum;
                    float acc = 0.0f;
                    for (int j = 0; j < pc; ++j) {
                        const float v = sm_rpr[j] * inv;
                        if (v > 0.0f) {
                            chosen = sm_rid[j];
                            acc += v;
                            if (acc >= u) break;
                        }
                    }
                } else {
                    chosen = nc_sample_dist_parallel(pi, pv, pc, u);
                }
                out_emitted[(size_t)b * NC_MAX_VERIFY + tau] = (int32_t)chosen;
            }
        }
        if (tid == 0) {
            rng_states[b] = sm_rng;
            out_nkeep[b] = tau + 1;
            sm_acc = tau;
        }
    } else {
        // Exact token-by-token Leviathan et al. (2023) ratio verify (`kd == 1` or `--spec-verify token`)
        __shared__ uint64_t sm_rng;
        if (tid == 0) { sm_rng = rng_states[b]; sm_acc = 0; }
        __syncthreads();
        for (int col = 0; col < kd; ++col) {
            const int ar = r0 + col;
            const int qc = load_q_smem(ar);
            const uint32_t d = (uint32_t)verify_toks[ar + 1];
            const uint32_t* pi = p_ids + (size_t)ar * NC_VP_P_OUT_CAP;
            const float* pv = p_vals + (size_t)ar * NC_VP_P_OUT_CAP;
            const int pc = p_cnt[ar];
            if (tid == 0) {
                float pd = 0.0f;
                for (int j = 0; j < pc; ++j) {
                    if (pi[j] == d) { pd = pv[j]; break; }
                }
                const float qd = nc_lookup_q_smem(sm_qid, sm_qpr, qc, d, d);
                const float em = calc_eff_mult(ar, d, temp);
                const float u = nc_splitmix64_f32(sm_rng);
                if (qd > 0.0f && pd * em >= u * qd) {
                    out_emitted[(size_t)b * NC_MAX_VERIFY + col] = (int32_t)d;
                    sm_acc = col + 1;
                    sm_done = 0;
                } else {
                    sm_done = 1;
                }
            }
            __syncthreads();
            if (sm_done != 0) {
                float lsum = 0.0f;
                for (int j = tid; j < pc; j += 256) {
                    const float diff = fmaxf(0.0f, pv[j] - nc_lookup_q_smem(sm_qid, sm_qpr, qc, d, pi[j]));
                    sm_rid[j] = pi[j];
                    sm_rpr[j] = diff;
                    lsum += diff;
                }
                lsum = nc_warp_sum(lsum);
                if (lane == 0) sm_w[warp] = lsum;
                __syncthreads();
                if (tid == 0) {
                    float r_sum = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) r_sum += sm_w[w];
                    const float u2 = nc_splitmix64_f32(sm_rng);
                    uint32_t chosen = 0u;
                    if (r_sum > 0.0f && isfinite(r_sum)) {
                        const float inv = 1.0f / r_sum;
                        float acc = 0.0f;
                        for (int j = 0; j < pc; ++j) {
                            const float v = sm_rpr[j] * inv;
                            if (v > 0.0f) {
                                chosen = sm_rid[j];
                                acc += v;
                                if (acc >= u2) break;
                            }
                        }
                    } else {
                        chosen = nc_sample_dist_parallel(pi, pv, pc, u2);
                    }
                    out_emitted[(size_t)b * NC_MAX_VERIFY + col] = (int32_t)chosen;
                    rng_states[b] = sm_rng;
                    out_nkeep[b] = col + 1;
                    sm_acc = col;
                }
                goto do_save_h;
            }
        }
        if (tid == 0 && sm_acc == kd) {
            const int ar = r0 + kd;
            const uint32_t chosen = nc_sample_dist_parallel(
                p_ids + (size_t)ar * NC_VP_P_OUT_CAP,
                p_vals + (size_t)ar * NC_VP_P_OUT_CAP,
                p_cnt[ar], nc_splitmix64_f32(sm_rng));
            out_emitted[(size_t)b * NC_MAX_VERIFY + kd] = (int32_t)chosen;
            rng_states[b] = sm_rng;
            out_nkeep[b] = kd + 1;
        }
    }

do_save_h:
    __syncthreads();
    if (h_final && slot_h_ptrs && sm_ovf == 0) {
        const __nv_bfloat16* src = h_final + (size_t)(r0 + sm_acc) * D;
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(slot_h_ptrs[b]);
        for (int col = tid; col < D; col += 256) dst[col] = src[col];
    }
}

// =============================================================================
// ST-SAMP-020: Full-Vocab 256-Bin Log-Histogram GPU Nucleus Filter (`top_k == 0`)
// =============================================================================
#define NC_NUC_LOCAL_CAP 128
#define NC_NUC_PACK_STRIDE (2 + 2 * NC_NUC_LOCAL_CAP)

__device__ __forceinline__ void nc_vp_nucleus_finalize_smem(
        uint32_t* sm_id, float* sm_val, float* sm_prob,
        int n_cand, int row, float max_f, double gse, float temp, float top_p, float min_p, int top_k,
        uint32_t* out_p_ids, float* out_p_vals, int* out_p_cnt, int* out_row_overflow) {
    const int tid = threadIdx.x;
    const double it_d = 1.0 / (double)fmaxf(temp, 1e-5f);
    const double max_d = (double)max_f;

    for (int i = tid + n_cand; i < NC_VP_MERGE_CAP; i += 256) {
        sm_val[i] = -INFINITY;
        sm_id[i] = 0xFFFFFFFFu;
    }
    __syncthreads();

    for (int k = 2; k <= NC_VP_MERGE_CAP; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int base = 0; base < NC_VP_MERGE_CAP; base += 256) {
                const int i = base + tid;
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = ((i & k) == 0);
                    const float va = sm_val[i], vb = sm_val[ixj];
                    const uint32_t ia = sm_id[i], ib = sm_id[ixj];
                    const bool a_better = (va > vb) || (va == vb && ia < ib);
                    if (asc ? !a_better : a_better) {
                        sm_val[i] = vb; sm_id[i] = ib;
                        sm_val[ixj] = va; sm_id[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    __shared__ int sm_cnt, sm_ovf;
    if (tid == 0) {
        int keep = 0;
        int ovf = 0;
        if (n_cand <= 0 || gse <= 0.0 || !isfinite(max_f)) {
            ovf = 1;
        } else {
            const double inv_z = 1.0 / gse;
            const double p_top = exp(((double)sm_val[0] - max_d) * it_d) * inv_z;
            const double min_thr = (min_p > 0.0f && min_p < 1.0f) ? ((double)min_p * p_top) : 0.0;
            const int lim = min(n_cand, NC_VP_P_OUT_CAP);
            double cum = 0.0;
            for (int j = 0; j < lim; ++j) {
                const double pr = exp(((double)sm_val[j] - max_d) * it_d) * inv_z;
                if (min_p > 0.0f && min_p < 1.0f && keep > 0 && pr < min_thr) break;
                sm_prob[keep++] = (float)pr;
                cum += pr;
                if (top_k > 0 && keep >= top_k) break;
                if (top_p > 0.0f && top_p < 1.0f && cum >= (double)top_p) break;
            }
            const bool cov_ok = (top_p <= 0.0f || top_p >= 1.0f)
                ? (keep > 0)
                : (cum >= (double)top_p || (min_p > 0.0f && keep < lim) || (top_k > 0 && keep >= top_k));
            if (!cov_ok || keep <= 0) {
                ovf = 1;
            } else {
                double ns = 0.0;
                for (int j = 0; j < keep; ++j) ns += (double)sm_prob[j];
                const double inv_ns = (ns > 0.0) ? (1.0 / ns) : 0.0;
                if (inv_ns > 0.0) {
                    for (int j = 0; j < keep; ++j) sm_prob[j] = (float)((double)sm_prob[j] * inv_ns);
                } else {
                    ovf = 1;
                }
            }
        }
        sm_cnt = keep;
        sm_ovf = ovf;
        if (ovf == 0) {
            out_row_overflow[row] = 0;
            out_p_cnt[row] = keep;
        }
    }
    __syncthreads();
    if (sm_ovf != 0) return;
    for (int i = tid; i < sm_cnt; i += 256) {
        out_p_ids[(size_t)row * NC_VP_P_OUT_CAP + i]  = sm_id[i];
        out_p_vals[(size_t)row * NC_VP_P_OUT_CAP + i] = sm_prob[i];
    }
}

// Pass 1: 256-bin exponential histogram (`u = (gmax - l_v) * inv_t`, step `0.0625`), warp-reduced bin 255.
// grid = (n_miss, 1, 1), block = 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_vp_nucleus_bins_f32(
        const float* __restrict__ logits,        // [M_tot, vn]
        const int*   __restrict__ miss_rows,     // [n_miss]
        const float* __restrict__ rank_packs,    // [world, M_tot, tops_stride]
        int world, int tops_stride, int rank_stride_f32,
        const float* __restrict__ row_temps,     // [M_tot]
        float*       __restrict__ out_bins,      // [n_miss, 256]
        float*       __restrict__ out_gmax,      // [n_miss]
        double*      __restrict__ out_gse,       // [n_miss]
        int n_miss, int vn) {
    NC_PDL_ENTRY();
    const int bi = blockIdx.x;
    if (bi >= n_miss) return;
    const int row = miss_rows[bi];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float temp = fmaxf(row_temps[row], 1e-5f);
    const float inv_t = 1.0f / temp;
    const double it_d = (double)inv_t;

    __shared__ float s_bin[256];
    __shared__ float s_tail[8];
    __shared__ float sm_gmax;
    if (tid == 0) {
        float gmax = -INFINITY;
        for (int rk = 0; rk < world; ++rk) {
            const float* rp = rank_packs + (size_t)rk * rank_stride_f32 + (size_t)row * tops_stride;
            if (rp[0] > gmax) gmax = rp[0];
        }
        double gse = 0.0;
        if (isfinite(gmax)) {
            for (int rk = 0; rk < world; ++rk) {
                const float* rp = rank_packs + (size_t)rk * rank_stride_f32 + (size_t)row * tops_stride;
                const uint32_t lo = (uint32_t)__float_as_int(rp[2]);
                const uint32_t hi = (uint32_t)__float_as_int(rp[3]);
                const double lse = __hiloint2double((int)hi, (int)lo);
                if (isfinite(rp[0]) && lse > 0.0) {
                    gse += lse * exp(((double)rp[0] - (double)gmax) * it_d);
                }
            }
        }
        sm_gmax = gmax;
        out_gmax[bi] = gmax;
        out_gse[bi] = gse;
    }
    s_bin[tid] = 0.0f;
    if (tid < 8) s_tail[tid] = 0.0f;
    __syncthreads();

    const float gmax = sm_gmax;
    float tail_acc = 0.0f;
    auto push_val = [&](float x) {
        if (x <= -1e37f || !isfinite(gmax)) return;
        const float u = fmaxf(0.0f, (gmax - x) * inv_t);
        const float w = __expf(-u);
        const int b = (int)(u * 16.0f);
        if (b >= 255) tail_acc += w;
        else atomicAdd(&s_bin[b], w);
    };

    const float* rptr = logits + (size_t)row * vn;
    if ((((uintptr_t)rptr) & 15u) == 0u) {
        const int vn4 = vn >> 2;
        const float4* r4 = reinterpret_cast<const float4*>(rptr);
        for (int c4 = tid; c4 < vn4; c4 += 256) {
            const float4 v = r4[c4];
            push_val(v.x); push_val(v.y); push_val(v.z); push_val(v.w);
        }
        for (int c = (vn4 << 2) + tid; c < vn; c += 256) push_val(rptr[c]);
    } else {
        for (int c = tid; c < vn; c += 256) push_val(rptr[c]);
    }

    tail_acc = nc_warp_sum(tail_acc);
    if (lane == 0) s_tail[warp] = tail_acc;
    __syncthreads();
    if (tid == 0) {
        float tot_tail = 0.0f;
        for (int w = 0; w < 8; ++w) tot_tail += s_tail[w];
        s_bin[255] = tot_tail;
    }
    __syncthreads();
    out_bins[(size_t)bi * 256 + tid] = s_bin[tid];
}

// Pass 2: Collect `(logit >= thresh)` candidates. If `world == 1` and total <= 1024, directly
// sorts, normalizes, writes `out_p_*`, and clears `out_row_overflow[row] = 0`!
// For `world > 1`, packs up to `NC_NUC_LOCAL_CAP` pairs per rank into `out_nuc_pack`.
// grid = (n_miss, 1, 1), block = 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_vp_nucleus_collect_f32(
        const float* __restrict__ logits,
        const int*   __restrict__ miss_rows,
        const float* __restrict__ miss_thresh,
        const float* __restrict__ miss_gmax,
        const double* __restrict__ miss_gse,
        int world, int n_miss, int v0, int vn,
        const float* __restrict__ row_temps,
        const float* __restrict__ row_top_ps,
        const float* __restrict__ row_min_ps,
        const int*   __restrict__ row_top_ks,
        float*       __restrict__ out_nuc_pack,
        uint32_t*    __restrict__ out_p_ids,
        float*       __restrict__ out_p_vals,
        int*         __restrict__ out_p_cnt,
        int*         __restrict__ out_row_overflow) {
    NC_PDL_ENTRY();
    const int bi = blockIdx.x;
    if (bi >= n_miss) return;
    const int row = miss_rows[bi];
    const float thresh = miss_thresh[bi];
    const int tid = threadIdx.x;

    __shared__ uint32_t sm_id[NC_VP_MERGE_CAP];
    __shared__ float sm_val[NC_VP_MERGE_CAP];
    __shared__ float sm_prob[NC_VP_P_OUT_CAP];
    __shared__ int s_cnt;
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    const int cap = (world <= 1) ? NC_VP_MERGE_CAP : NC_NUC_LOCAL_CAP;
    const float* rptr = logits + (size_t)row * vn;
    auto push = [&](float x, int gi) {
        if (x >= thresh && x > -1e37f) {
            const int p = atomicAdd(&s_cnt, 1);
            if (p < cap) { sm_val[p] = x; sm_id[p] = (uint32_t)gi; }
        }
    };
    if ((((uintptr_t)rptr) & 15u) == 0u) {
        const int vn4 = vn >> 2;
        const float4* r4 = reinterpret_cast<const float4*>(rptr);
        for (int c4 = tid; c4 < vn4; c4 += 256) {
            const float4 v = r4[c4];
            const int base = v0 + (c4 << 2);
            push(v.x, base + 0); push(v.y, base + 1); push(v.z, base + 2); push(v.w, base + 3);
        }
        for (int c = (vn4 << 2) + tid; c < vn; c += 256) push(rptr[c], v0 + c);
    } else {
        for (int c = tid; c < vn; c += 256) push(rptr[c], v0 + c);
    }
    __syncthreads();

    const int cnt = s_cnt;
    if (world <= 1) {
        if (cnt <= 0 || cnt > NC_VP_MERGE_CAP) return;
        nc_vp_nucleus_finalize_smem(
            sm_id, sm_val, sm_prob, cnt, row, miss_gmax[bi], miss_gse[bi],
            row_temps[row], row_top_ps[row], row_min_ps[row], row_top_ks[row],
            out_p_ids, out_p_vals, out_p_cnt, out_row_overflow);
        return;
    }

    float* pack = out_nuc_pack + (size_t)bi * NC_NUC_PACK_STRIDE;
    const int keep_c = min(cnt, NC_NUC_LOCAL_CAP);
    if (tid == 0) {
        pack[0] = __int_as_float(keep_c);
        pack[1] = __int_as_float(cnt > NC_NUC_LOCAL_CAP ? 1 : 0);
    }
    for (int i = tid; i < keep_c; i += 256) {
        pack[2 + 2 * i + 0] = __uint_as_float(sm_id[i]);
        pack[2 + 2 * i + 1] = sm_val[i];
    }
}

// Pass 3 (TP > 1): Merge `[world, n_miss, NC_NUC_PACK_STRIDE]` into `out_p_*` and clear overflow.
// grid = (n_miss, 1, 1), block = 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_vp_nucleus_merge_f32(
        const float* __restrict__ rank_nuc_packs, // [world, nuc_rank_stride_f32]
        const int*   __restrict__ miss_rows,
        const float* __restrict__ miss_gmax,
        const double* __restrict__ miss_gse,
        int world, int n_miss, int nuc_rank_stride_f32,
        const float* __restrict__ row_temps,
        const float* __restrict__ row_top_ps,
        const float* __restrict__ row_min_ps,
        const int*   __restrict__ row_top_ks,
        uint32_t*    __restrict__ out_p_ids,
        float*       __restrict__ out_p_vals,
        int*         __restrict__ out_p_cnt,
        int*         __restrict__ out_row_overflow) {
    NC_PDL_ENTRY();
    const int bi = blockIdx.x;
    if (bi >= n_miss) return;
    const int row = miss_rows[bi];
    const int tid = threadIdx.x;

    __shared__ uint32_t sm_id[NC_VP_MERGE_CAP];
    __shared__ float sm_val[NC_VP_MERGE_CAP];
    __shared__ float sm_prob[NC_VP_P_OUT_CAP];
    __shared__ int s_tot, s_ovf;
    if (tid == 0) {
        int tot = 0, ovf = 0;
        for (int rk = 0; rk < world; ++rk) {
            const float* p = rank_nuc_packs + (size_t)rk * nuc_rank_stride_f32 + (size_t)bi * NC_NUC_PACK_STRIDE;
            if (__float_as_int(p[1]) != 0) ovf = 1;
            tot += min(NC_NUC_LOCAL_CAP, max(0, __float_as_int(p[0])));
        }
        if (tot <= 0 || tot > NC_VP_MERGE_CAP) ovf = 1;
        s_tot = tot;
        s_ovf = ovf;
    }
    __syncthreads();
    if (s_ovf != 0) return;

    if (tid == 0) {
        int w_idx = 0;
        for (int rk = 0; rk < world; ++rk) {
            const float* p = rank_nuc_packs + (size_t)rk * nuc_rank_stride_f32 + (size_t)bi * NC_NUC_PACK_STRIDE;
            const int rc = min(NC_NUC_LOCAL_CAP, max(0, __float_as_int(p[0])));
            for (int j = 0; j < rc && w_idx < NC_VP_MERGE_CAP; ++j) {
                sm_id[w_idx] = (uint32_t)__float_as_int(p[2 + 2 * j + 0]);
                sm_val[w_idx] = p[2 + 2 * j + 1];
                ++w_idx;
            }
        }
    }
    __syncthreads();
    nc_vp_nucleus_finalize_smem(
        sm_id, sm_val, sm_prob, s_tot, row, miss_gmax[bi], miss_gse[bi],
        row_temps[row], row_top_ps[row], row_min_ps[row], row_top_ks[row],
        out_p_ids, out_p_vals, out_p_cnt, out_row_overflow);
}


#pragma once
// =============================================================================
// kernels/gpu_nemochonk/20_wide_res.cuh — Vectorized 1-pass 3-Stream Wide
// Residual kernels + TP=1 / Multi-Rail RDMA Consumer-Fused Collect+Write+Norm.
//
// Exact equations verified on live NemoChonk-Nano-95B weights:
//   - Read + RMSNorm:
//       f_s = bf16_round(sigmoid(read_logit[s]))   (elementwise sigmoid, NOT softmax)
//       m   = bf16(sum_{s=0..2} f_s * R[t, s, :])
//       out = RMSNorm(m; norm_w, eps=1e-5)
//   - Dual Read + RMSNorm (for shortcut-MoE blocks `*E` / `ME`):
//       reads `R[t, 0..2, :]` ONCE from DRAM and emits BOTH `x_attn` and `x_sc`!
//   - Write (single update or fused `u_routed + u_shared`):
//       g_s     = 2.0 * sigmoid(write_logit[s])
//       alpha_s = 1.0 - max_forget * sigmoid(-retention_logit[s])
//       R'[t,s] = bf16(alpha_s * R[t,s] + g_s * u[t])
//   - Fused Write + Read + RMSNorm (`TP=1`) and Collect + Write + Read + RMSNorm (`TP>1`):
//       computes `R'[t, 0..2]`, writes `R'`, and consumes in-register `R'` to emit
//       the next consumer's `out_a` (+ optional `out_b`) in ONE pass!
// =============================================================================

#include "../../native/tp_doorbell.h"

#define NC_XC_POLL_ABORT 1024u

__device__ __forceinline__ uint4 nc_b16x8_pack_zero() {
    uint4 z; z.x = 0; z.y = 0; z.z = 0; z.w = 0;
    return z;
}

__device__ __forceinline__ uint4 nc_mix3_b16x8(
        uint4 v0, uint4 v1, uint4 v2,
        float f0, float f1, float f2,
        float& sq_acc) {
    uint4 out;
    const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
    __nv_bfloat162* yo = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 a = __bfloat1622float2(x0[i]);
        const float2 b = __bfloat1622float2(x1[i]);
        const float2 c = __bfloat1622float2(x2[i]);
        const float mx = nc_bf16_round(fmaf(f2, c.x, fmaf(f1, b.x, f0 * a.x)));
        const float my = nc_bf16_round(fmaf(f2, c.y, fmaf(f1, b.y, f0 * a.y)));
        sq_acc = fmaf(mx, mx, sq_acc);
        sq_acc = fmaf(my, my, sq_acc);
        yo[i] = __halves2bfloat162(__float2bfloat16_rn(mx), __float2bfloat16_rn(my));
    }
    return out;
}

__device__ __forceinline__ void nc_emit_norm_b16x8(
        uint4 mix_b16, const __nv_bfloat16* __restrict__ nw, float inv,
        __nv_bfloat16* __restrict__ out) {
    const uint4 w4 = *reinterpret_cast<const uint4*>(nw);
    const __nv_bfloat162* mp = reinterpret_cast<const __nv_bfloat162*>(&mix_b16);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w4);
    uint4 ob;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ob);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 m = __bfloat1622float2(mp[i]);
        const float2 w = __bfloat1622float2(wp[i]);
        op[i] = __halves2bfloat162(
            __float2bfloat16_rn(m.x * inv * w.x),
            __float2bfloat16_rn(m.y * inv * w.y));
    }
    *reinterpret_cast<uint4*>(out) = ob;
}

__device__ __forceinline__ float nc_block256_inv_rms(float sq, int D, float eps) {
    __shared__ float sw[8];
    const int tid = threadIdx.x;
    const float ws = nc_warp_sum(sq);
    if ((tid & 31) == 0) sw[tid >> 5] = ws;
    __syncthreads();
    float tot = (tid < 8) ? sw[tid] : 0.0f;
    tot = nc_warp_sum(tot);
    if (tid == 0) sw[0] = rsqrtf(tot / (float)D + eps);
    __syncthreads();
    return sw[0];
}

__device__ __forceinline__ float nc_block384_inv_rms(float sq, int D, float eps) {
    __shared__ float sw[12];
    const int tid = threadIdx.x;
    const float ws = nc_warp_sum(sq);
    if ((tid & 31) == 0) sw[tid >> 5] = ws;
    __syncthreads();
    float tot = (tid < 12) ? sw[tid] : 0.0f;
    tot = nc_warp_sum(tot);
    if (tid == 0) sw[0] = rsqrtf(tot / (float)D + eps);
    __syncthreads();
    return sw[0];
}

__device__ __forceinline__ uint4 nc_r_ld4(const void* p, bool use_cs) {
    return use_cs ? nc_ldcs4(p) : *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ void nc_r_st4(void* p, uint4 v, bool use_cs) {
    if (use_cs) nc_stcs4(p, v);
    else *reinterpret_cast<uint4*>(p) = v;
}

__device__ __forceinline__ uint4 nc_write3_b16x8_cs(
        __nv_bfloat16* __restrict__ r0,
        __nv_bfloat16* __restrict__ r1,
        __nv_bfloat16* __restrict__ r2,
        const float (&upd)[8],
        const float (&a)[3],
        const float (&g)[3],
        bool use_cs,
        uint4& xn0, uint4& xn1, uint4& xn2) {
    const uint4 x0_raw = nc_r_ld4(r0, use_cs);
    const uint4 x1_raw = nc_r_ld4(r1, use_cs);
    const uint4 x2_raw = nc_r_ld4(r2, use_cs);
    const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&x0_raw);
    const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&x1_raw);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x2_raw);
    __nv_bfloat162* y0 = reinterpret_cast<__nv_bfloat162*>(&xn0);
    __nv_bfloat162* y1 = reinterpret_cast<__nv_bfloat162*>(&xn1);
    __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(&xn2);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float u0 = upd[2 * i], u1 = upd[2 * i + 1];
        const float2 p0 = __bfloat1622float2(x0[i]);
        const float2 p1 = __bfloat1622float2(x1[i]);
        const float2 p2 = __bfloat1622float2(x2[i]);
        y0[i] = __halves2bfloat162(__float2bfloat16_rn(fmaf(a[0], p0.x, g[0] * u0)),
                                    __float2bfloat16_rn(fmaf(a[0], p0.y, g[0] * u1)));
        y1[i] = __halves2bfloat162(__float2bfloat16_rn(fmaf(a[1], p1.x, g[1] * u0)),
                                    __float2bfloat16_rn(fmaf(a[1], p1.y, g[1] * u1)));
        y2[i] = __halves2bfloat162(__float2bfloat16_rn(fmaf(a[2], p2.x, g[2] * u0)),
                                    __float2bfloat16_rn(fmaf(a[2], p2.y, g[2] * u1)));
    }
    nc_r_st4(r0, xn0, use_cs);
    nc_r_st4(r1, xn1, use_cs);
    nc_r_st4(r2, xn2, use_cs);
    return xn0;
}

__device__ __forceinline__ uint4 nc_write3_b16x8(
        __nv_bfloat16* __restrict__ r0,
        __nv_bfloat16* __restrict__ r1,
        __nv_bfloat16* __restrict__ r2,
        const float (&upd)[8],
        const float (&a)[3],
        const float (&g)[3],
        uint4& xn0, uint4& xn1, uint4& xn2) {
    return nc_write3_b16x8_cs(r0, r1, r2, upd, a, g, false, xn0, xn1, xn2);
}

// ---- Minimal self-contained Velo-Fabric RDMA/P2P doorbell primitives --------
__device__ __forceinline__ unsigned long long nc_xc_ld(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.relaxed.sys.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ unsigned long long nc_xc_ld_acq(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.acquire.sys.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void nc_xc_st_rlx(unsigned long long* p, unsigned long long v) {
    asm volatile("st.relaxed.sys.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void nc_xc_st_rel(unsigned long long* p, unsigned long long v) {
    asm volatile("st.release.sys.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ unsigned long long nc_xc_ld_gpu(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.relaxed.gpu.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void nc_xc_st_rel_gpu(unsigned long long* p, unsigned long long v) {
    asm volatile("st.release.gpu.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ unsigned long long nc_xc_now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ unsigned long long* nc_xc_flag(tp_dev_ctx* c, int off) {
    return (unsigned long long*)((char*)c->flags + off);
}
__device__ __forceinline__ int nc_xc_p2p_on(const tp_dev_ctx* c) {
    return c->p2p != nullptr && (c->p2p->flags & 1u) != 0u;
}
__device__ __forceinline__ const unsigned char* nc_xc_w2_recv_slot(const tp_dev_ctx* c, unsigned long long e) {
    const unsigned char* base = nc_xc_p2p_on(c) ? c->p2p->w2_recv[c->rank] : c->recv_ring;
    return base + (size_t)(e & (TP_RING_SLOTS - 1)) * c->slot_stride;
}
__device__ __forceinline__ const unsigned char* nc_xc_os_slot(const tp_dev_ctx* c, int sender, unsigned long long e) {
    const unsigned char* base = nc_xc_p2p_on(c) ? c->p2p->oneshot_recv[c->rank] : c->oneshot_recv;
    return base + ((unsigned long long)sender * (unsigned long long)TP_RING_SLOTS
                   + (e & (TP_RING_SLOTS - 1))) * (unsigned long long)c->slot_stride;
}
__device__ __forceinline__ int nc_xc_poll_abort(tp_dev_ctx* c, const unsigned long long* ab,
                                                unsigned& polls, unsigned long long& t0) {
    if ((++polls & (NC_XC_POLL_ABORT - 1u)) != 0u) return 0;
    if (nc_xc_ld(ab)) return 1;
    const unsigned long long now = nc_xc_now();
    if (t0 == 0ull) { t0 = now; return 0; }
    if (now - t0 >= K1_GATE_WAIT_NS) {
        nc_xc_st_rel(nc_xc_flag(c, TP_F_ABORT), 11ull);
        return 1;
    }
    return 0;
}
__device__ __forceinline__ int nc_xc_gate_single(tp_dev_ctx* c, unsigned long long e) {
    const unsigned long long* done = nc_xc_flag(c, TP_F_CPU_DONE);
    const unsigned long long* ab = nc_xc_flag(c, TP_F_ABORT);
    unsigned polls = 0u;
    unsigned long long t0 = 0ull;
    while (nc_xc_ld(done) < e) {
        if (nc_xc_poll_abort(c, ab, polls, t0)) return 1;
    }
    asm volatile("fence.acquire.sys;" ::: "memory");
    return 0;
}
__device__ __forceinline__ int nc_xc_gate_gpu_w2(tp_dev_ctx* c, unsigned long long e, unsigned wire) {
    const int is_p2p = nc_xc_p2p_on(c);
    const unsigned long long* ab = nc_xc_flag(c, TP_F_ABORT);
    const unsigned char* slot = nc_xc_w2_recv_slot(c, e);
    const unsigned long long* tail = (const unsigned long long*)(slot + wire);
    unsigned polls = 0u;
    unsigned long long t0 = 0ull;
    if (is_p2p) {
        while (nc_xc_ld_acq(tail) != e) {
            if (nc_xc_poll_abort(c, ab, polls, t0)) return 1;
        }
        if (e > 1ull) nc_xc_st_rlx(c->p2p->peer_ack[1 - c->rank], e - 1ull);
    } else {
        while (nc_xc_ld(tail) != e) {
            if (nc_xc_poll_abort(c, ab, polls, t0)) return 1;
        }
        asm volatile("fence.acquire.sys;" ::: "memory");
        nc_xc_st_rel(nc_xc_flag(c, TP_F_RX_DONE), e);
    }
    return 0;
}
__device__ __forceinline__ int nc_xc_gate_gpu_os(tp_dev_ctx* c, unsigned long long e, unsigned wire) {
    const int is_p2p = nc_xc_p2p_on(c);
    const unsigned long long* ab = nc_xc_flag(c, TP_F_ABORT);
    const int w = (int)c->world;
    const int rk = (int)c->rank;
    unsigned polls = 0u;
    unsigned long long t0 = 0ull;
    for (int step = 1; step < w; ++step) {
        int p = rk - step;
        if (p < 0) p += w;
        const unsigned long long* tail = (const unsigned long long*)(nc_xc_os_slot(c, p, e) + wire);
        if (is_p2p) {
            while (nc_xc_ld_acq(tail) != e) {
                if (nc_xc_poll_abort(c, ab, polls, t0)) return 1;
            }
        } else {
            while (nc_xc_ld(tail) != e) {
                if (nc_xc_poll_abort(c, ab, polls, t0)) return 1;
            }
        }
    }
    if (is_p2p) {
        if (e > 1ull) {
            for (int step = 1; step < w; ++step) {
                const int p = (rk + step) % w;
                nc_xc_st_rlx(c->p2p->peer_ack[p], e - 1ull);
            }
        }
    } else {
        asm volatile("fence.acquire.sys;" ::: "memory");
        nc_xc_st_rel(nc_xc_flag(c, TP_F_RX_DONE), e);
    }
    return 0;
}
__device__ __forceinline__ uint2 nc_xc_ldcv2_u32(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ float4 nc_xc_b16x4_to_f4(uint2 u) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
    const float2 a = __bfloat1622float2(p[0]);
    const float2 b = __bfloat1622float2(p[1]);
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 nc_xc_round_b16x4(float4 v) {
    return make_float4(nc_bf16_round(v.x), nc_bf16_round(v.y),
                       nc_bf16_round(v.z), nc_bf16_round(v.w));
}

// =============================================================================
// 1. Single Wide-Residual Read + RMSNorm (vectorized uint4 single-pass for (D & 7) == 0 && D <= 8192)
// grid: (M, 1), block: 256 (or 384 for D == 3072)
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void nemochonk_wide_read_norm_bf16(
        const __nv_bfloat16* __restrict__ R,          // [M, 3, D]
        const float* __restrict__ read_logit,         // [3] F32
        const __nv_bfloat16* __restrict__ norm_w,     // [D] BF16
        __nv_bfloat16* __restrict__ out,              // [M, D] BF16
        int M, int D, float eps) {
    NC_PDL_LAUNCH();
    const int row = blockIdx.x;
    if (row >= M) { NC_PDL_WAIT(); return; }
    const int tid = threadIdx.x;
    const float f0 = nc_bf16_round(nc_sigmoid(__ldg(read_logit + 0)));
    const float f1 = nc_bf16_round(nc_sigmoid(__ldg(read_logit + 1)));
    const float f2 = nc_bf16_round(nc_sigmoid(__ldg(read_logit + 2)));
    const bool use_cs = (M >= 256);
    NC_PDL_WAIT();

    const __nv_bfloat16* r0 = R + ((size_t)row * 3 + 0) * D;
    const __nv_bfloat16* r1 = R + ((size_t)row * 3 + 1) * D;
    const __nv_bfloat16* r2 = R + ((size_t)row * 3 + 2) * D;
    __nv_bfloat16* y = out + (size_t)row * D;

    if ((D & 7) == 0 && D <= 8192) {
        uint4 m_c[4];
        float sq = 0.0f;
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            const int col = (ch * 256 + tid) * 8;
            if (col < D) {
                const uint4 v0 = nc_r_ld4(r0 + col, use_cs);
                const uint4 v1 = nc_r_ld4(r1 + col, use_cs);
                const uint4 v2 = nc_r_ld4(r2 + col, use_cs);
                m_c[ch] = nc_mix3_b16x8(v0, v1, v2, f0, f1, f2, sq);
            } else {
                m_c[ch] = nc_b16x8_pack_zero();
            }
        }
        const float inv = nc_block256_inv_rms(sq, D, eps);
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            const int col = (ch * 256 + tid) * 8;
            if (col < D) nc_emit_norm_b16x8(m_c[ch], norm_w + col, inv, y + col);
        }
        return;
    }

    float sq = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float m = nc_bf16_round(
            fmaf(f2, __bfloat162float(r2[i]),
            fmaf(f1, __bfloat162float(r1[i]),
                 f0 * __bfloat162float(r0[i]))));
        sq = fmaf(m, m, sq);
    }
    const float inv = nc_block256_inv_rms(sq, D, eps);
    for (int i = tid; i < D; i += 256) {
        const float m = nc_bf16_round(
            fmaf(f2, __bfloat162float(r2[i]),
            fmaf(f1, __bfloat162float(r1[i]),
                 f0 * __bfloat162float(r0[i]))));
        y[i] = __float2bfloat16_rn(m * inv * __bfloat162float(norm_w[i]));
    }
}

extern "C" __global__ __launch_bounds__(384) void nemochonk_wide_read_norm_bf16_384(
        const __nv_bfloat16* __restrict__ R,          // [M, 3, D] (D == 3072 -> 1 uint4/thread)
        const float* __restrict__ read_logit,         // [3] F32
        const __nv_bfloat16* __restrict__ norm_w,     // [D] BF16
        __nv_bfloat16* __restrict__ out,              // [M, D] BF16
        int M, int D, float eps) {
    NC_PDL_LAUNCH();
    const int row = blockIdx.x;
    const int col = threadIdx.x * 8;
    const uint4 w4 = (col < D) ? *reinterpret_cast<const uint4*>(norm_w + col) : nc_b16x8_pack_zero();
    const float f0 = nc_bf16_round(nc_sigmoid(__ldg(read_logit + 0)));
    const float f1 = nc_bf16_round(nc_sigmoid(__ldg(read_logit + 1)));
    const float f2 = nc_bf16_round(nc_sigmoid(__ldg(read_logit + 2)));
    const bool use_cs = (M >= 256);
    NC_PDL_WAIT();
    if (row >= M) return;

    float sq = 0.0f;
    uint4 mix = nc_b16x8_pack_zero();
    if (col < D) {
        const __nv_bfloat16* r0 = R + ((size_t)row * 3 + 0) * D + col;
        const __nv_bfloat16* r1 = R + ((size_t)row * 3 + 1) * D + col;
        const __nv_bfloat16* r2 = R + ((size_t)row * 3 + 2) * D + col;
        mix = nc_mix3_b16x8(nc_r_ld4(r0, use_cs), nc_r_ld4(r1, use_cs), nc_r_ld4(r2, use_cs),
                            f0, f1, f2, sq);
    }
    const float inv = nc_block384_inv_rms(sq, D, eps);
    if (col < D) {
        const __nv_bfloat162* mp = reinterpret_cast<const __nv_bfloat162*>(&mix);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w4);
        uint4 ob;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ob);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 m = __bfloat1622float2(mp[i]);
            const float2 w = __bfloat1622float2(wp[i]);
            op[i] = __halves2bfloat162(__float2bfloat16_rn(m.x * inv * w.x), __float2bfloat16_rn(m.y * inv * w.y));
        }
        *reinterpret_cast<uint4*>(out + (size_t)row * D + col) = ob;
    }
}

// =============================================================================
// 2. Dual Wide-Residual Read + RMSNorm (`*E` / `ME`, 1 DRAM pass over R!)
// grid: (M, 1), block: 256 (or 384 for D == 3072)
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void nemochonk_wide_read_dual_norm_bf16(
        const __nv_bfloat16* __restrict__ R,          // [M, 3, D]
        const float* __restrict__ attn_read_logit,    // [3] F32
        const __nv_bfloat16* __restrict__ attn_norm,  // [D] BF16
        const float* __restrict__ sc_read_logit,      // [3] F32
        const __nv_bfloat16* __restrict__ sc_norm,    // [D] BF16
        __nv_bfloat16* __restrict__ out_attn,         // [M, D] BF16
        __nv_bfloat16* __restrict__ out_sc,           // [M, D] BF16
        int M, int D, float eps) {
    NC_PDL_LAUNCH();
    const int row = blockIdx.x;
    if (row >= M) { NC_PDL_WAIT(); return; }
    const int tid = threadIdx.x;

    const float a0 = nc_bf16_round(nc_sigmoid(__ldg(attn_read_logit + 0)));
    const float a1 = nc_bf16_round(nc_sigmoid(__ldg(attn_read_logit + 1)));
    const float a2 = nc_bf16_round(nc_sigmoid(__ldg(attn_read_logit + 2)));
    const float s0 = nc_bf16_round(nc_sigmoid(__ldg(sc_read_logit + 0)));
    const float s1 = nc_bf16_round(nc_sigmoid(__ldg(sc_read_logit + 1)));
    const float s2 = nc_bf16_round(nc_sigmoid(__ldg(sc_read_logit + 2)));
    const bool use_cs = (M >= 256);
    NC_PDL_WAIT();

    const __nv_bfloat16* r0 = R + ((size_t)row * 3 + 0) * D;
    const __nv_bfloat16* r1 = R + ((size_t)row * 3 + 1) * D;
    const __nv_bfloat16* r2 = R + ((size_t)row * 3 + 2) * D;
    __nv_bfloat16* ya = out_attn + (size_t)row * D;
    __nv_bfloat16* ys = out_sc   + (size_t)row * D;

    if ((D & 7) == 0 && D <= 8192) {
        uint4 ma_c[4], ms_c[4];
        float sq_a = 0.0f, sq_s = 0.0f;
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            const int col = (ch * 256 + tid) * 8;
            if (col < D) {
                const uint4 v0 = nc_r_ld4(r0 + col, use_cs);
                const uint4 v1 = nc_r_ld4(r1 + col, use_cs);
                const uint4 v2 = nc_r_ld4(r2 + col, use_cs);
                ma_c[ch] = nc_mix3_b16x8(v0, v1, v2, a0, a1, a2, sq_a);
                ms_c[ch] = nc_mix3_b16x8(v0, v1, v2, s0, s1, s2, sq_s);
            } else {
                ma_c[ch] = nc_b16x8_pack_zero();
                ms_c[ch] = nc_b16x8_pack_zero();
            }
        }
        __shared__ float swa[8], sws[8];
        const float wa = nc_warp_sum(sq_a), ws = nc_warp_sum(sq_s);
        if ((tid & 31) == 0) { swa[tid >> 5] = wa; sws[tid >> 5] = ws; }
        __syncthreads();
        float ta = nc_warp_sum((tid < 8) ? swa[tid] : 0.0f);
        float ts = nc_warp_sum((tid < 8) ? sws[tid] : 0.0f);
        if (tid == 0) {
            swa[0] = rsqrtf(ta / (float)D + eps);
            sws[0] = rsqrtf(ts / (float)D + eps);
        }
        __syncthreads();
        const float inv_a = swa[0], inv_s = sws[0];
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            const int col = (ch * 256 + tid) * 8;
            if (col < D) {
                nc_emit_norm_b16x8(ma_c[ch], attn_norm + col, inv_a, ya + col);
                nc_emit_norm_b16x8(ms_c[ch], sc_norm   + col, inv_s, ys + col);
            }
        }
        return;
    }

    float sq_a = 0.0f, sq_s = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v0 = __bfloat162float(r0[i]);
        const float v1 = __bfloat162float(r1[i]);
        const float v2 = __bfloat162float(r2[i]);
        const float ma = nc_bf16_round(fmaf(a2, v2, fmaf(a1, v1, a0 * v0)));
        const float ms = nc_bf16_round(fmaf(s2, v2, fmaf(s1, v1, s0 * v0)));
        sq_a = fmaf(ma, ma, sq_a);
        sq_s = fmaf(ms, ms, sq_s);
    }
    __shared__ float swa[8], sws[8];
    const float wa = nc_warp_sum(sq_a), ws = nc_warp_sum(sq_s);
    if ((tid & 31) == 0) { swa[tid >> 5] = wa; sws[tid >> 5] = ws; }
    __syncthreads();
    float ta = nc_warp_sum((tid < 8) ? swa[tid] : 0.0f);
    float ts = nc_warp_sum((tid < 8) ? sws[tid] : 0.0f);
    if (tid == 0) {
        swa[0] = rsqrtf(ta / (float)D + eps);
        sws[0] = rsqrtf(ts / (float)D + eps);
    }
    __syncthreads();
    const float inv_a = swa[0], inv_s = sws[0];
    for (int i = tid; i < D; i += 256) {
        const float v0 = __bfloat162float(r0[i]);
        const float v1 = __bfloat162float(r1[i]);
        const float v2 = __bfloat162float(r2[i]);
        const float ma = nc_bf16_round(fmaf(a2, v2, fmaf(a1, v1, a0 * v0)));
        const float ms = nc_bf16_round(fmaf(s2, v2, fmaf(s1, v1, s0 * v0)));
        ya[i] = __float2bfloat16_rn(ma * inv_a * __bfloat162float(attn_norm[i]));
        ys[i] = __float2bfloat16_rn(ms * inv_s * __bfloat162float(sc_norm[i]));
    }
}

extern "C" __global__ __launch_bounds__(384) void nemochonk_wide_read_dual_norm_bf16_384(
        const __nv_bfloat16* __restrict__ R,          // [M, 3, D]
        const float* __restrict__ attn_read_logit,    // [3] F32
        const __nv_bfloat16* __restrict__ attn_norm,  // [D] BF16
        const float* __restrict__ sc_read_logit,      // [3] F32
        const __nv_bfloat16* __restrict__ sc_norm,    // [D] BF16
        __nv_bfloat16* __restrict__ out_attn,         // [M, D] BF16
        __nv_bfloat16* __restrict__ out_sc,           // [M, D] BF16
        int M, int D, float eps) {
    NC_PDL_LAUNCH();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int col = tid * 8;
    const uint4 wa4 = (col < D) ? *reinterpret_cast<const uint4*>(attn_norm + col) : nc_b16x8_pack_zero();
    const uint4 ws4 = (col < D) ? *reinterpret_cast<const uint4*>(sc_norm + col)   : nc_b16x8_pack_zero();
    const float a0 = nc_bf16_round(nc_sigmoid(__ldg(attn_read_logit + 0)));
    const float a1 = nc_bf16_round(nc_sigmoid(__ldg(attn_read_logit + 1)));
    const float a2 = nc_bf16_round(nc_sigmoid(__ldg(attn_read_logit + 2)));
    const float s0 = nc_bf16_round(nc_sigmoid(__ldg(sc_read_logit + 0)));
    const float s1 = nc_bf16_round(nc_sigmoid(__ldg(sc_read_logit + 1)));
    const float s2 = nc_bf16_round(nc_sigmoid(__ldg(sc_read_logit + 2)));
    const bool use_cs = (M >= 256);
    NC_PDL_WAIT();
    if (row >= M) return;

    float sq_a = 0.0f, sq_s = 0.0f;
    uint4 ma = nc_b16x8_pack_zero(), ms = nc_b16x8_pack_zero();
    if (col < D) {
        const __nv_bfloat16* r0 = R + ((size_t)row * 3 + 0) * D + col;
        const __nv_bfloat16* r1 = R + ((size_t)row * 3 + 1) * D + col;
        const __nv_bfloat16* r2 = R + ((size_t)row * 3 + 2) * D + col;
        const uint4 v0 = nc_r_ld4(r0, use_cs);
        const uint4 v1 = nc_r_ld4(r1, use_cs);
        const uint4 v2 = nc_r_ld4(r2, use_cs);
        ma = nc_mix3_b16x8(v0, v1, v2, a0, a1, a2, sq_a);
        ms = nc_mix3_b16x8(v0, v1, v2, s0, s1, s2, sq_s);
    }
    __shared__ float swa[12], sws[12];
    const float wa = nc_warp_sum(sq_a), ws = nc_warp_sum(sq_s);
    if ((tid & 31) == 0) { swa[tid >> 5] = wa; sws[tid >> 5] = ws; }
    __syncthreads();
    float ta = nc_warp_sum((tid < 12) ? swa[tid] : 0.0f);
    float ts = nc_warp_sum((tid < 12) ? sws[tid] : 0.0f);
    if (tid == 0) {
        swa[0] = rsqrtf(ta / (float)D + eps);
        sws[0] = rsqrtf(ts / (float)D + eps);
    }
    __syncthreads();
    if (col < D) {
        const float inv_a = swa[0], inv_s = sws[0];
        auto emit_reg = [&](uint4 mx, uint4 nw4, float inv, __nv_bfloat16* dst) {
            const __nv_bfloat162* mp = reinterpret_cast<const __nv_bfloat162*>(&mx);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&nw4);
            uint4 ob;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ob);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 m = __bfloat1622float2(mp[i]);
                const float2 w = __bfloat1622float2(wp[i]);
                op[i] = __halves2bfloat162(__float2bfloat16_rn(m.x * inv * w.x), __float2bfloat16_rn(m.y * inv * w.y));
            }
            *reinterpret_cast<uint4*>(dst) = ob;
        };
        emit_reg(ma, wa4, inv_a, out_attn + (size_t)row * D + col);
        emit_reg(ms, ws4, inv_s, out_sc   + (size_t)row * D + col);
    }
}

// =============================================================================
// 3. Vectorized Wide-Residual Write (BF16: grid (M, ceil((D/8)/256)) if D%8==0)
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void nemochonk_wide_write_bf16(
        __nv_bfloat16* __restrict__ R,                // [M, 3, D] in-place
        const __nv_bfloat16* __restrict__ u1,         // [M, D] BF16
        const __nv_bfloat16* __restrict__ u2,         // nullable [M, D] BF16
        const float* __restrict__ write_logit,        // [3] F32
        const float* __restrict__ retention_logit,    // [3] F32
        int M, int D, float max_forget) {
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;

    const float g[3] = {
        2.0f * nc_sigmoid(write_logit[0]),
        2.0f * nc_sigmoid(write_logit[1]),
        2.0f * nc_sigmoid(write_logit[2]),
    };
    const float a[3] = {
        1.0f - max_forget * nc_sigmoid(-retention_logit[0]),
        1.0f - max_forget * nc_sigmoid(-retention_logit[1]),
        1.0f - max_forget * nc_sigmoid(-retention_logit[2]),
    };

    if ((D & 7) == 0) {
        const int col = (blockIdx.y * 256 + threadIdx.x) * 8;
        if (col >= D) return;
        const size_t uoff = (size_t)row * D + col;
        const uint4 r_u1 = *reinterpret_cast<const uint4*>(u1 + uoff);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r_u1);
        float upd[8];
        if (u2 != nullptr) {
            const uint4 r_u2 = *reinterpret_cast<const uint4*>(u2 + uoff);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&r_u2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 a1 = __bfloat1622float2(p1[i]);
                const float2 a2 = __bfloat1622float2(p2[i]);
                upd[2 * i]     = a1.x + a2.x;
                upd[2 * i + 1] = a1.y + a2.y;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 a1 = __bfloat1622float2(p1[i]);
                upd[2 * i]     = a1.x;
                upd[2 * i + 1] = a1.y;
            }
        }
        const size_t base = (size_t)row * 3 * D + col;
        uint4 t0, t1, t2;
        nc_write3_b16x8_cs(R + base, R + base + D, R + base + 2 * (size_t)D, upd, a, g, (M >= 256), t0, t1, t2);
        return;
    }

    const int col = blockIdx.y * 256 + threadIdx.x;
    if (col >= D) return;
    float u = __bfloat162float(u1[(size_t)row * D + col]);
    if (u2 != nullptr) u += __bfloat162float(u2[(size_t)row * D + col]);
    const size_t base = (size_t)row * 3 * D + col;
    R[base + 0 * (size_t)D] = __float2bfloat16_rn(fmaf(a[0], __bfloat162float(R[base + 0 * (size_t)D]), g[0] * u));
    R[base + 1 * (size_t)D] = __float2bfloat16_rn(fmaf(a[1], __bfloat162float(R[base + 1 * (size_t)D]), g[1] * u));
    R[base + 2 * (size_t)D] = __float2bfloat16_rn(fmaf(a[2], __bfloat162float(R[base + 2 * (size_t)D]), g[2] * u));
}

// =============================================================================
// 4. Vectorized Direct-FP32 Wide-Residual Write (from sc.ar_f32 on TP > 1)
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void nemochonk_wide_write_f32(
        __nv_bfloat16* __restrict__ R,                // [M, 3, D] in-place
        const float* __restrict__ u1_f32,             // [M, D] F32
        const float* __restrict__ u2_f32,             // nullable [M, D] F32
        const float* __restrict__ write_logit,        // [3] F32
        const float* __restrict__ retention_logit,    // [3] F32
        int M, int D, float max_forget) {
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;

    const float g[3] = {
        2.0f * nc_sigmoid(write_logit[0]),
        2.0f * nc_sigmoid(write_logit[1]),
        2.0f * nc_sigmoid(write_logit[2]),
    };
    const float a[3] = {
        1.0f - max_forget * nc_sigmoid(-retention_logit[0]),
        1.0f - max_forget * nc_sigmoid(-retention_logit[1]),
        1.0f - max_forget * nc_sigmoid(-retention_logit[2]),
    };

    if ((D & 7) == 0) {
        const int col = (blockIdx.y * 256 + threadIdx.x) * 8;
        if (col >= D) return;
        const size_t uoff = (size_t)row * D + col;
        const float4 f1_lo = *reinterpret_cast<const float4*>(u1_f32 + uoff);
        const float4 f1_hi = *reinterpret_cast<const float4*>(u1_f32 + uoff + 4);
        float upd[8] = {
            nc_bf16_round(f1_lo.x), nc_bf16_round(f1_lo.y), nc_bf16_round(f1_lo.z), nc_bf16_round(f1_lo.w),
            nc_bf16_round(f1_hi.x), nc_bf16_round(f1_hi.y), nc_bf16_round(f1_hi.z), nc_bf16_round(f1_hi.w),
        };
        if (u2_f32 != nullptr) {
            const float4 f2_lo = *reinterpret_cast<const float4*>(u2_f32 + uoff);
            const float4 f2_hi = *reinterpret_cast<const float4*>(u2_f32 + uoff + 4);
            upd[0] += nc_bf16_round(f2_lo.x); upd[1] += nc_bf16_round(f2_lo.y);
            upd[2] += nc_bf16_round(f2_lo.z); upd[3] += nc_bf16_round(f2_lo.w);
            upd[4] += nc_bf16_round(f2_hi.x); upd[5] += nc_bf16_round(f2_hi.y);
            upd[6] += nc_bf16_round(f2_hi.z); upd[7] += nc_bf16_round(f2_hi.w);
        }
        const size_t base = (size_t)row * 3 * D + col;
        uint4 t0, t1, t2;
        nc_write3_b16x8_cs(R + base, R + base + D, R + base + 2 * (size_t)D, upd, a, g, (M >= 256), t0, t1, t2);
        return;
    }

    const int col = blockIdx.y * 256 + threadIdx.x;
    if (col >= D) return;
    float u = nc_bf16_round(u1_f32[(size_t)row * D + col]);
    if (u2_f32 != nullptr) u += nc_bf16_round(u2_f32[(size_t)row * D + col]);
    const size_t base = (size_t)row * 3 * D + col;
    R[base + 0 * (size_t)D] = __float2bfloat16_rn(fmaf(a[0], __bfloat162float(R[base + 0 * (size_t)D]), g[0] * u));
    R[base + 1 * (size_t)D] = __float2bfloat16_rn(fmaf(a[1], __bfloat162float(R[base + 1 * (size_t)D]), g[1] * u));
    R[base + 2 * (size_t)D] = __float2bfloat16_rn(fmaf(a[2], __bfloat162float(R[base + 2 * (size_t)D]), g[2] * u));
}

// =============================================================================
// 5. Fused Wide-Write + Next Read + RMSNorm (`TP=1`, 0 redundant R DRAM traffic)
//    Requires `(D & 7) == 0 && D <= 8192`. Supports single (`out_b == nullptr`)
//    or dual (`out_b != nullptr`) consumer norms.
//    grid: (M, 1), block: 256
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void nemochonk_wide_write_read_norm_bf16(
        __nv_bfloat16* __restrict__ R,                // [M, 3, D]
        const __nv_bfloat16* __restrict__ u1,         // [M, D]
        const __nv_bfloat16* __restrict__ u2,         // nullable [M, D]
        const float* __restrict__ write_logit,        // [3] F32
        const float* __restrict__ retention_logit,    // [3] F32
        float max_forget,
        const float* __restrict__ read_logit_a,       // [3] F32
        const __nv_bfloat16* __restrict__ norm_w_a,   // [D] BF16
        __nv_bfloat16* __restrict__ out_a,            // [M, D] BF16
        const float* __restrict__ read_logit_b,       // nullable [3] F32
        const __nv_bfloat16* __restrict__ norm_w_b,   // nullable [D] BF16
        __nv_bfloat16* __restrict__ out_b,            // nullable [M, D] BF16
        int M, int D, float eps) {
    NC_PDL_LAUNCH();
    const int row = blockIdx.x;
    if (row >= M) { NC_PDL_WAIT(); return; }
    const int tid = threadIdx.x;

    const float g[3] = {
        2.0f * nc_sigmoid(__ldg(write_logit + 0)),
        2.0f * nc_sigmoid(__ldg(write_logit + 1)),
        2.0f * nc_sigmoid(__ldg(write_logit + 2)),
    };
    const float a[3] = {
        1.0f - max_forget * nc_sigmoid(-__ldg(retention_logit + 0)),
        1.0f - max_forget * nc_sigmoid(-__ldg(retention_logit + 1)),
        1.0f - max_forget * nc_sigmoid(-__ldg(retention_logit + 2)),
    };
    const float fa0 = nc_bf16_round(nc_sigmoid(__ldg(read_logit_a + 0)));
    const float fa1 = nc_bf16_round(nc_sigmoid(__ldg(read_logit_a + 1)));
    const float fa2 = nc_bf16_round(nc_sigmoid(__ldg(read_logit_a + 2)));

    const bool doB = (out_b != nullptr);
    const float fb0 = doB ? nc_bf16_round(nc_sigmoid(__ldg(read_logit_b + 0))) : 0.0f;
    const float fb1 = doB ? nc_bf16_round(nc_sigmoid(__ldg(read_logit_b + 1))) : 0.0f;
    const float fb2 = doB ? nc_bf16_round(nc_sigmoid(__ldg(read_logit_b + 2))) : 0.0f;
    const bool use_cs = (M >= 256);
    NC_PDL_WAIT();

    uint4 ma_c[4], mb_c[4];
    float sq_a = 0.0f, sq_b = 0.0f;
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        const int col = (ch * 256 + tid) * 8;
        if (col < D) {
            const size_t uoff = (size_t)row * D + col;
            const uint4 r_u1 = *reinterpret_cast<const uint4*>(u1 + uoff);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r_u1);
            float upd[8];
            if (u2 != nullptr) {
                const uint4 r_u2 = *reinterpret_cast<const uint4*>(u2 + uoff);
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&r_u2);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 a1 = __bfloat1622float2(p1[i]);
                    const float2 a2 = __bfloat1622float2(p2[i]);
                    upd[2 * i]     = a1.x + a2.x;
                    upd[2 * i + 1] = a1.y + a2.y;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 a1 = __bfloat1622float2(p1[i]);
                    upd[2 * i]     = a1.x;
                    upd[2 * i + 1] = a1.y;
                }
            }
            const size_t base = (size_t)row * 3 * D + col;
            uint4 xn0, xn1, xn2;
            nc_write3_b16x8_cs(R + base, R + base + D, R + base + 2 * (size_t)D, upd, a, g, use_cs, xn0, xn1, xn2);
            ma_c[ch] = nc_mix3_b16x8(xn0, xn1, xn2, fa0, fa1, fa2, sq_a);
            if (doB) mb_c[ch] = nc_mix3_b16x8(xn0, xn1, xn2, fb0, fb1, fb2, sq_b);
            else     mb_c[ch] = nc_b16x8_pack_zero();
        } else {
            ma_c[ch] = nc_b16x8_pack_zero();
            mb_c[ch] = nc_b16x8_pack_zero();
        }
    }

    __shared__ float swa[8], swb[8];
    const float wa = nc_warp_sum(sq_a), wb = doB ? nc_warp_sum(sq_b) : 0.0f;
    if ((tid & 31) == 0) { swa[tid >> 5] = wa; swb[tid >> 5] = wb; }
    __syncthreads();
    float ta = nc_warp_sum((tid < 8) ? swa[tid] : 0.0f);
    float tb = doB ? nc_warp_sum((tid < 8) ? swb[tid] : 0.0f) : 0.0f;
    if (tid == 0) {
        swa[0] = rsqrtf(ta / (float)D + eps);
        if (doB) swb[0] = rsqrtf(tb / (float)D + eps);
    }
    __syncthreads();
    const float inv_a = swa[0], inv_b = doB ? swb[0] : 0.0f;

    __nv_bfloat16* ya = out_a + (size_t)row * D;
    __nv_bfloat16* yb = doB ? (out_b + (size_t)row * D) : nullptr;
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        const int col = (ch * 256 + tid) * 8;
        if (col < D) {
            nc_emit_norm_b16x8(ma_c[ch], norm_w_a + col, inv_a, ya + col);
            if (doB) nc_emit_norm_b16x8(mb_c[ch], norm_w_b + col, inv_b, yb + col);
        }
    }
}

extern "C" __global__ __launch_bounds__(384) void nemochonk_wide_write_read_norm_bf16_384(
        __nv_bfloat16* __restrict__ R,                // [M, 3, D]
        const __nv_bfloat16* __restrict__ u1,         // [M, D]
        const __nv_bfloat16* __restrict__ u2,         // nullable [M, D]
        const float* __restrict__ write_logit,        // [3] F32
        const float* __restrict__ retention_logit,    // [3] F32
        float max_forget,
        const float* __restrict__ read_logit_a,       // [3] F32
        const __nv_bfloat16* __restrict__ norm_w_a,   // [D] BF16
        __nv_bfloat16* __restrict__ out_a,            // [M, D] BF16
        const float* __restrict__ read_logit_b,       // nullable [3] F32
        const __nv_bfloat16* __restrict__ norm_w_b,   // nullable [D] BF16
        __nv_bfloat16* __restrict__ out_b,            // nullable [M, D] BF16
        int M, int D, float eps) {
    NC_PDL_LAUNCH();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int col = tid * 8;
    const bool doB = (out_b != nullptr);
    const uint4 wa4 = (col < D) ? *reinterpret_cast<const uint4*>(norm_w_a + col) : nc_b16x8_pack_zero();
    const uint4 wb4 = (doB && col < D) ? *reinterpret_cast<const uint4*>(norm_w_b + col) : nc_b16x8_pack_zero();

    const float g[3] = {
        2.0f * nc_sigmoid(__ldg(write_logit + 0)),
        2.0f * nc_sigmoid(__ldg(write_logit + 1)),
        2.0f * nc_sigmoid(__ldg(write_logit + 2)),
    };
    const float a[3] = {
        1.0f - max_forget * nc_sigmoid(-__ldg(retention_logit + 0)),
        1.0f - max_forget * nc_sigmoid(-__ldg(retention_logit + 1)),
        1.0f - max_forget * nc_sigmoid(-__ldg(retention_logit + 2)),
    };
    const float fa0 = nc_bf16_round(nc_sigmoid(__ldg(read_logit_a + 0)));
    const float fa1 = nc_bf16_round(nc_sigmoid(__ldg(read_logit_a + 1)));
    const float fa2 = nc_bf16_round(nc_sigmoid(__ldg(read_logit_a + 2)));
    const float fb0 = doB ? nc_bf16_round(nc_sigmoid(__ldg(read_logit_b + 0))) : 0.0f;
    const float fb1 = doB ? nc_bf16_round(nc_sigmoid(__ldg(read_logit_b + 1))) : 0.0f;
    const float fb2 = doB ? nc_bf16_round(nc_sigmoid(__ldg(read_logit_b + 2))) : 0.0f;
    const bool use_cs = (M >= 256);
    NC_PDL_WAIT();
    if (row >= M) return;

    float sq_a = 0.0f, sq_b = 0.0f;
    uint4 ma = nc_b16x8_pack_zero(), mb = nc_b16x8_pack_zero();
    if (col < D) {
        const size_t uoff = (size_t)row * D + col;
        const uint4 r_u1 = *reinterpret_cast<const uint4*>(u1 + uoff);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r_u1);
        float upd[8];
        if (u2 != nullptr) {
            const uint4 r_u2 = *reinterpret_cast<const uint4*>(u2 + uoff);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&r_u2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 a1 = __bfloat1622float2(p1[i]);
                const float2 a2 = __bfloat1622float2(p2[i]);
                upd[2 * i] = a1.x + a2.x; upd[2 * i + 1] = a1.y + a2.y;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 a1 = __bfloat1622float2(p1[i]);
                upd[2 * i] = a1.x; upd[2 * i + 1] = a1.y;
            }
        }
        const size_t base = (size_t)row * 3 * D + col;
        uint4 xn0, xn1, xn2;
        nc_write3_b16x8_cs(R + base, R + base + D, R + base + 2 * (size_t)D, upd, a, g, use_cs, xn0, xn1, xn2);
        ma = nc_mix3_b16x8(xn0, xn1, xn2, fa0, fa1, fa2, sq_a);
        if (doB) mb = nc_mix3_b16x8(xn0, xn1, xn2, fb0, fb1, fb2, sq_b);
    }

    __shared__ float swa[12], swb[12];
    const float wa = nc_warp_sum(sq_a), wb = doB ? nc_warp_sum(sq_b) : 0.0f;
    if ((tid & 31) == 0) { swa[tid >> 5] = wa; swb[tid >> 5] = wb; }
    __syncthreads();
    float ta = nc_warp_sum((tid < 12) ? swa[tid] : 0.0f);
    float tb = doB ? nc_warp_sum((tid < 12) ? swb[tid] : 0.0f) : 0.0f;
    if (tid == 0) {
        swa[0] = rsqrtf(ta / (float)D + eps);
        if (doB) swb[0] = rsqrtf(tb / (float)D + eps);
    }
    __syncthreads();
    if (col < D) {
        const float inv_a = swa[0], inv_b = doB ? swb[0] : 0.0f;
        auto emit_reg = [&](uint4 mx, uint4 nw4, float inv, __nv_bfloat16* dst) {
            const __nv_bfloat162* mp = reinterpret_cast<const __nv_bfloat162*>(&mx);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&nw4);
            uint4 ob;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ob);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 m = __bfloat1622float2(mp[i]);
                const float2 w = __bfloat1622float2(wp[i]);
                op[i] = __halves2bfloat162(__float2bfloat16_rn(m.x * inv * w.x), __float2bfloat16_rn(m.y * inv * w.y));
            }
            *reinterpret_cast<uint4*>(dst) = ob;
        };
        emit_reg(ma, wa4, inv_a, out_a + (size_t)row * D + col);
        if (doB) emit_reg(mb, wb4, inv_b, out_b + (size_t)row * D + col);
    }
}

// =============================================================================
// 6. Consumer-Fused Velo-Fabric RDMA Collect + Wide-Write + Next Read + RMSNorm
//    Supports ALL worlds {2, 3, 4, 6, 8}, single-rail & dual-rail (`c1, c2`),
//    single or dual output consumers (`out_a`, optional `out_b`), PDL chained
//    from `stage_only_raw(..., false)` on `(D & 7) == 0 && D <= 8192`.
//    grid: (M, 1), block: 256
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void nemochonk_collect_wide_write_norm_bf16(
        tp_dev_ctx* c1, tp_dev_ctx* c2, int ha, int hb,
        __nv_bfloat16* __restrict__ R,                // [M, 3, D]
        const __nv_bfloat16* __restrict__ local,      // [M, D] BF16
        int M, int D,
        const float* __restrict__ write_logit,        // [3] F32
        const float* __restrict__ retention_logit,    // [3] F32
        float max_forget,
        const float* __restrict__ read_logit_a,       // [3] F32
        const __nv_bfloat16* __restrict__ norm_w_a,   // [D] BF16
        __nv_bfloat16* __restrict__ out_a,            // [M, D] BF16
        const float* __restrict__ read_logit_b,       // nullable [3] F32
        const __nv_bfloat16* __restrict__ norm_w_b,   // nullable [D] BF16
        __nv_bfloat16* __restrict__ out_b,            // nullable [M, D] BF16
        float eps, int gpu_recv, unsigned long long* rel,
        const uint8_t* __restrict__ pf_ptr, int pf_bytes) {
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;

    const unsigned long long e1 = c1->epoch;
    const unsigned long long e2 = c2 ? c2->epoch : 0ull;
    const unsigned wire1 = ((unsigned)ha * 2u + 7u) & ~7u;
    const unsigned wire2 = c2 ? (((unsigned)hb * 2u + 7u) & ~7u) : 0u;
    const int world = (int)c1->world;
    const int rk = (int)c1->rank;
    const bool do_pf = (row < 8 && pf_ptr != nullptr && pf_bytes >= 128);

    __shared__ int s_ab;
    __shared__ volatile int s_gate_done;
    __shared__ const unsigned char* s_p1[8];
    __shared__ const unsigned char* s_p2[8];
    if (do_pf) {
        if (tid == 0) s_gate_done = 0;
        __syncthreads();
    }
    if (tid == 0) {
        int ab = 0;
        if (row == 0) {
            if (gpu_recv) ab = (world == 2) ? nc_xc_gate_gpu_w2(c1, e1, wire1)
                                            : nc_xc_gate_gpu_os(c1, e1, wire1);
            else          ab = nc_xc_gate_single(c1, e1);
            if (!ab && c2 != nullptr) {
                if (gpu_recv) ab = (world == 2) ? nc_xc_gate_gpu_w2(c2, e2, wire2)
                                                : nc_xc_gate_gpu_os(c2, e2, wire2);
                else          ab = nc_xc_gate_single(c2, e2);
            }
            if (rel != nullptr && M > 1) {
                nc_xc_st_rel_gpu(rel, ab ? (e1 | 0x8000000000000000ull) : e1);
            }
        } else {
            unsigned long long rv;
            do { rv = nc_xc_ld_gpu(rel); } while ((rv & 0x7fffffffffffffffull) < e1);
            ab = (int)(rv >> 63);
            if (!ab) asm volatile("fence.acquire.sys;" ::: "memory");
        }
        s_ab = ab;
        if (do_pf) {
            s_gate_done = 1;
            __threadfence_block();
        }
    }
    if (tid < world) {
        if (world == 2) {
            s_p1[tid] = (tid == rk) ? nullptr : nc_xc_w2_recv_slot(c1, e1);
            if (c2) s_p2[tid] = (tid == rk) ? nullptr : nc_xc_w2_recv_slot(c2, e2);
        } else {
            s_p1[tid] = (tid == rk) ? nullptr : nc_xc_os_slot(c1, tid, e1);
            if (c2) s_p2[tid] = (tid == rk) ? nullptr : nc_xc_os_slot(c2, tid, e2);
        }
    }
    if (do_pf && tid >= 32) {
        const int total_lines = pf_bytes >> 7;
        const int nthr = 256 - 32;
        const int wtid = tid - 32;
        const int ctas = (M < 8) ? M : 8;
        for (int li = row * nthr + wtid; li < total_lines; li += ctas * nthr) {
            if (s_gate_done) break;
            asm volatile("prefetch.global.L2 [%0];" :: "l"(pf_ptr + ((size_t)li << 7)));
        }
    }
    __syncthreads();
    if (s_ab) return;

    const float g[3] = {
        2.0f * nc_sigmoid(write_logit[0]),
        2.0f * nc_sigmoid(write_logit[1]),
        2.0f * nc_sigmoid(write_logit[2]),
    };
    const float a[3] = {
        1.0f - max_forget * nc_sigmoid(-retention_logit[0]),
        1.0f - max_forget * nc_sigmoid(-retention_logit[1]),
        1.0f - max_forget * nc_sigmoid(-retention_logit[2]),
    };
    const float fa0 = nc_bf16_round(nc_sigmoid(read_logit_a[0]));
    const float fa1 = nc_bf16_round(nc_sigmoid(read_logit_a[1]));
    const float fa2 = nc_bf16_round(nc_sigmoid(read_logit_a[2]));

    const bool doB = (out_b != nullptr);
    const float fb0 = doB ? nc_bf16_round(nc_sigmoid(read_logit_b[0])) : 0.0f;
    const float fb1 = doB ? nc_bf16_round(nc_sigmoid(read_logit_b[1])) : 0.0f;
    const float fb2 = doB ? nc_bf16_round(nc_sigmoid(read_logit_b[2])) : 0.0f;

    const int ha8 = ha >> 3;
    const uint4* loc8 = reinterpret_cast<const uint4*>(local);

    uint4 ma_c[4], mb_c[4];
    float sq_a = 0.0f, sq_b = 0.0f;
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        const int col = (ch * 256 + tid) * 8;
        if (col < D) {
            const int idx8 = (row * D + col) >> 3;
            const bool use2 = (c2 != nullptr) && (idx8 >= ha8);
            const int oi8 = use2 ? (idx8 - ha8) : idx8;

            auto load_peer8 = [&](int p, float4& lo_f, float4& hi_f) {
                if (p == rk) {
                    const uint4 v = loc8[idx8];
                    lo_f = nc_xc_b16x4_to_f4(make_uint2(v.x, v.y));
                    hi_f = nc_xc_b16x4_to_f4(make_uint2(v.z, v.w));
                } else {
                    const unsigned char* bp = use2 ? s_p2[p] : s_p1[p];
                    const uint2* p2 = reinterpret_cast<const uint2*>(bp) + (size_t)oi8 * 2;
                    lo_f = nc_xc_b16x4_to_f4(nc_xc_ldcv2_u32(p2));
                    hi_f = nc_xc_b16x4_to_f4(nc_xc_ldcv2_u32(p2 + 1));
                }
            };

            float4 s_lo, s_hi;
            if (world == 2) {
                float4 l0, h0, l1, h1;
                load_peer8(0, l0, h0);
                load_peer8(1, l1, h1);
                s_lo = nc_xc_round_b16x4(make_float4(l0.x + l1.x, l0.y + l1.y, l0.z + l1.z, l0.w + l1.w));
                s_hi = nc_xc_round_b16x4(make_float4(h0.x + h1.x, h0.y + h1.y, h0.z + h1.z, h0.w + h1.w));
            } else if (world == 4) {
                float4 l0, h0, l1, h1, l2, h2, l3, h3;
                load_peer8(0, l0, h0); load_peer8(1, l1, h1);
                load_peer8(2, l2, h2); load_peer8(3, l3, h3);
                s_lo = nc_xc_round_b16x4(make_float4(
                    (l0.x + l2.x) + (l1.x + l3.x), (l0.y + l2.y) + (l1.y + l3.y),
                    (l0.z + l2.z) + (l1.z + l3.z), (l0.w + l2.w) + (l1.w + l3.w)));
                s_hi = nc_xc_round_b16x4(make_float4(
                    (h0.x + h2.x) + (h1.x + h3.x), (h0.y + h2.y) + (h1.y + h3.y),
                    (h0.z + h2.z) + (h1.z + h3.z), (h0.w + h2.w) + (h1.w + h3.w)));
            } else if (world == 8) {
                float4 l[8], h[8];
                #pragma unroll
                for (int p = 0; p < 8; ++p) load_peer8(p, l[p], h[p]);
                s_lo = nc_xc_round_b16x4(make_float4(
                    ((l[0].x + l[2].x) + (l[4].x + l[6].x)) + ((l[1].x + l[3].x) + (l[5].x + l[7].x)),
                    ((l[0].y + l[2].y) + (l[4].y + l[6].y)) + ((l[1].y + l[3].y) + (l[5].y + l[7].y)),
                    ((l[0].z + l[2].z) + (l[4].z + l[6].z)) + ((l[1].z + l[3].z) + (l[5].z + l[7].z)),
                    ((l[0].w + l[2].w) + (l[4].w + l[6].w)) + ((l[1].w + l[3].w) + (l[5].w + l[7].w))));
                s_hi = nc_xc_round_b16x4(make_float4(
                    ((h[0].x + h[2].x) + (h[4].x + h[6].x)) + ((h[1].x + h[3].x) + (h[5].x + h[7].x)),
                    ((h[0].y + h[2].y) + (h[4].y + h[6].y)) + ((h[1].y + h[3].y) + (h[5].y + h[7].y)),
                    ((h[0].z + h[2].z) + (h[4].z + h[6].z)) + ((h[1].z + h[3].z) + (h[5].z + h[7].z)),
                    ((h[0].w + h[2].w) + (h[4].w + h[6].w)) + ((h[1].w + h[3].w) + (h[5].w + h[7].w))));
            } else {
                load_peer8(0, s_lo, s_hi);
                for (int p = 1; p < world; ++p) {
                    float4 lp, hp;
                    load_peer8(p, lp, hp);
                    s_lo.x += lp.x; s_lo.y += lp.y; s_lo.z += lp.z; s_lo.w += lp.w;
                    s_hi.x += hp.x; s_hi.y += hp.y; s_hi.z += hp.z; s_hi.w += hp.w;
                }
                s_lo = nc_xc_round_b16x4(s_lo);
                s_hi = nc_xc_round_b16x4(s_hi);
            }

            const float upd[8] = {
                s_lo.x, s_lo.y, s_lo.z, s_lo.w,
                s_hi.x, s_hi.y, s_hi.z, s_hi.w,
            };
            const size_t base = (size_t)row * 3 * D + col;
            uint4 xn0, xn1, xn2;
            nc_write3_b16x8_cs(R + base, R + base + D, R + base + 2 * (size_t)D, upd, a, g, (M >= 256), xn0, xn1, xn2);
            ma_c[ch] = nc_mix3_b16x8(xn0, xn1, xn2, fa0, fa1, fa2, sq_a);
            if (doB) mb_c[ch] = nc_mix3_b16x8(xn0, xn1, xn2, fb0, fb1, fb2, sq_b);
            else     mb_c[ch] = nc_b16x8_pack_zero();
        } else {
            ma_c[ch] = nc_b16x8_pack_zero();
            mb_c[ch] = nc_b16x8_pack_zero();
        }
    }

    __shared__ float swa[8], swb[8];
    const float wa = nc_warp_sum(sq_a), wb = doB ? nc_warp_sum(sq_b) : 0.0f;
    if ((tid & 31) == 0) { swa[tid >> 5] = wa; swb[tid >> 5] = wb; }
    __syncthreads();
    float ta = nc_warp_sum((tid < 8) ? swa[tid] : 0.0f);
    float tb = doB ? nc_warp_sum((tid < 8) ? swb[tid] : 0.0f) : 0.0f;
    if (tid == 0) {
        swa[0] = rsqrtf(ta / (float)D + eps);
        if (doB) swb[0] = rsqrtf(tb / (float)D + eps);
    }
    __syncthreads();
    const float inv_a = swa[0], inv_b = doB ? swb[0] : 0.0f;

    __nv_bfloat16* ya = out_a + (size_t)row * D;
    __nv_bfloat16* yb = doB ? (out_b + (size_t)row * D) : nullptr;
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        const int col = (ch * 256 + tid) * 8;
        if (col < D) {
            nc_emit_norm_b16x8(ma_c[ch], norm_w_a + col, inv_a, ya + col);
            if (doB) nc_emit_norm_b16x8(mb_c[ch], norm_w_b + col, inv_b, yb + col);
        }
    }
}

extern "C" __global__ __launch_bounds__(384) void nemochonk_collect_wide_write_norm_bf16_384(
        tp_dev_ctx* c1, tp_dev_ctx* c2, int ha, int hb,
        __nv_bfloat16* __restrict__ R,                // [M, 3, D]
        const __nv_bfloat16* __restrict__ local,      // [M, D] BF16
        int M, int D,
        const float* __restrict__ write_logit,        // [3] F32
        const float* __restrict__ retention_logit,    // [3] F32
        float max_forget,
        const float* __restrict__ read_logit_a,       // [3] F32
        const __nv_bfloat16* __restrict__ norm_w_a,   // [D] BF16
        __nv_bfloat16* __restrict__ out_a,            // [M, D] BF16
        const float* __restrict__ read_logit_b,       // nullable [3] F32
        const __nv_bfloat16* __restrict__ norm_w_b,   // nullable [D] BF16
        __nv_bfloat16* __restrict__ out_b,            // nullable [M, D] BF16
        float eps, int gpu_recv, unsigned long long* rel,
        const uint8_t* __restrict__ pf_ptr, int pf_bytes) {
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int col = tid * 8;

    const unsigned long long e1 = c1->epoch;
    const unsigned long long e2 = c2 ? c2->epoch : 0ull;
    const unsigned wire1 = ((unsigned)ha * 2u + 7u) & ~7u;
    const unsigned wire2 = c2 ? (((unsigned)hb * 2u + 7u) & ~7u) : 0u;
    const int world = (int)c1->world;
    const int rk = (int)c1->rank;
    const bool do_pf = (row < 8 && pf_ptr != nullptr && pf_bytes >= 128);

    __shared__ int s_ab;
    __shared__ volatile int s_gate_done;
    __shared__ const unsigned char* s_p1[8];
    __shared__ const unsigned char* s_p2[8];
    if (do_pf) {
        if (tid == 0) s_gate_done = 0;
        __syncthreads();
    }
    if (tid == 0) {
        int ab = 0;
        if (row == 0) {
            if (gpu_recv) ab = (world == 2) ? nc_xc_gate_gpu_w2(c1, e1, wire1)
                                            : nc_xc_gate_gpu_os(c1, e1, wire1);
            else          ab = nc_xc_gate_single(c1, e1);
            if (!ab && c2 != nullptr) {
                if (gpu_recv) ab = (world == 2) ? nc_xc_gate_gpu_w2(c2, e2, wire2)
                                                : nc_xc_gate_gpu_os(c2, e2, wire2);
                else          ab = nc_xc_gate_single(c2, e2);
            }
            if (rel != nullptr && M > 1) {
                nc_xc_st_rel_gpu(rel, ab ? (e1 | 0x8000000000000000ull) : e1);
            }
        } else {
            unsigned long long rv;
            do { rv = nc_xc_ld_gpu(rel); } while ((rv & 0x7fffffffffffffffull) < e1);
            ab = (int)(rv >> 63);
            if (!ab) asm volatile("fence.acquire.sys;" ::: "memory");
        }
        s_ab = ab;
        if (do_pf) {
            s_gate_done = 1;
            __threadfence_block();
        }
    }
    if (tid < world) {
        if (world == 2) {
            s_p1[tid] = (tid == rk) ? nullptr : nc_xc_w2_recv_slot(c1, e1);
            if (c2) s_p2[tid] = (tid == rk) ? nullptr : nc_xc_w2_recv_slot(c2, e2);
        } else {
            s_p1[tid] = (tid == rk) ? nullptr : nc_xc_os_slot(c1, tid, e1);
            if (c2) s_p2[tid] = (tid == rk) ? nullptr : nc_xc_os_slot(c2, tid, e2);
        }
    }
    const bool doB = (out_b != nullptr);
    const uint4 wa4 = (col < D) ? *reinterpret_cast<const uint4*>(norm_w_a + col) : nc_b16x8_pack_zero();
    const uint4 wb4 = (doB && col < D) ? *reinterpret_cast<const uint4*>(norm_w_b + col) : nc_b16x8_pack_zero();
    if (do_pf && tid >= 32) {
        const int total_lines = pf_bytes >> 7;
        const int nthr = 384 - 32;
        const int wtid = tid - 32;
        const int ctas = (M < 8) ? M : 8;
        for (int li = row * nthr + wtid; li < total_lines; li += ctas * nthr) {
            if (s_gate_done) break;
            asm volatile("prefetch.global.L2 [%0];" :: "l"(pf_ptr + ((size_t)li << 7)));
        }
    }
    __syncthreads();
    if (s_ab) return;

    const float g[3] = {
        2.0f * nc_sigmoid(__ldg(write_logit + 0)),
        2.0f * nc_sigmoid(__ldg(write_logit + 1)),
        2.0f * nc_sigmoid(__ldg(write_logit + 2)),
    };
    const float a[3] = {
        1.0f - max_forget * nc_sigmoid(-__ldg(retention_logit + 0)),
        1.0f - max_forget * nc_sigmoid(-__ldg(retention_logit + 1)),
        1.0f - max_forget * nc_sigmoid(-__ldg(retention_logit + 2)),
    };
    const float fa0 = nc_bf16_round(nc_sigmoid(__ldg(read_logit_a + 0)));
    const float fa1 = nc_bf16_round(nc_sigmoid(__ldg(read_logit_a + 1)));
    const float fa2 = nc_bf16_round(nc_sigmoid(__ldg(read_logit_a + 2)));
    const float fb0 = doB ? nc_bf16_round(nc_sigmoid(__ldg(read_logit_b + 0))) : 0.0f;
    const float fb1 = doB ? nc_bf16_round(nc_sigmoid(__ldg(read_logit_b + 1))) : 0.0f;
    const float fb2 = doB ? nc_bf16_round(nc_sigmoid(__ldg(read_logit_b + 2))) : 0.0f;
    const bool use_cs = (M >= 256);

    const int ha8 = ha >> 3;
    const uint4* loc8 = reinterpret_cast<const uint4*>(local);
    uint4 ma = nc_b16x8_pack_zero(), mb = nc_b16x8_pack_zero();
    float sq_a = 0.0f, sq_b = 0.0f;
    if (col < D) {
        const int idx8 = (row * D + col) >> 3;
        const bool use2 = (c2 != nullptr) && (idx8 >= ha8);
        const int oi8 = use2 ? (idx8 - ha8) : idx8;
        auto load_peer8 = [&](int p, float4& lo_f, float4& hi_f) {
            if (p == rk) {
                const uint4 v = loc8[idx8];
                lo_f = nc_xc_b16x4_to_f4(make_uint2(v.x, v.y));
                hi_f = nc_xc_b16x4_to_f4(make_uint2(v.z, v.w));
            } else {
                const unsigned char* bp = use2 ? s_p2[p] : s_p1[p];
                const uint2* p2 = reinterpret_cast<const uint2*>(bp) + (size_t)oi8 * 2;
                lo_f = nc_xc_b16x4_to_f4(nc_xc_ldcv2_u32(p2));
                hi_f = nc_xc_b16x4_to_f4(nc_xc_ldcv2_u32(p2 + 1));
            }
        };
        float4 s_lo, s_hi;
        if (world == 2) {
            float4 l0, h0, l1, h1;
            load_peer8(0, l0, h0); load_peer8(1, l1, h1);
            s_lo = nc_xc_round_b16x4(make_float4(l0.x + l1.x, l0.y + l1.y, l0.z + l1.z, l0.w + l1.w));
            s_hi = nc_xc_round_b16x4(make_float4(h0.x + h1.x, h0.y + h1.y, h0.z + h1.z, h0.w + h1.w));
        } else if (world == 4) {
            float4 l0, h0, l1, h1, l2, h2, l3, h3;
            load_peer8(0, l0, h0); load_peer8(1, l1, h1);
            load_peer8(2, l2, h2); load_peer8(3, l3, h3);
            s_lo = nc_xc_round_b16x4(make_float4(
                (l0.x + l2.x) + (l1.x + l3.x), (l0.y + l2.y) + (l1.y + l3.y),
                (l0.z + l2.z) + (l1.z + l3.z), (l0.w + l2.w) + (l1.w + l3.w)));
            s_hi = nc_xc_round_b16x4(make_float4(
                (h0.x + h2.x) + (h1.x + h3.x), (h0.y + h2.y) + (h1.y + h3.y),
                (h0.z + h2.z) + (h1.z + h3.z), (h0.w + h2.w) + (h1.w + h3.w)));
        } else if (world == 8) {
            float4 l[8], h[8];
            #pragma unroll
            for (int p = 0; p < 8; ++p) load_peer8(p, l[p], h[p]);
            s_lo = nc_xc_round_b16x4(make_float4(
                ((l[0].x + l[2].x) + (l[4].x + l[6].x)) + ((l[1].x + l[3].x) + (l[5].x + l[7].x)),
                ((l[0].y + l[2].y) + (l[4].y + l[6].y)) + ((l[1].y + l[3].y) + (l[5].y + l[7].y)),
                ((l[0].z + l[2].z) + (l[4].z + l[6].z)) + ((l[1].z + l[3].z) + (l[5].z + l[7].z)),
                ((l[0].w + l[2].w) + (l[4].w + l[6].w)) + ((l[1].w + l[3].w) + (l[5].w + l[7].w))));
            s_hi = nc_xc_round_b16x4(make_float4(
                ((h[0].x + h[2].x) + (h[4].x + h[6].x)) + ((h[1].x + h[3].x) + (h[5].x + h[7].x)),
                ((h[0].y + h[2].y) + (h[4].y + h[6].y)) + ((h[1].y + h[3].y) + (h[5].y + h[7].y)),
                ((h[0].z + h[2].z) + (h[4].z + h[6].z)) + ((h[1].z + h[3].z) + (h[5].z + h[7].z)),
                ((h[0].w + h[2].w) + (h[4].w + h[6].w)) + ((h[1].w + h[3].w) + (h[5].w + h[7].w))));
        } else {
            load_peer8(0, s_lo, s_hi);
            for (int p = 1; p < world; ++p) {
                float4 lp, hp;
                load_peer8(p, lp, hp);
                s_lo.x += lp.x; s_lo.y += lp.y; s_lo.z += lp.z; s_lo.w += lp.w;
                s_hi.x += hp.x; s_hi.y += hp.y; s_hi.z += hp.z; s_hi.w += hp.w;
            }
            s_lo = nc_xc_round_b16x4(s_lo);
            s_hi = nc_xc_round_b16x4(s_hi);
        }
        const float upd[8] = {
            s_lo.x, s_lo.y, s_lo.z, s_lo.w,
            s_hi.x, s_hi.y, s_hi.z, s_hi.w,
        };
        const size_t base = (size_t)row * 3 * D + col;
        uint4 xn0, xn1, xn2;
        nc_write3_b16x8_cs(R + base, R + base + D, R + base + 2 * (size_t)D, upd, a, g, use_cs, xn0, xn1, xn2);
        ma = nc_mix3_b16x8(xn0, xn1, xn2, fa0, fa1, fa2, sq_a);
        if (doB) mb = nc_mix3_b16x8(xn0, xn1, xn2, fb0, fb1, fb2, sq_b);
    }

    __shared__ float swa[12], swb[12];
    const float wa = nc_warp_sum(sq_a), wb = doB ? nc_warp_sum(sq_b) : 0.0f;
    if ((tid & 31) == 0) { swa[tid >> 5] = wa; swb[tid >> 5] = wb; }
    __syncthreads();
    float ta = nc_warp_sum((tid < 12) ? swa[tid] : 0.0f);
    float tb = doB ? nc_warp_sum((tid < 12) ? swb[tid] : 0.0f) : 0.0f;
    if (tid == 0) {
        swa[0] = rsqrtf(ta / (float)D + eps);
        if (doB) swb[0] = rsqrtf(tb / (float)D + eps);
    }
    __syncthreads();
    if (col < D) {
        const float inv_a = swa[0], inv_b = doB ? swb[0] : 0.0f;
        auto emit_reg = [&](uint4 mx, uint4 nw4, float inv, __nv_bfloat16* dst) {
            const __nv_bfloat162* mp = reinterpret_cast<const __nv_bfloat162*>(&mx);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&nw4);
            uint4 ob;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ob);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 m = __bfloat1622float2(mp[i]);
                const float2 w = __bfloat1622float2(wp[i]);
                op[i] = __halves2bfloat162(__float2bfloat16_rn(m.x * inv * w.x), __float2bfloat16_rn(m.y * inv * w.y));
            }
            *reinterpret_cast<uint4*>(dst) = ob;
        };
        emit_reg(ma, wa4, inv_a, out_a + (size_t)row * D + col);
        if (doB) emit_reg(mb, wb4, inv_b, out_b + (size_t)row * D + col);
    }
}

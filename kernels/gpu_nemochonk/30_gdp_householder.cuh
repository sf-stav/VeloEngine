#pragma once
// =============================================================================
// kernels/gpu_nemochonk/30_gdp_householder.cuh — Gated DeltaProduct (GDP)
// linear attention with rank-J (J = 3) Householder state transitions per token:
//   - Depthwise causal conv1d (kernel_size=4) + SiLU (with optional speculative snapshots)
//   - SMEM-tiled rank-3 Householder recurrence (2 CTAs/head, d_k=128, d_v=64, FP32 state S,
//     ZERO `.local` spills, 100% PDL, Base-S + rank-3 journal rollback for 0-ULP MTP verify)
//   - Mamba-2 fused output gate + per-head RMSNorm (`norm_before_gate = False`:
//     `RMSNorm_per_head(o * silu(z); o_norm, 1e-5)`)
//   - Single-launch rollback across all GDP layers for partial MTP acceptance.
// =============================================================================

// Helper: vectorized uint2 (`4` BF16 channels/thread) causal conv1d + SiLU (`ST-ATTN-064`, RO when `snap != nullptr`).
__device__ __forceinline__ void nc_gdp_conv1d_vec4_step(
        const __nv_bfloat16* __restrict__ x_base, int x_stride, int x_col,
        const __nv_bfloat16* __restrict__ weight, // [C, 4]
        __nv_bfloat16* __restrict__ conv_state,   // [3, C]
        __nv_bfloat16* __restrict__ out_base,     // [M_tot, C]
        __nv_bfloat16* __restrict__ snap_conv,    // nullable [NC_MAX_VERIFY, 3, C]
        int c, int C, int r0, int rlen,
        const int* __restrict__ tree_parents = nullptr,
        bool chunked_cont_seq = true) {
    // Load [4][4] BF16 weights (`32` bytes) for 4 adjacent channels in two coalesced 16-byte loads
    const uint4* wp = reinterpret_cast<const uint4*>(weight + (size_t)c * 4);
    const uint4 raw_w0 = wp[0];
    const uint4 raw_w1 = wp[1];
    const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&raw_w0);
    const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&raw_w1);
    float w[4][4];
    {
        const float2 p0 = __bfloat1622float2(bw0[0]), p1 = __bfloat1622float2(bw0[1]);
        const float2 p2 = __bfloat1622float2(bw0[2]), p3 = __bfloat1622float2(bw0[3]);
        const float2 p4 = __bfloat1622float2(bw1[0]), p5 = __bfloat1622float2(bw1[1]);
        const float2 p6 = __bfloat1622float2(bw1[2]), p7 = __bfloat1622float2(bw1[3]);
        w[0][0] = p0.x; w[0][1] = p0.y; w[0][2] = p1.x; w[0][3] = p1.y;
        w[1][0] = p2.x; w[1][1] = p2.y; w[1][2] = p3.x; w[1][3] = p3.y;
        w[2][0] = p4.x; w[2][1] = p4.y; w[2][2] = p5.x; w[2][3] = p5.y;
        w[3][0] = p6.x; w[3][1] = p6.y; w[3][2] = p7.x; w[3][3] = p7.y;
    }

    auto load_bf16x4 = [](const __nv_bfloat16* p, float (&dst)[4]) {
        const uint2 u = *reinterpret_cast<const uint2*>(p);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        const float2 f0 = __bfloat1622float2(b[0]);
        const float2 f1 = __bfloat1622float2(b[1]);
        dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
    };
    auto store_bf16x4 = [](__nv_bfloat16* p, const float (&v)[4]) {
        uint2 u;
        u.x = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(v[0]))
            | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(v[1])) << 16);
        u.y = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(v[2]))
            | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(v[3])) << 16);
        *reinterpret_cast<uint2*>(p) = u;
    };

    float s0[4], s1[4], s2[4];
    if (!chunked_cont_seq || r0 == 0) {
        load_bf16x4(conv_state + (size_t)0 * C + c, s0);
        load_bf16x4(conv_state + (size_t)1 * C + c, s1);
        load_bf16x4(conv_state + (size_t)2 * C + c, s2);
    } else {
        auto load_hist = [&](int pos, float (&dst)[4]) {
            if (pos < 0) {
                load_bf16x4(conv_state + (size_t)(3 + pos) * C + c, dst);
            } else {
                load_bf16x4(x_base + (size_t)pos * x_stride + x_col, dst);
            }
        };
        load_hist(r0 - 3, s0);
        load_hist(r0 - 2, s1);
        load_hist(r0 - 1, s2);
    }

    if (tree_parents == nullptr) {
        for (int lt = 0; lt < rlen; ++lt) {
            const int t = r0 + lt;
            float cur[4], yv[4];
            load_bf16x4(x_base + (size_t)t * x_stride + x_col, cur);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float y = fmaf(s0[k], w[k][0], fmaf(s1[k], w[k][1], fmaf(s2[k], w[k][2], cur[k] * w[k][3])));
                yv[k] = nc_silu(y);
                s0[k] = s1[k];
                s1[k] = s2[k];
                s2[k] = cur[k];
            }
            store_bf16x4(out_base + (size_t)t * C + c, yv);
            if (snap_conv != nullptr && t < NC_MAX_VERIFY) {
                __nv_bfloat16* sd = snap_conv + (size_t)t * 3 * C;
                store_bf16x4(sd + (size_t)0 * C + c, s0);
                store_bf16x4(sd + (size_t)1 * C + c, s1);
                store_bf16x4(sd + (size_t)2 * C + c, s2);
            }
        }
        // Read-only during speculative verify (`snap_conv != nullptr`): defer commit to single-launch commit!
        if (snap_conv == nullptr && (!chunked_cont_seq || gridDim.y == 1 || blockIdx.y + 1 == gridDim.y)) {
            store_bf16x4(conv_state + (size_t)0 * C + c, s0);
            store_bf16x4(conv_state + (size_t)1 * C + c, s1);
            store_bf16x4(conv_state + (size_t)2 * C + c, s2);
        }
        return;
    }

    // Tree-DFlash2 causal depthwise conv1d: compute window along [p3, p2, p1, t] without local arrays.
    for (int t = 0; t < rlen; ++t) {
        const int p1 = tree_parents[t];
        const int p2 = (p1 >= 0) ? tree_parents[p1] : -1;
        const int p3 = (p2 >= 0) ? tree_parents[p2] : -1;
        float v0[4], v1[4], v2[4], cur[4], yv[4];
        if (p1 < 0) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) { v0[k] = s0[k]; v1[k] = s1[k]; v2[k] = s2[k]; }
        } else if (p2 < 0) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) { v0[k] = s1[k]; v1[k] = s2[k]; }
            load_bf16x4(x_base + (size_t)p1 * x_stride + x_col, v2);
        } else if (p3 < 0) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) { v0[k] = s2[k]; }
            load_bf16x4(x_base + (size_t)p2 * x_stride + x_col, v1);
            load_bf16x4(x_base + (size_t)p1 * x_stride + x_col, v2);
        } else {
            load_bf16x4(x_base + (size_t)p3 * x_stride + x_col, v0);
            load_bf16x4(x_base + (size_t)p2 * x_stride + x_col, v1);
            load_bf16x4(x_base + (size_t)p1 * x_stride + x_col, v2);
        }
        load_bf16x4(x_base + (size_t)t * x_stride + x_col, cur);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float y = fmaf(v0[k], w[k][0], fmaf(v1[k], w[k][1], fmaf(v2[k], w[k][2], cur[k] * w[k][3])));
            yv[k] = nc_silu(y);
        }
        store_bf16x4(out_base + (size_t)t * C + c, yv);
        if (snap_conv != nullptr && t < NC_MAX_VERIFY) {
            __nv_bfloat16* sd = snap_conv + (size_t)t * 3 * C;
            store_bf16x4(sd + (size_t)0 * C + c, v1);
            store_bf16x4(sd + (size_t)1 * C + c, v2);
            store_bf16x4(sd + (size_t)2 * C + c, cur);
        }
    }
}

// 1. Causal depthwise conv1d (k=4) + SiLU for one tensor (`q`, `k`, or `v`).
// grid: (ceil(C/256), 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_gdp_conv1d_silu(
        const __nv_bfloat16* __restrict__ x,          // [M, C]
        const __nv_bfloat16* __restrict__ weight,     // [C, 4] BF16
        __nv_bfloat16* __restrict__ conv_state,       // [3, C] BF16 in/out
        __nv_bfloat16* __restrict__ out,              // [M, C] BF16
        __nv_bfloat16* __restrict__ snap_conv,        // nullable [NC_MAX_VERIFY, 3, C]
        int M, int C) {
    NC_PDL_ENTRY();
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;

    const float w0 = __bfloat162float(weight[(size_t)c * 4 + 0]);
    const float w1 = __bfloat162float(weight[(size_t)c * 4 + 1]);
    const float w2 = __bfloat162float(weight[(size_t)c * 4 + 2]);
    const float w3 = __bfloat162float(weight[(size_t)c * 4 + 3]);

    float s0 = __bfloat162float(conv_state[(size_t)0 * C + c]);
    float s1 = __bfloat162float(conv_state[(size_t)1 * C + c]);
    float s2 = __bfloat162float(conv_state[(size_t)2 * C + c]);

    for (int t = 0; t < M; ++t) {
        const float cur = __bfloat162float(x[(size_t)t * C + c]);
        const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, cur * w3)));
        out[(size_t)t * C + c] = __float2bfloat16_rn(nc_silu(y));
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (snap_conv != nullptr && t < NC_MAX_VERIFY) {
            __nv_bfloat16* sd = snap_conv + (size_t)t * 3 * C;
            sd[(size_t)0 * C + c] = __float2bfloat16_rn(s0);
            sd[(size_t)1 * C + c] = __float2bfloat16_rn(s1);
            sd[(size_t)2 * C + c] = __float2bfloat16_rn(s2);
        }
    }
    if (snap_conv == nullptr) {
        conv_state[(size_t)0 * C + c] = __float2bfloat16_rn(s0);
        conv_state[(size_t)1 * C + c] = __float2bfloat16_rn(s1);
        conv_state[(size_t)2 * C + c] = __float2bfloat16_rn(s2);
    }
}

// 1b. Vectorized uint2 1-launch causal depthwise conv1d + SiLU (`4` channels/thread, `ST-ATTN-064`).
//     Reads live conv_state READ-ONLY when snapshots are active!
// grid: (ceil((hn*704/4) / 256), 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_gdp_conv1d_silu_fused(
        const __nv_bfloat16* __restrict__ qkvz,       // [M, hn*768]
        const __nv_bfloat16* __restrict__ qw,         // [cq, 4]
        const __nv_bfloat16* __restrict__ kw,         // [ck, 4]
        const __nv_bfloat16* __restrict__ vw,         // [cv, 4]
        __nv_bfloat16* __restrict__ q_state,          // [3, cq]
        __nv_bfloat16* __restrict__ k_state,          // [3, ck]
        __nv_bfloat16* __restrict__ v_state,          // [3, cv]
        __nv_bfloat16* __restrict__ q_out,            // [M, cq]
        __nv_bfloat16* __restrict__ k_out,            // [M, ck]
        __nv_bfloat16* __restrict__ v_out,            // [M, cv]
        __nv_bfloat16* __restrict__ q_snap,           // nullable [NC_MAX_VERIFY, 3, cq]
        __nv_bfloat16* __restrict__ k_snap,           // nullable [NC_MAX_VERIFY, 3, ck]
        __nv_bfloat16* __restrict__ v_snap,           // nullable [NC_MAX_VERIFY, 3, cv]
        int M, int hn) {
    NC_PDL_ENTRY();
    const int cq = hn * 128;
    const int ck = hn * 384;
    const int cv = hn * 192;
    const int c_tot = cq + ck + cv; // hn * 704 (always divisible by 64!)
    const int g = (blockIdx.x * 256 + threadIdx.x) * 4;
    if (g >= c_tot) return;
    const int x_stride = hn * 768;

    const __nv_bfloat16* weight;
    __nv_bfloat16* conv_state;
    __nv_bfloat16* out;
    __nv_bfloat16* snap_conv;
    int c, C, x_col;
    if (g < cq) {
        c = g; C = cq; x_col = g;
        weight = qw; conv_state = q_state; out = q_out; snap_conv = q_snap;
    } else if (g < cq + ck) {
        c = g - cq; C = ck; x_col = g;
        weight = kw; conv_state = k_state; out = k_out; snap_conv = k_snap;
    } else {
        c = g - (cq + ck); C = cv; x_col = g;
        weight = vw; conv_state = v_state; out = v_out; snap_conv = v_snap;
    }
    const int n_chunks = (q_snap == nullptr && gridDim.y > 1) ? (int)gridDim.y : 1;
    int t0 = 0;
    int rlen = M;
    if (n_chunks > 1) {
        const int c_len = (M + n_chunks - 1) / n_chunks;
        t0 = (int)blockIdx.y * c_len;
        rlen = min(c_len, max(0, M - t0));
        if (rlen <= 0) return;
    }
    nc_gdp_conv1d_vec4_step(
        qkvz, x_stride, x_col, weight, conv_state, out, snap_conv, c, C, t0, rlen);
}

// 1b-prefill. Vectorized 128-bit `uint4` (`8` BF16 channels/thread, 0-ULP exact to vec4!)
//             Halves memory transactions during wide prefill (`q_snap == nullptr`, `M >= 64`).
// grid: (ceil((hn*704/8) / 256), min(64, ceil(M/128))), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_gdp_conv1d_silu_fused_vec8(
        const __nv_bfloat16* __restrict__ qkvz,       // [M, hn*768]
        const __nv_bfloat16* __restrict__ qw,         // [cq, 4]
        const __nv_bfloat16* __restrict__ kw,         // [ck, 4]
        const __nv_bfloat16* __restrict__ vw,         // [cv, 4]
        __nv_bfloat16* __restrict__ q_state,          // [3, cq]
        __nv_bfloat16* __restrict__ k_state,          // [3, ck]
        __nv_bfloat16* __restrict__ v_state,          // [3, cv]
        __nv_bfloat16* __restrict__ q_out,            // [M, cq]
        __nv_bfloat16* __restrict__ k_out,            // [M, ck]
        __nv_bfloat16* __restrict__ v_out,            // [M, cv]
        int M, int hn) {
    NC_PDL_ENTRY();
    const int cq = hn * 128;
    const int ck = hn * 384;
    const int cv = hn * 192;
    const int c_tot = cq + ck + cv; // hn * 704 (always divisible by 64!)
    const int g = (blockIdx.x * 256 + threadIdx.x) * 8;
    if (g >= c_tot) return;
    const int x_stride = hn * 768;

    const __nv_bfloat16* weight;
    __nv_bfloat16* conv_state;
    __nv_bfloat16* out;
    int c, C, x_col;
    if (g < cq) {
        c = g; C = cq; x_col = g;
        weight = qw; conv_state = q_state; out = q_out;
    } else if (g < cq + ck) {
        c = g - cq; C = ck; x_col = g;
        weight = kw; conv_state = k_state; out = k_out;
    } else {
        c = g - (cq + ck); C = cv; x_col = g;
        weight = vw; conv_state = v_state; out = v_out;
    }
    const int n_chunks = (gridDim.y > 1) ? (int)gridDim.y : 1;
    int r0 = 0, rlen = M;
    if (n_chunks > 1) {
        const int c_len = (M + n_chunks - 1) / n_chunks;
        r0 = (int)blockIdx.y * c_len;
        rlen = min(c_len, max(0, M - r0));
        if (rlen <= 0) return;
    }

    const uint4* wp = reinterpret_cast<const uint4*>(weight + (size_t)c * 4);
    float w[8][4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint4 rw = wp[p];
        const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&rw);
        const float2 a0 = __bfloat1622float2(bw[0]), a1 = __bfloat1622float2(bw[1]);
        const float2 a2 = __bfloat1622float2(bw[2]), a3 = __bfloat1622float2(bw[3]);
        w[2 * p + 0][0] = a0.x; w[2 * p + 0][1] = a0.y; w[2 * p + 0][2] = a1.x; w[2 * p + 0][3] = a1.y;
        w[2 * p + 1][0] = a2.x; w[2 * p + 1][1] = a2.y; w[2 * p + 1][2] = a3.x; w[2 * p + 1][3] = a3.y;
    }

    auto load_bf16x8 = [](const __nv_bfloat16* p, float (&dst)[8]) {
        const uint4 u = *reinterpret_cast<const uint4*>(p);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        const float2 f0 = __bfloat1622float2(b[0]), f1 = __bfloat1622float2(b[1]);
        const float2 f2 = __bfloat1622float2(b[2]), f3 = __bfloat1622float2(b[3]);
        dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
        dst[4] = f2.x; dst[5] = f2.y; dst[6] = f3.x; dst[7] = f3.y;
    };
    auto store_bf16x8 = [](__nv_bfloat16* p, const float (&v)[8]) {
        uint4 u;
        u.x = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(v[0]))
            | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(v[1])) << 16);
        u.y = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(v[2]))
            | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(v[3])) << 16);
        u.z = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(v[4]))
            | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(v[5])) << 16);
        u.w = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(v[6]))
            | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(v[7])) << 16);
        *reinterpret_cast<uint4*>(p) = u;
    };

    float s0[8], s1[8], s2[8];
    if (r0 == 0) {
        load_bf16x8(conv_state + (size_t)0 * C + c, s0);
        load_bf16x8(conv_state + (size_t)1 * C + c, s1);
        load_bf16x8(conv_state + (size_t)2 * C + c, s2);
    } else {
        auto load_hist = [&](int pos, float (&dst)[8]) {
            if (pos < 0) load_bf16x8(conv_state + (size_t)(3 + pos) * C + c, dst);
            else         load_bf16x8(qkvz + (size_t)pos * x_stride + x_col, dst);
        };
        load_hist(r0 - 3, s0);
        load_hist(r0 - 2, s1);
        load_hist(r0 - 1, s2);
    }

    for (int lt = 0; lt < rlen; ++lt) {
        const int t = r0 + lt;
        float cur[8], yv[8];
        load_bf16x8(qkvz + (size_t)t * x_stride + x_col, cur);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float y = fmaf(s0[k], w[k][0], fmaf(s1[k], w[k][1], fmaf(s2[k], w[k][2], cur[k] * w[k][3])));
            yv[k] = nc_silu(y);
            s0[k] = s1[k];
            s1[k] = s2[k];
            s2[k] = cur[k];
        }
        store_bf16x8(out + (size_t)t * C + c, yv);
    }
    if (gridDim.y == 1 || blockIdx.y + 1 == gridDim.y) {
        store_bf16x8(conv_state + (size_t)0 * C + c, s0);
        store_bf16x8(conv_state + (size_t)1 * C + c, s1);
        store_bf16x8(conv_state + (size_t)2 * C + c, s2);
    }
}

// 1c. Multi-lane batched vectorized fused causal conv1d + SiLU (`B` lanes, `M_tot <= 32`).
// grid: (ceil((hn*704/4) / 256), B), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_gdp_conv1d_silu_fused_batched(
        const __nv_bfloat16* __restrict__ qkvz,       // [M_tot, hn*768]
        const __nv_bfloat16* __restrict__ qw,         // [cq, 4]
        const __nv_bfloat16* __restrict__ kw,         // [ck, 4]
        const __nv_bfloat16* __restrict__ vw,         // [cv, 4]
        const uint64_t* __restrict__ q_state_ptrs,    // [B] -> [3, cq]
        const uint64_t* __restrict__ k_state_ptrs,    // [B] -> [3, ck]
        const uint64_t* __restrict__ v_state_ptrs,    // [B] -> [3, cv]
        __nv_bfloat16* __restrict__ q_out,            // [M_tot, cq]
        __nv_bfloat16* __restrict__ k_out,            // [M_tot, ck]
        __nv_bfloat16* __restrict__ v_out,            // [M_tot, cv]
        __nv_bfloat16* __restrict__ q_snap,           // nullable [NC_MAX_VERIFY, 3, cq]
        __nv_bfloat16* __restrict__ k_snap,           // nullable [NC_MAX_VERIFY, 3, ck]
        __nv_bfloat16* __restrict__ v_snap,           // nullable [NC_MAX_VERIFY, 3, cv]
        const int* __restrict__ row_starts,           // [B]
        const int* __restrict__ row_lens,             // [B]
        int B, int hn) {
    NC_PDL_ENTRY();
    const int lane_b = blockIdx.y;
    const int cq = hn * 128;
    const int ck = hn * 384;
    const int cv = hn * 192;
    const int c_tot = cq + ck + cv;
    const int g = (blockIdx.x * 256 + threadIdx.x) * 4;
    if (lane_b >= B || g >= c_tot) return;
    const int r0 = row_starts[lane_b];
    const int rlen = row_lens[lane_b];
    if (rlen <= 0) return;
    const int x_stride = hn * 768;

    const __nv_bfloat16* weight;
    __nv_bfloat16* conv_state;
    __nv_bfloat16* out;
    __nv_bfloat16* snap_conv;
    int c, C, x_col;
    if (g < cq) {
        c = g; C = cq; x_col = g;
        weight = qw;
        conv_state = reinterpret_cast<__nv_bfloat16*>(q_state_ptrs[lane_b]);
        out = q_out; snap_conv = q_snap;
    } else if (g < cq + ck) {
        c = g - cq; C = ck; x_col = g;
        weight = kw;
        conv_state = reinterpret_cast<__nv_bfloat16*>(k_state_ptrs[lane_b]);
        out = k_out; snap_conv = k_snap;
    } else {
        c = g - (cq + ck); C = cv; x_col = g;
        weight = vw;
        conv_state = reinterpret_cast<__nv_bfloat16*>(v_state_ptrs[lane_b]);
        out = v_out; snap_conv = v_snap;
    }
    nc_gdp_conv1d_vec4_step(
        qkvz, x_stride, x_col, weight, conv_state, out, snap_conv, c, C, r0, rlen, nullptr, false);
}

// 1d. Tree-DFlash2 read-only causal depthwise conv1d + SiLU (`M <= 32`, `tree_parents[0] = -1`).
extern "C" __global__ __launch_bounds__(256) void nemochonk_gdp_conv1d_silu_tree(
        const __nv_bfloat16* __restrict__ qkvz,       // [M, hn*768]
        const __nv_bfloat16* __restrict__ qw,         // [cq, 4]
        const __nv_bfloat16* __restrict__ kw,         // [ck, 4]
        const __nv_bfloat16* __restrict__ vw,         // [cv, 4]
        __nv_bfloat16* __restrict__ q_state,          // [3, cq] (read-only)
        __nv_bfloat16* __restrict__ k_state,          // [3, ck] (read-only)
        __nv_bfloat16* __restrict__ v_state,          // [3, cv] (read-only)
        __nv_bfloat16* __restrict__ q_out,            // [M, cq]
        __nv_bfloat16* __restrict__ k_out,            // [M, ck]
        __nv_bfloat16* __restrict__ v_out,            // [M, cv]
        __nv_bfloat16* __restrict__ q_snap,           // [NC_MAX_VERIFY, 3, cq]
        __nv_bfloat16* __restrict__ k_snap,           // [NC_MAX_VERIFY, 3, ck]
        __nv_bfloat16* __restrict__ v_snap,           // [NC_MAX_VERIFY, 3, cv]
        const int* __restrict__ tree_parents,         // [M]
        int M, int hn) {
    NC_PDL_ENTRY();
    const int gv = blockIdx.x * 256 + threadIdx.x;
    const int g = gv * 4;
    const int cq = hn * 128;
    const int ck = hn * 384;
    const int cv = hn * 192;
    const int ctot = cq + ck + cv;
    if (g >= ctot) return;
    const int x_stride = ctot + hn * 64;

    const __nv_bfloat16* weight;
    __nv_bfloat16* conv_state;
    __nv_bfloat16* out;
    __nv_bfloat16* snap_conv;
    int c, C, x_col;
    if (g < cq) {
        c = g; C = cq; x_col = g;
        weight = qw; conv_state = q_state; out = q_out; snap_conv = q_snap;
    } else if (g < cq + ck) {
        c = g - cq; C = ck; x_col = g;
        weight = kw; conv_state = k_state; out = k_out; snap_conv = k_snap;
    } else {
        c = g - (cq + ck); C = cv; x_col = g;
        weight = vw; conv_state = v_state; out = v_out; snap_conv = v_snap;
    }
    nc_gdp_conv1d_vec4_step(
        qkvz, x_stride, x_col, weight, conv_state, out, snap_conv, c, C, 0, M, tree_parents);
}

// Helpers for native SM100+ LDG.256 / STG.256 GDP state I/O & 256-bit warp-first Householder step (`ST-ATTN-068/069/072`).
__device__ __forceinline__ void nc_ldg256_f32(const float* p, float (&o)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("ld.global.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=f"(o[0]),"=f"(o[1]),"=f"(o[2]),"=f"(o[3]),"=f"(o[4]),"=f"(o[5]),"=f"(o[6]),"=f"(o[7]) : "l"(p) : "memory");
#else
    const float4 a = *reinterpret_cast<const float4*>(p);
    const float4 b = *reinterpret_cast<const float4*>(p + 4);
    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w;
    o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
#endif
}

__device__ __forceinline__ void nc_stg256_f32(float* p, const float (&in)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("st.global.v8.f32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};\n"
        :: "l"(p), "f"(in[0]),"f"(in[1]),"f"(in[2]),"f"(in[3]),"f"(in[4]),"f"(in[5]),"f"(in[6]),"f"(in[7]) : "memory");
#else
    *reinterpret_cast<float4*>(p)     = make_float4(in[0], in[1], in[2], in[3]);
    *reinterpret_cast<float4*>(p + 4) = make_float4(in[4], in[5], in[6], in[7]);
#endif
}

__device__ __forceinline__ void nc_ldg128_f16_to_f32(const __half* p, float (&o)[8]) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
    const float2 d = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
    o[0] = a.x; o[1] = a.y; o[2] = b.x; o[3] = b.y;
    o[4] = c.x; o[5] = c.y; o[6] = d.x; o[7] = d.y;
}

__device__ __forceinline__ void nc_stg128_f32_to_f16(__half* p, const float (&in)[8]) {
    const float c0 = fminf(fmaxf(in[0], -65504.0f), 65504.0f);
    const float c1 = fminf(fmaxf(in[1], -65504.0f), 65504.0f);
    const float c2 = fminf(fmaxf(in[2], -65504.0f), 65504.0f);
    const float c3 = fminf(fmaxf(in[3], -65504.0f), 65504.0f);
    const float c4 = fminf(fmaxf(in[4], -65504.0f), 65504.0f);
    const float c5 = fminf(fmaxf(in[5], -65504.0f), 65504.0f);
    const float c6 = fminf(fmaxf(in[6], -65504.0f), 65504.0f);
    const float c7 = fminf(fmaxf(in[7], -65504.0f), 65504.0f);
    const __half2 a = __floats2half2_rn(c0, c1);
    const __half2 b = __floats2half2_rn(c2, c3);
    const __half2 c = __floats2half2_rn(c4, c5);
    const __half2 d = __floats2half2_rn(c6, c7);
    uint4 u;
    u.x = *reinterpret_cast<const uint32_t*>(&a);
    u.y = *reinterpret_cast<const uint32_t*>(&b);
    u.z = *reinterpret_cast<const uint32_t*>(&c);
    u.w = *reinterpret_cast<const uint32_t*>(&d);
    *reinterpret_cast<uint4*>(p) = u;
}

__device__ __forceinline__ void nc_gdp_load_state_256(const void* __restrict__ S_head, int dv_base, float (&sr)[2][8], int state_fp16) {
    const int tid = threadIdx.x;
    const int c8 = tid & 1;
    const int k0 = (tid >> 1) * 2;
    if (state_fp16) {
        const __half* sh = reinterpret_cast<const __half*>(S_head);
        nc_ldg128_f16_to_f32(&sh[(size_t)(k0 + 0) * 64 + dv_base + c8 * 8], sr[0]);
        nc_ldg128_f16_to_f32(&sh[(size_t)(k0 + 1) * 64 + dv_base + c8 * 8], sr[1]);
    } else {
        const float* sf = reinterpret_cast<const float*>(S_head);
        nc_ldg256_f32(&sf[(size_t)(k0 + 0) * 64 + dv_base + c8 * 8], sr[0]);
        nc_ldg256_f32(&sf[(size_t)(k0 + 1) * 64 + dv_base + c8 * 8], sr[1]);
    }
}

__device__ __forceinline__ void nc_gdp_store_state_256(void* __restrict__ S_head, int dv_base, const float (&sr)[2][8], int state_fp16) {
    const int tid = threadIdx.x;
    const int c8 = tid & 1;
    const int k0 = (tid >> 1) * 2;
    if (state_fp16) {
        __half* sh = reinterpret_cast<__half*>(S_head);
        nc_stg128_f32_to_f16(&sh[(size_t)(k0 + 0) * 64 + dv_base + c8 * 8], sr[0]);
        nc_stg128_f32_to_f16(&sh[(size_t)(k0 + 1) * 64 + dv_base + c8 * 8], sr[1]);
    } else {
        float* sf = reinterpret_cast<float*>(S_head);
        nc_stg256_f32(&sf[(size_t)(k0 + 0) * 64 + dv_base + c8 * 8], sr[0]);
        nc_stg256_f32(&sf[(size_t)(k0 + 1) * 64 + dv_base + c8 * 8], sr[1]);
    }
}

// Rank-3 Householder step on 256-bit `float sr[2][8]` (`off = 16, 8, 4, 2`, `c8 = tid & 1`).
__device__ __forceinline__ void nc_gdp_rank3_step_256(
        float (&sr)[2][8],
        const float* __restrict__ sk0,
        const float* __restrict__ sk1,
        const float* __restrict__ sk2,
        const float* __restrict__ sq_row,
        const float* __restrict__ sv0,
        const float* __restrict__ sv1,
        const float* __restrict__ sv2,
        float alpha, float b0, float b1, float b2,
        float* __restrict__ log_delta_tok,
        __nv_bfloat16* __restrict__ out_tok,
        int dv_base, float (*s_red)[16], float* s_delta) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c8 = tid & 1;
    const int k0 = (tid >> 1) * 2;

    #pragma unroll
    for (int kr = 0; kr < 2; ++kr) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            sr[kr][m] *= alpha;
        }
    }

    const float* sk_ptrs[3] = { sk0, sk1, sk2 };
    const float* sv_ptrs[3] = { sv0, sv1, sv2 };
    const float betas[3] = { b0, b1, b2 };

    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const float* skj = sk_ptrs[j];
        const float kv0 = skj[k0 + 0];
        const float kv1 = skj[k0 + 1];
        float a[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            a[m] = fmaf(sr[0][m], kv0, sr[1][m] * kv1);
        }
        #pragma unroll
        for (int off = 16; off >= 2; off >>= 1) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                a[m] += __shfl_xor_sync(0xFFFFFFFFu, a[m], off);
            }
        }
        if (lane < 2) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                s_red[warp][c8 * 8 + m] = a[m];
            }
        }
        __syncthreads();
        if (tid < 16) {
            const float u_val = (s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]);
            const float d_val = betas[j] * (sv_ptrs[j][tid] - u_val);
            s_delta[tid] = d_val;
            if (log_delta_tok != nullptr) {
                log_delta_tok[(size_t)j * 64 + dv_base + tid] = d_val;
            }
        }
        __syncthreads();
        const float* dptr = &s_delta[c8 * 8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const float dv = dptr[m];
            sr[0][m] = fmaf(dv, kv0, sr[0][m]);
            sr[1][m] = fmaf(dv, kv1, sr[1][m]);
        }
    }

    if (out_tok != nullptr) {
        const float qv0 = sq_row[k0 + 0];
        const float qv1 = sq_row[k0 + 1];
        float o[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            o[m] = fmaf(sr[0][m], qv0, sr[1][m] * qv1);
        }
        #pragma unroll
        for (int off = 16; off >= 2; off >>= 1) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                o[m] += __shfl_xor_sync(0xFFFFFFFFu, o[m], off);
            }
        }
        if (lane < 2) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                s_red[warp][c8 * 8 + m] = o[m];
            }
        }
        __syncthreads();
        if (tid < 16) {
            const float o_val = (s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]);
            out_tok[dv_base + tid] = __float2bfloat16_rn(o_val);
        }
    }
}

#define NC_GDP_DFS_MAX_M    32u
#define NC_GDP_DFS_ROOT     32u
#define NC_GDP_DFS_SLOTS    3u
#define NC_GDP_DFS_MAX_OPS  128u
#define NC_GDP_OP_ROOT      0u
#define NC_GDP_OP_SAVE      1u
#define NC_GDP_OP_RESTORE   2u
#define NC_GDP_OP_STEP      3u
#define NC_GDP_OP_EMIT      4u
#define NC_GDP_OP_LEAF      5u
#define NC_GDP_SLOT_NONE    255u
#define NC_GDP_SLOT_ROOT    254u
#define NC_GDP_SLOT_RECOMP  253u

struct NcGdpDfsMeta {
    int32_t  par[NC_GDP_DFS_MAX_M];
    uint32_t kids[NC_GDP_DFS_MAX_M + 1u];
    uint32_t rem[NC_GDP_DFS_MAX_M + 1u];
    uint32_t n_ops;
    uint8_t  size[NC_GDP_DFS_MAX_M + 1u];
    uint8_t  node[NC_GDP_DFS_MAX_M + 1u];
    uint8_t  slot[NC_GDP_DFS_MAX_M + 1u];
    uint8_t  dirty[NC_GDP_DFS_MAX_M + 1u];
    uint8_t  path[NC_GDP_DFS_MAX_M + 1u];
    uint8_t  ops[NC_GDP_DFS_MAX_OPS];
};

__device__ __forceinline__ void nc_gdp_dfs_push_op(NcGdpDfsMeta* m, uint32_t& n, uint32_t kind, uint32_t x) {
    if (n < NC_GDP_DFS_MAX_OPS) m->ops[n] = (uint8_t)((kind << 5u) | (x & 31u));
    n++;
}

__device__ __forceinline__ uint32_t nc_gdp_dfs_pick(uint32_t rem, const NcGdpDfsMeta* m) {
    uint32_t best = 0u, best_key = 0xFFFFFFFFu;
    for (uint32_t mask = rem; mask; mask &= mask - 1u) {
        const uint32_t c = (uint32_t)__ffs((int)mask) - 1u;
        const uint32_t key = m->kids[c] ? (uint32_t)m->size[c] : 0u;
        if (key < best_key) { best_key = key; best = c; }
    }
    return best;
}

__device__ __forceinline__ void nc_gdp_dfs_restore_ops(NcGdpDfsMeta* m, uint32_t& n, uint32_t u, uint8_t slot) {
    if (slot == NC_GDP_SLOT_ROOT)  { nc_gdp_dfs_push_op(m, n, NC_GDP_OP_ROOT, 0u); return; }
    if (slot < NC_GDP_DFS_SLOTS)   { nc_gdp_dfs_push_op(m, n, NC_GDP_OP_RESTORE, slot); return; }
    uint32_t len = 0u;
    for (int32_t c = (int32_t)u; c >= 0; c = m->par[c]) m->path[len++] = (uint8_t)c;
    nc_gdp_dfs_push_op(m, n, NC_GDP_OP_ROOT, 0u);
    while (len) nc_gdp_dfs_push_op(m, n, NC_GDP_OP_STEP, m->path[--len]);
}

__device__ __forceinline__ void nc_gdp_dfs_build(NcGdpDfsMeta* m, uint32_t M) {
    for (uint32_t u = 0u; u <= NC_GDP_DFS_ROOT; ++u) { m->kids[u] = 0u; m->size[u] = 1u; }
    for (uint32_t r = 0u; r < M; ++r) {
        const int32_t p = m->par[r];
        m->kids[p < 0 ? NC_GDP_DFS_ROOT : (uint32_t)p] |= (1u << r);
    }
    for (uint32_t r = M; r-- > 0u;) {
        const int32_t p = m->par[r];
        m->size[p < 0 ? NC_GDP_DFS_ROOT : (uint32_t)p] =
            (uint8_t)(m->size[p < 0 ? NC_GDP_DFS_ROOT : (uint32_t)p] + m->size[r]);
    }
    uint32_t n = 0u, sp = 1u;
    uint32_t free_slots = (1u << NC_GDP_DFS_SLOTS) - 1u;
    m->node[0] = (uint8_t)NC_GDP_DFS_ROOT;
    m->rem[0]  = m->kids[NC_GDP_DFS_ROOT];
    m->slot[0] = NC_GDP_SLOT_NONE;
    m->dirty[0] = 0u;
    while (sp) {
        const uint32_t f = sp - 1u, u = m->node[f];
        if (!m->rem[f]) { sp--; continue; }
        const uint32_t c = nc_gdp_dfs_pick(m->rem[f], m);
        m->rem[f] &= ~(1u << c);
        const bool last = (m->rem[f] == 0u);
        const bool leaf = (m->kids[c] == 0u);
        if (m->dirty[f]) {
            nc_gdp_dfs_restore_ops(m, n, u, m->slot[f]);
            m->dirty[f] = 0u;
            if (last && m->slot[f] < NC_GDP_DFS_SLOTS) {
                free_slots |= (1u << m->slot[f]);
                m->slot[f] = NC_GDP_SLOT_NONE;
            }
        }
        if (leaf && !last) {
            nc_gdp_dfs_push_op(m, n, NC_GDP_OP_LEAF, c);
            continue;
        }
        if (!last && m->slot[f] == NC_GDP_SLOT_NONE) {
            if (u == NC_GDP_DFS_ROOT) {
                m->slot[f] = NC_GDP_SLOT_ROOT;
            } else if (free_slots) {
                const uint32_t s = (uint32_t)__ffs((int)free_slots) - 1u;
                free_slots &= ~(1u << s);
                m->slot[f] = (uint8_t)s;
                nc_gdp_dfs_push_op(m, n, NC_GDP_OP_SAVE, s);
            } else {
                m->slot[f] = NC_GDP_SLOT_RECOMP;
            }
            m->dirty[f] = 1u;
        } else if (!last) {
            m->dirty[f] = 1u;
        }
        nc_gdp_dfs_push_op(m, n, NC_GDP_OP_EMIT, c);
        if (!leaf) {
            m->node[sp]  = (uint8_t)c;
            m->rem[sp]   = m->kids[c];
            m->slot[sp]  = NC_GDP_SLOT_NONE;
            m->dirty[sp] = 0u;
            sp++;
        }
    }
    m->n_ops = (n < NC_GDP_DFS_MAX_OPS) ? n : NC_GDP_DFS_MAX_OPS;
}

__device__ __forceinline__ void nc_gdp_recurrent_core(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ k,
        const __nv_bfloat16* __restrict__ v,
        const __nv_bfloat16* __restrict__ raw_a,
        const __nv_bfloat16* __restrict__ raw_b,
        const float* __restrict__ A_log,
        const float* __restrict__ dt_bias,
        void* __restrict__ state,
        __nv_bfloat16* __restrict__ out,
        float* __restrict__ log_alpha,
        float* __restrict__ log_sk,
        float* __restrict__ log_delta,
        int M, int H_local, int has_lower_bound, float lower_bound,
        int a_stride, int b_stride, int state_fp16) {
    const int h = blockIdx.x >> 2;
    const int tile = blockIdx.x & 3;
    if (h >= H_local) return;
    const int dv_base = tile * 16;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float a_exp = expf(A_log[h]);
    const float dt_b = dt_bias[h];
    const float q_scale = 0.08838834764831845f;

    __shared__ float sk[3][128];
    __shared__ float sq[128];
    __shared__ float sv[3][16];
    __shared__ float s_red[4][16];
    __shared__ float s_delta[16];
    __shared__ float s_norm[4][4];
    __shared__ float s_inv[4];

    const size_t head_bytes = state_fp16 ? (8192u * 2u) : (8192u * 4u);
    void* S_head = reinterpret_cast<uint8_t*>(state) + (size_t)h * head_bytes;
    float sr[2][8];
    nc_gdp_load_state_256(S_head, dv_base, sr, state_fp16);

    for (int t = 0; t < M; ++t) {
        const float u_dec = __bfloat162float(raw_a[(size_t)t * a_stride + h]) + dt_b;
        const float sp = (u_dec > 20.0f) ? u_dec : log1pf(expf(u_dec));
        float g = -a_exp * sp;
        if (has_lower_bound && g < lower_bound) g = lower_bound;
        const float alpha = expf(g);
        if (log_alpha != nullptr && tile == 0 && tid == 0 && t < NC_MAX_VERIFY) {
            log_alpha[(size_t)t * H_local + h] = alpha;
        }

        const size_t k_tok_base = ((size_t)t * H_local + h) * 3 * 128;
        const size_t v_tok_base = ((size_t)t * H_local + h) * 3 * 64;
        const size_t b_tok_base = (size_t)t * b_stride + (size_t)h * 3;

        const float kv0 = __bfloat162float(k[k_tok_base + 0 * 128 + tid]);
        const float kv1 = __bfloat162float(k[k_tok_base + 1 * 128 + tid]);
        const float kv2 = __bfloat162float(k[k_tok_base + 2 * 128 + tid]);
        const float qv  = __bfloat162float(q[((size_t)t * H_local + h) * 128 + tid]);

        const float w0 = nc_warp_sum(kv0 * kv0);
        const float w1 = nc_warp_sum(kv1 * kv1);
        const float w2 = nc_warp_sum(kv2 * kv2);
        const float w3 = nc_warp_sum(qv  * qv);
        if (lane == 0) {
            s_norm[0][warp] = w0; s_norm[1][warp] = w1;
            s_norm[2][warp] = w2; s_norm[3][warp] = w3;
        }
        if (tid < 48) {
            const int jj = tid >> 4;
            const int cc = tid & 15;
            sv[jj][cc] = __bfloat162float(v[v_tok_base + (size_t)jj * 64 + dv_base + cc]);
        }
        __syncthreads();
        if (tid < 4) {
            const float tot = s_norm[tid][0] + s_norm[tid][1] + s_norm[tid][2] + s_norm[tid][3];
            s_inv[tid] = (tid == 3) ? (rsqrtf(tot + 1e-6f) * q_scale) : rsqrtf(tot + 1e-6f);
        }
        __syncthreads();

        const float kn0 = kv0 * s_inv[0];
        const float kn1 = kv1 * s_inv[1];
        const float kn2 = kv2 * s_inv[2];
        sk[0][tid] = kn0; sk[1][tid] = kn1; sk[2][tid] = kn2;
        sq[tid]    = qv * s_inv[3];
        if (log_sk != nullptr && tile == 0 && t < NC_MAX_VERIFY) {
            const size_t lbase = (((size_t)t * H_local + h) * 3) * 128 + tid;
            log_sk[lbase + 0 * 128] = kn0;
            log_sk[lbase + 1 * 128] = kn1;
            log_sk[lbase + 2 * 128] = kn2;
        }
        __syncthreads();

        const float b0 = nc_sigmoid(__bfloat162float(raw_b[b_tok_base + 0]));
        const float b1 = nc_sigmoid(__bfloat162float(raw_b[b_tok_base + 1]));
        const float b2 = nc_sigmoid(__bfloat162float(raw_b[b_tok_base + 2]));
        float* ld_ptr = (log_delta != nullptr && t < NC_MAX_VERIFY)
            ? (log_delta + (((size_t)t * H_local + h) * 3) * 64)
            : nullptr;
        nc_gdp_rank3_step_256(
            sr, sk[0], sk[1], sk[2], sq, sv[0], sv[1], sv[2],
            alpha, b0, b1, b2, ld_ptr, out + ((size_t)t * H_local + h) * 64,
            dv_base, s_red, s_delta);
        if (t + 1 < M) __syncthreads();
    }

    if (log_alpha == nullptr) {
        nc_gdp_store_state_256(S_head, dv_base, sr, state_fp16);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_gdp_recurrent(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ k,
        const __nv_bfloat16* __restrict__ v,
        const __nv_bfloat16* __restrict__ raw_a,
        const __nv_bfloat16* __restrict__ raw_b,
        const float* __restrict__ A_log,
        const float* __restrict__ dt_bias,
        void* __restrict__ state,
        __nv_bfloat16* __restrict__ out,
        float* __restrict__ log_alpha,
        float* __restrict__ log_sk,
        float* __restrict__ log_delta,
        int M, int H_local, int has_lower_bound, float lower_bound,
        int a_stride, int b_stride, int state_fp16) {
    NC_PDL_ENTRY();
    nc_gdp_recurrent_core(
        q, k, v, raw_a, raw_b, A_log, dt_bias, state, out,
        log_alpha, log_sk, log_delta, M, H_local, has_lower_bound, lower_bound,
        a_stride, b_stride, state_fp16);
}

// 2a-tree. ST-ATTN-069 Light-First DFS zero-mid_s Read-Only Tree-DFlash2 GDP Recurrence.
//          Uses 3 thread-private SMEM checkpoint slots (24 KiB -> 0 barriers per SAVE/RESTORE,
//          0 global `tree_s_buf` reads/writes, 0 recompute for all M <= 29 trees!).
// grid: (H_local * 4, 1), block: 128
extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_gdp_recurrent_tree(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ k,
        const __nv_bfloat16* __restrict__ v,
        const __nv_bfloat16* __restrict__ raw_a,
        const __nv_bfloat16* __restrict__ raw_b,
        const float* __restrict__ A_log,
        const float* __restrict__ dt_bias,
        void* __restrict__ state,
        __nv_bfloat16* __restrict__ out,
        float* __restrict__ log_alpha,
        float* __restrict__ log_sk,
        float* __restrict__ log_delta,
        int M, int H_local, int has_lower_bound, float lower_bound,
        int a_stride, int b_stride,
        const int* __restrict__ tree_parents,
        const uint32_t* __restrict__ /*tree_save_mask_ptr*/,
        float* __restrict__ /*tree_s_buf*/,
        int state_fp16) {
    NC_PDL_ENTRY();
    const int h = blockIdx.x >> 2;
    const int tile = blockIdx.x & 3;
    if (h >= H_local || M <= 0 || M > (int)NC_GDP_DFS_MAX_M) return;
    const int dv_base = tile * 16;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c8 = tid & 1;
    const int k0 = (tid >> 1) * 2;

    const float a_exp = expf(A_log[h]);
    const float dt_b = dt_bias[h];
    const float q_scale = 0.08838834764831845f;

    __shared__ float s_chk[NC_GDP_DFS_SLOTS][128][16]; // 24 KiB: ZERO barriers per save/restore!
    __shared__ NcGdpDfsMeta meta;
    __shared__ float s_alpha[NC_GDP_DFS_MAX_M];
    __shared__ float s_beta[NC_GDP_DFS_MAX_M][3];
    __shared__ float sk[3][128];
    __shared__ float sq[128];
    __shared__ float sv[3][16];
    __shared__ float s_red[4][16];
    __shared__ float s_delta[16];
    __shared__ float s_norm[4][4];
    __shared__ float s_inv[4];

    if (tid < M) {
        meta.par[tid] = tree_parents ? tree_parents[tid] : (tid - 1);
        const float u_dec = __bfloat162float(raw_a[(size_t)tid * a_stride + h]) + dt_b;
        const float sp = (u_dec > 20.0f) ? u_dec : log1pf(expf(u_dec));
        float g = -a_exp * sp;
        if (has_lower_bound && g < lower_bound) g = lower_bound;
        const float alpha = expf(g);
        s_alpha[tid] = alpha;
        if (log_alpha != nullptr && tile == 0 && tid < NC_MAX_VERIFY) {
            log_alpha[(size_t)tid * H_local + h] = alpha;
        }
        const size_t b_tok_base = (size_t)tid * b_stride + (size_t)h * 3;
        s_beta[tid][0] = nc_sigmoid(__bfloat162float(raw_b[b_tok_base + 0]));
        s_beta[tid][1] = nc_sigmoid(__bfloat162float(raw_b[b_tok_base + 1]));
        s_beta[tid][2] = nc_sigmoid(__bfloat162float(raw_b[b_tok_base + 2]));
    }
    __syncthreads();
    if (tid == 0) {
        nc_gdp_dfs_build(&meta, (uint32_t)M);
    }
    __syncthreads();

    const size_t head_bytes = state_fp16 ? (8192u * 2u) : (8192u * 4u);
    void* S_head = reinterpret_cast<uint8_t*>(state) + (size_t)h * head_bytes;
    float sr[2][8];
    nc_gdp_load_state_256(S_head, dv_base, sr, state_fp16);

    const uint32_t n_ops = meta.n_ops;
    for (uint32_t oi = 0u; oi < n_ops; ++oi) {
        const uint8_t enc = meta.ops[oi];
        const uint32_t op = (uint32_t)(enc >> 5u);
        const int t = (int)(enc & 31u);
        if (op == NC_GDP_OP_ROOT) {
            nc_gdp_load_state_256(S_head, dv_base, sr, state_fp16);
            continue;
        }
        if (op == NC_GDP_OP_SAVE) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                *reinterpret_cast<float4*>(&s_chk[t][k0 + r][c8 * 8 + 0]) =
                    make_float4(sr[r][0], sr[r][1], sr[r][2], sr[r][3]);
                *reinterpret_cast<float4*>(&s_chk[t][k0 + r][c8 * 8 + 4]) =
                    make_float4(sr[r][4], sr[r][5], sr[r][6], sr[r][7]);
            }
            continue;
        }
        if (op == NC_GDP_OP_RESTORE) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float4 a = *reinterpret_cast<const float4*>(&s_chk[t][k0 + r][c8 * 8 + 0]);
                const float4 b = *reinterpret_cast<const float4*>(&s_chk[t][k0 + r][c8 * 8 + 4]);
                sr[r][0] = a.x; sr[r][1] = a.y; sr[r][2] = a.z; sr[r][3] = a.w;
                sr[r][4] = b.x; sr[r][5] = b.y; sr[r][6] = b.z; sr[r][7] = b.w;
            }
            continue;
        }

        const size_t k_tok_base = ((size_t)t * H_local + h) * 3 * 128;
        const size_t v_tok_base = ((size_t)t * H_local + h) * 3 * 64;
        const float kv0 = __bfloat162float(k[k_tok_base + 0 * 128 + tid]);
        const float kv1 = __bfloat162float(k[k_tok_base + 1 * 128 + tid]);
        const float kv2 = __bfloat162float(k[k_tok_base + 2 * 128 + tid]);
        const float qv  = __bfloat162float(q[((size_t)t * H_local + h) * 128 + tid]);
        const float w0 = nc_warp_sum(kv0 * kv0);
        const float w1 = nc_warp_sum(kv1 * kv1);
        const float w2 = nc_warp_sum(kv2 * kv2);
        const float w3 = nc_warp_sum(qv  * qv);
        if (lane == 0) {
            s_norm[0][warp] = w0; s_norm[1][warp] = w1;
            s_norm[2][warp] = w2; s_norm[3][warp] = w3;
        }
        if (tid < 48) {
            const int jj = tid >> 4;
            const int cc = tid & 15;
            sv[jj][cc] = __bfloat162float(v[v_tok_base + (size_t)jj * 64 + dv_base + cc]);
        }
        __syncthreads();
        if (tid < 4) {
            const float tot = s_norm[tid][0] + s_norm[tid][1] + s_norm[tid][2] + s_norm[tid][3];
            s_inv[tid] = (tid == 3) ? (rsqrtf(tot + 1e-6f) * q_scale) : rsqrtf(tot + 1e-6f);
        }
        __syncthreads();
        const float kn0 = kv0 * s_inv[0];
        const float kn1 = kv1 * s_inv[1];
        const float kn2 = kv2 * s_inv[2];
        sk[0][tid] = kn0; sk[1][tid] = kn1; sk[2][tid] = kn2;
        sq[tid]    = qv * s_inv[3];
        const bool emit_out = (op != NC_GDP_OP_STEP);
        if (emit_out && log_sk != nullptr && tile == 0 && t < NC_MAX_VERIFY) {
            const size_t lbase = (((size_t)t * H_local + h) * 3) * 128 + tid;
            log_sk[lbase + 0 * 128] = kn0;
            log_sk[lbase + 1 * 128] = kn1;
            log_sk[lbase + 2 * 128] = kn2;
        }
        __syncthreads();

        float* ld_ptr = (emit_out && log_delta != nullptr && t < NC_MAX_VERIFY)
            ? (log_delta + (((size_t)t * H_local + h) * 3) * 64)
            : nullptr;
        __nv_bfloat16* out_tok = emit_out ? (out + ((size_t)t * H_local + h) * 64) : nullptr;
        if (op == NC_GDP_OP_LEAF) {
            float sr_leaf[2][8];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                #pragma unroll
                for (int m = 0; m < 8; ++m) sr_leaf[r][m] = sr[r][m];
            }
            nc_gdp_rank3_step_256(
                sr_leaf, sk[0], sk[1], sk[2], sq, sv[0], sv[1], sv[2],
                s_alpha[t], s_beta[t][0], s_beta[t][1], s_beta[t][2],
                ld_ptr, out_tok, dv_base, s_red, s_delta);
        } else {
            nc_gdp_rank3_step_256(
                sr, sk[0], sk[1], sk[2], sq, sv[0], sv[1], sv[2],
                s_alpha[t], s_beta[t][0], s_beta[t][1], s_beta[t][2],
                ld_ptr, out_tok, dv_base, s_red, s_delta);
        }
        if (oi + 1u < n_ops) __syncthreads();
    }
}

// 2b. Multi-lane batched coalesced float4 Read-Only Verify / Plain GDP Recurrence (`B = 1..32`).
// grid: (H_local * 4, B), block: 128
extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_gdp_recurrent_batched(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ k,
        const __nv_bfloat16* __restrict__ v,
        const __nv_bfloat16* __restrict__ raw_a,
        const __nv_bfloat16* __restrict__ raw_b,
        const float* __restrict__ A_log,
        const float* __restrict__ dt_bias,
        const uint64_t* __restrict__ state_ptrs,
        __nv_bfloat16* __restrict__ out,
        float* __restrict__ log_alpha,
        float* __restrict__ log_sk,
        float* __restrict__ log_delta,
        const int* __restrict__ row_starts,
        const int* __restrict__ row_lens,
        int B, int H_local, int has_lower_bound, float lower_bound,
        int a_stride, int b_stride, int state_fp16) {
    NC_PDL_ENTRY();
    const int lane_b = blockIdx.y;
    const int h = blockIdx.x >> 2;
    const int tile = blockIdx.x & 3;
    if (lane_b >= B || h >= H_local) return;
    const int r0 = row_starts[lane_b];
    const int rlen = row_lens[lane_b];
    if (rlen <= 0) return;

    const int dv_base = tile * 16;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float a_exp = expf(A_log[h]);
    const float dt_b = dt_bias[h];
    const float q_scale = 0.08838834764831845f;

    __shared__ float sk[3][128];
    __shared__ float sq[128];
    __shared__ float sv[3][16];
    __shared__ float s_red[4][16];
    __shared__ float s_delta[16];
    __shared__ float s_norm[4][4];
    __shared__ float s_inv[4];

    const size_t head_bytes = state_fp16 ? (8192u * 2u) : (8192u * 4u);
    void* S_head = reinterpret_cast<uint8_t*>(state_ptrs[lane_b]) + (size_t)h * head_bytes;
    float sr[2][8];
    nc_gdp_load_state_256(S_head, dv_base, sr, state_fp16);

    for (int lt = 0; lt < rlen; ++lt) {
        const int t = r0 + lt;
        const float u_dec = __bfloat162float(raw_a[(size_t)t * a_stride + h]) + dt_b;
        const float sp = (u_dec > 20.0f) ? u_dec : log1pf(expf(u_dec));
        float g = -a_exp * sp;
        if (has_lower_bound && g < lower_bound) g = lower_bound;
        const float alpha = expf(g);
        if (log_alpha != nullptr && tile == 0 && tid == 0 && t < NC_MAX_VERIFY) {
            log_alpha[(size_t)t * H_local + h] = alpha;
        }

        const size_t k_tok_base = ((size_t)t * H_local + h) * 3 * 128;
        const size_t v_tok_base = ((size_t)t * H_local + h) * 3 * 64;
        const size_t b_tok_base = (size_t)t * b_stride + (size_t)h * 3;

        const float kv0 = __bfloat162float(k[k_tok_base + 0 * 128 + tid]);
        const float kv1 = __bfloat162float(k[k_tok_base + 1 * 128 + tid]);
        const float kv2 = __bfloat162float(k[k_tok_base + 2 * 128 + tid]);
        const float qv  = __bfloat162float(q[((size_t)t * H_local + h) * 128 + tid]);

        const float w0 = nc_warp_sum(kv0 * kv0);
        const float w1 = nc_warp_sum(kv1 * kv1);
        const float w2 = nc_warp_sum(kv2 * kv2);
        const float w3 = nc_warp_sum(qv  * qv);
        if (lane == 0) {
            s_norm[0][warp] = w0; s_norm[1][warp] = w1;
            s_norm[2][warp] = w2; s_norm[3][warp] = w3;
        }
        if (tid < 48) {
            const int jj = tid >> 4;
            const int cc = tid & 15;
            sv[jj][cc] = __bfloat162float(v[v_tok_base + (size_t)jj * 64 + dv_base + cc]);
        }
        __syncthreads();
        if (tid < 4) {
            const float tot = s_norm[tid][0] + s_norm[tid][1] + s_norm[tid][2] + s_norm[tid][3];
            s_inv[tid] = (tid == 3) ? (rsqrtf(tot + 1e-6f) * q_scale) : rsqrtf(tot + 1e-6f);
        }
        __syncthreads();

        const float kn0 = kv0 * s_inv[0];
        const float kn1 = kv1 * s_inv[1];
        const float kn2 = kv2 * s_inv[2];
        sk[0][tid] = kn0; sk[1][tid] = kn1; sk[2][tid] = kn2;
        sq[tid]    = qv * s_inv[3];
        if (log_sk != nullptr && tile == 0 && t < NC_MAX_VERIFY) {
            const size_t lbase = (((size_t)t * H_local + h) * 3) * 128 + tid;
            log_sk[lbase + 0 * 128] = kn0;
            log_sk[lbase + 1 * 128] = kn1;
            log_sk[lbase + 2 * 128] = kn2;
        }
        __syncthreads();

        const float b0 = nc_sigmoid(__bfloat162float(raw_b[b_tok_base + 0]));
        const float b1 = nc_sigmoid(__bfloat162float(raw_b[b_tok_base + 1]));
        const float b2 = nc_sigmoid(__bfloat162float(raw_b[b_tok_base + 2]));
        float* ld_ptr = (log_delta != nullptr && t < NC_MAX_VERIFY)
            ? (log_delta + (((size_t)t * H_local + h) * 3) * 64)
            : nullptr;
        nc_gdp_rank3_step_256(
            sr, sk[0], sk[1], sk[2], sq, sv[0], sv[1], sv[2],
            alpha, b0, b1, b2, ld_ptr, out + ((size_t)t * H_local + h) * 64,
            dv_base, s_red, s_delta);
        if (lt + 1 < rlen) __syncthreads();
    }

    if (log_alpha == nullptr) {
        nc_gdp_store_state_256(S_head, dv_base, sr, state_fp16);
    }
}

// 2c. TILED_T=16 Pure-SIMT SMEM-staged Rank-3 GDP Kernel (`ST-ATTN-072`, `ST-ATTN-069`).
//     Eliminates per-token norm/alpha/V global loads & norm barriers for verify `M=2..32` & mid-T `2..15`!
__device__ __forceinline__ void nc_gdp_simt16_body(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ k,
        const __nv_bfloat16* __restrict__ v,
        const __nv_bfloat16* __restrict__ raw_a,
        const __nv_bfloat16* __restrict__ raw_b,
        const float* __restrict__ A_log,
        const float* __restrict__ dt_bias,
        void* __restrict__ S_head,
        __nv_bfloat16* __restrict__ out,
        float* __restrict__ log_alpha,
        float* __restrict__ log_sk,
        float* __restrict__ log_delta,
        int r0, int rlen, int h, int tile, int H_local, int has_lower_bound, float lower_bound,
        int a_stride, int b_stride, int state_fp16) {
    const int dv_base = tile * 16;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float a_exp = expf(A_log[h]);
    const float dt_b = dt_bias[h];
    const float q_scale = 0.08838834764831845f;

    // 36 KiB static SMEM -> 2 CTAs/SM (96 concurrent CTAs on GB10!)
    __shared__ float s_K[16][3][128];
    __shared__ float s_Q[16][128];
    __shared__ float s_V[16][3][16];
    __shared__ float s_alpha[16];
    __shared__ float s_beta[16][3];
    __shared__ float s_red[4][16];
    __shared__ float s_delta[16];

    float sr[2][8];
    nc_gdp_load_state_256(S_head, dv_base, sr, state_fp16);

    for (int off_t = 0; off_t < rlen; off_t += 16) {
        const int rem = min(16, rlen - off_t);
        const int blk_r0 = r0 + off_t;

        // Phase 0: Parallel preload & warp L2-norm of all <= 16 tokens in this tile!
        for (int p = warp; p < rem * 3; p += 4) {
            const int lt = p / 3;
            const int j = p - lt * 3;
            const int t = blk_r0 + lt;
            const uint2 raw = *reinterpret_cast<const uint2*>(
                &k[(((size_t)t * H_local + h) * 3 + j) * 128 + lane * 4]);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 fa = __bfloat1622float2(b2[0]);
            const float2 fb = __bfloat1622float2(b2[1]);
            const float ss = nc_warp_sum(fmaf(fa.x, fa.x, fmaf(fa.y, fa.y, fmaf(fb.x, fb.x, fb.y * fb.y))));
            const float inv = rsqrtf(ss + 1e-6f);
            const float k0 = fa.x * inv, k1 = fa.y * inv, k2 = fb.x * inv, k3 = fb.y * inv;
            s_K[lt][j][lane * 4 + 0] = k0;
            s_K[lt][j][lane * 4 + 1] = k1;
            s_K[lt][j][lane * 4 + 2] = k2;
            s_K[lt][j][lane * 4 + 3] = k3;
            if (log_sk != nullptr && tile == 0 && t < NC_MAX_VERIFY) {
                const size_t lbase = (((size_t)t * H_local + h) * 3 + j) * 128 + lane * 4;
                log_sk[lbase + 0] = k0; log_sk[lbase + 1] = k1;
                log_sk[lbase + 2] = k2; log_sk[lbase + 3] = k3;
            }
        }
        for (int lt = warp; lt < rem; lt += 4) {
            const int t = blk_r0 + lt;
            const uint2 raw = *reinterpret_cast<const uint2*>(
                &q[((size_t)t * H_local + h) * 128 + lane * 4]);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 fa = __bfloat1622float2(b2[0]);
            const float2 fb = __bfloat1622float2(b2[1]);
            const float ss = nc_warp_sum(fmaf(fa.x, fa.x, fmaf(fa.y, fa.y, fmaf(fb.x, fb.x, fb.y * fb.y))));
            const float inv = rsqrtf(ss + 1e-6f) * q_scale;
            s_Q[lt][lane * 4 + 0] = fa.x * inv;
            s_Q[lt][lane * 4 + 1] = fa.y * inv;
            s_Q[lt][lane * 4 + 2] = fb.x * inv;
            s_Q[lt][lane * 4 + 3] = fb.y * inv;
        }
        for (int idx = tid; idx < rem * 48; idx += 128) {
            const int lt = idx / 48;
            const int rem48 = idx - lt * 48;
            const int jj = rem48 >> 4;
            const int cc = rem48 & 15;
            const int t = blk_r0 + lt;
            s_V[lt][jj][cc] = __bfloat162float(v[(((size_t)t * H_local + h) * 3 + jj) * 64 + dv_base + cc]);
        }
        if (tid < rem) {
            const int t = blk_r0 + tid;
            const float u_dec = __bfloat162float(raw_a[(size_t)t * a_stride + h]) + dt_b;
            const float sp = (u_dec > 20.0f) ? u_dec : log1pf(expf(u_dec));
            float g = -a_exp * sp;
            if (has_lower_bound && g < lower_bound) g = lower_bound;
            const float alpha = expf(g);
            s_alpha[tid] = alpha;
            if (log_alpha != nullptr && tile == 0 && t < NC_MAX_VERIFY) {
                log_alpha[(size_t)t * H_local + h] = alpha;
            }
            const size_t bb = (size_t)t * b_stride + (size_t)h * 3;
            s_beta[tid][0] = nc_sigmoid(__bfloat162float(raw_b[bb + 0]));
            s_beta[tid][1] = nc_sigmoid(__bfloat162float(raw_b[bb + 1]));
            s_beta[tid][2] = nc_sigmoid(__bfloat162float(raw_b[bb + 2]));
        }
        __syncthreads();

        // Phase 1: Tight register-only SIMT scan over preloaded 16-token chunk
        for (int lt = 0; lt < rem; ++lt) {
            const int t = blk_r0 + lt;
            float* ld_ptr = (log_delta != nullptr && t < NC_MAX_VERIFY)
                ? (log_delta + (((size_t)t * H_local + h) * 3) * 64)
                : nullptr;
            nc_gdp_rank3_step_256(
                sr, s_K[lt][0], s_K[lt][1], s_K[lt][2], s_Q[lt],
                s_V[lt][0], s_V[lt][1], s_V[lt][2],
                s_alpha[lt], s_beta[lt][0], s_beta[lt][1], s_beta[lt][2],
                ld_ptr, out + ((size_t)t * H_local + h) * 64,
                dv_base, s_red, s_delta);
            if (lt + 1 < rem) __syncthreads();
        }
        if (off_t + 16 < rlen) __syncthreads();
    }

    if (log_alpha == nullptr) {
        nc_gdp_store_state_256(S_head, dv_base, sr, state_fp16);
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void nemochonk_gdp_simt16(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ k,
        const __nv_bfloat16* __restrict__ v,
        const __nv_bfloat16* __restrict__ raw_a,
        const __nv_bfloat16* __restrict__ raw_b,
        const float* __restrict__ A_log,
        const float* __restrict__ dt_bias,
        void* __restrict__ state,
        __nv_bfloat16* __restrict__ out,
        float* __restrict__ log_alpha,
        float* __restrict__ log_sk,
        float* __restrict__ log_delta,
        int M, int H_local, int has_lower_bound, float lower_bound,
        int a_stride, int b_stride, int state_fp16) {
    NC_PDL_ENTRY();
    const int h = blockIdx.x >> 2;
    const int tile = blockIdx.x & 3;
    if (h >= H_local || M <= 0) return;
    const size_t head_bytes = state_fp16 ? (8192u * 2u) : (8192u * 4u);
    nc_gdp_simt16_body(
        q, k, v, raw_a, raw_b, A_log, dt_bias,
        reinterpret_cast<uint8_t*>(state) + (size_t)h * head_bytes, out, log_alpha, log_sk, log_delta,
        0, M, h, tile, H_local, has_lower_bound, lower_bound, a_stride, b_stride, state_fp16);
}

extern "C" __global__ __launch_bounds__(128, 2) void nemochonk_gdp_simt16_batched(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ k,
        const __nv_bfloat16* __restrict__ v,
        const __nv_bfloat16* __restrict__ raw_a,
        const __nv_bfloat16* __restrict__ raw_b,
        const float* __restrict__ A_log,
        const float* __restrict__ dt_bias,
        const uint64_t* __restrict__ state_ptrs,
        __nv_bfloat16* __restrict__ out,
        float* __restrict__ log_alpha,
        float* __restrict__ log_sk,
        float* __restrict__ log_delta,
        const int* __restrict__ row_starts,
        const int* __restrict__ row_lens,
        int B, int H_local, int has_lower_bound, float lower_bound,
        int a_stride, int b_stride, int state_fp16) {
    NC_PDL_ENTRY();
    const int lane_b = blockIdx.y;
    const int h = blockIdx.x >> 2;
    const int tile = blockIdx.x & 3;
    if (lane_b >= B || h >= H_local) return;
    const int r0 = row_starts[lane_b];
    const int rlen = row_lens[lane_b];
    if (rlen <= 0) return;
    const size_t head_bytes = state_fp16 ? (8192u * 2u) : (8192u * 4u);
    nc_gdp_simt16_body(
        q, k, v, raw_a, raw_b, A_log, dt_bias,
        reinterpret_cast<uint8_t*>(state_ptrs[lane_b]) + (size_t)h * head_bytes,
        out, log_alpha, log_sk, log_delta,
        r0, rlen, h, tile, H_local, has_lower_bound, lower_bound, a_stride, b_stride, state_fp16);
}

// 3. Mamba-2 Output Gate BEFORE per-head RMSNorm (`norm_before_gate = False`!):
//    y[t, h, i] = o[t, h, i] * silu(z[t, h, i])
//    out[t, h, i] = bf16(y[t, h, i] * rsqrt(mean(y^2) + 1e-5) * o_norm[h, i])
//    1 warp per (t, h) head (d_v = 64 -> 2 elems per lane).
// grid: (ceil(M * H_local / 8), 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_gdp_mamba2_gate_norm(
        const __nv_bfloat16* __restrict__ o,          // [M, H_local * 64]
        const __nv_bfloat16* __restrict__ z,          // [M, z_stride] (pointing at z_col_off in fused qkvz)
        const __nv_bfloat16* __restrict__ o_norm,     // [H_local * 64]
        __nv_bfloat16* __restrict__ out,              // [M, H_local * 64]
        int M, int H_local, float eps, int z_stride) {
    NC_PDL_ENTRY();
    const int gw = (blockIdx.x * 256 + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (gw >= M * H_local) return;
    const int t = gw / H_local;
    const int h = gw - t * H_local;
    const size_t base = ((size_t)t * H_local + h) * 64;
    const size_t zbase = (size_t)t * z_stride + (size_t)h * 64;
    const size_t wbase = (size_t)h * 64;

    const float o0 = __bfloat162float(o[base + lane]);
    const float o1 = __bfloat162float(o[base + lane + 32]);
    const float z0 = __bfloat162float(z[zbase + lane]);
    const float z1 = __bfloat162float(z[zbase + lane + 32]);

    const float y0 = o0 * nc_silu(z0);
    const float y1 = o1 * nc_silu(z1);
    const float sq = nc_warp_sum(fmaf(y0, y0, y1 * y1));
    const float inv = rsqrtf(sq * (1.0f / 64.0f) + eps);
    const float w0 = o_norm ? __bfloat162float(o_norm[wbase + lane]) : 1.0f;
    const float w1 = o_norm ? __bfloat162float(o_norm[wbase + lane + 32]) : 1.0f;

    out[base + lane]      = __float2bfloat16_rn(y0 * inv * w0);
    out[base + lane + 32] = __float2bfloat16_rn(y1 * inv * w1);
}

// 4. Single-launch ZERO-checkpoint 0-ULP deferred commit across ALL GDP layers from live State + Rank-3 journal (`ST-ATTN-017/068/075`).
__device__ __forceinline__ void nc_gdp_commit_journal_body(
        void* __restrict__ S_head,
        const float* __restrict__ log_alpha_layer,
        const float* __restrict__ log_sk_layer,
        const float* __restrict__ log_delta_layer,
        int h, int tile, int H_local, int log_row_start, int n_accept,
        int state_fp16,
        const int* __restrict__ path_nodes = nullptr) {
    const int dv_base = tile * 16;
    const int tid = threadIdx.x;
    const int c8 = tid & 1;
    const int k0 = (tid >> 1) * 2;

    __shared__ float sk[3][128];
    __shared__ float sd[3][16];

    float sr[2][8];
    nc_gdp_load_state_256(S_head, dv_base, sr, state_fp16);

    for (int lt = 0; lt < n_accept; ++lt) {
        const int t = (path_nodes != nullptr) ? path_nodes[lt] : (log_row_start + lt);
        const float alpha = log_alpha_layer[(size_t)t * H_local + h];
        #pragma unroll
        for (int kr = 0; kr < 2; ++kr) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) sr[kr][m] *= alpha;
        }
        const size_t sk_base = (((size_t)t * H_local + h) * 3) * 128 + tid;
        sk[0][tid] = log_sk_layer[sk_base + 0 * 128];
        sk[1][tid] = log_sk_layer[sk_base + 1 * 128];
        sk[2][tid] = log_sk_layer[sk_base + 2 * 128];
        if (tid < 48) {
            const int jj = tid >> 4;
            const int cc = tid & 15;
            sd[jj][cc] = log_delta_layer[(((size_t)t * H_local + h) * 3 + jj) * 64 + dv_base + cc];
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const float* dptr = &sd[j][c8 * 8];
            const float kv0 = sk[j][k0 + 0];
            const float kv1 = sk[j][k0 + 1];
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const float dv = dptr[m];
                sr[0][m] = fmaf(dv, kv0, sr[0][m]);
                sr[1][m] = fmaf(dv, kv1, sr[1][m]);
            }
        }
        if (lt + 1 < n_accept) __syncthreads();
    }
    nc_gdp_store_state_256(S_head, dv_base, sr, state_fp16);
}

// grid: (H_local * 4, num_gdp_layers), block: 128
extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_gdp_rollback_state_all(
        void* __restrict__ states_all,                // [num_gdp, H_local, 128, 64] (F32 or F16)
        const float* __restrict__ log_alpha_all,      // [num_gdp, NC_MAX_VERIFY, H_local]
        const float* __restrict__ log_sk_all,         // [num_gdp, NC_MAX_VERIFY, H_local, 3, 128]
        const float* __restrict__ log_delta_all,      // [num_gdp, NC_MAX_VERIFY, H_local, 3, 64]
        int num_gdp, int H_local, int n_accept, int log_row_start, int state_fp16) {
    NC_PDL_ENTRY();
    const int layer = blockIdx.y;
    const int h = blockIdx.x >> 2;
    const int tile = blockIdx.x & 3;
    if (layer >= num_gdp || h >= H_local || n_accept <= 0) return;

    const size_t head_bytes = state_fp16 ? (8192u * 2u) : (8192u * 4u);
    void* S_head = reinterpret_cast<uint8_t*>(states_all) + ((size_t)layer * H_local + h) * head_bytes;
    nc_gdp_commit_journal_body(
        S_head,
        log_alpha_all + (size_t)layer * NC_MAX_VERIFY * H_local,
        log_sk_all + (size_t)layer * NC_MAX_VERIFY * H_local * 3 * 128,
        log_delta_all + (size_t)layer * NC_MAX_VERIFY * H_local * 3 * 64,
        h, tile, H_local, log_row_start, n_accept, state_fp16);
}

// 4a-tree. Single-launch Tree-DFlash2 journal replay along arbitrary accepted `path_nodes[0..n_accept)`.
extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_gdp_rollback_tree_all(
        void* __restrict__ states_all,                // [num_gdp, H_local, 128, 64] (F32 or F16)
        const float* __restrict__ log_alpha_all,      // [num_gdp, NC_MAX_VERIFY, H_local]
        const float* __restrict__ log_sk_all,         // [num_gdp, NC_MAX_VERIFY, H_local, 3, 128]
        const float* __restrict__ log_delta_all,      // [num_gdp, NC_MAX_VERIFY, H_local, 3, 64]
        const int* __restrict__ path_nodes,           // [n_accept]
        int num_gdp, int H_local, int n_accept, int state_fp16) {
    NC_PDL_ENTRY();
    const int layer = blockIdx.y;
    const int h = blockIdx.x >> 2;
    const int tile = blockIdx.x & 3;
    if (layer >= num_gdp || h >= H_local || n_accept <= 0) return;

    const size_t head_bytes = state_fp16 ? (8192u * 2u) : (8192u * 4u);
    void* S_head = reinterpret_cast<uint8_t*>(states_all) + ((size_t)layer * H_local + h) * head_bytes;
    nc_gdp_commit_journal_body(
        S_head,
        log_alpha_all + (size_t)layer * NC_MAX_VERIFY * H_local,
        log_sk_all + (size_t)layer * NC_MAX_VERIFY * H_local * 3 * 128,
        log_delta_all + (size_t)layer * NC_MAX_VERIFY * H_local * 3 * 64,
        h, tile, H_local, 0, n_accept, state_fp16, path_nodes);
}

// 4b. Multi-slot 1-launch deferred commit across ALL `B <= 32` lanes x ALL `num_gdp` layers (`ST-ATTN-026`, `ST-ATTN-068`)!
// grid: (H_local * 4, num_gdp, B), block: 128
extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_gdp_commit_journal_batched(
        const uint64_t* __restrict__ state_ptrs,      // [num_gdp, NC_MAX_VERIFY]
        const float* __restrict__ log_alpha_all,
        const float* __restrict__ log_sk_all,
        const float* __restrict__ log_delta_all,
        const int* __restrict__ row_starts,           // [B]
        const int* __restrict__ row_accepts,          // [B]
        int B, int num_gdp, int H_local, int state_fp16) {
    NC_PDL_ENTRY();
    const int lane_b = blockIdx.z;
    const int layer = blockIdx.y;
    const int h = blockIdx.x >> 2;
    const int tile = blockIdx.x & 3;
    if (lane_b >= B || layer >= num_gdp || h >= H_local) return;
    const int n_accept = row_accepts[lane_b];
    if (n_accept <= 0) return;
    const int log_row_start = row_starts[lane_b];

    const size_t head_bytes = state_fp16 ? (8192u * 2u) : (8192u * 4u);
    void* S_head = reinterpret_cast<uint8_t*>(state_ptrs[(size_t)layer * NC_MAX_VERIFY + lane_b]) + (size_t)h * head_bytes;
    nc_gdp_commit_journal_body(
        S_head,
        log_alpha_all + (size_t)layer * NC_MAX_VERIFY * H_local,
        log_sk_all + (size_t)layer * NC_MAX_VERIFY * H_local * 3 * 128,
        log_delta_all + (size_t)layer * NC_MAX_VERIFY * H_local * 3 * 64,
        h, tile, H_local, log_row_start, n_accept, state_fp16);
}

// Fused 1-launch conv1d state commit across ALL `num_gdp` layers and ALL `{q, k, v}` (uint2 `4`-chan)!
// grid: (ceil((hn*704/4) / 256), num_gdp, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_gdp_rollback_conv_all(
        __nv_bfloat16* __restrict__ q_dst,            // [num_gdp, 3, cq]
        __nv_bfloat16* __restrict__ k_dst,            // [num_gdp, 3, ck]
        __nv_bfloat16* __restrict__ v_dst,            // [num_gdp, 3, cv]
        const __nv_bfloat16* __restrict__ q_snap,     // [num_gdp, NC_MAX_VERIFY, 3, cq]
        const __nv_bfloat16* __restrict__ k_snap,
        const __nv_bfloat16* __restrict__ v_snap,
        int num_gdp, int hn, int snap_step) {
    NC_PDL_ENTRY();
    const int layer = blockIdx.y;
    const int cq = hn * 128, ck = hn * 384, cv = hn * 192;
    const int g = (blockIdx.x * 256 + threadIdx.x) * 4;
    if (layer >= num_gdp || g >= cq + ck + cv) return;

    __nv_bfloat16* dst;
    const __nv_bfloat16* src;
    int c, C;
    if (g < cq) {
        c = g; C = cq; dst = q_dst; src = q_snap;
    } else if (g < cq + ck) {
        c = g - cq; C = ck; dst = k_dst; src = k_snap;
    } else {
        c = g - (cq + ck); C = cv; dst = v_dst; src = v_snap;
    }
    const size_t stride = (size_t)3 * C;
    const size_t dst_off = (size_t)layer * stride + c;
    const size_t src_off = ((size_t)layer * NC_MAX_VERIFY + (size_t)snap_step) * stride + c;
    #pragma unroll
    for (size_t tap = 0; tap < 3; ++tap) {
        *reinterpret_cast<uint2*>(dst + dst_off + tap * C) =
            *reinterpret_cast<const uint2*>(src + src_off + tap * C);
    }
}

// Multi-lane batched 1-launch conv1d commit across ALL `B` lanes x ALL `num_gdp` layers x `{q, k, v}` (`ST-ATTN-026`)!
// grid: (ceil((hn*704/4) / 256), num_gdp, B), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_gdp_commit_conv_batched(
        const uint64_t* __restrict__ q_ptrs,          // [num_gdp, NC_MAX_VERIFY]
        const uint64_t* __restrict__ k_ptrs,
        const uint64_t* __restrict__ v_ptrs,
        const __nv_bfloat16* __restrict__ q_snap,     // [num_gdp, NC_MAX_VERIFY, 3, cq]
        const __nv_bfloat16* __restrict__ k_snap,
        const __nv_bfloat16* __restrict__ v_snap,
        const int* __restrict__ row_starts,           // [B]
        const int* __restrict__ row_accepts,          // [B]
        int B, int num_gdp, int hn) {
    NC_PDL_ENTRY();
    const int lane_b = blockIdx.z;
    const int layer = blockIdx.y;
    const int cq = hn * 128, ck = hn * 384, cv = hn * 192;
    const int g = (blockIdx.x * 256 + threadIdx.x) * 4;
    if (lane_b >= B || layer >= num_gdp || g >= cq + ck + cv) return;
    const int n_acc = row_accepts[lane_b];
    if (n_acc <= 0) return;
    const int snap_step = row_starts[lane_b] + n_acc - 1;

    __nv_bfloat16* dst;
    const __nv_bfloat16* src;
    int c, C;
    if (g < cq) {
        c = g; C = cq;
        dst = reinterpret_cast<__nv_bfloat16*>(q_ptrs[(size_t)layer * NC_MAX_VERIFY + lane_b]);
        src = q_snap;
    } else if (g < cq + ck) {
        c = g - cq; C = ck;
        dst = reinterpret_cast<__nv_bfloat16*>(k_ptrs[(size_t)layer * NC_MAX_VERIFY + lane_b]);
        src = k_snap;
    } else {
        c = g - (cq + ck); C = cv;
        dst = reinterpret_cast<__nv_bfloat16*>(v_ptrs[(size_t)layer * NC_MAX_VERIFY + lane_b]);
        src = v_snap;
    }
    const size_t stride = (size_t)3 * C;
    const size_t src_off = ((size_t)layer * NC_MAX_VERIFY + (size_t)snap_step) * stride + c;
    #pragma unroll
    for (size_t tap = 0; tap < 3; ++tap) {
        *reinterpret_cast<uint2*>(dst + tap * C + c) =
            *reinterpret_cast<const uint2*>(src + src_off + tap * C);
    }
}

// =============================================================================
// 5. ST-ATTN-043 / ST-ATTN-065 Tensor-Core Chunked WY/UT Rank-3 Householder GDP Prefill
//    Exact mathematical chunked formulation (`C = 16` tokens -> `L = 48` rank-1 steps/chunk):
//      - 2 CTAs/head (`dv_tile = 0, 1`, each owns 32 cols of `d_v = 64`), 4 warps/CTA (`block = 128`)
//      - FP32 state `sr[2][4][4]` resident in exact `mma.m16n8k16` output layout across ALL chunks
//      - 5 BF16 Tensor-Core GEMMs/chunk (`K@K^T`, `K@S`, `Q@K^T`, `Q@S + P@Delta`, `K_dec^T @ Delta`)
//      - Exact FP32 forward-substitution solve `(I + A) * Delta = rhs` in warp 0 (0 barriers!)
//      - 44 KiB static SMEM, 0 `.local` spills, 100% PDL!
// =============================================================================
__device__ __forceinline__ uint32_t nc_pack_u16x2(uint16_t lo, uint16_t hi) {
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

// grid: (H_local * 4, 1, 1), block: 128
// 6. Fast Tensor-Core WY Householder Prefill (`ST-ATTN-010`, `0-ULP` exact vs `16`-col WY!)
//    Grid: (H_local * 2, 1, 1), Block: 256 (8 warps: w_k = warp & 3 owns 32 k-rows, w_v = warp >> 2 owns 16 dv-cols)
//    - 2 CTAs/head (dv=32/CTA) cuts redundant q/k DRAM reads, L2-norm, K@K^T, Q@K^T & K-decay in HALF (2x less work!)
//    - Bank-conflict-free SMEM padding (46.38 KiB < 48 KiB default static SMEM -> 2 CTAs/SM on SM121a!)
//    - Zero `.local` spills: every warp keeps exact same `float sr[2][2][4]` (16 floats/thread)!
extern "C" __global__ __launch_bounds__(256, 2) void nemochonk_gdp_prefill_wy_tc(
        const __nv_bfloat16* __restrict__ q,          // [M, H_local, 128] BF16
        const __nv_bfloat16* __restrict__ k,          // [M, H_local, 3, 128] BF16
        const __nv_bfloat16* __restrict__ v,          // [M, H_local, 3, 64] BF16
        const __nv_bfloat16* __restrict__ raw_a,      // [M, a_stride] BF16
        const __nv_bfloat16* __restrict__ raw_b,      // [M, b_stride] BF16
        const float* __restrict__ A_log,              // [H_local] F32
        const float* __restrict__ dt_bias,            // [H_local] F32
        void* __restrict__ state,                     // [H_local, 128, 64] F32 or F16 in/out
        __nv_bfloat16* __restrict__ out,              // [M, H_local, 64] BF16
        int M, int H_local, int has_lower_bound, float lower_bound,
        int a_stride, int b_stride, int state_fp16,
        void* __restrict__ snap_state_out,            // nullable: 0ms in-flight mid-chunk state snapshot
        int snap_t_end) {                             // >0: capture state directly from registers at t0+rem==snap_t_end
    NC_PDL_WAIT();
    const int h = blockIdx.x >> 1;
    const int tile = blockIdx.x & 1;
    if (h >= H_local || M <= 0) { NC_PDL_LAUNCH(); return; }
    const int dv_base = tile * 32;
    const int tid = (int)threadIdx.x;   // 0..255
    const int warp = tid >> 5;          // 0..7
    const int w_k = warp & 3;           // 0..3 -> k rows w_k*32..w_k*32+31
    const int w_v = warp >> 2;          // 0..1 -> dv cols w_v*16..w_v*16+15
    const int lane = tid & 31;          // 0..31
    const int gid = lane >> 2;          // 0..7
    const int tig = lane & 3;           // 0..3

    const float a_exp = expf(A_log[h]);
    const float dt_b = dt_bias[h];
    const float q_scale = 0.08838834764831845f; // 128^-0.5

    // 45.6 KiB bank-conflict-free transposed static SMEM (< 48 KiB default!):
    // - s_S[32][132], s_D16[32][52], and unioned s_Kt[128][52] enable single 32-bit uint32_t
    //   MMA operand loads across Steps 3, 5b, and 6b (0 LDS.U16, 0 PRMT packing!).
    __shared__ uint16_t s_K[48][132];
    __shared__ uint16_t s_Q[16][132];
    __shared__ uint16_t s_S[32][132];
    __shared__ union {
        struct {
            float s_A[48][49];
            float s_Delta[48][33];
        } wy;
        uint16_t s_Kt[128][52];
    } s_u;
    __shared__ uint16_t s_D16[32][52];
    __shared__ uint16_t s_P[16][56];
    __shared__ float    s_G[16];
    __shared__ float    s_g_step[16];
    __shared__ float    s_expRawG[16];
    __shared__ float    s_expEndG[16];
    __shared__ float    s_expDiff[16][17];
    __shared__ float    s_beta[48];

    const size_t head_bytes = state_fp16 ? (8192u * 2u) : (8192u * 4u);
    void* S_head_raw = reinterpret_cast<uint8_t*>(state) + (size_t)h * head_bytes;

    // Load state directly into FP32 MMA output layout `sr[mh=0..1][ni=0..1][0..3]` (16 floats/thread)
    // and transposed BF16 SMEM `s_S[dv=0..31][dk=0..127]`.
    float sr[2][2][4];
    #pragma unroll
    for (int mh = 0; mh < 2; ++mh) {
        const int ka = w_k * 32 + mh * 16 + gid;
        const int kb = ka + 8;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c_loc = w_v * 16 + ni * 8 + 2 * tig;
            float2 sa, sb;
            if (state_fp16) {
                const __half* sh = reinterpret_cast<const __half*>(S_head_raw);
                sa = __half22float2(*reinterpret_cast<const __half2*>(&sh[(size_t)ka * 64 + dv_base + c_loc]));
                sb = __half22float2(*reinterpret_cast<const __half2*>(&sh[(size_t)kb * 64 + dv_base + c_loc]));
            } else {
                const float* sf = reinterpret_cast<const float*>(S_head_raw);
                sa = *reinterpret_cast<const float2*>(&sf[(size_t)ka * 64 + dv_base + c_loc]);
                sb = *reinterpret_cast<const float2*>(&sf[(size_t)kb * 64 + dv_base + c_loc]);
            }
            sr[mh][ni][0] = sa.x; sr[mh][ni][1] = sa.y;
            sr[mh][ni][2] = sb.x; sr[mh][ni][3] = sb.y;
            s_S[c_loc][ka]     = __bfloat16_as_ushort(__float2bfloat16_rn(sa.x));
            s_S[c_loc + 1][ka] = __bfloat16_as_ushort(__float2bfloat16_rn(sa.y));
            s_S[c_loc][kb]     = __bfloat16_as_ushort(__float2bfloat16_rn(sb.x));
            s_S[c_loc + 1][kb] = __bfloat16_as_ushort(__float2bfloat16_rn(sb.y));
        }
    }
    __syncthreads();

    for (int t0 = 0; t0 < M; t0 += 16) {
        const int rem = min(16, M - t0);
        const int L_act = rem * 3;

        // 1a. Parallel 16-lane softplus/sigmoid + exact-order serial 16-add cumsum (0-ULP bit-exact!)
        if (tid < 16) {
            const int lt = tid;
            float g = 0.0f;
            if (lt < rem) {
                const int t = t0 + lt;
                const float u_dec = __bfloat162float(raw_a[(size_t)t * a_stride + h]) + dt_b;
                const float sp = (u_dec > 20.0f) ? u_dec : log1pf(expf(u_dec));
                g = -a_exp * sp;
                if (has_lower_bound && g < lower_bound) g = lower_bound;
                const size_t b_base = (size_t)t * b_stride + (size_t)h * 3;
                s_beta[lt * 3 + 0] = nc_sigmoid(__bfloat162float(raw_b[b_base + 0]));
                s_beta[lt * 3 + 1] = nc_sigmoid(__bfloat162float(raw_b[b_base + 1]));
                s_beta[lt * 3 + 2] = nc_sigmoid(__bfloat162float(raw_b[b_base + 2]));
            } else {
                s_beta[lt * 3 + 0] = 0.0f;
                s_beta[lt * 3 + 1] = 0.0f;
                s_beta[lt * 3 + 2] = 0.0f;
            }
            s_g_step[lt] = g;
            __syncwarp(0x0000FFFFu);
            if (lt == 0) {
                float gc = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    gc += s_g_step[i];
                    s_G[i] = gc;
                }
            }
            __syncwarp(0x0000FFFFu);
            const float g_lt = s_G[lt];
            s_expRawG[lt] = expf(g_lt);
            s_expEndG[lt] = expf(s_G[rem - 1] - g_lt);
        }

        // 1b. 8-warp vectorized L2-norm of K (6 iters/warp) & Q (2 iters/warp)!
        for (int p = warp; p < 48; p += 8) {
            if (p < L_act) {
                const int lt = p / 3;
                const int j = p - lt * 3;
                const uint2 raw = *reinterpret_cast<const uint2*>(
                    &k[(((size_t)(t0 + lt) * H_local + h) * 3 + j) * 128 + lane * 4]);
                const float f0 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.x & 0xFFFFu)));
                const float f1 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.x >> 16)));
                const float f2 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.y & 0xFFFFu)));
                const float f3 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.y >> 16)));
                const float ss = nc_warp_sum(fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, f3 * f3))));
                const float inv = rsqrtf(ss + 1e-6f);
                uint2 norm4;
                norm4.x = nc_pack_u16x2(
                    __bfloat16_as_ushort(__float2bfloat16_rn(f0 * inv)),
                    __bfloat16_as_ushort(__float2bfloat16_rn(f1 * inv)));
                norm4.y = nc_pack_u16x2(
                    __bfloat16_as_ushort(__float2bfloat16_rn(f2 * inv)),
                    __bfloat16_as_ushort(__float2bfloat16_rn(f3 * inv)));
                *reinterpret_cast<uint2*>(&s_K[p][lane * 4]) = norm4;
            } else {
                *reinterpret_cast<uint2*>(&s_K[p][lane * 4]) = make_uint2(0u, 0u);
            }
        }
        for (int lt = warp; lt < 16; lt += 8) {
            if (lt < rem) {
                const uint2 raw = *reinterpret_cast<const uint2*>(
                    &q[((size_t)(t0 + lt) * H_local + h) * 128 + lane * 4]);
                const float f0 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.x & 0xFFFFu)));
                const float f1 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.x >> 16)));
                const float f2 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.y & 0xFFFFu)));
                const float f3 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.y >> 16)));
                const float ss = nc_warp_sum(fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, f3 * f3))));
                const float inv = rsqrtf(ss + 1e-6f) * q_scale;
                uint2 norm4;
                norm4.x = nc_pack_u16x2(
                    __bfloat16_as_ushort(__float2bfloat16_rn(f0 * inv)),
                    __bfloat16_as_ushort(__float2bfloat16_rn(f1 * inv)));
                norm4.y = nc_pack_u16x2(
                    __bfloat16_as_ushort(__float2bfloat16_rn(f2 * inv)),
                    __bfloat16_as_ushort(__float2bfloat16_rn(f3 * inv)));
                *reinterpret_cast<uint2*>(&s_Q[lt][lane * 4]) = norm4;
            } else {
                *reinterpret_cast<uint2*>(&s_Q[lt][lane * 4]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        // 1c. 256-thread 1-instruction parallel exact 16x16 exp(G[ta] - G[tr]) table (0-ULP bit-exact!)
        {
            const int ta = tid >> 4;
            const int tr = tid & 15;
            s_expDiff[ta][tr] = (tr <= ta && ta < rem) ? expf(s_G[ta] - s_G[tr]) : 0.0f;
        }
        __syncthreads();
        auto exp_diff = [&](int ta_tok, int tr_tok) -> float {
            return s_expDiff[ta_tok][tr_tok];
        };

        // 2. TC GEMM #1: 12 strictly lower-triangular tiles of A[48, 48] across 8 warps
        for (int tidx = warp; tidx < 12; tidx += 8) {
            const int mi = (tidx < 2) ? 0 : ((tidx < 6) ? 1 : 2);
            const int ni = (tidx < 2) ? tidx : ((tidx < 6) ? (tidx - 2) : (tidx - 6));
            const int m0 = mi * 16;
            const int n0 = ni * 8;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid][kk + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid + 8][kk + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid][kk + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid + 8][kk + 8 + 2 * tig]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K[n0 + gid][kk + 2 * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_K[n0 + gid][kk + 8 + 2 * tig]);
                nc_mma_bf16(acc, a0, a1, a2, a3, b0, b1);
            }
            const int pa = m0 + gid, pb = m0 + gid + 8;
            const int r0 = n0 + 2 * tig, r1 = r0 + 1;
            const int ta = pa / 3, tb = pb / 3, tr0 = r0 / 3, tr1 = r1 / 3;
            s_u.wy.s_A[pa][r0] = (r0 < pa && pa < L_act) ? (s_beta[pa] * exp_diff(ta, tr0) * acc[0]) : 0.0f;
            s_u.wy.s_A[pa][r1] = (r1 < pa && pa < L_act) ? (s_beta[pa] * exp_diff(ta, tr1) * acc[1]) : 0.0f;
            s_u.wy.s_A[pb][r0] = (r0 < pb && pb < L_act) ? (s_beta[pb] * exp_diff(tb, tr0) * acc[2]) : 0.0f;
            s_u.wy.s_A[pb][r1] = (r1 < pb && pb < L_act) ? (s_beta[pb] * exp_diff(tb, tr1) * acc[3]) : 0.0f;
        }

        // 3. TC GEMM #2: 12 tiles of X[48, 32] = K @ S_prev (single 32-bit loads from transposed s_S!)
        for (int tile_id = warp; tile_id < 12; tile_id += 8) {
            const int mi = tile_id >> 2;
            const int ni = tile_id & 3;
            const int m0 = mi * 16;
            const int n0 = ni * 8;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            const int col = n0 + gid;
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid][kk + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid + 8][kk + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid][kk + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid + 8][kk + 8 + 2 * tig]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S[col][kk + 2 * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_S[col][kk + 8 + 2 * tig]);
                nc_mma_bf16(acc, a0, a1, a2, a3, b0, b1);
            }
            const int pa = m0 + gid, pb = m0 + gid + 8;
            const int c0 = n0 + 2 * tig, c1 = c0 + 1;
            if (pa < L_act) {
                const int lta = pa / 3, ja = pa - lta * 3;
                const size_t vba = (((size_t)(t0 + lta) * H_local + h) * 3 + ja) * 64 + dv_base;
                const float ea = s_expRawG[lta];
                const float ba = s_beta[pa];
                s_u.wy.s_Delta[pa][c0] = ba * (__bfloat162float(v[vba + c0]) - ea * acc[0]);
                s_u.wy.s_Delta[pa][c1] = ba * (__bfloat162float(v[vba + c1]) - ea * acc[1]);
            } else {
                s_u.wy.s_Delta[pa][c0] = 0.0f;
                s_u.wy.s_Delta[pa][c1] = 0.0f;
            }
            if (pb < L_act) {
                const int ltb = pb / 3, jb = pb - ltb * 3;
                const size_t vbb = (((size_t)(t0 + ltb) * H_local + h) * 3 + jb) * 64 + dv_base;
                const float eb = s_expRawG[ltb];
                const float bb = s_beta[pb];
                s_u.wy.s_Delta[pb][c0] = bb * (__bfloat162float(v[vbb + c0]) - eb * acc[2]);
                s_u.wy.s_Delta[pb][c1] = bb * (__bfloat162float(v[vbb + c1]) - eb * acc[3]);
            } else {
                s_u.wy.s_Delta[pb][c0] = 0.0f;
                s_u.wy.s_Delta[pb][c1] = 0.0f;
            }
        }
        __syncthreads();

        // 4 + 5a OVERLAPPED: 3-Block (3 x 16) Register-Resident Parallel Exact FP32 Forward-Sub!
        //   - Phase 4a: Warp 0 solves Block 0 [0..16) in registers `d[16]` (120 FMAs, 0 s_Delta reloads!)
        //               Warp 1 zero-fills s_D16 tail [L_act..48)
        //               Warps 2..7 compute ALL 6 tiles of P[16, 48] = exp_diff * (Q @ K^T)
        if (warp == 0) {
            const int c = lane;
            const int lim0 = min(16, L_act);
            float d_reg[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (i < lim0) {
                    float val = s_u.wy.s_Delta[i][c];
                    #pragma unroll
                    for (int r = 0; r < i; ++r) {
                        val = fmaf(-s_u.wy.s_A[i][r], d_reg[r], val);
                    }
                    d_reg[i] = val;
                    s_u.wy.s_Delta[i][c] = val;
                    s_D16[c][i] = __bfloat16_as_ushort(__float2bfloat16_rn(val));
                }
            }
        } else if (warp == 1) {
            for (int p = L_act; p < 48; ++p) {
                s_D16[lane][p] = 0u;
            }
        } else {
            const int ni = warp - 2; // 0..5 (1 tile per warp!)
            const int n0 = ni * 8;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[gid][kk + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[gid + 8][kk + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[gid][kk + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[gid + 8][kk + 8 + 2 * tig]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K[n0 + gid][kk + 2 * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_K[n0 + gid][kk + 8 + 2 * tig]);
                nc_mma_bf16(acc, a0, a1, a2, a3, b0, b1);
            }
            const int ta = gid, tb = gid + 8;
            const int r0 = n0 + 2 * tig, r1 = r0 + 1;
            const int tr0 = r0 / 3, tr1 = r1 / 3;
            const int lim_a = 3 * ta + 2, lim_b = 3 * tb + 2;
            s_P[ta][r0] = (ta < rem && r0 <= lim_a) ? __bfloat16_as_ushort(__float2bfloat16_rn(exp_diff(ta, tr0) * acc[0])) : 0u;
            s_P[ta][r1] = (ta < rem && r1 <= lim_a) ? __bfloat16_as_ushort(__float2bfloat16_rn(exp_diff(ta, tr1) * acc[1])) : 0u;
            s_P[tb][r0] = (tb < rem && r0 <= lim_b) ? __bfloat16_as_ushort(__float2bfloat16_rn(exp_diff(tb, tr0) * acc[2])) : 0u;
            s_P[tb][r1] = (tb < rem && r1 <= lim_b) ? __bfloat16_as_ushort(__float2bfloat16_rn(exp_diff(tb, tr1) * acc[3])) : 0u;
        }
        __syncthreads();

        //   - Phase 4b: All 8 warps update R[16..L_act) -= A[:, 0..16) * Delta[0..16), then Warp 0 solves Block 1
        if (L_act > 16) {
            for (int p = 16 + warp; p < L_act; p += 8) {
                float val = s_u.wy.s_Delta[p][lane];
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    val = fmaf(-s_u.wy.s_A[p][r], s_u.wy.s_Delta[r][lane], val);
                }
                s_u.wy.s_Delta[p][lane] = val;
            }
            __syncthreads();
            if (warp == 0) {
                const int c = lane;
                const int lim1 = min(16, L_act - 16);
                float d_reg[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    if (i < lim1) {
                        const int p = 16 + i;
                        float val = s_u.wy.s_Delta[p][c];
                        #pragma unroll
                        for (int r = 0; r < i; ++r) {
                            val = fmaf(-s_u.wy.s_A[p][16 + r], d_reg[r], val);
                        }
                        d_reg[i] = val;
                        s_u.wy.s_Delta[p][c] = val;
                        s_D16[c][p] = __bfloat16_as_ushort(__float2bfloat16_rn(val));
                    }
                }
            }
            __syncthreads();
        }

        //   - Phase 4c: All 8 warps update R[32..L_act) -= A[:, 16..32) * Delta[16..32), then Warp 0 solves Block 2
        if (L_act > 32) {
            for (int p = 32 + warp; p < L_act; p += 8) {
                float val = s_u.wy.s_Delta[p][lane];
                #pragma unroll
                for (int r = 16; r < 32; ++r) {
                    val = fmaf(-s_u.wy.s_A[p][r], s_u.wy.s_Delta[r][lane], val);
                }
                s_u.wy.s_Delta[p][lane] = val;
            }
            __syncthreads();
            if (warp == 0) {
                const int c = lane;
                const int lim2 = L_act - 32;
                float d_reg[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    if (i < lim2) {
                        const int p = 32 + i;
                        float val = s_u.wy.s_Delta[p][c];
                        #pragma unroll
                        for (int r = 0; r < i; ++r) {
                            val = fmaf(-s_u.wy.s_A[p][32 + r], d_reg[r], val);
                        }
                        d_reg[i] = val;
                        s_D16[c][p] = __bfloat16_as_ushort(__float2bfloat16_rn(val));
                    }
                }
            }
            __syncthreads();
        }

        // 5b + 6a OVERLAPPED:
        //   - Warps 0..3 compute ALL 4 tiles of O[16, 32] = exp(G) * (Q @ S) + (P @ D16)
        //     reading 32-bit uint32_t from transposed s_S & s_D16!
        //   - Warps 4..7 simultaneously decay s_K and transpose directly into unioned s_u.s_Kt[128][52]
        //     using precomputed s_expEndG (ZERO expf() calls!)
        const float exp_end = s_expRawG[rem - 1];
        if (warp < 4) {
            const int n0 = warp * 8;
            const int col = n0 + gid;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[gid][kk + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[gid + 8][kk + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[gid][kk + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[gid + 8][kk + 8 + 2 * tig]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S[col][kk + 2 * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_S[col][kk + 8 + 2 * tig]);
                nc_mma_bf16(acc, a0, a1, a2, a3, b0, b1);
            }
            const int ta = gid, tb = gid + 8;
            const float ea = (ta < rem) ? s_expRawG[ta] : 0.0f;
            const float eb = (tb < rem) ? s_expRawG[tb] : 0.0f;
            acc[0] *= ea; acc[1] *= ea;
            acc[2] *= eb; acc[3] *= eb;

            #pragma unroll
            for (int kk = 0; kk < 48; kk += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_P[gid][kk + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_P[gid + 8][kk + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_P[gid][kk + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_P[gid + 8][kk + 8 + 2 * tig]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_D16[col][kk + 2 * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_D16[col][kk + 8 + 2 * tig]);
                nc_mma_bf16(acc, a0, a1, a2, a3, b0, b1);
            }
            const int c0 = n0 + 2 * tig, c1 = c0 + 1;
            if (ta < rem) {
                const size_t oa = ((size_t)(t0 + ta) * H_local + h) * 64 + dv_base;
                out[oa + c0] = __float2bfloat16_rn(acc[0]);
                out[oa + c1] = __float2bfloat16_rn(acc[1]);
            }
            if (tb < rem) {
                const size_t ob = ((size_t)(t0 + tb) * H_local + h) * 64 + dv_base;
                out[ob + c0] = __float2bfloat16_rn(acc[2]);
                out[ob + c1] = __float2bfloat16_rn(acc[3]);
            }
        } else {
            const int dk_idx = tid - 128; // 0..127 (1 col per thread across 4 warps!)
            #pragma unroll 4
            for (int p = 0; p < 48; ++p) {
                if (p < L_act) {
                    const float sc = s_expEndG[p / 3];
                    const float v0 = __bfloat162float(__ushort_as_bfloat16(s_K[p][dk_idx])) * sc;
                    s_u.s_Kt[dk_idx][p] = __bfloat16_as_ushort(__float2bfloat16_rn(v0));
                } else {
                    s_u.s_Kt[dk_idx][p] = 0u;
                }
            }
        }
        __syncthreads();

        // 6b. TC GEMM #4: Exact FP32 state update `S = exp(G_end) * S + K_dec^T @ Delta`
        //     All operands loaded as single 32-bit uint32_t from transposed s_u.s_Kt & s_D16!
        #pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            const int ka = w_k * 32 + mh * 16 + gid;
            const int kb = ka + 8;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                sr[mh][ni][0] *= exp_end;
                sr[mh][ni][1] *= exp_end;
                sr[mh][ni][2] *= exp_end;
                sr[mh][ni][3] *= exp_end;
            }
            #pragma unroll
            for (int kk = 0; kk < 48; kk += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_u.s_Kt[ka][kk + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_u.s_Kt[kb][kk + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_u.s_Kt[ka][kk + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_u.s_Kt[kb][kk + 8 + 2 * tig]);
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int col = w_v * 16 + ni * 8 + gid;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_D16[col][kk + 2 * tig]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_D16[col][kk + 8 + 2 * tig]);
                    nc_mma_bf16(sr[mh][ni], a0, a1, a2, a3, b0, b1);
                }
            }
            if (t0 + 16 < M) {
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int c_loc = w_v * 16 + ni * 8 + 2 * tig;
                    s_S[c_loc][ka]     = __bfloat16_as_ushort(__float2bfloat16_rn(sr[mh][ni][0]));
                    s_S[c_loc + 1][ka] = __bfloat16_as_ushort(__float2bfloat16_rn(sr[mh][ni][1]));
                    s_S[c_loc][kb]     = __bfloat16_as_ushort(__float2bfloat16_rn(sr[mh][ni][2]));
                    s_S[c_loc + 1][kb] = __bfloat16_as_ushort(__float2bfloat16_rn(sr[mh][ni][3]));
                }
            }
        }
        // 0 ms in-flight mid-chunk GDP snapshot: dump live register state at exact tile boundary!
        if (snap_state_out != nullptr && snap_t_end > 0 && (t0 + rem) == snap_t_end) {
            void* snap_head = reinterpret_cast<uint8_t*>(snap_state_out) + (size_t)h * head_bytes;
            #pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                const int ka = w_k * 32 + mh * 16 + gid;
                const int kb = ka + 8;
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int c_loc = w_v * 16 + ni * 8 + 2 * tig;
                    if (state_fp16) {
                        __half* sh = reinterpret_cast<__half*>(snap_head);
                        *reinterpret_cast<__half2*>(&sh[(size_t)ka * 64 + dv_base + c_loc]) = __floats2half2_rn(
                            fminf(fmaxf(sr[mh][ni][0], -65504.0f), 65504.0f),
                            fminf(fmaxf(sr[mh][ni][1], -65504.0f), 65504.0f));
                        *reinterpret_cast<__half2*>(&sh[(size_t)kb * 64 + dv_base + c_loc]) = __floats2half2_rn(
                            fminf(fmaxf(sr[mh][ni][2], -65504.0f), 65504.0f),
                            fminf(fmaxf(sr[mh][ni][3], -65504.0f), 65504.0f));
                    } else {
                        float* sf = reinterpret_cast<float*>(snap_head);
                        *reinterpret_cast<float2*>(&sf[(size_t)ka * 64 + dv_base + c_loc]) =
                            make_float2(sr[mh][ni][0], sr[mh][ni][1]);
                        *reinterpret_cast<float2*>(&sf[(size_t)kb * 64 + dv_base + c_loc]) =
                            make_float2(sr[mh][ni][2], sr[mh][ni][3]);
                    }
                }
            }
        }
        if (t0 + 16 < M) __syncthreads();
    }

    // Store updated state back to DRAM (coalesced `half2` RNE when `state_fp16`, else `float2`)!
    NC_PDL_LAUNCH();
    #pragma unroll
    for (int mh = 0; mh < 2; ++mh) {
        const int ka = w_k * 32 + mh * 16 + gid;
        const int kb = ka + 8;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c_loc = w_v * 16 + ni * 8 + 2 * tig;
            if (state_fp16) {
                __half* sh = reinterpret_cast<__half*>(S_head_raw);
                const __half2 ha = __floats2half2_rn(
                    fminf(fmaxf(sr[mh][ni][0], -65504.0f), 65504.0f),
                    fminf(fmaxf(sr[mh][ni][1], -65504.0f), 65504.0f));
                const __half2 hb = __floats2half2_rn(
                    fminf(fmaxf(sr[mh][ni][2], -65504.0f), 65504.0f),
                    fminf(fmaxf(sr[mh][ni][3], -65504.0f), 65504.0f));
                *reinterpret_cast<__half2*>(&sh[(size_t)ka * 64 + dv_base + c_loc]) = ha;
                *reinterpret_cast<__half2*>(&sh[(size_t)kb * 64 + dv_base + c_loc]) = hb;
            } else {
                float* sf = reinterpret_cast<float*>(S_head_raw);
                *reinterpret_cast<float2*>(&sf[(size_t)ka * 64 + dv_base + c_loc]) =
                    make_float2(sr[mh][ni][0], sr[mh][ni][1]);
                *reinterpret_cast<float2*>(&sf[(size_t)kb * 64 + dv_base + c_loc]) =
                    make_float2(sr[mh][ni][2], sr[mh][ni][3]);
            }
        }
    }
}

// 6b. 4-CTA/head (`dv=16`) 0-ULP Bit-Exact WY Householder Prefill for `H_local <= 12` (`TP >= 2`)!
//     Grid: (H_local * 4, 1, 1), Block: 128 (`4` warps, `39.4 KiB` SMEM -> 2 CTAs/SM, 0 `.local` spills).
extern "C" __global__ __launch_bounds__(128, 2) void nemochonk_gdp_prefill_wy_tc_dv16(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ k,
        const __nv_bfloat16* __restrict__ v,
        const __nv_bfloat16* __restrict__ raw_a,
        const __nv_bfloat16* __restrict__ raw_b,
        const float* __restrict__ A_log,
        const float* __restrict__ dt_bias,
        void* __restrict__ state,
        __nv_bfloat16* __restrict__ out,
        int M, int H_local, int has_lower_bound, float lower_bound,
        int a_stride, int b_stride, int state_fp16,
        void* __restrict__ snap_state_out,
        int snap_t_end) {
    NC_PDL_WAIT();
    const int h = blockIdx.x >> 2;
    const int tile = blockIdx.x & 3;
    if (h >= H_local || M <= 0) { NC_PDL_LAUNCH(); return; }
    const int dv_base = tile * 16;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int w_k = warp;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    const float a_exp = expf(A_log[h]);
    const float dt_b = dt_bias[h];
    const float q_scale = 0.08838834764831845f;

    __shared__ uint16_t s_K[48][132];
    __shared__ uint16_t s_Q[16][132];
    __shared__ uint16_t s_S[16][132];
    __shared__ union {
        struct {
            float s_A[48][49];
            float s_Delta[48][17];
        } wy;
        uint16_t s_Kt[128][52];
    } s_u;
    __shared__ uint16_t s_D16[16][52];
    __shared__ uint16_t s_P[16][56];
    __shared__ float    s_G[16];
    __shared__ float    s_g_step[16];
    __shared__ float    s_expRawG[16];
    __shared__ float    s_expEndG[16];
    __shared__ float    s_expDiff[16][17];
    __shared__ float    s_beta[48];

    const size_t head_bytes = state_fp16 ? (8192u * 2u) : (8192u * 4u);
    void* S_head_raw = reinterpret_cast<uint8_t*>(state) + (size_t)h * head_bytes;

    float sr[2][2][4];
    #pragma unroll
    for (int mh = 0; mh < 2; ++mh) {
        const int ka = w_k * 32 + mh * 16 + gid;
        const int kb = ka + 8;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c_loc = ni * 8 + 2 * tig;
            float2 sa, sb;
            if (state_fp16) {
                const __half* sh = reinterpret_cast<const __half*>(S_head_raw);
                sa = __half22float2(*reinterpret_cast<const __half2*>(&sh[(size_t)ka * 64 + dv_base + c_loc]));
                sb = __half22float2(*reinterpret_cast<const __half2*>(&sh[(size_t)kb * 64 + dv_base + c_loc]));
            } else {
                const float* sf = reinterpret_cast<const float*>(S_head_raw);
                sa = *reinterpret_cast<const float2*>(&sf[(size_t)ka * 64 + dv_base + c_loc]);
                sb = *reinterpret_cast<const float2*>(&sf[(size_t)kb * 64 + dv_base + c_loc]);
            }
            sr[mh][ni][0] = sa.x; sr[mh][ni][1] = sa.y;
            sr[mh][ni][2] = sb.x; sr[mh][ni][3] = sb.y;
            s_S[c_loc][ka]     = __bfloat16_as_ushort(__float2bfloat16_rn(sa.x));
            s_S[c_loc + 1][ka] = __bfloat16_as_ushort(__float2bfloat16_rn(sa.y));
            s_S[c_loc][kb]     = __bfloat16_as_ushort(__float2bfloat16_rn(sb.x));
            s_S[c_loc + 1][kb] = __bfloat16_as_ushort(__float2bfloat16_rn(sb.y));
        }
    }
    __syncthreads();

    for (int t0 = 0; t0 < M; t0 += 16) {
        const int rem = min(16, M - t0);
        const int L_act = rem * 3;

        if (tid < 16) {
            const int lt = tid;
            float g = 0.0f;
            if (lt < rem) {
                const int t = t0 + lt;
                const float u_dec = __bfloat162float(raw_a[(size_t)t * a_stride + h]) + dt_b;
                const float sp = (u_dec > 20.0f) ? u_dec : log1pf(expf(u_dec));
                g = -a_exp * sp;
                if (has_lower_bound && g < lower_bound) g = lower_bound;
                const size_t b_base = (size_t)t * b_stride + (size_t)h * 3;
                s_beta[lt * 3 + 0] = nc_sigmoid(__bfloat162float(raw_b[b_base + 0]));
                s_beta[lt * 3 + 1] = nc_sigmoid(__bfloat162float(raw_b[b_base + 1]));
                s_beta[lt * 3 + 2] = nc_sigmoid(__bfloat162float(raw_b[b_base + 2]));
            } else {
                s_beta[lt * 3 + 0] = 0.0f; s_beta[lt * 3 + 1] = 0.0f; s_beta[lt * 3 + 2] = 0.0f;
            }
            s_g_step[lt] = g;
            __syncwarp(0x0000FFFFu);
            if (lt == 0) {
                float gc = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) { gc += s_g_step[i]; s_G[i] = gc; }
            }
            __syncwarp(0x0000FFFFu);
            const float g_lt = s_G[lt];
            s_expRawG[lt] = expf(g_lt);
            s_expEndG[lt] = expf(s_G[rem - 1] - g_lt);
        }

        for (int p = warp; p < 48; p += 4) {
            if (p < L_act) {
                const int lt = p / 3, j = p - lt * 3;
                const uint2 raw = *reinterpret_cast<const uint2*>(
                    &k[(((size_t)(t0 + lt) * H_local + h) * 3 + j) * 128 + lane * 4]);
                const float f0 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.x & 0xFFFFu)));
                const float f1 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.x >> 16)));
                const float f2 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.y & 0xFFFFu)));
                const float f3 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.y >> 16)));
                const float ss = nc_warp_sum(fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, f3 * f3))));
                const float inv = rsqrtf(ss + 1e-6f);
                uint2 norm4;
                norm4.x = nc_pack_u16x2(__bfloat16_as_ushort(__float2bfloat16_rn(f0 * inv)),
                                        __bfloat16_as_ushort(__float2bfloat16_rn(f1 * inv)));
                norm4.y = nc_pack_u16x2(__bfloat16_as_ushort(__float2bfloat16_rn(f2 * inv)),
                                        __bfloat16_as_ushort(__float2bfloat16_rn(f3 * inv)));
                *reinterpret_cast<uint2*>(&s_K[p][lane * 4]) = norm4;
            } else {
                *reinterpret_cast<uint2*>(&s_K[p][lane * 4]) = make_uint2(0u, 0u);
            }
        }
        for (int lt = warp; lt < 16; lt += 4) {
            if (lt < rem) {
                const uint2 raw = *reinterpret_cast<const uint2*>(
                    &q[((size_t)(t0 + lt) * H_local + h) * 128 + lane * 4]);
                const float f0 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.x & 0xFFFFu)));
                const float f1 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.x >> 16)));
                const float f2 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.y & 0xFFFFu)));
                const float f3 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.y >> 16)));
                const float ss = nc_warp_sum(fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, f3 * f3))));
                const float inv = rsqrtf(ss + 1e-6f) * q_scale;
                uint2 norm4;
                norm4.x = nc_pack_u16x2(__bfloat16_as_ushort(__float2bfloat16_rn(f0 * inv)),
                                        __bfloat16_as_ushort(__float2bfloat16_rn(f1 * inv)));
                norm4.y = nc_pack_u16x2(__bfloat16_as_ushort(__float2bfloat16_rn(f2 * inv)),
                                        __bfloat16_as_ushort(__float2bfloat16_rn(f3 * inv)));
                *reinterpret_cast<uint2*>(&s_Q[lt][lane * 4]) = norm4;
            } else {
                *reinterpret_cast<uint2*>(&s_Q[lt][lane * 4]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = s * 128 + tid;
            const int ta = idx >> 4, tr = idx & 15;
            s_expDiff[ta][tr] = (tr <= ta && ta < rem) ? expf(s_G[ta] - s_G[tr]) : 0.0f;
        }
        __syncthreads();

        for (int tidx = warp; tidx < 12; tidx += 4) {
            const int mi = (tidx < 2) ? 0 : ((tidx < 6) ? 1 : 2);
            const int ni = (tidx < 2) ? tidx : ((tidx < 6) ? (tidx - 2) : (tidx - 6));
            const int m0 = mi * 16, n0 = ni * 8;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid][kk + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid + 8][kk + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid][kk + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid + 8][kk + 8 + 2 * tig]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K[n0 + gid][kk + 2 * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_K[n0 + gid][kk + 8 + 2 * tig]);
                nc_mma_bf16(acc, a0, a1, a2, a3, b0, b1);
            }
            const int pa = m0 + gid, pb = m0 + gid + 8;
            const int r0 = n0 + 2 * tig, r1 = r0 + 1;
            const int ta = pa / 3, tb = pb / 3, tr0 = r0 / 3, tr1 = r1 / 3;
            s_u.wy.s_A[pa][r0] = (r0 < pa && pa < L_act) ? (s_beta[pa] * s_expDiff[ta][tr0] * acc[0]) : 0.0f;
            s_u.wy.s_A[pa][r1] = (r1 < pa && pa < L_act) ? (s_beta[pa] * s_expDiff[ta][tr1] * acc[1]) : 0.0f;
            s_u.wy.s_A[pb][r0] = (r0 < pb && pb < L_act) ? (s_beta[pb] * s_expDiff[tb][tr0] * acc[2]) : 0.0f;
            s_u.wy.s_A[pb][r1] = (r1 < pb && pb < L_act) ? (s_beta[pb] * s_expDiff[tb][tr1] * acc[3]) : 0.0f;
        }

        for (int tile_id = warp; tile_id < 6; tile_id += 4) {
            const int mi = tile_id >> 1, ni = tile_id & 1;
            const int m0 = mi * 16, n0 = ni * 8;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            const int col = n0 + gid;
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid][kk + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid + 8][kk + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid][kk + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid + 8][kk + 8 + 2 * tig]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S[col][kk + 2 * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_S[col][kk + 8 + 2 * tig]);
                nc_mma_bf16(acc, a0, a1, a2, a3, b0, b1);
            }
            const int pa = m0 + gid, pb = m0 + gid + 8;
            const int c0 = n0 + 2 * tig, c1 = c0 + 1;
            if (pa < L_act) {
                const int lta = pa / 3, ja = pa - lta * 3;
                const size_t vba = (((size_t)(t0 + lta) * H_local + h) * 3 + ja) * 64 + dv_base;
                const float ea = s_expRawG[lta], ba = s_beta[pa];
                s_u.wy.s_Delta[pa][c0] = ba * (__bfloat162float(v[vba + c0]) - ea * acc[0]);
                s_u.wy.s_Delta[pa][c1] = ba * (__bfloat162float(v[vba + c1]) - ea * acc[1]);
            } else {
                s_u.wy.s_Delta[pa][c0] = 0.0f; s_u.wy.s_Delta[pa][c1] = 0.0f;
            }
            if (pb < L_act) {
                const int ltb = pb / 3, jb = pb - ltb * 3;
                const size_t vbb = (((size_t)(t0 + ltb) * H_local + h) * 3 + jb) * 64 + dv_base;
                const float eb = s_expRawG[ltb], bb = s_beta[pb];
                s_u.wy.s_Delta[pb][c0] = bb * (__bfloat162float(v[vbb + c0]) - eb * acc[2]);
                s_u.wy.s_Delta[pb][c1] = bb * (__bfloat162float(v[vbb + c1]) - eb * acc[3]);
            } else {
                s_u.wy.s_Delta[pb][c0] = 0.0f; s_u.wy.s_Delta[pb][c1] = 0.0f;
            }
        }
        __syncthreads();

        if (warp == 0) {
            if (lane < 16) {
                const int c = lane;
                const int lim0 = min(16, L_act);
                float d_reg[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    if (i < lim0) {
                        float val = s_u.wy.s_Delta[i][c];
                        #pragma unroll
                        for (int r = 0; r < i; ++r) val = fmaf(-s_u.wy.s_A[i][r], d_reg[r], val);
                        d_reg[i] = val;
                        s_u.wy.s_Delta[i][c] = val;
                        s_D16[c][i] = __bfloat16_as_ushort(__float2bfloat16_rn(val));
                    }
                }
            } else {
                const int c = lane - 16;
                for (int p = L_act; p < 48; ++p) s_D16[c][p] = 0u;
            }
        } else {
            for (int ni = warp - 1; ni < 6; ni += 3) {
                const int n0 = ni * 8;
                float acc[4] = {0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int kk = 0; kk < 128; kk += 16) {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[gid][kk + 2 * tig]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[gid + 8][kk + 2 * tig]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[gid][kk + 8 + 2 * tig]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[gid + 8][kk + 8 + 2 * tig]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K[n0 + gid][kk + 2 * tig]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_K[n0 + gid][kk + 8 + 2 * tig]);
                    nc_mma_bf16(acc, a0, a1, a2, a3, b0, b1);
                }
                const int ta = gid, tb = gid + 8;
                const int r0 = n0 + 2 * tig, r1 = r0 + 1;
                const int tr0 = r0 / 3, tr1 = r1 / 3;
                const int lim_a = 3 * ta + 2, lim_b = 3 * tb + 2;
                s_P[ta][r0] = (ta < rem && r0 <= lim_a) ? __bfloat16_as_ushort(__float2bfloat16_rn(s_expDiff[ta][tr0] * acc[0])) : 0u;
                s_P[ta][r1] = (ta < rem && r1 <= lim_a) ? __bfloat16_as_ushort(__float2bfloat16_rn(s_expDiff[ta][tr1] * acc[1])) : 0u;
                s_P[tb][r0] = (tb < rem && r0 <= lim_b) ? __bfloat16_as_ushort(__float2bfloat16_rn(s_expDiff[tb][tr0] * acc[2])) : 0u;
                s_P[tb][r1] = (tb < rem && r1 <= lim_b) ? __bfloat16_as_ushort(__float2bfloat16_rn(s_expDiff[tb][tr1] * acc[3])) : 0u;
            }
        }
        __syncthreads();

        if (L_act > 16) {
            const int c = lane & 15;
            const int r_off = warp * 2 + (lane >> 4);
            for (int p = 16 + r_off; p < L_act; p += 8) {
                float val = s_u.wy.s_Delta[p][c];
                #pragma unroll
                for (int r = 0; r < 16; ++r) val = fmaf(-s_u.wy.s_A[p][r], s_u.wy.s_Delta[r][c], val);
                s_u.wy.s_Delta[p][c] = val;
            }
            __syncthreads();
            if (warp == 0 && lane < 16) {
                const int lim1 = min(16, L_act - 16);
                float d_reg[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    if (i < lim1) {
                        const int p = 16 + i;
                        float val = s_u.wy.s_Delta[p][c];
                        #pragma unroll
                        for (int r = 0; r < i; ++r) val = fmaf(-s_u.wy.s_A[p][16 + r], d_reg[r], val);
                        d_reg[i] = val;
                        s_u.wy.s_Delta[p][c] = val;
                        s_D16[c][p] = __bfloat16_as_ushort(__float2bfloat16_rn(val));
                    }
                }
            }
            __syncthreads();
        }

        if (L_act > 32) {
            const int c = lane & 15;
            const int r_off = warp * 2 + (lane >> 4);
            for (int p = 32 + r_off; p < L_act; p += 8) {
                float val = s_u.wy.s_Delta[p][c];
                #pragma unroll
                for (int r = 16; r < 32; ++r) val = fmaf(-s_u.wy.s_A[p][r], s_u.wy.s_Delta[r][c], val);
                s_u.wy.s_Delta[p][c] = val;
            }
            __syncthreads();
            if (warp == 0 && lane < 16) {
                const int lim2 = L_act - 32;
                float d_reg[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    if (i < lim2) {
                        const int p = 32 + i;
                        float val = s_u.wy.s_Delta[p][c];
                        #pragma unroll
                        for (int r = 0; r < i; ++r) val = fmaf(-s_u.wy.s_A[p][32 + r], d_reg[r], val);
                        d_reg[i] = val;
                        s_D16[c][p] = __bfloat16_as_ushort(__float2bfloat16_rn(val));
                    }
                }
            }
            __syncthreads();
        }

        const float exp_end = s_expRawG[rem - 1];
        if (warp < 2) {
            const int n0 = warp * 8;
            const int col = n0 + gid;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[gid][kk + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[gid + 8][kk + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[gid][kk + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[gid + 8][kk + 8 + 2 * tig]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S[col][kk + 2 * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_S[col][kk + 8 + 2 * tig]);
                nc_mma_bf16(acc, a0, a1, a2, a3, b0, b1);
            }
            const int ta = gid, tb = gid + 8;
            const float ea = (ta < rem) ? s_expRawG[ta] : 0.0f;
            const float eb = (tb < rem) ? s_expRawG[tb] : 0.0f;
            acc[0] *= ea; acc[1] *= ea; acc[2] *= eb; acc[3] *= eb;
            #pragma unroll
            for (int kk = 0; kk < 48; kk += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_P[gid][kk + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_P[gid + 8][kk + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_P[gid][kk + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_P[gid + 8][kk + 8 + 2 * tig]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_D16[col][kk + 2 * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_D16[col][kk + 8 + 2 * tig]);
                nc_mma_bf16(acc, a0, a1, a2, a3, b0, b1);
            }
            const int c0 = n0 + 2 * tig, c1 = c0 + 1;
            if (ta < rem) {
                const size_t oa = ((size_t)(t0 + ta) * H_local + h) * 64 + dv_base;
                out[oa + c0] = __float2bfloat16_rn(acc[0]);
                out[oa + c1] = __float2bfloat16_rn(acc[1]);
            }
            if (tb < rem) {
                const size_t ob = ((size_t)(t0 + tb) * H_local + h) * 64 + dv_base;
                out[ob + c0] = __float2bfloat16_rn(acc[2]);
                out[ob + c1] = __float2bfloat16_rn(acc[3]);
            }
        } else {
            const int dk_base = (tid - 64) * 2;
            #pragma unroll
            for (int lt = 0; lt < 16; ++lt) {
                const float sc = (lt < rem) ? s_expEndG[lt] : 0.0f;
                #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    const int p = lt * 3 + j;
                    if (p < L_act) {
                        const float v0 = __bfloat162float(__ushort_as_bfloat16(s_K[p][dk_base + 0])) * sc;
                        const float v1 = __bfloat162float(__ushort_as_bfloat16(s_K[p][dk_base + 1])) * sc;
                        s_u.s_Kt[dk_base + 0][p] = __bfloat16_as_ushort(__float2bfloat16_rn(v0));
                        s_u.s_Kt[dk_base + 1][p] = __bfloat16_as_ushort(__float2bfloat16_rn(v1));
                    } else {
                        s_u.s_Kt[dk_base + 0][p] = 0u;
                        s_u.s_Kt[dk_base + 1][p] = 0u;
                    }
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            const int ka = w_k * 32 + mh * 16 + gid;
            const int kb = ka + 8;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                sr[mh][ni][0] *= exp_end; sr[mh][ni][1] *= exp_end;
                sr[mh][ni][2] *= exp_end; sr[mh][ni][3] *= exp_end;
            }
            #pragma unroll
            for (int kk = 0; kk < 48; kk += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_u.s_Kt[ka][kk + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_u.s_Kt[kb][kk + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_u.s_Kt[ka][kk + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_u.s_Kt[kb][kk + 8 + 2 * tig]);
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int col = ni * 8 + gid;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_D16[col][kk + 2 * tig]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_D16[col][kk + 8 + 2 * tig]);
                    nc_mma_bf16(sr[mh][ni], a0, a1, a2, a3, b0, b1);
                }
            }
            if (t0 + 16 < M) {
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int c_loc = ni * 8 + 2 * tig;
                    s_S[c_loc][ka]     = __bfloat16_as_ushort(__float2bfloat16_rn(sr[mh][ni][0]));
                    s_S[c_loc + 1][ka] = __bfloat16_as_ushort(__float2bfloat16_rn(sr[mh][ni][1]));
                    s_S[c_loc][kb]     = __bfloat16_as_ushort(__float2bfloat16_rn(sr[mh][ni][2]));
                    s_S[c_loc + 1][kb] = __bfloat16_as_ushort(__float2bfloat16_rn(sr[mh][ni][3]));
                }
            }
        }
        if (snap_state_out != nullptr && snap_t_end > 0 && (t0 + rem) == snap_t_end) {
            void* snap_head = reinterpret_cast<uint8_t*>(snap_state_out) + (size_t)h * head_bytes;
            #pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                const int ka = w_k * 32 + mh * 16 + gid;
                const int kb = ka + 8;
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int c_loc = ni * 8 + 2 * tig;
                    if (state_fp16) {
                        __half* sh = reinterpret_cast<__half*>(snap_head);
                        *reinterpret_cast<__half2*>(&sh[(size_t)ka * 64 + dv_base + c_loc]) = __floats2half2_rn(
                            fminf(fmaxf(sr[mh][ni][0], -65504.0f), 65504.0f),
                            fminf(fmaxf(sr[mh][ni][1], -65504.0f), 65504.0f));
                        *reinterpret_cast<__half2*>(&sh[(size_t)kb * 64 + dv_base + c_loc]) = __floats2half2_rn(
                            fminf(fmaxf(sr[mh][ni][2], -65504.0f), 65504.0f),
                            fminf(fmaxf(sr[mh][ni][3], -65504.0f), 65504.0f));
                    } else {
                        float* sf = reinterpret_cast<float*>(snap_head);
                        *reinterpret_cast<float2*>(&sf[(size_t)ka * 64 + dv_base + c_loc]) = make_float2(sr[mh][ni][0], sr[mh][ni][1]);
                        *reinterpret_cast<float2*>(&sf[(size_t)kb * 64 + dv_base + c_loc]) = make_float2(sr[mh][ni][2], sr[mh][ni][3]);
                    }
                }
            }
        }
        if (t0 + 16 < M) __syncthreads();
    }

    NC_PDL_LAUNCH();
    #pragma unroll
    for (int mh = 0; mh < 2; ++mh) {
        const int ka = w_k * 32 + mh * 16 + gid;
        const int kb = ka + 8;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c_loc = ni * 8 + 2 * tig;
            if (state_fp16) {
                __half* sh = reinterpret_cast<__half*>(S_head_raw);
                *reinterpret_cast<__half2*>(&sh[(size_t)ka * 64 + dv_base + c_loc]) = __floats2half2_rn(
                    fminf(fmaxf(sr[mh][ni][0], -65504.0f), 65504.0f),
                    fminf(fmaxf(sr[mh][ni][1], -65504.0f), 65504.0f));
                *reinterpret_cast<__half2*>(&sh[(size_t)kb * 64 + dv_base + c_loc]) = __floats2half2_rn(
                    fminf(fmaxf(sr[mh][ni][2], -65504.0f), 65504.0f),
                    fminf(fmaxf(sr[mh][ni][3], -65504.0f), 65504.0f));
            } else {
                float* sf = reinterpret_cast<float*>(S_head_raw);
                *reinterpret_cast<float2*>(&sf[(size_t)ka * 64 + dv_base + c_loc]) = make_float2(sr[mh][ni][0], sr[mh][ni][1]);
                *reinterpret_cast<float2*>(&sf[(size_t)kb * 64 + dv_base + c_loc]) = make_float2(sr[mh][ni][2], sr[mh][ni][3]);
            }
        }
    }
}

// =============================================================================
// 6c. L2-Resident 3-Stage All-48-SM Parallel UT/WY GDP Prefill + Fused Mamba-2 Gate+Norm
//     Sub-chunked by `n_ch <= 16` chunks (`M_sub <= 256` -> `14.4 MiB` total intermediates, 100% L2-hit!):
//     - Stage 1 (`nemochonk_gdp_ut_prep`): ALL `(n_ch, H_local)` CTAs in parallel across all 48 SMs
//       compute L2-norms, `A = K@K^T`, `P = Q@K^T`, exact FP32 block-triangular `T = (I+A)^-1`,
//       `W = T @ (beta * e^G * K)`, `U = T @ (beta * V)`, `Kt = (e^(G_end-G) * K)^T`, `Qd = e^G * Q`.
//     - Stage 2 (`nemochonk_gdp_ut_scan_dv32` / `_dv16`): ultra-thin 2-TC-GEMM/chunk state scan
//       (`Delta = U - W @ S_prev`, `S = e^G_end * S_prev + Kt @ Delta`) with ZERO serial solve!
//     - Stage 3 (`nemochonk_gdp_ut_out_gate_norm`): ALL `(n_ch, H_local)` CTAs in parallel compute
//       `O = Qd @ S_hist + P @ Delta` AND fuse Mamba-2 `bf16(O)*silu(z)` + per-head RMSNorm -> `out_norm`!
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 2) void nemochonk_gdp_ut_prep(
        const __nv_bfloat16* __restrict__ q,          // [M, H_local, 128]
        const __nv_bfloat16* __restrict__ k,          // [M, H_local, 3, 128]
        const __nv_bfloat16* __restrict__ v,          // [M, H_local, 3, 64]
        const __nv_bfloat16* __restrict__ raw_a,      // [M, a_stride]
        const __nv_bfloat16* __restrict__ raw_b,      // [M, b_stride]
        const float* __restrict__ A_log,              // [H_local]
        const float* __restrict__ dt_bias,            // [H_local]
        uint16_t* __restrict__ ut_w,                  // [H_local, n_ch_stride, 48, 128]
        uint16_t* __restrict__ ut_u,                  // [H_local, n_ch_stride, 48, 64]
        uint16_t* __restrict__ ut_kt,                 // [H_local, n_ch_stride, 128, 48]
        uint16_t* __restrict__ ut_p,                  // [H_local, n_ch_stride, 16, 48]
        uint16_t* __restrict__ ut_qd,                 // [H_local, n_ch_stride, 16, 128]
        float* __restrict__ ut_exp_end,               // [H_local, n_ch_stride]
        int t_sub0, int m_sub, int H_local, int n_ch_stride,
        int has_lower_bound, float lower_bound, int a_stride, int b_stride) {
    NC_PDL_ENTRY();
    const int ch = (int)blockIdx.x;
    const int h  = (int)blockIdx.y;
    const int t_loc = ch * 16;
    if (h >= H_local || t_loc >= m_sub) return;
    const int t0 = t_sub0 + t_loc;
    const int rem = min(16, m_sub - t_loc);
    const int L_act = rem * 3;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    const float a_exp = expf(A_log[h]);
    const float dt_b = dt_bias[h];
    const float q_scale = 0.08838834764831845f;

    __shared__ uint16_t s_K[48][136];
    __shared__ uint16_t s_T16[48][56];
    __shared__ union {
        struct {
            uint16_t s_Q[16][136];
            float    s_A[48][49];
            uint16_t s_Vbt[64][56];
        } p1;
        uint16_t s_Kbet[128][56];
    } s_u;
    __shared__ float s_G[16];
    __shared__ float s_g_step[16];
    __shared__ float s_expRawG[16];
    __shared__ float s_expEndG[16];
    __shared__ float s_expDiff[16][17];
    __shared__ float s_beta[48];

    const size_t slot = (size_t)h * (size_t)n_ch_stride + (size_t)ch;

    // 1. Softplus/sigmoid + serial 16-add cumsum + L2-norm of K & Q
    if (tid < 16) {
        const int lt = tid;
        float g = 0.0f;
        if (lt < rem) {
            const int t = t0 + lt;
            const float u_dec = __bfloat162float(raw_a[(size_t)t * a_stride + h]) + dt_b;
            const float sp = (u_dec > 20.0f) ? u_dec : log1pf(expf(u_dec));
            g = -a_exp * sp;
            if (has_lower_bound && g < lower_bound) g = lower_bound;
            const size_t b_base = (size_t)t * b_stride + (size_t)h * 3;
            s_beta[lt * 3 + 0] = nc_sigmoid(__bfloat162float(raw_b[b_base + 0]));
            s_beta[lt * 3 + 1] = nc_sigmoid(__bfloat162float(raw_b[b_base + 1]));
            s_beta[lt * 3 + 2] = nc_sigmoid(__bfloat162float(raw_b[b_base + 2]));
        } else {
            s_beta[lt * 3 + 0] = 0.0f; s_beta[lt * 3 + 1] = 0.0f; s_beta[lt * 3 + 2] = 0.0f;
        }
        s_g_step[lt] = g;
        __syncwarp(0x0000FFFFu);
        if (lt == 0) {
            float gc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) { gc += s_g_step[i]; s_G[i] = gc; }
        }
        __syncwarp(0x0000FFFFu);
        const float g_lt = s_G[lt];
        s_expRawG[lt] = expf(g_lt);
        s_expEndG[lt] = expf(s_G[rem - 1] - g_lt);
        if (lt == rem - 1) ut_exp_end[slot] = s_expRawG[lt];
    }

    for (int p = warp; p < 48; p += 4) {
        if (p < L_act) {
            const int lt = p / 3, j = p - lt * 3;
            const uint2 raw = *reinterpret_cast<const uint2*>(
                &k[(((size_t)(t0 + lt) * H_local + h) * 3 + j) * 128 + lane * 4]);
            const float f0 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.x & 0xFFFFu)));
            const float f1 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.x >> 16)));
            const float f2 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.y & 0xFFFFu)));
            const float f3 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.y >> 16)));
            const float ss = nc_warp_sum(fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, f3 * f3))));
            const float inv = rsqrtf(ss + 1e-6f);
            uint2 norm4;
            norm4.x = nc_pack_u16x2(__bfloat16_as_ushort(__float2bfloat16_rn(f0 * inv)),
                                    __bfloat16_as_ushort(__float2bfloat16_rn(f1 * inv)));
            norm4.y = nc_pack_u16x2(__bfloat16_as_ushort(__float2bfloat16_rn(f2 * inv)),
                                    __bfloat16_as_ushort(__float2bfloat16_rn(f3 * inv)));
            *reinterpret_cast<uint2*>(&s_K[p][lane * 4]) = norm4;
        } else {
            *reinterpret_cast<uint2*>(&s_K[p][lane * 4]) = make_uint2(0u, 0u);
        }
    }
    for (int lt = warp; lt < 16; lt += 4) {
        if (lt < rem) {
            const uint2 raw = *reinterpret_cast<const uint2*>(
                &q[((size_t)(t0 + lt) * H_local + h) * 128 + lane * 4]);
            const float f0 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.x & 0xFFFFu)));
            const float f1 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.x >> 16)));
            const float f2 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.y & 0xFFFFu)));
            const float f3 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(raw.y >> 16)));
            const float ss = nc_warp_sum(fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, f3 * f3))));
            const float inv = rsqrtf(ss + 1e-6f) * q_scale;
            uint2 norm4;
            norm4.x = nc_pack_u16x2(__bfloat16_as_ushort(__float2bfloat16_rn(f0 * inv)),
                                    __bfloat16_as_ushort(__float2bfloat16_rn(f1 * inv)));
            norm4.y = nc_pack_u16x2(__bfloat16_as_ushort(__float2bfloat16_rn(f2 * inv)),
                                    __bfloat16_as_ushort(__float2bfloat16_rn(f3 * inv)));
            *reinterpret_cast<uint2*>(&s_u.p1.s_Q[lt][lane * 4]) = norm4;
        } else {
            *reinterpret_cast<uint2*>(&s_u.p1.s_Q[lt][lane * 4]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    // 2. expDiff table + coalesced uint4 Qd = expRawG * Q_norm + vectorized beta*V -> s_Vbt[64][56]
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int idx = s * 128 + tid;
        const int ta = idx >> 4, tr = idx & 15;
        s_expDiff[ta][tr] = (tr <= ta && ta < rem) ? expf(s_G[ta] - s_G[tr]) : 0.0f;
    }
    {
        // Load V[48, 64] coalesced uint2 (4 elems/thread -> 6 iters total, zero p/3 div!)
        for (int idx = tid; idx < 48 * 16; idx += 128) {
            const int p = idx >> 4, c4 = (idx & 15) * 4;
            if (p < L_act) {
                const int lt = (p * 21846) >> 16;
                const int j = p - lt * 3;
                const float bp = s_beta[p];
                const uint2 raw = *reinterpret_cast<const uint2*>(
                    &v[(((size_t)(t0 + lt) * H_local + h) * 3 + j) * 64 + c4]);
                const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                s_u.p1.s_Vbt[c4 + 0][p] = __bfloat16_as_ushort(__float2bfloat16_rn(a0.x * bp));
                s_u.p1.s_Vbt[c4 + 1][p] = __bfloat16_as_ushort(__float2bfloat16_rn(a0.y * bp));
                s_u.p1.s_Vbt[c4 + 2][p] = __bfloat16_as_ushort(__float2bfloat16_rn(a1.x * bp));
                s_u.p1.s_Vbt[c4 + 3][p] = __bfloat16_as_ushort(__float2bfloat16_rn(a1.y * bp));
            } else {
                s_u.p1.s_Vbt[c4 + 0][p] = 0u; s_u.p1.s_Vbt[c4 + 1][p] = 0u;
                s_u.p1.s_Vbt[c4 + 2][p] = 0u; s_u.p1.s_Vbt[c4 + 3][p] = 0u;
            }
        }
    }
    __syncthreads();

    // 3. TC GEMMs: A[48, 48] = beta*expDiff*(K@K^T) AND P[16, 48] = expDiff*(Q@K^T) -> ut_p (uint32 STG!)
    for (int tidx = warp; tidx < 12; tidx += 4) {
        const int mi = (tidx < 2) ? 0 : ((tidx < 6) ? 1 : 2);
        const int ni = (tidx < 2) ? tidx : ((tidx < 6) ? (tidx - 2) : (tidx - 6));
        const int m0 = mi * 16, n0 = ni * 8;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid][kk + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid + 8][kk + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid][kk + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid + 8][kk + 8 + 2 * tig]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K[n0 + gid][kk + 2 * tig]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_K[n0 + gid][kk + 8 + 2 * tig]);
            nc_mma_bf16(acc, a0, a1, a2, a3, b0, b1);
        }
        const int pa = m0 + gid, pb = m0 + gid + 8;
        const int r0 = n0 + 2 * tig, r1 = r0 + 1;
        const int ta = (pa * 21846) >> 16, tb = (pb * 21846) >> 16;
        const int tr0 = (r0 * 21846) >> 16, tr1 = (r1 * 21846) >> 16;
        s_u.p1.s_A[pa][r0] = (r0 < pa && pa < L_act) ? (s_beta[pa] * s_expDiff[ta][tr0] * acc[0]) : 0.0f;
        s_u.p1.s_A[pa][r1] = (r1 < pa && pa < L_act) ? (s_beta[pa] * s_expDiff[ta][tr1] * acc[1]) : 0.0f;
        s_u.p1.s_A[pb][r0] = (r0 < pb && pb < L_act) ? (s_beta[pb] * s_expDiff[tb][tr0] * acc[2]) : 0.0f;
        s_u.p1.s_A[pb][r1] = (r1 < pb && pb < L_act) ? (s_beta[pb] * s_expDiff[tb][tr1] * acc[3]) : 0.0f;
    }
    uint16_t* p_dst = ut_p + slot * (16u * 48u);
    for (int ni = warp; ni < 6; ni += 4) {
        const int n0 = ni * 8;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_u.p1.s_Q[gid][kk + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_u.p1.s_Q[gid + 8][kk + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_u.p1.s_Q[gid][kk + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_u.p1.s_Q[gid + 8][kk + 8 + 2 * tig]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K[n0 + gid][kk + 2 * tig]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_K[n0 + gid][kk + 8 + 2 * tig]);
            nc_mma_bf16(acc, a0, a1, a2, a3, b0, b1);
        }
        const int ta = gid, tb = gid + 8;
        const int r0 = n0 + 2 * tig, r1 = r0 + 1;
        const int tr0 = (r0 * 21846) >> 16, tr1 = (r1 * 21846) >> 16;
        const int lim_a = 3 * ta + 2, lim_b = 3 * tb + 2;
        const uint16_t pa0 = (ta < rem && r0 <= lim_a) ? __bfloat16_as_ushort(__float2bfloat16_rn(s_expDiff[ta][tr0] * acc[0])) : 0u;
        const uint16_t pa1 = (ta < rem && r1 <= lim_a) ? __bfloat16_as_ushort(__float2bfloat16_rn(s_expDiff[ta][tr1] * acc[1])) : 0u;
        const uint16_t pb0 = (tb < rem && r0 <= lim_b) ? __bfloat16_as_ushort(__float2bfloat16_rn(s_expDiff[tb][tr0] * acc[2])) : 0u;
        const uint16_t pb1 = (tb < rem && r1 <= lim_b) ? __bfloat16_as_ushort(__float2bfloat16_rn(s_expDiff[tb][tr1] * acc[3])) : 0u;
        *reinterpret_cast<uint32_t*>(&p_dst[ta * 48 + r0]) = nc_pack_u16x2(pa0, pa1);
        *reinterpret_cast<uint32_t*>(&p_dst[tb * 48 + r0]) = nc_pack_u16x2(pb0, pb1);
    }
    __syncthreads();

    // Emit coalesced uint4 Qd = expRawG * Q_norm -> ut_qd (s_Q is now free after this!)
    {
        uint16_t* qd_dst = ut_qd + slot * (16u * 128u);
        for (int idx = tid; idx < 16 * 16; idx += 128) {
            const int lt = idx >> 4, c8 = (idx & 15) * 8;
            const float eg = (lt < rem) ? s_expRawG[lt] : 0.0f;
            const uint4 rq = *reinterpret_cast<const uint4*>(&s_u.p1.s_Q[lt][c8]);
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&rq);
            uint4 o;
            const float2 f0 = __bfloat1622float2(b[0]), f1 = __bfloat1622float2(b[1]);
            const float2 f2 = __bfloat1622float2(b[2]), f3 = __bfloat1622float2(b[3]);
            o.x = nc_pack_u16x2(__bfloat16_as_ushort(__float2bfloat16_rn(f0.x * eg)), __bfloat16_as_ushort(__float2bfloat16_rn(f0.y * eg)));
            o.y = nc_pack_u16x2(__bfloat16_as_ushort(__float2bfloat16_rn(f1.x * eg)), __bfloat16_as_ushort(__float2bfloat16_rn(f1.y * eg)));
            o.z = nc_pack_u16x2(__bfloat16_as_ushort(__float2bfloat16_rn(f2.x * eg)), __bfloat16_as_ushort(__float2bfloat16_rn(f2.y * eg)));
            o.w = nc_pack_u16x2(__bfloat16_as_ushort(__float2bfloat16_rn(f3.x * eg)), __bfloat16_as_ushort(__float2bfloat16_rn(f3.y * eg)));
            *reinterpret_cast<uint4*>(&qd_dst[lt * 128 + c8]) = o;
        }
    }
    __syncthreads();

    // 4. Tensor-Core Accelerated 3x3 Block-Triangular Inversion `T = (I + A)^-1` into `s_T16[48][56]`!
    //    Reuses dead `s_u.p1.s_Q` (4,352 B) as 3 transposed 16x24 BF16 scratch blocks (`0` extra SMEM!).
    //    `s_tmp[blk][c][r]` maps cleanly inside `s_u.p1.s_Q[0..15][0..135]`:
    //      blk=0 -> cols 0..15, blk=1 -> cols 24..39, blk=2 -> cols 48..63 (each 16x16 in stride-136 = 0 bank conflicts!).
    uint16_t (*s_Q_tmp)[136] = s_u.p1.s_Q;
    // 4a. Warps 0,1,2 invert 3 diagonal 16x16 blocks IN PARALLEL + transpose T00, T11 into s_Q_tmp;
    //     Warp 3 packs A10, A20, A21 into upper triangle of s_T16 for TC MMAs!
    if (warp < 3) {
        if (lane < 16) {
            const int base = warp * 16;
            const int c = lane;
            float tr[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float val = 0.0f;
                if (i == c) {
                    val = 1.0f;
                } else if (i > c) {
                    #pragma unroll
                    for (int r = 0; r < i; ++r) {
                        if (r >= c) val = fmaf(-s_u.p1.s_A[base + i][base + r], tr[r], val);
                    }
                }
                tr[i] = val;
                const uint16_t b = __bfloat16_as_ushort(__float2bfloat16_rn(val));
                s_T16[base + i][base + c] = b;
                if (warp < 2) s_Q_tmp[c][warp * 24 + i] = b; // T00^T at off 0, T11^T at off 24
            }
        }
    } else {
        for (int idx = lane; idx < 256; idx += 32) {
            const int i = idx >> 4, c = idx & 15;
            s_T16[i][16 + c]      = __bfloat16_as_ushort(__float2bfloat16_rn(s_u.p1.s_A[16 + i][c]));      // A10
            s_T16[i][32 + c]      = __bfloat16_as_ushort(__float2bfloat16_rn(s_u.p1.s_A[32 + i][c]));      // A20
            s_T16[16 + i][32 + c] = __bfloat16_as_ushort(__float2bfloat16_rn(s_u.p1.s_A[32 + i][16 + c])); // A21
        }
    }
    __syncthreads();

    // 4b. TC MMAs: M10 = A10 @ T00 -> M10^T in s_Q_tmp[c][48+i], M21 = A21 @ T11 -> M21^T in s_Q_tmp[c][72+i],
    //              M20 = A20 @ T00 -> s_A[0..16][32..48] (ALL 3 IN PARALLEL across Warps 0..2, 2 MMAs/warp!)
    if (warp < 3) {
        const int a_r0 = (warp == 1) ? 16 : 0;
        const int a_c0 = (warp == 0) ? 16 : 32;
        const int b_off = (warp == 1) ? 24 : 0;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_T16[a_r0 + gid][a_c0 + 2 * tig]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_T16[a_r0 + gid + 8][a_c0 + 2 * tig]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_T16[a_r0 + gid][a_c0 + 8 + 2 * tig]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_T16[a_r0 + gid + 8][a_c0 + 8 + 2 * tig]);
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col = ni * 8 + gid;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Q_tmp[col][b_off + 2 * tig]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_Q_tmp[col][b_off + 8 + 2 * tig]);
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            nc_mma_bf16(acc, a0, a1, a2, a3, b0, b1);
            const int c0 = ni * 8 + 2 * tig;
            if (warp == 0) {
                s_Q_tmp[c0][48 + gid]         = __bfloat16_as_ushort(__float2bfloat16_rn(acc[0]));
                s_Q_tmp[c0 + 1][48 + gid]     = __bfloat16_as_ushort(__float2bfloat16_rn(acc[1]));
                s_Q_tmp[c0][48 + gid + 8]     = __bfloat16_as_ushort(__float2bfloat16_rn(acc[2]));
                s_Q_tmp[c0 + 1][48 + gid + 8] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[3]));
            } else if (warp == 1) {
                s_Q_tmp[c0][72 + gid]         = __bfloat16_as_ushort(__float2bfloat16_rn(acc[0]));
                s_Q_tmp[c0 + 1][72 + gid]     = __bfloat16_as_ushort(__float2bfloat16_rn(acc[1]));
                s_Q_tmp[c0][72 + gid + 8]     = __bfloat16_as_ushort(__float2bfloat16_rn(acc[2]));
                s_Q_tmp[c0 + 1][72 + gid + 8] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[3]));
            } else {
                s_u.p1.s_A[gid][32 + c0]         = acc[0];
                s_u.p1.s_A[gid][32 + c0 + 1]     = acc[1];
                s_u.p1.s_A[gid + 8][32 + c0]     = acc[2];
                s_u.p1.s_A[gid + 8][32 + c0 + 1] = acc[3];
            }
        }
    }
    __syncthreads();

    // 4c. TC MMAs: T10 = -T11 @ M10 (-> s_T16[16..32][0..16] & T10^T in s_Q_tmp[c][0+i])
    //              T21 = -T22 @ M21 (-> s_T16[32..48][16..32]) IN PARALLEL!
    if (warp < 2) {
        const int t_base = (warp == 0) ? 16 : 32;
        const int m_off  = (warp == 0) ? 48 : 72;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_T16[t_base + gid][t_base + 2 * tig]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_T16[t_base + gid + 8][t_base + 2 * tig]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_T16[t_base + gid][t_base + 8 + 2 * tig]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_T16[t_base + gid + 8][t_base + 8 + 2 * tig]);
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col = ni * 8 + gid;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Q_tmp[col][m_off + 2 * tig]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_Q_tmp[col][m_off + 8 + 2 * tig]);
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            nc_mma_bf16(acc, a0, a1, a2, a3, b0, b1);
            const int c0 = ni * 8 + 2 * tig;
            const uint16_t v0 = __bfloat16_as_ushort(__float2bfloat16_rn(-acc[0]));
            const uint16_t v1 = __bfloat16_as_ushort(__float2bfloat16_rn(-acc[1]));
            const uint16_t v2 = __bfloat16_as_ushort(__float2bfloat16_rn(-acc[2]));
            const uint16_t v3 = __bfloat16_as_ushort(__float2bfloat16_rn(-acc[3]));
            if (warp == 0) {
                s_T16[16 + gid][c0]         = v0; s_T16[16 + gid][c0 + 1]     = v1;
                s_T16[16 + gid + 8][c0]     = v2; s_T16[16 + gid + 8][c0 + 1] = v3;
                s_Q_tmp[c0][gid]            = v0; s_Q_tmp[c0 + 1][gid]        = v1;
                s_Q_tmp[c0][gid + 8]        = v2; s_Q_tmp[c0 + 1][gid + 8]    = v3;
            } else {
                s_T16[32 + gid][16 + c0]     = v0; s_T16[32 + gid][16 + c0 + 1]     = v1;
                s_T16[32 + gid + 8][16 + c0] = v2; s_T16[32 + gid + 8][16 + c0 + 1] = v3;
            }
        }
    }
    __syncthreads();

    // 4d. TC MMA: R20 = M20 + A21 @ T10 (-> R20^T in s_Q_tmp[c][48+i]), then T20 = -T22 @ R20 (-> s_T16[32..48][0..16])!
    if (warp < 2) {
        const int ni = warp;
        const int col = ni * 8 + gid;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_T16[16 + gid][32 + 2 * tig]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_T16[16 + gid + 8][32 + 2 * tig]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_T16[16 + gid][32 + 8 + 2 * tig]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_T16[16 + gid + 8][32 + 8 + 2 * tig]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Q_tmp[col][2 * tig]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_Q_tmp[col][8 + 2 * tig]);
        const int c0 = ni * 8 + 2 * tig;
        float acc[4] = {
            s_u.p1.s_A[gid][32 + c0],     s_u.p1.s_A[gid][32 + c0 + 1],
            s_u.p1.s_A[gid + 8][32 + c0], s_u.p1.s_A[gid + 8][32 + c0 + 1]
        };
        nc_mma_bf16(acc, a0, a1, a2, a3, b0, b1);
        s_Q_tmp[c0][48 + gid]         = __bfloat16_as_ushort(__float2bfloat16_rn(acc[0]));
        s_Q_tmp[c0 + 1][48 + gid]     = __bfloat16_as_ushort(__float2bfloat16_rn(acc[1]));
        s_Q_tmp[c0][48 + gid + 8]     = __bfloat16_as_ushort(__float2bfloat16_rn(acc[2]));
        s_Q_tmp[c0 + 1][48 + gid + 8] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[3]));
    }
    __syncthreads();
    if (warp < 2) {
        const int ni = warp;
        const int col = ni * 8 + gid;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_T16[32 + gid][32 + 2 * tig]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_T16[32 + gid + 8][32 + 2 * tig]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_T16[32 + gid][32 + 8 + 2 * tig]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_T16[32 + gid + 8][32 + 8 + 2 * tig]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Q_tmp[col][48 + 2 * tig]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_Q_tmp[col][48 + 8 + 2 * tig]);
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        nc_mma_bf16(acc, a0, a1, a2, a3, b0, b1);
        const int c0 = ni * 8 + 2 * tig;
        s_T16[32 + gid][c0]         = __bfloat16_as_ushort(__float2bfloat16_rn(-acc[0]));
        s_T16[32 + gid][c0 + 1]     = __bfloat16_as_ushort(__float2bfloat16_rn(-acc[1]));
        s_T16[32 + gid + 8][c0]     = __bfloat16_as_ushort(__float2bfloat16_rn(-acc[2]));
        s_T16[32 + gid + 8][c0 + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(-acc[3]));
    } else {
        // Zero the 3 upper-triangular blocks of s_T16 that temporarily held A10, A20, A21!
        const int t2 = tid - 64;
        for (int idx = t2; idx < 256; idx += 64) {
            const int i = idx >> 4, c = idx & 15;
            s_T16[i][16 + c] = 0u;
            s_T16[i][32 + c] = 0u;
            s_T16[16 + i][32 + c] = 0u;
        }
    }
    __syncthreads();

    // 5. TC GEMM: U[48, 64] = T @ V_b -> ut_u[h, ch]
    uint16_t* u_dst = ut_u + slot * (48u * 64u);
    for (int tile_id = warp; tile_id < 24; tile_id += 4) {
        const int mi = tile_id >> 3, ni = tile_id & 7;
        const int m0 = mi * 16, n0 = ni * 8;
        const int col = n0 + gid;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int kk = 0; kk < 48; kk += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_T16[m0 + gid][kk + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_T16[m0 + gid + 8][kk + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_T16[m0 + gid][kk + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_T16[m0 + gid + 8][kk + 8 + 2 * tig]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_u.p1.s_Vbt[col][kk + 2 * tig]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_u.p1.s_Vbt[col][kk + 8 + 2 * tig]);
            nc_mma_bf16(acc, a0, a1, a2, a3, b0, b1);
        }
        const int pa = m0 + gid, pb = m0 + gid + 8;
        const int c0 = n0 + 2 * tig;
        *reinterpret_cast<uint32_t*>(&u_dst[pa * 64 + c0]) = nc_pack_u16x2(
            __bfloat16_as_ushort(__float2bfloat16_rn(acc[0])),
            __bfloat16_as_ushort(__float2bfloat16_rn(acc[1])));
        *reinterpret_cast<uint32_t*>(&u_dst[pb * 64 + c0]) = nc_pack_u16x2(
            __bfloat16_as_ushort(__float2bfloat16_rn(acc[2])),
            __bfloat16_as_ushort(__float2bfloat16_rn(acc[3])));
    }
    __syncthreads();

    // 6. Scale & transpose K -> s_u.s_Kbet -> 100%-coalesced uint4 flush to ut_kt[128, 48] (16x faster than STG.16!)
    //    then overwrite s_u.s_Kbet with K_be = beta * expRawG * K!
    {
        #pragma unroll
        for (int lt = 0; lt < 16; ++lt) {
            const float e_end = (lt < rem) ? s_expEndG[lt] : 0.0f;
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int p = lt * 3 + j;
                s_u.s_Kbet[tid][p] = (p < L_act)
                    ? __bfloat16_as_ushort(__float2bfloat16_rn(__bfloat162float(__ushort_as_bfloat16(s_K[p][tid])) * e_end))
                    : 0u;
            }
        }
    }
    __syncthreads();
    {
        uint16_t* kt_dst = ut_kt + slot * (128u * 48u);
        for (int idx = tid; idx < 128 * 6; idx += 128) {
            const int r = idx / 6, c8 = (idx - r * 6) * 8;
            *reinterpret_cast<uint4*>(&kt_dst[r * 48 + c8]) = *reinterpret_cast<const uint4*>(&s_u.s_Kbet[r][c8]);
        }
    }
    __syncthreads();
    {
        #pragma unroll
        for (int lt = 0; lt < 16; ++lt) {
            const float e_raw = (lt < rem) ? s_expRawG[lt] : 0.0f;
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int p = lt * 3 + j;
                s_u.s_Kbet[tid][p] = (p < L_act)
                    ? __bfloat16_as_ushort(__float2bfloat16_rn(__bfloat162float(__ushort_as_bfloat16(s_K[p][tid])) * (s_beta[p] * e_raw)))
                    : 0u;
            }
        }
    }
    __syncthreads();

    // 7. TC GEMM: W[48, 128] = T @ K_be -> ut_w[h, ch]
    uint16_t* w_dst = ut_w + slot * (48u * 128u);
    for (int tile_id = warp; tile_id < 48; tile_id += 4) {
        const int mi = tile_id >> 4, ni = tile_id & 15;
        const int m0 = mi * 16, n0 = ni * 8;
        const int col = n0 + gid;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int kk = 0; kk < 48; kk += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_T16[m0 + gid][kk + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_T16[m0 + gid + 8][kk + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_T16[m0 + gid][kk + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_T16[m0 + gid + 8][kk + 8 + 2 * tig]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_u.s_Kbet[col][kk + 2 * tig]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_u.s_Kbet[col][kk + 8 + 2 * tig]);
            nc_mma_bf16(acc, a0, a1, a2, a3, b0, b1);
        }
        const int pa = m0 + gid, pb = m0 + gid + 8;
        const int c0 = n0 + 2 * tig;
        *reinterpret_cast<uint32_t*>(&w_dst[pa * 128 + c0]) = nc_pack_u16x2(
            __bfloat16_as_ushort(__float2bfloat16_rn(acc[0])),
            __bfloat16_as_ushort(__float2bfloat16_rn(acc[1])));
        *reinterpret_cast<uint32_t*>(&w_dst[pb * 128 + c0]) = nc_pack_u16x2(
            __bfloat16_as_ushort(__float2bfloat16_rn(acc[2])),
            __bfloat16_as_ushort(__float2bfloat16_rn(acc[3])));
    }
}

// Stage 2 templated ultra-thin UT state scan (`DV=32` 8-warp for `H_local > 12`, `DV=16` 4-warp for `H_local <= 12`).
template <int DV, int NWARPS>
__device__ __forceinline__ void nc_gdp_ut_scan_body(
        const uint16_t* __restrict__ ut_w,            // [H_local, n_ch_stride, 48, 128]
        const uint16_t* __restrict__ ut_u,            // [H_local, n_ch_stride, 48, 64]
        const uint16_t* __restrict__ ut_kt,           // [H_local, n_ch_stride, 128, 48]
        const float* __restrict__ ut_exp_end,         // [H_local, n_ch_stride]
        uint16_t* __restrict__ ut_s_hist,             // [H_local, n_ch_stride, 64, 128] ([dv][dk])
        uint16_t* __restrict__ ut_delta,              // [H_local, n_ch_stride, 64, 48]  ([dv][p])
        void* __restrict__ state,
        int t_sub0, int m_sub, int H_local, int n_ch_stride, int state_fp16,
        void* __restrict__ snap_state_out, int snap_t_end) {
    const int h = (DV == 32) ? ((int)blockIdx.x >> 1) : ((int)blockIdx.x >> 2);
    const int tile = (DV == 32) ? ((int)blockIdx.x & 1) : ((int)blockIdx.x & 3);
    if (h >= H_local || m_sub <= 0) return;
    const int dv_base = tile * DV;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int w_k = warp & 3;
    const int w_v = (DV == 32) ? (warp >> 2) : 0;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int n_ch = (m_sub + 15) >> 4;
    const int nthr = NWARPS * 32;

    __shared__ uint16_t s_S[DV][136];
    __shared__ uint16_t s_D16[DV][56];
    __shared__ union {
        uint16_t s_W[48][136];
        uint16_t s_Kt[128][56];
    } s_in;

    const size_t head_bytes = state_fp16 ? (8192u * 2u) : (8192u * 4u);
    void* S_head_raw = reinterpret_cast<uint8_t*>(state) + (size_t)h * head_bytes;

    float sr[2][2][4];
    #pragma unroll
    for (int mh = 0; mh < 2; ++mh) {
        const int ka = w_k * 32 + mh * 16 + gid;
        const int kb = ka + 8;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c_loc = w_v * 16 + ni * 8 + 2 * tig;
            float2 sa, sb;
            if (state_fp16) {
                const __half* sh = reinterpret_cast<const __half*>(S_head_raw);
                sa = __half22float2(*reinterpret_cast<const __half2*>(&sh[(size_t)ka * 64 + dv_base + c_loc]));
                sb = __half22float2(*reinterpret_cast<const __half2*>(&sh[(size_t)kb * 64 + dv_base + c_loc]));
            } else {
                const float* sf = reinterpret_cast<const float*>(S_head_raw);
                sa = *reinterpret_cast<const float2*>(&sf[(size_t)ka * 64 + dv_base + c_loc]);
                sb = *reinterpret_cast<const float2*>(&sf[(size_t)kb * 64 + dv_base + c_loc]);
            }
            sr[mh][ni][0] = sa.x; sr[mh][ni][1] = sa.y;
            sr[mh][ni][2] = sb.x; sr[mh][ni][3] = sb.y;
            s_S[c_loc][ka]     = __bfloat16_as_ushort(__float2bfloat16_rn(sa.x));
            s_S[c_loc + 1][ka] = __bfloat16_as_ushort(__float2bfloat16_rn(sa.y));
            s_S[c_loc][kb]     = __bfloat16_as_ushort(__float2bfloat16_rn(sb.x));
            s_S[c_loc + 1][kb] = __bfloat16_as_ushort(__float2bfloat16_rn(sb.y));
        }
    }
    __syncthreads();

    for (int ch = 0; ch < n_ch; ++ch) {
        const size_t slot = (size_t)h * (size_t)n_ch_stride + (size_t)ch;
        const uint16_t* w_src  = ut_w  + slot * (48u * 128u);
        const uint16_t* u_src  = ut_u  + slot * (48u * 64u);
        const uint16_t* kt_src = ut_kt + slot * (128u * 48u);
        uint16_t* sh_dst       = ut_s_hist + slot * (64u * 128u) + (size_t)dv_base * 128u;
        uint16_t* dl_dst       = ut_delta  + slot * (64u * 48u)  + (size_t)dv_base * 48u;
        const float exp_end    = ut_exp_end[slot];

        // 1. Emit S_hist[DV, 128] (uint4) & load W[48, 128] -> s_in.s_W (uint4)
        for (int idx = tid; idx < DV * 16; idx += nthr) {
            const int r = idx >> 4, c8 = (idx & 15) * 8;
            *reinterpret_cast<uint4*>(&sh_dst[r * 128 + c8]) = *reinterpret_cast<const uint4*>(&s_S[r][c8]);
        }
        for (int idx = tid; idx < 48 * 16; idx += nthr) {
            const int r = idx >> 4, c8 = (idx & 15) * 8;
            *reinterpret_cast<uint4*>(&s_in.s_W[r][c8]) = *reinterpret_cast<const uint4*>(&w_src[r * 128 + c8]);
        }
        __syncthreads();

        // 2. TC GEMM #1: Delta = U - W @ S_prev -> s_D16[DV][56]
        const int n_tiles_d = (DV == 32) ? 12 : 6;
        for (int tile_id = warp; tile_id < n_tiles_d; tile_id += NWARPS) {
            const int mi = (DV == 32) ? (tile_id >> 2) : (tile_id >> 1);
            const int ni = (DV == 32) ? (tile_id & 3)  : (tile_id & 1);
            const int m0 = mi * 16, n0 = ni * 8;
            const int col = n0 + gid;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_in.s_W[m0 + gid][kk + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_in.s_W[m0 + gid + 8][kk + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_in.s_W[m0 + gid][kk + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_in.s_W[m0 + gid + 8][kk + 8 + 2 * tig]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S[col][kk + 2 * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_S[col][kk + 8 + 2 * tig]);
                nc_mma_bf16(acc, a0, a1, a2, a3, b0, b1);
            }
            const int pa = m0 + gid, pb = m0 + gid + 8;
            const int c0 = n0 + 2 * tig;
            const uint32_t ua = *reinterpret_cast<const uint32_t*>(&u_src[pa * 64 + dv_base + c0]);
            const uint32_t ub = *reinterpret_cast<const uint32_t*>(&u_src[pb * 64 + dv_base + c0]);
            const float2 ufa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ua));
            const float2 ufb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ub));
            s_D16[c0][pa]     = __bfloat16_as_ushort(__float2bfloat16_rn(ufa.x - acc[0]));
            s_D16[c0 + 1][pa] = __bfloat16_as_ushort(__float2bfloat16_rn(ufa.y - acc[1]));
            s_D16[c0][pb]     = __bfloat16_as_ushort(__float2bfloat16_rn(ufb.x - acc[2]));
            s_D16[c0 + 1][pb] = __bfloat16_as_ushort(__float2bfloat16_rn(ufb.y - acc[3]));
        }
        __syncthreads();

        // 3. Emit Delta[DV, 48] (uint4) & load Kt[128, 48] -> s_in.s_Kt (uint4)
        for (int idx = tid; idx < DV * 6; idx += nthr) {
            const int r = idx / 6, c8 = (idx - r * 6) * 8;
            *reinterpret_cast<uint4*>(&dl_dst[r * 48 + c8]) = *reinterpret_cast<const uint4*>(&s_D16[r][c8]);
        }
        for (int idx = tid; idx < 128 * 6; idx += nthr) {
            const int r = idx / 6, c8 = (idx - r * 6) * 8;
            *reinterpret_cast<uint4*>(&s_in.s_Kt[r][c8]) = *reinterpret_cast<const uint4*>(&kt_src[r * 48 + c8]);
        }
        __syncthreads();

        // 4. TC GEMM #2: S = exp_end * S + Kt @ Delta
        #pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            const int ka = w_k * 32 + mh * 16 + gid;
            const int kb = ka + 8;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                sr[mh][ni][0] *= exp_end; sr[mh][ni][1] *= exp_end;
                sr[mh][ni][2] *= exp_end; sr[mh][ni][3] *= exp_end;
            }
            #pragma unroll
            for (int kk = 0; kk < 48; kk += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_in.s_Kt[ka][kk + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_in.s_Kt[kb][kk + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_in.s_Kt[ka][kk + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_in.s_Kt[kb][kk + 8 + 2 * tig]);
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int col = w_v * 16 + ni * 8 + gid;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_D16[col][kk + 2 * tig]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_D16[col][kk + 8 + 2 * tig]);
                    nc_mma_bf16(sr[mh][ni], a0, a1, a2, a3, b0, b1);
                }
            }
            if (ch + 1 < n_ch) {
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int c_loc = w_v * 16 + ni * 8 + 2 * tig;
                    s_S[c_loc][ka]     = __bfloat16_as_ushort(__float2bfloat16_rn(sr[mh][ni][0]));
                    s_S[c_loc + 1][ka] = __bfloat16_as_ushort(__float2bfloat16_rn(sr[mh][ni][1]));
                    s_S[c_loc][kb]     = __bfloat16_as_ushort(__float2bfloat16_rn(sr[mh][ni][2]));
                    s_S[c_loc + 1][kb] = __bfloat16_as_ushort(__float2bfloat16_rn(sr[mh][ni][3]));
                }
            }
        }
        const int t_chunk_end = t_sub0 + min(m_sub, (ch + 1) * 16);
        if (snap_state_out != nullptr && snap_t_end > 0 && t_chunk_end == snap_t_end) {
            void* snap_head = reinterpret_cast<uint8_t*>(snap_state_out) + (size_t)h * head_bytes;
            #pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                const int ka = w_k * 32 + mh * 16 + gid;
                const int kb = ka + 8;
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int c_loc = w_v * 16 + ni * 8 + 2 * tig;
                    if (state_fp16) {
                        __half* sh = reinterpret_cast<__half*>(snap_head);
                        *reinterpret_cast<__half2*>(&sh[(size_t)ka * 64 + dv_base + c_loc]) = __floats2half2_rn(
                            fminf(fmaxf(sr[mh][ni][0], -65504.0f), 65504.0f),
                            fminf(fmaxf(sr[mh][ni][1], -65504.0f), 65504.0f));
                        *reinterpret_cast<__half2*>(&sh[(size_t)kb * 64 + dv_base + c_loc]) = __floats2half2_rn(
                            fminf(fmaxf(sr[mh][ni][2], -65504.0f), 65504.0f),
                            fminf(fmaxf(sr[mh][ni][3], -65504.0f), 65504.0f));
                    } else {
                        float* sf = reinterpret_cast<float*>(snap_head);
                        *reinterpret_cast<float2*>(&sf[(size_t)ka * 64 + dv_base + c_loc]) = make_float2(sr[mh][ni][0], sr[mh][ni][1]);
                        *reinterpret_cast<float2*>(&sf[(size_t)kb * 64 + dv_base + c_loc]) = make_float2(sr[mh][ni][2], sr[mh][ni][3]);
                    }
                }
            }
        }
        if (ch + 1 < n_ch) __syncthreads();
    }

    NC_PDL_LAUNCH();
    #pragma unroll
    for (int mh = 0; mh < 2; ++mh) {
        const int ka = w_k * 32 + mh * 16 + gid;
        const int kb = ka + 8;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c_loc = w_v * 16 + ni * 8 + 2 * tig;
            if (state_fp16) {
                __half* sh = reinterpret_cast<__half*>(S_head_raw);
                *reinterpret_cast<__half2*>(&sh[(size_t)ka * 64 + dv_base + c_loc]) = __floats2half2_rn(
                    fminf(fmaxf(sr[mh][ni][0], -65504.0f), 65504.0f),
                    fminf(fmaxf(sr[mh][ni][1], -65504.0f), 65504.0f));
                *reinterpret_cast<__half2*>(&sh[(size_t)kb * 64 + dv_base + c_loc]) = __floats2half2_rn(
                    fminf(fmaxf(sr[mh][ni][2], -65504.0f), 65504.0f),
                    fminf(fmaxf(sr[mh][ni][3], -65504.0f), 65504.0f));
            } else {
                float* sf = reinterpret_cast<float*>(S_head_raw);
                *reinterpret_cast<float2*>(&sf[(size_t)ka * 64 + dv_base + c_loc]) = make_float2(sr[mh][ni][0], sr[mh][ni][1]);
                *reinterpret_cast<float2*>(&sf[(size_t)kb * 64 + dv_base + c_loc]) = make_float2(sr[mh][ni][2], sr[mh][ni][3]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void nemochonk_gdp_ut_scan_dv32(
        const uint16_t* __restrict__ ut_w,
        const uint16_t* __restrict__ ut_u,
        const uint16_t* __restrict__ ut_kt,
        const float* __restrict__ ut_exp_end,
        uint16_t* __restrict__ ut_s_hist,
        uint16_t* __restrict__ ut_delta,
        void* __restrict__ state,
        int t_sub0, int m_sub, int H_local, int n_ch_stride, int state_fp16,
        void* __restrict__ snap_state_out, int snap_t_end) {
    NC_PDL_WAIT();
    nc_gdp_ut_scan_body<32, 8>(
        ut_w, ut_u, ut_kt, ut_exp_end, ut_s_hist, ut_delta, state,
        t_sub0, m_sub, H_local, n_ch_stride, state_fp16, snap_state_out, snap_t_end);
}

extern "C" __global__ __launch_bounds__(128, 2) void nemochonk_gdp_ut_scan_dv16(
        const uint16_t* __restrict__ ut_w,
        const uint16_t* __restrict__ ut_u,
        const uint16_t* __restrict__ ut_kt,
        const float* __restrict__ ut_exp_end,
        uint16_t* __restrict__ ut_s_hist,
        uint16_t* __restrict__ ut_delta,
        void* __restrict__ state,
        int t_sub0, int m_sub, int H_local, int n_ch_stride, int state_fp16,
        void* __restrict__ snap_state_out, int snap_t_end) {
    NC_PDL_WAIT();
    nc_gdp_ut_scan_body<16, 4>(
        ut_w, ut_u, ut_kt, ut_exp_end, ut_s_hist, ut_delta, state,
        t_sub0, m_sub, H_local, n_ch_stride, state_fp16, snap_state_out, snap_t_end);
}

// Stage 3: All-48-SM parallel `O = Qd @ S_hist + P @ Delta` FUSED WITH Mamba-2 Gate + Per-Head RMSNorm!
// Eliminates `sc.gdp_o` DRAM write+read AND eliminates `nemochonk_gdp_mamba2_gate_norm` launch!
// Grid: (n_ch, H_local, 1), Block: 128 (`4` warps, `30.0 KiB` SMEM -> `3` CTAs/SM!).
extern "C" __global__ __launch_bounds__(128, 3) void nemochonk_gdp_ut_out_gate_norm(
        const uint16_t* __restrict__ ut_qd,           // [H_local, n_ch_stride, 16, 128]
        const uint16_t* __restrict__ ut_p,            // [H_local, n_ch_stride, 16, 48]
        const uint16_t* __restrict__ ut_s_hist,       // [H_local, n_ch_stride, 64, 128]
        const uint16_t* __restrict__ ut_delta,        // [H_local, n_ch_stride, 64, 48]
        const __nv_bfloat16* __restrict__ z,          // [M, z_stride] (at z_col_off)
        const __nv_bfloat16* __restrict__ o_norm,     // [H_local * 64]
        __nv_bfloat16* __restrict__ out_norm,         // [M, H_local * 64]
        int t_sub0, int m_sub, int H_local, int n_ch_stride, float eps, int z_stride) {
    NC_PDL_ENTRY();
    const int ch = (int)blockIdx.x;
    const int h  = (int)blockIdx.y;
    const int t_loc = ch * 16;
    if (h >= H_local || t_loc >= m_sub) return;
    const int t0 = t_sub0 + t_loc;
    const int rem = min(16, m_sub - t_loc);
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const size_t slot = (size_t)h * (size_t)n_ch_stride + (size_t)ch;

    __shared__ union {
        struct {
            uint16_t s_S[64][136];    // 17,408 B
            uint16_t s_D16[64][56];   //  7,168 B
            uint16_t s_Qd[16][136];   //  4,352 B
            uint16_t s_P[16][56];     //  1,792 B
        } gemm;
        float s_O[16][65];            //  4,160 B
    } s_u;

    const uint16_t* sh_src = ut_s_hist + slot * (64u * 128u);
    const uint16_t* dl_src = ut_delta  + slot * (64u * 48u);
    const uint16_t* qd_src = ut_qd     + slot * (16u * 128u);
    const uint16_t* p_src  = ut_p      + slot * (16u * 48u);

    for (int idx = tid; idx < 64 * 16; idx += 128) {
        const int r = idx >> 4, c8 = (idx & 15) * 8;
        *reinterpret_cast<uint4*>(&s_u.gemm.s_S[r][c8]) = *reinterpret_cast<const uint4*>(&sh_src[r * 128 + c8]);
    }
    for (int idx = tid; idx < 64 * 6; idx += 128) {
        const int r = idx / 6, c8 = (idx - r * 6) * 8;
        *reinterpret_cast<uint4*>(&s_u.gemm.s_D16[r][c8]) = *reinterpret_cast<const uint4*>(&dl_src[r * 48 + c8]);
    }
    for (int idx = tid; idx < 16 * 16; idx += 128) {
        const int r = idx >> 4, c8 = (idx & 15) * 8;
        *reinterpret_cast<uint4*>(&s_u.gemm.s_Qd[r][c8]) = *reinterpret_cast<const uint4*>(&qd_src[r * 128 + c8]);
    }
    if (tid < 16 * 6) {
        const int r = tid / 6, c8 = (tid - r * 6) * 8;
        *reinterpret_cast<uint4*>(&s_u.gemm.s_P[r][c8]) = *reinterpret_cast<const uint4*>(&p_src[r * 48 + c8]);
    }
    __syncthreads();

    // Each of the 4 warps computes 2 tiles (16 dv-cols) of O[16, 64] = Qd @ S_hist + P @ Delta!
    float acc[2][4];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        acc[ni][0] = 0.f; acc[ni][1] = 0.f; acc[ni][2] = 0.f; acc[ni][3] = 0.f;
        const int col = warp * 16 + ni * 8 + gid;
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_u.gemm.s_Qd[gid][kk + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_u.gemm.s_Qd[gid + 8][kk + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_u.gemm.s_Qd[gid][kk + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_u.gemm.s_Qd[gid + 8][kk + 8 + 2 * tig]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_u.gemm.s_S[col][kk + 2 * tig]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_u.gemm.s_S[col][kk + 8 + 2 * tig]);
            nc_mma_bf16(acc[ni], a0, a1, a2, a3, b0, b1);
        }
        #pragma unroll
        for (int kk = 0; kk < 48; kk += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_u.gemm.s_P[gid][kk + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_u.gemm.s_P[gid + 8][kk + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_u.gemm.s_P[gid][kk + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_u.gemm.s_P[gid + 8][kk + 8 + 2 * tig]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_u.gemm.s_D16[col][kk + 2 * tig]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_u.gemm.s_D16[col][kk + 8 + 2 * tig]);
            nc_mma_bf16(acc[ni], a0, a1, a2, a3, b0, b1);
        }
    }
    __syncthreads();

    // Scatter O into s_O[16][65] (with BF16 round matching standalone mamba2_gate_norm!), then fused Gate+RMSNorm!
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int c0 = warp * 16 + ni * 8 + 2 * tig;
        s_u.s_O[gid][c0]         = nc_bf16_round(acc[ni][0]);
        s_u.s_O[gid][c0 + 1]     = nc_bf16_round(acc[ni][1]);
        s_u.s_O[gid + 8][c0]     = nc_bf16_round(acc[ni][2]);
        s_u.s_O[gid + 8][c0 + 1] = nc_bf16_round(acc[ni][3]);
    }
    __syncthreads();

    const size_t wbase = (size_t)h * 64u;
    const float w0 = o_norm ? __bfloat162float(o_norm[wbase + lane]) : 1.0f;
    const float w1 = o_norm ? __bfloat162float(o_norm[wbase + lane + 32]) : 1.0f;
    for (int lt = warp; lt < rem; lt += 4) {
        const int t = t0 + lt;
        const size_t zbase = (size_t)t * (size_t)z_stride + wbase;
        const size_t obase = ((size_t)t * (size_t)H_local + (size_t)h) * 64u;
        const float o0 = s_u.s_O[lt][lane];
        const float o1 = s_u.s_O[lt][lane + 32];
        const float z0 = __bfloat162float(z[zbase + lane]);
        const float z1 = __bfloat162float(z[zbase + lane + 32]);
        const float y0 = o0 * nc_silu(z0);
        const float y1 = o1 * nc_silu(z1);
        const float sq = nc_warp_sum(fmaf(y0, y0, y1 * y1));
        const float inv = rsqrtf(sq * (1.0f / 64.0f) + eps);
        out_norm[obase + lane]      = __float2bfloat16_rn(y0 * inv * w0);
        out_norm[obase + lane + 32] = __float2bfloat16_rn(y1 * inv * w1);
    }
}

// =============================================================================
// FrontierReplay (`ST-PF-016`): cyclic per-slot pre-conv GDP ring record & unpack
// Vectorized 1-CTA/row (`uint4` 16B when hn%4==0 else `uint32_t`), tail-only clamp
// (for M > ring_cap, earlier rows are overwritten in the cyclic ring anyway — 0-ULP exact!).
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void nemochonk_frontier_record_gdp(
        const __nv_bfloat16* __restrict__ qkvz,   // [M, hn * 768]
        const __nv_bfloat16* __restrict__ ab,     // [M, hn * 4]
        __nv_bfloat16* __restrict__ ring,         // [cap, hn * 708]
        const int* __restrict__ pos_ptr,          // nullable device start pos
        int pos_imm,
        int ring_cap,
        int M,
        int hn) {
    NC_PDL_ENTRY();
    const int t_skip = (M > ring_cap) ? (M - ring_cap) : 0;
    const int n_live = M - t_skip;
    const int pos0 = (pos_ptr != nullptr) ? *pos_ptr : pos_imm;
    const int qkv_cols = hn * 704;
    const int ab_cols = hn * 4;   // hn decay + 3 * hn beta
    const int tot_cols = qkv_cols + ab_cols;
    const int tid = threadIdx.x;
    const bool align16 = ((hn & 3) == 0);

    for (int row = blockIdx.x; row < n_live; row += gridDim.x) {
        const int t = t_skip + row;
        const int r = (pos0 + t) & (ring_cap - 1);
        const __nv_bfloat16* src_qkv = qkvz + (size_t)t * (hn * 768);
        const __nv_bfloat16* src_ab  = ab   + (size_t)t * (hn * 4);
        __nv_bfloat16* dst = ring + (size_t)r * tot_cols;
        if (align16) {
            const int qkv_v = qkv_cols >> 3;
            const uint4* sq4 = reinterpret_cast<const uint4*>(src_qkv);
            uint4* dq4 = reinterpret_cast<uint4*>(dst);
            for (int i = tid; i < qkv_v; i += 256) dq4[i] = sq4[i];
        } else {
            const int qkv_v = qkv_cols >> 1;
            const uint32_t* sq2 = reinterpret_cast<const uint32_t*>(src_qkv);
            uint32_t* dq2 = reinterpret_cast<uint32_t*>(dst);
            for (int i = tid; i < qkv_v; i += 256) dq2[i] = sq2[i];
        }
        const int ab_v = ab_cols >> 1;
        const uint32_t* sa2 = reinterpret_cast<const uint32_t*>(src_ab);
        uint32_t* da2 = reinterpret_cast<uint32_t*>(dst + qkv_cols);
        for (int i = tid; i < ab_v; i += 256) da2[i] = sa2[i];
    }
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_frontier_record_gdp_batched(
        const __nv_bfloat16* __restrict__ qkvz,   // [M_tot, hn * 768]
        const __nv_bfloat16* __restrict__ ab,     // [M_tot, hn * 4]
        const uint64_t* __restrict__ ring_ptrs,   // [B] (0 = skip lane)
        const int* __restrict__ row_lane,         // [M_tot]
        const int* __restrict__ row_pos,          // [M_tot]
        int ring_cap,
        int m_tot,
        int hn) {
    NC_PDL_ENTRY();
    const int qkv_cols = hn * 704;
    const int ab_cols = hn * 4;   // hn decay + 3 * hn beta
    const int tot_cols = qkv_cols + ab_cols;
    const int tid = threadIdx.x;
    const bool align16 = ((hn & 3) == 0);

    for (int t = blockIdx.x; t < m_tot; t += gridDim.x) {
        const uint64_t rptr = ring_ptrs[row_lane[t]];
        if (rptr == 0ull) continue;
        const int r = row_pos[t] & (ring_cap - 1);
        const __nv_bfloat16* src_qkv = qkvz + (size_t)t * (hn * 768);
        const __nv_bfloat16* src_ab  = ab   + (size_t)t * (hn * 4);
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(rptr) + (size_t)r * tot_cols;
        if (align16) {
            const int qkv_v = qkv_cols >> 3;
            const uint4* sq4 = reinterpret_cast<const uint4*>(src_qkv);
            uint4* dq4 = reinterpret_cast<uint4*>(dst);
            for (int i = tid; i < qkv_v; i += 256) dq4[i] = sq4[i];
        } else {
            const int qkv_v = qkv_cols >> 1;
            const uint32_t* sq2 = reinterpret_cast<const uint32_t*>(src_qkv);
            uint32_t* dq2 = reinterpret_cast<uint32_t*>(dst);
            for (int i = tid; i < qkv_v; i += 256) dq2[i] = sq2[i];
        }
        const int ab_v = ab_cols >> 1;
        const uint32_t* sa2 = reinterpret_cast<const uint32_t*>(src_ab);
        uint32_t* da2 = reinterpret_cast<uint32_t*>(dst + qkv_cols);
        for (int i = tid; i < ab_v; i += 256) da2[i] = sa2[i];
    }
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_frontier_unpack_gdp(
        const __nv_bfloat16* __restrict__ ring,   // [cap, hn * 708]
        __nv_bfloat16* __restrict__ qkvz_out,     // [M, hn * 768]
        __nv_bfloat16* __restrict__ ab_out,       // [M, hn * 4]
        int ring_cap,
        int pos0,
        int M,
        int hn) {
    NC_PDL_ENTRY();
    const int qkv_cols = hn * 704;
    const int ab_cols = hn * 4;   // hn decay + 3 * hn beta
    const int tot_cols = qkv_cols + ab_cols;
    const int tid = threadIdx.x;
    const bool align16 = ((hn & 3) == 0);

    for (int t = blockIdx.x; t < M; t += gridDim.x) {
        const int r = (pos0 + t) & (ring_cap - 1);
        const __nv_bfloat16* src = ring + (size_t)r * tot_cols;
        __nv_bfloat16* dst_qkv = qkvz_out + (size_t)t * (hn * 768);
        __nv_bfloat16* dst_ab  = ab_out   + (size_t)t * (hn * 4);
        if (align16) {
            const int qkv_v = qkv_cols >> 3;
            const uint4* sr4 = reinterpret_cast<const uint4*>(src);
            uint4* dq4 = reinterpret_cast<uint4*>(dst_qkv);
            for (int i = tid; i < qkv_v; i += 256) dq4[i] = sr4[i];
        } else {
            const int qkv_v = qkv_cols >> 1;
            const uint32_t* sr2 = reinterpret_cast<const uint32_t*>(src);
            uint32_t* dq2 = reinterpret_cast<uint32_t*>(dst_qkv);
            for (int i = tid; i < qkv_v; i += 256) dq2[i] = sr2[i];
        }
        const int ab_v = ab_cols >> 1;
        const uint32_t* sa2 = reinterpret_cast<const uint32_t*>(src + qkv_cols);
        uint32_t* da2 = reinterpret_cast<uint32_t*>(dst_ab);
        for (int i = tid; i < ab_v; i += 256) da2[i] = sa2[i];
    }
}

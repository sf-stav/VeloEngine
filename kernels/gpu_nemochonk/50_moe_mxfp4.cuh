// =============================================================================
// kernels/gpu_nemochonk/50_moe_mxfp4.cuh — NemoChonk Native OCP MXFP4 MoE Suite
//   - Exact FP32 router projection (`gate.weight [512, D]`) + sigmoid_topk
//     supporting BOTH `bias_mode == 0` ("score": Nano `sigmoid(l) + bias`) and
//     `bias_mode == 1` ("logit": Flash `l + bias`), unbiased `sigmoid(l)` renorm
//     * `routed_scale` (`3.16`).
//   - Block-32 FP8 E4M3 + UE8M0 activation quantizers (plain + k-permuted wide).
//   - Blackwell `mma.m16n8k32.kind::mxf8f6f4.block_scale` 2-matrix clamped-ReLU^2
//     (`w1 [E, D_exp, D_lat]` -> `nc_clamped_relu2(x, clamp_c)` -> `w2 [E, D_lat, D_exp]`).
//   - Supports BOTH Inner-TP (slice % 32 == 0) and EP (`512` experts, optional buddy mirror).
//   - Post-combine weighted sum in `D_lat` + `routed_expert_norm` RMSNorm (both fused TP=1
//     and split TP>1 with single `[rows, D_lat]` AllReduce!).
//
// Zero `.local` stack frames, 100% `NC_PDL_ENTRY()`.
// =============================================================================
#pragma once

#define NC_MX_CODES_UNIT 256
#define NC_MX_SCALES_UNIT 64
#define NC_MX_TT 64
#define NC_MX_BROW 144
#define NC_MX_SW_TI 4
#define NC_MAX_EXPERTS 512

// ---- Helpers for Blackwell MXFP4 x FP8 m16n8k32 MMA -------------------------
__device__ __forceinline__ uint32_t nc_mx_lo4(uint32_t v) {
    return (v & 0x0F0F0F0Fu) << 2;
}

__device__ __forceinline__ uint32_t nc_mx_hi4(uint32_t v) {
    return (v >> 2) & 0x3C3C3C3Cu;
}

template <int BID>
__device__ __forceinline__ void nc_mx_mma(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
    // Always pass 0.0f for C and accumulate into full 24-bit IEEE-754 FP32 registers:
    // Blackwell mxf8f6f4 block_scale MMA truncates internal C accumulator mantissa (~13-14 bits),
    // whereas FP32 register FADD dual-issues alongside the Tensor Core pipe at ~0% cost and 0-ULP!
    asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {%15,0}, %16, {%15,0};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f), "r"(sfa), "n"(BID), "r"(sfb));
}

__device__ __forceinline__ void nc_mx_mma_v(
    int v, float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
    switch (v) {
    case 0:  nc_mx_mma<0>(d, a0, a1, a2, a3, b0, b1, sfa, sfb); break;
    case 1:  nc_mx_mma<1>(d, a0, a1, a2, a3, b0, b1, sfa, sfb); break;
    case 2:  nc_mx_mma<2>(d, a0, a1, a2, a3, b0, b1, sfa, sfb); break;
    default: nc_mx_mma<3>(d, a0, a1, a2, a3, b0, b1, sfa, sfb); break;
    }
}

__device__ __forceinline__ float nc_clamped_relu2_bf16(float x, float clamp_c) {
    return nc_bf16_round(nc_clamped_relu2(x, clamp_c));
}

__device__ __forceinline__ int nc_mx_kperm(int k) {
    return ((k & 15) >> 2) * 8 + (k >> 4) * 4 + (k & 3);
}

__device__ __forceinline__ void nc_mx_cp16(void* smem, const void* g, bool ok) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(smem);
    const int n = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sa), "l"(g), "r"(n));
}

__device__ __forceinline__ void nc_mx_cp4(void* smem, const void* g, bool ok) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(smem);
    const int n = ok ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(sa), "l"(g), "r"(n));
}

// ---- 1. Exact FP32 Multi-Row Tiled Router Projection + Sigmoid Top-K --------
// Grid: (ceil(E/8), ceil(rows/8), 1), Block: 256 (8 warps, 1 warp per expert).
template <int RM>
__device__ __forceinline__ void nc_router_proj_tile(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wr,
    float* __restrict__ logits,
    int r0, int nr, int rows, int E, int H, int e, int lane
) {
    const __nv_bfloat16* xp[RM];
    float acc[RM];
    #pragma unroll
    for (int m = 0; m < RM; ++m) {
        const int r = (m < nr) ? (r0 + m) : (rows - 1);
        xp[m] = x + (size_t)r * H;
        acc[m] = 0.0f;
    }
    if ((H & 7) == 0) {
        for (int c = lane * 8; c < H; c += 256) {
            const uint4 w4 = nc_ldw4_ef(wr + c);
            const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.x));
            const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.y));
            const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.z));
            const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.w));
            #pragma unroll
            for (int m = 0; m < RM; ++m) {
                const uint4 x4 = nc_lda4(xp[m] + c);
                const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.x));
                const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.y));
                const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.z));
                const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x4.w));
                float a = acc[m];
                a = __fmaf_rn(x0.x, w0.x, a);
                a = __fmaf_rn(x0.y, w0.y, a);
                a = __fmaf_rn(x1.x, w1.x, a);
                a = __fmaf_rn(x1.y, w1.y, a);
                a = __fmaf_rn(x2.x, w2.x, a);
                a = __fmaf_rn(x2.y, w2.y, a);
                a = __fmaf_rn(x3.x, w3.x, a);
                a = __fmaf_rn(x3.y, w3.y, a);
                acc[m] = a;
            }
        }
    } else {
        for (int c = lane * 2; c < H; c += 64) {
            const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(wr + c));
            #pragma unroll
            for (int m = 0; m < RM; ++m) {
                const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xp[m] + c));
                acc[m] = __fmaf_rn(xf.x, wf.x, acc[m]);
                acc[m] = __fmaf_rn(xf.y, wf.y, acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < RM; ++m) {
        const float sum = nc_warp_sum(acc[m]);
        if (lane == 0 && m < nr) {
            logits[(size_t)(r0 + m) * E + e] = sum;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) nemochonk_router_proj_f32(
    const __nv_bfloat16* __restrict__ x,        // [rows][H] BF16
    const __nv_bfloat16* __restrict__ gate_w_t, // [E][H] BF16
    float* __restrict__ logits,                 // [rows][E] F32
    int rows, int E, int H
) {
    NC_PDL_ENTRY();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = blockIdx.x * 8 + warp;
    const int r0 = blockIdx.y * 8;
    if (e >= E || r0 >= rows) return;
    const int nr = min(8, rows - r0);
    const __nv_bfloat16* wr = gate_w_t + (size_t)e * H;

    if (nr == 1) {
        nc_router_proj_tile<1>(x, wr, logits, r0, nr, rows, E, H, e, lane);
    } else if (nr <= 4) {
        nc_router_proj_tile<4>(x, wr, logits, r0, nr, rows, E, H, e, lane);
    } else {
        nc_router_proj_tile<8>(x, wr, logits, r0, nr, rows, E, H, e, lane);
    }
}

__device__ __forceinline__ uint32_t nc_bf16_to_tf32(uint16_t b16) {
    const float f = __bfloat162float(__ushort_as_bfloat16(b16));
    uint32_t tf;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(tf) : "f"(f));
    return tf;
}

// 0-ULP TF32 Tensor-Core router projection for `6 <= rows <= 32` (`ST-MOE-044`):
// since BF16 has 7 mantissa bits and TF32 has 10 mantissa bits, `cvt.rna.tf32.f32` is bit-exact!
// Grid: (ceil(E / 64), ceil(rows / 16), 1), Block: 256 (8 warps x 8 experts = 64 experts/CTA).
extern "C" __global__ void __launch_bounds__(256) nemochonk_router_proj_tf32_tc(
    const __nv_bfloat16* __restrict__ x,        // [rows][H] BF16
    const __nv_bfloat16* __restrict__ gate_w_t, // [E][H] BF16
    float* __restrict__ logits,                 // [rows][E] F32
    int rows, int E, int H
) {
    NC_PDL_ENTRY();
    __shared__ uint32_t s_x[16][16]; // 16 rows x 16 TF32 K-steps per chunk
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int r0 = (int)blockIdx.y * 16;
    const int e0 = (int)blockIdx.x * 64 + warp * 8;
    if (r0 >= rows) return;

    float d0[4] = {0.f, 0.f, 0.f, 0.f};
    const uint16_t* xu = reinterpret_cast<const uint16_t*>(x);
    const uint16_t* wu = reinterpret_cast<const uint16_t*>(gate_w_t);
    const bool e_valid = (e0 + gid < E);
    const uint16_t* wr = e_valid ? (wu + (size_t)(e0 + gid) * H) : wu;

    for (int k0 = 0; k0 < H; k0 += 16) {
        if (tid < 256) {
            const int rr = tid >> 4;
            const int kk = tid & 15;
            const int r = r0 + rr;
            const uint16_t b = (r < rows && (k0 + kk) < H) ? xu[(size_t)r * H + k0 + kk] : 0u;
            s_x[rr][kk] = nc_bf16_to_tf32(b);
        }
        __syncthreads();

        if (e_valid) {
            #pragma unroll
            for (int ks = 0; ks < 16; ks += 8) {
                if (k0 + ks < H) {
                    const uint32_t a0 = s_x[gid][ks + tig];
                    const uint32_t a1 = s_x[gid + 8][ks + tig];
                    const uint32_t a2 = s_x[gid][ks + 4 + tig];
                    const uint32_t a3 = s_x[gid + 8][ks + 4 + tig];
                    const int kw0 = k0 + ks + tig;
                    const int kw1 = kw0 + 4;
                    const uint32_t b0 = (kw0 < H) ? nc_bf16_to_tf32(__ldg(&wr[kw0])) : 0u;
                    const uint32_t b1 = (kw1 < H) ? nc_bf16_to_tf32(__ldg(&wr[kw1])) : 0u;
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
        }
        __syncthreads();
    }

    const int ra = r0 + gid, rb = r0 + gid + 8;
    const int ea = e0 + 2 * tig, eb = ea + 1;
    if (ra < rows) {
        if (ea < E) logits[(size_t)ra * E + ea] = d0[0];
        if (eb < E) logits[(size_t)ra * E + eb] = d0[1];
    }
    if (rb < rows) {
        if (ea < E) logits[(size_t)rb * E + ea] = d0[2];
        if (eb < E) logits[(size_t)rb * E + eb] = d0[3];
    }
}

// Deterministic FP32 sigmoid + bias top-K selection + unbiased renorm * routed_scale.
// Optional edge-protected adaptive routing (`k_min > 0 && k_min < top_k`): keeps at least `k_min`
// experts and retains additional experts until >=85% mass is captured and the next score drops.
// bias_mode == 0 ("score", Nano):  biased = sigmoid(logit) + bias
// bias_mode == 1 ("logit", Flash): biased = logit + bias
// Grid: rows, Block: 256 (supports E <= 512).
extern "C" __global__ void __launch_bounds__(256) nemochonk_router_sigmoid_topk(
    const float* __restrict__ logits,      // [rows][E] F32
    const float* __restrict__ router_bias, // [E] F32 (nullable)
    int* __restrict__ out_ids,             // [rows][top_k] int
    float* __restrict__ out_w,             // [rows][top_k] F32
    int rows, int E, int top_k, float routed_scale, int bias_mode, int k_min
) {
    NC_PDL_ENTRY();
    __shared__ float s_score[NC_MAX_EXPERTS];
    __shared__ float s_biased[NC_MAX_EXPERTS];
    __shared__ float s_red_v[8];
    __shared__ int   s_red_i[8];

    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* lr = logits + (size_t)row * E;

    for (int e = tid; e < E; e += 256) {
        const float lv = lr[e];
        const float sc = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-lv)));
        const float b  = router_bias ? router_bias[e] : 0.0f;
        s_score[e]  = sc;
        s_biased[e] = __fadd_rn((bias_mode == 0) ? sc : lv, b);
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        float bv = -INFINITY;
        int   bi = 0x7FFFFFFF;
        for (int e = tid; e < E; e += 256) {
            const float v = s_biased[e];
            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_red_v[warp] = bv; s_red_i[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float mv = s_red_v[0];
            int   mi = s_red_i[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_red_v[w] > mv || (s_red_v[w] == mv && s_red_i[w] < mi)) {
                    mv = s_red_v[w]; mi = s_red_i[w];
                }
            }
            out_ids[(size_t)row * top_k + k] = mi;
            out_w[(size_t)row * top_k + k]   = s_score[mi];
            s_biased[mi] = -INFINITY;
        }
        __syncthreads();
    }

    if (tid == 0) {
        int*   id_row = out_ids + (size_t)row * top_k;
        float* w_row  = out_w + (size_t)row * top_k;
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) sum = __fadd_rn(sum, w_row[k]);
        int k_keep = top_k;
        if (k_min > 0 && k_min < top_k && sum > 1e-20f) {
            float cum = 0.0f;
            const float s0 = w_row[0];
            for (int k = 0; k < top_k; ++k) {
                cum = __fadd_rn(cum, w_row[k]);
                if (k + 1 >= k_min && k + 1 < top_k) {
                    const float nxt = w_row[k + 1];
                    if (cum >= 0.85f * sum && (nxt < 0.72f * w_row[k] || nxt < 0.55f * s0)) {
                        k_keep = k + 1;
                        break;
                    }
                }
            }
            if (k_keep < top_k) {
                sum = 0.0f;
                for (int k = 0; k < k_keep; ++k) sum = __fadd_rn(sum, w_row[k]);
                for (int k = k_keep; k < top_k; ++k) {
                    id_row[k] = -1;
                    w_row[k] = 0.0f;
                }
            }
        }
        const float denom = fmaxf(sum, 1e-20f);
        for (int k = 0; k < k_keep; ++k) {
            w_row[k] = __fmul_rn(__fdiv_rn(w_row[k], denom), routed_scale);
        }
    }
}

// Opt-in zero-RAM dynamic RankCast prefill EP balancer (`--ep-rankcast prefill`, `ST-MOE-048`):
// Gently nudges tail-2 routes per token from overloaded EP groups toward near-tied peers so
// rank stragglers smooth out at `m >= 64` while keeping top-(K-2) primary routes untouched.
// Grid: 1, Block: 256.
extern "C" __global__ void __launch_bounds__(256) nemochonk_moe_router_rankcast_prefill(
    const float* __restrict__ logits,      // [rows][E] F32
    const float* __restrict__ router_bias, // [E] F32 (nullable)
    int* __restrict__ out_ids,             // [rows][top_k] int
    float* __restrict__ out_w,             // [rows][top_k] F32
    int rows, int E, int top_k, float routed_scale, int bias_mode,
    int ep_groups, int e_per_group
) {
    NC_PDL_ENTRY();
    if (blockIdx.x != 0 || ep_groups <= 1 || e_per_group <= 0 || top_k < 4 || rows < 16) return;
    __shared__ int s_load[16];
    const int tid = threadIdx.x;
    if (tid < 16) s_load[tid] = 0;
    __syncthreads();

    const int nr = rows * top_k;
    for (int i = tid; i < nr; i += 256) {
        const int g = out_ids[i];
        if (g >= 0 && g < E) {
            const int ow = min(g / e_per_group, ep_groups - 1);
            atomicAdd(&s_load[ow], 1);
        }
    }
    __syncthreads();
    if (tid != 0) return;

    const int avg = nr / ep_groups;
    const int hi_cap = avg + (avg >> 3) + 4;
    const int lo_cap = max(0, avg - 2);
    const int tail_beg = top_k - 2;
    for (int r = 0; r < rows; ++r) {
        int* ids_r = out_ids + (size_t)r * top_k;
        float* w_r = out_w + (size_t)r * top_k;
        const float* lr = logits + (size_t)r * E;
        for (int k = tail_beg; k < top_k; ++k) {
            const int cur = ids_r[k];
            if (cur < 0 || cur >= E) continue;
            const int cur_ow = min(cur / e_per_group, ep_groups - 1);
            if (s_load[cur_ow] <= hi_cap) continue;
            const float cur_lv = lr[cur];
            const float cur_sc = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-cur_lv)));
            const float cur_b = router_bias ? router_bias[cur] : 0.0f;
            const float cur_crit = (bias_mode == 0) ? (cur_sc + cur_b) : (cur_lv + cur_b);
            int best_e = -1;
            float best_crit = -1e30f;
            float best_sc = 0.0f;
            for (int e = 0; e < E; ++e) {
                const int ow = min(e / e_per_group, ep_groups - 1);
                if (s_load[ow] > lo_cap) continue;
                bool dup = false;
                for (int kk = 0; kk < top_k; ++kk) {
                    if (ids_r[kk] == e) { dup = true; break; }
                }
                if (dup) continue;
                const float lv = lr[e];
                const float sc = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-lv)));
                const float b = router_bias ? router_bias[e] : 0.0f;
                const float crit = (bias_mode == 0) ? (sc + b) : (lv + b);
                if (crit > best_crit) {
                    best_crit = crit;
                    best_e = e;
                    best_sc = sc;
                }
            }
            if (best_e >= 0 && (cur_crit - best_crit) <= 0.15f) {
                const int best_ow = min(best_e / e_per_group, ep_groups - 1);
                s_load[cur_ow] -= 1;
                s_load[best_ow] += 1;
                ids_r[k] = best_e;
                w_r[k] = best_sc;
            }
        }
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) sum += w_r[k];
        const float denom = fmaxf(sum, 1e-20f);
        for (int k = 0; k < top_k; ++k) w_r[k] = (w_r[k] / denom) * routed_scale;
    }
}

// ---- 2. Activation Quantizers (BF16 -> FP8 E4M3 + UE8M0 block-32) -----------
extern "C" __global__ void __launch_bounds__(256) nemochonk_mx_act_quant(
    const __nv_bfloat16* __restrict__ x, int ldx, int rows, int K,
    uint8_t* __restrict__ q, int ldq, uint8_t* __restrict__ s, int lds
) {
    NC_PDL_ENTRY();
    const int gw = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5), lane = threadIdx.x & 31;
    const int gpr = K >> 5;
    if (gw >= rows * gpr) return;
    const int row = gw / gpr, grp = gw - row * gpr;
    const float v = __bfloat162float(x[(size_t)row * ldx + grp * 32 + lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    amax = fmaxf(amax, 1e-4f);
    const float sc = nc_pow2_scale_e4m3(amax);
    q[(size_t)row * ldq + grp * 32 + lane] = nc_cvt_e4m3(v, sc);
    if (lane == 0) s[(size_t)row * lds + grp] = nc_e8m0_of(sc);
}

extern "C" __global__ void __launch_bounds__(256) nemochonk_mx_act_quant_p(
    const __nv_bfloat16* __restrict__ x, int ldx, int rows, int K,
    uint8_t* __restrict__ q, int ldq, uint8_t* __restrict__ s, int lds
) {
    NC_PDL_ENTRY();
    const int gw = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5), lane = threadIdx.x & 31;
    const int gpr = K >> 5;
    if (gw >= rows * gpr) return;
    const int row = gw / gpr, grp = gw - row * gpr;
    const float v = __bfloat162float(x[(size_t)row * ldx + grp * 32 + lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    amax = fmaxf(amax, 1e-4f);
    const float sc = nc_pow2_scale_e4m3(amax);
    q[(size_t)row * ldq + grp * 32 + nc_mx_kperm(lane)] = nc_cvt_e4m3(v, sc);
    if (lane == 0) s[(size_t)row * lds + grp] = nc_e8m0_of(sc);
}

// ---- 3. Grouped Route Plan (built ONCE per MoE layer into L2-resident scratch)
struct NcMxPlan {
    int n_dist;
    short e_of[NC_MX_MAXR];
    short dist_e[NC_MX_MAXR];
    short start[NC_MX_MAXR];
    short cnt[NC_MX_MAXR];
    short sorted[NC_MX_MAXR];
    unsigned char first[NC_MX_MAXR];
};

// Single-CTA global plan builder (`E <= 512`, `nr <= 320`).
// Supports Inner-TP (`e_first = 0, n_local = E`), plain EP (`e_first..e_first+n_local`),
// and optional Buddy-Mirrored EP (`slot_of_e != nullptr`, `short[512]` with `-1` = absent).
// Grid: 1, Block: 256.
extern "C" __global__ void __launch_bounds__(256) nemochonk_mx_build_plan_global(
    NcMxPlan* __restrict__ out_plan,
    const int* __restrict__ ids,
    int nr, int e_first, int n_local,
    const short* __restrict__ slot_of_e,           // nullable [512]: local slot or -1
    const unsigned char* __restrict__ owner_of_e,  // nullable [512]: primary owner rank
    const unsigned char* __restrict__ mirror_of_e, // nullable [512]: mirror rank or 0xFF
    int* __restrict__ route_local_slot,            // nullable [nr]: resolved local slot or -1
    int my_rank, int world
) {
    NC_PDL_ENTRY();
    __shared__ NcMxPlan P;
    __shared__ unsigned char s_hit[NC_MAX_EXPERTS];
    __shared__ unsigned char s_chosen[NC_MAX_EXPERTS];
    __shared__ short s_mir[NC_MAX_EXPERTS];
    __shared__ unsigned short s_load[16];
    __shared__ signed char s_par_r[16];
    __shared__ short s_par_e[16];
    __shared__ unsigned char s_q[16];
    const int tid = threadIdx.x, nth = blockDim.x;
    if (tid == 0) P.n_dist = 0;

    if (slot_of_e != nullptr) {
        for (int g = tid; g < NC_MAX_EXPERTS; g += nth) {
            s_hit[g] = 0;
            s_chosen[g] = 0xFFu;
        }
        if (tid < 16) s_load[tid] = 0;
        __syncthreads();
        if (tid == 0) {
            for (int r = 0; r < nr; ++r) {
                const int gid = ids[r];
                if (gid >= 0 && gid < NC_MAX_EXPERTS) s_hit[gid] = 1;
            }
            for (int g = 0; g < NC_MAX_EXPERTS; ++g) {
                if (s_hit[g] && mirror_of_e[g] == 0xFFu) {
                    const unsigned char ow = owner_of_e[g];
                    s_chosen[g] = ow;
                    if (ow < (unsigned char)world) s_load[ow] += 1;
                }
            }
            int n_mir = 0;
            for (int g = 0; g < NC_MAX_EXPERTS; ++g) {
                if (s_hit[g] && mirror_of_e[g] != 0xFFu) {
                    const unsigned char ow = owner_of_e[g];
                    const unsigned char mi = mirror_of_e[g];
                    const unsigned char pick = (s_load[mi] < s_load[ow]) ? mi : ow;
                    s_chosen[g] = pick;
                    s_mir[n_mir++] = (short)g;
                    if (pick < (unsigned char)world) s_load[pick] += 1;
                }
            }
            const int wlim = (world < 16) ? world : 16;
            if (n_mir > 0 && wlim >= 3) {
                for (int iter = 0; iter < 64; ++iter) {
                    unsigned short mx = 0;
                    for (int r = 0; r < wlim; ++r) {
                        if (s_load[r] > mx) mx = s_load[r];
                    }
                    if (mx <= 1) break;
                    bool improved = false;
                    for (int src = 0; src < wlim; ++src) {
                        if (s_load[src] != mx) continue;
                        for (int r = 0; r < wlim; ++r) {
                            s_par_r[r] = -1;
                            s_par_e[r] = -1;
                        }
                        s_par_r[src] = (signed char)src;
                        int qh = 0, qt = 0;
                        s_q[qt++] = (unsigned char)src;
                        int found = -1;
                        while (qh < qt && found < 0) {
                            const int u = (int)s_q[qh++];
                            for (int idx = 0; idx < n_mir; ++idx) {
                                const int g = (int)s_mir[idx];
                                if ((int)s_chosen[g] != u) continue;
                                const int ow = (int)owner_of_e[g];
                                const int mi = (int)mirror_of_e[g];
                                const int v = (u == ow) ? mi : ow;
                                if (v >= 0 && v < wlim && s_par_r[v] < 0) {
                                    s_par_r[v] = (signed char)u;
                                    s_par_e[v] = (short)g;
                                    if ((int)s_load[v] + 2 <= (int)mx) {
                                        found = v;
                                        break;
                                    }
                                    s_q[qt++] = (unsigned char)v;
                                }
                            }
                        }
                        if (found >= 0) {
                            int cur = found;
                            while (cur != src) {
                                const int u = (int)s_par_r[cur];
                                const int g = (int)s_par_e[cur];
                                s_chosen[g] = (unsigned char)cur;
                                s_load[u] -= 1;
                                s_load[cur] += 1;
                                cur = u;
                            }
                            improved = true;
                            break;
                        }
                    }
                    if (!improved) break;
                }
            }
        }
        __syncthreads();
        for (int r = tid; r < nr; r += nth) {
            const int gid = ids[r];
            int le = -1;
            if (gid >= 0 && gid < NC_MAX_EXPERTS && s_chosen[gid] == (unsigned char)my_rank) {
                const short sl = slot_of_e[gid];
                if (sl >= 0) le = (int)sl;
            }
            P.e_of[r] = (short)le;
            if (route_local_slot != nullptr) route_local_slot[r] = le;
        }
    } else {
        for (int r = tid; r < nr; r += nth) {
            const int gid = ids[r];
            const int e = (gid >= 0) ? (gid - e_first) : -1;
            const int le = (e >= 0 && e < n_local) ? e : -1;
            P.e_of[r] = (short)le;
            if (route_local_slot != nullptr) route_local_slot[r] = le;
        }
    }
    __syncthreads();
    for (int r = tid; r < nr; r += nth) {
        const int e = P.e_of[r];
        if (e < 0) { P.first[r] = 0; continue; }
        int lt = 0, eqb = 0;
        for (int s = 0; s < nr; ++s) {
            const int f = P.e_of[s];
            lt  += (f >= 0 && f < e);
            eqb += (s < r && f == e);
        }
        P.sorted[lt + eqb] = (short)r;
        P.first[r] = (eqb == 0) ? 1 : 0;
    }
    __syncthreads();
    for (int r = tid; r < nr; r += nth) {
        if (!P.first[r]) continue;
        const int e = P.e_of[r];
        int d = 0, st = 0, c = 0;
        for (int s = 0; s < nr; ++s) {
            const int f = P.e_of[s];
            d  += (P.first[s] && f < e);
            st += (f >= 0 && f < e);
            c  += (f == e);
        }
        P.dist_e[d] = (short)e;
        P.start[d]  = (short)st;
        P.cnt[d]    = (short)c;
    }
    __syncthreads();
    if (tid == 0) {
        int nd = 0;
        for (int r = 0; r < nr; ++r) nd += P.first[r];
        P.n_dist = nd;
        out_plan->n_dist = nd;
    }
    __syncthreads();
    const int nd = P.n_dist;
    for (int i = tid; i < nd; i += nth) {
        out_plan->dist_e[i] = P.dist_e[i];
        out_plan->start[i]  = P.start[i];
        out_plan->cnt[i]    = P.cnt[i];
    }
    for (int i = tid; i < nr; i += nth) {
        out_plan->sorted[i] = P.sorted[i];
    }
}

// Fused decode/verify (`rows <= 32`) single-CTA `sigmoid_topk + build_plan_global`.
// Grid: 1, Block: 256.
extern "C" __global__ void __launch_bounds__(256) nemochonk_router_topk_and_plan_global(
    const float* __restrict__ logits,      // [rows][E] F32
    const float* __restrict__ router_bias, // [E] F32 (nullable)
    int* __restrict__ out_ids,             // [rows][top_k] int
    float* __restrict__ out_w,             // [rows][top_k] F32
    int rows, int E, int top_k, float routed_scale, int bias_mode,
    NcMxPlan* __restrict__ out_plan,
    int e_first, int n_local,
    const short* __restrict__ slot_of_e,
    const unsigned char* __restrict__ owner_of_e,
    const unsigned char* __restrict__ mirror_of_e,
    int* __restrict__ route_local_slot,
    int my_rank, int world,
    int moe_budget, int moe_keep, int k_min
) {
    NC_PDL_ENTRY();
    // Register-resident warp-parallel multi-row router top-K (1 warp per row, 0 SMEM scans, 0 .local spills!)
    __shared__ float s_bias[NC_MAX_EXPERTS];
    __shared__ int   s_ids[NC_MX_MAXR];
    __shared__ float s_ew[NC_MAX_EXPERTS];
    __shared__ NcMxPlan P;
    __shared__ unsigned char s_hit[NC_MAX_EXPERTS];
    __shared__ unsigned char s_chosen[NC_MAX_EXPERTS];
    __shared__ short s_mir[NC_MAX_EXPERTS];
    __shared__ unsigned short s_load[16];
    __shared__ signed char s_par_r[16];
    __shared__ short s_par_e[16];
    __shared__ unsigned char s_q[16];

    const int tid = threadIdx.x, nth = blockDim.x, warp = tid >> 5, lane = tid & 31;
    const int nr = rows * top_k;

    // Preload router_bias ONCE into SMEM
    for (int e = tid; e < E; e += 256) {
        s_bias[e] = router_bias ? router_bias[e] : 0.0f;
    }
    __syncthreads();

    // Each of the 8 warps processes rows `warp, warp+8, ...` completely independently in registers!
    for (int row = warp; row < rows; row += 8) {
        const float* lr = logits + (size_t)row * E;
        float r_val[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int e = lane + (j << 5);
            if (e < E) {
                const float lv = lr[e];
                const float sc = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-lv)));
                r_val[j] = __fadd_rn((bias_mode == 0) ? sc : lv, s_bias[e]);
            } else {
                r_val[j] = -INFINITY;
            }
        }

        int*   id_sm  = s_ids + row * top_k;
        int*   id_out = out_ids + (size_t)row * top_k;
        float* w_row  = out_w   + (size_t)row * top_k;
        float  sum_w  = 0.0f;

        for (int k = 0; k < top_k; ++k) {
            float bv = -INFINITY;
            int   bi = 0x7FFFFFFF;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int e = lane + (j << 5);
                const float v = r_val[j];
                if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            // Broadcast winning expert ID from all lanes (already identical after xor-reduce!) and mask in registers!
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (bi == lane + (j << 5)) r_val[j] = -INFINITY;
            }
            if (lane == 0) {
                const float lv = lr[bi];
                const float sc = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-lv)));
                id_sm[k]  = bi;
                id_out[k] = bi;
                w_row[k]  = sc;
                sum_w     = __fadd_rn(sum_w, sc);
            }
        }

        if (lane == 0) {
            int k_keep = top_k;
            if (k_min > 0 && k_min < top_k && sum_w > 1e-20f) {
                float cum = 0.0f;
                const float s0 = w_row[0];
                for (int k = 0; k < top_k; ++k) {
                    cum = __fadd_rn(cum, w_row[k]);
                    if (k + 1 >= k_min && k + 1 < top_k) {
                        const float nxt = w_row[k + 1];
                        if (cum >= 0.85f * sum_w && (nxt < 0.72f * w_row[k] || nxt < 0.55f * s0)) {
                            k_keep = k + 1;
                            break;
                        }
                    }
                }
                if (k_keep < top_k) {
                    sum_w = 0.0f;
                    for (int k = 0; k < k_keep; ++k) sum_w = __fadd_rn(sum_w, w_row[k]);
                    for (int k = k_keep; k < top_k; ++k) {
                        id_sm[k] = -1;
                        id_out[k] = -1;
                        w_row[k] = 0.0f;
                    }
                }
            }
            const float denom = fmaxf(sum_w, 1e-20f);
            for (int k = 0; k < k_keep; ++k) {
                w_row[k] = __fmul_rn(__fdiv_rn(w_row[k], denom), routed_scale);
            }
        }
    }
    __syncthreads();

    // Opt-in ST-MOE-043 Verify-Only MoE Expert Budget (`--moe-budget`, strictly 0 / off by default!).
    if (moe_budget > 0 && rows > 1) {
        for (int e = tid; e < E; e += nth) {
            s_ew[e] = 0.0f;
            s_hit[e] = 0;
            s_chosen[e] = 0;
        }
        __syncthreads();
        if (tid == 0) {
            int n_dist_all = 0;
            for (int r = 0; r < rows; ++r) {
                for (int k = 0; k < top_k; ++k) {
                    const int gid = s_ids[r * top_k + k];
                    if (gid >= 0 && gid < E) {
                        if (!s_hit[gid]) { s_hit[gid] = 1; n_dist_all++; }
                        s_ew[gid] += out_w[(size_t)r * top_k + k];
                        if (k < moe_keep) s_chosen[gid] = 1;
                    }
                }
            }
            if (n_dist_all > moe_budget) {
                int kept = 0;
                for (int e = 0; e < E; ++e) {
                    if (s_chosen[e]) kept++;
                }
                while (kept < moe_budget) {
                    float best_w = -1.0f;
                    int best_e = -1;
                    for (int e = 0; e < E; ++e) {
                        if (s_hit[e] && !s_chosen[e] && s_ew[e] > best_w) {
                            best_w = s_ew[e];
                            best_e = e;
                        }
                    }
                    if (best_e < 0) break;
                    s_chosen[best_e] = 1;
                    kept++;
                }
                for (int r = 0; r < rows; ++r) {
                    float keep_sum = 0.0f;
                    for (int k = 0; k < top_k; ++k) {
                        const int gid = s_ids[r * top_k + k];
                        if (gid >= 0 && gid < E && s_chosen[gid]) {
                            keep_sum += out_w[(size_t)r * top_k + k];
                        } else {
                            s_ids[r * top_k + k] = -1;
                            out_ids[(size_t)r * top_k + k] = -1;
                            out_w[(size_t)r * top_k + k] = 0.0f;
                        }
                    }
                    if (keep_sum > 1e-20f) {
                        const float renorm = routed_scale / keep_sum;
                        for (int k = 0; k < top_k; ++k) {
                            if (s_ids[r * top_k + k] >= 0) {
                                out_w[(size_t)r * top_k + k] *= renorm;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) P.n_dist = 0;
    if (slot_of_e != nullptr) {
        for (int g = tid; g < NC_MAX_EXPERTS; g += nth) {
            s_hit[g] = 0;
            s_chosen[g] = 0xFFu;
        }
        if (tid < 16) s_load[tid] = 0;
        __syncthreads();
        if (tid == 0) {
            for (int r = 0; r < nr; ++r) {
                const int gid = s_ids[r];
                if (gid >= 0 && gid < NC_MAX_EXPERTS) s_hit[gid] = 1;
            }
            for (int g = 0; g < NC_MAX_EXPERTS; ++g) {
                if (s_hit[g] && mirror_of_e[g] == 0xFFu) {
                    const unsigned char ow = owner_of_e[g];
                    s_chosen[g] = ow;
                    if (ow < (unsigned char)world) s_load[ow] += 1;
                }
            }
            int n_mir = 0;
            for (int g = 0; g < NC_MAX_EXPERTS; ++g) {
                if (s_hit[g] && mirror_of_e[g] != 0xFFu) {
                    const unsigned char ow = owner_of_e[g];
                    const unsigned char mi = mirror_of_e[g];
                    const unsigned char pick = (s_load[mi] < s_load[ow]) ? mi : ow;
                    s_chosen[g] = pick;
                    s_mir[n_mir++] = (short)g;
                    if (pick < (unsigned char)world) s_load[pick] += 1;
                }
            }
            const int wlim = (world < 16) ? world : 16;
            if (n_mir > 0 && wlim >= 3) {
                for (int iter = 0; iter < 64; ++iter) {
                    unsigned short mx = 0;
                    for (int r = 0; r < wlim; ++r) {
                        if (s_load[r] > mx) mx = s_load[r];
                    }
                    if (mx <= 1) break;
                    bool improved = false;
                    for (int src = 0; src < wlim; ++src) {
                        if (s_load[src] != mx) continue;
                        for (int r = 0; r < wlim; ++r) {
                            s_par_r[r] = -1;
                            s_par_e[r] = -1;
                        }
                        s_par_r[src] = (signed char)src;
                        int qh = 0, qt = 0;
                        s_q[qt++] = (unsigned char)src;
                        int found = -1;
                        while (qh < qt && found < 0) {
                            const int u = (int)s_q[qh++];
                            for (int idx = 0; idx < n_mir; ++idx) {
                                const int g = (int)s_mir[idx];
                                if ((int)s_chosen[g] != u) continue;
                                const int ow = (int)owner_of_e[g];
                                const int mi = (int)mirror_of_e[g];
                                const int v = (u == ow) ? mi : ow;
                                if (v >= 0 && v < wlim && s_par_r[v] < 0) {
                                    s_par_r[v] = (signed char)u;
                                    s_par_e[v] = (short)g;
                                    if ((int)s_load[v] + 2 <= (int)mx) {
                                        found = v;
                                        break;
                                    }
                                    s_q[qt++] = (unsigned char)v;
                                }
                            }
                        }
                        if (found >= 0) {
                            int cur = found;
                            while (cur != src) {
                                const int u = (int)s_par_r[cur];
                                const int g = (int)s_par_e[cur];
                                s_chosen[g] = (unsigned char)cur;
                                s_load[u] -= 1;
                                s_load[cur] += 1;
                                cur = u;
                            }
                            improved = true;
                            break;
                        }
                    }
                    if (!improved) break;
                }
            }
        }
        __syncthreads();
        for (int r = tid; r < nr; r += nth) {
            const int gid = s_ids[r];
            int le = -1;
            if (gid >= 0 && gid < NC_MAX_EXPERTS && (int)s_chosen[gid] == my_rank) {
                const short sl = slot_of_e[gid];
                if (sl >= 0) le = (int)sl;
            }
            P.e_of[r] = (short)le;
            if (route_local_slot != nullptr) route_local_slot[r] = le;
        }
    } else {
        for (int r = tid; r < nr; r += nth) {
            const int gid = s_ids[r];
            const int e = (gid >= 0) ? (gid - e_first) : -1;
            const int le = (e >= 0 && e < n_local) ? e : -1;
            P.e_of[r] = (short)le;
            if (route_local_slot != nullptr) route_local_slot[r] = le;
        }
    }
    __syncthreads();
    for (int r = tid; r < nr; r += nth) {
        const int e = P.e_of[r];
        if (e < 0) { P.first[r] = 0; continue; }
        int lt = 0, eqb = 0;
        for (int s = 0; s < nr; ++s) {
            const int f = P.e_of[s];
            lt  += (f >= 0 && f < e);
            eqb += (s < r && f == e);
        }
        P.sorted[lt + eqb] = (short)r;
        P.first[r] = (eqb == 0) ? 1 : 0;
    }
    __syncthreads();
    for (int r = tid; r < nr; r += nth) {
        if (!P.first[r]) continue;
        const int e = P.e_of[r];
        int d = 0, st = 0, c = 0;
        for (int s = 0; s < nr; ++s) {
            const int f = P.e_of[s];
            d  += (P.first[s] && f < e);
            st += (f >= 0 && f < e);
            c  += (f == e);
        }
        P.dist_e[d] = (short)e;
        P.start[d]  = (short)st;
        P.cnt[d]    = (short)c;
    }
    __syncthreads();
    if (tid == 0) {
        int nd = 0;
        for (int r = 0; r < nr; ++r) nd += P.first[r];
        P.n_dist = nd;
        out_plan->n_dist = nd;
    }
    __syncthreads();
    const int nd = P.n_dist;
    for (int i = tid; i < nd; i += nth) {
        out_plan->dist_e[i] = P.dist_e[i];
        out_plan->start[i]  = P.start[i];
        out_plan->cnt[i]    = P.cnt[i];
    }
    for (int i = tid; i < nr; i += nth) {
        out_plan->sorted[i] = P.sorted[i];
    }
}

// ---- 4. Grouped Decode/Verify MXFP4 W1 (clamped ReLU^2 + act_quant) & W2 ----
struct NcMxUpArgs {
    const uint8_t* w;              // packed w1 ("mx1"), local expert 0
    unsigned long long e_stride;   // bytes per local expert
    unsigned long long mt_stride;  // bytes per 16-row m-tile
    const uint8_t* xq;             // e4m3 [rows][ldx] (D_lat)
    const uint8_t* xs;             // ue8m0 [rows][ldxs]
    const NcMxPlan* plan;          // prebuilt L2-resident NcMxPlan
    uint8_t* hq;                   // e4m3 [route][ldh]
    uint8_t* hs;                   // ue8m0 [route][ldhs]
    const unsigned long long* e_offs; // optional per-local-expert byte offsets (for tiered L1/prefill slabs)
    int rows, top_k, e_first, n_local;
    int nkb;                       // D_lat / 32
    int slice;                     // local D_exp slice (multiple of 32)
    int ldx, ldxs, ldh, ldhs;
    float clamp_c;                 // 16.0f
    int pad0;
};

struct NcMxDownArgs {
    const uint8_t* w;              // packed w2 ("mx1"), local expert 0
    unsigned long long e_stride;
    unsigned long long mt_stride;
    const uint8_t* hq;             // e4m3 [route][ldh]
    const uint8_t* hs;             // ue8m0 [route][ldhs]
    const NcMxPlan* plan;          // prebuilt L2-resident NcMxPlan
    float* route_out;              // f32 [route][D_lat]
    const unsigned long long* e_offs; // optional per-local-expert byte offsets (for tiered L1/prefill slabs)
    int rows, top_k, e_first, n_local;
    int nkb;                       // slice / 32
    int dim;                       // D_lat
    int ldh, ldhs;
};

static_assert(sizeof(NcMxUpArgs)   == 120, "NcMxUpArgs ABI");
static_assert(sizeof(NcMxDownArgs) == 96,  "NcMxDownArgs ABI");

template <int NT>
struct NcMxQuad {
    uint2 a[4];
    uint32_t b[NT][4][2];
    uint32_t sfa;
    uint32_t sfb[NT];
    int live_nt;
};

template <int NT>
__device__ __forceinline__ void nc_mx_load_quad(
    NcMxQuad<NT>& Q, const uint8_t* A, const uint8_t* As, int kq, int nkb,
    int lane, int g, int t, const uint8_t* (&brow_q)[NT], const uint8_t* (&brow_s)[NT], int live_nt
) {
    Q.live_nt = live_nt;
    Q.sfa = nc_ldw1_ef(As + (size_t)kq * NC_MX_SCALES_UNIT + (2 * g + (t & 1)) * 4);
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        const int kb = 4 * kq + v;
        Q.a[v] = (kb < nkb) ? nc_ldw2_ef(A + (size_t)kb * NC_MX_CODES_UNIT + lane * 8) : make_uint2(0u, 0u);
    }
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        if constexpr (NT > 1) { if (nt >= live_nt) break; }
        const uint8_t* bq = brow_q[nt];
        Q.sfb[nt] = bq ? nc_lda1(brow_s[nt] + 4 * kq) : 0u;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int kb = 4 * kq + v;
            const bool ok = (bq != nullptr && kb < nkb);
            Q.b[nt][v][0] = ok ? nc_lda1(bq + kb * 32 + 4 * t)      : 0u;
            Q.b[nt][v][1] = ok ? nc_lda1(bq + kb * 32 + 16 + 4 * t) : 0u;
        }
    }
}

template <int NT>
__device__ __forceinline__ void nc_mx_compute_quad(
    const NcMxQuad<NT>& Q, int kq, int nkb, float (&acc)[NT][4]
) {
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        if (4 * kq + v < nkb) {
            const uint32_t a0 = nc_mx_lo4(Q.a[v].x), a1 = nc_mx_hi4(Q.a[v].x);
            const uint32_t a2 = nc_mx_lo4(Q.a[v].y), a3 = nc_mx_hi4(Q.a[v].y);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                if constexpr (NT > 1) { if (nt >= Q.live_nt) break; }
                float dm[4];
                nc_mx_mma_v(v, dm, a0, a1, a2, a3, Q.b[nt][v][0], Q.b[nt][v][1], Q.sfa, Q.sfb[nt]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[nt][i] += dm[i];
            }
        }
    }
}

template <int NT>
__device__ __forceinline__ void nc_mx_up_g_body(const NcMxUpArgs& p) {
    __shared__ float red[2][NT * 8];
    const NcMxPlan* P = p.plan;
    const int n_dist = __ldg(&P->n_dist);
    if (n_dist <= 0) return;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int nq = p.slice >> 5, nkq = (p.nkb + 3) >> 2;
    const int nitems = n_dist * nq;

    for (int item = blockIdx.x; item < nitems; item += gridDim.x) {
        const int d = item / nq, q = item - d * nq;
        const int e = (int)__ldg(&P->dist_e[d]);
        const int c = (int)__ldg(&P->cnt[d]);
        const int st = (int)__ldg(&P->start[d]);
        const int j = 2 * q + warp;
        const size_t e_off = p.e_offs ? (size_t)__ldg(&p.e_offs[e]) : (size_t)e * p.e_stride;
        const uint8_t* A  = p.w + e_off + (size_t)j * p.mt_stride;
        const uint8_t* As = A + (size_t)p.nkb * NC_MX_CODES_UNIT;

        const uint8_t* bq[NT];
        const uint8_t* bs[NT];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int s = nt * 8 + g;
            const int row = (s < c) ? ((int)__ldg(&P->sorted[st + s]) / p.top_k) : -1;
            bq[nt] = (row >= 0) ? (p.xq + (size_t)row * p.ldx)  : nullptr;
            bs[nt] = (row >= 0) ? (p.xs + (size_t)row * p.ldxs) : nullptr;
        }
        const int live_nt = (c + 7) >> 3;
        float acc[NT][4];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;

        if constexpr (NT == 1 || NT == 2) {
            if (nkq > 0) {
                NcMxQuad<NT> Q0, Q1;
                nc_mx_load_quad<NT>(Q0, A, As, 0, p.nkb, lane, g, t, bq, bs, live_nt);
                int kq = 0;
                for (; kq + 1 < nkq; kq += 2) {
                    nc_mx_load_quad<NT>(Q1, A, As, kq + 1, p.nkb, lane, g, t, bq, bs, live_nt);
                    nc_mx_compute_quad<NT>(Q0, kq, p.nkb, acc);
                    if (kq + 2 < nkq) {
                        nc_mx_load_quad<NT>(Q0, A, As, kq + 2, p.nkb, lane, g, t, bq, bs, live_nt);
                    }
                    nc_mx_compute_quad<NT>(Q1, kq + 1, p.nkb, acc);
                }
                if (kq < nkq) {
                    nc_mx_compute_quad<NT>(Q0, kq, p.nkb, acc);
                }
            }
        } else {
            for (int kq = 0; kq < nkq; ++kq) {
                NcMxQuad<NT> Q;
                nc_mx_load_quad<NT>(Q, A, As, kq, p.nkb, lane, g, t, bq, bs, live_nt);
                nc_mx_compute_quad<NT>(Q, kq, p.nkb, acc);
            }
        }

        // Clamped ReLU^2 epilogue + block-32 act_quant across the 2 warps.
        float hlo[NT][2], hhi[NT][2];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int s = nt * 8 + 2 * t + i;
                const bool ok = (s < c);
                const float v0 = ok ? nc_clamped_relu2_bf16(acc[nt][i], p.clamp_c)     : 0.0f;
                const float v1 = ok ? nc_clamped_relu2_bf16(acc[nt][2 + i], p.clamp_c) : 0.0f;
                hlo[nt][i] = v0;
                hhi[nt][i] = v1;
                float am = fmaxf(fabsf(v0), fabsf(v1));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 16));
                if (g == 0) red[warp][s] = am;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int s = nt * 8 + 2 * t + i;
                if (s < c) {
                    const int r = (int)__ldg(&P->sorted[st + s]);
                    float am = fmaxf(fmaxf(red[0][s], red[1][s]), 1e-4f);
                    const float sc = nc_pow2_scale_e4m3(am);
                    const int c0 = q * 32 + warp * 16 + g;
                    p.hq[(size_t)r * p.ldh + c0]     = nc_cvt_e4m3(hlo[nt][i], sc);
                    p.hq[(size_t)r * p.ldh + c0 + 8] = nc_cvt_e4m3(hhi[nt][i], sc);
                    if (warp == 0 && g == 0) {
                        p.hs[(size_t)r * p.ldhs + q] = nc_e8m0_of(sc);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Parallelized across ALL `(d, j_pair)` tiles (2 warps/CTA = 32 output cols per CTA -> 320 CTAs
// across 48 SMs at m=1 for D_lat=1024, 0-ULP bit-exact to serial-d loop!).
template <int NT>
__device__ __forceinline__ void nc_mx_down_g_body(const NcMxDownArgs& p) {
    const NcMxPlan* P = p.plan;
    const int n_dist = __ldg(&P->n_dist);
    if (n_dist <= 0) return;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int n_jblocks = (p.dim + 31) >> 5; // 32 blocks of 32 cols for D_lat = 1024
    const int nkq = (p.nkb + 3) >> 2;
    const int nitems = n_dist * n_jblocks;

    for (int item = blockIdx.x; item < nitems; item += gridDim.x) {
        const int d = item / n_jblocks;
        const int jb = item - d * n_jblocks;
        const int j = jb * 2 + warp;
        if (j * 16 >= p.dim) continue;

        const int e = (int)__ldg(&P->dist_e[d]);
        const int c = (int)__ldg(&P->cnt[d]);
        const int st = (int)__ldg(&P->start[d]);
        const int live_nt = (c + 7) >> 3;
        const size_t e_off = p.e_offs ? (size_t)__ldg(&p.e_offs[e]) : (size_t)e * p.e_stride;
        const uint8_t* A  = p.w + e_off + (size_t)j * p.mt_stride;
        const uint8_t* As = A + (size_t)p.nkb * NC_MX_CODES_UNIT;

        const uint8_t* bq[NT];
        const uint8_t* bs[NT];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int s = nt * 8 + g;
            const int r = (s < c) ? (int)__ldg(&P->sorted[st + s]) : -1;
            bq[nt] = (r >= 0) ? (p.hq + (size_t)r * p.ldh)  : nullptr;
            bs[nt] = (r >= 0) ? (p.hs + (size_t)r * p.ldhs) : nullptr;
        }
        float acc[NT][4];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;

        if constexpr (NT == 1 || NT == 2) {
            if (nkq > 0) {
                NcMxQuad<NT> Q0, Q1;
                nc_mx_load_quad<NT>(Q0, A, As, 0, p.nkb, lane, g, t, bq, bs, live_nt);
                int kq = 0;
                for (; kq + 1 < nkq; kq += 2) {
                    nc_mx_load_quad<NT>(Q1, A, As, kq + 1, p.nkb, lane, g, t, bq, bs, live_nt);
                    nc_mx_compute_quad<NT>(Q0, kq, p.nkb, acc);
                    if (kq + 2 < nkq) {
                        nc_mx_load_quad<NT>(Q0, A, As, kq + 2, p.nkb, lane, g, t, bq, bs, live_nt);
                    }
                    nc_mx_compute_quad<NT>(Q1, kq + 1, p.nkb, acc);
                }
                if (kq < nkq) {
                    nc_mx_compute_quad<NT>(Q0, kq, p.nkb, acc);
                }
            }
        } else {
            for (int kq = 0; kq < nkq; ++kq) {
                NcMxQuad<NT> Q;
                nc_mx_load_quad<NT>(Q, A, As, kq, p.nkb, lane, g, t, bq, bs, live_nt);
                nc_mx_compute_quad<NT>(Q, kq, p.nkb, acc);
            }
        }

        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int s = nt * 8 + 2 * t + (i & 1);
                const int col = j * 16 + g + 8 * (i >> 1);
                if (s < c && col < p.dim) {
                    const int r = (int)__ldg(&P->sorted[st + s]);
                    p.route_out[(size_t)r * p.dim + col] = acc[nt][i];
                }
            }
        }
    }
}

#define NC_MX_GROUPED(NT, MIN_CTA) \
extern "C" __global__ void __launch_bounds__(64, MIN_CTA) nemochonk_mx_up_g##NT(const NcMxUpArgs p) { \
    NC_PDL_ENTRY(); \
    nc_mx_up_g_body<NT>(p); \
} \
extern "C" __global__ void __launch_bounds__(64, MIN_CTA) nemochonk_mx_down_g##NT(const NcMxDownArgs p) { \
    NC_PDL_ENTRY(); \
    nc_mx_down_g_body<NT>(p); \
}
NC_MX_GROUPED(1, 8)
NC_MX_GROUPED(2, 6)
NC_MX_GROUPED(3, 4)
NC_MX_GROUPED(4, 3)
#undef NC_MX_GROUPED

// ---- 5. Wide Prefill MXFP4 Plan / W1 / W2 (any M > 32) ----------------------
struct NcMxPlanWArgs {
    const int* ids;
    int* cnt;
    int* off;
    int* list;
    int* tile_e;
    int* tile_s;
    int* n_tiles;
    const short* slot_of_e;
    const unsigned char* owner_of_e;
    const unsigned char* mirror_of_e;
    int* route_local_slot;
    int rows, top_k, e_first, n_local;
    int max_tiles, tt, my_rank, world;
};

struct NcMxWideArgs {
    const uint8_t* w;
    unsigned long long e_stride, mt_stride;
    const uint8_t* aq;
    const uint8_t* as;
    const int* list;
    const int* off;
    const int* tile_e;
    const int* tile_s;
    const int* n_tiles;
    uint8_t* hq;
    uint8_t* hs;
    float* route_out;
    const unsigned long long* e_offs;
    int top_k, nkb, slice, dim;
    int lda, ldas, ldh, ldhs;
    float clamp_c;
    int pad0;
};
static_assert(sizeof(NcMxWideArgs) == 152, "NcMxWideArgs ABI");

extern "C" __global__ void __launch_bounds__(256) nemochonk_mx_plan_w(const NcMxPlanWArgs p) {
    NC_PDL_ENTRY();
    __shared__ int scnt[NC_MAX_EXPERTS];
    __shared__ int soff[NC_MAX_EXPERTS + 1];
    __shared__ int gcnt[NC_MAX_EXPERTS];
    __shared__ unsigned char s_chosen[NC_MAX_EXPERTS];
    __shared__ int s_load[16];
    const int tid = threadIdx.x, nr = p.rows * p.top_k;
    const int tt = (p.tt > 0) ? p.tt : NC_MX_TT;

    for (int e = tid; e < p.n_local; e += 256) scnt[e] = 0;
    if (p.slot_of_e != nullptr) {
        for (int g = tid; g < NC_MAX_EXPERTS; g += 256) {
            gcnt[g] = 0;
            s_chosen[g] = 0xFFu;
        }
        if (tid < 16) s_load[tid] = 0;
    }
    __syncthreads();

    if (p.slot_of_e != nullptr) {
        for (int r = tid; r < nr; r += 256) {
            const int gid = p.ids[r];
            if (gid >= 0 && gid < NC_MAX_EXPERTS) atomicAdd(&gcnt[gid], 1);
        }
        __syncthreads();
        if (tid == 0) {
            const int wlim = (p.world < 16) ? p.world : 16;
            for (int g = 0; g < NC_MAX_EXPERTS; ++g) {
                const int c = gcnt[g];
                if (c > 0 && p.mirror_of_e[g] == 0xFFu) {
                    const unsigned char ow = p.owner_of_e[g];
                    s_chosen[g] = ow;
                    if (ow < (unsigned char)wlim) s_load[ow] += (c + tt - 1) / tt;
                }
            }
            for (int pass = 0; pass < 2; ++pass) {
                for (int g = 0; g < NC_MAX_EXPERTS; ++g) {
                    const int c = gcnt[g];
                    if (c <= 0 || p.mirror_of_e[g] == 0xFFu) continue;
                    const int w = (c + tt - 1) / tt;
                    if ((pass == 0 && w < 2) || (pass == 1 && w >= 2)) continue;
                    const unsigned char ow = p.owner_of_e[g];
                    const unsigned char mi = p.mirror_of_e[g];
                    const unsigned char pick = (mi < (unsigned char)wlim && ow < (unsigned char)wlim && s_load[mi] < s_load[ow]) ? mi : ow;
                    s_chosen[g] = pick;
                    if (pick < (unsigned char)wlim) s_load[pick] += w;
                }
            }
            for (int iter = 0; iter < 16; ++iter) {
                bool moved = false;
                for (int g = 0; g < NC_MAX_EXPERTS; ++g) {
                    const int c = gcnt[g];
                    if (c <= 0 || p.mirror_of_e[g] == 0xFFu) continue;
                    const int w = (c + tt - 1) / tt;
                    const int u = (int)s_chosen[g];
                    const int ow = (int)p.owner_of_e[g];
                    const int mi = (int)p.mirror_of_e[g];
                    const int v = (u == ow) ? mi : ow;
                    if (u >= 0 && u < wlim && v >= 0 && v < wlim && s_load[v] + w < s_load[u]) {
                        s_chosen[g] = (unsigned char)v;
                        s_load[u] -= w;
                        s_load[v] += w;
                        moved = true;
                    }
                }
                if (!moved) break;
            }
        }
        __syncthreads();
        for (int r = tid; r < nr; r += 256) {
            const int gid = p.ids[r];
            int le = -1;
            if (gid >= 0 && gid < NC_MAX_EXPERTS && s_chosen[gid] == (unsigned char)p.my_rank) {
                const short sl = p.slot_of_e[gid];
                if (sl >= 0) le = (int)sl;
            }
            if (p.route_local_slot != nullptr) p.route_local_slot[r] = le;
            if (le >= 0 && le < p.n_local) atomicAdd(&scnt[le], 1);
        }
    } else {
        for (int r = tid; r < nr; r += 256) {
            const int gid = p.ids[r];
            const int e = (gid >= 0) ? (gid - p.e_first) : -1;
            const int le = (e >= 0 && e < p.n_local) ? e : -1;
            if (p.route_local_slot != nullptr) p.route_local_slot[r] = le;
            if (le >= 0) atomicAdd(&scnt[le], 1);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int s = 0, t = 0;
        for (int e = 0; e < p.n_local; ++e) {
            soff[e] = s;
            const int c = scnt[e];
            for (int k = 0; k < c; k += tt) {
                if (t < p.max_tiles) { p.tile_e[t] = e; p.tile_s[t] = s + k; }
                ++t;
            }
            s += c;
        }
        soff[p.n_local] = s;
        *p.n_tiles = (t < p.max_tiles) ? t : p.max_tiles;
    }
    __syncthreads();
    for (int e = tid; e < p.n_local; e += 256) {
        p.cnt[e] = scnt[e];
        p.off[e] = soff[e];
        scnt[e]  = soff[e];
    }
    if (tid == 0) p.off[p.n_local] = soff[p.n_local];
    __syncthreads();
    if (p.slot_of_e != nullptr) {
        for (int r = tid; r < nr; r += 256) {
            const int le = (p.route_local_slot != nullptr) ? p.route_local_slot[r] : -1;
            if (le >= 0 && le < p.n_local) p.list[atomicAdd(&scnt[le], 1)] = r;
        }
    } else {
        for (int r = tid; r < nr; r += 256) {
            const int gid = p.ids[r];
            const int e = (gid >= 0) ? (gid - p.e_first) : -1;
            if (e >= 0 && e < p.n_local) p.list[atomicAdd(&scnt[e], 1)] = r;
        }
    }
}

template <int V>
__device__ __forceinline__ void nc_mx_wide_v_step(
    uint2 aw, uint32_t sa, const uint8_t* __restrict__ sbuf_stg,
    const uint32_t* __restrict__ sscl_stg, int g, int t, int live_nt,
    float (&acc)[8][4]
) {
    const uint32_t a0 = nc_mx_lo4(aw.x), a1 = nc_mx_hi4(aw.x);
    const uint32_t a2 = nc_mx_lo4(aw.y), a3 = nc_mx_hi4(aw.y);
    if (live_nt == 8) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const uint32_t sbw = sscl_stg[nt * 8 + g];
            const uint2 bb = *reinterpret_cast<const uint2*>(
                sbuf_stg + (nt * 8 + g) * NC_MX_BROW + V * 32 + 8 * t);
            float dm[4];
            nc_mx_mma<V>(dm, a0, a1, a2, a3, bb.x, bb.y, sa, sbw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[nt][i] += dm[i];
        }
    } else {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            if (nt >= live_nt) break;
            const uint32_t sbw = sscl_stg[nt * 8 + g];
            const uint2 bb = *reinterpret_cast<const uint2*>(
                sbuf_stg + (nt * 8 + g) * NC_MX_BROW + V * 32 + 8 * t);
            float dm[4];
            nc_mx_mma<V>(dm, a0, a1, a2, a3, bb.x, bb.y, sa, sbw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[nt][i] += dm[i];
        }
    }
}

template <int V>
__device__ __forceinline__ void nc_mx_wide_v_step_4(
    uint2 aw, uint32_t sa, const uint8_t* __restrict__ sbuf_stg,
    const uint32_t* __restrict__ sscl_stg, int g, int t, int live_nt,
    float (&acc)[4][4]
) {
    const uint32_t a0 = nc_mx_lo4(aw.x), a1 = nc_mx_hi4(aw.x);
    const uint32_t a2 = nc_mx_lo4(aw.y), a3 = nc_mx_hi4(aw.y);
    if (live_nt == 4) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const uint32_t sbw = sscl_stg[nt * 8 + g];
            const uint2 bb = *reinterpret_cast<const uint2*>(
                sbuf_stg + (nt * 8 + g) * NC_MX_BROW + V * 32 + 8 * t);
            float dm[4];
            nc_mx_mma<V>(dm, a0, a1, a2, a3, bb.x, bb.y, sa, sbw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[nt][i] += dm[i];
        }
    } else {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            if (nt >= live_nt) break;
            const uint32_t sbw = sscl_stg[nt * 8 + g];
            const uint2 bb = *reinterpret_cast<const uint2*>(
                sbuf_stg + (nt * 8 + g) * NC_MX_BROW + V * 32 + 8 * t);
            float dm[4];
            nc_mx_mma<V>(dm, a0, a1, a2, a3, bb.x, bb.y, sa, sbw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[nt][i] += dm[i];
        }
    }
}

// Wide W1 (prefill): Grid (ceil(slice / 256) * NC_MX_SW_TI, ceil(n_tiles / NC_MX_SW_TI)), Block 512
// - 16 warps (256 output rows/CTA = 8x fewer CTAs & 8x less `xq` activation reload vs 2-warp 32-row!)
// - Zero-extra-SMEM 100%-coalesced `STG.128` (`uint4`) epilogue reusing dead `sbuf` (`16x` fewer `hq` writes!)
// - 0-ULP bit-exact (`ST-PTX-032` zero-C FP32 acc).
extern "C" __global__ void __launch_bounds__(512, 1) nemochonk_mx_up_w(const NcMxWideArgs p) {
    NC_PDL_WAIT();
    __shared__ union {
        uint8_t sbuf[2][NC_MX_TT * NC_MX_BROW]; // 18,432 B
        struct {
            alignas(16) uint8_t hq[NC_MX_TT][256]; // 16,384 B
            alignas(8)  uint8_t hs[NC_MX_TT][8];   //    512 B
        } out;
    } s_u;
    __shared__ uint32_t sscl[2][NC_MX_TT];
    __shared__ int      srow[NC_MX_TT];
    __shared__ int      sroute[NC_MX_TT];
    __shared__ float    red[8][2][NC_MX_TT];

    const int q_blk = (int)blockIdx.x / NC_MX_SW_TI;
    const int ti = (int)blockIdx.y * NC_MX_SW_TI + ((int)blockIdx.x - q_blk * NC_MX_SW_TI);
    const int n_tiles_val = *p.n_tiles;
    if (ti >= n_tiles_val) { NC_PDL_LAUNCH(); return; }
    const int e  = p.tile_e[ti];
    const int s0_base = p.tile_s[ti];
    const int e_cnt = p.off[e + 1] - p.off[e];
    const int s_end = (ti + 1 < n_tiles_val && p.tile_e[ti + 1] == e) ? p.tile_s[ti + 1] : p.off[e + 1];
    const int c_tot = s_end - s0_base;
    const bool multi_tile = (e_cnt > NC_MX_TT);
    const int tid = (int)threadIdx.x;

    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int w_pair = warp >> 1;   // 0..7 (each pair computes one 32-row MXFP8 scale group)
    const int w_sub  = warp & 1;    // 0..1
    const int q = q_blk * 8 + w_pair;
    const bool live_row = (q < (p.slice >> 5));
    const int j = 2 * q + w_sub;
    const size_t e_off = (live_row && p.e_offs) ? (size_t)__ldg(&p.e_offs[e]) : (size_t)e * p.e_stride;
    const uint8_t* A  = live_row ? (p.w + e_off + (size_t)j * p.mt_stride) : p.w;
    const uint8_t* As = A + (size_t)p.nkb * NC_MX_CODES_UNIT;
    const int nkq = (p.nkb + 3) >> 2;
    const int ng_blk = min(8, (p.slice >> 5) - q_blk * 8);

    for (int sub = 0; sub < c_tot; sub += NC_MX_TT) {
        const int s0 = s0_base + sub;
        const int c = min(NC_MX_TT, c_tot - sub);
        if (tid < NC_MX_TT) {
            const int r = (tid < c) ? p.list[s0 + tid] : 0;
            sroute[tid] = r;
            srow[tid]   = r / p.top_k;
        }
        __syncthreads();

        const int live_nt = (c + 7) >> 3;
        const int live_tok_cap = live_nt << 3;

        float acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;

        auto issue_stage = [&](int kq, int stg) {
            const int nbytes = min(128, (p.nkb - 4 * kq) * 32);
            const int tok = tid >> 3, ch = tid & 7;
            if (tok < live_tok_cap) {
                const bool ok = (tok < c && ch * 16 < nbytes);
                const uint8_t* src = p.aq + (size_t)(ok ? srow[tok] : 0) * p.lda + kq * 128 + ch * 16;
                nc_mx_cp16(s_u.sbuf[stg] + tok * NC_MX_BROW + ch * 16, ok ? src : p.aq, ok);
            }
            if (tid < live_tok_cap) {
                const bool ok = (tid < c);
                nc_mx_cp4(&sscl[stg][tid], ok ? (p.as + (size_t)srow[tid] * p.ldas + 4 * kq) : p.as, ok);
            }
            nc_cp_commit();
        };

        if (nkq > 0) issue_stage(0, 0);
        for (int kq = 0; kq < nkq; ++kq) {
            const int stg = kq & 1;
            if (kq + 1 < nkq) {
                issue_stage(kq + 1, stg ^ 1);
            }
            const int nv = min(4, p.nkb - 4 * kq);
            uint32_t sa = 0u;
            uint2 aw0 = make_uint2(0u, 0u), aw1 = make_uint2(0u, 0u);
            uint2 aw2 = make_uint2(0u, 0u), aw3 = make_uint2(0u, 0u);
            if (live_row) {
                const uint32_t* as_ptr = reinterpret_cast<const uint32_t*>(As + (size_t)kq * NC_MX_SCALES_UNIT + (2 * g + (t & 1)) * 4);
                const uint8_t* a_base = A + (size_t)(4 * kq) * NC_MX_CODES_UNIT + lane * 8;
                if (multi_tile) {
                    sa = __ldg(as_ptr);
                    if (nv == 4) {
                        aw0 = __ldg(reinterpret_cast<const uint2*>(a_base));
                        aw1 = __ldg(reinterpret_cast<const uint2*>(a_base + 1 * NC_MX_CODES_UNIT));
                        aw2 = __ldg(reinterpret_cast<const uint2*>(a_base + 2 * NC_MX_CODES_UNIT));
                        aw3 = __ldg(reinterpret_cast<const uint2*>(a_base + 3 * NC_MX_CODES_UNIT));
                    } else {
                        if (nv > 0) aw0 = __ldg(reinterpret_cast<const uint2*>(a_base));
                        if (nv > 1) aw1 = __ldg(reinterpret_cast<const uint2*>(a_base + 1 * NC_MX_CODES_UNIT));
                        if (nv > 2) aw2 = __ldg(reinterpret_cast<const uint2*>(a_base + 2 * NC_MX_CODES_UNIT));
                    }
                } else {
                    sa = nc_ldw1_ef(as_ptr);
                    if (nv == 4) {
                        aw0 = nc_ldw2_ef(a_base);
                        aw1 = nc_ldw2_ef(a_base + 1 * NC_MX_CODES_UNIT);
                        aw2 = nc_ldw2_ef(a_base + 2 * NC_MX_CODES_UNIT);
                        aw3 = nc_ldw2_ef(a_base + 3 * NC_MX_CODES_UNIT);
                    } else {
                        if (nv > 0) aw0 = nc_ldw2_ef(a_base);
                        if (nv > 1) aw1 = nc_ldw2_ef(a_base + 1 * NC_MX_CODES_UNIT);
                        if (nv > 2) aw2 = nc_ldw2_ef(a_base + 2 * NC_MX_CODES_UNIT);
                    }
                }
            }
            if (kq + 1 < nkq) {
                nc_cp_wait<1>();
            } else {
                nc_cp_wait<0>();
            }
            __syncthreads();

            if (live_row) {
                if (nv == 4) {
                    nc_mx_wide_v_step<0>(aw0, sa, s_u.sbuf[stg], sscl[stg], g, t, live_nt, acc);
                    nc_mx_wide_v_step<1>(aw1, sa, s_u.sbuf[stg], sscl[stg], g, t, live_nt, acc);
                    nc_mx_wide_v_step<2>(aw2, sa, s_u.sbuf[stg], sscl[stg], g, t, live_nt, acc);
                    nc_mx_wide_v_step<3>(aw3, sa, s_u.sbuf[stg], sscl[stg], g, t, live_nt, acc);
                } else {
                    if (nv > 0) nc_mx_wide_v_step<0>(aw0, sa, s_u.sbuf[stg], sscl[stg], g, t, live_nt, acc);
                    if (nv > 1) nc_mx_wide_v_step<1>(aw1, sa, s_u.sbuf[stg], sscl[stg], g, t, live_nt, acc);
                    if (nv > 2) nc_mx_wide_v_step<2>(aw2, sa, s_u.sbuf[stg], sscl[stg], g, t, live_nt, acc);
                }
            }
            __syncthreads();
        }

        if (live_row) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (nt >= live_nt) break;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int s = nt * 8 + 2 * t + i;
                    const bool ok = (s < c);
                    const float v0 = ok ? nc_clamped_relu2_bf16(acc[nt][i], p.clamp_c)     : 0.0f;
                    const float v1 = ok ? nc_clamped_relu2_bf16(acc[nt][2 + i], p.clamp_c) : 0.0f;
                    acc[nt][i]     = v0;
                    acc[nt][2 + i] = v1;
                    float am = fmaxf(fabsf(v0), fabsf(v1));
                    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
                    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
                    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 16));
                    if (g == 0) red[w_pair][w_sub][s] = am;
                }
            }
        }
        __syncthreads();

        // Stage FP8 hq & UE8M0 hs into dead s_u.out (0 extra SMEM!), then 100%-coalesced STG.128 flush!
        if (live_row) {
            const int k0 = w_sub * 16 + g;
            const int c_dst0 = w_pair * 32 + nc_mx_kperm(k0);
            const int c_dst1 = w_pair * 32 + nc_mx_kperm(k0 + 8);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (nt >= live_nt) break;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int s = nt * 8 + 2 * t + i;
                    if (s < c) {
                        const float am = fmaxf(fmaxf(red[w_pair][0][s], red[w_pair][1][s]), 1e-4f);
                        const float sc = nc_pow2_scale_e4m3(am);
                        s_u.out.hq[s][c_dst0] = nc_cvt_e4m3(acc[nt][i], sc);
                        s_u.out.hq[s][c_dst1] = nc_cvt_e4m3(acc[nt][2 + i], sc);
                        if (w_sub == 0 && g == 0) s_u.out.hs[s][w_pair] = nc_e8m0_of(sc);
                    }
                }
            }
        }
        __syncthreads();

        // Coalesced `uint4` (`16B`) flush: 16 threads x 16B = full 256B row per token in 1 transaction!
        {
            const int tok_lo = tid >> 4;   // 0..31
            const int ch16   = tid & 15;   // 0..15 -> byte offset ch16 * 16
            const int col_abs = q_blk * 256 + ch16 * 16;
            if (col_abs < p.slice) {
                if (tok_lo < c) {
                    *reinterpret_cast<uint4*>(p.hq + (size_t)sroute[tok_lo] * p.ldh + col_abs) =
                        *reinterpret_cast<const uint4*>(&s_u.out.hq[tok_lo][ch16 * 16]);
                }
                const int tok_hi = tok_lo + 32;
                if (tok_hi < c) {
                    *reinterpret_cast<uint4*>(p.hq + (size_t)sroute[tok_hi] * p.ldh + col_abs) =
                        *reinterpret_cast<const uint4*>(&s_u.out.hq[tok_hi][ch16 * 16]);
                }
            }
            if (tid < c) {
                uint8_t* hs_dst = p.hs + (size_t)sroute[tid] * p.ldhs + q_blk * 8;
                if (ng_blk == 8 && ((((uintptr_t)hs_dst) & 7u) == 0u)) {
                    *reinterpret_cast<uint2*>(hs_dst) = *reinterpret_cast<const uint2*>(&s_u.out.hs[tid][0]);
                } else {
                    for (int b = 0; b < ng_blk; ++b) hs_dst[b] = s_u.out.hs[tid][b];
                }
            }
        }
        if (sub + NC_MX_TT < c_tot) __syncthreads();
    }
    NC_PDL_LAUNCH();
}

// Wide W2 (prefill): Grid (ceil(D_lat / 256) * NC_MX_SW_TI, ceil(n_tiles / NC_MX_SW_TI)), Block 512
// - 16 warps (256 output cols/CTA = 4x fewer CTAs & 4x less `hq` reload: only 3 CTAs/expert for D_lat=768!)
// - Zero-extra-SMEM 100%-coalesced `float4` (`STG.128`) epilogue reusing dead `sbuf` (1 warp/token = 1KB contiguous!)
// - 0-ULP bit-exact (`ST-PTX-032` zero-C FP32 acc).
extern "C" __global__ void __launch_bounds__(512, 1) nemochonk_mx_down_w(const NcMxWideArgs p) {
    NC_PDL_WAIT();
    __shared__ union {
        uint8_t sbuf[2][NC_MX_TT * NC_MX_BROW]; // 18,432 B
        alignas(16) float out[16][256];         // 16,384 B (16 tokens x 256 F32 cols per flush!)
    } s_u;
    __shared__ uint32_t sscl[2][NC_MX_TT];
    __shared__ int      sroute[NC_MX_TT];

    const int cg = (int)blockIdx.x / NC_MX_SW_TI;
    const int ti = (int)blockIdx.y * NC_MX_SW_TI + ((int)blockIdx.x - cg * NC_MX_SW_TI);
    const int n_tiles_val = *p.n_tiles;
    if (ti >= n_tiles_val) { NC_PDL_LAUNCH(); return; }
    const int e  = p.tile_e[ti];
    const int s0_base = p.tile_s[ti];
    const int e_cnt = p.off[e + 1] - p.off[e];
    const int s_end = (ti + 1 < n_tiles_val && p.tile_e[ti + 1] == e) ? p.tile_s[ti + 1] : p.off[e + 1];
    const int c_tot = s_end - s0_base;
    const bool multi_tile = (e_cnt > NC_MX_TT);
    const int tid = (int)threadIdx.x;

    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int j = cg * 16 + warp;
    const bool live_col = (j * 16 < p.dim);
    const size_t e_off = (live_col && p.e_offs) ? (size_t)__ldg(&p.e_offs[e]) : (size_t)e * p.e_stride;
    const uint8_t* A  = live_col ? (p.w + e_off + (size_t)j * p.mt_stride) : p.w;
    const uint8_t* As = A + (size_t)p.nkb * NC_MX_CODES_UNIT;
    const int nkq = (p.nkb + 3) >> 2;

    for (int sub = 0; sub < c_tot; sub += NC_MX_TT) {
        const int s0 = s0_base + sub;
        const int c = min(NC_MX_TT, c_tot - sub);
        if (tid < NC_MX_TT) sroute[tid] = (tid < c) ? p.list[s0 + tid] : 0;
        __syncthreads();

        const int live_nt = (c + 7) >> 3;
        const int live_tok_cap = live_nt << 3;

        float acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;

        auto issue_stage = [&](int kq, int stg) {
            const int nbytes = min(128, (p.nkb - 4 * kq) * 32);
            const int tok = tid >> 3, ch = tid & 7;
            if (tok < live_tok_cap) {
                const bool ok = (tok < c && ch * 16 < nbytes);
                const uint8_t* src = p.aq + (size_t)(ok ? sroute[tok] : 0) * p.lda + kq * 128 + ch * 16;
                nc_mx_cp16(s_u.sbuf[stg] + tok * NC_MX_BROW + ch * 16, ok ? src : p.aq, ok);
            }
            if (tid < live_tok_cap) {
                const bool ok = (tid < c);
                nc_mx_cp4(&sscl[stg][tid], ok ? (p.as + (size_t)sroute[tid] * p.ldas + 4 * kq) : p.as, ok);
            }
            nc_cp_commit();
        };

        if (nkq > 0) issue_stage(0, 0);
        for (int kq = 0; kq < nkq; ++kq) {
            const int stg = kq & 1;
            if (kq + 1 < nkq) {
                issue_stage(kq + 1, stg ^ 1);
            }
            const int nv = min(4, p.nkb - 4 * kq);
            uint32_t sa = 0u;
            uint2 aw0 = make_uint2(0u, 0u), aw1 = make_uint2(0u, 0u);
            uint2 aw2 = make_uint2(0u, 0u), aw3 = make_uint2(0u, 0u);
            if (live_col) {
                const uint32_t* as_ptr = reinterpret_cast<const uint32_t*>(As + (size_t)kq * NC_MX_SCALES_UNIT + (2 * g + (t & 1)) * 4);
                const uint8_t* a_base = A + (size_t)(4 * kq) * NC_MX_CODES_UNIT + lane * 8;
                if (multi_tile) {
                    sa = __ldg(as_ptr);
                    if (nv == 4) {
                        aw0 = __ldg(reinterpret_cast<const uint2*>(a_base));
                        aw1 = __ldg(reinterpret_cast<const uint2*>(a_base + 1 * NC_MX_CODES_UNIT));
                        aw2 = __ldg(reinterpret_cast<const uint2*>(a_base + 2 * NC_MX_CODES_UNIT));
                        aw3 = __ldg(reinterpret_cast<const uint2*>(a_base + 3 * NC_MX_CODES_UNIT));
                    } else {
                        if (nv > 0) aw0 = __ldg(reinterpret_cast<const uint2*>(a_base));
                        if (nv > 1) aw1 = __ldg(reinterpret_cast<const uint2*>(a_base + 1 * NC_MX_CODES_UNIT));
                        if (nv > 2) aw2 = __ldg(reinterpret_cast<const uint2*>(a_base + 2 * NC_MX_CODES_UNIT));
                    }
                } else {
                    sa = nc_ldw1_ef(as_ptr);
                    if (nv == 4) {
                        aw0 = nc_ldw2_ef(a_base);
                        aw1 = nc_ldw2_ef(a_base + 1 * NC_MX_CODES_UNIT);
                        aw2 = nc_ldw2_ef(a_base + 2 * NC_MX_CODES_UNIT);
                        aw3 = nc_ldw2_ef(a_base + 3 * NC_MX_CODES_UNIT);
                    } else {
                        if (nv > 0) aw0 = nc_ldw2_ef(a_base);
                        if (nv > 1) aw1 = nc_ldw2_ef(a_base + 1 * NC_MX_CODES_UNIT);
                        if (nv > 2) aw2 = nc_ldw2_ef(a_base + 2 * NC_MX_CODES_UNIT);
                    }
                }
            }
            if (kq + 1 < nkq) {
                nc_cp_wait<1>();
            } else {
                nc_cp_wait<0>();
            }
            __syncthreads();

            if (live_col) {
                if (nv == 4) {
                    nc_mx_wide_v_step<0>(aw0, sa, s_u.sbuf[stg], sscl[stg], g, t, live_nt, acc);
                    nc_mx_wide_v_step<1>(aw1, sa, s_u.sbuf[stg], sscl[stg], g, t, live_nt, acc);
                    nc_mx_wide_v_step<2>(aw2, sa, s_u.sbuf[stg], sscl[stg], g, t, live_nt, acc);
                    nc_mx_wide_v_step<3>(aw3, sa, s_u.sbuf[stg], sscl[stg], g, t, live_nt, acc);
                } else {
                    if (nv > 0) nc_mx_wide_v_step<0>(aw0, sa, s_u.sbuf[stg], sscl[stg], g, t, live_nt, acc);
                    if (nv > 1) nc_mx_wide_v_step<1>(aw1, sa, s_u.sbuf[stg], sscl[stg], g, t, live_nt, acc);
                    if (nv > 2) nc_mx_wide_v_step<2>(aw2, sa, s_u.sbuf[stg], sscl[stg], g, t, live_nt, acc);
                }
            }
            __syncthreads();
        }

        // 100%-coalesced `float4` (`STG.128`) flush: 16 tokens/pass -> 1 full warp per token writes 256 F32s!
        const int col_l0 = cg * 256 + lane * 4;
        const int col_l1 = col_l0 + 128;
        const bool ok_l0 = (col_l0 + 3 < p.dim);
        const bool ok_l1 = (col_l1 + 3 < p.dim);
        const int c_loc0 = warp * 16 + g;
        #pragma unroll
        for (int b_nt = 0; b_nt < 8; b_nt += 2) {
            if (b_nt >= live_nt) break;
            if (live_col) {
                #pragma unroll
                for (int d_nt = 0; d_nt < 2; ++d_nt) {
                    const int nt = b_nt + d_nt;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int s_loc = d_nt * 8 + 2 * t + (i & 1);
                        const int col_s = c_loc0 + 8 * (i >> 1);
                        s_u.out[s_loc][col_s] = acc[nt][i];
                    }
                }
            }
            __syncthreads();
            const int s_tok = b_nt * 8 + warp;
            if (s_tok < c) {
                float* dst = p.route_out + (size_t)sroute[s_tok] * p.dim;
                if (ok_l0) {
                    *reinterpret_cast<float4*>(dst + col_l0) = *reinterpret_cast<const float4*>(&s_u.out[warp][lane * 4]);
                }
                if (ok_l1) {
                    *reinterpret_cast<float4*>(dst + col_l1) = *reinterpret_cast<const float4*>(&s_u.out[warp][128 + lane * 4]);
                }
            }
            if (b_nt + 2 < live_nt) __syncthreads();
        }
        if (sub + NC_MX_TT < c_tot) __syncthreads();
    }
    NC_PDL_LAUNCH();
}

// Wide W2 reading in-place column-major `w2_col + s2_raw` (0 binary search, 0 escapes!)
// 16 warps (512 threads, 256 cols/CTA), 1 coalesced uint2 load/thread for sw, 0-ULP exact to `mx_down_w`!
struct NcMxWideColArgs {
    const uint8_t* w2_col;
    const uint8_t* s2_raw;
    const uint8_t* aq;
    const uint8_t* as;
    const int* list;
    const int* off;
    const int* tile_e;
    const int* tile_s;
    const int* n_tiles;
    float* route_out;
    int nkb, slice, dim;
    int lda, ldas, pad0;
};
static_assert(sizeof(NcMxWideColArgs) == 104, "NcMxWideColArgs ABI");

extern "C" __global__ void __launch_bounds__(512, 1) nemochonk_mx_down_w_col(const NcMxWideColArgs p) {
    NC_PDL_ENTRY();
    __shared__ uint8_t  sbuf[2][NC_MX_TT * NC_MX_BROW];
    __shared__ uint32_t sscl[2][NC_MX_TT];
    __shared__ int      sroute[NC_MX_TT];
    __shared__ alignas(8) uint8_t sw[32][136];
    __shared__ uint8_t  s_sc[256];

    const int cg = (int)blockIdx.x / NC_MX_SW_TI;
    const int ti = (int)blockIdx.y * NC_MX_SW_TI + ((int)blockIdx.x - cg * NC_MX_SW_TI);
    if (ti >= *p.n_tiles) return;
    const int e  = p.tile_e[ti];
    const int s0 = p.tile_s[ti];
    const int e_cnt = p.off[e + 1] - p.off[e];
    const int c  = min(NC_MX_TT, p.off[e + 1] - s0);
    const bool multi_tile = (e_cnt > NC_MX_TT);
    const int tid = (int)threadIdx.x;
    if (tid < NC_MX_TT) sroute[tid] = (tid < c) ? p.list[s0 + tid] : 0;
    __syncthreads();

    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int d0 = cg * 256;
    const int j = cg * 16 + warp;
    const bool live_col = (j * 16 < p.dim);
    const int d_cb = p.dim >> 1;
    const uint8_t* w2_e = p.w2_col + (size_t)e * p.slice * d_cb;
    const uint8_t* s2_e = p.s2_raw + (size_t)e * p.nkb * p.dim;
    const int nkq = (p.nkb + 3) >> 2;
    const int live_nt = (c + 7) >> 3;
    const int live_tok_cap = live_nt << 3;

    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;

    auto issue_stage = [&](int kq, int stg) {
        const int nbytes = min(128, (p.nkb - 4 * kq) * 32);
        const int tok = tid >> 3, ch = tid & 7;
        if (tok < live_tok_cap) {
            const bool ok = (tok < c && ch * 16 < nbytes);
            const uint8_t* src = p.aq + (size_t)(ok ? sroute[tok] : 0) * p.lda + kq * 128 + ch * 16;
            nc_mx_cp16(sbuf[stg] + tok * NC_MX_BROW + ch * 16, ok ? src : p.aq, ok);
        }
        if (tid < live_tok_cap) {
            const bool ok = (tid < c);
            nc_mx_cp4(&sscl[stg][tid], ok ? (p.as + (size_t)sroute[tid] * p.ldas + 4 * kq) : p.as, ok);
        }
        nc_cp_commit();
    };

    if (nkq > 0) issue_stage(0, 0);
    for (int kq = 0; kq < nkq; ++kq) {
        const int stg = kq & 1;
        if (kq + 1 < nkq) {
            issue_stage(kq + 1, stg ^ 1);
            nc_cp_wait<1>();
        } else {
            nc_cp_wait<0>();
        }
        __syncthreads();

        const int nv = min(4, p.nkb - 4 * kq);
        for (int v = 0; v < nv; ++v) {
            const int kb = 4 * kq + v;
            // 1-pass 512-thread coalesced load of 32x128B E2M1 nibble tile (8B uint2/thread!)
            const int u = tid >> 4;        // 0..31
            const int dw = tid & 15;       // 0..15 (8B = 16 dims each -> 256 dims total)
            const int d_start = d0 + dw * 16;
            const uint8_t* wptr = w2_e + (size_t)(kb * 32 + u) * d_cb + (d0 >> 1) + dw * 8;
            const uint2 wv = (d_start < p.dim)
                ? (multi_tile ? __ldg(reinterpret_cast<const uint2*>(wptr)) : nc_ldw2_ef(wptr))
                : make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sw[u][dw * 8]) = wv;

            if (tid < 256) {
                const int d_abs = d0 + tid;
                s_sc[tid] = (d_abs < p.dim) ? __ldg(s2_e + (size_t)kb * p.dim + d_abs) : 0u;
            }
            __syncthreads();

            if (live_col) {
                const int d_base = warp * 16;
                const int r_lo = d_base + g, r_hi = d_base + g + 8;
                const int b_lo = r_lo >> 1, sh_lo = (r_lo & 1) * 4;
                const int b_hi = r_hi >> 1, sh_hi = (r_hi & 1) * 4;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int k0 = 4 * t + i;
                    const int k1 = k0 + 16;
                    a0 |= (uint32_t)(((sw[k0][b_lo] >> sh_lo) & 0xFu) << (8 * i + 2));
                    a1 |= (uint32_t)(((sw[k0][b_hi] >> sh_hi) & 0xFu) << (8 * i + 2));
                    a2 |= (uint32_t)(((sw[k1][b_lo] >> sh_lo) & 0xFu) << (8 * i + 2));
                    a3 |= (uint32_t)(((sw[k1][b_hi] >> sh_hi) & 0xFu) << (8 * i + 2));
                }
                const uint32_t sa = (uint32_t)s_sc[d_base + g + 8 * (t & 1)] * 0x01010101u;
                if (live_nt == 8) {
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        const uint32_t sbw = sscl[stg][nt * 8 + g];
                        const uint2 bb = *reinterpret_cast<const uint2*>(
                            sbuf[stg] + (nt * 8 + g) * NC_MX_BROW + v * 32 + 8 * t);
                        float dm[4];
                        nc_mx_mma_v(v, dm, a0, a1, a2, a3, bb.x, bb.y, sa, sbw);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) acc[nt][i] += dm[i];
                    }
                } else {
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        if (nt >= live_nt) break;
                        const uint32_t sbw = sscl[stg][nt * 8 + g];
                        const uint2 bb = *reinterpret_cast<const uint2*>(
                            sbuf[stg] + (nt * 8 + g) * NC_MX_BROW + v * 32 + 8 * t);
                        float dm[4];
                        nc_mx_mma_v(v, dm, a0, a1, a2, a3, bb.x, bb.y, sa, sbw);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) acc[nt][i] += dm[i];
                    }
                }
            }
            __syncthreads();
        }
    }

    if (live_col) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            if (nt >= live_nt) break;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int s = nt * 8 + 2 * t + (i & 1);
                const int col = j * 16 + g + 8 * (i >> 1);
                if (s < c && col < p.dim) {
                    p.route_out[(size_t)sroute[s] * p.dim + col] = acc[nt][i];
                }
            }
        }
    }
}

// ---- 6. Latent-Space Weighted Combine + Post-Combine `routed_expert_norm` ---
// Step A (TP > 1 Inner-TP or EP): deterministic weighted sum over local routes into FP32 [rows, D_lat].
// If `route_local_slot != nullptr`, skips routes with `route_local_slot[r] < 0`;
// otherwise includes routes with `ids[r] in [e_first, e_first + n_local)`.
// Grid: (ceil(D_lat / 256), rows), Block: 256.
// Vectorized `float4` deterministic weighted combine (4x fewer memory transactions on `route_out`)
// Grid: (ceil((D_lat / 4) / 256), rows), Block: 256. (Fallback scalar when `D_lat & 3 != 0`).
extern "C" __global__ void __launch_bounds__(256) nemochonk_moe_weighted_combine_f32(
    const float* __restrict__ route_out,      // [rows * top_k][D_lat] F32
    const int* __restrict__ ids,              // [rows * top_k]
    const int* __restrict__ route_local_slot, // nullable [rows * top_k]
    const float* __restrict__ rw,             // [rows * top_k]
    float* __restrict__ out_f32,              // [rows][D_lat] F32
    int rows, int top_k, int D_lat, int e_first, int n_local
) {
    NC_PDL_ENTRY();
    const int row = blockIdx.y;
    if (row >= rows) return;
    const int base = row * top_k;
    if ((D_lat & 3) == 0) {
        const int col4 = blockIdx.x * 256 + threadIdx.x;
        const int d4 = D_lat >> 2;
        if (col4 >= d4) return;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < top_k; ++k) {
            const int r = base + k;
            bool active;
            if (route_local_slot != nullptr) {
                active = (route_local_slot[r] >= 0);
            } else {
                const int gid = ids[r];
                const int le = (gid >= 0) ? (gid - e_first) : -1;
                active = (le >= 0 && le < n_local);
            }
            if (active) {
                const float w = rw[r];
                const float4 v = *reinterpret_cast<const float4*>(route_out + (size_t)r * D_lat + (col4 << 2));
                acc.x = __fmaf_rn(w, v.x, acc.x);
                acc.y = __fmaf_rn(w, v.y, acc.y);
                acc.z = __fmaf_rn(w, v.z, acc.z);
                acc.w = __fmaf_rn(w, v.w, acc.w);
            }
        }
        *reinterpret_cast<float4*>(out_f32 + (size_t)row * D_lat + (col4 << 2)) = acc;
    } else {
        const int col = blockIdx.x * 256 + threadIdx.x;
        if (col >= D_lat) return;
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const int r = base + k;
            bool active;
            if (route_local_slot != nullptr) {
                active = (route_local_slot[r] >= 0);
            } else {
                const int gid = ids[r];
                const int le = (gid >= 0) ? (gid - e_first) : -1;
                active = (le >= 0 && le < n_local);
            }
            if (active) {
                acc = __fmaf_rn(rw[r], route_out[(size_t)r * D_lat + col], acc);
            }
        }
        out_f32[(size_t)row * D_lat + col] = acc;
    }
}

// Step B (TP > 1 post-AllReduce): RMSNorm FP32 [rows, D_lat] -> BF16 [rows, D_lat]
// using `routed_expert_norm.weight` (`BF16 [D_lat]`, eps=1e-5).
// Grid: rows, Block: 256.
extern "C" __global__ void __launch_bounds__(256) nemochonk_rmsnorm_f32_to_bf16(
    const float* __restrict__ src,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ dst,
    int rows, int D, float eps
) {
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const float* x = src + (size_t)row * D;
    __nv_bfloat16* y = dst + (size_t)row * D;

    float ss = 0.0f;
    for (int c = tid; c < D; c += 256) {
        const float v = x[c];
        ss = __fmaf_rn(v, v, ss);
    }
    const float inv = rsqrtf(__fmaf_rn(nc_block_sum256(ss), 1.0f / (float)D, eps));
    for (int c = tid; c < D; c += 256) {
        y[c] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(x[c], inv), __bfloat162float(weight[c])));
    }
}

// Fused TP=1 single-launch weighted combine + `routed_expert_norm` RMSNorm -> BF16 [rows, D_lat].
// Grid: rows, Block: 256.
extern "C" __global__ void __launch_bounds__(256) nemochonk_moe_combine_rmsnorm_bf16(
    const float* __restrict__ route_out,      // [rows * top_k][D_lat] F32
    const float* __restrict__ rw,             // [rows * top_k]
    const __nv_bfloat16* __restrict__ weight, // [D_lat] BF16 (`routed_expert_norm.weight`)
    __nv_bfloat16* __restrict__ dst_bf16,     // [rows][D_lat] BF16
    int rows, int top_k, int D_lat, float eps
) {
    NC_PDL_ENTRY();
    __shared__ float s_rw[16];
    __shared__ float s_lat[2048]; // fits both Nano (1024) and Flash (2048) in 8 KiB SMEM!
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int base = row * top_k;
    const int tk = (top_k <= 16) ? top_k : 16;

    if (tid < tk) s_rw[tid] = rw[base + tid];
    __syncthreads();

    float ss = 0.0f;
    if ((D_lat & 3) == 0) {
        const int d4 = D_lat >> 2;
        float4* s_lat4 = reinterpret_cast<float4*>(s_lat);
        for (int c4 = tid; c4 < d4; c4 += 256) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int k = 0; k < tk; ++k) {
                const float w = s_rw[k];
                if (w == 0.0f) continue;
                const float4 v = *reinterpret_cast<const float4*>(route_out + (size_t)(base + k) * D_lat + (c4 << 2));
                acc.x = __fmaf_rn(w, v.x, acc.x);
                acc.y = __fmaf_rn(w, v.y, acc.y);
                acc.z = __fmaf_rn(w, v.z, acc.z);
                acc.w = __fmaf_rn(w, v.w, acc.w);
            }
            if (D_lat <= 2048) s_lat4[c4] = acc;
            ss = __fmaf_rn(acc.x, acc.x, ss);
            ss = __fmaf_rn(acc.y, acc.y, ss);
            ss = __fmaf_rn(acc.z, acc.z, ss);
            ss = __fmaf_rn(acc.w, acc.w, ss);
        }
        const float inv = rsqrtf(__fmaf_rn(nc_block_sum256(ss), 1.0f / (float)D_lat, eps));
        __nv_bfloat16* y = dst_bf16 + (size_t)row * D_lat;
        if (D_lat <= 2048) {
            for (int c4 = tid; c4 < d4; c4 += 256) {
                const float4 a4 = s_lat4[c4];
                const uint2 w2 = *reinterpret_cast<const uint2*>(weight + (c4 << 2));
                const float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w2.x));
                const float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w2.y));
                uint2 out2;
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(a4.x, inv), wf0.x), __fmul_rn(__fmul_rn(a4.y, inv), wf0.y));
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(a4.z, inv), wf1.x), __fmul_rn(__fmul_rn(a4.w, inv), wf1.y));
                out2.x = *reinterpret_cast<const uint32_t*>(&b0);
                out2.y = *reinterpret_cast<const uint32_t*>(&b1);
                *reinterpret_cast<uint2*>(y + (c4 << 2)) = out2;
            }
        } else {
            for (int c = tid; c < D_lat; c += 256) {
                float acc = 0.0f;
                for (int k = 0; k < tk; ++k) acc = __fmaf_rn(s_rw[k], route_out[(size_t)(base + k) * D_lat + c], acc);
                y[c] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(acc, inv), __bfloat162float(weight[c])));
            }
        }
        return;
    }

    for (int c = tid; c < D_lat; c += 256) {
        float acc = 0.0f;
        for (int k = 0; k < tk; ++k) {
            const float w = s_rw[k];
            if (w == 0.0f) continue;
            acc = __fmaf_rn(w, route_out[(size_t)(base + k) * D_lat + c], acc);
        }
        if (D_lat <= 2048) s_lat[c] = acc;
        ss = __fmaf_rn(acc, acc, ss);
    }
    const float inv = rsqrtf(__fmaf_rn(nc_block_sum256(ss), 1.0f / (float)D_lat, eps));

    __nv_bfloat16* y = dst_bf16 + (size_t)row * D_lat;
    if (D_lat <= 2048) {
        if ((D_lat & 3) == 0) {
        const int d4 = D_lat >> 2;
        float4* s_lat4 = reinterpret_cast<float4*>(s_lat);
        for (int c4 = tid; c4 < d4; c4 += 256) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int k = 0; k < tk; ++k) {
                const float w = s_rw[k];
                if (w == 0.0f) continue;
                const float4 v = *reinterpret_cast<const float4*>(route_out + (size_t)(base + k) * D_lat + (c4 << 2));
                acc.x = __fmaf_rn(w, v.x, acc.x);
                acc.y = __fmaf_rn(w, v.y, acc.y);
                acc.z = __fmaf_rn(w, v.z, acc.z);
                acc.w = __fmaf_rn(w, v.w, acc.w);
            }
            if (D_lat <= 2048) s_lat4[c4] = acc;
            ss = __fmaf_rn(acc.x, acc.x, ss);
            ss = __fmaf_rn(acc.y, acc.y, ss);
            ss = __fmaf_rn(acc.z, acc.z, ss);
            ss = __fmaf_rn(acc.w, acc.w, ss);
        }
        const float inv = rsqrtf(__fmaf_rn(nc_block_sum256(ss), 1.0f / (float)D_lat, eps));
        __nv_bfloat16* y = dst_bf16 + (size_t)row * D_lat;
        if (D_lat <= 2048) {
            for (int c4 = tid; c4 < d4; c4 += 256) {
                const float4 a4 = s_lat4[c4];
                const uint2 w2 = *reinterpret_cast<const uint2*>(weight + (c4 << 2));
                const float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w2.x));
                const float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w2.y));
                uint2 out2;
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(a4.x, inv), wf0.x), __fmul_rn(__fmul_rn(a4.y, inv), wf0.y));
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(a4.z, inv), wf1.x), __fmul_rn(__fmul_rn(a4.w, inv), wf1.y));
                out2.x = *reinterpret_cast<const uint32_t*>(&b0);
                out2.y = *reinterpret_cast<const uint32_t*>(&b1);
                *reinterpret_cast<uint2*>(y + (c4 << 2)) = out2;
            }
        } else {
            for (int c = tid; c < D_lat; c += 256) {
                float acc = 0.0f;
                for (int k = 0; k < tk; ++k) acc = __fmaf_rn(s_rw[k], route_out[(size_t)(base + k) * D_lat + c], acc);
                y[c] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(acc, inv), __bfloat162float(weight[c])));
            }
        }
        return;
    }

    for (int c = tid; c < D_lat; c += 256) {
            y[c] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(s_lat[c], inv), __bfloat162float(weight[c])));
        }
    } else {
        if ((D_lat & 3) == 0) {
        const int d4 = D_lat >> 2;
        float4* s_lat4 = reinterpret_cast<float4*>(s_lat);
        for (int c4 = tid; c4 < d4; c4 += 256) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int k = 0; k < tk; ++k) {
                const float w = s_rw[k];
                if (w == 0.0f) continue;
                const float4 v = *reinterpret_cast<const float4*>(route_out + (size_t)(base + k) * D_lat + (c4 << 2));
                acc.x = __fmaf_rn(w, v.x, acc.x);
                acc.y = __fmaf_rn(w, v.y, acc.y);
                acc.z = __fmaf_rn(w, v.z, acc.z);
                acc.w = __fmaf_rn(w, v.w, acc.w);
            }
            if (D_lat <= 2048) s_lat4[c4] = acc;
            ss = __fmaf_rn(acc.x, acc.x, ss);
            ss = __fmaf_rn(acc.y, acc.y, ss);
            ss = __fmaf_rn(acc.z, acc.z, ss);
            ss = __fmaf_rn(acc.w, acc.w, ss);
        }
        const float inv = rsqrtf(__fmaf_rn(nc_block_sum256(ss), 1.0f / (float)D_lat, eps));
        __nv_bfloat16* y = dst_bf16 + (size_t)row * D_lat;
        if (D_lat <= 2048) {
            for (int c4 = tid; c4 < d4; c4 += 256) {
                const float4 a4 = s_lat4[c4];
                const uint2 w2 = *reinterpret_cast<const uint2*>(weight + (c4 << 2));
                const float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w2.x));
                const float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w2.y));
                uint2 out2;
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(a4.x, inv), wf0.x), __fmul_rn(__fmul_rn(a4.y, inv), wf0.y));
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(a4.z, inv), wf1.x), __fmul_rn(__fmul_rn(a4.w, inv), wf1.y));
                out2.x = *reinterpret_cast<const uint32_t*>(&b0);
                out2.y = *reinterpret_cast<const uint32_t*>(&b1);
                *reinterpret_cast<uint2*>(y + (c4 << 2)) = out2;
            }
        } else {
            for (int c = tid; c < D_lat; c += 256) {
                float acc = 0.0f;
                for (int k = 0; k < tk; ++k) acc = __fmaf_rn(s_rw[k], route_out[(size_t)(base + k) * D_lat + c], acc);
                y[c] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(acc, inv), __bfloat162float(weight[c])));
            }
        }
        return;
    }

    for (int c = tid; c < D_lat; c += 256) {
            float acc = 0.0f;
            for (int k = 0; k < tk; ++k) {
                acc = __fmaf_rn(s_rw[k], route_out[(size_t)(base + k) * D_lat + c], acc);
            }
            y[c] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(acc, inv), __bfloat162float(weight[c])));
        }
    }
}

// =============================================================================
// 7. ReLU^2 Column-Sparse W2 + Static w1_alive_mask + Conformal Bit-Plane W1
//    All default paths enforce strict 0.0000 KL:
//    - nc_mx_up_g_bf16: grouped MXFP4 W1 with static alive_mask skip -> lossless BF16 + 1-bit active mask
//    - nemochonk_mx_up_bp_bf16: bijective P3+P2 -> P1 -> P0 progressive pruning (`c >= 1.0`) -> BF16 + active mask
//    - nemochonk_mx_down_col_det: zero-atomic 8-warp block-split column-sparse W2 (`w2_col + s2_raw`)
// =============================================================================

struct NcMxUpBf16Args {
    const uint8_t* w;
    unsigned long long e_stride;
    unsigned long long mt_stride;
    const uint8_t* xq;
    const uint8_t* xs;
    const NcMxPlan* plan;
    uint16_t* h_bf16;
    uint32_t* active_mask;
    const uint32_t* alive_mask;
    const unsigned long long* e_offs;
    int rows, top_k, e_first, n_local;
    int nkb, slice, ldx, ldxs, ldh;
    float clamp_c;
    float relu2_tau;
    int pad_tau;
};
static_assert(sizeof(NcMxUpBf16Args) == 128, "NcMxUpBf16Args ABI");

struct NcMxUpBpArgs {
    const uint32_t* p32;
    const uint32_t* p1;
    const uint32_t* p0;
    const uint8_t* s1;
    const uint16_t* rem2;
    const uint16_t* rem3;
    const uint16_t* x_bf16;
    const NcMxPlan* plan;
    uint16_t* h_bf16;
    uint32_t* active_mask;
    const uint32_t* alive_mask;
    int rows, top_k, nkb, slice, ldx, ldh;
    float clamp_c, conf_c;
    float relu2_tau;
    int pad_tau;
};
static_assert(sizeof(NcMxUpBpArgs) == 128, "NcMxUpBpArgs ABI");

struct NcMxDownColArgs {
    const uint8_t* w2_col;
    const uint8_t* s2_raw;
    const uint16_t* h_bf16;
    const uint32_t* active_mask;
    const NcMxPlan* plan;
    float* route_out;
    int n_local, nkb, slice, dim, ldh, pad0;
};
static_assert(sizeof(NcMxDownColArgs) == 72, "NcMxDownColArgs ABI");

__device__ __forceinline__ float nc_e2m1_decode(uint32_t nib) {
    const float mag =
        (nib & 7u) == 0u ? 0.0f :
        (nib & 7u) == 1u ? 0.5f :
        (nib & 7u) == 2u ? 1.0f :
        (nib & 7u) == 3u ? 1.5f :
        (nib & 7u) == 4u ? 2.0f :
        (nib & 7u) == 5u ? 3.0f :
        (nib & 7u) == 6u ? 4.0f : 6.0f;
    return (nib & 8u) ? -mag : mag;
}

__device__ __forceinline__ float nc_e8m0_to_f32_exact(uint8_t exp_b) {
    if (exp_b == 0u) return 5.87747175e-39f; // 2^-127
    if (exp_b == 255u) return 0.0f;
    return __uint_as_float((uint32_t)exp_b << 23);
}

template <int NT>
__device__ __forceinline__ void nc_mx_up_g_bf16_body(const NcMxUpBf16Args& p) {
    __shared__ uint32_t s_m[2][NT * 8];
    const NcMxPlan* P = p.plan;
    const int n_dist = __ldg(&P->n_dist);
    if (n_dist <= 0) return;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int nq = p.slice >> 5, nkq = (p.nkb + 3) >> 2;
    const int nitems = n_dist * nq;

    for (int item = blockIdx.x; item < nitems; item += gridDim.x) {
        const int d = item / nq, q = item - d * nq;
        const int e = (int)__ldg(&P->dist_e[d]);
        const int c = (int)__ldg(&P->cnt[d]);
        const int st = (int)__ldg(&P->start[d]);
        const uint32_t aw = p.alive_mask ? __ldg(p.alive_mask + (size_t)e * nq + q) : 0xFFFFFFFFu;
        if (aw == 0u) {
            if (warp == 0) {
                for (int s = lane; s < c; s += 32) {
                    const int r = (int)__ldg(&P->sorted[st + s]);
                    p.active_mask[(size_t)r * nq + q] = 0u;
                }
            }
            continue;
        }

        const int j = 2 * q + warp;
        const size_t e_off = p.e_offs ? (size_t)__ldg(&p.e_offs[e]) : (size_t)e * p.e_stride;
        const uint8_t* A  = p.w + e_off + (size_t)j * p.mt_stride;
        const uint8_t* As = A + (size_t)p.nkb * NC_MX_CODES_UNIT;

        const uint8_t* bq[NT];
        const uint8_t* bs[NT];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int s = nt * 8 + g;
            const int row = (s < c) ? ((int)__ldg(&P->sorted[st + s]) / p.top_k) : -1;
            bq[nt] = (row >= 0) ? (p.xq + (size_t)row * p.ldx)  : nullptr;
            bs[nt] = (row >= 0) ? (p.xs + (size_t)row * p.ldxs) : nullptr;
        }
        const int live_nt = (c + 7) >> 3;
        float acc[NT][4];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;

        if constexpr (NT == 1 || NT == 2) {
            if (nkq > 0) {
                NcMxQuad<NT> Q0, Q1;
                nc_mx_load_quad<NT>(Q0, A, As, 0, p.nkb, lane, g, t, bq, bs, live_nt);
                int kq = 0;
                for (; kq + 1 < nkq; kq += 2) {
                    nc_mx_load_quad<NT>(Q1, A, As, kq + 1, p.nkb, lane, g, t, bq, bs, live_nt);
                    nc_mx_compute_quad<NT>(Q0, kq, p.nkb, acc);
                    if (kq + 2 < nkq) {
                        nc_mx_load_quad<NT>(Q0, A, As, kq + 2, p.nkb, lane, g, t, bq, bs, live_nt);
                    }
                    nc_mx_compute_quad<NT>(Q1, kq + 1, p.nkb, acc);
                }
                if (kq < nkq) {
                    nc_mx_compute_quad<NT>(Q0, kq, p.nkb, acc);
                }
            }
        } else {
            for (int kq = 0; kq < nkq; ++kq) {
                NcMxQuad<NT> Q;
                nc_mx_load_quad<NT>(Q, A, As, kq, p.nkb, lane, g, t, bq, bs, live_nt);
                nc_mx_compute_quad<NT>(Q, kq, p.nkb, acc);
            }
        }

        const int c0_off = warp * 16 + g;
        const bool a0 = ((aw >> c0_off) & 1u) != 0u;
        const bool a1 = ((aw >> (c0_off + 8)) & 1u) != 0u;
        const int c0 = q * 32 + c0_off;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int s = nt * 8 + 2 * t + i;
                const bool ok = (s < c);
                const float v0 = (ok && a0 && acc[nt][i] > p.relu2_tau) ? nc_clamped_relu2_bf16(acc[nt][i], p.clamp_c)     : 0.0f;
                const float v1 = (ok && a1 && acc[nt][2 + i] > p.relu2_tau) ? nc_clamped_relu2_bf16(acc[nt][2 + i], p.clamp_c) : 0.0f;
                const uint16_t b0 = (uint16_t)__bfloat16_as_ushort(__float2bfloat16_rn(v0));
                const uint16_t b1 = (uint16_t)__bfloat16_as_ushort(__float2bfloat16_rn(v1));
                if (ok) {
                    const int r = (int)__ldg(&P->sorted[st + s]);
                    p.h_bf16[(size_t)r * p.ldh + c0]     = b0;
                    p.h_bf16[(size_t)r * p.ldh + c0 + 8] = b1;
                }
                uint32_t m_bits = 0u;
                if ((b0 & 0x7FFFu) != 0u) m_bits |= (1u << c0_off);
                if ((b1 & 0x7FFFu) != 0u) m_bits |= (1u << (c0_off + 8));
                m_bits |= __shfl_xor_sync(0xFFFFFFFFu, m_bits, 4);
                m_bits |= __shfl_xor_sync(0xFFFFFFFFu, m_bits, 8);
                m_bits |= __shfl_xor_sync(0xFFFFFFFFu, m_bits, 16);
                if (g == 0) s_m[warp][s] = m_bits;
            }
        }
        __syncthreads();
        if (warp == 0 && g == 0) {
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int s = nt * 8 + 2 * t + i;
                    if (s < c) {
                        const int r = (int)__ldg(&P->sorted[st + s]);
                        p.active_mask[(size_t)r * nq + q] = (s_m[0][s] | s_m[1][s]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

#define NC_MX_UP_BF16(NT, MIN_CTA) \
extern "C" __global__ void __launch_bounds__(64, MIN_CTA) nemochonk_mx_up_g_bf16_##NT(const NcMxUpBf16Args p) { \
    NC_PDL_ENTRY(); \
    nc_mx_up_g_bf16_body<NT>(p); \
}
NC_MX_UP_BF16(1, 8)
NC_MX_UP_BF16(2, 6)
NC_MX_UP_BF16(3, 4)
NC_MX_UP_BF16(4, 3)
#undef NC_MX_UP_BF16

// Bijective Conformal Bit-Plane W1 progressive pruning (`M <= 8`, strict `0.0000 KL` at `conf_c >= 1.0`).
// Grid: (n_dist * (slice / 32), 1, 1), Block: 256 (8 warps process 32 neurons/block).
template <int MAX_C>
__device__ __forceinline__ void nc_mx_up_bp_body(const NcMxUpBpArgs& p) {
    __shared__ uint16_t s_x[MAX_C][1536];
    __shared__ float s_xnorm[MAX_C];
    __shared__ uint32_t s_amask[32];
    const NcMxPlan* P = p.plan;
    const int n_dist = __ldg(&P->n_dist);
    const int nq = p.slice >> 5;
    if (n_dist <= 0 || nq <= 0) return;

    const int item = (int)blockIdx.x;
    const int d = item / nq;
    const int ub = item - d * nq;
    if (d >= n_dist) return;

    const int e = (int)__ldg(&P->dist_e[d]);
    const int c = min((int)__ldg(&P->cnt[d]), MAX_C);
    const int st = (int)__ldg(&P->start[d]);
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    const uint32_t aw = p.alive_mask ? __ldg(p.alive_mask + (size_t)e * nq + ub) : 0xFFFFFFFFu;
    if (aw == 0u) {
        if (tid < c) {
            const int r = (int)__ldg(&P->sorted[st + tid]);
            p.active_mask[(size_t)r * nq + ub] = 0u;
        }
        return;
    }

    const int dim = p.nkb << 5;
    for (int s = 0; s < c; ++s) {
        const int row = (int)__ldg(&P->sorted[st + s]) / p.top_k;
        const uint16_t* xr = p.x_bf16 + (size_t)row * p.ldx;
        float sq = 0.0f;
        for (int k = tid; k < dim; k += 256) {
            const uint16_t xb = xr[k];
            s_x[s][k] = xb;
            const float xf = __bfloat162float(__ushort_as_bfloat16(xb));
            sq = fmaf(xf, xf, sq);
        }
        sq = nc_block_sum256(sq);
        if (tid == 0) s_xnorm[s] = sqrtf(sq);
        __syncthreads();
    }
    if (tid < 32) s_amask[tid] = 0u;
    __syncthreads();

    const size_t nkb_s = (size_t)p.nkb;
    const size_t exp_u_base = (size_t)e * p.slice + ub * 32;
    const int n_pass = (p.nkb + 31) >> 5;

    for (int u_off = warp; u_off < 32; u_off += 8) {
        if (((aw >> u_off) & 1u) == 0u) {
            if (lane < c) {
                const int r = (int)__ldg(&P->sorted[st + lane]);
                p.h_bf16[(size_t)r * p.ldh + ub * 32 + u_off] = 0u;
            }
            continue;
        }
        const size_t u_glob = exp_u_base + u_off;
        const uint32_t* p32_u = p.p32 + u_glob * nkb_s * 2;
        const uint32_t* p1_u  = p.p1  + u_glob * nkb_s;
        const uint32_t* p0_u  = p.p0  + u_glob * nkb_s;
        const uint8_t*  s1_u  = p.s1  + u_glob * nkb_s;

        // Stage 1: P3+P2 2-bit screen (`W_hi = +-3.5 / +-0.5`)
        float acc[MAX_C];
        #pragma unroll
        for (int s = 0; s < MAX_C; ++s) acc[s] = 0.0f;

        for (int pass = 0; pass < n_pass; ++pass) {
            const int kb = pass * 32 + lane;
            if (kb < p.nkb) {
                const uint2 w32 = *reinterpret_cast<const uint2*>(p32_u + (size_t)kb * 2);
                const float sf = nc_e8m0_to_f32_exact(__ldg(s1_u + kb));
                const uint32_t bp3 = w32.x, bp2 = w32.y;
                #pragma unroll
                for (int s = 0; s < MAX_C; ++s) {
                    if (s >= c) break;
                    float sub = 0.0f;
                    const uint16_t* sx = &s_x[s][kb * 32];
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        const uint32_t s_b = (bp3 >> j) & 1u;
                        const uint32_t b2_b = (bp2 >> j) & 1u;
                        const float mag = b2_b ? 3.5f : 0.5f;
                        const float w = s_b ? -mag : mag;
                        sub = fmaf(w, __bfloat162float(__ushort_as_bfloat16(sx[j])), sub);
                    }
                    acc[s] = fmaf(sub, sf, acc[s]);
                }
            }
        }
        bool need_p1 = false;
        const float r2_f = __half2float(__ushort_as_half(__ldg(p.rem2 + u_glob)));
        #pragma unroll
        for (int s = 0; s < MAX_C; ++s) {
            if (s >= c) break;
            float tot = acc[s];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, o);
            if (lane == 0 && tot + p.conf_c * r2_f * s_xnorm[s] > p.relu2_tau) need_p1 = true;
        }
        need_p1 = (__shfl_sync(0xFFFFFFFFu, need_p1 ? 1 : 0, 0) != 0);
        if (!need_p1) {
            if (lane < c) {
                const int r = (int)__ldg(&P->sorted[st + lane]);
                p.h_bf16[(size_t)r * p.ldh + ub * 32 + u_off] = 0u;
            }
            continue;
        }

        // Stage 2: P1 3-bit refinement
        #pragma unroll
        for (int s = 0; s < MAX_C; ++s) acc[s] = 0.0f;
        for (int pass = 0; pass < n_pass; ++pass) {
            const int kb = pass * 32 + lane;
            if (kb < p.nkb) {
                const uint2 w32 = *reinterpret_cast<const uint2*>(p32_u + (size_t)kb * 2);
                const uint32_t bp3 = w32.x, bp2 = w32.y;
                const uint32_t bp1 = __ldg(p1_u + kb);
                const float sf = nc_e8m0_to_f32_exact(__ldg(s1_u + kb));
                #pragma unroll
                for (int s = 0; s < MAX_C; ++s) {
                    if (s >= c) break;
                    float sub = 0.0f;
                    const uint16_t* sx = &s_x[s][kb * 32];
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        const uint32_t s_b = (bp3 >> j) & 1u;
                        const uint32_t idx = (((bp2 >> j) & 1u) << 1) | ((bp1 >> j) & 1u);
                        const float mag = (idx == 0u) ? 0.25f : (idx == 1u) ? 1.25f : (idx == 2u) ? 2.5f : 5.0f;
                        const float w = s_b ? -mag : mag;
                        sub = fmaf(w, __bfloat162float(__ushort_as_bfloat16(sx[j])), sub);
                    }
                    acc[s] = fmaf(sub, sf, acc[s]);
                }
            }
        }
        bool need_p0 = false;
        const float r3_f = __half2float(__ushort_as_half(__ldg(p.rem3 + u_glob)));
        #pragma unroll
        for (int s = 0; s < MAX_C; ++s) {
            if (s >= c) break;
            float tot = acc[s];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, o);
            if (lane == 0 && tot + p.conf_c * r3_f * s_xnorm[s] > p.relu2_tau) need_p0 = true;
        }
        need_p0 = (__shfl_sync(0xFFFFFFFFu, need_p0 ? 1 : 0, 0) != 0);
        if (!need_p0) {
            if (lane < c) {
                const int r = (int)__ldg(&P->sorted[st + lane]);
                p.h_bf16[(size_t)r * p.ldh + ub * 32 + u_off] = 0u;
            }
            continue;
        }

        // Stage 3: P0 exact 4-bit E2M1 reconstruction & clamped_relu2
        #pragma unroll
        for (int s = 0; s < MAX_C; ++s) acc[s] = 0.0f;
        for (int pass = 0; pass < n_pass; ++pass) {
            const int kb = pass * 32 + lane;
            if (kb < p.nkb) {
                const uint2 w32 = *reinterpret_cast<const uint2*>(p32_u + (size_t)kb * 2);
                const uint32_t bp3 = w32.x, bp2 = w32.y;
                const uint32_t bp1 = __ldg(p1_u + kb);
                const uint32_t bp0 = __ldg(p0_u + kb);
                const float sf = nc_e8m0_to_f32_exact(__ldg(s1_u + kb));
                #pragma unroll
                for (int s = 0; s < MAX_C; ++s) {
                    if (s >= c) break;
                    float sub = 0.0f;
                    const uint16_t* sx = &s_x[s][kb * 32];
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        const uint32_t nib = (((bp3 >> j) & 1u) << 3) | (((bp2 >> j) & 1u) << 2)
                                           | (((bp1 >> j) & 1u) << 1) | ((bp0 >> j) & 1u);
                        const float w = nc_e2m1_decode(nib);
                        sub = fmaf(w, __bfloat162float(__ushort_as_bfloat16(sx[j])), sub);
                    }
                    acc[s] = fmaf(sub, sf, acc[s]);
                }
            }
        }
        uint32_t act_mask_u = 0u;
        #pragma unroll
        for (int s = 0; s < MAX_C; ++s) {
            if (s >= c) break;
            float tot = acc[s];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, o);
            if (lane == 0) {
                const float v = (tot > p.relu2_tau) ? nc_clamped_relu2_bf16(tot, p.clamp_c) : 0.0f;
                const uint16_t hb = (uint16_t)__bfloat16_as_ushort(__float2bfloat16_rn(v));
                const int r = (int)__ldg(&P->sorted[st + s]);
                p.h_bf16[(size_t)r * p.ldh + ub * 32 + u_off] = hb;
                if ((hb & 0x7FFFu) != 0u) act_mask_u |= (1u << s);
            }
        }
        if (lane == 0 && act_mask_u != 0u) {
            s_amask[u_off] = act_mask_u;
        }
    }
    __syncthreads();
    if (tid < c) {
        const int r = (int)__ldg(&P->sorted[st + tid]);
        uint32_t am = 0u;
        #pragma unroll
        for (int u_off = 0; u_off < 32; ++u_off) {
            if ((s_amask[u_off] >> tid) & 1u) am |= (1u << u_off);
        }
        p.active_mask[(size_t)r * nq + ub] = am;
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) nemochonk_mx_up_bp_bf16_c1(const NcMxUpBpArgs p) {
    NC_PDL_ENTRY();
    nc_mx_up_bp_body<1>(p);
}
extern "C" __global__ void __launch_bounds__(256, 2) nemochonk_mx_up_bp_bf16_c4(const NcMxUpBpArgs p) {
    NC_PDL_ENTRY();
    nc_mx_up_bp_body<4>(p);
}
extern "C" __global__ void __launch_bounds__(256, 1) nemochonk_mx_up_bp_bf16_c8(const NcMxUpBpArgs p) {
    NC_PDL_ENTRY();
    nc_mx_up_bp_body<8>(p);
}

// Fast paired E2M1 -> FP32x2 unpack via Blackwell hardware `cvt.rn.f16x2.e2m1x2`
__device__ __forceinline__ float2 nc_mx_e2m1x2_f32(uint8_t byte_val) {
    uint32_t h2;
    const uint16_t packed = (uint16_t)byte_val;
    asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }"
        : "=r"(h2) : "h"(packed));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

// High-BW 8-warp block-split ReLU^2 column-sparse W2 (`w2_col + s2_raw`, ZERO binary search!) for M <= 8.
// Grid: (n_dist, ceil(D_lat / 256), 1), Block: 256 (8 warps x 32 lanes = 256 dims/warp = 128B full cache line!).
// - Warps split 32-neuron blocks `b = warp; b < nkb; b += 8` -> each non-empty block loads `s2_raw` ONCE (1 uint2 = 8 scales!)
// - Zero binary search, zero escape table, zero inner barriers, 4x paired `cvt.rn.f16x2.e2m1x2`, 0 `.local` spills!
template <int MAX_S>
__device__ __forceinline__ void nc_mx_down_col_pass(
        const NcMxDownColArgs& p, int d0, int c_cur, int s0, int st,
        const NcMxPlan* P,
        const uint8_t* __restrict__ w2_e, const uint8_t* __restrict__ s2_e) {
    __shared__ float s_red[8][256];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d_base = d0 + lane * 8;
    const bool lane_ok = (d_base + 7 < p.dim);
    const int d_cb = p.dim >> 1;

    int routes[MAX_S];
    float out[MAX_S][8];
    #pragma unroll
    for (int s = 0; s < MAX_S; ++s) {
        routes[s] = (s < c_cur) ? (int)__ldg(&P->sorted[st + s0 + s]) : 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) out[s][j] = 0.0f;
    }

    if (lane_ok) {
        const int dw_off = d_base >> 1;
        for (int b = warp; b < p.nkb; b += 8) {
            uint32_t rmask[MAX_S];
            uint32_t u_mask = 0u;
            #pragma unroll
            for (int s = 0; s < MAX_S; ++s) {
                const uint32_t rm = (s < c_cur) ? __ldg(p.active_mask + (size_t)routes[s] * p.nkb + b) : 0u;
                rmask[s] = rm;
                u_mask |= rm;
            }
            if (u_mask == 0u) continue;

            float bacc[MAX_S][8];
            #pragma unroll
            for (int s = 0; s < MAX_S; ++s) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) bacc[s][j] = 0.0f;
            }

            uint32_t ms = u_mask;
            while (ms) {
                const int bit = __ffs(ms) - 1;
                ms &= (ms - 1u);
                const uint32_t p8 = nc_ldw1_ef(
                    w2_e + (size_t)(b * 32 + bit) * d_cb + dw_off);
                const float2 f0 = nc_mx_e2m1x2_f32((uint8_t)( p8        & 0xFFu));
                const float2 f1 = nc_mx_e2m1x2_f32((uint8_t)((p8 >>  8) & 0xFFu));
                const float2 f2 = nc_mx_e2m1x2_f32((uint8_t)((p8 >> 16) & 0xFFu));
                const float2 f3 = nc_mx_e2m1x2_f32((uint8_t)((p8 >> 24) & 0xFFu));
                #pragma unroll
                for (int s = 0; s < MAX_S; ++s) {
                    if constexpr (MAX_S == 1) {
                        const uint16_t h16 = __ldg(p.h_bf16 + (size_t)routes[0] * p.ldh + b * 32 + bit);
                        const float hv = __bfloat162float(__ushort_as_bfloat16(h16));
                        bacc[0][0] = fmaf(hv, f0.x, bacc[0][0]);
                        bacc[0][1] = fmaf(hv, f0.y, bacc[0][1]);
                        bacc[0][2] = fmaf(hv, f1.x, bacc[0][2]);
                        bacc[0][3] = fmaf(hv, f1.y, bacc[0][3]);
                        bacc[0][4] = fmaf(hv, f2.x, bacc[0][4]);
                        bacc[0][5] = fmaf(hv, f2.y, bacc[0][5]);
                        bacc[0][6] = fmaf(hv, f3.x, bacc[0][6]);
                        bacc[0][7] = fmaf(hv, f3.y, bacc[0][7]);
                    } else if (s < c_cur && ((rmask[s] >> bit) & 1u) != 0u) {
                        const uint16_t h16 = __ldg(p.h_bf16 + (size_t)routes[s] * p.ldh + b * 32 + bit);
                        const float hv = __bfloat162float(__ushort_as_bfloat16(h16));
                        bacc[s][0] = fmaf(hv, f0.x, bacc[s][0]);
                        bacc[s][1] = fmaf(hv, f0.y, bacc[s][1]);
                        bacc[s][2] = fmaf(hv, f1.x, bacc[s][2]);
                        bacc[s][3] = fmaf(hv, f1.y, bacc[s][3]);
                        bacc[s][4] = fmaf(hv, f2.x, bacc[s][4]);
                        bacc[s][5] = fmaf(hv, f2.y, bacc[s][5]);
                        bacc[s][6] = fmaf(hv, f3.x, bacc[s][6]);
                        bacc[s][7] = fmaf(hv, f3.y, bacc[s][7]);
                    }
                }
            }

            // Single coalesced 8-byte load for all 8 raw UE8M0 scales (0 binary search!)
            const uint2 sc8 = nc_ldw2_ef(s2_e + (size_t)b * p.dim + d_base);
            const float sc[8] = {
                nc_e8m0_to_f32_exact((uint8_t)( sc8.x        & 0xFFu)),
                nc_e8m0_to_f32_exact((uint8_t)((sc8.x >>  8) & 0xFFu)),
                nc_e8m0_to_f32_exact((uint8_t)((sc8.x >> 16) & 0xFFu)),
                nc_e8m0_to_f32_exact((uint8_t)((sc8.x >> 24) & 0xFFu)),
                nc_e8m0_to_f32_exact((uint8_t)( sc8.y        & 0xFFu)),
                nc_e8m0_to_f32_exact((uint8_t)((sc8.y >>  8) & 0xFFu)),
                nc_e8m0_to_f32_exact((uint8_t)((sc8.y >> 16) & 0xFFu)),
                nc_e8m0_to_f32_exact((uint8_t)((sc8.y >> 24) & 0xFFu)),
            };
            #pragma unroll
            for (int s = 0; s < MAX_S; ++s) {
                if (s < c_cur) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        out[s][j] = fmaf(bacc[s][j], sc[j], out[s][j]);
                    }
                }
            }
        }
    }

    // Final single-pass 8-warp SMEM reduction (1 col/thread, 1 barrier per route!)
    #pragma unroll
    for (int s = 0; s < MAX_S; ++s) {
        if (s >= c_cur) break;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_red[warp][lane * 8 + j] = out[s][j];
        }
        __syncthreads();
        const int col = d0 + tid;
        if (col < p.dim) {
            const float v = ((s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]))
                          + ((s_red[4][tid] + s_red[5][tid]) + (s_red[6][tid] + s_red[7][tid]));
            p.route_out[(size_t)routes[s] * p.dim + col] = v;
        }
        if (s + 1 < c_cur) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) nemochonk_mx_down_col_det(const NcMxDownColArgs p) {
    NC_PDL_ENTRY();
    const NcMxPlan* P = p.plan;
    const int n_dist = __ldg(&P->n_dist);
    const int d = (int)blockIdx.x;
    const int d0 = (int)blockIdx.y * 256;
    if (d >= n_dist || d0 >= p.dim) return;

    const int e = (int)__ldg(&P->dist_e[d]);
    const int c = (int)__ldg(&P->cnt[d]);
    const int st = (int)__ldg(&P->start[d]);
    const int d_cb = p.dim >> 1;
    const uint8_t* w2_e = p.w2_col + (size_t)e * p.slice * d_cb;
    const uint8_t* s2_e = p.s2_raw + (size_t)e * p.nkb * p.dim;

    if (c == 1) {
        nc_mx_down_col_pass<1>(p, d0, 1, 0, st, P, w2_e, s2_e);
        return;
    }
    // Step by <=2 routes per pass so peak registers stay <=56/thread -> 4 CTAs/SM occupancy
    // across C1..C32 (94%+ of active experts have c <= 2 even at M = 32!) with higher per-pass sparsity.
    for (int s0 = 0; s0 < c; s0 += 2) {
        const int c_cur = min(2, c - s0);
        if (c_cur == 1) {
            nc_mx_down_col_pass<1>(p, d0, 1, s0, st, P, w2_e, s2_e);
        } else {
            nc_mx_down_col_pass<2>(p, d0, 2, s0, st, P, w2_e, s2_e);
        }
        if (s0 + 2 < c) __syncthreads();
    }
}

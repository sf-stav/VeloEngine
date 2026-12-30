#pragma once
// gpu_glm53/00_common.cuh — Common primitives for GLM-5.3 & GLM-5.3-Flash:
//   - warp/block reductions
//   - RMSNorm (exact HF Glm5NextTextRMSNorm / GlmMoeDsaRMSNorm BF16 rounding)
//   - LayerNorm with weight + bias (FP32 stats, for DSA indexer.k_norm & vision merger)
//   - SwiGLU with optional swiglu_limit clamping (gate <= limit, -limit <= up <= limit)
//   - MTP enorm(embed) || hnorm(hidden) fused concat-RMSNorm
//   - JSON schema bitmask filter on BF16 logits, argmax, exact descending top-64

__device__ __forceinline__ float glm53_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float glm53_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

// Clamped or unclamped SwiGLU pair:
//   When limit > 0.0f (GLM-5.3-Flash swiglu_limit = 10.0):
//     gate = min(gate, limit)          (NO lower clamp on gate! Matches modeling_glm5_next.py L103/L1625)
//     up   = clamp(up, -limit, +limit)
//   out = silu(gate) * up
__device__ __forceinline__ float glm53_swiglu_pair(float gate, float up, float limit) {
    if (limit > 0.0f) {
        gate = fminf(gate, limit);
        up = fminf(fmaxf(up, -limit), limit);
    }
    const float silu = gate / (1.0f + expf(-gate));
    return silu * up;
}

// RMSNorm matching Glm5NextTextRMSNorm / GlmMoeDsaRMSNorm:
//   normalized = bf16(x_f32 * rsqrt(mean(x_f32^2) + eps))
//   out = bf16(weight_bf16 * float(normalized))
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_rmsnorm_bf16(
        const __nv_bfloat16* __restrict__ src,
        const __nv_bfloat16* __restrict__ weight,
        __nv_bfloat16* __restrict__ out,
        int M, int D, float eps) {
    GLM53_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* x = src + (size_t)row * D;
    __nv_bfloat16* y = out + (size_t)row * D;

    float sq = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = __bfloat162float(x[i]);
        sq = fmaf(v, v, sq);
    }
    __shared__ float s_w[8];
    const float ws = glm53_warp_sum(sq);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float tot = (tid < 8) ? s_w[tid] : 0.0f;
    tot = glm53_warp_sum(tot);
    if (tid == 0) s_w[0] = rsqrtf(tot / (float)D + eps);
    __syncthreads();
    const float inv = s_w[0];

    for (int i = tid; i < D; i += 256) {
        const float n_bf = __bfloat162float(__float2bfloat16_rn(__bfloat162float(x[i]) * inv));
        y[i] = __float2bfloat16_rn(n_bf * __bfloat162float(weight[i]));
    }
}

// Fused MTP concat RMSNorm:
//   out[row, 0..D)    = RMSNorm(embed[row, 0..D), enorm)
//   out[row, D..2*D)  = RMSNorm(hidden[row, 0..D), hnorm)
// grid: (M, 2), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_mtp_concat_norm_bf16(
        const __nv_bfloat16* __restrict__ embed,
        const __nv_bfloat16* __restrict__ hidden,
        const __nv_bfloat16* __restrict__ enorm,
        const __nv_bfloat16* __restrict__ hnorm,
        __nv_bfloat16* __restrict__ out,
        int M, int D, float eps) {
    GLM53_PDL_ENTRY();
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
    const float ws = glm53_warp_sum(sq);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float tot = (tid < 8) ? s_w[tid] : 0.0f;
    tot = glm53_warp_sum(tot);
    if (tid == 0) s_w[0] = rsqrtf(tot / (float)D + eps);
    __syncthreads();
    const float inv = s_w[0];

    for (int i = tid; i < D; i += 256) {
        const float n_bf = __bfloat162float(__float2bfloat16_rn(__bfloat162float(x[i]) * inv));
        y[i] = __float2bfloat16_rn(n_bf * __bfloat162float(w[i]));
    }
}

// FP32 LayerNorm with weight + bias (DSA indexer.k_norm D=128 & Vision PatchMerger post_projection_norm D=4096).
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_layernorm_bf16(
        const __nv_bfloat16* __restrict__ src,
        const __nv_bfloat16* __restrict__ weight,
        const __nv_bfloat16* __restrict__ bias,
        __nv_bfloat16* __restrict__ out,
        int M, int D, float eps) {
    GLM53_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* x = src + (size_t)row * D;
    __nv_bfloat16* y = out + (size_t)row * D;

    float sum = 0.0f;
    for (int i = tid; i < D; i += 256) sum += __bfloat162float(x[i]);
    __shared__ float s_w[8];
    __shared__ float s_val;
    float ws = glm53_warp_sum(sum);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float mean = (tid < 8) ? s_w[tid] : 0.0f;
    mean = glm53_warp_sum(mean) / (float)D;
    if (tid == 0) s_val = mean;
    __syncthreads();
    mean = s_val;
    __syncthreads();

    float var = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float d = __bfloat162float(x[i]) - mean;
        var = fmaf(d, d, var);
    }
    ws = glm53_warp_sum(var);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float inv = (tid < 8) ? s_w[tid] : 0.0f;
    inv = rsqrtf(glm53_warp_sum(inv) / (float)D + eps);
    if (tid == 0) s_val = inv;
    __syncthreads();
    inv = s_val;

    for (int i = tid; i < D; i += 256) {
        const float v = (__bfloat162float(x[i]) - mean) * inv;
        const float b = (bias != nullptr) ? __bfloat162float(bias[i]) : 0.0f;
        y[i] = __float2bfloat16_rn(fmaf(v, __bfloat162float(weight[i]), b));
    }
}

// Element-wise SwiGLU on separate gate [N] and up [N] buffers -> out [N], with optional swiglu_limit.
// grid: ((N + 255) / 256, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_swiglu_bf16(
        const __nv_bfloat16* __restrict__ gate,
        const __nv_bfloat16* __restrict__ up,
        __nv_bfloat16* __restrict__ out,
        int N, float limit) {
    GLM53_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= N) return;
    const float g = __bfloat162float(gate[idx]);
    const float u = __bfloat162float(up[idx]);
    out[idx] = __float2bfloat16_rn(glm53_swiglu_pair(g, u, limit));
}

// BF16 vector add: dst[i] = bf16(float(dst[i]) + float(src[i])).
extern "C" __global__ __launch_bounds__(256) void glm53_bf16_add_inplace(
        __nv_bfloat16* __restrict__ dst,
        const __nv_bfloat16* __restrict__ src,
        int N) {
    GLM53_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= N) return;
    dst[idx] = __float2bfloat16_rn(__bfloat162float(dst[idx]) + __bfloat162float(src[idx]));
}

// Add TP-sliced routed_out [M, n_local] into dst [M, H] at columns [col0, col0 + n_local).
extern "C" __global__ __launch_bounds__(256) void glm53_bf16_add_slice_inplace(
        __nv_bfloat16* __restrict__ dst,
        const __nv_bfloat16* __restrict__ src,
        int M, int H, int col0, int n_local) {
    GLM53_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int tot = M * n_local;
    if (idx >= tot) return;
    const int row = idx / n_local;
    const int col = idx - row * n_local;
    const size_t d_idx = (size_t)row * H + col0 + col;
    dst[d_idx] = __float2bfloat16_rn(__bfloat162float(dst[d_idx]) + __bfloat162float(src[idx]));
}

extern "C" __global__ __launch_bounds__(256) void glm53_bf16_to_f32(
        const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int N) {
    GLM53_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= N) return;
    dst[idx] = __bfloat162float(src[idx]);
}

extern "C" __global__ __launch_bounds__(256) void glm53_f32_to_bf16(
        const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int N) {
    GLM53_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= N) return;
    dst[idx] = __float2bfloat16_rn(src[idx]);
}

// Embedding gather (handles vocab-sharded or full embed_tokens):
// Writes row `ids[t] - v0` when `v0 <= ids[t] < v1`, else zeros.
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_embed_gather_bf16(
        const __nv_bfloat16* __restrict__ table,
        const int* __restrict__ ids,
        __nv_bfloat16* __restrict__ out,
        int M, int H, int v0, int v1) {
    GLM53_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int id = ids[t];
    __nv_bfloat16* dst = out + (size_t)t * H;
    if (id >= v0 && id < v1) {
        const __nv_bfloat16* src = table + (size_t)(id - v0) * H;
        for (int i = threadIdx.x; i < H; i += 256) dst[i] = src[i];
    } else {
        const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
        for (int i = threadIdx.x; i < H; i += 256) dst[i] = z;
    }
}

// JSON Schema FSM logit bitmask filter on BF16 logits [M, V_local] (vocab band [v0, v0 + V_local)).
// Sets disallowed tokens to exact BF16 -infinity (0xFF80u).
// grid: ((V_local + 255) / 256, M), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_apply_schema_mask(
        __nv_bfloat16* __restrict__ logits,
        const uint32_t* __restrict__ words,
        const int* __restrict__ flags,
        int nw, int vn, int v0) {
    GLM53_PDL_ENTRY();
    const int row = (int)blockIdx.y;
    if (flags[row] == 0) return;
    const int i = (int)blockIdx.x * 256 + threadIdx.x;
    if (i >= vn) return;
    const int t = v0 + i;
    const int w = t >> 5;
    const uint32_t* W = words + (size_t)row * (size_t)nw;
    if (w >= nw || ((W[w] >> (t & 31)) & 1u) == 0u) {
        logits[(size_t)row * (size_t)vn + (size_t)i] = __ushort_as_bfloat16((unsigned short)0xFF80u);
    }
}

// Argmax over local logits [M, V_local] BF16 -> (val_f32, global_idx_i32) per row.
// Skips non-finite / schema-masked (-inf) entries cleanly (`out_idx = -1` if entire slice masked).
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_argmax_bf16(
        const __nv_bfloat16* __restrict__ logits,
        float* __restrict__ out_val,
        int* __restrict__ out_idx,
        int M, int V_local, int v_offset) {
    GLM53_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* l = logits + (size_t)row * V_local;
    float best_v = -1e30f;
    int best_i = -1;
    for (int i = tid; i < V_local; i += 256) {
        const float v = __bfloat162float(l[i]);
        if (isfinite(v) && (best_i < 0 || v > best_v || (v == best_v && i < best_i))) {
            best_v = v;
            best_i = i;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if ((tid & 31) == 0) { sv[tid >> 5] = best_v; si[tid >> 5] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = -1e30f;
        int bi = -1;
        for (int w = 0; w < 8; ++w) {
            if (si[w] >= 0 && (bi < 0 || sv[w] > bv || (sv[w] == bv && si[w] < bi))) {
                bv = sv[w];
                bi = si[w];
            }
        }
        out_val[row] = bv;
        out_idx[row] = (bi >= 0) ? (v_offset + bi) : -1;
    }
}

// Order-preserving 16-bit unsigned key for finite BF16 (NaN / -inf map to 0 so they sort last).
__device__ __forceinline__ uint32_t glm53_bf16_to_ord16(uint16_t raw, bool& valid) {
    // BF16 NaN: (raw & 0x7FFF) > 0x7F80; +/-Inf: (raw & 0x7FFF) == 0x7F80
    if ((raw & 0x7FFFu) >= 0x7F80u) {
        valid = false;
        return 0u;
    }
    valid = true;
    // Map -0.0 (0x8000) to +0.0 (0x0000) so +/-0 tie deterministically by lowest index!
    if (raw == 0x8000u) raw = 0x0000u;
    return (raw & 0x8000u) ? (uint32_t)(0xFFFFu - raw) : (uint32_t)(raw | 0x8000u);
}

// 100% mathematically bit-exact 2-pass BF16 ordered-uint16 radix top-K (K <= 64, ~30x faster than 64-pass!).
// Zero spills, schema-mask-safe (`-inf`/NaN -> `(-1e30f, -1)`), deterministic tie-break (lowest index first).
__device__ __forceinline__ void glm53_topk64_bf16_body(
        const __nv_bfloat16* __restrict__ row_logits,
        float* __restrict__ row_out_val,
        int* __restrict__ row_out_idx,
        int V_local, int v_offset, int K,
        bool interleaved_out,
        float* __restrict__ packed_out) {
    const int tid = threadIdx.x;
    const uint16_t* raw_ptr = reinterpret_cast<const uint16_t*>(row_logits);
    const int target_k = (V_local < K) ? V_local : K;

    __shared__ uint32_t hist[2048];
    __shared__ float c_val[512];
    __shared__ int c_id[512];
    __shared__ uint32_t s_shift, s_cut, s_mode, s_above;
    __shared__ int c_cnt;

    // Pass 1: 11-bit histogram on top 11 bits of ord16 (`ord16 >> 5`) -> finds exact cutoff bucket `b1`
    for (int b = tid; b < 2048; b += 256) hist[b] = 0u;
    __syncthreads();
    for (int i = tid; i < V_local; i += 256) {
        bool ok;
        const uint32_t ord = glm53_bf16_to_ord16(__ldg(&raw_ptr[i]), ok);
        if (ok) atomicAdd(&hist[ord >> 5], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        uint32_t b1 = 0u;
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
            // Fewer than `target_k` finite logits (e.g. tight JSON schema mask): collect all finite!
            s_above = acc;
            s_cut = 0u;
            s_shift = 5u;
            s_mode = 0u;
        } else {
            const uint32_t tot1 = acc + hist[b1];
            s_above = acc;
            s_cut = b1;
            if (tot1 <= 512u) {
                s_mode = 0u;
                s_shift = 5u;
            } else {
                s_mode = 1u;
                s_shift = 0u;
            }
        }
    }
    __syncthreads();

    // Pass 2 (only if bucket `b1` has > 512 - above items): exact 5-bit histogram (`ord16 & 31`)
    if (s_mode == 1u) {
        const uint32_t b1 = s_cut;
        if (tid < 32) hist[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < V_local; i += 256) {
            bool ok;
            const uint32_t ord = glm53_bf16_to_ord16(__ldg(&raw_ptr[i]), ok);
            if (ok && (ord >> 5) == b1) atomicAdd(&hist[ord & 31u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = s_above;
            uint32_t b2 = 0u;
            for (int b = 31; b >= 0; --b) {
                const uint32_t c = hist[b];
                if (acc + c >= (uint32_t)target_k) {
                    b2 = (uint32_t)b;
                    break;
                }
                acc += c;
            }
            const uint32_t tot2 = acc + hist[b2];
            s_above = acc;
            s_cut = (b1 << 5) | b2;
            s_shift = 0u;
            s_mode = (tot2 <= 512u) ? 0u : 2u; // mode 2: >512 bit-identical BF16 ties at `s_cut`
        }
        __syncthreads();
    }

    if (tid == 0) c_cnt = 0;
    __syncthreads();

    const uint32_t shift = s_shift;
    const uint32_t cut = s_cut;
    if (s_mode == 0u) {
        for (int i = tid; i < V_local; i += 256) {
            const uint16_t raw = __ldg(&raw_ptr[i]);
            bool ok;
            const uint32_t ord = glm53_bf16_to_ord16(raw, ok);
            if (ok && (ord >> shift) >= cut) {
                const int slot = atomicAdd(&c_cnt, 1);
                if (slot < 512) {
                    c_val[slot] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw));
                    c_id[slot] = i;
                }
            }
        }
    } else {
        for (int i = tid; i < V_local; i += 256) {
            const uint16_t raw = __ldg(&raw_ptr[i]);
            bool ok;
            const uint32_t ord = glm53_bf16_to_ord16(raw, ok);
            if (ok && ord > cut) {
                const int slot = atomicAdd(&c_cnt, 1);
                if (slot < 512) {
                    c_val[slot] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw));
                    c_id[slot] = i;
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            int need = target_k - c_cnt;
            for (int i = 0; i < V_local && need > 0; ++i) {
                const uint16_t raw = __ldg(&raw_ptr[i]);
                bool ok;
                const uint32_t ord = glm53_bf16_to_ord16(raw, ok);
                if (ok && ord == cut) {
                    const int slot = c_cnt++;
                    if (slot < 512) {
                        c_val[slot] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw));
                        c_id[slot] = i;
                    }
                    --need;
                }
            }
        }
    }
    __syncthreads();
    const int n = min(c_cnt, 512);

    // Exact descending top-K selection over the <= 512 SMEM candidates (val desc, local id asc)
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ int sp[8];
    for (int k = 0; k < K; ++k) {
        float bv = -1e30f;
        int bi = -1;
        int bp = -1;
        for (int j = tid; j < n; j += 256) {
            const float v = c_val[j];
            const int id = c_id[j];
            if (id >= 0 && (bi < 0 || v > bv || (v == bv && id < bi))) {
                bv = v; bi = id; bp = j;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            const int op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                bv = ov; bi = oi; bp = op;
            }
        }
        if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; sp[tid >> 5] = bp; }
        __syncthreads();
        if (tid == 0) {
            float gv = -1e30f;
            int gi = -1;
            int gp = -1;
            for (int w = 0; w < 8; ++w) {
                if (si[w] >= 0 && (gi < 0 || sv[w] > gv || (sv[w] == gv && si[w] < gi))) {
                    gv = sv[w]; gi = si[w]; gp = sp[w];
                }
            }
            const int gid = (gi >= 0) ? (v_offset + gi) : -1;
            if (interleaved_out) {
                packed_out[2 * k] = gv;
                packed_out[2 * k + 1] = __uint_as_float((uint32_t)gid);
            } else {
                row_out_val[k] = gv;
                row_out_idx[k] = gid;
            }
            if (gp >= 0) c_id[gp] = -1;
        }
        __syncthreads();
    }
}

// Exact descending top-K (K <= 64) over local logits [M, V_local] BF16 -> (out_val[M, K], out_idx[M, K]).
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_topk64_bf16(
        const __nv_bfloat16* __restrict__ logits,
        float* __restrict__ out_val,
        int* __restrict__ out_idx,
        int V_local, int v_offset, int K) {
    GLM53_PDL_ENTRY();
    const int row = blockIdx.x;
    glm53_topk64_bf16_body(
        logits + (size_t)row * (size_t)V_local,
        out_val + (size_t)row * (size_t)K,
        out_idx + (size_t)row * (size_t)K,
        V_local, v_offset, K, false, nullptr);
}

// 1-RTT TP-packed exact descending top-K (K <= 64): writes directly into rank `rank`'s interleaved
// `(val_f32, id_u32_as_f32)` slice inside `sample_gather [world, rows, 2 * K]` on GPU!
// Eliminates `dtoh -> CPU pack -> htod` round-trip on TP=2/4/8!
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_topk64_bf16_packed(
        const __nv_bfloat16* __restrict__ logits,
        float* __restrict__ sample_gather,
        int M, int V_local, int v_offset, int K, int rank) {
    GLM53_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const size_t base = ((size_t)rank * (size_t)M + (size_t)row) * (size_t)(2 * K);
    glm53_topk64_bf16_body(
        logits + (size_t)row * (size_t)V_local,
        nullptr, nullptr,
        V_local, v_offset, K, true, sample_gather + base);
}

// Exact FP64 local log-softmax stats + probe logit over BF16 logits [M, V_local] (vocab band [v_offset, v_offset + V_local)).
// Writes 4 floats per row into rank `rank`'s slot inside `out_packed [world, M, 4]`:
//   [0] = local_max (-1.0e30f if entire local slice is masked/non-finite)
//   [1] = local_sum_exp_f32 (0.0f if empty)
//   [2] = probe_logit (0.0f if not owned or masked)
//   [3] = probe_own (1.0f if owned & finite > -1e29, else 0.0f)
// Zero local arrays (0 bytes `.local` spill) + GLM53_PDL_ENTRY().
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_log_softmax_stats_bf16(
        const __nv_bfloat16* __restrict__ logits,
        const int* __restrict__ probe_ids,
        float* __restrict__ out_packed,
        int M, int V_local, int v_offset, int rank) {
    GLM53_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* lr = logits + (size_t)row * (size_t)V_local;

    __shared__ float s_max[8];
    __shared__ double s_sum[256];

    float tmax = -INFINITY;
    for (int i = tid; i < V_local; i += 256) {
        const float v = __bfloat162float(lr[i]);
        if (isfinite(v) && v > -1.0e29f && v > tmax) tmax = v;
    }
    const float wmax = glm53_warp_max(tmax);
    if ((tid & 31) == 0) s_max[tid >> 5] = wmax;
    __syncthreads();
    if (tid == 0) {
        float g = -INFINITY;
        for (int w = 0; w < 8; ++w) {
            if (s_max[w] > g) g = s_max[w];
        }
        s_max[0] = g;
    }
    __syncthreads();
    const float lmax = s_max[0];

    double tsum = 0.0;
    if (isfinite(lmax) && lmax > -1.0e29f) {
        const double dlmax = (double)lmax;
        for (int i = tid; i < V_local; i += 256) {
            const float v = __bfloat162float(lr[i]);
            if (isfinite(v) && v > -1.0e29f) {
                tsum += exp((double)v - dlmax);
            }
        }
    }
    s_sum[tid] = tsum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        const size_t base = ((size_t)rank * (size_t)M + (size_t)row) * 4u;
        const bool valid = isfinite(lmax) && lmax > -1.0e29f;
        out_packed[base + 0] = valid ? lmax : -1.0e30f;
        out_packed[base + 1] = valid ? (float)s_sum[0] : 0.0f;
        float pl = 0.0f;
        float pown = 0.0f;
        const int pid = probe_ids ? probe_ids[row] : -1;
        if (pid >= v_offset && pid < v_offset + V_local) {
            const float v = __bfloat162float(lr[pid - v_offset]);
            if (isfinite(v) && v > -1.0e29f) {
                pl = v;
                pown = 1.0f;
            }
        }
        out_packed[base + 2] = pl;
        out_packed[base + 3] = pown;
    }
}

// Overwrite-safe in-place row compaction for BF16 `[M, row_elems]` buffers along a strictly increasing
// accepted SpecTree path `path[0..path_len]` (`path[k] >= k`, e.g. compacting `dw.taps_bf16` before `inject_ctx`).
// grid: (1, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_compact_rows_inplace_bf16(
        __nv_bfloat16* __restrict__ buf,
        const int32_t* __restrict__ path,
        int path_len, int row_elems) {
    GLM53_PDL_ENTRY();
    const int tid = threadIdx.x;
    const int n_u32 = row_elems >> 1;
    const int tail = row_elems & 1;
    for (int k = 0; k < path_len; ++k) {
        const int src_row = path[k];
        if (src_row != k) {
            const __nv_bfloat16* src = buf + (size_t)src_row * (size_t)row_elems;
            __nv_bfloat16* dst = buf + (size_t)k * (size_t)row_elems;
            if ((((uintptr_t)src | (uintptr_t)dst) & 3u) == 0u) {
                const uint32_t* s2 = reinterpret_cast<const uint32_t*>(src);
                uint32_t* d2 = reinterpret_cast<uint32_t*>(dst);
                for (int i = tid; i < n_u32; i += 256) d2[i] = s2[i];
                if (tail && tid == 0) dst[row_elems - 1] = src[row_elems - 1];
            } else {
                for (int i = tid; i < row_elems; i += 256) dst[i] = src[i];
            }
        }
        __syncthreads();
    }
}

// Mask specific `(row, local_tok_id)` pairs to `-inf` inside BF16 logits `[*, V_local]`.
// grid: ((n_bans + 255) / 256, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_ban_tokens_rows(
        __nv_bfloat16* __restrict__ logits,
        const int* __restrict__ rows,
        const int* __restrict__ local_tok_ids,
        int V_local,
        int n_bans) {
    GLM53_PDL_ENTRY();
    const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx >= n_bans) return;
    const int r = rows[idx];
    const int t = local_tok_ids[idx];
    if (r >= 0 && t >= 0 && t < V_local) {
        logits[(size_t)r * (size_t)V_local + (size_t)t] = __float2bfloat16_rn(-INFINITY);
    }
}

// Temperature-aware exact FP64 local log-softmax stats + probe logit over selected rows of BF16 logits `[*, V_local]`.
// `row_ids` may be nullptr to index contiguous rows `0..M_sel`.
// `inv_temps` may be nullptr to use `inv_t = 1.0f`.
// Writes 4 floats per selected row into `out_packed [world, M_sel, 4]`:
//   [0] = local_max_raw (-1.0e30f if entire local slice is masked/non-finite)
//   [1] = local_sum_exp_scaled = sum exp(((logit - local_max_raw)) * inv_t)
//   [2] = probe_logit_raw (0.0f if not owned or masked)
//   [3] = probe_own (1.0f if owned & finite > -1e29, else 0.0f)
// grid: (M_sel, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_log_softmax_stats_temp_bf16(
        const __nv_bfloat16* __restrict__ logits,
        const int* __restrict__ row_ids,
        const int* __restrict__ probe_ids,
        const float* __restrict__ inv_temps,
        float* __restrict__ out_packed,
        int M_sel, int V_local, int v_offset, int rank) {
    GLM53_PDL_ENTRY();
    const int rslot = (int)blockIdx.x;
    if (rslot >= M_sel) return;
    const int row = row_ids ? row_ids[rslot] : rslot;
    const int tid = (int)threadIdx.x;
    const __nv_bfloat16* lr = logits + (size_t)row * (size_t)V_local;

    __shared__ float s_max[8];
    __shared__ double s_sum[256];

    float tmax = -INFINITY;
    for (int i = tid; i < V_local; i += 256) {
        const float v = __bfloat162float(lr[i]);
        if (isfinite(v) && v > -1.0e29f && v > tmax) tmax = v;
    }
    const float wmax = glm53_warp_max(tmax);
    if ((tid & 31) == 0) s_max[tid >> 5] = wmax;
    __syncthreads();
    if (tid == 0) {
        float g = -INFINITY;
        for (int w = 0; w < 8; ++w) {
            if (s_max[w] > g) g = s_max[w];
        }
        s_max[0] = g;
    }
    __syncthreads();
    const float lmax = s_max[0];
    const double inv_t = inv_temps ? (double)inv_temps[rslot] : 1.0;

    double tsum = 0.0;
    if (isfinite(lmax) && lmax > -1.0e29f) {
        const double dlmax = (double)lmax;
        for (int i = tid; i < V_local; i += 256) {
            const float v = __bfloat162float(lr[i]);
            if (isfinite(v) && v > -1.0e29f) {
                tsum += exp(((double)v - dlmax) * inv_t);
            }
        }
    }
    s_sum[tid] = tsum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        const size_t base = ((size_t)rank * (size_t)M_sel + (size_t)rslot) * 4u;
        const bool valid = isfinite(lmax) && lmax > -1.0e29f;
        out_packed[base + 0] = valid ? lmax : -1.0e30f;
        out_packed[base + 1] = valid ? (float)s_sum[0] : 0.0f;
        float pl = 0.0f;
        float pown = 0.0f;
        const int pid = probe_ids ? probe_ids[rslot] : -1;
        if (pid >= v_offset && pid < v_offset + V_local) {
            const float v = __bfloat162float(lr[pid - v_offset]);
            if (isfinite(v) && v > -1.0e29f) {
                pl = v;
                pown = 1.0f;
            }
        }
        out_packed[base + 2] = pl;
        out_packed[base + 3] = pown;
    }
}

// 256-bin SMEM log-histogram of scaled probability mass over `d = (gmax - logit) * inv_temp`
// (bin step `0.0625`, bin 255 accumulates tail `d >= 15.9375`).
// `bins_out [M_sel, 256]` MUST be zeroed before launch so `gridDim.y > 1` CTAs accumulate safely.
// grid: (M_sel, CTAs_per_row, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_nucleus_bins_bf16(
        const __nv_bfloat16* __restrict__ logits,
        const int* __restrict__ row_ids,
        const float* __restrict__ gmax,
        const float* __restrict__ inv_temps,
        float* __restrict__ bins_out,
        int M_sel, int V_local) {
    GLM53_PDL_ENTRY();
    const int rslot = (int)blockIdx.x;
    if (rslot >= M_sel) return;
    const int tid = (int)threadIdx.x;
    const int row = row_ids ? row_ids[rslot] : rslot;
    const float gm = gmax[rslot];
    const float it = inv_temps[rslot];
    const __nv_bfloat16* lr = logits + (size_t)row * (size_t)V_local;

    __shared__ float s_bins[256];
    s_bins[tid] = 0.0f;
    __syncthreads();

    if (isfinite(gm) && gm > -1.0e29f) {
        const int stride = 256 * (int)gridDim.y;
        const int start = (int)blockIdx.y * 256 + tid;
        for (int i = start; i < V_local; i += stride) {
            const float v = __bfloat162float(lr[i]);
            if (isfinite(v) && v > -1.0e29f) {
                const float d = fmaxf(0.0f, (gm - v) * it);
                int b = (int)(d * 16.0f);
                if (b > 255) b = 255;
                atomicAdd(&s_bins[b], __expf(-d));
            }
        }
    }
    __syncthreads();

    const float bv = s_bins[tid];
    if (bv != 0.0f) {
        atomicAdd(&bins_out[(size_t)rslot * 256u + (size_t)tid], bv);
    }
}

// Warp-ballot-compacted collection of all `(logit, global_id)` pairs with `logit >= thresh[rslot]`,
// writing up to `cap` items per row while tracking total matches in `out_cnt[rslot]`.
// `out_cnt [M_sel]` MUST be zeroed before launch.
// grid: (M_sel, CTAs_per_row, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_collect_above_thresh_bf16(
        const __nv_bfloat16* __restrict__ logits,
        const int* __restrict__ row_ids,
        const float* __restrict__ thresh,
        int* __restrict__ out_cnt,
        float* __restrict__ out_vals,
        int* __restrict__ out_ids,
        int M_sel, int V_local, int v_offset, int cap) {
    GLM53_PDL_ENTRY();
    const int rslot = (int)blockIdx.x;
    if (rslot >= M_sel) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int row = row_ids ? row_ids[rslot] : rslot;
    const float th = thresh[rslot];
    const __nv_bfloat16* lr = logits + (size_t)row * (size_t)V_local;

    const int stride = 256 * (int)gridDim.y;
    const int warp_base0 = (int)blockIdx.y * 256 + (warp_id << 5);
    for (int base = warp_base0; base < V_local; base += stride) {
        const int i = base + lane;
        const bool inb = (i < V_local);
        const float v = inb ? __bfloat162float(lr[i]) : -INFINITY;
        const bool keep = inb && isfinite(v) && v > -1.0e29f && v >= th;
        const unsigned m = __ballot_sync(0xFFFFFFFFu, keep);
        if (m != 0u) {
            const int n = __popc(m);
            const int leader = __ffs((int)m) - 1;
            int base_pos = 0;
            if (lane == leader) {
                base_pos = atomicAdd(&out_cnt[rslot], n);
            }
            base_pos = __shfl_sync(0xFFFFFFFFu, base_pos, leader);
            if (keep) {
                const int rank_in_warp = __popc(m & ((1u << lane) - 1u));
                const int pos = base_pos + rank_in_warp;
                if (pos < cap) {
                    const size_t dst = (size_t)rslot * (size_t)cap + (size_t)pos;
                    out_vals[dst] = v;
                    out_ids[dst] = v_offset + i;
                }
            }
        }
    }
}

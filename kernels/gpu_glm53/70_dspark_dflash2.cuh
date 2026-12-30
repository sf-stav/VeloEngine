#pragma once
// gpu_glm53/70_dspark_dflash2.cuh — Unified CUDA-Graph-Safe Speculative Drafter Kernels
// for BOTH DSpark (`RedHatAI/GLM-5.3-{Flash-,}speculator.dspark`) AND
// DFlash2 (`incoai/GLM-5.3-{Flash-,}DFlash2`), supporting BOTH Greedy (`T=0`) and
// Lossless Leviathan Sampled Decoding (`T > 0`, `top_p`, `min_p`, `top_k`, OpenAI penalties)!

// 1. Copy single-stream hidden state `src [M, H]` into `taps_out [M, n_taps * H]` at `tap_idx` (MoeDsa taps).
// grid: ((M * H + 255) / 256, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_drafter_tap_copy_bf16(
        const __nv_bfloat16* __restrict__ src,
        __nv_bfloat16* __restrict__ taps_out,
        int M, int H, int tap_idx, int n_taps) {
    GLM53_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int tot = M * H;
    if (idx >= tot) return;
    const int m = idx / H;
    const int d = idx - m * H;
    taps_out[((size_t)m * (size_t)n_taps + (size_t)tap_idx) * (size_t)H + (size_t)d] = src[idx];
}

// 2. Slice contiguous column band `[col0, col0 + width)` out of `[rows, full_cols]` BF16 (TP fc input slice).
// grid: ((rows * width + 255) / 256, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_drafter_slice_cols_bf16(
        const __nv_bfloat16* __restrict__ src,
        __nv_bfloat16* __restrict__ dst,
        int rows, int full_cols, int col0, int width) {
    GLM53_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int tot = rows * width;
    if (idx >= tot) return;
    const int r = idx / width;
    const int c = idx - r * width;
    dst[idx] = src[(size_t)r * (size_t)full_cols + (size_t)(col0 + c)];
}

// 2b. Wave-B2 Batched non-contiguous row gather + TP column slice for `DrafterInjectBatch`.
// grid: ((n_rows * width + 255) / 256, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_drafter_tap_gather_rows_bf16(
        const __nv_bfloat16* __restrict__ src,
        __nv_bfloat16* __restrict__ dst,
        const int* __restrict__ row_map,
        int n_rows, int full_cols, int col0, int width) {
    GLM53_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int tot = n_rows * width;
    if (idx >= tot) return;
    const int r = idx / width;
    const int c = idx - r * width;
    const int sr = row_map[r];
    dst[idx] = src[(size_t)sr * (size_t)full_cols + (size_t)(col0 + c)];
}

// 3. Standard Qwen3 RMSNorm (`(x / rms(x)) * w` in FP32 -> BF16, matching DSpark & DFlash2 Qwen3RMSNorm!).
// grid: (rows, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_drafter_rmsnorm_bf16(
        const __nv_bfloat16* __restrict__ src,
        const __nv_bfloat16* __restrict__ weight,
        __nv_bfloat16* __restrict__ dst,
        int rows, int dim, float eps) {
    GLM53_PDL_ENTRY();
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* sr = src + (size_t)r * (size_t)dim;
    __nv_bfloat16* dr = dst + (size_t)r * (size_t)dim;

    float sq = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = __bfloat162float(sr[i]);
        sq = fmaf(v, v, sq);
    }
    __shared__ float s_w[8];
    const float ws = glm53_warp_sum(sq);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float tot = (tid < 8) ? s_w[tid] : 0.0f;
    tot = glm53_warp_sum(tot);
    if (tid == 0) s_w[0] = rsqrtf(tot / (float)dim + eps);
    __syncthreads();
    const float inv = s_w[0];
    for (int i = tid; i < dim; i += 256) {
        dr[i] = __float2bfloat16_rn(__bfloat162float(sr[i]) * inv * __bfloat162float(weight[i]));
    }
}

// 4. DFlash2 Block-Local Grouped Dynamic Causal Conv (`qwen3_dflash2.py::DFlashGroupedConv`, taps=2, group_size=16):
//    - `side = 0` (`prepare`): reads `dyn_proj [B, 4 * num_groups]` at offset `0..2*num_groups`
//    - `side = 1` (`finish`):  reads `dyn_proj [B, 4 * num_groups]` at offset `2*num_groups..4*num_groups`
//    `out[b, c] = bf16((base[side, 0, c] + dyn[b, side, 0, c/16]) * x[b, c]`
//    `               + (b >= 1 ? (base[side, 1, c] + dyn[b, side, 1, c/16]) * x[b - 1, c] : 0))`
// grid: ((B * H + 255) / 256, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_dflash2_grouped_conv_bf16(
        const __nv_bfloat16* __restrict__ x,          // [B, H]
        const __nv_bfloat16* __restrict__ dyn_proj,   // [B, 4 * num_groups]
        const __nv_bfloat16* __restrict__ base_kern,  // [2, 2, H]
        __nv_bfloat16* __restrict__ out,              // [B, H] (must be distinct from x!)
        int B, int H, int group_size, int side) {
    GLM53_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int tot = B * H;
    if (idx >= tot) return;
    const int b = idx / H;
    const int c = idx - b * H;
    const int num_groups = H / group_size;
    const int g = c / group_size;

    const __nv_bfloat16* d_row = dyn_proj + (size_t)b * (size_t)(4 * num_groups) + (size_t)(side * 2 * num_groups);
    const __nv_bfloat16* b_side = base_kern + (size_t)side * (size_t)(2 * H);

    const float c0 = __bfloat162float(b_side[0 * H + c]) + __bfloat162float(d_row[0 * num_groups + g]);
    float y = c0 * __bfloat162float(x[(size_t)b * H + c]);
    if (b >= 1) {
        const float c1 = __bfloat162float(b_side[1 * H + c]) + __bfloat162float(d_row[1 * num_groups + g]);
        y = fmaf(c1, __bfloat162float(x[(size_t)(b - 1) * H + c]), y);
    }
    out[idx] = __float2bfloat16_rn(y);
}

// 5. CUDA-Graph-safe per-head Qwen3RMSNorm + NeoX half-split RoPE (supports BOTH head_dim=64 DSpark & head_dim=128 DFlash2!).
//    Reads `pos_start` from device pointer `pos_start_ptr` so 1 static CUDA graph works across all ctx lengths!
// grid: (rows * heads, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_drafter_qknorm_rope_ptr_bf16(
        const __nv_bfloat16* __restrict__ src,
        const __nv_bfloat16* __restrict__ norm_w,
        __nv_bfloat16* __restrict__ dst,
        int rows, int heads, int head_dim, const int* __restrict__ pos_start_ptr, int ring_cap,
        float rope_theta, float eps) {
    GLM53_PDL_ENTRY();
    const int rh = blockIdx.x;
    if (rh >= rows * heads) return;
    const int d = threadIdx.x; // 0..127
    const int lane = d & 31;
    const int warp = d >> 5;   // 0..3

    const int r = rh / heads;
    const int h = rh - r * heads;
    const int pos = pos_start_ptr[0] + r;
    const __nv_bfloat16* sr = src + (size_t)rh * (size_t)head_dim;

    const float v = (d < head_dim) ? __bfloat162float(sr[d]) : 0.0f;
    float sq = glm53_warp_sum(v * v);

    __shared__ float s_w[4];
    __shared__ float s_inv;
    __shared__ float s_normed[128];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (d == 0) {
        const float tot = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]);
        s_inv = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();
    if (d < head_dim) {
        s_normed[d] = v * s_inv * __bfloat162float(norm_w[d]);
    }
    __syncthreads();
    if (d >= head_dim) return;

    const int half = head_dim >> 1;
    const int j = (d < half) ? d : (d - half);
    const float inv_freq = powf(rope_theta, -2.0f * (float)j / (float)head_dim);
    float s, c;
    __sincosf((float)pos * inv_freq, &s, &c);
    const float x1 = s_normed[j];
    const float x2 = s_normed[j + half];
    const float rot = (d < half) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);

    const size_t dst_row = (ring_cap > 0) ? (size_t)(pos % ring_cap) : (size_t)r;
    dst[(dst_row * (size_t)heads + (size_t)h) * (size_t)head_dim + (size_t)d] =
        __float2bfloat16_rn(rot);
}

// 6. CUDA-Graph-safe ring-buffer V write (`pos_start_ptr[0] + r`).
// grid: ((rows * row_dim + 255) / 256, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_drafter_ring_store_v_ptr_bf16(
        const __nv_bfloat16* __restrict__ src,
        __nv_bfloat16* __restrict__ v_ring,
        int rows, int row_dim, const int* __restrict__ pos_start_ptr, int ring_cap) {
    GLM53_PDL_ENTRY();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int tot = rows * row_dim;
    if (idx >= tot) return;
    const int r = idx / row_dim;
    const int c = idx - r * row_dim;
    const size_t slot = (size_t)((pos_start_ptr[0] + r) % ring_cap);
    v_ring[slot * (size_t)row_dim + (size_t)c] = src[idx];
}

// 7. Wave 5D Block-Shared CUDA-Graph-safe SWA GQA attention (8x less KV ring bandwidth & 8x fewer barriers!):
//    Supports BOTH DSpark (`hd=64`, `is_causal=1`) AND DFlash2 (`hd=128`, `is_causal=0`).
//    Each CTA owns 1 Q-head x up to 8 block tokens, reading each `(k_ring, v_ring)` row ONCE across all 8 tokens!
// grid: (q_heads, (block_len + 7) / 8, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_drafter_swa_attn_ptr_bf16(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ k_ring,
        const __nv_bfloat16* __restrict__ v_ring,
        const __nv_bfloat16* __restrict__ k_blk,
        const __nv_bfloat16* __restrict__ v_blk,
        __nv_bfloat16* __restrict__ out,
        int block_len, int q_heads, int kv_heads, int head_dim,
        const int* __restrict__ ctx_len_ptr, int ring_cap, int window, int is_causal) {
    GLM53_PDL_ENTRY();
    const int qh = (int)blockIdx.x;
    const int b0 = (int)blockIdx.y * 8;
    if (qh >= q_heads || b0 >= block_len) return;
    const int nb = (block_len - b0 < 8) ? (block_len - b0) : 8;
    const int d = (int)threadIdx.x; // 0..127
    const int lane = d & 31;
    const int warp = d >> 5;        // 0..3
    const bool valid_d = (d < head_dim);

    const int ctx_len = ctx_len_ptr[0];
    const int q_per_kv = q_heads / kv_heads;
    const int kvh = qh / q_per_kv;
    const float scale = rsqrtf((float)head_dim);

    float qd[8], m_max[8], l_sum[8], acc[8];
    int c_start_b[8];
    #pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
        const int b = b0 + bi;
        if (bi < nb) {
            const int bqh = b * q_heads + qh;
            qd[bi] = valid_d ? __bfloat162float(q[(size_t)bqh * (size_t)head_dim + (size_t)d]) : 0.0f;
            const int q_pos = ctx_len + b;
            c_start_b[bi] = (q_pos + 1 > window) ? (q_pos + 1 - window) : 0;
        } else {
            qd[bi] = 0.0f;
            c_start_b[bi] = ctx_len;
        }
        m_max[bi] = -1e30f;
        l_sum[bi] = 0.0f;
        acc[bi] = 0.0f;
    }

    __shared__ float s_w[8][4];
    __shared__ float s_dot[8];

    const int c_start_min = c_start_b[0];
    const size_t kv_stride = (size_t)kv_heads * (size_t)head_dim;

    for (int c = c_start_min; c < ctx_len; ++c) {
        const size_t slot = (size_t)(c % ring_cap);
        const size_t base = slot * kv_stride + (size_t)kvh * (size_t)head_dim + (size_t)d;
        const float kd = valid_d ? __bfloat162float(__ldg(&k_ring[base])) : 0.0f;
        const float vd = valid_d ? __bfloat162float(__ldg(&v_ring[base])) : 0.0f;
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            if (bi < nb) {
                const float prod = glm53_warp_sum(qd[bi] * kd);
                if (lane == 0) s_w[bi][warp] = prod;
            }
        }
        __syncthreads();
        if (d < nb) {
            s_dot[d] = ((s_w[d][0] + s_w[d][1]) + (s_w[d][2] + s_w[d][3])) * scale;
        }
        __syncthreads();
        if (valid_d) {
            #pragma unroll
            for (int bi = 0; bi < 8; ++bi) {
                if (bi < nb && c >= c_start_b[bi]) {
                    const float score = s_dot[bi];
                    const float m_new = fmaxf(m_max[bi], score);
                    const float alpha = expf(m_max[bi] - m_new);
                    const float p = expf(score - m_new);
                    acc[bi] = fmaf(acc[bi], alpha, p * vd);
                    l_sum[bi] = fmaf(l_sum[bi], alpha, p);
                    m_max[bi] = m_new;
                }
            }
        }
    }

    for (int j = 0; j < block_len; ++j) {
        const size_t base = (size_t)j * kv_stride + (size_t)kvh * (size_t)head_dim + (size_t)d;
        const float kd = valid_d ? __bfloat162float(__ldg(&k_blk[base])) : 0.0f;
        const float vd = valid_d ? __bfloat162float(__ldg(&v_blk[base])) : 0.0f;
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            if (bi < nb) {
                const float prod = glm53_warp_sum(qd[bi] * kd);
                if (lane == 0) s_w[bi][warp] = prod;
            }
        }
        __syncthreads();
        if (d < nb) {
            s_dot[d] = ((s_w[d][0] + s_w[d][1]) + (s_w[d][2] + s_w[d][3])) * scale;
        }
        __syncthreads();
        if (valid_d) {
            #pragma unroll
            for (int bi = 0; bi < 8; ++bi) {
                if (bi < nb && (!is_causal || j <= b0 + bi)) {
                    const float score = s_dot[bi];
                    const float m_new = fmaxf(m_max[bi], score);
                    const float alpha = expf(m_max[bi] - m_new);
                    const float p = expf(score - m_new);
                    acc[bi] = fmaf(acc[bi], alpha, p * vd);
                    l_sum[bi] = fmaf(l_sum[bi], alpha, p);
                    m_max[bi] = m_new;
                }
            }
        }
    }

    if (valid_d) {
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            if (bi < nb) {
                const int bqh = (b0 + bi) * q_heads + qh;
                const float inv_l = (l_sum[bi] > 0.0f) ? (1.0f / l_sum[bi]) : 0.0f;
                out[(size_t)bqh * (size_t)head_dim + (size_t)d] = __float2bfloat16_rn(acc[bi] * inv_l);
            }
        }
    }
}

#include "71_lm_head_2bit.cuh"

// 8. Unified 1-CTA (256-thread) Rank-0 Sequential Bilinear Markov / CandidateSelector Walk!
//    - DSpark (`hidden_proj == nullptr`): `w1_eff[r] = float(w1_table[prev, r])` (`K <= 64/256`, `R = 256`)
//    - DFlash2 (`hidden_proj != nullptr`, `[B, R]` BF16): `w1_eff[r] = float(pred_cb[prev, r]) * float(hidden_proj[s, r])` (`K = 16`, `R = 256`)
//    Applies full OpenAI penalties (`rep_pen`, `freq_pen`, `pres_pen`) AND supports BOTH `T == 0` greedy AND
//    `T > 0` (`top_k`, `min_p`, `top_p`) sampling, exporting exact `(out_q_ids, out_q_probs, out_q_len)` for
//    100% lossless Leviathan rejection sampling!
// grid: (1, 1, 1), block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 1) void glm53_drafter_chain_rank0_bf16(
        const __nv_bfloat16* __restrict__ w2_table,       // [V, R] BF16 (`markov_w2` or `successor_codebook`)
        const __nv_bfloat16* __restrict__ w1_table,       // [V, R] BF16 (`markov_w1` or `predecessor_codebook`)
        const __nv_bfloat16* __restrict__ hidden_proj,    // optional [B, R] BF16 (DFlash2 `hidden_projection(h)`, nullptr for DSpark)
        const int* __restrict__ cand_ids,                 // [B, 256]
        const float* __restrict__ base_vals,              // [B, 256]
        const int* __restrict__ base_counts,              // [B, 256] prior token counts for penalties
        const int* __restrict__ k_lens,                   // [B] valid candidates per slot (<= 256; 16 for DFlash2, 64 for DSpark)
        const float* __restrict__ u_rand,                 // [B] uniform [0, 1) samples
        int* __restrict__ out_tokens,                     // [B]
        int* __restrict__ out_prev,                       // [B]
        int* __restrict__ out_q_ids,                      // [B, 64]
        float* __restrict__ out_q_probs,                  // [B, 64]
        int* __restrict__ out_q_len,                      // [B]
        int B, int R, int anchor_token,
        int is_sampled, float temperature, float top_p, int top_k, float min_p,
        float rep_pen, float freq_pen, float pres_pen) {
    GLM53_PDL_ENTRY();
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_w1[512];
    __shared__ float s_val[256];
    __shared__ int s_id[256];
    __shared__ float s_prob[64];
    __shared__ int s_emitted[16];
    __shared__ float s_red_v[8];
    __shared__ int s_red_i[8];
    __shared__ int s_prev;

    if (tid == 0) s_prev = anchor_token;
    __syncthreads();

    const bool has_rep = (fabsf(rep_pen - 1.0f) >= 1e-6f && rep_pen > 0.0f);
    const bool has_freq = (fabsf(freq_pen) >= 1e-6f);
    const bool has_pres = (fabsf(pres_pen) >= 1e-6f);
    const bool any_pen = has_rep || has_freq || has_pres;

    for (int s = 0; s < B; ++s) {
        const int prev = s_prev;
        const int k_cur_raw = k_lens[s];
        const int k_cur = (k_cur_raw > 256) ? 256 : ((k_cur_raw < 0) ? 0 : k_cur_raw);
        const int* ids_s = cand_ids + (size_t)s * 256;
        const float* base_s = base_vals + (size_t)s * 256;
        const int* cnt_s = base_counts + (size_t)s * 256;

        s_val[tid] = (tid < k_cur) ? base_s[tid] : -1e30f;
        s_id[tid] = (tid < k_cur) ? ids_s[tid] : 0x7fffffff;
        __syncthreads();

        const __nv_bfloat16* w1_row = w1_table + (size_t)prev * (size_t)R;
        const __nv_bfloat16* hp_row = (hidden_proj != nullptr) ? (hidden_proj + (size_t)s * (size_t)R) : nullptr;
        for (int r0 = 0; r0 < R; r0 += 512) {
            const int rlen = ((R - r0) < 512) ? (R - r0) : 512;
            for (int i = tid; i < rlen; i += 256) {
                float w1v = __bfloat162float(w1_row[r0 + i]);
                if (hp_row != nullptr) w1v *= __bfloat162float(hp_row[r0 + i]);
                s_w1[i] = w1v;
            }
            __syncthreads();

            for (int k = warp; k < k_cur; k += 8) {
                const int cid = s_id[k];
                if (cid < 0 || cid == 0x7fffffff) continue;
                const __nv_bfloat16* w2_row = w2_table + (size_t)cid * (size_t)R + (size_t)r0;
                float sum = 0.0f;
                if ((rlen & 7) == 0 && (r0 & 7) == 0 && (R & 7) == 0) {
                    const uint4* w2_4 = reinterpret_cast<const uint4*>(w2_row);
                    const int n8 = rlen >> 3;
                    for (int g = lane; g < n8; g += 32) {
                        const uint4 v4 = w2_4[g];
                        const int bi = g << 3;
                        sum = fmaf(__bfloat162float(__ushort_as_bfloat16((unsigned short)(v4.x & 0xFFFFu))), s_w1[bi + 0], sum);
                        sum = fmaf(__bfloat162float(__ushort_as_bfloat16((unsigned short)(v4.x >> 16))),     s_w1[bi + 1], sum);
                        sum = fmaf(__bfloat162float(__ushort_as_bfloat16((unsigned short)(v4.y & 0xFFFFu))), s_w1[bi + 2], sum);
                        sum = fmaf(__bfloat162float(__ushort_as_bfloat16((unsigned short)(v4.y >> 16))),     s_w1[bi + 3], sum);
                        sum = fmaf(__bfloat162float(__ushort_as_bfloat16((unsigned short)(v4.z & 0xFFFFu))), s_w1[bi + 4], sum);
                        sum = fmaf(__bfloat162float(__ushort_as_bfloat16((unsigned short)(v4.z >> 16))),     s_w1[bi + 5], sum);
                        sum = fmaf(__bfloat162float(__ushort_as_bfloat16((unsigned short)(v4.w & 0xFFFFu))), s_w1[bi + 6], sum);
                        sum = fmaf(__bfloat162float(__ushort_as_bfloat16((unsigned short)(v4.w >> 16))),     s_w1[bi + 7], sum);
                    }
                } else {
                    for (int i = lane; i < rlen; i += 32) {
                        sum = fmaf(__bfloat162float(w2_row[i]), s_w1[i], sum);
                    }
                }
                sum = glm53_warp_sum(sum);
                if (lane == 0) s_val[k] += sum;
            }
            __syncthreads();
        }

        if (tid < k_cur) {
            float v = s_val[tid];
            if (!isfinite(v) || v <= -1e29f || s_id[tid] < 0) {
                s_val[tid] = -1e30f;
                s_id[tid] = 0x7fffffff;
            } else if (any_pen) {
                int cnt = cnt_s[tid];
                const int cid = s_id[tid];
                for (int ps = 0; ps < s; ++ps) {
                    if (s_emitted[ps] == cid) cnt += 1;
                }
                if (cnt > 0) {
                    if (has_rep) v = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen);
                    if (has_freq) v -= freq_pen * (float)cnt;
                    if (has_pres) v -= pres_pen;
                    s_val[tid] = v;
                }
            }
        }
        __syncthreads();

        if (!is_sampled || temperature <= 0.0f) {
            float bv = (tid < k_cur) ? s_val[tid] : -1e30f;
            int bi = (tid < k_cur) ? s_id[tid] : 0x7fffffff;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (glm53_cand_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { s_red_v[warp] = bv; s_red_i[warp] = bi; }
            __syncthreads();
            if (tid == 0) {
                float fv = s_red_v[0];
                int fi = s_red_i[0];
                for (int w = 1; w < 8; ++w) {
                    if (glm53_cand_better(s_red_v[w], s_red_i[w], fv, fi)) {
                        fv = s_red_v[w];
                        fi = s_red_i[w];
                    }
                }
                const int chosen = (fi == 0x7fffffff) ? prev : fi;
                out_prev[s] = prev;
                out_tokens[s] = chosen;
                out_q_len[s] = 1;
                out_q_ids[(size_t)s * 64] = chosen;
                out_q_probs[(size_t)s * 64] = 1.0f;
                s_emitted[s] = chosen;
                s_prev = chosen;
            }
            __syncthreads();
        } else {
            for (int k_len = 2; k_len <= 256; k_len <<= 1) {
                for (int j_step = k_len >> 1; j_step > 0; j_step >>= 1) {
                    const int ixj = tid ^ j_step;
                    if (ixj > tid) {
                        const bool want_better_at_tid = ((tid & k_len) == 0);
                        const float va = s_val[tid];
                        const int ia = s_id[tid];
                        const float vb = s_val[ixj];
                        const int ib = s_id[ixj];
                        const bool b_better = glm53_cand_better(vb, ib, va, ia);
                        if (want_better_at_tid ? b_better : !b_better) {
                            s_val[tid] = vb; s_id[tid] = ib;
                            s_val[ixj] = va; s_id[ixj] = ia;
                        }
                    }
                    __syncthreads();
                }
            }
            if (tid == 0) {
                int n_cand = (k_cur < 64) ? k_cur : 64;
                while (n_cand > 0 && (s_id[n_cand - 1] == 0x7fffffff || s_val[n_cand - 1] <= -1e29f)) {
                    --n_cand;
                }
                if (n_cand == 0) {
                    out_prev[s] = prev;
                    out_tokens[s] = prev;
                    out_q_len[s] = 1;
                    out_q_ids[(size_t)s * 64] = prev;
                    out_q_probs[(size_t)s * 64] = 1.0f;
                    s_emitted[s] = prev;
                    s_prev = prev;
                } else {
                    if (top_k > 0 && top_k < n_cand) n_cand = top_k;
                    const float inv_t = 1.0f / fmaxf(temperature, 1e-5f);
                    const float max_l = s_val[0];
                    float sum_p = 0.0f;
                    for (int j = 0; j < n_cand; ++j) {
                        const float p = expf((s_val[j] - max_l) * inv_t);
                        s_prob[j] = p;
                        sum_p += p;
                    }
                    int keep = n_cand;
                    if (sum_p <= 0.0f || !isfinite(sum_p)) {
                        keep = 1;
                        s_prob[0] = 1.0f;
                    } else {
                        const float inv_sum = 1.0f / sum_p;
                        for (int j = 0; j < n_cand; ++j) s_prob[j] *= inv_sum;
                        if (min_p > 0.0f && min_p < 1.0f) {
                            const float thresh = s_prob[0] * min_p;
                            int mk = 0;
                            for (int j = 0; j < keep; ++j) {
                                if (s_prob[j] >= thresh) mk = j + 1;
                                else break;
                            }
                            keep = (mk > 0) ? mk : 1;
                        }
                        if (top_p > 0.0f && top_p < 1.0f) {
                            float cum = 0.0f;
                            int pk = 0;
                            for (int j = 0; j < keep; ++j) {
                                cum += s_prob[j];
                                pk = j + 1;
                                if (cum >= top_p) break;
                            }
                            keep = (pk > 0) ? pk : 1;
                        }
                        float norm = 0.0f;
                        for (int j = 0; j < keep; ++j) norm += s_prob[j];
                        if (norm <= 0.0f || !isfinite(norm)) {
                            keep = 1;
                            s_prob[0] = 1.0f;
                        } else {
                            const float inv_norm = 1.0f / norm;
                            for (int j = 0; j < keep; ++j) s_prob[j] *= inv_norm;
                        }
                    }
                    const float r = u_rand[s];
                    float acc = 0.0f;
                    int chosen = s_id[keep - 1];
                    for (int j = 0; j < keep; ++j) {
                        acc += s_prob[j];
                        if (acc >= r) { chosen = s_id[j]; break; }
                    }
                    out_prev[s] = prev;
                    out_tokens[s] = chosen;
                    out_q_len[s] = keep;
                    int* qid_dst = out_q_ids + (size_t)s * 64;
                    float* qp_dst = out_q_probs + (size_t)s * 64;
                    for (int j = 0; j < keep; ++j) {
                        qid_dst[j] = s_id[j];
                        qp_dst[j] = s_prob[j];
                    }
                    s_emitted[s] = chosen;
                    s_prev = chosen;
                }
            }
            __syncthreads();
        }
    }
}

// 9. DSpark Per-position Confidence Head: sigmoid(w_h . h_final[b] + w_m . markov_w1[prev_ids[b]] + conf_b)
// grid: (block_len, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_dspark_confidence_bf16(
        const __nv_bfloat16* __restrict__ h_final,
        const __nv_bfloat16* __restrict__ markov_w1,
        const int* __restrict__ prev_ids,
        const __nv_bfloat16* __restrict__ conf_w,
        float conf_b,
        float* __restrict__ out_probs,
        int block_len, int h, int markov_rank, int with_markov) {
    GLM53_PDL_ENTRY();
    const int b = blockIdx.x;
    if (b >= block_len) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* hr = h_final + (size_t)b * (size_t)h;
    float sum = 0.0f;
    for (int i = tid; i < h; i += 256) {
        sum = fmaf(__bfloat162float(hr[i]), __bfloat162float(conf_w[i]), sum);
    }
    if (with_markov && markov_rank > 0) {
        const int pid = prev_ids[b];
        const __nv_bfloat16* mr = markov_w1 + (size_t)pid * (size_t)markov_rank;
        const __nv_bfloat16* mw = conf_w + h;
        for (int i = tid; i < markov_rank; i += 256) {
            sum = fmaf(__bfloat162float(mr[i]), __bfloat162float(mw[i]), sum);
        }
    }
    __shared__ float s_w[8];
    const float ws = glm53_warp_sum(sum);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = conf_b;
        for (int i = 0; i < 8; ++i) tot += s_w[i];
        out_probs[b] = 1.0f / (1.0f + expf(-tot));
    }
}

// =============================================================================
// Wave 7A-3: Split-K 4-Unrolled High-Occupancy SWA Attention + 2-Bit Shortlist
//            Draft lm_head Screen + Exact NVFP4 / BF12 / FP8 / BF16 Rescore!
// =============================================================================

// 10. Split-K 4-Token-Unrolled High-Occupancy Drafter SWA Attention (fills all 48 SMs on TP=1/2/4/8!).
//     Each CTA owns 1 Q-head x up to 8 block tokens x 1 KV split, cutting barriers 16-64x on the critical path!
// grid: (q_heads, (block_len + 7) / 8, splits), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_drafter_swa_attn_split_bf16(
        const __nv_bfloat16* __restrict__ q,
        const __nv_bfloat16* __restrict__ k_ring,
        const __nv_bfloat16* __restrict__ v_ring,
        const __nv_bfloat16* __restrict__ k_blk,
        const __nv_bfloat16* __restrict__ v_blk,
        float* __restrict__ split_o,    // [block_len, splits, q_heads, head_dim]
        float* __restrict__ split_ml,   // [block_len, splits, q_heads, 2]
        int block_len, int q_heads, int kv_heads, int head_dim, int splits,
        const int* __restrict__ ctx_len_ptr, int ring_cap, int window, int is_causal) {
    GLM53_PDL_ENTRY();
    const int qh = (int)blockIdx.x;
    const int b0 = (int)blockIdx.y * 8;
    const int sp = (int)blockIdx.z;
    if (qh >= q_heads || b0 >= block_len || sp >= splits) return;
    const int nb = (block_len - b0 < 8) ? (block_len - b0) : 8;
    const int d = (int)threadIdx.x; // 0..127
    const int lane = d & 31;
    const int warp = d >> 5;
    const bool valid_d = (d < head_dim);

    const int ctx_len = ctx_len_ptr[0];
    const int q_per_kv = q_heads / kv_heads;
    const int kvh = qh / q_per_kv;
    const float scale = rsqrtf((float)head_dim);

    float qd[8], m_max[8], l_sum[8], acc[8];
    int c_start_b[8];
    #pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
        const int b = b0 + bi;
        if (bi < nb) {
            const int bqh = b * q_heads + qh;
            qd[bi] = valid_d ? __bfloat162float(q[(size_t)bqh * (size_t)head_dim + (size_t)d]) : 0.0f;
            const int q_pos = ctx_len + b;
            c_start_b[bi] = (q_pos + 1 > window) ? (q_pos + 1 - window) : 0;
        } else {
            qd[bi] = 0.0f;
            c_start_b[bi] = ctx_len;
        }
        m_max[bi] = -1e30f;
        l_sum[bi] = 0.0f;
        acc[bi] = 0.0f;
    }

    __shared__ float s_w[4][8][4];  // [u=0..3][bi=0..7][warp=0..3] = 512 B
    __shared__ float s_dot[4][8];   // [u=0..3][bi=0..7] = 128 B

    const int c_start_min = c_start_b[0];
    const int span = (ctx_len > c_start_min) ? (ctx_len - c_start_min) : 0;
    const int chunk = (span + splits - 1) / splits;
    const int c_lo = c_start_min + sp * chunk;
    const int c_hi = (c_lo + chunk < ctx_len) ? (c_lo + chunk) : ctx_len;
    const size_t kv_stride = (size_t)kv_heads * (size_t)head_dim;

    for (int c = c_lo; c < c_hi; c += 4) {
        const int n_u = (c_hi - c < 4) ? (c_hi - c) : 4;
        float vd_u[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float kd_u = 0.0f;
            vd_u[u] = 0.0f;
            if (u < n_u && valid_d) {
                const size_t slot = (size_t)((c + u) % ring_cap);
                const size_t base = slot * kv_stride + (size_t)kvh * (size_t)head_dim + (size_t)d;
                kd_u = __bfloat162float(__ldg(&k_ring[base]));
                vd_u[u] = __bfloat162float(__ldg(&v_ring[base]));
            }
            if (u < n_u) {
                #pragma unroll
                for (int bi = 0; bi < 8; ++bi) {
                    if (bi < nb) {
                        const float prod = glm53_warp_sum(qd[bi] * kd_u);
                        if (lane == 0) s_w[u][bi][warp] = prod;
                    }
                }
            }
        }
        __syncthreads();
        if (d < 32) {
            const int u = d >> 3;
            const int bi = d & 7;
            if (u < n_u && bi < nb) {
                s_dot[u][bi] = ((s_w[u][bi][0] + s_w[u][bi][1]) + (s_w[u][bi][2] + s_w[u][bi][3])) * scale;
            }
        }
        __syncthreads();
        if (valid_d) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (u < n_u) {
                    const int cu = c + u;
                    #pragma unroll
                    for (int bi = 0; bi < 8; ++bi) {
                        if (bi < nb && cu >= c_start_b[bi]) {
                            const float score = s_dot[u][bi];
                            const float m_new = fmaxf(m_max[bi], score);
                            const float alpha = __expf(m_max[bi] - m_new);
                            const float p = __expf(score - m_new);
                            acc[bi] = fmaf(acc[bi], alpha, p * vd_u[u]);
                            l_sum[bi] = fmaf(l_sum[bi], alpha, p);
                            m_max[bi] = m_new;
                        }
                    }
                }
            }
        }
    }

    // Last split also processes the `block_len <= 8` local draft block tokens (4 at a time!)
    if (sp == splits - 1) {
        for (int j = 0; j < block_len; j += 4) {
            const int n_u = (block_len - j < 4) ? (block_len - j) : 4;
            float vd_u[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float kd_u = 0.0f;
                vd_u[u] = 0.0f;
                if (u < n_u && valid_d) {
                    const size_t base = (size_t)(j + u) * kv_stride + (size_t)kvh * (size_t)head_dim + (size_t)d;
                    kd_u = __bfloat162float(__ldg(&k_blk[base]));
                    vd_u[u] = __bfloat162float(__ldg(&v_blk[base]));
                }
                if (u < n_u) {
                    #pragma unroll
                    for (int bi = 0; bi < 8; ++bi) {
                        if (bi < nb) {
                            const float prod = glm53_warp_sum(qd[bi] * kd_u);
                            if (lane == 0) s_w[u][bi][warp] = prod;
                        }
                    }
                }
            }
            __syncthreads();
            if (d < 32) {
                const int u = d >> 3;
                const int bi = d & 7;
                if (u < n_u && bi < nb) {
                    s_dot[u][bi] = ((s_w[u][bi][0] + s_w[u][bi][1]) + (s_w[u][bi][2] + s_w[u][bi][3])) * scale;
                }
            }
            __syncthreads();
            if (valid_d) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (u < n_u) {
                        const int ju = j + u;
                        #pragma unroll
                        for (int bi = 0; bi < 8; ++bi) {
                            if (bi < nb && (!is_causal || ju <= b0 + bi)) {
                                const float score = s_dot[u][bi];
                                const float m_new = fmaxf(m_max[bi], score);
                                const float alpha = __expf(m_max[bi] - m_new);
                                const float p = __expf(score - m_new);
                                acc[bi] = fmaf(acc[bi], alpha, p * vd_u[u]);
                                l_sum[bi] = fmaf(l_sum[bi], alpha, p);
                                m_max[bi] = m_new;
                            }
                        }
                    }
                }
            }
        }
    }

    if (valid_d) {
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            if (bi < nb) {
                const size_t slot_idx = ((size_t)(b0 + bi) * (size_t)splits + (size_t)sp) * (size_t)q_heads + (size_t)qh;
                split_o[slot_idx * (size_t)head_dim + (size_t)d] = acc[bi];
                if (d == 0) {
                    split_ml[slot_idx * 2 + 0] = m_max[bi];
                    split_ml[slot_idx * 2 + 1] = l_sum[bi];
                }
            }
        }
    }
}

// 11. Split-K Drafter SWA Attention Exact Log-Sum-Exp Reduce.
// grid: (q_heads, block_len, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_drafter_swa_attn_reduce_bf16(
        const float* __restrict__ split_o,
        const float* __restrict__ split_ml,
        __nv_bfloat16* __restrict__ out,
        int block_len, int q_heads, int head_dim, int splits) {
    GLM53_PDL_ENTRY();
    const int qh = (int)blockIdx.x;
    const int b = (int)blockIdx.y;
    const int d = (int)threadIdx.x;
    if (qh >= q_heads || b >= block_len || d >= head_dim) return;

    float m_tot = -1e30f;
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int sp = 0; sp < splits; ++sp) {
        const size_t idx = ((size_t)b * (size_t)splits + (size_t)sp) * (size_t)q_heads + (size_t)qh;
        const float ms = split_ml[idx * 2 + 0];
        const float ls = split_ml[idx * 2 + 1];
        if (ls <= 0.0f) continue;
        const float os = split_o[idx * (size_t)head_dim + (size_t)d];
        const float m_new = fmaxf(m_tot, ms);
        const float a0 = (l_tot > 0.0f) ? __expf(m_tot - m_new) : 0.0f;
        const float a1 = __expf(ms - m_new);
        o_tot = o_tot * a0 + os * a1;
        l_tot = l_tot * a0 + ls * a1;
        m_tot = m_new;
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    out[((size_t)b * (size_t)q_heads + (size_t)qh) * (size_t)head_dim + (size_t)d] =
        __float2bfloat16_rn(o_tot * inv_l);
}

// (2-bit shortlist screen, top-512 extractor, and rescore kernels extracted to 71_lm_head_2bit.cuh)

// =============================================================================
// Milestone 1: Zero-Retrain `LiteTree` 2-Gram Parent-Conditioned Scorer,
//              Philox4x32-10 Gumbel Hedge & Register/SMEM Best-First Tree Builder
//              (0 B stack, 0 spills, 100% PDL, < 0.15 ms total on Rank 0!)
// =============================================================================

__device__ __forceinline__ float glm53_philox_gumbel_f32(uint64_t seed, uint64_t abs_pos, uint32_t token_id) {
    uint32_t c0 = token_id;
    uint32_t c1 = (uint32_t)(abs_pos & 0xFFFFFFFFull);
    uint32_t c2 = (uint32_t)(abs_pos >> 32);
    uint32_t c3 = 0u;
    uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFull);
    uint32_t k1 = (uint32_t)(seed >> 32);
    #pragma unroll
    for (int round = 0; round < 10; ++round) {
        const uint64_t p0 = 0xD2511F53ull * (uint64_t)c0;
        const uint64_t p1 = 0xCD9E8D57ull * (uint64_t)c2;
        const uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        const uint32_t n1 = (uint32_t)p1;
        const uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        const uint32_t n3 = (uint32_t)p0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const uint32_t u24 = c0 >> 8;
    const float u = ((float)u24 + 0.5f) * (1.0f / 16777216.0f);
    return -logf(-logf(u));
}

// 13a. Load-time vocabulary shard pre-projection (`TP >= 2` only -> 0 extra per-step TP AllReduces!):
//      For each local vocab row `v in 0..V_local`, computes `u_out[v, r] = dot(E[v], w_u[r])`,
//      `v_out[v, r] = dot(E[v], w_v[r])`, and `wtok_out[v] = dot(E[v], w_tok)`.
// grid: (V_local, 1, 1), block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void glm53_litetree_preproj_shard(
        const __nv_bfloat16* __restrict__ embed_local, // [V_local, H]
        const __nv_bfloat16* __restrict__ w_u,         // [R, H]
        const __nv_bfloat16* __restrict__ w_v,         // [R, H]
        const __nv_bfloat16* __restrict__ w_tok,       // [H]
        float* __restrict__ u_out,                     // [V_local, R]
        float* __restrict__ v_out,                     // [V_local, R]
        float* __restrict__ wtok_out,                  // [V_local]
        int V_local, int H, int R) {
    GLM53_PDL_ENTRY();
    const int v = (int)blockIdx.x;
    if (v >= V_local) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __nv_bfloat16 s_emb[4096];
    const __nv_bfloat16* erow = embed_local + (size_t)v * (size_t)H;
    for (int i = tid; i < H; i += 256) s_emb[i] = erow[i];
    __syncthreads();

    const int n8 = H >> 3;
    const uint4* e4 = reinterpret_cast<const uint4*>(s_emb);

    for (int r = warp; r < R; r += 8) {
        const uint4* wu4 = reinterpret_cast<const uint4*>(w_u + (size_t)r * (size_t)H);
        const uint4* wv4 = reinterpret_cast<const uint4*>(w_v + (size_t)r * (size_t)H);
        float su = 0.0f, sv = 0.0f;
        for (int g = lane; g < n8; g += 32) {
            const uint4 ev = e4[g];
            const uint4 uv = wu4[g];
            const uint4 vv = wv4[g];
            const __nv_bfloat162 e0 = *reinterpret_cast<const __nv_bfloat162*>(&ev.x);
            const __nv_bfloat162 e1 = *reinterpret_cast<const __nv_bfloat162*>(&ev.y);
            const __nv_bfloat162 e2 = *reinterpret_cast<const __nv_bfloat162*>(&ev.z);
            const __nv_bfloat162 e3 = *reinterpret_cast<const __nv_bfloat162*>(&ev.w);
            const __nv_bfloat162 u0 = *reinterpret_cast<const __nv_bfloat162*>(&uv.x);
            const __nv_bfloat162 u1 = *reinterpret_cast<const __nv_bfloat162*>(&uv.y);
            const __nv_bfloat162 u2 = *reinterpret_cast<const __nv_bfloat162*>(&uv.z);
            const __nv_bfloat162 u3 = *reinterpret_cast<const __nv_bfloat162*>(&uv.w);
            const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(&vv.x);
            const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(&vv.y);
            const __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162*>(&vv.z);
            const __nv_bfloat162 v3 = *reinterpret_cast<const __nv_bfloat162*>(&vv.w);
            su = fmaf(__low2float(e0), __low2float(u0), fmaf(__high2float(e0), __high2float(u0), su));
            su = fmaf(__low2float(e1), __low2float(u1), fmaf(__high2float(e1), __high2float(u1), su));
            su = fmaf(__low2float(e2), __low2float(u2), fmaf(__high2float(e2), __high2float(u2), su));
            su = fmaf(__low2float(e3), __low2float(u3), fmaf(__high2float(e3), __high2float(u3), su));
            sv = fmaf(__low2float(e0), __low2float(v0), fmaf(__high2float(e0), __high2float(v0), sv));
            sv = fmaf(__low2float(e1), __low2float(v1), fmaf(__high2float(e1), __high2float(v1), sv));
            sv = fmaf(__low2float(e2), __low2float(v2), fmaf(__high2float(e2), __high2float(v2), sv));
            sv = fmaf(__low2float(e3), __low2float(v3), fmaf(__high2float(e3), __high2float(v3), sv));
        }
        su = glm53_warp_sum(su);
        sv = glm53_warp_sum(sv);
        if (lane == 0) {
            u_out[(size_t)v * (size_t)R + r] = su;
            v_out[(size_t)v * (size_t)R + r] = sv;
        }
    }
    if (warp == 0) {
        const uint4* wt4 = reinterpret_cast<const uint4*>(w_tok);
        float st = 0.0f;
        for (int g = lane; g < n8; g += 32) {
            const uint4 ev = e4[g];
            const uint4 tv = wt4[g];
            const __nv_bfloat162 e0 = *reinterpret_cast<const __nv_bfloat162*>(&ev.x);
            const __nv_bfloat162 e1 = *reinterpret_cast<const __nv_bfloat162*>(&ev.y);
            const __nv_bfloat162 e2 = *reinterpret_cast<const __nv_bfloat162*>(&ev.z);
            const __nv_bfloat162 e3 = *reinterpret_cast<const __nv_bfloat162*>(&ev.w);
            const __nv_bfloat162 t0 = *reinterpret_cast<const __nv_bfloat162*>(&tv.x);
            const __nv_bfloat162 t1 = *reinterpret_cast<const __nv_bfloat162*>(&tv.y);
            const __nv_bfloat162 t2 = *reinterpret_cast<const __nv_bfloat162*>(&tv.z);
            const __nv_bfloat162 t3 = *reinterpret_cast<const __nv_bfloat162*>(&tv.w);
            st = fmaf(__low2float(e0), __low2float(t0), fmaf(__high2float(e0), __high2float(t0), st));
            st = fmaf(__low2float(e1), __low2float(t1), fmaf(__high2float(e1), __high2float(t1), st));
            st = fmaf(__low2float(e2), __low2float(t2), fmaf(__high2float(e2), __high2float(t2), st));
            st = fmaf(__low2float(e3), __low2float(t3), fmaf(__high2float(e3), __high2float(t3), st));
        }
        st = glm53_warp_sum(st);
        if (lane == 0) wtok_out[v] = st;
    }
}

// 13b. Project draft_hidden [D, H] -> h_proj [D, R] + compute bias MLP_512 [D, (K+1)*(K+1)].
// grid: (D, 1, 1), block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void glm53_litetree_prep_hidden_mlp(
        const __nv_bfloat16* __restrict__ draft_hidden, // [D, H]
        const __nv_bfloat16* __restrict__ proj_h,       // [R, H]
        const float* __restrict__ depth_emb,            // [D, R]
        const float* __restrict__ mlp_fc1_w,            // [M_hid, R]
        const float* __restrict__ mlp_fc1_b,            // [M_hid]
        const float* __restrict__ mlp_fc2_w,            // [(K+1)*(K+1), M_hid]
        const float* __restrict__ mlp_fc2_b,            // [(K+1)*(K+1)]
        float* __restrict__ h_proj_out,                 // [D, R]
        float* __restrict__ mlp_bias_out,               // [D, (K+1)*(K+1)]
        int D, int H, int R, int M_hid, int K) {
    GLM53_PDL_ENTRY();
    const int j = (int)blockIdx.x;
    if (j >= D) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __nv_bfloat16 s_dh[4096];
    __shared__ float s_hd[256];
    __shared__ float s_mid[512];

    const __nv_bfloat16* drow = draft_hidden + (size_t)j * (size_t)H;
    for (int i = tid; i < H; i += 256) s_dh[i] = drow[i];
    __syncthreads();

    const int n8 = H >> 3;
    const uint4* d4 = reinterpret_cast<const uint4*>(s_dh);
    for (int r = warp; r < R; r += 8) {
        const uint4* p4 = reinterpret_cast<const uint4*>(proj_h + (size_t)r * (size_t)H);
        float s = 0.0f;
        for (int g = lane; g < n8; g += 32) {
            const uint4 dv = d4[g];
            const uint4 pv = p4[g];
            const __nv_bfloat162 a0 = *reinterpret_cast<const __nv_bfloat162*>(&dv.x);
            const __nv_bfloat162 a1 = *reinterpret_cast<const __nv_bfloat162*>(&dv.y);
            const __nv_bfloat162 a2 = *reinterpret_cast<const __nv_bfloat162*>(&dv.z);
            const __nv_bfloat162 a3 = *reinterpret_cast<const __nv_bfloat162*>(&dv.w);
            const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&pv.x);
            const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&pv.y);
            const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&pv.z);
            const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&pv.w);
            s = fmaf(__low2float(a0), __low2float(b0), fmaf(__high2float(a0), __high2float(b0), s));
            s = fmaf(__low2float(a1), __low2float(b1), fmaf(__high2float(a1), __high2float(b1), s));
            s = fmaf(__low2float(a2), __low2float(b2), fmaf(__high2float(a2), __high2float(b2), s));
            s = fmaf(__low2float(a3), __low2float(b3), fmaf(__high2float(a3), __high2float(b3), s));
        }
        s = glm53_warp_sum(s);
        if (lane == 0) {
            h_proj_out[(size_t)j * (size_t)R + r] = s;
            s_hd[r] = s + depth_emb[(size_t)j * (size_t)R + r];
        }
    }
    __syncthreads();

    for (int m = warp; m < M_hid; m += 8) {
        const float* w1 = mlp_fc1_w + (size_t)m * (size_t)R;
        float s = 0.0f;
        for (int r = lane; r < R; r += 32) s = fmaf(w1[r], s_hd[r], s);
        s = glm53_warp_sum(s);
        if (lane == 0) {
            const float z = s + mlp_fc1_b[m];
            s_mid[m] = z / (1.0f + expf(-z)); // SiLU
        }
    }
    __syncthreads();

    const int n_out = (K + 1) * (K + 1);
    float* bout = mlp_bias_out + (size_t)j * (size_t)n_out;
    for (int o = warp; o < n_out; o += 8) {
        const float* w2 = mlp_fc2_w + (size_t)o * (size_t)M_hid;
        float s = 0.0f;
        for (int m = lane; m < M_hid; m += 32) s = fmaf(w2[m], s_mid[m], s);
        s = glm53_warp_sum(s);
        if (lane == 0) bout[o] = s + mlp_fc2_b[o];
    }
}

// 13c. Exact `LiteTree` 2-gram parent-conditioned log-probability scorer `S_j(c | s)` (`c in 0..K`, `K=NONE`):
//      Supports BOTH pre-projected tables (`pre_u != nullptr`, TP>=2) AND zero-VRAM on-the-fly
//      transpose-associated projection (`pre_u == nullptr`, TP=1 -> 20x fewer FLOPs!).
// grid: (D, K + 1, 1), block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void glm53_litetree_score_bf16(
        const int* __restrict__ cand_ids,            // [D, K]
        const float* __restrict__ cand_lp,           // [D, K]
        const float* __restrict__ none_lp,           // [D]
        const float* __restrict__ h_proj,            // [D, R]
        const float* __restrict__ mlp_bias,          // [D, (K+1)*(K+1)]
        const float* __restrict__ tau,               // [D, K+1]
        const float* __restrict__ bn,                // [D]
        const float* __restrict__ ln_u_w,            // [R]
        const float* __restrict__ ln_u_b,            // [R]
        const float* __restrict__ m_mod,             // [R, R]
        const float* __restrict__ g_vec,             // [R]
        const float* __restrict__ g_h_vec,           // [R]
        const __nv_bfloat16* __restrict__ w_u,       // [R, H]
        const __nv_bfloat16* __restrict__ w_v,       // [R, H]
        const __nv_bfloat16* __restrict__ w_tok,     // [H]
        const __nv_bfloat16* __restrict__ embed_tok, // [V, H] (full vocab on TP=1)
        const __nv_bfloat16* __restrict__ pre_u,     // optional [V, R] (TP>=2)
        const __nv_bfloat16* __restrict__ pre_v,     // optional [V, R] (TP>=2)
        const float* __restrict__ pre_wtok,          // optional [V] (TP>=2)
        const __nv_bfloat16* __restrict__ df2_w1,    // optional [V, R_df2] DFlash2 predecessor_codebook (j >= 1)
        const __nv_bfloat16* __restrict__ df2_w2,    // optional [V, R_df2] DFlash2 successor_codebook (j >= 1)
        const __nv_bfloat16* __restrict__ df2_hp,    // optional [D, R_df2] DFlash2 hidden_projection (j >= 1)
        float* __restrict__ scores_out,              // [D, K+1, K+1]
        int root_id, int D, int K, int H, int R, int R_df2, float inv_t, float w_eq, float ln_eps, int use_bilinear) {
    GLM53_PDL_ENTRY();
    const int j = (int)blockIdx.x;
    const int s = (int)blockIdx.y;
    const int kp1 = K + 1;
    if (j >= D || s >= kp1) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float* row_out = scores_out + ((size_t)j * (size_t)kp1 + (size_t)s) * (size_t)kp1;
    if (j == 0 && s < K) {
        for (int c = tid; c < kp1; c += 256) row_out[c] = -1e30f;
        return;
    }

    const int x_s = (j == 0 || s == K) ? root_id : cand_ids[(size_t)(j - 1) * (size_t)K + s];
    if (x_s < 0) {
        for (int c = tid; c < kp1; c += 256) row_out[c] = -1e30f;
        return;
    }

    __shared__ float s_hp[256];
    __shared__ float s_u[256];
    __shared__ float s_df2_u[256];
    __shared__ float s_red[8];
    __shared__ float s_base[32];
    __shared__ float s_logits[32];
    __shared__ float s_qh[4096]; // 16 KB (reused for on-the-fly TP=1 transpose-associated q_h)

    const bool use_df2 = (j >= 1 && df2_w1 != nullptr && df2_w2 != nullptr && R_df2 > 0 && R_df2 <= 256);
    if (use_df2) {
        if (tid < R_df2) {
            float v = __bfloat162float(df2_w1[(size_t)x_s * (size_t)R_df2 + tid]);
            if (df2_hp != nullptr) v *= __bfloat162float(df2_hp[(size_t)j * (size_t)R_df2 + tid]);
            s_df2_u[tid] = v * inv_t;
        }
    }

    if (use_bilinear) {
        if (tid < R) s_hp[tid] = h_proj[(size_t)j * (size_t)R + tid];
        if (pre_u != nullptr) {
            if (tid < R) s_u[tid] = __bfloat162float(pre_u[(size_t)x_s * (size_t)R + tid]);
            __syncthreads();
        } else {
            const __nv_bfloat16* erow = embed_tok + (size_t)x_s * (size_t)H;
            for (int i = tid; i < H; i += 256) s_qh[i] = __bfloat162float(erow[i]);
            __syncthreads();
            for (int r = warp; r < R; r += 8) {
                const __nv_bfloat16* wur = w_u + (size_t)r * (size_t)H;
                float acc = 0.0f;
                for (int i = lane; i < H; i += 32) acc = fmaf(s_qh[i], __bfloat162float(wur[i]), acc);
                acc = glm53_warp_sum(acc);
                if (lane == 0) s_u[r] = acc;
            }
            __syncthreads();
        }

        // LayerNorm(Wu E[x_s])
        const float uv = (tid < R) ? s_u[tid] : 0.0f;
        float wsum = glm53_warp_sum(uv);
        if (lane == 0) s_red[warp] = wsum;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            s_red[0] = tot / (float)R;
        }
        __syncthreads();
        const float mean = s_red[0];

        const float diff = (tid < R) ? (uv - mean) : 0.0f;
        float wsq = glm53_warp_sum(diff * diff);
        if (lane == 0) s_red[warp] = wsq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            s_red[0] = rsqrtf(tot / (float)R + ln_eps);
        }
        __syncthreads();
        const float inv_std = s_red[0];
        const float u_ln = (tid < R) ? (diff * inv_std * ln_u_w[tid] + ln_u_b[tid]) : 0.0f;
        __syncthreads();
        if (tid < R) s_u[tid] = u_ln;
        __syncthreads();

        // u_mod[r] = (LN(Wu E[x_s]) * (g + M_mod h_j') + g_h * h_j') / sqrt(R)
        const float inv_sr = rsqrtf((float)R);
        for (int r = warp; r < R; r += 8) {
            const float* mrow = m_mod + (size_t)r * (size_t)R;
            float mh = 0.0f;
            for (int k = lane; k < R; k += 32) mh = fmaf(mrow[k], s_hp[k], mh);
            mh = glm53_warp_sum(mh);
            if (lane == 0) {
                const float u_m = s_u[r] * (g_vec[r] + mh) + g_h_vec[r] * s_hp[r];
                s_u[r] = u_m * inv_sr;
            }
        }
        __syncthreads();

        // If TP==1 (`pre_v == nullptr`), materialize transpose-associated `q_h[h] = sum_r u_mod[r] * W_v[r, h] + w_tok[h]`
        // ONCE per `(j, s)` CTA (100% coalesced along `h`, 20x fewer FLOPs across all K children!).
        if (pre_v == nullptr) {
            for (int h_i = tid; h_i < H; h_i += 256) {
                float acc = __bfloat162float(w_tok[h_i]);
                for (int r = 0; r < R; ++r) {
                    acc = fmaf(s_u[r], __bfloat162float(w_v[(size_t)r * (size_t)H + h_i]), acc);
                }
                s_qh[h_i] = acc;
            }
            __syncthreads();
        }
    }

    if (use_df2 && !use_bilinear) {
        __syncthreads();
    }

    const float tau_js = tau[(size_t)j * (size_t)kp1 + s];
    const float* mb_row = mlp_bias + ((size_t)j * (size_t)kp1 + (size_t)s) * (size_t)kp1;
    const int* cids_j = cand_ids + (size_t)j * (size_t)K;
    const float* clp_j = cand_lp + (size_t)j * (size_t)K;

    for (int c = warp; c < K; c += 8) {
        const int cid = cids_j[c];
        float base_raw = -1e30f;
        float res_logit = -1e30f;
        if (cid >= 0) {
            float df2_2g = 0.0f;
            if (use_df2) {
                const __nv_bfloat16* w2r = df2_w2 + (size_t)cid * (size_t)R_df2;
                for (int r = lane; r < R_df2; r += 32) df2_2g = fmaf(s_df2_u[r], __bfloat162float(w2r[r]), df2_2g);
                df2_2g = glm53_warp_sum(df2_2g);
            }
            float bil = 0.0f;
            if (use_bilinear) {
                if (pre_v != nullptr) {
                    const __nv_bfloat16* vr = pre_v + (size_t)cid * (size_t)R;
                    for (int r = lane; r < R; r += 32) bil = fmaf(s_u[r], __bfloat162float(vr[r]), bil);
                    bil = glm53_warp_sum(bil) + pre_wtok[cid];
                } else {
                    const __nv_bfloat16* er = embed_tok + (size_t)cid * (size_t)H;
                    for (int h_i = lane; h_i < H; h_i += 32) bil = fmaf(s_qh[h_i], __bfloat162float(er[h_i]), bil);
                    bil = glm53_warp_sum(bil);
                }
            }
            if (lane == 0) {
                base_raw = clp_j[c] + df2_2g;
                res_logit = use_bilinear ? (mb_row[c] + bil + ((x_s == cid) ? w_eq : 0.0f)) : 0.0f;
            }
        }
        if (lane == 0) {
            s_base[c] = base_raw;
            s_logits[c] = res_logit;
        }
    }
    if (tid == 0) {
        s_logits[K] = none_lp[j] + (use_bilinear ? (bn[j] + mb_row[K]) : 0.0f);
    }
    __syncthreads();

    if (warp == 0) {
        float base_c = (lane < K) ? s_base[lane] : -1e30f;
        if (use_df2) {
            // LSE-renormalize `clp + df2_2g` onto the exact candidate log-mass of `clp` so
            // DFlash2's uncalibrated row-mean shift never distorts `P(NONE)`.
            const float raw_v = (lane < K && cids_j[lane] >= 0) ? clp_j[lane] : -1e30f;
            const float mx_r = glm53_warp_max(raw_v);
            const float ev_r = (lane < K && raw_v > -1e29f) ? expf(raw_v - mx_r) : 0.0f;
            const float lse_r = mx_r + logf(fmaxf(glm53_warp_sum(ev_r), 1e-30f));

            const float mx_c = glm53_warp_max(base_c);
            const float ev_c = (lane < K && base_c > -1e29f) ? expf(base_c - mx_c) : 0.0f;
            const float lse_c = mx_c + logf(fmaxf(glm53_warp_sum(ev_c), 1e-30f));
            if (lane < K && base_c > -1e29f) {
                base_c = base_c - lse_c + lse_r;
            }
        }
        const float lv = (lane < K)
            ? ((base_c > -1e29f) ? (tau_js * base_c + s_logits[lane]) : -1e30f)
            : ((lane == K) ? s_logits[K] : -1e30f);
        const float mx = glm53_warp_max(lv);
        const float ev = (lane < kp1 && lv > -1e29f) ? expf(lv - mx) : 0.0f;
        const float sum_e = glm53_warp_sum(ev);
        const float lse = mx + logf(fmaxf(sum_e, 1e-30f));
        if (lane < kp1) {
            row_out[lane] = (lv > -1e29f) ? (lv - lse) : -1e30f;
        }
    }
}

// 13d. Exact Philox4x32-10 Gumbel Hedge on `LiteTree` scores (`w = 0.5` when T > 0, bypassed when T == 0!).
// grid: (D, K + 1, 1), block: (32, 1, 1)
extern "C" __global__ __launch_bounds__(32) void glm53_litetree_hedge_rows(
        const float* __restrict__ scores,    // [D, K+1, K+1] log-probs (col K is NONE)
        const int* __restrict__ cand_ids,    // [D, K]
        float* __restrict__ hedged_out,      // [D, K+1, K] hedged transition probs
        int D, int K, float hedge_w, float top_p,
        uint32_t seed_lo, uint32_t seed_hi, uint32_t pos_lo, uint32_t pos_hi) {
    GLM53_PDL_ENTRY();
    const int j = (int)blockIdx.x;
    const int s = (int)blockIdx.y;
    const int kp1 = K + 1;
    if (j >= D || s >= kp1) return;
    const int c = (int)threadIdx.x; // 0..31

    const float* srow = scores + ((size_t)j * (size_t)kp1 + (size_t)s) * (size_t)kp1;
    float* hout = hedged_out + ((size_t)j * (size_t)kp1 + (size_t)s) * (size_t)K;

    const float lp = (c < K) ? srow[c] : -1e30f;
    const float pi = (c < K && lp > -1e29f) ? expf(lp) : 0.0f;

    if (hedge_w <= 0.0f || (j == 0 && s < K)) {
        if (c < K) hout[c] = pi;
        return;
    }

    const float sum_pi = glm53_warp_sum(pi);
    const float p_thresh = fmaxf(fminf(top_p, 1.0f), 1e-4f) * sum_pi;

    // Exact nucleus membership M_nuc over K <= 20 candidates in warp registers (0 SMEM, 0 spills!)
    float cum_before = 0.0f;
    for (int o = 0; o < K; ++o) {
        const float po = __shfl_sync(0xFFFFFFFFu, pi, o);
        if (po > pi || (po == pi && o < c)) {
            cum_before += po;
        }
    }
    const bool in_nuc = (c < K) && (pi > 0.0f) && (cum_before < p_thresh || cum_before == 0.0f);

    const uint64_t seed = ((uint64_t)seed_hi << 32) | (uint64_t)seed_lo;
    const uint64_t abs_pos = (((uint64_t)pos_hi << 32) | (uint64_t)pos_lo) + (uint64_t)j;
    const int cid = (c < K) ? cand_ids[(size_t)j * (size_t)K + c] : -1;

    float g_logit = -1e30f;
    if (in_nuc && cid >= 0) {
        g_logit = lp + glm53_philox_gumbel_f32(seed, abs_pos, (uint32_t)cid);
    }
    const float g_max = glm53_warp_max(g_logit);
    const float g_exp = (in_nuc && g_logit > -1e29f) ? expf(g_logit - g_max) : 0.0f;
    const float g_sum = glm53_warp_sum(g_exp);
    const float g_prob = (g_sum > 0.0f) ? (sum_pi * (g_exp / g_sum)) : 0.0f;

    if (c < K) {
        hout[c] = (1.0f - hedge_w) * pi + hedge_w * g_prob;
    }
}

// 13e. Single-CTA deterministic best-first heap expander (`M <= cap <= 16`) using SMEM (0 B stack, 0 spills!).
//      Outputs topological `Glm53SpecTree` + `has_branch` + expected AL (`tree_exp_al` vs `chain_exp_al`).
// grid: (1, 1, 1), block: (32, 1, 1)
extern "C" __global__ __launch_bounds__(32) void glm53_litetree_build_tree(
        const float* __restrict__ hedged,   // [D, K+1, K]
        const int* __restrict__ cand_ids,   // [D, K]
        int* __restrict__ out_tokens,       // [16]
        int* __restrict__ out_parents,      // [16]
        int* __restrict__ out_depths,       // [16]
        uint32_t* __restrict__ out_anc,     // [16]
        int* __restrict__ out_meta,         // [4]: [m_nodes, has_branch, 0, 0]
        float* __restrict__ out_exp_al,     // [2]: [tree_exp_al, chain_exp_al]
        int root_id, int D, int K, int cap) {
    GLM53_PDL_ENTRY();
    if (threadIdx.x != 0) return;

    __shared__ int      s_tok[16];
    __shared__ int      s_par[16];
    __shared__ int      s_dep[16];
    __shared__ uint32_t s_anc[16];
    __shared__ float    s_reach[16];

    // Frontier buffer (at most cap * K <= 16 * 20 = 320 entries, 6.4 KB SMEM -> 0 stack!)
    __shared__ float s_f_score[320];
    __shared__ int   s_f_par[320];
    __shared__ int   s_f_dep[320];
    __shared__ int   s_f_cslot[320];
    __shared__ int   s_f_tok[320];
    __shared__ uint8_t s_f_used[320];

    const int max_m = (cap < 1) ? 1 : ((cap > 16) ? 16 : cap);
    const int kp1 = K + 1;

    // Node 0 = root
    s_tok[0] = root_id;
    s_par[0] = -1;
    s_dep[0] = 0;
    s_anc[0] = 1u;
    s_reach[0] = 1.0f;
    int m = 1;
    int nf = 0;

    // Push depth-0 candidates under root node 0
    if (D > 0 && max_m > 1) {
        const float* trow = hedged + ((size_t)0 * (size_t)kp1 + (size_t)K) * (size_t)K;
        const int* cid0 = cand_ids;
        for (int c = 0; c < K && nf < 320; ++c) {
            const int cid = cid0[c];
            const float sc = trow[c];
            if (cid >= 0 && sc > 1e-6f) {
                s_f_score[nf] = sc;
                s_f_par[nf]   = 0;
                s_f_dep[nf]   = 1;
                s_f_cslot[nf] = c;
                s_f_tok[nf]   = cid;
                s_f_used[nf]  = 0u;
                nf++;
            }
        }
    }

    while (m < max_m) {
        int best = -1;
        float best_sc = 0.0f;
        for (int i = 0; i < nf; ++i) {
            if (s_f_used[i]) continue;
            const float sc = s_f_score[i];
            if (best < 0 || sc > best_sc) {
                best_sc = sc;
                best = i;
            }
        }
        if (best < 0 || best_sc <= 1e-6f) break;
        s_f_used[best] = 1u;

        const int par = s_f_par[best];
        const int dep = s_f_dep[best];
        const int cslot = s_f_cslot[best];
        const int tok = s_f_tok[best];

        // Deduplicate sibling token IDs under `par`
        bool dup = false;
        for (int i = par + 1; i < m; ++i) {
            if (s_par[i] == par && s_tok[i] == tok) { dup = true; break; }
        }
        if (dup) continue;

        const int idx = m++;
        s_tok[idx]   = tok;
        s_par[idx]   = par;
        s_dep[idx]   = dep;
        s_anc[idx]   = s_anc[par] | (1u << idx);
        s_reach[idx] = best_sc;

        // Expand children at depth `dep` (0-indexed depth slot `j = dep`)
        if (dep < D && m < max_m) {
            const float* trow = hedged + ((size_t)dep * (size_t)kp1 + (size_t)cslot) * (size_t)K;
            const int* cid_d = cand_ids + (size_t)dep * (size_t)K;
            for (int c = 0; c < K && nf < 320; ++c) {
                const int cid = cid_d[c];
                const float sc = best_sc * trow[c];
                if (cid >= 0 && sc > 1e-6f) {
                    s_f_score[nf] = sc;
                    s_f_par[nf]   = idx;
                    s_f_dep[nf]   = dep + 1;
                    s_f_cslot[nf] = c;
                    s_f_tok[nf]   = cid;
                    s_f_used[nf]  = 0u;
                    nf++;
                }
            }
        }
    }

    // Compute cumulative tree expected AL, cumulative linear-chain expected AL, and `has_branch`
    float tree_al = 1.0f;
    uint32_t child_seen = 0u;
    int has_branch = 0;
    out_exp_al[2 + 0] = 1.0f;
    for (int i = 1; i < m; ++i) {
        tree_al += s_reach[i];
        out_exp_al[2 + i] = tree_al;
        const uint32_t bit = 1u << (uint32_t)s_par[i];
        if (child_seen & bit) has_branch = 1;
        child_seen |= bit;
    }
    for (int i = m; i < 16; ++i) {
        out_exp_al[2 + i] = tree_al;
    }

    float chain_al = 1.0f;
    float chain_surv = 1.0f;
    int prev_slot = K;
    const int chain_steps = (m - 1 < D) ? (m - 1) : D;
    out_exp_al[18 + 0] = 1.0f;
    for (int d = 0; d < chain_steps; ++d) {
        const float* trow = hedged + ((size_t)d * (size_t)kp1 + (size_t)prev_slot) * (size_t)K;
        float best_p = 0.0f;
        int best_c = 0;
        for (int c = 0; c < K; ++c) {
            if (trow[c] > best_p) { best_p = trow[c]; best_c = c; }
        }
        chain_surv *= best_p;
        chain_al += chain_surv;
        out_exp_al[18 + d + 1] = chain_al;
        prev_slot = best_c;
    }
    for (int i = chain_steps + 1; i < 16; ++i) {
        out_exp_al[18 + i] = chain_al;
    }

    for (int i = 0; i < m; ++i) {
        out_tokens[i]  = s_tok[i];
        out_parents[i] = s_par[i];
        out_depths[i]  = s_dep[i];
        out_anc[i]     = s_anc[i];
    }
    out_meta[0] = m;
    out_meta[1] = has_branch;
    out_meta[2] = 0;
    out_meta[3] = 0;
    out_exp_al[0] = tree_al;
    out_exp_al[1] = chain_al;
}

// =================================================================================================
// UMA-HiDraft (2612.14420): Pre-RoPE cudaMalloc FP8 Archive + Middle-Layer Page Scoring +
// Chronological Top-24 (P=64) + Local R=512 Selection + Contiguous Slot RoPE Re-Positioning!
// =================================================================================================

// Fused K ingest: Qwen3RMSNorm -> optional pre-RoPE OCP FP8 E4M3 archive + NeoX RoPE into SWA ring.
// 100% CUDA-graph safe (`pos_start_ptr` read on device; `arch_fp8 == nullptr` disables archiving).
// grid: (rows * heads, 1, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_drafter_k_ingest_archive_ptr_bf16(
        const __nv_bfloat16* __restrict__ src,
        const __nv_bfloat16* __restrict__ norm_w,
        __nv_bfloat16* __restrict__ dst_ring,
        uint8_t* __restrict__ arch_fp8,
        __half* __restrict__ arch_sc,
        int rows, int heads, int head_dim,
        const int* __restrict__ pos_start_ptr,
        int ring_cap, int arch_cap,
        float rope_theta, float eps) {
    GLM53_PDL_ENTRY();
    const int rh = (int)blockIdx.x;
    if (rh >= rows * heads) return;
    const int d = (int)threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;

    const int r = rh / heads;
    const int h = rh - r * heads;
    const int pos = pos_start_ptr[0] + r;
    const __nv_bfloat16* sr = src + (size_t)rh * (size_t)head_dim;

    const float v = (d < head_dim) ? __bfloat162float(sr[d]) : 0.0f;
    const float sq = glm53_warp_sum(v * v);

    __shared__ float s_w[4];
    __shared__ float s_am[4];
    __shared__ float s_inv;
    __shared__ float s_normed[128];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (d == 0) {
        const float tot = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]);
        s_inv = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();
    const float kn = (d < head_dim) ? (v * s_inv * __bfloat162float(norm_w[d])) : 0.0f;
    if (d < head_dim) s_normed[d] = kn;

    if (arch_fp8 != nullptr && pos >= 0 && pos < arch_cap) {
        const float am = glm53_warp_max(fabsf(kn));
        if (lane == 0) s_am[warp] = am;
        __syncthreads();
        if (d < head_dim) {
            const float amax = fmaxf(fmaxf(s_am[0], s_am[1]), fmaxf(s_am[2], s_am[3]));
            const float sc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv_sc = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
            const size_t ah = (size_t)pos * (size_t)heads + (size_t)h;
            if (d == 0) arch_sc[ah] = __float2half_rn(sc);
            arch_fp8[ah * (size_t)head_dim + (size_t)d] =
                static_cast<uint8_t>(__nv_cvt_float_to_fp8(kn * inv_sc, __NV_SATFINITE, __NV_E4M3));
        }
    } else {
        __syncthreads();
    }
    if (d >= head_dim) return;

    const int half = head_dim >> 1;
    const int j = (d < half) ? d : (d - half);
    const float inv_freq = powf(rope_theta, -2.0f * (float)j / (float)head_dim);
    float s, c;
    __sincosf((float)pos * inv_freq, &s, &c);
    const float x1 = s_normed[j];
    const float x2 = s_normed[j + half];
    const float rot = (d < half) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);

    const size_t dst_row = (ring_cap > 0) ? (size_t)(pos % ring_cap) : (size_t)r;
    dst_ring[(dst_row * (size_t)heads + (size_t)h) * (size_t)head_dim + (size_t)d] =
        __float2bfloat16_rn(rot);
}

// Fused V ingest: store into SWA ring + optional OCP FP8 E4M3 archive (100% CUDA-graph safe).
// grid: (rows * heads, 1, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_drafter_v_ingest_archive_ptr_bf16(
        const __nv_bfloat16* __restrict__ src,
        __nv_bfloat16* __restrict__ dst_ring,
        uint8_t* __restrict__ arch_fp8,
        __half* __restrict__ arch_sc,
        int rows, int heads, int head_dim,
        const int* __restrict__ pos_start_ptr,
        int ring_cap, int arch_cap) {
    GLM53_PDL_ENTRY();
    const int rh = (int)blockIdx.x;
    if (rh >= rows * heads) return;
    const int d = (int)threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;

    const int r = rh / heads;
    const int h = rh - r * heads;
    const int pos = pos_start_ptr[0] + r;
    const __nv_bfloat16 vb = (d < head_dim) ? src[(size_t)rh * (size_t)head_dim + (size_t)d] : __float2bfloat16_rn(0.0f);
    if (d < head_dim) {
        const size_t dst_row = (size_t)(pos % ring_cap);
        dst_ring[(dst_row * (size_t)heads + (size_t)h) * (size_t)head_dim + (size_t)d] = vb;
    }

    if (arch_fp8 != nullptr && pos >= 0 && pos < arch_cap) {
        const float v = (d < head_dim) ? __bfloat162float(vb) : 0.0f;
        const float am = glm53_warp_max(fabsf(v));
        __shared__ float s_am[4];
        if (lane == 0) s_am[warp] = am;
        __syncthreads();
        if (d < head_dim) {
            const float amax = fmaxf(fmaxf(s_am[0], s_am[1]), fmaxf(s_am[2], s_am[3]));
            const float sc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv_sc = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
            const size_t ah = (size_t)pos * (size_t)heads + (size_t)h;
            if (d == 0) arch_sc[ah] = __float2half_rn(sc);
            arch_fp8[ah * (size_t)head_dim + (size_t)d] =
                static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
        }
    }
}

// Record middle-MLA DSA indexer scores into P=64 token page scores [m, page_stride] (0 extra K reads,
// 100% CUDA-graph safe — reads `kv_lens_dev[q]` dynamically).
// grid: (m, (page_stride + 7) / 8, 1), block: 256 (8 warps = 8 pages/CTA)
extern "C" __global__ __launch_bounds__(256) void glm53_hidraft_record_page_scores(
        const float* __restrict__ idx_scores,    // [m, score_stride]
        const int* __restrict__ kv_lens_dev,     // [m]
        float* __restrict__ page_scores_stage,   // [m, page_stride]
        int m, int score_stride, int page_stride, int kpool) {
    GLM53_PDL_ENTRY();
    const int q = (int)blockIdx.x;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int p = (int)blockIdx.y * 8 + warp;
    if (q >= m || p >= page_stride) return;

    const int kv_len = kv_lens_dev[q];
    const int n_elems = kv_len / kpool;
    const int epp = 64 / kpool; // 16 when kpool==4, 64 when kpool==1
    const int base = p * epp;
    float sum = 0.0f;
    if (base < n_elems && base < score_stride) {
        const float* row = idx_scores + (size_t)q * (size_t)score_stride;
        for (int i = lane; i < epp; i += 32) {
            const int idx = base + i;
            if (idx < n_elems && idx < score_stride) {
                const float v = __ldg(&row[idx]);
                if (isfinite(v) && v > 0.0f) sum += v;
            }
        }
    }
    sum = glm53_warp_sum(sum);
    if (lane == 0) {
        page_scores_stage[(size_t)q * (size_t)page_stride + (size_t)p] = sum;
    }
}

// Commit `n_acc` accepted columns `acc_cols[0..n_acc)` from stage -> slot's Q=8 rolling page-score ring.
// grid: (n_acc, (n_pages + 255) / 256, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_hidraft_commit_page_scores(
        const float* __restrict__ page_scores_stage, // [MAX_VERIFY, stage_stride]
        const int* __restrict__ acc_cols,            // [n_acc]
        float* __restrict__ score_ring,              // [8, page_stride]
        int n_acc, int q_head, int n_pages, int stage_stride, int page_stride) {
    GLM53_PDL_ENTRY();
    const int k = (int)blockIdx.x;
    const int p = (int)blockIdx.y * 256 + (int)threadIdx.x;
    if (k >= n_acc || p >= n_pages) return;
    const int col = acc_cols[k];
    const int ring_row = (q_head + k) & 7;
    score_ring[(size_t)ring_row * (size_t)page_stride + (size_t)p] =
        page_scores_stage[(size_t)col * (size_t)stage_stride + (size_t)p];
}

// Select top-24 chronological P=64 far pages + R=512 recent local window across rolling Q=8 queries
// -> out_pos[0..2048). Deterministic `(score desc, page_id asc)` across all TP ranks!
// grid: (1, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256, 1) void glm53_hidraft_select_pages(
        const float* __restrict__ score_ring, // [8, page_stride]
        int* __restrict__ out_pos,            // [2048]
        int ctx_len, int q_cnt, int page_stride) {
    GLM53_PDL_ENTRY();
    const int tid = (int)threadIdx.x;
    constexpr int K_PAGES = 24;
    constexpr int P_SIZE = 64;
    constexpr int R_WIN = 512;

    __shared__ float s_top_val[K_PAGES];
    __shared__ int   s_top_pg[K_PAGES];
    __shared__ float s_cand_val[256];
    __shared__ int   s_cand_pg[256];
    __shared__ float s_min_val;
    __shared__ int   s_min_idx;
    __shared__ int   s_any_hit;

    if (tid < K_PAGES) {
        s_top_val[tid] = -1e30f;
        s_top_pg[tid] = -1;
    }
    if (tid == 0) {
        s_min_val = -1e30f;
        s_min_idx = 0;
    }
    __syncthreads();

    const int far_end = (ctx_len > R_WIN) ? (ctx_len - R_WIN) : 0;
    int n_far_pages = far_end / P_SIZE;
    if (n_far_pages > page_stride) n_far_pages = page_stride;
    const int qc = (q_cnt < 8) ? q_cnt : 8;

    for (int p0 = 0; p0 < n_far_pages; p0 += 256) {
        if (tid == 0) s_any_hit = 0;
        __syncthreads();

        const int pg = p0 + tid;
        if (pg < n_far_pages) {
            float sc = 0.0f;
            for (int r = 0; r < qc; ++r) {
                const float v = __ldg(&score_ring[(size_t)r * (size_t)page_stride + (size_t)pg]);
                if (isfinite(v)) sc += v;
            }
            s_cand_val[tid] = sc;
            s_cand_pg[tid] = pg;
            const float mv = s_min_val;
            const int mp = s_top_pg[s_min_idx];
            if (sc > mv || (sc == mv && (mp < 0 || pg < mp))) {
                atomicExch(&s_any_hit, 1);
            }
        } else {
            s_cand_val[tid] = -1e30f;
            s_cand_pg[tid] = -1;
        }
        __syncthreads();

        if (s_any_hit != 0 && tid == 0) {
            int mi = s_min_idx;
            float mv = s_min_val;
            for (int t = 0; t < 256; ++t) {
                const int cp = s_cand_pg[t];
                if (cp < 0) continue;
                const float cv = s_cand_val[t];
                const int mp = s_top_pg[mi];
                if (cv > mv || (cv == mv && (mp < 0 || cp < mp))) {
                    s_top_val[mi] = cv;
                    s_top_pg[mi] = cp;
                    int wi = 0;
                    float wv = s_top_val[0];
                    int wp = s_top_pg[0];
                    for (int j = 1; j < K_PAGES; ++j) {
                        const float jv = s_top_val[j];
                        const int jp = s_top_pg[j];
                        bool worse = false;
                        if (jp < 0 && wp >= 0) worse = true;
                        else if (jp >= 0 && wp >= 0) worse = (jv < wv) || (jv == wv && jp > wp);
                        if (worse) { wi = j; wv = jv; wp = jp; }
                    }
                    mi = wi;
                    mv = wv;
                }
            }
            s_min_idx = mi;
            s_min_val = mv;
        }
        __syncthreads();
    }

    // Chronological insertion sort of the 24 selected pages
    if (tid == 0) {
        for (int i = 1; i < K_PAGES; ++i) {
            const int key = s_top_pg[i];
            int j = i - 1;
            while (j >= 0 && s_top_pg[j] > key) {
                s_top_pg[j + 1] = s_top_pg[j];
                --j;
            }
            s_top_pg[j + 1] = key;
        }
    }
    __syncthreads();

    constexpr int FAR_SLOTS = K_PAGES * P_SIZE; // 1536
    constexpr int EFF_LEN = FAR_SLOTS + R_WIN;  // 2048
    for (int i = tid; i < EFF_LEN; i += 256) {
        int pos;
        if (i < FAR_SLOTS) {
            const int pg = s_top_pg[i >> 6];
            pos = ((pg >= 0) ? pg : 0) * P_SIZE + (i & 63);
        } else {
            pos = (ctx_len - R_WIN) + (i - FAR_SLOTS);
        }
        out_pos[i] = pos;
    }
}

// Gather pre-RoPE FP8 E4M3 (K_normed, V) at `hd_pos[0..eff_len)`, apply NeoX half-split RoPE at
// CONTIGUOUS renumbered positions `0..eff_len-1` (critical +82% Table 3 gain!), write to SWA ring!
// grid: (eff_len * kv_heads, 1, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_hidraft_pack_ring(
        const uint8_t* __restrict__ k_arch_fp8,
        const __half* __restrict__ k_arch_sc,
        const uint8_t* __restrict__ v_arch_fp8,
        const __half* __restrict__ v_arch_sc,
        const int* __restrict__ hd_pos,
        __nv_bfloat16* __restrict__ k_ring,
        __nv_bfloat16* __restrict__ v_ring,
        int eff_len, int kv_heads, int head_dim, float rope_theta) {
    GLM53_PDL_ENTRY();
    const int sh = (int)blockIdx.x;
    if (sh >= eff_len * kv_heads) return;
    const int d = (int)threadIdx.x;
    if (d >= head_dim) return;

    const int slot = sh / kv_heads;
    const int h = sh - slot * kv_heads;
    const int src_pos = hd_pos[slot];
    const size_t ah = (size_t)src_pos * (size_t)kv_heads + (size_t)h;
    const size_t aoff = ah * (size_t)head_dim + (size_t)d;

    uint32_t kh01;
    const uint16_t kq16 = (uint16_t)k_arch_fp8[aoff];
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(kh01) : "h"(kq16));
    const float kf = __half22float2(*reinterpret_cast<const __half2*>(&kh01)).x * __half2float(k_arch_sc[ah]);
    __shared__ float s_k[128];
    s_k[d] = kf;
    __syncthreads();

    const int half = head_dim >> 1;
    const int j = (d < half) ? d : (d - half);
    const float inv_freq = powf(rope_theta, -2.0f * (float)j / (float)head_dim);
    float s, c;
    __sincosf((float)slot * inv_freq, &s, &c);
    const float x1 = s_k[j];
    const float x2 = s_k[j + half];
    const float rot = (d < half) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);

    const size_t roff = ((size_t)slot * (size_t)kv_heads + (size_t)h) * (size_t)head_dim + (size_t)d;
    k_ring[roff] = __float2bfloat16_rn(rot);

    uint32_t vh01;
    const uint16_t vq16 = (uint16_t)v_arch_fp8[aoff];
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(vh01) : "h"(vq16));
    const float vf = __half22float2(*reinterpret_cast<const __half2*>(&vh01)).x * __half2float(v_arch_sc[ah]);
    v_ring[roff] = __float2bfloat16_rn(vf);
}

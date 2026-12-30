#pragma once
// gpu_glm53/30_kda.cuh — GLM-5.3-Flash Kimi Delta Attention (34 layers: idx % 4 != 3, 64 heads, hd=128).
//
// Exact match to modeling_glm5_next.py::Glm5NextTextLinearAttention + Glm5NextTextForgetGate + Glm5NextTextRMSNormGated:
//   - short_conv_kernel_size = 4, SiLU activation, causal state [3, H_local * 128] BF16 per (q, k, v)
//   - Forget gate: raw_f = f_b_proj(f_a_proj(x)) [M, H_local, 128]
//       g[t, h, d] = -5.0 * sigmoid(exp(A_log[h]) * (raw_f[t, h, d] + dt_bias[h, d]))   (when linear_lower_bound = -5.0)
//   - Beta: beta[t, h] = sigmoid(b_proj[t, h])
//   - FP32 L2-normalized q and k (eps = 1e-6), q scaled by 128^-0.5
//   - Delta recurrence (FP32 state S[h, d_k, d_v]):
//       S = exp(g) * S
//       v_hat = S^T @ k
//       delta = beta * (v - v_hat)
//       S += k * delta^T
//       o = S^T @ q
//   - Strict FP32 gated RMSNorm (`o_norm` [128] F32 * `sigmoid(g_b_proj(g_a_proj(x)))` -> BF16)

// 1. 3-way fused Q/K/V causal depthwise conv1d (kernel_size=4) + SiLU.
//    When `snap_q != nullptr` (speculative verify mode), saves post-step `t` conv state (`t < M - 1`)
//    for 0-ULP single-launch rollback on partial speculative acceptance.
// grid: ((C + 255) / 256, 3), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_kda_conv1d_silu_qkv(
        const __nv_bfloat16* __restrict__ xq,
        const __nv_bfloat16* __restrict__ xk,
        const __nv_bfloat16* __restrict__ xv,
        const float* __restrict__ wq,
        const float* __restrict__ wk,
        const float* __restrict__ wv,
        __nv_bfloat16* __restrict__ sq_st,
        __nv_bfloat16* __restrict__ sk_st,
        __nv_bfloat16* __restrict__ sv_st,
        __nv_bfloat16* __restrict__ oq,
        __nv_bfloat16* __restrict__ ok,
        __nv_bfloat16* __restrict__ ov,
        __nv_bfloat16* __restrict__ snap_q,
        __nv_bfloat16* __restrict__ snap_k,
        __nv_bfloat16* __restrict__ snap_v,
        int M, int C) {
    GLM53_PDL_ENTRY();
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const int which = blockIdx.y;
    const __nv_bfloat16* x = (which == 0) ? xq : ((which == 1) ? xk : xv);
    const float* weight = (which == 0) ? wq : ((which == 1) ? wk : wv);
    __nv_bfloat16* conv_state = (which == 0) ? sq_st : ((which == 1) ? sk_st : sv_st);
    __nv_bfloat16* out = (which == 0) ? oq : ((which == 1) ? ok : ov);
    __nv_bfloat16* snap_conv = (which == 0) ? snap_q : ((which == 1) ? snap_k : snap_v);

    const float w0 = weight[(size_t)c * 4 + 0];
    const float w1 = weight[(size_t)c * 4 + 1];
    const float w2 = weight[(size_t)c * 4 + 2];
    const float w3 = weight[(size_t)c * 4 + 3];

    float s0 = __bfloat162float(conv_state[(size_t)0 * C + c]);
    float s1 = __bfloat162float(conv_state[(size_t)1 * C + c]);
    float s2 = __bfloat162float(conv_state[(size_t)2 * C + c]);

    for (int t = 0; t < M; ++t) {
        const float cur = __bfloat162float(x[(size_t)t * C + c]);
        const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, cur * w3)));
        const float silu = y / (1.0f + expf(-y));
        out[(size_t)t * C + c] = __float2bfloat16_rn(silu);
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (snap_conv != nullptr && t + 1 < M) {
            __nv_bfloat16* sd = snap_conv + (size_t)t * 3 * C;
            sd[(size_t)0 * C + c] = __float2bfloat16_rn(s0);
            sd[(size_t)1 * C + c] = __float2bfloat16_rn(s1);
            sd[(size_t)2 * C + c] = __float2bfloat16_rn(s2);
        }
    }
    conv_state[(size_t)0 * C + c] = __float2bfloat16_rn(s0);
    conv_state[(size_t)1 * C + c] = __float2bfloat16_rn(s1);
    conv_state[(size_t)2 * C + c] = __float2bfloat16_rn(s2);
}

// 2. Shared-memory tiled KDA fused recurrence over M tokens with Base-S + Rank-1 Vector Logging:
//    4 CTAs/head (grid: H_local * 4, block: 128).
extern "C" __global__ __launch_bounds__(128) void glm53_kda_recurrent(
        const __nv_bfloat16* __restrict__ q,          // [M, H_local, 128]
        const __nv_bfloat16* __restrict__ k,          // [M, H_local, 128]
        const __nv_bfloat16* __restrict__ v,          // [M, H_local, 128]
        const __nv_bfloat16* __restrict__ raw_f,      // [M, H_local, 128]
        const __nv_bfloat16* __restrict__ raw_beta,   // [M, H_local]
        const float* __restrict__ A_log,              // [H_local] F32
        const float* __restrict__ dt_bias,            // [H_local, 128] F32
        float* __restrict__ state,                    // [H_local, 128, 128] F32
        __nv_bfloat16* __restrict__ out,              // [M, H_local, 128]
        float* __restrict__ base_state,               // optional [H_local, 128, 128] F32
        float* __restrict__ log_sk,                   // optional [MAX_VERIFY, H_local, 128] F32
        float* __restrict__ log_sg,                   // optional [MAX_VERIFY, H_local, 128] F32
        float* __restrict__ log_delta,                // optional [MAX_VERIFY, H_local, 128] F32
        int M, int H_local, float gate_lower_bound) {
    GLM53_PDL_ENTRY();
    const int h = blockIdx.x >> 2;
    const int tile = blockIdx.x & 3;
    if (h >= H_local) return;
    const int dv_base = tile * 32;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int col = tid & 31;    // 0..31

    const float a_exp = expf(A_log[h]);
    const float dt_b = dt_bias[(size_t)h * 128 + tid];
    const float q_scale = 0.08838834764831845f; // 128^-0.5

    __shared__ float s_tile[128][33];
    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float sg[128];
    __shared__ float sv[32];
    __shared__ float s_delta[32];
    __shared__ float s_red[4][33];
    __shared__ float s_norm[4];
    __shared__ float s_inv;

    float* S = state + (size_t)h * 16384;

    if (base_state != nullptr) {
        float* Sb = base_state + (size_t)h * 16384;
        #pragma unroll 4
        for (int dk = warp; dk < 128; dk += 4) {
            const float val = S[(size_t)dk * 128 + dv_base + col];
            s_tile[dk][col] = val;
            Sb[(size_t)dk * 128 + dv_base + col] = val;
        }
    } else {
        #pragma unroll 4
        for (int dk = warp; dk < 128; dk += 4) {
            s_tile[dk][col] = S[(size_t)dk * 128 + dv_base + col];
        }
    }
    __syncthreads();

    for (int t = 0; t < M; ++t) {
        const size_t base = ((size_t)t * H_local + h) * 128;
        const float qv = __bfloat162float(q[base + tid]);
        const float kv = __bfloat162float(k[base + tid]);
        const float fv = __bfloat162float(raw_f[base + tid]) + dt_b;
        float g_val;
        if (gate_lower_bound < 0.0f) {
            g_val = gate_lower_bound / (1.0f + expf(-a_exp * fv));
        } else {
            const float sp = (fv > 20.0f) ? fv : log1pf(expf(fv));
            g_val = -a_exp * sp;
        }
        sg[tid] = expf(g_val);
        if (tid < 32) {
            sv[tid] = __bfloat162float(v[base + dv_base + tid]);
        }

        float q2 = glm53_warp_sum(qv * qv);
        if (col == 0) s_norm[warp] = q2;
        __syncthreads();
        float qt = (tid < 4) ? s_norm[tid] : 0.0f;
        qt = glm53_warp_sum(qt);
        if (tid == 0) s_inv = rsqrtf(qt + 1e-6f) * q_scale;
        __syncthreads();
        sq[tid] = qv * s_inv;
        __syncthreads();

        float k2 = glm53_warp_sum(kv * kv);
        if (col == 0) s_norm[warp] = k2;
        __syncthreads();
        float kt = (tid < 4) ? s_norm[tid] : 0.0f;
        kt = glm53_warp_sum(kt);
        if (tid == 0) s_inv = rsqrtf(kt + 1e-6f);
        __syncthreads();
        sk[tid] = kv * s_inv;
        __syncthreads();

        const float beta = 1.0f / (1.0f + expf(-__bfloat162float(raw_beta[(size_t)t * H_local + h])));

        float vhat_p = 0.0f;
        #pragma unroll 4
        for (int dk = warp; dk < 128; dk += 4) {
            const float s_dec = s_tile[dk][col] * sg[dk];
            s_tile[dk][col] = s_dec;
            vhat_p = fmaf(s_dec, sk[dk], vhat_p);
        }
        s_red[warp][col] = vhat_p;
        __syncthreads();
        if (warp == 0) {
            const float v_hat = (s_red[0][col] + s_red[1][col]) + (s_red[2][col] + s_red[3][col]);
            const float d_val = beta * (sv[col] - v_hat);
            s_delta[col] = d_val;
            if (base_state != nullptr && t + 1 < M) {
                log_delta[base + dv_base + col] = d_val;
            }
        }
        if (base_state != nullptr && t + 1 < M && tile == 0) {
            log_sk[base + tid] = sk[tid];
            log_sg[base + tid] = sg[tid];
        }
        __syncthreads();

        const float delta = s_delta[col];
        float o_p = 0.0f;
        #pragma unroll 4
        for (int dk = warp; dk < 128; dk += 4) {
            const float s_new = fmaf(sk[dk], delta, s_tile[dk][col]);
            s_tile[dk][col] = s_new;
            o_p = fmaf(s_new, sq[dk], o_p);
        }
        s_red[warp][col] = o_p;
        __syncthreads();
        if (warp == 0) {
            const float o_val = (s_red[0][col] + s_red[1][col]) + (s_red[2][col] + s_red[3][col]);
            out[base + dv_base + col] = __float2bfloat16_rn(o_val);
        }
        __syncthreads();
    }

    #pragma unroll 4
    for (int dk = warp; dk < 128; dk += 4) {
        S[(size_t)dk * 128 + dv_base + col] = s_tile[dk][col];
    }
}

// 3. Single-launch 0-ULP bit-exact KDA Base-S + SMEM Rank-1 Replay Rollback across ALL `n_kda` (=34) layers!
// grid: (n_kda, H_local * 4), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_kda_rollback_all(
        float* const* __restrict__ rec_ptrs,
        const float* __restrict__ base_rec_slab,
        const float* __restrict__ log_sk_slab,
        const float* __restrict__ log_sg_slab,
        const float* __restrict__ log_delta_slab,
        __nv_bfloat16* const* __restrict__ q_conv_ptrs,
        __nv_bfloat16* const* __restrict__ k_conv_ptrs,
        __nv_bfloat16* const* __restrict__ v_conv_ptrs,
        const __nv_bfloat16* __restrict__ snap_q_slab,
        const __nv_bfloat16* __restrict__ snap_k_slab,
        const __nv_bfloat16* __restrict__ snap_v_slab,
        int n_kda, int H_local, int max_verify, int step_idx) {
    GLM53_PDL_ENTRY();
    const int layer = blockIdx.x;
    const int h = blockIdx.y >> 2;
    const int tile = blockIdx.y & 3;
    if (layer >= n_kda || h >= H_local) return;
    const int dv_base = tile * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int col = tid & 31;

    __shared__ float s_tile[128][33];
    __shared__ float sk[128];
    __shared__ float sg[128];
    __shared__ float s_delta[32];

    const size_t rec_elems = (size_t)H_local * 16384;
    const float* Sb = base_rec_slab + (size_t)layer * rec_elems + (size_t)h * 16384;
    #pragma unroll 4
    for (int dk = warp; dk < 128; dk += 4) {
        s_tile[dk][col] = Sb[(size_t)dk * 128 + dv_base + col];
    }
    __syncthreads();

    const size_t C = (size_t)H_local * 128;
    const size_t log_layer_off = (size_t)layer * (size_t)max_verify * C;
    for (int t = 0; t <= step_idx; ++t) {
        const size_t off = log_layer_off + (size_t)t * C + (size_t)h * 128;
        sk[tid] = log_sk_slab[off + tid];
        sg[tid] = log_sg_slab[off + tid];
        if (tid < 32) {
            s_delta[tid] = log_delta_slab[off + dv_base + tid];
        }
        __syncthreads();
        const float delta = s_delta[col];
        #pragma unroll 4
        for (int dk = warp; dk < 128; dk += 4) {
            const float s_dec = s_tile[dk][col] * sg[dk];
            s_tile[dk][col] = fmaf(sk[dk], delta, s_dec);
        }
        __syncthreads();
    }

    float* S_dst = rec_ptrs[layer] + (size_t)h * 16384;
    #pragma unroll 4
    for (int dk = warp; dk < 128; dk += 4) {
        S_dst[(size_t)dk * 128 + dv_base + col] = s_tile[dk][col];
    }

    if (warp == 0) {
        const size_t conv_elems = 3 * C;
        const size_t conv_off = ((size_t)layer * (size_t)max_verify + (size_t)step_idx) * conv_elems;
        const size_t c_idx = (size_t)h * 128 + (size_t)dv_base + (size_t)col;
        __nv_bfloat16* dq = q_conv_ptrs[layer];
        __nv_bfloat16* dk_p = k_conv_ptrs[layer];
        __nv_bfloat16* dv_p = v_conv_ptrs[layer];
        #pragma unroll
        for (size_t r = 0; r < 3; ++r) {
            const size_t elem = r * C + c_idx;
            dq[elem] = snap_q_slab[conv_off + elem];
            dk_p[elem] = snap_k_slab[conv_off + elem];
            dv_p[elem] = snap_v_slab[conv_off + elem];
        }
    }
}

// 3b. Wave 7A-2 Records-Mode + Deferred Journal KDA Verify (READ-ONLY on `state`, ZERO `base_S` / `S` writes!):
//     Reads `state` once into SMEM, replays `*j_len_ptr` committed rank-1 updates in exact FP32, then runs `M`
//     speculative verify steps in SMEM and logs `(sk, sg, delta)` into `j_{sk,sg,delta}[j_len + t]`.
//     100% CUDA-graph safe (reads `*j_len_ptr` dynamically!) and 0-ULP bit-identical to `glm53_kda_recurrent`!
// grid: (H_local * 4, 1, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_kda_recurrent_journal(
        const __nv_bfloat16* __restrict__ q,          // [M, H_local, 128]
        const __nv_bfloat16* __restrict__ k,          // [M, H_local, 128]
        const __nv_bfloat16* __restrict__ v,          // [M, H_local, 128]
        const __nv_bfloat16* __restrict__ raw_f,      // [M, H_local, 128]
        const __nv_bfloat16* __restrict__ raw_beta,   // [M, H_local]
        const float* __restrict__ A_log,              // [H_local] F32
        const float* __restrict__ dt_bias,            // [H_local, 128] F32
        const float* __restrict__ state,              // [H_local, 128, 128] F32 (READ-ONLY!)
        __nv_bfloat16* __restrict__ out,              // [M, H_local, 128]
        float* __restrict__ j_sk,                     // [JCAP, H_local, 128] F32
        float* __restrict__ j_sg,                     // [JCAP, H_local, 128] F32
        float* __restrict__ j_delta,                  // [JCAP, H_local, 128] F32
        const int* __restrict__ j_len_ptr,            // [1] committed journal entries before this round
        int M, int H_local, float gate_lower_bound) {
    GLM53_PDL_ENTRY();
    const int h = blockIdx.x >> 2;
    const int tile = blockIdx.x & 3;
    if (h >= H_local) return;
    const int dv_base = tile * 32;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int col = tid & 31;    // 0..31

    const float a_exp = expf(A_log[h]);
    const float dt_b = dt_bias[(size_t)h * 128 + tid];
    const float q_scale = 0.08838834764831845f; // 128^-0.5
    const int j_len = j_len_ptr[0];
    const size_t C = (size_t)H_local * 128;

    __shared__ float s_tile[128][33];
    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float sg[128];
    __shared__ float sv[32];
    __shared__ float s_delta[32];
    __shared__ float s_red[4][33];
    __shared__ float s_norm[4];
    __shared__ float s_inv;

    const float* S = state + (size_t)h * 16384;
    #pragma unroll 4
    for (int dk = warp; dk < 128; dk += 4) {
        s_tile[dk][col] = S[(size_t)dk * 128 + dv_base + col];
    }
    __syncthreads();

    // Replay committed deferred journal entries [0 .. j_len) in exact IEEE-754 FP32 order
    for (int j = 0; j < j_len; ++j) {
        const size_t joff = (size_t)j * C + (size_t)h * 128;
        sk[tid] = j_sk[joff + tid];
        sg[tid] = j_sg[joff + tid];
        if (tid < 32) {
            s_delta[tid] = j_delta[joff + dv_base + tid];
        }
        __syncthreads();
        const float delta = s_delta[col];
        #pragma unroll 4
        for (int dk = warp; dk < 128; dk += 4) {
            const float s_dec = s_tile[dk][col] * sg[dk];
            s_tile[dk][col] = fmaf(sk[dk], delta, s_dec);
        }
        __syncthreads();
    }

    // Run M verify steps in SMEM and append rank-1 records at [j_len .. j_len + M)
    for (int t = 0; t < M; ++t) {
        const size_t base = ((size_t)t * H_local + h) * 128;
        const size_t joff = ((size_t)(j_len + t) * H_local + h) * 128;
        const float qv = __bfloat162float(q[base + tid]);
        const float kv = __bfloat162float(k[base + tid]);
        const float fv = __bfloat162float(raw_f[base + tid]) + dt_b;
        float g_val;
        if (gate_lower_bound < 0.0f) {
            g_val = gate_lower_bound / (1.0f + expf(-a_exp * fv));
        } else {
            const float sp = (fv > 20.0f) ? fv : log1pf(expf(fv));
            g_val = -a_exp * sp;
        }
        sg[tid] = expf(g_val);
        if (tid < 32) {
            sv[tid] = __bfloat162float(v[base + dv_base + tid]);
        }

        float q2 = glm53_warp_sum(qv * qv);
        if (col == 0) s_norm[warp] = q2;
        __syncthreads();
        float qt = (tid < 4) ? s_norm[tid] : 0.0f;
        qt = glm53_warp_sum(qt);
        if (tid == 0) s_inv = rsqrtf(qt + 1e-6f) * q_scale;
        __syncthreads();
        sq[tid] = qv * s_inv;
        __syncthreads();

        float k2 = glm53_warp_sum(kv * kv);
        if (col == 0) s_norm[warp] = k2;
        __syncthreads();
        float kt = (tid < 4) ? s_norm[tid] : 0.0f;
        kt = glm53_warp_sum(kt);
        if (tid == 0) s_inv = rsqrtf(kt + 1e-6f);
        __syncthreads();
        sk[tid] = kv * s_inv;
        __syncthreads();

        const float beta = 1.0f / (1.0f + expf(-__bfloat162float(raw_beta[(size_t)t * H_local + h])));

        float vhat_p = 0.0f;
        #pragma unroll 4
        for (int dk = warp; dk < 128; dk += 4) {
            const float s_dec = s_tile[dk][col] * sg[dk];
            s_tile[dk][col] = s_dec;
            vhat_p = fmaf(s_dec, sk[dk], vhat_p);
        }
        s_red[warp][col] = vhat_p;
        __syncthreads();
        if (warp == 0) {
            const float v_hat = (s_red[0][col] + s_red[1][col]) + (s_red[2][col] + s_red[3][col]);
            const float d_val = beta * (sv[col] - v_hat);
            s_delta[col] = d_val;
            j_delta[joff + dv_base + col] = d_val;
        }
        if (tile == 0) {
            j_sk[joff + tid] = sk[tid];
            j_sg[joff + tid] = sg[tid];
        }
        __syncthreads();

        const float delta = s_delta[col];
        float o_p = 0.0f;
        #pragma unroll 4
        for (int dk = warp; dk < 128; dk += 4) {
            const float s_new = fmaf(sk[dk], delta, s_tile[dk][col]);
            s_tile[dk][col] = s_new;
            o_p = fmaf(s_new, sq[dk], o_p);
        }
        s_red[warp][col] = o_p;
        __syncthreads();
        if (warp == 0) {
            const float o_val = (s_red[0][col] + s_red[1][col]) + (s_red[2][col] + s_red[3][col]);
            out[base + dv_base + col] = __float2bfloat16_rn(o_val);
        }
        __syncthreads();
    }
    // Intentionally do NOT write `s_tile` back to DRAM! Committed steps materialize in batches via
    // `glm53_kda_commit_journal_all`, cutting KDA verify state traffic ~3.75x at 0-ULP FP32 exactness.
}

// 3c. Wave 7A-2 Single-Launch Conv1d Rollback across ALL `n_kda` layers (~1.6 MB total = ~15 us!).
// grid: (n_kda, (C + 255) / 256, 3), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_kda_conv_restore_all(
        __nv_bfloat16* const* __restrict__ q_conv_ptrs,
        __nv_bfloat16* const* __restrict__ k_conv_ptrs,
        __nv_bfloat16* const* __restrict__ v_conv_ptrs,
        const __nv_bfloat16* __restrict__ snap_q_slab,
        const __nv_bfloat16* __restrict__ snap_k_slab,
        const __nv_bfloat16* __restrict__ snap_v_slab,
        int n_kda, int C, int max_verify, int step_idx) {
    GLM53_PDL_ENTRY();
    const int layer = blockIdx.x;
    const int c = blockIdx.y * 256 + threadIdx.x;
    const int which = blockIdx.z;
    if (layer >= n_kda || c >= C) return;

    const size_t conv_elems = 3 * (size_t)C;
    const size_t conv_off = ((size_t)layer * (size_t)max_verify + (size_t)step_idx) * conv_elems;
    __nv_bfloat16* dst = (which == 0) ? q_conv_ptrs[layer] : ((which == 1) ? k_conv_ptrs[layer] : v_conv_ptrs[layer]);
    const __nv_bfloat16* src = (which == 0) ? snap_q_slab : ((which == 1) ? snap_k_slab : snap_v_slab);
    #pragma unroll
    for (size_t r = 0; r < 3; ++r) {
        const size_t elem = r * (size_t)C + (size_t)c;
        dst[elem] = src[conv_off + elem];
    }
}

// 3d. Wave 7A-2 + 7B-2 Single-Launch Deferred Journal Commit across ALL `n_kda` layers (0-ULP exact FP32!).
//     Replays committed journal entries `[j_start .. j_start + n_steps)` into `rec_ptrs[layer]` in place.
// grid: (n_kda, H_local * 4, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_kda_commit_journal_all(
        float* const* __restrict__ rec_ptrs,
        const float* __restrict__ j_sk_slab,
        const float* __restrict__ j_sg_slab,
        const float* __restrict__ j_delta_slab,
        int n_kda, int H_local, int j_cap, int j_start, int n_steps) {
    GLM53_PDL_ENTRY();
    const int layer = blockIdx.x;
    const int h = blockIdx.y >> 2;
    const int tile = blockIdx.y & 3;
    if (layer >= n_kda || h >= H_local || n_steps <= 0) return;
    const int dv_base = tile * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int col = tid & 31;

    __shared__ float s_tile[128][33];
    __shared__ float sk[128];
    __shared__ float sg[128];
    __shared__ float s_delta[32];

    float* S = rec_ptrs[layer] + (size_t)h * 16384;
    #pragma unroll 4
    for (int dk = warp; dk < 128; dk += 4) {
        s_tile[dk][col] = S[(size_t)dk * 128 + dv_base + col];
    }
    __syncthreads();

    const size_t C = (size_t)H_local * 128;
    const size_t layer_off = (size_t)layer * (size_t)j_cap * C;
    for (int j = 0; j < n_steps; ++j) {
        const size_t off = layer_off + (size_t)(j_start + j) * C + (size_t)h * 128;
        sk[tid] = j_sk_slab[off + tid];
        sg[tid] = j_sg_slab[off + tid];
        if (tid < 32) {
            s_delta[tid] = j_delta_slab[off + dv_base + tid];
        }
        __syncthreads();
        const float delta = s_delta[col];
        #pragma unroll 4
        for (int dk = warp; dk < 128; dk += 4) {
            const float s_dec = s_tile[dk][col] * sg[dk];
            s_tile[dk][col] = fmaf(sk[dk], delta, s_dec);
        }
        __syncthreads();
    }

    #pragma unroll 4
    for (int dk = warp; dk < 128; dk += 4) {
        S[(size_t)dk * 128 + dv_base + col] = s_tile[dk][col];
    }
}

// 4. Strict FP32 sigmoid-gated per-head RMSNorm (`o_norm.weight [128]` F32, `g_gate [M, H_local, 128]` BF16).
//    Matches Glm5NextTextRMSNormGated (modeling_glm5_next.py L380-392).
// grid: (H_local, M), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_kda_o_norm_sigmoid(
        __nv_bfloat16* __restrict__ o,
        const __nv_bfloat16* __restrict__ g_gate,
        const float* __restrict__ o_norm_w,
        int M, int H_local, float eps) {
    GLM53_PDL_ENTRY();
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= H_local || t >= M) return;
    const int d = threadIdx.x;
    const size_t idx = ((size_t)t * H_local + h) * 128 + d;
    const float ov = __bfloat162float(o[idx]);

    __shared__ float s_w[4];
    float w2 = glm53_warp_sum(ov * ov);
    if ((d & 31) == 0) s_w[d >> 5] = w2;
    __syncthreads();
    float tot = (d < 4) ? s_w[d] : 0.0f;
    tot = glm53_warp_sum(tot);
    if (d == 0) s_w[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    __syncthreads();
    const float inv = s_w[0];
    const float normed = ov * inv * o_norm_w[d];
    const float sig = 1.0f / (1.0f + expf(-__bfloat162float(g_gate[idx])));
    o[idx] = __float2bfloat16_rn(normed * sig);
}

// 4. Wave-B2 3-in-1 Fused KDA (`conv1d_silu_qkv` + `recurrent[_journal]` + `o_norm_sigmoid`)!
//    1 CTA per head `h` (`grid.x = H_local`), `block = 512` (`4` groups of `128` columns),
//    `65,536 B` dynamic SMEM holds `s_tile[128][128]` with 0 bank conflicts + 0 DRAM roundtrips for
//    `oq/ok/ov/out` intermediates! Exact 0-ULP bit-for-bit identical to the 3-kernel reference path.
struct __align__(16) Glm53KdaBatchSlot {
    uint64_t xq;
    uint64_t xk;
    uint64_t xv;
    uint64_t fb;
    uint64_t gb;
    uint64_t beta;
    uint64_t sq_st;
    uint64_t sk_st;
    uint64_t sv_st;
    uint64_t rec_s;
    uint64_t out;
    uint64_t snap_q;
    uint64_t snap_k;
    uint64_t snap_v;
    uint64_t j_sk;
    uint64_t j_sg;
    uint64_t j_delta;
    int32_t  m_rows;
    int32_t  use_journal;
};

__device__ __forceinline__ void glm53_kda_conv_rec_onorm_impl(
        const __nv_bfloat16* __restrict__ xq,
        const __nv_bfloat16* __restrict__ xk,
        const __nv_bfloat16* __restrict__ xv,
        const __nv_bfloat16* __restrict__ raw_f,
        const __nv_bfloat16* __restrict__ g_gate,
        const __nv_bfloat16* __restrict__ raw_beta,
        const float* __restrict__ wq,
        const float* __restrict__ wk,
        const float* __restrict__ wv,
        const float* __restrict__ A_log,
        const float* __restrict__ dt_bias,
        const float* __restrict__ o_norm_w,
        __nv_bfloat16* __restrict__ sq_st,
        __nv_bfloat16* __restrict__ sk_st,
        __nv_bfloat16* __restrict__ sv_st,
        float* __restrict__ state,
        __nv_bfloat16* __restrict__ out,
        __nv_bfloat16* __restrict__ snap_q,
        __nv_bfloat16* __restrict__ snap_k,
        __nv_bfloat16* __restrict__ snap_v,
        float* __restrict__ j_sk,
        float* __restrict__ j_sg,
        float* __restrict__ j_delta,
        const int* __restrict__ j_len_ptr,
        int M, int H_local, int h,
        float gate_lower_bound, float o_norm_eps, bool use_journal) {
    extern __shared__ float s_tile[]; // [128 * 128] = 65,536 B
    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float sg[128];
    __shared__ float sv[128];
    __shared__ float s_delta[128];
    __shared__ float s_red[4][128];
    __shared__ float s_qnorm[4];
    __shared__ float s_knorm[4];

    const int tid = (int)threadIdx.x; // 0..511
    const int w   = tid >> 7;         // 0..3 (row group of 32)
    const int col = tid & 127;        // 0..127
    const size_t C = (size_t)H_local * 128;
    const size_t c = (size_t)h * 128 + (size_t)col;

    float* S = state + (size_t)h * 16384;
    #pragma unroll 4
    for (int dk = w; dk < 128; dk += 4) {
        s_tile[(size_t)dk * 128 + col] = S[(size_t)dk * 128 + col];
    }

    const float a_exp = expf(A_log[h]);
    const float q_scale = 0.08838834764831845f; // 128^-0.5
    const int j_len = (use_journal && j_len_ptr != nullptr) ? j_len_ptr[0] : 0;

    float wq0 = 0.f, wq1 = 0.f, wq2 = 0.f, wq3 = 0.f;
    float wk0 = 0.f, wk1 = 0.f, wk2 = 0.f, wk3 = 0.f;
    float wv0 = 0.f, wv1 = 0.f, wv2 = 0.f, wv3 = 0.f;
    float qs0 = 0.f, qs1 = 0.f, qs2 = 0.f;
    float ks0 = 0.f, ks1 = 0.f, ks2 = 0.f;
    float vs0 = 0.f, vs1 = 0.f, vs2 = 0.f;
    float dt_b = 0.f, onw = 1.0f;

    if (w == 0) {
        wq0 = wq[c * 4 + 0]; wq1 = wq[c * 4 + 1]; wq2 = wq[c * 4 + 2]; wq3 = wq[c * 4 + 3];
        wk0 = wk[c * 4 + 0]; wk1 = wk[c * 4 + 1]; wk2 = wk[c * 4 + 2]; wk3 = wk[c * 4 + 3];
        wv0 = wv[c * 4 + 0]; wv1 = wv[c * 4 + 1]; wv2 = wv[c * 4 + 2]; wv3 = wv[c * 4 + 3];
        qs0 = __bfloat162float(sq_st[0 * C + c]);
        qs1 = __bfloat162float(sq_st[1 * C + c]);
        qs2 = __bfloat162float(sq_st[2 * C + c]);
        ks0 = __bfloat162float(sk_st[0 * C + c]);
        ks1 = __bfloat162float(sk_st[1 * C + c]);
        ks2 = __bfloat162float(sk_st[2 * C + c]);
        vs0 = __bfloat162float(sv_st[0 * C + c]);
        vs1 = __bfloat162float(sv_st[1 * C + c]);
        vs2 = __bfloat162float(sv_st[2 * C + c]);
        dt_b = dt_bias[c];
        onw = o_norm_w[col];
    }
    __syncthreads();

    if (use_journal) {
        for (int j = 0; j < j_len; ++j) {
            const size_t joff = (size_t)j * C + (size_t)h * 128;
            if (w == 0) {
                sk[col] = j_sk[joff + col];
                sg[col] = j_sg[joff + col];
                s_delta[col] = j_delta[joff + col];
            }
            __syncthreads();
            const float delta = s_delta[col];
            #pragma unroll 4
            for (int dk = w; dk < 128; dk += 4) {
                const float s_dec = s_tile[(size_t)dk * 128 + col] * sg[dk];
                s_tile[(size_t)dk * 128 + col] = fmaf(sk[dk], delta, s_dec);
            }
            __syncthreads();
        }
    }

    for (int t = 0; t < M; ++t) {
        const size_t base = (size_t)t * C + (size_t)h * 128;
        const size_t joff = (size_t)(j_len + t) * C + (size_t)h * 128;
        float qv_f = 0.f, kv_f = 0.f;

        if (w == 0) {
            const float q_cur = __bfloat162float(xq[base + col]);
            const float k_cur = __bfloat162float(xk[base + col]);
            const float v_cur = __bfloat162float(xv[base + col]);
            const float qy = fmaf(qs0, wq0, fmaf(qs1, wq1, fmaf(qs2, wq2, q_cur * wq3)));
            const float ky = fmaf(ks0, wk0, fmaf(ks1, wk1, fmaf(ks2, wk2, k_cur * wk3)));
            const float vy = fmaf(vs0, wv0, fmaf(vs1, wv1, fmaf(vs2, wv2, v_cur * wv3)));
            // Match separate conv1d_silu_qkv BF16 store + reload rounding bit-for-bit (`0` ULP)!
            qv_f = __bfloat162float(__float2bfloat16_rn(qy / (1.0f + expf(-qy))));
            kv_f = __bfloat162float(__float2bfloat16_rn(ky / (1.0f + expf(-ky))));
            const float vv_f = __bfloat162float(__float2bfloat16_rn(vy / (1.0f + expf(-vy))));

            qs0 = qs1; qs1 = qs2; qs2 = q_cur;
            ks0 = ks1; ks1 = ks2; ks2 = k_cur;
            vs0 = vs1; vs1 = vs2; vs2 = v_cur;
            if (t + 1 < M) {
                if (snap_q != nullptr) {
                    const size_t sc_off = (size_t)t * 3 * C + c;
                    snap_q[0 * C + sc_off] = __float2bfloat16_rn(qs0);
                    snap_q[1 * C + sc_off] = __float2bfloat16_rn(qs1);
                    snap_q[2 * C + sc_off] = __float2bfloat16_rn(qs2);
                }
                if (snap_k != nullptr) {
                    const size_t sc_off = (size_t)t * 3 * C + c;
                    snap_k[0 * C + sc_off] = __float2bfloat16_rn(ks0);
                    snap_k[1 * C + sc_off] = __float2bfloat16_rn(ks1);
                    snap_k[2 * C + sc_off] = __float2bfloat16_rn(ks2);
                }
                if (snap_v != nullptr) {
                    const size_t sc_off = (size_t)t * 3 * C + c;
                    snap_v[0 * C + sc_off] = __float2bfloat16_rn(vs0);
                    snap_v[1 * C + sc_off] = __float2bfloat16_rn(vs1);
                    snap_v[2 * C + sc_off] = __float2bfloat16_rn(vs2);
                }
            }

            const float fv = __bfloat162float(raw_f[base + col]) + dt_b;
            float g_val;
            if (gate_lower_bound < 0.0f) {
                g_val = gate_lower_bound / (1.0f + expf(-a_exp * fv));
            } else {
                const float sp = (fv > 20.0f) ? fv : log1pf(expf(fv));
                g_val = -a_exp * sp;
            }
            sg[col] = expf(g_val);
            sv[col] = vv_f;

            const float q2 = glm53_warp_sum(qv_f * qv_f);
            const float k2 = glm53_warp_sum(kv_f * kv_f);
            if ((col & 31) == 0) {
                s_qnorm[col >> 5] = q2;
                s_knorm[col >> 5] = k2;
            }
        }
        __syncthreads();

        if (w == 0) {
            // Exact XOR-butterfly order of `glm53_warp_sum` across 4 warps: (0+2) + (1+3)
            const float qt = (s_qnorm[0] + s_qnorm[2]) + (s_qnorm[1] + s_qnorm[3]);
            const float kt = (s_knorm[0] + s_knorm[2]) + (s_knorm[1] + s_knorm[3]);
            const float q_inv = rsqrtf(qt + 1e-6f) * q_scale;
            const float k_inv = rsqrtf(kt + 1e-6f);
            sq[col] = qv_f * q_inv;
            sk[col] = kv_f * k_inv;
        }
        __syncthreads();

        float vhat_p = 0.0f;
        #pragma unroll 4
        for (int dk = w; dk < 128; dk += 4) {
            const float s_dec = s_tile[(size_t)dk * 128 + col] * sg[dk];
            s_tile[(size_t)dk * 128 + col] = s_dec;
            vhat_p = fmaf(s_dec, sk[dk], vhat_p);
        }
        s_red[w][col] = vhat_p;
        __syncthreads();

        if (w == 0) {
            const float beta = 1.0f / (1.0f + expf(-__bfloat162float(raw_beta[(size_t)t * H_local + h])));
            const float v_hat = (s_red[0][col] + s_red[1][col]) + (s_red[2][col] + s_red[3][col]);
            const float d_val = beta * (sv[col] - v_hat);
            s_delta[col] = d_val;
            if (use_journal) {
                j_sk[joff + col] = sk[col];
                j_sg[joff + col] = sg[col];
                j_delta[joff + col] = d_val;
            }
        }
        __syncthreads();

        const float delta = s_delta[col];
        float o_p = 0.0f;
        #pragma unroll 4
        for (int dk = w; dk < 128; dk += 4) {
            const float s_new = fmaf(sk[dk], delta, s_tile[(size_t)dk * 128 + col]);
            s_tile[(size_t)dk * 128 + col] = s_new;
            o_p = fmaf(s_new, sq[dk], o_p);
        }
        s_red[w][col] = o_p;
        __syncthreads();

        if (w == 0) {
            const float o_val = (s_red[0][col] + s_red[1][col]) + (s_red[2][col] + s_red[3][col]);
            const float ov = __bfloat162float(__float2bfloat16_rn(o_val));
            s_red[0][col] = ov;
            const float w2 = glm53_warp_sum(ov * ov);
            if ((col & 31) == 0) s_qnorm[col >> 5] = w2;
        }
        __syncthreads();

        if (w == 0) {
            const float tot = (s_qnorm[0] + s_qnorm[2]) + (s_qnorm[1] + s_qnorm[3]);
            const float inv = rsqrtf(tot * (1.0f / 128.0f) + o_norm_eps);
            const float normed = s_red[0][col] * inv * onw;
            const float sig = 1.0f / (1.0f + expf(-__bfloat162float(g_gate[base + col])));
            out[base + col] = __float2bfloat16_rn(normed * sig);
        }
        __syncthreads();
    }

    if (w == 0) {
        sq_st[0 * C + c] = __float2bfloat16_rn(qs0);
        sq_st[1 * C + c] = __float2bfloat16_rn(qs1);
        sq_st[2 * C + c] = __float2bfloat16_rn(qs2);
        sk_st[0 * C + c] = __float2bfloat16_rn(ks0);
        sk_st[1 * C + c] = __float2bfloat16_rn(ks1);
        sk_st[2 * C + c] = __float2bfloat16_rn(ks2);
        sv_st[0 * C + c] = __float2bfloat16_rn(vs0);
        sv_st[1 * C + c] = __float2bfloat16_rn(vs1);
        sv_st[2 * C + c] = __float2bfloat16_rn(vs2);
    }
    if (!use_journal) {
        #pragma unroll 4
        for (int dk = w; dk < 128; dk += 4) {
            S[(size_t)dk * 128 + col] = s_tile[(size_t)dk * 128 + col];
        }
    }
}

extern "C" __global__ __launch_bounds__(512) void glm53_kda_conv_rec_fused(
        const __nv_bfloat16* __restrict__ xq,
        const __nv_bfloat16* __restrict__ xk,
        const __nv_bfloat16* __restrict__ xv,
        const __nv_bfloat16* __restrict__ raw_f,
        const __nv_bfloat16* __restrict__ g_gate,
        const __nv_bfloat16* __restrict__ raw_beta,
        const float* __restrict__ wq,
        const float* __restrict__ wk,
        const float* __restrict__ wv,
        const float* __restrict__ A_log,
        const float* __restrict__ dt_bias,
        const float* __restrict__ o_norm_w,
        __nv_bfloat16* __restrict__ sq_st,
        __nv_bfloat16* __restrict__ sk_st,
        __nv_bfloat16* __restrict__ sv_st,
        float* __restrict__ state,
        __nv_bfloat16* __restrict__ out,
        __nv_bfloat16* __restrict__ snap_q,
        __nv_bfloat16* __restrict__ snap_k,
        __nv_bfloat16* __restrict__ snap_v,
        float* __restrict__ j_sk,
        float* __restrict__ j_sg,
        float* __restrict__ j_delta,
        const int* __restrict__ j_len_ptr,
        int M, int H_local,
        float gate_lower_bound, float o_norm_eps, int use_journal) {
    GLM53_PDL_ENTRY();
    const int h = (int)blockIdx.x;
    if (h >= H_local) return;
    glm53_kda_conv_rec_onorm_impl(
        xq, xk, xv, raw_f, g_gate, raw_beta, wq, wk, wv, A_log, dt_bias, o_norm_w,
        sq_st, sk_st, sv_st, state, out, snap_q, snap_k, snap_v,
        j_sk, j_sg, j_delta, j_len_ptr, M, H_local, h,
        gate_lower_bound, o_norm_eps, use_journal != 0
    );
}

extern "C" __global__ __launch_bounds__(512) void glm53_kda_batch_fused(
        const Glm53KdaBatchSlot* __restrict__ slots,
        const float* __restrict__ wq,
        const float* __restrict__ wk,
        const float* __restrict__ wv,
        const float* __restrict__ A_log,
        const float* __restrict__ dt_bias,
        const float* __restrict__ o_norm_w,
        const int* __restrict__ j_len_ptr,
        int n_slots, int H_local,
        float gate_lower_bound, float o_norm_eps) {
    GLM53_PDL_ENTRY();
    const int h = (int)blockIdx.x;
    const int s = (int)blockIdx.y;
    if (h >= H_local || s >= n_slots) return;
    const Glm53KdaBatchSlot sl = slots[s];
    glm53_kda_conv_rec_onorm_impl(
        reinterpret_cast<const __nv_bfloat16*>(sl.xq),
        reinterpret_cast<const __nv_bfloat16*>(sl.xk),
        reinterpret_cast<const __nv_bfloat16*>(sl.xv),
        reinterpret_cast<const __nv_bfloat16*>(sl.fb),
        reinterpret_cast<const __nv_bfloat16*>(sl.gb),
        reinterpret_cast<const __nv_bfloat16*>(sl.beta),
        wq, wk, wv, A_log, dt_bias, o_norm_w,
        reinterpret_cast<__nv_bfloat16*>(sl.sq_st),
        reinterpret_cast<__nv_bfloat16*>(sl.sk_st),
        reinterpret_cast<__nv_bfloat16*>(sl.sv_st),
        reinterpret_cast<float*>(sl.rec_s),
        reinterpret_cast<__nv_bfloat16*>(sl.out),
        reinterpret_cast<__nv_bfloat16*>(sl.snap_q),
        reinterpret_cast<__nv_bfloat16*>(sl.snap_k),
        reinterpret_cast<__nv_bfloat16*>(sl.snap_v),
        reinterpret_cast<float*>(sl.j_sk),
        reinterpret_cast<float*>(sl.j_sg),
        reinterpret_cast<float*>(sl.j_delta),
        j_len_ptr,
        sl.m_rows, H_local, h,
        gate_lower_bound, o_norm_eps, sl.use_journal != 0
    );
}

// =============================================================================
// Wave W3: Sub-Block Shifted-Exponent Chunkwise Split-FP16 WY Tensor-Core KDA
//   - C = 64 chunk size, B_sub = 16 sub-block shifted-exponent (rel_L2 <= 1e-5)
//   - Pre-Split FP16 (x = hi + lo / 2048 -> 22-bit mantissa precision on SM121a FP16 TC!)
//   - Generic H_local (TP=1,2,4,8); on TP=8 (H_local=12), inter-chunk runs 4*12 = 48 CTAs
//     = exact 1 wave on GB10's 48 SMs!
//   - Fuses conv1d+SiLU+L2+decay in `prep` and RMSNorm*sigmoid(g) in `final`!
//   - Zero spills, 0 B stack frame, 100% PDL (`GLM53_PDL_ENTRY()`).
// =============================================================================

static constexpr float GLM53_WY_SPLIT_SCALE     = 2048.0f;
static constexpr float GLM53_WY_SPLIT_INV_SCALE = 1.0f / 2048.0f;
static constexpr uint32_t GLM53_WY_CHUNK        = 64u;

__device__ __forceinline__ void glm53_wy_split_f16(float x, __half& hi, __half& lo) {
    __half h = __float2half_rn(x);
    hi = h;
    lo = __float2half_rn((x - __half2float(h)) * GLM53_WY_SPLIT_SCALE);
}

__device__ __forceinline__ void glm53_wy_split_f16x2(float x0, float x1, __half* dst_hi, __half* dst_lo) {
    __half2 h2 = __floats2half2_rn(x0, x1);
    *reinterpret_cast<uint32_t*>(dst_hi) = *reinterpret_cast<const uint32_t*>(&h2);
    float r0 = (x0 - __low2float(h2)) * GLM53_WY_SPLIT_SCALE;
    float r1 = (x1 - __high2float(h2)) * GLM53_WY_SPLIT_SCALE;
    __half2 l2 = __floats2half2_rn(r0, r1);
    *reinterpret_cast<uint32_t*>(dst_lo) = *reinterpret_cast<const uint32_t*>(&l2);
}

__device__ __forceinline__ void glm53_wy_ldmatrix_x4(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}

__device__ __forceinline__ void glm53_wy_ldmatrix_x4_trans(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}

__device__ __forceinline__ void glm53_wy_mma_m16n8k16_f16(
        float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// W3-KDA 0A: Sliding-Window Conv1d + SiLU + L2-Norm + Log-Decay + Sigmoid(Beta)
// grid: (H_local, (M_sub + 7) / 8, 1), block: 128
extern "C" __global__ __launch_bounds__(128, 4) void glm53_kda_wy_prep(
        const __nv_bfloat16* __restrict__ q_raw_base,
        const __nv_bfloat16* __restrict__ k_raw_base,
        const __nv_bfloat16* __restrict__ v_raw_base,
        const __nv_bfloat16* __restrict__ fb_raw_sub,
        const __nv_bfloat16* __restrict__ b_raw_sub,
        const float* __restrict__ conv_q,
        const float* __restrict__ conv_k,
        const float* __restrict__ conv_v,
        const float* __restrict__ dt_bias,
        const float* __restrict__ a_log,
        const __nv_bfloat16* __restrict__ conv_hist_q,
        const __nv_bfloat16* __restrict__ conv_hist_k,
        const __nv_bfloat16* __restrict__ conv_hist_v,
        float* __restrict__ q_prep,
        float* __restrict__ k_prep,
        float* __restrict__ v_prep,
        float* __restrict__ g_log,
        float* __restrict__ rate_prep,
        uint32_t tok_off, uint32_t M_sub, uint32_t H_local, float gate_lower_bound) {
    GLM53_PDL_ENTRY();
    const uint32_t h  = blockIdx.x;
    const uint32_t r0 = blockIdx.y * 8u;
    if (r0 >= M_sub || h >= H_local) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t C    = H_local * 128u;
    const uint32_t ch   = h * 128u + tid;

    __shared__ float sm_red[2][4];
    __shared__ float sm_q_inv;
    __shared__ float sm_k_inv;

    const float4 cq = *reinterpret_cast<const float4*>(conv_q + (size_t)ch * 4u);
    const float4 ck = *reinterpret_cast<const float4*>(conv_k + (size_t)ch * 4u);
    const float4 cv = *reinterpret_cast<const float4*>(conv_v + (size_t)ch * 4u);
    const float dtb   = dt_bias[ch];
    const float exp_a = expf(a_log[h]);

    auto fetch_tap = [&](const __nv_bfloat16* raw, const __nv_bfloat16* hist, int32_t src_r) -> float {
        if (src_r >= 0) return __bfloat162float(raw[(size_t)src_r * C + ch]);
        return __bfloat162float(hist[(size_t)(3 + src_r) * C + ch]);
    };

    const int32_t g_r0 = (int32_t)(tok_off + r0);
    float hq0 = fetch_tap(q_raw_base, conv_hist_q, g_r0 - 3);
    float hq1 = fetch_tap(q_raw_base, conv_hist_q, g_r0 - 2);
    float hq2 = fetch_tap(q_raw_base, conv_hist_q, g_r0 - 1);
    float hk0 = fetch_tap(k_raw_base, conv_hist_k, g_r0 - 3);
    float hk1 = fetch_tap(k_raw_base, conv_hist_k, g_r0 - 2);
    float hk2 = fetch_tap(k_raw_base, conv_hist_k, g_r0 - 1);
    float hv0 = fetch_tap(v_raw_base, conv_hist_v, g_r0 - 3);
    float hv1 = fetch_tap(v_raw_base, conv_hist_v, g_r0 - 2);
    float hv2 = fetch_tap(v_raw_base, conv_hist_v, g_r0 - 1);

    const uint32_t r1 = (r0 + 8u < M_sub) ? (r0 + 8u) : M_sub;
    constexpr float Q_SCALE = 0.08838834764831845f; // 128^-0.5
    for (uint32_t r = r0; r < r1; ++r) {
        const size_t idx  = (size_t)r * C + ch;
        const size_t gidx = (size_t)(tok_off + r) * C + ch;
        const float rq = __bfloat162float(q_raw_base[gidx]);
        const float rk = __bfloat162float(k_raw_base[gidx]);
        const float rv = __bfloat162float(v_raw_base[gidx]);

        const float yq = fmaf(hq0, cq.x, fmaf(hq1, cq.y, fmaf(hq2, cq.z, rq * cq.w)));
        const float yk = fmaf(hk0, ck.x, fmaf(hk1, ck.y, fmaf(hk2, ck.z, rk * ck.w)));
        const float yv = fmaf(hv0, cv.x, fmaf(hv1, cv.y, fmaf(hv2, cv.z, rv * cv.w)));
        const float qv = __bfloat162float(__float2bfloat16_rn(yq / (1.0f + expf(-yq))));
        const float kv = __bfloat162float(__float2bfloat16_rn(yk / (1.0f + expf(-yk))));
        const float vv = __bfloat162float(__float2bfloat16_rn(yv / (1.0f + expf(-yv))));

        hq0 = hq1; hq1 = hq2; hq2 = rq;
        hk0 = hk1; hk1 = hk2; hk2 = rk;
        hv0 = hv1; hv1 = hv2; hv2 = rv;

        const float qsq = glm53_warp_sum(qv * qv);
        const float ksq = glm53_warp_sum(kv * kv);
        if (lane == 0u) {
            sm_red[0][warp] = qsq;
            sm_red[1][warp] = ksq;
        }
        __syncthreads();
        if (warp == 0u) {
            const float tq = glm53_warp_sum((lane < 4u) ? sm_red[0][lane] : 0.0f);
            const float tk = glm53_warp_sum((lane < 4u) ? sm_red[1][lane] : 0.0f);
            if (lane == 0u) {
                sm_q_inv = rsqrtf(tq + 1e-6f) * Q_SCALE;
                sm_k_inv = rsqrtf(tk + 1e-6f);
            }
        }
        __syncthreads();

        const float fb = __bfloat162float(fb_raw_sub[idx]) + dtb;
        float dec_log;
        if (gate_lower_bound < 0.0f) {
            dec_log = gate_lower_bound / (1.0f + expf(-exp_a * fb));
        } else {
            const float sp = (fb > 20.0f) ? fb : log1pf(expf(fb));
            dec_log = -exp_a * sp;
        }

        q_prep[idx] = qv * sm_q_inv;
        k_prep[idx] = kv * sm_k_inv;
        v_prep[idx] = vv;
        g_log[idx]  = dec_log;

        if (tid == 0u) {
            rate_prep[(size_t)r * H_local + h] =
                1.0f / (1.0f + expf(-__bfloat162float(b_raw_sub[(size_t)r * H_local + h])));
        }
    }
}

// W3-KDA 0B: Update causal conv1d history [3, C] BF16 after full M-token WY pass.
// grid: ((C + 255) / 256, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256, 4) void glm53_kda_wy_update_conv_hist(
        const __nv_bfloat16* __restrict__ q_raw,
        const __nv_bfloat16* __restrict__ k_raw,
        const __nv_bfloat16* __restrict__ v_raw,
        __nv_bfloat16* __restrict__ conv_hist_q,
        __nv_bfloat16* __restrict__ conv_hist_k,
        __nv_bfloat16* __restrict__ conv_hist_v,
        uint32_t M, uint32_t C) {
    GLM53_PDL_ENTRY();
    const uint32_t ch = blockIdx.x * 256u + threadIdx.x;
    if (ch >= C) return;

    auto get_last = [&](const __nv_bfloat16* raw, const __nv_bfloat16* hist, int32_t src_r) -> __nv_bfloat16 {
        return (src_r >= 0) ? raw[(size_t)src_r * C + ch] : hist[(size_t)(3 + src_r) * C + ch];
    };

    const __nv_bfloat16 nq0 = get_last(q_raw, conv_hist_q, (int32_t)M - 3);
    const __nv_bfloat16 nq1 = get_last(q_raw, conv_hist_q, (int32_t)M - 2);
    const __nv_bfloat16 nq2 = get_last(q_raw, conv_hist_q, (int32_t)M - 1);
    const __nv_bfloat16 nk0 = get_last(k_raw, conv_hist_k, (int32_t)M - 3);
    const __nv_bfloat16 nk1 = get_last(k_raw, conv_hist_k, (int32_t)M - 2);
    const __nv_bfloat16 nk2 = get_last(k_raw, conv_hist_k, (int32_t)M - 1);
    const __nv_bfloat16 nv0 = get_last(v_raw, conv_hist_v, (int32_t)M - 3);
    const __nv_bfloat16 nv1 = get_last(v_raw, conv_hist_v, (int32_t)M - 2);
    const __nv_bfloat16 nv2 = get_last(v_raw, conv_hist_v, (int32_t)M - 1);

    conv_hist_q[(size_t)0u * C + ch] = nq0;
    conv_hist_q[(size_t)1u * C + ch] = nq1;
    conv_hist_q[(size_t)2u * C + ch] = nq2;
    conv_hist_k[(size_t)0u * C + ch] = nk0;
    conv_hist_k[(size_t)1u * C + ch] = nk1;
    conv_hist_k[(size_t)2u * C + ch] = nk2;
    conv_hist_v[(size_t)0u * C + ch] = nv0;
    conv_hist_v[(size_t)1u * C + ch] = nv1;
    conv_hist_v[(size_t)2u * C + ch] = nv2;
}

// W3-KDA 1: 100% Parallel Intra-Chunk Sub-Block Shifted-Exponent WY Factorization (93,440 B dynamic SMEM)
struct alignas(128) Glm53WyIntraSmem {
    union {
        float G[64][132];
        struct {
            __half B_hi[64][128];
            __half B_lo[64][128];
        } b;
    } g;
    union {
        float A[64][68];
        struct {
            __half T_hi[64][64];
            __half T_lo[64][64];
        } th;
    } a;
    float T[64][68];
    union {
        struct {
            float f0[16][128];
            float f1[16][128];
            float f2[16][128];
        } f;
        struct {
            __half kr_hi[16][128];
            __half kr_lo[16][128];
            __half kc_hi[16][128];
            __half kc_lo[16][128];
            __half qr_hi[16][128];
            __half qr_lo[16][128];
        } h;
    } buf;
    float rate[64];
};
static_assert(sizeof(Glm53WyIntraSmem) <= 98304u, "Glm53WyIntraSmem must fit inside 99 KB opt-in SMEM");

// grid: (num_chunks, H_local, 1), block: 256, dynamic_smem: sizeof(Glm53WyIntraSmem) = 93440
extern "C" __global__ __launch_bounds__(256, 1) void glm53_kda_wy_intra(
        const float* __restrict__ q_prep,
        const float* __restrict__ k_prep,
        const float* __restrict__ v_prep,
        const float* __restrict__ g_log,
        const float* __restrict__ rate_prep,
        float* __restrict__ w_buf,
        float* __restrict__ u_buf,
        float* __restrict__ p_buf,
        float* __restrict__ k_dec,
        float* __restrict__ q_dec,
        float* __restrict__ exp_g63,
        uint32_t M_sub, uint32_t num_chunks, uint32_t H_local) {
    GLM53_PDL_ENTRY();
    const uint32_t c = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (c >= num_chunks || h >= H_local) return;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    Glm53WyIntraSmem& sm = *reinterpret_cast<Glm53WyIntraSmem*>(smem_raw);

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t g     = lane >> 2u;
    const uint32_t t     = lane & 3u;
    const uint32_t lm_id = lane >> 3u;
    const uint32_t lm_r  = lane & 7u;

    const uint32_t C      = H_local * 128u;
    const uint32_t r0     = c * GLM53_WY_CHUNK;
    const uint32_t Lc     = (r0 + GLM53_WY_CHUNK <= M_sub) ? GLM53_WY_CHUNK : (M_sub - r0);
    const uint32_t h_off  = h * 128u;
    const uint64_t ch_idx = (uint64_t)c * H_local + h;

    float* p_dst  = p_buf   + ch_idx * 4096ull;
    float* w_dst  = w_buf   + ch_idx * 8192ull;
    float* u_dst  = u_buf   + ch_idx * 8192ull;
    float* kd_dst = k_dec   + ch_idx * 8192ull;
    float* qd_dst = q_dec   + ch_idx * 8192ull;
    float* eg_dst = exp_g63 + ch_idx * 128ull;

    if (tid < 64u) {
        sm.rate[tid] = (tid < Lc) ? rate_prep[(size_t)(r0 + tid) * H_local + h] : 0.0f;
    }
    if (tid < 128u) {
        float acc = 0.0f;
        for (uint32_t r = 0u; r < 64u; ++r) {
            const float gl = (r < Lc) ? g_log[(size_t)(r0 + r) * C + h_off + tid] : 0.0f;
            acc += gl;
            sm.g.G[r][tid] = acc;
        }
        eg_dst[tid] = __expf(acc);
    }
    for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
        sm.a.A[idx >> 6u][idx & 63u] = 0.0f;
        p_dst[idx] = 0.0f;
    }
    __syncthreads();
    for (uint32_t idx = tid; idx < 8192u; idx += 256u) {
        const uint32_t r = idx >> 7u;
        const uint32_t i = idx & 127u;
        if (r < Lc) {
            const size_t gi = (size_t)(r0 + r) * C + h_off + i;
            const float gr = sm.g.G[r][i];
            const float g_last = sm.g.G[63u][i];
            qd_dst[idx] = q_prep[gi] * __expf(gr);
            kd_dst[idx] = k_prep[gi] * __expf(g_last - gr);
        } else {
            qd_dst[idx] = 0.0f;
            kd_dst[idx] = 0.0f;
        }
    }

    // 2A. 4 diagonal 16x16 sub-blocks
    for (uint32_t b = 0u; b < 4u; ++b) {
        const uint32_t bi = b * 16u;
        if (bi >= Lc) break;
        for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
            const uint32_t r = idx >> 7u;
            const uint32_t i = idx & 127u;
            const uint32_t gr = bi + r;
            if (gr < Lc) {
                const size_t gi = (size_t)(r0 + gr) * C + h_off + i;
                sm.buf.f.f0[r][i] = k_prep[gi];
                sm.buf.f.f2[r][i] = q_prep[gi];
            } else {
                sm.buf.f.f0[r][i] = 0.0f;
                sm.buf.f.f2[r][i] = 0.0f;
            }
        }
        __syncthreads();

        const uint32_t tr    = tid >> 4u;
        const uint32_t hl    = tid & 15u;
        const uint32_t d0    = hl << 3u;
        const uint32_t rr    = bi + tr;
        const uint32_t hmask = (tr & 1u) ? 0xFFFF0000u : 0x0000FFFFu;
        if (rr < Lc) {
            const float4 g4a = *reinterpret_cast<const float4*>(&sm.g.G[rr][d0]);
            const float4 g4b = *reinterpret_cast<const float4*>(&sm.g.G[rr][d0 + 4u]);
            const float4 k4a = *reinterpret_cast<const float4*>(&sm.buf.f.f0[tr][d0]);
            const float4 k4b = *reinterpret_cast<const float4*>(&sm.buf.f.f0[tr][d0 + 4u]);
            const float4 q4a = *reinterpret_cast<const float4*>(&sm.buf.f.f2[tr][d0]);
            const float4 q4b = *reinterpret_cast<const float4*>(&sm.buf.f.f2[tr][d0 + 4u]);
            const float gr[8] = {g4a.x, g4a.y, g4a.z, g4a.w, g4b.x, g4b.y, g4b.z, g4b.w};
            const float kr[8] = {k4a.x, k4a.y, k4a.z, k4a.w, k4b.x, k4b.y, k4b.z, k4b.w};
            const float qr[8] = {q4a.x, q4a.y, q4a.z, q4a.w, q4b.x, q4b.y, q4b.z, q4b.w};
            const float rate_r = sm.rate[rr];

            for (uint32_t sr = 0u; sr <= tr; ++sr) {
                const uint32_t cc = bi + sr;
                const float4 gc4a = *reinterpret_cast<const float4*>(&sm.g.G[cc][d0]);
                const float4 gc4b = *reinterpret_cast<const float4*>(&sm.g.G[cc][d0 + 4u]);
                const float4 kc4a = *reinterpret_cast<const float4*>(&sm.buf.f.f0[sr][d0]);
                const float4 kc4b = *reinterpret_cast<const float4*>(&sm.buf.f.f0[sr][d0 + 4u]);
                const float gc[8] = {gc4a.x, gc4a.y, gc4a.z, gc4a.w, gc4b.x, gc4b.y, gc4b.z, gc4b.w};
                const float kc[8] = {kc4a.x, kc4a.y, kc4a.z, kc4a.w, kc4b.x, kc4b.y, kc4b.z, kc4b.w};
                float d_kk = 0.0f, d_qk = 0.0f;
                #pragma unroll
                for (uint32_t z = 0u; z < 8u; ++z) {
                    const float ks = kc[z] * __expf(gr[z] - gc[z]);
                    if (tr > sr) d_kk = fmaf(kr[z], ks, d_kk);
                    d_qk = fmaf(qr[z], ks, d_qk);
                }
                #pragma unroll
                for (uint32_t off = 8u; off > 0u; off >>= 1u) {
                    d_qk += __shfl_xor_sync(hmask, d_qk, off);
                    if (tr > sr) d_kk += __shfl_xor_sync(hmask, d_kk, off);
                }
                if (hl == 0u) {
                    p_dst[rr * 64u + cc] = d_qk;
                    if (tr > sr) sm.a.A[rr][cc] = rate_r * d_kk;
                }
            }
        }
        __syncthreads();
    }

    // 2B. 6 strictly lower off-diagonal 16x16 sub-blocks via Pre-Split FP16 TC
    //     Flash-GDN2 (arXiv:2612.14177) midpoint-anchored decay:
    //     anc = 0.5 * (G[bi][i] + G[bj+15][i]) satisfies G[gr_r] <= G[bi] <= anc <= G[bj+15] <= G[gr_c],
    //     guaranteeing both exponents <= 0 (zero overflow) while doubling FP16 dynamic range on wide blocks!
    for (uint32_t bi = 16u; bi < 64u; bi += 16u) {
        if (bi >= Lc) break;
        for (uint32_t bj = 0u; bj < bi; bj += 16u) {
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t r       = idx >> 7u;
                const uint32_t i       = idx & 127u;
                const uint32_t seg     = i >> 3u;
                const uint32_t swz_col = ((seg ^ (r & 7u)) << 3u) | (i & 7u);
                const float anc        = 0.5f * (sm.g.G[bi][i] + sm.g.G[bj + 15u][i]);
                const uint32_t gr_r    = bi + r;
                float vk = 0.0f, vq = 0.0f;
                if (gr_r < Lc) {
                    const size_t gi = (size_t)(r0 + gr_r) * C + h_off + i;
                    const float ex_r = __expf(fminf(0.0f, sm.g.G[gr_r][i] - anc));
                    vk = k_prep[gi] * ex_r;
                    vq = q_prep[gi] * ex_r;
                }
                glm53_wy_split_f16(vk, sm.buf.h.kr_hi[r][swz_col], sm.buf.h.kr_lo[r][swz_col]);
                glm53_wy_split_f16(vq, sm.buf.h.qr_hi[r][swz_col], sm.buf.h.qr_lo[r][swz_col]);

                const uint32_t gr_c    = bj + r;
                const float vc = (gr_c < Lc)
                    ? (k_prep[(size_t)(r0 + gr_c) * C + h_off + i] * __expf(fminf(0.0f, anc - sm.g.G[gr_c][i])))
                    : 0.0f;
                glm53_wy_split_f16(vc, sm.buf.h.kc_hi[r][swz_col], sm.buf.h.kc_lo[r][swz_col]);
            }
            __syncthreads();

            const uint32_t is_p  = warp >> 2u;
            const uint32_t khalf = (warp >> 1u) & 1u;
            const uint32_t n0    = (warp & 1u) * 8u;
            const __half (*r_hi)[128] = is_p ? sm.buf.h.qr_hi : sm.buf.h.kr_hi;
            const __half (*r_lo)[128] = is_p ? sm.buf.h.qr_lo : sm.buf.h.kr_lo;

            float d_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t ar = (lm_id & 1u) * 8u + lm_r;
            const uint32_t br = n0 + lm_r;
            const uint32_t k_base = khalf * 4u;
            #pragma unroll
            for (uint32_t kk = 0u; kk < 4u; ++kk) {
                const uint32_t s_lo  = (k_base + kk) * 2u;
                const uint32_t a_seg = s_lo + (lm_id >> 1u);
                const uint32_t b_seg = s_lo + (lm_id & 1u);
                uint32_t ahi[4], alo[4], bhi[4], blo[4];
                glm53_wy_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &r_hi[ar][(a_seg ^ (ar & 7u)) << 3u]);
                glm53_wy_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &r_lo[ar][(a_seg ^ (ar & 7u)) << 3u]);
                glm53_wy_ldmatrix_x4(bhi[0], bhi[1], bhi[2], bhi[3], &sm.buf.h.kc_hi[br][(b_seg ^ (br & 7u)) << 3u]);
                glm53_wy_ldmatrix_x4(blo[0], blo[1], blo[2], blo[3], &sm.buf.h.kc_lo[br][(b_seg ^ (br & 7u)) << 3u]);
                uint32_t bhi2[2] = {bhi[0], bhi[1]};
                uint32_t blo2[2] = {blo[0], blo[1]};
                glm53_wy_mma_m16n8k16_f16(d_hi, ahi, bhi2);
                glm53_wy_mma_m16n8k16_f16(d_lo, ahi, blo2);
                glm53_wy_mma_m16n8k16_f16(d_lo, alo, bhi2);
            }
            const uint32_t slot_base = (is_p * 2u + khalf) * 16u;
            sm.T[slot_base + g][n0 + 2u * t]           = fmaf(d_lo[0], GLM53_WY_SPLIT_INV_SCALE, d_hi[0]);
            sm.T[slot_base + g][n0 + 2u * t + 1u]      = fmaf(d_lo[1], GLM53_WY_SPLIT_INV_SCALE, d_hi[1]);
            sm.T[slot_base + g + 8u][n0 + 2u * t]      = fmaf(d_lo[2], GLM53_WY_SPLIT_INV_SCALE, d_hi[2]);
            sm.T[slot_base + g + 8u][n0 + 2u * t + 1u] = fmaf(d_lo[3], GLM53_WY_SPLIT_INV_SCALE, d_hi[3]);
            __syncthreads();

            const uint32_t rr = tid >> 4u;
            const uint32_t cc = tid & 15u;
            const float a_val = sm.T[rr][cc] + sm.T[16u + rr][cc];
            const float p_val = sm.T[32u + rr][cc] + sm.T[48u + rr][cc];
            sm.a.A[bi + rr][bj + cc] = sm.rate[bi + rr] * a_val;
            p_dst[(bi + rr) * 64u + bj + cc] = p_val;
            __syncthreads();
        }
    }

    // 3. Exact 4x4 block-triangular solve T = (I + A)^{-1} in SMEM FP32
    for (uint32_t idx = tid; idx < 4096u; idx += 256u) sm.T[idx >> 6u][idx & 63u] = 0.0f;
    __syncthreads();
    if (tid < 64u) {
        const uint32_t blk  = tid >> 4u;
        const uint32_t col  = tid & 15u;
        const uint32_t base = blk * 16u;
        sm.T[base + col][base + col] = 1.0f;
        for (uint32_t row = col + 1u; row < 16u; ++row) {
            float s = 0.0f;
            for (uint32_t m = col; m < row; ++m) {
                s = fmaf(sm.a.A[base + row][base + m], sm.T[base + m][base + col], s);
            }
            sm.T[base + row][base + col] = -s;
        }
    }
    __syncthreads();

    {
        const uint32_t rr = tid >> 4u;
        const uint32_t cc = tid & 15u;

        float m10 = 0.0f, m21 = 0.0f, m32 = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            m10 = fmaf(sm.a.A[16u + rr][k],       sm.T[k][cc],             m10);
            m21 = fmaf(sm.a.A[32u + rr][16u + k], sm.T[16u + k][16u + cc], m21);
            m32 = fmaf(sm.a.A[48u + rr][32u + k], sm.T[32u + k][32u + cc], m32);
        }
        sm.buf.f.f0[rr][cc] = -m10;
        sm.buf.f.f1[rr][cc] = -m21;
        sm.buf.f.f2[rr][cc] = -m32;
        __syncthreads();

        float t10 = 0.0f, t21 = 0.0f, t32 = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            t10 = fmaf(sm.T[16u + rr][16u + k], sm.buf.f.f0[k][cc], t10);
            t21 = fmaf(sm.T[32u + rr][32u + k], sm.buf.f.f1[k][cc], t21);
            t32 = fmaf(sm.T[48u + rr][48u + k], sm.buf.f.f2[k][cc], t32);
        }
        sm.T[16u + rr][cc]       = t10;
        sm.T[32u + rr][16u + cc] = t21;
        sm.T[48u + rr][32u + cc] = t32;
        __syncthreads();

        float m20 = 0.0f, m31 = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            m20 = fmaf(sm.a.A[32u + rr][k],       sm.T[k][cc],             m20);
            m20 = fmaf(sm.a.A[32u + rr][16u + k], sm.T[16u + k][cc],       m20);
            m31 = fmaf(sm.a.A[48u + rr][16u + k], sm.T[16u + k][16u + cc], m31);
            m31 = fmaf(sm.a.A[48u + rr][32u + k], sm.T[32u + k][16u + cc], m31);
        }
        sm.buf.f.f0[rr][cc] = -m20;
        sm.buf.f.f1[rr][cc] = -m31;
        __syncthreads();

        float t20 = 0.0f, t31 = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            t20 = fmaf(sm.T[32u + rr][32u + k], sm.buf.f.f0[k][cc], t20);
            t31 = fmaf(sm.T[48u + rr][48u + k], sm.buf.f.f1[k][cc], t31);
        }
        sm.T[32u + rr][cc]       = t20;
        sm.T[48u + rr][16u + cc] = t31;
        __syncthreads();

        float m30 = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            m30 = fmaf(sm.a.A[48u + rr][k],       sm.T[k][cc],       m30);
            m30 = fmaf(sm.a.A[48u + rr][16u + k], sm.T[16u + k][cc], m30);
            m30 = fmaf(sm.a.A[48u + rr][32u + k], sm.T[32u + k][cc], m30);
        }
        sm.buf.f.f0[rr][cc] = -m30;
        __syncthreads();

        float t30 = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            t30 = fmaf(sm.T[48u + rr][48u + k], sm.buf.f.f0[k][cc], t30);
        }
        sm.T[48u + rr][cc] = t30;
    }
    __syncthreads();

    // 4. Pre-split T into sm.a.th and B_k = rate * K * exp(G) into sm.g.b
    for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
        const uint32_t r = idx >> 6u;
        const uint32_t c_ = idx & 63u;
        const uint32_t seg = c_ >> 3u;
        const uint32_t swz = ((seg ^ (r & 3u)) << 3u) | (c_ & 7u);
        glm53_wy_split_f16(sm.T[r][c_], sm.a.th.T_hi[r][swz], sm.a.th.T_lo[r][swz]);
    }
    float bk_reg[32];
    #pragma unroll
    for (uint32_t z = 0u; z < 32u; ++z) {
        const uint32_t idx = tid + z * 256u;
        const uint32_t r = idx >> 7u;
        const uint32_t i = idx & 127u;
        bk_reg[z] = (r < Lc)
            ? (sm.rate[r] * k_prep[(size_t)(r0 + r) * C + h_off + i] * __expf(sm.g.G[r][i]))
            : 0.0f;
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t z = 0u; z < 32u; ++z) {
        const uint32_t idx = tid + z * 256u;
        const uint32_t r = idx >> 7u;
        const uint32_t i = idx & 127u;
        const uint32_t seg = i >> 3u;
        const uint32_t swz = ((seg ^ (r & 7u)) << 3u) | (i & 7u);
        glm53_wy_split_f16(bk_reg[z], sm.g.b.B_hi[r][swz], sm.g.b.B_lo[r][swz]);
    }
    __syncthreads();

    const uint32_t wy = warp >> 1u;
    const uint32_t wx = warp & 1u;
    const uint32_t m0 = wy * 16u;
    const uint32_t n0 = wx * 64u;
    const uint32_t a_lm_r = m0 + (lm_id & 1u) * 8u + lm_r;
    const uint32_t b_lm_r = (lm_id & 1u) * 8u + lm_r;
    const uint32_t b_lm_s = (lm_id >> 1u);

    // 4A. W = T @ B_k via 2-pass Split-FP16 TC
    {
        float acc[8][4];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

        #pragma unroll
        for (uint32_t kk = 0u; kk < 4u; ++kk) {
            const uint32_t a_seg = kk * 2u + (lm_id >> 1u);
            uint32_t ahi[4], alo[4];
            glm53_wy_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.a.th.T_hi[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
            glm53_wy_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &sm.a.th.T_lo[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
            const uint32_t br = kk * 16u + b_lm_r;
            #pragma unroll
            for (uint32_t dp = 0u; dp < 4u; ++dp) {
                const uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
                uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
                glm53_wy_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.g.b.B_hi[br][(b_seg ^ (br & 7u)) << 3u]);
                glm53_wy_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.g.b.B_lo[br][(b_seg ^ (br & 7u)) << 3u]);
                glm53_wy_mma_m16n8k16_f16(acc[2u * dp],      ahi, blo0);
                glm53_wy_mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, blo1);
                glm53_wy_mma_m16n8k16_f16(acc[2u * dp],      alo, bhi0);
                glm53_wy_mma_m16n8k16_f16(acc[2u * dp + 1u], alo, bhi1);
            }
        }
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[ni][0] *= GLM53_WY_SPLIT_INV_SCALE; acc[ni][1] *= GLM53_WY_SPLIT_INV_SCALE;
            acc[ni][2] *= GLM53_WY_SPLIT_INV_SCALE; acc[ni][3] *= GLM53_WY_SPLIT_INV_SCALE;
        }
        #pragma unroll
        for (uint32_t kk = 0u; kk < 4u; ++kk) {
            const uint32_t a_seg = kk * 2u + (lm_id >> 1u);
            uint32_t ahi[4];
            glm53_wy_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.a.th.T_hi[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
            const uint32_t br = kk * 16u + b_lm_r;
            #pragma unroll
            for (uint32_t dp = 0u; dp < 4u; ++dp) {
                const uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
                uint32_t bhi0[2], bhi1[2];
                glm53_wy_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.g.b.B_hi[br][(b_seg ^ (br & 7u)) << 3u]);
                glm53_wy_mma_m16n8k16_f16(acc[2u * dp],      ahi, bhi0);
                glm53_wy_mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, bhi1);
            }
        }
        #pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ++ni) {
            const uint32_t col = n0 + ni * 8u + 2u * t;
            w_dst[(m0 + g) * 128u + col]           = acc[ni][0];
            w_dst[(m0 + g) * 128u + col + 1u]      = acc[ni][1];
            w_dst[(m0 + g + 8u) * 128u + col]      = acc[ni][2];
            w_dst[(m0 + g + 8u) * 128u + col + 1u] = acc[ni][3];
        }
    }
    __syncthreads();

    // 4B. U = T @ (rate * V) via 2-pass Split-FP16 TC
    for (uint32_t idx = tid; idx < 8192u; idx += 256u) {
        const uint32_t r = idx >> 7u;
        const uint32_t i = idx & 127u;
        const uint32_t seg = i >> 3u;
        const uint32_t swz = ((seg ^ (r & 7u)) << 3u) | (i & 7u);
        const float bv = (r < Lc) ? (sm.rate[r] * v_prep[(size_t)(r0 + r) * C + h_off + i]) : 0.0f;
        glm53_wy_split_f16(bv, sm.g.b.B_hi[r][swz], sm.g.b.B_lo[r][swz]);
    }
    __syncthreads();

    {
        float acc[8][4];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

        #pragma unroll
        for (uint32_t kk = 0u; kk < 4u; ++kk) {
            const uint32_t a_seg = kk * 2u + (lm_id >> 1u);
            uint32_t ahi[4], alo[4];
            glm53_wy_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.a.th.T_hi[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
            glm53_wy_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &sm.a.th.T_lo[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
            const uint32_t br = kk * 16u + b_lm_r;
            #pragma unroll
            for (uint32_t dp = 0u; dp < 4u; ++dp) {
                const uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
                uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
                glm53_wy_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.g.b.B_hi[br][(b_seg ^ (br & 7u)) << 3u]);
                glm53_wy_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.g.b.B_lo[br][(b_seg ^ (br & 7u)) << 3u]);
                glm53_wy_mma_m16n8k16_f16(acc[2u * dp],      ahi, blo0);
                glm53_wy_mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, blo1);
                glm53_wy_mma_m16n8k16_f16(acc[2u * dp],      alo, bhi0);
                glm53_wy_mma_m16n8k16_f16(acc[2u * dp + 1u], alo, bhi1);
            }
        }
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[ni][0] *= GLM53_WY_SPLIT_INV_SCALE; acc[ni][1] *= GLM53_WY_SPLIT_INV_SCALE;
            acc[ni][2] *= GLM53_WY_SPLIT_INV_SCALE; acc[ni][3] *= GLM53_WY_SPLIT_INV_SCALE;
        }
        #pragma unroll
        for (uint32_t kk = 0u; kk < 4u; ++kk) {
            const uint32_t a_seg = kk * 2u + (lm_id >> 1u);
            uint32_t ahi[4];
            glm53_wy_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.a.th.T_hi[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
            const uint32_t br = kk * 16u + b_lm_r;
            #pragma unroll
            for (uint32_t dp = 0u; dp < 4u; ++dp) {
                const uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
                uint32_t bhi0[2], bhi1[2];
                glm53_wy_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.g.b.B_hi[br][(b_seg ^ (br & 7u)) << 3u]);
                glm53_wy_mma_m16n8k16_f16(acc[2u * dp],      ahi, bhi0);
                glm53_wy_mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, bhi1);
            }
        }
        #pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ++ni) {
            const uint32_t col = n0 + ni * 8u + 2u * t;
            u_dst[(m0 + g) * 128u + col]           = acc[ni][0];
            u_dst[(m0 + g) * 128u + col + 1u]      = acc[ni][1];
            u_dst[(m0 + g + 8u) * 128u + col]      = acc[ni][2];
            u_dst[(m0 + g + 8u) * 128u + col + 1u] = acc[ni][3];
        }
    }
}

// W3-KDA 2: 4-Way V-Sliced Inter-Chunk State Update (48 CTAs on TP=8 = exact 1 wave on GB10!)
// SMEM = 49,664 B (48.5 KiB -> 2 CTAs/SM in 99 KiB opt-in SMEM)
struct alignas(128) Glm53WyInterSmem {
    __half S_hi[128][32];
    __half S_lo[128][32];
    union {
        struct {
            __half X_hi[64][128];
            __half X_lo[64][128];
        } x;
        struct {
            __half K_hi[32][128];
            __half K_lo[32][128];
            __half D_hi[32][32];
            __half D_lo[32][32];
        } kd;
    } u;
    float eg[128];
};
static_assert(sizeof(Glm53WyInterSmem) <= 50176u, "Glm53WyInterSmem must fit 2 CTAs/SM");

// grid: (4, H_local, 1), block: 128, dynamic_smem: sizeof(Glm53WyInterSmem) = 49664
extern "C" __global__ __launch_bounds__(128, 2) void glm53_kda_wy_inter(
        const float* __restrict__ w_buf,
        float* __restrict__ u_buf,
        const float* __restrict__ k_dec,
        const float* __restrict__ q_dec,
        const float* __restrict__ exp_g63,
        float* __restrict__ kda_state,
        float* __restrict__ y_tmp,
        uint32_t M_sub, uint32_t num_chunks, uint32_t H_local) {
    GLM53_PDL_ENTRY();
    const uint32_t vs = blockIdx.x;
    const uint32_t h  = blockIdx.y;
    if (vs >= 4u || h >= H_local) return;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    Glm53WyInterSmem& sm = *reinterpret_cast<Glm53WyInterSmem*>(smem_raw);

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t g     = lane >> 2u;
    const uint32_t t     = lane & 3u;
    const uint32_t lm_id = lane >> 3u;
    const uint32_t lm_r  = lane & 7u;

    const uint32_t C     = H_local * 128u;
    const uint32_t v0    = vs * 32u;
    const uint32_t h_off = h * 128u;
    float* st_gmem = kda_state + (size_t)h * 16384u;

    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t idx = tid + i * 128u;
        const uint32_t r   = idx >> 3u;
        const uint32_t f4  = idx & 7u;
        const uint32_t seg = f4 >> 1u;
        const uint32_t sub = (f4 & 1u) * 4u;
        const uint32_t swz = ((seg ^ (r & 3u)) << 3u) + sub;
        const float4 v = *reinterpret_cast<const float4*>(st_gmem + (size_t)r * 128u + v0 + f4 * 4u);
        glm53_wy_split_f16x2(v.x, v.y, &sm.S_hi[r][swz + 0u], &sm.S_lo[r][swz + 0u]);
        glm53_wy_split_f16x2(v.z, v.w, &sm.S_hi[r][swz + 2u], &sm.S_lo[r][swz + 2u]);
    }
    __syncthreads();

    const uint32_t m0     = warp * 16u;
    const uint32_t a_lm_r = m0 + (lm_id & 1u) * 8u + lm_r;
    const uint32_t b_lm_r = (lm_id & 1u) * 8u + lm_r;
    const uint32_t b_lm_s = (lm_id >> 1u);

    auto load_x_split = [&](const float* src) {
        for (uint32_t i = tid; i < 2048u; i += 128u) {
            const uint32_t r   = i >> 5u;
            const uint32_t f4  = i & 31u;
            const uint32_t seg = f4 >> 1u;
            const uint32_t sub = (f4 & 1u) * 4u;
            const uint32_t swz = ((seg ^ (r & 7u)) << 3u) + sub;
            const float4 v = reinterpret_cast<const float4*>(src)[i];
            glm53_wy_split_f16x2(v.x, v.y, &sm.u.x.X_hi[r][swz + 0u], &sm.u.x.X_lo[r][swz + 0u]);
            glm53_wy_split_f16x2(v.z, v.w, &sm.u.x.X_hi[r][swz + 2u], &sm.u.x.X_lo[r][swz + 2u]);
        }
    };

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint64_t ch_idx = (uint64_t)c * H_local + h;
        const float* w_src  = w_buf   + ch_idx * 8192ull;
        float*       u_io   = u_buf   + ch_idx * 8192ull;
        const float* kd_src = k_dec   + ch_idx * 8192ull;
        const float* qd_src = q_dec   + ch_idx * 8192ull;
        const float* eg_src = exp_g63 + ch_idx * 128ull;
        const uint32_t r0 = c * GLM53_WY_CHUNK;
        const uint32_t Lc = (r0 + GLM53_WY_CHUNK <= M_sub) ? GLM53_WY_CHUNK : (M_sub - r0);

        // 2A. Delta[:, v0..v0+31] = U[:, v0..v0+31] - W @ S[:, v0..v0+31]
        load_x_split(w_src);
        sm.eg[tid] = eg_src[tid];
        __syncthreads();

        {
            float acc_hi[4][4], acc_lo[4][4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                acc_hi[ni][0] = acc_hi[ni][1] = acc_hi[ni][2] = acc_hi[ni][3] = 0.0f;
                acc_lo[ni][0] = acc_lo[ni][1] = acc_lo[ni][2] = acc_lo[ni][3] = 0.0f;
            }
            #pragma unroll
            for (uint32_t kk = 0u; kk < 8u; ++kk) {
                const uint32_t a_seg = kk * 2u + (lm_id >> 1u);
                uint32_t ahi[4], alo[4];
                glm53_wy_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.u.x.X_hi[a_lm_r][(a_seg ^ (a_lm_r & 7u)) << 3u]);
                glm53_wy_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &sm.u.x.X_lo[a_lm_r][(a_seg ^ (a_lm_r & 7u)) << 3u]);
                const uint32_t sr = kk * 16u + b_lm_r;
                #pragma unroll
                for (uint32_t dp = 0u; dp < 2u; ++dp) {
                    const uint32_t s_seg = dp * 2u + b_lm_s;
                    uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
                    glm53_wy_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.S_hi[sr][(s_seg ^ (sr & 3u)) << 3u]);
                    glm53_wy_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.S_lo[sr][(s_seg ^ (sr & 3u)) << 3u]);
                    glm53_wy_mma_m16n8k16_f16(acc_hi[2u * dp],      ahi, bhi0);
                    glm53_wy_mma_m16n8k16_f16(acc_hi[2u * dp + 1u], ahi, bhi1);
                    glm53_wy_mma_m16n8k16_f16(acc_lo[2u * dp],      ahi, blo0);
                    glm53_wy_mma_m16n8k16_f16(acc_lo[2u * dp + 1u], ahi, blo1);
                    glm53_wy_mma_m16n8k16_f16(acc_lo[2u * dp],      alo, bhi0);
                    glm53_wy_mma_m16n8k16_f16(acc_lo[2u * dp + 1u], alo, bhi1);
                }
            }
            #pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                const uint32_t col = v0 + ni * 8u + 2u * t;
                const uint32_t o0  = (m0 + g) * 128u + col;
                const uint32_t o1  = (m0 + g + 8u) * 128u + col;
                u_io[o0]      -= fmaf(acc_lo[ni][0], GLM53_WY_SPLIT_INV_SCALE, acc_hi[ni][0]);
                u_io[o0 + 1u] -= fmaf(acc_lo[ni][1], GLM53_WY_SPLIT_INV_SCALE, acc_hi[ni][1]);
                u_io[o1]      -= fmaf(acc_lo[ni][2], GLM53_WY_SPLIT_INV_SCALE, acc_hi[ni][2]);
                u_io[o1 + 1u] -= fmaf(acc_lo[ni][3], GLM53_WY_SPLIT_INV_SCALE, acc_hi[ni][3]);
            }
        }
        __syncthreads();

        // 2B. Y_inter[:, v0..v0+31] = Q_dec @ S[:, v0..v0+31]
        load_x_split(qd_src);
        __syncthreads();

        {
            float acc_hi[4][4], acc_lo[4][4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                acc_hi[ni][0] = acc_hi[ni][1] = acc_hi[ni][2] = acc_hi[ni][3] = 0.0f;
                acc_lo[ni][0] = acc_lo[ni][1] = acc_lo[ni][2] = acc_lo[ni][3] = 0.0f;
            }
            #pragma unroll
            for (uint32_t kk = 0u; kk < 8u; ++kk) {
                const uint32_t a_seg = kk * 2u + (lm_id >> 1u);
                uint32_t ahi[4], alo[4];
                glm53_wy_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.u.x.X_hi[a_lm_r][(a_seg ^ (a_lm_r & 7u)) << 3u]);
                glm53_wy_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &sm.u.x.X_lo[a_lm_r][(a_seg ^ (a_lm_r & 7u)) << 3u]);
                const uint32_t sr = kk * 16u + b_lm_r;
                #pragma unroll
                for (uint32_t dp = 0u; dp < 2u; ++dp) {
                    const uint32_t s_seg = dp * 2u + b_lm_s;
                    uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
                    glm53_wy_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.S_hi[sr][(s_seg ^ (sr & 3u)) << 3u]);
                    glm53_wy_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.S_lo[sr][(s_seg ^ (sr & 3u)) << 3u]);
                    glm53_wy_mma_m16n8k16_f16(acc_hi[2u * dp],      ahi, bhi0);
                    glm53_wy_mma_m16n8k16_f16(acc_hi[2u * dp + 1u], ahi, bhi1);
                    glm53_wy_mma_m16n8k16_f16(acc_lo[2u * dp],      ahi, blo0);
                    glm53_wy_mma_m16n8k16_f16(acc_lo[2u * dp + 1u], ahi, blo1);
                    glm53_wy_mma_m16n8k16_f16(acc_lo[2u * dp],      alo, bhi0);
                    glm53_wy_mma_m16n8k16_f16(acc_lo[2u * dp + 1u], alo, bhi1);
                }
            }
            const uint32_t r_a = m0 + g;
            const uint32_t r_b = r_a + 8u;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                const uint32_t col = v0 + ni * 8u + 2u * t;
                if (r_a < Lc) {
                    y_tmp[(size_t)(r0 + r_a) * C + h_off + col]      = fmaf(acc_lo[ni][0], GLM53_WY_SPLIT_INV_SCALE, acc_hi[ni][0]);
                    y_tmp[(size_t)(r0 + r_a) * C + h_off + col + 1u] = fmaf(acc_lo[ni][1], GLM53_WY_SPLIT_INV_SCALE, acc_hi[ni][1]);
                }
                if (r_b < Lc) {
                    y_tmp[(size_t)(r0 + r_b) * C + h_off + col]      = fmaf(acc_lo[ni][2], GLM53_WY_SPLIT_INV_SCALE, acc_hi[ni][2]);
                    y_tmp[(size_t)(r0 + r_b) * C + h_off + col + 1u] = fmaf(acc_lo[ni][3], GLM53_WY_SPLIT_INV_SCALE, acc_hi[ni][3]);
                }
            }
        }
        __syncthreads();

        // 2C. S_slice = diag(exp_G63) * S_slice + K_dec^T @ Delta[:, v0..v0+31]
        #pragma unroll
        for (uint32_t kh = 0u; kh < 2u; ++kh) {
            const uint32_t k_off = kh * 32u;
            for (uint32_t i = tid; i < 1024u; i += 128u) {
                const uint32_t r   = i >> 5u;
                const uint32_t f4  = i & 31u;
                const uint32_t seg = f4 >> 1u;
                const uint32_t sub = (f4 & 1u) * 4u;
                const uint32_t swz = ((seg ^ (r & 7u)) << 3u) + sub;
                const float4 v = reinterpret_cast<const float4*>(kd_src + k_off * 128u)[i];
                glm53_wy_split_f16x2(v.x, v.y, &sm.u.kd.K_hi[r][swz + 0u], &sm.u.kd.K_lo[r][swz + 0u]);
                glm53_wy_split_f16x2(v.z, v.w, &sm.u.kd.K_hi[r][swz + 2u], &sm.u.kd.K_lo[r][swz + 2u]);
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 2u; ++i) {
                const uint32_t idx = tid + i * 128u;
                const uint32_t r   = idx >> 3u;
                const uint32_t f4  = idx & 7u;
                const uint32_t seg = f4 >> 1u;
                const uint32_t sub = (f4 & 1u) * 4u;
                const uint32_t swz = ((seg ^ (r & 3u)) << 3u) + sub;
                const float4 dv = *reinterpret_cast<const float4*>(u_io + (k_off + r) * 128u + v0 + f4 * 4u);
                glm53_wy_split_f16x2(dv.x, dv.y, &sm.u.kd.D_hi[r][swz + 0u], &sm.u.kd.D_lo[r][swz + 0u]);
                glm53_wy_split_f16x2(dv.z, dv.w, &sm.u.kd.D_hi[r][swz + 2u], &sm.u.kd.D_lo[r][swz + 2u]);
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t m_half = 0u; m_half < 2u; ++m_half) {
                const uint32_t s_m0 = m_half * 64u + warp * 16u;
                float acc_hi[4][4], acc_lo[4][4];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    acc_hi[ni][0] = acc_hi[ni][1] = acc_hi[ni][2] = acc_hi[ni][3] = 0.0f;
                    acc_lo[ni][0] = acc_lo[ni][1] = acc_lo[ni][2] = acc_lo[ni][3] = 0.0f;
                }
                #pragma unroll
                for (uint32_t kk = 0u; kk < 2u; ++kk) {
                    const uint32_t kr    = kk * 16u + (lm_id >> 1u) * 8u + lm_r;
                    const uint32_t k_seg = (s_m0 >> 3u) + (lm_id & 1u);
                    uint32_t ahi[4], alo[4];
                    glm53_wy_ldmatrix_x4_trans(ahi[0], ahi[1], ahi[2], ahi[3], &sm.u.kd.K_hi[kr][(k_seg ^ (kr & 7u)) << 3u]);
                    glm53_wy_ldmatrix_x4_trans(alo[0], alo[1], alo[2], alo[3], &sm.u.kd.K_lo[kr][(k_seg ^ (kr & 7u)) << 3u]);
                    const uint32_t dr = kk * 16u + b_lm_r;
                    #pragma unroll
                    for (uint32_t dp = 0u; dp < 2u; ++dp) {
                        const uint32_t d_seg = dp * 2u + b_lm_s;
                        uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
                        glm53_wy_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.u.kd.D_hi[dr][(d_seg ^ (dr & 3u)) << 3u]);
                        glm53_wy_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.u.kd.D_lo[dr][(d_seg ^ (dr & 3u)) << 3u]);
                        glm53_wy_mma_m16n8k16_f16(acc_hi[2u * dp],      ahi, bhi0);
                        glm53_wy_mma_m16n8k16_f16(acc_hi[2u * dp + 1u], ahi, bhi1);
                        glm53_wy_mma_m16n8k16_f16(acc_lo[2u * dp],      ahi, blo0);
                        glm53_wy_mma_m16n8k16_f16(acc_lo[2u * dp + 1u], ahi, blo1);
                        glm53_wy_mma_m16n8k16_f16(acc_lo[2u * dp],      alo, bhi0);
                        glm53_wy_mma_m16n8k16_f16(acc_lo[2u * dp + 1u], alo, bhi1);
                    }
                }
                const float eg0 = (kh == 0u) ? sm.eg[s_m0 + g]      : 1.0f;
                const float eg1 = (kh == 0u) ? sm.eg[s_m0 + g + 8u] : 1.0f;
                const uint32_t r0_s = s_m0 + g;
                const uint32_t r1_s = r0_s + 8u;
                #pragma unroll
                for (uint32_t ni = 0u; ni < 4u; ++ni) {
                    const uint32_t swz0 = ((ni ^ (r0_s & 3u)) << 3u) + 2u * t;
                    const uint32_t swz1 = ((ni ^ (r1_s & 3u)) << 3u) + 2u * t;
                    auto upd = [&](uint32_t r_, uint32_t c_, float eg_, float dhi_, float dlo_) {
                        const float old_s = fmaf(__half2float(sm.S_lo[r_][c_]), GLM53_WY_SPLIT_INV_SCALE, __half2float(sm.S_hi[r_][c_]));
                        const float add_s = fmaf(dlo_, GLM53_WY_SPLIT_INV_SCALE, dhi_);
                        glm53_wy_split_f16(fmaf(old_s, eg_, add_s), sm.S_hi[r_][c_], sm.S_lo[r_][c_]);
                    };
                    upd(r0_s, swz0,      eg0, acc_hi[ni][0], acc_lo[ni][0]);
                    upd(r0_s, swz0 + 1u, eg0, acc_hi[ni][1], acc_lo[ni][1]);
                    upd(r1_s, swz1,      eg1, acc_hi[ni][2], acc_lo[ni][2]);
                    upd(r1_s, swz1 + 1u, eg1, acc_hi[ni][3], acc_lo[ni][3]);
                }
            }
            __syncthreads();
        }
    }

    // 3. Reconstruct & write final 128x32 FP32 state slice ONCE to global memory
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t idx = tid + i * 128u;
        const uint32_t r   = idx >> 3u;
        const uint32_t f4  = idx & 7u;
        const uint32_t seg = f4 >> 1u;
        const uint32_t sub = (f4 & 1u) * 4u;
        const uint32_t swz = ((seg ^ (r & 3u)) << 3u) + sub;
        auto rec = [&](uint32_t c_) {
            return fmaf(__half2float(sm.S_lo[r][c_]), GLM53_WY_SPLIT_INV_SCALE, __half2float(sm.S_hi[r][c_]));
        };
        const float4 v = make_float4(rec(swz + 0u), rec(swz + 1u), rec(swz + 2u), rec(swz + 3u));
        *reinterpret_cast<float4*>(st_gmem + (size_t)r * 128u + v0 + f4 * 4u) = v;
    }
}

// W3-KDA 3: Final Intra-Chunk Y = Y_inter + P @ Delta + Fused RMSNorm(Y, o_norm_f32) * sigmoid(g) -> BF16!
struct alignas(128) Glm53WyFinalSmem {
    union {
        struct {
            __half P_hi[64][64];
            __half P_lo[64][64];
            __half D_hi[64][128];
            __half D_lo[64][128];
        } mma;
        float y[64][132];
    };
};
static_assert(sizeof(Glm53WyFinalSmem) == 49152u, "Glm53WyFinalSmem must be exact 48 KiB");

// grid: (num_chunks, H_local, 1), block: 256, dynamic_smem: sizeof(Glm53WyFinalSmem) = 49152
extern "C" __global__ __launch_bounds__(256, 2) void glm53_kda_wy_final(
        const float* __restrict__ p_buf,
        const float* __restrict__ delta,
        const float* __restrict__ y_tmp,
        const __nv_bfloat16* __restrict__ g_raw_sub,
        const float* __restrict__ o_norm_w,
        __nv_bfloat16* __restrict__ out_bf16_sub,
        uint32_t M_sub, uint32_t num_chunks, uint32_t H_local, float eps) {
    GLM53_PDL_ENTRY();
    const uint32_t c = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (c >= num_chunks || h >= H_local) return;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    Glm53WyFinalSmem& sm = *reinterpret_cast<Glm53WyFinalSmem*>(smem_raw);

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t wy    = warp >> 1u;
    const uint32_t wx    = warp & 1u;
    const uint32_t g     = lane >> 2u;
    const uint32_t t     = lane & 3u;
    const uint32_t lm_id = lane >> 3u;
    const uint32_t lm_r  = lane & 7u;

    const uint32_t C      = H_local * 128u;
    const uint64_t ch_idx = (uint64_t)c * H_local + h;
    const float* p_src    = p_buf + ch_idx * 4096ull;
    const float* d_src    = delta + ch_idx * 8192ull;

    for (uint32_t i = tid; i < 1024u; i += 256u) {
        const uint32_t r   = i >> 4u;
        const uint32_t f4  = i & 15u;
        const uint32_t seg = f4 >> 1u;
        const uint32_t sub = (f4 & 1u) * 4u;
        const uint32_t swz = ((seg ^ (r & 3u)) << 3u) + sub;
        const float4 v = reinterpret_cast<const float4*>(p_src)[i];
        glm53_wy_split_f16x2(v.x, v.y, &sm.mma.P_hi[r][swz + 0u], &sm.mma.P_lo[r][swz + 0u]);
        glm53_wy_split_f16x2(v.z, v.w, &sm.mma.P_hi[r][swz + 2u], &sm.mma.P_lo[r][swz + 2u]);
    }
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        const uint32_t r   = i >> 5u;
        const uint32_t f4  = i & 31u;
        const uint32_t seg = f4 >> 1u;
        const uint32_t sub = (f4 & 1u) * 4u;
        const uint32_t swz = ((seg ^ (r & 7u)) << 3u) + sub;
        const float4 v = reinterpret_cast<const float4*>(d_src)[i];
        glm53_wy_split_f16x2(v.x, v.y, &sm.mma.D_hi[r][swz + 0u], &sm.mma.D_lo[r][swz + 0u]);
        glm53_wy_split_f16x2(v.z, v.w, &sm.mma.D_hi[r][swz + 2u], &sm.mma.D_lo[r][swz + 2u]);
    }
    __syncthreads();

    const uint32_t m0     = wy * 16u;
    const uint32_t n0     = wx * 64u;
    const uint32_t a_lm_r = m0 + (lm_id & 1u) * 8u + lm_r;
    const uint32_t b_lm_r = (lm_id & 1u) * 8u + lm_r;
    const uint32_t b_lm_s = (lm_id >> 1u);

    float acc[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

    #pragma unroll
    for (uint32_t kk = 0u; kk < 4u; ++kk) {
        const uint32_t a_seg = kk * 2u + (lm_id >> 1u);
        uint32_t ahi[4], alo[4];
        glm53_wy_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.mma.P_hi[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
        glm53_wy_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &sm.mma.P_lo[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
        const uint32_t br = kk * 16u + b_lm_r;
        #pragma unroll
        for (uint32_t dp = 0u; dp < 4u; ++dp) {
            const uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
            uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
            glm53_wy_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.mma.D_hi[br][(b_seg ^ (br & 7u)) << 3u]);
            glm53_wy_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.mma.D_lo[br][(b_seg ^ (br & 7u)) << 3u]);
            glm53_wy_mma_m16n8k16_f16(acc[2u * dp],      ahi, blo0);
            glm53_wy_mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, blo1);
            glm53_wy_mma_m16n8k16_f16(acc[2u * dp],      alo, bhi0);
            glm53_wy_mma_m16n8k16_f16(acc[2u * dp + 1u], alo, bhi1);
        }
    }
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        acc[ni][0] *= GLM53_WY_SPLIT_INV_SCALE; acc[ni][1] *= GLM53_WY_SPLIT_INV_SCALE;
        acc[ni][2] *= GLM53_WY_SPLIT_INV_SCALE; acc[ni][3] *= GLM53_WY_SPLIT_INV_SCALE;
    }
    #pragma unroll
    for (uint32_t kk = 0u; kk < 4u; ++kk) {
        const uint32_t a_seg = kk * 2u + (lm_id >> 1u);
        uint32_t ahi[4];
        glm53_wy_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.mma.P_hi[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
        const uint32_t br = kk * 16u + b_lm_r;
        #pragma unroll
        for (uint32_t dp = 0u; dp < 4u; ++dp) {
            const uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
            uint32_t bhi0[2], bhi1[2];
            glm53_wy_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.mma.D_hi[br][(b_seg ^ (br & 7u)) << 3u]);
            glm53_wy_mma_m16n8k16_f16(acc[2u * dp],      ahi, bhi0);
            glm53_wy_mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, bhi1);
        }
    }

    const uint32_t r0 = c * GLM53_WY_CHUNK;
    const uint32_t Lc = (r0 + GLM53_WY_CHUNK <= M_sub) ? GLM53_WY_CHUNK : (M_sub - r0);
    const uint32_t h_off = h * 128u;
    const uint32_t r_a = m0 + g;
    const uint32_t r_b = r_a + 8u;

    float ya0[8], ya1[8], yb0[8], yb1[8];
    #pragma unroll
    for (uint32_t ni = 0u; ni < 8u; ++ni) {
        const uint32_t col = n0 + ni * 8u + 2u * t;
        ya0[ni] = ya1[ni] = yb0[ni] = yb1[ni] = 0.0f;
        if (r_a < Lc) {
            const float2 f = *reinterpret_cast<const float2*>(y_tmp + (size_t)(r0 + r_a) * C + h_off + col);
            ya0[ni] = f.x + acc[ni][0];
            ya1[ni] = f.y + acc[ni][1];
        }
        if (r_b < Lc) {
            const float2 f = *reinterpret_cast<const float2*>(y_tmp + (size_t)(r0 + r_b) * C + h_off + col);
            yb0[ni] = f.x + acc[ni][2];
            yb1[ni] = f.y + acc[ni][3];
        }
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t ni = 0u; ni < 8u; ++ni) {
        const uint32_t col = n0 + ni * 8u + 2u * t;
        if (r_a < Lc) { sm.y[r_a][col] = ya0[ni]; sm.y[r_a][col + 1u] = ya1[ni]; }
        if (r_b < Lc) { sm.y[r_b][col] = yb0[ni]; sm.y[r_b][col + 1u] = yb1[ni]; }
    }
    __syncthreads();

    const uint32_t col4 = lane << 2u;
    const float4 on = *reinterpret_cast<const float4*>(o_norm_w + col4);

    for (uint32_t r = warp; r < Lc; r += 8u) {
        const float4 yv = *reinterpret_cast<const float4*>(&sm.y[r][col4]);
        const float sq = fmaf(yv.x, yv.x, fmaf(yv.y, yv.y, fmaf(yv.z, yv.z, yv.w * yv.w)));
        const float tot = glm53_warp_sum(sq);
        const float y_inv = rsqrtf(tot * (1.0f / 128.0f) + eps);

        const size_t idx = (size_t)(r0 + r) * C + h_off + col4;
        const uint2 g2 = *reinterpret_cast<const uint2*>(g_raw_sub + idx);
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&g2);
        auto calc_fy = [&](float v, float w, __nv_bfloat16 g_b) {
            const float gsig = 1.0f / (1.0f + expf(-__bfloat162float(g_b)));
            return (v * y_inv * w) * gsig;
        };
        const float fy0 = calc_fy(yv.x, on.x, gb[0].x);
        const float fy1 = calc_fy(yv.y, on.y, gb[0].y);
        const float fy2 = calc_fy(yv.z, on.z, gb[1].x);
        const float fy3 = calc_fy(yv.w, on.w, gb[1].y);

        const __nv_bfloat162 b0 = __floats2bfloat162_rn(fy0, fy1);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(fy2, fy3);
        uint2 out2;
        out2.x = *reinterpret_cast<const uint32_t*>(&b0);
        out2.y = *reinterpret_cast<const uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(out_bf16_sub + idx) = out2;
    }
}

// =============================================================================
// Wave 6A: Single-Launch Fused Chunk-16 BF16 Tensor-Core WY KDA Prefill
//   - Fuses Conv1d(4) + SiLU + L2Norm(q,k) + bounded log-decay + Chunk-16 WY
//     (`mma.m16n8k16.f32.bf16.bf16.f32`, midpoint-shifted exponent G[t]-G[7]
//      guaranteeing |exp| in [4e-18, 2e15] with 0 overflow for gate_lb >= -5.5)
//     + exact 4-round Neumann (I+L)^-1 + register-resident FP32 S^T[128,128]
//     + Gated RMSNorm Out + conv_hist update into ONE kernel launch/layer!
//   - Eliminates 18.2 GB/4K intermediate WY DRAM traffic across 34 KDA layers.
//   - S^T stored directly in mma.m16n8k16 D-layout = exact B-operand layout for
//     W_tilde @ S and Q_dec @ S (zero shuffles, zero SMEM round-trips for S!).
//   - 46,720 B static SMEM (< 48 KiB -> 2 CTAs/SM), 0 spills, 0 B stack frame.
// =============================================================================

__device__ __forceinline__ void glm53_wy16_mma_bf16(
        float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t glm53_wy16_pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float glm53_wy16_fetch_tap(
        const __nv_bfloat16* __restrict__ raw,
        const __nv_bfloat16* __restrict__ hist,
        int32_t src_r, uint32_t C, uint32_t ch) {
    if (src_r >= 0) return __bfloat162float(raw[(size_t)src_r * C + ch]);
    return __bfloat162float(hist[(size_t)(3 + src_r) * C + ch]);
}

struct alignas(128) Glm53KdaWy16Smem {
    __nv_bfloat16 q_mid[16][136]; // 4,352 B (padded +8 -> 16B aligned, bank-conflict-free)
    __nv_bfloat16 k_mid[16][136]; // 4,352 B
    __nv_bfloat16 k_neg[16][136]; // 4,352 B
    __nv_bfloat16 k_end[16][136]; // 4,352 B
    __nv_bfloat16 q_dec[16][136]; // 4,352 B
    __nv_bfloat16 w_buf[16][136]; // 4,352 B (W -> W_tilde)
    __nv_bfloat16 u_buf[16][136]; // 4,352 B (U -> U_tilde -> Delta)
    union {
        float G[16][132];         // 8,448 B (cum log-decay during prep)
        float o_f32[16][132];     // 8,448 B (chunk output before gated RMSNorm)
        float s_stg[16][132];     // 8,448 B (coalesced S load/store staging)
    } u;
    float L[16][20];              // 1,280 B
    float T[16][20];              // 1,280 B
    float P[16][20];              // 1,280 B
    float M[16][20];              // 1,280 B
    __nv_bfloat16 T_bf[16][24];   //   768 B
    __nv_bfloat16 M_bf[16][24];   //   768 B
    float e_last[128];            //   512 B
    float beta[16];               //    64 B
    float o_norm[128];            //   512 B
};
static_assert(sizeof(Glm53KdaWy16Smem) <= 49152u, "Glm53KdaWy16Smem must fit inside 48 KiB static SMEM");

// Single-launch fused Chunk-16 WY KDA prefill (GV=1: 256t, 8 warps x 16 dv = 128 dv, fused gated RMSNorm).
// grid: (H_local, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256, 2) void glm53_kda_prep_wy16_out(
        const __nv_bfloat16* __restrict__ q_raw,
        const __nv_bfloat16* __restrict__ k_raw,
        const __nv_bfloat16* __restrict__ v_raw,
        const __nv_bfloat16* __restrict__ fb_raw,
        const __nv_bfloat16* __restrict__ gb_raw,
        const __nv_bfloat16* __restrict__ b_raw,
        const float* __restrict__ conv_q,
        const float* __restrict__ conv_k,
        const float* __restrict__ conv_v,
        const float* __restrict__ dt_bias,
        const float* __restrict__ a_log,
        const float* __restrict__ o_norm_w,
        __nv_bfloat16* __restrict__ conv_hist_q,
        __nv_bfloat16* __restrict__ conv_hist_k,
        __nv_bfloat16* __restrict__ conv_hist_v,
        float* __restrict__ rec_s,
        __nv_bfloat16* __restrict__ out_bf16,
        uint32_t M_tok, uint32_t H_local, float gate_lower_bound, float rms_eps) {
    GLM53_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    if (h >= H_local) return;

    __shared__ Glm53KdaWy16Smem sm;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t g     = lane >> 2u;   // 0..7
    const uint32_t t     = lane & 3u;    // 0..3
    const uint32_t lm_id = lane >> 3u;   // 0..3
    const uint32_t lm_r  = lane & 7u;    // 0..7

    const uint32_t C     = H_local * 128u;
    const uint32_t h_off = h * 128u;
    const float exp_a    = expf(a_log[h]);
    constexpr float Q_SCALE = 0.08838834764831845f; // 128^-0.5

    if (tid < 128u) {
        sm.o_norm[tid] = o_norm_w[tid];
    }

    // 1. Load initial FP32 state S[dk=0..127, dv=0..127] into warp-partitioned S^T registers:
    //    warp w owns dv = 16*w .. 16*w+15, kb = 0..7 covers dk = 16*kb .. 16*kb+15.
    float* st_gmem = rec_s + (size_t)h * 16384u;
    float s_reg[8][8];
    const uint32_t dv0 = warp * 16u + g;
    const uint32_t dv1 = dv0 + 8u;
    #pragma unroll
    for (uint32_t kb = 0u; kb < 8u; ++kb) {
        const uint32_t dk_base = kb * 16u;
        // Coalesced float4 load of 16 rows x 128 cols (512 float4s -> 2 per thread)
        #pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t idx = tid + i * 256u; // 0..511
            const uint32_t r   = idx >> 5u;      // 0..15
            const uint32_t c4  = (idx & 31u) << 2u;
            const float4 fv = *reinterpret_cast<const float4*>(st_gmem + (size_t)(dk_base + r) * 128u + c4);
            sm.u.s_stg[r][c4 + 0u] = fv.x;
            sm.u.s_stg[r][c4 + 1u] = fv.y;
            sm.u.s_stg[r][c4 + 2u] = fv.z;
            sm.u.s_stg[r][c4 + 3u] = fv.w;
        }
        __syncthreads();
        const uint32_t dka = 2u * t;
        const uint32_t dkb = dka + 8u;
        s_reg[kb][0] = sm.u.s_stg[dka     ][dv0];
        s_reg[kb][1] = sm.u.s_stg[dka + 1u][dv0];
        s_reg[kb][2] = sm.u.s_stg[dka     ][dv1];
        s_reg[kb][3] = sm.u.s_stg[dka + 1u][dv1];
        s_reg[kb][4] = sm.u.s_stg[dkb     ][dv0];
        s_reg[kb][5] = sm.u.s_stg[dkb + 1u][dv0];
        s_reg[kb][6] = sm.u.s_stg[dkb     ][dv1];
        s_reg[kb][7] = sm.u.s_stg[dkb + 1u][dv1];
        __syncthreads();
    }

    const uint32_t num_chunks = (M_tok + 15u) >> 4u;
    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t r0 = c * 16u;
        const uint32_t Lc = (r0 + 16u <= M_tok) ? 16u : (M_tok - r0);

        // 2. Parallel 1-warp-per-row Conv1d + SiLU + L2Norm(q,k) + log_g (8 warps x 2 rows = 16 rows!)
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t tr = warp + pass * 8u;
            if (tr < Lc) {
                const int32_t gr = (int32_t)(r0 + tr);
                float qv[4], kv[4], vv[4], gv[4];
                float qsq = 0.0f, ksq = 0.0f;
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t d  = lane + k * 32u;
                    const uint32_t ch = h_off + d;
                    const float4 cqw = __ldg(reinterpret_cast<const float4*>(conv_q + (size_t)ch * 4u));
                    const float4 ckw = __ldg(reinterpret_cast<const float4*>(conv_k + (size_t)ch * 4u));
                    const float4 cvw = __ldg(reinterpret_cast<const float4*>(conv_v + (size_t)ch * 4u));
                    const float dtbw = __ldg(&dt_bias[ch]);
                    const float rq0 = glm53_wy16_fetch_tap(q_raw, conv_hist_q, gr - 3, C, ch);
                    const float rq1 = glm53_wy16_fetch_tap(q_raw, conv_hist_q, gr - 2, C, ch);
                    const float rq2 = glm53_wy16_fetch_tap(q_raw, conv_hist_q, gr - 1, C, ch);
                    const float rq3 = __bfloat162float(q_raw[(size_t)gr * C + ch]);
                    const float yq  = fmaf(rq0, cqw.x, fmaf(rq1, cqw.y, fmaf(rq2, cqw.z, rq3 * cqw.w)));

                    const float rk0 = glm53_wy16_fetch_tap(k_raw, conv_hist_k, gr - 3, C, ch);
                    const float rk1 = glm53_wy16_fetch_tap(k_raw, conv_hist_k, gr - 2, C, ch);
                    const float rk2 = glm53_wy16_fetch_tap(k_raw, conv_hist_k, gr - 1, C, ch);
                    const float rk3 = __bfloat162float(k_raw[(size_t)gr * C + ch]);
                    const float yk  = fmaf(rk0, ckw.x, fmaf(rk1, ckw.y, fmaf(rk2, ckw.z, rk3 * ckw.w)));

                    const float rv0 = glm53_wy16_fetch_tap(v_raw, conv_hist_v, gr - 3, C, ch);
                    const float rv1 = glm53_wy16_fetch_tap(v_raw, conv_hist_v, gr - 2, C, ch);
                    const float rv2 = glm53_wy16_fetch_tap(v_raw, conv_hist_v, gr - 1, C, ch);
                    const float rv3 = __bfloat162float(v_raw[(size_t)gr * C + ch]);
                    const float yv  = fmaf(rv0, cvw.x, fmaf(rv1, cvw.y, fmaf(rv2, cvw.z, rv3 * cvw.w)));

                    // Exact BF16-rounded SiLU matching glm53_kda_conv1d_silu_qkv
                    qv[k] = __bfloat162float(__float2bfloat16_rn(yq / (1.0f + __expf(-yq))));
                    kv[k] = __bfloat162float(__float2bfloat16_rn(yk / (1.0f + __expf(-yk))));
                    vv[k] = __bfloat162float(__float2bfloat16_rn(yv / (1.0f + __expf(-yv))));
                    qsq = fmaf(qv[k], qv[k], qsq);
                    ksq = fmaf(kv[k], kv[k], ksq);

                    const float fb = __bfloat162float(fb_raw[(size_t)gr * C + ch]) + dtbw;
                    if (gate_lower_bound < 0.0f) {
                        gv[k] = gate_lower_bound / (1.0f + __expf(-exp_a * fb));
                    } else {
                        const float sp = (fb > 20.0f) ? fb : log1pf(__expf(fb));
                        gv[k] = -exp_a * sp;
                    }
                }
                const float q_inv = rsqrtf(glm53_warp_sum(qsq) + 1e-6f) * Q_SCALE;
                const float k_inv = rsqrtf(glm53_warp_sum(ksq) + 1e-6f);
                const float b_val = 1.0f / (1.0f + __expf(-__bfloat162float(b_raw[(size_t)gr * H_local + h])));
                if (lane == 0u) sm.beta[tr] = b_val;
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t d = lane + k * 32u;
                    sm.q_dec[tr][d] = __float2bfloat16_rn(qv[k] * q_inv); // temporarily holds normed q
                    sm.k_end[tr][d] = __float2bfloat16_rn(kv[k] * k_inv); // temporarily holds normed k
                    sm.u_buf[tr][d] = __float2bfloat16_rn(vv[k] * b_val); // U = beta * v
                    sm.u.G[tr][d]   = gv[k];                              // raw per-step log-decay
                }
            } else {
                if (lane == 0u) sm.beta[tr] = 0.0f;
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t d = lane + k * 32u;
                    sm.q_dec[tr][d] = __float2bfloat16_rn(0.0f);
                    sm.k_end[tr][d] = __float2bfloat16_rn(0.0f);
                    sm.u_buf[tr][d] = __float2bfloat16_rn(0.0f);
                    sm.u.G[tr][d]   = 0.0f;
                }
            }
        }
        __syncthreads();

        // 3. Per-channel cumulative log-decay G[0..15][d] & midpoint-shifted BF16 operands (tid < 128)
        if (tid < 128u) {
            float acc_g = 0.0f;
            #pragma unroll
            for (uint32_t tr = 0u; tr < 16u; ++tr) {
                acc_g += sm.u.G[tr][tid];
                sm.u.G[tr][tid] = acc_g;
            }
            const float g_mid  = sm.u.G[7][tid];
            const float g_last = sm.u.G[15][tid];
            sm.e_last[tid] = __expf(g_last);
            #pragma unroll
            for (uint32_t tr = 0u; tr < 16u; ++tr) {
                const float gtr   = sm.u.G[tr][tid];
                const float qn    = __bfloat162float(sm.q_dec[tr][tid]);
                const float kn    = __bfloat162float(sm.k_end[tr][tid]);
                const float b_val = sm.beta[tr];
                const float eg      = __expf(gtr);
                const float eg_mid  = __expf(gtr - g_mid);
                const float eg_neg  = __expf(g_mid - gtr);
                const float eg_end  = __expf(g_last - gtr);
                sm.q_dec[tr][tid] = __float2bfloat16_rn(qn * eg);
                sm.q_mid[tr][tid] = __float2bfloat16_rn(qn * eg_mid);
                sm.k_mid[tr][tid] = __float2bfloat16_rn(kn * eg_mid);
                sm.k_neg[tr][tid] = __float2bfloat16_rn(kn * eg_neg);
                sm.k_end[tr][tid] = __float2bfloat16_rn(kn * eg_end);
                sm.w_buf[tr][tid] = __float2bfloat16_rn((kn * eg) * b_val);
            }
        }
        __syncthreads();

        // 4. Compute 16x16 L = beta * strictly_lower(K_mid @ K_neg^T) and M = lower(Q_mid @ K_neg^T)
        //    Warp 0 computes L, Warp 1 computes M (8 k-tiles of 16 -> 16 MMAs each, parallel!)
        if (warp < 2u) {
            const uint32_t a_r = (lm_id & 1u) * 8u + lm_r;
            const uint32_t a_c = (lm_id >> 1u) * 8u;
            const uint32_t b_r = (lm_id >> 1u) * 8u + lm_r;
            const uint32_t b_c = (lm_id & 1u) * 8u;
            float d_lo[4] = {0.f, 0.f, 0.f, 0.f};
            float d_hi[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (uint32_t kb = 0u; kb < 8u; ++kb) {
                uint32_t a[4], b_lo[2], b_hi[2];
                const __nv_bfloat16* a_src = (warp == 0u) ? &sm.k_mid[a_r][kb * 16u + a_c]
                                                          : &sm.q_mid[a_r][kb * 16u + a_c];
                glm53_wy_ldmatrix_x4(a[0], a[1], a[2], a[3], a_src);
                glm53_wy_ldmatrix_x4(b_lo[0], b_lo[1], b_hi[0], b_hi[1], &sm.k_neg[b_r][kb * 16u + b_c]);
                glm53_wy16_mma_bf16(d_lo, a, b_lo);
                glm53_wy16_mma_bf16(d_hi, a, b_hi);
            }
            const uint32_t r_a = g;
            const uint32_t r_b = g + 8u;
            const uint32_t c_a = 2u * t;
            const uint32_t c_b = c_a + 8u;
            if (warp == 0u) {
                const float ba = sm.beta[r_a];
                const float bb = sm.beta[r_b];
                sm.L[r_a][c_a     ] = (r_a > c_a     ) ? d_lo[0] * ba : 0.0f;
                sm.L[r_a][c_a + 1u] = (r_a > c_a + 1u) ? d_lo[1] * ba : 0.0f;
                sm.L[r_b][c_a     ] = (r_b > c_a     ) ? d_lo[2] * bb : 0.0f;
                sm.L[r_b][c_a + 1u] = (r_b > c_a + 1u) ? d_lo[3] * bb : 0.0f;
                sm.L[r_a][c_b     ] = (r_a > c_b     ) ? d_hi[0] * ba : 0.0f;
                sm.L[r_a][c_b + 1u] = (r_a > c_b + 1u) ? d_hi[1] * ba : 0.0f;
                sm.L[r_b][c_b     ] = (r_b > c_b     ) ? d_hi[2] * bb : 0.0f;
                sm.L[r_b][c_b + 1u] = (r_b > c_b + 1u) ? d_hi[3] * bb : 0.0f;
            } else {
                sm.M_bf[r_a][c_a     ] = __float2bfloat16_rn((r_a >= c_a     ) ? d_lo[0] : 0.0f);
                sm.M_bf[r_a][c_a + 1u] = __float2bfloat16_rn((r_a >= c_a + 1u) ? d_lo[1] : 0.0f);
                sm.M_bf[r_b][c_a     ] = __float2bfloat16_rn((r_b >= c_a     ) ? d_lo[2] : 0.0f);
                sm.M_bf[r_b][c_a + 1u] = __float2bfloat16_rn((r_b >= c_a + 1u) ? d_lo[3] : 0.0f);
                sm.M_bf[r_a][c_b     ] = __float2bfloat16_rn((r_a >= c_b     ) ? d_hi[0] : 0.0f);
                sm.M_bf[r_a][c_b + 1u] = __float2bfloat16_rn((r_a >= c_b + 1u) ? d_hi[1] : 0.0f);
                sm.M_bf[r_b][c_b     ] = __float2bfloat16_rn((r_b >= c_b     ) ? d_hi[2] : 0.0f);
                sm.M_bf[r_b][c_b + 1u] = __float2bfloat16_rn((r_b >= c_b + 1u) ? d_hi[3] : 0.0f);
            }
        }
        __syncthreads();

        // 5. Exact 256-thread 4-round Neumann series T = (I + L)^-1 = (I-L)(I+L^2)(I+L^4)(I+L^8)
        {
            const uint32_t ii = tid >> 4u;
            const uint32_t jj = tid & 15u;
            const float lij = sm.L[ii][jj];
            sm.T[ii][jj] = (ii == jj) ? 1.0f : ((ii > jj) ? -lij : 0.0f);
            sm.P[ii][jj] = (ii > jj) ? lij : 0.0f;
            __syncthreads();

            #pragma unroll
            for (uint32_t st = 1u; st <= 4u; st <<= 1u) {
                float p2 = 0.0f;
                if (ii >= jj + 2u * st) {
                    for (uint32_t kk = jj + st; kk + st <= ii; ++kk) {
                        p2 = fmaf(sm.P[ii][kk], sm.P[kk][jj], p2);
                    }
                }
                sm.M[ii][jj] = p2;
                __syncthreads();
                sm.P[ii][jj] = sm.M[ii][jj];
                __syncthreads();
                float tn = sm.T[ii][jj];
                if (ii >= jj + 2u * st) {
                    for (uint32_t kk = jj + 2u * st; kk <= ii; ++kk) {
                        tn = fmaf(sm.T[ii][kk], sm.P[kk][jj], tn);
                    }
                }
                sm.M[ii][jj] = tn;
                __syncthreads();
                sm.T[ii][jj] = sm.M[ii][jj];
                __syncthreads();
            }
            sm.T_bf[ii][jj] = __float2bfloat16_rn(sm.T[ii][jj]);
        }
        __syncthreads();

        // 6. Compute W_tilde = T @ W and U_tilde = T @ U (8 warps x 16 cols each, in-place via registers!)
        {
            const uint32_t a_r = (lm_id & 1u) * 8u + lm_r;
            const uint32_t a_c = (lm_id >> 1u) * 8u;
            uint32_t aT[4];
            glm53_wy_ldmatrix_x4(aT[0], aT[1], aT[2], aT[3], &sm.T_bf[a_r][a_c]);

            const uint32_t col0 = warp * 16u;
            uint32_t bw_lo[2], bw_hi[2], bu_lo[2], bu_hi[2];
            glm53_wy_ldmatrix_x4_trans(bw_lo[0], bw_lo[1], bw_hi[0], bw_hi[1], &sm.w_buf[a_r][col0 + a_c]);
            glm53_wy_ldmatrix_x4_trans(bu_lo[0], bu_lo[1], bu_hi[0], bu_hi[1], &sm.u_buf[a_r][col0 + a_c]);

            float wt_lo[4] = {0.f, 0.f, 0.f, 0.f}, wt_hi[4] = {0.f, 0.f, 0.f, 0.f};
            float ut_lo[4] = {0.f, 0.f, 0.f, 0.f}, ut_hi[4] = {0.f, 0.f, 0.f, 0.f};
            glm53_wy16_mma_bf16(wt_lo, aT, bw_lo);
            glm53_wy16_mma_bf16(wt_hi, aT, bw_hi);
            glm53_wy16_mma_bf16(ut_lo, aT, bu_lo);
            glm53_wy16_mma_bf16(ut_hi, aT, bu_hi);
            __syncthreads();

            const uint32_t r_a = g, r_b = g + 8u;
            const uint32_t c_a = col0 + 2u * t, c_b = c_a + 8u;
            sm.w_buf[r_a][c_a     ] = __float2bfloat16_rn(wt_lo[0]);
            sm.w_buf[r_a][c_a + 1u] = __float2bfloat16_rn(wt_lo[1]);
            sm.w_buf[r_b][c_a     ] = __float2bfloat16_rn(wt_lo[2]);
            sm.w_buf[r_b][c_a + 1u] = __float2bfloat16_rn(wt_lo[3]);
            sm.w_buf[r_a][c_b     ] = __float2bfloat16_rn(wt_hi[0]);
            sm.w_buf[r_a][c_b + 1u] = __float2bfloat16_rn(wt_hi[1]);
            sm.w_buf[r_b][c_b     ] = __float2bfloat16_rn(wt_hi[2]);
            sm.w_buf[r_b][c_b + 1u] = __float2bfloat16_rn(wt_hi[3]);

            // Keep U_tilde right in registers `ut_lo, ut_hi`! No SMEM write needed for U_tilde!
            __syncthreads();

            // 7. Fused Y_w = W_tilde @ S and Y_q = Q_dec @ S (reusing packed S^T registers once per kb!)
            float yw_lo[4] = {0.f, 0.f, 0.f, 0.f}, yw_hi[4] = {0.f, 0.f, 0.f, 0.f};
            float yq_lo[4] = {0.f, 0.f, 0.f, 0.f}, yq_hi[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (uint32_t kb = 0u; kb < 8u; ++kb) {
                uint32_t aw[4], aq[4];
                glm53_wy_ldmatrix_x4(aw[0], aw[1], aw[2], aw[3], &sm.w_buf[a_r][kb * 16u + a_c]);
                glm53_wy_ldmatrix_x4(aq[0], aq[1], aq[2], aq[3], &sm.q_dec[a_r][kb * 16u + a_c]);
                uint32_t bs_lo[2], bs_hi[2];
                bs_lo[0] = glm53_wy16_pack_bf16x2(s_reg[kb][0], s_reg[kb][1]);
                bs_lo[1] = glm53_wy16_pack_bf16x2(s_reg[kb][4], s_reg[kb][5]);
                bs_hi[0] = glm53_wy16_pack_bf16x2(s_reg[kb][2], s_reg[kb][3]);
                bs_hi[1] = glm53_wy16_pack_bf16x2(s_reg[kb][6], s_reg[kb][7]);
                glm53_wy16_mma_bf16(yw_lo, aw, bs_lo);
                glm53_wy16_mma_bf16(yw_hi, aw, bs_hi);
                glm53_wy16_mma_bf16(yq_lo, aq, bs_lo);
                glm53_wy16_mma_bf16(yq_hi, aq, bs_hi);
            }

            // 8. Delta = U_tilde - Y_w -> write BF16 Delta into sm.u_buf[0..15, col0..+15]
            sm.u_buf[r_a][c_a     ] = __float2bfloat16_rn((r_a < Lc) ? (ut_lo[0] - yw_lo[0]) : 0.0f);
            sm.u_buf[r_a][c_a + 1u] = __float2bfloat16_rn((r_a < Lc) ? (ut_lo[1] - yw_lo[1]) : 0.0f);
            sm.u_buf[r_b][c_a     ] = __float2bfloat16_rn((r_b < Lc) ? (ut_lo[2] - yw_lo[2]) : 0.0f);
            sm.u_buf[r_b][c_a + 1u] = __float2bfloat16_rn((r_b < Lc) ? (ut_lo[3] - yw_lo[3]) : 0.0f);
            sm.u_buf[r_a][c_b     ] = __float2bfloat16_rn((r_a < Lc) ? (ut_hi[0] - yw_hi[0]) : 0.0f);
            sm.u_buf[r_a][c_b + 1u] = __float2bfloat16_rn((r_a < Lc) ? (ut_hi[1] - yw_hi[1]) : 0.0f);
            sm.u_buf[r_b][c_b     ] = __float2bfloat16_rn((r_b < Lc) ? (ut_hi[2] - yw_hi[2]) : 0.0f);
            sm.u_buf[r_b][c_b + 1u] = __float2bfloat16_rn((r_b < Lc) ? (ut_hi[3] - yw_hi[3]) : 0.0f);
            __syncthreads();

            // 9. O = Y_q + M @ Delta (warp w computes its own 16 cols!) -> write to sm.u.o_f32
            uint32_t aM[4], bd_lo[2], bd_hi[2];
            glm53_wy_ldmatrix_x4(aM[0], aM[1], aM[2], aM[3], &sm.M_bf[a_r][a_c]);
            glm53_wy_ldmatrix_x4_trans(bd_lo[0], bd_lo[1], bd_hi[0], bd_hi[1], &sm.u_buf[a_r][col0 + a_c]);
            glm53_wy16_mma_bf16(yq_lo, aM, bd_lo);
            glm53_wy16_mma_bf16(yq_hi, aM, bd_hi);

            sm.u.o_f32[r_a][c_a     ] = yq_lo[0];
            sm.u.o_f32[r_a][c_a + 1u] = yq_lo[1];
            sm.u.o_f32[r_b][c_a     ] = yq_lo[2];
            sm.u.o_f32[r_b][c_a + 1u] = yq_lo[3];
            sm.u.o_f32[r_a][c_b     ] = yq_hi[0];
            sm.u.o_f32[r_a][c_b + 1u] = yq_hi[1];
            sm.u.o_f32[r_b][c_b     ] = yq_hi[2];
            sm.u.o_f32[r_b][c_b + 1u] = yq_hi[3];

            // 10. Update register-resident S^T = S^T * e_last + Delta^T @ K_end!
            const uint32_t dt_r = (lm_id >> 1u) * 8u + lm_r;
            const uint32_t dt_c = (lm_id & 1u) * 8u;
            uint32_t aDt[4];
            glm53_wy_ldmatrix_x4_trans(aDt[0], aDt[1], aDt[2], aDt[3], &sm.u_buf[dt_r][col0 + dt_c]);
            #pragma unroll
            for (uint32_t kb = 0u; kb < 8u; ++kb) {
                const uint32_t dka = kb * 16u + 2u * t;
                const uint32_t dkb = dka + 8u;
                const float e0 = sm.e_last[dka     ];
                const float e1 = sm.e_last[dka + 1u];
                const float e2 = sm.e_last[dkb     ];
                const float e3 = sm.e_last[dkb + 1u];
                s_reg[kb][0] *= e0; s_reg[kb][1] *= e1;
                s_reg[kb][2] *= e0; s_reg[kb][3] *= e1;
                s_reg[kb][4] *= e2; s_reg[kb][5] *= e3;
                s_reg[kb][6] *= e2; s_reg[kb][7] *= e3;

                uint32_t bk_lo[2], bk_hi[2];
                glm53_wy_ldmatrix_x4_trans(bk_lo[0], bk_lo[1], bk_hi[0], bk_hi[1], &sm.k_end[a_r][kb * 16u + a_c]);
                float d0[4] = {s_reg[kb][0], s_reg[kb][1], s_reg[kb][2], s_reg[kb][3]};
                float d1[4] = {s_reg[kb][4], s_reg[kb][5], s_reg[kb][6], s_reg[kb][7]};
                glm53_wy16_mma_bf16(d0, aDt, bk_lo);
                glm53_wy16_mma_bf16(d1, aDt, bk_hi);
                s_reg[kb][0] = d0[0]; s_reg[kb][1] = d0[1]; s_reg[kb][2] = d0[2]; s_reg[kb][3] = d0[3];
                s_reg[kb][4] = d1[0]; s_reg[kb][5] = d1[1]; s_reg[kb][6] = d1[2]; s_reg[kb][7] = d1[3];
            }
        }
        __syncthreads();

        // 11. Fused Gated RMSNorm Out (1 warp/row, 2 passes across 8 warps = 16 rows!)
        {
            const uint32_t col4 = lane << 2u;
            const float4 on = *reinterpret_cast<const float4*>(&sm.o_norm[col4]);
            #pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t tr = warp + pass * 8u;
                if (tr < Lc) {
                    const float4 yv = *reinterpret_cast<const float4*>(&sm.u.o_f32[tr][col4]);
                    const float sq = fmaf(yv.x, yv.x, fmaf(yv.y, yv.y, fmaf(yv.z, yv.z, yv.w * yv.w)));
                    const float y_inv = rsqrtf(glm53_warp_sum(sq) * (1.0f / 128.0f) + rms_eps);
                    const size_t idx = (size_t)(r0 + tr) * C + h_off + col4;
                    const uint2 g2 = *reinterpret_cast<const uint2*>(gb_raw + idx);
                    const __nv_bfloat162 g01 = *reinterpret_cast<const __nv_bfloat162*>(&g2.x);
                    const __nv_bfloat162 g23 = *reinterpret_cast<const __nv_bfloat162*>(&g2.y);
                    const float fy0 = (yv.x * y_inv * on.x) / (1.0f + __expf(-__bfloat162float(g01.x)));
                    const float fy1 = (yv.y * y_inv * on.y) / (1.0f + __expf(-__bfloat162float(g01.y)));
                    const float fy2 = (yv.z * y_inv * on.z) / (1.0f + __expf(-__bfloat162float(g23.x)));
                    const float fy3 = (yv.w * y_inv * on.w) / (1.0f + __expf(-__bfloat162float(g23.y)));
                    uint2 out2;
                    out2.x = glm53_wy16_pack_bf16x2(fy0, fy1);
                    out2.y = glm53_wy16_pack_bf16x2(fy2, fy3);
                    *reinterpret_cast<uint2*>(out_bf16 + idx) = out2;
                }
            }
        }
        __syncthreads();
    }

    // 12. Write final FP32 state S[dk, dv] ONCE back to global memory (coalesced float4 via sm.u.s_stg)
    #pragma unroll
    for (uint32_t kb = 0u; kb < 8u; ++kb) {
        const uint32_t dk_base = kb * 16u;
        const uint32_t dka = 2u * t;
        const uint32_t dkb = dka + 8u;
        sm.u.s_stg[dka     ][dv0] = s_reg[kb][0];
        sm.u.s_stg[dka + 1u][dv0] = s_reg[kb][1];
        sm.u.s_stg[dka     ][dv1] = s_reg[kb][2];
        sm.u.s_stg[dka + 1u][dv1] = s_reg[kb][3];
        sm.u.s_stg[dkb     ][dv0] = s_reg[kb][4];
        sm.u.s_stg[dkb + 1u][dv0] = s_reg[kb][5];
        sm.u.s_stg[dkb     ][dv1] = s_reg[kb][6];
        sm.u.s_stg[dkb + 1u][dv1] = s_reg[kb][7];
        __syncthreads();
        #pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t idx = tid + i * 256u;
            const uint32_t r   = idx >> 5u;
            const uint32_t c4  = (idx & 31u) << 2u;
            const float4 fv = make_float4(
                sm.u.s_stg[r][c4 + 0u], sm.u.s_stg[r][c4 + 1u],
                sm.u.s_stg[r][c4 + 2u], sm.u.s_stg[r][c4 + 3u]);
            *reinterpret_cast<float4*>(st_gmem + (size_t)(dk_base + r) * 128u + c4) = fv;
        }
        __syncthreads();
    }

    // 13. Update causal conv1d history [3, C] BF16 right in the same kernel (zero extra launch!)
    if (tid < 128u) {
        const uint32_t ch = h_off + tid;
        const int32_t m_i = (int32_t)M_tok;
        const __nv_bfloat16 nq0 = (m_i - 3 >= 0) ? q_raw[(size_t)(m_i - 3) * C + ch] : conv_hist_q[(size_t)(m_i) * C + ch];
        const __nv_bfloat16 nq1 = (m_i - 2 >= 0) ? q_raw[(size_t)(m_i - 2) * C + ch] : conv_hist_q[(size_t)(m_i + 1) * C + ch];
        const __nv_bfloat16 nq2 = (m_i - 1 >= 0) ? q_raw[(size_t)(m_i - 1) * C + ch] : conv_hist_q[(size_t)(m_i + 2) * C + ch];
        const __nv_bfloat16 nk0 = (m_i - 3 >= 0) ? k_raw[(size_t)(m_i - 3) * C + ch] : conv_hist_k[(size_t)(m_i) * C + ch];
        const __nv_bfloat16 nk1 = (m_i - 2 >= 0) ? k_raw[(size_t)(m_i - 2) * C + ch] : conv_hist_k[(size_t)(m_i + 1) * C + ch];
        const __nv_bfloat16 nk2 = (m_i - 1 >= 0) ? k_raw[(size_t)(m_i - 1) * C + ch] : conv_hist_k[(size_t)(m_i + 2) * C + ch];
        const __nv_bfloat16 nv0 = (m_i - 3 >= 0) ? v_raw[(size_t)(m_i - 3) * C + ch] : conv_hist_v[(size_t)(m_i) * C + ch];
        const __nv_bfloat16 nv1 = (m_i - 2 >= 0) ? v_raw[(size_t)(m_i - 2) * C + ch] : conv_hist_v[(size_t)(m_i + 1) * C + ch];
        const __nv_bfloat16 nv2 = (m_i - 1 >= 0) ? v_raw[(size_t)(m_i - 1) * C + ch] : conv_hist_v[(size_t)(m_i + 2) * C + ch];
        conv_hist_q[(size_t)0u * C + ch] = nq0;
        conv_hist_q[(size_t)1u * C + ch] = nq1;
        conv_hist_q[(size_t)2u * C + ch] = nq2;
        conv_hist_k[(size_t)0u * C + ch] = nk0;
        conv_hist_k[(size_t)1u * C + ch] = nk1;
        conv_hist_k[(size_t)2u * C + ch] = nk2;
        conv_hist_v[(size_t)0u * C + ch] = nv0;
        conv_hist_v[(size_t)1u * C + ch] = nv1;
        conv_hist_v[(size_t)2u * C + ch] = nv2;
    }
}

// Multi-CTA dv-split Chunk-16 WY KDA prefill for TP>=2 (H_local < 48):
//   GV = gridDim.y in {2, 4}: each CTA owns 64 (GV=2) or 32 (GV=4) dv columns with 128t (4 warps) or 64t (2 warps).
//   Using 128t (4 warps x 16 dv = 64 dv/CTA -> GV=2 gives 64 CTAs on TP=2, 32 CTAs on TP=4, 16 CTAs on TP=8!).
//   Writes pre-norm O to `out_bf16`, followed by `glm53_kda_o_norm_sigmoid` (~0.04 ms/layer).
// grid: (H_local, 2, 1), block: 128
extern "C" __global__ __launch_bounds__(128, 2) void glm53_kda_prep_wy16_gv2(
        const __nv_bfloat16* __restrict__ q_raw,
        const __nv_bfloat16* __restrict__ k_raw,
        const __nv_bfloat16* __restrict__ v_raw,
        const __nv_bfloat16* __restrict__ fb_raw,
        const __nv_bfloat16* __restrict__ b_raw,
        const float* __restrict__ conv_q,
        const float* __restrict__ conv_k,
        const float* __restrict__ conv_v,
        const float* __restrict__ dt_bias,
        const float* __restrict__ a_log,
        __nv_bfloat16* __restrict__ conv_hist_q,
        __nv_bfloat16* __restrict__ conv_hist_k,
        __nv_bfloat16* __restrict__ conv_hist_v,
        float* __restrict__ rec_s,
        __nv_bfloat16* __restrict__ out_bf16,
        uint32_t M_tok, uint32_t H_local, float gate_lower_bound) {
    GLM53_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t gv = blockIdx.y; // 0 or 1
    if (h >= H_local || gv >= 2u) return;

    __shared__ Glm53KdaWy16Smem sm;

    const uint32_t tid   = threadIdx.x; // 0..127
    const uint32_t warp  = tid >> 5u;   // 0..3
    const uint32_t lane  = tid & 31u;
    const uint32_t g     = lane >> 2u;
    const uint32_t t     = lane & 3u;
    const uint32_t lm_id = lane >> 3u;
    const uint32_t lm_r  = lane & 7u;

    const uint32_t C     = H_local * 128u;
    const uint32_t h_off = h * 128u;
    const uint32_t dv_half = gv * 64u;
    const float exp_a    = expf(a_log[h]);
    constexpr float Q_SCALE = 0.08838834764831845f;

    float* st_gmem = rec_s + (size_t)h * 16384u;
    float s_reg[8][8];
    const uint32_t dv0 = dv_half + warp * 16u + g;
    const uint32_t dv1 = dv0 + 8u;
    #pragma unroll
    for (uint32_t kb = 0u; kb < 8u; ++kb) {
        const uint32_t dk_base = kb * 16u;
        // Load only our 64 dv cols (16 rows x 64 cols = 256 float4s -> 2 per thread)
        #pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t idx = tid + i * 128u; // 0..255
            const uint32_t r   = idx >> 4u;      // 0..15
            const uint32_t c4  = (idx & 15u) << 2u;
            const float4 fv = *reinterpret_cast<const float4*>(st_gmem + (size_t)(dk_base + r) * 128u + dv_half + c4);
            sm.u.s_stg[r][dv_half + c4 + 0u] = fv.x;
            sm.u.s_stg[r][dv_half + c4 + 1u] = fv.y;
            sm.u.s_stg[r][dv_half + c4 + 2u] = fv.z;
            sm.u.s_stg[r][dv_half + c4 + 3u] = fv.w;
        }
        __syncthreads();
        const uint32_t dka = 2u * t;
        const uint32_t dkb = dka + 8u;
        s_reg[kb][0] = sm.u.s_stg[dka     ][dv0];
        s_reg[kb][1] = sm.u.s_stg[dka + 1u][dv0];
        s_reg[kb][2] = sm.u.s_stg[dka     ][dv1];
        s_reg[kb][3] = sm.u.s_stg[dka + 1u][dv1];
        s_reg[kb][4] = sm.u.s_stg[dkb     ][dv0];
        s_reg[kb][5] = sm.u.s_stg[dkb + 1u][dv0];
        s_reg[kb][6] = sm.u.s_stg[dkb     ][dv1];
        s_reg[kb][7] = sm.u.s_stg[dkb + 1u][dv1];
        __syncthreads();
    }

    const uint32_t num_chunks = (M_tok + 15u) >> 4u;
    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t r0 = c * 16u;
        const uint32_t Lc = (r0 + 16u <= M_tok) ? 16u : (M_tok - r0);

        // 4 warps x 4 passes = 16 rows
        #pragma unroll
        for (uint32_t pass = 0u; pass < 4u; ++pass) {
            const uint32_t tr = warp + pass * 4u;
            if (tr < Lc) {
                const int32_t gr = (int32_t)(r0 + tr);
                float qv[4], kv[4], gv[4];
                float qsq = 0.0f, ksq = 0.0f;
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t d  = lane + k * 32u;
                    const uint32_t ch = h_off + d;
                    const float4 cqw = __ldg(reinterpret_cast<const float4*>(conv_q + (size_t)ch * 4u));
                    const float4 ckw = __ldg(reinterpret_cast<const float4*>(conv_k + (size_t)ch * 4u));
                    const float dtbw = __ldg(&dt_bias[ch]);
                    const float rq0 = glm53_wy16_fetch_tap(q_raw, conv_hist_q, gr - 3, C, ch);
                    const float rq1 = glm53_wy16_fetch_tap(q_raw, conv_hist_q, gr - 2, C, ch);
                    const float rq2 = glm53_wy16_fetch_tap(q_raw, conv_hist_q, gr - 1, C, ch);
                    const float rq3 = __bfloat162float(q_raw[(size_t)gr * C + ch]);
                    const float yq  = fmaf(rq0, cqw.x, fmaf(rq1, cqw.y, fmaf(rq2, cqw.z, rq3 * cqw.w)));

                    const float rk0 = glm53_wy16_fetch_tap(k_raw, conv_hist_k, gr - 3, C, ch);
                    const float rk1 = glm53_wy16_fetch_tap(k_raw, conv_hist_k, gr - 2, C, ch);
                    const float rk2 = glm53_wy16_fetch_tap(k_raw, conv_hist_k, gr - 1, C, ch);
                    const float rk3 = __bfloat162float(k_raw[(size_t)gr * C + ch]);
                    const float yk  = fmaf(rk0, ckw.x, fmaf(rk1, ckw.y, fmaf(rk2, ckw.z, rk3 * ckw.w)));

                    qv[k] = __bfloat162float(__float2bfloat16_rn(yq / (1.0f + __expf(-yq))));
                    kv[k] = __bfloat162float(__float2bfloat16_rn(yk / (1.0f + __expf(-yk))));
                    qsq = fmaf(qv[k], qv[k], qsq);
                    ksq = fmaf(kv[k], kv[k], ksq);

                    const float fb = __bfloat162float(fb_raw[(size_t)gr * C + ch]) + dtbw;
                    if (gate_lower_bound < 0.0f) {
                        gv[k] = gate_lower_bound / (1.0f + __expf(-exp_a * fb));
                    } else {
                        const float sp = (fb > 20.0f) ? fb : log1pf(__expf(fb));
                        gv[k] = -exp_a * sp;
                    }
                }
                const float q_inv = rsqrtf(glm53_warp_sum(qsq) + 1e-6f) * Q_SCALE;
                const float k_inv = rsqrtf(glm53_warp_sum(ksq) + 1e-6f);
                const float b_val = 1.0f / (1.0f + __expf(-__bfloat162float(b_raw[(size_t)gr * H_local + h])));
                if (lane == 0u) sm.beta[tr] = b_val;
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t d = lane + k * 32u;
                    sm.q_dec[tr][d] = __float2bfloat16_rn(qv[k] * q_inv);
                    sm.k_end[tr][d] = __float2bfloat16_rn(kv[k] * k_inv);
                    sm.u.G[tr][d]   = gv[k];
                }
                #pragma unroll
                for (uint32_t k = 0u; k < 2u; ++k) {
                    const uint32_t d  = dv_half + lane + k * 32u;
                    const uint32_t ch = h_off + d;
                    const float4 cvw = __ldg(reinterpret_cast<const float4*>(conv_v + (size_t)ch * 4u));
                    const float rv0 = glm53_wy16_fetch_tap(v_raw, conv_hist_v, gr - 3, C, ch);
                    const float rv1 = glm53_wy16_fetch_tap(v_raw, conv_hist_v, gr - 2, C, ch);
                    const float rv2 = glm53_wy16_fetch_tap(v_raw, conv_hist_v, gr - 1, C, ch);
                    const float rv3 = __bfloat162float(v_raw[(size_t)gr * C + ch]);
                    const float yv  = fmaf(rv0, cvw.x, fmaf(rv1, cvw.y, fmaf(rv2, cvw.z, rv3 * cvw.w)));
                    const float vv  = __bfloat162float(__float2bfloat16_rn(yv / (1.0f + __expf(-yv))));
                    sm.u_buf[tr][d] = __float2bfloat16_rn(vv * b_val);
                }
            } else {
                if (lane == 0u) sm.beta[tr] = 0.0f;
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t d = lane + k * 32u;
                    sm.q_dec[tr][d] = __float2bfloat16_rn(0.0f);
                    sm.k_end[tr][d] = __float2bfloat16_rn(0.0f);
                    sm.u.G[tr][d]   = 0.0f;
                }
                #pragma unroll
                for (uint32_t k = 0u; k < 2u; ++k) {
                    sm.u_buf[tr][dv_half + lane + k * 32u] = __float2bfloat16_rn(0.0f);
                }
            }
        }
        __syncthreads();

        // Cumulative G + shifted operands (all 128 threads!)
        {
            float acc_g = 0.0f;
            #pragma unroll
            for (uint32_t tr = 0u; tr < 16u; ++tr) {
                acc_g += sm.u.G[tr][tid];
                sm.u.G[tr][tid] = acc_g;
            }
            const float g_mid  = sm.u.G[7][tid];
            const float g_last = sm.u.G[15][tid];
            sm.e_last[tid] = __expf(g_last);
            #pragma unroll
            for (uint32_t tr = 0u; tr < 16u; ++tr) {
                const float gtr   = sm.u.G[tr][tid];
                const float qn    = __bfloat162float(sm.q_dec[tr][tid]);
                const float kn    = __bfloat162float(sm.k_end[tr][tid]);
                const float b_val = sm.beta[tr];
                const float eg      = __expf(gtr);
                const float eg_mid  = __expf(gtr - g_mid);
                const float eg_neg  = __expf(g_mid - gtr);
                const float eg_end  = __expf(g_last - gtr);
                sm.q_dec[tr][tid] = __float2bfloat16_rn(qn * eg);
                sm.q_mid[tr][tid] = __float2bfloat16_rn(qn * eg_mid);
                sm.k_mid[tr][tid] = __float2bfloat16_rn(kn * eg_mid);
                sm.k_neg[tr][tid] = __float2bfloat16_rn(kn * eg_neg);
                sm.k_end[tr][tid] = __float2bfloat16_rn(kn * eg_end);
                sm.w_buf[tr][tid] = __float2bfloat16_rn((kn * eg) * b_val);
            }
        }
        __syncthreads();

        // L and M (warps 0 and 1)
        if (warp < 2u) {
            const uint32_t a_r = (lm_id & 1u) * 8u + lm_r;
            const uint32_t a_c = (lm_id >> 1u) * 8u;
            const uint32_t b_r = (lm_id >> 1u) * 8u + lm_r;
            const uint32_t b_c = (lm_id & 1u) * 8u;
            float d_lo[4] = {0.f, 0.f, 0.f, 0.f}, d_hi[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (uint32_t kb = 0u; kb < 8u; ++kb) {
                uint32_t a[4], b_lo[2], b_hi[2];
                const __nv_bfloat16* a_src = (warp == 0u) ? &sm.k_mid[a_r][kb * 16u + a_c]
                                                          : &sm.q_mid[a_r][kb * 16u + a_c];
                glm53_wy_ldmatrix_x4(a[0], a[1], a[2], a[3], a_src);
                glm53_wy_ldmatrix_x4(b_lo[0], b_lo[1], b_hi[0], b_hi[1], &sm.k_neg[b_r][kb * 16u + b_c]);
                glm53_wy16_mma_bf16(d_lo, a, b_lo);
                glm53_wy16_mma_bf16(d_hi, a, b_hi);
            }
            const uint32_t r_a = g, r_b = g + 8u, c_a = 2u * t, c_b = c_a + 8u;
            if (warp == 0u) {
                const float ba = sm.beta[r_a], bb = sm.beta[r_b];
                sm.L[r_a][c_a     ] = (r_a > c_a     ) ? d_lo[0] * ba : 0.0f;
                sm.L[r_a][c_a + 1u] = (r_a > c_a + 1u) ? d_lo[1] * ba : 0.0f;
                sm.L[r_b][c_a     ] = (r_b > c_a     ) ? d_lo[2] * bb : 0.0f;
                sm.L[r_b][c_a + 1u] = (r_b > c_a + 1u) ? d_lo[3] * bb : 0.0f;
                sm.L[r_a][c_b     ] = (r_a > c_b     ) ? d_hi[0] * ba : 0.0f;
                sm.L[r_a][c_b + 1u] = (r_a > c_b + 1u) ? d_hi[1] * ba : 0.0f;
                sm.L[r_b][c_b     ] = (r_b > c_b     ) ? d_hi[2] * bb : 0.0f;
                sm.L[r_b][c_b + 1u] = (r_b > c_b + 1u) ? d_hi[3] * bb : 0.0f;
            } else {
                sm.M_bf[r_a][c_a     ] = __float2bfloat16_rn((r_a >= c_a     ) ? d_lo[0] : 0.0f);
                sm.M_bf[r_a][c_a + 1u] = __float2bfloat16_rn((r_a >= c_a + 1u) ? d_lo[1] : 0.0f);
                sm.M_bf[r_b][c_a     ] = __float2bfloat16_rn((r_b >= c_a     ) ? d_lo[2] : 0.0f);
                sm.M_bf[r_b][c_a + 1u] = __float2bfloat16_rn((r_b >= c_a + 1u) ? d_lo[3] : 0.0f);
                sm.M_bf[r_a][c_b     ] = __float2bfloat16_rn((r_a >= c_b     ) ? d_hi[0] : 0.0f);
                sm.M_bf[r_a][c_b + 1u] = __float2bfloat16_rn((r_a >= c_b + 1u) ? d_hi[1] : 0.0f);
                sm.M_bf[r_b][c_b     ] = __float2bfloat16_rn((r_b >= c_b     ) ? d_hi[2] : 0.0f);
                sm.M_bf[r_b][c_b + 1u] = __float2bfloat16_rn((r_b >= c_b + 1u) ? d_hi[3] : 0.0f);
            }
        }
        __syncthreads();

        // 128-thread Neumann series (2 elements per thread: row i0 and row i0+8)
        {
            const uint32_t i0 = tid >> 4u; // 0..7
            const uint32_t jj = tid & 15u;
            #pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t ii = i0 + p * 8u;
                const float lij = sm.L[ii][jj];
                sm.T[ii][jj] = (ii == jj) ? 1.0f : ((ii > jj) ? -lij : 0.0f);
                sm.P[ii][jj] = (ii > jj) ? lij : 0.0f;
            }
            __syncthreads();
            #pragma unroll
            for (uint32_t st = 1u; st <= 4u; st <<= 1u) {
                #pragma unroll
                for (uint32_t p = 0u; p < 2u; ++p) {
                    const uint32_t ii = i0 + p * 8u;
                    float p2 = 0.0f;
                    if (ii >= jj + 2u * st) {
                        for (uint32_t kk = jj + st; kk + st <= ii; ++kk) p2 = fmaf(sm.P[ii][kk], sm.P[kk][jj], p2);
                    }
                    sm.M[ii][jj] = p2;
                }
                __syncthreads();
                #pragma unroll
                for (uint32_t p = 0u; p < 2u; ++p) sm.P[i0 + p * 8u][jj] = sm.M[i0 + p * 8u][jj];
                __syncthreads();
                #pragma unroll
                for (uint32_t p = 0u; p < 2u; ++p) {
                    const uint32_t ii = i0 + p * 8u;
                    float tn = sm.T[ii][jj];
                    if (ii >= jj + 2u * st) {
                        for (uint32_t kk = jj + 2u * st; kk <= ii; ++kk) tn = fmaf(sm.T[ii][kk], sm.P[kk][jj], tn);
                    }
                    sm.M[ii][jj] = tn;
                }
                __syncthreads();
                #pragma unroll
                for (uint32_t p = 0u; p < 2u; ++p) sm.T[i0 + p * 8u][jj] = sm.M[i0 + p * 8u][jj];
                __syncthreads();
            }
            sm.T_bf[i0     ][jj] = __float2bfloat16_rn(sm.T[i0     ][jj]);
            sm.T_bf[i0 + 8u][jj] = __float2bfloat16_rn(sm.T[i0 + 8u][jj]);
        }
        __syncthreads();

        // W_tilde (all 128 dk cols = 4 warps x 2 halves) and U_tilde (our 64 dv cols = 4 warps x 16)
        {
            const uint32_t a_r = (lm_id & 1u) * 8u + lm_r;
            const uint32_t a_c = (lm_id >> 1u) * 8u;
            uint32_t aT[4];
            glm53_wy_ldmatrix_x4(aT[0], aT[1], aT[2], aT[3], &sm.T_bf[a_r][a_c]);

            const uint32_t r_a = g, r_b = g + 8u;
            // W_tilde across all 128 dk cols (2 tiles of 16 cols per warp)
            float wt0_lo[4] = {0.f,0.f,0.f,0.f}, wt0_hi[4] = {0.f,0.f,0.f,0.f};
            float wt1_lo[4] = {0.f,0.f,0.f,0.f}, wt1_hi[4] = {0.f,0.f,0.f,0.f};
            {
                uint32_t b0_lo[2], b0_hi[2], b1_lo[2], b1_hi[2];
                const uint32_t wcol0 = warp * 16u;
                const uint32_t wcol1 = 64u + warp * 16u;
                glm53_wy_ldmatrix_x4_trans(b0_lo[0], b0_lo[1], b0_hi[0], b0_hi[1], &sm.w_buf[a_r][wcol0 + a_c]);
                glm53_wy_ldmatrix_x4_trans(b1_lo[0], b1_lo[1], b1_hi[0], b1_hi[1], &sm.w_buf[a_r][wcol1 + a_c]);
                glm53_wy16_mma_bf16(wt0_lo, aT, b0_lo); glm53_wy16_mma_bf16(wt0_hi, aT, b0_hi);
                glm53_wy16_mma_bf16(wt1_lo, aT, b1_lo); glm53_wy16_mma_bf16(wt1_hi, aT, b1_hi);
            }
            const uint32_t vcol = dv_half + warp * 16u;
            float ut_lo[4] = {0.f,0.f,0.f,0.f}, ut_hi[4] = {0.f,0.f,0.f,0.f};
            {
                uint32_t bu_lo[2], bu_hi[2];
                glm53_wy_ldmatrix_x4_trans(bu_lo[0], bu_lo[1], bu_hi[0], bu_hi[1], &sm.u_buf[a_r][vcol + a_c]);
                glm53_wy16_mma_bf16(ut_lo, aT, bu_lo); glm53_wy16_mma_bf16(ut_hi, aT, bu_hi);
            }
            __syncthreads();

            const uint32_t wc0_a = warp * 16u + 2u * t, wc0_b = wc0_a + 8u;
            const uint32_t wc1_a = wc0_a + 64u,         wc1_b = wc0_b + 64u;
            sm.w_buf[r_a][wc0_a     ] = __float2bfloat16_rn(wt0_lo[0]);
            sm.w_buf[r_a][wc0_a + 1u] = __float2bfloat16_rn(wt0_lo[1]);
            sm.w_buf[r_b][wc0_a     ] = __float2bfloat16_rn(wt0_lo[2]);
            sm.w_buf[r_b][wc0_a + 1u] = __float2bfloat16_rn(wt0_lo[3]);
            sm.w_buf[r_a][wc0_b     ] = __float2bfloat16_rn(wt0_hi[0]);
            sm.w_buf[r_a][wc0_b + 1u] = __float2bfloat16_rn(wt0_hi[1]);
            sm.w_buf[r_b][wc0_b     ] = __float2bfloat16_rn(wt0_hi[2]);
            sm.w_buf[r_b][wc0_b + 1u] = __float2bfloat16_rn(wt0_hi[3]);
            sm.w_buf[r_a][wc1_a     ] = __float2bfloat16_rn(wt1_lo[0]);
            sm.w_buf[r_a][wc1_a + 1u] = __float2bfloat16_rn(wt1_lo[1]);
            sm.w_buf[r_b][wc1_a     ] = __float2bfloat16_rn(wt1_lo[2]);
            sm.w_buf[r_b][wc1_a + 1u] = __float2bfloat16_rn(wt1_lo[3]);
            sm.w_buf[r_a][wc1_b     ] = __float2bfloat16_rn(wt1_hi[0]);
            sm.w_buf[r_a][wc1_b + 1u] = __float2bfloat16_rn(wt1_hi[1]);
            sm.w_buf[r_b][wc1_b     ] = __float2bfloat16_rn(wt1_hi[2]);
            sm.w_buf[r_b][wc1_b + 1u] = __float2bfloat16_rn(wt1_hi[3]);
            __syncthreads();

            float yw_lo[4] = {0.f,0.f,0.f,0.f}, yw_hi[4] = {0.f,0.f,0.f,0.f};
            float yq_lo[4] = {0.f,0.f,0.f,0.f}, yq_hi[4] = {0.f,0.f,0.f,0.f};
            #pragma unroll
            for (uint32_t kb = 0u; kb < 8u; ++kb) {
                uint32_t aw[4], aq[4];
                glm53_wy_ldmatrix_x4(aw[0], aw[1], aw[2], aw[3], &sm.w_buf[a_r][kb * 16u + a_c]);
                glm53_wy_ldmatrix_x4(aq[0], aq[1], aq[2], aq[3], &sm.q_dec[a_r][kb * 16u + a_c]);
                uint32_t bs_lo[2], bs_hi[2];
                bs_lo[0] = glm53_wy16_pack_bf16x2(s_reg[kb][0], s_reg[kb][1]);
                bs_lo[1] = glm53_wy16_pack_bf16x2(s_reg[kb][4], s_reg[kb][5]);
                bs_hi[0] = glm53_wy16_pack_bf16x2(s_reg[kb][2], s_reg[kb][3]);
                bs_hi[1] = glm53_wy16_pack_bf16x2(s_reg[kb][6], s_reg[kb][7]);
                glm53_wy16_mma_bf16(yw_lo, aw, bs_lo); glm53_wy16_mma_bf16(yw_hi, aw, bs_hi);
                glm53_wy16_mma_bf16(yq_lo, aq, bs_lo); glm53_wy16_mma_bf16(yq_hi, aq, bs_hi);
            }

            const uint32_t vc_a = vcol + 2u * t, vc_b = vc_a + 8u;
            sm.u_buf[r_a][vc_a     ] = __float2bfloat16_rn((r_a < Lc) ? (ut_lo[0] - yw_lo[0]) : 0.0f);
            sm.u_buf[r_a][vc_a + 1u] = __float2bfloat16_rn((r_a < Lc) ? (ut_lo[1] - yw_lo[1]) : 0.0f);
            sm.u_buf[r_b][vc_a     ] = __float2bfloat16_rn((r_b < Lc) ? (ut_lo[2] - yw_lo[2]) : 0.0f);
            sm.u_buf[r_b][vc_a + 1u] = __float2bfloat16_rn((r_b < Lc) ? (ut_lo[3] - yw_lo[3]) : 0.0f);
            sm.u_buf[r_a][vc_b     ] = __float2bfloat16_rn((r_a < Lc) ? (ut_hi[0] - yw_hi[0]) : 0.0f);
            sm.u_buf[r_a][vc_b + 1u] = __float2bfloat16_rn((r_a < Lc) ? (ut_hi[1] - yw_hi[1]) : 0.0f);
            sm.u_buf[r_b][vc_b     ] = __float2bfloat16_rn((r_b < Lc) ? (ut_hi[2] - yw_hi[2]) : 0.0f);
            sm.u_buf[r_b][vc_b + 1u] = __float2bfloat16_rn((r_b < Lc) ? (ut_hi[3] - yw_hi[3]) : 0.0f);
            __syncthreads();

            uint32_t aM[4], bd_lo[2], bd_hi[2];
            glm53_wy_ldmatrix_x4(aM[0], aM[1], aM[2], aM[3], &sm.M_bf[a_r][a_c]);
            glm53_wy_ldmatrix_x4_trans(bd_lo[0], bd_lo[1], bd_hi[0], bd_hi[1], &sm.u_buf[a_r][vcol + a_c]);
            glm53_wy16_mma_bf16(yq_lo, aM, bd_lo);
            glm53_wy16_mma_bf16(yq_hi, aM, bd_hi);

            // Write pre-norm BF16 output slice directly to out_bf16 (glm53_kda_o_norm_sigmoid follows)
            if (r_a < Lc) {
                const size_t base_a = (size_t)(r0 + r_a) * C + h_off;
                *reinterpret_cast<uint32_t*>(out_bf16 + base_a + vc_a) = glm53_wy16_pack_bf16x2(yq_lo[0], yq_lo[1]);
                *reinterpret_cast<uint32_t*>(out_bf16 + base_a + vc_b) = glm53_wy16_pack_bf16x2(yq_hi[0], yq_hi[1]);
            }
            if (r_b < Lc) {
                const size_t base_b = (size_t)(r0 + r_b) * C + h_off;
                *reinterpret_cast<uint32_t*>(out_bf16 + base_b + vc_a) = glm53_wy16_pack_bf16x2(yq_lo[2], yq_lo[3]);
                *reinterpret_cast<uint32_t*>(out_bf16 + base_b + vc_b) = glm53_wy16_pack_bf16x2(yq_hi[2], yq_hi[3]);
            }

            const uint32_t dt_r = (lm_id >> 1u) * 8u + lm_r;
            const uint32_t dt_c = (lm_id & 1u) * 8u;
            uint32_t aDt[4];
            glm53_wy_ldmatrix_x4_trans(aDt[0], aDt[1], aDt[2], aDt[3], &sm.u_buf[dt_r][vcol + dt_c]);
            #pragma unroll
            for (uint32_t kb = 0u; kb < 8u; ++kb) {
                const uint32_t dka = kb * 16u + 2u * t;
                const uint32_t dkb = dka + 8u;
                const float e0 = sm.e_last[dka     ], e1 = sm.e_last[dka + 1u];
                const float e2 = sm.e_last[dkb     ], e3 = sm.e_last[dkb + 1u];
                s_reg[kb][0] *= e0; s_reg[kb][1] *= e1; s_reg[kb][2] *= e0; s_reg[kb][3] *= e1;
                s_reg[kb][4] *= e2; s_reg[kb][5] *= e3; s_reg[kb][6] *= e2; s_reg[kb][7] *= e3;
                uint32_t bk_lo[2], bk_hi[2];
                glm53_wy_ldmatrix_x4_trans(bk_lo[0], bk_lo[1], bk_hi[0], bk_hi[1], &sm.k_end[a_r][kb * 16u + a_c]);
                float d0[4] = {s_reg[kb][0], s_reg[kb][1], s_reg[kb][2], s_reg[kb][3]};
                float d1[4] = {s_reg[kb][4], s_reg[kb][5], s_reg[kb][6], s_reg[kb][7]};
                glm53_wy16_mma_bf16(d0, aDt, bk_lo);
                glm53_wy16_mma_bf16(d1, aDt, bk_hi);
                s_reg[kb][0] = d0[0]; s_reg[kb][1] = d0[1]; s_reg[kb][2] = d0[2]; s_reg[kb][3] = d0[3];
                s_reg[kb][4] = d1[0]; s_reg[kb][5] = d1[1]; s_reg[kb][6] = d1[2]; s_reg[kb][7] = d1[3];
            }
        }
        __syncthreads();
    }

    // Write back our 64 dv cols of S
    #pragma unroll
    for (uint32_t kb = 0u; kb < 8u; ++kb) {
        const uint32_t dk_base = kb * 16u;
        const uint32_t dka = 2u * t, dkb = dka + 8u;
        sm.u.s_stg[dka     ][dv0] = s_reg[kb][0];
        sm.u.s_stg[dka + 1u][dv0] = s_reg[kb][1];
        sm.u.s_stg[dka     ][dv1] = s_reg[kb][2];
        sm.u.s_stg[dka + 1u][dv1] = s_reg[kb][3];
        sm.u.s_stg[dkb     ][dv0] = s_reg[kb][4];
        sm.u.s_stg[dkb + 1u][dv0] = s_reg[kb][5];
        sm.u.s_stg[dkb     ][dv1] = s_reg[kb][6];
        sm.u.s_stg[dkb + 1u][dv1] = s_reg[kb][7];
        __syncthreads();
        #pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t idx = tid + i * 128u;
            const uint32_t r   = idx >> 4u;
            const uint32_t c4  = (idx & 15u) << 2u;
            const float4 fv = make_float4(
                sm.u.s_stg[r][dv_half + c4 + 0u], sm.u.s_stg[r][dv_half + c4 + 1u],
                sm.u.s_stg[r][dv_half + c4 + 2u], sm.u.s_stg[r][dv_half + c4 + 3u]);
            *reinterpret_cast<float4*>(st_gmem + (size_t)(dk_base + r) * 128u + dv_half + c4) = fv;
        }
        __syncthreads();
    }

    // Note: conv_hist update is performed right after via `glm53_kda_wy_update_conv_hist`
    // so gv=0 and gv=1 CTAs never race on reading initial conv_hist for chunk 0!
}

// =============================================================================
// Milestone 1: SpecTree-Aware 2-Slot DFS Tree-KDA (`glm53_kda_tree_dfs_decode`)
//              + Single-Launch Multi-Layer Deferred-Journal Path Commit (`glm53_kda_commit_tree_path_all`)
//
//   - Grid `(4, H_local, 1)`, Block `(128, 1, 1)`, Dynamic SMEM `nslots * 16384` (32,768 B for nslots=2).
//   - Composes cleanly with Wave 7A Deferred KDA Journal (`j_len_ptr` dynamic, CUDA-graph safe!):
//       1. Replays committed deferred journal `[0..j_len)` into register state `s_cur[32]`
//       2. Runs tree-causal 4-tap conv1d + SiLU (walking `parents`) + saves `snap_{q,k,v}[r]`
//       3. Executes zero-recomputation 2-slot SMEM DFS over `M <= 16` tree nodes (`state` READ-ONLY!),
//          emitting per-node rank-1 records into `j_{sk,sg,delta}[j_len + r]` and raw `o = S^T @ q` into `out_bf16`
//       4. Caller runs existing `glm53_kda_o_norm_sigmoid` immediately after (exact parity, 0 arrival race!)
//   - On commit, `glm53_kda_commit_tree_path_all` compacts accepted topological `path[0..path_len]`
//     in-place inside the deferred journal (`j_start + path[k] -> j_start + k`) + restores `conv_{q,k,v}`
//     from `snap[path[path_len-1]]` across all `n_kda` layers in ONE launch (~15 us, ZERO `rec_s` writes!).
// =============================================================================

static constexpr uint32_t GLM53_DFS_MAX_M       = 16u;
static constexpr uint32_t GLM53_DFS_ROOT        = 16u;
static constexpr uint32_t GLM53_DFS_MAX_SLOTS   = 2u;
static constexpr uint32_t GLM53_DFS_SLOT_F32    = 4096u; // 128 k-rows * 32 v-cols
static constexpr uint32_t GLM53_DFS_MAX_OPS     = 192u;
static constexpr uint8_t  GLM53_DFS_SLOT_NONE   = 0xFFu;
static constexpr uint8_t  GLM53_DFS_SLOT_ROOT   = 0xFEu;
static constexpr uint8_t  GLM53_DFS_SLOT_RECOMP = 0xFDu;

enum : uint32_t {
    GLM53_DFS_OP_STEP    = 0u,
    GLM53_DFS_OP_EMIT    = 1u,
    GLM53_DFS_OP_LEAF    = 2u,
    GLM53_DFS_OP_SAVE    = 3u,
    GLM53_DFS_OP_RESTORE = 4u,
    GLM53_DFS_OP_ROOT    = 5u,
};

struct Glm53DfsBuild {
    uint32_t kids[GLM53_DFS_MAX_M + 1];
    uint32_t size[GLM53_DFS_MAX_M + 1];
    uint32_t rem[GLM53_DFS_MAX_M + 1];
    uint8_t  node[GLM53_DFS_MAX_M + 1];
    uint8_t  slot[GLM53_DFS_MAX_M + 1];
    uint8_t  dirty[GLM53_DFS_MAX_M + 1];
    uint8_t  path[GLM53_DFS_MAX_M];
};

struct Glm53DfsShared {
    float    q[GLM53_DFS_MAX_M][128];
    float    k[GLM53_DFS_MAX_M][128];
    float    dec[GLM53_DFS_MAX_M][128];
    float    v[GLM53_DFS_MAX_M][32];
    float    part[4][33];
    float    y[4][33];
    float    tmp_k[128];
    float    tmp_g[128];
    float    tmp_d[32];
    float    red_q[GLM53_DFS_MAX_M][4];
    float    red_k[GLM53_DFS_MAX_M][4];
    float    q_inv[GLM53_DFS_MAX_M];
    float    k_inv[GLM53_DFS_MAX_M];
    float    rate[GLM53_DFS_MAX_M];
    int32_t  par[GLM53_DFS_MAX_M];
    uint32_t n_ops;
    Glm53DfsBuild b;
    uint8_t  ops[GLM53_DFS_MAX_OPS];
};

__device__ __forceinline__ void glm53_dfs_push_op(Glm53DfsShared& sm, uint32_t& n, uint32_t kind, uint32_t x) {
    if (n < GLM53_DFS_MAX_OPS) sm.ops[n] = (uint8_t)((kind << 4u) | (x & 15u));
    n++;
}

__device__ __forceinline__ uint32_t glm53_dfs_pick(uint32_t rem, const Glm53DfsBuild& b) {
    uint32_t best = 0u, best_key = 0xFFFFFFFFu;
    for (uint32_t m = rem; m; m &= m - 1u) {
        const uint32_t c = (uint32_t)__ffs((int)m) - 1u;
        const uint32_t key = b.kids[c] ? b.size[c] : 0u;
        if (key < best_key) { best_key = key; best = c; }
    }
    return best;
}

__device__ __forceinline__ void glm53_dfs_restore_ops(Glm53DfsShared& sm, uint32_t& n, uint32_t u, uint8_t slot) {
    if (slot == GLM53_DFS_SLOT_ROOT) { glm53_dfs_push_op(sm, n, GLM53_DFS_OP_ROOT, 0u); return; }
    if (slot < GLM53_DFS_MAX_SLOTS)  { glm53_dfs_push_op(sm, n, GLM53_DFS_OP_RESTORE, slot); return; }
    uint32_t len = 0u;
    for (int32_t c = (int32_t)u; c >= 0; c = sm.par[c]) sm.b.path[len++] = (uint8_t)c;
    glm53_dfs_push_op(sm, n, GLM53_DFS_OP_ROOT, 0u);
    while (len) glm53_dfs_push_op(sm, n, GLM53_DFS_OP_STEP, sm.b.path[--len]);
}

__device__ __forceinline__ void glm53_dfs_build_schedule(Glm53DfsShared& sm, uint32_t M, uint32_t nslots) {
    Glm53DfsBuild& b = sm.b;
    for (uint32_t u = 0u; u <= GLM53_DFS_ROOT; ++u) { b.kids[u] = 0u; b.size[u] = 1u; }
    for (uint32_t r = 0u; r < M; ++r) {
        const int32_t p = sm.par[r];
        b.kids[p < 0 ? GLM53_DFS_ROOT : (uint32_t)p] |= (1u << r);
    }
    for (uint32_t r = M; r-- > 0u;) {
        const int32_t p = sm.par[r];
        b.size[p < 0 ? GLM53_DFS_ROOT : (uint32_t)p] += b.size[r];
    }
    uint32_t n = 0u, sp = 1u;
    uint32_t free_slots = (nslots > 0u) ? ((1u << min(nslots, GLM53_DFS_MAX_SLOTS)) - 1u) : 0u;
    b.node[0] = (uint8_t)GLM53_DFS_ROOT;
    b.rem[0] = b.kids[GLM53_DFS_ROOT];
    b.slot[0] = GLM53_DFS_SLOT_NONE;
    b.dirty[0] = 0u;
    while (sp) {
        const uint32_t f = sp - 1u, u = b.node[f];
        if (!b.rem[f]) { sp--; continue; }
        const uint32_t c = glm53_dfs_pick(b.rem[f], b);
        b.rem[f] &= ~(1u << c);
        const bool last = (b.rem[f] == 0u);
        const bool leaf = (b.kids[c] == 0u);
        if (b.dirty[f]) {
            glm53_dfs_restore_ops(sm, n, u, b.slot[f]);
            b.dirty[f] = 0u;
            if (last && b.slot[f] < GLM53_DFS_MAX_SLOTS) {
                free_slots |= (1u << b.slot[f]);
                b.slot[f] = GLM53_DFS_SLOT_NONE;
            }
        }
        if (leaf && !last) {
            glm53_dfs_push_op(sm, n, GLM53_DFS_OP_LEAF, c);
            continue;
        }
        if (!last) {
            if (b.slot[f] == GLM53_DFS_SLOT_NONE) {
                if (u == GLM53_DFS_ROOT) {
                    b.slot[f] = GLM53_DFS_SLOT_ROOT;
                } else if (free_slots) {
                    const uint32_t s = (uint32_t)__ffs((int)free_slots) - 1u;
                    free_slots &= ~(1u << s);
                    b.slot[f] = (uint8_t)s;
                    glm53_dfs_push_op(sm, n, GLM53_DFS_OP_SAVE, s);
                } else {
                    b.slot[f] = GLM53_DFS_SLOT_RECOMP;
                }
            }
            b.dirty[f] = 1u;
        }
        glm53_dfs_push_op(sm, n, GLM53_DFS_OP_EMIT, c);
        if (!leaf) {
            b.node[sp] = (uint8_t)c;
            b.rem[sp] = b.kids[c];
            b.slot[sp] = GLM53_DFS_SLOT_NONE;
            b.dirty[sp] = 0u;
            sp++;
        }
    }
    sm.n_ops = (n < GLM53_DFS_MAX_OPS) ? n : GLM53_DFS_MAX_OPS;
}

__device__ __forceinline__ void glm53_dfs_load_root_with_journal(
        Glm53DfsShared& sm, float (&s_cur)[32],
        const float* __restrict__ S_root,
        const float* __restrict__ j_sk,
        const float* __restrict__ j_sg,
        const float* __restrict__ j_delta,
        int j_len, uint32_t C, uint32_t h, uint32_t dv_base,
        uint32_t tid, uint32_t warp, uint32_t lane) {
    const uint32_t col = dv_base + lane;
    #pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        const uint32_t kr = warp + (i << 2u);
        s_cur[i] = S_root[(size_t)kr * 128u + col];
    }
    for (int j = 0; j < j_len; ++j) {
        const size_t joff = (size_t)j * (size_t)C + (size_t)h * 128u;
        sm.tmp_k[tid] = j_sk[joff + tid];
        sm.tmp_g[tid] = j_sg[joff + tid];
        if (tid < 32u) {
            sm.tmp_d[tid] = j_delta[joff + dv_base + tid];
        }
        __syncthreads();
        const float delta = sm.tmp_d[lane];
        #pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            const uint32_t kr = warp + (i << 2u);
            s_cur[i] = fmaf(sm.tmp_k[kr], delta, s_cur[i] * sm.tmp_g[kr]);
        }
        __syncthreads();
    }
}

template <uint32_t Mode>
__device__ __forceinline__ void glm53_dfs_step(
        Glm53DfsShared& sm, uint32_t node, float (&s_cur)[32],
        uint32_t warp, uint32_t lane,
        __nv_bfloat16* out_row, float* log_delta_row) {
    const float rate = sm.rate[node];
    float pred_p = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        const uint32_t kr = warp + (i << 2u);
        const float sd = s_cur[i] * sm.dec[node][kr];
        if (Mode != GLM53_DFS_OP_LEAF) s_cur[i] = sd;
        pred_p = fmaf(sd, sm.k[node][kr], pred_p);
    }
    sm.part[warp][lane] = pred_p;
    __syncthreads();

    const float pred_v = (sm.part[0][lane] + sm.part[1][lane]) + (sm.part[2][lane] + sm.part[3][lane]);
    const float dv = rate * (sm.v[node][lane] - pred_v);
    if (Mode != GLM53_DFS_OP_STEP && warp == 0u && log_delta_row != nullptr) {
        log_delta_row[lane] = dv;
    }

    if (Mode == GLM53_DFS_OP_STEP) {
        #pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            const uint32_t kr = warp + (i << 2u);
            s_cur[i] = fmaf(sm.k[node][kr], dv, s_cur[i]);
        }
    } else {
        float y_p = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            const uint32_t kr = warp + (i << 2u);
            float s_new;
            if (Mode == GLM53_DFS_OP_LEAF) {
                s_new = fmaf(sm.k[node][kr], dv, s_cur[i] * sm.dec[node][kr]);
            } else {
                s_new = fmaf(sm.k[node][kr], dv, s_cur[i]);
                s_cur[i] = s_new;
            }
            y_p = fmaf(s_new, sm.q[node][kr], y_p);
        }
        sm.y[warp][lane] = y_p;
        __syncthreads();
        if (warp == 0u) {
            const float y_val = (sm.y[0][lane] + sm.y[1][lane]) + (sm.y[2][lane] + sm.y[3][lane]);
            out_row[lane] = __float2bfloat16_rn(y_val);
        }
    }
    __syncthreads();
}

// Grid: (4, H_local, 1), Block: (128, 1, 1), Dynamic SMEM: `nslots * 16384` (32,768 B for nslots=2)
extern "C" __global__ __launch_bounds__(128) void glm53_kda_tree_dfs_decode(
        const __nv_bfloat16* __restrict__ q_raw,      // [M, C]
        const __nv_bfloat16* __restrict__ k_raw,      // [M, C]
        const __nv_bfloat16* __restrict__ v_raw,      // [M, C]
        const __nv_bfloat16* __restrict__ raw_f,      // [M, C]
        const __nv_bfloat16* __restrict__ raw_beta,   // [M, H_local]
        const float* __restrict__ w_conv_q,           // [C, 4] F32
        const float* __restrict__ w_conv_k,           // [C, 4] F32
        const float* __restrict__ w_conv_v,           // [C, 4] F32
        const float* __restrict__ A_log,              // [H_local] F32
        const float* __restrict__ dt_bias,            // [H_local, 128] F32
        const __nv_bfloat16* __restrict__ conv_q,     // [3, C] BF16 (READ-ONLY!)
        const __nv_bfloat16* __restrict__ conv_k,     // [3, C] BF16 (READ-ONLY!)
        const __nv_bfloat16* __restrict__ conv_v,     // [3, C] BF16 (READ-ONLY!)
        const float* __restrict__ state,              // [H_local, 128, 128] F32 (READ-ONLY!)
        __nv_bfloat16* __restrict__ snap_q,           // [M, 3, C] BF16
        __nv_bfloat16* __restrict__ snap_k,           // [M, 3, C] BF16
        __nv_bfloat16* __restrict__ snap_v,           // [M, 3, C] BF16
        float* __restrict__ j_sk,                     // [JCAP, C] F32 (per-layer journal slice)
        float* __restrict__ j_sg,                     // [JCAP, C] F32
        float* __restrict__ j_delta,                  // [JCAP, C] F32
        const int* __restrict__ j_len_ptr,            // [1] committed journal entries before this round
        __nv_bfloat16* __restrict__ out_bf16,         // [M, C] BF16 (raw KDA output before o_norm_sigmoid)
        const int32_t* __restrict__ parents,          // optional [M] (nullptr => linear chain)
        int M_in, int H_local, float gate_lower_bound, int nslots) {
    GLM53_PDL_ENTRY();
    const uint32_t vs = blockIdx.x; // 0..3
    const uint32_t h  = blockIdx.y; // 0..H_local-1
    if (vs >= 4u || (int)h >= H_local || M_in <= 0) return;
    const uint32_t M = ((uint32_t)M_in <= GLM53_DFS_MAX_M) ? (uint32_t)M_in : GLM53_DFS_MAX_M;
    const uint32_t C = (uint32_t)H_local * 128u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t dv_base = vs * 32u;
    const uint32_t ch = h * 128u + tid;
    const bool lead = (vs == 0u);
    const int j_len = (j_len_ptr != nullptr) ? j_len_ptr[0] : 0;

    extern __shared__ float ck_base[];
    __shared__ Glm53DfsShared sm;

    if (tid < M) {
        const int32_t p = (parents != nullptr) ? parents[tid] : ((int32_t)tid - 1);
        sm.par[tid] = (p >= 0 && p < (int32_t)tid) ? p : -1;
    }
    __syncthreads();

    if (tid == 0u) {
        glm53_dfs_build_schedule(sm, M, (uint32_t)max(nslots, 0));
    }

    // Phase 1: Tree-aware causal conv1d + SiLU (+ BF16 round parity) + L2 norm + decay + rate
    const size_t c4 = (size_t)ch * 4u;
    const float wq0 = w_conv_q[c4 + 0u], wq1 = w_conv_q[c4 + 1u], wq2 = w_conv_q[c4 + 2u], wq3 = w_conv_q[c4 + 3u];
    const float wk0 = w_conv_k[c4 + 0u], wk1 = w_conv_k[c4 + 1u], wk2 = w_conv_k[c4 + 2u], wk3 = w_conv_k[c4 + 3u];
    const float wv0 = w_conv_v[c4 + 0u], wv1 = w_conv_v[c4 + 1u], wv2 = w_conv_v[c4 + 2u], wv3 = w_conv_v[c4 + 3u];
    const float dtb = dt_bias[ch];
    const float a_exp = expf(A_log[h]);

    for (uint32_t r = 0u; r < M; ++r) {
        float hq[3], hk[3], hv[3];
        int32_t cur = sm.par[r];
        int32_t upper = (int32_t)r;
        int32_t hist_pos = 2;
        #pragma unroll
        for (int32_t lag = 2; lag >= 0; --lag) {
            if (cur >= 0 && cur < upper) {
                const size_t co = (size_t)cur * C + ch;
                hq[lag] = __bfloat162float(q_raw[co]);
                hk[lag] = __bfloat162float(k_raw[co]);
                hv[lag] = __bfloat162float(v_raw[co]);
                upper = cur;
                cur = sm.par[cur];
            } else {
                const size_t ho = (size_t)hist_pos * C + ch;
                hq[lag] = __bfloat162float(conv_q[ho]);
                hk[lag] = __bfloat162float(conv_k[ho]);
                hv[lag] = __bfloat162float(conv_v[ho]);
                hist_pos--;
            }
        }
        const size_t ro = (size_t)r * C + ch;
        const __nv_bfloat16 rq_bf = q_raw[ro];
        const __nv_bfloat16 rk_bf = k_raw[ro];
        const __nv_bfloat16 rv_bf = v_raw[ro];
        const float rq = __bfloat162float(rq_bf);
        const float rk = __bfloat162float(rk_bf);
        const float rv = __bfloat162float(rv_bf);

        if (lead && snap_q != nullptr) {
            const size_t so = (size_t)r * 3u * C + ch;
            snap_q[so + 0u * C] = __float2bfloat16_rn(hq[1]);
            snap_q[so + 1u * C] = __float2bfloat16_rn(hq[2]);
            snap_q[so + 2u * C] = rq_bf;
            snap_k[so + 0u * C] = __float2bfloat16_rn(hk[1]);
            snap_k[so + 1u * C] = __float2bfloat16_rn(hk[2]);
            snap_k[so + 2u * C] = rk_bf;
            snap_v[so + 0u * C] = __float2bfloat16_rn(hv[1]);
            snap_v[so + 1u * C] = __float2bfloat16_rn(hv[2]);
            snap_v[so + 2u * C] = rv_bf;
        }

        const float yq = fmaf(hq[0], wq0, fmaf(hq[1], wq1, fmaf(hq[2], wq2, rq * wq3)));
        const float yk = fmaf(hk[0], wk0, fmaf(hk[1], wk1, fmaf(hk[2], wk2, rk * wk3)));
        const float yv = fmaf(hv[0], wv0, fmaf(hv[1], wv1, fmaf(hv[2], wv2, rv * wv3)));
        const float qv = __bfloat162float(__float2bfloat16_rn(yq / (1.0f + expf(-yq))));
        const float kv = __bfloat162float(__float2bfloat16_rn(yk / (1.0f + expf(-yk))));
        const float vv = __bfloat162float(__float2bfloat16_rn(yv / (1.0f + expf(-yv))));

        const float qsq = glm53_warp_sum(qv * qv);
        const float ksq = glm53_warp_sum(kv * kv);
        if (lane == 0u) {
            sm.red_q[r][warp] = qsq;
            sm.red_k[r][warp] = ksq;
        }

        const float fv = __bfloat162float(raw_f[ro]) + dtb;
        float g_val;
        if (gate_lower_bound < 0.0f) {
            g_val = gate_lower_bound / (1.0f + expf(-a_exp * fv));
        } else {
            const float sp = (fv > 20.0f) ? fv : log1pf(expf(fv));
            g_val = -a_exp * sp;
        }
        const float dec_out = expf(g_val);
        sm.q[r][tid] = qv;
        sm.k[r][tid] = kv;
        sm.dec[r][tid] = dec_out;
        if (warp == vs) sm.v[r][lane] = vv;
        if (tid == 0u) {
            sm.rate[r] = 1.0f / (1.0f + expf(-__bfloat162float(raw_beta[(size_t)r * (uint32_t)H_local + h])));
        }
        if (lead && j_sg != nullptr) {
            j_sg[(size_t)(j_len + (int)r) * C + ch] = dec_out;
        }
    }
    __syncthreads();

    const float q_scale = 0.08838834764831845f; // 128^-0.5
    for (uint32_t r = warp; r < M; r += 4u) {
        float tq = (lane < 4u) ? sm.red_q[r][lane] : 0.0f;
        float tk = (lane < 4u) ? sm.red_k[r][lane] : 0.0f;
        tq = glm53_warp_sum(tq);
        tk = glm53_warp_sum(tk);
        if (lane == 0u) {
            sm.q_inv[r] = rsqrtf(tq + 1e-6f) * q_scale;
            sm.k_inv[r] = rsqrtf(tk + 1e-6f);
        }
    }
    __syncthreads();

    for (uint32_t r = 0u; r < M; ++r) {
        const float q_out = sm.q[r][tid] * sm.q_inv[r];
        const float k_out = sm.k[r][tid] * sm.k_inv[r];
        sm.q[r][tid] = q_out;
        sm.k[r][tid] = k_out;
        if (lead && j_sk != nullptr) {
            j_sk[(size_t)(j_len + (int)r) * C + ch] = k_out;
        }
    }
    __syncthreads();

    // Phase 2: Load `state` + replay committed deferred journal `[0..j_len)` -> 2-slot SMEM DFS
    const float* S_root = state + (size_t)h * 16384u;
    float s_cur[32];
    glm53_dfs_load_root_with_journal(
        sm, s_cur, S_root, j_sk, j_sg, j_delta, j_len, C, h, dv_base, tid, warp, lane);

    const uint32_t n_ops = sm.n_ops;
    for (uint32_t oi = 0u; oi < n_ops; ++oi) {
        const uint32_t op = sm.ops[oi];
        const uint32_t kind = op >> 4u;
        const uint32_t x = op & 15u;
        const size_t row_off = (size_t)x * C + h * 128u + dv_base;
        const size_t j_row_off = (size_t)(j_len + (int)x) * C + h * 128u + dv_base;
        __nv_bfloat16* out_row = out_bf16 + row_off;
        float* ld_row = (j_delta != nullptr) ? (j_delta + j_row_off) : nullptr;
        if (kind == GLM53_DFS_OP_EMIT) {
            glm53_dfs_step<GLM53_DFS_OP_EMIT>(sm, x, s_cur, warp, lane, out_row, ld_row);
        } else if (kind == GLM53_DFS_OP_LEAF) {
            glm53_dfs_step<GLM53_DFS_OP_LEAF>(sm, x, s_cur, warp, lane, out_row, ld_row);
        } else if (kind == GLM53_DFS_OP_STEP) {
            glm53_dfs_step<GLM53_DFS_OP_STEP>(sm, x, s_cur, warp, lane, out_row, nullptr);
        } else if (kind == GLM53_DFS_OP_SAVE) {
            float* ck = ck_base + (size_t)x * GLM53_DFS_SLOT_F32;
            #pragma unroll
            for (uint32_t i = 0u; i < 32u; ++i) ck[i * 128u + tid] = s_cur[i];
        } else if (kind == GLM53_DFS_OP_RESTORE) {
            const float* ck = ck_base + (size_t)x * GLM53_DFS_SLOT_F32;
            #pragma unroll
            for (uint32_t i = 0u; i < 32u; ++i) s_cur[i] = ck[i * 128u + tid];
        } else {
            glm53_dfs_load_root_with_journal(
                sm, s_cur, S_root, j_sk, j_sg, j_delta, j_len, C, h, dv_base, tid, warp, lane);
        }
    }
}

// Single-launch arbitrary SpecTree path commit across ALL `n_kda` layers (`path[0..path_len]`):
//   1. Compacts accepted topological tree nodes `j_start + path[k] -> j_start + k` inside Wave 7A
//      deferred journal slabs (`path[k] >= k`, 100% overwrite-safe, ZERO `rec_s` writes!).
//   2. Commits `conv_{q,k,v}` from `snap_{q,k,v}[layer, path[path_len - 1]]`.
// Grid: (n_kda, (C + 255) / 256, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void glm53_kda_commit_tree_path_all(
        float* __restrict__ j_sk_slab,                    // [n_kda, j_cap, C] F32
        float* __restrict__ j_sg_slab,                    // [n_kda, j_cap, C] F32
        float* __restrict__ j_delta_slab,                 // [n_kda, j_cap, C] F32
        __nv_bfloat16* const* __restrict__ q_conv_ptrs,   // [n_kda] -> [3 * C] BF16
        __nv_bfloat16* const* __restrict__ k_conv_ptrs,   // [n_kda] -> [3 * C] BF16
        __nv_bfloat16* const* __restrict__ v_conv_ptrs,   // [n_kda] -> [3 * C] BF16
        const __nv_bfloat16* __restrict__ snap_q_slab,    // [n_kda, max_verify, 3 * C] BF16
        const __nv_bfloat16* __restrict__ snap_k_slab,    // [n_kda, max_verify, 3 * C] BF16
        const __nv_bfloat16* __restrict__ snap_v_slab,    // [n_kda, max_verify, 3 * C] BF16
        const int32_t* __restrict__ path,                 // [path_len] strictly increasing accepted tree nodes
        int j_start, int path_len, int n_kda, int C, int j_cap, int max_verify) {
    GLM53_PDL_ENTRY();
    const int layer = blockIdx.x;
    const int c = blockIdx.y * 256 + threadIdx.x;
    if (layer >= n_kda || c >= C || path_len <= 0) return;

    const size_t Cu = (size_t)C;
    const size_t j_layer_off = (size_t)layer * (size_t)j_cap * Cu;
    for (int k = 0; k < path_len; ++k) {
        const int src_node = path[k];
        if (src_node != k) {
            const size_t src_off = j_layer_off + (size_t)(j_start + src_node) * Cu + (size_t)c;
            const size_t dst_off = j_layer_off + (size_t)(j_start + k) * Cu + (size_t)c;
            j_sk_slab[dst_off]    = j_sk_slab[src_off];
            j_sg_slab[dst_off]    = j_sg_slab[src_off];
            j_delta_slab[dst_off] = j_delta_slab[src_off];
        }
    }

    const int last_node = path[path_len - 1];
    const size_t conv_off = ((size_t)layer * (size_t)max_verify + (size_t)last_node) * (3u * Cu);
    __nv_bfloat16* dq = q_conv_ptrs[layer];
    __nv_bfloat16* dk = k_conv_ptrs[layer];
    __nv_bfloat16* dv = v_conv_ptrs[layer];
    #pragma unroll
    for (size_t r = 0; r < 3; ++r) {
        const size_t elem = r * Cu + (size_t)c;
        dq[elem] = snap_q_slab[conv_off + elem];
        dk[elem] = snap_k_slab[conv_off + elem];
        dv[elem] = snap_v_slab[conv_off + elem];
    }
}




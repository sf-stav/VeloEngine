#pragma once
// =============================================================================
// kernels/gpu_nemochonk/60_pixtral_vit.cuh — 30-Layer Pixtral Vision Encoder
// (`D_v = 2048`, `FFN = 6144`, `H_v = 16`, `head_dim = 128`, `patch_size = 14`,
// `spatial_merge_size = 2`):
//   - `patch_conv` (`14x14` non-overlapping conv -> [N, 2048])
//   - Interleaved-pair 2D RoPE (even freqs = row `r`, odd freqs = col `c`, theta = 10000)
//   - Bidirectional full self-attention per image (`head_dim = 128`, `scale = 1/sqrt(128)`)
//   - SwiGLU (`silu(w1) * w3`)
//   - Channel-major 2x2 `patch_merger` (`M[p, 4*c + 2*dy + dx]`, NOT spatial-major!)
//   - `GELU(approximate="tanh")` for `vision_language_adapter`
//   - Multimodal `[IMG]` embedding splice into trunk & MTP token embeddings.
// =============================================================================

// 1. Non-overlapping 14x14 patch_conv: `img [3, H_px, W_px]` F32 -> `out [n_patches, 2048]` BF16.
//    `w`: `[2048, 3, 14, 14]` BF16 (`3 * 196 = 588` elems per output channel).
// grid: (n_patches, ceil(D_v/8)), block: 256 (8 warps = 8 output channels)
extern "C" __global__ __launch_bounds__(256) void nemochonk_vit_patch_conv(
        const float* __restrict__ img_chw,            // [3, H_px, W_px]
        const __nv_bfloat16* __restrict__ weight,     // [D_v, 3, 14, 14]
        __nv_bfloat16* __restrict__ out,              // [h_p * w_p, D_v]
        int H_px, int W_px, int w_p, int D_v) {
    NC_PDL_ENTRY();
    const int p = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int oc = blockIdx.y * 8 + warp;
    if (oc >= D_v) return;

    const int pr = p / w_p;
    const int pc = p - pr * w_p;
    const int y0 = pr * 14;
    const int x0 = pc * 14;
    const __nv_bfloat16* w_oc = weight + (size_t)oc * 588;

    float acc = 0.0f;
    for (int k = lane; k < 588; k += 32) {
        const int ch = k / 196;
        const int rem = k - ch * 196;
        const int dy = rem / 14;
        const int dx = rem - dy * 14;
        const float px = img_chw[((size_t)ch * H_px + (y0 + dy)) * W_px + (x0 + dx)];
        acc = fmaf(px, __bfloat162float(w_oc[k]), acc);
    }
    acc = nc_warp_sum(acc);
    if (lane == 0) {
        out[(size_t)p * D_v + oc] = __float2bfloat16_rn(acc);
    }
}

// 2. Interleaved-pair 2D RoPE on Q and K (`head_dim = 128` -> 64 complex pairs).
//    Pairs 0..31  use row `r` with even freq indices `theta^(-4*m / 128)`
//    Pairs 32..63 use col `c` with odd  freq indices `theta^(-(4*(m-32) + 2) / 128)`
// grid: (N, H_v), block: 64 (1 thread per complex pair!)
extern "C" __global__ __launch_bounds__(64) void nemochonk_vit_2d_rope_interleaved(
        __nv_bfloat16* __restrict__ Q,                // [N, H_v, 128]
        __nv_bfloat16* __restrict__ K,                // [N, H_v, 128]
        const int* __restrict__ pos_rc,               // [N, 2] (row, col)
        int N, int H_v, float theta) {
    NC_PDL_ENTRY();
    const int p = blockIdx.x;
    const int h = blockIdx.y;
    const int m = threadIdx.x; // 0..63
    if (p >= N || h >= H_v || m >= 64) return;

    const float r = (float)pos_rc[2 * p + 0];
    const float c = (float)pos_rc[2 * p + 1];
    float angle;
    if (m < 32) {
        const float freq = powf(theta, -(float)(4 * m) / 128.0f);
        angle = r * freq;
    } else {
        const float freq = powf(theta, -(float)(4 * (m - 32) + 2) / 128.0f);
        angle = c * freq;
    }
    float s_val, c_val;
    __sincosf(angle, &s_val, &c_val);

    const size_t off = ((size_t)p * H_v + h) * 128 + 2 * m;
    const float q0 = __bfloat162float(Q[off]);
    const float q1 = __bfloat162float(Q[off + 1]);
    Q[off]     = __float2bfloat16_rn(q0 * c_val - q1 * s_val);
    Q[off + 1] = __float2bfloat16_rn(q0 * s_val + q1 * c_val);

    const float k0 = __bfloat162float(K[off]);
    const float k1 = __bfloat162float(K[off + 1]);
    K[off]     = __float2bfloat16_rn(k0 * c_val - k1 * s_val);
    K[off + 1] = __float2bfloat16_rn(k0 * s_val + k1 * c_val);
}

// 2b. Fused QKV split + inline interleaved-pair 2D RoPE (zero host `pos_rc` upload!).
//     `qkv`: `[N, 3 * H_v * 128]` from single GEMM `[xn @ w_qkv^T]`.
//     Splits and writes `Q, K, V` as `[N, H_v, 128]` BF16 for `nemochonk_vit_bidir_attn`.
// grid: (N, H_v), block: 64
extern "C" __global__ __launch_bounds__(64) void nemochonk_vit_qkv_rope_split(
        const __nv_bfloat16* __restrict__ qkv,        // [N, 3, H_v, 128]
        __nv_bfloat16* __restrict__ Q,                // [N, H_v, 128]
        __nv_bfloat16* __restrict__ K,                // [N, H_v, 128]
        __nv_bfloat16* __restrict__ V,                // [N, H_v, 128]
        int N, int H_v, int w_p, float theta) {
    NC_PDL_ENTRY();
    const int p = blockIdx.x;
    const int h = blockIdx.y;
    const int m = threadIdx.x;
    if (p >= N || h >= H_v || m >= 64) return;

    const float r = (float)(p / w_p);
    const float c = (float)(p % w_p);
    float angle;
    if (m < 32) {
        const float freq = powf(theta, -(float)(4 * m) / 128.0f);
        angle = r * freq;
    } else {
        const float freq = powf(theta, -(float)(4 * (m - 32) + 2) / 128.0f);
        angle = c * freq;
    }
    float s_val, c_val;
    __sincosf(angle, &s_val, &c_val);

    const size_t dv = (size_t)H_v * 128;
    const size_t h_off = (size_t)h * 128 + (size_t)(2 * m);
    const __nv_bfloat16* q_src = qkv + (size_t)p * 3 * dv + h_off;
    const __nv_bfloat16* k_src = q_src + dv;
    const __nv_bfloat16* v_src = k_src + dv;
    const size_t dst_off = ((size_t)p * H_v + h) * 128 + (size_t)(2 * m);

    const float2 qf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q_src));
    *reinterpret_cast<__nv_bfloat162*>(Q + dst_off) = __floats2bfloat162_rn(
        qf.x * c_val - qf.y * s_val, qf.x * s_val + qf.y * c_val);

    const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_src));
    *reinterpret_cast<__nv_bfloat162*>(K + dst_off) = __floats2bfloat162_rn(
        kf.x * c_val - kf.y * s_val, kf.x * s_val + kf.y * c_val);

    *reinterpret_cast<__nv_bfloat162*>(V + dst_off) = *reinterpret_cast<const __nv_bfloat162*>(v_src);
}

// 3. Bidirectional self-attention for single image (`N <= 12100`, `head_dim = 128`, scale = 1/sqrt(128)).
//    ST-VIS-008: Tiled 64x16 BF16 Tensor-Core FlashAttention-2 with:
//      - `cp.async.cg.shared.global` double-buffered K/V prefetch across tiles
//      - Bank-conflict-free SMEM strides (`sQ[64][136]`, `sK[2][16][136]`, `sV[2][16][72]`, 30.7 KiB/CTA = 3 CTAs/SM)
//      - `ldmatrix.m8n8.x4` (K) & `ldmatrix.m8n8.x4.trans` (V) eliminating scalar B-operand SMEM loads
//      - Base-2 `exp2f` online softmax (pre-scaled `INV_SQRT_128 * LOG2E`).
extern "C" __global__ __launch_bounds__(128, 3) void nemochonk_vit_bidir_attn(
        const __nv_bfloat16* __restrict__ Q,          // [N, H_v, 128]
        const __nv_bfloat16* __restrict__ K,          // [N, H_v, 128]
        const __nv_bfloat16* __restrict__ V,          // [N, H_v, 128]
        __nv_bfloat16* __restrict__ out,              // [N, H_v, 128]
        int N, int H_v) {
    NC_PDL_ENTRY();
    const int q_blk = blockIdx.x * 64;
    const int h     = blockIdx.y;
    const int d_half = blockIdx.z; // 0 => cols 0..63, 1 => cols 64..127
    if (q_blk >= N || h >= H_v) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2; // 0..7
    const int tig  = lane & 3;  // 0..3
    const int ldm_m = lane >> 3;
    const int ldm_r = lane & 7;

    // 30.7 KiB padded SMEM -> 0-way bank conflicts, 3 CTAs/SM on SM121a
    __shared__ uint16_t sQ[64][136];
    __shared__ uint16_t sK[2][16][136];
    __shared__ uint16_t sV[2][16][72];

    // Load 64 Q rows pre-scaled by (1/sqrt(128)) * LOG2E
    constexpr float INV_SQRT_128_LOG2E = 0.08838834764831845f * 1.4426950408889634f;
    for (int idx = tid; idx < 64 * 128; idx += 128) {
        const int r = idx >> 7;
        const int c = idx & 127;
        const int qr = q_blk + r;
        const float qv = (qr < N) ? (__bfloat162float(Q[((size_t)qr * H_v + h) * 128 + c]) * INV_SQRT_128_LOG2E) : 0.0f;
        sQ[r][c] = __bfloat16_as_ushort(__float2bfloat16_rn(qv));
    }

    auto issue_kv_tile = [&](int k0, int buf) {
        if (k0 >= N) return;
        const int valid_k = min(16, N - k0);
        // 16 rows x 16 uint4 chunks (128 BF16) = 256 chunks -> 2 iterations across 128 threads
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = tid + u * 128;
            const int r = idx >> 4;
            const int c8 = (idx & 15) * 8;
            uint32_t dst_s = (uint32_t)__cvta_generic_to_shared(&sK[buf][r][c8]);
            if (r < valid_k) {
                const void* src = &K[((size_t)(k0 + r) * H_v + h) * 128 + c8];
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_s), "l"(src));
            } else {
                *reinterpret_cast<uint4*>(&sK[buf][r][c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // 16 rows x 8 uint4 chunks (64 BF16) = 128 chunks -> 1 iteration across 128 threads
        {
            const int r = tid >> 3;
            const int c8 = (tid & 7) * 8;
            uint32_t dst_s = (uint32_t)__cvta_generic_to_shared(&sV[buf][r][c8]);
            if (r < valid_k) {
                const void* src = &V[((size_t)(k0 + r) * H_v + h) * 128 + d_half * 64 + c8];
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_s), "l"(src));
            } else {
                *reinterpret_cast<uint4*>(&sV[buf][r][c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int n_tiles = (N + 15) >> 4;
    issue_kv_tile(0, 0);
    __syncthreads();

    const int wq0 = warp * 16;
    float o_acc[8][4];
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        o_acc[n][0] = 0.0f; o_acc[n][1] = 0.0f; o_acc[n][2] = 0.0f; o_acc[n][3] = 0.0f;
    }
    float m_a = -INFINITY, m_b = -INFINITY;
    float l_a = 0.0f, l_b = 0.0f;

    for (int kt = 0; kt < n_tiles; ++kt) {
        const int buf = kt & 1;
        const int k0 = kt * 16;
        const int valid_k = min(16, N - k0);
        if (kt + 1 < n_tiles) {
            issue_kv_tile((kt + 1) * 16, buf ^ 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        // 1. S[16x16] = Q[16x128] @ K[16x128]^T using ldmatrix.x4 on K
        float s0[4] = {0.f, 0.f, 0.f, 0.f};
        float s1[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[wq0 + gid    ][ks + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[wq0 + gid + 8][ks + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[wq0 + gid    ][ks + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[wq0 + gid + 8][ks + 8 + 2 * tig]);

            const uint32_t k_addr = (uint32_t)__cvta_generic_to_shared(
                &sK[buf][(ldm_m >> 1) * 8 + ldm_r][ks + (ldm_m & 1) * 8]);
            uint32_t b00, b01, b10, b11;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"(k_addr));

            nc_mma_bf16(s0, a0, a1, a2, a3, b00, b01);
            nc_mma_bf16(s1, a0, a1, a2, a3, b10, b11);
        }

        const int c0 = 2 * tig;
        const int c1 = 8 + 2 * tig;
        if (c0     >= valid_k) { s0[0] = -INFINITY; s0[2] = -INFINITY; }
        if (c0 + 1 >= valid_k) { s0[1] = -INFINITY; s0[3] = -INFINITY; }
        if (c1     >= valid_k) { s1[0] = -INFINITY; s1[2] = -INFINITY; }
        if (c1 + 1 >= valid_k) { s1[1] = -INFINITY; s1[3] = -INFINITY; }

        // 2. Base-2 online softmax across 4 threads (`tig = 0..3`) sharing each query row (`gid`, `gid+8`)
        float row_ma = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
        float row_mb = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
        row_ma = fmaxf(row_ma, __shfl_xor_sync(0xFFFFFFFFu, row_ma, 1));
        row_ma = fmaxf(row_ma, __shfl_xor_sync(0xFFFFFFFFu, row_ma, 2));
        row_mb = fmaxf(row_mb, __shfl_xor_sync(0xFFFFFFFFu, row_mb, 1));
        row_mb = fmaxf(row_mb, __shfl_xor_sync(0xFFFFFFFFu, row_mb, 2));

        const float ma_new = (row_ma > -1e29f) ? fmaxf(m_a, ceilf(row_ma)) : m_a;
        const float mb_new = (row_mb > -1e29f) ? fmaxf(m_b, ceilf(row_mb)) : m_b;
        const float alpha_a = (m_a == -INFINITY) ? 0.0f : exp2f(m_a - ma_new);
        const float alpha_b = (m_b == -INFINITY) ? 0.0f : exp2f(m_b - mb_new);

        const float pa0 = exp2f(s0[0] - ma_new), pa1 = exp2f(s0[1] - ma_new);
        const float pa2 = exp2f(s1[0] - ma_new), pa3 = exp2f(s1[1] - ma_new);
        const float pb0 = exp2f(s0[2] - mb_new), pb1 = exp2f(s0[3] - mb_new);
        const float pb2 = exp2f(s1[2] - mb_new), pb3 = exp2f(s1[3] - mb_new);

        float sum_a = (pa0 + pa1) + (pa2 + pa3);
        float sum_b = (pb0 + pb1) + (pb2 + pb3);
        sum_a += __shfl_xor_sync(0xFFFFFFFFu, sum_a, 1);
        sum_a += __shfl_xor_sync(0xFFFFFFFFu, sum_a, 2);
        sum_b += __shfl_xor_sync(0xFFFFFFFFu, sum_b, 1);
        sum_b += __shfl_xor_sync(0xFFFFFFFFu, sum_b, 2);

        l_a = fmaf(l_a, alpha_a, sum_a);
        l_b = fmaf(l_b, alpha_b, sum_b);
        m_a = ma_new;
        m_b = mb_new;

        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            o_acc[n][0] *= alpha_a; o_acc[n][1] *= alpha_a;
            o_acc[n][2] *= alpha_b; o_acc[n][3] *= alpha_b;
        }

        const __nv_bfloat162 bf_a0 = __floats2bfloat162_rn(pa0, pa1);
        const __nv_bfloat162 bf_a1 = __floats2bfloat162_rn(pb0, pb1);
        const __nv_bfloat162 bf_a2 = __floats2bfloat162_rn(pa2, pa3);
        const __nv_bfloat162 bf_a3 = __floats2bfloat162_rn(pb2, pb3);
        const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&bf_a0);
        const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&bf_a1);
        const uint32_t p2 = *reinterpret_cast<const uint32_t*>(&bf_a2);
        const uint32_t p3 = *reinterpret_cast<const uint32_t*>(&bf_a3);

        // 3. O[16x64] += P[16x16] @ V[16x64] using ldmatrix.x4.trans (4 instructions cover all 64 cols!)
        #pragma unroll
        for (int d_chk = 0; d_chk < 2; ++d_chk) {
            const uint32_t v0_addr = (uint32_t)__cvta_generic_to_shared(&sV[buf][ldm_r    ][d_chk * 32 + ldm_m * 8]);
            const uint32_t v1_addr = (uint32_t)__cvta_generic_to_shared(&sV[buf][ldm_r + 8][d_chk * 32 + ldm_m * 8]);
            uint32_t vb0[4], vb1[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(vb0[0]), "=r"(vb0[1]), "=r"(vb0[2]), "=r"(vb0[3]) : "r"(v0_addr));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(vb1[0]), "=r"(vb1[1]), "=r"(vb1[2]), "=r"(vb1[3]) : "r"(v1_addr));
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                nc_mma_bf16(o_acc[d_chk * 4 + u], p0, p1, p2, p3, vb0[u], vb1[u]);
            }
        }
        __syncthreads();
    }

    const float inv_la = (l_a > 0.0f) ? (1.0f / l_a) : 0.0f;
    const float inv_lb = (l_b > 0.0f) ? (1.0f / l_b) : 0.0f;
    const int ra = q_blk + wq0 + gid;
    const int rb = ra + 8;
    const int c_base = d_half * 64 + 2 * tig;
    if (ra < N) {
        __nv_bfloat16* dst = out + ((size_t)ra * H_v + h) * 128 + c_base;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            *reinterpret_cast<__nv_bfloat162*>(dst + n * 8) =
                __floats2bfloat162_rn(o_acc[n][0] * inv_la, o_acc[n][1] * inv_la);
        }
    }
    if (rb < N) {
        __nv_bfloat16* dst = out + ((size_t)rb * H_v + h) * 128 + c_base;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            *reinterpret_cast<__nv_bfloat162*>(dst + n * 8) =
                __floats2bfloat162_rn(o_acc[n][2] * inv_lb, o_acc[n][3] * inv_lb);
        }
    }
}

// 4. Pixtral ViT SwiGLU: `out = silu(w1) * w3`.
// grid: (ceil(N/256), 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_vit_swiglu(
        const __nv_bfloat16* __restrict__ a,
        const __nv_bfloat16* __restrict__ b,
        __nv_bfloat16* __restrict__ out,
        int N) {
    NC_PDL_ENTRY();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= N) return;
    out[i] = __float2bfloat16_rn(nc_silu(__bfloat162float(a[i])) * __bfloat162float(b[i]));
}

// 4b. Fused-row SwiGLU from single `[N, 2 * ff]` GEMM output `gate_up` -> `out [N, ff]`.
// grid: (N, ceil(ff/256)), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_vit_swiglu_strided(
        const __nv_bfloat16* __restrict__ gate_up,    // [N, 2 * ff]
        __nv_bfloat16* __restrict__ out,              // [N, ff]
        int N, int ff) {
    NC_PDL_ENTRY();
    const int p = blockIdx.x;
    const int c = blockIdx.y * 256 + threadIdx.x;
    if (p >= N || c >= ff) return;
    const __nv_bfloat16* row = gate_up + (size_t)p * (size_t)(2 * ff);
    out[(size_t)p * ff + c] = __float2bfloat16_rn(
        nc_silu(__bfloat162float(row[c])) * __bfloat162float(row[ff + c]));
}

// 5. Channel-major 2x2 spatial patch merger (`M[p, 4*c + 2*dy + dx] = X[2*by + dy, 2*bx + dx, c]`).
//    `src`: `[2*n_rows, 2*n_cols, D_v]` BF16 -> `dst`: `[n_rows * n_cols, 4 * D_v]` BF16.
// grid: (n_rows * n_cols, ceil(D_v/256)), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_vit_patch_merge(
        const __nv_bfloat16* __restrict__ src,
        __nv_bfloat16* __restrict__ dst,
        int n_rows, int n_cols, int D_v) {
    NC_PDL_ENTRY();
    const int p = blockIdx.x;
    const int c = blockIdx.y * 256 + threadIdx.x;
    if (p >= n_rows * n_cols || c >= D_v) return;
    const int by = p / n_cols;
    const int bx = p - by * n_cols;
    const int w = 2 * n_cols;

    const size_t out_off = (size_t)p * (size_t)(4 * D_v) + (size_t)(4 * c);
    dst[out_off + 0] = src[((size_t)(2 * by + 0) * w + (2 * bx + 0)) * D_v + c];
    dst[out_off + 1] = src[((size_t)(2 * by + 0) * w + (2 * bx + 1)) * D_v + c];
    dst[out_off + 2] = src[((size_t)(2 * by + 1) * w + (2 * bx + 0)) * D_v + c];
    dst[out_off + 3] = src[((size_t)(2 * by + 1) * w + (2 * bx + 1)) * D_v + c];
}

// 6. `GELU(approximate="tanh")` for `vision_language_adapter`.
// grid: (ceil(N/256), 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_vit_gelu_tanh(
        __nv_bfloat16* __restrict__ x, int N) {
    NC_PDL_ENTRY();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= N) return;
    const float u = __bfloat162float(x[i]);
    const float inner = 0.7978845608028654f * (u + 0.044715f * u * u * u);
    x[i] = __float2bfloat16_rn(0.5f * u * (1.0f + tanhf(inner)));
}

// 7. Splice projected image embeddings into `[IMG]` positions of `[M, D]` token embeddings.
// grid: (n_img_tokens, ceil(D/256)), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_embed_splice_vision(
        __nv_bfloat16* __restrict__ tok_emb,          // [M, D] in/out
        const __nv_bfloat16* __restrict__ img_emb,    // [n_img_tokens, D]
        const int* __restrict__ dst_positions,        // [n_img_tokens]
        int n_img_tokens, int D) {
    NC_PDL_ENTRY();
    const int i = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (i >= n_img_tokens || col >= D) return;
    const int pos = dst_positions[i];
    if (pos >= 0) {
        tok_emb[(size_t)pos * D + col] = img_emb[(size_t)i * D + col];
    }
}

// 8. Fused residual add + RMSNorm for Pixtral ViT (`ST-VIS-008`):
//    `x[row] += tmp[row]; out[row] = rmsnorm(x[row], w, eps)` (out may alias x!).
//    Saves 58 kernel launches & [N, D_v] DRAM roundtrips per image!
// grid: (N, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void nemochonk_vit_add_rmsnorm(
        __nv_bfloat16* __restrict__ x,
        const __nv_bfloat16* __restrict__ tmp,
        const __nv_bfloat16* __restrict__ w,
        __nv_bfloat16* __restrict__ out,
        int N, int D_v, float eps) {
    NC_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __nv_bfloat16* xr = x + (size_t)row * D_v;
    const __nv_bfloat16* tr = tmp + (size_t)row * D_v;
    __nv_bfloat16* orow = out + (size_t)row * D_v;

    float ss = 0.0f;
    for (int c = tid; c < D_v; c += 256) {
        const float v = __bfloat162float(xr[c]) + __bfloat162float(tr[c]);
        xr[c] = __float2bfloat16_rn(v);
        ss = fmaf(v, v, ss);
    }
    ss = nc_warp_sum(ss);
    __shared__ float s_red[8];
    if (lane == 0) s_red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = rsqrtf(tot / (float)D_v + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int c = tid; c < D_v; c += 256) {
        const float v = __bfloat162float(xr[c]);
        orow[c] = __float2bfloat16_rn(v * inv * __bfloat162float(w[c]));
    }
}

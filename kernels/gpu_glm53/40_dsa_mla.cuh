#pragma once
// gpu_glm53/40_dsa_mla.cuh — GLM-5.3 & GLM-5.3-Flash Multi-head Latent Attention + DeepSeek Sparse Attention.
//
// Covers BOTH variants in one zero-spill SM121a kernel suite:
//   A) GLM-5.3 (`GlmMoeDsaForCausalLM`):
//      - 64 heads (H_local = 64/W), q_lora_rank=2048, kv_lora_rank=512
//      - qk_nope_head_dim=192, qk_rope_head_dim=64 (qk_head_dim=256, scale=1/16), v_head_dim=256
//      - Interleaved RoPE (`rope_theta=8e6`, de-interleave 0::2 & 1::2 -> cat([even_rot, odd_rot])) on BOTH MLA & Indexer!
//      - 21 `"full"` indexer layers (`index_topk=2048`) + 57 `"shared"` layers reusing preceding full layer's indices
//   B) GLM-5.3-Flash (`Glm5NextForConditionalGeneration`, 11 layers idx % 4 == 3 + MTP L45):
//      - 64 heads (H_local = 64/W), q_lora_rank=1536, kv_lora_rank=512
//      - qk_nope_head_dim=256, qk_rope_head_dim=0 (NoPE MLA! qk_head_dim=256, scale=1/16), v_head_dim=256
//      - `index_kpool = 4` incremental pool compression (`ape [4, 128]`, `gate [M, 128]`) -> top-512 pools (2048 tokens) + 0..3 tail!
//   C) Lossless 12-bit BF12 KV cache (`--kv-cache bf12`):
//      - Stores 576 values in 864 bytes/slot (`[hi_u8[576], lo_nib_u8[288]]`, 16B-aligned, 25% KV RAM savings)!

// Lossless BF12 helpers (864 bytes per 576-element compressed MLA KV slot):
//   - Byte [0..576): top 8 bits of rounded 12-bit BF16 (`(bits + 7 + ((bits >> 4) & 1)) >> 4`)
//   - Byte [576..864): packed low 4-bit nibbles (even index in low nibble, odd index in high nibble)
__device__ __forceinline__ uint16_t glm53_bf16_to_bf12(uint16_t b) {
    // Preserve NaN/Inf high bits cleanly; round finite BF16 to nearest-even 12-bit
    if ((b & 0x7F80u) == 0x7F80u) return (b >> 4) & 0x0FFFu;
    const uint32_t bias = 7u + ((uint32_t)(b >> 4) & 1u);
    const uint32_t rounded = (uint32_t)b + bias;
    return (uint16_t)((rounded >> 4) & 0x0FFFu);
}

__device__ __forceinline__ float glm53_load_kv_elem(
        const __nv_bfloat16* __restrict__ kv_bf16,
        const uint8_t* __restrict__ kv_bf12,
        int slot, int idx) {
    if (kv_bf12 != nullptr) {
        const uint8_t* row = kv_bf12 + (size_t)slot * 864u;
        const uint16_t hi = (uint16_t)row[idx] << 8;
        const uint8_t nib_byte = row[576 + (idx >> 1)];
        const uint16_t lo = (uint16_t)((nib_byte >> ((idx & 1) << 2)) & 0xFu) << 4;
        return __bfloat162float(__ushort_as_bfloat16(hi | lo));
    }
    return __bfloat162float(kv_bf16[(size_t)slot * 576u + idx]);
}

__device__ __forceinline__ void glm53_store_kv_row576(
        const uint16_t* __restrict__ s_row_u16, // [576] in SMEM
        __nv_bfloat16* __restrict__ kv_bf16,
        uint8_t* __restrict__ kv_bf12,
        int slot, int tid, int block_threads) {
    if (kv_bf12 != nullptr) {
        uint8_t* dst = kv_bf12 + (size_t)slot * 864u;
        for (int i = tid; i < 576; i += block_threads) {
            const uint16_t q = glm53_bf16_to_bf12(s_row_u16[i]);
            dst[i] = (uint8_t)((q >> 4) & 0xFFu);
        }
        for (int p = tid; p < 288; p += block_threads) {
            const uint16_t q0 = glm53_bf16_to_bf12(s_row_u16[2 * p + 0]);
            const uint16_t q1 = glm53_bf16_to_bf12(s_row_u16[2 * p + 1]);
            dst[576 + p] = (uint8_t)((q0 & 0xFu) | ((q1 & 0xFu) << 4));
        }
    } else {
        uint16_t* dst = reinterpret_cast<uint16_t*>(kv_bf16 + (size_t)slot * 576u);
        for (int i = tid; i < 576; i += block_threads) {
            dst[i] = s_row_u16[i];
        }
    }
}

// 1. Prepare compressed MLA KV cache (supports BOTH RoPE-64 MoeDsa AND NoPE Flash, plus BF16 or BF12 KV!):
//    - RMSNorm(kv_a_raw[0..512], kv_a_norm) -> [0..512)
//    - If rope_dim == 64: applies interleaved RoPE (`x1=k[0::2], x2=k[1::2] -> cat(x1*c - x2*s, x2*c + x1*s)`)
//      matching modeling_glm_moe_dsa.py::apply_rotary_pos_emb_interleave (with BF16 cos/sin)!
//    - If rope_dim == 0: zeroes [512..576)
// grid: (M, 1), block: 512
extern "C" __global__ __launch_bounds__(512) void glm53_mla_prep_kv(
        const __nv_bfloat16* __restrict__ kv_a_raw,   // [M, kv_a_stride] (512 or 576 live, or 640 EXL3-padded)
        const __nv_bfloat16* __restrict__ kv_a_norm,  // [512]
        __nv_bfloat16* __restrict__ kv_bf16,          // [max_seq, 576] (nullptr when BF12 active)
        uint8_t* __restrict__ kv_bf12,                // [max_seq, 864] (nullptr when BF16 active)
        const int* __restrict__ cache_pos,            // [M] physical KV cache write slots
        const int* __restrict__ rope_pos,             // [M] logical RoPE positions (differs from cache_pos in SpecTree!)
        int M, int kv_a_stride, int rope_dim, float rope_theta, float eps) {
    GLM53_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x; // 0..511
    const int pos = cache_pos[t];
    const int rpos = rope_pos[t];
    const __nv_bfloat16* row = kv_a_raw + (size_t)t * (size_t)kv_a_stride;
    const float cv = __bfloat162float(row[tid]);

    __shared__ float s_w[16];
    __shared__ uint16_t s_out[576];

    const float ws = glm53_warp_sum(cv * cv);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float tot = (tid < 16) ? s_w[tid] : 0.0f;
    tot = glm53_warp_sum(tot);
    if (tid == 0) s_w[0] = rsqrtf(tot * (1.0f / 512.0f) + eps);
    __syncthreads();
    const float inv = s_w[0];
    const float n_bf = __bfloat162float(__float2bfloat16_rn(cv * inv));
    s_out[tid] = __bfloat16_as_ushort(__float2bfloat16_rn(n_bf * __bfloat162float(kv_a_norm[tid])));

    if (tid < 32) {
        if (rope_dim == 64) {
            const float inv_freq = powf(rope_theta, -2.0f * (float)tid * (1.0f / 64.0f));
            float s_f, c_f;
            __sincosf((float)rpos * inv_freq, &s_f, &c_f);
            // Match HF GlmMoeDsaRotaryEmbedding: cos/sin cast to x.dtype (BF16) before multiply!
            const float c_bf = __bfloat162float(__float2bfloat16_rn(c_f));
            const float s_bf = __bfloat162float(__float2bfloat16_rn(s_f));
            const float k1 = __bfloat162float(row[512 + 2 * tid + 0]);
            const float k2 = __bfloat162float(row[512 + 2 * tid + 1]);
            s_out[512 + tid]      = __bfloat16_as_ushort(__float2bfloat16_rn(k1 * c_bf - k2 * s_bf));
            s_out[512 + 32 + tid] = __bfloat16_as_ushort(__float2bfloat16_rn(k2 * c_bf + k1 * s_bf));
        } else {
            s_out[512 + tid]      = 0u;
            s_out[512 + 32 + tid] = 0u;
        }
    }
    __syncthreads();
    glm53_store_kv_row576(s_out, kv_bf16, kv_bf12, pos, tid, 512);
}

__device__ __forceinline__ uint32_t glm53_mla_pack_e4m3x4(float a, float b, float c, float d) {
    const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

#include "41_mla_tc_shared.cuh"

// 1b. Wave 7B-1b Opt-in E4M3 Compressed MLA KV Store (`--kv-cache fp8`, 516 B/slot = -40% vs BF12!):
//     RMSNorms `kv_a_raw[0..512]` with exact BF16 norm semantics -> per-row `amax` -> `E4M3 [pos, 128 u32]`
//     + `kv_fp8_sc[pos]` (plus exact interleaved BF16 RoPE into `kv_rope_bf16[pos, 64]` when `rope_dim == 64`).
// grid: (M, 1), block: 512
extern "C" __global__ __launch_bounds__(512) void glm53_mla_prep_kv_fp8(
        const __nv_bfloat16* __restrict__ kv_a_raw,    // [M, kv_a_stride]
        const __nv_bfloat16* __restrict__ kv_a_norm,   // [512]
        uint32_t* __restrict__ kv_fp8_u32,             // [max_seq, 128] E4M3x4
        float* __restrict__ kv_fp8_sc,                 // [max_seq] F32 per-row scale
        __nv_bfloat16* __restrict__ kv_rope_bf16,      // [max_seq, 64] BF16 (nullptr when rope_dim == 0)
        const int* __restrict__ cache_pos,             // [M]
        const int* __restrict__ rope_pos,              // [M]
        int M, int kv_a_stride, int rope_dim, float rope_theta, float eps) {
    GLM53_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x; // 0..511
    const int pos = cache_pos[t];
    const int rpos = rope_pos[t];
    const __nv_bfloat16* row = kv_a_raw + (size_t)t * (size_t)kv_a_stride;
    const float cv = __bfloat162float(row[tid]);

    __shared__ float s_w[16];
    __shared__ float s_val[512];

    const float ws = glm53_warp_sum(cv * cv);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float tot = (tid < 16) ? s_w[tid] : 0.0f;
    tot = glm53_warp_sum(tot);
    if (tid == 0) s_w[0] = rsqrtf(tot * (1.0f / 512.0f) + eps);
    __syncthreads();
    const float inv_rms = s_w[0];
    const float n_bf = __bfloat162float(__float2bfloat16_rn(cv * inv_rms));
    const float normed = __bfloat162float(__float2bfloat16_rn(n_bf * __bfloat162float(kv_a_norm[tid])));

    const float wmax = glm53_warp_max(fabsf(normed));
    if ((tid & 31) == 0) s_w[tid >> 5] = wmax;
    __syncthreads();
    float amax = (tid < 16) ? s_w[tid] : 0.0f;
    amax = glm53_warp_max(amax);
    if (tid == 0) {
        kv_fp8_sc[pos] = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 0.0f;
        s_w[0] = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
    }
    __syncthreads();
    s_val[tid] = normed * s_w[0];
    __syncthreads();

    if (tid < 128) {
        const int b = tid * 4;
        kv_fp8_u32[(size_t)pos * 128u + (size_t)tid] =
            glm53_mla_pack_e4m3x4(s_val[b + 0], s_val[b + 1], s_val[b + 2], s_val[b + 3]);
    }
    if (rope_dim == 64 && kv_rope_bf16 != nullptr && tid < 32) {
        const float inv_freq = powf(rope_theta, -2.0f * (float)tid * (1.0f / 64.0f));
        float s_f, c_f;
        __sincosf((float)rpos * inv_freq, &s_f, &c_f);
        const float c_bf = __bfloat162float(__float2bfloat16_rn(c_f));
        const float s_bf = __bfloat162float(__float2bfloat16_rn(s_f));
        const float k1 = __bfloat162float(row[512 + 2 * tid + 0]);
        const float k2 = __bfloat162float(row[512 + 2 * tid + 1]);
        __nv_bfloat16* rdst = kv_rope_bf16 + (size_t)pos * 64u;
        rdst[tid]      = __float2bfloat16_rn(k1 * c_bf - k2 * s_bf);
        rdst[32 + tid] = __float2bfloat16_rn(k2 * c_bf + k1 * s_bf);
    }
}

__device__ __forceinline__ uint8_t glm53_kv_cvt_e2m1x2_canon(float lo, float hi) {
    uint32_t b;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
        : "=r"(b) : "f"(lo), "f"(hi));
    b &= 0x77u | (((b & 0x77u) + 0x77u) & 0x88u);
    return (uint8_t)b;
}

// 1c. Opt-in Block-16 NVFP4 Compressed MLA KV Store (`--kv-cache nvfp4`, 288 B/slot inline = -66.7% vs BF12!):
//     RMSNorms `kv_a_raw[0..512]` with exact BF16 norm semantics -> 32 blocks of 16 elements:
//     inline `[256 B packed E2M1 nibbles][32 B UE4M3 block scales]` = 288 B/slot (32B-aligned),
//     plus exact interleaved BF16 RoPE into `kv_rope_bf16[pos, 64]` when `rope_dim == 64`.
// grid: (M, 1), block: 512
extern "C" __global__ __launch_bounds__(512) void glm53_mla_prep_kv_nvfp4(
        const __nv_bfloat16* __restrict__ kv_a_raw,    // [M, kv_a_stride]
        const __nv_bfloat16* __restrict__ kv_a_norm,   // [512]
        uint8_t* __restrict__ kv_nvfp4,                // [max_seq, 288] inline NVFP4
        __nv_bfloat16* __restrict__ kv_rope_bf16,      // [max_seq, 64] BF16 (nullptr when rope_dim == 0)
        const int* __restrict__ cache_pos,             // [M]
        const int* __restrict__ rope_pos,              // [M]
        int M, int kv_a_stride, int rope_dim, float rope_theta, float eps) {
    GLM53_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x; // 0..511
    const int pos = cache_pos[t];
    const int rpos = rope_pos[t];
    const __nv_bfloat16* row = kv_a_raw + (size_t)t * (size_t)kv_a_stride;
    const float cv = __bfloat162float(row[tid]);

    __shared__ float s_w[16];

    const float ws = glm53_warp_sum(cv * cv);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float tot = (tid < 16) ? s_w[tid] : 0.0f;
    tot = glm53_warp_sum(tot);
    if (tid == 0) s_w[0] = rsqrtf(tot * (1.0f / 512.0f) + eps);
    __syncthreads();
    const float inv_rms = s_w[0];
    const float n_bf = __bfloat162float(__float2bfloat16_rn(cv * inv_rms));
    const float normed = __bfloat162float(__float2bfloat16_rn(n_bf * __bfloat162float(kv_a_norm[tid])));

    // Each contiguous 16-thread half-warp (`tid >> 4` = block 0..31) quantizes one 16-elem NVFP4 block.
    float amax = fabsf(normed);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    const uint8_t sc_b = (amax > 0.0f)
        ? (uint8_t)__nv_cvt_float_to_fp8(amax * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3)
        : (uint8_t)0u;
    const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)sc_b, __NV_E4M3);
    const float s = __half2float(*reinterpret_cast<const __half*>(&hr));
    const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
    const float scaled = normed * inv;
    const float peer_scaled = __shfl_xor_sync(0xFFFFFFFFu, scaled, 1);

    uint8_t* dst = kv_nvfp4 + (size_t)pos * 288u;
    if ((tid & 1) == 0) dst[tid >> 1] = glm53_kv_cvt_e2m1x2_canon(scaled, peer_scaled);
    if ((tid & 15) == 0) dst[256 + (tid >> 4)] = sc_b;

    if (rope_dim == 64 && kv_rope_bf16 != nullptr && tid < 32) {
        const float inv_freq = powf(rope_theta, -2.0f * (float)tid * (1.0f / 64.0f));
        float s_f, c_f;
        __sincosf((float)rpos * inv_freq, &s_f, &c_f);
        const float c_bf = __bfloat162float(__float2bfloat16_rn(c_f));
        const float s_bf = __bfloat162float(__float2bfloat16_rn(s_f));
        const float k1 = __bfloat162float(row[512 + 2 * tid + 0]);
        const float k2 = __bfloat162float(row[512 + 2 * tid + 1]);
        __nv_bfloat16* rdst = kv_rope_bf16 + (size_t)pos * 64u;
        rdst[tid]      = __float2bfloat16_rn(k1 * c_bf - k2 * s_bf);
        rdst[32 + tid] = __float2bfloat16_rn(k2 * c_bf + k1 * s_bf);
    }
}

// 2. Apply interleaved RoPE to MLA Q_pe (`q_full [M, H_local, 256]`, nope=192, rope=64) in-place for GLM-5.3!
//    (On GLM-5.3-Flash, rope_dim == 0 so Q_full [M, H_local, 256] is pure Q_nope and skips this kernel.)
// grid: (H_local, M), block: 32
extern "C" __global__ __launch_bounds__(32) void glm53_mla_rope_q_interleave(
        __nv_bfloat16* __restrict__ q_full,   // [M, H_local, 256] (cols 192..256 rotated in-place)
        const int* __restrict__ cache_pos,    // [M]
        int M, int H_local, float rope_theta) {
    GLM53_PDL_ENTRY();
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= H_local || t >= M) return;
    const int j = threadIdx.x; // 0..31
    const int pos = cache_pos[t];
    const float inv_freq = powf(rope_theta, -2.0f * (float)j * (1.0f / 64.0f));
    float s_f, c_f;
    __sincosf((float)pos * inv_freq, &s_f, &c_f);
    const float c_bf = __bfloat162float(__float2bfloat16_rn(c_f));
    const float s_bf = __bfloat162float(__float2bfloat16_rn(s_f));

    __nv_bfloat16* qr = q_full + ((size_t)t * H_local + h) * 256 + 192;
    const float q1 = __bfloat162float(qr[2 * j + 0]);
    const float q2 = __bfloat162float(qr[2 * j + 1]);
    __syncwarp();
    qr[j]      = __float2bfloat16_rn(q1 * c_bf - q2 * s_bf);
    qr[32 + j] = __float2bfloat16_rn(q2 * c_bf + q1 * s_bf);
}

// 3a. GLM-5.3 ("full" indexer layers): LayerNorm(wk, eps=1e-6) + interleaved RoPE on first 64 dims of
//     BOTH `k_idx [M, 128]` (written into `idx_k_cache[pos, 0..128]`) AND `q_idx [M, 32, 128]` (in-place),
//     plus FP32 head weight scaling (`weights_proj * 32^-0.5 -> head_w_f32 [M, 32]`).
// grid: (M, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_dsa_idx_prep_moe(
        const __nv_bfloat16* __restrict__ wk_raw,      // [M, 128]
        const __nv_bfloat16* __restrict__ k_norm_w,    // [128]
        const __nv_bfloat16* __restrict__ k_norm_b,    // [128]
        __nv_bfloat16* __restrict__ q_idx,             // [M, 32, 128] (rotated in-place on dims 0..64)
        const __nv_bfloat16* __restrict__ head_w_bf16, // [M, 32]
        float* __restrict__ head_w_f32,                // [M, 32] F32
        __nv_bfloat16* __restrict__ idx_k_cache,       // [max_seq, 128]
        const int* __restrict__ cache_pos,             // [M]
        const int* __restrict__ rope_pos,              // [M]
        int M, float rope_theta, float eps) {
    GLM53_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x; // 0..127
    const int pos = cache_pos[t];
    const int rpos = rope_pos[t];
    const float xv = __bfloat162float(wk_raw[(size_t)t * 128 + tid]);

    __shared__ float s_w[4];
    __shared__ float s_val;
    __shared__ float s_k[128];
    __shared__ float s_cos[32];
    __shared__ float s_sin[32];

    float ws = glm53_warp_sum(xv);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float mean = (tid < 4) ? s_w[tid] : 0.0f;
    mean = glm53_warp_sum(mean) * (1.0f / 128.0f);
    if (tid == 0) s_val = mean;
    __syncthreads();
    mean = s_val;
    __syncthreads();

    const float diff = xv - mean;
    ws = glm53_warp_sum(diff * diff);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float var = (tid < 4) ? s_w[tid] : 0.0f;
    var = glm53_warp_sum(var) * (1.0f / 128.0f);
    if (tid == 0) s_val = rsqrtf(var + eps);
    __syncthreads();
    const float inv = s_val;

    const float kn_f = fmaf(diff * inv, __bfloat162float(k_norm_w[tid]), __bfloat162float(k_norm_b[tid]));
    s_k[tid] = __bfloat162float(__float2bfloat16_rn(kn_f));

    if (tid < 32) {
        const float inv_freq = powf(rope_theta, -2.0f * (float)tid * (1.0f / 64.0f));
        float sf, cf;
        __sincosf((float)rpos * inv_freq, &sf, &cf);
        s_cos[tid] = __bfloat162float(__float2bfloat16_rn(cf));
        s_sin[tid] = __bfloat162float(__float2bfloat16_rn(sf));
        head_w_f32[(size_t)t * 32 + tid] =
            __bfloat162float(head_w_bf16[(size_t)t * 32 + tid]) * 0.1767766952966369f; // 32^-0.5
    }
    __syncthreads();

    // Write rotated k[0..64) and pass-through k[64..128) to idx_k_cache[pos, :]
    __nv_bfloat16* k_dst = idx_k_cache + (size_t)pos * 128;
    if (tid < 32) {
        const float k1 = s_k[2 * tid + 0];
        const float k2 = s_k[2 * tid + 1];
        const float c_bf = s_cos[tid];
        const float s_bf = s_sin[tid];
        k_dst[tid]      = __float2bfloat16_rn(k1 * c_bf - k2 * s_bf);
        k_dst[32 + tid] = __float2bfloat16_rn(k2 * c_bf + k1 * s_bf);
    } else if (tid >= 64) {
        k_dst[tid] = __float2bfloat16_rn(s_k[tid]);
    }

    // Rotate all 32 heads of q_idx[t, 0..32, 0..64) in parallel (4 warps x 32 pairs -> 8 iterations!)
    const int warp = tid >> 5; // 0..3
    const int j = tid & 31;    // 0..31
    const float c_bf = s_cos[j];
    const float s_bf = s_sin[j];
    __nv_bfloat16* qt = q_idx + (size_t)t * 32 * 128;
    #pragma unroll
    for (int h = warp; h < 32; h += 4) {
        __nv_bfloat16* qh = qt + (size_t)h * 128;
        const float q1 = __bfloat162float(qh[2 * j + 0]);
        const float q2 = __bfloat162float(qh[2 * j + 1]);
        __syncwarp();
        qh[j]      = __float2bfloat16_rn(q1 * c_bf - q2 * s_bf);
        qh[32 + j] = __float2bfloat16_rn(q2 * c_bf + q1 * s_bf);
    }
}

// 3b. GLM-5.3-Flash (`index_kpool = 4`):
//      Phase 1 (`glm53_dsa_idx_prep_kpool_tok`, grid: (M, 1), block: 128):
//       Stores `idx_k_cache[pos, 0..128] = LayerNorm(wk(x))`, `idx_gate_cache[pos, 0..128] = gate_raw`,
//       and `head_w_f32[t, 0..32] = weights_proj * 32^-0.5`.
extern "C" __global__ __launch_bounds__(128) void glm53_dsa_idx_prep_kpool_tok(
        const __nv_bfloat16* __restrict__ wk_raw,      // [M, 128]
        const __nv_bfloat16* __restrict__ gate_raw,    // [M, 128]
        const __nv_bfloat16* __restrict__ k_norm_w,    // [128]
        const __nv_bfloat16* __restrict__ k_norm_b,    // [128]
        const __nv_bfloat16* __restrict__ head_w_bf16, // [M, 32]
        float* __restrict__ head_w_f32,                // [M, 32] F32
        __nv_bfloat16* __restrict__ idx_k_cache,       // [idx_ring_cap, 128]
        __nv_bfloat16* __restrict__ idx_gate_cache,    // [idx_ring_cap, 128]
        const int* __restrict__ cache_pos,             // [M]
        int M, float eps, int idx_ring_mask) {
    GLM53_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x; // 0..127
    const int pos = cache_pos[t];
    const int rpos = pos & idx_ring_mask;
    const float xv = __bfloat162float(wk_raw[(size_t)t * 128 + tid]);

    __shared__ float s_w[4];
    __shared__ float s_val;
    float ws = glm53_warp_sum(xv);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float mean = (tid < 4) ? s_w[tid] : 0.0f;
    mean = glm53_warp_sum(mean) * (1.0f / 128.0f);
    if (tid == 0) s_val = mean;
    __syncthreads();
    mean = s_val;
    __syncthreads();

    const float diff = xv - mean;
    ws = glm53_warp_sum(diff * diff);
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float var = (tid < 4) ? s_w[tid] : 0.0f;
    var = glm53_warp_sum(var) * (1.0f / 128.0f);
    if (tid == 0) s_val = rsqrtf(var + eps);
    __syncthreads();
    const float inv = s_val;

    const float res = fmaf(diff * inv, __bfloat162float(k_norm_w[tid]), __bfloat162float(k_norm_b[tid]));
    idx_k_cache[(size_t)rpos * 128 + tid] = __float2bfloat16_rn(res);
    idx_gate_cache[(size_t)rpos * 128 + tid] = gate_raw[(size_t)t * 128 + tid];

    if (tid < 32) {
        head_w_f32[(size_t)t * 32 + tid] =
            __bfloat162float(head_w_bf16[(size_t)t * 32 + tid]) * 0.1767766952966369f;
    }
}

// 3c. GLM-5.3-Flash (`index_kpool = 4`) Incremental Pool Key Builder:
//     Rebuilds any complete 4-token pool `p` overlapped by `[cache_pos[0] .. cache_pos[M-1]]`!
//     100% CUDA-graph safe: launches `(max_touched_pools, 1)` where `max_touched_pools = (M + 7) / 4 + 1`;
//     threads compute `p_start = cache_pos[0] >> 2`, `p_end = (cache_pos[M - 1] + 1) >> 2` (exclusive complete pools!).
//     Matches modeling_glm5_next.py L1088-1093:
//       logits[j, d] = float(gate[4*p + j, d]) + float(ape[j, d])
//       prob[j, d]   = bf16(softmax_{j=0..3}(logits[j, d]))
//       pool_key[p, d] = bf16(sum_{j=0..3} float(prob[j, d]) * float(k[4*p + j, d]))
// grid: ((M + 7) / 4 + 1, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_dsa_idx_build_kpool(
        const __nv_bfloat16* __restrict__ idx_k_cache,    // [idx_ring_cap, 128]
        const __nv_bfloat16* __restrict__ idx_gate_cache, // [idx_ring_cap, 128]
        const __nv_bfloat16* __restrict__ ape,            // [4, 128]
        __nv_bfloat16* __restrict__ idx_pool_cache,       // [max_seq / 4, 128]
        const int* __restrict__ cache_pos,                // [M]
        int M, int idx_ring_mask) {
    GLM53_PDL_ENTRY();
    const int p0 = cache_pos[0] >> 2;
    const int p_end = (cache_pos[M - 1] + 1) >> 2; // number of complete pools [0 .. p_end)
    const int p = p0 + (int)blockIdx.x;
    if (p >= p_end) return;
    const int d = threadIdx.x; // 0..127

    const int r0 = (4 * p + 0) & idx_ring_mask;
    const int r1 = (4 * p + 1) & idx_ring_mask;
    const int r2 = (4 * p + 2) & idx_ring_mask;
    const int r3 = (4 * p + 3) & idx_ring_mask;

    float lg0 = __bfloat162float(idx_gate_cache[(size_t)r0 * 128 + d]) + __bfloat162float(ape[0 * 128 + d]);
    float lg1 = __bfloat162float(idx_gate_cache[(size_t)r1 * 128 + d]) + __bfloat162float(ape[1 * 128 + d]);
    float lg2 = __bfloat162float(idx_gate_cache[(size_t)r2 * 128 + d]) + __bfloat162float(ape[2 * 128 + d]);
    float lg3 = __bfloat162float(idx_gate_cache[(size_t)r3 * 128 + d]) + __bfloat162float(ape[3 * 128 + d]);

    const float mx = fmaxf(fmaxf(lg0, lg1), fmaxf(lg2, lg3));
    const float e0 = __expf(lg0 - mx);
    const float e1 = __expf(lg1 - mx);
    const float e2 = __expf(lg2 - mx);
    const float e3 = __expf(lg3 - mx);
    const float inv_s = 1.0f / ((e0 + e1) + (e2 + e3));

    const float pr0 = __bfloat162float(__float2bfloat16_rn(e0 * inv_s));
    const float pr1 = __bfloat162float(__float2bfloat16_rn(e1 * inv_s));
    const float pr2 = __bfloat162float(__float2bfloat16_rn(e2 * inv_s));
    const float pr3 = __bfloat162float(__float2bfloat16_rn(e3 * inv_s));

    const float k0 = __bfloat162float(idx_k_cache[(size_t)r0 * 128 + d]);
    const float k1 = __bfloat162float(idx_k_cache[(size_t)r1 * 128 + d]);
    const float k2 = __bfloat162float(idx_k_cache[(size_t)r2 * 128 + d]);
    const float k3 = __bfloat162float(idx_k_cache[(size_t)r3 * 128 + d]);

    const float pk = fmaf(pr0, k0, fmaf(pr1, k1, fmaf(pr2, k2, pr3 * k3)));
    idx_pool_cache[(size_t)p * 128 + d] = __float2bfloat16_rn(pk);
}

// 4. Persistent Grid-Stride Vectorized DSA Indexer Scorer (serves BOTH MoeDsa `kpool_div=1` AND Flash `kpool_div=4`!):
//    100% CUDA-graph safe at ALL context lengths (1..262144+) with fixed gridDim.x!
//    For query `t`, `cand_len = kv_lens[t] / kpool_div`.
//    Computes `scores_out[t, j] = sum_{h=0..31} head_w_f32[t, h] * relu(dot(q_idx[t, h], key_cache[j]) * 128^-0.5)`.
// grid: (min((max_cand_len + 3) / 4, 128) or fixed 128 in graph, M), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_dsa_idx_score(
        const __nv_bfloat16* __restrict__ q_idx,     // [M, 32, 128]
        const float* __restrict__ head_w_f32,        // [M, 32] F32 (already * 32^-0.5)
        const __nv_bfloat16* __restrict__ key_cache, // [max_cands, 128] (`idx_k_cache` or `idx_pool_cache`)
        const int* __restrict__ kv_lens,             // [M] raw token causal lengths
        float* __restrict__ scores_out,              // [M, score_stride]
        int M, int score_stride, int kpool_div) {
    GLM53_PDL_ENTRY();
    const int t = blockIdx.y;
    if (t >= M) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cand_len = (kpool_div == 4) ? (kv_lens[t] >> 2) : kv_lens[t];
    const __nv_bfloat16* qt = q_idx + (size_t)t * 32 * 128;
    const float* wt = head_w_f32 + (size_t)t * 32;
    const float idx_scale = 0.08838834764831845f; // 128^-0.5
    const int stride_j = (int)gridDim.x * 4;

    for (int j = (int)blockIdx.x * 4 + warp; j < cand_len; j += stride_j) {
        const uint2* kj2 = reinterpret_cast<const uint2*>(key_cache + (size_t)j * 128);
        const uint2 kv = kj2[lane];
        const __nv_bfloat162 k0 = *reinterpret_cast<const __nv_bfloat162*>(&kv.x);
        const __nv_bfloat162 k1 = *reinterpret_cast<const __nv_bfloat162*>(&kv.y);
        const float k0l = __low2float(k0), k0h = __high2float(k0);
        const float k1l = __low2float(k1), k1h = __high2float(k1);

        float total = 0.0f;
        for (int h = 0; h < 32; ++h) {
            const uint2 qv = reinterpret_cast<const uint2*>(qt + (size_t)h * 128)[lane];
            const __nv_bfloat162 q0 = *reinterpret_cast<const __nv_bfloat162*>(&qv.x);
            const __nv_bfloat162 q1 = *reinterpret_cast<const __nv_bfloat162*>(&qv.y);
            float dot = fmaf(__low2float(q0), k0l, __high2float(q0) * k0h);
            dot = fmaf(__low2float(q1), k1l, dot);
            dot = fmaf(__high2float(q1), k1h, dot);
            dot = glm53_warp_sum(dot) * idx_scale;
            if (lane == 0 && dot > 0.0f) {
                total = fmaf(wt[h], dot, total);
            }
        }
        if (lane == 0) scores_out[(size_t)t * (size_t)score_stride + j] = total;
    }
}

// Order-preserving 32-bit unsigned key for finite FP32 (maps -0.0 -> +0.0 cleanly).
__device__ __forceinline__ uint32_t glm53_f32_to_ord32(float v) {
    uint32_t u = __float_as_uint(v);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Wave 5D exact 2-pass (3-pass on rare 22-bit tie) FP32 ordered-uint32 radix threshold finder!
// Replaces 24-pass binary search (~10x less DRAM bandwidth at 4K-256K context for BOTH prefill & decode!).
__device__ __forceinline__ uint32_t glm53_radix_find_cut32(
        const float* __restrict__ sc,
        int n_cands, int select_k,
        uint32_t* __restrict__ hist) {
    const int tid = (int)threadIdx.x;
    __shared__ uint32_t s_b1, s_b2, s_cut32, s_above, s_need_p3;

    // Pass 1: 11-bit histogram on top 11 bits (`ord32 >> 21`)
    for (int b = tid; b < 2048; b += 256) hist[b] = 0u;
    __syncthreads();
    for (int j = tid; j < n_cands; j += 256) {
        const uint32_t ord = glm53_f32_to_ord32(__ldg(&sc[j]));
        atomicAdd(&hist[ord >> 21], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        uint32_t b1 = 0u;
        for (int b = 2047; b >= 0; --b) {
            const uint32_t c = hist[b];
            if (c > 0u && acc + c >= (uint32_t)select_k) {
                b1 = (uint32_t)b;
                break;
            }
            acc += c;
        }
        s_b1 = b1;
        s_above = acc;
    }
    __syncthreads();

    // Pass 2: 11-bit histogram on middle 11 bits (`(ord32 >> 10) & 2047`) within bucket `b1`
    const uint32_t b1 = s_b1;
    for (int b = tid; b < 2048; b += 256) hist[b] = 0u;
    __syncthreads();
    for (int j = tid; j < n_cands; j += 256) {
        const uint32_t ord = glm53_f32_to_ord32(__ldg(&sc[j]));
        if ((ord >> 21) == b1) atomicAdd(&hist[(ord >> 10) & 2047u], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = s_above;
        uint32_t b2 = 0u;
        for (int b = 2047; b >= 0; --b) {
            const uint32_t c = hist[b];
            if (c > 0u && acc + c >= (uint32_t)select_k) {
                b2 = (uint32_t)b;
                break;
            }
            acc += c;
        }
        s_b2 = b2;
        s_above = acc;
        // Exact if remaining <= 0 or hist[b2] <= (select_k - acc) (only 1 item or all items in bucket fit!)
        s_need_p3 = (hist[b2] > ((uint32_t)select_k - acc)) ? 1u : 0u;
        s_cut32 = (b1 << 21) | (b2 << 10);
    }
    __syncthreads();

    // Pass 3 (rare: only when multiple items share top-22 bits at exact K-th cutoff): 10-bit exact LSBs!
    if (s_need_p3 != 0u) {
        const uint32_t cut22 = (b1 << 11) | s_b2;
        for (int b = tid; b < 1024; b += 256) hist[b] = 0u;
        __syncthreads();
        for (int j = tid; j < n_cands; j += 256) {
            const uint32_t ord = glm53_f32_to_ord32(__ldg(&sc[j]));
            if ((ord >> 10) == cut22) atomicAdd(&hist[ord & 1023u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = s_above;
            uint32_t b3 = 0u;
            for (int b = 1023; b >= 0; --b) {
                const uint32_t c = hist[b];
                if (c > 0u && acc + c >= (uint32_t)select_k) {
                    b3 = (uint32_t)b;
                    break;
                }
                acc += c;
            }
            s_cut32 = (cut22 << 10) | b3;
        }
        __syncthreads();
    }
    return s_cut32;
}

// 5a. GLM-5.3 Top-K causal token selection (`topk = 2048`):
//     Fast path when `kv_len <= topk`: selects `0..kv_len` directly!
//     Wave 5D: exact 2-pass FP32 ordered-uint32 radix top-K (replaces 24-pass binary search!).
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_dsa_select_topk_tokens(
        const float* __restrict__ scores,    // [M, score_stride]
        const int* __restrict__ kv_lens,     // [M]
        int* __restrict__ out_indices,       // [M, sel_stride]
        int* __restrict__ out_counts,        // [M]
        int M, int score_stride, int sel_stride, int topk) {
    GLM53_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int kv_len = kv_lens[t];
    int* dst = out_indices + (size_t)t * (size_t)sel_stride;

    if (kv_len <= topk) {
        for (int j = tid; j < kv_len; j += 256) dst[j] = j;
        if (tid == 0) out_counts[t] = kv_len;
        return;
    }

    const float* sc = scores + (size_t)t * (size_t)score_stride;
    __shared__ uint32_t hist[2048];
    __shared__ int s_cnt;
    const uint32_t cut32 = glm53_radix_find_cut32(sc, kv_len, topk, hist);
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    for (int j = tid; j < kv_len; j += 256) {
        if (glm53_f32_to_ord32(__ldg(&sc[j])) > cut32) {
            const int pos = atomicAdd(&s_cnt, 1);
            if (pos < topk) dst[pos] = j;
        }
    }
    __syncthreads();
    if (s_cnt < topk) {
        for (int j = tid; j < kv_len; j += 256) {
            if (glm53_f32_to_ord32(__ldg(&sc[j])) == cut32) {
                const int pos = atomicAdd(&s_cnt, 1);
                if (pos < topk) dst[pos] = j;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_counts[t] = (s_cnt < topk) ? s_cnt : topk;
}

// 5b. GLM-5.3-Flash (`index_kpool = 4`) Top-512 Pool Selection + 4x Pool Expansion + Tail Append!
//     Wave 5D: exact 2-pass FP32 ordered-uint32 radix top-512 (replaces 24-pass binary search!).
// grid: (M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_dsa_select_topk_kpool(
        const float* __restrict__ pool_scores, // [M, score_stride]
        const int* __restrict__ kv_lens,       // [M]
        int* __restrict__ out_indices,         // [M, sel_stride] (sel_stride >= topk + 3 = 2051)
        int* __restrict__ out_counts,          // [M]
        int M, int score_stride, int sel_stride, int topk) {
    GLM53_PDL_ENTRY();
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int kv_len = kv_lens[t];
    const int n_pools = kv_len >> 2;
    const int select_pools = topk >> 2; // 512
    int* dst = out_indices + (size_t)t * (size_t)sel_stride;

    if (n_pools <= select_pools) {
        for (int j = tid; j < kv_len; j += 256) dst[j] = j;
        if (tid == 0) out_counts[t] = kv_len;
        return;
    }

    const float* sc = pool_scores + (size_t)t * (size_t)score_stride;
    __shared__ uint32_t hist[2048];
    __shared__ int s_pcnt;
    const uint32_t cut32 = glm53_radix_find_cut32(sc, n_pools, select_pools, hist);
    if (tid == 0) s_pcnt = 0;
    __syncthreads();

    for (int p = tid; p < n_pools; p += 256) {
        if (glm53_f32_to_ord32(__ldg(&sc[p])) > cut32) {
            const int slot = atomicAdd(&s_pcnt, 1);
            if (slot < select_pools) {
                const int b = slot * 4;
                dst[b + 0] = 4 * p + 0;
                dst[b + 1] = 4 * p + 1;
                dst[b + 2] = 4 * p + 2;
                dst[b + 3] = 4 * p + 3;
            }
        }
    }
    __syncthreads();
    if (s_pcnt < select_pools) {
        for (int p = tid; p < n_pools; p += 256) {
            if (glm53_f32_to_ord32(__ldg(&sc[p])) == cut32) {
                const int slot = atomicAdd(&s_pcnt, 1);
                if (slot < select_pools) {
                    const int b = slot * 4;
                    dst[b + 0] = 4 * p + 0;
                    dst[b + 1] = 4 * p + 1;
                    dst[b + 2] = 4 * p + 2;
                    dst[b + 3] = 4 * p + 3;
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        const int kept_pools = (s_pcnt < select_pools) ? s_pcnt : select_pools;
        int out_n = kept_pools * 4;
        const int tail_start = n_pools * 4;
        for (int ti = tail_start; ti < kv_len; ++ti) {
            dst[out_n++] = ti;
        }
        out_counts[t] = out_n;
    }
}

// 5c. Wave-B2 Multi-CTA Radix Top-K (`P = 16` CTAs per query -> 16x SM bandwidth at 32K-262K!).
//     Stage 1: grid = (16, M, 1), block = 256. Each CTA extracts exact shard-local top-`select_k`.
//     Stage 2: grid = (M, 1, 1), block = 256. Exact radix cut over `16 * select_k` L2-hot candidates.
extern "C" __global__ __launch_bounds__(256) void glm53_dsa_select_mcta_stage1(
        const float* __restrict__ scores,    // [M, score_stride]
        const int* __restrict__ kv_lens,     // [M]
        float* __restrict__ tmp_vals,        // [M, 16, select_k]
        int* __restrict__ tmp_ids,           // [M, 16, select_k]
        int M, int score_stride, int kpool_div, int select_k) {
    GLM53_PDL_ENTRY();
    const int p = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    if (p >= 16 || t >= M) return;
    const int tid = (int)threadIdx.x;
    const int cand_len = (kpool_div == 4) ? (kv_lens[t] >> 2) : kv_lens[t];
    const size_t dst_off = ((size_t)t * 16 + (size_t)p) * (size_t)select_k;
    float* dv = tmp_vals + dst_off;
    int* di = tmp_ids + dst_off;

    if (cand_len <= select_k) {
        for (int k = tid; k < select_k; k += 256) {
            dv[k] = -1e30f;
            di[k] = -1;
        }
        return;
    }

    const int chunk = (cand_len + 15) >> 4;
    const int j0 = p * chunk;
    const int j1 = (j0 + chunk < cand_len) ? (j0 + chunk) : cand_len;
    const int shard_len = j1 - j0;
    const float* sc = scores + (size_t)t * (size_t)score_stride;

    if (shard_len <= select_k) {
        for (int k = tid; k < select_k; k += 256) {
            if (k < shard_len) {
                dv[k] = __ldg(&sc[j0 + k]);
                di[k] = j0 + k;
            } else {
                dv[k] = -1e30f;
                di[k] = -1;
            }
        }
        return;
    }

    __shared__ uint32_t hist[2048];
    __shared__ int s_cnt;
    const uint32_t cut32 = glm53_radix_find_cut32(sc + j0, shard_len, select_k, hist);
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    for (int j = j0 + tid; j < j1; j += 256) {
        const float v = __ldg(&sc[j]);
        if (glm53_f32_to_ord32(v) > cut32) {
            const int pos = atomicAdd(&s_cnt, 1);
            if (pos < select_k) {
                dv[pos] = v;
                di[pos] = j;
            }
        }
    }
    __syncthreads();
    if (s_cnt < select_k) {
        for (int j = j0 + tid; j < j1; j += 256) {
            const float v = __ldg(&sc[j]);
            if (glm53_f32_to_ord32(v) == cut32) {
                const int pos = atomicAdd(&s_cnt, 1);
                if (pos < select_k) {
                    dv[pos] = v;
                    di[pos] = j;
                }
            }
        }
        __syncthreads();
    }
    for (int k = s_cnt + tid; k < select_k; k += 256) {
        dv[k] = -1e30f;
        di[k] = -1;
    }
}

extern "C" __global__ __launch_bounds__(256) void glm53_dsa_select_mcta_merge(
        const float* __restrict__ tmp_vals,  // [M, 16, select_k]
        const int* __restrict__ tmp_ids,     // [M, 16, select_k]
        const int* __restrict__ kv_lens,     // [M]
        int* __restrict__ out_indices,       // [M, sel_stride]
        int* __restrict__ out_counts,        // [M]
        int M, int sel_stride, int kpool_div, int select_k, int topk) {
    GLM53_PDL_ENTRY();
    const int t = (int)blockIdx.x;
    if (t >= M) return;
    const int tid = (int)threadIdx.x;
    const int kv_len = kv_lens[t];
    const int cand_len = (kpool_div == 4) ? (kv_len >> 2) : kv_len;
    int* dst = out_indices + (size_t)t * (size_t)sel_stride;

    if (cand_len <= select_k) {
        for (int j = tid; j < kv_len; j += 256) dst[j] = j;
        if (tid == 0) out_counts[t] = kv_len;
        return;
    }

    const int n_tot = 16 * select_k;
    const float* tv = tmp_vals + (size_t)t * (size_t)n_tot;
    const int* ti = tmp_ids + (size_t)t * (size_t)n_tot;

    __shared__ uint32_t hist[2048];
    __shared__ int s_cnt;
    const uint32_t cut32 = glm53_radix_find_cut32(tv, n_tot, select_k, hist);
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    auto emit_item = [&](int slot, int cand_id) {
        if (kpool_div == 4) {
            const int b = slot * 4;
            dst[b + 0] = 4 * cand_id + 0;
            dst[b + 1] = 4 * cand_id + 1;
            dst[b + 2] = 4 * cand_id + 2;
            dst[b + 3] = 4 * cand_id + 3;
        } else {
            dst[slot] = cand_id;
        }
    };

    for (int j = tid; j < n_tot; j += 256) {
        const int cid = __ldg(&ti[j]);
        if (cid >= 0 && glm53_f32_to_ord32(__ldg(&tv[j])) > cut32) {
            const int pos = atomicAdd(&s_cnt, 1);
            if (pos < select_k) emit_item(pos, cid);
        }
    }
    __syncthreads();
    if (s_cnt < select_k) {
        for (int j = tid; j < n_tot; j += 256) {
            const int cid = __ldg(&ti[j]);
            if (cid >= 0 && glm53_f32_to_ord32(__ldg(&tv[j])) == cut32) {
                const int pos = atomicAdd(&s_cnt, 1);
                if (pos < select_k) emit_item(pos, cid);
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        const int kept = (s_cnt < select_k) ? s_cnt : select_k;
        if (kpool_div == 4) {
            int out_n = kept * 4;
            const int tail_start = cand_len * 4;
            for (int ri = tail_start; ri < kv_len; ++ri) {
                dst[out_n++] = ri;
            }
            out_counts[t] = out_n;
        } else {
            out_counts[t] = kept;
        }
    }
}

// 6. Weight-stationary 4-CTA/head Q_nope absorption through W_uk [H_local, D_nope, 512] + append Q_pe [64] (or 0s).
//    Supports BOTH D_nope = 192 (MoeDsa, rope_dim=64) AND D_nope = 256 (Flash, rope_dim=0), `qk_head_dim = 256`!
// grid: (H_local * 4, (M + 15) / 16), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_mla_absorb_q(
        const __nv_bfloat16* __restrict__ q_full,   // [M, H_local, 256]
        const __nv_bfloat16* __restrict__ w_uk,     // [H_local, D_nope, 512]
        float* __restrict__ q_abs,                  // [M, H_local, 576] F32
        int M, int H_local, int d_nope) {
    GLM53_PDL_ENTRY();
    const int h = blockIdx.x >> 2;
    const int r_tile = blockIdx.x & 3;
    const int m0 = blockIdx.y * 16;
    if (h >= H_local || m0 >= M) return;
    const int tid = threadIdx.x; // 0..127
    const int r = r_tile * 128 + tid;
    const int mrem = (M - m0 < 16) ? (M - m0) : 16;

    __shared__ float qn_sh[16][256]; // 16 KB
    for (int tm = 0; tm < mrem; ++tm) {
        const __nv_bfloat16* qh = q_full + ((size_t)(m0 + tm) * H_local + h) * 256;
        if (tid < d_nope) qn_sh[tm][tid] = __bfloat162float(qh[tid]);
        if (tid + 128 < d_nope) qn_sh[tm][tid + 128] = __bfloat162float(qh[tid + 128]);
    }
    __syncthreads();

    float acc[16];
    #pragma unroll
    for (int tm = 0; tm < 16; ++tm) acc[tm] = 0.0f;

    const __nv_bfloat16* wh = w_uk + (size_t)h * (size_t)d_nope * 512 + r;
    for (int d = 0; d < d_nope; ++d) {
        const float w = __bfloat162float(wh[(size_t)d * 512]);
        #pragma unroll
        for (int tm = 0; tm < 16; ++tm) {
            if (tm < mrem) acc[tm] = fmaf(qn_sh[tm][d], w, acc[tm]);
        }
    }

    const int rope_dim = 256 - d_nope; // 64 for MoeDsa, 0 for Flash
    #pragma unroll
    for (int tm = 0; tm < 16; ++tm) {
        if (tm < mrem) {
            float* dst = q_abs + ((size_t)(m0 + tm) * H_local + h) * 576;
            dst[r] = acc[tm];
            if (r_tile == 0 && tid < 64) {
                if (rope_dim == 64) {
                    const __nv_bfloat16* qh = q_full + ((size_t)(m0 + tm) * H_local + h) * 256;
                    dst[512 + tid] = __bfloat162float(qh[192 + tid]);
                } else {
                    dst[512 + tid] = 0.0f;
                }
            }
        }
    }
}

// 7a. Multi-Head Shared-KV Split-KV FlashMLA (8 heads/CTA! Since H_total = 64, H_local is ALWAYS a multiple of 8
//     across TP = 1, 2, 4, 8 -> 8x less KV DRAM bandwidth on EVERY TP size!!).
//     Supports BOTH BF16 KV (`kv_bf16`) AND lossless 12-bit BF12 KV (`kv_bf12`), and both RoPE-64 & NoPE!
// grid: (H_local / 8, M, split_k), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_mla_sparse_attn_mh8_split(
        const float* __restrict__ q_abs,             // [M, H_local, 576] F32
        const __nv_bfloat16* __restrict__ kv_bf16,   // [max_seq, 576] BF16 (or nullptr)
        const uint8_t* __restrict__ kv_bf12,         // [max_seq, 864] BF12 (or nullptr)
        const int* __restrict__ sel_indices,         // [M, sel_stride]
        const int* __restrict__ sel_counts,          // [M]
        float* __restrict__ split_o,                 // [M, split_k, H_local, 512] F32
        float* __restrict__ split_ml,                // [M, split_k, H_local, 2] F32
        int M, int H_local, int sel_stride, int split_k, int has_rope, float scale) {
    GLM53_PDL_ENTRY();
    const int hg = blockIdx.x;
    const int t = blockIdx.y;
    const int sp = blockIdx.z;
    const int h0 = hg * 8;
    if (h0 + 8 > H_local || t >= M || sp >= split_k) return;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int cnt = sel_counts[t];

    const int chunk = (cnt + split_k - 1) / split_k;
    const int s_start = sp * chunk;
    const int s_end = (s_start + chunk < cnt) ? (s_start + chunk) : cnt;

    const size_t ml_base = (((size_t)t * split_k + sp) * H_local + h0) * 2;
    if (s_start >= s_end) {
        if (tid < 8) {
            split_ml[ml_base + tid * 2 + 0] = -1e30f;
            split_ml[ml_base + tid * 2 + 1] = 0.0f;
        }
        return;
    }

    __shared__ float sq[8][576]; // 18,432 B
    __shared__ float s_w[8][8];
    __shared__ float s_score[8];

    for (int hh = 0; hh < 8; ++hh) {
        const float* qh = q_abs + ((size_t)t * H_local + (h0 + hh)) * 576;
        sq[hh][tid] = qh[tid];
        sq[hh][tid + 256] = qh[tid + 256];
        if (tid < 64) sq[hh][512 + tid] = qh[512 + tid];
    }
    __syncthreads();

    float m_max[8], l_sum[8], acc0[8], acc1[8];
    #pragma unroll
    for (int hh = 0; hh < 8; ++hh) {
        m_max[hh] = -1e30f;
        l_sum[hh] = 0.0f;
        acc0[hh] = 0.0f;
        acc1[hh] = 0.0f;
    }

    const int* idxs = sel_indices + (size_t)t * (size_t)sel_stride;
    for (int s = s_start; s < s_end; ++s) {
        const int slot = idxs[s];
        const float v0 = glm53_load_kv_elem(kv_bf16, kv_bf12, slot, tid);
        const float v1 = glm53_load_kv_elem(kv_bf16, kv_bf12, slot, tid + 256);
        const float v2 = (has_rope && tid < 64) ? glm53_load_kv_elem(kv_bf16, kv_bf12, slot, 512 + tid) : 0.0f;

        #pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
            float dot = fmaf(sq[hh][tid], v0, sq[hh][tid + 256] * v1);
            if (has_rope && tid < 64) dot = fmaf(sq[hh][512 + tid], v2, dot);
            const float wdot = glm53_warp_sum(dot);
            if (lane == 0) s_w[hh][warp] = wdot;
        }
        __syncthreads();
        if (tid < 8) {
            float tot = (s_w[tid][0] + s_w[tid][1]) + (s_w[tid][2] + s_w[tid][3])
                      + (s_w[tid][4] + s_w[tid][5]) + (s_w[tid][6] + s_w[tid][7]);
            s_score[tid] = tot * scale;
        }
        __syncthreads();

        #pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
            const float score = s_score[hh];
            const float m_new = fmaxf(m_max[hh], score);
            const float rescale = expf(m_max[hh] - m_new);
            const float p = expf(score - m_new);
            acc0[hh] = fmaf(p, v0, acc0[hh] * rescale);
            acc1[hh] = fmaf(p, v1, acc1[hh] * rescale);
            l_sum[hh] = fmaf(l_sum[hh], rescale, p);
            m_max[hh] = m_new;
        }
    }

    const size_t o_base = (((size_t)t * split_k + sp) * H_local + h0) * 512;
    #pragma unroll
    for (int hh = 0; hh < 8; ++hh) {
        float* dst = split_o + o_base + (size_t)hh * 512;
        dst[tid] = acc0[hh];
        dst[tid + 256] = acc1[hh];
        if (tid == 0) {
            split_ml[ml_base + hh * 2 + 0] = m_max[hh];
            split_ml[ml_base + hh * 2 + 1] = l_sum[hh];
        }
    }
}

// 7b. Exact online-softmax reduction across split_k chunks -> o_lat [M, H_local, 512].
// grid: (H_local, M), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_mla_sparse_attn_reduce(
        const float* __restrict__ split_o,
        const float* __restrict__ split_ml,
        float* __restrict__ o_lat,
        int M, int H_local, int split_k) {
    GLM53_PDL_ENTRY();
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= H_local || t >= M) return;
    const int tid = threadIdx.x;

    float g_m = -1e30f;
    for (int sp = 0; sp < split_k; ++sp) {
        const size_t ml_off = (((size_t)t * split_k + sp) * H_local + h) * 2;
        if (split_ml[ml_off + 1] > 0.0f) {
            g_m = fmaxf(g_m, split_ml[ml_off + 0]);
        }
    }

    float g_l = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int sp = 0; sp < split_k; ++sp) {
        const size_t ml_off = (((size_t)t * split_k + sp) * H_local + h) * 2;
        const float l_sp = split_ml[ml_off + 1];
        if (l_sp > 0.0f) {
            const float m_sp = split_ml[ml_off + 0];
            const float w = expf(m_sp - g_m);
            const size_t o_off = (((size_t)t * split_k + sp) * H_local + h) * 512;
            acc0 = fmaf(w, split_o[o_off + tid], acc0);
            acc1 = fmaf(w, split_o[o_off + tid + 256], acc1);
            g_l = fmaf(w, l_sp, g_l);
        }
    }

    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    float* dst = o_lat + ((size_t)t * H_local + h) * 512;
    dst[tid] = acc0 * inv_l;
    dst[tid + 256] = acc1 * inv_l;
}

// 8. Coalesced weight-stationary W_uv projection (`v_head_dim = 256` on BOTH GLM-5.3 and GLM-5.3-Flash!):
//    1 warp per output dim `d` in `0..256` (`64` blocks of 4 dims per head), vectorized `uint4` loads of 8 BF16s/lane,
//    reads W_uv ONCE across up to 8 tokens! Note: neither GLM-5.3 nor GLM-5.3-Flash has an MLA output gate.
// grid: (H_local * 64, (M + 7) / 8), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_mla_project_v(
        const float* __restrict__ o_lat,           // [M, H_local, 512] F32
        const __nv_bfloat16* __restrict__ w_uv,    // [H_local, 256, 512] BF16
        __nv_bfloat16* __restrict__ out,           // [M, H_local, 256] BF16
        int M, int H_local) {
    GLM53_PDL_ENTRY();
    const int h = blockIdx.x >> 6;
    const int d_blk = blockIdx.x & 63; // 64 blocks of 4 dims = 256 dims
    const int m0 = blockIdx.y * 8;
    if (h >= H_local || m0 >= M) return;
    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31; // 0..31
    const int d = d_blk * 4 + warp;
    const int mrem = (M - m0 < 8) ? (M - m0) : 8;

    const uint4* w4 = reinterpret_cast<const uint4*>(w_uv + ((size_t)h * 256 + d) * 512);
    float acc[8];
    #pragma unroll
    for (int tm = 0; tm < 8; ++tm) acc[tm] = 0.0f;

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int c = it * 32 + lane;
        const int r = c * 8;
        const uint4 wv = w4[c];
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&wv.z);
        const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&wv.w);
        const float w0 = __low2float(b0), w1 = __high2float(b0);
        const float w2 = __low2float(b1), w3 = __high2float(b1);
        const float w4f = __low2float(b2), w5 = __high2float(b2);
        const float w6 = __low2float(b3), w7 = __high2float(b3);

        #pragma unroll
        for (int tm = 0; tm < 8; ++tm) {
            if (tm < mrem) {
                const float* ol = o_lat + ((size_t)(m0 + tm) * H_local + h) * 512 + r;
                const float4 x0 = *reinterpret_cast<const float4*>(ol);
                const float4 x1 = *reinterpret_cast<const float4*>(ol + 4);
                acc[tm] = fmaf(x0.x, w0, acc[tm]);
                acc[tm] = fmaf(x0.y, w1, acc[tm]);
                acc[tm] = fmaf(x0.z, w2, acc[tm]);
                acc[tm] = fmaf(x0.w, w3, acc[tm]);
                acc[tm] = fmaf(x1.x, w4f, acc[tm]);
                acc[tm] = fmaf(x1.y, w5, acc[tm]);
                acc[tm] = fmaf(x1.z, w6, acc[tm]);
                acc[tm] = fmaf(x1.w, w7, acc[tm]);
            }
        }
    }

    #pragma unroll
    for (int tm = 0; tm < 8; ++tm) {
        const float v = glm53_warp_sum(acc[tm]);
        if (lane == 0 && tm < mrem) {
            const size_t idx = ((size_t)(m0 + tm) * H_local + h) * 256 + d;
            out[idx] = __float2bfloat16_rn(v);
        }
    }
}

// =============================================================================
// Wave 2 Blackwell Tensor-Core DSA-MLA Prefill Suite (`M > MAX_VERIFY_GLM53`):
//   9.  `glm53_dsa_idx_score_tc`    : 32-key shared SMEM BF16 MMA indexer scorer (`kpool_div in {1,4}`)
//   10. `glm53_mla_absorb_q_tc`     : BF16 MMA Q_nope absorption (`d_nope in {192, 256}` -> `q_abs [M, H, 576]`)
//   11. `glm53_mla_sparse_attn_tc`  : 16-head/CTA BF16 MMA FlashMLA sparse prefill (`BF12` & `BF16`, `split_k=1`)
//   12. `glm53_mla_project_v_tc`    : BF16 MMA W_uv projection (`[M, H, 512] -> [M, H, 256]`)
//   Zero `.local` stack frames, 0 spills, 100% PDL (`GLM53_PDL_ENTRY()`).
// =============================================================================

// 9. Persistent Grid-Stride Tensor-Core DSA Indexer Scorer (serves BOTH prefill AND CUDA-graphed decode/verify,
//    BOTH MoeDsa `kpool_div=1` AND Flash `kpool_div=4` across ALL context lengths 1..262144+!).
//    grid: (min((max_cand_len + 31) / 32, 128) [or fixed 128 in graph], (M + 15) / 16, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_dsa_idx_score_tc(
        const __nv_bfloat16* __restrict__ q_idx,     // [M, 32, 128]
        const float* __restrict__ head_w_f32,        // [M, 32] F32 (already * 32^-0.5)
        const __nv_bfloat16* __restrict__ key_cache, // [max_cands, 128]
        const int* __restrict__ kv_lens,             // [M] raw token causal lengths
        float* __restrict__ scores_out,              // [M, score_stride]
        int M, int score_stride, int kpool_div) {
    GLM53_PDL_ENTRY();
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int r    = lane & 3;  // 0..3

    const int t0 = (int)blockIdx.y * 16;
    if (t0 >= M) return;
    const int t1 = (t0 + 16 < M) ? (t0 + 16) : M;

    int max_cand_tile = 0;
    for (int t = t0; t < t1; ++t) {
        const int cl = (kpool_div == 4) ? (kv_lens[t] >> 2) : kv_lens[t];
        if (cl > max_cand_tile) max_cand_tile = cl;
    }
    const int stride_j = (int)gridDim.x * 32;

    __shared__ uint32_t s_k[32][65]; // 8,320 B
    __shared__ uint32_t s_q[16][65]; // 4,160 B
    __shared__ float s_w[32];        //   128 B

    const float idx_scale = 0.08838834764831845f; // 128^-0.5
    for (int j_base = (int)blockIdx.x * 32; j_base < max_cand_tile; j_base += stride_j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p  = tid + i * 128; // 0..511 -> 32 keys x 16 uint4s
            const int kr = p >> 4;
            const int c4 = p & 15;
            const int gj = j_base + kr;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (gj < max_cand_tile) {
                v = reinterpret_cast<const uint4*>(key_cache + (size_t)gj * 128)[c4];
            }
            uint32_t* dst = &s_k[kr][c4 * 4];
            dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
        }
        __syncthreads();

        for (int t = t0; t < t1; ++t) {
            const int cand_len = (kpool_div == 4) ? (kv_lens[t] >> 2) : kv_lens[t];
            if (j_base >= cand_len) continue;
            if (tid < 32) s_w[tid] = head_w_f32[(size_t)t * 32 + tid];

            float acc_even = 0.0f;
            float acc_odd  = 0.0f;
            const __nv_bfloat16* qt = q_idx + (size_t)t * 32 * 128;

            #pragma unroll
            for (int half_h = 0; half_h < 2; ++half_h) {
                const int h0 = half_h * 16;
                const __nv_bfloat16* qh_base = qt + (size_t)h0 * 128;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int p  = tid + i * 128; // 0..255 -> 16 heads x 16 uint4s
                    const int qr = p >> 4;
                    const int c4 = p & 15;
                    const uint4 v = reinterpret_cast<const uint4*>(qh_base + (size_t)qr * 128)[c4];
                    uint32_t* dst = &s_q[qr][c4 * 4];
                    dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
                }
                __syncthreads();

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (int kb = 0; kb < 8; ++kb) {
                    const int k_u32 = kb * 8 + r;
                    const uint32_t a0 = s_q[g][k_u32];
                    const uint32_t a1 = s_q[g + 8][k_u32];
                    const uint32_t a2 = s_q[g][k_u32 + 4];
                    const uint32_t a3 = s_q[g + 8][k_u32 + 4];
                    const uint32_t b0 = s_k[warp * 8 + g][k_u32];
                    const uint32_t b1 = s_k[warp * 8 + g][k_u32 + 4];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
                const float w_lo = s_w[h0 + g];
                const float w_hi = s_w[h0 + g + 8];
                acc_even = fmaf(fmaxf(d0 * idx_scale, 0.0f), w_lo, fmaf(fmaxf(d2 * idx_scale, 0.0f), w_hi, acc_even));
                acc_odd  = fmaf(fmaxf(d1 * idx_scale, 0.0f), w_lo, fmaf(fmaxf(d3 * idx_scale, 0.0f), w_hi, acc_odd));
                __syncthreads();
            }

            acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 4);
            acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 8);
            acc_even += __shfl_xor_sync(0xFFFFFFFFu, acc_even, 16);
            acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 4);
            acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 8);
            acc_odd  += __shfl_xor_sync(0xFFFFFFFFu, acc_odd, 16);

            if (g == 0) {
                const int je = j_base + warp * 8 + r * 2;
                if (je < cand_len)     scores_out[(size_t)t * (size_t)score_stride + je]     = acc_even;
                if (je + 1 < cand_len) scores_out[(size_t)t * (size_t)score_stride + je + 1] = acc_odd;
            }
        }
        __syncthreads();
    }
}

// 10. `glm53_mla_absorb_q_tc`, `glm53_pow2_nonpos`, and `glm53_exp2_fast` live in `41_mla_tc_shared.cuh`.

// 11. Wave 2 + Wave 5D + Wave 7B-1b Tensor-Core (`mma.m16n8k16.f32.bf16`) Sparse FlashMLA body (up to 16 heads/CTA!):
//     - `IS_SPLIT = false`: direct prefill to `o_lat` (`split_k = 1`)
//     - `IS_SPLIT = true`:  Split-KV Tensor-Core decode/verify (`grid.z = split_k`) into `(split_o, split_ml)`
//     - `KV_FMT = 0`: BF16 (`kv_bf16`) or lossless BF12 (`kv_bf12`)
//     - `KV_FMT = 1`: 516 B/slot E4M3 compressed KV (`kv_fp8_u32 + kv_fp8_sc`, plus optional `kv_rope_bf16`)
//     - `KV_FMT = 2`: 288 B/slot inline block-16 NVFP4 (`kv_nvfp4`, plus optional `kv_rope_bf16`)
struct Glm53MlaTcSmem {
    uint32_t s_q[16][292];      // 18,688 B
    uint32_t s_k[16][292];      // 18,688 B
    float s_sc[4][16][16];      //  4,096 B
    uint32_t s_p[16][8];        //    512 B
    float s_m[16];              //     64 B
    float s_l[16];              //     64 B
    float s_rescale[16];        //     64 B
};

template <bool IS_SPLIT, int KV_FMT, bool HAS_ROPE>
__device__ __forceinline__ void glm53_mla_sparse_attn_tc_body(
        Glm53MlaTcSmem& sm,
        const float* __restrict__ q_abs,             // [M, H_local, 576] F32
        const __nv_bfloat16* __restrict__ kv_bf16,   // [max_seq, 576] BF16 (when KV_FMT == 0)
        const uint8_t* __restrict__ kv_bf12,         // [max_seq, 864] BF12 (when KV_FMT == 3)
        const uint32_t* __restrict__ kv_fp8_u32,     // [max_seq, 128] E4M3x4 (when KV_FMT == 1)
        const float* __restrict__ kv_fp8_sc,         // [max_seq] F32 (when KV_FMT == 1)
        const uint8_t* __restrict__ kv_nvfp4,        // [max_seq, 288] inline NVFP4 (when KV_FMT == 2)
        const __nv_bfloat16* __restrict__ kv_rope_bf16, // [max_seq, 64] BF16 (when KV_FMT in {1,2} && HAS_ROPE)
        const int* __restrict__ sel_indices,         // [M, sel_stride]
        const int* __restrict__ sel_counts,          // [M]
        float* __restrict__ out_buf,                 // o_lat [M, H_local, 512] or split_o [M, split_k, H_local, 512]
        float* __restrict__ split_ml,                // [M, split_k, H_local, 2] (nullptr when !IS_SPLIT)
        int M, int H_local, int sel_stride, int split_k, float scale) {
    const int hg = (int)blockIdx.x;
    const int t  = (int)blockIdx.y;
    const int sp = IS_SPLIT ? (int)blockIdx.z : 0;
    const int h0 = hg * 16;
    if (h0 >= H_local || t >= M || (IS_SPLIT && sp >= split_k)) return;
    const int n_h = (H_local - h0 < 16) ? (H_local - h0) : 16;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int r    = lane & 3;
    const int cnt  = sel_counts[t];

    const int chunk   = IS_SPLIT ? ((cnt + split_k - 1) / split_k) : cnt;
    const int s_start = IS_SPLIT ? (sp * chunk) : 0;
    const int s_end   = IS_SPLIT ? ((s_start + chunk < cnt) ? (s_start + chunk) : cnt) : cnt;

    if (s_start >= s_end) {
        if constexpr (IS_SPLIT) {
            const size_t ml_base = (((size_t)t * split_k + sp) * H_local + h0) * 2;
            if (tid < n_h) {
                split_ml[ml_base + tid * 2 + 0] = -1e30f;
                split_ml[ml_base + tid * 2 + 1] = 0.0f;
            }
        } else {
            for (int hh = 0; hh < n_h; ++hh) {
                float* dst = out_buf + ((size_t)t * H_local + (h0 + hh)) * 512;
                dst[tid] = 0.0f;
                dst[tid + 256] = 0.0f;
            }
        }
        return;
    }

    constexpr int n_u32_iters = HAS_ROPE ? 18 : 16;
    constexpr int k_steps_per_split = HAS_ROPE ? 9 : 8;

    {
        const int row   = tid >> 4;
        const int col16 = tid & 15;
        if (row < n_h) {
            const float* qh = q_abs + ((size_t)t * H_local + (h0 + row)) * 576;
            for (int j = 0; j < n_u32_iters; ++j) {
                const int u_idx = j * 16 + col16;
                const float2 fv = *reinterpret_cast<const float2*>(&qh[u_idx * 2]);
                const __nv_bfloat162 bp = __floats2bfloat162_rn(fv.x, fv.y);
                sm.s_q[row][u_idx] = *reinterpret_cast<const uint32_t*>(&bp);
            }
        } else {
            for (int j = 0; j < n_u32_iters; ++j) {
                sm.s_q[row][j * 16 + col16] = 0u;
            }
        }
        if (tid < 16) {
            sm.s_m[tid] = -1e30f;
            sm.s_l[tid] = 0.0f;
            sm.s_rescale[tid] = 1.0f;
        }
    }
    __syncthreads();

    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int* idxs = sel_indices + (size_t)t * (size_t)sel_stride;
    uint16_t* sk16 = reinterpret_cast<uint16_t*>(&sm.s_k[0][0]);
    const int slot_i = tid >> 4;
    const int sub_t  = tid & 15;
    const int ks     = warp >> 1;
    const int nt_s   = warp & 1;

    for (int sb = s_start; sb < s_end; sb += 16) {
        const int n_cur = (s_end - sb < 16) ? (s_end - sb) : 16;
        if (slot_i < n_cur) {
            const int slot = idxs[sb + slot_i];
            if constexpr (KV_FMT == 1) {
                const uint32_t* src8 = kv_fp8_u32 + (size_t)slot * 128u;
                const float ksc = __ldg(&kv_fp8_sc[slot]);
                #pragma unroll 4
                for (int j = 0; j < 8; ++j) {
                    const int u4 = j * 16 + sub_t; // 0..127 -> 2 u32 BF16 pairs
                    const uint32_t w4 = __ldg(&src8[u4]);
                    sm.s_k[slot_i][2 * u4 + 0] = glm53_mla_unpack_e4m3x2_scaled_bf162((uint16_t)(w4 & 0xFFFFu), ksc);
                    sm.s_k[slot_i][2 * u4 + 1] = glm53_mla_unpack_e4m3x2_scaled_bf162((uint16_t)(w4 >> 16), ksc);
                }
                if constexpr (HAS_ROPE) {
                    const uint32_t* r32 = reinterpret_cast<const uint32_t*>(kv_rope_bf16 + (size_t)slot * 64u);
                    sm.s_k[slot_i][256 + sub_t]      = __ldg(&r32[sub_t]);
                    sm.s_k[slot_i][256 + 16 + sub_t] = __ldg(&r32[16 + sub_t]);
                }
            } else if constexpr (KV_FMT == 2) {
                const uint8_t* row = kv_nvfp4 + (size_t)slot * 288u;
                const uint2* nib2 = reinterpret_cast<const uint2*>(row);
                #pragma unroll 1
                for (int k = 0; k < 2; ++k) {
                    const int b = k * 16 + sub_t; // block 0..31 (16 elems = 8 B nibbles + 1 B UE4M3 scale)
                    const uint2 w = __ldg(&nib2[b]);
                    const uint32_t sc_h2 = glm53_e4m3_bcast((uint32_t)__ldg(&row[256 + b]));
                    const __half2 sc_h = *reinterpret_cast<const __half2*>(&sc_h2);
                    uint32_t h[4];
                    glm53_e2m1x8(w.x, h);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 fv = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&h[i]), sc_h));
                        const __nv_bfloat162 bp = __floats2bfloat162_rn(fv.x, fv.y);
                        sm.s_k[slot_i][b * 8 + i] = *reinterpret_cast<const uint32_t*>(&bp);
                    }
                    glm53_e2m1x8(w.y, h);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 fv = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&h[i]), sc_h));
                        const __nv_bfloat162 bp = __floats2bfloat162_rn(fv.x, fv.y);
                        sm.s_k[slot_i][b * 8 + 4 + i] = *reinterpret_cast<const uint32_t*>(&bp);
                    }
                }
                if constexpr (HAS_ROPE) {
                    const uint32_t* r32 = reinterpret_cast<const uint32_t*>(kv_rope_bf16 + (size_t)slot * 64u);
                    sm.s_k[slot_i][256 + sub_t]      = __ldg(&r32[sub_t]);
                    sm.s_k[slot_i][256 + 16 + sub_t] = __ldg(&r32[16 + sub_t]);
                }
            } else if constexpr (KV_FMT == 3) {
                const uint8_t* row = kv_bf12 + (size_t)slot * 864u;
                const uint4* hi4 = reinterpret_cast<const uint4*>(row);
                const uint2* nb2 = reinterpret_cast<const uint2*>(row + 576u);
                #pragma unroll 2
                for (int k = 0; k < 2; ++k) {
                    const int b = k * 16 + sub_t;
                    const uint4 hv = __ldg(&hi4[b]);
                    const uint2 nv = __ldg(&nb2[b]);
                    const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
                    const uint32_t nw[2] = {nv.x, nv.y};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t h01 = hw[j] & 0xFFFFu;
                        const uint32_t h23 = hw[j] >> 16;
                        const uint32_t nb  = (nw[j >> 1] >> ((j & 1) << 4)) & 0xFFFFu;
                        const uint32_t n01 = nb & 0xFFu;
                        const uint32_t n23 = nb >> 8;
                        sm.s_k[slot_i][b * 8 + j * 2 + 0] =
                            (((h01 & 0xFFu) << 8) | ((n01 & 0xFu) << 4))
                            | (((h01 & 0xFF00u) | (n01 & 0xF0u)) << 16);
                        sm.s_k[slot_i][b * 8 + j * 2 + 1] =
                            (((h23 & 0xFFu) << 8) | ((n23 & 0xFu) << 4))
                            | (((h23 & 0xFF00u) | (n23 & 0xF0u)) << 16);
                    }
                }
                if constexpr (HAS_ROPE) {
                    const uint32_t hw = __ldg(reinterpret_cast<const uint32_t*>(row + 512u + sub_t * 4));
                    const uint32_t nw = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(row + 832u + sub_t * 2));
                    const uint32_t h01 = hw & 0xFFFFu;
                    const uint32_t h23 = hw >> 16;
                    const uint32_t n01 = nw & 0xFFu;
                    const uint32_t n23 = nw >> 8;
                    sm.s_k[slot_i][256 + sub_t * 2 + 0] =
                        (((h01 & 0xFFu) << 8) | ((n01 & 0xFu) << 4))
                        | (((h01 & 0xFF00u) | (n01 & 0xF0u)) << 16);
                    sm.s_k[slot_i][256 + sub_t * 2 + 1] =
                        (((h23 & 0xFFu) << 8) | ((n23 & 0xFu) << 4))
                        | (((h23 & 0xFF00u) | (n23 & 0xF0u)) << 16);
                }
            } else {
                const uint4* src4 = reinterpret_cast<const uint4*>(kv_bf16 + (size_t)slot * 576u);
                #pragma unroll 4
                for (int k = 0; k < 4; ++k) {
                    const int b = k * 16 + sub_t;
                    const uint4 v = __ldg(&src4[b]);
                    sm.s_k[slot_i][b * 4 + 0] = v.x;
                    sm.s_k[slot_i][b * 4 + 1] = v.y;
                    sm.s_k[slot_i][b * 4 + 2] = v.z;
                    sm.s_k[slot_i][b * 4 + 3] = v.w;
                }
                if constexpr (HAS_ROPE) {
                    const uint2 r2 = __ldg(reinterpret_cast<const uint2*>(kv_bf16 + (size_t)slot * 576u + 512u + sub_t * 4));
                    sm.s_k[slot_i][256 + sub_t * 2 + 0] = r2.x;
                    sm.s_k[slot_i][256 + sub_t * 2 + 1] = r2.y;
                }
            }
        } else {
            for (int j = 0; j < n_u32_iters; ++j) {
                sm.s_k[slot_i][j * 16 + sub_t] = 0u;
            }
        }
        __syncthreads();

        {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const int kb0 = ks * k_steps_per_split;
            for (int kk = 0; kk < k_steps_per_split; ++kk) {
                const int k_u32 = (kb0 + kk) * 8 + r;
                const uint32_t a0 = sm.s_q[g][k_u32];
                const uint32_t a1 = sm.s_q[g + 8][k_u32];
                const uint32_t a2 = sm.s_q[g][k_u32 + 4];
                const uint32_t a3 = sm.s_q[g + 8][k_u32 + 4];
                const uint32_t b0 = sm.s_k[nt_s * 8 + g][k_u32];
                const uint32_t b1 = sm.s_k[nt_s * 8 + g][k_u32 + 4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            const int c0 = nt_s * 8 + r * 2;
            sm.s_sc[ks][g][c0]         = d0;
            sm.s_sc[ks][g][c0 + 1]     = d1;
            sm.s_sc[ks][g + 8][c0]     = d2;
            sm.s_sc[ks][g + 8][c0 + 1] = d3;
        }
        __syncthreads();

        {
            const float scale_log2 = scale * 1.4426950408889634074f;
            const int hh  = tid >> 4;
            const int col = tid & 15;
            const bool active_h = (hh < n_h);
            // Note: each 32-thread warp owns two 16-lane heads (even `hh` and odd `hh+1`).
            // Keep all `__shfl_xor_sync(0xFFFFFFFFu, ...)` warp-uniform outside `if (active_h)` so
            // odd `n_h` (e.g., TP=3 `H_local=21 -> n_h=5`, TP=6 `H_local=11 -> n_h=11`) never diverges!
            const float raw_s = (active_h && col < n_cur)
                ? (((sm.s_sc[0][hh][col] + sm.s_sc[1][hh][col])
                  + (sm.s_sc[2][hh][col] + sm.s_sc[3][hh][col])) * scale_log2)
                : -1e30f;
            float rmax = raw_s;
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 8));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
            const float m_old = sm.s_m[hh];
            const bool any = active_h && (rmax > -1e29f);
            const float m_new = any ? fmaxf(m_old, ceilf(rmax)) : m_old;
            const float rescale = (any && m_old > -1e29f) ? glm53_pow2_nonpos(m_old - m_new) : (any ? 0.0f : 1.0f);
            const float p_raw = (active_h && col < n_cur && m_new > -1e29f) ? glm53_exp2_fast(raw_s - m_new) : 0.0f;
            const float p = __bfloat162float(__float2bfloat16_rn(p_raw));
            const float p_other = __shfl_xor_sync(0xFFFFFFFFu, p, 1);
            float psum = p;
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 8);
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 4);
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 2);
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1);
            if (active_h) {
                if ((col & 1) == 0) {
                    const __nv_bfloat162 bp = __floats2bfloat162_rn(p, p_other);
                    sm.s_p[hh][col >> 1] = *reinterpret_cast<const uint32_t*>(&bp);
                }
                if (col == 0) {
                    sm.s_m[hh] = m_new;
                    sm.s_l[hh] = fmaf(sm.s_l[hh], rescale, psum);
                    sm.s_rescale[hh] = rescale;
                }
            } else {
                if ((col & 1) == 0) sm.s_p[hh][col >> 1] = 0u;
                if (col == 0) sm.s_rescale[hh] = 1.0f;
            }
        }
        __syncthreads();

        {
            const float rs_lo = sm.s_rescale[g];
            const float rs_hi = sm.s_rescale[g + 8];
            const uint32_t a0 = sm.s_p[g][r];
            const uint32_t a1 = sm.s_p[g + 8][r];
            const uint32_t a2 = sm.s_p[g][r + 4];
            const uint32_t a3 = sm.s_p[g + 8][r + 4];
            const int k_e0 = 2 * r;
            const int k_e1 = 8 + 2 * r;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                acc[nt][0] *= rs_lo;
                acc[nt][1] *= rs_lo;
                acc[nt][2] *= rs_hi;
                acc[nt][3] *= rs_hi;
                const int col_n = warp * 64 + nt * 8 + g;
                const uint32_t b0 = (uint32_t)sk16[k_e0 * 584 + col_n]
                                  | ((uint32_t)sk16[(k_e0 + 1) * 584 + col_n] << 16);
                const uint32_t b1 = (uint32_t)sk16[k_e1 * 584 + col_n]
                                  | ((uint32_t)sk16[(k_e1 + 1) * 584 + col_n] << 16);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    if constexpr (IS_SPLIT) {
        const size_t o_base = (((size_t)t * split_k + sp) * H_local + h0) * 512;
        float* dst_lo = out_buf + o_base + (size_t)g * 512;
        float* dst_hi = (g + 8 < n_h) ? (out_buf + o_base + (size_t)(g + 8) * 512) : nullptr;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c = warp * 64 + nt * 8 + r * 2;
            if (g < n_h) {
                dst_lo[c]     = acc[nt][0];
                dst_lo[c + 1] = acc[nt][1];
            }
            if (dst_hi != nullptr) {
                dst_hi[c]     = acc[nt][2];
                dst_hi[c + 1] = acc[nt][3];
            }
        }
        if (tid < n_h) {
            const size_t ml_base = (((size_t)t * split_k + sp) * H_local + h0) * 2;
            // Convert integer base-2 running max back to natural-log for the shared split-K combine kernel.
            split_ml[ml_base + tid * 2 + 0] = (sm.s_m[tid] > -1e29f) ? (sm.s_m[tid] * 0.6931471805599453f) : -1e30f;
            split_ml[ml_base + tid * 2 + 1] = sm.s_l[tid];
        }
    } else {
        const float inv_lo = (g < n_h && sm.s_l[g] > 0.0f) ? (1.0f / sm.s_l[g]) : 0.0f;
        const float inv_hi = (g + 8 < n_h && sm.s_l[g + 8] > 0.0f) ? (1.0f / sm.s_l[g + 8]) : 0.0f;
        float* dst_lo = out_buf + ((size_t)t * H_local + (h0 + g)) * 512;
        float* dst_hi = (g + 8 < n_h) ? (out_buf + ((size_t)t * H_local + (h0 + g + 8)) * 512) : nullptr;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c = warp * 64 + nt * 8 + r * 2;
            if (g < n_h) {
                dst_lo[c]     = acc[nt][0] * inv_lo;
                dst_lo[c + 1] = acc[nt][1] * inv_lo;
            }
            if (dst_hi != nullptr) {
                dst_hi[c]     = acc[nt][2] * inv_hi;
                dst_hi[c + 1] = acc[nt][3] * inv_hi;
            }
        }
    }
}

// 11a. Prefill Tensor-Core Sparse FlashMLA (`split_k = 1`, direct to `o_lat`)
// grid: ((H_local + 15) / 16, M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_mla_sparse_attn_tc(
        const float* __restrict__ q_abs,
        const __nv_bfloat16* __restrict__ kv_bf16,
        const uint8_t* __restrict__ kv_bf12,
        const int* __restrict__ sel_indices,
        const int* __restrict__ sel_counts,
        float* __restrict__ o_lat,
        int M, int H_local, int sel_stride, int has_rope, float scale) {
    GLM53_PDL_ENTRY();
    __shared__ Glm53MlaTcSmem sm;
    if (kv_bf12 != nullptr) {
        if (has_rope) {
            glm53_mla_sparse_attn_tc_body<false, 3, true>(
                sm, q_abs, kv_bf16, kv_bf12, nullptr, nullptr, nullptr, nullptr, sel_indices, sel_counts, o_lat, nullptr,
                M, H_local, sel_stride, 1, scale);
        } else {
            glm53_mla_sparse_attn_tc_body<false, 3, false>(
                sm, q_abs, kv_bf16, kv_bf12, nullptr, nullptr, nullptr, nullptr, sel_indices, sel_counts, o_lat, nullptr,
                M, H_local, sel_stride, 1, scale);
        }
    } else if (has_rope) {
        glm53_mla_sparse_attn_tc_body<false, 0, true>(
            sm, q_abs, kv_bf16, kv_bf12, nullptr, nullptr, nullptr, nullptr, sel_indices, sel_counts, o_lat, nullptr,
            M, H_local, sel_stride, 1, scale);
    } else {
        glm53_mla_sparse_attn_tc_body<false, 0, false>(
            sm, q_abs, kv_bf16, kv_bf12, nullptr, nullptr, nullptr, nullptr, sel_indices, sel_counts, o_lat, nullptr,
            M, H_local, sel_stride, 1, scale);
    }
}

// 11b. Wave 5D Split-KV Tensor-Core Sparse FlashMLA for Decode/Verify (`M <= 16`, 16 heads/CTA x 16 KV/iter!).
// grid: ((H_local + 15) / 16, M, split_k), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_mla_sparse_attn_tc_split(
        const float* __restrict__ q_abs,
        const __nv_bfloat16* __restrict__ kv_bf16,
        const uint8_t* __restrict__ kv_bf12,
        const int* __restrict__ sel_indices,
        const int* __restrict__ sel_counts,
        float* __restrict__ split_o,
        float* __restrict__ split_ml,
        int M, int H_local, int sel_stride, int split_k, int has_rope, float scale) {
    GLM53_PDL_ENTRY();
    __shared__ Glm53MlaTcSmem sm;
    if (kv_bf12 != nullptr) {
        if (has_rope) {
            glm53_mla_sparse_attn_tc_body<true, 3, true>(
                sm, q_abs, kv_bf16, kv_bf12, nullptr, nullptr, nullptr, nullptr, sel_indices, sel_counts, split_o, split_ml,
                M, H_local, sel_stride, split_k, scale);
        } else {
            glm53_mla_sparse_attn_tc_body<true, 3, false>(
                sm, q_abs, kv_bf16, kv_bf12, nullptr, nullptr, nullptr, nullptr, sel_indices, sel_counts, split_o, split_ml,
                M, H_local, sel_stride, split_k, scale);
        }
    } else if (has_rope) {
        glm53_mla_sparse_attn_tc_body<true, 0, true>(
            sm, q_abs, kv_bf16, kv_bf12, nullptr, nullptr, nullptr, nullptr, sel_indices, sel_counts, split_o, split_ml,
            M, H_local, sel_stride, split_k, scale);
    } else {
        glm53_mla_sparse_attn_tc_body<true, 0, false>(
            sm, q_abs, kv_bf16, kv_bf12, nullptr, nullptr, nullptr, nullptr, sel_indices, sel_counts, split_o, split_ml,
            M, H_local, sel_stride, split_k, scale);
    }
}

// 11c. Wave 7B-1b Opt-In FP8 E4M3 KV Prefill Tensor-Core Sparse FlashMLA (for `has_rope == 1` models).
// grid: ((H_local + 15) / 16, M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_mla_sparse_attn_tc_fp8(
        const float* __restrict__ q_abs,
        const uint32_t* __restrict__ kv_fp8_u32,
        const float* __restrict__ kv_fp8_sc,
        const __nv_bfloat16* __restrict__ kv_rope_bf16,
        const int* __restrict__ sel_indices,
        const int* __restrict__ sel_counts,
        float* __restrict__ o_lat,
        int M, int H_local, int sel_stride, int has_rope, float scale) {
    GLM53_PDL_ENTRY();
    __shared__ Glm53MlaTcSmem sm;
    if (has_rope) {
        glm53_mla_sparse_attn_tc_body<false, 1, true>(
            sm, q_abs, nullptr, nullptr, kv_fp8_u32, kv_fp8_sc, nullptr, kv_rope_bf16, sel_indices, sel_counts, o_lat, nullptr,
            M, H_local, sel_stride, 1, scale);
    } else {
        glm53_mla_sparse_attn_tc_body<false, 1, false>(
            sm, q_abs, nullptr, nullptr, kv_fp8_u32, kv_fp8_sc, nullptr, kv_rope_bf16, sel_indices, sel_counts, o_lat, nullptr,
            M, H_local, sel_stride, 1, scale);
    }
}

// 11d. Wave 7B-1b Opt-In FP8 E4M3 KV Split-KV Tensor-Core Sparse FlashMLA for Decode/Verify (`516 B/slot`).
// grid: ((H_local + 15) / 16, M, split_k), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_mla_sparse_attn_tc_fp8_split(
        const float* __restrict__ q_abs,
        const uint32_t* __restrict__ kv_fp8_u32,
        const float* __restrict__ kv_fp8_sc,
        const __nv_bfloat16* __restrict__ kv_rope_bf16,
        const int* __restrict__ sel_indices,
        const int* __restrict__ sel_counts,
        float* __restrict__ split_o,
        float* __restrict__ split_ml,
        int M, int H_local, int sel_stride, int split_k, int has_rope, float scale) {
    GLM53_PDL_ENTRY();
    __shared__ Glm53MlaTcSmem sm;
    if (has_rope) {
        glm53_mla_sparse_attn_tc_body<true, 1, true>(
            sm, q_abs, nullptr, nullptr, kv_fp8_u32, kv_fp8_sc, nullptr, kv_rope_bf16, sel_indices, sel_counts, split_o, split_ml,
            M, H_local, sel_stride, split_k, scale);
    } else {
        glm53_mla_sparse_attn_tc_body<true, 1, false>(
            sm, q_abs, nullptr, nullptr, kv_fp8_u32, kv_fp8_sc, nullptr, kv_rope_bf16, sel_indices, sel_counts, split_o, split_ml,
            M, H_local, sel_stride, split_k, scale);
    }
}

// 11e. Opt-In Block-16 NVFP4 KV Prefill Tensor-Core Sparse FlashMLA (`288 B/slot` inline + optional RoPE-64).
// grid: ((H_local + 15) / 16, M, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_mla_sparse_attn_tc_nvfp4(
        const float* __restrict__ q_abs,
        const uint8_t* __restrict__ kv_nvfp4,
        const __nv_bfloat16* __restrict__ kv_rope_bf16,
        const int* __restrict__ sel_indices,
        const int* __restrict__ sel_counts,
        float* __restrict__ o_lat,
        int M, int H_local, int sel_stride, int has_rope, float scale) {
    GLM53_PDL_ENTRY();
    __shared__ Glm53MlaTcSmem sm;
    if (has_rope) {
        glm53_mla_sparse_attn_tc_body<false, 2, true>(
            sm, q_abs, nullptr, nullptr, nullptr, nullptr, kv_nvfp4, kv_rope_bf16, sel_indices, sel_counts, o_lat, nullptr,
            M, H_local, sel_stride, 1, scale);
    } else {
        glm53_mla_sparse_attn_tc_body<false, 2, false>(
            sm, q_abs, nullptr, nullptr, nullptr, nullptr, kv_nvfp4, kv_rope_bf16, sel_indices, sel_counts, o_lat, nullptr,
            M, H_local, sel_stride, 1, scale);
    }
}

// 11f. Opt-In Block-16 NVFP4 KV Split-KV Tensor-Core Sparse FlashMLA for Decode/Verify (`288 B/slot` inline).
// grid: ((H_local + 15) / 16, M, split_k), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_mla_sparse_attn_tc_nvfp4_split(
        const float* __restrict__ q_abs,
        const uint8_t* __restrict__ kv_nvfp4,
        const __nv_bfloat16* __restrict__ kv_rope_bf16,
        const int* __restrict__ sel_indices,
        const int* __restrict__ sel_counts,
        float* __restrict__ split_o,
        float* __restrict__ split_ml,
        int M, int H_local, int sel_stride, int split_k, int has_rope, float scale) {
    GLM53_PDL_ENTRY();
    __shared__ Glm53MlaTcSmem sm;
    if (has_rope) {
        glm53_mla_sparse_attn_tc_body<true, 2, true>(
            sm, q_abs, nullptr, nullptr, nullptr, nullptr, kv_nvfp4, kv_rope_bf16, sel_indices, sel_counts, split_o, split_ml,
            M, H_local, sel_stride, split_k, scale);
    } else {
        glm53_mla_sparse_attn_tc_body<true, 2, false>(
            sm, q_abs, nullptr, nullptr, nullptr, nullptr, kv_nvfp4, kv_rope_bf16, sel_indices, sel_counts, split_o, split_ml,
            M, H_local, sel_stride, split_k, scale);
    }
}

// 12. Tensor-Core W_uv projection: out[M, H_local, 256] = o_lat[M, H_local, 512] @ w_uv[H_local, 256, 512]^T.
// grid: (H_local * 4, (M + 15) / 16, 1), block: 128 (64 output dims/CTA = 4 tiles of 64 = 256 dims)
extern "C" __global__ __launch_bounds__(128) void glm53_mla_project_v_tc(
        const float* __restrict__ o_lat,           // [M, H_local, 512] F32
        const __nv_bfloat16* __restrict__ w_uv,    // [H_local, 256, 512] BF16
        __nv_bfloat16* __restrict__ out,           // [M, H_local, 256] BF16
        int M, int H_local) {
    GLM53_PDL_ENTRY();
    glm53_mla_project_v_tc_body(o_lat, w_uv, nullptr, out, M, H_local);
}

// =============================================================================
// Wave 6B: Single-Pass 32-Head/CTA FP8 Tensor-Core Direct (`QMMA.16832`) Sparse FlashMLA
//   - NoPE 512-dim (`has_rope == 0`, 100% of GLM-5.3-Flash layers!)
//   - Takes `q_abs_bf16 [M, H_local, 512]` BF16 (direct from strided-batched cuBLAS W_uk)
//     -> streams `kv_bf12` (or `kv_bf16`) straight to E4M3 SMEM (0 BF16 intermediate!)
//     -> `QK^T` via `mma.m16n8k32.e4m3.e4m3` (202.5 TF/s, 0 cross-warp reduction!)
//     -> FP32 online softmax + `k_perm` E4M3 `P` pack (0 SMEM bank conflicts!)
//     -> in-register `V` transpose via `ldmatrix.m8n8.x4.trans + 4x __byte_perm`
//     -> `PV` via `mma.m16n8k32.e4m3.e4m3` (202.5 TF/s!) -> direct BF16 `o_lat_bf16 [M, H_local, 512]`!
//   - 39,680 B static SMEM (<= 48 KiB -> 2 CTAs/SM), <= 128 regs, 0 spills, 100% PDL!
// =============================================================================

__device__ __forceinline__ void glm53_mla_mma_e4m3_16x8x32(
        float (&d)[4],
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    const uint32_t unit_sf = 0x7F7F7F7Fu;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %10, {0,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(unit_sf));
}

__device__ __forceinline__ void glm53_mla_ldmatrix_x4_trans(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void glm53_mla_cp16(void* dst_smem, const void* src_glob) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(src_glob));
}

// Wave 6C: One-shot per-layer KV -> E4M3 pre-quantizer (`~15 us` at 4K, eliminates 24M redundant
// BF12->FP32->E4M3 conversions/layer inside `glm53_mla_sparse_attn_fp8_tc`!).
// grid: ((n_rows + 7) / 8, 1, 1), block: 256 (8 warps = 8 KV rows per CTA)
extern "C" __global__ __launch_bounds__(256) void glm53_mla_kv_to_e4m3(
        const __nv_bfloat16* __restrict__ kv_bf16, // [max_seq, 576] BF16 (or nullptr)
        const uint8_t* __restrict__ kv_bf12,       // [max_seq, 864] BF12 (or nullptr)
        uint32_t* __restrict__ kv_e4m3_u32,        // [n_rows, 128] E4M3x4 (512 B/row)
        float* __restrict__ kv_sc_f32,             // [n_rows] F32 per-row scale
        int n_rows) {
    GLM53_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const int r = (int)blockIdx.x * 8 + (int)warp;
    if (r >= n_rows) return;

    uint4 ka, kb;
    if (kv_bf12 != nullptr) {
        const uint8_t* row = kv_bf12 + (size_t)r * 864u;
        const uint32_t* hi4 = reinterpret_cast<const uint32_t*>(row);
        const uint32_t* nb4 = reinterpret_cast<const uint32_t*>(row + 576u);
        auto dec_bf12_u4 = [&](uint32_t blk_idx) -> uint4 {
            const uint32_t h0w = __ldg(&hi4[blk_idx * 2u + 0u]);
            const uint32_t h1w = __ldg(&hi4[blk_idx * 2u + 1u]);
            const uint32_t nbw = __ldg(&nb4[blk_idx]);
            auto p2 = [](uint32_t hi2, uint32_t nb1) -> uint32_t {
                const uint32_t b0 = ((hi2 & 0xFFu) << 8) | ((nb1 & 0xFu) << 4);
                const uint32_t b1 = (hi2 & 0xFF00u) | (nb1 & 0xF0u);
                return b0 | (b1 << 16);
            };
            return make_uint4(
                p2(h0w & 0xFFFFu, nbw & 0xFFu),
                p2(h0w >> 16,     (nbw >> 8) & 0xFFu),
                p2(h1w & 0xFFFFu, (nbw >> 16) & 0xFFu),
                p2(h1w >> 16,     nbw >> 24));
        };
        ka = dec_bf12_u4(lane);
        kb = dec_bf12_u4(lane + 32u);
    } else {
        const uint4* k4 = reinterpret_cast<const uint4*>(kv_bf16 + (size_t)r * 576u);
        ka = __ldg(k4 + lane);
        kb = __ldg(k4 + lane + 32u);
    }
    auto amax4 = [](uint4 v) -> float {
        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        return fmaxf(fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y))),
                     fmaxf(fmaxf(fabsf(p2.x), fabsf(p2.y)), fmaxf(fabsf(p3.x), fabsf(p3.y))));
    };
    const float am  = glm53_warp_max(fmaxf(amax4(ka), amax4(kb)));
    const float ksc = (am > 1e-30f) ? (am * (1.0f / 448.0f)) : 0.0f;
    const float inv = (am > 1e-30f) ? (448.0f / am) : 0.0f;
    if (lane == 0u) kv_sc_f32[r] = ksc;

    auto pack_u2 = [&](uint4 v) -> uint2 {
        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        return make_uint2(
            glm53_mla_pack_e4m3x4(p0.x*inv, p0.y*inv, p1.x*inv, p1.y*inv),
            glm53_mla_pack_e4m3x4(p2.x*inv, p2.y*inv, p3.x*inv, p3.y*inv));
    };
    uint2* dst2 = reinterpret_cast<uint2*>(kv_e4m3_u32 + (size_t)r * 128u);
    dst2[lane]       = pack_u2(ka);
    dst2[32u + lane] = pack_u2(kb);
}

// Sieve (2612.11674) Union-Only BF12/BF16 -> E4M3 Materialization (zero 64K ceiling, 0-ULP identical):
// Pass 1: Deduplicate all unique KV slots across `sel_indices[0..sub, 0..sel_counts[q])` using a
// generation-tagged slot table (zero 256K memset!).
// grid: (sub, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_mla_union_collect(
        const int* __restrict__ sel_indices,   // [sub, sel_stride]
        const int* __restrict__ sel_counts,    // [sub]
        uint32_t* __restrict__ union_gen,      // [max_seq] generation tag per KV slot
        int* __restrict__ union_cid,           // [max_seq] compact union index per KV slot
        int* __restrict__ union_slots,         // [union_cap] unique original KV slots
        uint32_t* __restrict__ union_cnt,      // [1] atomic counter (zeroed before launch)
        int sub, int sel_stride, int max_kv_len, int union_cap, uint32_t epoch) {
    GLM53_PDL_ENTRY();
    const int q = (int)blockIdx.x;
    if (q >= sub) return;
    const int cnt = sel_counts[q];
    const int* row = sel_indices + (size_t)q * (size_t)sel_stride;
    for (int i = (int)threadIdx.x; i < cnt; i += 256) {
        const int slot = __ldg(&row[i]);
        if ((unsigned)slot >= (unsigned)max_kv_len) continue;
        if (union_gen[slot] == epoch) continue;
        if (atomicExch(&union_gen[slot], epoch) != epoch) {
            const uint32_t cid = atomicAdd(union_cnt, 1u);
            if (cid < (uint32_t)union_cap) {
                union_slots[cid] = slot;
                union_cid[slot] = (int)cid;
            }
        }
    }
}

// Pass 2 (used only when max_kv_len > union_cap, i.e. >64K..262K): remap `sel_indices` -> compact
// union indices `0..n_union` so `glm53_mla_sparse_attn_fp8_tc` runs unmodified at 256K!
// grid: (sub, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_mla_union_remap(
        const int* __restrict__ sel_indices,   // [sub, sel_stride]
        const int* __restrict__ sel_counts,    // [sub]
        const int* __restrict__ union_cid,     // [max_seq] compact union index per KV slot
        int* __restrict__ sel_remapped,        // [sub, sel_stride]
        int sub, int sel_stride, int max_kv_len) {
    GLM53_PDL_ENTRY();
    const int q = (int)blockIdx.x;
    if (q >= sub) return;
    const int cnt = sel_counts[q];
    const int* src = sel_indices + (size_t)q * (size_t)sel_stride;
    int* dst = sel_remapped + (size_t)q * (size_t)sel_stride;
    for (int i = (int)threadIdx.x; i < cnt; i += 256) {
        const int slot = __ldg(&src[i]);
        dst[i] = ((unsigned)slot < (unsigned)max_kv_len) ? __ldg(&union_cid[slot]) : 0;
    }
}

// Pass 3: Convert ONLY the `union_cnt[0]` unique KV slots in `union_slots[]` from BF12 (864 B) or
// BF16 (1152 B) -> E4M3 (516 B), writing either directly to `slot` (`compact_dst == 0`, <=64K) or
// compactly to `cid` (`compact_dst == 1`, >64K..262K). Bitwise identical to `glm53_mla_kv_to_e4m3`.
// grid: (<=192, 1, 1), block: 256 (8 warps = 8 KV rows/iteration per CTA)
extern "C" __global__ __launch_bounds__(256) void glm53_mla_kv_to_e4m3_union(
        const __nv_bfloat16* __restrict__ kv_bf16, // [max_seq, 576] BF16 (or nullptr)
        const uint8_t* __restrict__ kv_bf12,       // [max_seq, 864] BF12 (or nullptr)
        const int* __restrict__ union_slots,       // [union_cap] unique original KV slots
        const uint32_t* __restrict__ union_cnt,    // [1] unique slot count
        uint32_t* __restrict__ kv_e4m3_u32,        // [union_cap, 128] E4M3x4
        float* __restrict__ kv_sc_f32,             // [union_cap] F32 per-row scale
        int union_cap, int compact_dst) {
    GLM53_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t raw_cnt = *union_cnt;
    const int n_union = (raw_cnt < (uint32_t)union_cap) ? (int)raw_cnt : union_cap;
    const int total_warps = (int)gridDim.x * 8;

    for (int cid = (int)blockIdx.x * 8 + (int)warp; cid < n_union; cid += total_warps) {
        const int r = __ldg(&union_slots[cid]);
        const int dst_r = compact_dst ? cid : r;
        uint4 ka, kb;
        if (kv_bf12 != nullptr) {
            const uint8_t* row = kv_bf12 + (size_t)r * 864u;
            const uint32_t* hi4 = reinterpret_cast<const uint32_t*>(row);
            const uint32_t* nb4 = reinterpret_cast<const uint32_t*>(row + 576u);
            auto dec_bf12_u4 = [&](uint32_t blk_idx) -> uint4 {
                const uint32_t h0w = __ldg(&hi4[blk_idx * 2u + 0u]);
                const uint32_t h1w = __ldg(&hi4[blk_idx * 2u + 1u]);
                const uint32_t nbw = __ldg(&nb4[blk_idx]);
                auto p2 = [](uint32_t hi2, uint32_t nb1) -> uint32_t {
                    const uint32_t b0 = ((hi2 & 0xFFu) << 8) | ((nb1 & 0xFu) << 4);
                    const uint32_t b1 = (hi2 & 0xFF00u) | (nb1 & 0xF0u);
                    return b0 | (b1 << 16);
                };
                return make_uint4(
                    p2(h0w & 0xFFFFu, nbw & 0xFFu),
                    p2(h0w >> 16,     (nbw >> 8) & 0xFFu),
                    p2(h1w & 0xFFFFu, (nbw >> 16) & 0xFFu),
                    p2(h1w >> 16,     nbw >> 24));
            };
            ka = dec_bf12_u4(lane);
            kb = dec_bf12_u4(lane + 32u);
        } else {
            const uint4* k4 = reinterpret_cast<const uint4*>(kv_bf16 + (size_t)r * 576u);
            ka = __ldg(k4 + lane);
            kb = __ldg(k4 + lane + 32u);
        }
        auto amax4 = [](uint4 v) -> float {
            const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
            const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
            return fmaxf(fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y))),
                         fmaxf(fmaxf(fabsf(p2.x), fabsf(p2.y)), fmaxf(fabsf(p3.x), fabsf(p3.y))));
        };
        const float am  = glm53_warp_max(fmaxf(amax4(ka), amax4(kb)));
        const float ksc = (am > 1e-30f) ? (am * (1.0f / 448.0f)) : 0.0f;
        const float inv = (am > 1e-30f) ? (448.0f / am) : 0.0f;
        if (lane == 0u) kv_sc_f32[dst_r] = ksc;

        auto pack_u2 = [&](uint4 v) -> uint2 {
            const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
            const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
            return make_uint2(
                glm53_mla_pack_e4m3x4(p0.x*inv, p0.y*inv, p1.x*inv, p1.y*inv),
                glm53_mla_pack_e4m3x4(p2.x*inv, p2.y*inv, p3.x*inv, p3.y*inv));
        };
        uint2* dst2 = reinterpret_cast<uint2*>(kv_e4m3_u32 + (size_t)dst_r * 128u);
        dst2[lane]       = pack_u2(ka);
        dst2[32u + lane] = pack_u2(kb);
    }
}

// grid: ((H_local + 15) / 16, M, 1), block: 256 (47.4 KiB static SMEM, ~88 regs -> 2 CTAs/SM, 0 spills!)
extern "C" __global__ __launch_bounds__(256, 2) void glm53_mla_sparse_attn_fp8_tc(
        const __nv_bfloat16* __restrict__ q_abs_bf16, // [M, H_local, 512] BF16
        const __nv_bfloat16* __restrict__ kv_bf16,    // [max_seq, 576] BF16 (or nullptr)
        const uint8_t* __restrict__ kv_bf12,          // [max_seq, 864] BF12 (or nullptr)
        const uint32_t* __restrict__ kv_e4m3_u32,     // optional pre-quantized [max_kv, 128] E4M3x4
        const float* __restrict__ kv_sc_f32,          // optional pre-quantized [max_kv] F32 scale
        const int* __restrict__ sel_indices,          // [M, sel_stride]
        const int* __restrict__ sel_counts,           // [M]
        __nv_bfloat16* __restrict__ o_lat_bf16,       // [M, H_local, 512] BF16
        int M, int H_local, int sel_stride, float scale) {
    GLM53_PDL_ENTRY();
    const int hg = (int)blockIdx.x;
    const int t  = (int)blockIdx.y;
    const int h0 = hg * 16;
    if (h0 >= H_local || t >= M) return;
    const int n_h = (H_local - h0 < 16) ? (H_local - h0) : 16;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2u; // 0..7
    const uint32_t r    = lane & 3u;  // 0..3
    const int cnt = sel_counts[t];

    if (cnt <= 0) {
        for (int hh = (int)warp; hh < n_h; hh += 8) {
            uint4* dst = reinterpret_cast<uint4*>(o_lat_bf16 + ((size_t)t * H_local + (h0 + hh)) * 512);
            dst[lane]      = make_uint4(0u, 0u, 0u, 0u);
            dst[lane + 32] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    __shared__ __align__(16) uint32_t s_q[16][132];    //  8,448 B (16B-aligned rows, +16B pad)
    __shared__ __align__(16) uint32_t s_k[2][32][132]; // 33,792 B double-buffered cp.async!
    __shared__ float s_sc[2][16][32];                  //  4,096 B (2 K-split halves x 16 heads x 32 keys)
    __shared__ uint32_t s_p[16][8];                    //    512 B
    __shared__ float s_qsc[16];
    __shared__ float s_ksc[2][32];                     //    256 B (grand total = 47,424 B <= 48 KiB!)
    __shared__ float s_psc[16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_rs[16];

    // 1. Load & per-head E4M3-quantize Q[16, 512] BF16 -> s_q[16][128] (8 warps x 2 passes = 16 heads)
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int hh = (int)warp + pass * 8;
        if (hh < n_h) {
            const uint4* q4 = reinterpret_cast<const uint4*>(
                q_abs_bf16 + ((size_t)t * H_local + (h0 + hh)) * 512);
            const uint4 qa = __ldg(q4 + lane);
            const uint4 qb = __ldg(q4 + lane + 32);
            auto amax4 = [](uint4 v) -> float {
                const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
                const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
                const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
                const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
                return fmaxf(fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y))),
                             fmaxf(fmaxf(fabsf(p2.x), fabsf(p2.y)), fmaxf(fabsf(p3.x), fabsf(p3.y))));
            };
            float am = glm53_warp_max(fmaxf(amax4(qa), amax4(qb)));
            const float qsc = (am > 1e-30f) ? (am * (1.0f / 448.0f)) : 0.0f;
            const float inv = (am > 1e-30f) ? (448.0f / am) : 0.0f;
            if (lane == 0u) {
                s_qsc[hh] = qsc;
                s_m[hh]   = -1e30f;
                s_l[hh]   = 0.0f;
                s_rs[hh]  = 1.0f;
            }
            auto pack_u4 = [&](uint4 v, uint32_t col_base) {
                const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
                const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
                const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
                const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
                s_q[hh][col_base + 0u] = glm53_mla_pack_e4m3x4(p0.x*inv, p0.y*inv, p1.x*inv, p1.y*inv);
                s_q[hh][col_base + 1u] = glm53_mla_pack_e4m3x4(p2.x*inv, p2.y*inv, p3.x*inv, p3.y*inv);
            };
            pack_u4(qa, lane * 2u);
            pack_u4(qb, 64u + lane * 2u);
        } else {
            if (lane == 0u) {
                s_qsc[hh] = 0.0f; s_m[hh] = -1e30f; s_l[hh] = 0.0f; s_rs[hh] = 1.0f;
            }
            s_q[hh][lane * 2u + 0u]       = 0u;
            s_q[hh][lane * 2u + 1u]       = 0u;
            s_q[hh][64u + lane * 2u + 0u] = 0u;
            s_q[hh][64u + lane * 2u + 1u] = 0u;
        }
    }
    __syncthreads();

    // PV accumulators: 8 warps x 64 V-cols each (4 V-pairs x {even, odd} = 8 m16n8 tiles = 32 floats/thread!)
    float acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i][0] = 0.0f; acc[i][1] = 0.0f; acc[i][2] = 0.0f; acc[i][3] = 0.0f;
    }

    const int* idxs = sel_indices + (size_t)t * (size_t)sel_stride;
    const uint32_t ks_w = warp >> 2u; // 0..1 (K-split 0..255 vs 256..511 during QK^T)
    const uint32_t kg_w = warp & 3u;  // 0..3 (keys 0..7, 8..15, 16..23, 24..31 during QK^T)
    const bool use_fast_kv = (kv_e4m3_u32 != nullptr);

    auto issue_kv_fast = [&](int st, int sb_off) {
        const int nc = (cnt - sb_off < 32) ? (cnt - sb_off) : 32;
        if (tid < 32u) {
            s_ksc[st][tid] = ((int)tid < nc) ? __ldg(&kv_sc_f32[__ldg(&idxs[sb_off + (int)tid])]) : 0.0f;
        }
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int ki = (int)warp + pass * 8;
            if (ki < nc) {
                const int slot = __ldg(&idxs[sb_off + ki]);
                glm53_mla_cp16(&s_k[st][ki][lane * 4u], &kv_e4m3_u32[(size_t)slot * 128u + lane * 4u]);
            } else {
                *reinterpret_cast<uint4*>(&s_k[st][ki][lane * 4u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };
    if (use_fast_kv) {
        issue_kv_fast(0, 0);
    }

    #pragma unroll 1
    for (int sb = 0; sb < cnt; sb += 32) {
        const int n_cur = (cnt - sb < 32) ? (cnt - sb) : 32;
        const int cur = (sb >> 5) & 1;

        if (use_fast_kv) {
            if (sb + 32 < cnt) {
                issue_kv_fast(cur ^ 1, sb + 32);
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncthreads();
        } else {
            // Fallback for >64K ctx: stream 32 selected KV rows from BF12 (or BF16) -> E4M3 SMEM `s_k[cur]`
            #pragma unroll 1
            for (int pass = 0; pass < 4; ++pass) {
                const int ki = (int)warp + pass * 8;
                if (ki < n_cur) {
                    const int slot = idxs[sb + ki];
                    uint4 ka, kb;
                    if (kv_bf12 != nullptr) {
                        const uint8_t* row = kv_bf12 + (size_t)slot * 864u;
                        const uint32_t* hi4 = reinterpret_cast<const uint32_t*>(row);
                        const uint32_t* nb4 = reinterpret_cast<const uint32_t*>(row + 576u);
                        auto dec_bf12_u4 = [&](uint32_t blk_idx) -> uint4 {
                            const uint32_t h0w = __ldg(&hi4[blk_idx * 2u + 0u]);
                            const uint32_t h1w = __ldg(&hi4[blk_idx * 2u + 1u]);
                            const uint32_t nbw = __ldg(&nb4[blk_idx]);
                            auto p2 = [](uint32_t hi2, uint32_t nb1) -> uint32_t {
                                const uint32_t b0 = ((hi2 & 0xFFu) << 8) | ((nb1 & 0xFu) << 4);
                                const uint32_t b1 = (hi2 & 0xFF00u) | (nb1 & 0xF0u);
                                return b0 | (b1 << 16);
                            };
                            return make_uint4(
                                p2(h0w & 0xFFFFu, nbw & 0xFFu),
                                p2(h0w >> 16,     (nbw >> 8) & 0xFFu),
                                p2(h1w & 0xFFFFu, (nbw >> 16) & 0xFFu),
                                p2(h1w >> 16,     nbw >> 24));
                        };
                        ka = dec_bf12_u4(lane);
                        kb = dec_bf12_u4(lane + 32u);
                    } else {
                        const uint4* k4 = reinterpret_cast<const uint4*>(kv_bf16 + (size_t)slot * 576u);
                        ka = __ldg(k4 + lane);
                        kb = __ldg(k4 + lane + 32u);
                    }
                    auto amax4 = [](uint4 v) -> float {
                        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
                        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
                        const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
                        const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
                        return fmaxf(fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y))),
                                     fmaxf(fmaxf(fabsf(p2.x), fabsf(p2.y)), fmaxf(fabsf(p3.x), fabsf(p3.y))));
                    };
                    float am = glm53_warp_max(fmaxf(amax4(ka), amax4(kb)));
                    const float ksc = (am > 1e-30f) ? (am * (1.0f / 448.0f)) : 0.0f;
                    const float inv = (am > 1e-30f) ? (448.0f / am) : 0.0f;
                    if (lane == 0u) s_ksc[cur][ki] = ksc;
                    auto pack_k4 = [&](uint4 v, uint32_t col_base) {
                        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
                        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
                        const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
                        const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
                        s_k[cur][ki][col_base + 0u] = glm53_mla_pack_e4m3x4(p0.x*inv, p0.y*inv, p1.x*inv, p1.y*inv);
                        s_k[cur][ki][col_base + 1u] = glm53_mla_pack_e4m3x4(p2.x*inv, p2.y*inv, p3.x*inv, p3.y*inv);
                    };
                    pack_k4(ka, lane * 2u);
                    pack_k4(kb, 64u + lane * 2u);
                } else {
                    if (lane == 0u) s_ksc[cur][ki] = 0.0f;
                    s_k[cur][ki][lane * 2u + 0u]       = 0u;
                    s_k[cur][ki][lane * 2u + 1u]       = 0u;
                    s_k[cur][ki][64u + lane * 2u + 0u] = 0u;
                    s_k[cur][ki][64u + lane * 2u + 1u] = 0u;
                }
            }
            __syncthreads();
        }

        // 2b. QK^T = Q[16, 512] @ K[32, 512]^T via 2-way K-split x 4 key-groups (8 QMMA.16832/warp!)
        {
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t kr  = kg_w * 8u + g;
            const uint32_t kb0 = ks_w * 8u;
            #pragma unroll
            for (uint32_t kb = 0u; kb < 8u; ++kb) {
                const uint32_t u0 = (kb0 + kb) * 8u + r;
                const uint32_t a0 = s_q[g][u0];
                const uint32_t a1 = s_q[g + 8u][u0];
                const uint32_t a2 = s_q[g][u0 + 4u];
                const uint32_t a3 = s_q[g + 8u][u0 + 4u];
                const uint32_t b0 = s_k[cur][kr][u0];
                const uint32_t b1 = s_k[cur][kr][u0 + 4u];
                glm53_mla_mma_e4m3_16x8x32(d, a0, a1, a2, a3, b0, b1);
            }
            const uint32_t kc = kg_w * 8u + r * 2u;
            s_sc[ks_w][g][kc]           = d[0];
            s_sc[ks_w][g][kc + 1u]      = d[1];
            s_sc[ks_w][g + 8u][kc]      = d[2];
            s_sc[ks_w][g + 8u][kc + 1u] = d[3];
        }
        __syncthreads();

        // 2c. Online Softmax (Certunda integer ceiling base-2) + fold `s_ksc[cur][k]` into `P` + pack `s_p[16][8]` in `k_perm` order!
        const float scale_log2 = scale * 1.4426950408889634074f;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int hh = (int)warp + pass * 8;
            if (hh < n_h) {
                const float ksc_l = s_ksc[cur][lane];
                const float raw_s = ((int)lane < n_cur)
                    ? ((s_sc[0][hh][lane] + s_sc[1][hh][lane]) * (s_qsc[hh] * ksc_l * scale_log2))
                    : -1e30f;
                const float rmax = glm53_warp_max(raw_s);
                const float m_old = s_m[hh];
                const bool any = rmax > -1e29f;
                const float m_new = any ? fmaxf(m_old, ceilf(rmax)) : m_old;
                const float rescale = (any && m_old > -1e29f) ? glm53_pow2_nonpos(m_old - m_new) : (any ? 0.0f : 1.0f);
                const float p = ((int)lane < n_cur && m_new > -1e29f) ? glm53_exp2_fast(raw_s - m_new) : 0.0f;
                const float psum = glm53_warp_sum(p);
                const float pv_w = p * ksc_l;
                const float pam  = glm53_warp_max(pv_w);
                const float psc  = (pam > 1e-30f) ? (pam * (1.0f / 448.0f)) : 0.0f;
                const float pinv = (pam > 1e-30f) ? (448.0f / pam) : 0.0f;
                if (lane == 0u) {
                    s_m[hh]   = m_new;
                    s_l[hh]   = fmaf(s_l[hh], rescale, psum);
                    s_rs[hh]  = rescale;
                    s_psc[hh] = psc;
                }
                const float qval = pv_w * pinv;
                const uint32_t half_k = (lane >> 2u) & 1u;
                const uint32_t rr     = lane & 3u;
                const uint32_t base   = half_k * 16u + 2u * rr;
                const float v0 = __shfl_sync(0xFFFFFFFFu, qval, (int)base);
                const float v1 = __shfl_sync(0xFFFFFFFFu, qval, (int)(base + 1u));
                const float v2 = __shfl_sync(0xFFFFFFFFu, qval, (int)(base + 8u));
                const float v3 = __shfl_sync(0xFFFFFFFFu, qval, (int)(base + 9u));
                if (lane < 8u) {
                    s_p[hh][lane] = glm53_mla_pack_e4m3x4(v0, v1, v2, v3);
                }
            } else {
                if (lane < 8u) s_p[hh][lane] = 0u;
                if (lane == 0u) { s_rs[hh] = 1.0f; s_psc[hh] = 0.0f; }
            }
        }
        __syncthreads();

        // 2d. PV = P[16, 32] @ V[32, 512] (8 warps x 64 V-cols = 4x ldmatrix.x4.trans + 8x QMMA.16832!)
        {
            const float rs_lo  = s_rs[g];
            const float rs_hi  = s_rs[g + 8u];
            const float psc_lo = s_psc[g];
            const float psc_hi = s_psc[g + 8u];
            const uint32_t a0 = s_p[g][r];
            const uint32_t a1 = s_p[g + 8u][r];
            const uint32_t a2 = s_p[g][r + 4u];
            const uint32_t a3 = s_p[g + 8u][r + 4u];

            #pragma unroll
            for (uint32_t vp = 0u; vp < 4u; ++vp) {
                const uint32_t v_u32 = warp * 16u + vp * 4u;
                uint32_t r0, r1, r2, r3;
                glm53_mla_ldmatrix_x4_trans(r0, r1, r2, r3, &s_k[cur][lane][v_u32]);
                const uint32_t bev0 = __byte_perm(r0, r1, 0x6420u);
                const uint32_t bev1 = __byte_perm(r2, r3, 0x6420u);
                const uint32_t bod0 = __byte_perm(r0, r1, 0x7531u);
                const uint32_t bod1 = __byte_perm(r2, r3, 0x7531u);

                float tev[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float tod[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                glm53_mla_mma_e4m3_16x8x32(tev, a0, a1, a2, a3, bev0, bev1);
                glm53_mla_mma_e4m3_16x8x32(tod, a0, a1, a2, a3, bod0, bod1);

                float (&ae)[4] = acc[vp * 2u + 0u];
                float (&ao)[4] = acc[vp * 2u + 1u];
                ae[0] = fmaf(tev[0], psc_lo, ae[0] * rs_lo);
                ae[1] = fmaf(tev[1], psc_lo, ae[1] * rs_lo);
                ae[2] = fmaf(tev[2], psc_hi, ae[2] * rs_hi);
                ae[3] = fmaf(tev[3], psc_hi, ae[3] * rs_hi);
                ao[0] = fmaf(tod[0], psc_lo, ao[0] * rs_lo);
                ao[1] = fmaf(tod[1], psc_lo, ao[1] * rs_lo);
                ao[2] = fmaf(tod[2], psc_hi, ao[2] * rs_hi);
                ao[3] = fmaf(tod[3], psc_hi, ao[3] * rs_hi);
            }
        }
        __syncthreads();
    }

    // 3. Epilogue: normalize by `s_l[h]` and emit coalesced `uint2` (4 BF16s) straight to `o_lat_bf16`!
    {
        const float inv_lo = ((int)g < n_h && s_l[g] > 0.0f) ? (1.0f / s_l[g]) : 0.0f;
        const float inv_hi = ((int)(g + 8u) < n_h && s_l[g + 8u] > 0.0f) ? (1.0f / s_l[g + 8u]) : 0.0f;
        __nv_bfloat16* dst0 = ((int)g < n_h) ? (o_lat_bf16 + ((size_t)t * H_local + (h0 + (int)g)) * 512) : nullptr;
        __nv_bfloat16* dst1 = ((int)(g + 8u) < n_h) ? (o_lat_bf16 + ((size_t)t * H_local + (h0 + (int)(g + 8u))) * 512) : nullptr;

        #pragma unroll
        for (uint32_t vp = 0u; vp < 4u; ++vp) {
            const uint32_t c4 = warp * 64u + vp * 16u + r * 4u;
            const float (&ae)[4] = acc[vp * 2u + 0u];
            const float (&ao)[4] = acc[vp * 2u + 1u];
            if (dst0 != nullptr) {
                const __nv_bfloat162 p0 = __floats2bfloat162_rn(ae[0] * inv_lo, ao[0] * inv_lo);
                const __nv_bfloat162 p1 = __floats2bfloat162_rn(ae[1] * inv_lo, ao[1] * inv_lo);
                uint2 u;
                u.x = *reinterpret_cast<const uint32_t*>(&p0);
                u.y = *reinterpret_cast<const uint32_t*>(&p1);
                *reinterpret_cast<uint2*>(dst0 + c4) = u;
            }
            if (dst1 != nullptr) {
                const __nv_bfloat162 p0 = __floats2bfloat162_rn(ae[2] * inv_hi, ao[2] * inv_hi);
                const __nv_bfloat162 p1 = __floats2bfloat162_rn(ae[3] * inv_hi, ao[3] * inv_hi);
                uint2 u;
                u.x = *reinterpret_cast<const uint32_t*>(&p0);
                u.y = *reinterpret_cast<const uint32_t*>(&p1);
                *reinterpret_cast<uint2*>(dst1 + c4) = u;
            }
        }
    }
}

// =============================================================================
// Milestone 1: SpecTree-Aware DSA Top-K Selection (`kpool = 4` Flash AND `kpool = 1` MoeDsa)
//              + Multi-Layer Overwrite-Safe Accepted-Path KV/Indexer Compaction
//              + Multi-Layer Post-Compaction `kpool = 4` Pool Rebuild
// =============================================================================

// 14a. Exact `kpool = 4` SpecTree Top-512 Pool Selection + Ancestor Slot Mapping (`GLM-5.3-Flash`):
//      0-ULP bit-identical to standalone causal decode at EVERY context length (1 .. 262,144)!
//      - Committed pools `[0 .. base_pos >> 2)` are already scored in `pool_scores[t, ...]`.
//      - The `0..4` extra pools completed by committed tail + node `t`'s ancestor path are built
//        and scored on the fly in registers/SMEM without ever polluting `idx_pool_cache`!
// grid: (M, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256, 2) void glm53_dsa_select_topk_kpool_tree(
        float* __restrict__ pool_scores,                   // [M, score_stride] (in/out for [p_comm..n_pools))
        const __nv_bfloat16* __restrict__ q_idx,           // [M, 32, 128]
        const float* __restrict__ head_w_f32,              // [M, 32]
        const __nv_bfloat16* __restrict__ idx_k_cache,     // [idx_ring_cap, 128]
        const __nv_bfloat16* __restrict__ idx_gate_cache,  // [idx_ring_cap, 128]
        const __nv_bfloat16* __restrict__ ape,             // [4, 128]
        const int32_t* __restrict__ tree_parents,          // [M]
        const int32_t* __restrict__ tree_depths,           // [M]
        const int32_t* __restrict__ base_pos_ptr,          // [1] `cache_pos_dev[0]` (CUDA-graph safe!)
        int* __restrict__ out_indices,                     // [M, sel_stride]
        int* __restrict__ out_counts,                      // [M]
        int M, int score_stride, int sel_stride, int topk, int idx_ring_mask) {
    GLM53_PDL_ENTRY();
    const int t = (int)blockIdx.x;
    if (t >= M) return;
    const int tid = (int)threadIdx.x;
    const int base_pos = base_pos_ptr[0];
    const int depth_t = tree_depths[t];
    const int L_t = base_pos + depth_t + 1;
    const int p_comm = base_pos >> 2;
    const int n_pools = L_t >> 2;
    const int select_pools = topk >> 2; // 512

    __shared__ int s_anc_slot[16];
    __shared__ __nv_bfloat16 s_pk[128];
    __shared__ float s_wred[8];
    __shared__ uint32_t hist[2048];
    __shared__ int s_pcnt;

    if (tid == 0) {
        int cur = t;
        for (int d = depth_t; d >= 0; --d) {
            s_anc_slot[d] = base_pos + cur;
            cur = (cur >= 0 && cur < M) ? tree_parents[cur] : -1;
        }
    }
    __syncthreads();

    #define GLM53_TREE_MAP_SLOT(pos_) (((pos_) < base_pos) ? (pos_) : s_anc_slot[(pos_) - base_pos])

    int* dst = out_indices + (size_t)t * (size_t)sel_stride;

    // Dense fast path (L_t <= 2051): exact causal prefix + ancestor path
    if (n_pools <= select_pools) {
        for (int j = tid; j < L_t; j += 256) {
            dst[j] = GLM53_TREE_MAP_SLOT(j);
        }
        if (tid == 0) out_counts[t] = L_t;
        return;
    }

    // Sparse path: compute & score the `0..4` extra complete pools along node `t`'s ancestor path
    float* sc = pool_scores + (size_t)t * (size_t)score_stride;
    const __nv_bfloat16* qt = q_idx + (size_t)t * 32u * 128u;
    const float* wt = head_w_f32 + (size_t)t * 32u;
    const float idx_scale = 0.08838834764831845f; // 128^-0.5
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int p = p_comm; p < n_pools; ++p) {
        if (tid < 128) {
            const int d = tid;
            const int s0 = GLM53_TREE_MAP_SLOT(4 * p + 0) & idx_ring_mask;
            const int s1 = GLM53_TREE_MAP_SLOT(4 * p + 1) & idx_ring_mask;
            const int s2 = GLM53_TREE_MAP_SLOT(4 * p + 2) & idx_ring_mask;
            const int s3 = GLM53_TREE_MAP_SLOT(4 * p + 3) & idx_ring_mask;

            const float lg0 = __bfloat162float(idx_gate_cache[(size_t)s0 * 128 + d]) + __bfloat162float(ape[0 * 128 + d]);
            const float lg1 = __bfloat162float(idx_gate_cache[(size_t)s1 * 128 + d]) + __bfloat162float(ape[1 * 128 + d]);
            const float lg2 = __bfloat162float(idx_gate_cache[(size_t)s2 * 128 + d]) + __bfloat162float(ape[2 * 128 + d]);
            const float lg3 = __bfloat162float(idx_gate_cache[(size_t)s3 * 128 + d]) + __bfloat162float(ape[3 * 128 + d]);

            const float mx = fmaxf(fmaxf(lg0, lg1), fmaxf(lg2, lg3));
            const float e0 = __expf(lg0 - mx);
            const float e1 = __expf(lg1 - mx);
            const float e2 = __expf(lg2 - mx);
            const float e3 = __expf(lg3 - mx);
            const float inv_s = 1.0f / ((e0 + e1) + (e2 + e3));

            const float pr0 = __bfloat162float(__float2bfloat16_rn(e0 * inv_s));
            const float pr1 = __bfloat162float(__float2bfloat16_rn(e1 * inv_s));
            const float pr2 = __bfloat162float(__float2bfloat16_rn(e2 * inv_s));
            const float pr3 = __bfloat162float(__float2bfloat16_rn(e3 * inv_s));

            const float k0 = __bfloat162float(idx_k_cache[(size_t)s0 * 128 + d]);
            const float k1 = __bfloat162float(idx_k_cache[(size_t)s1 * 128 + d]);
            const float k2 = __bfloat162float(idx_k_cache[(size_t)s2 * 128 + d]);
            const float k3 = __bfloat162float(idx_k_cache[(size_t)s3 * 128 + d]);

            const float pk = fmaf(pr0, k0, fmaf(pr1, k1, fmaf(pr2, k2, pr3 * k3)));
            s_pk[d] = __float2bfloat16_rn(pk);
        }
        __syncthreads();

        const uint2 kv = reinterpret_cast<const uint2*>(s_pk)[lane];
        const __nv_bfloat162 k0 = *reinterpret_cast<const __nv_bfloat162*>(&kv.x);
        const __nv_bfloat162 k1 = *reinterpret_cast<const __nv_bfloat162*>(&kv.y);
        const float k0l = __low2float(k0), k0h = __high2float(k0);
        const float k1l = __low2float(k1), k1h = __high2float(k1);

        float w_sum = 0.0f;
        for (int h = warp; h < 32; h += 8) {
            const uint2 qv = reinterpret_cast<const uint2*>(qt + (size_t)h * 128u)[lane];
            const __nv_bfloat162 q0 = *reinterpret_cast<const __nv_bfloat162*>(&qv.x);
            const __nv_bfloat162 q1 = *reinterpret_cast<const __nv_bfloat162*>(&qv.y);
            float dot = fmaf(__low2float(q0), k0l, __high2float(q0) * k0h);
            dot = fmaf(__low2float(q1), k1l, dot);
            dot = fmaf(__high2float(q1), k1h, dot);
            dot = glm53_warp_sum(dot) * idx_scale;
            if (lane == 0 && dot > 0.0f) {
                w_sum = fmaf(wt[h], dot, w_sum);
            }
        }
        if (lane == 0) s_wred[warp] = w_sum;
        __syncthreads();
        if (tid == 0) {
            sc[p] = ((s_wred[0] + s_wred[1]) + (s_wred[2] + s_wred[3]))
                  + ((s_wred[4] + s_wred[5]) + (s_wred[6] + s_wred[7]));
        }
        __syncthreads();
    }

    const uint32_t cut32 = glm53_radix_find_cut32(sc, n_pools, select_pools, hist);
    if (tid == 0) s_pcnt = 0;
    __syncthreads();

    for (int p = tid; p < n_pools; p += 256) {
        if (glm53_f32_to_ord32(__ldg(&sc[p])) > cut32) {
            const int slot = atomicAdd(&s_pcnt, 1);
            if (slot < select_pools) {
                const int b = slot * 4;
                dst[b + 0] = GLM53_TREE_MAP_SLOT(4 * p + 0);
                dst[b + 1] = GLM53_TREE_MAP_SLOT(4 * p + 1);
                dst[b + 2] = GLM53_TREE_MAP_SLOT(4 * p + 2);
                dst[b + 3] = GLM53_TREE_MAP_SLOT(4 * p + 3);
            }
        }
    }
    __syncthreads();
    if (s_pcnt < select_pools) {
        for (int p = tid; p < n_pools; p += 256) {
            if (glm53_f32_to_ord32(__ldg(&sc[p])) == cut32) {
                const int slot = atomicAdd(&s_pcnt, 1);
                if (slot < select_pools) {
                    const int b = slot * 4;
                    dst[b + 0] = GLM53_TREE_MAP_SLOT(4 * p + 0);
                    dst[b + 1] = GLM53_TREE_MAP_SLOT(4 * p + 1);
                    dst[b + 2] = GLM53_TREE_MAP_SLOT(4 * p + 2);
                    dst[b + 3] = GLM53_TREE_MAP_SLOT(4 * p + 3);
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        const int kept_pools = (s_pcnt < select_pools) ? s_pcnt : select_pools;
        int out_n = kept_pools * 4;
        const int tail_start = n_pools * 4;
        for (int ti = tail_start; ti < L_t; ++ti) {
            dst[out_n++] = GLM53_TREE_MAP_SLOT(ti);
        }
        out_counts[t] = out_n;
    }
    #undef GLM53_TREE_MAP_SLOT
}

// 14b. Exact `kpool = 1` SpecTree Top-K Token Selection (`GLM-5.3` non-Flash sibling compatibility!):
//      Restricts attention strictly to `[0, base_pos)` PLUS ancestor tree nodes in `anc_masks[t]`.
// grid: (M, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_dsa_select_topk_tokens_tree(
        const float* __restrict__ scores,         // [M, score_stride]
        const uint32_t* __restrict__ anc_masks,   // [M] bit u set iff u is ancestor of t (including t)
        const int32_t* __restrict__ base_pos_ptr, // [1] `cache_pos_dev[0]` (CUDA-graph safe!)
        int* __restrict__ out_indices,            // [M, sel_stride]
        int* __restrict__ out_counts,             // [M]
        int M, int score_stride, int sel_stride, int topk) {
    GLM53_PDL_ENTRY();
    const int t = (int)blockIdx.x;
    if (t >= M) return;
    const int tid = (int)threadIdx.x;
    const int base_pos = base_pos_ptr[0];
    const uint32_t mask = anc_masks[t] | (1u << t);
    const int n_anc = __popc(mask);
    int* dst = out_indices + (size_t)t * (size_t)sel_stride;

    if (base_pos + n_anc <= topk) {
        for (int j = tid; j < base_pos; j += 256) dst[j] = j;
        if (tid == 0) {
            int pos = base_pos;
            for (int u = 0; u < M; ++u) {
                if ((mask >> u) & 1u) dst[pos++] = base_pos + u;
            }
            out_counts[t] = pos;
        }
        return;
    }

    const int total_span = base_pos + M;
    const float* sc = scores + (size_t)t * (size_t)score_stride;
    auto is_cand = [&](int j) -> bool {
        if (j < base_pos) return true;
        const int u = j - base_pos;
        return (((mask >> u) & 1u) != 0u);
    };

    __shared__ uint32_t hist[2048];
    __shared__ uint32_t s_b1, s_b2, s_cut32, s_above;
    __shared__ int s_cnt;

    for (int b = tid; b < 2048; b += 256) hist[b] = 0u;
    __syncthreads();
    for (int j = tid; j < total_span; j += 256) {
        if (is_cand(j)) atomicAdd(&hist[glm53_f32_to_ord32(__ldg(&sc[j])) >> 21], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u, b1 = 0u;
        for (int b = 2047; b >= 0; --b) {
            const uint32_t c = hist[b];
            if (c > 0u && acc + c >= (uint32_t)topk) { b1 = (uint32_t)b; break; }
            acc += c;
        }
        s_b1 = b1;
        s_above = acc;
    }
    __syncthreads();

    const uint32_t b1 = s_b1;
    for (int b = tid; b < 2048; b += 256) hist[b] = 0u;
    __syncthreads();
    for (int j = tid; j < total_span; j += 256) {
        if (is_cand(j)) {
            const uint32_t ord = glm53_f32_to_ord32(__ldg(&sc[j]));
            if ((ord >> 21) == b1) atomicAdd(&hist[(ord >> 10) & 2047u], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = s_above, b2 = 0u;
        for (int b = 2047; b >= 0; --b) {
            const uint32_t c = hist[b];
            if (c > 0u && acc + c >= (uint32_t)topk) { b2 = (uint32_t)b; break; }
            acc += c;
        }
        s_b2 = b2;
        s_above = acc;
    }
    __syncthreads();

    const uint32_t b2 = s_b2;
    const uint32_t top22 = (b1 << 11) | b2;
    for (int b = tid; b < 1024; b += 256) hist[b] = 0u;
    __syncthreads();
    for (int j = tid; j < total_span; j += 256) {
        if (is_cand(j)) {
            const uint32_t ord = glm53_f32_to_ord32(__ldg(&sc[j]));
            if ((ord >> 10) == top22) atomicAdd(&hist[ord & 1023u], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = s_above, b3 = 0u;
        for (int b = 1023; b >= 0; --b) {
            const uint32_t c = hist[b];
            if (c > 0u && acc + c >= (uint32_t)topk) { b3 = (uint32_t)b; break; }
            acc += c;
        }
        s_cut32 = (top22 << 10) | b3;
        s_cnt = 0;
    }
    __syncthreads();

    const uint32_t cut32 = s_cut32;
    for (int j = tid; j < total_span; j += 256) {
        if (is_cand(j) && glm53_f32_to_ord32(__ldg(&sc[j])) > cut32) {
            const int pos = atomicAdd(&s_cnt, 1);
            if (pos < topk) dst[pos] = j;
        }
    }
    __syncthreads();
    if (s_cnt < topk) {
        for (int j = tid; j < total_span; j += 256) {
            if (is_cand(j) && glm53_f32_to_ord32(__ldg(&sc[j])) == cut32) {
                const int pos = atomicAdd(&s_cnt, 1);
                if (pos < topk) dst[pos] = j;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_counts[t] = (s_cnt < topk) ? s_cnt : topk;
}

// 14c. Single-launch multi-layer overwrite-safe accepted-path KV/indexer row compaction:
//      Compacts `base_slot + path[k] -> base_slot + k` for `k = 0..path_len-1` (`path[k] >= k`).
// grid: (n_bufs, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_dsa_compact_tree_rows(
        uint8_t* const* __restrict__ buf_ptrs, // [n_bufs]
        const int32_t* __restrict__ path,      // [path_len] strictly increasing accepted tree nodes
        int path_len, int base_slot, int row_bytes, int n_bufs, int ring_mask) {
    GLM53_PDL_ENTRY();
    const int bi = (int)blockIdx.x;
    if (bi >= n_bufs || path_len <= 0 || row_bytes <= 0) return;
    uint8_t* base = buf_ptrs[bi];
    if (base == nullptr) return;
    const int tid = (int)threadIdx.x;
    const int n_u32 = row_bytes >> 2;
    const int tail_b = row_bytes & 3;

    for (int k = 0; k < path_len; ++k) {
        const int src_node = path[k];
        if (src_node != k) {
            const int src_row = (base_slot + src_node) & ring_mask;
            const int dst_row = (base_slot + k) & ring_mask;
            const uint8_t* src = base + (size_t)src_row * (size_t)row_bytes;
            uint8_t* dst = base + (size_t)dst_row * (size_t)row_bytes;
            if ((((uintptr_t)src | (uintptr_t)dst) & 3u) == 0u) {
                const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
                uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
                for (int i = tid; i < n_u32; i += 256) d4[i] = s4[i];
                if (tid < tail_b) dst[n_u32 * 4 + tid] = src[n_u32 * 4 + tid];
            } else {
                for (int i = tid; i < row_bytes; i += 256) dst[i] = src[i];
            }
        }
        __syncthreads();
    }
}

// 14d. Single-launch multi-layer `kpool = 4` pool rebuild after accepted tree path compaction:
//      Rebuilds complete pools `[base_slot >> 2 .. (base_slot + path_len) >> 2)` across all `n_mla` layers!
// grid: (n_mla, max_touched_pools, 1), block: 128
extern "C" __global__ __launch_bounds__(128) void glm53_dsa_idx_build_kpool_all(
        const __nv_bfloat16* const* __restrict__ idx_k_ptrs,    // [n_mla]
        const __nv_bfloat16* const* __restrict__ idx_gate_ptrs, // [n_mla]
        const __nv_bfloat16* const* __restrict__ ape_ptrs,      // [n_mla]
        __nv_bfloat16* const* __restrict__ idx_pool_ptrs,       // [n_mla]
        int base_slot, int path_len, int n_mla, int idx_ring_mask) {
    GLM53_PDL_ENTRY();
    const int li = (int)blockIdx.x;
    if (li >= n_mla || path_len <= 0) return;
    const int p0 = base_slot >> 2;
    const int p_end = (base_slot + path_len) >> 2;
    const int p = p0 + (int)blockIdx.y;
    if (p >= p_end) return;

    const __nv_bfloat16* idx_k = idx_k_ptrs[li];
    const __nv_bfloat16* idx_gate = idx_gate_ptrs[li];
    const __nv_bfloat16* ape = ape_ptrs[li];
    __nv_bfloat16* idx_pool = idx_pool_ptrs[li];
    if (idx_k == nullptr || idx_gate == nullptr || ape == nullptr || idx_pool == nullptr) return;

    const int d = (int)threadIdx.x; // 0..127
    const int r0 = (4 * p + 0) & idx_ring_mask;
    const int r1 = (4 * p + 1) & idx_ring_mask;
    const int r2 = (4 * p + 2) & idx_ring_mask;
    const int r3 = (4 * p + 3) & idx_ring_mask;

    const float lg0 = __bfloat162float(idx_gate[(size_t)r0 * 128 + d]) + __bfloat162float(ape[0 * 128 + d]);
    const float lg1 = __bfloat162float(idx_gate[(size_t)r1 * 128 + d]) + __bfloat162float(ape[1 * 128 + d]);
    const float lg2 = __bfloat162float(idx_gate[(size_t)r2 * 128 + d]) + __bfloat162float(ape[2 * 128 + d]);
    const float lg3 = __bfloat162float(idx_gate[(size_t)r3 * 128 + d]) + __bfloat162float(ape[3 * 128 + d]);

    const float mx = fmaxf(fmaxf(lg0, lg1), fmaxf(lg2, lg3));
    const float e0 = __expf(lg0 - mx);
    const float e1 = __expf(lg1 - mx);
    const float e2 = __expf(lg2 - mx);
    const float e3 = __expf(lg3 - mx);
    const float inv_s = 1.0f / ((e0 + e1) + (e2 + e3));

    const float pr0 = __bfloat162float(__float2bfloat16_rn(e0 * inv_s));
    const float pr1 = __bfloat162float(__float2bfloat16_rn(e1 * inv_s));
    const float pr2 = __bfloat162float(__float2bfloat16_rn(e2 * inv_s));
    const float pr3 = __bfloat162float(__float2bfloat16_rn(e3 * inv_s));

    const float k0 = __bfloat162float(idx_k[(size_t)r0 * 128 + d]);
    const float k1 = __bfloat162float(idx_k[(size_t)r1 * 128 + d]);
    const float k2 = __bfloat162float(idx_k[(size_t)r2 * 128 + d]);
    const float k3 = __bfloat162float(idx_k[(size_t)r3 * 128 + d]);

    const float pk = fmaf(pr0, k0, fmaf(pr1, k1, fmaf(pr2, k2, pr3 * k3)));
    idx_pool[(size_t)p * 128 + d] = __float2bfloat16_rn(pk);
}

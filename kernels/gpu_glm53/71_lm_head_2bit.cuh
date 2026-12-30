// =============================================================================
// gpu_glm53/71_lm_head_2bit.cuh — Shared 2-Bit (Symmetric Lloyd-Max `{-1.5,-0.5,+0.5,+1.5}`)
// Tensor-Core lm_head Shortlist Screen + Top-512 Extractor + Exact BF12/NVFP4/FP8/BF16 Rescore.
// Shared cleanly by `gpu_glm53.cu` (DSpark/DFlash2) and `gpu_hy4.cu` (DFly2).
// =============================================================================

__device__ __forceinline__ bool glm53_cand_better(float va, int ia, float vb, int ib) {
    if (va > vb) return true;
    if (va < vb) return false;
    return ia < ib;
}

__device__ __forceinline__ uint32_t glm53_2bit_to_bf16x2(uint32_t q4) {
    const uint32_t q0 = q4 & 3u;
    const uint32_t q1 = (q4 >> 2) & 3u;
    const uint32_t b0 = 0x3F00u | (((~q0) & 2u) << 14) | (((~(q0 ^ (q0 >> 1))) & 1u) * 0xC0u);
    const uint32_t b1 = 0x3F00u | (((~q1) & 2u) << 14) | (((~(q1 ^ (q1 >> 1))) & 1u) * 0xC0u);
    return b0 | (b1 << 16);
}

__device__ __forceinline__ uint4 glm53_2bit_unpack8_bf16(uint32_t packed16) {
    uint4 o;
    o.x = glm53_2bit_to_bf16x2(packed16);
    o.y = glm53_2bit_to_bf16x2(packed16 >> 4);
    o.z = glm53_2bit_to_bf16x2(packed16 >> 8);
    o.w = glm53_2bit_to_bf16x2(packed16 >> 12);
    return o;
}

// grid: ((ntiles + 3) / 4, 1, 1), block: 128 (4 warps = 4 16-row tiles = 64 vocab rows/CTA)
extern "C" __global__ __launch_bounds__(128, 4) void glm53_drafter_lm_head_2bit_screen(
        const uint32_t* __restrict__ w2,       // [ntiles * (K/32) * 32]
        const float* __restrict__ s2,          // [N] per-row FP32 Lloyd-Max scale
        const uint16_t* __restrict__ X,        // [M, K] BF16 (1 <= M <= 16)
        __nv_bfloat16* __restrict__ Y,         // [M, N] BF16
        int M, int K, int N) {
    GLM53_PDL_ENTRY();
    const int ntiles = (N + 15) >> 4;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int gid = lane >> 2;  // 0..7
    const int tig = lane & 3;   // 0..3
    const int tile = (int)blockIdx.x * 4 + warp;
    if (tile >= ntiles) return;

    const int G = K >> 5;
    const int ta = min(gid, M - 1);
    const int tb = min(gid + 8, M - 1);
    const uint16_t* xa_base = X + (size_t)ta * (size_t)K + 8 * tig;
    const uint16_t* xb_base = X + (size_t)tb * (size_t)K + 8 * tig;
    const uint32_t* wt = w2 + (size_t)tile * (size_t)G * 32;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    uint32_t qw_cur = __ldg(wt + lane);
    uint4 xa_cur = glm53_lda4_u16(xa_base);
    uint4 xb_cur = (M > 8) ? glm53_lda4_u16(xb_base) : xa_cur;

    for (int g = 0; g < G; ++g) {
        uint32_t qw_nxt = 0u;
        uint4 xa_nxt = xa_cur, xb_nxt = xb_cur;
        if (g + 1 < G) {
            qw_nxt = __ldg(wt + (size_t)(g + 1) * 32 + lane);
            xa_nxt = glm53_lda4_u16(xa_base + (g + 1) * 32);
            if (M > 8) xb_nxt = glm53_lda4_u16(xb_base + (g + 1) * 32);
        }
        const uint4 w0 = glm53_2bit_unpack8_bf16(qw_cur & 0xFFFFu);
        const uint4 w1 = glm53_2bit_unpack8_bf16(qw_cur >> 16);
        glm53_bf12_group_pair(acc0, acc1, xa_cur, xb_cur, w0, w1);
        qw_cur = qw_nxt;
        xa_cur = xa_nxt;
        xb_cur = xb_nxt;
    }

    const int r_a = gid;
    const int r_b = gid + 8;
    const int n0 = tile * 16 + 2 * tig;
    const int n1 = n0 + 1;
    const int n2 = tile * 16 + 8 + 2 * tig;
    const int n3 = n2 + 1;
    const float sc0 = (n0 < N) ? __ldg(s2 + n0) : 0.f;
    const float sc1 = (n1 < N) ? __ldg(s2 + n1) : 0.f;
    const float sc2 = (n2 < N) ? __ldg(s2 + n2) : 0.f;
    const float sc3 = (n3 < N) ? __ldg(s2 + n3) : 0.f;

    if (r_a < M) {
        if (n0 < N) Y[(size_t)r_a * (size_t)N + n0] = __float2bfloat16_rn(acc0[0] * sc0);
        if (n1 < N) Y[(size_t)r_a * (size_t)N + n1] = __float2bfloat16_rn(acc0[1] * sc1);
        if (n2 < N) Y[(size_t)r_a * (size_t)N + n2] = __float2bfloat16_rn(acc1[0] * sc2);
        if (n3 < N) Y[(size_t)r_a * (size_t)N + n3] = __float2bfloat16_rn(acc1[1] * sc3);
    }
    if (r_b < M) {
        if (n0 < N) Y[(size_t)r_b * (size_t)N + n0] = __float2bfloat16_rn(acc0[2] * sc0);
        if (n1 < N) Y[(size_t)r_b * (size_t)N + n1] = __float2bfloat16_rn(acc0[3] * sc1);
        if (n2 < N) Y[(size_t)r_b * (size_t)N + n2] = __float2bfloat16_rn(acc1[2] * sc2);
        if (n3 < N) Y[(size_t)r_b * (size_t)N + n3] = __float2bfloat16_rn(acc1[3] * sc3);
    }
}

// Single-Pass Strided Top-512 Shortlist Extractor with optional DynOOV-64 tail injection.
// When `oov_rows != nullptr && oov_rows[0] >= 0`, `224` threads scan ALL `0..N` vocab (`0` blindspots)
// into `[0..448)`, while threads `224..255` inject up to `64` unique local OOV rows into `[448..512)`.
// Deduplication across `[0..512)` happens automatically in `glm53_drafter_topk_shortlist`.
__device__ __forceinline__ void glm53_drafter_shortlist_512_body(
        const __nv_bfloat16* __restrict__ logits_2bit,
        int* __restrict__ shortlist_ids,
        const int* __restrict__ oov_rows,
        int M, int N) {
    const int r = (int)blockIdx.x;
    if (r >= M) return;
    const int tid = (int)threadIdx.x;
    const bool has_oov = (oov_rows != nullptr) && (__ldg(&oov_rows[0]) >= 0);

    if (has_oov && tid >= 224) {
        const int k0 = (tid - 224) * 2;
        const int id0 = __ldg(&oov_rows[k0 + 0]);
        const int id1 = __ldg(&oov_rows[k0 + 1]);
        shortlist_ids[(size_t)r * 512 + 448 + k0 + 0] = (id0 >= 0 && id0 < N) ? id0 : -1;
        shortlist_ids[(size_t)r * 512 + 448 + k0 + 1] = (id1 >= 0 && id1 < N) ? id1 : -1;
        return;
    }

    const int stride = has_oov ? 224 : 256;
    const __nv_bfloat16* row = logits_2bit + (size_t)r * (size_t)N;
    float v0 = -1e30f, v1 = -1e30f;
    int i0 = -1, i1 = -1;
    for (int idx = tid; idx < N; idx += stride) {
        const float v = __bfloat162float(__ldg(&row[idx]));
        if (v > v0) {
            v1 = v0; i1 = i0;
            v0 = v;  i0 = idx;
        } else if (v > v1) {
            v1 = v;  i1 = idx;
        }
    }
    shortlist_ids[(size_t)r * 512 + tid * 2 + 0] = i0;
    shortlist_ids[(size_t)r * 512 + tid * 2 + 1] = i1;
}

// grid: (M, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_drafter_shortlist_512(
        const __nv_bfloat16* __restrict__ logits_2bit, // [M, N]
        int* __restrict__ shortlist_ids,               // [M, 512]
        int M, int N) {
    GLM53_PDL_ENTRY();
    glm53_drafter_shortlist_512_body(logits_2bit, shortlist_ids, nullptr, M, N);
}

// grid: (M, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_drafter_shortlist_512_oov(
        const __nv_bfloat16* __restrict__ logits_2bit, // [M, N]
        int* __restrict__ shortlist_ids,               // [M, 512]
        const int* __restrict__ oov_rows,              // [64] local shard IDs (-1 padded)
        int M, int N) {
    GLM53_PDL_ENTRY();
    glm53_drafter_shortlist_512_body(logits_2bit, shortlist_ids, oov_rows, M, N);
}

// Helper: exact dot of 8 packed FP16 values (`4 x half2` scaled by `sc_h2`) with 8 BF16 activations.
__device__ __forceinline__ float glm53_dot8_nv4_bf16(
        uint32_t w8_nib, uint32_t sc_h2, const uint16_t* x8) {
    uint32_t o[4];
    glm53_e2m1x8(w8_nib, o);
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x8));
    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t sc = glm53_hmul2(o[j], sc_h2);
        const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&sc));
        const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xw[j]));
        acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
    }
    return acc;
}

// Exact NVFP4 Rescore of 512 Shortlist Candidates per Draft Row.
// grid: (M, 64, 1), block: 256 (8 warps = 8 candidates/CTA -> 512 candidates/row)
extern "C" __global__ __launch_bounds__(256) void glm53_drafter_rescore_nv4(
        const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S,
        float gs,
        const uint16_t* __restrict__ X,         // [M, K] BF16
        const int* __restrict__ shortlist_ids,  // [M, 512]
        float* __restrict__ shortlist_vals,     // [M, 512]
        int M, int K, int N) {
    GLM53_PDL_ENTRY();
    const int r = (int)blockIdx.x;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int c = (int)blockIdx.y * 8 + warp;
    if (r >= M || c >= 512) return;

    const int cid = shortlist_ids[(size_t)r * 512 + c];
    if (cid < 0 || cid >= N) {
        if (lane == 0) shortlist_vals[(size_t)r * 512 + c] = -1e30f;
        return;
    }

    const int KB = K >> 7;
    const int has_64 = (K & 64) ? 1 : 0;
    const size_t tw_stride = (size_t)KB * 1024 + (size_t)has_64 * 512;
    const size_t ts_stride = (size_t)KB * 128 + (size_t)has_64 * 64;

    const int tile = cid >> 4;
    const int sub = cid & 15;
    const int half = sub >> 3;
    const int gid = sub & 7;
    const int b_grp = lane >> 2;  // 0..7
    const int tig = lane & 3;     // 0..3
    const int tile_lane = gid * 4 + tig;

    const uint8_t* we = W + (size_t)tile * tw_stride;
    const uint8_t* se = S + (size_t)tile * ts_stride;
    const uint16_t* xr = X + (size_t)r * (size_t)K;

    float sum = 0.0f;
    for (int b = b_grp; b < KB; b += 8) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(
            we + (size_t)b * 1024 + (size_t)half * 512 + tile_lane * 16));
        const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(
            se + (size_t)b * 128 + tile_lane * 4));
        const uint32_t sc_h2 = glm53_e4m3x2(half ? (sc >> 16) : sc);
        const uint32_t fa = glm53_h2_lo(sc_h2);
        const uint32_t fb = glm53_h2_hi(sc_h2);
        const int col0 = b * 128 + 16 * tig;
        const int col1 = col0 + 64;
        sum += glm53_dot8_nv4_bf16(wv.x, fa, xr + col0);
        sum += glm53_dot8_nv4_bf16(wv.y, fa, xr + col0 + 8);
        sum += glm53_dot8_nv4_bf16(wv.z, fb, xr + col1);
        sum += glm53_dot8_nv4_bf16(wv.w, fb, xr + col1 + 8);
    }
    if (has_64 && b_grp == 0) {
        const size_t woff = (size_t)KB * 1024 + (size_t)half * 256;
        const size_t soff = (size_t)KB * 128;
        const uint2 wh = __ldg(reinterpret_cast<const uint2*>(we + woff + tile_lane * 8));
        const uint16_t sch = __ldg(reinterpret_cast<const uint16_t*>(se + soff + tile_lane * 2));
        const uint32_t sch_h2 = glm53_e4m3x2((uint32_t)sch);
        const uint32_t f = half ? glm53_h2_hi(sch_h2) : glm53_h2_lo(sch_h2);
        const int col0 = KB * 128 + 16 * tig;
        sum += glm53_dot8_nv4_bf16(wh.x, f, xr + col0);
        sum += glm53_dot8_nv4_bf16(wh.y, f, xr + col0 + 8);
    }
    sum = glm53_warp_sum(sum) * gs;
    if (lane == 0) shortlist_vals[(size_t)r * 512 + c] = sum;
}

// Helper: exact dot of 8 BF16 weights (`uint4`) with 8 BF16 activations (`uint4`).
__device__ __forceinline__ float glm53_dot8_bf16_u4(uint4 w, const uint16_t* x8) {
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x8));
    const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.z));
    const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
    const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.w));
    const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
    float a = fmaf(w0.x, x0.x, w0.y * x0.y);
    a = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, a));
    a = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, a));
    return fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, a));
}

// Exact Lossless BF12 Rescore of 512 Shortlist Candidates per Draft Row.
// grid: (M, 64, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_drafter_rescore_bf12(
        const uint8_t* __restrict__ W12,
        const int* __restrict__ esc_off,
        const uint64_t* __restrict__ esc_kv,
        uint32_t eb,
        const uint16_t* __restrict__ X,
        const int* __restrict__ shortlist_ids,
        float* __restrict__ shortlist_vals,
        int M, int K, int N) {
    GLM53_PDL_ENTRY();
    const int r = (int)blockIdx.x;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int c = (int)blockIdx.y * 8 + warp;
    if (r >= M || c >= 512) return;

    const int cid = shortlist_ids[(size_t)r * 512 + c];
    if (cid < 0 || cid >= N) {
        if (lane == 0) shortlist_vals[(size_t)r * 512 + c] = -1e30f;
        return;
    }

    const int G = K >> 5;
    const int tile = cid >> 4;
    const int sub = cid & 15;
    const int half = sub >> 3;
    const int gid = sub & 7;
    const int g_grp = lane >> 2;
    const int tig = lane & 3;
    const int tile_lane = gid * 4 + tig;

    const int e0 = __ldg(esc_off + tile), e1 = __ldg(esc_off + tile + 1);
    const uint32_t eb_m1 = eb - 1u;
    const uint8_t* wt = W12 + (size_t)tile * (size_t)G * 768;
    const uint16_t* xr = X + (size_t)r * (size_t)K;

    float sum = 0.0f;
    for (int g = g_grp; g < G; g += 8) {
        const uint8_t* bg = wt + (size_t)g * 768;
        const uint4 sm = __ldg(reinterpret_cast<const uint4*>(bg + tile_lane * 16));
        const uint2 en = __ldg(reinterpret_cast<const uint2*>(bg + 512 + tile_lane * 8));
        const uint32_t kb = ((uint32_t)g << 9) | ((uint32_t)tile_lane << 3);
        const uint4 w8 = half
            ? glm53_bf12_dec8(make_uint2(sm.z, sm.w), en.y, eb_m1, esc_kv, e0, e1, kb | 256u)
            : glm53_bf12_dec8(make_uint2(sm.x, sm.y), en.x, eb_m1, esc_kv, e0, e1, kb);
        sum += glm53_dot8_bf16_u4(w8, xr + g * 32 + 8 * tig);
    }
    sum = glm53_warp_sum(sum);
    if (lane == 0) shortlist_vals[(size_t)r * 512 + c] = sum;
}

// Exact Fp8B32 Rescore of 512 Shortlist Candidates per Draft Row.
// grid: (M, 64, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_drafter_rescore_fp8(
        const uint8_t* __restrict__ W8,
        const float* __restrict__ Sc,
        const uint16_t* __restrict__ X,
        const int* __restrict__ shortlist_ids,
        float* __restrict__ shortlist_vals,
        int M, int K, int N) {
    GLM53_PDL_ENTRY();
    const int r = (int)blockIdx.x;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int c = (int)blockIdx.y * 8 + warp;
    if (r >= M || c >= 512) return;

    const int cid = shortlist_ids[(size_t)r * 512 + c];
    if (cid < 0 || cid >= N) {
        if (lane == 0) shortlist_vals[(size_t)r * 512 + c] = -1e30f;
        return;
    }

    const int G = K >> 5;
    const int tile = cid >> 4;
    const int sub = cid & 15;
    const int half = sub >> 3;
    const int gid = sub & 7;
    const int g_grp = lane >> 2;
    const int tig = lane & 3;
    const int tile_lane = gid * 4 + tig;

    const uint8_t* wt = W8 + (size_t)tile * (size_t)G * 512;
    const uint16_t* xr = X + (size_t)r * (size_t)K;

    float sum = 0.0f;
    for (int g = g_grp; g < G; g += 8) {
        const uint4 p = __ldg(reinterpret_cast<const uint4*>(wt + (size_t)g * 512 + tile_lane * 16));
        const uint4 w8 = half
            ? glm53_e4m3x8_to_bf16x8(p.z, p.w)
            : glm53_e4m3x8_to_bf16x8(p.x, p.y);
        sum += glm53_dot8_bf16_u4(w8, xr + g * 32 + 8 * tig);
    }
    sum = glm53_warp_sum(sum) * __ldg(Sc + cid);
    if (lane == 0) shortlist_vals[(size_t)r * 512 + c] = sum;
}

// Exact BF16 Rescore of 512 Shortlist Candidates per Draft Row.
// grid: (M, 64, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_drafter_rescore_bf16(
        const uint16_t* __restrict__ W,
        const uint16_t* __restrict__ X,
        const int* __restrict__ shortlist_ids,
        float* __restrict__ shortlist_vals,
        int M, int K, int N) {
    GLM53_PDL_ENTRY();
    const int r = (int)blockIdx.x;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int c = (int)blockIdx.y * 8 + warp;
    if (r >= M || c >= 512) return;

    const int cid = shortlist_ids[(size_t)r * 512 + c];
    if (cid < 0 || cid >= N) {
        if (lane == 0) shortlist_vals[(size_t)r * 512 + c] = -1e30f;
        return;
    }

    const uint16_t* wr = W + (size_t)cid * (size_t)K;
    const uint16_t* xr = X + (size_t)r * (size_t)K;
    float sum = 0.0f;
    for (int col = lane * 8; col < K; col += 256) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + col));
        sum += glm53_dot8_bf16_u4(wv, xr + col);
    }
    sum = glm53_warp_sum(sum);
    if (lane == 0) shortlist_vals[(size_t)r * 512 + c] = sum;
}

// Exact Descending Top-K (`K <= 64`) over 512 Rescored Shortlist Candidates.
// Writes EITHER `(out_vals, out_ids)` (when `packed_out == nullptr`, TP=1)
// OR `packed_out` (`gather_f32` slot for `rank`, TP>=2).
// grid: (M, 1, 1), block: 256
extern "C" __global__ __launch_bounds__(256) void glm53_drafter_topk_shortlist(
        const int* __restrict__ shortlist_ids,    // [M, 512] local ids
        const float* __restrict__ shortlist_vals, // [M, 512] exact rescored logits
        float* __restrict__ out_vals,             // optional [M, K] (TP=1)
        int* __restrict__ out_ids,                // optional [M, K] (TP=1)
        float* __restrict__ packed_out,           // optional [W, 2, M, K] (TP>=2)
        int M, int v0, int k_cands, int rank) {
    GLM53_PDL_ENTRY();
    const int r = (int)blockIdx.x;
    if (r >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int c0 = tid * 2;
    const int c1 = c0 + 1;
    int id0 = shortlist_ids[(size_t)r * 512 + c0];
    int id1 = shortlist_ids[(size_t)r * 512 + c1];
    float v_0 = (id0 >= 0) ? shortlist_vals[(size_t)r * 512 + c0] : -1e30f;
    float v_1 = (id1 >= 0) ? shortlist_vals[(size_t)r * 512 + c1] : -1e30f;
    if (id0 >= 0) id0 += v0; else id0 = 0x7fffffff;
    if (id1 >= 0) id1 += v0; else id1 = 0x7fffffff;

    __shared__ float s_v[8];
    __shared__ int s_i[8];
    __shared__ int s_win_id;

    const size_t per_rank = (size_t)M * (size_t)k_cands;
    float* p_dst = (packed_out != nullptr) ? (packed_out + (size_t)rank * 2 * per_rank + ((size_t)r * (size_t)k_cands) * 2) : nullptr;

    for (int k = 0; k < k_cands; ++k) {
        float bv = v_0;
        int bi = id0;
        if (glm53_cand_better(v_1, id1, bv, bi)) {
            bv = v_1;
            bi = id1;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (glm53_cand_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_v[warp] = bv;
            s_i[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = s_v[0];
            int gi = s_i[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (glm53_cand_better(s_v[w], s_i[w], gv, gi)) {
                    gv = s_v[w];
                    gi = s_i[w];
                }
            }
            s_win_id = gi;
            const int emit_id = (gi == 0x7fffffff) ? -1 : gi;
            if (p_dst != nullptr) {
                p_dst[2 * k + 0] = gv;
                p_dst[2 * k + 1] = __int_as_float(emit_id);
            } else {
                out_vals[(size_t)r * (size_t)k_cands + k] = gv;
                out_ids[(size_t)r * (size_t)k_cands + k] = emit_id;
            }
        }
        __syncthreads();
        const int wid = s_win_id;
        if (id0 == wid) { v_0 = -1e30f; id0 = 0x7fffffff; }
        if (id1 == wid) { v_1 = -1e30f; id1 = 0x7fffffff; }
    }
}

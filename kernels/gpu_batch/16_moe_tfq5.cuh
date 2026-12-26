// =============================================================================
// gpu_batch/16_moe_tfq5.cuh — Asymmetric `TFQ5` (`PWV5` v5 + `TFP5` v5 SwiGLU)
// Blackwell `sm_121a` Grouped Tensor-Core MoE Kernels for `GpuModel`
// (Qwen4-35B-A3B `Asym-TFQ5` 5-tier quality ladder: `rate_x2 in {3..10}` ->
// `1.50..5.00 bpw`, `ultra-4.00`, `pro-3.33`, `asym-3.00`, `compact-2.67`, `eco-2.33`).
//   - 100% GPU-resident & CUDA-Graph-capturable across `M <= MAX_VERIFY` (decode & MTP verify),
//     plus handles wide prefill (`M <= 512` per chunk) via multi-16-row tiles!
//   - Strictly 0 `.local` stack frames (verified by `parity_guards::ptx_local_spill_ratchet`).
//   - Fixed-order `sk = 0..sk_n-1` Split-K reduction and `k = 0..K-1` combine ->
//     `0.000000e0` batch-invariant!
// =============================================================================
#pragma once

__device__ __forceinline__ uint32_t tfq5_ldw1_l1(const void* p) {
    uint32_t v;
    unsigned long long pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

// Phase P1: Coalesced Cache-Streaming + Warp-Shuffle PWV5 Decoder (for all RATE_X2 in 3..=10).
// For RATE_X2 <= 8 (NW <= 32), each lane holds 1 word (`w0`).
// For RATE_X2 in {9, 10} (NW = 36, 40), each lane holds `w0 = w[lane]` and lanes 0..(NW-33) hold `w1 = w[32+lane]`.
__device__ __forceinline__ uint32_t tfq5_ld_cs_u32(const uint32_t* p) {
    uint32_t v;
    asm("ld.global.cs.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

template <int RATE_X2>
struct Tfq5W {
    uint32_t w0;
};
template <>
struct Tfq5W<9> {
    uint32_t w0, w1;
};
template <>
struct Tfq5W<10> {
    uint32_t w0, w1;
};

template <int RATE_X2>
__device__ __forceinline__ Tfq5W<RATE_X2> tfq5_zero_w() {
    Tfq5W<RATE_X2> r;
    r.w0 = 0u;
    if constexpr (RATE_X2 > 8) r.w1 = 0u;
    return r;
}

template <int RATE_X2>
__device__ __forceinline__ Tfq5W<RATE_X2> tfq5_load_w_cs(const uint32_t* __restrict__ w, uint32_t lane) {
    constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    Tfq5W<RATE_X2> r;
    if constexpr (RATE_X2 <= 8) {
        r.w0 = (lane < NW) ? tfq5_ld_cs_u32(&w[lane]) : 0u;
    } else {
        r.w0 = tfq5_ld_cs_u32(&w[lane]);
        r.w1 = (lane < (NW - 32u)) ? tfq5_ld_cs_u32(&w[32u + lane]) : 0u;
    }
    return r;
}

// Phase P2: L2-cached weight load for wide prefill where each expert has multiple tiles (4-6 tiles @ 8K)
// running back-to-back — prevents evicting expert weights between tiles!
template <int RATE_X2>
__device__ __forceinline__ Tfq5W<RATE_X2> tfq5_load_w_l2(const uint32_t* __restrict__ w, uint32_t lane) {
    constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    Tfq5W<RATE_X2> r;
    if constexpr (RATE_X2 <= 8) {
        r.w0 = (lane < NW) ? __ldg(&w[lane]) : 0u;
    } else {
        r.w0 = __ldg(&w[lane]);
        r.w1 = (lane < (NW - 32u)) ? __ldg(&w[32u + lane]) : 0u;
    }
    return r;
}

template <int RATE_X2>
__device__ __forceinline__ uint32_t tfq5_shfl_w(const Tfq5W<RATE_X2>& w_reg, uint32_t idx) {
    if constexpr (RATE_X2 <= 8) {
        return __shfl_sync(0xFFFFFFFFu, w_reg.w0, idx);
    } else {
        const uint32_t lo = __shfl_sync(0xFFFFFFFFu, w_reg.w0, idx & 31u);
        const uint32_t hi = __shfl_sync(0xFFFFFFFFu, w_reg.w1, idx & 31u);
        return (idx >= 32u) ? hi : lo;
    }
}

template <uint32_t SH>
__device__ __forceinline__ uint32_t tfq5_ext16_c(uint32_t hi32, uint32_t lo32) {
    if constexpr (SH == 48u) {
        return hi32 >> 16;
    } else if constexpr (SH == 40u) {
        uint32_t r;
        asm("prmt.b32 %0, %1, 0, 0x4421;" : "=r"(r) : "r"(hi32));
        return r;
    } else if constexpr (SH == 32u) {
        uint32_t r;
        asm("prmt.b32 %0, %1, 0, 0x4410;" : "=r"(r) : "r"(hi32));
        return r;
    } else if constexpr (SH > 32u) {
        return (hi32 >> (SH - 32u)) & 0xFFFFu;
    } else if constexpr (SH == 16u) {
        return lo32 >> 16;
    } else if constexpr (SH == 8u) {
        uint32_t r;
        asm("prmt.b32 %0, %1, 0, 0x4421;" : "=r"(r) : "r"(lo32));
        return r;
    } else if constexpr (SH == 0u) {
        uint32_t r;
        asm("prmt.b32 %0, %1, 0, 0x4410;" : "=r"(r) : "r"(lo32));
        return r;
    } else if constexpr (SH < 16u) {
        return (lo32 >> SH) & 0xFFFFu;
    } else {
        return __funnelshift_r(lo32, hi32, SH) & 0xFFFFu;
    }
}

__device__ __forceinline__ uint32_t tfq5_pack4_u8(
        uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
    uint32_t lo, hi, out;
    asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(lo) : "r"(b0), "r"(b1));
    asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(hi) : "r"(b2), "r"(b3));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out) : "r"(lo), "r"(hi));
    return out;
}

template <int RATE_X2>
struct GbTfq5LaneMeta {
    static constexpr uint32_t KE = static_cast<uint32_t>(RATE_X2) >> 1;
    static constexpr uint32_t KO = (static_cast<uint32_t>(RATE_X2) + 1u) >> 1;
    static constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    static constexpr bool NEEDS_LO = (48u - 3u * static_cast<uint32_t>(RATE_X2) - KO) < 32u;

    uint32_t src0, src1, src2, off;
    bool widx_eq0, widx_le_nw, widx1_le_nw, widx2_le_nw;

    __device__ __forceinline__ void init(uint32_t lane) {
        const uint32_t b0 = 16u + 4u * lane * static_cast<uint32_t>(RATE_X2) + KE;
        const uint32_t widx = b0 >> 5;
        off = b0 & 31u;
        src0 = (widx > 0u) ? (widx - 1u) : 0u;
        src1 = (widx < NW) ? widx : 0u;
        src2 = (widx + 1u < NW) ? (widx + 1u) : 0u;
        widx_eq0    = (widx == 0u);
        widx_le_nw  = (widx <= NW);
        widx1_le_nw = ((widx + 1u) <= NW);
        widx2_le_nw = ((widx + 2u) <= NW);
    }
};

template <int RATE_X2>
__device__ __forceinline__ void tfq5_extract_states_shfl(
        const Tfq5W<RATE_X2>& w_reg, const GbTfq5LaneMeta<RATE_X2>& lm, uint32_t (&st)[8]) {
    constexpr uint32_t R  = static_cast<uint32_t>(RATE_X2);
    constexpr uint32_t KO = GbTfq5LaneMeta<RATE_X2>::KO;
    const uint32_t s0 = tfq5_shfl_w<RATE_X2>(w_reg, lm.src0);
    const uint32_t s1 = tfq5_shfl_w<RATE_X2>(w_reg, lm.src1);
    const uint32_t t0 = lm.widx_eq0 ? 0x00005A5Au : (lm.widx_le_nw ? s0 : 0u);
    const uint32_t t1 = lm.widx1_le_nw ? s1 : 0u;
    const uint32_t hi32 = __funnelshift_l(t1, t0, lm.off);
    uint32_t lo32 = 0u;
    if constexpr (GbTfq5LaneMeta<RATE_X2>::NEEDS_LO) {
        const uint32_t s2 = tfq5_shfl_w<RATE_X2>(w_reg, lm.src2);
        const uint32_t t2 = lm.widx2_le_nw ? s2 : 0u;
        lo32 = __funnelshift_l(t2, t1, lm.off);
    }
    st[0] = tfq5_ext16_c<48u - 0u * R>(hi32, lo32);
    st[1] = tfq5_ext16_c<48u - 0u * R - KO>(hi32, lo32);
    st[2] = tfq5_ext16_c<48u - 1u * R>(hi32, lo32);
    st[3] = tfq5_ext16_c<48u - 1u * R - KO>(hi32, lo32);
    st[4] = tfq5_ext16_c<48u - 2u * R>(hi32, lo32);
    st[5] = tfq5_ext16_c<48u - 2u * R - KO>(hi32, lo32);
    st[6] = tfq5_ext16_c<48u - 3u * R>(hi32, lo32);
    st[7] = tfq5_ext16_c<48u - 3u * R - KO>(hi32, lo32);
}

template <int RATE_X2>
__device__ __forceinline__ void tfq5_unpack_fp16_shfl(
        const Tfq5W<RATE_X2>& w_reg, const uint16_t* __restrict__ sm_lut,
        const GbTfq5LaneMeta<RATE_X2>& lm,
        uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
    uint32_t st[8];
    tfq5_extract_states_shfl<RATE_X2>(w_reg, lm, st);
    const uint32_t h0 = sm_lut[(st[0] * 0x61C88647u) >> 21];
    const uint32_t h1 = sm_lut[(st[1] * 0x61C88647u) >> 21];
    const uint32_t h2 = sm_lut[(st[2] * 0x61C88647u) >> 21];
    const uint32_t h3 = sm_lut[(st[3] * 0x61C88647u) >> 21];
    const uint32_t h4 = sm_lut[(st[4] * 0x61C88647u) >> 21];
    const uint32_t h5 = sm_lut[(st[5] * 0x61C88647u) >> 21];
    const uint32_t h6 = sm_lut[(st[6] * 0x61C88647u) >> 21];
    const uint32_t h7 = sm_lut[(st[7] * 0x61C88647u) >> 21];
    b0_lo = h0 | (h1 << 16);
    b1_lo = h2 | (h3 << 16);
    b0_hi = h4 | (h5 << 16);
    b1_hi = h6 | (h7 << 16);
}

template <int RATE_X2>
__device__ __forceinline__ void tfq5_decode_b_e4m3_regs(
        const Tfq5W<RATE_X2>& w_reg0, const Tfq5W<RATE_X2>& w_reg1,
        const uint8_t* __restrict__ sm_lut8, const GbTfq5LaneMeta<RATE_X2>& lm,
        uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
    uint32_t st[8];
    tfq5_extract_states_shfl<RATE_X2>(w_reg0, lm, st);
    b0_lo = tfq5_pack4_u8(
        sm_lut8[(st[0] * 0x61C88647u) >> 21], sm_lut8[(st[1] * 0x61C88647u) >> 21],
        sm_lut8[(st[2] * 0x61C88647u) >> 21], sm_lut8[(st[3] * 0x61C88647u) >> 21]);
    b0_hi = tfq5_pack4_u8(
        sm_lut8[(st[4] * 0x61C88647u) >> 21], sm_lut8[(st[5] * 0x61C88647u) >> 21],
        sm_lut8[(st[6] * 0x61C88647u) >> 21], sm_lut8[(st[7] * 0x61C88647u) >> 21]);
    tfq5_extract_states_shfl<RATE_X2>(w_reg1, lm, st);
    b1_lo = tfq5_pack4_u8(
        sm_lut8[(st[0] * 0x61C88647u) >> 21], sm_lut8[(st[1] * 0x61C88647u) >> 21],
        sm_lut8[(st[2] * 0x61C88647u) >> 21], sm_lut8[(st[3] * 0x61C88647u) >> 21]);
    b1_hi = tfq5_pack4_u8(
        sm_lut8[(st[4] * 0x61C88647u) >> 21], sm_lut8[(st[5] * 0x61C88647u) >> 21],
        sm_lut8[(st[6] * 0x61C88647u) >> 21], sm_lut8[(st[7] * 0x61C88647u) >> 21]);
}

// Full 2x-rate SM121a FP8 MMA pair (16x16x32) via `kind::mxf8f6f4` with unit UE8M0 scales (0x7F = 1.0).
__device__ __forceinline__ void tfq5_mma_mx8_16x16x32(
        float (&d)[8], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0_lo, uint32_t b1_lo, uint32_t b0_hi, uint32_t b1_hi) {
    const uint32_t unit_sf = 0x7F7F7F7Fu;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3}, %16, {0,0}, %16, {0,0};\n"
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7}, %16, {0,0}, %16, {0,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi), "r"(unit_sf));
}

__device__ __forceinline__ float tfq5_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float tfq5_silu_mul(float g, float u) {
    return __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, __expf(-g))), u);
}

__device__ __forceinline__ void tfq5_fwht128_warp(float4& v) {
    {
        const float a0 = __fadd_rn(v.x, v.y), a1 = __fsub_rn(v.x, v.y);
        const float a2 = __fadd_rn(v.z, v.w), a3 = __fsub_rn(v.z, v.w);
        v.x = __fadd_rn(a0, a2);
        v.y = __fadd_rn(a1, a3);
        v.z = __fsub_rn(a0, a2);
        v.w = __fsub_rn(a1, a3);
    }
    const unsigned lane = threadIdx.x & 31u;
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        const float ox = __shfl_xor_sync(0xFFFFFFFFu, v.x, d);
        const float oy = __shfl_xor_sync(0xFFFFFFFFu, v.y, d);
        const float oz = __shfl_xor_sync(0xFFFFFFFFu, v.z, d);
        const float ow = __shfl_xor_sync(0xFFFFFFFFu, v.w, d);
        const bool neg = (lane & (unsigned)d) != 0u;
        v.x = neg ? __fsub_rn(ox, v.x) : __fadd_rn(v.x, ox);
        v.y = neg ? __fsub_rn(oy, v.y) : __fadd_rn(v.y, oy);
        v.z = neg ? __fsub_rn(oz, v.z) : __fadd_rn(v.z, oz);
        v.w = neg ? __fsub_rn(ow, v.w) : __fadd_rn(v.w, ow);
    }
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    v.x = __fmul_rn(v.x, INV_SQRT128);
    v.y = __fmul_rn(v.y, INV_SQRT128);
    v.z = __fmul_rn(v.z, INV_SQRT128);
    v.w = __fmul_rn(v.w, INV_SQRT128);
}

template <int RATE_X2>
__device__ __forceinline__ void tfq5_load_lane_words(
        const uint32_t* __restrict__ w, uint32_t lane,
        uint32_t& t0, uint32_t& t1, uint32_t& t2) {
    constexpr uint32_t KE = static_cast<uint32_t>(RATE_X2) >> 1;
    constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t b0 = 16u + 4u * lane * static_cast<uint32_t>(RATE_X2) + KE;
    const uint32_t widx = b0 >> 5;
    t0 = (widx == 0u) ? 0x00005A5Au : ((widx <= NW) ? tfq5_ldw1_l1(&w[widx - 1u]) : 0u);
    t1 = ((widx + 1u) <= NW) ? tfq5_ldw1_l1(&w[widx]) : 0u;
    t2 = ((widx + 2u) <= NW) ? tfq5_ldw1_l1(&w[widx + 1u]) : 0u;
}

template <int RATE_X2>
__device__ __forceinline__ void tfq5_unpack_lane_words_fp16(
        uint32_t t0, uint32_t t1, uint32_t t2,
        const uint16_t* __restrict__ sm_lut, uint32_t lane,
        uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
    constexpr uint32_t KE = static_cast<uint32_t>(RATE_X2) >> 1;
    constexpr uint32_t KO = (static_cast<uint32_t>(RATE_X2) + 1u) >> 1;
    const uint32_t b0 = 16u + 4u * lane * static_cast<uint32_t>(RATE_X2) + KE;
    const uint32_t off = b0 & 31u;
    const uint32_t hi32 = __funnelshift_l(t1, t0, off);
    const uint32_t lo32 = __funnelshift_l(t2, t1, off);
    const uint64_t bits = (static_cast<uint64_t>(hi32) << 32) | static_cast<uint64_t>(lo32);
    uint32_t st0 = static_cast<uint32_t>((bits >> (48u - 0u * static_cast<uint32_t>(RATE_X2))) & 0xFFFFull);
    uint32_t st1 = static_cast<uint32_t>((bits >> (48u - 0u * static_cast<uint32_t>(RATE_X2) - KO)) & 0xFFFFull);
    uint32_t st2 = static_cast<uint32_t>((bits >> (48u - 1u * static_cast<uint32_t>(RATE_X2))) & 0xFFFFull);
    uint32_t st3 = static_cast<uint32_t>((bits >> (48u - 1u * static_cast<uint32_t>(RATE_X2) - KO)) & 0xFFFFull);
    uint32_t st4 = static_cast<uint32_t>((bits >> (48u - 2u * static_cast<uint32_t>(RATE_X2))) & 0xFFFFull);
    uint32_t st5 = static_cast<uint32_t>((bits >> (48u - 2u * static_cast<uint32_t>(RATE_X2) - KO)) & 0xFFFFull);
    uint32_t st6 = static_cast<uint32_t>((bits >> (48u - 3u * static_cast<uint32_t>(RATE_X2))) & 0xFFFFull);
    uint32_t st7 = static_cast<uint32_t>((bits >> (48u - 3u * static_cast<uint32_t>(RATE_X2) - KO)) & 0xFFFFull);
    const uint32_t h0 = sm_lut[(st0 * 0x61C88647u) >> 21];
    const uint32_t h1 = sm_lut[(st1 * 0x61C88647u) >> 21];
    const uint32_t h2 = sm_lut[(st2 * 0x61C88647u) >> 21];
    const uint32_t h3 = sm_lut[(st3 * 0x61C88647u) >> 21];
    const uint32_t h4 = sm_lut[(st4 * 0x61C88647u) >> 21];
    const uint32_t h5 = sm_lut[(st5 * 0x61C88647u) >> 21];
    const uint32_t h6 = sm_lut[(st6 * 0x61C88647u) >> 21];
    const uint32_t h7 = sm_lut[(st7 * 0x61C88647u) >> 21];
    b0_lo = h0 | (h1 << 16);
    b1_lo = h2 | (h3 << 16);
    b0_hi = h4 | (h5 << 16);
    b1_hi = h6 | (h7 << 16);
}

__device__ __forceinline__ void tfq5_mma_f16_16x16x16(
        float (&d)[8], const __half* __restrict__ sm_a, uint32_t kc,
        uint32_t b0_lo, uint32_t b1_lo, uint32_t b0_hi, uint32_t b1_hi, uint32_t lane) {
    const uint32_t g = lane >> 2, t = (lane & 3u) << 1;
    const __half* a0p = sm_a + g * 136u + kc + t;
    const __half* a1p = a0p + 8u * 136u;
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(a0p);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(a1p);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(a0p + 8u);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(a1p + 8u);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi)
    );
}

template <int RATE_X2>
__device__ __forceinline__ void tfq5_mma_block_fp16(
        float (&blk_acc)[8], const uint32_t* __restrict__ W_blk,
        const uint16_t* __restrict__ sm_lut, const __half* __restrict__ sm_a,
        uint32_t warp, uint32_t lane) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    uint32_t c0 = 0u, c1 = 0u, c2 = 0u;
    tfq5_load_lane_words<RATE_X2>(W_blk + (size_t)warp * TW, lane, c0, c1, c2);
    #pragma unroll
    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
        uint32_t n0 = 0u, n1 = 0u, n2 = 0u;
        if (tc8 + 1u < 8u) {
            tfq5_load_lane_words<RATE_X2>(W_blk + (size_t)(8u * (tc8 + 1u) + warp) * TW, lane, n0, n1, n2);
        }
        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
        tfq5_unpack_lane_words_fp16<RATE_X2>(c0, c1, c2, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
        tfq5_mma_f16_16x16x16(blk_acc, sm_a, tc8 * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
        c0 = n0; c1 = n1; c2 = n2;
    }
}

// =============================================================================
// ST-MOE-056: 128-bit Cache-Streaming `ld.global.cs.v4.u32` (`LDG.E.CS.128`)
// Register-Prefetched Half-Block SMEM Staging + Direct SMEM Unpack
//   - Combines 100% 128-byte coalesced cache-line reads across all bitrates
//     `RATE_X2 in {3..10}` with `.cs` (L2 evict-first streaming, avoiding L2
//     cache pollution on GB10 LPDDR5X where `cp.async.cg` loses 15-20%).
//   - Only `10 KiB` SMEM (`sm.w[2][32 * 40]`), 0 warp shuffles, 0-ULP bit-exact.
//   - Falls back cleanly to 32-bit `ld.global.cs.b32` if a synthetic non-16B
//     offset appears.
// =============================================================================
__device__ __forceinline__ uint32_t tfq5_pack_u16(uint32_t lo, uint32_t hi) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(r) : "r"(lo), "r"(hi));
    return r;
}

__device__ __forceinline__ uint4 tfq5_ld_cs_u4(const uint4* p) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

template <int RATE_X2>
struct Tfq5HalfReg {
    uint4 r0;
};
template <>
struct Tfq5HalfReg<9> {
    uint4 r0, r1;
};
template <>
struct Tfq5HalfReg<10> {
    uint4 r0, r1;
};

template <int RATE_X2>
__device__ __forceinline__ void tfq5_load_half_reg(
        const uint32_t* __restrict__ g_src, uint32_t tid, Tfq5HalfReg<RATE_X2>& reg) {
    constexpr uint32_t HALF_U4 = 32u * static_cast<uint32_t>(RATE_X2);
    if ((reinterpret_cast<uintptr_t>(g_src) & 15u) == 0u) {
        const uint4* s4 = reinterpret_cast<const uint4*>(g_src);
        if constexpr (HALF_U4 <= 256u) {
            if (tid < HALF_U4) reg.r0 = tfq5_ld_cs_u4(&s4[tid]);
        } else {
            reg.r0 = tfq5_ld_cs_u4(&s4[tid]);
            if (tid + 256u < HALF_U4) reg.r1 = tfq5_ld_cs_u4(&s4[tid + 256u]);
        }
    } else {
        auto ld4 = [&](uint32_t idx) -> uint4 {
            const uint32_t* p = g_src + (idx << 2);
            return make_uint4(tfq5_ld_cs_u32(p + 0u), tfq5_ld_cs_u32(p + 1u),
                              tfq5_ld_cs_u32(p + 2u), tfq5_ld_cs_u32(p + 3u));
        };
        if constexpr (HALF_U4 <= 256u) {
            if (tid < HALF_U4) reg.r0 = ld4(tid);
        } else {
            reg.r0 = ld4(tid);
            if (tid + 256u < HALF_U4) reg.r1 = ld4(tid + 256u);
        }
    }
}

template <int RATE_X2>
__device__ __forceinline__ void tfq5_store_half_smem(
        uint32_t* __restrict__ sm_dst, uint32_t tid, const Tfq5HalfReg<RATE_X2>& reg) {
    constexpr uint32_t HALF_U4 = 32u * static_cast<uint32_t>(RATE_X2);
    uint4* d4 = reinterpret_cast<uint4*>(sm_dst);
    if constexpr (HALF_U4 <= 256u) {
        if (tid < HALF_U4) d4[tid] = reg.r0;
    } else {
        d4[tid] = reg.r0;
        if (tid + 256u < HALF_U4) d4[tid + 256u] = reg.r1;
    }
}

template <int RATE_X2>
__device__ __forceinline__ void tfq5_unpack_fp16_smem(
        const uint32_t* __restrict__ wp, const uint16_t* __restrict__ sm_lut,
        const GbTfq5LaneMeta<RATE_X2>& lm,
        uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
    constexpr uint32_t R  = static_cast<uint32_t>(RATE_X2);
    constexpr uint32_t KO = GbTfq5LaneMeta<RATE_X2>::KO;
    const uint32_t t0 = lm.widx_eq0 ? 0x00005A5Au : (lm.widx_le_nw ? wp[lm.src0] : 0u);
    const uint32_t t1 = lm.widx1_le_nw ? wp[lm.src1] : 0u;
    const uint32_t hi32 = __funnelshift_l(t1, t0, lm.off);
    uint32_t lo32 = 0u;
    if constexpr (GbTfq5LaneMeta<RATE_X2>::NEEDS_LO) {
        const uint32_t t2 = lm.widx2_le_nw ? wp[lm.src2] : 0u;
        lo32 = __funnelshift_l(t2, t1, lm.off);
    }
    const uint32_t s0 = tfq5_ext16_c<48u - 0u * R>(hi32, lo32);
    const uint32_t s1 = tfq5_ext16_c<48u - 0u * R - KO>(hi32, lo32);
    const uint32_t s2 = tfq5_ext16_c<48u - 1u * R>(hi32, lo32);
    const uint32_t s3 = tfq5_ext16_c<48u - 1u * R - KO>(hi32, lo32);
    const uint32_t s4 = tfq5_ext16_c<48u - 2u * R>(hi32, lo32);
    const uint32_t s5 = tfq5_ext16_c<48u - 2u * R - KO>(hi32, lo32);
    const uint32_t s6 = tfq5_ext16_c<48u - 3u * R>(hi32, lo32);
    const uint32_t s7 = tfq5_ext16_c<48u - 3u * R - KO>(hi32, lo32);
    b0_lo = tfq5_pack_u16(sm_lut[(s0 * 0x61C88647u) >> 21], sm_lut[(s1 * 0x61C88647u) >> 21]);
    b1_lo = tfq5_pack_u16(sm_lut[(s2 * 0x61C88647u) >> 21], sm_lut[(s3 * 0x61C88647u) >> 21]);
    b0_hi = tfq5_pack_u16(sm_lut[(s4 * 0x61C88647u) >> 21], sm_lut[(s5 * 0x61C88647u) >> 21]);
    b1_hi = tfq5_pack_u16(sm_lut[(s6 * 0x61C88647u) >> 21], sm_lut[(s7 * 0x61C88647u) >> 21]);
}

template <int RATE_X2>
__device__ __forceinline__ void tfq5_mma_half_fp16_smem(
        float (&blk_acc)[8], const uint32_t* __restrict__ W_sm,
        const uint16_t* __restrict__ sm_lut, const __half* __restrict__ sm_a,
        uint32_t kc_base, uint32_t warp, uint32_t lane, const GbTfq5LaneMeta<RATE_X2>& lm) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    #pragma unroll
    for (uint32_t t = 0u; t < 4u; ++t) {
        const uint32_t* wp = W_sm + (8u * t + warp) * TW;
        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
        tfq5_unpack_fp16_smem<RATE_X2>(wp, sm_lut, lm, b0_lo, b1_lo, b0_hi, b1_hi);
        tfq5_mma_f16_16x16x16(blk_acc, sm_a, kc_base + t * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
    }
}

template <int RATE_X2>
__device__ __forceinline__ void tfq5_mma_block_fp16_cs(
        float (&blk_acc)[8], const uint32_t* __restrict__ W_blk,
        const uint16_t* __restrict__ sm_lut, const __half* __restrict__ sm_a,
        uint32_t warp, uint32_t lane, const GbTfq5LaneMeta<RATE_X2>& lm,
        Tfq5W<RATE_X2>& pf0, Tfq5W<RATE_X2>& pf1, const uint32_t* __restrict__ W_nxt) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    #pragma unroll
    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
        const Tfq5W<RATE_X2> cur = pf0;
        pf0 = pf1;
        if (tc8 + 2u < 8u) {
            pf1 = tfq5_load_w_cs<RATE_X2>(W_blk + (size_t)(8u * (tc8 + 2u) + warp) * TW, lane);
        } else if (W_nxt != nullptr) {
            pf1 = tfq5_load_w_cs<RATE_X2>(W_nxt + (size_t)(8u * (tc8 - 6u) + warp) * TW, lane);
        }
        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
        tfq5_unpack_fp16_shfl<RATE_X2>(cur, sm_lut, lm, b0_lo, b1_lo, b0_hi, b1_hi);
        tfq5_mma_f16_16x16x16(blk_acc, sm_a, tc8 * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
    }
}

#define GB_TFQ5_SWITCH_RATE(RATE_EXPR, ...) \
    do { \
        switch (RATE_EXPR) { \
            case 5u:  { constexpr int R__ = 5;  __VA_ARGS__; break; } \
            case 6u:  { constexpr int R__ = 6;  __VA_ARGS__; break; } \
            case 7u:  { constexpr int R__ = 7;  __VA_ARGS__; break; } \
            case 4u:  { constexpr int R__ = 4;  __VA_ARGS__; break; } \
            case 8u:  { constexpr int R__ = 8;  __VA_ARGS__; break; } \
            case 3u:  { constexpr int R__ = 3;  __VA_ARGS__; break; } \
            case 9u:  { constexpr int R__ = 9;  __VA_ARGS__; break; } \
            default:  { constexpr int R__ = 10; __VA_ARGS__; break; } \
        } \
    } while (0)

// 2-stage double-buffered `a[2][16*136]` + 2-stage half-block `w[2][32*40]` (`23,168 B` -> 4 CTAs/SM SMEM!)
union GbTfq5SmBuf {
    __half a[2][16 * 136];
    float  out[16 * 128];
};

struct alignas(16) GbTfq5Sm {
    uint16_t    lut[2048];
    float       sc[2][16];
    GbTfq5SmBuf buf;
    alignas(16) uint32_t w[2][32 * 40];
};

// 0. GPU-Resident Grouped-Tile Builder for Routed MoE (`tfq5_moe_build_tiles_b`)
//    Filters `topk_idx[M, K]` to rank's EP slice `[e0, e1)` (`E_local = e1 - e0 <= 512`),
//    packs active `(tok, k_slot)` pairs contiguously by local expert `0..E_local-1`, and
//    emits 16-row MMA tiles `(tile_e, tile_off, tile_cnt)` + `total_tiles[0]`.
//    Grid: `(1, 1, 1)`, Block: `256`.
extern "C" __global__ __launch_bounds__(256) void tfq5_moe_build_tiles_b(
        const int* __restrict__ topk_idx,         // [M, K]
        int* __restrict__ sorted_tok,             // [M * K]
        int* __restrict__ pair_pos,               // [M * K] (-1 if off-rank expert)
        int* __restrict__ tile_e,                 // [max_tiles]
        int* __restrict__ tile_off,               // [max_tiles]
        int* __restrict__ tile_cnt,               // [max_tiles]
        int* __restrict__ total_tiles,            // [1]
        int M, int K, int e0, int e1) {
    const int tid = threadIdx.x;
    const int E_local = e1 - e0;
    const int total_pairs = M * K;

    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    __shared__ int s_cur[512];
    __shared__ int s_tbase[512];

    for (int le = tid; le < E_local; le += 256) s_cnt[le] = 0;
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int ge = topk_idx[p];
        if (ge >= e0 && ge < e1) {
            atomicAdd(&s_cnt[ge - e0], 1);
        } else {
            pair_pos[p] = -1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        int t_off = 0;
        for (int le = 0; le < E_local; ++le) {
            const int c = s_cnt[le];
            s_off[le] = off;
            s_cur[le] = off;
            s_tbase[le] = t_off;
            off += c;
            t_off += (c + 15) >> 4;
        }
        total_tiles[0] = t_off;
    }
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int ge = topk_idx[p];
        if (ge >= e0 && ge < e1) {
            const int dst = atomicAdd(&s_cur[ge - e0], 1);
            sorted_tok[dst] = p / K;
            pair_pos[p] = dst;
        }
    }

    for (int le = tid; le < E_local; le += 256) {
        const int c = s_cnt[le];
        if (c > 0) {
            const int base_p = s_off[le];
            const int base_t = s_tbase[le];
            const int nt = (c + 15) >> 4;
            for (int ti = 0; ti < nt; ++ti) {
                const int sub = ti * 16;
                tile_e[base_t + ti]   = le;
                tile_off[base_t + ti] = base_p + sub;
                tile_cnt[base_t + ti] = min(16, c - sub);
            }
        }
    }
}

// 1. Joint Gate + Up Split-K Tensor-Core Pass (`tfq5_moe_gu_part_b`)
template <int RATE_X2>
__device__ __forceinline__ void tfq5_gu_part_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint16_t* __restrict__ su_e,
        const __nv_bfloat16* __restrict__ x_bf16,
        const int* __restrict__ sorted_tok,
        GbTfq5Sm& sm,
        float (&acc)[8],
        int p0, int cnt, int hidden, int br, int nbc, int bc0, int bc1) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;

    for (int m = (int)warp; m < 16; m += 8) {
        if (m >= cnt) {
            if (lane == 0u) { sm.sc[0][m] = 0.0f; sm.sc[1][m] = 0.0f; }
            reinterpret_cast<uint2*>(sm.buf.a[0] + m * 136)[lane] = make_uint2(0u, 0u);
            reinterpret_cast<uint2*>(sm.buf.a[1] + m * 136)[lane] = make_uint2(0u, 0u);
        }
    }

    const uint32_t* W_rb = W_e + (size_t)br * nbc * (64ull * TW);
    GbTfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);
    Tfq5HalfReg<RATE_X2> hreg;
    if (bc0 < bc1) {
        tfq5_load_half_reg<RATE_X2>(W_rb + (size_t)bc0 * (64ull * TW), tid, hreg);
    }

    for (int bc = bc0; bc < bc1; ++bc) {
        const int stg = (bc - bc0) & 1;
        __half* sm_a = sm.buf.a[stg];
        float*  sm_sc = sm.sc[stg];

        const uint16_t rsu0 = __ldg(&su_e[bc * 128 + (int)lane +  0]);
        const uint16_t rsu1 = __ldg(&su_e[bc * 128 + (int)lane + 32]);
        const uint16_t rsu2 = __ldg(&su_e[bc * 128 + (int)lane + 64]);
        const uint16_t rsu3 = __ldg(&su_e[bc * 128 + (int)lane + 96]);
        const float su0 = __half2float(*reinterpret_cast<const __half*>(&rsu0));
        const float su1 = __half2float(*reinterpret_cast<const __half*>(&rsu1));
        const float su2 = __half2float(*reinterpret_cast<const __half*>(&rsu2));
        const float su3 = __half2float(*reinterpret_cast<const __half*>(&rsu3));

        for (int m = (int)warp; m < cnt; m += 8) {
            const int tok = sorted_tok[p0 + m];
            const __nv_bfloat16* xr = x_bf16 + (size_t)tok * hidden + bc * 128;
            float4 v;
            v.x = __fmul_rn(__bfloat162float(xr[lane +  0u]), su0);
            v.y = __fmul_rn(__bfloat162float(xr[lane + 32u]), su1);
            v.z = __fmul_rn(__bfloat162float(xr[lane + 64u]), su2);
            v.w = __fmul_rn(__bfloat162float(xr[lane + 96u]), su3);
            tfq5_fwht128_warp(v);
            float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            am = tfq5_warp_max(am);
            const float sc_a = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 32768.0f) : 1.0f;
            const float inv_a = (am > 1e-30f) ? __fdiv_rn(32768.0f, am) : 0.0f;
            if (lane == 0u) sm_sc[m] = sc_a;
            __half* dst = sm_a + m * 136;
            dst[lane +  0u] = __float2half_rn(__fmul_rn(v.x, inv_a));
            dst[lane + 32u] = __float2half_rn(__fmul_rn(v.y, inv_a));
            dst[lane + 64u] = __float2half_rn(__fmul_rn(v.z, inv_a));
            dst[lane + 96u] = __float2half_rn(__fmul_rn(v.w, inv_a));
        }
        tfq5_store_half_smem<RATE_X2>(sm.w[0], tid, hreg);
        __syncthreads();

        const uint32_t* W_blk = W_rb + (size_t)bc * (64ull * TW);
        const uint32_t* W_nxt = (bc + 1 < bc1) ? (W_blk + (64ull * TW)) : nullptr;
        tfq5_load_half_reg<RATE_X2>(W_blk + (size_t)(32u * TW), tid, hreg);

        const float s_lo = sm_sc[r_lo];
        const float s_hi = sm_sc[r_hi];
        float blk_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        tfq5_mma_half_fp16_smem<RATE_X2>(blk_acc, sm.w[0], sm.lut, sm_a, 0u, warp, lane, lm);

        tfq5_store_half_smem<RATE_X2>(sm.w[1], tid, hreg);
        __syncthreads();
        if (W_nxt != nullptr) {
            tfq5_load_half_reg<RATE_X2>(W_nxt, tid, hreg);
        }
        tfq5_mma_half_fp16_smem<RATE_X2>(blk_acc, sm.w[1], sm.lut, sm_a, 64u, warp, lane, lm);

        const uint16_t sc_raw = __ldg(&sc_e[br * nbc + bc]);
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
        const float fl = __fmul_rn(fsc, s_lo);
        const float fh = __fmul_rn(fsc, s_hi);
        acc[0] = __fmaf_rn(blk_acc[0], fl, acc[0]);
        acc[1] = __fmaf_rn(blk_acc[1], fl, acc[1]);
        acc[2] = __fmaf_rn(blk_acc[2], fh, acc[2]);
        acc[3] = __fmaf_rn(blk_acc[3], fh, acc[3]);
        acc[4] = __fmaf_rn(blk_acc[4], fl, acc[4]);
        acc[5] = __fmaf_rn(blk_acc[5], fl, acc[5]);
        acc[6] = __fmaf_rn(blk_acc[6], fh, acc[6]);
        acc[7] = __fmaf_rn(blk_acc[7], fh, acc[7]);
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void tfq5_moe_gu_part_b(
        const uint32_t* __restrict__ gt_w,
        const uint16_t* __restrict__ gt_sc,
        const uint16_t* __restrict__ gt_su,
        const uint32_t* __restrict__ up_w,
        const uint16_t* __restrict__ up_sc,
        const uint16_t* __restrict__ up_su,
        const uint16_t* __restrict__ lut_fp16,
        const __nv_bfloat16* __restrict__ x_bf16,
        const int* __restrict__ sorted_tok,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        float* __restrict__ gu_part,
        const unsigned long long* __restrict__ gt_word_offs,
        const unsigned long long* __restrict__ up_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ gt_rx2,
        const uint8_t* __restrict__ up_rx2,
        int sk_n) {
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;

    __shared__ GbTfq5Sm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut[i] = __ldg(&lut_fp16[i]);

    const int e = tile_e[tid_tile];
    const int p0 = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    const int nbr = moe_ni >> 7;
    const int nbc = hidden >> 7;
    const int gu = (int)blockIdx.y / nbr;
    const int br = (int)blockIdx.y % nbr;
    const int sk = (int)blockIdx.z;
    if (gu >= 2 || sk >= sk_n) return;

    const int bc0 = (sk * nbc) / sk_n;
    const int bc1 = ((sk + 1) * nbc) / sk_n;

    const uint32_t* W_e = (gu == 0)
        ? (gt_w + (size_t)gt_word_offs[e])
        : (up_w + (size_t)up_word_offs[e]);
    const uint16_t* sc_e = (gu == 0)
        ? (gt_sc + (size_t)e * nbr * nbc)
        : (up_sc + (size_t)e * nbr * nbc);
    const uint16_t* su_e = (gu == 0)
        ? (gt_su + (size_t)e * hidden)
        : (up_su + (size_t)e * hidden);
    const uint32_t rx2 = (uint32_t)((gu == 0) ? __ldg(&gt_rx2[e]) : __ldg(&up_rx2[e]));

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    GB_TFQ5_SWITCH_RATE(rx2, tfq5_gu_part_body<R__>(
        W_e, sc_e, su_e, x_bf16, sorted_tok, sm, acc, p0, cnt, hidden, br, nbc, bc0, bc1));

    // Direct register float2 stores — zero SMEM bounce, zero epilogue barriers, 0-ULP bit-identical!
    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1);
    const uint32_t c_hi = c_lo + 8u;
    const int off128 = br * 128;
    if ((int)r_lo < cnt) {
        float* dst = gu_part + (((size_t)(p0 + (int)r_lo) * 2 + (size_t)gu) * (size_t)sk_n + (size_t)sk) * (size_t)moe_ni + off128;
        *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[0], acc[1]);
        *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[4], acc[5]);
    }
    if ((int)r_hi < cnt) {
        float* dst = gu_part + (((size_t)(p0 + (int)r_hi) * 2 + (size_t)gu) * (size_t)sk_n + (size_t)sk) * (size_t)moe_ni + off128;
        *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[2], acc[3]);
        *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[6], acc[7]);
    }
}

// 2. Deterministic Split-K Reduce + Inverse FWHT-128 + BF16 SwiGLU + `dn_su * FWHT-128` Epilogue
extern "C" __global__ __launch_bounds__(128) void tfq5_moe_gu_epilogue_b(
        const float* __restrict__ gu_part,
        const uint16_t* __restrict__ gt_sv,
        const uint16_t* __restrict__ up_sv,
        const uint16_t* __restrict__ dn_su,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        __half* __restrict__ act_rot,
        float* __restrict__ act_sc,
        int moe_ni, int sk_n) {
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int br = (int)blockIdx.y;
    const int nbr = moe_ni >> 7;
    if (br >= nbr) return;

    const int e = tile_e[tid_tile];
    const int p0 = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const int off128 = br * 128;

    const uint16_t* gsv_e = gt_sv + (size_t)e * moe_ni + off128;
    const uint16_t* usv_e = up_sv + (size_t)e * moe_ni + off128;
    const uint16_t* dsu_e = dn_su + (size_t)e * moe_ni + off128;

    const float gsv0 = __half2float(*reinterpret_cast<const __half*>(&gsv_e[lane +  0u]));
    const float gsv1 = __half2float(*reinterpret_cast<const __half*>(&gsv_e[lane + 32u]));
    const float gsv2 = __half2float(*reinterpret_cast<const __half*>(&gsv_e[lane + 64u]));
    const float gsv3 = __half2float(*reinterpret_cast<const __half*>(&gsv_e[lane + 96u]));

    const float usv0 = __half2float(*reinterpret_cast<const __half*>(&usv_e[lane +  0u]));
    const float usv1 = __half2float(*reinterpret_cast<const __half*>(&usv_e[lane + 32u]));
    const float usv2 = __half2float(*reinterpret_cast<const __half*>(&usv_e[lane + 64u]));
    const float usv3 = __half2float(*reinterpret_cast<const __half*>(&usv_e[lane + 96u]));

    const float dsu0 = __half2float(*reinterpret_cast<const __half*>(&dsu_e[lane +  0u]));
    const float dsu1 = __half2float(*reinterpret_cast<const __half*>(&dsu_e[lane + 32u]));
    const float dsu2 = __half2float(*reinterpret_cast<const __half*>(&dsu_e[lane + 64u]));
    const float dsu3 = __half2float(*reinterpret_cast<const __half*>(&dsu_e[lane + 96u]));

    for (int m = (int)warp; m < cnt; m += 4) {
        const size_t pair_idx = (size_t)(p0 + m);
        float4 g = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int sk = 0; sk < sk_n; ++sk) {
            const float* pg = gu_part + ((pair_idx * 2 + 0) * (size_t)sk_n + (size_t)sk) * (size_t)moe_ni + off128;
            const float* pu = gu_part + ((pair_idx * 2 + 1) * (size_t)sk_n + (size_t)sk) * (size_t)moe_ni + off128;
            g.x = __fadd_rn(g.x, pg[lane +  0u]);
            g.y = __fadd_rn(g.y, pg[lane + 32u]);
            g.z = __fadd_rn(g.z, pg[lane + 64u]);
            g.w = __fadd_rn(g.w, pg[lane + 96u]);
            u.x = __fadd_rn(u.x, pu[lane +  0u]);
            u.y = __fadd_rn(u.y, pu[lane + 32u]);
            u.z = __fadd_rn(u.z, pu[lane + 64u]);
            u.w = __fadd_rn(u.w, pu[lane + 96u]);
        }
        tfq5_fwht128_warp(g);
        tfq5_fwht128_warp(u);

        const float gx0 = __fmul_rn(g.x, gsv0), ux0 = __fmul_rn(u.x, usv0);
        const float gx1 = __fmul_rn(g.y, gsv1), ux1 = __fmul_rn(u.y, usv1);
        const float gx2 = __fmul_rn(g.z, gsv2), ux2 = __fmul_rn(u.z, usv2);
        const float gx3 = __fmul_rn(g.w, gsv3), ux3 = __fmul_rn(u.w, usv3);

        float4 z;
        z.x = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(gx0, ux0))), dsu0);
        z.y = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(gx1, ux1))), dsu1);
        z.z = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(gx2, ux2))), dsu2);
        z.w = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(gx3, ux3))), dsu3);
        tfq5_fwht128_warp(z);

        float am = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
        am = tfq5_warp_max(am);
        const float sc_o = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 32768.0f) : 1.0f;
        const float inv_o = (am > 1e-30f) ? __fdiv_rn(32768.0f, am) : 0.0f;
        if (lane == 0u) act_sc[pair_idx * (size_t)nbr + (size_t)br] = sc_o;
        __half* dst = act_rot + pair_idx * (size_t)moe_ni + off128;
        dst[lane +  0u] = __float2half_rn(__fmul_rn(z.x, inv_o));
        dst[lane + 32u] = __float2half_rn(__fmul_rn(z.y, inv_o));
        dst[lane + 64u] = __float2half_rn(__fmul_rn(z.z, inv_o));
        dst[lane + 96u] = __float2half_rn(__fmul_rn(z.w, inv_o));
    }
}

// 3. Down Projection Tensor-Core Pass (`tfq5_moe_down_b` & split-K `tfq5_moe_down_part_b` + `tfq5_moe_down_epilogue_b`)
template <int RATE_X2>
__device__ __forceinline__ void tfq5_down_body_range(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const __half* __restrict__ act_rot,
        const float* __restrict__ act_sc,
        GbTfq5Sm& sm,
        float (&acc)[8],
        int p0, int cnt, int moe_ni, int br, int nbc, int bc0, int bc1) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;

    for (int m = (int)warp; m < 16; m += 8) {
        if (m >= cnt) {
            if (lane == 0u) { sm.sc[0][m] = 0.0f; sm.sc[1][m] = 0.0f; }
            reinterpret_cast<uint2*>(sm.buf.a[0] + m * 136)[lane] = make_uint2(0u, 0u);
            reinterpret_cast<uint2*>(sm.buf.a[1] + m * 136)[lane] = make_uint2(0u, 0u);
        }
    }

    const uint32_t* W_rb = W_e + (size_t)br * nbc * (64ull * TW);
    GbTfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);
    Tfq5HalfReg<RATE_X2> hreg;
    if (bc0 < bc1) {
        tfq5_load_half_reg<RATE_X2>(W_rb + (size_t)bc0 * (64ull * TW), tid, hreg);
    }

    for (int bc = bc0; bc < bc1; ++bc) {
        const int stg = (bc - bc0) & 1;
        __half* sm_a = sm.buf.a[stg];
        float*  sm_sc = sm.sc[stg];
        for (int m = (int)warp; m < cnt; m += 8) {
            const size_t pair_idx = (size_t)(p0 + m);
            if (lane == 0u) sm_sc[m] = act_sc[pair_idx * (size_t)nbc + (size_t)bc];
            const uint2* s2p = reinterpret_cast<const uint2*>(act_rot + pair_idx * (size_t)moe_ni + bc * 128);
            reinterpret_cast<uint2*>(sm_a + m * 136)[lane] = s2p[lane];
        }
        tfq5_store_half_smem<RATE_X2>(sm.w[0], tid, hreg);
        __syncthreads();

        const uint32_t* W_blk = W_rb + (size_t)bc * (64ull * TW);
        const uint32_t* W_nxt = (bc + 1 < bc1) ? (W_blk + (64ull * TW)) : nullptr;
        tfq5_load_half_reg<RATE_X2>(W_blk + (size_t)(32u * TW), tid, hreg);

        const float s_lo = sm_sc[r_lo];
        const float s_hi = sm_sc[r_hi];
        float blk_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        tfq5_mma_half_fp16_smem<RATE_X2>(blk_acc, sm.w[0], sm.lut, sm_a, 0u, warp, lane, lm);

        tfq5_store_half_smem<RATE_X2>(sm.w[1], tid, hreg);
        __syncthreads();
        if (W_nxt != nullptr) {
            tfq5_load_half_reg<RATE_X2>(W_nxt, tid, hreg);
        }
        tfq5_mma_half_fp16_smem<RATE_X2>(blk_acc, sm.w[1], sm.lut, sm_a, 64u, warp, lane, lm);

        const uint16_t sc_raw = __ldg(&sc_e[br * nbc + bc]);
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
        const float fl = __fmul_rn(fsc, s_lo);
        const float fh = __fmul_rn(fsc, s_hi);
        acc[0] = __fmaf_rn(blk_acc[0], fl, acc[0]);
        acc[1] = __fmaf_rn(blk_acc[1], fl, acc[1]);
        acc[2] = __fmaf_rn(blk_acc[2], fh, acc[2]);
        acc[3] = __fmaf_rn(blk_acc[3], fh, acc[3]);
        acc[4] = __fmaf_rn(blk_acc[4], fl, acc[4]);
        acc[5] = __fmaf_rn(blk_acc[5], fl, acc[5]);
        acc[6] = __fmaf_rn(blk_acc[6], fh, acc[6]);
        acc[7] = __fmaf_rn(blk_acc[7], fh, acc[7]);
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void tfq5_moe_down_b(
        const uint32_t* __restrict__ dn_w,
        const uint16_t* __restrict__ dn_sc,
        const uint16_t* __restrict__ dn_sv,
        const uint16_t* __restrict__ lut_fp16,
        const __half* __restrict__ act_rot,
        const float* __restrict__ act_sc,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        float* __restrict__ moe_yf,
        const unsigned long long* __restrict__ dn_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ dn_rx2) {
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int br = (int)blockIdx.y;
    const int nbr = hidden >> 7;
    if (br >= nbr) return;

    __shared__ GbTfq5Sm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut[i] = __ldg(&lut_fp16[i]);

    const int e = tile_e[tid_tile];
    const int p0 = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    const int nbc = moe_ni >> 7;

    const uint32_t* W_e = dn_w + (size_t)dn_word_offs[e];
    const uint16_t* sc_e = dn_sc + (size_t)e * nbr * nbc;
    const uint16_t* sv_e = dn_sv + (size_t)e * hidden + br * 128;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&dn_rx2[e]), tfq5_down_body_range<R__>(
        W_e, sc_e, act_rot, act_sc, sm, acc, p0, cnt, moe_ni, br, nbc, 0, nbc));
    __syncthreads();

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1);
    const uint32_t c_hi = c_lo + 8u;
    if ((int)r_lo < cnt) {
        float* p = sm.buf.out + r_lo * 128u;
        p[c_lo + 0u] = acc[0]; p[c_lo + 1u] = acc[1];
        p[c_hi + 0u] = acc[4]; p[c_hi + 1u] = acc[5];
    }
    if ((int)r_hi < cnt) {
        float* p = sm.buf.out + r_hi * 128u;
        p[c_lo + 0u] = acc[2]; p[c_lo + 1u] = acc[3];
        p[c_hi + 0u] = acc[6]; p[c_hi + 1u] = acc[7];
    }
    __syncthreads();

    const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane +  0u]));
    const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 32u]));
    const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 64u]));
    const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 96u]));

    const int off128 = br * 128;
    for (int m = (int)warp; m < cnt; m += 8) {
        const float* ys = sm.buf.out + m * 128;
        float4 y = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq5_fwht128_warp(y);
        float* dst = moe_yf + (size_t)(p0 + m) * (size_t)hidden + off128;
        dst[lane +  0u] = __fmul_rn(y.x, sv0);
        dst[lane + 32u] = __fmul_rn(y.y, sv1);
        dst[lane + 64u] = __fmul_rn(y.z, sv2);
        dst[lane + 96u] = __fmul_rn(y.w, sv3);
    }
}

// 1A: Split-K Down Projection Partials (`tfq5_moe_down_part_b`) + Fixed-Order FWHT Epilogue
// (`tfq5_moe_down_epilogue_b`). Saturates 84..188-SM discrete Blackwell GPUs when `max_tiles * nbr_h`
// underfills resident slots; fixed `sk_dn` across verify widths -> 0.0000000 batch invariant.
extern "C" __global__ __launch_bounds__(256, 3) void tfq5_moe_down_part_b(
        const uint32_t* __restrict__ dn_w,
        const uint16_t* __restrict__ dn_sc,
        const uint16_t* __restrict__ lut_fp16,
        const __half* __restrict__ act_rot,
        const float* __restrict__ act_sc,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        float* __restrict__ dn_part,
        const unsigned long long* __restrict__ dn_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ dn_rx2,
        int sk_dn) {
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int br = (int)blockIdx.y;
    const int nbr = hidden >> 7;
    if (br >= nbr) return;
    const int sk = (int)blockIdx.z;
    if (sk >= sk_dn) return;

    __shared__ GbTfq5Sm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut[i] = __ldg(&lut_fp16[i]);

    const int e = tile_e[tid_tile];
    const int p0 = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    const int nbc = moe_ni >> 7;
    const int bc0 = (sk * nbc) / sk_dn;
    const int bc1 = ((sk + 1) * nbc) / sk_dn;

    const uint32_t* W_e = dn_w + (size_t)dn_word_offs[e];
    const uint16_t* sc_e = dn_sc + (size_t)e * nbr * nbc;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&dn_rx2[e]), tfq5_down_body_range<R__>(
        W_e, sc_e, act_rot, act_sc, sm, acc, p0, cnt, moe_ni, br, nbc, bc0, bc1));
    __syncthreads();

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1);
    const uint32_t c_hi = c_lo + 8u;
    if ((int)r_lo < cnt) {
        float* p = sm.buf.out + r_lo * 128u;
        p[c_lo + 0u] = acc[0]; p[c_lo + 1u] = acc[1];
        p[c_hi + 0u] = acc[4]; p[c_hi + 1u] = acc[5];
    }
    if ((int)r_hi < cnt) {
        float* p = sm.buf.out + r_hi * 128u;
        p[c_lo + 0u] = acc[2]; p[c_lo + 1u] = acc[3];
        p[c_hi + 0u] = acc[6]; p[c_hi + 1u] = acc[7];
    }
    __syncthreads();

    const int off128 = br * 128;
    for (int m = (int)warp; m < cnt; m += 8) {
        const float* ys = sm.buf.out + m * 128;
        float* dst = dn_part + ((size_t)(p0 + m) * (size_t)sk_dn + (size_t)sk) * (size_t)hidden + off128;
        dst[lane +  0u] = ys[lane +  0u];
        dst[lane + 32u] = ys[lane + 32u];
        dst[lane + 64u] = ys[lane + 64u];
        dst[lane + 96u] = ys[lane + 96u];
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void tfq5_moe_down_epilogue_b(
        const float* __restrict__ dn_part,
        const uint16_t* __restrict__ dn_sv,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        float* __restrict__ moe_yf,
        int hidden, int sk_dn) {
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int br = (int)blockIdx.y;
    const int nbr = hidden >> 7;
    if (br >= nbr) return;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const int e = tile_e[tid_tile];
    const int p0 = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    const int off128 = br * 128;

    const uint16_t* sv_e = dn_sv + (size_t)e * hidden + off128;
    const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane +  0u]));
    const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 32u]));
    const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 64u]));
    const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 96u]));

    for (int m = (int)warp; m < cnt; m += 4) {
        const size_t pair_idx = (size_t)(p0 + m);
        float y0 = 0.f, y1 = 0.f, y2 = 0.f, y3 = 0.f;
        const float* base = dn_part + pair_idx * (size_t)sk_dn * (size_t)hidden + off128;
        for (int s = 0; s < sk_dn; ++s) {
            const float* ps = base + (size_t)s * (size_t)hidden;
            y0 += ps[lane +  0u];
            y1 += ps[lane + 32u];
            y2 += ps[lane + 64u];
            y3 += ps[lane + 96u];
        }
        float4 y = make_float4(y0, y1, y2, y3);
        tfq5_fwht128_warp(y);
        float* dst = moe_yf + pair_idx * (size_t)hidden + off128;
        dst[lane +  0u] = __fmul_rn(y.x, sv0);
        dst[lane + 32u] = __fmul_rn(y.y, sv1);
        dst[lane + 64u] = __fmul_rn(y.z, sv2);
        dst[lane + 96u] = __fmul_rn(y.w, sv3);
    }
}

// =============================================================================
// Wave 10 (ST-MOE-006): Pre-Rotated FP16 Gate+Up (`tfq5_moe_prep_gu_fp16_b` +
// `tfq5_moe_gu_part_pre_b` with direct `float2` register stores) & Multi-`br`
// `act_rot`-Cached Down (`tfq5_moe_down_m_b`, 0-ULP bit-identical to legacy!).
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void tfq5_moe_prep_gu_fp16_b(
        const __nv_bfloat16* __restrict__ x_bf16,
        const uint16_t* __restrict__ gt_su,
        const uint16_t* __restrict__ up_su,
        const int* __restrict__ sorted_tok,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        __half* __restrict__ gt_rot,
        float* __restrict__ gt_sc_out,
        __half* __restrict__ up_rot,
        float* __restrict__ up_sc_out,
        int hidden) {
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int bc = (int)blockIdx.y;
    const int nbc = hidden >> 7;
    if (bc >= nbc) return;

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;

    const uint16_t* gsu = gt_su + (size_t)e * hidden + bc * 128;
    const uint16_t* usu = up_su + (size_t)e * hidden + bc * 128;
    const uint16_t rg0 = __ldg(&gsu[lane +  0u]), rg1 = __ldg(&gsu[lane + 32u]);
    const uint16_t rg2 = __ldg(&gsu[lane + 64u]), rg3 = __ldg(&gsu[lane + 96u]);
    const float g0 = __half2float(*reinterpret_cast<const __half*>(&rg0));
    const float g1 = __half2float(*reinterpret_cast<const __half*>(&rg1));
    const float g2 = __half2float(*reinterpret_cast<const __half*>(&rg2));
    const float g3 = __half2float(*reinterpret_cast<const __half*>(&rg3));

    const uint16_t ru0 = __ldg(&usu[lane +  0u]), ru1 = __ldg(&usu[lane + 32u]);
    const uint16_t ru2 = __ldg(&usu[lane + 64u]), ru3 = __ldg(&usu[lane + 96u]);
    const float u0 = __half2float(*reinterpret_cast<const __half*>(&ru0));
    const float u1 = __half2float(*reinterpret_cast<const __half*>(&ru1));
    const float u2 = __half2float(*reinterpret_cast<const __half*>(&ru2));
    const float u3 = __half2float(*reinterpret_cast<const __half*>(&ru3));

    for (int m = (int)warp; m < cnt; m += 8) {
        const size_t pair_idx = (size_t)(p0 + m);
        const int tok = sorted_tok[pair_idx];
        const __nv_bfloat16* xr = x_bf16 + (size_t)tok * hidden + bc * 128;
        const float x0 = __bfloat162float(__ldg(&xr[lane +  0u]));
        const float x1 = __bfloat162float(__ldg(&xr[lane + 32u]));
        const float x2 = __bfloat162float(__ldg(&xr[lane + 64u]));
        const float x3 = __bfloat162float(__ldg(&xr[lane + 96u]));

        {
            float4 v;
            v.x = __fmul_rn(x0, g0); v.y = __fmul_rn(x1, g1);
            v.z = __fmul_rn(x2, g2); v.w = __fmul_rn(x3, g3);
            tfq5_fwht128_warp(v);
            float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            am = tfq5_warp_max(am);
            const float sc_a  = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 32768.0f) : 1.0f;
            const float inv_a = (am > 1e-30f) ? __fdiv_rn(32768.0f, am) : 0.0f;
            if (lane == 0u) gt_sc_out[pair_idx * (size_t)nbc + (size_t)bc] = sc_a;
            __half* dst = gt_rot + pair_idx * (size_t)hidden + bc * 128;
            dst[lane +  0u] = __float2half_rn(__fmul_rn(v.x, inv_a));
            dst[lane + 32u] = __float2half_rn(__fmul_rn(v.y, inv_a));
            dst[lane + 64u] = __float2half_rn(__fmul_rn(v.z, inv_a));
            dst[lane + 96u] = __float2half_rn(__fmul_rn(v.w, inv_a));
        }
        {
            float4 v;
            v.x = __fmul_rn(x0, u0); v.y = __fmul_rn(x1, u1);
            v.z = __fmul_rn(x2, u2); v.w = __fmul_rn(x3, u3);
            tfq5_fwht128_warp(v);
            float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            am = tfq5_warp_max(am);
            const float sc_a  = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 32768.0f) : 1.0f;
            const float inv_a = (am > 1e-30f) ? __fdiv_rn(32768.0f, am) : 0.0f;
            if (lane == 0u) up_sc_out[pair_idx * (size_t)nbc + (size_t)bc] = sc_a;
            __half* dst = up_rot + pair_idx * (size_t)hidden + bc * 128;
            dst[lane +  0u] = __float2half_rn(__fmul_rn(v.x, inv_a));
            dst[lane + 32u] = __float2half_rn(__fmul_rn(v.y, inv_a));
            dst[lane + 64u] = __float2half_rn(__fmul_rn(v.z, inv_a));
            dst[lane + 96u] = __float2half_rn(__fmul_rn(v.w, inv_a));
        }
    }
}

struct alignas(16) GbTfq5PreSm {
    uint16_t    lut[2048];
    float       sc[2][16];
    __half      a[2][16 * 136];
    alignas(16) uint32_t w[2][32 * 40];
};

template <int RATE_X2>
__device__ __forceinline__ void tfq5_gu_part_pre_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const __half* __restrict__ act_rot,
        const float* __restrict__ act_sc,
        GbTfq5PreSm& sm,
        float (&acc)[8],
        int p0, int cnt, int hidden, int br, int nbc, int bc0, int bc1) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;

    for (int m = (int)warp; m < 16; m += 8) {
        if (m >= cnt) {
            if (lane == 0u) { sm.sc[0][m] = 0.0f; sm.sc[1][m] = 0.0f; }
            reinterpret_cast<uint2*>(sm.a[0] + m * 136)[lane] = make_uint2(0u, 0u);
            reinterpret_cast<uint2*>(sm.a[1] + m * 136)[lane] = make_uint2(0u, 0u);
        }
    }

    const uint32_t* W_rb = W_e + (size_t)br * nbc * (64ull * TW);
    GbTfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);
    Tfq5HalfReg<RATE_X2> hreg;
    if (bc0 < bc1) {
        tfq5_load_half_reg<RATE_X2>(W_rb + (size_t)bc0 * (64ull * TW), tid, hreg);
    }

    for (int bc = bc0; bc < bc1; ++bc) {
        const int stg = (bc - bc0) & 1;
        __half* sm_a = sm.a[stg];
        float*  sm_sc = sm.sc[stg];

        for (int m = (int)warp; m < cnt; m += 8) {
            const size_t pair_idx = (size_t)(p0 + m);
            if (lane == 0u) sm_sc[m] = act_sc[pair_idx * (size_t)nbc + (size_t)bc];
            const uint2* s2p = reinterpret_cast<const uint2*>(act_rot + pair_idx * (size_t)hidden + bc * 128);
            reinterpret_cast<uint2*>(sm_a + m * 136)[lane] = s2p[lane];
        }
        tfq5_store_half_smem<RATE_X2>(sm.w[0], tid, hreg);
        __syncthreads();

        const uint32_t* W_blk = W_rb + (size_t)bc * (64ull * TW);
        const uint32_t* W_nxt = (bc + 1 < bc1) ? (W_blk + (64ull * TW)) : nullptr;
        tfq5_load_half_reg<RATE_X2>(W_blk + (size_t)(32u * TW), tid, hreg);

        const float s_lo = sm_sc[r_lo];
        const float s_hi = sm_sc[r_hi];
        float blk_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        tfq5_mma_half_fp16_smem<RATE_X2>(blk_acc, sm.w[0], sm.lut, sm_a, 0u, warp, lane, lm);

        tfq5_store_half_smem<RATE_X2>(sm.w[1], tid, hreg);
        __syncthreads();
        if (W_nxt != nullptr) {
            tfq5_load_half_reg<RATE_X2>(W_nxt, tid, hreg);
        }
        tfq5_mma_half_fp16_smem<RATE_X2>(blk_acc, sm.w[1], sm.lut, sm_a, 64u, warp, lane, lm);

        const uint16_t sc_raw = __ldg(&sc_e[br * nbc + bc]);
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
        const float fl = __fmul_rn(fsc, s_lo);
        const float fh = __fmul_rn(fsc, s_hi);
        acc[0] = __fmaf_rn(blk_acc[0], fl, acc[0]);
        acc[1] = __fmaf_rn(blk_acc[1], fl, acc[1]);
        acc[2] = __fmaf_rn(blk_acc[2], fh, acc[2]);
        acc[3] = __fmaf_rn(blk_acc[3], fh, acc[3]);
        acc[4] = __fmaf_rn(blk_acc[4], fl, acc[4]);
        acc[5] = __fmaf_rn(blk_acc[5], fl, acc[5]);
        acc[6] = __fmaf_rn(blk_acc[6], fh, acc[6]);
        acc[7] = __fmaf_rn(blk_acc[7], fh, acc[7]);
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void tfq5_moe_gu_part_pre_b(
        const uint32_t* __restrict__ gt_w,
        const uint16_t* __restrict__ gt_sc,
        const uint32_t* __restrict__ up_w,
        const uint16_t* __restrict__ up_sc,
        const uint16_t* __restrict__ lut_fp16,
        const __half* __restrict__ gt_rot,
        const float* __restrict__ gt_asc,
        const __half* __restrict__ up_rot,
        const float* __restrict__ up_asc,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        float* __restrict__ gu_part,
        const unsigned long long* __restrict__ gt_word_offs,
        const unsigned long long* __restrict__ up_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ gt_rx2,
        const uint8_t* __restrict__ up_rx2,
        int sk_n) {
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;

    __shared__ GbTfq5PreSm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut[i] = __ldg(&lut_fp16[i]);

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    const int nbr = moe_ni >> 7;
    const int nbc = hidden >> 7;
    const int gu  = (int)blockIdx.y / nbr;
    const int br  = (int)blockIdx.y % nbr;
    const int sk  = (int)blockIdx.z;
    if (gu >= 2 || sk >= sk_n) return;

    const int bc0 = (sk * nbc) / sk_n;
    const int bc1 = ((sk + 1) * nbc) / sk_n;

    const uint32_t* W_e = (gu == 0)
        ? (gt_w + (size_t)gt_word_offs[e])
        : (up_w + (size_t)up_word_offs[e]);
    const uint16_t* sc_e = (gu == 0)
        ? (gt_sc + (size_t)e * nbr * nbc)
        : (up_sc + (size_t)e * nbr * nbc);
    const __half* act_rot = (gu == 0) ? gt_rot : up_rot;
    const float*  act_sc  = (gu == 0) ? gt_asc : up_asc;
    const uint32_t rx2 = (uint32_t)((gu == 0) ? __ldg(&gt_rx2[e]) : __ldg(&up_rx2[e]));

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    GB_TFQ5_SWITCH_RATE(rx2, tfq5_gu_part_pre_body<R__>(
        W_e, sc_e, act_rot, act_sc, sm, acc, p0, cnt, hidden, br, nbc, bc0, bc1));

    // Direct register float2 stores — zero SMEM bounce, zero epilogue barriers!
    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1);
    const uint32_t c_hi = c_lo + 8u;
    const int off128 = br * 128;
    if ((int)r_lo < cnt) {
        float* dst = gu_part + (((size_t)(p0 + (int)r_lo) * 2 + (size_t)gu) * (size_t)sk_n + (size_t)sk) * (size_t)moe_ni + off128;
        *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[0], acc[1]);
        *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[4], acc[5]);
    }
    if ((int)r_hi < cnt) {
        float* dst = gu_part + (((size_t)(p0 + (int)r_hi) * 2 + (size_t)gu) * (size_t)sk_n + (size_t)sk) * (size_t)moe_ni + off128;
        *reinterpret_cast<float2*>(&dst[c_lo]) = make_float2(acc[2], acc[3]);
        *reinterpret_cast<float2*>(&dst[c_hi]) = make_float2(acc[6], acc[7]);
    }
}

// Union `w[2][32 * 40]` (`10,240 B`: fits ALL rates `RATE_X2 in {3..10}` with unified LDG128.cs
// register-prefetched 2-buf half-block staging!) with `out[16 * 128]` (`8,192 B`) ->
// total `32,000 B` (31.25 KiB -> full 3 CTAs/SM in 100 KiB SMEM!).
union GbTfq5DownMWork {
    alignas(16) uint32_t w[2][32 * 40];
    float                out[16 * 128];
};

struct alignas(16) GbTfq5DownMSm {
    uint16_t        lut[2048];
    float           sc[4][16];
    __half          a[4][16 * 136];
    GbTfq5DownMWork work;
};

template <int RATE_X2>
__device__ __forceinline__ void tfq5_down_m_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint16_t* __restrict__ sv_e_base,
        GbTfq5DownMSm& sm,
        float* __restrict__ moe_yf,
        int p0, int cnt, int hidden, int br0, int br_end, int nbc) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    constexpr uint32_t HALF_W = 32u * TW;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1);
    const uint32_t c_hi = c_lo + 8u;

    GbTfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);

    for (int br = br0; br < br_end; ++br) {
        const uint32_t* W_rb = W_e + (size_t)br * nbc * (64ull * TW);
        Tfq5HalfReg<RATE_X2> hreg;
        if (nbc > 0) {
            // Prefetch first half-block into registers BEFORE waiting on previous `br`'s `sm.work.out` reads!
            tfq5_load_half_reg<RATE_X2>(W_rb, tid, hreg);
        }
        if (br > br0) __syncthreads();
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        // All `nbc <= 4` blocks of `act_rot` are already SMEM-cached: 0 reloads!
        for (int bc = 0; bc < nbc; ++bc) {
            const float s_lo = sm.sc[bc][r_lo];
            const float s_hi = sm.sc[bc][r_hi];
            float blk_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const uint32_t* W_blk = W_rb + (size_t)bc * (64ull * TW);
            const uint32_t* W_nxt = (bc + 1 < nbc) ? (W_blk + (64ull * TW)) : nullptr;

            tfq5_store_half_smem<RATE_X2>(sm.work.w[0], tid, hreg);
            __syncthreads();
            tfq5_load_half_reg<RATE_X2>(W_blk + HALF_W, tid, hreg);
            tfq5_mma_half_fp16_smem<RATE_X2>(blk_acc, sm.work.w[0], sm.lut, sm.a[bc], 0u, warp, lane, lm);

            tfq5_store_half_smem<RATE_X2>(sm.work.w[1], tid, hreg);
            __syncthreads();
            if (W_nxt != nullptr) {
                tfq5_load_half_reg<RATE_X2>(W_nxt, tid, hreg);
            }
            tfq5_mma_half_fp16_smem<RATE_X2>(blk_acc, sm.work.w[1], sm.lut, sm.a[bc], 64u, warp, lane, lm);

            const uint16_t sc_raw = __ldg(&sc_e[br * nbc + bc]);
            const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
            const float fl = __fmul_rn(fsc, s_lo);
            const float fh = __fmul_rn(fsc, s_hi);
            acc[0] = __fmaf_rn(blk_acc[0], fl, acc[0]);
            acc[1] = __fmaf_rn(blk_acc[1], fl, acc[1]);
            acc[2] = __fmaf_rn(blk_acc[2], fh, acc[2]);
            acc[3] = __fmaf_rn(blk_acc[3], fh, acc[3]);
            acc[4] = __fmaf_rn(blk_acc[4], fl, acc[4]);
            acc[5] = __fmaf_rn(blk_acc[5], fl, acc[5]);
            acc[6] = __fmaf_rn(blk_acc[6], fh, acc[6]);
            acc[7] = __fmaf_rn(blk_acc[7], fh, acc[7]);
        }
        __syncthreads();

        if ((int)r_lo < cnt) {
            float* p = sm.work.out + r_lo * 128u;
            p[c_lo + 0u] = acc[0]; p[c_lo + 1u] = acc[1];
            p[c_hi + 0u] = acc[4]; p[c_hi + 1u] = acc[5];
        }
        if ((int)r_hi < cnt) {
            float* p = sm.work.out + r_hi * 128u;
            p[c_lo + 0u] = acc[2]; p[c_lo + 1u] = acc[3];
            p[c_hi + 0u] = acc[6]; p[c_hi + 1u] = acc[7];
        }
        __syncthreads();

        const int off128 = br * 128;
        const uint16_t* sv_e = sv_e_base + off128;
        const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane +  0u]));
        const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 32u]));
        const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 64u]));
        const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 96u]));

        for (int m = (int)warp; m < cnt; m += 8) {
            const float* ys = sm.work.out + m * 128;
            float4 y = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq5_fwht128_warp(y);
            float* dst = moe_yf + (size_t)(p0 + m) * (size_t)hidden + off128;
            dst[lane +  0u] = __fmul_rn(y.x, sv0);
            dst[lane + 32u] = __fmul_rn(y.y, sv1);
            dst[lane + 64u] = __fmul_rn(y.z, sv2);
            dst[lane + 96u] = __fmul_rn(y.w, sv3);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void tfq5_moe_down_m_b(
        const uint32_t* __restrict__ dn_w,
        const uint16_t* __restrict__ dn_sc,
        const uint16_t* __restrict__ dn_sv,
        const uint16_t* __restrict__ lut_fp16,
        const __half* __restrict__ act_rot,
        const float* __restrict__ act_sc,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        float* __restrict__ moe_yf,
        const unsigned long long* __restrict__ dn_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ dn_rx2,
        int br_step) {
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int nbr = hidden >> 7;
    const int br0 = (int)blockIdx.y * br_step;
    if (br0 >= nbr) return;
    const int br_end = (br0 + br_step < nbr) ? (br0 + br_step) : nbr;

    __shared__ GbTfq5DownMSm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut[i] = __ldg(&lut_fp16[i]);

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    const int nbc = moe_ni >> 7;

    // Cache ALL `nbc <= 4` blocks of `act_rot` + `act_sc` in SMEM ONCE across `br_step` tiles!
    for (int bc = 0; bc < nbc; ++bc) {
        for (int m = (int)warp; m < 16; m += 8) {
            if (m < cnt) {
                const size_t pair_idx = (size_t)(p0 + m);
                if (lane == 0u) sm.sc[bc][m] = act_sc[pair_idx * (size_t)nbc + (size_t)bc];
                const uint2* s2 = reinterpret_cast<const uint2*>(act_rot + pair_idx * (size_t)moe_ni + bc * 128);
                reinterpret_cast<uint2*>(sm.a[bc] + m * 136)[lane] = s2[lane];
            } else {
                if (lane == 0u) sm.sc[bc][m] = 0.0f;
                reinterpret_cast<uint2*>(sm.a[bc] + m * 136)[lane] = make_uint2(0u, 0u);
            }
        }
    }
    __syncthreads();

    const uint32_t* W_e = dn_w + (size_t)dn_word_offs[e];
    const uint16_t* sc_e = dn_sc + (size_t)e * nbr * nbc;
    const uint16_t* sv_e_base = dn_sv + (size_t)e * hidden;

    GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&dn_rx2[e]), tfq5_down_m_body<R__>(
        W_e, sc_e, sv_e_base, sm, moe_yf, p0, cnt, hidden, br0, br_end, nbc));
}

// 4. Deterministic Weighted Combine -> BF16 `[D, M]` (`tfq5_moe_combine_bf16_b`)
//    Sums `k = 0..K-1` in fixed ascending slot order (0.000000e0 batch-invariant!).
//    Grid: `(ceil(D / 256), M, 1)`, Block: `256`.
extern "C" __global__ __launch_bounds__(256) void tfq5_moe_combine_bf16_b(
        const float* __restrict__ Yf,             // [M * K, D]
        const int* __restrict__ pair_pos,         // [M * K]
        const float* __restrict__ topk_w,         // [M, K]
        __nv_bfloat16* __restrict__ out_bf16,     // [D, M] (token m at m*D + d)
        int M, int D, int K) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int m = blockIdx.y;
    if (d >= D || m >= M) return;

    float sum = 0.0f;
    const size_t base = (size_t)m * K;
    for (int k = 0; k < K; ++k) {
        const int p = pair_pos[base + k];
        if (p >= 0) {
            sum = __fmaf_rn(topk_w[base + k], Yf[(size_t)p * D + d], sum);
        }
    }
    out_bf16[(size_t)m * D + d] = f2b(sum);
}

// =============================================================================
// 5. Phase Q2: Wide Prefill (`BM = 64` Rows/Tile) — Blackwell FP8 E4M3 TC
//    Ports Ergo's `m16n8k32.row.col.f32.e4m3.e4m3.f32` wide prefill (4x fewer
//    expert weight DRAM reads at CHUNK_M=4096 + 2x SM121a Tensor Core throughput,
//    0 .local spills). Used ONLY for `batch > MAX_VERIFY`; decode/verify keep
//    the exact FP16 `BM = 16` path (`0.000000e0` batch invariance).
// =============================================================================

template <int RATE_X2>
__device__ __forceinline__ void tfq5_decode_lane_states(
        const uint32_t* __restrict__ w, uint32_t lane, uint32_t (&st)[8]) {
    constexpr uint32_t KE = static_cast<uint32_t>(RATE_X2) >> 1;
    constexpr uint32_t KO = (static_cast<uint32_t>(RATE_X2) + 1u) >> 1;
    constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t b0 = 16u + 4u * lane * static_cast<uint32_t>(RATE_X2) + KE;
    const uint32_t widx = b0 >> 5;
    const uint32_t off  = b0 & 31u;
    const uint32_t t0 = (widx == 0u) ? 0x00005A5Au : ((widx <= NW) ? tfq5_ldw1_l1(&w[widx - 1u]) : 0u);
    const uint32_t t1 = ((widx + 1u) <= NW) ? tfq5_ldw1_l1(&w[widx]) : 0u;
    const uint32_t t2 = ((widx + 2u) <= NW) ? tfq5_ldw1_l1(&w[widx + 1u]) : 0u;
    const uint32_t hi32 = __funnelshift_l(t1, t0, off);
    const uint32_t lo32 = __funnelshift_l(t2, t1, off);
    const uint64_t bits = (static_cast<uint64_t>(hi32) << 32) | static_cast<uint64_t>(lo32);
    #pragma unroll
    for (uint32_t pair = 0u; pair < 4u; ++pair) {
        st[2u * pair + 0u] = static_cast<uint32_t>((bits >> (48u - pair * static_cast<uint32_t>(RATE_X2))) & 0xFFFFull);
        st[2u * pair + 1u] = static_cast<uint32_t>((bits >> (48u - pair * static_cast<uint32_t>(RATE_X2) - KO)) & 0xFFFFull);
    }
}

template <int RATE_X2>
__device__ __forceinline__ void tfq5_decode_b_e4m3_pair(
        const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1,
        const uint8_t* __restrict__ sm_lut8, uint32_t lane,
        uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
    uint32_t st0[8], st1[8];
    tfq5_decode_lane_states<RATE_X2>(w0, lane, st0);
    tfq5_decode_lane_states<RATE_X2>(w1, lane, st1);
    b0_lo =  static_cast<uint32_t>(sm_lut8[(st0[0] * 0x61C88647u) >> 21])
          | (static_cast<uint32_t>(sm_lut8[(st0[1] * 0x61C88647u) >> 21]) << 8)
          | (static_cast<uint32_t>(sm_lut8[(st0[2] * 0x61C88647u) >> 21]) << 16)
          | (static_cast<uint32_t>(sm_lut8[(st0[3] * 0x61C88647u) >> 21]) << 24);
    b0_hi =  static_cast<uint32_t>(sm_lut8[(st0[4] * 0x61C88647u) >> 21])
          | (static_cast<uint32_t>(sm_lut8[(st0[5] * 0x61C88647u) >> 21]) << 8)
          | (static_cast<uint32_t>(sm_lut8[(st0[6] * 0x61C88647u) >> 21]) << 16)
          | (static_cast<uint32_t>(sm_lut8[(st0[7] * 0x61C88647u) >> 21]) << 24);
    b1_lo =  static_cast<uint32_t>(sm_lut8[(st1[0] * 0x61C88647u) >> 21])
          | (static_cast<uint32_t>(sm_lut8[(st1[1] * 0x61C88647u) >> 21]) << 8)
          | (static_cast<uint32_t>(sm_lut8[(st1[2] * 0x61C88647u) >> 21]) << 16)
          | (static_cast<uint32_t>(sm_lut8[(st1[3] * 0x61C88647u) >> 21]) << 24);
    b1_hi =  static_cast<uint32_t>(sm_lut8[(st1[4] * 0x61C88647u) >> 21])
          | (static_cast<uint32_t>(sm_lut8[(st1[5] * 0x61C88647u) >> 21]) << 8)
          | (static_cast<uint32_t>(sm_lut8[(st1[6] * 0x61C88647u) >> 21]) << 16)
          | (static_cast<uint32_t>(sm_lut8[(st1[7] * 0x61C88647u) >> 21]) << 24);
}

union GbTfq5WideFp8SmBuf {
    uint32_t a[64 * 36];
    float    out[32 * 128];
};

struct alignas(16) GbTfq5WideFp8Sm {
    uint8_t  lut8[2048];
    __half   su[128];
    float    x_scale[64];
    float    row[8 * 128];
    GbTfq5WideFp8SmBuf buf;
};

// 5a. BM=64 Grouped-Tile Builder for Wide Prefill (`tfq5_moe_build_tiles_bm64_b`)
extern "C" __global__ __launch_bounds__(256) void tfq5_moe_build_tiles_bm64_b(
        const int* __restrict__ topk_idx,
        int* __restrict__ sorted_tok,
        int* __restrict__ pair_pos,
        int* __restrict__ tile_e,
        int* __restrict__ tile_off,
        int* __restrict__ tile_cnt,
        int* __restrict__ total_tiles,
        int M, int K, int e0, int e1) {
    const int tid = threadIdx.x;
    const int E_local = e1 - e0;
    const int total_pairs = M * K;

    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    __shared__ int s_cur[512];
    __shared__ int s_tbase[512];

    for (int le = tid; le < E_local; le += 256) s_cnt[le] = 0;
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int ge = topk_idx[p];
        if (ge >= e0 && ge < e1) {
            atomicAdd(&s_cnt[ge - e0], 1);
        } else {
            pair_pos[p] = -1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        int t_off = 0;
        for (int le = 0; le < E_local; ++le) {
            const int c = s_cnt[le];
            s_off[le] = off;
            s_cur[le] = off;
            s_tbase[le] = t_off;
            off += c;
            t_off += (c + 63) >> 6;
        }
        total_tiles[0] = t_off;
    }
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int ge = topk_idx[p];
        if (ge >= e0 && ge < e1) {
            const int dst = atomicAdd(&s_cur[ge - e0], 1);
            sorted_tok[dst] = p / K;
            pair_pos[p] = dst;
        }
    }

    for (int le = tid; le < E_local; le += 256) {
        const int c = s_cnt[le];
        if (c > 0) {
            const int base_p = s_off[le];
            const int base_t = s_tbase[le];
            const int nt = (c + 63) >> 6;
            for (int ti = 0; ti < nt; ++ti) {
                const int sub = ti * 64;
                tile_e[base_t + ti]   = le;
                tile_off[base_t + ti] = base_p + sub;
                tile_cnt[base_t + ti] = min(64, c - sub);
            }
        }
    }
}

// 5b. Wide BM=64 FP8 Gate/Up Pass (`tfq5_moe_gu_wide_fp8_b`, sk_n = 1)
template <int RATE_X2>
__device__ __forceinline__ void tfq5_gu_wide_fp8_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint16_t* __restrict__ su_e,
        const __nv_bfloat16* __restrict__ x_bf16,
        const int* __restrict__ sorted_tok,
        GbTfq5WideFp8Sm& sm,
        float (&acc)[4][8],
        int p0, int nb, int hidden, int br, int nbc) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;
    float* const wrow = sm.row + warp * 128u;
    const uint32_t* W_rb = W_e + (size_t)br * (size_t)nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * (size_t)nbc;

    for (int bc = 0; bc < nbc; ++bc) {
        if (tid < 128u) {
            const uint16_t raw = __ldg(&su_e[bc * 128 + (int)tid]);
            sm.su[tid] = *reinterpret_cast<const __half*>(&raw);
        }
        __syncthreads();

        const float su0 = __half2float(sm.su[lane +  0u]);
        const float su1 = __half2float(sm.su[lane + 32u]);
        const float su2 = __half2float(sm.su[lane + 64u]);
        const float su3 = __half2float(sm.su[lane + 96u]);

        for (int m = (int)warp; m < 64; m += 8) {
            if (m < nb) {
                const int tok = sorted_tok[p0 + m];
                const __nv_bfloat16* xr = x_bf16 + (size_t)tok * hidden + bc * 128;
                float4 v;
                v.x = __fmul_rn(__bfloat162float(xr[lane +  0u]), su0);
                v.y = __fmul_rn(__bfloat162float(xr[lane + 32u]), su1);
                v.z = __fmul_rn(__bfloat162float(xr[lane + 64u]), su2);
                v.w = __fmul_rn(__bfloat162float(xr[lane + 96u]), su3);
                tfq5_fwht128_warp(v);
                float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                am = tfq5_warp_max(am);
                const float x_sc = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
                const float inv_x = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
                if (lane == 0u) sm.x_scale[m] = x_sc;
                wrow[lane +  0u] = __fmul_rn(v.x, inv_x);
                wrow[lane + 32u] = __fmul_rn(v.y, inv_x);
                wrow[lane + 64u] = __fmul_rn(v.z, inv_x);
                wrow[lane + 96u] = __fmul_rn(v.w, inv_x);
                __syncwarp();
                const float* vp = wrow + tc8_l * 16u;
                const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
                    make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
                const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
                    make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
                sm.buf.a[m * 36 + lane] = (uint32_t)lo | ((uint32_t)hi << 16);
            } else {
                if (lane == 0u) sm.x_scale[m] = 0.0f;
                sm.buf.a[m * 36 + lane] = 0u;
            }
        }
        __syncthreads();

        float b0[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;
        }

        const uint64_t blk_w = (uint64_t)bc * (64ull * TW);
        #pragma unroll
        for (uint32_t tc_pair = 0u; tc_pair < 4u; ++tc_pair) {
            const uint32_t tc0 = tc_pair * 2u;
            const uint32_t tc1 = tc0 + 1u;
            const uint32_t* w0 = W_rb + blk_w + (size_t)(8u * tc0 + warp) * TW;
            const uint32_t* w1 = W_rb + blk_w + (size_t)(8u * tc1 + warp) * TW;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            tfq5_decode_b_e4m3_pair<RATE_X2>(w0, w1, sm.lut8, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms) {
                if (ms * 16 < nb) {
                    const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                    const uint32_t ra1 = ra0 + 8u;
                    const uint32_t a0 = sm.buf.a[ra0 * 36u + tc0 * 4u + t];
                    const uint32_t a1 = sm.buf.a[ra1 * 36u + tc0 * 4u + t];
                    const uint32_t a2 = sm.buf.a[ra0 * 36u + tc1 * 4u + t];
                    const uint32_t a3 = sm.buf.a[ra1 * 36u + tc1 * 4u + t];
                    tfq5_mma_mx8_16x16x32(b0[ms], a0, a1, a2, a3, b0_lo, b1_lo, b0_hi, b1_hi);
                }
            }
        }
        const uint16_t sc_raw = __ldg(&sc_row[bc]);
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            const float sl = __fmul_rn(fsc, sm.x_scale[ms * 16 + (int)g]);
            const float sh = __fmul_rn(fsc, sm.x_scale[ms * 16 + (int)g + 8]);
            acc[ms][0] = __fmaf_rn(b0[ms][0], sl, acc[ms][0]);
            acc[ms][1] = __fmaf_rn(b0[ms][1], sl, acc[ms][1]);
            acc[ms][2] = __fmaf_rn(b0[ms][2], sh, acc[ms][2]);
            acc[ms][3] = __fmaf_rn(b0[ms][3], sh, acc[ms][3]);
            acc[ms][4] = __fmaf_rn(b0[ms][4], sl, acc[ms][4]);
            acc[ms][5] = __fmaf_rn(b0[ms][5], sl, acc[ms][5]);
            acc[ms][6] = __fmaf_rn(b0[ms][6], sh, acc[ms][6]);
            acc[ms][7] = __fmaf_rn(b0[ms][7], sh, acc[ms][7]);
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void tfq5_moe_gu_wide_fp8_b(
        const uint32_t* __restrict__ gt_w,
        const uint16_t* __restrict__ gt_sc,
        const uint16_t* __restrict__ gt_su,
        const uint32_t* __restrict__ up_w,
        const uint16_t* __restrict__ up_sc,
        const uint16_t* __restrict__ up_su,
        const uint8_t* __restrict__ lut_e4m3,
        const __nv_bfloat16* __restrict__ x_bf16,
        const int* __restrict__ sorted_tok,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        float* __restrict__ gu_part,
        const unsigned long long* __restrict__ gt_word_offs,
        const unsigned long long* __restrict__ up_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ gt_rx2,
        const uint8_t* __restrict__ up_rx2) {
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;

    __shared__ GbTfq5WideFp8Sm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut_e4m3[i]);
    __syncthreads();

    const int e = tile_e[tid_tile];
    const int p0 = tile_off[tid_tile];
    const int nb = tile_cnt[tid_tile];
    if (nb <= 0) return;

    const int nbr = moe_ni >> 7;
    const int nbc = hidden >> 7;
    const int gu = (int)blockIdx.y / nbr;
    const int br = (int)blockIdx.y % nbr;
    if (gu >= 2) return;

    const uint32_t* W_e = (gu == 0)
        ? (gt_w + (size_t)gt_word_offs[e])
        : (up_w + (size_t)up_word_offs[e]);
    const uint16_t* sc_e = (gu == 0)
        ? (gt_sc + (size_t)e * nbr * nbc)
        : (up_sc + (size_t)e * nbr * nbc);
    const uint16_t* su_e = (gu == 0)
        ? (gt_su + (size_t)e * hidden)
        : (up_su + (size_t)e * hidden);
    const uint32_t rx2 = (uint32_t)((gu == 0) ? __ldg(&gt_rx2[e]) : __ldg(&up_rx2[e]));

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;
    }

    GB_TFQ5_SWITCH_RATE(rx2, tfq5_gu_wide_fp8_body<R__>(
        W_e, sc_e, su_e, x_bf16, sorted_tok, sm, acc, p0, nb, hidden, br, nbc));

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1);
    const uint32_t c_hi = c_lo + 8u;
    const int off128 = br * 128;

    for (int pass = 0; pass < 2; ++pass) {
        const int m_base = pass * 32;
        if (m_base >= nb) break;
        const int pass_rows = min(32, nb - m_base);
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int ms = pass * 2 + sub;
            const int row0 = sub * 16 + (int)r_lo;
            const int row1 = sub * 16 + (int)r_hi;
            if (row0 < pass_rows) {
                float* p = sm.buf.out + row0 * 128;
                p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
            }
            if (row1 < pass_rows) {
                float* p = sm.buf.out + row1 * 128;
                p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
            }
        }
        __syncthreads();
        for (int rp = (int)warp; rp < pass_rows; rp += 8) {
            const float* ys = sm.buf.out + rp * 128;
            float* dst = gu_part + ((size_t)(p0 + m_base + rp) * 2 + (size_t)gu) * (size_t)moe_ni + off128;
            dst[lane +  0u] = ys[lane +  0u];
            dst[lane + 32u] = ys[lane + 32u];
            dst[lane + 64u] = ys[lane + 64u];
            dst[lane + 96u] = ys[lane + 96u];
        }
        __syncthreads();
    }
}

// 5c. Wide Epilogue: Inverse FWHT-128 + BF16 SwiGLU + `dn_su * FWHT-128` -> pre-swizzled E4M3 u32
extern "C" __global__ __launch_bounds__(128) void tfq5_moe_gu_epilogue_fp8_b(
        const float* __restrict__ gu_part,
        const uint16_t* __restrict__ gt_sv,
        const uint16_t* __restrict__ up_sv,
        const uint16_t* __restrict__ dn_su,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        uint32_t* __restrict__ act_rot_u32,
        float* __restrict__ act_sc,
        int moe_ni) {
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int br = (int)blockIdx.y;
    const int nbr = moe_ni >> 7;
    if (br >= nbr) return;

    __shared__ float sm_row[4 * 128];
    const int e = tile_e[tid_tile];
    const int p0 = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;
    const int off128 = br * 128;
    const int stride_u32 = moe_ni >> 2;

    const uint16_t* gsv_e = gt_sv + (size_t)e * moe_ni + off128;
    const uint16_t* usv_e = up_sv + (size_t)e * moe_ni + off128;
    const uint16_t* dsu_e = dn_su + (size_t)e * moe_ni + off128;

    const float gsv0 = __half2float(*reinterpret_cast<const __half*>(&gsv_e[lane +  0u]));
    const float gsv1 = __half2float(*reinterpret_cast<const __half*>(&gsv_e[lane + 32u]));
    const float gsv2 = __half2float(*reinterpret_cast<const __half*>(&gsv_e[lane + 64u]));
    const float gsv3 = __half2float(*reinterpret_cast<const __half*>(&gsv_e[lane + 96u]));

    const float usv0 = __half2float(*reinterpret_cast<const __half*>(&usv_e[lane +  0u]));
    const float usv1 = __half2float(*reinterpret_cast<const __half*>(&usv_e[lane + 32u]));
    const float usv2 = __half2float(*reinterpret_cast<const __half*>(&usv_e[lane + 64u]));
    const float usv3 = __half2float(*reinterpret_cast<const __half*>(&usv_e[lane + 96u]));

    const float dsu0 = __half2float(*reinterpret_cast<const __half*>(&dsu_e[lane +  0u]));
    const float dsu1 = __half2float(*reinterpret_cast<const __half*>(&dsu_e[lane + 32u]));
    const float dsu2 = __half2float(*reinterpret_cast<const __half*>(&dsu_e[lane + 64u]));
    const float dsu3 = __half2float(*reinterpret_cast<const __half*>(&dsu_e[lane + 96u]));

    float* const wrow = sm_row + warp * 128u;
    for (int m = (int)warp; m < cnt; m += 4) {
        const size_t pair_idx = (size_t)(p0 + m);
        const float* pg = gu_part + (pair_idx * 2 + 0) * (size_t)moe_ni + off128;
        const float* pu = gu_part + (pair_idx * 2 + 1) * (size_t)moe_ni + off128;
        float4 g = make_float4(pg[lane + 0u], pg[lane + 32u], pg[lane + 64u], pg[lane + 96u]);
        float4 u = make_float4(pu[lane + 0u], pu[lane + 32u], pu[lane + 64u], pu[lane + 96u]);
        tfq5_fwht128_warp(g);
        tfq5_fwht128_warp(u);

        const float gx0 = __fmul_rn(g.x, gsv0), ux0 = __fmul_rn(u.x, usv0);
        const float gx1 = __fmul_rn(g.y, gsv1), ux1 = __fmul_rn(u.y, usv1);
        const float gx2 = __fmul_rn(g.z, gsv2), ux2 = __fmul_rn(u.z, usv2);
        const float gx3 = __fmul_rn(g.w, gsv3), ux3 = __fmul_rn(u.w, usv3);

        float4 z;
        z.x = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(gx0, ux0))), dsu0);
        z.y = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(gx1, ux1))), dsu1);
        z.z = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(gx2, ux2))), dsu2);
        z.w = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(gx3, ux3))), dsu3);
        tfq5_fwht128_warp(z);

        float am = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
        am = tfq5_warp_max(am);
        const float sc_o = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
        const float inv_o = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
        if (lane == 0u) act_sc[pair_idx * (size_t)nbr + (size_t)br] = sc_o;
        wrow[lane +  0u] = __fmul_rn(z.x, inv_o);
        wrow[lane + 32u] = __fmul_rn(z.y, inv_o);
        wrow[lane + 64u] = __fmul_rn(z.z, inv_o);
        wrow[lane + 96u] = __fmul_rn(z.w, inv_o);
        __syncwarp();
        const float* vp = wrow + tc8_l * 16u;
        const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
            make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
            make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
        uint32_t* dst = act_rot_u32 + pair_idx * (size_t)stride_u32 + (size_t)br * 32u;
        dst[lane] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
}

// 5d. Wide BM=64 FP8 Down Pass (`tfq5_moe_down_wide_fp8_b`)
template <int RATE_X2>
__device__ __forceinline__ void tfq5_down_wide_fp8_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint32_t* __restrict__ act_rot_u32,
        const float* __restrict__ act_sc,
        GbTfq5WideFp8Sm& sm,
        float (&acc)[4][8],
        int p0, int nb, int moe_ni, int br, int nbc) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const int stride_u32 = moe_ni >> 2;
    const uint32_t* W_rb = W_e + (size_t)br * (size_t)nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * (size_t)nbc;

    for (int bc = 0; bc < nbc; ++bc) {
        for (int m = (int)warp; m < 64; m += 8) {
            if (m < nb) {
                const size_t pair_idx = (size_t)(p0 + m);
                if (lane == 0u) sm.x_scale[m] = act_sc[pair_idx * (size_t)nbc + (size_t)bc];
                sm.buf.a[m * 36 + lane] = act_rot_u32[pair_idx * (size_t)stride_u32 + (size_t)bc * 32u + lane];
            } else {
                if (lane == 0u) sm.x_scale[m] = 0.0f;
                sm.buf.a[m * 36 + lane] = 0u;
            }
        }
        __syncthreads();

        float b0[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;
        }

        const uint64_t blk_w = (uint64_t)bc * (64ull * TW);
        #pragma unroll
        for (uint32_t tc_pair = 0u; tc_pair < 4u; ++tc_pair) {
            const uint32_t tc0 = tc_pair * 2u;
            const uint32_t tc1 = tc0 + 1u;
            const uint32_t* w0 = W_rb + blk_w + (size_t)(8u * tc0 + warp) * TW;
            const uint32_t* w1 = W_rb + blk_w + (size_t)(8u * tc1 + warp) * TW;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            tfq5_decode_b_e4m3_pair<RATE_X2>(w0, w1, sm.lut8, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms) {
                if (ms * 16 < nb) {
                    const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                    const uint32_t ra1 = ra0 + 8u;
                    const uint32_t a0 = sm.buf.a[ra0 * 36u + tc0 * 4u + t];
                    const uint32_t a1 = sm.buf.a[ra1 * 36u + tc0 * 4u + t];
                    const uint32_t a2 = sm.buf.a[ra0 * 36u + tc1 * 4u + t];
                    const uint32_t a3 = sm.buf.a[ra1 * 36u + tc1 * 4u + t];
                    tfq5_mma_mx8_16x16x32(b0[ms], a0, a1, a2, a3, b0_lo, b1_lo, b0_hi, b1_hi);
                }
            }
        }
        const uint16_t sc_raw = __ldg(&sc_row[bc]);
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            const float sl = __fmul_rn(fsc, sm.x_scale[ms * 16 + (int)g]);
            const float sh = __fmul_rn(fsc, sm.x_scale[ms * 16 + (int)g + 8]);
            acc[ms][0] = __fmaf_rn(b0[ms][0], sl, acc[ms][0]);
            acc[ms][1] = __fmaf_rn(b0[ms][1], sl, acc[ms][1]);
            acc[ms][2] = __fmaf_rn(b0[ms][2], sh, acc[ms][2]);
            acc[ms][3] = __fmaf_rn(b0[ms][3], sh, acc[ms][3]);
            acc[ms][4] = __fmaf_rn(b0[ms][4], sl, acc[ms][4]);
            acc[ms][5] = __fmaf_rn(b0[ms][5], sl, acc[ms][5]);
            acc[ms][6] = __fmaf_rn(b0[ms][6], sh, acc[ms][6]);
            acc[ms][7] = __fmaf_rn(b0[ms][7], sh, acc[ms][7]);
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void tfq5_moe_down_wide_fp8_b(
        const uint32_t* __restrict__ dn_w,
        const uint16_t* __restrict__ dn_sc,
        const uint16_t* __restrict__ dn_sv,
        const uint8_t* __restrict__ lut_e4m3,
        const uint32_t* __restrict__ act_rot_u32,
        const float* __restrict__ act_sc,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        float* __restrict__ moe_yf,
        const unsigned long long* __restrict__ dn_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ dn_rx2) {
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int br = (int)blockIdx.y;
    const int nbr = hidden >> 7;
    if (br >= nbr) return;

    __shared__ GbTfq5WideFp8Sm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut_e4m3[i]);
    __syncthreads();

    const int e = tile_e[tid_tile];
    const int p0 = tile_off[tid_tile];
    const int nb = tile_cnt[tid_tile];
    if (nb <= 0) return;

    const int nbc = moe_ni >> 7;
    const uint32_t* W_e = dn_w + (size_t)dn_word_offs[e];
    const uint16_t* sc_e = dn_sc + (size_t)e * nbr * nbc;
    const uint16_t* sv_e = dn_sv + (size_t)e * hidden + br * 128;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;
    }

    GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&dn_rx2[e]), tfq5_down_wide_fp8_body<R__>(
        W_e, sc_e, act_rot_u32, act_sc, sm, acc, p0, nb, moe_ni, br, nbc));

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1);
    const uint32_t c_hi = c_lo + 8u;
    const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane +  0u]));
    const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 32u]));
    const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 64u]));
    const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 96u]));
    const int off128 = br * 128;

    for (int pass = 0; pass < 2; ++pass) {
        const int m_base = pass * 32;
        if (m_base >= nb) break;
        const int pass_rows = min(32, nb - m_base);
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int ms = pass * 2 + sub;
            const int row0 = sub * 16 + (int)r_lo;
            const int row1 = sub * 16 + (int)r_hi;
            if (row0 < pass_rows) {
                float* p = sm.buf.out + row0 * 128;
                p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
            }
            if (row1 < pass_rows) {
                float* p = sm.buf.out + row1 * 128;
                p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
            }
        }
        __syncthreads();
        for (int rp = (int)warp; rp < pass_rows; rp += 8) {
            const float* ys = sm.buf.out + rp * 128;
            float4 y = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq5_fwht128_warp(y);
            float* dst = moe_yf + (size_t)(p0 + m_base + rp) * (size_t)hidden + off128;
            dst[lane +  0u] = __fmul_rn(y.x, sv0);
            dst[lane + 32u] = __fmul_rn(y.y, sv1);
            dst[lane + 64u] = __fmul_rn(y.z, sv2);
            dst[lane + 96u] = __fmul_rn(y.w, sv3);
        }
        __syncthreads();
    }
}

// =============================================================================
// 6. Phase P1 Track A: Zero-Scratch Fused BM=64 2x-Rate SM121a FP8 TC Prefill
//    - 1-load coalesced `cs+shfl32` + 2-stage software prefetch (`RATE_X2 <= 8`)
//    - Full 2x-rate Blackwell `kind::mxf8f6f4` FP8 MMA (`sfa=sfb=0x7F7F7F7F`)
//    - Pre-rotate/quantize `X` ONCE (`tfq5_moe_prep_gu_fp8_b`, kills 8x redundancy)
//    - Fused Gate+Up+FWHT+SwiGLU+E4M3 (`3 CTAs/SM`, kills 10.7 GB/chunk `gu_part`!)
//    - Fused Down+FWHT+`red.relaxed.gpu.global.add.noftz.bf16x2` (`3 CTAs/SM`,
//      kills 21.4 GB/chunk `moe_yf` + `combine` launch!)
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void tfq5_moe_build_tiles_bm64_wt_b(
        const int* __restrict__ topk_idx,
        const float* __restrict__ topk_wt,
        int* __restrict__ sorted_tok,
        float* __restrict__ sorted_wt,
        int* __restrict__ pair_pos,
        int* __restrict__ tile_e,
        int* __restrict__ tile_off,
        int* __restrict__ tile_cnt,
        int* __restrict__ total_tiles,
        int M, int K, int e0, int e1) {
    const int tid = threadIdx.x;
    const int E_local = e1 - e0;
    const int total_pairs = M * K;

    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    __shared__ int s_cur[512];
    __shared__ int s_tbase[512];

    for (int le = tid; le < E_local; le += 256) s_cnt[le] = 0;
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int ge = topk_idx[p];
        if (ge >= e0 && ge < e1) {
            atomicAdd(&s_cnt[ge - e0], 1);
        } else {
            pair_pos[p] = -1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        int t_off = 0;
        for (int le = 0; le < E_local; ++le) {
            const int c = s_cnt[le];
            s_off[le] = off;
            s_cur[le] = off;
            s_tbase[le] = t_off;
            off += c;
            t_off += (c + 63) >> 6;
        }
        total_tiles[0] = t_off;
    }
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int ge = topk_idx[p];
        if (ge >= e0 && ge < e1) {
            const int dst = atomicAdd(&s_cur[ge - e0], 1);
            sorted_tok[dst] = p / K;
            sorted_wt[dst]  = topk_wt[p];
            pair_pos[p]     = dst;
        }
    }

    for (int le = tid; le < E_local; le += 256) {
        const int c = s_cnt[le];
        if (c > 0) {
            const int base_p = s_off[le];
            const int base_t = s_tbase[le];
            const int nt = (c + 63) >> 6;
            for (int ti = 0; ti < nt; ++ti) {
                const int sub = ti * 64;
                tile_e[base_t + ti]   = le;
                tile_off[base_t + ti] = base_p + sub;
                tile_cnt[base_t + ti] = min(64, c - sub);
            }
        }
    }
}

// Zero-SMEM, vectorized pre-swizzled E4M3 quant-pack for contiguous `v = x[4*lane + 0..3]`.
// Eliminates `sm_row` SMEM round-trip & `__syncwarp()`, writes 8x 128-bit `uint4` stores.
__device__ __forceinline__ void tfq5_quant_pack_fp8_128_contig(
        const float4& v,
        uint32_t* __restrict__ dst_fp8_row_bc,
        float* __restrict__ dst_sc,
        uint32_t lane, bool streaming_store) {
    float am = tfq5_warp_max(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    const float sc  = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
    const float inv = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
    if (lane == 0u) {
        if (streaming_store) __stcs(dst_sc, sc);
        else                 *dst_sc = sc;
    }
    const uint32_t p_even = (uint32_t)__nv_cvt_float2_to_fp8x2(
        make_float2(__fmul_rn(v.x, inv), __fmul_rn(v.y, inv)), __NV_SATFINITE, __NV_E4M3);
    const uint32_t p_odd = (uint32_t)__nv_cvt_float2_to_fp8x2(
        make_float2(__fmul_rn(v.z, inv), __fmul_rn(v.w, inv)), __NV_SATFINITE, __NV_E4M3);
    const uint32_t q_even = __shfl_xor_sync(0xFFFFFFFFu, p_even, 2);
    const uint32_t q_odd  = __shfl_xor_sync(0xFFFFFFFFu, p_odd,  2);
    const uint32_t w0 = p_even | (q_even << 16);
    const uint32_t w1 = p_odd  | (q_odd  << 16);
    const uint32_t w2 = __shfl_xor_sync(0xFFFFFFFFu, w0, 1);
    const uint32_t w3 = __shfl_xor_sync(0xFFFFFFFFu, w1, 1);
    if ((lane & 3u) == 0u) {
        const uint32_t tc8 = lane >> 2;
        const uint4 out4 = make_uint4(w0, w1, w2, w3);
        if (streaming_store) __stcs(reinterpret_cast<uint4*>(&dst_fp8_row_bc[tc8 * 4u]), out4);
        else                 *reinterpret_cast<uint4*>(&dst_fp8_row_bc[tc8 * 4u]) = out4;
    }
}

// 6a. Pre-rotate `x * {gt_su, up_su} -> FWHT-128 -> amax/448 -> pre-swizzled E4M3` ONCE per (tile, bc)!
//     Vectorized 64-bit loads + zero-SMEM contiguous FWHT-128 + 128-bit streaming stores.
extern "C" __global__ __launch_bounds__(256) void tfq5_moe_prep_gu_fp8_b(
        const __nv_bfloat16* __restrict__ x_bf16,
        const uint16_t* __restrict__ gt_su,
        const uint16_t* __restrict__ up_su,
        const int* __restrict__ sorted_tok,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        uint32_t* __restrict__ gt_fp8,
        float* __restrict__ gt_sc_out,
        uint32_t* __restrict__ up_fp8,
        float* __restrict__ up_sc_out,
        int hidden) {
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int nbc = hidden >> 7;
    const int bc = (int)blockIdx.y;
    if (bc >= nbc) return;

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;

    __shared__ int      sm_tok[128];
    __shared__ uint16_t sm_gsu[128];
    __shared__ uint16_t sm_usu[128];

    if ((int)tid < cnt) sm_tok[tid] = sorted_tok[p0 + (int)tid];
    if (tid < 128u) {
        const size_t off = (size_t)e * hidden + bc * 128 + (int)tid;
        sm_gsu[tid] = __ldg(&gt_su[off]);
        sm_usu[tid] = __ldg(&up_su[off]);
    }
    __syncthreads();

    const uint2 gsu_u2 = *reinterpret_cast<const uint2*>(&sm_gsu[lane * 4u]);
    const __half2 g01 = *reinterpret_cast<const __half2*>(&gsu_u2.x);
    const __half2 g23 = *reinterpret_cast<const __half2*>(&gsu_u2.y);
    const float g0 = __low2float(g01), g1 = __high2float(g01);
    const float g2 = __low2float(g23), g3 = __high2float(g23);

    const uint2 usu_u2 = *reinterpret_cast<const uint2*>(&sm_usu[lane * 4u]);
    const __half2 u01 = *reinterpret_cast<const __half2*>(&usu_u2.x);
    const __half2 u23 = *reinterpret_cast<const __half2*>(&usu_u2.y);
    const float u0 = __low2float(u01), u1 = __high2float(u01);
    const float u2 = __low2float(u23), u3 = __high2float(u23);

    const int stride_u32 = hidden >> 2;

    for (int m = (int)warp; m < cnt; m += 8) {
        const int pair = p0 + m;
        const int tok  = sm_tok[m];
        const __nv_bfloat16* xr = x_bf16 + (size_t)tok * hidden + bc * 128;
        const uint2 rx = __ldg(reinterpret_cast<const uint2*>(xr + lane * 4u));
        const __nv_bfloat162 x01 = *reinterpret_cast<const __nv_bfloat162*>(&rx.x);
        const __nv_bfloat162 x23 = *reinterpret_cast<const __nv_bfloat162*>(&rx.y);
        const float x0 = __low2float(x01), x1 = __high2float(x01);
        const float x2 = __low2float(x23), x3 = __high2float(x23);
        const size_t sc_idx = (size_t)pair * nbc + bc;
        const size_t a_off  = (size_t)pair * stride_u32 + bc * 32;

        {
            float4 v = make_float4(__fmul_rn(x0, g0), __fmul_rn(x1, g1), __fmul_rn(x2, g2), __fmul_rn(x3, g3));
            tfq5_fwht128_warp(v);
            tfq5_quant_pack_fp8_128_contig(v, gt_fp8 + a_off, gt_sc_out + sc_idx, lane, true);
        }
        {
            float4 v = make_float4(__fmul_rn(x0, u0), __fmul_rn(x1, u1), __fmul_rn(x2, u2), __fmul_rn(x3, u3));
            tfq5_fwht128_warp(v);
            tfq5_quant_pack_fp8_128_contig(v, up_fp8 + a_off, up_sc_out + sc_idx, lane, true);
        }
    }
}

union GbTfq5FastWideBuf {
    uint32_t a[2][64 * 36]; // 18,432 B (double-buffered cp.async sm_a!)
    float    out[16 * 128]; // 8,192 B (4-pass epilogue)
};

struct alignas(16) GbTfq5GuFusedWideSm {
    uint8_t           lut8[2048];
    float             x_scale[2][64];
    uint16_t          sv[128];
    uint16_t          dsu[128];
    __nv_bfloat16     g_bf16[64 * 128]; // 16,384 B (total = 37.0 KiB -> 2 CTAs/SM!)
    GbTfq5FastWideBuf buf;
};

struct alignas(16) GbTfq5DnFusedWideSm {
    uint8_t           lut8[2048];
    float             x_scale[2][64];
    GbTfq5FastWideBuf buf;              // 21.0 KiB -> 3 CTAs/SM!
};

template <int RATE_X2>
__device__ __forceinline__ void tfq5_wide_fp8_gemm_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint32_t* __restrict__ act_u32,
        const float* __restrict__ act_sc,
        const uint8_t* __restrict__ sm_lut8,
        float (* __restrict__ sm_xsc)[64],
        uint32_t (* __restrict__ sm_a)[64 * 36],
        float (&acc)[4][8],
        int p0, int cnt, int K, int br) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int nbc = K >> 7;
    const int stride_u32 = K >> 2;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    for (int m = (int)warp; m < 64; m += 8) {
        if (m >= cnt) {
            if (lane == 0u) { sm_xsc[0][m] = 0.0f; sm_xsc[1][m] = 0.0f; }
            sm_a[0][m * 36 + lane] = 0u;
            sm_a[1][m * 36 + lane] = 0u;
        }
    }
    auto issue_bc = [&](int st, int bc) {
        if ((int)tid < cnt) {
            sm_xsc[st][tid] = act_sc[(size_t)(p0 + (int)tid) * nbc + bc];
        }
        const int u4_i = (int)(lane & 7u);
        const int r_in_w = (int)(lane >> 3);
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int m = (int)warp * 8 + it * 4 + r_in_w;
            if (m < cnt) {
                cp16_b(&sm_a[st][m * 36 + u4_i * 4],
                       &act_u32[(size_t)(p0 + m) * stride_u32 + bc * 32 + u4_i * 4]);
            }
        }
        cp_commit_b();
    };
    if (nbc > 0) issue_bc(0, 0);

    const uint32_t* W_rb   = W_e + (size_t)br * nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * nbc;
    GbTfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);
    Tfq5W<RATE_X2> pf0 = tfq5_zero_w<RATE_X2>(), pf1 = tfq5_zero_w<RATE_X2>();
    if (nbc > 0) {
        pf0 = tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)warp * TW, lane);
        pf1 = tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)(8u + warp) * TW, lane);
    }

    for (int bc = 0; bc < nbc; ++bc) {
        const int cur = bc & 1;
        if (bc + 1 < nbc) {
            issue_bc(cur ^ 1, bc + 1);
            cp_wait_b<1>();
        } else {
            cp_wait_b<0>();
        }
        __syncthreads();
        const uint32_t* sm_ac = sm_a[cur];

        float b0[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

        const uint32_t* W_blk = W_rb + (uint64_t)bc * (64ull * TW);
        const uint32_t* W_nxt = (bc + 1 < nbc) ? (W_blk + (64ull * TW)) : nullptr;
        #pragma unroll
        for (uint32_t tc_pair = 0u; tc_pair < 4u; ++tc_pair) {
            const uint32_t tc0 = tc_pair * 2u;
            const uint32_t tc1 = tc0 + 1u;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            if constexpr (true) {
                const Tfq5W<RATE_X2> cur0 = pf0, cur1 = pf1;
                if (tc_pair + 1u < 4u) {
                    const uint32_t ntc0 = (tc_pair + 1u) * 2u;
                    pf0 = tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * ntc0 + warp) * TW, lane);
                    pf1 = tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * (ntc0 + 1u) + warp) * TW, lane);
                } else if (W_nxt != nullptr) {
                    pf0 = tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)warp * TW, lane);
                    pf1 = tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)(8u + warp) * TW, lane);
                }
                tfq5_decode_b_e4m3_regs<RATE_X2>(cur0, cur1, sm_lut8, lm, b0_lo, b1_lo, b0_hi, b1_hi);
            }
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms) {
                if (ms * 16 < cnt) {
                    const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                    const uint32_t ra1 = ra0 + 8u;
                    const uint32_t a0  = sm_ac[ra0 * 36u + tc0 * 4u + t];
                    const uint32_t a1  = sm_ac[ra1 * 36u + tc0 * 4u + t];
                    const uint32_t a2  = sm_ac[ra0 * 36u + tc1 * 4u + t];
                    const uint32_t a3  = sm_ac[ra1 * 36u + tc1 * 4u + t];
                    tfq5_mma_mx8_16x16x32(b0[ms], a0, a1, a2, a3, b0_lo, b1_lo, b0_hi, b1_hi);
                }
            }
        }
        const uint16_t sc_raw = __ldg(&sc_row[bc]);
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            if (ms * 16 < cnt) {
                const float sl = __fmul_rn(fsc, sm_xsc[cur][ms * 16 + (int)g]);
                const float sh = __fmul_rn(fsc, sm_xsc[cur][ms * 16 + (int)g + 8]);
                acc[ms][0] = __fmaf_rn(b0[ms][0], sl, acc[ms][0]);
                acc[ms][1] = __fmaf_rn(b0[ms][1], sl, acc[ms][1]);
                acc[ms][2] = __fmaf_rn(b0[ms][2], sh, acc[ms][2]);
                acc[ms][3] = __fmaf_rn(b0[ms][3], sh, acc[ms][3]);
                acc[ms][4] = __fmaf_rn(b0[ms][4], sl, acc[ms][4]);
                acc[ms][5] = __fmaf_rn(b0[ms][5], sl, acc[ms][5]);
                acc[ms][6] = __fmaf_rn(b0[ms][6], sh, acc[ms][6]);
                acc[ms][7] = __fmaf_rn(b0[ms][7], sh, acc[ms][7]);
            }
        }
        __syncthreads();
    }
}

// Zero-sync SMEM-cached GEMM body for multi-`br` `tfq5_moe_down_wide_fp8_bf16_m_b` (`nbc <= 4`).
template <int RATE_X2>
__device__ __forceinline__ void tfq5_wide_fp8_gemm_cached(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint8_t* __restrict__ sm_lut8,
        const float* __restrict__ sm_xsc_all,
        const uint32_t* __restrict__ sm_a_all,
        float (&acc)[4][8],
        int cnt, int K, int br) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int nbc = K >> 7;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    const uint32_t* W_rb   = W_e + (size_t)br * nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * nbc;
    GbTfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);
    Tfq5W<RATE_X2> pf0 = tfq5_zero_w<RATE_X2>(), pf1 = tfq5_zero_w<RATE_X2>();
    if (nbc > 0) {
        pf0 = tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)warp * TW, lane);
        pf1 = tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)(8u + warp) * TW, lane);
    }

    for (int bc = 0; bc < nbc; ++bc) {
        const uint32_t* sm_ac = sm_a_all + (size_t)bc * (64 * 36);
        const float* sm_xsc = sm_xsc_all + (size_t)bc * 64;

        float b0[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

        const uint32_t* W_blk = W_rb + (uint64_t)bc * (64ull * TW);
        const uint32_t* W_nxt = (bc + 1 < nbc) ? (W_blk + (64ull * TW)) : nullptr;
        #pragma unroll
        for (uint32_t tc_pair = 0u; tc_pair < 4u; ++tc_pair) {
            const uint32_t tc0 = tc_pair * 2u;
            const uint32_t tc1 = tc0 + 1u;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            if constexpr (true) {
                const Tfq5W<RATE_X2> cur0 = pf0, cur1 = pf1;
                if (tc_pair + 1u < 4u) {
                    const uint32_t ntc0 = (tc_pair + 1u) * 2u;
                    pf0 = tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * ntc0 + warp) * TW, lane);
                    pf1 = tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * (ntc0 + 1u) + warp) * TW, lane);
                } else if (W_nxt != nullptr) {
                    pf0 = tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)warp * TW, lane);
                    pf1 = tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)(8u + warp) * TW, lane);
                }
                tfq5_decode_b_e4m3_regs<RATE_X2>(cur0, cur1, sm_lut8, lm, b0_lo, b1_lo, b0_hi, b1_hi);
            }
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms) {
                if (ms * 16 < cnt) {
                    const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                    const uint32_t ra1 = ra0 + 8u;
                    const uint32_t a0  = sm_ac[ra0 * 36u + tc0 * 4u + t];
                    const uint32_t a1  = sm_ac[ra1 * 36u + tc0 * 4u + t];
                    const uint32_t a2  = sm_ac[ra0 * 36u + tc1 * 4u + t];
                    const uint32_t a3  = sm_ac[ra1 * 36u + tc1 * 4u + t];
                    tfq5_mma_mx8_16x16x32(b0[ms], a0, a1, a2, a3, b0_lo, b1_lo, b0_hi, b1_hi);
                }
            }
        }
        const uint16_t sc_raw = __ldg(&sc_row[bc]);
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            if (ms * 16 < cnt) {
                const float sl = __fmul_rn(fsc, sm_xsc[ms * 16 + (int)g]);
                const float sh = __fmul_rn(fsc, sm_xsc[ms * 16 + (int)g + 8]);
                acc[ms][0] = __fmaf_rn(b0[ms][0], sl, acc[ms][0]);
                acc[ms][1] = __fmaf_rn(b0[ms][1], sl, acc[ms][1]);
                acc[ms][2] = __fmaf_rn(b0[ms][2], sh, acc[ms][2]);
                acc[ms][3] = __fmaf_rn(b0[ms][3], sh, acc[ms][3]);
                acc[ms][4] = __fmaf_rn(b0[ms][4], sl, acc[ms][4]);
                acc[ms][5] = __fmaf_rn(b0[ms][5], sl, acc[ms][5]);
                acc[ms][6] = __fmaf_rn(b0[ms][6], sh, acc[ms][6]);
                acc[ms][7] = __fmaf_rn(b0[ms][7], sh, acc[ms][7]);
            }
        }
    }
}

// 6b. Fused Wide Prefill `BM=64` 2x-rate FP8 TC Gate + Up + FWHT + SwiGLU + `dn_su * FWHT -> E4M3`!
//     Grid: (max_tiles, moe_ni / 128, 1), Block: 256 (2 CTAs/SM, 128 regs/thr -> 0 SASS spills!).
extern "C" __global__ __launch_bounds__(256, 2) void tfq5_moe_gu_swiglu_wide_fp8_b(
        const uint32_t* __restrict__ gt_w,
        const uint16_t* __restrict__ gt_sc,
        const uint16_t* __restrict__ gt_sv,
        const uint32_t* __restrict__ up_w,
        const uint16_t* __restrict__ up_sc,
        const uint16_t* __restrict__ up_sv,
        const uint16_t* __restrict__ dn_su,
        const uint8_t* __restrict__ lut_e4m3,
        const uint32_t* __restrict__ gt_fp8,
        const float* __restrict__ gt_sc_in,
        const uint32_t* __restrict__ up_fp8,
        const float* __restrict__ up_sc_in,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        uint32_t* __restrict__ act_fp8,
        float* __restrict__ act_sc,
        const unsigned long long* __restrict__ gt_word_offs,
        const unsigned long long* __restrict__ up_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ gt_rx2,
        const uint8_t* __restrict__ up_rx2) {
    const int nbr = moe_ni >> 7;
    const int br  = (int)blockIdx.x;
    if (br >= nbr) return;
    const int tid_tile = (int)blockIdx.y;
    if (tid_tile >= total_tiles[0]) return;

    __shared__ GbTfq5GuFusedWideSm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut_e4m3[i]);

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    if (cnt <= 0) return;
    const int nbc = hidden >> 7;
    const int off128 = br * 128;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    {
        const uint32_t* W_e  = gt_w  + (size_t)gt_word_offs[e];
        const uint16_t* sc_e = gt_sc + (size_t)e * nbr * nbc;
        GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&gt_rx2[e]), tfq5_wide_fp8_gemm_body<R__>(
            W_e, sc_e, gt_fp8, gt_sc_in, sm.lut8, sm.x_scale, sm.buf.a, acc, p0, cnt, hidden, br));
    }

    if (tid < 128u) sm.sv[tid] = __ldg(&gt_sv[(size_t)e * moe_ni + off128 + (int)tid]);
    __syncthreads();
    const uint2 gsv_u2 = *reinterpret_cast<const uint2*>(&sm.sv[lane * 4u]);
    const __half2 gsv01 = *reinterpret_cast<const __half2*>(&gsv_u2.x);
    const __half2 gsv23 = *reinterpret_cast<const __half2*>(&gsv_u2.y);
    const float gsv0 = __low2float(gsv01), gsv1 = __high2float(gsv01);
    const float gsv2 = __low2float(gsv23), gsv3 = __high2float(gsv23);

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int base_m = ms * 16;
        if (base_m >= cnt) break;
        const int sub_cnt = min(16, cnt - base_m);
        if ((int)r_lo < sub_cnt) {
            float* p = sm.buf.out + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = sm.buf.out + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)warp; m < sub_cnt; m += 8) {
            const float* ys = sm.buf.out + m * 128;
            float4 g = *reinterpret_cast<const float4*>(ys + lane * 4u);
            tfq5_fwht128_warp(g);
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(__fmul_rn(g.x, gsv0), __fmul_rn(g.y, gsv1));
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(__fmul_rn(g.z, gsv2), __fmul_rn(g.w, gsv3));
            uint2* gd = reinterpret_cast<uint2*>(sm.g_bf16 + (base_m + m) * 128 + lane * 4u);
            *gd = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    {
        const uint32_t* W_e  = up_w  + (size_t)up_word_offs[e];
        const uint16_t* sc_e = up_sc + (size_t)e * nbr * nbc;
        GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&up_rx2[e]), tfq5_wide_fp8_gemm_body<R__>(
            W_e, sc_e, up_fp8, up_sc_in, sm.lut8, sm.x_scale, sm.buf.a, acc, p0, cnt, hidden, br));
    }

    if (tid < 128u) {
        const size_t idx = (size_t)e * moe_ni + off128 + (int)tid;
        sm.sv[tid]  = __ldg(&up_sv[idx]);
        sm.dsu[tid] = __ldg(&dn_su[idx]);
    }
    __syncthreads();
    const uint2 usv_u2 = *reinterpret_cast<const uint2*>(&sm.sv[lane * 4u]);
    const __half2 usv01 = *reinterpret_cast<const __half2*>(&usv_u2.x);
    const __half2 usv23 = *reinterpret_cast<const __half2*>(&usv_u2.y);
    const float usv0 = __low2float(usv01), usv1 = __high2float(usv01);
    const float usv2 = __low2float(usv23), usv3 = __high2float(usv23);

    const uint2 dsu_u2 = *reinterpret_cast<const uint2*>(&sm.dsu[lane * 4u]);
    const __half2 dsu01 = *reinterpret_cast<const __half2*>(&dsu_u2.x);
    const __half2 dsu23 = *reinterpret_cast<const __half2*>(&dsu_u2.y);
    const float dsu0 = __low2float(dsu01), dsu1 = __high2float(dsu01);
    const float dsu2 = __low2float(dsu23), dsu3 = __high2float(dsu23);

    const int stride_u32 = moe_ni >> 2;

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int base_m = ms * 16;
        if (base_m >= cnt) break;
        const int sub_cnt = min(16, cnt - base_m);
        if ((int)r_lo < sub_cnt) {
            float* p = sm.buf.out + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = sm.buf.out + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)warp; m < sub_cnt; m += 8) {
            const float* ys = sm.buf.out + m * 128;
            float4 u = *reinterpret_cast<const float4*>(ys + lane * 4u);
            tfq5_fwht128_warp(u);
            const uint2 gp_u2 = *reinterpret_cast<const uint2*>(sm.g_bf16 + (base_m + m) * 128 + lane * 4u);
            const __nv_bfloat162 g01 = *reinterpret_cast<const __nv_bfloat162*>(&gp_u2.x);
            const __nv_bfloat162 g23 = *reinterpret_cast<const __nv_bfloat162*>(&gp_u2.y);
            const float g0 = __low2float(g01), g1 = __high2float(g01);
            const float g2 = __low2float(g23), g3 = __high2float(g23);

            float4 z;
            z.x = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g0, __fmul_rn(u.x, usv0)))), dsu0);
            z.y = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g1, __fmul_rn(u.y, usv1)))), dsu1);
            z.z = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g2, __fmul_rn(u.z, usv2)))), dsu2);
            z.w = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g3, __fmul_rn(u.w, usv3)))), dsu3);
            tfq5_fwht128_warp(z);

            const size_t pair_idx = (size_t)(p0 + base_m + m);
            tfq5_quant_pack_fp8_128_contig(
                z,
                act_fp8 + pair_idx * (size_t)stride_u32 + (size_t)br * 32u,
                act_sc + pair_idx * (size_t)nbr + (size_t)br,
                lane, false);
        }
        __syncthreads();
    }
}

// 6c. Fused Wide Prefill `BM=64` 2x-rate FP8 TC Down + Direct `red.relaxed.gpu.global.add.noftz.bf16x2`!
//     Eliminates 21.4 GB/chunk `moe_yf` DRAM traffic + `tfq5_moe_combine_bf16_b` launch!
//     Grid: (max_tiles, hidden / 128, 1), Block: 256 (2 CTAs/SM, 128 regs/thr -> 0 SASS spills!).
extern "C" __global__ __launch_bounds__(256, 2) void tfq5_moe_down_wide_fp8_bf16_b(
        const uint32_t* __restrict__ dn_w,
        const uint16_t* __restrict__ dn_sc,
        const uint16_t* __restrict__ dn_sv,
        const uint8_t* __restrict__ lut_e4m3,
        const uint32_t* __restrict__ act_fp8,
        const float* __restrict__ act_sc,
        const int* __restrict__ sorted_tok,
        const float* __restrict__ sorted_wt,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        __nv_bfloat16* __restrict__ out_bf16,
        const unsigned long long* __restrict__ dn_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ dn_rx2) {
    const int br  = (int)blockIdx.x;
    const int nbr = hidden >> 7;
    if (br >= nbr) return;
    const int tid_tile = (int)blockIdx.y;
    if (tid_tile >= total_tiles[0]) return;

    __shared__ GbTfq5DnFusedWideSm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut_e4m3[i]);

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    if (cnt <= 0) return;
    const int nbc = moe_ni >> 7;

    const uint32_t* W_e  = dn_w  + (size_t)dn_word_offs[e];
    const uint16_t* sc_e = dn_sc + (size_t)e * nbr * nbc;
    const uint16_t* sv_e = dn_sv + (size_t)e * hidden + br * 128;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&dn_rx2[e]), tfq5_wide_fp8_gemm_body<R__>(
        W_e, sc_e, act_fp8, act_sc, sm.lut8, sm.x_scale, sm.buf.a, acc, p0, cnt, moe_ni, br));

    const uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(&sv_e[lane * 4u]));
    const __half2 sv01 = *reinterpret_cast<const __half2*>(&sv_u2.x);
    const __half2 sv23 = *reinterpret_cast<const __half2*>(&sv_u2.y);
    const float sv0 = __low2float(sv01), sv1 = __high2float(sv01);
    const float sv2 = __low2float(sv23), sv3 = __high2float(sv23);

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;
    const int off128 = br * 128;

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int base_m = ms * 16;
        if (base_m >= cnt) break;
        const int sub_cnt = min(16, cnt - base_m);
        if ((int)r_lo < sub_cnt) {
            float* p = sm.buf.out + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = sm.buf.out + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)warp; m < sub_cnt; m += 8) {
            const float* ys = sm.buf.out + m * 128;
            float4 y = *reinterpret_cast<const float4*>(ys + lane * 4u);
            tfq5_fwht128_warp(y);
            const int pair = p0 + base_m + m;
            const int tok  = sorted_tok[pair];
            const float rw = sorted_wt[pair];
            const __nv_bfloat162 pA = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(y.x, sv0), rw), __fmul_rn(__fmul_rn(y.y, sv1), rw));
            const __nv_bfloat162 pB = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(y.z, sv2), rw), __fmul_rn(__fmul_rn(y.w, sv3), rw));
            const uint32_t uA = *reinterpret_cast<const uint32_t*>(&pA);
            const uint32_t uB = *reinterpret_cast<const uint32_t*>(&pB);
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_bf16 + (size_t)tok * (size_t)hidden + off128);
            asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + lane * 2u + 0u), "r"(uA) : "memory");
            asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + lane * 2u + 1u), "r"(uB) : "memory");
        }
        __syncthreads();
    }
}

// 6d. Phase P5: Multi-`br` SMEM-cached `act_fp8` Down + Direct `red.relaxed.gpu.global.add.noftz.bf16x2`!
//     Caches ALL `nbc <= 4` blocks of `act_fp8` + `act_sc` + `sm_tok` + `sm_wt` + `sm_lut8` ONCE per CTA
//     and loops over `br_step` (4 or 8) output blocks: 4x-8x less `act_fp8`/`lut8` traffic, ZERO per-`bc` syncs!
//     Grid: (ceil(nbr / br_step), max_tiles, 1), Block: 256, Dyn SMEM: 10752 + nbc * 9472 (<= 48,640 B -> 2-3 CTAs/SM!).
extern "C" __global__ __launch_bounds__(256, 2) void tfq5_moe_down_wide_fp8_bf16_m_b(
        const uint32_t* __restrict__ dn_w,
        const uint16_t* __restrict__ dn_sc,
        const uint16_t* __restrict__ dn_sv,
        const uint8_t* __restrict__ lut_e4m3,
        const uint32_t* __restrict__ act_fp8,
        const float* __restrict__ act_sc,
        const int* __restrict__ sorted_tok,
        const float* __restrict__ sorted_wt,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        __nv_bfloat16* __restrict__ out_bf16,
        const unsigned long long* __restrict__ dn_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ dn_rx2,
        int br_step) {
    const int nbr = hidden >> 7;
    const int br0 = (int)blockIdx.x * br_step;
    if (br0 >= nbr) return;
    const int tid_tile = (int)blockIdx.y;
    if (tid_tile >= total_tiles[0]) return;

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    if (cnt <= 0) return;
    const int nbc = moe_ni >> 7;
    const int stride_u32 = moe_ni >> 2;
    const int br_end = (br0 + br_step < nbr) ? (br0 + br_step) : nbr;

    extern __shared__ unsigned char smem_raw[];
    uint8_t*  sm_lut8    = smem_raw;                                        // 2,048 B
    int*      sm_tok     = reinterpret_cast<int*>(sm_lut8 + 2048);          // 256 B
    float*    sm_wt      = reinterpret_cast<float*>(sm_tok + 64);           // 256 B
    float*    sm_out     = reinterpret_cast<float*>(sm_wt + 64);            // 8,192 B (16 * 128)
    float*    sm_xsc_all = sm_out + 16 * 128;                               // nbc * 256 B
    uint32_t* sm_a_all   = reinterpret_cast<uint32_t*>(sm_xsc_all + nbc * 64); // nbc * 9,216 B

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut8[i] = __ldg(&lut_e4m3[i]);
    if ((int)tid < cnt) {
        sm_tok[tid] = sorted_tok[p0 + (int)tid];
        sm_wt[tid]  = sorted_wt[p0 + (int)tid];
    }

    const int u4_i = (int)(lane & 7u);
    const int r_in_w = (int)(lane >> 3);
    for (int bc = 0; bc < nbc; ++bc) {
        float* sm_xsc = sm_xsc_all + (size_t)bc * 64;
        uint32_t* sm_a = sm_a_all + (size_t)bc * (64 * 36);
        if (tid < 64u) {
            sm_xsc[tid] = ((int)tid < cnt) ? act_sc[(size_t)(p0 + (int)tid) * nbc + bc] : 0.0f;
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int m = (int)warp * 8 + it * 4 + r_in_w;
            if (m < cnt) {
                cp16_b(&sm_a[m * 36 + u4_i * 4],
                       &act_fp8[(size_t)(p0 + m) * stride_u32 + bc * 32 + u4_i * 4]);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[m * 36 + u4_i * 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    cp_commit_b();
    cp_wait_b<0>();
    __syncthreads();

    const uint32_t* W_e  = dn_w  + (size_t)dn_word_offs[e];
    const uint16_t* sc_e = dn_sc + (size_t)e * nbr * nbc;
    const uint32_t  rx2  = (uint32_t)__ldg(&dn_rx2[e]);

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;

    for (int br = br0; br < br_end; ++br) {
        float acc[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

        GB_TFQ5_SWITCH_RATE(rx2, tfq5_wide_fp8_gemm_cached<R__>(
            W_e, sc_e, sm_lut8, sm_xsc_all, sm_a_all, acc, cnt, moe_ni, br));

        const uint16_t* sv_e = dn_sv + (size_t)e * hidden + br * 128;
        const uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(&sv_e[lane * 4u]));
        const __half2 sv01 = *reinterpret_cast<const __half2*>(&sv_u2.x);
        const __half2 sv23 = *reinterpret_cast<const __half2*>(&sv_u2.y);
        const float sv0 = __low2float(sv01), sv1 = __high2float(sv01);
        const float sv2 = __low2float(sv23), sv3 = __high2float(sv23);
        const int off128 = br * 128;

        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            const int base_m = ms * 16;
            if (base_m >= cnt) break;
            const int sub_cnt = min(16, cnt - base_m);
            if ((int)r_lo < sub_cnt) {
                float* p = sm_out + r_lo * 128u;
                p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
            }
            if ((int)r_hi < sub_cnt) {
                float* p = sm_out + r_hi * 128u;
                p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
            }
            __syncthreads();
            for (int m = (int)warp; m < sub_cnt; m += 8) {
                const float* ys = sm_out + m * 128;
                float4 y = *reinterpret_cast<const float4*>(ys + lane * 4u);
                tfq5_fwht128_warp(y);
                const int m_idx = base_m + m;
                const int tok   = sm_tok[m_idx];
                const float rw  = sm_wt[m_idx];
                const __nv_bfloat162 pA = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(y.x, sv0), rw), __fmul_rn(__fmul_rn(y.y, sv1), rw));
                const __nv_bfloat162 pB = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(y.z, sv2), rw), __fmul_rn(__fmul_rn(y.w, sv3), rw));
                const uint32_t uA = *reinterpret_cast<const uint32_t*>(&pA);
                const uint32_t uB = *reinterpret_cast<const uint32_t*>(&pB);
                uint32_t* dst = reinterpret_cast<uint32_t*>(out_bf16 + (size_t)tok * (size_t)hidden + off128);
                asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + lane * 2u + 0u), "r"(uA) : "memory");
                asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + lane * 2u + 1u), "r"(uB) : "memory");
            }
            __syncthreads();
        }
    }
}

// 6e. Multi-`br` SMEM-cached `act_fp8` Down + 23-bit IEEE FP32 `red.relaxed.gpu.global.add.f32`:
//     Eliminates 7-bit BF16 atomic-add cancellation noise across K=8 experts x 40 layers while
//     retaining full Phase P5 8x-less `act_fp8` SMEM reuse and reusing the 64 MiB `moe_yf` scratch.
extern "C" __global__ __launch_bounds__(256, 2) void tfq5_moe_down_wide_fp8_f32_m_b(
        const uint32_t* __restrict__ dn_w,
        const uint16_t* __restrict__ dn_sc,
        const uint16_t* __restrict__ dn_sv,
        const uint8_t* __restrict__ lut_e4m3,
        const uint32_t* __restrict__ act_fp8,
        const float* __restrict__ act_sc,
        const int* __restrict__ sorted_tok,
        const float* __restrict__ sorted_wt,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        float* __restrict__ out_f32,
        const unsigned long long* __restrict__ dn_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ dn_rx2,
        int br_step) {
    const int nbr = hidden >> 7;
    const int br0 = (int)blockIdx.x * br_step;
    if (br0 >= nbr) return;
    const int tid_tile = (int)blockIdx.y;
    if (tid_tile >= total_tiles[0]) return;

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    if (cnt <= 0) return;
    const int nbc = moe_ni >> 7;
    const int stride_u32 = moe_ni >> 2;
    const int br_end = (br0 + br_step < nbr) ? (br0 + br_step) : nbr;

    extern __shared__ unsigned char smem_raw[];
    uint8_t*  sm_lut8    = smem_raw;
    int*      sm_tok     = reinterpret_cast<int*>(sm_lut8 + 2048);
    float*    sm_wt      = reinterpret_cast<float*>(sm_tok + 64);
    float*    sm_out     = reinterpret_cast<float*>(sm_wt + 64);
    float*    sm_xsc_all = sm_out + 16 * 128;
    uint32_t* sm_a_all   = reinterpret_cast<uint32_t*>(sm_xsc_all + nbc * 64);

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut8[i] = __ldg(&lut_e4m3[i]);
    if ((int)tid < cnt) {
        sm_tok[tid] = sorted_tok[p0 + (int)tid];
        sm_wt[tid]  = sorted_wt[p0 + (int)tid];
    }

    const int u4_i = (int)(lane & 7u);
    const int r_in_w = (int)(lane >> 3);
    for (int bc = 0; bc < nbc; ++bc) {
        float* sm_xsc = sm_xsc_all + (size_t)bc * 64;
        uint32_t* sm_a = sm_a_all + (size_t)bc * (64 * 36);
        if (tid < 64u) {
            sm_xsc[tid] = ((int)tid < cnt) ? act_sc[(size_t)(p0 + (int)tid) * nbc + bc] : 0.0f;
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int m = (int)warp * 8 + it * 4 + r_in_w;
            if (m < cnt) {
                cp16_b(&sm_a[m * 36 + u4_i * 4],
                       &act_fp8[(size_t)(p0 + m) * stride_u32 + bc * 32 + u4_i * 4]);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[m * 36 + u4_i * 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    cp_commit_b();
    cp_wait_b<0>();
    __syncthreads();

    const uint32_t* W_e  = dn_w  + (size_t)dn_word_offs[e];
    const uint16_t* sc_e = dn_sc + (size_t)e * nbr * nbc;
    const uint32_t  rx2  = (uint32_t)__ldg(&dn_rx2[e]);

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;

    for (int br = br0; br < br_end; ++br) {
        float acc[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

        GB_TFQ5_SWITCH_RATE(rx2, tfq5_wide_fp8_gemm_cached<R__>(
            W_e, sc_e, sm_lut8, sm_xsc_all, sm_a_all, acc, cnt, moe_ni, br));

        const uint16_t* sv_e = dn_sv + (size_t)e * hidden + br * 128;
        const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane +  0u]));
        const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 32u]));
        const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 64u]));
        const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 96u]));
        const int off128 = br * 128;

        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            const int base_m = ms * 16;
            if (base_m >= cnt) break;
            const int sub_cnt = min(16, cnt - base_m);
            if ((int)r_lo < sub_cnt) {
                float* p = sm_out + r_lo * 128u;
                p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
            }
            if ((int)r_hi < sub_cnt) {
                float* p = sm_out + r_hi * 128u;
                p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
            }
            __syncthreads();
            for (int m = (int)warp; m < sub_cnt; m += 8) {
                const float* ys = sm_out + m * 128;
                float4 y = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
                tfq5_fwht128_warp(y);
                const int m_idx = base_m + m;
                const int tok   = sm_tok[m_idx];
                const float rw  = sm_wt[m_idx];
                const float y0 = __fmul_rn(__fmul_rn(y.x, sv0), rw);
                const float y1 = __fmul_rn(__fmul_rn(y.y, sv1), rw);
                const float y2 = __fmul_rn(__fmul_rn(y.z, sv2), rw);
                const float y3 = __fmul_rn(__fmul_rn(y.w, sv3), rw);
                float* dst = out_f32 + (size_t)tok * (size_t)hidden + off128;
                asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(dst + lane +  0u), "f"(y0) : "memory");
                asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(dst + lane + 32u), "f"(y1) : "memory");
                asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(dst + lane + 64u), "f"(y2) : "memory");
                asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(dst + lane + 96u), "f"(y3) : "memory");
            }
            __syncthreads();
        }
    }
}

// 6f. Multi-`br` SMEM-cached `act_fp8` Down -> deterministic per-pair FP32 `moe_yf` (zero atomics):
//     Combines full Phase P5 4x-8x SMEM-cached `act_fp8` reuse with 0-ULP fixed-order FP32 combine
//     (`tfq5_moe_combine_bf16_b`), eliminating 7-bit BF16 atomic cancellation noise across all lengths.
extern "C" __global__ __launch_bounds__(256, 2) void tfq5_moe_down_wide_fp8_det_m_b(
        const uint32_t* __restrict__ dn_w,
        const uint16_t* __restrict__ dn_sc,
        const uint16_t* __restrict__ dn_sv,
        const uint8_t* __restrict__ lut_e4m3,
        const uint32_t* __restrict__ act_fp8,
        const float* __restrict__ act_sc,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        float* __restrict__ moe_yf,
        const unsigned long long* __restrict__ dn_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ dn_rx2,
        int br_step) {
    const int nbr = hidden >> 7;
    const int br0 = (int)blockIdx.x * br_step;
    if (br0 >= nbr) return;
    const int tid_tile = (int)blockIdx.y;
    if (tid_tile >= total_tiles[0]) return;

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    if (cnt <= 0) return;
    const int nbc = moe_ni >> 7;
    const int stride_u32 = moe_ni >> 2;
    const int br_end = (br0 + br_step < nbr) ? (br0 + br_step) : nbr;

    extern __shared__ unsigned char smem_raw[];
    uint8_t*  sm_lut8    = smem_raw;
    float*    sm_out     = reinterpret_cast<float*>(sm_lut8 + 2048);
    float*    sm_xsc_all = sm_out + 16 * 128;
    uint32_t* sm_a_all   = reinterpret_cast<uint32_t*>(sm_xsc_all + nbc * 64);

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut8[i] = __ldg(&lut_e4m3[i]);

    const int u4_i = (int)(lane & 7u);
    const int r_in_w = (int)(lane >> 3);
    for (int bc = 0; bc < nbc; ++bc) {
        float* sm_xsc = sm_xsc_all + (size_t)bc * 64;
        uint32_t* sm_a = sm_a_all + (size_t)bc * (64 * 36);
        if (tid < 64u) {
            sm_xsc[tid] = ((int)tid < cnt) ? act_sc[(size_t)(p0 + (int)tid) * nbc + bc] : 0.0f;
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int m = (int)warp * 8 + it * 4 + r_in_w;
            if (m < cnt) {
                cp16_b(&sm_a[m * 36 + u4_i * 4],
                       &act_fp8[(size_t)(p0 + m) * stride_u32 + bc * 32 + u4_i * 4]);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[m * 36 + u4_i * 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    cp_commit_b();
    cp_wait_b<0>();
    __syncthreads();

    const uint32_t* W_e  = dn_w  + (size_t)dn_word_offs[e];
    const uint16_t* sc_e = dn_sc + (size_t)e * nbr * nbc;
    const uint32_t  rx2  = (uint32_t)__ldg(&dn_rx2[e]);

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;

    for (int br = br0; br < br_end; ++br) {
        float acc[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

        GB_TFQ5_SWITCH_RATE(rx2, tfq5_wide_fp8_gemm_cached<R__>(
            W_e, sc_e, sm_lut8, sm_xsc_all, sm_a_all, acc, cnt, moe_ni, br));

        const uint16_t* sv_e = dn_sv + (size_t)e * hidden + br * 128;
        const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane +  0u]));
        const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 32u]));
        const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 64u]));
        const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 96u]));
        const int off128 = br * 128;

        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            const int base_m = ms * 16;
            if (base_m >= cnt) break;
            const int sub_cnt = min(16, cnt - base_m);
            if ((int)r_lo < sub_cnt) {
                float* p = sm_out + r_lo * 128u;
                p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
            }
            if ((int)r_hi < sub_cnt) {
                float* p = sm_out + r_hi * 128u;
                p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
            }
            __syncthreads();
            for (int m = (int)warp; m < sub_cnt; m += 8) {
                const float* ys = sm_out + m * 128;
                float4 y = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
                tfq5_fwht128_warp(y);
                float* dst = moe_yf + (size_t)(p0 + base_m + m) * (size_t)hidden + off128;
                dst[lane +  0u] = __fmul_rn(y.x, sv0);
                dst[lane + 32u] = __fmul_rn(y.y, sv1);
                dst[lane + 64u] = __fmul_rn(y.z, sv2);
                dst[lane + 96u] = __fmul_rn(y.w, sv3);
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void tfq5_f32_to_bf16_b(
        const float* __restrict__ src,
        __nv_bfloat16* __restrict__ dst,
        int n_elems) {
    const int idx4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int base = idx4 * 4;
    if (base + 3 < n_elems) {
        const float4 v = reinterpret_cast<const float4*>(src)[idx4];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
        reinterpret_cast<uint2*>(dst)[idx4] = make_uint2(
            *reinterpret_cast<const unsigned*>(&b0),
            *reinterpret_cast<const unsigned*>(&b1));
    } else {
        for (int i = base; i < n_elems; ++i) dst[i] = __float2bfloat16_rn(src[i]);
    }
}

// =============================================================================
// 7. Phase P2: Wide BM=128 2x-Rate SM121a FP8 TC MoE Prefill (halves TFQ5 LUT
//    decodes + halves weight reads vs BM=64; uses L2-cached __ldg weight loads).
// =============================================================================
extern "C" __global__ __launch_bounds__(256) void tfq5_moe_build_tiles_bm128_wt_b(
        const int* __restrict__ topk_idx,
        const float* __restrict__ topk_wt,
        int* __restrict__ sorted_tok,
        float* __restrict__ sorted_wt,
        int* __restrict__ pair_pos,
        int* __restrict__ tile_e,
        int* __restrict__ tile_off,
        int* __restrict__ tile_cnt,
        int* __restrict__ total_tiles,
        int M, int K, int e0, int e1) {
    const int tid = threadIdx.x;
    const int E_local = e1 - e0;
    const int total_pairs = M * K;

    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    __shared__ int s_cur[512];
    __shared__ int s_tbase[512];

    for (int le = tid; le < E_local; le += 256) s_cnt[le] = 0;
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int ge = topk_idx[p];
        if (ge >= e0 && ge < e1) {
            atomicAdd(&s_cnt[ge - e0], 1);
        } else {
            pair_pos[p] = -1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        int t_off = 0;
        for (int le = 0; le < E_local; ++le) {
            const int c = s_cnt[le];
            s_off[le] = off;
            s_cur[le] = off;
            s_tbase[le] = t_off;
            off += c;
            t_off += (c + 127) >> 7;
        }
        total_tiles[0] = t_off;
    }
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int ge = topk_idx[p];
        if (ge >= e0 && ge < e1) {
            const int dst = atomicAdd(&s_cur[ge - e0], 1);
            sorted_tok[dst] = p / K;
            sorted_wt[dst]  = topk_wt[p];
            pair_pos[p]     = dst;
        }
    }

    for (int le = tid; le < E_local; le += 256) {
        const int c = s_cnt[le];
        if (c > 0) {
            const int base_p = s_off[le];
            const int base_t = s_tbase[le];
            const int nt = (c + 127) >> 7;
            for (int ti = 0; ti < nt; ++ti) {
                const int sub = ti * 128;
                tile_e[base_t + ti]   = le;
                tile_off[base_t + ti] = base_p + sub;
                tile_cnt[base_t + ti] = min(128, c - sub);
            }
        }
    }
}

template <int RATE_X2>
__device__ __forceinline__ void tfq5_wide_fp8_gemm_body_bm128(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint32_t* __restrict__ act_u32,
        const float* __restrict__ act_sc,
        const uint8_t* __restrict__ sm_lut8,
        float* __restrict__ sm_xsc,
        uint32_t* __restrict__ sm_a,
        float (&acc)[8][8],
        int p0, int cnt, int K, int br) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int nbc = K >> 7;
    const int stride_u32 = K >> 2;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    for (int m = (int)warp; m < 128; m += 8) {
        if (m >= cnt) {
            if (lane == 0u) sm_xsc[m] = 0.0f;
            sm_a[m * 36 + lane] = 0u;
        }
    }
    __syncthreads();

    const uint32_t* W_rb   = W_e + (size_t)br * nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * nbc;
    GbTfq5LaneMeta<RATE_X2> lm;
    lm.init(lane);
    Tfq5W<RATE_X2> pf0 = tfq5_zero_w<RATE_X2>(), pf1 = tfq5_zero_w<RATE_X2>();
    if (nbc > 0) {
        pf0 = tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)warp * TW, lane);
        pf1 = tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)(8u + warp) * TW, lane);
    }

    for (int bc = 0; bc < nbc; ++bc) {
        for (int m = (int)warp; m < cnt; m += 8) {
            const size_t pair = (size_t)(p0 + m);
            if (lane == 0u) sm_xsc[m] = act_sc[pair * nbc + bc];
            sm_a[m * 36 + lane] = act_u32[pair * stride_u32 + bc * 32 + lane];
        }
        __syncthreads();

        float b0[8][8];
        #pragma unroll
        for (int ms = 0; ms < 8; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

        const uint32_t* W_blk = W_rb + (uint64_t)bc * (64ull * TW);
        const uint32_t* W_nxt = (bc + 1 < nbc) ? (W_blk + (64ull * TW)) : nullptr;
        #pragma unroll
        for (uint32_t tc_pair = 0u; tc_pair < 4u; ++tc_pair) {
            const uint32_t tc0 = tc_pair * 2u;
            const uint32_t tc1 = tc0 + 1u;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            if constexpr (true) {
                const Tfq5W<RATE_X2> cur0 = pf0, cur1 = pf1;
                if (tc_pair + 1u < 4u) {
                    const uint32_t ntc0 = (tc_pair + 1u) * 2u;
                    pf0 = tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * ntc0 + warp) * TW, lane);
                    pf1 = tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * (ntc0 + 1u) + warp) * TW, lane);
                } else if (W_nxt != nullptr) {
                    pf0 = tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)warp * TW, lane);
                    pf1 = tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)(8u + warp) * TW, lane);
                }
                tfq5_decode_b_e4m3_regs<RATE_X2>(cur0, cur1, sm_lut8, lm, b0_lo, b1_lo, b0_hi, b1_hi);
            }
            #pragma unroll
            for (int ms = 0; ms < 8; ++ms) {
                if (ms * 16 < cnt) {
                    const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                    const uint32_t ra1 = ra0 + 8u;
                    const uint32_t a0  = sm_a[ra0 * 36u + tc0 * 4u + t];
                    const uint32_t a1  = sm_a[ra1 * 36u + tc0 * 4u + t];
                    const uint32_t a2  = sm_a[ra0 * 36u + tc1 * 4u + t];
                    const uint32_t a3  = sm_a[ra1 * 36u + tc1 * 4u + t];
                    tfq5_mma_mx8_16x16x32(b0[ms], a0, a1, a2, a3, b0_lo, b1_lo, b0_hi, b1_hi);
                }
            }
        }
        const uint16_t sc_raw = __ldg(&sc_row[bc]);
        const float fsc = __half2float(*reinterpret_cast<const __half*>(&sc_raw));
        #pragma unroll
        for (int ms = 0; ms < 8; ++ms) {
            if (ms * 16 < cnt) {
                const float sl = __fmul_rn(fsc, sm_xsc[ms * 16 + (int)g]);
                const float sh = __fmul_rn(fsc, sm_xsc[ms * 16 + (int)g + 8]);
                acc[ms][0] = __fmaf_rn(b0[ms][0], sl, acc[ms][0]);
                acc[ms][1] = __fmaf_rn(b0[ms][1], sl, acc[ms][1]);
                acc[ms][2] = __fmaf_rn(b0[ms][2], sh, acc[ms][2]);
                acc[ms][3] = __fmaf_rn(b0[ms][3], sh, acc[ms][3]);
                acc[ms][4] = __fmaf_rn(b0[ms][4], sl, acc[ms][4]);
                acc[ms][5] = __fmaf_rn(b0[ms][5], sl, acc[ms][5]);
                acc[ms][6] = __fmaf_rn(b0[ms][6], sh, acc[ms][6]);
                acc[ms][7] = __fmaf_rn(b0[ms][7], sh, acc[ms][7]);
            }
        }
        __syncthreads();
    }
}

// Dynamic SMEM = 54,272 B (lut8[2048] + x_scale[128] + sv[128] + dsu[128] + g_bf16[128*128] + buf[128*36 u32]).
// Grid: (moe_ni / 128, max_tiles_128, 1), Block: 256 (1 CTA/SM, 255 regs/thr -> 0 spills).
extern "C" __global__ __launch_bounds__(256, 1) void tfq5_moe_gu_swiglu_wide_fp8_bm128_b(
        const uint32_t* __restrict__ gt_w,
        const uint16_t* __restrict__ gt_sc,
        const uint16_t* __restrict__ gt_sv,
        const uint32_t* __restrict__ up_w,
        const uint16_t* __restrict__ up_sc,
        const uint16_t* __restrict__ up_sv,
        const uint16_t* __restrict__ dn_su,
        const uint8_t* __restrict__ lut_e4m3,
        const uint32_t* __restrict__ gt_fp8,
        const float* __restrict__ gt_sc_in,
        const uint32_t* __restrict__ up_fp8,
        const float* __restrict__ up_sc_in,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        uint32_t* __restrict__ act_fp8,
        float* __restrict__ act_sc,
        const unsigned long long* __restrict__ gt_word_offs,
        const unsigned long long* __restrict__ up_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ gt_rx2,
        const uint8_t* __restrict__ up_rx2) {
    const int nbr = moe_ni >> 7;
    const int br  = (int)blockIdx.x;
    if (br >= nbr) return;
    const int tid_tile = (int)blockIdx.y;
    if (tid_tile >= total_tiles[0]) return;

    extern __shared__ __align__(16) unsigned char sm_raw[];
    uint8_t*       sm_lut8  = sm_raw + 0;                              // 2048 B
    float*         sm_xsc   = reinterpret_cast<float*>(sm_raw + 2048); // 512 B
    uint16_t*      sm_sv    = reinterpret_cast<uint16_t*>(sm_raw + 2560); // 256 B
    uint16_t*      sm_dsu   = reinterpret_cast<uint16_t*>(sm_raw + 2816); // 256 B
    __nv_bfloat16* sm_gbf16 = reinterpret_cast<__nv_bfloat16*>(sm_raw + 3072); // 32768 B
    uint32_t*      sm_a     = reinterpret_cast<uint32_t*>(sm_raw + 35840);     // 18432 B
    float*         sm_out   = reinterpret_cast<float*>(sm_raw + 35840);        // 8192 B (aliased)

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut8[i] = __ldg(&lut_e4m3[i]);

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    if (cnt <= 0) return;
    const int nbc = hidden >> 7;
    const int off128 = br * 128;

    float acc[8][8];
    #pragma unroll
    for (int ms = 0; ms < 8; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    {
        const uint32_t* W_e  = gt_w  + (size_t)gt_word_offs[e];
        const uint16_t* sc_e = gt_sc + (size_t)e * nbr * nbc;
        GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&gt_rx2[e]), tfq5_wide_fp8_gemm_body_bm128<R__>(
            W_e, sc_e, gt_fp8, gt_sc_in, sm_lut8, sm_xsc, sm_a, acc, p0, cnt, hidden, br));
    }

    if (tid < 128u) sm_sv[tid] = __ldg(&gt_sv[(size_t)e * moe_ni + off128 + (int)tid]);
    __syncthreads();
    const float gsv0 = __half2float(*reinterpret_cast<const __half*>(&sm_sv[lane +  0u]));
    const float gsv1 = __half2float(*reinterpret_cast<const __half*>(&sm_sv[lane + 32u]));
    const float gsv2 = __half2float(*reinterpret_cast<const __half*>(&sm_sv[lane + 64u]));
    const float gsv3 = __half2float(*reinterpret_cast<const __half*>(&sm_sv[lane + 96u]));

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;

    #pragma unroll
    for (int ms = 0; ms < 8; ++ms) {
        const int base_m = ms * 16;
        if (base_m >= cnt) break;
        const int sub_cnt = min(16, cnt - base_m);
        if ((int)r_lo < sub_cnt) {
            float* p = sm_out + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = sm_out + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)warp; m < sub_cnt; m += 8) {
            const float* ys = sm_out + m * 128;
            float4 g = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq5_fwht128_warp(g);
            __nv_bfloat16* gd = sm_gbf16 + (base_m + m) * 128;
            gd[lane +  0u] = __float2bfloat16_rn(__fmul_rn(g.x, gsv0));
            gd[lane + 32u] = __float2bfloat16_rn(__fmul_rn(g.y, gsv1));
            gd[lane + 64u] = __float2bfloat16_rn(__fmul_rn(g.z, gsv2));
            gd[lane + 96u] = __float2bfloat16_rn(__fmul_rn(g.w, gsv3));
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ms = 0; ms < 8; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    {
        const uint32_t* W_e  = up_w  + (size_t)up_word_offs[e];
        const uint16_t* sc_e = up_sc + (size_t)e * nbr * nbc;
        GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&up_rx2[e]), tfq5_wide_fp8_gemm_body_bm128<R__>(
            W_e, sc_e, up_fp8, up_sc_in, sm_lut8, sm_xsc, sm_a, acc, p0, cnt, hidden, br));
    }

    if (tid < 128u) {
        const size_t idx = (size_t)e * moe_ni + off128 + (int)tid;
        sm_sv[tid]  = __ldg(&up_sv[idx]);
        sm_dsu[tid] = __ldg(&dn_su[idx]);
    }
    __syncthreads();
    const float usv0 = __half2float(*reinterpret_cast<const __half*>(&sm_sv[lane +  0u]));
    const float usv1 = __half2float(*reinterpret_cast<const __half*>(&sm_sv[lane + 32u]));
    const float usv2 = __half2float(*reinterpret_cast<const __half*>(&sm_sv[lane + 64u]));
    const float usv3 = __half2float(*reinterpret_cast<const __half*>(&sm_sv[lane + 96u]));
    const float dsu0 = __half2float(*reinterpret_cast<const __half*>(&sm_dsu[lane +  0u]));
    const float dsu1 = __half2float(*reinterpret_cast<const __half*>(&sm_dsu[lane + 32u]));
    const float dsu2 = __half2float(*reinterpret_cast<const __half*>(&sm_dsu[lane + 64u]));
    const float dsu3 = __half2float(*reinterpret_cast<const __half*>(&sm_dsu[lane + 96u]));

    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;
    const int stride_u32 = moe_ni >> 2;

    #pragma unroll
    for (int ms = 0; ms < 8; ++ms) {
        const int base_m = ms * 16;
        if (base_m >= cnt) break;
        const int sub_cnt = min(16, cnt - base_m);
        if ((int)r_lo < sub_cnt) {
            float* p = sm_out + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = sm_out + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)warp; m < sub_cnt; m += 8) {
            float* ys = sm_out + m * 128;
            float4 u = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq5_fwht128_warp(u);
            const __nv_bfloat16* gp = sm_gbf16 + (base_m + m) * 128;
            const float g0 = __bfloat162float(gp[lane +  0u]);
            const float g1 = __bfloat162float(gp[lane + 32u]);
            const float g2 = __bfloat162float(gp[lane + 64u]);
            const float g3 = __bfloat162float(gp[lane + 96u]);

            float4 z;
            z.x = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g0, __fmul_rn(u.x, usv0)))), dsu0);
            z.y = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g1, __fmul_rn(u.y, usv1)))), dsu1);
            z.z = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g2, __fmul_rn(u.z, usv2)))), dsu2);
            z.w = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g3, __fmul_rn(u.w, usv3)))), dsu3);
            tfq5_fwht128_warp(z);

            float am = tfq5_warp_max(fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w))));
            const float sc_o  = (am > 1e-30f) ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f;
            const float inv_o = (am > 1e-30f) ? __fdiv_rn(448.0f, am) : 0.0f;
            const size_t pair_idx = (size_t)(p0 + base_m + m);
            if (lane == 0u) act_sc[pair_idx * (size_t)nbr + (size_t)br] = sc_o;
            ys[lane +  0u] = __fmul_rn(z.x, inv_o);
            ys[lane + 32u] = __fmul_rn(z.y, inv_o);
            ys[lane + 64u] = __fmul_rn(z.z, inv_o);
            ys[lane + 96u] = __fmul_rn(z.w, inv_o);
            __syncwarp();
            const float* vp = ys + tc8_l * 16u;
            const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
                make_float2(vp[2u * tt_l], vp[2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
                make_float2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]), __NV_SATFINITE, __NV_E4M3);
            act_fp8[pair_idx * (size_t)stride_u32 + (size_t)br * 32u + lane] = (uint32_t)lo | ((uint32_t)hi << 16);
            __syncwarp();
        }
        __syncthreads();
    }
}

union GbTfq5FastWideBuf128 {
    uint32_t a[128 * 36];   // 18,432 B
    float    out[16 * 128]; // 8,192 B
};

struct alignas(16) GbTfq5DnFusedWideSm128 {
    uint8_t              lut8[2048];
    float                x_scale[128];
    GbTfq5FastWideBuf128 buf; // total = 20,992 B <= 48 KiB static!
};

// Grid: (hidden / 128, max_tiles_128, 1), Block: 256 (1 CTA/SM, 255 regs/thr -> 0 spills).
extern "C" __global__ __launch_bounds__(256, 1) void tfq5_moe_down_wide_fp8_bm128_bf16_b(
        const uint32_t* __restrict__ dn_w,
        const uint16_t* __restrict__ dn_sc,
        const uint16_t* __restrict__ dn_sv,
        const uint8_t* __restrict__ lut_e4m3,
        const uint32_t* __restrict__ act_fp8,
        const float* __restrict__ act_sc,
        const int* __restrict__ sorted_tok,
        const float* __restrict__ sorted_wt,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        __nv_bfloat16* __restrict__ out_bf16,
        const unsigned long long* __restrict__ dn_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ dn_rx2) {
    const int br  = (int)blockIdx.x;
    const int nbr = hidden >> 7;
    if (br >= nbr) return;
    const int tid_tile = (int)blockIdx.y;
    if (tid_tile >= total_tiles[0]) return;

    __shared__ GbTfq5DnFusedWideSm128 sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut8[i] = __ldg(&lut_e4m3[i]);

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    if (cnt <= 0) return;
    const int nbc = moe_ni >> 7;

    const uint32_t* W_e  = dn_w  + (size_t)dn_word_offs[e];
    const uint16_t* sc_e = dn_sc + (size_t)e * nbr * nbc;
    const uint16_t* sv_e = dn_sv + (size_t)e * hidden + br * 128;

    float acc[8][8];
    #pragma unroll
    for (int ms = 0; ms < 8; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&dn_rx2[e]), tfq5_wide_fp8_gemm_body_bm128<R__>(
        W_e, sc_e, act_fp8, act_sc, sm.lut8, sm.x_scale, sm.buf.a, acc, p0, cnt, moe_ni, br));

    const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane +  0u]));
    const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 32u]));
    const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 64u]));
    const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 96u]));

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;
    const int off128 = br * 128;
    const bool is_odd = (lane & 1u) != 0u;
    const uint32_t pair_off_a = (is_odd ? 16u : 0u) + (lane >> 1);
    const uint32_t pair_off_b = (is_odd ? 48u : 32u) + (lane >> 1);

    #pragma unroll
    for (int ms = 0; ms < 8; ++ms) {
        const int base_m = ms * 16;
        if (base_m >= cnt) break;
        const int sub_cnt = min(16, cnt - base_m);
        if ((int)r_lo < sub_cnt) {
            float* p = sm.buf.out + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = sm.buf.out + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)warp; m < sub_cnt; m += 8) {
            const float* ys = sm.buf.out + m * 128;
            float4 y = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq5_fwht128_warp(y);
            const int pair = p0 + base_m + m;
            const int tok  = sorted_tok[pair];
            const float rw = sorted_wt[pair];
            const float y0 = __fmul_rn(__fmul_rn(y.x, sv0), rw);
            const float y1 = __fmul_rn(__fmul_rn(y.y, sv1), rw);
            const float y2 = __fmul_rn(__fmul_rn(y.z, sv2), rw);
            const float y3 = __fmul_rn(__fmul_rn(y.w, sv3), rw);

            const float o0 = __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
            const float o1 = __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
            const float o2 = __shfl_xor_sync(0xFFFFFFFFu, y2, 1);
            const float o3 = __shfl_xor_sync(0xFFFFFFFFu, y3, 1);

            const __nv_bfloat162 pA = is_odd ? __floats2bfloat162_rn(o1, y1) : __floats2bfloat162_rn(y0, o0);
            const __nv_bfloat162 pB = is_odd ? __floats2bfloat162_rn(o3, y3) : __floats2bfloat162_rn(y2, o2);
            const uint32_t uA = *reinterpret_cast<const uint32_t*>(&pA);
            const uint32_t uB = *reinterpret_cast<const uint32_t*>(&pB);
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_bf16 + (size_t)tok * (size_t)hidden + off128);
            asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + pair_off_a), "r"(uA) : "memory");
            asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + pair_off_b), "r"(uB) : "memory");
        }
        __syncthreads();
    }
}

// =============================================================================
// 8. TFQ6-E2M1 Native Blackwell SM121a `mxf4nvf4` (`m16n8k64`) Wide MoE Prefill
//    (arXiv 2612.11878 App. A.6 — gain-matched `lut_e2m1` + per-32 UE4M3 A scales):
//    - 2x peak Tensor-Core math rate vs `mxf8f6f4` FP8 (`m16n8k64` vs `m16n8k32`)
//    - 45.5% lower activation DRAM traffic (`64 B + 4 B sf4 + 4 B sc` vs `128 B + 4 B`)
//    - ZERO extra live registers vs `wide_fp8` (0 `.local` stack spills!)
//    - ZERO shuffle on weight B-fragment (exact match with `tfq5_extract_states_shfl`)
//    - Opt-in via `--tfq5-prefill fp4` (works on ALL existing VeloQ1/Asym-TFQ5 packs)
// =============================================================================
__device__ __forceinline__ uint32_t tfq5_cvt_e2m1x2(float lo, float hi) {
    uint32_t tmp;
    asm volatile(
        "{\n.reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n}"
        : "=r"(tmp) : "f"(lo), "f"(hi));
    return tmp & 0xFFu;
}

__device__ __forceinline__ uint8_t tfq5_e4m3_ceil(float x) {
    if (!(x > 0.0f)) return 0x00u;
    if (x >= 448.0f) return 0x7Eu;
    if (x < 0.015625f) {
        const int sm = (int)ceilf(x * 512.0f);
        return (uint8_t)(sm > 7 ? 7 : sm);
    }
    const uint32_t ur = (__float_as_uint(x) + 0x000FFFFFu) & 0xFFF00000u;
    const uint32_t e4 = ((ur >> 23) & 0xFFu) - 120u;
    const uint32_t m3 = (ur >> 20) & 7u;
    const uint32_t code = (e4 << 3) | m3;
    return (uint8_t)(code > 0x7Eu ? 0x7Eu : code);
}

__device__ __forceinline__ float tfq5_ue4m3_f(uint8_t s) {
    const uint32_t e = (s >> 3) & 0xFu, m = s & 7u;
    if (e == 0u) return (float)m * 0.001953125f;
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ uint32_t tfq5_pack2_nibs(uint32_t lo, uint32_t hi) {
    return lo + (hi << 4);
}

template <int RATE_X2>
__device__ __forceinline__ void tfq5_decode_b_e2m1_half(
        const Tfq5W<RATE_X2>& w_reg0, const Tfq5W<RATE_X2>& w_reg1,
        const uint8_t* __restrict__ sm_lut4, const GbTfq5LaneMeta<RATE_X2>& lm,
        uint32_t& b_lo, uint32_t& b_hi) {
    uint32_t st[8];
    tfq5_extract_states_shfl<RATE_X2>(w_reg0, lm, st);
    const uint32_t l0 = tfq5_pack2_nibs(sm_lut4[(st[0] * 0x61C88647u) >> 21], sm_lut4[(st[1] * 0x61C88647u) >> 21]);
    const uint32_t l1 = tfq5_pack2_nibs(sm_lut4[(st[2] * 0x61C88647u) >> 21], sm_lut4[(st[3] * 0x61C88647u) >> 21]);
    const uint32_t h0 = tfq5_pack2_nibs(sm_lut4[(st[4] * 0x61C88647u) >> 21], sm_lut4[(st[5] * 0x61C88647u) >> 21]);
    const uint32_t h1 = tfq5_pack2_nibs(sm_lut4[(st[6] * 0x61C88647u) >> 21], sm_lut4[(st[7] * 0x61C88647u) >> 21]);
    tfq5_extract_states_shfl<RATE_X2>(w_reg1, lm, st);
    const uint32_t l2 = tfq5_pack2_nibs(sm_lut4[(st[0] * 0x61C88647u) >> 21], sm_lut4[(st[1] * 0x61C88647u) >> 21]);
    const uint32_t l3 = tfq5_pack2_nibs(sm_lut4[(st[2] * 0x61C88647u) >> 21], sm_lut4[(st[3] * 0x61C88647u) >> 21]);
    const uint32_t h2 = tfq5_pack2_nibs(sm_lut4[(st[4] * 0x61C88647u) >> 21], sm_lut4[(st[5] * 0x61C88647u) >> 21]);
    const uint32_t h3 = tfq5_pack2_nibs(sm_lut4[(st[6] * 0x61C88647u) >> 21], sm_lut4[(st[7] * 0x61C88647u) >> 21]);
    b_lo = tfq5_pack4_u8(l0, l1, l2, l3);
    b_hi = tfq5_pack4_u8(h0, h1, h2, h3);
}

__device__ __forceinline__ uint32_t tfq5_pack4_nibs(
        uint32_t n0, uint32_t n1, uint32_t n2, uint32_t n3) {
    return n0 | (n1 << 4) | (n2 << 8) | (n3 << 12);
}

template <int RATE_X2>
__device__ __forceinline__ void tfq5_decode_b_e2m1_half_lane(
        const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1,
        const uint8_t* __restrict__ sm_lut4, uint32_t lane,
        uint32_t& b_lo, uint32_t& b_hi) {
    constexpr uint32_t KE = static_cast<uint32_t>(RATE_X2) >> 1;
    constexpr uint32_t KO = (static_cast<uint32_t>(RATE_X2) + 1u) >> 1;
    const uint32_t b0 = 16u + 4u * lane * static_cast<uint32_t>(RATE_X2) + KE;
    const uint32_t off = b0 & 31u;
    auto dec_one = [&](const uint32_t* wp, uint32_t& o_lo, uint32_t& o_hi) {
        uint32_t t0, t1, t2;
        tfq5_load_lane_words<RATE_X2>(wp, lane, t0, t1, t2);
        const uint32_t hi32 = __funnelshift_l(t1, t0, off);
        const uint32_t lo32 = __funnelshift_l(t2, t1, off);
        const uint64_t bits = (static_cast<uint64_t>(hi32) << 32) | static_cast<uint64_t>(lo32);
        const uint32_t s0 = static_cast<uint32_t>((bits >> (48u - 0u * static_cast<uint32_t>(RATE_X2))) & 0xFFFFull);
        const uint32_t s1 = static_cast<uint32_t>((bits >> (48u - 0u * static_cast<uint32_t>(RATE_X2) - KO)) & 0xFFFFull);
        const uint32_t s2 = static_cast<uint32_t>((bits >> (48u - 1u * static_cast<uint32_t>(RATE_X2))) & 0xFFFFull);
        const uint32_t s3 = static_cast<uint32_t>((bits >> (48u - 1u * static_cast<uint32_t>(RATE_X2) - KO)) & 0xFFFFull);
        const uint32_t s4 = static_cast<uint32_t>((bits >> (48u - 2u * static_cast<uint32_t>(RATE_X2))) & 0xFFFFull);
        const uint32_t s5 = static_cast<uint32_t>((bits >> (48u - 2u * static_cast<uint32_t>(RATE_X2) - KO)) & 0xFFFFull);
        const uint32_t s6 = static_cast<uint32_t>((bits >> (48u - 3u * static_cast<uint32_t>(RATE_X2))) & 0xFFFFull);
        const uint32_t s7 = static_cast<uint32_t>((bits >> (48u - 3u * static_cast<uint32_t>(RATE_X2) - KO)) & 0xFFFFull);
        o_lo = tfq5_pack4_nibs(
            sm_lut4[(s0 * 0x61C88647u) >> 21], sm_lut4[(s1 * 0x61C88647u) >> 21],
            sm_lut4[(s2 * 0x61C88647u) >> 21], sm_lut4[(s3 * 0x61C88647u) >> 21]);
        o_hi = tfq5_pack4_nibs(
            sm_lut4[(s4 * 0x61C88647u) >> 21], sm_lut4[(s5 * 0x61C88647u) >> 21],
            sm_lut4[(s6 * 0x61C88647u) >> 21], sm_lut4[(s7 * 0x61C88647u) >> 21]);
    };
    uint32_t lo0, hi0, lo1, hi1;
    dec_one(w0, lo0, hi0);
    dec_one(w1, lo1, hi1);
    b_lo = lo0 | (lo1 << 16);
    b_hi = hi0 | (hi1 << 16);
}

// Full 4x-rate (2x vs FP8) SM121a NVFP4 MMA pair (16x16x64) via `kind::mxf4nvf4.scale_vec::4X.ue4m3`.
__device__ __forceinline__ void tfq5_mma_mx4_16x16x64(
        float (&d)[8], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0_lo, uint32_t b1_lo, uint32_t b0_hi, uint32_t b1_hi,
        uint32_t sfa) {
    const uint32_t unit_sfb = 0x38383838u; // UE4M3 = 1.0f
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3}, %16, {0,0}, %17, {0,0};\n"
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7}, %16, {0,0}, %17, {0,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi),
          "r"(sfa), "r"(unit_sfb));
}

// Quantize & pack 128 FWHT-rotated activations (held across a warp as `v.x/y/z/w`) into
// 16 pre-swizzled `u32` E2M1 words (`64 B`), 1 per-32 packed `UE4M3` `sf4`, and 1 FP32 `blk_sc`.
__device__ __forceinline__ void tfq5_quant_pack_fp4_128(
        const float4& v, float* __restrict__ wrow,
        uint32_t* __restrict__ dst_fp4_row_bc,
        float* __restrict__ dst_sc,
        uint32_t* __restrict__ dst_sf4,
        uint32_t lane, bool streaming_store) {
    const float am0 = tfq5_warp_max(fabsf(v.x));
    const float am1 = tfq5_warp_max(fabsf(v.y));
    const float am2 = tfq5_warp_max(fabsf(v.z));
    const float am3 = tfq5_warp_max(fabsf(v.w));
    const float am128 = fmaxf(fmaxf(am0, am1), fmaxf(am2, am3));
    const float blk_sc  = (am128 > 1e-30f) ? __fmul_rn(am128, 1.0f / (6.0f * 440.0f)) : 1.0f;
    const float inv_blk = (am128 > 1e-30f) ? __fdiv_rn(6.0f * 440.0f, am128) : 0.0f;
    const float inv_blk_div6 = __fmul_rn(inv_blk, 1.0f / 6.0f);
    const uint8_t s0 = tfq5_e4m3_ceil(__fmul_rn(am0, inv_blk_div6));
    const uint8_t s1 = tfq5_e4m3_ceil(__fmul_rn(am1, inv_blk_div6));
    const uint8_t s2 = tfq5_e4m3_ceil(__fmul_rn(am2, inv_blk_div6));
    const uint8_t s3 = tfq5_e4m3_ceil(__fmul_rn(am3, inv_blk_div6));
    if (lane == 0u) {
        const uint32_t sf4 = (uint32_t)s0 | ((uint32_t)s1 << 8)
                           | ((uint32_t)s2 << 16) | ((uint32_t)s3 << 24);
        if (streaming_store) {
            __stcs(dst_sc, blk_sc);
            __stcs(dst_sf4, sf4);
        } else {
            *dst_sc  = blk_sc;
            *dst_sf4 = sf4;
        }
    }
    const float inv0 = (s0 == 0u) ? 0.0f : __fmul_rn(inv_blk, __frcp_rn(tfq5_ue4m3_f(s0)));
    const float inv1 = (s1 == 0u) ? 0.0f : __fmul_rn(inv_blk, __frcp_rn(tfq5_ue4m3_f(s1)));
    const float inv2 = (s2 == 0u) ? 0.0f : __fmul_rn(inv_blk, __frcp_rn(tfq5_ue4m3_f(s2)));
    const float inv3 = (s3 == 0u) ? 0.0f : __fmul_rn(inv_blk, __frcp_rn(tfq5_ue4m3_f(s3)));
    wrow[lane +  0u] = __fmul_rn(v.x, inv0);
    wrow[lane + 32u] = __fmul_rn(v.y, inv1);
    wrow[lane + 64u] = __fmul_rn(v.z, inv2);
    wrow[lane + 96u] = __fmul_rn(v.w, inv3);
    __syncwarp();
    const uint32_t tc8_l = lane >> 2, tt_l = lane & 3u;
    const float* vp = wrow + tc8_l * 16u;
    const uint32_t b0 = tfq5_cvt_e2m1x2(vp[2u * tt_l], vp[2u * tt_l + 1u]);
    const uint32_t b1 = tfq5_cvt_e2m1x2(vp[8u + 2u * tt_l], vp[8u + 2u * tt_l + 1u]);
    const uint32_t u16_lo = b0 | (b1 << 8);
    const uint32_t u16_hi = __shfl_xor_sync(0xFFFFFFFFu, u16_lo, 4);
    if ((tc8_l & 1u) == 0u) {
        const uint32_t q = tc8_l >> 1;
        const uint32_t word = u16_lo | (u16_hi << 16);
        if (streaming_store) {
            __stcs(&dst_fp4_row_bc[q * 4u + tt_l], word);
        } else {
            dst_fp4_row_bc[q * 4u + tt_l] = word;
        }
    }
    __syncwarp();
}

// Zero-SMEM, vectorized per-32 UE4M3 + pre-swizzled E2M1 quant-pack for contiguous `v = x[4*lane + 0..3]`.
// Eliminates `sm_row` SMEM round-trip, cuts warp shuffles 20 -> 5, and writes 4x 128-bit `uint4` stores.
__device__ __forceinline__ void tfq5_quant_pack_fp4_128_contig(
        const float4& v,
        uint32_t* __restrict__ dst_fp4_row_bc,
        float* __restrict__ dst_sc,
        uint32_t* __restrict__ dst_sf4,
        uint32_t lane, bool streaming_store) {
    float am_q = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    am_q = fmaxf(am_q, __shfl_xor_sync(0xFFFFFFFFu, am_q, 4));
    am_q = fmaxf(am_q, __shfl_xor_sync(0xFFFFFFFFu, am_q, 2));
    am_q = fmaxf(am_q, __shfl_xor_sync(0xFFFFFFFFu, am_q, 1));
    float am128 = fmaxf(am_q, __shfl_xor_sync(0xFFFFFFFFu, am_q, 8));
    am128 = fmaxf(am128, __shfl_xor_sync(0xFFFFFFFFu, am128, 16));
    const float blk_sc  = (am128 > 1e-30f) ? __fmul_rn(am128, 1.0f / (6.0f * 440.0f)) : 1.0f;
    const float inv_blk = (am128 > 1e-30f) ? __fdiv_rn(6.0f * 440.0f, am128) : 0.0f;
    const uint8_t s_q = tfq5_e4m3_ceil(__fmul_rn(am_q, __fmul_rn(inv_blk, 1.0f / 6.0f)));
    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, (uint32_t)s_q, 0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, (uint32_t)s_q, 8);
    const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, (uint32_t)s_q, 16);
    const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, (uint32_t)s_q, 24);
    if (lane == 0u) {
        const uint32_t sf4 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        if (streaming_store) {
            __stcs(dst_sc, blk_sc);
            __stcs(dst_sf4, sf4);
        } else {
            *dst_sc  = blk_sc;
            *dst_sf4 = sf4;
        }
    }
    const float inv_q = (s_q == 0u) ? 0.0f : __fmul_rn(inv_blk, __frcp_rn(tfq5_ue4m3_f(s_q)));
    const uint32_t b_lo = tfq5_cvt_e2m1x2(__fmul_rn(v.x, inv_q), __fmul_rn(v.y, inv_q));
    const uint32_t b_hi = tfq5_cvt_e2m1x2(__fmul_rn(v.z, inv_q), __fmul_rn(v.w, inv_q));
    const uint32_t p0 = b_lo | (b_hi << 8);
    const uint32_t p2 = __shfl_xor_sync(0xFFFFFFFFu, p0, 2);
    const uint32_t w_even_lo = (p0 & 0xFFu) | ((p2 & 0xFFu) << 8);
    const uint32_t w_odd_lo  = (p0 >> 8)    | ((p2 >> 8) << 8);
    const uint32_t w_even_hi = __shfl_xor_sync(0xFFFFFFFFu, w_even_lo, 4);
    const uint32_t w_odd_hi  = __shfl_xor_sync(0xFFFFFFFFu, w_odd_lo, 4);
    const uint32_t word_even = w_even_lo | (w_even_hi << 16);
    const uint32_t word_odd  = w_odd_lo  | (w_odd_hi << 16);
    const uint32_t word2 = __shfl_xor_sync(0xFFFFFFFFu, word_even, 1);
    const uint32_t word3 = __shfl_xor_sync(0xFFFFFFFFu, word_odd, 1);
    if ((lane & 7u) == 0u) {
        const uint32_t q = lane >> 3;
        const uint4 out4 = make_uint4(word_even, word_odd, word2, word3);
        if (streaming_store) {
            __stcs(reinterpret_cast<uint4*>(&dst_fp4_row_bc[q * 4u]), out4);
        } else {
            *reinterpret_cast<uint4*>(&dst_fp4_row_bc[q * 4u]) = out4;
        }
    }
}

// 8a. Pre-rotate `x * {gt_su, up_su} -> FWHT-128 -> per-32 UE4M3 + pre-swizzled E2M1` ONCE per (tile, bc)!
//     Vectorized 64-bit loads + zero-SMEM contiguous FWHT-128 + 128-bit streaming stores.
//     Grid: (max_tiles, nbc, 1), Block: 256.
extern "C" __global__ __launch_bounds__(256) void tfq5_moe_prep_gu_fp4_b(
        const __nv_bfloat16* __restrict__ x_bf16,
        const uint16_t* __restrict__ gt_su,
        const uint16_t* __restrict__ up_su,
        const int* __restrict__ sorted_tok,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        uint32_t* __restrict__ gt_fp4,
        float* __restrict__ gt_sc_out,
        uint32_t* __restrict__ gt_sf4_out,
        uint32_t* __restrict__ up_fp4,
        float* __restrict__ up_sc_out,
        uint32_t* __restrict__ up_sf4_out,
        int hidden) {
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int nbc = hidden >> 7;
    const int bc = (int)blockIdx.y;
    if (bc >= nbc) return;

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;

    __shared__ int      sm_tok[128];
    __shared__ uint16_t sm_gsu[128];
    __shared__ uint16_t sm_usu[128];

    if ((int)tid < cnt) sm_tok[tid] = sorted_tok[p0 + (int)tid];
    if (tid < 128u) {
        const size_t off = (size_t)e * hidden + bc * 128 + (int)tid;
        sm_gsu[tid] = __ldg(&gt_su[off]);
        sm_usu[tid] = __ldg(&up_su[off]);
    }
    __syncthreads();

    const uint2 gsu_u2 = *reinterpret_cast<const uint2*>(&sm_gsu[lane * 4u]);
    const __half2 g01 = *reinterpret_cast<const __half2*>(&gsu_u2.x);
    const __half2 g23 = *reinterpret_cast<const __half2*>(&gsu_u2.y);
    const float g0 = __low2float(g01), g1 = __high2float(g01);
    const float g2 = __low2float(g23), g3 = __high2float(g23);

    const uint2 usu_u2 = *reinterpret_cast<const uint2*>(&sm_usu[lane * 4u]);
    const __half2 u01 = *reinterpret_cast<const __half2*>(&usu_u2.x);
    const __half2 u23 = *reinterpret_cast<const __half2*>(&usu_u2.y);
    const float u0 = __low2float(u01), u1 = __high2float(u01);
    const float u2 = __low2float(u23), u3 = __high2float(u23);

    const int stride_u32 = hidden >> 3; // 16 u32 per 128 elements

    for (int m = (int)warp; m < cnt; m += 8) {
        const int pair = p0 + m;
        const int tok  = sm_tok[m];
        const __nv_bfloat16* xr = x_bf16 + (size_t)tok * hidden + bc * 128;
        const uint2 rx = __ldg(reinterpret_cast<const uint2*>(xr + lane * 4u));
        const __nv_bfloat162 x01 = *reinterpret_cast<const __nv_bfloat162*>(&rx.x);
        const __nv_bfloat162 x23 = *reinterpret_cast<const __nv_bfloat162*>(&rx.y);
        const float x0 = __low2float(x01), x1 = __high2float(x01);
        const float x2 = __low2float(x23), x3 = __high2float(x23);
        const size_t sc_idx = (size_t)pair * nbc + bc;
        const size_t a_off  = (size_t)pair * stride_u32 + bc * 16;

        {
            float4 v = make_float4(__fmul_rn(x0, g0), __fmul_rn(x1, g1), __fmul_rn(x2, g2), __fmul_rn(x3, g3));
            tfq5_fwht128_warp(v);
            tfq5_quant_pack_fp4_128_contig(v, gt_fp4 + a_off, gt_sc_out + sc_idx, gt_sf4_out + sc_idx, lane, true);
        }
        {
            float4 v = make_float4(__fmul_rn(x0, u0), __fmul_rn(x1, u1), __fmul_rn(x2, u2), __fmul_rn(x3, u3));
            tfq5_fwht128_warp(v);
            tfq5_quant_pack_fp4_128_contig(v, up_fp4 + a_off, up_sc_out + sc_idx, up_sf4_out + sc_idx, lane, true);
        }
    }
}

union GbTfq5FastWideFp4Buf {
    uint32_t a[2][64 * 20]; // 10,240 B (double-buffered cp.async sm_a, 0 bank conflicts!)
    float    out[16 * 128]; //  8,192 B (4-pass epilogue)
};

struct alignas(16) GbTfq5GuFusedWideFp4Sm {
    uint8_t              lut4[2048];
    float                x_scale[2][64];
    uint32_t             x_sf4[2][64];
    uint16_t             sv[128];
    uint16_t             dsu[128];
    __nv_bfloat16        g_bf16[64 * 128]; // 16,384 B (total = 30.2 KiB -> 3 CTAs/SM!)
    GbTfq5FastWideFp4Buf buf;
};

struct alignas(16) GbTfq5DnFusedWideFp4Sm {
    uint8_t              lut4[2048];
    float                x_scale[2][64];
    uint32_t             x_sf4[2][64];
    GbTfq5FastWideFp4Buf buf;              // 13.3 KiB -> 3+ CTAs/SM!
};

template <int RATE_X2>
__device__ __forceinline__ void tfq5_wide_fp4_gemm_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint32_t* __restrict__ act_fp4,
        const float* __restrict__ act_sc,
        const uint32_t* __restrict__ act_sf4,
        const uint8_t* __restrict__ sm_lut4,
        float (* __restrict__ sm_xsc)[64],
        uint32_t (* __restrict__ sm_xsf)[64],
        uint32_t (* __restrict__ sm_a)[64 * 20],
        float (&acc)[4][8],
        float lut_inv_gain,
        int p0, int cnt, int K, int br) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int nbc = K >> 7;
    const int stride_u32 = K >> 3;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t sf_row_off = g + ((t & 1u) << 3);

    for (int m = (int)warp; m < 64; m += 8) {
        if (m >= cnt) {
            if (lane == 0u) {
                sm_xsc[0][m] = 0.0f; sm_xsc[1][m] = 0.0f;
                sm_xsf[0][m] = 0u;   sm_xsf[1][m] = 0u;
            }
            if (lane < 16u) {
                sm_a[0][m * 20 + lane] = 0u;
                sm_a[1][m * 20 + lane] = 0u;
            }
        }
    }
    auto issue_bc = [&](int st, int bc) {
        if ((int)tid < cnt) {
            const size_t sc_idx = (size_t)(p0 + (int)tid) * nbc + bc;
            sm_xsc[st][tid] = act_sc[sc_idx];
            sm_xsf[st][tid] = act_sf4[sc_idx];
        }
        const int u4_i = (int)(lane & 3u);
        const int r_in_w = (int)(lane >> 2);
        const int m = (int)warp * 8 + r_in_w;
        if (m < cnt) {
            cp16_b(&sm_a[st][m * 20 + u4_i * 4],
                   &act_fp4[(size_t)(p0 + m) * stride_u32 + bc * 16 + u4_i * 4]);
        }
        cp_commit_b();
    };
    if (nbc > 0) issue_bc(0, 0);

    const uint32_t* W_rb   = W_e + (size_t)br * nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * nbc;
    GbTfq5LaneMeta<RATE_X2> lm;
    Tfq5W<RATE_X2> pf0 = tfq5_zero_w<RATE_X2>(), pf1 = tfq5_zero_w<RATE_X2>();
    if constexpr (RATE_X2 <= 8) {
        lm.init(lane);
        if (nbc > 0) {
            pf0 = tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)warp * TW, lane);
            pf1 = tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)(8u + warp) * TW, lane);
        }
    }

    for (int bc = 0; bc < nbc; ++bc) {
        const int cur = bc & 1;
        if (bc + 1 < nbc) {
            issue_bc(cur ^ 1, bc + 1);
            cp_wait_b<1>();
        } else {
            cp_wait_b<0>();
        }
        __syncthreads();
        const uint32_t* sm_ac = sm_a[cur];
        const uint32_t* sm_sf = sm_xsf[cur];

        float b0[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

        const uint32_t* W_blk = W_rb + (uint64_t)bc * (64ull * TW);
        const uint32_t* W_nxt = (bc + 1 < nbc) ? (W_blk + (64ull * TW)) : nullptr;
        #pragma unroll
        for (uint32_t tc_quad = 0u; tc_quad < 2u; ++tc_quad) {
            const uint32_t tc_base = tc_quad * 4u;
            const uint32_t q_base  = tc_quad * 8u;
            const uint32_t sf_perm = (tc_quad == 0u) ? 0x1100u : 0x3322u;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            if constexpr (RATE_X2 <= 8) {
                const Tfq5W<RATE_X2> c0 = pf0, c1 = pf1;
                pf0 = tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * (tc_base + 2u) + warp) * TW, lane);
                pf1 = tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * (tc_base + 3u) + warp) * TW, lane);
                tfq5_decode_b_e2m1_half<RATE_X2>(c0, c1, sm_lut4, lm, b0_lo, b0_hi);

                const Tfq5W<RATE_X2> c2 = pf0, c3 = pf1;
                if (tc_quad == 0u) {
                    pf0 = tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * 4u + warp) * TW, lane);
                    pf1 = tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * 5u + warp) * TW, lane);
                } else if (W_nxt != nullptr) {
                    pf0 = tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)warp * TW, lane);
                    pf1 = tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)(8u + warp) * TW, lane);
                }
                tfq5_decode_b_e2m1_half<RATE_X2>(c2, c3, sm_lut4, lm, b1_lo, b1_hi);
            } else {
                tfq5_decode_b_e2m1_half_lane<RATE_X2>(
                    W_blk + (size_t)(8u * (tc_base + 0u) + warp) * TW,
                    W_blk + (size_t)(8u * (tc_base + 1u) + warp) * TW,
                    sm_lut4, lane, b0_lo, b0_hi);
                tfq5_decode_b_e2m1_half_lane<RATE_X2>(
                    W_blk + (size_t)(8u * (tc_base + 2u) + warp) * TW,
                    W_blk + (size_t)(8u * (tc_base + 3u) + warp) * TW,
                    sm_lut4, lane, b1_lo, b1_hi);
            }
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms) {
                if (ms * 16 < cnt) {
                    const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                    const uint32_t ra1 = ra0 + 8u;
                    const uint32_t a0  = sm_ac[ra0 * 20u + q_base + t];
                    const uint32_t a1  = sm_ac[ra1 * 20u + q_base + t];
                    const uint32_t a2  = sm_ac[ra0 * 20u + q_base + 4u + t];
                    const uint32_t a3  = sm_ac[ra1 * 20u + q_base + 4u + t];
                    const uint32_t sfa = __byte_perm(sm_sf[(uint32_t)(ms * 16) + sf_row_off], 0u, sf_perm);
                    tfq5_mma_mx4_16x16x64(b0[ms], a0, a1, a2, a3, b0_lo, b1_lo, b0_hi, b1_hi, sfa);
                }
            }
        }
        const uint16_t sc_raw = __ldg(&sc_row[bc]);
        const float fsc = __fmul_rn(__half2float(*reinterpret_cast<const __half*>(&sc_raw)), lut_inv_gain);
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            if (ms * 16 < cnt) {
                const float sl = __fmul_rn(fsc, sm_xsc[cur][ms * 16 + (int)g]);
                const float sh = __fmul_rn(fsc, sm_xsc[cur][ms * 16 + (int)g + 8]);
                acc[ms][0] = __fmaf_rn(b0[ms][0], sl, acc[ms][0]);
                acc[ms][1] = __fmaf_rn(b0[ms][1], sl, acc[ms][1]);
                acc[ms][2] = __fmaf_rn(b0[ms][2], sh, acc[ms][2]);
                acc[ms][3] = __fmaf_rn(b0[ms][3], sh, acc[ms][3]);
                acc[ms][4] = __fmaf_rn(b0[ms][4], sl, acc[ms][4]);
                acc[ms][5] = __fmaf_rn(b0[ms][5], sl, acc[ms][5]);
                acc[ms][6] = __fmaf_rn(b0[ms][6], sh, acc[ms][6]);
                acc[ms][7] = __fmaf_rn(b0[ms][7], sh, acc[ms][7]);
            }
        }
        __syncthreads();
    }
}

template <int RATE_X2>
__device__ __forceinline__ void tfq5_wide_fp4_gemm_cached(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint8_t* __restrict__ sm_lut4,
        const float* __restrict__ sm_xsc_all,
        const uint32_t* __restrict__ sm_xsf_all,
        const uint32_t* __restrict__ sm_a_all,
        float (&acc)[4][8],
        float lut_inv_gain,
        int cnt, int K, int br) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int nbc = K >> 7;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t sf_row_off = g + ((t & 1u) << 3);

    const uint32_t* W_rb   = W_e + (size_t)br * nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * nbc;
    GbTfq5LaneMeta<RATE_X2> lm;
    Tfq5W<RATE_X2> pf0 = tfq5_zero_w<RATE_X2>(), pf1 = tfq5_zero_w<RATE_X2>();
    if constexpr (RATE_X2 <= 8) {
        lm.init(lane);
        if (nbc > 0) {
            pf0 = tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)warp * TW, lane);
            pf1 = tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)(8u + warp) * TW, lane);
        }
    }

    for (int bc = 0; bc < nbc; ++bc) {
        const uint32_t* sm_ac = sm_a_all   + (size_t)bc * (64 * 20);
        const float*    sm_xsc = sm_xsc_all + (size_t)bc * 64;
        const uint32_t* sm_sf = sm_xsf_all + (size_t)bc * 64;

        float b0[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

        const uint32_t* W_blk = W_rb + (uint64_t)bc * (64ull * TW);
        const uint32_t* W_nxt = (bc + 1 < nbc) ? (W_blk + (64ull * TW)) : nullptr;
        #pragma unroll
        for (uint32_t tc_quad = 0u; tc_quad < 2u; ++tc_quad) {
            const uint32_t tc_base = tc_quad * 4u;
            const uint32_t q_base  = tc_quad * 8u;
            const uint32_t sf_perm = (tc_quad == 0u) ? 0x1100u : 0x3322u;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            if constexpr (RATE_X2 <= 8) {
                const Tfq5W<RATE_X2> c0 = pf0, c1 = pf1;
                pf0 = tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * (tc_base + 2u) + warp) * TW, lane);
                pf1 = tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * (tc_base + 3u) + warp) * TW, lane);
                tfq5_decode_b_e2m1_half<RATE_X2>(c0, c1, sm_lut4, lm, b0_lo, b0_hi);

                const Tfq5W<RATE_X2> c2 = pf0, c3 = pf1;
                if (tc_quad == 0u) {
                    pf0 = tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * 4u + warp) * TW, lane);
                    pf1 = tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * 5u + warp) * TW, lane);
                } else if (W_nxt != nullptr) {
                    pf0 = tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)warp * TW, lane);
                    pf1 = tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)(8u + warp) * TW, lane);
                }
                tfq5_decode_b_e2m1_half<RATE_X2>(c2, c3, sm_lut4, lm, b1_lo, b1_hi);
            } else {
                tfq5_decode_b_e2m1_half_lane<RATE_X2>(
                    W_blk + (size_t)(8u * (tc_base + 0u) + warp) * TW,
                    W_blk + (size_t)(8u * (tc_base + 1u) + warp) * TW,
                    sm_lut4, lane, b0_lo, b0_hi);
                tfq5_decode_b_e2m1_half_lane<RATE_X2>(
                    W_blk + (size_t)(8u * (tc_base + 2u) + warp) * TW,
                    W_blk + (size_t)(8u * (tc_base + 3u) + warp) * TW,
                    sm_lut4, lane, b1_lo, b1_hi);
            }
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms) {
                if (ms * 16 < cnt) {
                    const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                    const uint32_t ra1 = ra0 + 8u;
                    const uint32_t a0  = sm_ac[ra0 * 20u + q_base + t];
                    const uint32_t a1  = sm_ac[ra1 * 20u + q_base + t];
                    const uint32_t a2  = sm_ac[ra0 * 20u + q_base + 4u + t];
                    const uint32_t a3  = sm_ac[ra1 * 20u + q_base + 4u + t];
                    const uint32_t sfa = __byte_perm(sm_sf[(uint32_t)(ms * 16) + sf_row_off], 0u, sf_perm);
                    tfq5_mma_mx4_16x16x64(b0[ms], a0, a1, a2, a3, b0_lo, b1_lo, b0_hi, b1_hi, sfa);
                }
            }
        }
        const uint16_t sc_raw = __ldg(&sc_row[bc]);
        const float fsc = __fmul_rn(__half2float(*reinterpret_cast<const __half*>(&sc_raw)), lut_inv_gain);
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            if (ms * 16 < cnt) {
                const float sl = __fmul_rn(fsc, sm_xsc[ms * 16 + (int)g]);
                const float sh = __fmul_rn(fsc, sm_xsc[ms * 16 + (int)g + 8]);
                acc[ms][0] = __fmaf_rn(b0[ms][0], sl, acc[ms][0]);
                acc[ms][1] = __fmaf_rn(b0[ms][1], sl, acc[ms][1]);
                acc[ms][2] = __fmaf_rn(b0[ms][2], sh, acc[ms][2]);
                acc[ms][3] = __fmaf_rn(b0[ms][3], sh, acc[ms][3]);
                acc[ms][4] = __fmaf_rn(b0[ms][4], sl, acc[ms][4]);
                acc[ms][5] = __fmaf_rn(b0[ms][5], sl, acc[ms][5]);
                acc[ms][6] = __fmaf_rn(b0[ms][6], sh, acc[ms][6]);
                acc[ms][7] = __fmaf_rn(b0[ms][7], sh, acc[ms][7]);
            }
        }
    }
}

// 8b. Fused Wide Prefill `BM=64` 4x-rate NVFP4 TC Gate + Up + FWHT + SwiGLU + `dn_su * FWHT -> E2M1`!
//     Grid: (moe_ni / 128, max_tiles, 1), Block: 256 (2 CTAs/SM, 128 regs/thr -> 0 SASS spills!).
extern "C" __global__ __launch_bounds__(256, 2) void tfq5_moe_gu_swiglu_wide_fp4_b(
        const uint32_t* __restrict__ gt_w,
        const uint16_t* __restrict__ gt_sc,
        const uint16_t* __restrict__ gt_sv,
        const uint32_t* __restrict__ up_w,
        const uint16_t* __restrict__ up_sc,
        const uint16_t* __restrict__ up_sv,
        const uint16_t* __restrict__ dn_su,
        const uint8_t* __restrict__ lut_e2m1,
        const uint32_t* __restrict__ gt_fp4,
        const float* __restrict__ gt_sc_in,
        const uint32_t* __restrict__ gt_sf4_in,
        const uint32_t* __restrict__ up_fp4,
        const float* __restrict__ up_sc_in,
        const uint32_t* __restrict__ up_sf4_in,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        uint32_t* __restrict__ act_fp4,
        float* __restrict__ act_sc,
        uint32_t* __restrict__ act_sf4,
        const unsigned long long* __restrict__ gt_word_offs,
        const unsigned long long* __restrict__ up_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ gt_rx2,
        const uint8_t* __restrict__ up_rx2,
        float lut_inv_gain) {
    const int nbr = moe_ni >> 7;
    const int br  = (int)blockIdx.x;
    if (br >= nbr) return;
    const int tid_tile = (int)blockIdx.y;
    if (tid_tile >= total_tiles[0]) return;

    __shared__ GbTfq5GuFusedWideFp4Sm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut4[i] = __ldg(&lut_e2m1[i]);

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    if (cnt <= 0) return;
    const int nbc = hidden >> 7;
    const int off128 = br * 128;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    {
        const uint32_t* W_e  = gt_w  + (size_t)gt_word_offs[e];
        const uint16_t* sc_e = gt_sc + (size_t)e * nbr * nbc;
        GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&gt_rx2[e]), tfq5_wide_fp4_gemm_body<R__>(
            W_e, sc_e, gt_fp4, gt_sc_in, gt_sf4_in, sm.lut4, sm.x_scale, sm.x_sf4, sm.buf.a, acc, lut_inv_gain, p0, cnt, hidden, br));
    }

    if (tid < 128u) sm.sv[tid] = __ldg(&gt_sv[(size_t)e * moe_ni + off128 + (int)tid]);
    __syncthreads();
    const uint2 gsv_u2 = *reinterpret_cast<const uint2*>(&sm.sv[lane * 4u]);
    const __half2 gsv01 = *reinterpret_cast<const __half2*>(&gsv_u2.x);
    const __half2 gsv23 = *reinterpret_cast<const __half2*>(&gsv_u2.y);
    const float gsv0 = __low2float(gsv01), gsv1 = __high2float(gsv01);
    const float gsv2 = __low2float(gsv23), gsv3 = __high2float(gsv23);

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int base_m = ms * 16;
        if (base_m >= cnt) break;
        const int sub_cnt = min(16, cnt - base_m);
        if ((int)r_lo < sub_cnt) {
            float* p = sm.buf.out + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = sm.buf.out + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)warp; m < sub_cnt; m += 8) {
            const float* ys = sm.buf.out + m * 128;
            float4 g = *reinterpret_cast<const float4*>(ys + lane * 4u);
            tfq5_fwht128_warp(g);
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(__fmul_rn(g.x, gsv0), __fmul_rn(g.y, gsv1));
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(__fmul_rn(g.z, gsv2), __fmul_rn(g.w, gsv3));
            uint2* gd = reinterpret_cast<uint2*>(sm.g_bf16 + (base_m + m) * 128 + lane * 4u);
            *gd = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    {
        const uint32_t* W_e  = up_w  + (size_t)up_word_offs[e];
        const uint16_t* sc_e = up_sc + (size_t)e * nbr * nbc;
        GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&up_rx2[e]), tfq5_wide_fp4_gemm_body<R__>(
            W_e, sc_e, up_fp4, up_sc_in, up_sf4_in, sm.lut4, sm.x_scale, sm.x_sf4, sm.buf.a, acc, lut_inv_gain, p0, cnt, hidden, br));
    }

    if (tid < 128u) {
        const size_t idx = (size_t)e * moe_ni + off128 + (int)tid;
        sm.sv[tid]  = __ldg(&up_sv[idx]);
        sm.dsu[tid] = __ldg(&dn_su[idx]);
    }
    __syncthreads();
    const uint2 usv_u2 = *reinterpret_cast<const uint2*>(&sm.sv[lane * 4u]);
    const __half2 usv01 = *reinterpret_cast<const __half2*>(&usv_u2.x);
    const __half2 usv23 = *reinterpret_cast<const __half2*>(&usv_u2.y);
    const float usv0 = __low2float(usv01), usv1 = __high2float(usv01);
    const float usv2 = __low2float(usv23), usv3 = __high2float(usv23);

    const uint2 dsu_u2 = *reinterpret_cast<const uint2*>(&sm.dsu[lane * 4u]);
    const __half2 dsu01 = *reinterpret_cast<const __half2*>(&dsu_u2.x);
    const __half2 dsu23 = *reinterpret_cast<const __half2*>(&dsu_u2.y);
    const float dsu0 = __low2float(dsu01), dsu1 = __high2float(dsu01);
    const float dsu2 = __low2float(dsu23), dsu3 = __high2float(dsu23);

    const int stride_u32 = moe_ni >> 3;

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int base_m = ms * 16;
        if (base_m >= cnt) break;
        const int sub_cnt = min(16, cnt - base_m);
        if ((int)r_lo < sub_cnt) {
            float* p = sm.buf.out + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = sm.buf.out + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)warp; m < sub_cnt; m += 8) {
            const float* ys = sm.buf.out + m * 128;
            float4 u = *reinterpret_cast<const float4*>(ys + lane * 4u);
            tfq5_fwht128_warp(u);
            const uint2 gp_u2 = *reinterpret_cast<const uint2*>(sm.g_bf16 + (base_m + m) * 128 + lane * 4u);
            const __nv_bfloat162 g01 = *reinterpret_cast<const __nv_bfloat162*>(&gp_u2.x);
            const __nv_bfloat162 g23 = *reinterpret_cast<const __nv_bfloat162*>(&gp_u2.y);
            const float g0 = __low2float(g01), g1 = __high2float(g01);
            const float g2 = __low2float(g23), g3 = __high2float(g23);

            float4 z;
            z.x = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g0, __fmul_rn(u.x, usv0)))), dsu0);
            z.y = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g1, __fmul_rn(u.y, usv1)))), dsu1);
            z.z = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g2, __fmul_rn(u.z, usv2)))), dsu2);
            z.w = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g3, __fmul_rn(u.w, usv3)))), dsu3);
            tfq5_fwht128_warp(z);

            const size_t pair_idx = (size_t)(p0 + base_m + m);
            const size_t sc_idx   = pair_idx * (size_t)nbr + (size_t)br;
            tfq5_quant_pack_fp4_128_contig(
                z,
                act_fp4 + pair_idx * (size_t)stride_u32 + (size_t)br * 16u,
                act_sc + sc_idx, act_sf4 + sc_idx, lane, false);
        }
        __syncthreads();
    }
}

// 8c. Deterministic FP32-output Wide Prefill `BM=64` 4x-rate NVFP4 TC Down (`moe_yf` -> `tfq5_moe_combine_bf16_b`).
//     Grid: (max_tiles, hidden / 128, 1), Block: 256 (2 CTAs/SM, 0 spills!).
extern "C" __global__ __launch_bounds__(256, 2) void tfq5_moe_down_wide_fp4_b(
        const uint32_t* __restrict__ dn_w,
        const uint16_t* __restrict__ dn_sc,
        const uint16_t* __restrict__ dn_sv,
        const uint8_t* __restrict__ lut_e2m1,
        const uint32_t* __restrict__ act_fp4,
        const float* __restrict__ act_sc,
        const uint32_t* __restrict__ act_sf4,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        float* __restrict__ moe_yf,
        const unsigned long long* __restrict__ dn_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ dn_rx2,
        float lut_inv_gain) {
    const int tid_tile = (int)blockIdx.x;
    if (tid_tile >= total_tiles[0]) return;
    const int br  = (int)blockIdx.y;
    const int nbr = hidden >> 7;
    if (br >= nbr) return;

    __shared__ GbTfq5DnFusedWideFp4Sm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut4[i] = __ldg(&lut_e2m1[i]);

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    if (cnt <= 0) return;
    const int nbc = moe_ni >> 7;

    const uint32_t* W_e  = dn_w  + (size_t)dn_word_offs[e];
    const uint16_t* sc_e = dn_sc + (size_t)e * nbr * nbc;
    const uint16_t* sv_e = dn_sv + (size_t)e * hidden + br * 128;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&dn_rx2[e]), tfq5_wide_fp4_gemm_body<R__>(
        W_e, sc_e, act_fp4, act_sc, act_sf4, sm.lut4, sm.x_scale, sm.x_sf4, sm.buf.a, acc, lut_inv_gain, p0, cnt, moe_ni, br));

    const float sv0 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane +  0u]));
    const float sv1 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 32u]));
    const float sv2 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 64u]));
    const float sv3 = __half2float(*reinterpret_cast<const __half*>(&sv_e[lane + 96u]));

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;
    const int off128 = br * 128;

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int base_m = ms * 16;
        if (base_m >= cnt) break;
        const int sub_cnt = min(16, cnt - base_m);
        if ((int)r_lo < sub_cnt) {
            float* p = sm.buf.out + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = sm.buf.out + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)warp; m < sub_cnt; m += 8) {
            const float* ys = sm.buf.out + m * 128;
            float4 y = make_float4(ys[lane + 0u], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq5_fwht128_warp(y);
            float* dst = moe_yf + (size_t)(p0 + base_m + m) * (size_t)hidden + off128;
            dst[lane +  0u] = __fmul_rn(y.x, sv0);
            dst[lane + 32u] = __fmul_rn(y.y, sv1);
            dst[lane + 64u] = __fmul_rn(y.z, sv2);
            dst[lane + 96u] = __fmul_rn(y.w, sv3);
        }
        __syncthreads();
    }
}

// 8d. Fused Wide Prefill `BM=64` 4x-rate NVFP4 TC Down + Direct `red.relaxed.gpu.global.add.noftz.bf16x2`!
//     Grid: (hidden / 128, max_tiles, 1), Block: 256 (2 CTAs/SM, 0 spills!).
extern "C" __global__ __launch_bounds__(256, 2) void tfq5_moe_down_wide_fp4_bf16_b(
        const uint32_t* __restrict__ dn_w,
        const uint16_t* __restrict__ dn_sc,
        const uint16_t* __restrict__ dn_sv,
        const uint8_t* __restrict__ lut_e2m1,
        const uint32_t* __restrict__ act_fp4,
        const float* __restrict__ act_sc,
        const uint32_t* __restrict__ act_sf4,
        const int* __restrict__ sorted_tok,
        const float* __restrict__ sorted_wt,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        __nv_bfloat16* __restrict__ out_bf16,
        const unsigned long long* __restrict__ dn_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ dn_rx2,
        float lut_inv_gain) {
    const int br  = (int)blockIdx.x;
    const int nbr = hidden >> 7;
    if (br >= nbr) return;
    const int tid_tile = (int)blockIdx.y;
    if (tid_tile >= total_tiles[0]) return;

    __shared__ GbTfq5DnFusedWideFp4Sm sm;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm.lut4[i] = __ldg(&lut_e2m1[i]);

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    if (cnt <= 0) return;
    const int nbc = moe_ni >> 7;

    const uint32_t* W_e  = dn_w  + (size_t)dn_word_offs[e];
    const uint16_t* sc_e = dn_sc + (size_t)e * nbr * nbc;
    const uint16_t* sv_e = dn_sv + (size_t)e * hidden + br * 128;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&dn_rx2[e]), tfq5_wide_fp4_gemm_body<R__>(
        W_e, sc_e, act_fp4, act_sc, act_sf4, sm.lut4, sm.x_scale, sm.x_sf4, sm.buf.a, acc, lut_inv_gain, p0, cnt, moe_ni, br));

    const uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(&sv_e[lane * 4u]));
    const __half2 sv01 = *reinterpret_cast<const __half2*>(&sv_u2.x);
    const __half2 sv23 = *reinterpret_cast<const __half2*>(&sv_u2.y);
    const float sv0 = __low2float(sv01), sv1 = __high2float(sv01);
    const float sv2 = __low2float(sv23), sv3 = __high2float(sv23);

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;
    const int off128 = br * 128;

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int base_m = ms * 16;
        if (base_m >= cnt) break;
        const int sub_cnt = min(16, cnt - base_m);
        if ((int)r_lo < sub_cnt) {
            float* p = sm.buf.out + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = sm.buf.out + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)warp; m < sub_cnt; m += 8) {
            const float* ys = sm.buf.out + m * 128;
            float4 y = *reinterpret_cast<const float4*>(ys + lane * 4u);
            tfq5_fwht128_warp(y);
            const int pair = p0 + base_m + m;
            const int tok  = sorted_tok[pair];
            const float rw = sorted_wt[pair];
            const __nv_bfloat162 pA = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(y.x, sv0), rw), __fmul_rn(__fmul_rn(y.y, sv1), rw));
            const __nv_bfloat162 pB = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(y.z, sv2), rw), __fmul_rn(__fmul_rn(y.w, sv3), rw));
            const uint32_t uA = *reinterpret_cast<const uint32_t*>(&pA);
            const uint32_t uB = *reinterpret_cast<const uint32_t*>(&pB);
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_bf16 + (size_t)tok * (size_t)hidden + off128);
            asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + lane * 2u + 0u), "r"(uA) : "memory");
            asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + lane * 2u + 1u), "r"(uB) : "memory");
        }
        __syncthreads();
    }
}

// 8e. Multi-`br` SMEM-cached `act_fp4` Down + Direct `red.relaxed.gpu.global.add.noftz.bf16x2`!
//     Caches ALL `nbc <= 6` blocks (`5,632 B/bc` vs `9,472 B/bc` for FP8!) ONCE per CTA.
//     Grid: (ceil(nbr / br_step), max_tiles, 1), Block: 256, Dyn SMEM: 10752 + nbc * 5632.
extern "C" __global__ __launch_bounds__(256, 2) void tfq5_moe_down_wide_fp4_bf16_m_b(
        const uint32_t* __restrict__ dn_w,
        const uint16_t* __restrict__ dn_sc,
        const uint16_t* __restrict__ dn_sv,
        const uint8_t* __restrict__ lut_e2m1,
        const uint32_t* __restrict__ act_fp4,
        const float* __restrict__ act_sc,
        const uint32_t* __restrict__ act_sf4,
        const int* __restrict__ sorted_tok,
        const float* __restrict__ sorted_wt,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        __nv_bfloat16* __restrict__ out_bf16,
        const unsigned long long* __restrict__ dn_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ dn_rx2,
        int br_step,
        float lut_inv_gain) {
    const int nbr = hidden >> 7;
    const int br0 = (int)blockIdx.x * br_step;
    if (br0 >= nbr) return;
    const int tid_tile = (int)blockIdx.y;
    if (tid_tile >= total_tiles[0]) return;

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    if (cnt <= 0) return;
    const int nbc = moe_ni >> 7;
    const int stride_u32 = moe_ni >> 3;
    const int br_end = (br0 + br_step < nbr) ? (br0 + br_step) : nbr;

    extern __shared__ unsigned char smem_raw[];
    uint8_t*  sm_lut4    = smem_raw;                                          // 2,048 B
    int*      sm_tok     = reinterpret_cast<int*>(sm_lut4 + 2048);            // 256 B
    float*    sm_wt      = reinterpret_cast<float*>(sm_tok + 64);             // 256 B
    float*    sm_out     = reinterpret_cast<float*>(sm_wt + 64);              // 8,192 B (16 * 128)
    float*    sm_xsc_all = sm_out + 16 * 128;                                 // nbc * 256 B
    uint32_t* sm_xsf_all = reinterpret_cast<uint32_t*>(sm_xsc_all + nbc * 64);// nbc * 256 B
    uint32_t* sm_a_all   = sm_xsf_all + nbc * 64;                             // nbc * 5,120 B (64 * 20 * 4)

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut4[i] = __ldg(&lut_e2m1[i]);
    if ((int)tid < cnt) {
        sm_tok[tid] = sorted_tok[p0 + (int)tid];
        sm_wt[tid]  = sorted_wt[p0 + (int)tid];
    }

    const int u4_i = (int)(lane & 3u);
    const int r_in_w = (int)(lane >> 2);
    const int m = (int)warp * 8 + r_in_w;
    for (int bc = 0; bc < nbc; ++bc) {
        float*    sm_xsc = sm_xsc_all + (size_t)bc * 64;
        uint32_t* sm_xsf = sm_xsf_all + (size_t)bc * 64;
        uint32_t* sm_a   = sm_a_all   + (size_t)bc * (64 * 20);
        if (tid < 64u) {
            const size_t sc_idx = (size_t)(p0 + (int)tid) * nbc + bc;
            sm_xsc[tid] = ((int)tid < cnt) ? act_sc[sc_idx]  : 0.0f;
            sm_xsf[tid] = ((int)tid < cnt) ? act_sf4[sc_idx] : 0u;
        }
        if (m < cnt) {
            cp16_b(&sm_a[m * 20 + u4_i * 4],
                   &act_fp4[(size_t)(p0 + m) * stride_u32 + bc * 16 + u4_i * 4]);
        } else {
            *reinterpret_cast<uint4*>(&sm_a[m * 20 + u4_i * 4]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    cp_commit_b();
    cp_wait_b<0>();
    __syncthreads();

    const uint32_t* W_e  = dn_w  + (size_t)dn_word_offs[e];
    const uint16_t* sc_e = dn_sc + (size_t)e * nbr * nbc;
    const uint32_t  rx2  = (uint32_t)__ldg(&dn_rx2[e]);

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;

    for (int br = br0; br < br_end; ++br) {
        float acc[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

        GB_TFQ5_SWITCH_RATE(rx2, tfq5_wide_fp4_gemm_cached<R__>(
            W_e, sc_e, sm_lut4, sm_xsc_all, sm_xsf_all, sm_a_all, acc, lut_inv_gain, cnt, moe_ni, br));

        const uint16_t* sv_e = dn_sv + (size_t)e * hidden + br * 128;
        const uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(&sv_e[lane * 4u]));
        const __half2 sv01 = *reinterpret_cast<const __half2*>(&sv_u2.x);
        const __half2 sv23 = *reinterpret_cast<const __half2*>(&sv_u2.y);
        const float sv0 = __low2float(sv01), sv1 = __high2float(sv01);
        const float sv2 = __low2float(sv23), sv3 = __high2float(sv23);
        const int off128 = br * 128;

        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            const int base_m = ms * 16;
            if (base_m >= cnt) break;
            const int sub_cnt = min(16, cnt - base_m);
            if ((int)r_lo < sub_cnt) {
                float* p = sm_out + r_lo * 128u;
                p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
            }
            if ((int)r_hi < sub_cnt) {
                float* p = sm_out + r_hi * 128u;
                p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
            }
            __syncthreads();
            for (int m = (int)warp; m < sub_cnt; m += 8) {
                const float* ys = sm_out + m * 128;
                float4 y = *reinterpret_cast<const float4*>(ys + lane * 4u);
                tfq5_fwht128_warp(y);
                const int m_idx = base_m + m;
                const int tok   = sm_tok[m_idx];
                const float rw  = sm_wt[m_idx];
                const __nv_bfloat162 pA = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(y.x, sv0), rw), __fmul_rn(__fmul_rn(y.y, sv1), rw));
                const __nv_bfloat162 pB = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(y.z, sv2), rw), __fmul_rn(__fmul_rn(y.w, sv3), rw));
                const uint32_t uA = *reinterpret_cast<const uint32_t*>(&pA);
                const uint32_t uB = *reinterpret_cast<const uint32_t*>(&pB);
                uint32_t* dst = reinterpret_cast<uint32_t*>(out_bf16 + (size_t)tok * (size_t)hidden + off128);
                asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + lane * 2u + 0u), "r"(uA) : "memory");
                asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + lane * 2u + 1u), "r"(uB) : "memory");
            }
            __syncthreads();
        }
    }
}

// =============================================================================
// 8f. 512-Thread Cooperative-Decode `BM=128` Native `mxf4nvf4` (`m16n8k64`) Prefill!
//     - Warps 0..7  (`mw=0`) own rows `0..63`   and decode `tc_quad = 0` (`tc 0..3`)
//     - Warps 8..15 (`mw=1`) own rows `64..127` and decode `tc_quad = 1` (`tc 4..7`)
//     -> 2x fewer weight DRAM reads AND 2x fewer trellis LUT decodes + 2x TC rate
//        at full 512 threads/SM (`<= 128 regs`, 0 `.local` spills)!
//     -> Compact FP4 SMEM: `32 KiB` for Down (fits static 48 KiB!), `64.5 KiB` for GU!
// =============================================================================
struct GbTfq5Coop128Fp4Gemm {
    uint32_t a[2][128 * 20]; // 20,480 B double-buffered cp.async
    uint4    b[8][2][32];    //  8,192 B cooperative decoded E2M1 B-fragments
};

union GbTfq5FastWide128Fp4Buf {
    GbTfq5Coop128Fp4Gemm gemm;         // 28,672 B
    float                out[32 * 128];// 16,384 B (two 16x128 halves)
};

struct alignas(16) GbTfq5GuFusedWide128Fp4Sm {
    uint8_t                 lut4[2048];
    float                   x_scale[2][128];
    uint32_t                x_sf4[2][128];
    uint16_t                sv[128];
    uint16_t                dsu[128];
    __nv_bfloat16           g_bf16[128 * 128]; // 32,768 B (total = 66,048 B <= 99 KiB!)
    GbTfq5FastWide128Fp4Buf buf;
};

struct alignas(16) GbTfq5DnFusedWide128Fp4Sm {
    uint8_t                 lut4[2048];
    float                   x_scale[2][128];
    uint32_t                x_sf4[2][128];
    GbTfq5FastWide128Fp4Buf buf;               // total = 32,768 B <= 48 KiB static!
};

template <int RATE_X2>
__device__ __forceinline__ void tfq5_w128_coop_fp4_gemm_body(
        const uint32_t* __restrict__ W_e,
        const uint16_t* __restrict__ sc_e,
        const uint32_t* __restrict__ act_fp4,
        const float* __restrict__ act_sc,
        const uint32_t* __restrict__ act_sf4,
        const uint8_t* __restrict__ sm_lut4,
        float (* __restrict__ sm_xsc)[128],
        uint32_t (* __restrict__ sm_xsf)[128],
        GbTfq5Coop128Fp4Gemm& sm_g,
        float (&acc)[4][8],
        float lut_inv_gain,
        int p0, int cnt, int K, int br) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const int nbc = K >> 7;
    const int stride_u32 = K >> 3;
    const uint32_t tid = threadIdx.x, w16 = tid >> 5, lane = tid & 31u;
    const uint32_t mw = w16 >> 3; // 0..1 (rows 0..63 vs 64..127)
    const uint32_t nw = w16 & 7u; // 0..7 (16 output cols each)
    const uint32_t g  = lane >> 2, t = lane & 3u;
    const uint32_t tc0 = mw * 4u;
    const uint32_t sf_row_off = g + ((t & 1u) << 3);

    for (int m = (int)w16; m < 128; m += 16) {
        if (m >= cnt) {
            if (lane == 0u) {
                sm_xsc[0][m] = 0.0f; sm_xsc[1][m] = 0.0f;
                sm_xsf[0][m] = 0u;   sm_xsf[1][m] = 0u;
            }
            if (lane < 16u) {
                sm_g.a[0][m * 20 + lane] = 0u;
                sm_g.a[1][m * 20 + lane] = 0u;
            }
        }
    }
    auto issue_bc = [&](int st, int bc) {
        if (tid < 128u) {
            const size_t sc_idx = (size_t)(p0 + (int)tid) * nbc + bc;
            sm_xsc[st][tid] = ((int)tid < cnt) ? act_sc[sc_idx]  : 0.0f;
            sm_xsf[st][tid] = ((int)tid < cnt) ? act_sf4[sc_idx] : 0u;
        }
        const int u4_i = (int)(lane & 3u);
        const int r_in_w = (int)(lane >> 2);
        const int m = (int)w16 * 8 + r_in_w; // 16 warps x 8 rows = ALL 128 rows in 1 cp16!
        if (m < cnt) {
            cp16_b(&sm_g.a[st][m * 20 + u4_i * 4],
                   &act_fp4[(size_t)(p0 + m) * stride_u32 + bc * 16 + u4_i * 4]);
        }
        cp_commit_b();
    };
    if (nbc > 0) issue_bc(0, 0);

    const uint32_t* W_rb   = W_e + (size_t)br * nbc * (64ull * TW);
    const uint16_t* sc_row = sc_e + (size_t)br * nbc;
    GbTfq5LaneMeta<RATE_X2> lm;
    Tfq5W<RATE_X2> pf0 = tfq5_zero_w<RATE_X2>(), pf1 = tfq5_zero_w<RATE_X2>();
    if constexpr (RATE_X2 <= 8) {
        lm.init(lane);
        if (nbc > 0) {
            pf0 = tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)(8u * tc0 + nw) * TW, lane);
            pf1 = tfq5_load_w_l2<RATE_X2>(W_rb + (size_t)(8u * (tc0 + 1u) + nw) * TW, lane);
        }
    }

    const int m_half = (int)(mw * 64u);
    for (int bc = 0; bc < nbc; ++bc) {
        const int cur = bc & 1;
        if (bc + 1 < nbc) issue_bc(cur ^ 1, bc + 1);

        const uint32_t* W_blk = W_rb + (uint64_t)bc * (64ull * TW);
        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
        if constexpr (RATE_X2 <= 8) {
            const Tfq5W<RATE_X2> c0 = pf0, c1 = pf1;
            pf0 = tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * (tc0 + 2u) + nw) * TW, lane);
            pf1 = tfq5_load_w_l2<RATE_X2>(W_blk + (size_t)(8u * (tc0 + 3u) + nw) * TW, lane);
            tfq5_decode_b_e2m1_half<RATE_X2>(c0, c1, sm_lut4, lm, b0_lo, b0_hi);

            const Tfq5W<RATE_X2> c2 = pf0, c3 = pf1;
            if (bc + 1 < nbc) {
                const uint32_t* W_nxt = W_blk + (64ull * TW);
                pf0 = tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)(8u * tc0 + nw) * TW, lane);
                pf1 = tfq5_load_w_l2<RATE_X2>(W_nxt + (size_t)(8u * (tc0 + 1u) + nw) * TW, lane);
            }
            tfq5_decode_b_e2m1_half<RATE_X2>(c2, c3, sm_lut4, lm, b1_lo, b1_hi);
        } else {
            tfq5_decode_b_e2m1_half_lane<RATE_X2>(
                W_blk + (size_t)(8u * (tc0 + 0u) + nw) * TW,
                W_blk + (size_t)(8u * (tc0 + 1u) + nw) * TW,
                sm_lut4, lane, b0_lo, b0_hi);
            tfq5_decode_b_e2m1_half_lane<RATE_X2>(
                W_blk + (size_t)(8u * (tc0 + 2u) + nw) * TW,
                W_blk + (size_t)(8u * (tc0 + 3u) + nw) * TW,
                sm_lut4, lane, b1_lo, b1_hi);
        }
        sm_g.b[nw][mw][lane] = make_uint4(b0_lo, b1_lo, b0_hi, b1_hi);

        if (bc + 1 < nbc) {
            cp_wait_b<1>();
        } else {
            cp_wait_b<0>();
        }
        __syncthreads();

        if (m_half < cnt) {
            const uint32_t* sm_ac = sm_g.a[cur] + m_half * 20;
            const uint32_t* sm_sf = sm_xsf[cur] + m_half;
            float b0[4][8];
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms)
                #pragma unroll
                for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

            // Quad 0 (`tc 0..3`): own regs if mw==0, else read from sm_g.b[nw][0]
            {
                const uint4 wb = (mw == 0u) ? make_uint4(b0_lo, b1_lo, b0_hi, b1_hi) : sm_g.b[nw][0][lane];
                #pragma unroll
                for (int ms = 0; ms < 4; ++ms) {
                    const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                    const uint32_t ra1 = ra0 + 8u;
                    const uint32_t a0  = sm_ac[ra0 * 20u + t];
                    const uint32_t a1  = sm_ac[ra1 * 20u + t];
                    const uint32_t a2  = sm_ac[ra0 * 20u + 4u + t];
                    const uint32_t a3  = sm_ac[ra1 * 20u + 4u + t];
                    const uint32_t sfa = __byte_perm(sm_sf[(uint32_t)(ms * 16) + sf_row_off], 0u, 0x1100u);
                    tfq5_mma_mx4_16x16x64(b0[ms], a0, a1, a2, a3, wb.x, wb.y, wb.z, wb.w, sfa);
                }
            }
            // Quad 1 (`tc 4..7`): own regs if mw==1, else read from sm_g.b[nw][1]
            {
                const uint4 wb = (mw == 1u) ? make_uint4(b0_lo, b1_lo, b0_hi, b1_hi) : sm_g.b[nw][1][lane];
                #pragma unroll
                for (int ms = 0; ms < 4; ++ms) {
                    const uint32_t ra0 = (uint32_t)(ms * 16) + g;
                    const uint32_t ra1 = ra0 + 8u;
                    const uint32_t a0  = sm_ac[ra0 * 20u + 8u + t];
                    const uint32_t a1  = sm_ac[ra1 * 20u + 8u + t];
                    const uint32_t a2  = sm_ac[ra0 * 20u + 12u + t];
                    const uint32_t a3  = sm_ac[ra1 * 20u + 12u + t];
                    const uint32_t sfa = __byte_perm(sm_sf[(uint32_t)(ms * 16) + sf_row_off], 0u, 0x3322u);
                    tfq5_mma_mx4_16x16x64(b0[ms], a0, a1, a2, a3, wb.x, wb.y, wb.z, wb.w, sfa);
                }
            }
            const uint16_t sc_raw = __ldg(&sc_row[bc]);
            const float fsc = __fmul_rn(__half2float(*reinterpret_cast<const __half*>(&sc_raw)), lut_inv_gain);
            const float* sm_xsc_h = sm_xsc[cur] + m_half;
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms) {
                const float sl = __fmul_rn(fsc, sm_xsc_h[ms * 16 + (int)g]);
                const float sh = __fmul_rn(fsc, sm_xsc_h[ms * 16 + (int)g + 8]);
                acc[ms][0] = __fmaf_rn(b0[ms][0], sl, acc[ms][0]);
                acc[ms][1] = __fmaf_rn(b0[ms][1], sl, acc[ms][1]);
                acc[ms][2] = __fmaf_rn(b0[ms][2], sh, acc[ms][2]);
                acc[ms][3] = __fmaf_rn(b0[ms][3], sh, acc[ms][3]);
                acc[ms][4] = __fmaf_rn(b0[ms][4], sl, acc[ms][4]);
                acc[ms][5] = __fmaf_rn(b0[ms][5], sl, acc[ms][5]);
                acc[ms][6] = __fmaf_rn(b0[ms][6], sh, acc[ms][6]);
                acc[ms][7] = __fmaf_rn(b0[ms][7], sh, acc[ms][7]);
            }
        }
        __syncthreads();
    }
}

// Grid: (moe_ni / 128, max_tiles_128, 1), Block: 512, Dyn SMEM: 66,048 B (`sizeof(GbTfq5GuFusedWide128Fp4Sm)`).
extern "C" __global__ __launch_bounds__(512, 1) void tfq5_moe_gu_swiglu_wide128_fp4_b(
        const uint32_t* __restrict__ gt_w,
        const uint16_t* __restrict__ gt_sc,
        const uint16_t* __restrict__ gt_sv,
        const uint32_t* __restrict__ up_w,
        const uint16_t* __restrict__ up_sc,
        const uint16_t* __restrict__ up_sv,
        const uint16_t* __restrict__ dn_su,
        const uint8_t* __restrict__ lut_e2m1,
        const uint32_t* __restrict__ gt_fp4,
        const float* __restrict__ gt_sc_in,
        const uint32_t* __restrict__ gt_sf4_in,
        const uint32_t* __restrict__ up_fp4,
        const float* __restrict__ up_sc_in,
        const uint32_t* __restrict__ up_sf4_in,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        uint32_t* __restrict__ act_fp4,
        float* __restrict__ act_sc,
        uint32_t* __restrict__ act_sf4,
        const unsigned long long* __restrict__ gt_word_offs,
        const unsigned long long* __restrict__ up_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ gt_rx2,
        const uint8_t* __restrict__ up_rx2,
        float lut_inv_gain) {
    const int nbr = moe_ni >> 7;
    const int br  = (int)blockIdx.x;
    if (br >= nbr) return;
    const int tid_tile = (int)blockIdx.y;
    if (tid_tile >= total_tiles[0]) return;

    extern __shared__ unsigned char sm_raw[];
    GbTfq5GuFusedWide128Fp4Sm& sm = *reinterpret_cast<GbTfq5GuFusedWide128Fp4Sm*>(sm_raw);
    const uint32_t tid = threadIdx.x, w16 = tid >> 5, lane = tid & 31u;
    const uint32_t mw = w16 >> 3, nw = w16 & 7u;
    for (uint32_t i = tid; i < 2048u; i += 512u) sm.lut4[i] = __ldg(&lut_e2m1[i]);

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    if (cnt <= 0) return;
    const int nbc = hidden >> 7;
    const int off128 = br * 128;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    {
        const uint32_t* W_e  = gt_w  + (size_t)gt_word_offs[e];
        const uint16_t* sc_e = gt_sc + (size_t)e * nbr * nbc;
        GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&gt_rx2[e]), tfq5_w128_coop_fp4_gemm_body<R__>(
            W_e, sc_e, gt_fp4, gt_sc_in, gt_sf4_in, sm.lut4, sm.x_scale, sm.x_sf4, sm.buf.gemm, acc, lut_inv_gain, p0, cnt, hidden, br));
    }

    if (tid < 128u) sm.sv[tid] = __ldg(&gt_sv[(size_t)e * moe_ni + off128 + (int)tid]);
    __syncthreads();
    const uint2 gsv_u2 = *reinterpret_cast<const uint2*>(&sm.sv[lane * 4u]);
    const __half2 gsv01 = *reinterpret_cast<const __half2*>(&gsv_u2.x);
    const __half2 gsv23 = *reinterpret_cast<const __half2*>(&gsv_u2.y);
    const float gsv0 = __low2float(gsv01), gsv1 = __high2float(gsv01);
    const float gsv2 = __low2float(gsv23), gsv3 = __high2float(gsv23);

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = nw * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;
    float* out_half = sm.buf.out + mw * (16u * 128u);

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int base_m = (int)(mw * 64u) + ms * 16;
        const int sub_cnt = (base_m < cnt) ? min(16, cnt - base_m) : 0;
        if ((int)r_lo < sub_cnt) {
            float* p = out_half + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = out_half + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)nw; m < sub_cnt; m += 8) {
            const float* ys = out_half + m * 128;
            float4 g = *reinterpret_cast<const float4*>(ys + lane * 4u);
            tfq5_fwht128_warp(g);
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(__fmul_rn(g.x, gsv0), __fmul_rn(g.y, gsv1));
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(__fmul_rn(g.z, gsv2), __fmul_rn(g.w, gsv3));
            uint2* gd = reinterpret_cast<uint2*>(sm.g_bf16 + (base_m + m) * 128 + lane * 4u);
            *gd = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    {
        const uint32_t* W_e  = up_w  + (size_t)up_word_offs[e];
        const uint16_t* sc_e = up_sc + (size_t)e * nbr * nbc;
        GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&up_rx2[e]), tfq5_w128_coop_fp4_gemm_body<R__>(
            W_e, sc_e, up_fp4, up_sc_in, up_sf4_in, sm.lut4, sm.x_scale, sm.x_sf4, sm.buf.gemm, acc, lut_inv_gain, p0, cnt, hidden, br));
    }

    if (tid < 128u) {
        const size_t idx = (size_t)e * moe_ni + off128 + (int)tid;
        sm.sv[tid]  = __ldg(&up_sv[idx]);
        sm.dsu[tid] = __ldg(&dn_su[idx]);
    }
    __syncthreads();
    const uint2 usv_u2 = *reinterpret_cast<const uint2*>(&sm.sv[lane * 4u]);
    const __half2 usv01 = *reinterpret_cast<const __half2*>(&usv_u2.x);
    const __half2 usv23 = *reinterpret_cast<const __half2*>(&usv_u2.y);
    const float usv0 = __low2float(usv01), usv1 = __high2float(usv01);
    const float usv2 = __low2float(usv23), usv3 = __high2float(usv23);

    const uint2 dsu_u2 = *reinterpret_cast<const uint2*>(&sm.dsu[lane * 4u]);
    const __half2 dsu01 = *reinterpret_cast<const __half2*>(&dsu_u2.x);
    const __half2 dsu23 = *reinterpret_cast<const __half2*>(&dsu_u2.y);
    const float dsu0 = __low2float(dsu01), dsu1 = __high2float(dsu01);
    const float dsu2 = __low2float(dsu23), dsu3 = __high2float(dsu23);

    const int stride_u32 = moe_ni >> 3;

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int base_m = (int)(mw * 64u) + ms * 16;
        const int sub_cnt = (base_m < cnt) ? min(16, cnt - base_m) : 0;
        if ((int)r_lo < sub_cnt) {
            float* p = out_half + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = out_half + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)nw; m < sub_cnt; m += 8) {
            const float* ys = out_half + m * 128;
            float4 u = *reinterpret_cast<const float4*>(ys + lane * 4u);
            tfq5_fwht128_warp(u);
            const uint2 gp_u2 = *reinterpret_cast<const uint2*>(sm.g_bf16 + (base_m + m) * 128 + lane * 4u);
            const __nv_bfloat162 g01 = *reinterpret_cast<const __nv_bfloat162*>(&gp_u2.x);
            const __nv_bfloat162 g23 = *reinterpret_cast<const __nv_bfloat162*>(&gp_u2.y);
            const float g0 = __low2float(g01), g1 = __high2float(g01);
            const float g2 = __low2float(g23), g3 = __high2float(g23);

            float4 z;
            z.x = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g0, __fmul_rn(u.x, usv0)))), dsu0);
            z.y = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g1, __fmul_rn(u.y, usv1)))), dsu1);
            z.z = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g2, __fmul_rn(u.z, usv2)))), dsu2);
            z.w = __fmul_rn(__bfloat162float(__float2bfloat16_rn(tfq5_silu_mul(g3, __fmul_rn(u.w, usv3)))), dsu3);
            tfq5_fwht128_warp(z);

            const size_t pair_idx = (size_t)(p0 + base_m + m);
            const size_t sc_idx   = pair_idx * (size_t)nbr + (size_t)br;
            tfq5_quant_pack_fp4_128_contig(
                z,
                act_fp4 + pair_idx * (size_t)stride_u32 + (size_t)br * 16u,
                act_sc + sc_idx, act_sf4 + sc_idx, lane, false);
        }
        __syncthreads();
    }
}

// Grid: (hidden / 128, max_tiles_128, 1), Block: 512 (static 32 KiB SMEM, 0 spills!).
extern "C" __global__ __launch_bounds__(512, 1) void tfq5_moe_down_wide128_fp4_bf16_b(
        const uint32_t* __restrict__ dn_w,
        const uint16_t* __restrict__ dn_sc,
        const uint16_t* __restrict__ dn_sv,
        const uint8_t* __restrict__ lut_e2m1,
        const uint32_t* __restrict__ act_fp4,
        const float* __restrict__ act_sc,
        const uint32_t* __restrict__ act_sf4,
        const int* __restrict__ sorted_tok,
        const float* __restrict__ sorted_wt,
        const int* __restrict__ tile_e,
        const int* __restrict__ tile_off,
        const int* __restrict__ tile_cnt,
        const int* __restrict__ total_tiles,
        __nv_bfloat16* __restrict__ out_bf16,
        const unsigned long long* __restrict__ dn_word_offs,
        int hidden, int moe_ni,
        const uint8_t* __restrict__ dn_rx2,
        float lut_inv_gain) {
    const int br  = (int)blockIdx.x;
    const int nbr = hidden >> 7;
    if (br >= nbr) return;
    const int tid_tile = (int)blockIdx.y;
    if (tid_tile >= total_tiles[0]) return;

    __shared__ GbTfq5DnFusedWide128Fp4Sm sm;
    const uint32_t tid = threadIdx.x, w16 = tid >> 5, lane = tid & 31u;
    const uint32_t mw = w16 >> 3, nw = w16 & 7u;
    for (uint32_t i = tid; i < 2048u; i += 512u) sm.lut4[i] = __ldg(&lut_e2m1[i]);

    const int e   = tile_e[tid_tile];
    const int p0  = tile_off[tid_tile];
    const int cnt = tile_cnt[tid_tile];
    if (cnt <= 0) return;
    const int nbc = moe_ni >> 7;

    const uint32_t* W_e  = dn_w  + (size_t)dn_word_offs[e];
    const uint16_t* sc_e = dn_sc + (size_t)e * nbr * nbc;
    const uint16_t* sv_e = dn_sv + (size_t)e * hidden + br * 128;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    GB_TFQ5_SWITCH_RATE((uint32_t)__ldg(&dn_rx2[e]), tfq5_w128_coop_fp4_gemm_body<R__>(
        W_e, sc_e, act_fp4, act_sc, act_sf4, sm.lut4, sm.x_scale, sm.x_sf4, sm.buf.gemm, acc, lut_inv_gain, p0, cnt, moe_ni, br));

    const uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(&sv_e[lane * 4u]));
    const __half2 sv01 = *reinterpret_cast<const __half2*>(&sv_u2.x);
    const __half2 sv23 = *reinterpret_cast<const __half2*>(&sv_u2.y);
    const float sv0 = __low2float(sv01), sv1 = __high2float(sv01);
    const float sv2 = __low2float(sv23), sv3 = __high2float(sv23);

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = nw * 16u + ((lane & 3u) << 1), c_hi = c_lo + 8u;
    const int off128 = br * 128;
    float* out_half = sm.buf.out + mw * (16u * 128u);

    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int base_m = (int)(mw * 64u) + ms * 16;
        const int sub_cnt = (base_m < cnt) ? min(16, cnt - base_m) : 0;
        if ((int)r_lo < sub_cnt) {
            float* p = out_half + r_lo * 128u;
            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
        }
        if ((int)r_hi < sub_cnt) {
            float* p = out_half + r_hi * 128u;
            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
        }
        __syncthreads();
        for (int m = (int)nw; m < sub_cnt; m += 8) {
            const float* ys = out_half + m * 128;
            float4 y = *reinterpret_cast<const float4*>(ys + lane * 4u);
            tfq5_fwht128_warp(y);
            const int pair = p0 + base_m + m;
            const int tok  = sorted_tok[pair];
            const float rw = sorted_wt[pair];
            const __nv_bfloat162 pA = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(y.x, sv0), rw), __fmul_rn(__fmul_rn(y.y, sv1), rw));
            const __nv_bfloat162 pB = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(y.z, sv2), rw), __fmul_rn(__fmul_rn(y.w, sv3), rw));
            const uint32_t uA = *reinterpret_cast<const uint32_t*>(&pA);
            const uint32_t uB = *reinterpret_cast<const uint32_t*>(&pB);
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_bf16 + (size_t)tok * (size_t)hidden + off128);
            asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + lane * 2u + 0u), "r"(uA) : "memory");
            asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + lane * 2u + 1u), "r"(uB) : "memory");
        }
        __syncthreads();
    }
}


// =============================================================================
// Phase 2 Tiered MoE Expert Streaming — Mapped Host-Device Doorbell Patcher
// =============================================================================
// Layout MUST match `src/moe_tier/doorbell.rs::TierDoorbell` byte-for-byte.
#define TFQ5_TIER_MAX_EXPERTS 1024u

struct __align__(64) Tfq5TierDoorbell {
    // Cacheline 0 (bytes 0..64): GPU -> Host request header
    unsigned long long req_seq;
    unsigned long long gpu_seq;
    unsigned int       layer_id;
    unsigned int       n_req;
    unsigned int       pad0[10];

    // Cacheline 1 (bytes 64..128): Host -> GPU reply header
    unsigned long long ack_seq;
    unsigned int       n_patches;
    unsigned int       abort_flag;
    unsigned long long down_ack_seq;
    unsigned int       pad1[10];

    // Cacheline 2 (bytes 128..192): GPU -> Host fire-and-forget lookahead prefetch header
    unsigned long long prefetch_seq;
    unsigned long long gpu_pf_seq;
    unsigned int       prefetch_layer_id;
    unsigned int       n_prefetch;
    unsigned int       pad2[10];

    // Payloads (64-byte aligned, starting at byte 192)
    unsigned int       req_experts[TFQ5_TIER_MAX_EXPERTS];
    unsigned int       patch_eid[TFQ5_TIER_MAX_EXPERTS];
    unsigned long long patch_gt[TFQ5_TIER_MAX_EXPERTS];
    unsigned long long patch_up[TFQ5_TIER_MAX_EXPERTS];
    unsigned long long patch_dn[TFQ5_TIER_MAX_EXPERTS];
    unsigned int       prefetch_experts[TFQ5_TIER_MAX_EXPERTS];
};

__device__ __forceinline__ unsigned int tfq5_ld_sys_u32(const unsigned int* p) {
    unsigned int v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ unsigned long long tfq5_ld_sys_u64(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void tfq5_st_sys_u32(unsigned int* p, unsigned int v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

// 1-block (256-thread) CUDA-graph-safe paging doorbell launched immediately after
// `tfq5_moe_build_tiles_b` and before `tfq5_moe_gu_part_b` on tiered MoE layers.
// Zero local memory spill; on 100% L1 hit (`n_patches == 0`), returns in ~1-2 us.
extern "C" __global__ __launch_bounds__(256, 1) void tfq5_tier_doorbell_b(
        Tfq5TierDoorbell* __restrict__ db,
        const int* __restrict__ tile_e,
        const int* __restrict__ total_tiles,
        unsigned long long* __restrict__ gt_word_offs,
        unsigned long long* __restrict__ up_word_offs,
        unsigned long long* __restrict__ dn_word_offs,
        unsigned int layer_id,
        unsigned int e_local) {
    __shared__ unsigned int s_np;
    const unsigned int tid = threadIdx.x;

    if (tid == 0u) {
        s_np = 0u;
        const int nt = total_tiles[0];
        if (nt > 0) {
            // `tile_e[0..nt]` is sorted in ascending local expert order; deduplicate inline.
            unsigned int u = 0u;
            int prev = -1;
            for (int i = 0; i < nt && u < TFQ5_TIER_MAX_EXPERTS; ++i) {
                const int e = tile_e[i];
                if (e >= 0 && (unsigned int)e < e_local && e != prev) {
                    tfq5_st_sys_u32(&db->req_experts[u], (unsigned int)e);
                    u += 1u;
                    prev = e;
                }
            }
            if (u > 0u) {
                tfq5_st_sys_u32(&db->layer_id, layer_id);
                tfq5_st_sys_u32(&db->n_req, u);
                const unsigned long long next_seq = db->gpu_seq + 1ull;
                db->gpu_seq = next_seq;
                // System-scope release guarantees host sees req_experts/layer_id/n_req before req_seq.
                asm volatile("st.release.sys.global.u64 [%0], %1;"
                             :: "l"(&db->req_seq), "l"(next_seq) : "memory");

                // Wait for host doorbell worker to complete any L2/NVMe -> L1 DMA and fill patches.
                for (;;) {
                    unsigned long long ack = 0ull;
                    asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                                 : "=l"(ack) : "l"(&db->ack_seq) : "memory");
                    if (ack >= next_seq) break;
                    unsigned int ab = 0u;
                    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                                 : "=r"(ab) : "l"(&db->abort_flag) : "memory");
                    if (ab != 0u) break;
                    __nanosleep(64);
                }

                unsigned int np = tfq5_ld_sys_u32(&db->n_patches);
                if (np > TFQ5_TIER_MAX_EXPERTS) np = TFQ5_TIER_MAX_EXPERTS;
                s_np = np;
            }
        }
    }
    __syncthreads();

    const unsigned int np = s_np;
    if (np == 0u) return;

    for (unsigned int i = tid; i < np; i += 256u) {
        const unsigned int e = tfq5_ld_sys_u32(&db->patch_eid[i]);
        if (e < e_local) {
            gt_word_offs[e] = tfq5_ld_sys_u64(&db->patch_gt[i]);
            up_word_offs[e] = tfq5_ld_sys_u64(&db->patch_up[i]);
            dn_word_offs[e] = tfq5_ld_sys_u64(&db->patch_dn[i]);
        }
    }
    __syncthreads();
    if (tid == 0u) {
        __threadfence();
    }
}

// Phase 4 MoEpic vertical-split barrier launched right before W2 when `split=on`:
// waits for Phase B (`down` H2D overlapped with GPU W13+SwiGLU) to release `down_ack_seq`.
// Returns immediately (~0.1 us) on L1 hits, EP nt==0, or whenever W13+SwiGLU already hid `down`.
extern "C" __global__ __launch_bounds__(32, 1) void tfq5_tier_down_wait_b(
        Tfq5TierDoorbell* __restrict__ db) {
    if (threadIdx.x == 0u) {
        const unsigned long long target = db->gpu_seq;
        for (;;) {
            unsigned long long ack = 0ull;
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                         : "=l"(ack) : "l"(&db->down_ack_seq) : "memory");
            if (ack >= target) break;
            unsigned int ab = 0u;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                         : "=r"(ab) : "l"(&db->abort_flag) : "memory");
            if (ab != 0u) break;
            __nanosleep(64);
        }
        __threadfence();
    }
}

// Phase 3: 1-block (256-thread) fire-and-forget pre-attention lookahead prefetch doorbell.
// Reads top-k proxy expert IDs `ids[0..total_pairs)`, deduplicates local experts `[e_base, e_base+e_local)`
// via a 128-byte shared bitmap, writes `db->prefetch_experts[0..u]`, and publishes `db->prefetch_seq`
// with `st.release.sys.global.u64` — returns immediately without waiting (~1 us, 0 local spill, 0-ULP!).
extern "C" __global__ __launch_bounds__(256, 1) void tfq5_tier_prefetch_b(
        Tfq5TierDoorbell* __restrict__ db,
        const int* __restrict__ ids,
        int total_pairs,
        unsigned int layer_id,
        int e_base,
        unsigned int e_local) {
    __shared__ unsigned int s_seen[TFQ5_TIER_MAX_EXPERTS / 32u];
    const unsigned int tid = threadIdx.x;
    if (tid < (TFQ5_TIER_MAX_EXPERTS / 32u)) {
        s_seen[tid] = 0u;
    }
    __syncthreads();

    const unsigned int cap = (e_local <= TFQ5_TIER_MAX_EXPERTS) ? e_local : TFQ5_TIER_MAX_EXPERTS;
    for (int i = (int)tid; i < total_pairs; i += 256) {
        const int loc = ids[i] - e_base;
        if (loc >= 0 && (unsigned int)loc < cap) {
            atomicOr(&s_seen[(unsigned int)loc >> 5], 1u << ((unsigned int)loc & 31u));
        }
    }
    __syncthreads();

    if (tid == 0u) {
        unsigned int u = 0u;
        const unsigned int nwords = (cap + 31u) >> 5;
        for (unsigned int w = 0u; w < nwords && u < TFQ5_TIER_MAX_EXPERTS; ++w) {
            unsigned int mask = s_seen[w];
            while (mask != 0u && u < TFQ5_TIER_MAX_EXPERTS) {
                const unsigned int b = (unsigned int)(__ffs(mask) - 1);
                mask &= (mask - 1u);
                tfq5_st_sys_u32(&db->prefetch_experts[u], (w << 5) | b);
                u += 1u;
            }
        }
        if (u > 0u) {
            tfq5_st_sys_u32(&db->prefetch_layer_id, layer_id);
            tfq5_st_sys_u32(&db->n_prefetch, u);
            const unsigned long long next_pf = db->gpu_pf_seq + 1ull;
            db->gpu_pf_seq = next_pf;
            asm volatile("st.release.sys.global.u64 [%0], %1;"
                         :: "l"(&db->prefetch_seq), "l"(next_pf) : "memory");
        }
    }
}

// ---- Phase 4 Discrete Live AVX-512/AVX2 Cold-Expert CPU Co-Execution -------
// ABI MUST match `src/moe_tier/cpu_cold.rs::CpuColdBuf` byte-for-byte!
struct alignas(64) Tfq5CpuColdBuf {
    unsigned int x_dtype;
    unsigned int m_tokens;
    unsigned int hidden;
    unsigned int top_k;
    int e0;
    int e1;
    unsigned int act_kind;
    unsigned int _pad0a;
    float act_p0;
    float act_p1;
    unsigned int _pad0b[6];

    unsigned long long cpu_done_seq;
    unsigned int cpu_n_skip;
    unsigned int cpu_abort;
    unsigned int _pad1[12];

    int top_ids[256];
    float top_wts[256];
    unsigned int cpu_skip_eids[256];
    unsigned int x_raw[16 * 8192];
    float y_f32[16 * 8192];
};

extern "C" __global__ __launch_bounds__(256, 1) void tfq5_tier_doorbell_cpu_b(
        Tfq5TierDoorbell* __restrict__ db,
        Tfq5CpuColdBuf* __restrict__ cbuf,
        const __nv_bfloat16* __restrict__ x_bf16,
        int* __restrict__ ids,
        const float* __restrict__ wts,
        unsigned long long* __restrict__ gt_word_offs,
        unsigned long long* __restrict__ up_word_offs,
        unsigned long long* __restrict__ dn_word_offs,
        unsigned int layer_id_flags,
        int m_tokens,
        int top_k,
        int hidden,
        int e0,
        unsigned int e_local,
        unsigned long long split_l1_words) {
    __shared__ unsigned int s_u;
    __shared__ unsigned int s_np;
    __shared__ unsigned int s_nskip;
    __shared__ unsigned int s_skip[256];
    const unsigned int tid = threadIdx.x;
    const unsigned int total_u32 = (unsigned int)((m_tokens * hidden + 1) >> 1);
    const unsigned int total_p = (unsigned int)(m_tokens * top_k);
    const unsigned int* x_u32 = reinterpret_cast<const unsigned int*>(x_bf16);

    // Step 1: deduplicate routed experts (on `DiscreteSplitUva` where `split_l1_words > 0`,
    // filter strictly to live cold UVA misses `up_word_offs[loc] >= split_l1_words` and fast-exit
    // in < 0.3 us with zero `x_raw` PCIe traffic and zero CPU wakeup whenever `u_cold <= 1`!).
    if (tid == 0u) {
        s_np = 0u;
        s_nskip = 0u;
        unsigned int u = 0u;
        for (unsigned int p = 0u; p < total_p && p < 256u; ++p) {
            const int loc = ids[p] - e0;
            if (loc >= 0 && (unsigned int)loc < e_local) {
                if (split_l1_words > 0ull && up_word_offs[loc] < split_l1_words) {
                    continue;
                }
                bool dup = false;
                for (unsigned int j = 0u; j < u; ++j) {
                    if (s_skip[j] == (unsigned int)loc) { dup = true; break; }
                }
                if (!dup && u < 256u) {
                    s_skip[u] = (unsigned int)loc;
                    u += 1u;
                }
            }
        }
        s_u = u;
        if ((split_l1_words > 0ull && u <= 1u) || u == 0u) {
            tfq5_st_sys_u32(&cbuf->cpu_n_skip, 0u);
        }
    }
    __syncthreads();

    const unsigned int u_req = s_u;
    if ((split_l1_words > 0ull && u_req <= 1u) || u_req == 0u) {
        return;
    }

    for (unsigned int i = tid; i < total_u32; i += 256u) {
        tfq5_st_sys_u32(&cbuf->x_raw[i], x_u32[i]);
    }
    if (tid < total_p && tid < 256u) {
        tfq5_st_sys_u32((unsigned int*)&cbuf->top_ids[tid], (unsigned int)ids[tid]);
        tfq5_st_sys_u32((unsigned int*)&cbuf->top_wts[tid], __float_as_uint(wts[tid]));
    }
    if (tid < u_req) {
        tfq5_st_sys_u32(&db->req_experts[tid], s_skip[tid]);
    }
    __syncthreads();

    if (tid == 0u) {
        tfq5_st_sys_u32(&cbuf->x_dtype, 1u);
        tfq5_st_sys_u32(&cbuf->m_tokens, (unsigned int)m_tokens);
        tfq5_st_sys_u32(&cbuf->hidden, (unsigned int)hidden);
        tfq5_st_sys_u32(&cbuf->top_k, (unsigned int)top_k);
        tfq5_st_sys_u32((unsigned int*)&cbuf->e0, (unsigned int)e0);
        tfq5_st_sys_u32((unsigned int*)&cbuf->e1, (unsigned int)(e0 + (int)e_local));
        tfq5_st_sys_u32(&cbuf->act_kind, 0u);
        tfq5_st_sys_u32((unsigned int*)&cbuf->act_p0, 0u);
        tfq5_st_sys_u32((unsigned int*)&cbuf->act_p1, 0u);

        tfq5_st_sys_u32(&db->layer_id, layer_id_flags);
        tfq5_st_sys_u32(&db->n_req, u_req);
        const unsigned long long next_seq = db->gpu_seq + 1ull;
        db->gpu_seq = next_seq;
        asm volatile("st.release.sys.global.u64 [%0], %1;"
                     :: "l"(&db->req_seq), "l"(next_seq) : "memory");
        for (;;) {
            unsigned long long ack = 0ull;
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                         : "=l"(ack) : "l"(&db->ack_seq) : "memory");
            if (ack >= next_seq) break;
            unsigned int ab = 0u;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                         : "=r"(ab) : "l"(&db->abort_flag) : "memory");
            if (ab != 0u) break;
            __nanosleep(64);
        }
        unsigned int np = tfq5_ld_sys_u32(&db->n_patches);
        if (np > TFQ5_TIER_MAX_EXPERTS) np = TFQ5_TIER_MAX_EXPERTS;
        s_np = np;
        unsigned int nsk = tfq5_ld_sys_u32(&cbuf->cpu_n_skip);
        if (nsk > 256u) nsk = 256u;
        s_nskip = nsk;
        for (unsigned int j = 0u; j < nsk; ++j) {
            s_skip[j] = tfq5_ld_sys_u32(&cbuf->cpu_skip_eids[j]);
        }
    }
    __syncthreads();

    const unsigned int np = s_np;
    for (unsigned int i = tid; i < np; i += 256u) {
        const unsigned int e = tfq5_ld_sys_u32(&db->patch_eid[i]);
        if (e < e_local) {
            gt_word_offs[e] = tfq5_ld_sys_u64(&db->patch_gt[i]);
            up_word_offs[e] = tfq5_ld_sys_u64(&db->patch_up[i]);
            dn_word_offs[e] = tfq5_ld_sys_u64(&db->patch_dn[i]);
        }
    }
    const unsigned int nsk = s_nskip;
    if (nsk > 0u && tid < total_p && tid < 256u) {
        const int loc = ids[tid] - e0;
        if (loc >= 0) {
            for (unsigned int j = 0u; j < nsk; ++j) {
                if ((unsigned int)loc == s_skip[j]) {
                    ids[tid] = -1;
                    break;
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0u) {
        __threadfence();
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void tfq5_tier_cpu_add_bf16_b(
        const Tfq5TierDoorbell* __restrict__ db,
        const Tfq5CpuColdBuf* __restrict__ cbuf,
        __nv_bfloat16* __restrict__ out_bf16,
        int total_elems) {
    __shared__ unsigned int s_active;
    const unsigned int tid = threadIdx.x;
    if (tid == 0u) {
        const unsigned int nsk = tfq5_ld_sys_u32(&cbuf->cpu_n_skip);
        s_active = nsk;
        if (nsk > 0u) {
            const unsigned long long target = db->gpu_seq;
            for (;;) {
                unsigned long long done = 0ull;
                asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                             : "=l"(done) : "l"(&cbuf->cpu_done_seq) : "memory");
                if (done >= target) break;
                unsigned int ab = 0u;
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                             : "=r"(ab) : "l"(&cbuf->cpu_abort) : "memory");
                if (ab != 0u) { s_active = 0u; break; }
                __nanosleep(64);
            }
        }
    }
    __syncthreads();
    if (s_active == 0u) return;
    for (int i = (int)tid; i < total_elems; i += 256) {
        const unsigned int bits = tfq5_ld_sys_u32((const unsigned int*)&cbuf->y_f32[i]);
        const float cur = __bfloat162float(out_bf16[i]);
        out_bf16[i] = f2b(__fadd_rn(cur, __uint_as_float(bits)));
    }
}

// ---- Hardware-Tracked Two-Zone Async Expert Pager Observer (`0` GPU stall) ----
// ABI MUST match `src/moe_tier/pager.rs::PagedMissRing` byte-for-byte!
#define TFQ5_PAGED_RING_SIZE 4096u
#define TFQ5_PAGED_RING_MASK 4095u
#define TFQ5_PAGED_MAX_SLOTS 8192u

struct alignas(64) Tfq5PagedMissRing {
    unsigned long long write_idx;
    unsigned long long gpu_epoch;
    unsigned long long l1_hit_count;
    unsigned long long uva_miss_count;
    unsigned char _pad0[32];
    unsigned char slot_hit[TFQ5_PAGED_MAX_SLOTS];
    unsigned int entries[TFQ5_PAGED_RING_SIZE];
};

extern "C" __global__ __launch_bounds__(128, 1) void tfq5_paged_observe_b(
        Tfq5PagedMissRing* __restrict__ ring,
        const int* __restrict__ tile_experts,
        const int* __restrict__ total_tiles_ptr,
        const unsigned long long* __restrict__ up_word_offs,
        unsigned long long l1_total_words,
        unsigned int slot_stride_words,
        unsigned int dynamic_slots,
        unsigned int layer_meta_packed) {
    __shared__ unsigned int s_misses[64];
    __shared__ unsigned int s_miss_cnt;
    __shared__ unsigned int s_hit_cnt;
    __shared__ unsigned long long s_base;
    const unsigned int tid = threadIdx.x;
    if (tid == 0u) {
        s_miss_cnt = 0u;
        s_hit_cnt = 0u;
    }
    __syncthreads();

    const int nt = *total_tiles_ptr;
    const unsigned int layer_pos = layer_meta_packed & 0x3FFFu;
    const bool bump_epoch = (layer_meta_packed & 0x4000u) != 0u;
    const unsigned int e_local = layer_meta_packed >> 16;
    const unsigned long long dyn_words =
        (unsigned long long)dynamic_slots * (unsigned long long)slot_stride_words;

    unsigned int local_hits = 0u;
    for (int t = (int)tid; t < nt; t += 128) {
        const int e = tile_experts[t];
        if (t > 0 && tile_experts[t - 1] == e) continue;
        if (e >= 0 && (unsigned int)e < e_local) {
            const unsigned long long wo = up_word_offs[e];
            if (wo < l1_total_words) {
                local_hits += 1u;
                if (wo < dyn_words && slot_stride_words > 0u) {
                    const unsigned int slot = (unsigned int)(wo / (unsigned long long)slot_stride_words);
                    if (slot < TFQ5_PAGED_MAX_SLOTS) {
                        ring->slot_hit[slot] = 1u;
                    }
                }
            } else {
                const unsigned int idx = atomicAdd(&s_miss_cnt, 1u);
                if (idx < 64u) {
                    s_misses[idx] = (layer_pos << 16) | (unsigned int)e;
                }
            }
        }
    }
    if (local_hits > 0u) {
        atomicAdd(&s_hit_cnt, local_hits);
    }
    __syncthreads();

    const unsigned int raw_misses = s_miss_cnt;
    const unsigned int n = (raw_misses <= 64u) ? raw_misses : 64u;
    if (tid == 0u && n > 0u) {
        s_base = ring->write_idx;
    }
    __syncthreads();

    if (tid < n) {
        tfq5_st_sys_u32(
            &ring->entries[(s_base + (unsigned long long)tid) & TFQ5_PAGED_RING_MASK],
            s_misses[tid]
        );
    }
    __syncthreads();

    if (tid == 0u) {
        if (s_hit_cnt > 0u) {
            ring->l1_hit_count += (unsigned long long)s_hit_cnt;
        }
        if (raw_misses > 0u) {
            ring->uva_miss_count += (unsigned long long)raw_misses;
        }
        if (n > 0u) {
            asm volatile("st.release.sys.global.u64 [%0], %1;"
                         :: "l"(&ring->write_idx), "l"(s_base + (unsigned long long)n) : "memory");
        }
        if (bump_epoch) {
            const unsigned long long next_ep = ring->gpu_epoch + 1ull;
            asm volatile("st.release.sys.global.u64 [%0], %1;"
                         :: "l"(&ring->gpu_epoch), "l"(next_ep) : "memory");
        }
    }
}

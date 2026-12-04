// SmallTide CUDA EXL3 (QTIP Trellis 4bpw) Kernels:
//   - smalltide_had_r_128_f32:       128-point Sylvester Walsh-Hadamard with optional fp16 pre/post scales
//   - smalltide_exl3_4bpw_gemv_f32:  zero-unpack coalesced 16x16 tile GEMV directly from .trellis (m >= 1)
//   - smalltide_exl3_4bpw_reconstruct_f16: unpacks [K/16, N/16, 32] uint32 trellis tiles to row-major [K, N] fp16
//
// Compatible across sm_120 (Blackwell), sm_89 (Ada), sm_86 (RTX 3090), and sm_80 (A100).
// Supports codebooks: 0 = 3INST, 1 = MCG (0xCBAC1FED), 2 = MUL1 (0x83DCD12D).

#pragma once

__device__ __forceinline__ float exl3_f16_bits_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

template <uint32_t CB>
__device__ __forceinline__ float2 exl3_decode_cb2_t(uint32_t w0, uint32_t w1) {
    if constexpr (CB == 1u) {
        // MCG codebook (0xCBAC1FED): 3 instructions per pair
        uint32_t x0 = w0 * 0xCBAC1FEDu;
        uint32_t x1 = w1 * 0xCBAC1FEDu;
        asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x0));
        asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x1));
        __half2 h0 = *reinterpret_cast<const __half2*>(&x0);
        __half2 h1 = *reinterpret_cast<const __half2*>(&x1);
        __half2 d0 = __lows2half2(h0, h1);
        __half2 d1 = __highs2half2(h0, h1);
        return __half22float2(__hadd2(d0, d1));
    } else if constexpr (CB == 2u) {
        // MUL1 codebook (0x83DCD12D)
        uint32_t x0 = w0 * 0x83DCD12Du;
        uint32_t x1 = w1 * 0x83DCD12Du;
        uint32_t s0 = __dp4a(x0, 0x01010101u, 0x6400u);
        uint32_t s1 = __dp4a(x1, 0x01010101u, 0x6400u);
        uint32_t packed = __byte_perm(s0, s1, 0x5410u);
        uint32_t k_inv_u = 0x1eee1eeeu;
        uint32_t k_bias_u = 0xc931c931u;
        __half2 h01 = *reinterpret_cast<const __half2*>(&packed);
        __half2 k_inv = *reinterpret_cast<const __half2*>(&k_inv_u);
        __half2 k_bias = *reinterpret_cast<const __half2*>(&k_bias_u);
        return __half22float2(__hfma2(h01, k_inv, k_bias));
    } else {
        // Default 3INST codebook
        uint32_t x0 = w0 * 89226354u + 64248484u;
        uint32_t x1 = w1 * 89226354u + 64248484u;
        asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x0));
        asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x1));
        __half2 h0 = *reinterpret_cast<const __half2*>(&x0);
        __half2 h1 = *reinterpret_cast<const __half2*>(&x1);
        __half2 d0 = __lows2half2(h0, h1);
        __half2 d1 = __highs2half2(h0, h1);
        return __half22float2(__hadd2(d0, d1));
    }
}

__device__ __forceinline__ float2 exl3_decode_cb2(uint32_t w0, uint32_t w1, uint32_t cb) {
    if (cb == 1u) return exl3_decode_cb2_t<1u>(w0, w1);
    if (cb == 2u) return exl3_decode_cb2_t<2u>(w0, w1);
    return exl3_decode_cb2_t<0u>(w0, w1);
}

template <uint32_t CB>
__device__ __forceinline__ uint32_t exl3_decode_cb2_h2_u32_t(uint32_t w0, uint32_t w1) {
    if constexpr (CB == 1u) {
        uint32_t x0 = w0 * 0xCBAC1FEDu;
        uint32_t x1 = w1 * 0xCBAC1FEDu;
        asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x0));
        asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x1));
        __half2 h0 = *reinterpret_cast<const __half2*>(&x0);
        __half2 h1 = *reinterpret_cast<const __half2*>(&x1);
        __half2 res = __hadd2(__lows2half2(h0, h1), __highs2half2(h0, h1));
        return *reinterpret_cast<const uint32_t*>(&res);
    } else if constexpr (CB == 2u) {
        uint32_t x0 = w0 * 0x83DCD12Du;
        uint32_t x1 = w1 * 0x83DCD12Du;
        uint32_t s0 = __dp4a(x0, 0x01010101u, 0x6400u);
        uint32_t s1 = __dp4a(x1, 0x01010101u, 0x6400u);
        uint32_t packed = __byte_perm(s0, s1, 0x5410u);
        uint32_t k_inv_u = 0x1eee1eeeu;
        uint32_t k_bias_u = 0xc931c931u;
        __half2 h01 = *reinterpret_cast<const __half2*>(&packed);
        __half2 k_inv = *reinterpret_cast<const __half2*>(&k_inv_u);
        __half2 k_bias = *reinterpret_cast<const __half2*>(&k_bias_u);
        __half2 res = __hfma2(h01, k_inv, k_bias);
        return *reinterpret_cast<const uint32_t*>(&res);
    } else {
        uint32_t x0 = w0 * 89226354u + 64248484u;
        uint32_t x1 = w1 * 89226354u + 64248484u;
        asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x0));
        asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x1));
        __half2 h0 = *reinterpret_cast<const __half2*>(&x0);
        __half2 h1 = *reinterpret_cast<const __half2*>(&x1);
        __half2 res = __hadd2(__lows2half2(h0, h1), __highs2half2(h0, h1));
        return *reinterpret_cast<const uint32_t*>(&res);
    }
}

__device__ __forceinline__ __half2 exl3_decode_cb2_h2(uint32_t w0, uint32_t w1, uint32_t cb) {
    float2 f = exl3_decode_cb2(w0, w1, cb);
    return __floats2half2_rn(f.x, f.y);
}

__device__ __forceinline__ uint32_t exl3_fshift64(uint32_t b, uint32_t a, int shift) {
    uint64_t merged = (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
    return static_cast<uint32_t>(merged >> shift);
}

// Extracts 8 consecutive 16-bit QTIP trellis windows (w0..w7) for `lane in 0..31` (t_offset = lane * 8)
// from a 16x16 EXL3 tile packed at integer `BPW in {2, 3, 4, 5, 6}` bits/weight (`BPW * 8` u32 words).
// Bit-exact with ExLlamaV3 `exl3_dq.cuh::dq_dispatch`.
template <uint32_t BPW>
__device__ __forceinline__ void exl3_extract8_lane(
    const uint32_t* __restrict__ tile,
    uint32_t lane,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7
) {
    if constexpr (BPW == 4u) {
        uint32_t b = __ldg(tile + lane);
        uint32_t a = __shfl_sync(0xffffffffu, b, (lane + 31u) & 31u);
        uint32_t s;
        asm("shf.r.wrap.b32 %0, %1, %2, 20;" : "=r"(s) : "r"(b), "r"(a));
        w7 = b & 0xffffu;
        w6 = (b >> 4) & 0xffffu;
        w5 = (b >> 8) & 0xffffu;
        w4 = (b >> 12) & 0xffffu;
        w3 = (b >> 16) & 0xffffu;
        w2 = s & 0xffffu;
        w1 = (s >> 4) & 0xffffu;
        w0 = (s >> 8) & 0xffffu;
    } else if constexpr (BPW == 2u) {
        uint32_t raw = (lane < 16u) ? __ldg(tile + lane) : 0u;
        uint32_t i1 = lane >> 1;
        uint32_t i0 = (i1 + 15u) & 15u;
        uint32_t a = __shfl_sync(0xffffffffu, raw, i0);
        uint32_t b = __shfl_sync(0xffffffffu, raw, i1);
        uint32_t sh = (lane & 1u) ? 0u : 16u;
        uint32_t v = __funnelshift_r(b, a, sh);
        w7 = v & 0xffffu;
        w6 = (v >> 2) & 0xffffu;
        w5 = (v >> 4) & 0xffffu;
        w4 = (v >> 6) & 0xffffu;
        w3 = (v >> 8) & 0xffffu;
        w2 = (v >> 10) & 0xffffu;
        w1 = (v >> 12) & 0xffffu;
        w0 = (v >> 14) & 0xffffu;
    } else if constexpr (BPW == 3u) {
        uint32_t raw = (lane < 24u) ? __ldg(tile + lane) : 0u;
        int t_off = static_cast<int>(lane << 3);
        int b1 = (t_off + 257) * 3;
        int b0 = b1 - 16;
        int b2 = b1 + 21;
        int i0 = b0 >> 5; if (i0 >= 24) i0 -= 24;
        int i2 = (b2 - 1) >> 5; if (i2 >= 24) i2 -= 24;
        int s2 = (-b2) & 31;
        uint32_t a = __shfl_sync(0xffffffffu, raw, i0);
        uint32_t b = __shfl_sync(0xffffffffu, raw, i2);
        uint32_t hi4 = __funnelshift_r(b, a, s2);
        uint32_t lo4 = exl3_fshift64(b, a, s2 + 12);
        w7 = hi4 & 0xffffu;
        w6 = (hi4 >> 3) & 0xffffu;
        w5 = (hi4 >> 6) & 0xffffu;
        w4 = (hi4 >> 9) & 0xffffu;
        w3 = lo4 & 0xffffu;
        w2 = (lo4 >> 3) & 0xffffu;
        w1 = (lo4 >> 6) & 0xffffu;
        w0 = (lo4 >> 9) & 0xffffu;
    } else {
        constexpr int words = static_cast<int>(BPW * 8u);
        int t_off = static_cast<int>(lane << 3);
        {
            int b0 = (t_off + 257) * static_cast<int>(BPW) - 16;
            int b2 = b0 + 3 * static_cast<int>(BPW) + 16;
            int i0 = b0 >> 5; if (i0 >= words) i0 -= words;
            int i2 = (b2 - 1) >> 5; if (i2 >= words) i2 -= words;
            int s2 = (-b2) & 31;
            uint32_t a = __ldg(tile + i0);
            uint32_t b = __ldg(tile + i2);
            w3 = exl3_fshift64(b, a, s2) & 0xffffu;
            w2 = exl3_fshift64(b, a, s2 + static_cast<int>(BPW)) & 0xffffu;
            w1 = exl3_fshift64(b, a, s2 + static_cast<int>(BPW * 2u)) & 0xffffu;
            w0 = exl3_fshift64(b, a, s2 + static_cast<int>(BPW * 3u)) & 0xffffu;
        }
        {
            int b0 = (t_off + 4 + 257) * static_cast<int>(BPW) - 16;
            int b2 = b0 + 3 * static_cast<int>(BPW) + 16;
            int i0 = b0 >> 5; if (i0 >= words) i0 -= words;
            int i2 = (b2 - 1) >> 5; if (i2 >= words) i2 -= words;
            int s2 = (-b2) & 31;
            uint32_t a = __ldg(tile + i0);
            uint32_t b = __ldg(tile + i2);
            w7 = exl3_fshift64(b, a, s2) & 0xffffu;
            w6 = exl3_fshift64(b, a, s2 + static_cast<int>(BPW)) & 0xffffu;
            w5 = exl3_fshift64(b, a, s2 + static_cast<int>(BPW * 2u)) & 0xffffu;
            w4 = exl3_fshift64(b, a, s2 + static_cast<int>(BPW * 3u)) & 0xffffu;
        }
    }
}

// 128-point normalized Sylvester Walsh-Hadamard transform with optional fp16 pre-scale (suh)
// and/or post-scale (svh). Supports in-place (out == in).
// Grid: (dim / 128, rows, 1), Block: 32 threads (1 warp per 128-element chunk).
extern "C" __global__ void smalltide_had_r_128_f32(
    float* __restrict__ out,
    const float* __restrict__ in,
    const uint16_t* __restrict__ pre_scale_f16,
    const uint16_t* __restrict__ post_scale_f16,
    uint32_t dim,
    uint32_t rows
) {
    uint32_t chunk = blockIdx.x;
    uint32_t row = blockIdx.y;
    uint32_t lane = threadIdx.x & 31u;
    if (row >= rows || chunk * 128u >= dim) return;

    size_t base = static_cast<size_t>(row) * dim + chunk * 128u + lane * 4u;
    float4 v = *reinterpret_cast<const float4*>(in + base);

    if (pre_scale_f16 != nullptr) {
        uint32_t sb = chunk * 128u + lane * 4u;
        v.x *= exl3_f16_bits_to_f32(pre_scale_f16[sb + 0u]);
        v.y *= exl3_f16_bits_to_f32(pre_scale_f16[sb + 1u]);
        v.z *= exl3_f16_bits_to_f32(pre_scale_f16[sb + 2u]);
        v.w *= exl3_f16_bits_to_f32(pre_scale_f16[sb + 3u]);
    }

    // 4-point inner butterfly
    float s0 = v.x + v.y, d0 = v.x - v.y;
    float s1 = v.z + v.w, d1 = v.z - v.w;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    // 32-lane warp XOR butterfly
    #pragma unroll
    for (uint32_t stride = 1u; stride < 32u; stride <<= 1u) {
        float p0 = __shfl_xor_sync(0xffffffffu, h0, stride);
        float p1 = __shfl_xor_sync(0xffffffffu, h1, stride);
        float p2 = __shfl_xor_sync(0xffffffffu, h2, stride);
        float p3 = __shfl_xor_sync(0xffffffffu, h3, stride);
        float sign = (lane & stride) ? -1.0f : 1.0f;
        h0 = sign * h0 + p0;
        h1 = sign * h1 + p1;
        h2 = sign * h2 + p2;
        h3 = sign * h3 + p3;
    }

    const float r_scale = 0.08838834764831845f; // 1 / sqrt(128)
    h0 *= r_scale;
    h1 *= r_scale;
    h2 *= r_scale;
    h3 *= r_scale;

    if (post_scale_f16 != nullptr) {
        uint32_t sb = chunk * 128u + lane * 4u;
        h0 *= exl3_f16_bits_to_f32(post_scale_f16[sb + 0u]);
        h1 *= exl3_f16_bits_to_f32(post_scale_f16[sb + 1u]);
        h2 *= exl3_f16_bits_to_f32(post_scale_f16[sb + 2u]);
        h3 *= exl3_f16_bits_to_f32(post_scale_f16[sb + 3u]);
    }

    *reinterpret_cast<float4*>(out + base) = make_float4(h0, h1, h2, h3);
}

template <uint32_t CB>
__device__ __forceinline__ void exl3_4bpw_gemv_body(
    float* __restrict__ y_h,
    const float* __restrict__ x_h,
    const uint32_t* __restrict__ trellis_u32,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t nt,
    uint32_t row
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_tiles = n_dim >> 4;
    uint32_t k_tiles = k_dim >> 4;
    const float* x_row = x_h + static_cast<size_t>(row) * k_dim;
    const uint32_t r0 = (lane & 3u) << 1;
    const uint32_t c0 = ((lane >> 3) << 1) | ((lane >> 2) & 1u);
    const uint32_t prev_lane = (lane + 31u) & 31u;

    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    #pragma unroll 4
    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        const uint32_t* tile = trellis_u32 + (static_cast<size_t>(kt) * n_tiles + nt) * 32u;
        uint32_t b = __ldg(tile + lane);
        uint32_t a = __shfl_sync(0xffffffffu, b, prev_lane);
        uint32_t s;
        asm("shf.r.wrap.b32 %0, %1, %2, 20;" : "=r"(s) : "r"(b), "r"(a));

        uint32_t w7 = b & 0xffffu;
        uint32_t w6 = (b >> 4) & 0xffffu;
        uint32_t w5 = (b >> 8) & 0xffffu;
        uint32_t w4 = (b >> 12) & 0xffffu;
        uint32_t w3 = (b >> 16) & 0xffffu;
        uint32_t w2 = s & 0xffffu;
        uint32_t w1 = (s >> 4) & 0xffffu;
        uint32_t w0 = (s >> 8) & 0xffffu;

        float2 d01 = exl3_decode_cb2_t<CB>(w0, w1);
        float2 d23 = exl3_decode_cb2_t<CB>(w2, w3);
        float2 d45 = exl3_decode_cb2_t<CB>(w4, w5);
        float2 d67 = exl3_decode_cb2_t<CB>(w6, w7);

        uint32_t kb = kt << 4;
        float x0 = __ldg(x_row + kb + r0);
        float x1 = __ldg(x_row + kb + r0 + 1u);
        float x2 = __ldg(x_row + kb + r0 + 8u);
        float x3 = __ldg(x_row + kb + r0 + 9u);

        acc_lo = fmaf(d01.x, x0, fmaf(d01.y, x1, fmaf(d23.x, x2, fmaf(d23.y, x3, acc_lo))));
        acc_hi = fmaf(d45.x, x0, fmaf(d45.y, x1, fmaf(d67.x, x2, fmaf(d67.y, x3, acc_hi))));
    }

    // Reduce across the 4 lanes sharing column c0 (lane & 3 == 0..3)
    acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 1u);
    acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 2u);
    acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 1u);
    acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 2u);

    if ((lane & 3u) == 0u) {
        float* y_row = y_h + static_cast<size_t>(row) * n_dim + nt * 16u;
        y_row[c0] = acc_lo;
        y_row[c0 + 8u] = acc_hi;
    }
}

template <uint32_t CB, uint32_t BPW>
__device__ __forceinline__ void exl3_bpw_gemv_body(
    float* __restrict__ y_h,
    const float* __restrict__ x_h,
    const uint32_t* __restrict__ trellis_u32,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t nt,
    uint32_t row
) {
    if constexpr (BPW == 4u) {
        exl3_4bpw_gemv_body<CB>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, row);
        return;
    }
    constexpr uint32_t WORDS = BPW * 8u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_tiles = n_dim >> 4;
    uint32_t k_tiles = k_dim >> 4;
    const float* x_row = x_h + static_cast<size_t>(row) * k_dim;
    const uint32_t r0 = (lane & 3u) << 1;
    const uint32_t c0 = ((lane >> 3) << 1) | ((lane >> 2) & 1u);

    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    #pragma unroll 2
    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        const uint32_t* tile = trellis_u32 + (static_cast<size_t>(kt) * n_tiles + nt) * WORDS;
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        exl3_extract8_lane<BPW>(tile, lane, w0, w1, w2, w3, w4, w5, w6, w7);

        float2 d01 = exl3_decode_cb2_t<CB>(w0, w1);
        float2 d23 = exl3_decode_cb2_t<CB>(w2, w3);
        float2 d45 = exl3_decode_cb2_t<CB>(w4, w5);
        float2 d67 = exl3_decode_cb2_t<CB>(w6, w7);

        uint32_t kb = kt << 4;
        float x0 = __ldg(x_row + kb + r0);
        float x1 = __ldg(x_row + kb + r0 + 1u);
        float x2 = __ldg(x_row + kb + r0 + 8u);
        float x3 = __ldg(x_row + kb + r0 + 9u);

        acc_lo = fmaf(d01.x, x0, fmaf(d01.y, x1, fmaf(d23.x, x2, fmaf(d23.y, x3, acc_lo))));
        acc_hi = fmaf(d45.x, x0, fmaf(d45.y, x1, fmaf(d67.x, x2, fmaf(d67.y, x3, acc_hi))));
    }

    acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 1u);
    acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 2u);
    acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 1u);
    acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 2u);

    if ((lane & 3u) == 0u) {
        float* y_row = y_h + static_cast<size_t>(row) * n_dim + nt * 16u;
        y_row[c0] = acc_lo;
        y_row[c0 + 8u] = acc_hi;
    }
}

template <uint32_t CB>
__device__ __forceinline__ void exl3_bpw_gemv_dispatch_cb(
    float* __restrict__ y_h,
    const float* __restrict__ x_h,
    const uint32_t* __restrict__ trellis_u32,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t nt,
    uint32_t row,
    uint32_t bpw
) {
    if (bpw == 4u || bpw == 0u) {
        exl3_4bpw_gemv_body<CB>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, row);
    } else if (bpw == 3u) {
        exl3_bpw_gemv_body<CB, 3u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, row);
    } else if (bpw == 5u) {
        exl3_bpw_gemv_body<CB, 5u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, row);
    } else if (bpw == 2u) {
        exl3_bpw_gemv_body<CB, 2u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, row);
    } else if (bpw == 6u) {
        exl3_bpw_gemv_body<CB, 6u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, row);
    }
}

__device__ __forceinline__ void exl3_bpw_gemv_dispatch(
    float* __restrict__ y_h,
    const float* __restrict__ x_h,
    const uint32_t* __restrict__ trellis_u32,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t nt,
    uint32_t row,
    uint32_t cb,
    uint32_t bpw
) {
    if (cb == 1u) {
        exl3_bpw_gemv_dispatch_cb<1u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, row, bpw);
    } else if (cb == 2u) {
        exl3_bpw_gemv_dispatch_cb<2u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, row, bpw);
    } else {
        exl3_bpw_gemv_dispatch_cb<0u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, row, bpw);
    }
}

// Zero-unpack EXL3 multi-bpw GEMV (`bpw in {2, 3, 4, 5, 6}`): y_h[row, :] = x_h[row, :] @ W_trellis
// Grid: (N / 16, rows, 1), Block: 32 threads.
extern "C" __global__ void smalltide_exl3_bpw_gemv_f32(
    float* __restrict__ y_h,
    const float* __restrict__ x_h,
    const uint32_t* __restrict__ trellis_u32,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t rows,
    uint32_t cb,
    uint32_t bpw
) {
    uint32_t nt = blockIdx.x;
    uint32_t row = blockIdx.y;
    if (nt >= (n_dim >> 4) || row >= rows) return;
    exl3_bpw_gemv_dispatch(y_h, x_h, trellis_u32, k_dim, n_dim, nt, row, cb, bpw);
}

// Zero-unpack EXL3 4bpw GEMV: y_h[row, :] = x_h[row, :] @ W_trellis
// W_trellis is stored as [K/16, N/16, 32] uint32 (= [K/16, N/16, 64] int16 in safetensors).
// Grid: (N / 16, rows, 1), Block: 32 threads (1 warp per 16-column tile -> 128..256 blocks per matvec).
extern "C" __global__ void smalltide_exl3_4bpw_gemv_f32(
    float* __restrict__ y_h,
    const float* __restrict__ x_h,
    const uint32_t* __restrict__ trellis_u32,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t rows,
    uint32_t cb
) {
    uint32_t nt = blockIdx.x;
    uint32_t row = blockIdx.y;
    if (nt >= (n_dim >> 4) || row >= rows) return;
    if (cb == 1u) {
        exl3_4bpw_gemv_body<1u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, row);
    } else if (cb == 2u) {
        exl3_4bpw_gemv_body<2u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, row);
    } else {
        exl3_4bpw_gemv_body<0u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, row);
    }
}

// Reconstructs [K/16, N/16, 32] uint32 EXL3 4bpw trellis tiles to row-major [K, N] fp16 (uint16_t)
// for Tensor Core prefill GEMM.
// Grid: (N / 16, K / 16, 1), Block: 32 threads (1 warp per 16x16 tile).
extern "C" __global__ void smalltide_exl3_4bpw_reconstruct_f16(
    uint16_t* __restrict__ w_out,
    const uint32_t* __restrict__ trellis_u32,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t cb
) {
    uint32_t nt = blockIdx.x;
    uint32_t kt = blockIdx.y;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_tiles = n_dim >> 4;
    uint32_t k_tiles = k_dim >> 4;
    if (nt >= n_tiles || kt >= k_tiles) return;

    const uint32_t* tile = trellis_u32 + (static_cast<size_t>(kt) * n_tiles + nt) * 32u;
    uint32_t b = tile[lane];
    uint32_t a = __shfl_sync(0xffffffffu, b, (lane + 31u) & 31u);
    uint32_t s;
    asm("shf.r.wrap.b32 %0, %1, %2, 20;" : "=r"(s) : "r"(b), "r"(a));

    uint32_t w7 = b & 0xffffu;
    uint32_t w6 = (b >> 4) & 0xffffu;
    uint32_t w5 = (b >> 8) & 0xffffu;
    uint32_t w4 = (b >> 12) & 0xffffu;
    uint32_t w3 = (b >> 16) & 0xffffu;
    uint32_t w2 = s & 0xffffu;
    uint32_t w1 = (s >> 4) & 0xffffu;
    uint32_t w0 = (s >> 8) & 0xffffu;

    __half2 d01 = exl3_decode_cb2_h2(w0, w1, cb);
    __half2 d23 = exl3_decode_cb2_h2(w2, w3, cb);
    __half2 d45 = exl3_decode_cb2_h2(w4, w5, cb);
    __half2 d67 = exl3_decode_cb2_h2(w6, w7, cb);

    uint32_t r0 = kt * 16u + ((lane & 3u) << 1);
    uint32_t c0 = nt * 16u + (((lane >> 3) << 1) | ((lane >> 2) & 1u));

    w_out[static_cast<size_t>(r0)      * n_dim + c0]      = __half_as_ushort(__low2half(d01));
    w_out[static_cast<size_t>(r0 + 1u) * n_dim + c0]      = __half_as_ushort(__high2half(d01));
    w_out[static_cast<size_t>(r0 + 8u) * n_dim + c0]      = __half_as_ushort(__low2half(d23));
    w_out[static_cast<size_t>(r0 + 9u) * n_dim + c0]      = __half_as_ushort(__high2half(d23));
    w_out[static_cast<size_t>(r0)      * n_dim + c0 + 8u] = __half_as_ushort(__low2half(d45));
    w_out[static_cast<size_t>(r0 + 1u) * n_dim + c0 + 8u] = __half_as_ushort(__high2half(d45));
    w_out[static_cast<size_t>(r0 + 8u) * n_dim + c0 + 8u] = __half_as_ushort(__low2half(d67));
    w_out[static_cast<size_t>(r0 + 9u) * n_dim + c0 + 8u] = __half_as_ushort(__high2half(d67));
}

// Reconstructs [K/16, N/16, bpw*8] uint32 EXL3 trellis tiles (`bpw in {2, 3, 4, 5, 6}`) to row-major [K, N] fp16.
// Grid: (N / 16, K / 16, 1), Block: 32 threads.
extern "C" __global__ void smalltide_exl3_bpw_reconstruct_f16(
    uint16_t* __restrict__ w_out,
    const uint32_t* __restrict__ trellis_u32,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t cb,
    uint32_t bpw
) {
    uint32_t nt = blockIdx.x;
    uint32_t kt = blockIdx.y;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_tiles = n_dim >> 4;
    uint32_t k_tiles = k_dim >> 4;
    if (nt >= n_tiles || kt >= k_tiles) return;
    if (bpw == 0u) bpw = 4u;

    uint32_t words = bpw * 8u;
    const uint32_t* tile = trellis_u32 + (static_cast<size_t>(kt) * n_tiles + nt) * words;
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u, w4 = 0u, w5 = 0u, w6 = 0u, w7 = 0u;
    if (bpw == 4u) {
        exl3_extract8_lane<4u>(tile, lane, w0, w1, w2, w3, w4, w5, w6, w7);
    } else if (bpw == 3u) {
        exl3_extract8_lane<3u>(tile, lane, w0, w1, w2, w3, w4, w5, w6, w7);
    } else if (bpw == 5u) {
        exl3_extract8_lane<5u>(tile, lane, w0, w1, w2, w3, w4, w5, w6, w7);
    } else if (bpw == 2u) {
        exl3_extract8_lane<2u>(tile, lane, w0, w1, w2, w3, w4, w5, w6, w7);
    } else if (bpw == 6u) {
        exl3_extract8_lane<6u>(tile, lane, w0, w1, w2, w3, w4, w5, w6, w7);
    }

    __half2 d01 = exl3_decode_cb2_h2(w0, w1, cb);
    __half2 d23 = exl3_decode_cb2_h2(w2, w3, cb);
    __half2 d45 = exl3_decode_cb2_h2(w4, w5, cb);
    __half2 d67 = exl3_decode_cb2_h2(w6, w7, cb);

    uint32_t r0 = kt * 16u + ((lane & 3u) << 1);
    uint32_t c0 = nt * 16u + (((lane >> 3) << 1) | ((lane >> 2) & 1u));

    w_out[static_cast<size_t>(r0)      * n_dim + c0]      = __half_as_ushort(__low2half(d01));
    w_out[static_cast<size_t>(r0 + 1u) * n_dim + c0]      = __half_as_ushort(__high2half(d01));
    w_out[static_cast<size_t>(r0 + 8u) * n_dim + c0]      = __half_as_ushort(__low2half(d23));
    w_out[static_cast<size_t>(r0 + 9u) * n_dim + c0]      = __half_as_ushort(__high2half(d23));
    w_out[static_cast<size_t>(r0)      * n_dim + c0 + 8u] = __half_as_ushort(__low2half(d45));
    w_out[static_cast<size_t>(r0 + 1u) * n_dim + c0 + 8u] = __half_as_ushort(__high2half(d45));
    w_out[static_cast<size_t>(r0 + 8u) * n_dim + c0 + 8u] = __half_as_ushort(__low2half(d67));
    w_out[static_cast<size_t>(r0 + 9u) * n_dim + c0 + 8u] = __half_as_ushort(__high2half(d67));
}

// =================================================================================================
// Fused Indirect EXL3 4bpw MoE Decode Kernels (CUDA-Graph-safe, TideLM slot_table indirection)
//
// ExpertSlabHeaderGpu layout for EXL3 4bpw (dtype_tag == 2):
//   w13_weight_offset = gate.trellis ([H/16, I/16, 32] uint32)
//   w13_scale_offset  = up.trellis   ([H/16, I/16, 32] uint32)
//   w2_weight_offset  = down.trellis ([I/16, H/16, 32] uint32)
//   w2_scale_offset   = fp16 scales table base
//   _reserved[0]      = codebook ID (0=3INST, 1=MCG, 2=MUL1)
//   _reserved[1]      = gate.suh offset ([H] fp16)
//   _reserved[2]      = gate.svh offset ([I] fp16)
//   _reserved[3]      = up.suh   offset ([H] fp16)
//   _reserved[4]      = up.svh   offset ([I] fp16)
//   _reserved[5]      = down.suh offset ([I] fp16)
//   _reserved[6]      = down.svh offset ([H] fp16)
// =================================================================================================

__device__ __forceinline__ void exl3_had_r_128_warp(
    float& v0, float& v1, float& v2, float& v3, uint32_t lane
) {
    float s0 = v0 + v1, d0 = v0 - v1;
    float s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    #pragma unroll
    for (uint32_t stride = 1u; stride < 32u; stride <<= 1u) {
        float p0 = __shfl_xor_sync(0xffffffffu, h0, stride);
        float p1 = __shfl_xor_sync(0xffffffffu, h1, stride);
        float p2 = __shfl_xor_sync(0xffffffffu, h2, stride);
        float p3 = __shfl_xor_sync(0xffffffffu, h3, stride);
        float sign = (lane & stride) ? -1.0f : 1.0f;
        h0 = sign * h0 + p0;
        h1 = sign * h1 + p1;
        h2 = sign * h2 + p2;
        h3 = sign * h3 + p3;
    }

    const float r_scale = 0.08838834764831845f; // 1 / sqrt(128)
    v0 = h0 * r_scale;
    v1 = h1 * r_scale;
    v2 = h2 * r_scale;
    v3 = h3 * r_scale;
}

__device__ __forceinline__ float exl3_silu_clamped_f32(float gate, float up, float swiglu_limit) {
    if (swiglu_limit > 0.0f) {
        gate = fminf(gate, swiglu_limit);
        up = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
    }
    return (gate / (1.0f + expf(-gate))) * up;
}

__device__ __forceinline__ const uint8_t* exl3_resolve_slab_ptr(
    const uint8_t* expert_pool,
    const uint32_t* slot_table,
    uint32_t exp_id,
    uint64_t slab_stride_bytes
) {
    if (slab_stride_bytes == 0ULL) {
        // Direct 64-bit UVA pointer table mode (`slot_table` is `const uint64_t* expert_ptrs`).
        // Seamlessly addresses Tier-0 VRAM, VRAM Rescue Ring, and Host-Mapped Zero-Copy Pinned RAM!
        uint64_t p = reinterpret_cast<const uint64_t*>(slot_table)[exp_id];
        return reinterpret_cast<const uint8_t*>(p);
    }
    uint32_t slot = slot_table[exp_id];
    if (slot == 0xFFFFFFFFu) return nullptr;
    return expert_pool + static_cast<size_t>(slot) * static_cast<size_t>(slab_stride_bytes);
}

// Stage 1: Prepare Hadamard-rotated inputs for gate & up across all top_k resident experts.
// Writes x_had[k_idx * 2 + is_up, :] = had_r_128(x * suh).
// Grid: (hidden_size / 128, top_k * 2, 1), Block: 32 threads.
extern "C" __global__ void smalltide_exl3_moe_prep_x_indirect(
    float* __restrict__ x_had,
    const float* __restrict__ x,
    const uint8_t* __restrict__ expert_pool,
    const uint32_t* __restrict__ slot_table,
    const uint32_t* __restrict__ topk_ids,
    uint64_t slab_stride_bytes,
    uint32_t hidden_size,
    uint32_t top_k
) {
    uint32_t row = blockIdx.y;
    uint32_t k_idx = row >> 1;
    uint32_t is_up = row & 1u;
    if (k_idx >= top_k) return;

    uint32_t exp_id = topk_ids[k_idx];
    const uint8_t* slab = exl3_resolve_slab_ptr(expert_pool, slot_table, exp_id, slab_stride_bytes);
    if (slab == nullptr) return;

    uint32_t chunk = blockIdx.x;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t elem_off = chunk * 128u + lane * 4u;
    if (elem_off >= hidden_size) return;

    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint16_t* suh = reinterpret_cast<const uint16_t*>(slab + hdr->_reserved[is_up ? 3u : 1u]);

    float4 v = *reinterpret_cast<const float4*>(x + elem_off);
    float h0 = v.x * exl3_f16_bits_to_f32(suh[elem_off + 0u]);
    float h1 = v.y * exl3_f16_bits_to_f32(suh[elem_off + 1u]);
    float h2 = v.z * exl3_f16_bits_to_f32(suh[elem_off + 2u]);
    float h3 = v.w * exl3_f16_bits_to_f32(suh[elem_off + 3u]);

    exl3_had_r_128_warp(h0, h1, h2, h3, lane);

    float* out_row = x_had + static_cast<size_t>(row) * hidden_size + elem_off;
    *reinterpret_cast<float4*>(out_row) = make_float4(h0, h1, h2, h3);
}

// Stage 2: Zero-unpack EXL3 4bpw gate & up GEMV across all top_k resident experts in parallel.
// Computes gate_up_h[k_idx * 2 + is_up, :] = x_had[k_idx * 2 + is_up, :] @ (is_up ? up : gate).trellis.
// Grid: (intermediate_size / 16, top_k * 2, 1), Block: 32 threads (2048 blocks for I=2048, top_k=8).
extern "C" __global__ void smalltide_exl3_moe_gate_up_indirect(
    float* __restrict__ gate_up_h,
    const float* __restrict__ x_had,
    const uint8_t* __restrict__ expert_pool,
    const uint32_t* __restrict__ slot_table,
    const uint32_t* __restrict__ topk_ids,
    uint64_t slab_stride_bytes,
    uint32_t hidden_size,
    uint32_t intermediate_size,
    uint32_t top_k
) {
    uint32_t row = blockIdx.y;
    uint32_t k_idx = row >> 1;
    uint32_t is_up = row & 1u;
    uint32_t nt = blockIdx.x;
    if (k_idx >= top_k || nt >= (intermediate_size >> 4)) return;

    uint32_t exp_id = topk_ids[k_idx];
    const uint8_t* slab = exl3_resolve_slab_ptr(expert_pool, slot_table, exp_id, slab_stride_bytes);
    if (slab == nullptr) return;

    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(
        slab + (is_up ? hdr->w13_scale_offset : hdr->w13_weight_offset)
    );
    uint32_t cb = hdr->_reserved[0];
    uint32_t bpw = hdr->_reserved[7];
    exl3_bpw_gemv_dispatch(gate_up_h, x_had, trellis, hidden_size, intermediate_size, nt, row, cb, bpw);
}

// Stage 3: Fused post-Hadamard + svh + clamped SwiGLU + down.suh + pre-Hadamard in registers!
// Reads gate_up_h[k_idx * 2 + 0/1, :], writes mid_had[k_idx, :] ready for down.trellis GEMV.
// Grid: (intermediate_size / 128, top_k, 1), Block: 32 threads.
extern "C" __global__ void smalltide_exl3_moe_swiglu_prep_down_indirect(
    float* __restrict__ mid_had,
    const float* __restrict__ gate_up_h,
    const uint8_t* __restrict__ expert_pool,
    const uint32_t* __restrict__ slot_table,
    const uint32_t* __restrict__ topk_ids,
    uint64_t slab_stride_bytes,
    uint32_t intermediate_size,
    uint32_t top_k,
    float swiglu_limit
) {
    uint32_t k_idx = blockIdx.y;
    if (k_idx >= top_k) return;

    uint32_t exp_id = topk_ids[k_idx];
    const uint8_t* slab = exl3_resolve_slab_ptr(expert_pool, slot_table, exp_id, slab_stride_bytes);
    if (slab == nullptr) return;

    uint32_t chunk = blockIdx.x;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t elem_off = chunk * 128u + lane * 4u;
    if (elem_off >= intermediate_size) return;

    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint16_t* gate_svh = reinterpret_cast<const uint16_t*>(slab + hdr->_reserved[2]);
    const uint16_t* up_svh   = reinterpret_cast<const uint16_t*>(slab + hdr->_reserved[4]);
    const uint16_t* down_suh = reinterpret_cast<const uint16_t*>(slab + hdr->_reserved[5]);

    const float* g_ptr = gate_up_h + static_cast<size_t>(k_idx * 2u) * intermediate_size + elem_off;
    const float* u_ptr = gate_up_h + static_cast<size_t>(k_idx * 2u + 1u) * intermediate_size + elem_off;
    float4 gv = *reinterpret_cast<const float4*>(g_ptr);
    float4 uv = *reinterpret_cast<const float4*>(u_ptr);

    float g0 = gv.x, g1 = gv.y, g2 = gv.z, g3 = gv.w;
    float u0 = uv.x, u1 = uv.y, u2 = uv.z, u3 = uv.w;
    exl3_had_r_128_warp(g0, g1, g2, g3, lane);
    exl3_had_r_128_warp(u0, u1, u2, u3, lane);

    g0 *= exl3_f16_bits_to_f32(gate_svh[elem_off + 0u]);
    g1 *= exl3_f16_bits_to_f32(gate_svh[elem_off + 1u]);
    g2 *= exl3_f16_bits_to_f32(gate_svh[elem_off + 2u]);
    g3 *= exl3_f16_bits_to_f32(gate_svh[elem_off + 3u]);

    u0 *= exl3_f16_bits_to_f32(up_svh[elem_off + 0u]);
    u1 *= exl3_f16_bits_to_f32(up_svh[elem_off + 1u]);
    u2 *= exl3_f16_bits_to_f32(up_svh[elem_off + 2u]);
    u3 *= exl3_f16_bits_to_f32(up_svh[elem_off + 3u]);

    float m0 = exl3_silu_clamped_f32(g0, u0, swiglu_limit) * exl3_f16_bits_to_f32(down_suh[elem_off + 0u]);
    float m1 = exl3_silu_clamped_f32(g1, u1, swiglu_limit) * exl3_f16_bits_to_f32(down_suh[elem_off + 1u]);
    float m2 = exl3_silu_clamped_f32(g2, u2, swiglu_limit) * exl3_f16_bits_to_f32(down_suh[elem_off + 2u]);
    float m3 = exl3_silu_clamped_f32(g3, u3, swiglu_limit) * exl3_f16_bits_to_f32(down_suh[elem_off + 3u]);

    exl3_had_r_128_warp(m0, m1, m2, m3, lane);

    float* out_row = mid_had + static_cast<size_t>(k_idx) * intermediate_size + elem_off;
    *reinterpret_cast<float4*>(out_row) = make_float4(m0, m1, m2, m3);
}

// Stage 4: Zero-unpack EXL3 4bpw down GEMV across all top_k resident experts in parallel.
// Computes down_h[k_idx, :] = mid_had[k_idx, :] @ down.trellis.
// Grid: (hidden_size / 16, top_k, 1), Block: 32 threads (2048 blocks for H=4096, top_k=8).
extern "C" __global__ void smalltide_exl3_moe_down_indirect(
    float* __restrict__ down_h,
    const float* __restrict__ mid_had,
    const uint8_t* __restrict__ expert_pool,
    const uint32_t* __restrict__ slot_table,
    const uint32_t* __restrict__ topk_ids,
    uint64_t slab_stride_bytes,
    uint32_t hidden_size,
    uint32_t intermediate_size,
    uint32_t top_k
) {
    uint32_t k_idx = blockIdx.y;
    uint32_t nt = blockIdx.x;
    if (k_idx >= top_k || nt >= (hidden_size >> 4)) return;

    uint32_t exp_id = topk_ids[k_idx];
    const uint8_t* slab = exl3_resolve_slab_ptr(expert_pool, slot_table, exp_id, slab_stride_bytes);
    if (slab == nullptr) return;

    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(slab + hdr->w2_weight_offset);
    uint32_t cb = hdr->_reserved[0];
    uint32_t bpw = hdr->_reserved[7];
    exl3_bpw_gemv_dispatch(down_h, mid_had, trellis, intermediate_size, hidden_size, nt, k_idx, cb, bpw);
}

// Stage 5: Fused post-Hadamard + down.svh + deterministic top_k weighted reduction!
// If accumulate != 0, adds to existing `out` (e.g. shared expert output or CPU miss sum).
// Grid: (hidden_size / 128, 1, 1), Block: 32 threads.
extern "C" __global__ void smalltide_exl3_moe_reduce_indirect(
    float* __restrict__ out,
    const float* __restrict__ down_h,
    const uint8_t* __restrict__ expert_pool,
    const uint32_t* __restrict__ slot_table,
    const uint32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    uint64_t slab_stride_bytes,
    uint32_t hidden_size,
    uint32_t top_k,
    uint32_t accumulate
) {
    uint32_t chunk = blockIdx.x;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t elem_off = chunk * 128u + lane * 4u;
    if (elem_off >= hidden_size) return;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (accumulate != 0u) {
        float4 cur = *reinterpret_cast<const float4*>(out + elem_off);
        a0 = cur.x; a1 = cur.y; a2 = cur.z; a3 = cur.w;
    }

    for (uint32_t k_idx = 0u; k_idx < top_k; ++k_idx) {
        uint32_t exp_id = topk_ids[k_idx];
        const uint8_t* slab = exl3_resolve_slab_ptr(expert_pool, slot_table, exp_id, slab_stride_bytes);
        if (slab == nullptr) continue;

        float w = topk_weights[k_idx];
        const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
        const uint16_t* down_svh = reinterpret_cast<const uint16_t*>(slab + hdr->_reserved[6]);

        const float* d_ptr = down_h + static_cast<size_t>(k_idx) * hidden_size + elem_off;
        float4 dv = *reinterpret_cast<const float4*>(d_ptr);
        float y0 = dv.x, y1 = dv.y, y2 = dv.z, y3 = dv.w;
        exl3_had_r_128_warp(y0, y1, y2, y3, lane);

        a0 = fmaf(y0 * exl3_f16_bits_to_f32(down_svh[elem_off + 0u]), w, a0);
        a1 = fmaf(y1 * exl3_f16_bits_to_f32(down_svh[elem_off + 1u]), w, a1);
        a2 = fmaf(y2 * exl3_f16_bits_to_f32(down_svh[elem_off + 2u]), w, a2);
        a3 = fmaf(y3 * exl3_f16_bits_to_f32(down_svh[elem_off + 3u]), w, a3);
    }

    *reinterpret_cast<float4*>(out + elem_off) = make_float4(a0, a1, a2, a3);
}

// =================================================================================================
// Batched Single-Slab EXL3 4bpw Kernels (for grouped prefill: `rows = m` tokens hitting one expert!)
// =================================================================================================

// Reads `slab` header at `slab_ptr` and prepares `x_had[rows, H] = had_r_128(x[rows, H] * suh)`.
// `scale_idx`: 1=gate.suh, 3=up.suh, 5=down.suh.
// Grid: (dim / 128, rows, 1), Block: 32.
extern "C" __global__ void smalltide_exl3_slab_pre_had_rows(
    float* __restrict__ out,
    const float* __restrict__ in,
    const uint8_t* __restrict__ slab,
    uint32_t dim,
    uint32_t rows,
    uint32_t scale_reserved_idx
) {
    uint32_t chunk = blockIdx.x;
    uint32_t row = blockIdx.y;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t elem_off = chunk * 128u + lane * 4u;
    if (row >= rows || elem_off >= dim) return;

    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint16_t* suh = reinterpret_cast<const uint16_t*>(slab + hdr->_reserved[scale_reserved_idx]);
    size_t base = static_cast<size_t>(row) * dim + elem_off;
    float4 v = *reinterpret_cast<const float4*>(in + base);
    float h0 = v.x * exl3_f16_bits_to_f32(suh[elem_off + 0u]);
    float h1 = v.y * exl3_f16_bits_to_f32(suh[elem_off + 1u]);
    float h2 = v.z * exl3_f16_bits_to_f32(suh[elem_off + 2u]);
    float h3 = v.w * exl3_f16_bits_to_f32(suh[elem_off + 3u]);
    exl3_had_r_128_warp(h0, h1, h2, h3, lane);
    *reinterpret_cast<float4*>(out + base) = make_float4(h0, h1, h2, h3);
}

// Forward declaration of compile-time-unrolled multi-row EXL3 GEMM helpers (defined below)
template<uint32_t CB>
__device__ __forceinline__ void exl3_4bpw_gemv_body_multi(
    float* __restrict__ y_h,
    const float* __restrict__ x_h,
    const uint32_t* __restrict__ trellis_u32,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t nt,
    uint32_t pair_off,
    uint32_t m_rows,
    uint32_t stride_mul,
    uint32_t sub_off
);

__device__ __forceinline__ void exl3_bpw_gemv_body_multi_dispatch(
    float* __restrict__ y_h,
    const float* __restrict__ x_h,
    const uint32_t* __restrict__ trellis_u32,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t nt,
    uint32_t pair_off,
    uint32_t m_rows,
    uint32_t stride_mul,
    uint32_t sub_off,
    uint32_t cb,
    uint32_t bpw
);

// Batched 8-row tiled zero-unpack EXL3 multi-bpw GEMM from a single packed slab (`proj_idx`: 0=gate, 1=up, 2=down).
// Each block dequantizes each 16x16 EXL3 weight tile ONCE and multiplies up to 8 consecutive rows in registers!
// Grid: (n_dim / 16, rows.div_ceil(8), 1), Block: 32.
extern "C" __global__ void smalltide_exl3_slab_gemv_rows(
    float* __restrict__ y_h,
    const float* __restrict__ x_h,
    const uint8_t* __restrict__ slab,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t rows,
    uint32_t proj_idx
) {
    uint32_t nt = blockIdx.x;
    uint32_t row0 = blockIdx.y * 8u;
    if (nt >= (n_dim >> 4) || row0 >= rows) return;
    uint32_t m = rows - row0;
    if (m > 8u) m = 8u;

    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    uint32_t off = (proj_idx == 0u) ? hdr->w13_weight_offset
                 : (proj_idx == 1u) ? hdr->w13_scale_offset
                                    : hdr->w2_weight_offset;
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(slab + off);
    uint32_t cb = hdr->_reserved[0];
    uint32_t bpw = hdr->_reserved[7];
    exl3_bpw_gemv_body_multi_dispatch(y_h, x_h, trellis, k_dim, n_dim, nt, row0, m, 1u, 0u, cb, bpw);
}

// Batched fused post-Had(gate, up) + svh + clamped SwiGLU + down.suh + pre-Had for `rows` tokens!
// Grid: (intermediate_size / 128, rows, 1), Block: 32.
extern "C" __global__ void smalltide_exl3_slab_swiglu_prep_down_rows(
    float* __restrict__ mid_had,
    const float* __restrict__ gate_h,
    const float* __restrict__ up_h,
    const uint8_t* __restrict__ slab,
    uint32_t intermediate_size,
    uint32_t rows,
    float swiglu_limit
) {
    uint32_t chunk = blockIdx.x;
    uint32_t row = blockIdx.y;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t elem_off = chunk * 128u + lane * 4u;
    if (row >= rows || elem_off >= intermediate_size) return;

    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint16_t* gate_svh = reinterpret_cast<const uint16_t*>(slab + hdr->_reserved[2]);
    const uint16_t* up_svh   = reinterpret_cast<const uint16_t*>(slab + hdr->_reserved[4]);
    const uint16_t* down_suh = reinterpret_cast<const uint16_t*>(slab + hdr->_reserved[5]);

    size_t base = static_cast<size_t>(row) * intermediate_size + elem_off;
    float4 gv = *reinterpret_cast<const float4*>(gate_h + base);
    float4 uv = *reinterpret_cast<const float4*>(up_h + base);
    float g0 = gv.x, g1 = gv.y, g2 = gv.z, g3 = gv.w;
    float u0 = uv.x, u1 = uv.y, u2 = uv.z, u3 = uv.w;
    exl3_had_r_128_warp(g0, g1, g2, g3, lane);
    exl3_had_r_128_warp(u0, u1, u2, u3, lane);

    g0 *= exl3_f16_bits_to_f32(gate_svh[elem_off + 0u]);
    g1 *= exl3_f16_bits_to_f32(gate_svh[elem_off + 1u]);
    g2 *= exl3_f16_bits_to_f32(gate_svh[elem_off + 2u]);
    g3 *= exl3_f16_bits_to_f32(gate_svh[elem_off + 3u]);

    u0 *= exl3_f16_bits_to_f32(up_svh[elem_off + 0u]);
    u1 *= exl3_f16_bits_to_f32(up_svh[elem_off + 1u]);
    u2 *= exl3_f16_bits_to_f32(up_svh[elem_off + 2u]);
    u3 *= exl3_f16_bits_to_f32(up_svh[elem_off + 3u]);

    float m0 = exl3_silu_clamped_f32(g0, u0, swiglu_limit) * exl3_f16_bits_to_f32(down_suh[elem_off + 0u]);
    float m1 = exl3_silu_clamped_f32(g1, u1, swiglu_limit) * exl3_f16_bits_to_f32(down_suh[elem_off + 1u]);
    float m2 = exl3_silu_clamped_f32(g2, u2, swiglu_limit) * exl3_f16_bits_to_f32(down_suh[elem_off + 2u]);
    float m3 = exl3_silu_clamped_f32(g3, u3, swiglu_limit) * exl3_f16_bits_to_f32(down_suh[elem_off + 3u]);
    exl3_had_r_128_warp(m0, m1, m2, m3, lane);

    *reinterpret_cast<float4*>(mid_had + base) = make_float4(m0, m1, m2, m3);
}

// Batched post-Had + down.svh + weighted scatter-add into `out[row_indices[r], :]`:
// `out[row_indices[r], :] += row_weights[r] * (had_r_128(down_h[r, :]) * down.svh)`.
// Grid: (hidden_size / 128, rows, 1), Block: 32.
extern "C" __global__ void smalltide_exl3_slab_post_scatter_add_rows(
    float* __restrict__ out,
    const float* __restrict__ down_h,
    const uint8_t* __restrict__ slab,
    const uint32_t* __restrict__ row_indices,
    const float* __restrict__ row_weights,
    uint32_t hidden_size,
    uint32_t rows
) {
    uint32_t chunk = blockIdx.x;
    uint32_t r = blockIdx.y;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t elem_off = chunk * 128u + lane * 4u;
    if (r >= rows || elem_off >= hidden_size) return;

    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint16_t* down_svh = reinterpret_cast<const uint16_t*>(slab + hdr->_reserved[6]);

    size_t src_base = static_cast<size_t>(r) * hidden_size + elem_off;
    float4 dv = *reinterpret_cast<const float4*>(down_h + src_base);
    float y0 = dv.x, y1 = dv.y, y2 = dv.z, y3 = dv.w;
    exl3_had_r_128_warp(y0, y1, y2, y3, lane);

    float w = row_weights[r];
    y0 *= exl3_f16_bits_to_f32(down_svh[elem_off + 0u]) * w;
    y1 *= exl3_f16_bits_to_f32(down_svh[elem_off + 1u]) * w;
    y2 *= exl3_f16_bits_to_f32(down_svh[elem_off + 2u]) * w;
    y3 *= exl3_f16_bits_to_f32(down_svh[elem_off + 3u]) * w;

    // Distinct tokens in one expert bucket have distinct `row_indices[r]`, so direct RMW is race-free!
    uint32_t dst_row = row_indices[r];
    float* dst = out + static_cast<size_t>(dst_row) * hidden_size + elem_off;
    float4 cur = *reinterpret_cast<const float4*>(dst);
    *reinterpret_cast<float4*>(dst) = make_float4(cur.x + y0, cur.y + y1, cur.z + y2, cur.w + y3);
}

// Gathers `x_in[row_indices[r], :]` -> `x_out[r, :]` for grouped prefill.
// Grid: (hidden_size / 256, rows, 1), Block: 256.
extern "C" __global__ void smalltide_gather_rows_f32(
    float* __restrict__ x_out,
    const float* __restrict__ x_in,
    const uint32_t* __restrict__ row_indices,
    uint32_t hidden_size,
    uint32_t rows
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = blockIdx.y;
    if (r >= rows || d >= hidden_size) return;
    uint32_t src_row = row_indices[r];
    x_out[static_cast<size_t>(r) * hidden_size + d] = x_in[static_cast<size_t>(src_row) * hidden_size + d];
}

// =================================================================================================
// Fused Multi-Token Unique-Expert EXL3 4bpw Speculative Verify Kernels (rows <= 8, 5 launches/layer!)
//
// Each unique active expert `u in 0..U` owns `m = unique_counts[u]` (`1..=8`) contiguous pairs
// `p0 .. p0 + m` where `p0 = unique_pair_off[u]`. The GEMM stages dequantize each 16x16 EXL3 trellis
// tile ONCE from VRAM/Ring/UVA and multiply ALL `m` tokens in registers -> 1x weight bandwidth,
// 100% SM saturation across all U experts in parallel, and bit-exact FP32 parity with decode-1!
// =================================================================================================

template<uint32_t CB, uint32_t M_STATIC>
__device__ __forceinline__ void exl3_process_tile_multi_s(
    float (&acc_lo)[M_STATIC],
    float (&acc_hi)[M_STATIC],
    const float* __restrict__ x_h,
    uint32_t b,
    uint32_t kt,
    uint32_t prev_lane,
    uint32_t r0,
    uint32_t k_dim,
    uint32_t pair_off,
    uint32_t m_rows,
    uint32_t stride_mul,
    uint32_t sub_off
) {
    uint32_t a = __shfl_sync(0xffffffffu, b, prev_lane);
    uint32_t s;
    asm("shf.r.wrap.b32 %0, %1, %2, 20;" : "=r"(s) : "r"(b), "r"(a));

    uint32_t w7 = b & 0xffffu;
    uint32_t w6 = (b >> 4) & 0xffffu;
    uint32_t w5 = (b >> 8) & 0xffffu;
    uint32_t w4 = (b >> 12) & 0xffffu;
    uint32_t w3 = (b >> 16) & 0xffffu;
    uint32_t w2 = s & 0xffffu;
    uint32_t w1 = (s >> 4) & 0xffffu;
    uint32_t w0 = (s >> 8) & 0xffffu;

    float2 d01 = exl3_decode_cb2_t<CB>(w0, w1);
    float2 d23 = exl3_decode_cb2_t<CB>(w2, w3);
    float2 d45 = exl3_decode_cb2_t<CB>(w4, w5);
    float2 d67 = exl3_decode_cb2_t<CB>(w6, w7);

    uint32_t kb = kt << 4;
    #pragma unroll
    for (uint32_t j = 0u; j < M_STATIC; ++j) {
        if (M_STATIC <= 7u || j < m_rows) {
            uint32_t x_row_idx = (pair_off + j) * stride_mul + sub_off;
            const float* xr = x_h + static_cast<size_t>(x_row_idx) * k_dim + kb;
            float2 x01 = __ldg(reinterpret_cast<const float2*>(xr + r0));
            float2 x23 = __ldg(reinterpret_cast<const float2*>(xr + r0 + 8u));
            acc_lo[j] = fmaf(d01.x, x01.x, fmaf(d01.y, x01.y, fmaf(d23.x, x23.x, fmaf(d23.y, x23.y, acc_lo[j]))));
            acc_hi[j] = fmaf(d45.x, x01.x, fmaf(d45.y, x01.y, fmaf(d67.x, x23.x, fmaf(d67.y, x23.y, acc_hi[j]))));
        }
    }
}

template<uint32_t CB, uint32_t M_STATIC>
__device__ __forceinline__ void exl3_4bpw_gemv_body_multi_s(
    float* __restrict__ y_h,
    const float* __restrict__ x_h,
    const uint32_t* __restrict__ trellis_u32,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t nt,
    uint32_t pair_off,
    uint32_t m_rows,
    uint32_t stride_mul, // 2 for gate_up (interleaved gate/up), 1 for down
    uint32_t sub_off     // 0=gate / down, 1=up
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_tiles = n_dim >> 4;
    uint32_t k_tiles = k_dim >> 4;
    const uint32_t r0 = (lane & 3u) << 1;
    const uint32_t c0 = ((lane >> 3) << 1) | ((lane >> 2) & 1u);
    const uint32_t prev_lane = (lane + 31u) & 31u;

    // Compile-time constant M_STATIC guarantees acc_lo / acc_hi stay 100% in hardware registers (ZERO local spills!)
    float acc_lo[M_STATIC];
    float acc_hi[M_STATIC];
    #pragma unroll
    for (uint32_t j = 0u; j < M_STATIC; ++j) {
        acc_lo[j] = 0.0f;
        acc_hi[j] = 0.0f;
    }

    const size_t tile_stride = static_cast<size_t>(n_tiles) * 32u;
    const uint32_t* t_ptr = trellis_u32 + static_cast<size_t>(nt) * 32u + lane;
    if ((k_tiles & 3u) == 0u && k_tiles >= 8u) {
        // 8-ahead software-pipelined cold GDDR7 prefetch: hides cold round-trip latency past __shfl_sync!
        uint32_t cur0 = __ldg(t_ptr + 0u * tile_stride);
        uint32_t cur1 = __ldg(t_ptr + 1u * tile_stride);
        uint32_t cur2 = __ldg(t_ptr + 2u * tile_stride);
        uint32_t cur3 = __ldg(t_ptr + 3u * tile_stride);
        t_ptr += 4u * tile_stride;
        for (uint32_t kt = 0u; kt + 4u < k_tiles; kt += 4u) {
            uint32_t nxt0 = __ldg(t_ptr + 0u * tile_stride);
            uint32_t nxt1 = __ldg(t_ptr + 1u * tile_stride);
            uint32_t nxt2 = __ldg(t_ptr + 2u * tile_stride);
            uint32_t nxt3 = __ldg(t_ptr + 3u * tile_stride);
            t_ptr += 4u * tile_stride;
            exl3_process_tile_multi_s<CB, M_STATIC>(acc_lo, acc_hi, x_h, cur0, kt + 0u, prev_lane, r0, k_dim, pair_off, m_rows, stride_mul, sub_off);
            exl3_process_tile_multi_s<CB, M_STATIC>(acc_lo, acc_hi, x_h, cur1, kt + 1u, prev_lane, r0, k_dim, pair_off, m_rows, stride_mul, sub_off);
            exl3_process_tile_multi_s<CB, M_STATIC>(acc_lo, acc_hi, x_h, cur2, kt + 2u, prev_lane, r0, k_dim, pair_off, m_rows, stride_mul, sub_off);
            exl3_process_tile_multi_s<CB, M_STATIC>(acc_lo, acc_hi, x_h, cur3, kt + 3u, prev_lane, r0, k_dim, pair_off, m_rows, stride_mul, sub_off);
            cur0 = nxt0; cur1 = nxt1; cur2 = nxt2; cur3 = nxt3;
        }
        uint32_t last = k_tiles - 4u;
        exl3_process_tile_multi_s<CB, M_STATIC>(acc_lo, acc_hi, x_h, cur0, last + 0u, prev_lane, r0, k_dim, pair_off, m_rows, stride_mul, sub_off);
        exl3_process_tile_multi_s<CB, M_STATIC>(acc_lo, acc_hi, x_h, cur1, last + 1u, prev_lane, r0, k_dim, pair_off, m_rows, stride_mul, sub_off);
        exl3_process_tile_multi_s<CB, M_STATIC>(acc_lo, acc_hi, x_h, cur2, last + 2u, prev_lane, r0, k_dim, pair_off, m_rows, stride_mul, sub_off);
        exl3_process_tile_multi_s<CB, M_STATIC>(acc_lo, acc_hi, x_h, cur3, last + 3u, prev_lane, r0, k_dim, pair_off, m_rows, stride_mul, sub_off);
    } else {
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            uint32_t b = __ldg(t_ptr);
            t_ptr += tile_stride;
            exl3_process_tile_multi_s<CB, M_STATIC>(acc_lo, acc_hi, x_h, b, kt, prev_lane, r0, k_dim, pair_off, m_rows, stride_mul, sub_off);
        }
    }

    #pragma unroll
    for (uint32_t j = 0u; j < M_STATIC; ++j) {
        if (M_STATIC <= 7u || j < m_rows) {
            float lo = acc_lo[j];
            float hi = acc_hi[j];
            lo += __shfl_xor_sync(0xffffffffu, lo, 1u);
            lo += __shfl_xor_sync(0xffffffffu, lo, 2u);
            hi += __shfl_xor_sync(0xffffffffu, hi, 1u);
            hi += __shfl_xor_sync(0xffffffffu, hi, 2u);
            if ((lane & 3u) == 0u) {
                uint32_t y_row_idx = (pair_off + j) * stride_mul + sub_off;
                float* y_row = y_h + static_cast<size_t>(y_row_idx) * n_dim + nt * 16u;
                y_row[c0] = lo;
                y_row[c0 + 8u] = hi;
            }
        }
    }
}

__device__ __forceinline__ float4 exl3_load_f16x4_f32(const uint16_t* p) {
    uint2 raw = __ldg(reinterpret_cast<const uint2*>(p));
    float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

template<uint32_t CB>
__device__ __forceinline__ void exl3_4bpw_gemv_body_multi(
    float* __restrict__ y_h,
    const float* __restrict__ x_h,
    const uint32_t* __restrict__ trellis_u32,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t nt,
    uint32_t pair_off,
    uint32_t m_rows,
    uint32_t stride_mul,
    uint32_t sub_off
) {
    if (m_rows == 1u) {
        exl3_4bpw_gemv_body_multi_s<CB, 1u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, pair_off, 1u, stride_mul, sub_off);
    } else if (m_rows == 2u) {
        exl3_4bpw_gemv_body_multi_s<CB, 2u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, pair_off, 2u, stride_mul, sub_off);
    } else if (m_rows == 3u) {
        exl3_4bpw_gemv_body_multi_s<CB, 3u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, pair_off, 3u, stride_mul, sub_off);
    } else if (m_rows == 4u) {
        exl3_4bpw_gemv_body_multi_s<CB, 4u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, pair_off, 4u, stride_mul, sub_off);
    } else if (m_rows == 5u) {
        exl3_4bpw_gemv_body_multi_s<CB, 5u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, pair_off, 5u, stride_mul, sub_off);
    } else if (m_rows == 6u) {
        exl3_4bpw_gemv_body_multi_s<CB, 6u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, pair_off, 6u, stride_mul, sub_off);
    } else if (m_rows == 7u) {
        exl3_4bpw_gemv_body_multi_s<CB, 7u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, pair_off, 7u, stride_mul, sub_off);
    } else {
        exl3_4bpw_gemv_body_multi_s<CB, 8u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off);
    }
}

template<uint32_t CB, uint32_t BPW, uint32_t M_STATIC>
__device__ __forceinline__ void exl3_process_tile_bpw_reg_s(
    float (&acc_lo)[M_STATIC],
    float (&acc_hi)[M_STATIC],
    const float* __restrict__ x_h,
    uint32_t raw,
    uint32_t kt,
    uint32_t i0,
    uint32_t i2,
    uint32_t s2,
    uint32_t r0,
    uint32_t k_dim,
    uint32_t pair_off,
    uint32_t m_rows,
    uint32_t stride_mul,
    uint32_t sub_off
) {
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    uint32_t a = __shfl_sync(0xffffffffu, raw, i0);
    uint32_t b = __shfl_sync(0xffffffffu, raw, i2);
    if constexpr (BPW == 2u) {
        uint32_t v = __funnelshift_r(b, a, s2);
        w7 = v & 0xffffu;
        w6 = (v >> 2) & 0xffffu;
        w5 = (v >> 4) & 0xffffu;
        w4 = (v >> 6) & 0xffffu;
        w3 = (v >> 8) & 0xffffu;
        w2 = (v >> 10) & 0xffffu;
        w1 = (v >> 12) & 0xffffu;
        w0 = (v >> 14) & 0xffffu;
    } else {
        // BPW == 3u: s2 is lane-constant in {0, 8, 16, 24} -> 100% 32-bit funnel shift!
        uint32_t hi4 = __funnelshift_r(b, a, s2);
        uint32_t lo4 = (s2 == 24u) ? (a >> 4) : __funnelshift_r(b, a, s2 + 12u);
        w7 = hi4 & 0xffffu;
        w6 = (hi4 >> 3) & 0xffffu;
        w5 = (hi4 >> 6) & 0xffffu;
        w4 = (hi4 >> 9) & 0xffffu;
        w3 = lo4 & 0xffffu;
        w2 = (lo4 >> 3) & 0xffffu;
        w1 = (lo4 >> 6) & 0xffffu;
        w0 = (lo4 >> 9) & 0xffffu;
    }

    float2 d01 = exl3_decode_cb2_t<CB>(w0, w1);
    float2 d23 = exl3_decode_cb2_t<CB>(w2, w3);
    float2 d45 = exl3_decode_cb2_t<CB>(w4, w5);
    float2 d67 = exl3_decode_cb2_t<CB>(w6, w7);

    uint32_t kb = kt << 4;
    #pragma unroll
    for (uint32_t j = 0u; j < M_STATIC; ++j) {
        if (M_STATIC <= 2u || j < m_rows) {
            uint32_t x_row_idx = (pair_off + j) * stride_mul + sub_off;
            const float* xr = x_h + static_cast<size_t>(x_row_idx) * k_dim + kb;
            float2 x01 = __ldg(reinterpret_cast<const float2*>(xr + r0));
            float2 x23 = __ldg(reinterpret_cast<const float2*>(xr + r0 + 8u));
            acc_lo[j] = fmaf(d01.x, x01.x, fmaf(d01.y, x01.y, fmaf(d23.x, x23.x, fmaf(d23.y, x23.y, acc_lo[j]))));
            acc_hi[j] = fmaf(d45.x, x01.x, fmaf(d45.y, x01.y, fmaf(d67.x, x23.x, fmaf(d67.y, x23.y, acc_hi[j]))));
        }
    }
}

template<uint32_t CB, uint32_t BPW, uint32_t M_STATIC>
__device__ __forceinline__ void exl3_process_tile_bpw56_reg_s(
    float (&acc_lo)[M_STATIC],
    float (&acc_hi)[M_STATIC],
    const float* __restrict__ x_h,
    uint32_t raw0,
    uint32_t raw1,
    uint32_t kt,
    uint32_t meta_a,
    uint32_t meta_b,
    uint32_t r0,
    uint32_t k_dim,
    uint32_t pair_off,
    uint32_t m_rows,
    uint32_t stride_mul,
    uint32_t sub_off
) {
    // Unpack lane-constant shuffle indices & shifts from 2 packed registers:
    // bits [0..4]=i0_l, [5]=i0_hi, [6..10]=i2_l, [11]=i2_hi, [12..16]=s2
    uint32_t i0a_l = meta_a & 31u;
    uint32_t i2a_l = (meta_a >> 6) & 31u;
    uint32_t s2a   = (meta_a >> 12) & 31u;
    uint32_t a0_lo = __shfl_sync(0xffffffffu, raw0, i0a_l);
    uint32_t a0_hi = __shfl_sync(0xffffffffu, raw1, i0a_l);
    uint32_t b0_lo = __shfl_sync(0xffffffffu, raw0, i2a_l);
    uint32_t b0_hi = __shfl_sync(0xffffffffu, raw1, i2a_l);
    uint32_t a0 = (meta_a & 32u)   ? a0_hi : a0_lo;
    uint32_t b0 = (meta_a & 2048u) ? b0_hi : b0_lo;

    uint32_t i0b_l = meta_b & 31u;
    uint32_t i2b_l = (meta_b >> 6) & 31u;
    uint32_t s2b   = (meta_b >> 12) & 31u;
    uint32_t a1_lo = __shfl_sync(0xffffffffu, raw0, i0b_l);
    uint32_t a1_hi = __shfl_sync(0xffffffffu, raw1, i0b_l);
    uint32_t b1_lo = __shfl_sync(0xffffffffu, raw0, i2b_l);
    uint32_t b1_hi = __shfl_sync(0xffffffffu, raw1, i2b_l);
    uint32_t a1 = (meta_b & 32u)   ? a1_hi : a1_lo;
    uint32_t b1 = (meta_b & 2048u) ? b1_hi : b1_lo;

    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    if constexpr (BPW == 5u) {
        uint32_t v0 = __funnelshift_r(b0, a0, s2a);
        w3 = v0 & 0xffffu;
        w2 = (v0 >> 5) & 0xffffu;
        w1 = (v0 >> 10) & 0xffffu;
        w0 = (v0 >> 15) & 0xffffu;

        uint32_t v1 = __funnelshift_r(b1, a1, s2b);
        w7 = v1 & 0xffffu;
        w6 = (v1 >> 5) & 0xffffu;
        w5 = (v1 >> 10) & 0xffffu;
        w4 = (v1 >> 15) & 0xffffu;
    } else {
        // BPW == 6u
        uint32_t v0 = __funnelshift_r(b0, a0, s2a);
        w3 = v0 & 0xffffu;
        w2 = (v0 >> 6) & 0xffffu;
        w1 = (v0 >> 12) & 0xffffu;
        w0 = ((s2a < 14u) ? __funnelshift_r(b0, a0, s2a + 18u) : (a0 >> (s2a - 14u))) & 0xffffu;

        uint32_t v1 = __funnelshift_r(b1, a1, s2b);
        w7 = v1 & 0xffffu;
        w6 = (v1 >> 6) & 0xffffu;
        w5 = (v1 >> 12) & 0xffffu;
        w4 = ((s2b < 14u) ? __funnelshift_r(b1, a1, s2b + 18u) : (a1 >> (s2b - 14u))) & 0xffffu;
    }

    float2 d01 = exl3_decode_cb2_t<CB>(w0, w1);
    float2 d23 = exl3_decode_cb2_t<CB>(w2, w3);
    float2 d45 = exl3_decode_cb2_t<CB>(w4, w5);
    float2 d67 = exl3_decode_cb2_t<CB>(w6, w7);

    uint32_t kb = kt << 4;
    #pragma unroll
    for (uint32_t j = 0u; j < M_STATIC; ++j) {
        if (M_STATIC <= 2u || j < m_rows) {
            uint32_t x_row_idx = (pair_off + j) * stride_mul + sub_off;
            const float* xr = x_h + static_cast<size_t>(x_row_idx) * k_dim + kb;
            float2 x01 = __ldg(reinterpret_cast<const float2*>(xr + r0));
            float2 x23 = __ldg(reinterpret_cast<const float2*>(xr + r0 + 8u));
            acc_lo[j] = fmaf(d01.x, x01.x, fmaf(d01.y, x01.y, fmaf(d23.x, x23.x, fmaf(d23.y, x23.y, acc_lo[j]))));
            acc_hi[j] = fmaf(d45.x, x01.x, fmaf(d45.y, x01.y, fmaf(d67.x, x23.x, fmaf(d67.y, x23.y, acc_hi[j]))));
        }
    }
}

template<uint32_t CB, uint32_t BPW, uint32_t M_STATIC>
__device__ __forceinline__ void exl3_bpw_gemv_body_multi_s(
    float* __restrict__ y_h,
    const float* __restrict__ x_h,
    const uint32_t* __restrict__ trellis_u32,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t nt,
    uint32_t pair_off,
    uint32_t m_rows,
    uint32_t stride_mul,
    uint32_t sub_off
) {
    constexpr uint32_t WORDS = BPW * 8u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_tiles = n_dim >> 4;
    uint32_t k_tiles = k_dim >> 4;
    const uint32_t r0 = (lane & 3u) << 1;
    const uint32_t c0 = ((lane >> 3) << 1) | ((lane >> 2) & 1u);

    float acc_lo[M_STATIC];
    float acc_hi[M_STATIC];
    #pragma unroll
    for (uint32_t j = 0u; j < M_STATIC; ++j) {
        acc_lo[j] = 0.0f;
        acc_hi[j] = 0.0f;
    }

    const size_t tile_stride = static_cast<size_t>(n_tiles) * WORDS;
    if constexpr (BPW == 2u || BPW == 3u) {
        // Precompute lane-constant shuffle indices and bit shifts ONCE before the kt loop!
        uint32_t i0_c, i2_c, s2_c;
        if constexpr (BPW == 2u) {
            i2_c = lane >> 1;
            i0_c = (i2_c + 15u) & 15u;
            s2_c = (lane & 1u) ? 0u : 16u;
        } else {
            int t_off = static_cast<int>(lane << 3);
            int b1 = (t_off + 257) * 3;
            int b0 = b1 - 16;
            int b2 = b1 + 21;
            int ti0 = b0 >> 5; if (ti0 >= 24) ti0 -= 24;
            int ti2 = (b2 - 1) >> 5; if (ti2 >= 24) ti2 -= 24;
            i0_c = static_cast<uint32_t>(ti0);
            i2_c = static_cast<uint32_t>(ti2);
            s2_c = static_cast<uint32_t>((-b2) & 31);
        }
        // Clamp inactive lanes to offset 0 so all 32 lanes execute branchless __ldg within the same cache line!
        const uint32_t ld_lane = (lane < WORDS) ? lane : 0u;
        if ((k_tiles & 3u) == 0u && k_tiles >= 8u) {
            const uint32_t* t_ptr = trellis_u32 + static_cast<size_t>(nt) * WORDS + ld_lane;
            uint32_t cur0 = __ldg(t_ptr + 0u * tile_stride);
            uint32_t cur1 = __ldg(t_ptr + 1u * tile_stride);
            uint32_t cur2 = __ldg(t_ptr + 2u * tile_stride);
            uint32_t cur3 = __ldg(t_ptr + 3u * tile_stride);
            t_ptr += 4u * tile_stride;
            for (uint32_t kt = 0u; kt + 4u < k_tiles; kt += 4u) {
                uint32_t nxt0 = __ldg(t_ptr + 0u * tile_stride);
                uint32_t nxt1 = __ldg(t_ptr + 1u * tile_stride);
                uint32_t nxt2 = __ldg(t_ptr + 2u * tile_stride);
                uint32_t nxt3 = __ldg(t_ptr + 3u * tile_stride);
                t_ptr += 4u * tile_stride;
                exl3_process_tile_bpw_reg_s<CB, BPW, M_STATIC>(acc_lo, acc_hi, x_h, cur0, kt + 0u, i0_c, i2_c, s2_c, r0, k_dim, pair_off, m_rows, stride_mul, sub_off);
                exl3_process_tile_bpw_reg_s<CB, BPW, M_STATIC>(acc_lo, acc_hi, x_h, cur1, kt + 1u, i0_c, i2_c, s2_c, r0, k_dim, pair_off, m_rows, stride_mul, sub_off);
                exl3_process_tile_bpw_reg_s<CB, BPW, M_STATIC>(acc_lo, acc_hi, x_h, cur2, kt + 2u, i0_c, i2_c, s2_c, r0, k_dim, pair_off, m_rows, stride_mul, sub_off);
                exl3_process_tile_bpw_reg_s<CB, BPW, M_STATIC>(acc_lo, acc_hi, x_h, cur3, kt + 3u, i0_c, i2_c, s2_c, r0, k_dim, pair_off, m_rows, stride_mul, sub_off);
                cur0 = nxt0; cur1 = nxt1; cur2 = nxt2; cur3 = nxt3;
            }
            uint32_t last = k_tiles - 4u;
            exl3_process_tile_bpw_reg_s<CB, BPW, M_STATIC>(acc_lo, acc_hi, x_h, cur0, last + 0u, i0_c, i2_c, s2_c, r0, k_dim, pair_off, m_rows, stride_mul, sub_off);
            exl3_process_tile_bpw_reg_s<CB, BPW, M_STATIC>(acc_lo, acc_hi, x_h, cur1, last + 1u, i0_c, i2_c, s2_c, r0, k_dim, pair_off, m_rows, stride_mul, sub_off);
            exl3_process_tile_bpw_reg_s<CB, BPW, M_STATIC>(acc_lo, acc_hi, x_h, cur2, last + 2u, i0_c, i2_c, s2_c, r0, k_dim, pair_off, m_rows, stride_mul, sub_off);
            exl3_process_tile_bpw_reg_s<CB, BPW, M_STATIC>(acc_lo, acc_hi, x_h, cur3, last + 3u, i0_c, i2_c, s2_c, r0, k_dim, pair_off, m_rows, stride_mul, sub_off);
        } else {
            const uint32_t* t_ptr = trellis_u32 + static_cast<size_t>(nt) * WORDS + ld_lane;
            for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                uint32_t raw = __ldg(t_ptr);
                t_ptr += tile_stride;
                exl3_process_tile_bpw_reg_s<CB, BPW, M_STATIC>(acc_lo, acc_hi, x_h, raw, kt, i0_c, i2_c, s2_c, r0, k_dim, pair_off, m_rows, stride_mul, sub_off);
            }
        }
    } else {
        // BPW == 5u (WORDS = 40, EXTRA = 8) or BPW == 6u (WORDS = 48, EXTRA = 16):
        // Compact 2-register metadata + warp-cooperative 1-ahead pipelined coalesced __ldg!
        constexpr int words_i = static_cast<int>(WORDS);
        constexpr uint32_t EXTRA = WORDS - 32u;
        int t_off = static_cast<int>(lane << 3);
        int b0a = (t_off + 257) * static_cast<int>(BPW) - 16;
        int b2a = b0a + 3 * static_cast<int>(BPW) + 16;
        int ti0a = b0a >> 5; if (ti0a >= words_i) ti0a -= words_i;
        int ti2a = (b2a - 1) >> 5; if (ti2a >= words_i) ti2a -= words_i;
        const uint32_t meta_a = (static_cast<uint32_t>(ti0a & 31))
            | ((ti0a >= 32) ? 32u : 0u)
            | (static_cast<uint32_t>(ti2a & 31) << 6)
            | ((ti2a >= 32) ? 2048u : 0u)
            | (static_cast<uint32_t>((-b2a) & 31) << 12);

        int b0b = (t_off + 4 + 257) * static_cast<int>(BPW) - 16;
        int b2b = b0b + 3 * static_cast<int>(BPW) + 16;
        int ti0b = b0b >> 5; if (ti0b >= words_i) ti0b -= words_i;
        int ti2b = (b2b - 1) >> 5; if (ti2b >= words_i) ti2b -= words_i;
        const uint32_t meta_b = (static_cast<uint32_t>(ti0b & 31))
            | ((ti0b >= 32) ? 32u : 0u)
            | (static_cast<uint32_t>(ti2b & 31) << 6)
            | ((ti2b >= 32) ? 2048u : 0u)
            | (static_cast<uint32_t>((-b2b) & 31) << 12);

        const uint32_t ld_lane1 = 32u + ((lane < EXTRA) ? lane : 0u);
        const uint32_t* t_ptr0 = trellis_u32 + static_cast<size_t>(nt) * WORDS + lane;
        const uint32_t* t_ptr1 = trellis_u32 + static_cast<size_t>(nt) * WORDS + ld_lane1;
        uint32_t cur0 = __ldg(t_ptr0);
        uint32_t cur1 = __ldg(t_ptr1);
        t_ptr0 += tile_stride;
        t_ptr1 += tile_stride;
        for (uint32_t kt = 0u; kt + 1u < k_tiles; ++kt) {
            uint32_t nxt0 = __ldg(t_ptr0);
            uint32_t nxt1 = __ldg(t_ptr1);
            t_ptr0 += tile_stride;
            t_ptr1 += tile_stride;
            exl3_process_tile_bpw56_reg_s<CB, BPW, M_STATIC>(acc_lo, acc_hi, x_h, cur0, cur1, kt, meta_a, meta_b, r0, k_dim, pair_off, m_rows, stride_mul, sub_off);
            cur0 = nxt0; cur1 = nxt1;
        }
        exl3_process_tile_bpw56_reg_s<CB, BPW, M_STATIC>(acc_lo, acc_hi, x_h, cur0, cur1, k_tiles - 1u, meta_a, meta_b, r0, k_dim, pair_off, m_rows, stride_mul, sub_off);
    }

    #pragma unroll
    for (uint32_t j = 0u; j < M_STATIC; ++j) {
        if (M_STATIC <= 2u || j < m_rows) {
            float lo = acc_lo[j];
            float hi = acc_hi[j];
            lo += __shfl_xor_sync(0xffffffffu, lo, 1u);
            lo += __shfl_xor_sync(0xffffffffu, lo, 2u);
            hi += __shfl_xor_sync(0xffffffffu, hi, 1u);
            hi += __shfl_xor_sync(0xffffffffu, hi, 2u);
            if ((lane & 3u) == 0u) {
                uint32_t y_row_idx = (pair_off + j) * stride_mul + sub_off;
                float* y_row = y_h + static_cast<size_t>(y_row_idx) * n_dim + nt * 16u;
                y_row[c0] = lo;
                y_row[c0 + 8u] = hi;
            }
        }
    }
}

template<uint32_t CB, uint32_t BPW>
__device__ __forceinline__ void exl3_bpw_gemv_body_multi(
    float* __restrict__ y_h,
    const float* __restrict__ x_h,
    const uint32_t* __restrict__ trellis_u32,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t nt,
    uint32_t pair_off,
    uint32_t m_rows,
    uint32_t stride_mul,
    uint32_t sub_off
) {
    if (m_rows == 1u) {
        exl3_bpw_gemv_body_multi_s<CB, BPW, 1u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, pair_off, 1u, stride_mul, sub_off);
    } else if (m_rows == 2u) {
        exl3_bpw_gemv_body_multi_s<CB, BPW, 2u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, pair_off, 2u, stride_mul, sub_off);
    } else if (m_rows <= 4u) {
        exl3_bpw_gemv_body_multi_s<CB, BPW, 4u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off);
    } else {
        exl3_bpw_gemv_body_multi_s<CB, BPW, 8u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off);
    }
}

template<uint32_t CB>
__device__ __forceinline__ void exl3_bpw_gemv_body_multi_cb(
    float* __restrict__ y_h,
    const float* __restrict__ x_h,
    const uint32_t* __restrict__ trellis_u32,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t nt,
    uint32_t pair_off,
    uint32_t m_rows,
    uint32_t stride_mul,
    uint32_t sub_off,
    uint32_t bpw
) {
    if (bpw == 4u || bpw == 0u) {
        exl3_4bpw_gemv_body_multi<CB>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off);
    } else if (bpw == 3u) {
        exl3_bpw_gemv_body_multi<CB, 3u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off);
    } else if (bpw == 5u) {
        exl3_bpw_gemv_body_multi<CB, 5u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off);
    } else if (bpw == 2u) {
        exl3_bpw_gemv_body_multi<CB, 2u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off);
    } else if (bpw == 6u) {
        exl3_bpw_gemv_body_multi<CB, 6u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off);
    }
}

__device__ __forceinline__ void exl3_bpw_gemv_body_multi_dispatch(
    float* __restrict__ y_h,
    const float* __restrict__ x_h,
    const uint32_t* __restrict__ trellis_u32,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t nt,
    uint32_t pair_off,
    uint32_t m_rows,
    uint32_t stride_mul,
    uint32_t sub_off,
    uint32_t cb,
    uint32_t bpw
) {
    if (cb == 1u) {
        exl3_bpw_gemv_body_multi_cb<1u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off, bpw);
    } else if (cb == 2u) {
        exl3_bpw_gemv_body_multi_cb<2u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off, bpw);
    } else {
        exl3_bpw_gemv_body_multi_cb<0u>(y_h, x_h, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off, bpw);
    }
}

// Stage 0 (Verify GPU-side planner): Warp-parallel `__match_any_sync` deduplication of resident
// experts (`gpu_ptr_table[e] != 0`) + exact `renorm_skipped` row scaling across `rows * top_k <= 64`
// routed pairs in ~2 us (ZERO CPU sync, ZERO H2D copy, ZERO serial O(N^2) lane-0 bottleneck!).
// Grid: (1, 1, 1), Block: 32 (1 warp).
extern "C" __global__ void smalltide_exl3_plan_verify_gpu(
    uint64_t* __restrict__ unique_ptrs,    // [64]
    uint32_t* __restrict__ unique_pair_off,// [64]
    uint32_t* __restrict__ unique_counts,  // [64]
    uint32_t* __restrict__ pair_unique,    // [64]
    uint32_t* __restrict__ pair_row,       // [64]
    int32_t*  __restrict__ row_pair_ids,   // [64]
    float*    __restrict__ row_pair_wts,   // [64]
    uint32_t* __restrict__ plan_counts,    // [2] = {num_unique, num_pairs}
    const uint32_t* __restrict__ topk_ids, // [rows, top_k]
    const float* __restrict__ topk_weights,// [rows, top_k]
    const uint64_t* __restrict__ gpu_ptr_table, // [n_routed_experts]
    uint32_t rows,
    uint32_t top_k,
    uint32_t renorm_skipped
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t total = rows * top_k;
    if (total > 64u) total = 64u;

    uint32_t i0 = lane;
    uint32_t i1 = lane + 32u;
    uint32_t id0 = (i0 < total) ? topk_ids[i0] : 0xffffffffu;
    float    wt0 = (i0 < total) ? topk_weights[i0] : 0.0f;
    uint64_t ptr0 = (i0 < total) ? gpu_ptr_table[id0] : 0ull;

    uint32_t id1 = (i1 < total) ? topk_ids[i1] : 0xffffffffu;
    float    wt1 = (i1 < total) ? topk_weights[i1] : 0.0f;
    uint64_t ptr1 = (i1 < total) ? gpu_ptr_table[id1] : 0ull;

    // 1. Optional exact `renorm_skipped` row scaling (`min(2.0, w_sum / kept_w_sum)`).
    if (renorm_skipped != 0u) {
        if (top_k == 8u) {
            // Fast 8-lane sub-warp shuffle reduction: 4 rows in `lo` + 4 rows in `hi` simultaneously!
            float ws0 = wt0;
            float ks0 = (ptr0 != 0ull) ? wt0 : 0.0f;
            float ws1 = wt1;
            float ks1 = (ptr1 != 0ull) ? wt1 : 0.0f;
            #pragma unroll
            for (uint32_t off = 4u; off > 0u; off >>= 1u) {
                ws0 += __shfl_xor_sync(0xffffffffu, ws0, off, 8);
                ks0 += __shfl_xor_sync(0xffffffffu, ks0, off, 8);
                ws1 += __shfl_xor_sync(0xffffffffu, ws1, off, 8);
                ks1 += __shfl_xor_sync(0xffffffffu, ks1, off, 8);
            }
            uint32_t skip0_all = __ballot_sync(0xffffffffu, i0 < total && ptr0 == 0ull);
            uint32_t skip1_all = __ballot_sync(0xffffffffu, i1 < total && ptr1 == 0ull);
            uint32_t rshift = (lane & ~7u);
            if (((skip0_all >> rshift) & 0xffu) != 0u && ks0 > 1e-6f) {
                wt0 *= fminf(ws0 / ks0, 2.0f);
            }
            if (((skip1_all >> rshift) & 0xffu) != 0u && ks1 > 1e-6f) {
                wt1 *= fminf(ws1 / ks1, 2.0f);
            }
        } else {
            __shared__ float s_wt_all[64];
            __shared__ uint8_t s_ok_all[64];
            __shared__ float s_rsc[8];
            s_wt_all[i0] = wt0;
            s_ok_all[i0] = (ptr0 != 0ull) ? 1u : 0u;
            s_wt_all[i1] = wt1;
            s_ok_all[i1] = (ptr1 != 0ull) ? 1u : 0u;
            __syncwarp(0xffffffffu);
            if (lane < rows && lane < 8u) {
                float ws = 0.0f, ks = 0.0f;
                bool any_sk = false;
                uint32_t base = lane * top_k;
                for (uint32_t k = 0u; k < top_k && base + k < total; ++k) {
                    float w = s_wt_all[base + k];
                    ws += w;
                    if (s_ok_all[base + k]) ks += w; else any_sk = true;
                }
                s_rsc[lane] = (any_sk && ks > 1e-6f) ? fminf(ws / ks, 2.0f) : 1.0f;
            }
            __syncwarp(0xffffffffu);
            if (i0 < total) { uint32_t r0 = i0 / top_k; if (r0 < 8u) wt0 *= s_rsc[r0]; }
            if (i1 < total) { uint32_t r1 = i1 / top_k; if (r1 < 8u) wt1 *= s_rsc[r1]; }
        }
    }

    __shared__ uint32_t s_uid[64];
    __shared__ uint64_t s_uptr[64];
    __shared__ uint32_t s_ucnt0[32];
    __shared__ uint32_t s_ucnt[64];
    __shared__ uint32_t s_upoff[64];
    __shared__ uint32_t s_f1_u[32];
    __shared__ uint32_t s_f1_base[32];

    const uint32_t lt_mask = (1u << lane) - 1u;

    // 2. Warp-parallel dedup of lower half `0..32` using hardware `__match_any_sync`.
    uint32_t valid0 = __ballot_sync(0xffffffffu, ptr0 != 0ull);
    uint32_t match0 = __match_any_sync(0xffffffffu, id0) & valid0;
    bool is_first0 = (ptr0 != 0ull) && ((match0 & lt_mask) == 0u);
    uint32_t first0_mask = __ballot_sync(0xffffffffu, is_first0);
    uint32_t nu0 = __popc(first0_mask);
    if (is_first0) {
        uint32_t u0 = __popc(first0_mask & lt_mask);
        uint32_t c0 = __popc(match0);
        s_uid[u0] = id0;
        s_uptr[u0] = ptr0;
        s_ucnt0[u0] = c0;
        s_ucnt[u0] = c0;
    }
    uint32_t my_u0 = 0u;
    uint32_t my_rank0 = 0u;
    if (ptr0 != 0ull) {
        uint32_t fl0 = static_cast<uint32_t>(__ffs(match0) - 1);
        my_u0 = __popc(first0_mask & ((1u << fl0) - 1u));
        my_rank0 = __popc(match0 & lt_mask);
    }
    __syncwarp(0xffffffffu);

    // 3. Warp-parallel dedup of upper half `32..64` (only when `total > 32`).
    uint32_t nu = nu0;
    uint32_t my_u1 = 0u;
    uint32_t my_rank1 = 0u;
    if (total > 32u) {
        uint32_t valid1 = __ballot_sync(0xffffffffu, ptr1 != 0ull);
        uint32_t match1 = __match_any_sync(0xffffffffu, id1) & valid1;
        bool is_first1 = (ptr1 != 0ull) && ((match1 & lt_mask) == 0u);
        int32_t found = -1;
        if (is_first1) {
            for (uint32_t u = 0u; u < nu0; ++u) {
                if (s_uid[u] == id1) {
                    found = static_cast<int32_t>(u);
                    break;
                }
            }
        }
        bool is_new1 = is_first1 && (found < 0);
        uint32_t new1_mask = __ballot_sync(0xffffffffu, is_new1);
        uint32_t nu1 = __popc(new1_mask);
        if (is_first1) {
            uint32_t c1 = __popc(match1);
            if (found >= 0) {
                uint32_t uf = static_cast<uint32_t>(found);
                s_ucnt[uf] = s_ucnt0[uf] + c1;
                s_f1_u[lane] = uf;
                s_f1_base[lane] = s_ucnt0[uf];
            } else {
                uint32_t u1 = nu0 + __popc(new1_mask & lt_mask);
                s_uid[u1] = id1;
                s_uptr[u1] = ptr1;
                s_ucnt[u1] = c1;
                s_f1_u[lane] = u1;
                s_f1_base[lane] = 0u;
            }
        }
        __syncwarp(0xffffffffu);
        if (ptr1 != 0ull) {
            uint32_t fl1 = static_cast<uint32_t>(__ffs(match1) - 1);
            my_u1 = s_f1_u[fl1];
            my_rank1 = s_f1_base[fl1] + __popc(match1 & lt_mask);
        }
        nu = nu0 + nu1;
    }

    // 4. Warp-parallel prefix sum of `s_ucnt[0..nu]` (`nu <= 64`) + coalesced unique-table writes.
    uint32_t c_lo = (lane < nu) ? s_ucnt[lane] : 0u;
    uint32_t inc_lo = c_lo;
    #pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1u) {
        uint32_t v = __shfl_up_sync(0xffffffffu, inc_lo, off);
        if (lane >= off) inc_lo += v;
    }
    uint32_t exc_lo = inc_lo - c_lo;
    uint32_t sum_lo = __shfl_sync(0xffffffffu, inc_lo, 31);
    if (lane < nu) {
        s_upoff[lane] = exc_lo;
        unique_ptrs[lane] = s_uptr[lane];
        unique_pair_off[lane] = exc_lo;
        unique_counts[lane] = c_lo;
    }

    uint32_t np = sum_lo;
    if (nu > 32u) {
        uint32_t idx_hi = lane + 32u;
        uint32_t c_hi = (idx_hi < nu) ? s_ucnt[idx_hi] : 0u;
        uint32_t inc_hi = c_hi;
        #pragma unroll
        for (uint32_t off = 1u; off < 32u; off <<= 1u) {
            uint32_t v = __shfl_up_sync(0xffffffffu, inc_hi, off);
            if (lane >= off) inc_hi += v;
        }
        uint32_t exc_hi = sum_lo + inc_hi - c_hi;
        np = sum_lo + __shfl_sync(0xffffffffu, inc_hi, 31);
        if (idx_hi < nu) {
            s_upoff[idx_hi] = exc_hi;
            unique_ptrs[idx_hi] = s_uptr[idx_hi];
            unique_pair_off[idx_hi] = exc_hi;
            unique_counts[idx_hi] = c_hi;
        }
    }
    if (lane == 0u) {
        plan_counts[0] = nu;
        plan_counts[1] = np;
    }
    __syncwarp(0xffffffffu);

    // 5. Parallel scatter of pair & row tables across all 32 lanes.
    if (i0 < total) {
        if (ptr0 != 0ull) {
            uint32_t p0 = s_upoff[my_u0] + my_rank0;
            pair_unique[p0] = my_u0;
            pair_row[p0] = (top_k == 8u) ? (i0 >> 3) : (i0 / top_k);
            row_pair_ids[i0] = static_cast<int32_t>(p0);
            row_pair_wts[i0] = wt0;
        } else {
            row_pair_ids[i0] = -1;
            row_pair_wts[i0] = 0.0f;
        }
    }
    if (i1 < total) {
        if (ptr1 != 0ull) {
            uint32_t p1 = s_upoff[my_u1] + my_rank1;
            pair_unique[p1] = my_u1;
            pair_row[p1] = (top_k == 8u) ? (i1 >> 3) : (i1 / top_k);
            row_pair_ids[i1] = static_cast<int32_t>(p1);
            row_pair_wts[i1] = wt1;
        } else {
            row_pair_ids[i1] = -1;
            row_pair_wts[i1] = 0.0f;
        }
    }
}

// Stage 1 (Verify): Prepare Hadamard-rotated inputs for gate & up across all P active (expert, row) pairs.
// Grid: ((hidden_size / 128 + W - 1) / W, num_pairs * 2, 1), Block: W * 32 (W = 4 -> 128 threads).
extern "C" __global__ void smalltide_exl3_verify_prep_x(
    float* __restrict__ x_had,
    const float* __restrict__ x_in,
    const uint64_t* __restrict__ unique_ptrs,
    const uint32_t* __restrict__ pair_unique,
    const uint32_t* __restrict__ pair_row,
    uint32_t hidden_size,
    uint32_t num_pairs,
    const uint32_t* __restrict__ plan_counts
) {
    uint32_t row_out = blockIdx.y;
    uint32_t p = row_out >> 1;
    uint32_t is_up = row_out & 1u;
    uint32_t np = (plan_counts != nullptr) ? plan_counts[1] : num_pairs;
    if (p >= np) return;

    const uint8_t* slab = reinterpret_cast<const uint8_t*>(unique_ptrs[pair_unique[p]]);
    if (slab == nullptr) return;

    uint32_t chunk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t elem_off = chunk * 128u + lane * 4u;
    if (elem_off >= hidden_size) return;

    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint16_t* suh = reinterpret_cast<const uint16_t*>(slab + hdr->_reserved[is_up ? 3u : 1u]);
    uint32_t src_row = pair_row[p];
    float4 xv = __ldg(reinterpret_cast<const float4*>(x_in + static_cast<size_t>(src_row) * hidden_size + elem_off));
    float4 sv = exl3_load_f16x4_f32(suh + elem_off);
    float h0 = xv.x * sv.x;
    float h1 = xv.y * sv.y;
    float h2 = xv.z * sv.z;
    float h3 = xv.w * sv.w;
    exl3_had_r_128_warp(h0, h1, h2, h3, lane);

    float* dst = x_had + static_cast<size_t>(row_out) * hidden_size + elem_off;
    *reinterpret_cast<float4*>(dst) = make_float4(h0, h1, h2, h3);
}

// Stage 2 (Verify): Fused unique-expert multi-token gate & up EXL3 4bpw GEMM!
// Grid: ((intermediate_size / 16 + W - 1) / W, num_unique * 2, 1), Block: W * 32 (W = 4 -> 128 threads).
extern "C" __global__ __launch_bounds__(128, 6) void smalltide_exl3_verify_gate_up(
    float* __restrict__ gate_up_h,
    const float* __restrict__ x_had,
    const uint64_t* __restrict__ unique_ptrs,
    const uint32_t* __restrict__ unique_pair_off,
    const uint32_t* __restrict__ unique_counts,
    uint32_t hidden_size,
    uint32_t intermediate_size,
    uint32_t num_unique,
    const uint32_t* __restrict__ plan_counts
) {
    uint32_t uy = blockIdx.y;
    uint32_t u = uy >> 1;
    uint32_t is_up = uy & 1u;
    uint32_t nt = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    uint32_t nu = (plan_counts != nullptr) ? plan_counts[0] : num_unique;
    if (u >= nu || nt >= (intermediate_size >> 4)) return;

    const uint8_t* slab = reinterpret_cast<const uint8_t*>(unique_ptrs[u]);
    uint32_t m = unique_counts[u];
    if (slab == nullptr || m == 0u) return;
    if (m > 8u) m = 8u;
    uint32_t p0 = unique_pair_off[u];

    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(
        slab + (is_up ? hdr->w13_scale_offset : hdr->w13_weight_offset)
    );
    uint32_t cb = hdr->_reserved[0];
    uint32_t bpw = hdr->_reserved[7];
    exl3_bpw_gemv_body_multi_dispatch(gate_up_h, x_had, trellis, hidden_size, intermediate_size, nt, p0, m, 2u, is_up, cb, bpw);
}

// Stage 3 (Verify): Fused post-Had(gate, up) + svh + clamped SwiGLU + down.suh + pre-Had across all P pairs.
// Grid: ((intermediate_size / 128 + W - 1) / W, num_pairs, 1), Block: W * 32 (W = 4 -> 128 threads).
extern "C" __global__ void smalltide_exl3_verify_swiglu_prep_down(
    float* __restrict__ mid_had,
    const float* __restrict__ gate_up_h,
    const uint64_t* __restrict__ unique_ptrs,
    const uint32_t* __restrict__ pair_unique,
    uint32_t intermediate_size,
    uint32_t num_pairs,
    float swiglu_limit,
    const uint32_t* __restrict__ plan_counts
) {
    uint32_t p = blockIdx.y;
    uint32_t np = (plan_counts != nullptr) ? plan_counts[1] : num_pairs;
    if (p >= np) return;
    const uint8_t* slab = reinterpret_cast<const uint8_t*>(unique_ptrs[pair_unique[p]]);
    if (slab == nullptr) return;

    uint32_t chunk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t elem_off = chunk * 128u + lane * 4u;
    if (elem_off >= intermediate_size) return;

    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint16_t* gate_svh = reinterpret_cast<const uint16_t*>(slab + hdr->_reserved[2]);
    const uint16_t* up_svh   = reinterpret_cast<const uint16_t*>(slab + hdr->_reserved[4]);
    const uint16_t* down_suh = reinterpret_cast<const uint16_t*>(slab + hdr->_reserved[5]);

    const float* g_ptr = gate_up_h + static_cast<size_t>(p * 2u) * intermediate_size + elem_off;
    const float* u_ptr = gate_up_h + static_cast<size_t>(p * 2u + 1u) * intermediate_size + elem_off;
    float4 gv = *reinterpret_cast<const float4*>(g_ptr);
    float4 uv = *reinterpret_cast<const float4*>(u_ptr);

    float g0 = gv.x, g1 = gv.y, g2 = gv.z, g3 = gv.w;
    float u0 = uv.x, u1 = uv.y, u2 = uv.z, u3 = uv.w;
    exl3_had_r_128_warp(g0, g1, g2, g3, lane);
    exl3_had_r_128_warp(u0, u1, u2, u3, lane);

    float4 gsv = exl3_load_f16x4_f32(gate_svh + elem_off);
    float4 usv = exl3_load_f16x4_f32(up_svh + elem_off);
    float4 dsu = exl3_load_f16x4_f32(down_suh + elem_off);

    g0 *= gsv.x; g1 *= gsv.y; g2 *= gsv.z; g3 *= gsv.w;
    u0 *= usv.x; u1 *= usv.y; u2 *= usv.z; u3 *= usv.w;

    float m0 = exl3_silu_clamped_f32(g0, u0, swiglu_limit) * dsu.x;
    float m1 = exl3_silu_clamped_f32(g1, u1, swiglu_limit) * dsu.y;
    float m2 = exl3_silu_clamped_f32(g2, u2, swiglu_limit) * dsu.z;
    float m3 = exl3_silu_clamped_f32(g3, u3, swiglu_limit) * dsu.w;

    exl3_had_r_128_warp(m0, m1, m2, m3, lane);

    float* out_row = mid_had + static_cast<size_t>(p) * intermediate_size + elem_off;
    *reinterpret_cast<float4*>(out_row) = make_float4(m0, m1, m2, m3);
}

// Stage 4 (Verify): Fused unique-expert multi-token down EXL3 4bpw GEMM!
// Grid: ((hidden_size / 16 + W - 1) / W, num_unique, 1), Block: W * 32 (W = 4 -> 128 threads).
extern "C" __global__ __launch_bounds__(128, 6) void smalltide_exl3_verify_down(
    float* __restrict__ down_h,
    const float* __restrict__ mid_had,
    const uint64_t* __restrict__ unique_ptrs,
    const uint32_t* __restrict__ unique_pair_off,
    const uint32_t* __restrict__ unique_counts,
    uint32_t hidden_size,
    uint32_t intermediate_size,
    uint32_t num_unique,
    const uint32_t* __restrict__ plan_counts
) {
    uint32_t u = blockIdx.y;
    uint32_t nt = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    uint32_t nu = (plan_counts != nullptr) ? plan_counts[0] : num_unique;
    if (u >= nu || nt >= (hidden_size >> 4)) return;

    const uint8_t* slab = reinterpret_cast<const uint8_t*>(unique_ptrs[u]);
    uint32_t m = unique_counts[u];
    if (slab == nullptr || m == 0u) return;
    if (m > 8u) m = 8u;
    uint32_t p0 = unique_pair_off[u];

    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(slab + hdr->w2_weight_offset);
    uint32_t cb = hdr->_reserved[0];
    uint32_t bpw = hdr->_reserved[7];
    exl3_bpw_gemv_body_multi_dispatch(down_h, mid_had, trellis, intermediate_size, hidden_size, nt, p0, m, 1u, 0u, cb, bpw);
}

// Stage 5 (Verify): Deterministic post-Had + down.svh + weighted reduction across all `rows` tokens!
// Grid: ((hidden_size / 128 + W - 1) / W, rows, 1), Block: W * 32 (W = 4 -> 128 threads).
extern "C" __global__ void smalltide_exl3_verify_reduce(
    float* __restrict__ out,
    const float* __restrict__ down_h,
    const uint64_t* __restrict__ unique_ptrs,
    const uint32_t* __restrict__ pair_unique,
    const int32_t* __restrict__ row_pair_ids,  // [rows, top_k] (-1 if skipped)
    const float* __restrict__ row_pair_wts,    // [rows, top_k]
    uint32_t hidden_size,
    uint32_t rows,
    uint32_t top_k,
    uint32_t accumulate
) {
    uint32_t r = blockIdx.y;
    uint32_t chunk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t elem_off = chunk * 128u + lane * 4u;
    if (r >= rows || elem_off >= hidden_size) return;

    float* dst = out + static_cast<size_t>(r) * hidden_size + elem_off;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (accumulate != 0u) {
        float4 cur = *reinterpret_cast<const float4*>(dst);
        a0 = cur.x; a1 = cur.y; a2 = cur.z; a3 = cur.w;
    }

    const int32_t* rp_ids = row_pair_ids + static_cast<size_t>(r) * top_k;
    const float* rp_wts = row_pair_wts + static_cast<size_t>(r) * top_k;
    for (uint32_t k = 0u; k < top_k; ++k) {
        int32_t p = rp_ids[k];
        if (p < 0) continue;
        const uint8_t* slab = reinterpret_cast<const uint8_t*>(unique_ptrs[pair_unique[p]]);
        if (slab == nullptr) continue;

        float w = rp_wts[k];
        const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
        const uint16_t* down_svh = reinterpret_cast<const uint16_t*>(slab + hdr->_reserved[6]);

        const float* d_ptr = down_h + static_cast<size_t>(p) * hidden_size + elem_off;
        float4 dv = *reinterpret_cast<const float4*>(d_ptr);
        float y0 = dv.x, y1 = dv.y, y2 = dv.z, y3 = dv.w;
        exl3_had_r_128_warp(y0, y1, y2, y3, lane);

        float4 sv = exl3_load_f16x4_f32(down_svh + elem_off);
        a0 = fmaf(y0 * sv.x, w, a0);
        a1 = fmaf(y1 * sv.y, w, a1);
        a2 = fmaf(y2 * sv.z, w, a2);
        a3 = fmaf(y3 * sv.w, w, a3);
    }

    *reinterpret_cast<float4*>(dst) = make_float4(a0, a1, a2, a3);
}

// =================================================================================================
// Fused Multi-Expert EXL3 4bpw WMMA Tensor-Core Prefill Kernels (5 launches/batch, 64 rows/weight!)
//
// EXL3 16x16 trellis tiles decode with ZERO shuffles and ZERO shared memory directly into the exact
// `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` B-operand register layout (`b0_lo, b1_lo,
// b0_hi, b1_hi`). Each warp processes up to 64 tokens (`RG = 4`) per weight load on FP16 Tensor
// Cores with FP32 accumulation.
// =================================================================================================

__device__ __forceinline__ uint32_t exl3_pack_f16x2_clamped(float a, float b) {
    a = fminf(fmaxf(a, -65504.0f), 65504.0f);
    b = fminf(fmaxf(b, -65504.0f), 65504.0f);
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

template <uint32_t CB, uint32_t RG>
__device__ __forceinline__ void exl3_prefill_wmma_step4(
    MmaTile16x16 (&c)[RG],
    const uint16_t* __restrict__ xr_base,
    size_t row_stride,
    uint32_t m_rows,
    uint32_t g,
    uint32_t b,
    uint32_t kt,
    uint32_t prev_lane,
    uint32_t k_off_lo,
    uint32_t k_off_hi
) {
    uint32_t a = __shfl_sync(0xffffffffu, b, prev_lane);
    uint32_t s;
    asm("shf.r.wrap.b32 %0, %1, %2, 20;" : "=r"(s) : "r"(b), "r"(a));
    uint32_t b0_lo = exl3_decode_cb2_h2_u32_t<CB>((s >> 8) & 0xffffu, (s >> 4) & 0xffffu);
    uint32_t b1_lo = exl3_decode_cb2_h2_u32_t<CB>(s & 0xffffu, (b >> 16) & 0xffffu);
    uint32_t b0_hi = exl3_decode_cb2_h2_u32_t<CB>((b >> 12) & 0xffffu, (b >> 8) & 0xffffu);
    uint32_t b1_hi = exl3_decode_cb2_h2_u32_t<CB>((b >> 4) & 0xffffu, b & 0xffffu);

    uint32_t kb = kt << 4;
    uint32_t kl = kb + k_off_lo;
    uint32_t kh = kb + k_off_hi;
    #pragma unroll
    for (uint32_t rg = 0u; rg < RG; ++rg) {
        uint32_t ma = 16u * rg + g;
        uint32_t mb = ma + 8u;
        const uint16_t* r0 = xr_base + static_cast<size_t>(ma) * row_stride;
        const uint16_t* r1 = xr_base + static_cast<size_t>(mb) * row_stride;
        uint32_t a0 = (ma < m_rows) ? __ldg(reinterpret_cast<const uint32_t*>(r0 + kl)) : 0u;
        uint32_t a1 = (mb < m_rows) ? __ldg(reinterpret_cast<const uint32_t*>(r1 + kl)) : 0u;
        uint32_t a2 = (ma < m_rows) ? __ldg(reinterpret_cast<const uint32_t*>(r0 + kh)) : 0u;
        uint32_t a3 = (mb < m_rows) ? __ldg(reinterpret_cast<const uint32_t*>(r1 + kh)) : 0u;
        st_mma_16x16x16_f16(c[rg], a0, a1, a2, a3, b0_lo, b1_lo, b0_hi, b1_hi);
    }
}

template <uint32_t CB, uint32_t BPW, uint32_t RG>
__device__ __forceinline__ void exl3_bpw_gemm_wmma_body(
    float* __restrict__ y_h,
    const uint16_t* __restrict__ x_h_f16,
    const uint32_t* __restrict__ trellis_u32,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t nt,
    uint32_t pair_off,
    uint32_t m_rows,
    uint32_t stride_mul,
    uint32_t sub_off
) {
    constexpr uint32_t WORDS = BPW * 8u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t n_tiles = n_dim >> 4;
    uint32_t k_tiles = k_dim >> 4;

    const size_t row_stride = static_cast<size_t>(stride_mul) * k_dim;
    const uint16_t* xr_base = x_h_f16 + (static_cast<size_t>(pair_off) * stride_mul + sub_off) * k_dim;
    MmaTile16x16 c[RG];
    #pragma unroll
    for (uint32_t rg = 0u; rg < RG; ++rg) {
        c[rg] = mma_zero();
    }

    uint32_t k_off_lo = tid << 1;
    uint32_t k_off_hi = k_off_lo + 8u;

    if constexpr (BPW == 4u) {
        const uint32_t prev_lane = (lane + 31u) & 31u;
        const size_t tile_stride = static_cast<size_t>(n_tiles) * 32u;
        const uint32_t* t_ptr = trellis_u32 + static_cast<size_t>(nt) * 32u + lane;
        if ((k_tiles & 3u) == 0u && k_tiles >= 8u) {
            uint32_t cur0 = __ldg(t_ptr + 0u * tile_stride);
            uint32_t cur1 = __ldg(t_ptr + 1u * tile_stride);
            uint32_t cur2 = __ldg(t_ptr + 2u * tile_stride);
            uint32_t cur3 = __ldg(t_ptr + 3u * tile_stride);
            t_ptr += 4u * tile_stride;
            for (uint32_t kt = 0u; kt + 4u < k_tiles; kt += 4u) {
                uint32_t nxt0 = __ldg(t_ptr + 0u * tile_stride);
                uint32_t nxt1 = __ldg(t_ptr + 1u * tile_stride);
                uint32_t nxt2 = __ldg(t_ptr + 2u * tile_stride);
                uint32_t nxt3 = __ldg(t_ptr + 3u * tile_stride);
                t_ptr += 4u * tile_stride;
                exl3_prefill_wmma_step4<CB, RG>(c, xr_base, row_stride, m_rows, g, cur0, kt + 0u, prev_lane, k_off_lo, k_off_hi);
                exl3_prefill_wmma_step4<CB, RG>(c, xr_base, row_stride, m_rows, g, cur1, kt + 1u, prev_lane, k_off_lo, k_off_hi);
                exl3_prefill_wmma_step4<CB, RG>(c, xr_base, row_stride, m_rows, g, cur2, kt + 2u, prev_lane, k_off_lo, k_off_hi);
                exl3_prefill_wmma_step4<CB, RG>(c, xr_base, row_stride, m_rows, g, cur3, kt + 3u, prev_lane, k_off_lo, k_off_hi);
                cur0 = nxt0; cur1 = nxt1; cur2 = nxt2; cur3 = nxt3;
            }
            uint32_t last = k_tiles - 4u;
            exl3_prefill_wmma_step4<CB, RG>(c, xr_base, row_stride, m_rows, g, cur0, last + 0u, prev_lane, k_off_lo, k_off_hi);
            exl3_prefill_wmma_step4<CB, RG>(c, xr_base, row_stride, m_rows, g, cur1, last + 1u, prev_lane, k_off_lo, k_off_hi);
            exl3_prefill_wmma_step4<CB, RG>(c, xr_base, row_stride, m_rows, g, cur2, last + 2u, prev_lane, k_off_lo, k_off_hi);
            exl3_prefill_wmma_step4<CB, RG>(c, xr_base, row_stride, m_rows, g, cur3, last + 3u, prev_lane, k_off_lo, k_off_hi);
        } else {
            for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                uint32_t b = __ldg(t_ptr);
                t_ptr += tile_stride;
                exl3_prefill_wmma_step4<CB, RG>(c, xr_base, row_stride, m_rows, g, b, kt, prev_lane, k_off_lo, k_off_hi);
            }
        }
    } else {
        #pragma unroll 2
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            const uint32_t* tile = trellis_u32 + (static_cast<size_t>(kt) * n_tiles + nt) * WORDS;
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            exl3_extract8_lane<BPW>(tile, lane, w0, w1, w2, w3, w4, w5, w6, w7);

            uint32_t b0_lo = exl3_decode_cb2_h2_u32_t<CB>(w0, w1);
            uint32_t b1_lo = exl3_decode_cb2_h2_u32_t<CB>(w2, w3);
            uint32_t b0_hi = exl3_decode_cb2_h2_u32_t<CB>(w4, w5);
            uint32_t b1_hi = exl3_decode_cb2_h2_u32_t<CB>(w6, w7);

            uint32_t kb = kt << 4;
            uint32_t kl = kb + k_off_lo;
            uint32_t kh = kb + k_off_hi;
            #pragma unroll
            for (uint32_t rg = 0u; rg < RG; ++rg) {
                uint32_t ma = 16u * rg + g;
                uint32_t mb = ma + 8u;
                const uint16_t* r0 = xr_base + static_cast<size_t>(ma) * row_stride;
                const uint16_t* r1 = xr_base + static_cast<size_t>(mb) * row_stride;
                uint32_t a0 = (ma < m_rows) ? __ldg(reinterpret_cast<const uint32_t*>(r0 + kl)) : 0u;
                uint32_t a1 = (mb < m_rows) ? __ldg(reinterpret_cast<const uint32_t*>(r1 + kl)) : 0u;
                uint32_t a2 = (ma < m_rows) ? __ldg(reinterpret_cast<const uint32_t*>(r0 + kh)) : 0u;
                uint32_t a3 = (mb < m_rows) ? __ldg(reinterpret_cast<const uint32_t*>(r1 + kh)) : 0u;
                st_mma_16x16x16_f16(c[rg], a0, a1, a2, a3, b0_lo, b1_lo, b0_hi, b1_hi);
            }
        }
    }

    uint32_t n0 = nt << 4;
    uint32_t c0 = n0 + (tid << 1);
    uint32_t c2 = c0 + 8u;
    #pragma unroll
    for (uint32_t rg = 0u; rg < RG; ++rg) {
        uint32_t ma = 16u * rg + g;
        uint32_t mb = ma + 8u;
        if (ma < m_rows) {
            uint32_t y_idx = (pair_off + ma) * stride_mul + sub_off;
            float* yr = y_h + static_cast<size_t>(y_idx) * n_dim;
            *reinterpret_cast<float2*>(yr + c0) = make_float2(c[rg].v[0], c[rg].v[1]);
            *reinterpret_cast<float2*>(yr + c2) = make_float2(c[rg].v[4], c[rg].v[5]);
        }
        if (mb < m_rows) {
            uint32_t y_idx = (pair_off + mb) * stride_mul + sub_off;
            float* yr = y_h + static_cast<size_t>(y_idx) * n_dim;
            *reinterpret_cast<float2*>(yr + c0) = make_float2(c[rg].v[2], c[rg].v[3]);
            *reinterpret_cast<float2*>(yr + c2) = make_float2(c[rg].v[6], c[rg].v[7]);
        }
    }
}

template <uint32_t CB, uint32_t BPW>
__device__ __forceinline__ void exl3_bpw_gemm_wmma_dispatch_cb_bpw(
    float* __restrict__ y_h,
    const uint16_t* __restrict__ x_h_f16,
    const uint32_t* __restrict__ trellis_u32,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t nt,
    uint32_t pair_off,
    uint32_t m_rows,
    uint32_t stride_mul,
    uint32_t sub_off
) {
    // Cap per-pass WMMA tile at RG=2 (32 rows) to eliminate RG=4 local-stack spills (`STACK:0`)
    // and double SM occupancy; loop in 32-row strips if any caller passes `m_rows > 32`.
    for (uint32_t m_off = 0u; m_off < m_rows; m_off += 32u) {
        uint32_t rem = m_rows - m_off;
        if (rem <= 16u) {
            exl3_bpw_gemm_wmma_body<CB, BPW, 1u>(y_h, x_h_f16, trellis_u32, k_dim, n_dim, nt, pair_off + m_off, rem, stride_mul, sub_off);
        } else {
            uint32_t take = (rem > 32u) ? 32u : rem;
            exl3_bpw_gemm_wmma_body<CB, BPW, 2u>(y_h, x_h_f16, trellis_u32, k_dim, n_dim, nt, pair_off + m_off, take, stride_mul, sub_off);
        }
    }
}

template <uint32_t CB>
__device__ __forceinline__ void exl3_bpw_gemm_wmma_dispatch_cb(
    float* __restrict__ y_h,
    const uint16_t* __restrict__ x_h_f16,
    const uint32_t* __restrict__ trellis_u32,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t nt,
    uint32_t pair_off,
    uint32_t m_rows,
    uint32_t stride_mul,
    uint32_t sub_off,
    uint32_t bpw
) {
    if (bpw == 4u || bpw == 0u) {
        exl3_bpw_gemm_wmma_dispatch_cb_bpw<CB, 4u>(y_h, x_h_f16, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off);
    } else if (bpw == 3u) {
        exl3_bpw_gemm_wmma_dispatch_cb_bpw<CB, 3u>(y_h, x_h_f16, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off);
    } else if (bpw == 5u) {
        exl3_bpw_gemm_wmma_dispatch_cb_bpw<CB, 5u>(y_h, x_h_f16, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off);
    } else if (bpw == 2u) {
        exl3_bpw_gemm_wmma_dispatch_cb_bpw<CB, 2u>(y_h, x_h_f16, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off);
    } else if (bpw == 6u) {
        exl3_bpw_gemm_wmma_dispatch_cb_bpw<CB, 6u>(y_h, x_h_f16, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off);
    }
}

__device__ __forceinline__ void exl3_bpw_gemm_wmma_dispatch(
    float* __restrict__ y_h,
    const uint16_t* __restrict__ x_h_f16,
    const uint32_t* __restrict__ trellis_u32,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t nt,
    uint32_t pair_off,
    uint32_t m_rows,
    uint32_t stride_mul,
    uint32_t sub_off,
    uint32_t cb,
    uint32_t bpw
) {
    if (cb == 1u) {
        exl3_bpw_gemm_wmma_dispatch_cb<1u>(y_h, x_h_f16, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off, bpw);
    } else if (cb == 2u) {
        exl3_bpw_gemm_wmma_dispatch_cb<2u>(y_h, x_h_f16, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off, bpw);
    } else {
        exl3_bpw_gemm_wmma_dispatch_cb<0u>(y_h, x_h_f16, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off, bpw);
    }
}

// Stage 1 (Prefill WMMA): Prepare FP16 Hadamard-rotated inputs for gate & up across all P active pairs.
// Grid: ((hidden_size / 128 + W - 1) / W, num_pairs * 2, 1), Block: W * 32 (W = 4 -> 128 threads).
extern "C" __global__ void smalltide_exl3_prefill_prep_x_f16(
    uint16_t* __restrict__ x_had_f16,
    const float* __restrict__ x_in,
    const uint64_t* __restrict__ unique_ptrs,
    const uint32_t* __restrict__ pair_unique,
    const uint32_t* __restrict__ pair_row,
    uint32_t hidden_size,
    uint32_t num_pairs
) {
    uint32_t row_out = blockIdx.y;
    uint32_t p = row_out >> 1;
    uint32_t is_up = row_out & 1u;
    if (p >= num_pairs) return;

    const uint8_t* slab = reinterpret_cast<const uint8_t*>(unique_ptrs[pair_unique[p]]);
    if (slab == nullptr) return;

    uint32_t chunk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t elem_off = chunk * 128u + lane * 4u;
    if (elem_off >= hidden_size) return;

    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint16_t* suh = reinterpret_cast<const uint16_t*>(slab + hdr->_reserved[is_up ? 3u : 1u]);
    uint32_t src_row = pair_row[p];
    float4 xv = __ldg(reinterpret_cast<const float4*>(x_in + static_cast<size_t>(src_row) * hidden_size + elem_off));
    float4 sv = exl3_load_f16x4_f32(suh + elem_off);
    float h0 = xv.x * sv.x;
    float h1 = xv.y * sv.y;
    float h2 = xv.z * sv.z;
    float h3 = xv.w * sv.w;
    exl3_had_r_128_warp(h0, h1, h2, h3, lane);

    uint2 packed = make_uint2(exl3_pack_f16x2_clamped(h0, h1), exl3_pack_f16x2_clamped(h2, h3));
    uint16_t* dst = x_had_f16 + static_cast<size_t>(row_out) * hidden_size + elem_off;
    *reinterpret_cast<uint2*>(dst) = packed;
}

// Stage 2 (Prefill WMMA): Multi-expert Tensor-Core gate & up EXL3 4bpw GEMM (up to 64 rows per tile!).
// Grid: ((intermediate_size / 16 + W - 1) / W, num_tiles * 2, 1), Block: W * 32 (W = 4 -> 128 threads).
extern "C" __global__ __launch_bounds__(128, 4) void smalltide_exl3_prefill_gate_up_wmma(
    float* __restrict__ gate_up_h,
    const uint16_t* __restrict__ x_had_f16,
    const uint64_t* __restrict__ unique_ptrs,
    const uint32_t* __restrict__ tile_unique,
    const uint32_t* __restrict__ tile_pair_off,
    const uint32_t* __restrict__ tile_counts,
    uint32_t hidden_size,
    uint32_t intermediate_size,
    uint32_t num_tiles
) {
    uint32_t ty = blockIdx.y;
    uint32_t t = ty >> 1;
    uint32_t is_up = ty & 1u;
    uint32_t nt = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= num_tiles || nt >= (intermediate_size >> 4)) return;

    const uint8_t* slab = reinterpret_cast<const uint8_t*>(unique_ptrs[tile_unique[t]]);
    uint32_t m = tile_counts[t];
    if (slab == nullptr || m == 0u) return;
    if (m > 64u) m = 64u;
    uint32_t p0 = tile_pair_off[t];

    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(
        slab + (is_up ? hdr->w13_scale_offset : hdr->w13_weight_offset)
    );
    uint32_t cb = hdr->_reserved[0];
    uint32_t bpw = hdr->_reserved[7];
    exl3_bpw_gemm_wmma_dispatch(gate_up_h, x_had_f16, trellis, hidden_size, intermediate_size, nt, p0, m, 2u, is_up, cb, bpw);
}

// Stage 3 (Prefill WMMA): Fused post-Had(gate, up) + svh + clamped SwiGLU + down.suh + pre-Had -> FP16.
// Grid: ((intermediate_size / 128 + W - 1) / W, num_pairs, 1), Block: W * 32 (W = 4 -> 128 threads).
extern "C" __global__ void smalltide_exl3_prefill_swiglu_prep_down_f16(
    uint16_t* __restrict__ mid_had_f16,
    const float* __restrict__ gate_up_h,
    const uint64_t* __restrict__ unique_ptrs,
    const uint32_t* __restrict__ pair_unique,
    uint32_t intermediate_size,
    uint32_t num_pairs,
    float swiglu_limit
) {
    uint32_t p = blockIdx.y;
    if (p >= num_pairs) return;
    const uint8_t* slab = reinterpret_cast<const uint8_t*>(unique_ptrs[pair_unique[p]]);
    if (slab == nullptr) return;

    uint32_t chunk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t elem_off = chunk * 128u + lane * 4u;
    if (elem_off >= intermediate_size) return;

    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint16_t* gate_svh = reinterpret_cast<const uint16_t*>(slab + hdr->_reserved[2]);
    const uint16_t* up_svh   = reinterpret_cast<const uint16_t*>(slab + hdr->_reserved[4]);
    const uint16_t* down_suh = reinterpret_cast<const uint16_t*>(slab + hdr->_reserved[5]);

    const float* g_ptr = gate_up_h + static_cast<size_t>(p * 2u) * intermediate_size + elem_off;
    const float* u_ptr = gate_up_h + static_cast<size_t>(p * 2u + 1u) * intermediate_size + elem_off;
    float4 gv = *reinterpret_cast<const float4*>(g_ptr);
    float4 uv = *reinterpret_cast<const float4*>(u_ptr);

    float g0 = gv.x, g1 = gv.y, g2 = gv.z, g3 = gv.w;
    float u0 = uv.x, u1 = uv.y, u2 = uv.z, u3 = uv.w;
    exl3_had_r_128_warp(g0, g1, g2, g3, lane);
    exl3_had_r_128_warp(u0, u1, u2, u3, lane);

    float4 gsv = exl3_load_f16x4_f32(gate_svh + elem_off);
    float4 usv = exl3_load_f16x4_f32(up_svh + elem_off);
    float4 dsu = exl3_load_f16x4_f32(down_suh + elem_off);

    g0 *= gsv.x; g1 *= gsv.y; g2 *= gsv.z; g3 *= gsv.w;
    u0 *= usv.x; u1 *= usv.y; u2 *= usv.z; u3 *= usv.w;

    float m0 = exl3_silu_clamped_f32(g0, u0, swiglu_limit) * dsu.x;
    float m1 = exl3_silu_clamped_f32(g1, u1, swiglu_limit) * dsu.y;
    float m2 = exl3_silu_clamped_f32(g2, u2, swiglu_limit) * dsu.z;
    float m3 = exl3_silu_clamped_f32(g3, u3, swiglu_limit) * dsu.w;

    exl3_had_r_128_warp(m0, m1, m2, m3, lane);

    uint2 packed = make_uint2(exl3_pack_f16x2_clamped(m0, m1), exl3_pack_f16x2_clamped(m2, m3));
    uint16_t* out_row = mid_had_f16 + static_cast<size_t>(p) * intermediate_size + elem_off;
    *reinterpret_cast<uint2*>(out_row) = packed;
}

// Stage 4 (Prefill WMMA): Multi-expert Tensor-Core down EXL3 4bpw GEMM (up to 64 rows per tile!).
// Grid: ((hidden_size / 16 + W - 1) / W, num_tiles, 1), Block: W * 32 (W = 4 -> 128 threads).
extern "C" __global__ __launch_bounds__(128, 4) void smalltide_exl3_prefill_down_wmma(
    float* __restrict__ down_h,
    const uint16_t* __restrict__ mid_had_f16,
    const uint64_t* __restrict__ unique_ptrs,
    const uint32_t* __restrict__ tile_unique,
    const uint32_t* __restrict__ tile_pair_off,
    const uint32_t* __restrict__ tile_counts,
    uint32_t hidden_size,
    uint32_t intermediate_size,
    uint32_t num_tiles
) {
    uint32_t t = blockIdx.y;
    uint32_t nt = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= num_tiles || nt >= (hidden_size >> 4)) return;

    const uint8_t* slab = reinterpret_cast<const uint8_t*>(unique_ptrs[tile_unique[t]]);
    uint32_t m = tile_counts[t];
    if (slab == nullptr || m == 0u) return;
    if (m > 64u) m = 64u;
    uint32_t p0 = tile_pair_off[t];

    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(slab + hdr->w2_weight_offset);
    uint32_t cb = hdr->_reserved[0];
    uint32_t bpw = hdr->_reserved[7];
    exl3_bpw_gemm_wmma_dispatch(down_h, mid_had_f16, trellis, intermediate_size, hidden_size, nt, p0, m, 1u, 0u, cb, bpw);
}

// =================================================================================================
// Zero-Spill Tensor-Core EXL3 Multi-BPW Verify Kernels (`m_rows <= 8`, single RG=1 body!)
//
// Eliminates the 72-way `(cb, bpw, m_rows=1..8)` template explosion & `STACK:24` register spills
// of scalar FP32 verify by using 4-ahead warp-cooperative `__ldg` + `__shfl_sync` + packed `__half2`
// decode + `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (1 MMA handles ALL `1..=8` rows!).
// =================================================================================================

template <uint32_t CB>
__device__ __forceinline__ void exl3_wmma_m8_step(
    MmaTile16x16& c,
    const uint16_t* __restrict__ xr0,
    bool ok0,
    uint32_t kt,
    uint32_t k_off_lo,
    uint32_t k_off_hi,
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7
) {
    uint32_t b0_lo = exl3_decode_cb2_h2_u32_t<CB>(w0, w1);
    uint32_t b1_lo = exl3_decode_cb2_h2_u32_t<CB>(w2, w3);
    uint32_t b0_hi = exl3_decode_cb2_h2_u32_t<CB>(w4, w5);
    uint32_t b1_hi = exl3_decode_cb2_h2_u32_t<CB>(w6, w7);
    uint32_t kb = kt << 4;
    uint32_t a0 = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(xr0 + kb + k_off_lo)) : 0u;
    uint32_t a2 = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(xr0 + kb + k_off_hi)) : 0u;
    st_mma_16x16x16_f16(c, a0, 0u, a2, 0u, b0_lo, b1_lo, b0_hi, b1_hi);
}

template <uint32_t CB>
__device__ __forceinline__ void exl3_wmma_m8_tile4(
    MmaTile16x16& c,
    const uint16_t* __restrict__ xr0,
    bool ok0,
    uint32_t b,
    uint32_t kt,
    uint32_t prev_lane,
    uint32_t k_off_lo,
    uint32_t k_off_hi
) {
    uint32_t a = __shfl_sync(0xffffffffu, b, prev_lane);
    uint32_t s;
    asm("shf.r.wrap.b32 %0, %1, %2, 20;" : "=r"(s) : "r"(b), "r"(a));
    exl3_wmma_m8_step<CB>(
        c, xr0, ok0, kt, k_off_lo, k_off_hi,
        (s >> 8) & 0xffffu, (s >> 4) & 0xffffu, s & 0xffffu, (b >> 16) & 0xffffu,
        (b >> 12) & 0xffffu, (b >> 8) & 0xffffu, (b >> 4) & 0xffffu, b & 0xffffu
    );
}

template <uint32_t CB, uint32_t BPW>
__device__ __forceinline__ void exl3_wmma_m8_tile23(
    MmaTile16x16& c,
    const uint16_t* __restrict__ xr0,
    bool ok0,
    uint32_t raw,
    uint32_t kt,
    uint32_t i0,
    uint32_t i2,
    uint32_t s2,
    uint32_t k_off_lo,
    uint32_t k_off_hi
) {
    uint32_t a = __shfl_sync(0xffffffffu, raw, i0);
    uint32_t b = __shfl_sync(0xffffffffu, raw, i2);
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    if constexpr (BPW == 2u) {
        uint32_t v = __funnelshift_r(b, a, s2);
        w7 = v & 0xffffu;
        w6 = (v >> 2) & 0xffffu;
        w5 = (v >> 4) & 0xffffu;
        w4 = (v >> 6) & 0xffffu;
        w3 = (v >> 8) & 0xffffu;
        w2 = (v >> 10) & 0xffffu;
        w1 = (v >> 12) & 0xffffu;
        w0 = (v >> 14) & 0xffffu;
    } else {
        uint32_t hi4 = __funnelshift_r(b, a, s2);
        uint32_t lo4 = (s2 == 24u) ? (a >> 4) : __funnelshift_r(b, a, s2 + 12u);
        w7 = hi4 & 0xffffu;
        w6 = (hi4 >> 3) & 0xffffu;
        w5 = (hi4 >> 6) & 0xffffu;
        w4 = (hi4 >> 9) & 0xffffu;
        w3 = lo4 & 0xffffu;
        w2 = (lo4 >> 3) & 0xffffu;
        w1 = (lo4 >> 6) & 0xffffu;
        w0 = (lo4 >> 9) & 0xffffu;
    }
    exl3_wmma_m8_step<CB>(c, xr0, ok0, kt, k_off_lo, k_off_hi, w0, w1, w2, w3, w4, w5, w6, w7);
}

template <uint32_t CB, uint32_t BPW>
__device__ __forceinline__ void exl3_wmma_m8_tile56(
    MmaTile16x16& c,
    const uint16_t* __restrict__ xr0,
    bool ok0,
    uint32_t raw0,
    uint32_t raw1,
    uint32_t kt,
    uint32_t meta_a,
    uint32_t meta_b,
    uint32_t k_off_lo,
    uint32_t k_off_hi
) {
    uint32_t i0a_l = meta_a & 31u;
    uint32_t i2a_l = (meta_a >> 6) & 31u;
    uint32_t s2a   = (meta_a >> 12) & 31u;
    uint32_t a0_lo = __shfl_sync(0xffffffffu, raw0, i0a_l);
    uint32_t a0_hi = __shfl_sync(0xffffffffu, raw1, i0a_l);
    uint32_t b0_lo = __shfl_sync(0xffffffffu, raw0, i2a_l);
    uint32_t b0_hi = __shfl_sync(0xffffffffu, raw1, i2a_l);
    uint32_t a0 = (meta_a & 32u)   ? a0_hi : a0_lo;
    uint32_t b0 = (meta_a & 2048u) ? b0_hi : b0_lo;

    uint32_t i0b_l = meta_b & 31u;
    uint32_t i2b_l = (meta_b >> 6) & 31u;
    uint32_t s2b   = (meta_b >> 12) & 31u;
    uint32_t a1_lo = __shfl_sync(0xffffffffu, raw0, i0b_l);
    uint32_t a1_hi = __shfl_sync(0xffffffffu, raw1, i0b_l);
    uint32_t b1_lo = __shfl_sync(0xffffffffu, raw0, i2b_l);
    uint32_t b1_hi = __shfl_sync(0xffffffffu, raw1, i2b_l);
    uint32_t a1 = (meta_b & 32u)   ? a1_hi : a1_lo;
    uint32_t b1 = (meta_b & 2048u) ? b1_hi : b1_lo;

    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    if constexpr (BPW == 5u) {
        uint32_t v0 = __funnelshift_r(b0, a0, s2a);
        w3 = v0 & 0xffffu;
        w2 = (v0 >> 5) & 0xffffu;
        w1 = (v0 >> 10) & 0xffffu;
        w0 = (v0 >> 15) & 0xffffu;
        uint32_t v1 = __funnelshift_r(b1, a1, s2b);
        w7 = v1 & 0xffffu;
        w6 = (v1 >> 5) & 0xffffu;
        w5 = (v1 >> 10) & 0xffffu;
        w4 = (v1 >> 15) & 0xffffu;
    } else {
        uint32_t v0 = __funnelshift_r(b0, a0, s2a);
        w3 = v0 & 0xffffu;
        w2 = (v0 >> 6) & 0xffffu;
        w1 = (v0 >> 12) & 0xffffu;
        w0 = ((s2a < 14u) ? __funnelshift_r(b0, a0, s2a + 18u) : (a0 >> (s2a - 14u))) & 0xffffu;
        uint32_t v1 = __funnelshift_r(b1, a1, s2b);
        w7 = v1 & 0xffffu;
        w6 = (v1 >> 6) & 0xffffu;
        w5 = (v1 >> 12) & 0xffffu;
        w4 = ((s2b < 14u) ? __funnelshift_r(b1, a1, s2b + 18u) : (a1 >> (s2b - 14u))) & 0xffffu;
    }
    exl3_wmma_m8_step<CB>(c, xr0, ok0, kt, k_off_lo, k_off_hi, w0, w1, w2, w3, w4, w5, w6, w7);
}

template <uint32_t CB, uint32_t BPW>
__device__ __forceinline__ void exl3_bpw_verify_wmma_m8(
    float* __restrict__ y_h,
    const uint16_t* __restrict__ x_h_f16,
    const uint32_t* __restrict__ trellis_u32,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t nt,
    uint32_t pair_off,
    uint32_t m_rows,
    uint32_t stride_mul,
    uint32_t sub_off
) {
    constexpr uint32_t WORDS = BPW * 8u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t n_tiles = n_dim >> 4;
    uint32_t k_tiles = k_dim >> 4;

    bool ok0 = g < m_rows;
    uint32_t r0_idx = (pair_off + (ok0 ? g : 0u)) * stride_mul + sub_off;
    const uint16_t* xr0 = x_h_f16 + static_cast<size_t>(r0_idx) * k_dim;
    uint32_t k_off_lo = tid << 1;
    uint32_t k_off_hi = k_off_lo + 8u;
    MmaTile16x16 c = mma_zero();

    const size_t tile_stride = static_cast<size_t>(n_tiles) * WORDS;

    if constexpr (BPW == 4u) {
        const uint32_t prev_lane = (lane + 31u) & 31u;
        const uint32_t* t_ptr = trellis_u32 + static_cast<size_t>(nt) * 32u + lane;
        if ((k_tiles & 3u) == 0u && k_tiles >= 8u) {
            uint32_t cur0 = __ldg(t_ptr + 0u * tile_stride);
            uint32_t cur1 = __ldg(t_ptr + 1u * tile_stride);
            uint32_t cur2 = __ldg(t_ptr + 2u * tile_stride);
            uint32_t cur3 = __ldg(t_ptr + 3u * tile_stride);
            t_ptr += 4u * tile_stride;
            for (uint32_t kt = 0u; kt + 4u < k_tiles; kt += 4u) {
                uint32_t nxt0 = __ldg(t_ptr + 0u * tile_stride);
                uint32_t nxt1 = __ldg(t_ptr + 1u * tile_stride);
                uint32_t nxt2 = __ldg(t_ptr + 2u * tile_stride);
                uint32_t nxt3 = __ldg(t_ptr + 3u * tile_stride);
                t_ptr += 4u * tile_stride;
                exl3_wmma_m8_tile4<CB>(c, xr0, ok0, cur0, kt + 0u, prev_lane, k_off_lo, k_off_hi);
                exl3_wmma_m8_tile4<CB>(c, xr0, ok0, cur1, kt + 1u, prev_lane, k_off_lo, k_off_hi);
                exl3_wmma_m8_tile4<CB>(c, xr0, ok0, cur2, kt + 2u, prev_lane, k_off_lo, k_off_hi);
                exl3_wmma_m8_tile4<CB>(c, xr0, ok0, cur3, kt + 3u, prev_lane, k_off_lo, k_off_hi);
                cur0 = nxt0; cur1 = nxt1; cur2 = nxt2; cur3 = nxt3;
            }
            uint32_t last = k_tiles - 4u;
            exl3_wmma_m8_tile4<CB>(c, xr0, ok0, cur0, last + 0u, prev_lane, k_off_lo, k_off_hi);
            exl3_wmma_m8_tile4<CB>(c, xr0, ok0, cur1, last + 1u, prev_lane, k_off_lo, k_off_hi);
            exl3_wmma_m8_tile4<CB>(c, xr0, ok0, cur2, last + 2u, prev_lane, k_off_lo, k_off_hi);
            exl3_wmma_m8_tile4<CB>(c, xr0, ok0, cur3, last + 3u, prev_lane, k_off_lo, k_off_hi);
        } else {
            for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                uint32_t b = __ldg(t_ptr);
                t_ptr += tile_stride;
                exl3_wmma_m8_tile4<CB>(c, xr0, ok0, b, kt, prev_lane, k_off_lo, k_off_hi);
            }
        }
    } else if constexpr (BPW == 2u || BPW == 3u) {
        uint32_t i0_c, i2_c, s2_c;
        if constexpr (BPW == 2u) {
            i2_c = lane >> 1;
            i0_c = (i2_c + 15u) & 15u;
            s2_c = (lane & 1u) ? 0u : 16u;
        } else {
            int t_off = static_cast<int>(lane << 3);
            int b1 = (t_off + 257) * 3;
            int b0 = b1 - 16;
            int b2 = b1 + 21;
            int ti0 = b0 >> 5; if (ti0 >= 24) ti0 -= 24;
            int ti2 = (b2 - 1) >> 5; if (ti2 >= 24) ti2 -= 24;
            i0_c = static_cast<uint32_t>(ti0);
            i2_c = static_cast<uint32_t>(ti2);
            s2_c = static_cast<uint32_t>((-b2) & 31);
        }
        const uint32_t ld_lane = (lane < WORDS) ? lane : 0u;
        const uint32_t* t_ptr = trellis_u32 + static_cast<size_t>(nt) * WORDS + ld_lane;
        if ((k_tiles & 3u) == 0u && k_tiles >= 8u) {
            uint32_t cur0 = __ldg(t_ptr + 0u * tile_stride);
            uint32_t cur1 = __ldg(t_ptr + 1u * tile_stride);
            uint32_t cur2 = __ldg(t_ptr + 2u * tile_stride);
            uint32_t cur3 = __ldg(t_ptr + 3u * tile_stride);
            t_ptr += 4u * tile_stride;
            for (uint32_t kt = 0u; kt + 4u < k_tiles; kt += 4u) {
                uint32_t nxt0 = __ldg(t_ptr + 0u * tile_stride);
                uint32_t nxt1 = __ldg(t_ptr + 1u * tile_stride);
                uint32_t nxt2 = __ldg(t_ptr + 2u * tile_stride);
                uint32_t nxt3 = __ldg(t_ptr + 3u * tile_stride);
                t_ptr += 4u * tile_stride;
                exl3_wmma_m8_tile23<CB, BPW>(c, xr0, ok0, cur0, kt + 0u, i0_c, i2_c, s2_c, k_off_lo, k_off_hi);
                exl3_wmma_m8_tile23<CB, BPW>(c, xr0, ok0, cur1, kt + 1u, i0_c, i2_c, s2_c, k_off_lo, k_off_hi);
                exl3_wmma_m8_tile23<CB, BPW>(c, xr0, ok0, cur2, kt + 2u, i0_c, i2_c, s2_c, k_off_lo, k_off_hi);
                exl3_wmma_m8_tile23<CB, BPW>(c, xr0, ok0, cur3, kt + 3u, i0_c, i2_c, s2_c, k_off_lo, k_off_hi);
                cur0 = nxt0; cur1 = nxt1; cur2 = nxt2; cur3 = nxt3;
            }
            uint32_t last = k_tiles - 4u;
            exl3_wmma_m8_tile23<CB, BPW>(c, xr0, ok0, cur0, last + 0u, i0_c, i2_c, s2_c, k_off_lo, k_off_hi);
            exl3_wmma_m8_tile23<CB, BPW>(c, xr0, ok0, cur1, last + 1u, i0_c, i2_c, s2_c, k_off_lo, k_off_hi);
            exl3_wmma_m8_tile23<CB, BPW>(c, xr0, ok0, cur2, last + 2u, i0_c, i2_c, s2_c, k_off_lo, k_off_hi);
            exl3_wmma_m8_tile23<CB, BPW>(c, xr0, ok0, cur3, last + 3u, i0_c, i2_c, s2_c, k_off_lo, k_off_hi);
        } else {
            for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                uint32_t raw = __ldg(t_ptr);
                t_ptr += tile_stride;
                exl3_wmma_m8_tile23<CB, BPW>(c, xr0, ok0, raw, kt, i0_c, i2_c, s2_c, k_off_lo, k_off_hi);
            }
        }
    } else {
        constexpr int words_i = static_cast<int>(WORDS);
        constexpr uint32_t EXTRA = WORDS - 32u;
        int t_off = static_cast<int>(lane << 3);
        int b0a = (t_off + 257) * static_cast<int>(BPW) - 16;
        int b2a = b0a + 3 * static_cast<int>(BPW) + 16;
        int ti0a = b0a >> 5; if (ti0a >= words_i) ti0a -= words_i;
        int ti2a = (b2a - 1) >> 5; if (ti2a >= words_i) ti2a -= words_i;
        const uint32_t meta_a = (static_cast<uint32_t>(ti0a & 31))
            | ((ti0a >= 32) ? 32u : 0u)
            | (static_cast<uint32_t>(ti2a & 31) << 6)
            | ((ti2a >= 32) ? 2048u : 0u)
            | (static_cast<uint32_t>((-b2a) & 31) << 12);

        int b0b = (t_off + 4 + 257) * static_cast<int>(BPW) - 16;
        int b2b = b0b + 3 * static_cast<int>(BPW) + 16;
        int ti0b = b0b >> 5; if (ti0b >= words_i) ti0b -= words_i;
        int ti2b = (b2b - 1) >> 5; if (ti2b >= words_i) ti2b -= words_i;
        const uint32_t meta_b = (static_cast<uint32_t>(ti0b & 31))
            | ((ti0b >= 32) ? 32u : 0u)
            | (static_cast<uint32_t>(ti2b & 31) << 6)
            | ((ti2b >= 32) ? 2048u : 0u)
            | (static_cast<uint32_t>((-b2b) & 31) << 12);

        const uint32_t ld_lane1 = 32u + ((lane < EXTRA) ? lane : 0u);
        const uint32_t* t_ptr0 = trellis_u32 + static_cast<size_t>(nt) * WORDS + lane;
        const uint32_t* t_ptr1 = trellis_u32 + static_cast<size_t>(nt) * WORDS + ld_lane1;
        uint32_t cur0 = __ldg(t_ptr0);
        uint32_t cur1 = __ldg(t_ptr1);
        t_ptr0 += tile_stride;
        t_ptr1 += tile_stride;
        for (uint32_t kt = 0u; kt + 1u < k_tiles; ++kt) {
            uint32_t nxt0 = __ldg(t_ptr0);
            uint32_t nxt1 = __ldg(t_ptr1);
            t_ptr0 += tile_stride;
            t_ptr1 += tile_stride;
            exl3_wmma_m8_tile56<CB, BPW>(c, xr0, ok0, cur0, cur1, kt, meta_a, meta_b, k_off_lo, k_off_hi);
            cur0 = nxt0; cur1 = nxt1;
        }
        exl3_wmma_m8_tile56<CB, BPW>(c, xr0, ok0, cur0, cur1, k_tiles - 1u, meta_a, meta_b, k_off_lo, k_off_hi);
    }

    if (ok0) {
        uint32_t n0 = nt << 4;
        uint32_t c0 = n0 + (tid << 1);
        uint32_t c2 = c0 + 8u;
        uint32_t y_idx = (pair_off + g) * stride_mul + sub_off;
        float* yr = y_h + static_cast<size_t>(y_idx) * n_dim;
        *reinterpret_cast<float2*>(yr + c0) = make_float2(c.v[0], c.v[1]);
        *reinterpret_cast<float2*>(yr + c2) = make_float2(c.v[4], c.v[5]);
    }
}

template <uint32_t CB>
__device__ __forceinline__ void exl3_bpw_verify_wmma_m8_cb(
    float* __restrict__ y_h,
    const uint16_t* __restrict__ x_h_f16,
    const uint32_t* __restrict__ trellis_u32,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t nt,
    uint32_t pair_off,
    uint32_t m_rows,
    uint32_t stride_mul,
    uint32_t sub_off,
    uint32_t bpw
) {
    if (bpw == 4u || bpw == 0u) {
        exl3_bpw_verify_wmma_m8<CB, 4u>(y_h, x_h_f16, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off);
    } else if (bpw == 3u) {
        exl3_bpw_verify_wmma_m8<CB, 3u>(y_h, x_h_f16, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off);
    } else if (bpw == 5u) {
        exl3_bpw_verify_wmma_m8<CB, 5u>(y_h, x_h_f16, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off);
    } else if (bpw == 2u) {
        exl3_bpw_verify_wmma_m8<CB, 2u>(y_h, x_h_f16, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off);
    } else if (bpw == 6u) {
        exl3_bpw_verify_wmma_m8<CB, 6u>(y_h, x_h_f16, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off);
    }
}

__device__ __forceinline__ void exl3_bpw_verify_wmma_m8_dispatch(
    float* __restrict__ y_h,
    const uint16_t* __restrict__ x_h_f16,
    const uint32_t* __restrict__ trellis_u32,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t nt,
    uint32_t pair_off,
    uint32_t m_rows,
    uint32_t stride_mul,
    uint32_t sub_off,
    uint32_t cb,
    uint32_t bpw
) {
    if (cb == 1u) {
        exl3_bpw_verify_wmma_m8_cb<1u>(y_h, x_h_f16, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off, bpw);
    } else if (cb == 2u) {
        exl3_bpw_verify_wmma_m8_cb<2u>(y_h, x_h_f16, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off, bpw);
    } else {
        exl3_bpw_verify_wmma_m8_cb<0u>(y_h, x_h_f16, trellis_u32, k_dim, n_dim, nt, pair_off, m_rows, stride_mul, sub_off, bpw);
    }
}

// Stage 1 (Verify WMMA): Prepare FP16 Hadamard-rotated inputs for gate & up across all P active pairs.
// Grid: ((hidden_size / 128 + W - 1) / W, num_pairs * 2, 1), Block: W * 32 (W = 4 -> 128 threads).
extern "C" __global__ void smalltide_exl3_verify_prep_x_f16(
    uint16_t* __restrict__ x_had_f16,
    const float* __restrict__ x_in,
    const uint64_t* __restrict__ unique_ptrs,
    const uint32_t* __restrict__ pair_unique,
    const uint32_t* __restrict__ pair_row,
    uint32_t hidden_size,
    uint32_t num_pairs,
    const uint32_t* __restrict__ plan_counts
) {
    uint32_t row_out = blockIdx.y;
    uint32_t p = row_out >> 1;
    uint32_t is_up = row_out & 1u;
    uint32_t np = (plan_counts != nullptr) ? plan_counts[1] : num_pairs;
    if (p >= np) return;

    const uint8_t* slab = reinterpret_cast<const uint8_t*>(unique_ptrs[pair_unique[p]]);
    if (slab == nullptr) return;

    uint32_t chunk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t elem_off = chunk * 128u + lane * 4u;
    if (elem_off >= hidden_size) return;

    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint16_t* suh = reinterpret_cast<const uint16_t*>(slab + hdr->_reserved[is_up ? 3u : 1u]);
    uint32_t src_row = pair_row[p];
    float4 xv = __ldg(reinterpret_cast<const float4*>(x_in + static_cast<size_t>(src_row) * hidden_size + elem_off));
    float4 sv = exl3_load_f16x4_f32(suh + elem_off);
    float h0 = xv.x * sv.x;
    float h1 = xv.y * sv.y;
    float h2 = xv.z * sv.z;
    float h3 = xv.w * sv.w;
    exl3_had_r_128_warp(h0, h1, h2, h3, lane);

    uint2 packed = make_uint2(exl3_pack_f16x2_clamped(h0, h1), exl3_pack_f16x2_clamped(h2, h3));
    uint16_t* dst = x_had_f16 + static_cast<size_t>(row_out) * hidden_size + elem_off;
    *reinterpret_cast<uint2*>(dst) = packed;
}

// Stage 2 (Verify WMMA): Zero-spill Tensor-Core gate & up EXL3 multi-bpw GEMM (`m_rows <= 8`).
// Grid: ((intermediate_size / 16 + W - 1) / W, num_unique * 2, 1), Block: W * 32 (W = 4 -> 128 threads).
extern "C" __global__ __launch_bounds__(128, 6) void smalltide_exl3_verify_gate_up_wmma(
    float* __restrict__ gate_up_h,
    const uint16_t* __restrict__ x_had_f16,
    const uint64_t* __restrict__ unique_ptrs,
    const uint32_t* __restrict__ unique_pair_off,
    const uint32_t* __restrict__ unique_counts,
    uint32_t hidden_size,
    uint32_t intermediate_size,
    uint32_t num_unique,
    const uint32_t* __restrict__ plan_counts
) {
    uint32_t uy = blockIdx.y;
    uint32_t u = uy >> 1;
    uint32_t is_up = uy & 1u;
    uint32_t nt = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    uint32_t nu = (plan_counts != nullptr) ? plan_counts[0] : num_unique;
    if (u >= nu || nt >= (intermediate_size >> 4)) return;

    const uint8_t* slab = reinterpret_cast<const uint8_t*>(unique_ptrs[u]);
    uint32_t m = unique_counts[u];
    if (slab == nullptr || m == 0u) return;
    if (m > 8u) m = 8u;
    uint32_t p0 = unique_pair_off[u];

    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(
        slab + (is_up ? hdr->w13_scale_offset : hdr->w13_weight_offset)
    );
    uint32_t cb = hdr->_reserved[0];
    uint32_t bpw = hdr->_reserved[7];
    exl3_bpw_verify_wmma_m8_dispatch(gate_up_h, x_had_f16, trellis, hidden_size, intermediate_size, nt, p0, m, 2u, is_up, cb, bpw);
}

// Stage 3 (Verify WMMA): Fused post-Had(gate, up) + svh + clamped SwiGLU + down.suh + pre-Had -> FP16.
// Grid: ((intermediate_size / 128 + W - 1) / W, num_pairs, 1), Block: W * 32 (W = 4 -> 128 threads).
extern "C" __global__ void smalltide_exl3_verify_swiglu_prep_down_f16(
    uint16_t* __restrict__ mid_had_f16,
    const float* __restrict__ gate_up_h,
    const uint64_t* __restrict__ unique_ptrs,
    const uint32_t* __restrict__ pair_unique,
    uint32_t intermediate_size,
    uint32_t num_pairs,
    float swiglu_limit,
    const uint32_t* __restrict__ plan_counts
) {
    uint32_t p = blockIdx.y;
    uint32_t np = (plan_counts != nullptr) ? plan_counts[1] : num_pairs;
    if (p >= np) return;
    const uint8_t* slab = reinterpret_cast<const uint8_t*>(unique_ptrs[pair_unique[p]]);
    if (slab == nullptr) return;

    uint32_t chunk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t elem_off = chunk * 128u + lane * 4u;
    if (elem_off >= intermediate_size) return;

    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint16_t* gate_svh = reinterpret_cast<const uint16_t*>(slab + hdr->_reserved[2]);
    const uint16_t* up_svh   = reinterpret_cast<const uint16_t*>(slab + hdr->_reserved[4]);
    const uint16_t* down_suh = reinterpret_cast<const uint16_t*>(slab + hdr->_reserved[5]);

    const float* g_ptr = gate_up_h + static_cast<size_t>(p * 2u) * intermediate_size + elem_off;
    const float* u_ptr = gate_up_h + static_cast<size_t>(p * 2u + 1u) * intermediate_size + elem_off;
    float4 gv = *reinterpret_cast<const float4*>(g_ptr);
    float4 uv = *reinterpret_cast<const float4*>(u_ptr);

    float g0 = gv.x, g1 = gv.y, g2 = gv.z, g3 = gv.w;
    float u0 = uv.x, u1 = uv.y, u2 = uv.z, u3 = uv.w;
    exl3_had_r_128_warp(g0, g1, g2, g3, lane);
    exl3_had_r_128_warp(u0, u1, u2, u3, lane);

    float4 gsv = exl3_load_f16x4_f32(gate_svh + elem_off);
    float4 usv = exl3_load_f16x4_f32(up_svh + elem_off);
    float4 dsu = exl3_load_f16x4_f32(down_suh + elem_off);

    g0 *= gsv.x; g1 *= gsv.y; g2 *= gsv.z; g3 *= gsv.w;
    u0 *= usv.x; u1 *= usv.y; u2 *= usv.z; u3 *= usv.w;

    float m0 = exl3_silu_clamped_f32(g0, u0, swiglu_limit) * dsu.x;
    float m1 = exl3_silu_clamped_f32(g1, u1, swiglu_limit) * dsu.y;
    float m2 = exl3_silu_clamped_f32(g2, u2, swiglu_limit) * dsu.z;
    float m3 = exl3_silu_clamped_f32(g3, u3, swiglu_limit) * dsu.w;

    exl3_had_r_128_warp(m0, m1, m2, m3, lane);

    uint2 packed = make_uint2(exl3_pack_f16x2_clamped(m0, m1), exl3_pack_f16x2_clamped(m2, m3));
    uint16_t* out_row = mid_had_f16 + static_cast<size_t>(p) * intermediate_size + elem_off;
    *reinterpret_cast<uint2*>(out_row) = packed;
}

// Stage 4 (Verify WMMA): Zero-spill Tensor-Core down EXL3 multi-bpw GEMM (`m_rows <= 8`).
// Grid: ((hidden_size / 16 + W - 1) / W, num_unique, 1), Block: W * 32 (W = 4 -> 128 threads).
extern "C" __global__ __launch_bounds__(128, 6) void smalltide_exl3_verify_down_wmma(
    float* __restrict__ down_h,
    const uint16_t* __restrict__ mid_had_f16,
    const uint64_t* __restrict__ unique_ptrs,
    const uint32_t* __restrict__ unique_pair_off,
    const uint32_t* __restrict__ unique_counts,
    uint32_t hidden_size,
    uint32_t intermediate_size,
    uint32_t num_unique,
    const uint32_t* __restrict__ plan_counts
) {
    uint32_t u = blockIdx.y;
    uint32_t nt = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    uint32_t nu = (plan_counts != nullptr) ? plan_counts[0] : num_unique;
    if (u >= nu || nt >= (hidden_size >> 4)) return;

    const uint8_t* slab = reinterpret_cast<const uint8_t*>(unique_ptrs[u]);
    uint32_t m = unique_counts[u];
    if (slab == nullptr || m == 0u) return;
    if (m > 8u) m = 8u;
    uint32_t p0 = unique_pair_off[u];

    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(slab + hdr->w2_weight_offset);
    uint32_t cb = hdr->_reserved[0];
    uint32_t bpw = hdr->_reserved[7];
    exl3_bpw_verify_wmma_m8_dispatch(down_h, mid_had_f16, trellis, intermediate_size, hidden_size, nt, p0, m, 1u, 0u, cb, bpw);
}

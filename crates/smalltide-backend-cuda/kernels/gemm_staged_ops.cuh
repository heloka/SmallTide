// Chunked-prefill dense GEMM over BF16 weights with staged tiles.
//
// y[m][n] = sum_k x[m][k] w[n][k], both operands BF16 (the activations are rounded to BF16 once
// per call into `xb`), f32 accumulate. A block multiplies `tr` rows by `tn` outputs with 16 warps
// (2 x 8, each up to 80 rows x 32 outputs). The 32-input spans of both operands (64 bytes per row /
// output) are copied into shared memory two at a time, a stage ahead, with cp.async (a warp's copy
// touches rows of 64 or 128 contiguous bytes: the shape that reads at the memory limit), and each
// warp does two mma per (16 rows, 8 outputs) and span from there. `smalltide_vit_gemm_bf16` reads
// both operands from global memory inside the loop: 32 outputs' weights per 16 rows and a round
// trip per 16 inputs.
//
// The tile is the caller's choice, per call (`gemm_staged_tile` in backend.rs). An SM holds one
// block (the accumulators of 80 x 32 outputs per warp fill its register file), so the blocks run
// in waves of one per SM and a wave that is not full is time the idle SMs lose: 4096 rows x 3072
// outputs in 128 x 256 tiles is 384 blocks, two waves of 188 and a third of 8. 136 x 256 is 372
// blocks, two waves (measured 361 -> 267 us). A staged span also has a fixed cost (the copies
// and the barrier, about a third of a 128 x 256 span), so within the waves the tile is as large
// as fits.
//
// The mma slots are those of `smalltide_gemv_multi_bf16_xstream` (lane t holds inputs
// 8 t .. 8 t + 3 of the span in the first mma and 8 t + 4 .. 8 t + 7 in the second), so a row gets
// the same sums whether its chunk had 4 rows or 4096, and whatever the tile.

#pragma once

#define GS_WR 2u   // warp rows
#define GS_WN 8u   // warp columns
#define GS_TR 5u   // 16-row groups per warp
#define GS_TN 4u   // 8-output groups per warp
#define GS_SPS 2u  // spans per stage
#define GS_MAX_ROWS (GS_WR * GS_TR * 16u)
#define GS_MAX_OUTS (GS_WN * GS_TN * 8u)
#define GS_THREADS (GS_WR * GS_WN * 32u)

// f32 -> BF16 (round to nearest even), 4 values per thread.
extern "C" __global__ void smalltide_f32_to_bf16(uint16_t* __restrict__ out, const float* __restrict__ x, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i * 4u >= n) return;
    float4 v = reinterpret_cast<const float4*>(x)[i];
    reinterpret_cast<uint2*>(out)[i] = make_uint2(pack_bf16x2_rne(v.x, v.y), pack_bf16x2_rne(v.z, v.w));
}

// The same for up to 8 buffers in one launch (the distinct inputs of a few-row projection launch:
// a kernel each was 3 to 8 more launches per layer of a draft-verify step).
// Grid (sum of ceil(n / 1024)), block 256; every n a multiple of 4.
struct F2bArgs {
    const float* src[8];
    uint16_t* dst[8];
    uint32_t n[8];
    uint32_t cnt;
};
extern "C" __global__ void smalltide_f32_to_bf16_multi(F2bArgs a) {
    uint32_t si = a.cnt, blk0 = 0u;
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        if (s < a.cnt && si == a.cnt) {
            uint32_t nb = (a.n[s] + 1023u) >> 10;
            if (blockIdx.x < blk0 + nb) si = s; else blk0 += nb;
        }
    }
    if (si >= a.cnt) return;
    const uint32_t i = (blockIdx.x - blk0) * blockDim.x + threadIdx.x;
    if (i * 4u >= a.n[si]) return;
    float4 v = reinterpret_cast<const float4*>(a.src[si])[i];
    reinterpret_cast<uint2*>(a.dst[si])[i] = make_uint2(pack_bf16x2_rne(v.x, v.y), pack_bf16x2_rne(v.z, v.w));
}

// k_cols a multiple of 32, m_rows * k_cols a multiple of 4, 1 <= tr <= GS_MAX_ROWS,
// tn a multiple of 32 (a warp's outputs) up to GS_MAX_OUTS.
// Grid (ceil(n_rows / tn), ceil(m_rows / tr)), block GS_THREADS, shared 2 * (tr + tn) * 128 bytes.
extern "C" __global__ void smalltide_gemm_bf16_staged(
    float* __restrict__ y, const uint16_t* __restrict__ xb, const uint16_t* __restrict__ w,
    uint32_t m_rows, uint32_t n_rows, uint32_t k_cols, uint32_t tr, uint32_t tn
) {
    extern __shared__ __align__(16) uint8_t gsm[];
    const uint32_t RB = GS_SPS * 64u; // bytes per row (or output) and stage
    const uint32_t STAGE = (tr + tn) * RB;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t wr = warp / GS_WN, wn = warp % GS_WN;
    const uint32_t m0 = blockIdx.y * tr, n0 = blockIdx.x * tn;
    const uint32_t rows_blk = min(tr, m_rows - m0), outs_blk = min(tn, n_rows - n0);
    const bool active = wr * 16u * GS_TR < rows_blk && wn * 8u * GS_TN < outs_blk;
    const uint32_t spans = k_cols >> 5, stages = (spans + GS_SPS - 1u) / GS_SPS;
    const uint8_t* xa = reinterpret_cast<const uint8_t*>(xb) + static_cast<size_t>(m0) * k_cols * 2u;
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(w) + static_cast<size_t>(n0) * k_cols * 2u;
    const size_t row_bytes = static_cast<size_t>(k_cols) * 2u;

    // Stage q: spans GS_SPS q .. of the block's rows and outputs, 16 bytes per copy.
    auto stage = [&](uint32_t q) {
        uint8_t* sa = gsm + (q & 1u) * STAGE;
        uint8_t* sb = sa + tr * RB;
        const uint32_t units = min(GS_SPS, spans - q * GS_SPS) * 4u; // 16-byte units per row in this stage
        for (uint32_t u = tid; u < 4u * GS_SPS * rows_blk; u += GS_THREADS) {
            uint32_t row = u / (4u * GS_SPS), part = u % (4u * GS_SPS);
            if (part < units) st_cp_async16(sa + row * RB + part * 16u, xa + row * row_bytes + static_cast<size_t>(q) * RB + part * 16u);
        }
        for (uint32_t u = tid; u < 4u * GS_SPS * outs_blk; u += GS_THREADS) {
            uint32_t out = u / (4u * GS_SPS), part = u % (4u * GS_SPS);
            if (part < units) st_cp_async16(sb + out * RB + part * 16u, wb + out * row_bytes + static_cast<size_t>(q) * RB + part * 16u);
        }
        st_cp_async_commit();
    };

    float c[GS_TR][GS_TN][4];
    #pragma unroll
    for (uint32_t r = 0u; r < GS_TR; ++r) {
        #pragma unroll
        for (uint32_t j = 0u; j < GS_TN; ++j) { c[r][j][0] = 0.0f; c[r][j][1] = 0.0f; c[r][j][2] = 0.0f; c[r][j][3] = 0.0f; }
    }
    stage(0u);
    for (uint32_t q = 0u; q < stages; ++q) {
        st_cp_async_wait(0u);
        __syncthreads(); // stage q is in; every warp is done with the other buffer
        if (q + 1u < stages) stage(q + 1u);
        if (!active) continue;
        const uint8_t* sa = gsm + (q & 1u) * STAGE;
        const uint8_t* sb = sa + tr * RB;
        const uint32_t nsp = min(GS_SPS, spans - q * GS_SPS);
        #pragma unroll
        for (uint32_t ss = 0u; ss < GS_SPS; ++ss) {
            if (ss < nsp) {
                // A warp's last row group may run up to 15 rows past the tile: it reads into the
                // outputs' part of the stage, and those sums are not stored. (Clamping the rows
                // costs registers the block does not have: 512 threads x 128 is the SM's file.)
                uint4 bw[GS_TN];
                #pragma unroll
                for (uint32_t j = 0u; j < GS_TN; ++j) bw[j] = reinterpret_cast<const uint4*>(sb + (wn * 8u * GS_TN + 8u * j + g) * RB + ss * 64u)[t];
                #pragma unroll
                for (uint32_t r = 0u; r < GS_TR; ++r) {
                    const uint32_t row_lo = wr * 16u * GS_TR + 16u * r + g;
                    if (row_lo - g < rows_blk) {
                        uint4 alo = reinterpret_cast<const uint4*>(sa + row_lo * RB + ss * 64u)[t];
                        uint4 ahi = reinterpret_cast<const uint4*>(sa + (row_lo + 8u) * RB + ss * 64u)[t];
                        #pragma unroll
                        for (uint32_t j = 0u; j < GS_TN; ++j) {
                            st_mma_m16n8k16_bf16(c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3], alo.x, ahi.x, alo.y, ahi.y, bw[j].x, bw[j].y,
                                                 c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3]);
                            st_mma_m16n8k16_bf16(c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3], alo.z, ahi.z, alo.w, ahi.w, bw[j].z, bw[j].w,
                                                 c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3]);
                        }
                    }
                }
            }
        }
    }
    if (!active) return;
    // c[r][j]: (row g, outputs 2t, 2t + 1) and (row g + 8, same outputs) of group r, tile j.
    #pragma unroll
    for (uint32_t r = 0u; r < GS_TR; ++r) {
        const uint32_t row_lo = wr * 16u * GS_TR + 16u * r + g, row_hi = row_lo + 8u;
        #pragma unroll
        for (uint32_t j = 0u; j < GS_TN; ++j) {
            const uint32_t out = wn * 8u * GS_TN + 8u * j + 2u * t;
            if (out >= outs_blk) continue;
            const bool two = out + 1u < outs_blk;
            if (row_lo < rows_blk) {
                float* d = y + static_cast<size_t>(m0 + row_lo) * n_rows + n0 + out;
                d[0] = c[r][j][0];
                if (two) d[1] = c[r][j][1];
            }
            if (row_hi < rows_blk) {
                float* d = y + static_cast<size_t>(m0 + row_hi) * n_rows + n0 + out;
                d[0] = c[r][j][2];
                if (two) d[1] = c[r][j][3];
            }
        }
    }
}

// Chunked-prefill dense GEMM over FP8 E4M3FN row-scaled weights with cp.async double-buffered tiles.
// Identical 16-warp tile architecture to `smalltide_gemm_bf16_staged`, using FP16 `x16` (64 B/span)
// and FP8 `w` (32 B/span -> HALF the weight SMEM!), decoded in registers via `decode_fp8x2_half2_bits`
// and accumulated via `st_mma_m16n8k16_f16` (f32 accum) with `row_scales` applied in the epilogue.
// k_cols a multiple of 32, 1 <= tr <= GS_MAX_ROWS, tn a multiple of 32 up to GS_MAX_OUTS.
// Grid (ceil(n_rows / tn), ceil(m_rows / tr)), block GS_THREADS, shared 2 * (tr * 128 + tn * 64) bytes.
extern "C" __global__ void smalltide_gemm_fp8_staged(
    float* __restrict__ y,
    const uint16_t* __restrict__ x16,
    const uint8_t* __restrict__ w,
    const float* __restrict__ row_scales,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t tr,
    uint32_t tn
) {
    extern __shared__ __align__(16) uint8_t gsm[];
    const uint32_t RB_A = GS_SPS * 64u; // 128 B/row/stage (64 FP16)
    const uint32_t RB_B = GS_SPS * 32u; //  64 B/out/stage (64 FP8)
    const uint32_t STAGE = tr * RB_A + tn * RB_B;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t wr = warp / GS_WN, wn = warp % GS_WN;
    const uint32_t m0 = blockIdx.y * tr, n0 = blockIdx.x * tn;
    const uint32_t rows_blk = min(tr, m_rows - m0), outs_blk = min(tn, n_rows - n0);
    const bool active = wr * 16u * GS_TR < rows_blk && wn * 8u * GS_TN < outs_blk;
    const uint32_t spans = k_cols >> 5, stages = (spans + GS_SPS - 1u) / GS_SPS;
    const uint8_t* xa = reinterpret_cast<const uint8_t*>(x16) + static_cast<size_t>(m0) * k_cols * 2u;
    const uint8_t* wb = w + static_cast<size_t>(n0) * k_cols;
    const size_t a_row_bytes = static_cast<size_t>(k_cols) * 2u;
    const size_t b_row_bytes = static_cast<size_t>(k_cols);

    auto stage = [&](uint32_t q) {
        uint8_t* sa = gsm + (q & 1u) * STAGE;
        uint8_t* sb = sa + tr * RB_A;
        const uint32_t nsp_q = min(GS_SPS, spans - q * GS_SPS);
        const uint32_t units_a = nsp_q * 4u; // 4 x 16B per 32-elem FP16 span
        const uint32_t units_b = nsp_q * 2u; // 2 x 16B per 32-elem FP8 span
        for (uint32_t u = tid; u < 4u * GS_SPS * rows_blk; u += GS_THREADS) {
            uint32_t row = u / (4u * GS_SPS), part = u % (4u * GS_SPS);
            if (part < units_a) {
                st_cp_async16(
                    sa + row * RB_A + part * 16u,
                    xa + row * a_row_bytes + static_cast<size_t>(q) * RB_A + part * 16u
                );
            }
        }
        for (uint32_t u = tid; u < 2u * GS_SPS * outs_blk; u += GS_THREADS) {
            uint32_t out = u / (2u * GS_SPS), part = u % (2u * GS_SPS);
            if (part < units_b) {
                st_cp_async16(
                    sb + out * RB_B + part * 16u,
                    wb + out * b_row_bytes + static_cast<size_t>(q) * RB_B + part * 16u
                );
            }
        }
        st_cp_async_commit();
    };

    float c[GS_TR][GS_TN][4];
    #pragma unroll
    for (uint32_t r = 0u; r < GS_TR; ++r) {
        #pragma unroll
        for (uint32_t j = 0u; j < GS_TN; ++j) {
            c[r][j][0] = 0.0f; c[r][j][1] = 0.0f; c[r][j][2] = 0.0f; c[r][j][3] = 0.0f;
        }
    }
    stage(0u);
    for (uint32_t q = 0u; q < stages; ++q) {
        st_cp_async_wait(0u);
        __syncthreads();
        if (q + 1u < stages) stage(q + 1u);
        if (!active) continue;
        const uint8_t* sa = gsm + (q & 1u) * STAGE;
        const uint8_t* sb = sa + tr * RB_A;
        const uint32_t nsp = min(GS_SPS, spans - q * GS_SPS);
        #pragma unroll
        for (uint32_t ss = 0u; ss < GS_SPS; ++ss) {
            if (ss < nsp) {
                uint4 bw[GS_TN];
                #pragma unroll
                for (uint32_t j = 0u; j < GS_TN; ++j) {
                    uint2 raw = reinterpret_cast<const uint2*>(sb + (wn * 8u * GS_TN + 8u * j + g) * RB_B + ss * 32u)[t];
                    bw[j].x = decode_fp8x2_half2_bits(static_cast<uint16_t>(raw.x & 0xFFFFu));
                    bw[j].y = decode_fp8x2_half2_bits(static_cast<uint16_t>(raw.x >> 16));
                    bw[j].z = decode_fp8x2_half2_bits(static_cast<uint16_t>(raw.y & 0xFFFFu));
                    bw[j].w = decode_fp8x2_half2_bits(static_cast<uint16_t>(raw.y >> 16));
                }
                #pragma unroll
                for (uint32_t r = 0u; r < GS_TR; ++r) {
                    const uint32_t row_lo = wr * 16u * GS_TR + 16u * r + g;
                    if (row_lo - g < rows_blk) {
                        uint4 alo = reinterpret_cast<const uint4*>(sa + row_lo * RB_A + ss * 64u)[t];
                        uint4 ahi = reinterpret_cast<const uint4*>(sa + (row_lo + 8u) * RB_A + ss * 64u)[t];
                        #pragma unroll
                        for (uint32_t j = 0u; j < GS_TN; ++j) {
                            st_mma_m16n8k16_f16(
                                c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3],
                                alo.x, ahi.x, alo.y, ahi.y, bw[j].x, bw[j].y,
                                c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3]
                            );
                            st_mma_m16n8k16_f16(
                                c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3],
                                alo.z, ahi.z, alo.w, ahi.w, bw[j].z, bw[j].w,
                                c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3]
                            );
                        }
                    }
                }
            }
        }
    }
    if (!active) return;
    #pragma unroll
    for (uint32_t r = 0u; r < GS_TR; ++r) {
        const uint32_t row_lo = wr * 16u * GS_TR + 16u * r + g, row_hi = row_lo + 8u;
        #pragma unroll
        for (uint32_t j = 0u; j < GS_TN; ++j) {
            const uint32_t out = wn * 8u * GS_TN + 8u * j + 2u * t;
            if (out >= outs_blk) continue;
            const bool two = out + 1u < outs_blk;
            const float sc0 = row_scales[n0 + out];
            const float sc1 = two ? row_scales[n0 + out + 1u] : 0.0f;
            if (row_lo < rows_blk) {
                float* d = y + static_cast<size_t>(m0 + row_lo) * n_rows + n0 + out;
                d[0] = c[r][j][0] * sc0;
                if (two) d[1] = c[r][j][1] * sc1;
            }
            if (row_hi < rows_blk) {
                float* d = y + static_cast<size_t>(m0 + row_hi) * n_rows + n0 + out;
                d[0] = c[r][j][2] * sc0;
                if (two) d[1] = c[r][j][3] * sc1;
            }
        }
    }
}

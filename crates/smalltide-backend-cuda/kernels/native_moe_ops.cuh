// Blackwell (sm_120a) native block-scaled tensor-core MoE for chunked prefill.
//
// Inkling 2 Mini's expert weights are NVFP4 (E2M1 values, one FP8 E4M3 scale per 16 inputs, one f32
// outer scale per expert) and its quantization config asks for the expert inputs in the same format
// (`required_activation_quantization`: nvfp4_e2m1, block 16, E4M3 scales, per-token amax,
// four-over-six scale selection by mean absolute error). With both operands in that format one
// `mma.sync.aligned.m16n8k64 ... kind::mxf4nvf4.block_scale.scale_vec::4X` multiplies 16 rows by 8
// outputs over 64 inputs straight from the packed bytes: nothing is decoded, and an instruction does
// 4x the work of the f16 m16n8k16 one at the same instruction rate (measured on an RTX PRO 6000).
//
// Layouts (PTX ISA "Matrix Fragments for mma.m16n8k64", checked against a CPU product on the card):
//   lane = 4 * g + t.  A (rows x k): registers 0 / 2 hold row g, k = 8t.. and 32 + 8t..; registers
//   1 / 3 the same of row g + 8.  B (k x outputs): register 0 / 1 hold output g, k = 8t.. and
//   32 + 8t...  Scales, one byte per 16 k: lane t == 0 supplies row g, lane t == 1 row g + 8 (A);
//   lane t == 0 supplies output g (B).  D: registers 0, 1 = (row g, outputs 2t, 2t + 1); 2, 3 = row g + 8.
//
// Quantized activations are stored in "fragment order": the eight 32-bit words of every 64-input
// step are permuted [0, 4, 1, 5, 2, 6, 3, 7], so lane t reads its two words of a row as one 8-byte load.

#pragma once

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_SPECIFIC__) || defined(ST_NATIVE_MOE_FORCE)
#define ST_HAS_NATIVE_MOE 1

__device__ __forceinline__ void st_mma_nvf4(
    float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb
) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

// Positive float -> E4M3 code, round to nearest even, saturating at 448 (0x7E).
__device__ __forceinline__ uint32_t st_e4m3_encode_pos(float f) {
    if (!(f > 0.0f)) return 0u;
    if (f >= 448.0f) return 0x7Eu;
    if (f < 0.015625f) {
        uint32_t m = static_cast<uint32_t>(rintf(f * 512.0f)); // subnormal step 2^-9
        return m; // m == 8 is the smallest normal's code (0x08)
    }
    int e = static_cast<int>((__float_as_uint(f) >> 23) & 0xFFu) - 127;
    float mant = f * __uint_as_float(static_cast<uint32_t>(127 - e) << 23); // [1, 2)
    uint32_t m = static_cast<uint32_t>(rintf((mant - 1.0f) * 8.0f));
    uint32_t code = (static_cast<uint32_t>(e + 7) << 3) + m; // m == 8 carries into the exponent
    return code > 0x7Eu ? 0x7Eu : code;
}

__device__ __forceinline__ float st_e4m3_decode_pos(uint32_t c) {
    uint32_t e = c >> 3, m = c & 7u;
    if (e == 0u) return static_cast<float>(m) * 0.001953125f;
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

// |v| / scale -> E2M1 magnitude code (0, .5, 1, 1.5, 2, 3, 4, 6), round to nearest even, and its value.
__device__ __forceinline__ uint32_t st_e2m1_code(float a) {
    return static_cast<uint32_t>(a > 0.25f) + static_cast<uint32_t>(a >= 0.75f) + static_cast<uint32_t>(a > 1.25f)
         + static_cast<uint32_t>(a >= 1.75f) + static_cast<uint32_t>(a > 2.5f) + static_cast<uint32_t>(a >= 3.5f)
         + static_cast<uint32_t>(a > 5.0f);
}

__device__ __forceinline__ float st_e2m1_value(uint32_t code) {
    // 0, .5, 1, 1.5, 2, 3, 4, 6 in halves: 0 1 2 3 4 6 8 12
    return static_cast<float>((0xC8643210u >> (code << 2)) & 0xFu) * 0.5f;
}

// Rows of f32 -> NVFP4 (per-row amax -> outer scale amax / 2688, E4M3 scale per 16 values chosen
// between "block max at 6" and "block max at 4" by the lower absolute error, round to nearest).
//   q   [rows][cols / 2] bytes, fragment order      s [rows][cols / 16] E4M3 codes      o [rows] f32
// Grid (rows), block cols / 16 rounded up to whole warps (at most 256: cols <= 4096).
extern "C" __global__ void smalltide_nvfp4_quant_rows(
    uint8_t* __restrict__ q, uint8_t* __restrict__ s, float* __restrict__ o,
    const float* __restrict__ x, uint32_t cols, uint32_t x_stride
) {
    uint32_t row = blockIdx.x, tid = threadIdx.x;
    uint32_t nblk = cols >> 4;
    const float4* xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * x_stride) + (tid << 2);
    float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0, v2 = v0, v3 = v0;
    if (tid < nblk) { v0 = xv[0]; v1 = xv[1]; v2 = xv[2]; v3 = xv[3]; }
    float a[16] = {fabsf(v0.x), fabsf(v0.y), fabsf(v0.z), fabsf(v0.w), fabsf(v1.x), fabsf(v1.y), fabsf(v1.z), fabsf(v1.w),
                   fabsf(v2.x), fabsf(v2.y), fabsf(v2.z), fabsf(v2.w), fabsf(v3.x), fabsf(v3.y), fabsf(v3.z), fabsf(v3.w)};
    uint32_t sign = 0u;
    {
        const float sv[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) sign |= (__float_as_uint(sv[i]) >> 31) << i;
    }
    float bmax = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) bmax = fmaxf(bmax, a[i]);
    // row amax
    float m = bmax;
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    __shared__ float s_m[8];
    if ((tid & 31u) == 0u) s_m[tid >> 5] = m;
    __syncthreads();
    float amax = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) { if (w < (blockDim.x >> 5)) amax = fmaxf(amax, s_m[w]); }
    float outer = amax * (1.0f / 2688.0f);
    if (tid == 0u) o[row] = outer;
    if (tid >= nblk) return;
    float inv_outer = outer > 0.0f ? 1.0f / outer : 0.0f;
    uint32_t c6 = st_e4m3_encode_pos(bmax * (1.0f / 6.0f) * inv_outer);
    uint32_t c4 = st_e4m3_encode_pos(bmax * 0.25f * inv_outer);
    float s6 = st_e4m3_decode_pos(c6) * outer, s4 = st_e4m3_decode_pos(c4) * outer;
    float r6 = s6 > 0.0f ? 1.0f / s6 : 0.0f, r4 = s4 > 0.0f ? 1.0f / s4 : 0.0f;
    uint32_t lo6 = 0u, hi6 = 0u, lo4 = 0u, hi4 = 0u;
    float e6 = 0.0f, e4 = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        uint32_t sg = ((sign >> i) & 1u) << 3;
        uint32_t k6 = st_e2m1_code(a[i] * r6), k4 = st_e2m1_code(a[i] * r4);
        e6 += fabsf(a[i] - st_e2m1_value(k6) * s6);
        e4 += fabsf(a[i] - st_e2m1_value(k4) * s4);
        if (i < 8u) { lo6 |= (k6 | sg) << (4u * i); lo4 |= (k4 | sg) << (4u * i); }
        else { hi6 |= (k6 | sg) << (4u * (i - 8u)); hi4 |= (k4 | sg) << (4u * (i - 8u)); }
    }
    bool use4 = e4 < e6;
    uint32_t lo = use4 ? lo4 : lo6, hi = use4 ? hi4 : hi6;
    // words 2 * tid and 2 * tid + 1 of the row -> fragment order inside the 64-input step
    uint32_t step = tid >> 2, j0 = (tid & 3u) << 1; // word index in the step: j0, j0 + 1
    uint32_t p0 = j0 < 4u ? (j0 << 1) : (((j0 - 4u) << 1) | 1u);
    uint32_t j1 = j0 + 1u;
    uint32_t p1 = j1 < 4u ? (j1 << 1) : (((j1 - 4u) << 1) | 1u);
    uint32_t* qw = reinterpret_cast<uint32_t*>(q + static_cast<size_t>(row) * (cols >> 1)) + (step << 3);
    qw[p0] = lo;
    qw[p1] = hi;
    s[static_cast<size_t>(row) * nblk + tid] = static_cast<uint8_t>(use4 ? c4 : c6);
}

// ---------------------------------------------------------------------------
// Staged tile kernel.  A block multiplies ROWS rows (pairs of one expert) by OUTS outputs:
// WR x WN warps, each 64 rows x 32 outputs (16 mma per 64-input step, 64 accumulator registers).
// The operands (rows: 32 bytes + 4 scale bytes per step, outputs the same) are copied from
// global memory into a ring of shared-memory stages with cp.async, a stage ahead:
// the tensor cores read low-latency shared memory while the next steps' weights are already on
// their way (one step in flight is latency-bound: a round trip to DRAM per step), and a weight
// byte crosses from DRAM once per ROWS pairs.
// ---------------------------------------------------------------------------
#ifndef ST_NVF4_WR
#define ST_NVF4_WR 4
#endif
#ifndef ST_NVF4_WN
#define ST_NVF4_WN 4
#endif
#define ST_NVF4_ROWS (ST_NVF4_WR * 64)
#define ST_NVF4_OUTS (ST_NVF4_WN * 32)
#define ST_NVF4_THREADS (ST_NVF4_WR * ST_NVF4_WN * 32)

#ifndef ST_NVF4_DEPTH
#define ST_NVF4_DEPTH 2 // shared-memory stages of two steps each (one in flight + the one being multiplied)
#endif

// How the operands are copied matters as much as how many bytes: a warp-wide copy that reads 64
// contiguous bytes of 8 rows runs at the DRAM limit of this card (~1.6 TB/s), one that reads 32
// bytes of 16 rows at a third of it (measured). So a stage holds TWO 64-input steps (64 bytes per
// row / output, four 16-byte copies by four neighbouring threads) and the weights' scale codes
// are staged 16 steps at a time (64 bytes per output, eight 8-byte copies).
struct StNvf4Smem {
    uint8_t ad[ST_NVF4_DEPTH][ST_NVF4_ROWS * 64]; // rows' fragment-order nibbles of two steps
    uint8_t bd[ST_NVF4_DEPTH][ST_NVF4_OUTS * 64]; // outputs' weight nibbles of two steps
    uint32_t as[ST_NVF4_DEPTH][ST_NVF4_ROWS * 2]; // 4 scale codes per row and step
    uint8_t bs[2][ST_NVF4_OUTS * 64];             // 4 scale codes per output and step, 16 steps
    uint32_t pair[ST_NVF4_ROWS];
};

// a / a_s: quantized rows and their scales (row = pair >> a_shift); w / w_s: this block's first
// weight row and scale row.  c: [4 groups][4 tiles][4] accumulators of this warp.
// `steps` (64-input steps) must be even.
__device__ __forceinline__ void st_nvf4_staged(
    float (&c)[4][4][4], StNvf4Smem& sm,
    const uint8_t* __restrict__ a, size_t a_stride, const uint8_t* __restrict__ a_s, size_t as_stride, uint32_t a_shift,
    const uint8_t* __restrict__ w, size_t w_stride, const uint8_t* __restrict__ w_s, size_t ws_stride,
    uint32_t steps, uint32_t np
) {
    const uint32_t D = ST_NVF4_DEPTH;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t wr = warp / ST_NVF4_WN, wn = warp % ST_NVF4_WN;
    const uint32_t rows_used = min(static_cast<uint32_t>(ST_NVF4_ROWS), (np + 15u) & ~15u);
    const bool active = wr * 64u < np;
    const uint32_t n_groups = active ? min(4u, (np + 15u) / 16u - wr * 4u) : 0u;
    const uint32_t n_super = steps >> 1;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) { c[r][j][0] = 0.0f; c[r][j][1] = 0.0f; c[r][j][2] = 0.0f; c[r][j][3] = 0.0f; }
    }
    // Stage `sp` (steps 2 sp and 2 sp + 1); with it the weight scales of steps 16 q .. 16 q + 15
    // when the stage starts such a run.
    auto stage = [&](uint32_t sp) {
        const uint32_t b = sp % D;
        for (uint32_t u = tid; u < 4u * ST_NVF4_ROWS; u += ST_NVF4_THREADS) {
            uint32_t row = u >> 2, part = (u & 3u) << 4;
            if (row < rows_used)
                st_cp_async16(&sm.ad[b][row * 64u + part], a + static_cast<size_t>(sm.pair[row] >> a_shift) * a_stride + sp * 64u + part);
        }
        for (uint32_t u = tid; u < ST_NVF4_ROWS; u += ST_NVF4_THREADS) {
            if (u < rows_used)
                st_cp_async8(&sm.as[b][u * 2u], a_s + static_cast<size_t>(sm.pair[u] >> a_shift) * as_stride + sp * 8u);
        }
        for (uint32_t u = tid; u < 4u * ST_NVF4_OUTS; u += ST_NVF4_THREADS) {
            uint32_t out = u >> 2, part = (u & 3u) << 4;
            st_cp_async16(&sm.bd[b][out * 64u + part], w + static_cast<size_t>(out) * w_stride + sp * 64u + part);
        }
        if ((sp & 7u) == 0u) {
            const uint32_t q = sp >> 3;
            for (uint32_t u = tid; u < 8u * ST_NVF4_OUTS; u += ST_NVF4_THREADS) {
                uint32_t out = u >> 3, part = (u & 7u) << 3;
                if (q * 64u + part + 8u <= ws_stride)
                    st_cp_async8(&sm.bs[q & 1u][out * 64u + part], w_s + static_cast<size_t>(out) * ws_stride + q * 64u + part);
            }
        }
        st_cp_async_commit();
    };
    // Stages 0 .. D - 2 start now; stage sp then issues stage sp + D - 1 into the buffer stage
    // sp - 1 multiplied from (free: every warp has passed the barrier since).
    for (uint32_t sp = 0u; sp < min(D - 1u, n_super); ++sp) stage(sp);
    for (uint32_t sp = 0u; sp < n_super; ++sp) {
        const uint32_t b = sp % D;
        st_cp_async_wait(min(D - 2u, n_super - 1u - sp)); // this thread's part of stage sp has landed
        __syncthreads();                                  // ... and everybody's
        if (sp + D - 1u < n_super) stage(sp + D - 1u);
        if (active) {
            #pragma unroll
            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint32_t st = 2u * sp + half;
                uint32_t b0[4], b1[4], sb[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t out = wn * 32u + 8u * j + g;
                    const uint32_t* wd = reinterpret_cast<const uint32_t*>(&sm.bd[b][out * 64u + half * 32u]);
                    b0[j] = wd[t];
                    b1[j] = wd[4u + t];
                    sb[j] = reinterpret_cast<const uint32_t*>(&sm.bs[(st >> 4) & 1u][out * 64u])[st & 15u];
                }
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (static_cast<uint32_t>(r) < n_groups) {
                        uint32_t row_lo = wr * 64u + 16u * r + g, row_hi = row_lo + 8u;
                        unsigned long long lo = reinterpret_cast<const unsigned long long*>(&sm.ad[b][row_lo * 64u + half * 32u])[t];
                        unsigned long long hi = reinterpret_cast<const unsigned long long*>(&sm.ad[b][row_hi * 64u + half * 32u])[t];
                        uint32_t sa = sm.as[b][(t == 1u ? row_hi : row_lo) * 2u + half];
                        uint32_t a0 = static_cast<uint32_t>(lo), a2 = static_cast<uint32_t>(lo >> 32);
                        uint32_t a1 = static_cast<uint32_t>(hi), a3 = static_cast<uint32_t>(hi >> 32);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) st_mma_nvf4(c[r][j], a0, a1, a2, a3, b0[j], b1[j], sa, sb[j]);
                    }
                }
            }
        }
    }
}

// Gate / up projection + SiTU of one expert for up to ST_NVF4_ROWS pairs of a work item.
//   work[wi] = (slot, first pair, pair count, -); a pair is row * 8 + k.  xq / xs / xo: the rows'
//   quantized inputs.  mid [pairs][inter] f32.
// Grid (n_work, 2 * inter / ST_NVF4_OUTS), block ST_NVF4_THREADS.
extern "C" __global__ void smalltide_moe_w13_nvf4(
    float* __restrict__ mid, const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const float* __restrict__ xo,
    const uint8_t* __restrict__ pool, const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs,
    uint64_t slab_stride, uint32_t hidden, uint32_t inter, float gate_cap, float up_cap
) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    StNvf4Smem& sm = *reinterpret_cast<StNvf4Smem*>(sm_raw);
    uint32_t wi = blockIdx.x;
    uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = min(work[wi * 4u + 2u], static_cast<uint32_t>(ST_NVF4_ROWS));
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    uint32_t wr = warp / ST_NVF4_WN, wn = warp % ST_NVF4_WN;
    if (np == 0u) return;
    for (uint32_t u = tid; u < ST_NVF4_ROWS; u += ST_NVF4_THREADS) sm.pair[u] = pairs[p0 + min(u, np - 1u)];
    __syncthreads();
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    size_t wst = hidden >> 1, sst = hidden >> 4;
    uint32_t n0 = blockIdx.y * ST_NVF4_OUTS;
    float c[4][4][4];
    st_nvf4_staged(c, sm, xq, wst, xs, sst, 3u,
                   slab + hdr->w13_weight_offset + static_cast<size_t>(n0) * wst, wst,
                   slab + hdr->w13_scale_offset + static_cast<size_t>(n0) * sst, sst, hidden >> 6, np);
    float osc = hdr->w13_outer_scale;
    float osc_u = slab_w3_outer(hdr);
    float gc = slab_plain_swiglu(hdr) ? 0.0f : gate_cap;
    float uc = slab_plain_swiglu(hdr) ? 0.0f : up_cap;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint32_t i_lo = wr * 64u + 16u * r + g, i_hi = i_lo + 8u;
        if (i_lo - g >= np) break;
        uint32_t pr_lo = sm.pair[i_lo], pr_hi = sm.pair[i_hi];
        bool v_lo = i_lo < np, v_hi = i_hi < np;
        float s_lo = osc * xo[pr_lo >> 3], s_hi = osc * xo[pr_hi >> 3];
        float su_lo = osc_u * xo[pr_lo >> 3], su_hi = osc_u * xo[pr_hi >> 3];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t rr = ((n0 + wn * 32u + 8u * j) >> 1) + t; // outputs 2 rr (gate), 2 rr + 1 (up)
            if (v_lo) mid[static_cast<size_t>(pr_lo) * inter + rr] = situ_f32(c[r][j][0] * s_lo, c[r][j][1] * su_lo, gc, uc);
            if (v_hi) mid[static_cast<size_t>(pr_hi) * inter + rr] = situ_f32(c[r][j][2] * s_hi, c[r][j][3] * su_hi, gc, uc);
        }
    }
}

// Down projection of one expert, times the pair's routing weight (`route` null: unweighted).  mq / ms / mo: the pairs'
// quantized mid rows.  tmp [pairs][hidden] f32.
// Grid (n_work, hidden / ST_NVF4_OUTS), block ST_NVF4_THREADS.
extern "C" __global__ void smalltide_moe_w2_nvf4(
    float* __restrict__ tmp, const uint8_t* __restrict__ mq, const uint8_t* __restrict__ ms, const float* __restrict__ mo,
    const uint8_t* __restrict__ pool, const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs,
    const uint32_t* __restrict__ route, uint64_t slab_stride, uint32_t hidden, uint32_t inter
) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    StNvf4Smem& sm = *reinterpret_cast<StNvf4Smem*>(sm_raw);
    uint32_t wi = blockIdx.x;
    uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = min(work[wi * 4u + 2u], static_cast<uint32_t>(ST_NVF4_ROWS));
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    uint32_t wr = warp / ST_NVF4_WN, wn = warp % ST_NVF4_WN;
    if (np == 0u) return;
    for (uint32_t u = tid; u < ST_NVF4_ROWS; u += ST_NVF4_THREADS) sm.pair[u] = pairs[p0 + min(u, np - 1u)];
    __syncthreads();
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    size_t wst = inter >> 1, sst = inter >> 4;
    uint32_t n0 = blockIdx.y * ST_NVF4_OUTS;
    float c[4][4][4];
    st_nvf4_staged(c, sm, mq, wst, ms, sst, 0u,
                   slab + hdr->w2_weight_offset + static_cast<size_t>(n0) * wst, wst,
                   slab + hdr->w2_scale_offset + static_cast<size_t>(n0) * sst, sst, inter >> 6, np);
    float osc = hdr->w2_outer_scale;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint32_t i_lo = wr * 64u + 16u * r + g, i_hi = i_lo + 8u;
        if (i_lo - g >= np) break;
        uint32_t pr_lo = sm.pair[i_lo], pr_hi = sm.pair[i_hi];
        bool v_lo = i_lo < np, v_hi = i_hi < np;
        float s_lo = osc * mo[pr_lo], s_hi = osc * mo[pr_hi];
        if (route != nullptr) {
            s_lo *= __uint_as_float(route[(pr_lo >> 3) * 16u + 8u + (pr_lo & 7u)]);
            s_hi *= __uint_as_float(route[(pr_hi >> 3) * 16u + 8u + (pr_hi & 7u)]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t n = n0 + wn * 32u + 8u * j + 2u * t;
            if (v_lo) *reinterpret_cast<float2*>(tmp + static_cast<size_t>(pr_lo) * hidden + n) = make_float2(c[r][j][0] * s_lo, c[r][j][1] * s_lo);
            if (v_hi) *reinterpret_cast<float2*>(tmp + static_cast<size_t>(pr_hi) * hidden + n) = make_float2(c[r][j][2] * s_hi, c[r][j][3] * s_hi);
        }
    }
}

#endif // sm_120a

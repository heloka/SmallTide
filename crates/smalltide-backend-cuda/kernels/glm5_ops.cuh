// SmallTide CUDA GLM-5.3-Flash (Glm5NextForConditionalGeneration) Kernels:
//   - 4-stream mHC (Manifold-Constrained Hyper-Connections) with Sinkhorn-Knopp (20 iters)
//   - KDA (Kimi Delta Attention): causal depthwise conv1d + SiLU, safe lower-bound forget gate,
//     register-resident exact FP32 delta recurrence (decode & prefill), sigmoid-gated RMSNorm
//   - DSA / MLA (DeepSeek Sparse Attention, NoPE): LayerNorm, KPool-4 compressed indexer,
//     weight-absorbed Q/O projections, sparse latent KV attention (FP8 or FP16 KV cache)
//   - Clamped SwiGLU (swiglu_limit=10.0) & Sigmoid noaux_tc Top-K Router (288 experts, top-8)
//
// All equations match Hugging Face `transformers` `modeling_glm5_next.py` verbatim.

#pragma once

// =================================================================================================
// 1. 4-Stream mHC (Manifold-Constrained Hyper-Connections)
// =================================================================================================

// Expands initial token embeddings `[rows, H]` -> 4 identical streams `[rows, 4, H]`.
// Grid: (H / 256, rows, 1), Block: 256.
extern "C" __global__ void smalltide_glm5_mhc_expand_init_f32(
    float* __restrict__ streams_out,
    const float* __restrict__ embed_in,
    uint32_t hidden_size,
    uint32_t rows
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = blockIdx.y;
    if (r >= rows || d >= hidden_size) return;
    float v = embed_in[static_cast<size_t>(r) * hidden_size + d];
    size_t base = static_cast<size_t>(r) * 4u * hidden_size;
    streams_out[base + 0u * hidden_size + d] = v;
    streams_out[base + 1u * hidden_size + d] = v;
    streams_out[base + 2u * hidden_size + d] = v;
    streams_out[base + 3u * hidden_size + d] = v;
}

// Final unweighted mean over 4 streams (`Glm5NextTextHyperHead`):
// `out[r, d] = 0.25 * sum_{s=0..3} streams[r, s, d]`.
// Grid: (H / 256, rows, 1), Block: 256.
extern "C" __global__ void smalltide_glm5_mhc_head_mean_f32(
    float* __restrict__ out,
    const float* __restrict__ streams_in,
    uint32_t hidden_size,
    uint32_t rows
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = blockIdx.y;
    if (r >= rows || d >= hidden_size) return;
    size_t base = static_cast<size_t>(r) * 4u * hidden_size;
    float sum = streams_in[base + 0u * hidden_size + d]
              + streams_in[base + 1u * hidden_size + d]
              + streams_in[base + 2u * hidden_size + d]
              + streams_in[base + 3u * hidden_size + d];
    out[static_cast<size_t>(r) * hidden_size + d] = 0.25f * sum;
}

// Computes mHC weights `(pre[4], post[4], comb[16])` for each row from `streams[rows, 4, H]`.
// `hc_fn_bf16` is `[24, 4*H]` BF16, `hc_base` is `[24]` FP32, `hc_scale` is `[3]` FP32.
// Writes `coeffs_out[rows, 24]` = `[pre(4), post(4), comb(16)]`.
// Grid: (rows, 1, 1), Block: 256 threads (8 warps).
extern "C" __global__ void smalltide_glm5_mhc_weights_f32(
    float* __restrict__ coeffs_out,
    const float* __restrict__ streams_in,
    const uint16_t* __restrict__ hc_fn_bf16,
    const float* __restrict__ hc_base,
    const float* __restrict__ hc_scale,
    uint32_t hidden_size,
    uint32_t rows,
    float rms_eps,
    float hc_eps,
    uint32_t sinkhorn_iters
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;

    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t flat_dim = hidden_size * 4u;
    const float* x = streams_in + static_cast<size_t>(r) * flat_dim;

    __shared__ float s_warp[8];
    __shared__ float s_inv_rms;
    __shared__ float s_z[24];

    // Step 1: Unweighted RMSNorm factor over flattened [4 * H]
    float sq = 0.0f;
    for (uint32_t i = tid; i < flat_dim; i += 256u) {
        float v = x[i];
        sq = fmaf(v, v, sq);
    }
    sq = wave32_sum(sq);
    if (lane == 0u) s_warp[warp_id] = sq;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_warp[w];
        s_inv_rms = rsqrtf(tot / static_cast<float>(flat_dim) + rms_eps);
    }
    __syncthreads();
    float inv_rms = s_inv_rms;

    // Step 2: 24 dot products with hc_fn_bf16 [24, 4*H] (3 rows per warp across 8 warps)
    for (uint32_t out_r = warp_id; out_r < 24u; out_r += 8u) {
        const uint16_t* w_row = hc_fn_bf16 + static_cast<size_t>(out_r) * flat_dim;
        float acc = 0.0f;
        uint32_t vec_end = flat_dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const uint2* w4 = reinterpret_cast<const uint2*>(w_row);
        for (uint32_t i = lane; i < vec_end; i += 32u) {
            float4 xv = x4[i];
            float4 wv = decode_bf16x4(w4[i]);
            acc = fmaf(xv.x, wv.x, acc);
            acc = fmaf(xv.y, wv.y, acc);
            acc = fmaf(xv.z, wv.z, acc);
            acc = fmaf(xv.w, wv.w, acc);
        }
        acc = wave32_sum(acc) * inv_rms;
        if (lane == 0u) s_z[out_r] = acc;
    }
    __syncthreads();

    // Step 3: Sigmoid + Softmax + Sinkhorn-Knopp (in thread 0 — 4x4 matrix, <1 us!)
    if (tid == 0u) {
        float pre_sc = hc_scale[0];
        float post_sc = hc_scale[1];
        float comb_sc = hc_scale[2];
        float* dst = coeffs_out + static_cast<size_t>(r) * 24u;

        for (uint32_t i = 0u; i < 4u; ++i) {
            float pre_in = s_z[i] * pre_sc + hc_base[i];
            dst[i] = (1.0f / (1.0f + expf(-pre_in))) + hc_eps;
            float post_in = s_z[4u + i] * post_sc + hc_base[4u + i];
            dst[4u + i] = 2.0f / (1.0f + expf(-post_in));
        }

        float comb[4][4];
        for (uint32_t i = 0u; i < 4u; ++i) {
            float row_v[4];
            float m = -1e30f;
            for (uint32_t j = 0u; j < 4u; ++j) {
                row_v[j] = s_z[8u + i * 4u + j] * comb_sc + hc_base[8u + i * 4u + j];
                if (row_v[j] > m) m = row_v[j];
            }
            float s = 0.0f;
            for (uint32_t j = 0u; j < 4u; ++j) {
                row_v[j] = expf(row_v[j] - m);
                s += row_v[j];
            }
            float inv_s = 1.0f / s;
            for (uint32_t j = 0u; j < 4u; ++j) {
                comb[i][j] = row_v[j] * inv_s + hc_eps;
            }
        }

        // First col-norm (matches modeling_glm5_next.py line 320)
        for (uint32_t j = 0u; j < 4u; ++j) {
            float cs = comb[0][j] + comb[1][j] + comb[2][j] + comb[3][j] + hc_eps;
            float inv = 1.0f / cs;
            for (uint32_t i = 0u; i < 4u; ++i) comb[i][j] *= inv;
        }
        // Remaining sinkhorn_iters - 1 iterations of (row-norm, col-norm)
        for (uint32_t it = 1u; it < sinkhorn_iters; ++it) {
            for (uint32_t i = 0u; i < 4u; ++i) {
                float rs = comb[i][0] + comb[i][1] + comb[i][2] + comb[i][3] + hc_eps;
                float inv = 1.0f / rs;
                for (uint32_t j = 0u; j < 4u; ++j) comb[i][j] *= inv;
            }
            for (uint32_t j = 0u; j < 4u; ++j) {
                float cs = comb[0][j] + comb[1][j] + comb[2][j] + comb[3][j] + hc_eps;
                float inv = 1.0f / cs;
                for (uint32_t i = 0u; i < 4u; ++i) comb[i][j] *= inv;
            }
        }

        for (uint32_t i = 0u; i < 4u; ++i) {
            for (uint32_t j = 0u; j < 4u; ++j) {
                dst[8u + i * 4u + j] = comb[i][j];
            }
        }
    }
}

// High-bandwidth split-K stage 1 for decode & speculative verify (`1 <= rows <= 64`):
// Grid: (8, 25, (rows + 7) / 8), Block: 256 threads.
// Reads `hc_fn_bf16` ONCE per 8-row strip, cutting weight bandwidth up to 8x!
// Writes deterministic `[rows, 25, 8]` partial sums starting at `coeffs_out + rows * 24`.
extern "C" __global__ void smalltide_glm5_mhc_weights_sk_f32(
    float* __restrict__ coeffs_out,
    const float* __restrict__ streams_in,
    const uint16_t* __restrict__ hc_fn_bf16,
    uint32_t hidden_size,
    uint32_t rows
) {
    uint32_t sk = blockIdx.x;      // 0..7
    uint32_t out_r = blockIdx.y;   // 0..24
    uint32_t r0 = blockIdx.z * 8u;
    if (rows == 0u || r0 >= rows) return;
    uint32_t nr = rows - r0;
    if (nr > 8u) nr = 8u;
    uint32_t tid = threadIdx.x;    // 0..255
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t flat_dim = hidden_size * 4u;
    uint32_t vec8_total = flat_dim >> 3; // 2048 chunks of 8 elements
    uint32_t chunk_len = (vec8_total + 7u) >> 3;
    uint32_t c_start = sk * chunk_len;
    uint32_t c_end = c_start + chunk_len;
    if (c_end > vec8_total) c_end = vec8_total;

    const size_t row_stride4 = static_cast<size_t>(flat_dim >> 2);
    const float4* x4_base = reinterpret_cast<const float4*>(streams_in) + static_cast<size_t>(r0) * row_stride4;

    float acc[8];
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) acc[r] = 0.0f;

    if (out_r == 24u) {
        for (uint32_t c = c_start + tid; c < c_end; c += 256u) {
            for (uint32_t r = 0u; r < nr; ++r) {
                const float4* x4 = x4_base + static_cast<size_t>(r) * row_stride4;
                float4 a = __ldg(x4 + c * 2u + 0u);
                float4 b = __ldg(x4 + c * 2u + 1u);
                acc[r] = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, acc[r]))));
                acc[r] = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, acc[r]))));
            }
        }
    } else {
        const uint4* w8 = reinterpret_cast<const uint4*>(hc_fn_bf16 + static_cast<size_t>(out_r) * flat_dim);
        for (uint32_t c = c_start + tid; c < c_end; c += 256u) {
            uint4 wv = __ldg(w8 + c);
            float4 wa = decode_bf16x4(make_uint2(wv.x, wv.y));
            float4 wb = decode_bf16x4(make_uint2(wv.z, wv.w));
            for (uint32_t r = 0u; r < nr; ++r) {
                const float4* x4 = x4_base + static_cast<size_t>(r) * row_stride4;
                float4 xa = __ldg(x4 + c * 2u + 0u);
                float4 xb = __ldg(x4 + c * 2u + 1u);
                acc[r] = fmaf(xa.x, wa.x, fmaf(xa.y, wa.y, fmaf(xa.z, wa.z, fmaf(xa.w, wa.w, acc[r]))));
                acc[r] = fmaf(xb.x, wb.x, fmaf(xb.y, wb.y, fmaf(xb.z, wb.z, fmaf(xb.w, wb.w, acc[r]))));
            }
        }
    }

    __shared__ float s_warp[8][8]; // [row][warp_id]
    for (uint32_t r = 0u; r < nr; ++r) {
        float v = wave32_sum(acc[r]);
        if (lane == 0u) s_warp[r][warp_id] = v;
    }
    __syncthreads();
    if (tid < nr) {
        uint32_t r = tid;
        float tot = (s_warp[r][0] + s_warp[r][1]) + (s_warp[r][2] + s_warp[r][3])
                  + (s_warp[r][4] + s_warp[r][5]) + (s_warp[r][6] + s_warp[r][7]);
        coeffs_out[rows * 24u + ((r0 + r) * 25u + out_r) * 8u + sk] = tot;
    }
}

// Fused mHC residual mix + next-block split-K weights stage 1 (`1 <= rows <= 64`, `H % 8 == 0`).
// Eliminates `smalltide_glm5_mhc_mix_f32` launch + inter-kernel barrier on all 89 attn<->ffn
// transitions per step! Requires ping-pong `streams_out != residual_in` and `coeffs_out != prev_coeffs`
// so `out_r == 24` writes `streams_out` while `out_r == 0..23` read `residual_in` race-free.
// Grid: (8, 25, (rows + 7) / 8), Block: 256 threads.
extern "C" __global__ void smalltide_glm5_mhc_mix_weights_sk_f32(
    float* __restrict__ streams_out,
    float* __restrict__ coeffs_out,
    const float* __restrict__ residual_in,
    const float* __restrict__ block_out,
    const float* __restrict__ prev_coeffs,
    const uint16_t* __restrict__ hc_fn_bf16,
    uint32_t hidden_size,
    uint32_t rows
) {
    uint32_t sk = blockIdx.x;      // 0..7
    uint32_t out_r = blockIdx.y;   // 0..24
    uint32_t r0 = blockIdx.z * 8u;
    if (rows == 0u || r0 >= rows) return;
    uint32_t nr = rows - r0;
    if (nr > 8u) nr = 8u;
    uint32_t tid = threadIdx.x;    // 0..255
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t flat_dim = hidden_size * 4u;
    uint32_t vec_h = hidden_size >> 2;
    uint32_t stream_vec8 = hidden_size >> 3;
    uint32_t vec8_total = flat_dim >> 3;
    uint32_t chunk_len = (vec8_total + 7u) >> 3;
    uint32_t c_start = sk * chunk_len;
    uint32_t c_end = c_start + chunk_len;
    if (c_end > vec8_total) c_end = vec8_total;

    const size_t row_stride4 = static_cast<size_t>(flat_dim >> 2);
    const float4* rin_base = reinterpret_cast<const float4*>(residual_in) + static_cast<size_t>(r0) * row_stride4;
    const float4* bin_base = reinterpret_cast<const float4*>(block_out) + static_cast<size_t>(r0) * vec_h;
    float4* out_base = reinterpret_cast<float4*>(streams_out) + static_cast<size_t>(r0) * row_stride4;

    float acc[8];
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) acc[r] = 0.0f;

    if (out_r == 24u) {
        for (uint32_t c = c_start + tid; c < c_end; c += 256u) {
            uint32_t j = c / stream_vec8;
            uint32_t d4a = (c - j * stream_vec8) * 2u;
            uint32_t d4b = d4a + 1u;
            for (uint32_t r = 0u; r < nr; ++r) {
                const float* pc = prev_coeffs + static_cast<size_t>(r0 + r) * 24u;
                float pj = __ldg(pc + 4u + j);
                float c0 = __ldg(pc + 8u + 0u * 4u + j);
                float c1 = __ldg(pc + 8u + 1u * 4u + j);
                float c2 = __ldg(pc + 8u + 2u * 4u + j);
                float c3 = __ldg(pc + 8u + 3u * 4u + j);
                const float4* rin4 = rin_base + static_cast<size_t>(r) * row_stride4;
                const float4* bin4 = bin_base + static_cast<size_t>(r) * vec_h;
                float4 s0a = __ldg(rin4 + 0u * vec_h + d4a);
                float4 s1a = __ldg(rin4 + 1u * vec_h + d4a);
                float4 s2a = __ldg(rin4 + 2u * vec_h + d4a);
                float4 s3a = __ldg(rin4 + 3u * vec_h + d4a);
                float4 ba  = __ldg(bin4 + d4a);
                float4 xa = make_float4(
                    fmaf(c3, s3a.x, fmaf(c2, s2a.x, fmaf(c1, s1a.x, fmaf(c0, s0a.x, pj * ba.x)))),
                    fmaf(c3, s3a.y, fmaf(c2, s2a.y, fmaf(c1, s1a.y, fmaf(c0, s0a.y, pj * ba.y)))),
                    fmaf(c3, s3a.z, fmaf(c2, s2a.z, fmaf(c1, s1a.z, fmaf(c0, s0a.z, pj * ba.z)))),
                    fmaf(c3, s3a.w, fmaf(c2, s2a.w, fmaf(c1, s1a.w, fmaf(c0, s0a.w, pj * ba.w))))
                );
                float4 s0b = __ldg(rin4 + 0u * vec_h + d4b);
                float4 s1b = __ldg(rin4 + 1u * vec_h + d4b);
                float4 s2b = __ldg(rin4 + 2u * vec_h + d4b);
                float4 s3b = __ldg(rin4 + 3u * vec_h + d4b);
                float4 bb  = __ldg(bin4 + d4b);
                float4 xb = make_float4(
                    fmaf(c3, s3b.x, fmaf(c2, s2b.x, fmaf(c1, s1b.x, fmaf(c0, s0b.x, pj * bb.x)))),
                    fmaf(c3, s3b.y, fmaf(c2, s2b.y, fmaf(c1, s1b.y, fmaf(c0, s0b.y, pj * bb.y)))),
                    fmaf(c3, s3b.z, fmaf(c2, s2b.z, fmaf(c1, s1b.z, fmaf(c0, s0b.z, pj * bb.z)))),
                    fmaf(c3, s3b.w, fmaf(c2, s2b.w, fmaf(c1, s1b.w, fmaf(c0, s0b.w, pj * bb.w))))
                );
                float4* out4 = out_base + static_cast<size_t>(r) * row_stride4;
                out4[c * 2u + 0u] = xa;
                out4[c * 2u + 1u] = xb;
                acc[r] = fmaf(xa.x, xa.x, fmaf(xa.y, xa.y, fmaf(xa.z, xa.z, fmaf(xa.w, xa.w, acc[r]))));
                acc[r] = fmaf(xb.x, xb.x, fmaf(xb.y, xb.y, fmaf(xb.z, xb.z, fmaf(xb.w, xb.w, acc[r]))));
            }
        }
    } else {
        const uint4* w8 = reinterpret_cast<const uint4*>(hc_fn_bf16 + static_cast<size_t>(out_r) * flat_dim);
        for (uint32_t c = c_start + tid; c < c_end; c += 256u) {
            uint4 wv = __ldg(w8 + c);
            float4 wa = decode_bf16x4(make_uint2(wv.x, wv.y));
            float4 wb = decode_bf16x4(make_uint2(wv.z, wv.w));
            uint32_t j = c / stream_vec8;
            uint32_t d4a = (c - j * stream_vec8) * 2u;
            uint32_t d4b = d4a + 1u;
            for (uint32_t r = 0u; r < nr; ++r) {
                const float* pc = prev_coeffs + static_cast<size_t>(r0 + r) * 24u;
                float pj = __ldg(pc + 4u + j);
                float c0 = __ldg(pc + 8u + 0u * 4u + j);
                float c1 = __ldg(pc + 8u + 1u * 4u + j);
                float c2 = __ldg(pc + 8u + 2u * 4u + j);
                float c3 = __ldg(pc + 8u + 3u * 4u + j);
                const float4* rin4 = rin_base + static_cast<size_t>(r) * row_stride4;
                const float4* bin4 = bin_base + static_cast<size_t>(r) * vec_h;
                float4 s0a = __ldg(rin4 + 0u * vec_h + d4a);
                float4 s1a = __ldg(rin4 + 1u * vec_h + d4a);
                float4 s2a = __ldg(rin4 + 2u * vec_h + d4a);
                float4 s3a = __ldg(rin4 + 3u * vec_h + d4a);
                float4 ba  = __ldg(bin4 + d4a);
                float4 xa = make_float4(
                    fmaf(c3, s3a.x, fmaf(c2, s2a.x, fmaf(c1, s1a.x, fmaf(c0, s0a.x, pj * ba.x)))),
                    fmaf(c3, s3a.y, fmaf(c2, s2a.y, fmaf(c1, s1a.y, fmaf(c0, s0a.y, pj * ba.y)))),
                    fmaf(c3, s3a.z, fmaf(c2, s2a.z, fmaf(c1, s1a.z, fmaf(c0, s0a.z, pj * ba.z)))),
                    fmaf(c3, s3a.w, fmaf(c2, s2a.w, fmaf(c1, s1a.w, fmaf(c0, s0a.w, pj * ba.w))))
                );
                float4 s0b = __ldg(rin4 + 0u * vec_h + d4b);
                float4 s1b = __ldg(rin4 + 1u * vec_h + d4b);
                float4 s2b = __ldg(rin4 + 2u * vec_h + d4b);
                float4 s3b = __ldg(rin4 + 3u * vec_h + d4b);
                float4 bb  = __ldg(bin4 + d4b);
                float4 xb = make_float4(
                    fmaf(c3, s3b.x, fmaf(c2, s2b.x, fmaf(c1, s1b.x, fmaf(c0, s0b.x, pj * bb.x)))),
                    fmaf(c3, s3b.y, fmaf(c2, s2b.y, fmaf(c1, s1b.y, fmaf(c0, s0b.y, pj * bb.y)))),
                    fmaf(c3, s3b.z, fmaf(c2, s2b.z, fmaf(c1, s1b.z, fmaf(c0, s0b.z, pj * bb.z)))),
                    fmaf(c3, s3b.w, fmaf(c2, s2b.w, fmaf(c1, s1b.w, fmaf(c0, s0b.w, pj * bb.w))))
                );
                acc[r] = fmaf(xa.x, wa.x, fmaf(xa.y, wa.y, fmaf(xa.z, wa.z, fmaf(xa.w, wa.w, acc[r]))));
                acc[r] = fmaf(xb.x, wb.x, fmaf(xb.y, wb.y, fmaf(xb.z, wb.z, fmaf(xb.w, wb.w, acc[r]))));
            }
        }
    }

    __shared__ float s_warp[8][8]; // [row][warp_id]
    for (uint32_t r = 0u; r < nr; ++r) {
        float v = wave32_sum(acc[r]);
        if (lane == 0u) s_warp[r][warp_id] = v;
    }
    __syncthreads();
    if (tid < nr) {
        uint32_t r = tid;
        float tot = (s_warp[r][0] + s_warp[r][1]) + (s_warp[r][2] + s_warp[r][3])
                  + (s_warp[r][4] + s_warp[r][5]) + (s_warp[r][6] + s_warp[r][7]);
        coeffs_out[rows * 24u + ((r0 + r) * 25u + out_r) * 8u + sk] = tot;
    }
}

// Multi-row fused mHC mix + weights stage 1 (`2 <= rows <= 64`, `H % 8 == 0`):
// Processes 4 `out_r` rows per block (`g in 0..5`) and up to 2 tokens per block (`r0 = blockIdx.z * 2`),
// cutting residual+block_out recompute by 4.2x (25x -> 6x) while `g == 0` writes `streams_out` + `sq`!
// Grid: (8, 6, (rows + 1) / 2), Block: 256 threads.
extern "C" __global__ void smalltide_glm5_mhc_mix_weights_sk4_f32(
    float* __restrict__ streams_out,
    float* __restrict__ coeffs_out,
    const float* __restrict__ residual_in,
    const float* __restrict__ block_out,
    const float* __restrict__ prev_coeffs,
    const uint16_t* __restrict__ hc_fn_bf16,
    uint32_t hidden_size,
    uint32_t rows
) {
    uint32_t sk = blockIdx.x;      // 0..7
    uint32_t g = blockIdx.y;       // 0..5 (owns out_r = g*4 + 0..3; g==0 also owns out_r=24 + streams_out)
    uint32_t r0 = blockIdx.z * 2u;
    if (rows == 0u || r0 >= rows) return;
    uint32_t nr = rows - r0;
    if (nr > 2u) nr = 2u;
    uint32_t tid = threadIdx.x;    // 0..255
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t flat_dim = hidden_size * 4u;
    uint32_t vec_h = hidden_size >> 2;
    uint32_t stream_vec8 = hidden_size >> 3;
    uint32_t vec8_total = flat_dim >> 3;
    uint32_t chunk_len = (vec8_total + 7u) >> 3;
    uint32_t c_start = sk * chunk_len;
    uint32_t c_end = c_start + chunk_len;
    if (c_end > vec8_total) c_end = vec8_total;

    const size_t row_stride4 = static_cast<size_t>(flat_dim >> 2);
    const float4* rin_base = reinterpret_cast<const float4*>(residual_in) + static_cast<size_t>(r0) * row_stride4;
    const float4* bin_base = reinterpret_cast<const float4*>(block_out) + static_cast<size_t>(r0) * vec_h;
    float4* out_base = reinterpret_cast<float4*>(streams_out) + static_cast<size_t>(r0) * row_stride4;

    const uint32_t out_r0 = g * 4u;
    const uint4* w8_0 = reinterpret_cast<const uint4*>(hc_fn_bf16 + static_cast<size_t>(out_r0 + 0u) * flat_dim);
    const uint4* w8_1 = reinterpret_cast<const uint4*>(hc_fn_bf16 + static_cast<size_t>(out_r0 + 1u) * flat_dim);
    const uint4* w8_2 = reinterpret_cast<const uint4*>(hc_fn_bf16 + static_cast<size_t>(out_r0 + 2u) * flat_dim);
    const uint4* w8_3 = reinterpret_cast<const uint4*>(hc_fn_bf16 + static_cast<size_t>(out_r0 + 3u) * flat_dim);

    float acc[2][4];
    float acc_sq[2];
    #pragma unroll
    for (uint32_t r = 0u; r < 2u; ++r) {
        acc_sq[r] = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) acc[r][k] = 0.0f;
    }

    for (uint32_t c = c_start + tid; c < c_end; c += 256u) {
        uint4 wv0 = __ldg(w8_0 + c);
        uint4 wv1 = __ldg(w8_1 + c);
        uint4 wv2 = __ldg(w8_2 + c);
        uint4 wv3 = __ldg(w8_3 + c);
        float4 wa0 = decode_bf16x4(make_uint2(wv0.x, wv0.y)), wb0 = decode_bf16x4(make_uint2(wv0.z, wv0.w));
        float4 wa1 = decode_bf16x4(make_uint2(wv1.x, wv1.y)), wb1 = decode_bf16x4(make_uint2(wv1.z, wv1.w));
        float4 wa2 = decode_bf16x4(make_uint2(wv2.x, wv2.y)), wb2 = decode_bf16x4(make_uint2(wv2.z, wv2.w));
        float4 wa3 = decode_bf16x4(make_uint2(wv3.x, wv3.y)), wb3 = decode_bf16x4(make_uint2(wv3.z, wv3.w));

        uint32_t j = c / stream_vec8;
        uint32_t d4a = (c - j * stream_vec8) * 2u;
        uint32_t d4b = d4a + 1u;

        for (uint32_t r = 0u; r < nr; ++r) {
            const float* pc = prev_coeffs + static_cast<size_t>(r0 + r) * 24u;
            float pj = __ldg(pc + 4u + j);
            float c0 = __ldg(pc + 8u + 0u * 4u + j);
            float c1 = __ldg(pc + 8u + 1u * 4u + j);
            float c2 = __ldg(pc + 8u + 2u * 4u + j);
            float c3 = __ldg(pc + 8u + 3u * 4u + j);
            const float4* rin4 = rin_base + static_cast<size_t>(r) * row_stride4;
            const float4* bin4 = bin_base + static_cast<size_t>(r) * vec_h;
            float4 s0a = __ldg(rin4 + 0u * vec_h + d4a);
            float4 s1a = __ldg(rin4 + 1u * vec_h + d4a);
            float4 s2a = __ldg(rin4 + 2u * vec_h + d4a);
            float4 s3a = __ldg(rin4 + 3u * vec_h + d4a);
            float4 ba  = __ldg(bin4 + d4a);
            float4 xa = make_float4(
                fmaf(c3, s3a.x, fmaf(c2, s2a.x, fmaf(c1, s1a.x, fmaf(c0, s0a.x, pj * ba.x)))),
                fmaf(c3, s3a.y, fmaf(c2, s2a.y, fmaf(c1, s1a.y, fmaf(c0, s0a.y, pj * ba.y)))),
                fmaf(c3, s3a.z, fmaf(c2, s2a.z, fmaf(c1, s1a.z, fmaf(c0, s0a.z, pj * ba.z)))),
                fmaf(c3, s3a.w, fmaf(c2, s2a.w, fmaf(c1, s1a.w, fmaf(c0, s0a.w, pj * ba.w))))
            );
            float4 s0b = __ldg(rin4 + 0u * vec_h + d4b);
            float4 s1b = __ldg(rin4 + 1u * vec_h + d4b);
            float4 s2b = __ldg(rin4 + 2u * vec_h + d4b);
            float4 s3b = __ldg(rin4 + 3u * vec_h + d4b);
            float4 bb  = __ldg(bin4 + d4b);
            float4 xb = make_float4(
                fmaf(c3, s3b.x, fmaf(c2, s2b.x, fmaf(c1, s1b.x, fmaf(c0, s0b.x, pj * bb.x)))),
                fmaf(c3, s3b.y, fmaf(c2, s2b.y, fmaf(c1, s1b.y, fmaf(c0, s0b.y, pj * bb.y)))),
                fmaf(c3, s3b.z, fmaf(c2, s2b.z, fmaf(c1, s1b.z, fmaf(c0, s0b.z, pj * bb.z)))),
                fmaf(c3, s3b.w, fmaf(c2, s2b.w, fmaf(c1, s1b.w, fmaf(c0, s0b.w, pj * bb.w))))
            );
            if (g == 0u) {
                float4* out4 = out_base + static_cast<size_t>(r) * row_stride4;
                out4[c * 2u + 0u] = xa;
                out4[c * 2u + 1u] = xb;
                acc_sq[r] = fmaf(xa.x, xa.x, fmaf(xa.y, xa.y, fmaf(xa.z, xa.z, fmaf(xa.w, xa.w, acc_sq[r]))));
                acc_sq[r] = fmaf(xb.x, xb.x, fmaf(xb.y, xb.y, fmaf(xb.z, xb.z, fmaf(xb.w, xb.w, acc_sq[r]))));
            }
            acc[r][0] = fmaf(xa.x, wa0.x, fmaf(xa.y, wa0.y, fmaf(xa.z, wa0.z, fmaf(xa.w, wa0.w, acc[r][0]))));
            acc[r][0] = fmaf(xb.x, wb0.x, fmaf(xb.y, wb0.y, fmaf(xb.z, wb0.z, fmaf(xb.w, wb0.w, acc[r][0]))));
            acc[r][1] = fmaf(xa.x, wa1.x, fmaf(xa.y, wa1.y, fmaf(xa.z, wa1.z, fmaf(xa.w, wa1.w, acc[r][1]))));
            acc[r][1] = fmaf(xb.x, wb1.x, fmaf(xb.y, wb1.y, fmaf(xb.z, wb1.z, fmaf(xb.w, wb1.w, acc[r][1]))));
            acc[r][2] = fmaf(xa.x, wa2.x, fmaf(xa.y, wa2.y, fmaf(xa.z, wa2.z, fmaf(xa.w, wa2.w, acc[r][2]))));
            acc[r][2] = fmaf(xb.x, wb2.x, fmaf(xb.y, wb2.y, fmaf(xb.z, wb2.z, fmaf(xb.w, wb2.w, acc[r][2]))));
            acc[r][3] = fmaf(xa.x, wa3.x, fmaf(xa.y, wa3.y, fmaf(xa.z, wa3.z, fmaf(xa.w, wa3.w, acc[r][3]))));
            acc[r][3] = fmaf(xb.x, wb3.x, fmaf(xb.y, wb3.y, fmaf(xb.z, wb3.z, fmaf(xb.w, wb3.w, acc[r][3]))));
        }
    }

    __shared__ float s_warp[10][8]; // up to 2 rows * 5 outputs = 10 slots
    for (uint32_t r = 0u; r < nr; ++r) {
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            float v = wave32_sum(acc[r][k]);
            if (lane == 0u) s_warp[r * 5u + k][warp_id] = v;
        }
        if (g == 0u) {
            float vs = wave32_sum(acc_sq[r]);
            if (lane == 0u) s_warp[r * 5u + 4u][warp_id] = vs;
        }
    }
    __syncthreads();
    uint32_t total_slots = nr * 5u;
    if (tid < total_slots) {
        uint32_t r = tid / 5u;
        uint32_t k = tid - r * 5u;
        if (k < 4u || g == 0u) {
            float tot = (s_warp[tid][0] + s_warp[tid][1]) + (s_warp[tid][2] + s_warp[tid][3])
                      + (s_warp[tid][4] + s_warp[tid][5]) + (s_warp[tid][6] + s_warp[tid][7]);
            uint32_t out_r = (k < 4u) ? (out_r0 + k) : 24u;
            coeffs_out[rows * 24u + ((r0 + r) * 25u + out_r) * 8u + sk] = tot;
        }
    }
}

__device__ __forceinline__ float glm5_rcp_approx(float x) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Warp-parallel 4x4 Sinkhorn-Knopp in lanes 0..15 (lane `i*4 + j` owns `comb[i][j]`) — < 0.2 us!
__device__ __forceinline__ void glm5_mhc_sinkhorn_warp16(
    float* __restrict__ dst,
    const float* __restrict__ s_z,
    const float* __restrict__ hc_base,
    const float* __restrict__ hc_scale,
    float hc_eps,
    uint32_t sinkhorn_iters,
    uint32_t lane
) {
    float pre_sc = hc_scale[0];
    float post_sc = hc_scale[1];
    float comb_sc = hc_scale[2];
    if (lane < 4u) {
        float pre_in = s_z[lane] * pre_sc + hc_base[lane];
        dst[lane] = glm5_rcp_approx(1.0f + __expf(-pre_in)) + hc_eps;
    } else if (lane < 8u) {
        float post_in = s_z[lane] * post_sc + hc_base[lane];
        dst[lane] = 2.0f * glm5_rcp_approx(1.0f + __expf(-post_in));
    }

    // Lanes 0..15 hold comb[i][j] where i = lane >> 2, j = lane & 3
    float v = 0.0f;
    if (lane < 16u) {
        v = s_z[8u + lane] * comb_sc + hc_base[8u + lane];
    }
    // Row softmax across each 4-lane group (lanes {0..3}, {4..7}, {8..11}, {12..15})
    float m = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1u));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2u));
    float e = __expf(v - m);
    float es = e + __shfl_xor_sync(0xffffffffu, e, 1u);
    es += __shfl_xor_sync(0xffffffffu, es, 2u);
    v = e * glm5_rcp_approx(es) + hc_eps;

    // First col-norm across stride 4 and 8
    float cs = v + __shfl_xor_sync(0xffffffffu, v, 4u);
    cs += __shfl_xor_sync(0xffffffffu, cs, 8u);
    v *= glm5_rcp_approx(cs + hc_eps);

    // Remaining sinkhorn_iters - 1 iterations of (row-norm, col-norm)
    for (uint32_t it = 1u; it < sinkhorn_iters; ++it) {
        float rs = v + __shfl_xor_sync(0xffffffffu, v, 1u);
        rs += __shfl_xor_sync(0xffffffffu, rs, 2u);
        v *= glm5_rcp_approx(rs + hc_eps);

        float cs2 = v + __shfl_xor_sync(0xffffffffu, v, 4u);
        cs2 += __shfl_xor_sync(0xffffffffu, cs2, 8u);
        v *= glm5_rcp_approx(cs2 + hc_eps);
    }

    if (lane < 16u) {
        dst[8u + lane] = v;
    }
}

// Stage 2 for multi-row mHC weights (`1 <= rows <= 8`): warp-parallel Sinkhorn-Knopp (< 1 us!).
// Grid: (rows, 1, 1), Block: 32 threads.
extern "C" __global__ void smalltide_glm5_mhc_weights_finish_f32(
    float* __restrict__ coeffs_out,
    const float* __restrict__ hc_base,
    const float* __restrict__ hc_scale,
    uint32_t hidden_size,
    uint32_t rows,
    float rms_eps,
    float hc_eps,
    uint32_t sinkhorn_iters
) {
    uint32_t row = blockIdx.x;
    if (row >= rows) return;
    uint32_t lane = threadIdx.x & 31u;
    const float* partials = coeffs_out + rows * 24u + row * 25u * 8u;
    float* dst = coeffs_out + row * 24u;
    float sum = 0.0f;
    if (lane < 25u) {
        const float* p = partials + lane * 8u;
        sum = (p[0] + p[1]) + (p[2] + p[3]) + (p[4] + p[5]) + (p[6] + p[7]);
    }
    float inv_rms = rsqrtf(sum / static_cast<float>(hidden_size * 4u) + rms_eps);
    inv_rms = __shfl_sync(0xffffffffu, inv_rms, 24);

    __shared__ float s_z[24];
    if (lane < 24u) {
        s_z[lane] = sum * inv_rms;
    }
    __syncwarp(0xffffffffu);
    glm5_mhc_sinkhorn_warp16(dst, s_z, hc_base, hc_scale, hc_eps, sinkhorn_iters, lane);
}

// Fused mHC weights finish + 4-stream collapse + RMSNorm in ONE kernel launch!
// Eliminates `mhc_weights_finish` + `mhc_collapse` + `rmsnorm` (3 launches -> 1 launch, 90x/step!).
// Grid: (rows, 1, 1), Block: 512 threads (16 warps, only 2 float4s/thread for H=4096!).
extern "C" __global__ void smalltide_glm5_mhc_finish_collapse_rmsnorm_f32(
    float* __restrict__ x_norm_out,
    float* __restrict__ coeffs_out,
    const float* __restrict__ streams_in,
    const float* __restrict__ hc_base,
    const float* __restrict__ hc_scale,
    const float* __restrict__ ln_weight,
    uint32_t hidden_size,
    uint32_t rows,
    float rms_eps,
    float hc_eps,
    uint32_t sinkhorn_iters
) {
    uint32_t row = blockIdx.x;
    if (row >= rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t n_warps = blockDim.x >> 5;

    __shared__ float s_z[24];
    __shared__ float s_pre[4];
    __shared__ float s_warp[16];
    __shared__ float s_inv_rms;

    float* dst_c = coeffs_out + row * 24u;
    if (warp_id == 0u) {
        const float* partials = coeffs_out + rows * 24u + row * 25u * 8u;
        float sum = 0.0f;
        if (lane < 25u) {
            const float* p = partials + lane * 8u;
            sum = (p[0] + p[1]) + (p[2] + p[3]) + (p[4] + p[5]) + (p[6] + p[7]);
        }
        float inv_rms_hc = rsqrtf(sum / static_cast<float>(hidden_size * 4u) + rms_eps);
        inv_rms_hc = __shfl_sync(0xffffffffu, inv_rms_hc, 24);
        if (lane < 24u) {
            s_z[lane] = sum * inv_rms_hc;
        }
        __syncwarp(0xffffffffu);
        glm5_mhc_sinkhorn_warp16(dst_c, s_z, hc_base, hc_scale, hc_eps, sinkhorn_iters, lane);
        __syncwarp(0xffffffffu);
        if (lane < 4u) {
            s_pre[lane] = dst_c[lane];
        }
    }
    __syncthreads();

    float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    uint32_t vec_h = hidden_size >> 2;
    size_t row_base = static_cast<size_t>(row) * 4u * vec_h;
    const float4* s0 = reinterpret_cast<const float4*>(streams_in) + row_base;
    const float4* s1 = s0 + vec_h;
    const float4* s2 = s1 + vec_h;
    const float4* s3 = s2 + vec_h;

    // For H=4096 (vec_h=1024) with Block=512, each thread owns exactly 2 float4s in registers!
    float4 c_reg[4];
    float sq = 0.0f;
    if (vec_h <= blockDim.x * 4u) {
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            uint32_t i = tid + k * blockDim.x;
            if (i < vec_h) {
                float4 a0 = __ldg(s0 + i), a1 = __ldg(s1 + i), a2 = __ldg(s2 + i), a3 = __ldg(s3 + i);
                float4 c = make_float4(
                    fmaf(p3, a3.x, fmaf(p2, a2.x, fmaf(p1, a1.x, p0 * a0.x))),
                    fmaf(p3, a3.y, fmaf(p2, a2.y, fmaf(p1, a1.y, p0 * a0.y))),
                    fmaf(p3, a3.z, fmaf(p2, a2.z, fmaf(p1, a1.z, p0 * a0.z))),
                    fmaf(p3, a3.w, fmaf(p2, a2.w, fmaf(p1, a1.w, p0 * a0.w)))
                );
                c_reg[k] = c;
                sq = fmaf(c.x, c.x, fmaf(c.y, c.y, fmaf(c.z, c.z, fmaf(c.w, c.w, sq))));
            }
        }
    } else {
        for (uint32_t i = tid; i < vec_h; i += blockDim.x) {
            float4 a0 = __ldg(s0 + i), a1 = __ldg(s1 + i), a2 = __ldg(s2 + i), a3 = __ldg(s3 + i);
            float4 c = make_float4(
                fmaf(p3, a3.x, fmaf(p2, a2.x, fmaf(p1, a1.x, p0 * a0.x))),
                fmaf(p3, a3.y, fmaf(p2, a2.y, fmaf(p1, a1.y, p0 * a0.y))),
                fmaf(p3, a3.z, fmaf(p2, a2.z, fmaf(p1, a1.z, p0 * a0.z))),
                fmaf(p3, a3.w, fmaf(p2, a2.w, fmaf(p1, a1.w, p0 * a0.w)))
            );
            sq = fmaf(c.x, c.x, fmaf(c.y, c.y, fmaf(c.z, c.z, fmaf(c.w, c.w, sq))));
        }
    }

    sq = wave32_sum(sq);
    if (lane == 0u) s_warp[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0u) {
        float v = (lane < n_warps) ? s_warp[lane] : 0.0f;
        float tot = wave32_sum(v);
        if (lane == 0u) {
            s_inv_rms = rsqrtf(tot / static_cast<float>(hidden_size) + rms_eps);
        }
    }
    __syncthreads();

    float inv = s_inv_rms;
    const float4* lw4 = reinterpret_cast<const float4*>(ln_weight);
    float4* out4 = reinterpret_cast<float4*>(x_norm_out + static_cast<size_t>(row) * hidden_size);
    if (vec_h <= blockDim.x * 4u) {
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            uint32_t i = tid + k * blockDim.x;
            if (i < vec_h) {
                float4 w = __ldg(lw4 + i);
                float4 c = c_reg[k];
                out4[i] = make_float4(c.x * inv * w.x, c.y * inv * w.y, c.z * inv * w.z, c.w * inv * w.w);
            }
        }
    } else {
        for (uint32_t i = tid; i < vec_h; i += blockDim.x) {
            float4 a0 = __ldg(s0 + i), a1 = __ldg(s1 + i), a2 = __ldg(s2 + i), a3 = __ldg(s3 + i);
            float4 c = make_float4(
                fmaf(p3, a3.x, fmaf(p2, a2.x, fmaf(p1, a1.x, p0 * a0.x))),
                fmaf(p3, a3.y, fmaf(p2, a2.y, fmaf(p1, a1.y, p0 * a0.y))),
                fmaf(p3, a3.z, fmaf(p2, a2.z, fmaf(p1, a1.z, p0 * a0.z))),
                fmaf(p3, a3.w, fmaf(p2, a2.w, fmaf(p1, a1.w, p0 * a0.w)))
            );
            float4 w = __ldg(lw4 + i);
            out4[i] = make_float4(c.x * inv * w.x, c.y * inv * w.y, c.z * inv * w.z, c.w * inv * w.w);
        }
    }
}

// Collapses 4 streams using `pre[0..4]` from `coeffs[rows, 24]`:
// `collapsed[r, d] = sum_{i=0..3} pre[r, i] * streams[r, i, d]`.
// Grid: (H / 256, rows, 1), Block: 256.
extern "C" __global__ void smalltide_glm5_mhc_collapse_f32(
    float* __restrict__ collapsed_out,
    const float* __restrict__ streams_in,
    const float* __restrict__ coeffs,
    uint32_t hidden_size,
    uint32_t rows
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = blockIdx.y;
    if (r >= rows || d >= hidden_size) return;
    const float* c = coeffs + static_cast<size_t>(r) * 24u;
    size_t base = static_cast<size_t>(r) * 4u * hidden_size;
    float acc = c[0] * streams_in[base + 0u * hidden_size + d];
    acc = fmaf(c[1], streams_in[base + 1u * hidden_size + d], acc);
    acc = fmaf(c[2], streams_in[base + 2u * hidden_size + d], acc);
    acc = fmaf(c[3], streams_in[base + 3u * hidden_size + d], acc);
    collapsed_out[static_cast<size_t>(r) * hidden_size + d] = acc;
}

// Expands block output back into 4 streams and mixes residual streams via `comb^T` (float4-vectorized!):
// `streams_out[r, j, d] = post[r, j] * block_out[r, d] + sum_{i=0..3} comb[r, i*4 + j] * residual[r, i, d]`.
// Supports in-place (`streams_out == residual`).
// Grid: ((H / 4 + 127) / 128, rows, 1), Block: 128.
extern "C" __global__ void smalltide_glm5_mhc_mix_f32(
    float* __restrict__ streams_out,
    const float* __restrict__ residual_in,
    const float* __restrict__ block_out,
    const float* __restrict__ coeffs,
    uint32_t hidden_size,
    uint32_t rows
) {
    uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = blockIdx.y;
    uint32_t vec_h = hidden_size >> 2;
    if (r >= rows || d4 >= vec_h) return;
    const float* c = coeffs + static_cast<size_t>(r) * 24u;
    const float* post = c + 4u;
    const float* comb = c + 8u;
    size_t base4 = static_cast<size_t>(r) * 4u * vec_h;
    const float4* rin4 = reinterpret_cast<const float4*>(residual_in) + base4;
    float4* sout4 = reinterpret_cast<float4*>(streams_out) + base4;

    float4 s0 = rin4[0u * vec_h + d4];
    float4 s1 = rin4[1u * vec_h + d4];
    float4 s2 = rin4[2u * vec_h + d4];
    float4 s3 = rin4[3u * vec_h + d4];
    float4 b = reinterpret_cast<const float4*>(block_out)[static_cast<size_t>(r) * vec_h + d4];

    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        float pj = post[j];
        float c0 = comb[0u * 4u + j];
        float c1 = comb[1u * 4u + j];
        float c2 = comb[2u * 4u + j];
        float c3 = comb[3u * 4u + j];
        sout4[j * vec_h + d4] = make_float4(
            fmaf(c3, s3.x, fmaf(c2, s2.x, fmaf(c1, s1.x, fmaf(c0, s0.x, pj * b.x)))),
            fmaf(c3, s3.y, fmaf(c2, s2.y, fmaf(c1, s1.y, fmaf(c0, s0.y, pj * b.y)))),
            fmaf(c3, s3.z, fmaf(c2, s2.z, fmaf(c1, s1.z, fmaf(c0, s0.z, pj * b.z)))),
            fmaf(c3, s3.w, fmaf(c2, s2.w, fmaf(c1, s1.w, fmaf(c0, s0.w, pj * b.w))))
        );
    }
}

// Adds `scales[r] * src[r, :]` into `dst[r, :]` in-place (`rows <= 8`, scales passed by value -> ZERO H2D copy!).
// Grid: ((H / 4 + 255) / 256, rows, 1), Block: 256.
extern "C" __global__ void smalltide_glm5_add_scaled_rows_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    uint32_t hidden_size,
    uint32_t rows,
    float s0, float s1, float s2, float s3,
    float s4, float s5, float s6, float s7
) {
    uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = blockIdx.y;
    uint32_t vec_h = hidden_size >> 2;
    if (r >= rows || d4 >= vec_h) return;
    float sc = (r == 0u) ? s0 : (r == 1u) ? s1 : (r == 2u) ? s2 : (r == 3u) ? s3
             : (r == 4u) ? s4 : (r == 5u) ? s5 : (r == 6u) ? s6 : s7;
    size_t idx = static_cast<size_t>(r) * vec_h + d4;
    float4 dv = reinterpret_cast<float4*>(dst)[idx];
    float4 sv = reinterpret_cast<const float4*>(src)[idx];
    reinterpret_cast<float4*>(dst)[idx] = make_float4(
        fmaf(sc, sv.x, dv.x),
        fmaf(sc, sv.y, dv.y),
        fmaf(sc, sv.z, dv.z),
        fmaf(sc, sv.w, dv.w)
    );
}

// =================================================================================================
// 2. KDA Linear Attention Kernels (34 layers)
// =================================================================================================

// Causal depthwise Conv1d (kernel_size=4) + SiLU on `[seq_len, channels]` with in-place state `[3, channels]`.
// `weight` is `[channels, 4]` FP32 (contiguous 4 taps per channel, matching PyTorch `[C, 1, 4]`).
// Supports in-place (`out == in`) ONLY when `seq_len == 1`; for `seq_len > 1`, `out` must be separate from `in`.
// Grid: (channels / 256, 1, 1), Block: 256.
extern "C" __global__ void smalltide_glm5_kda_conv1d_silu_f32(
    float* __restrict__ out,
    float* __restrict__ conv_state, // [3, channels]: oldest -> newest
    const float* __restrict__ in,
    const float* __restrict__ weight, // [channels, 4]
    uint32_t channels,
    uint32_t seq_len
) {
    uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) return;

    float w0 = weight[static_cast<size_t>(ch) * 4u + 0u];
    float w1 = weight[static_cast<size_t>(ch) * 4u + 1u];
    float w2 = weight[static_cast<size_t>(ch) * 4u + 2u];
    float w3 = weight[static_cast<size_t>(ch) * 4u + 3u];

    float h0 = conv_state[0u * channels + ch];
    float h1 = conv_state[1u * channels + ch];
    float h2 = conv_state[2u * channels + ch];

    for (uint32_t t = 0u; t < seq_len; ++t) {
        float x = in[static_cast<size_t>(t) * channels + ch];
        float acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        float silu = acc / (1.0f + expf(-acc));
        out[static_cast<size_t>(t) * channels + ch] = silu;
        h0 = h1;
        h1 = h2;
        h2 = x;
    }

    conv_state[0u * channels + ch] = h0;
    conv_state[1u * channels + ch] = h1;
    conv_state[2u * channels + ch] = h2;
}

// Fused Q/K/V causal depthwise Conv1d (kernel_size=4) + SiLU in ONE 128-bit float4-vectorized launch!
// Grid: ((channels / 4 + 63) / 64, 3, 1) = 96..192 blocks, Block: 64 (`blockIdx.y`: 0=Q, 1=K, 2=V).
extern "C" __global__ void smalltide_glm5_kda_conv1d_qkv_silu_f32(
    float* __restrict__ q_out, float* __restrict__ q_state, const float* __restrict__ q_in, const float* __restrict__ q_w,
    float* __restrict__ k_out, float* __restrict__ k_state, const float* __restrict__ k_in, const float* __restrict__ k_w,
    float* __restrict__ v_out, float* __restrict__ v_state, const float* __restrict__ v_in, const float* __restrict__ v_w,
    uint32_t channels,
    uint32_t seq_len,
    // Where the updated states go; null = in place. A verify pass writes them elsewhere so the
    // committed state survives until the accepted rows are known.
    float* q_state_out, float* k_state_out, float* v_state_out
) {
    uint32_t ch4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t which = blockIdx.y;
    uint32_t vec_c = channels >> 2;
    if (ch4 >= vec_c || which >= 3u) return;
    float* state_dst = (which == 0u) ? q_state_out : ((which == 1u) ? k_state_out : v_state_out);

    float* out = (which == 0u) ? q_out : ((which == 1u) ? k_out : v_out);
    float* conv_state = (which == 0u) ? q_state : ((which == 1u) ? k_state : v_state);
    const float* in = (which == 0u) ? q_in : ((which == 1u) ? k_in : v_in);
    const float* weight = (which == 0u) ? q_w : ((which == 1u) ? k_w : v_w);

    // Weight layout is [channels, 4]: load 4 channels' weights (4 float4s)
    const float4* wp = reinterpret_cast<const float4*>(weight) + static_cast<size_t>(ch4) * 4u;
    float4 wa = __ldg(wp + 0u);
    float4 wb = __ldg(wp + 1u);
    float4 wc = __ldg(wp + 2u);
    float4 wd = __ldg(wp + 3u);

    float4* st4 = reinterpret_cast<float4*>(conv_state);
    const float4* in4 = reinterpret_cast<const float4*>(in);
    float4* out4 = reinterpret_cast<float4*>(out);

    float4 h0 = st4[0u * vec_c + ch4];
    float4 h1 = st4[1u * vec_c + ch4];
    float4 h2 = st4[2u * vec_c + ch4];

    for (uint32_t t = 0u; t < seq_len; ++t) {
        float4 x = __ldg(in4 + static_cast<size_t>(t) * vec_c + ch4);
        float ax = fmaf(wa.w, x.x, fmaf(wa.z, h2.x, fmaf(wa.y, h1.x, wa.x * h0.x)));
        float ay = fmaf(wb.w, x.y, fmaf(wb.z, h2.y, fmaf(wb.y, h1.y, wb.x * h0.y)));
        float az = fmaf(wc.w, x.z, fmaf(wc.z, h2.z, fmaf(wc.y, h1.z, wc.x * h0.z)));
        float aw = fmaf(wd.w, x.w, fmaf(wd.z, h2.w, fmaf(wd.y, h1.w, wd.x * h0.w)));
        out4[static_cast<size_t>(t) * vec_c + ch4] = make_float4(
            ax * glm5_rcp_approx(1.0f + __expf(-ax)),
            ay * glm5_rcp_approx(1.0f + __expf(-ay)),
            az * glm5_rcp_approx(1.0f + __expf(-az)),
            aw * glm5_rcp_approx(1.0f + __expf(-aw))
        );
        h0 = h1;
        h1 = h2;
        h2 = x;
    }

    float4* dst4 = (state_dst != nullptr) ? reinterpret_cast<float4*>(state_dst) : st4;
    dst4[0u * vec_c + ch4] = h0;
    dst4[1u * vec_c + ch4] = h1;
    dst4[2u * vec_c + ch4] = h2;
}

// AutoGraph-friendly fused rollback capture for KDA layer: copies (q, k, v, g, beta) in ONE kernel launch
// instead of 5 cuMemcpyDtoDAsync calls (prevents breaking CUDA AutoGraph batching on every KDA layer!).
// Grid: ((rows * qkv_dim / 4 + 255) / 256, 1, 1), Block: 256.
extern "C" __global__ void smalltide_glm5_kda_capture_f32(
    float* __restrict__ dst_q, const float* __restrict__ src_q,
    float* __restrict__ dst_k, const float* __restrict__ src_k,
    float* __restrict__ dst_v, const float* __restrict__ src_v,
    float* __restrict__ dst_g, const float* __restrict__ src_g,
    float* __restrict__ dst_beta, const float* __restrict__ src_beta,
    uint32_t qkv_vec4_total,
    uint32_t beta_total
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < qkv_vec4_total) {
        reinterpret_cast<float4*>(dst_q)[i] = reinterpret_cast<const float4*>(src_q)[i];
        reinterpret_cast<float4*>(dst_k)[i] = reinterpret_cast<const float4*>(src_k)[i];
        reinterpret_cast<float4*>(dst_v)[i] = reinterpret_cast<const float4*>(src_v)[i];
        reinterpret_cast<float4*>(dst_g)[i] = reinterpret_cast<const float4*>(src_g)[i];
    }
    if (i < beta_total) {
        dst_beta[i] = src_beta[i];
    }
}

// AutoGraph-friendly fused rollback capture for DSA layer: copies (k_idx, g_idx) in ONE kernel launch!
// Grid: ((rows * index_dim / 4 + 127) / 128, 1, 1), Block: 128.
extern "C" __global__ void smalltide_glm5_dsa_capture_f32(
    float* __restrict__ dst_k, const float* __restrict__ src_k,
    float* __restrict__ dst_g, const float* __restrict__ src_g,
    uint32_t vec4_total
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vec4_total) {
        reinterpret_cast<float4*>(dst_k)[i] = reinterpret_cast<const float4*>(src_k)[i];
        reinterpret_cast<float4*>(dst_g)[i] = reinterpret_cast<const float4*>(src_g)[i];
    }
}

// KDA forget gate (128-bit float4 vectorized): `g[t, h, d] = lower_bound * sigmoid(exp(A_log[h]) * (fb_out[t, h, d] + dt_bias[h, d]))`
// (or `-exp(A_log[h]) * softplus(...)` when `lower_bound == 0.0f`).
// Also optionally applies `beta = sigmoid(beta)` in-place when `beta_inout != nullptr`.
// Grid: ((num_heads * head_dim / 4 + 127) / 128, seq_len, 1), Block: 128 (head_dim % 4 == 0).
extern "C" __global__ void smalltide_glm5_kda_forget_gate_f32(
    float* __restrict__ g_out,
    float* __restrict__ beta_inout,
    const float* __restrict__ fb_out,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a_log,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t seq_len,
    float gate_lower_bound
) {
    uint32_t idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t qkv_dim = num_heads * head_dim;
    uint32_t vec_qkv = qkv_dim >> 2;
    if (t >= seq_len || idx4 >= vec_qkv) return;

    uint32_t idx = idx4 << 2;
    uint32_t h = (head_dim == 128u) ? (idx >> 7) : (idx / head_dim);
    float decay_rate = __expf(__ldg(a_log + h));
    size_t off4 = static_cast<size_t>(t) * vec_qkv + idx4;
    float4 fv = __ldg(reinterpret_cast<const float4*>(fb_out) + off4);
    float4 dv = __ldg(reinterpret_cast<const float4*>(dt_bias) + idx4);
    float g0 = fv.x + dv.x;
    float g1 = fv.y + dv.y;
    float g2 = fv.z + dv.z;
    float g3 = fv.w + dv.w;
    float4 res;
    if (gate_lower_bound != 0.0f) {
        res.x = gate_lower_bound * glm5_rcp_approx(1.0f + __expf(-(decay_rate * g0)));
        res.y = gate_lower_bound * glm5_rcp_approx(1.0f + __expf(-(decay_rate * g1)));
        res.z = gate_lower_bound * glm5_rcp_approx(1.0f + __expf(-(decay_rate * g2)));
        res.w = gate_lower_bound * glm5_rcp_approx(1.0f + __expf(-(decay_rate * g3)));
    } else {
        res.x = -decay_rate * ((g0 > 20.0f) ? g0 : __logf(1.0f + __expf(g0)));
        res.y = -decay_rate * ((g1 > 20.0f) ? g1 : __logf(1.0f + __expf(g1)));
        res.z = -decay_rate * ((g2 > 20.0f) ? g2 : __logf(1.0f + __expf(g2)));
        res.w = -decay_rate * ((g3 > 20.0f) ? g3 : __logf(1.0f + __expf(g3)));
    }
    reinterpret_cast<float4*>(g_out)[off4] = res;

    if (beta_inout != nullptr && idx4 < num_heads) {
        float b = beta_inout[static_cast<size_t>(t) * num_heads + idx4];
        beta_inout[static_cast<size_t>(t) * num_heads + idx4] = glm5_rcp_approx(1.0f + __expf(-b));
    }
}

// Register-resident exact FP32 KDA delta recurrence (`head_dim == 128`, works for `seq_len >= 1`).
// State layout: `state[num_heads, 128, 128]` FP32 (`[H, K, V]`).
// Tiled across `V` in 4 tiles of 32 columns -> Grid: `(4, num_heads, 1)` = 256 blocks on 188 SMs!
// Block: 128 threads (4 warps). Thread `k` (`0..127`) owns 32 floats `S[h, k, v0..v0+31]` in registers!
extern "C" __global__ void smalltide_glm5_kda_recurrent_f32(
    float* __restrict__ out,      // [seq_len, num_heads, 128]
    float* __restrict__ state,    // [num_heads, 128, 128]
    const float* __restrict__ q,  // [seq_len, num_heads, 128]
    const float* __restrict__ k,  // [seq_len, num_heads, 128]
    const float* __restrict__ v,  // [seq_len, num_heads, 128]
    const float* __restrict__ g,  // [seq_len, num_heads, 128]
    const float* __restrict__ beta, // [seq_len, num_heads] (post-sigmoid)
    uint32_t num_heads,
    uint32_t seq_len
) {
    uint32_t v_tile = blockIdx.x; // 0..3 -> v0 = v_tile * 32
    uint32_t h = blockIdx.y;
    if (h >= num_heads || v_tile >= 4u) return;

    uint32_t tid = threadIdx.x; // k_idx in 0..127
    uint32_t warp_id = tid >> 5; // 0..3
    uint32_t lane = tid & 31u;
    uint32_t v0 = v_tile * 32u;
    uint32_t qkv_dim = num_heads * 128u;

    // Load S[h, tid, v0..v0+31] into registers ONCE across the entire seq_len!
    float s_reg[32];
    float* s_row_ptr = state + (static_cast<size_t>(h) * 128u + tid) * 128u + v0;
    #pragma unroll
    for (uint32_t j = 0u; j < 32u; ++j) {
        s_reg[j] = s_row_ptr[j];
    }

    __shared__ float sm_q_sq[4];
    __shared__ float sm_k_sq[4];
    __shared__ float sm_red[4][32];
    __shared__ float sm_vec[32];

    const float inv_sqrt_128 = 0.08838834764831845f;

    for (uint32_t t = 0u; t < seq_len; ++t) {
        size_t qkv_base = static_cast<size_t>(t) * qkv_dim + static_cast<size_t>(h) * 128u;
        float qt = q[qkv_base + tid];
        float kt = k[qkv_base + tid];
        float gt_exp = expf(g[qkv_base + tid]);

        // Exact FLA L2 norm on q and k (eps = 1e-6)
        float q2 = wave32_sum(qt * qt);
        float k2 = wave32_sum(kt * kt);
        if (lane == 0u) {
            sm_q_sq[warp_id] = q2;
            sm_k_sq[warp_id] = k2;
        }
        __syncthreads();
        float q_norm = sqrtf(sm_q_sq[0] + sm_q_sq[1] + sm_q_sq[2] + sm_q_sq[3] + 1e-6f);
        float k_norm = sqrtf(sm_k_sq[0] + sm_k_sq[1] + sm_k_sq[2] + sm_k_sq[3] + 1e-6f);
        qt = (qt / q_norm) * inv_sqrt_128;
        kt = kt / k_norm;

        // Decay S[tid, :] *= exp(g[tid]) and accumulate kv_mem[j] = sum_tid S[tid, j] * k[tid]
        #pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) {
            s_reg[j] *= gt_exp;
            float p = wave32_sum(s_reg[j] * kt);
            if (lane == 0u) sm_red[warp_id][j] = p;
        }
        __syncthreads();

        // Compute delta[j] = (v[j] - kv_mem[j]) * beta in warp 0
        if (tid < 32u) {
            float kv_mem = sm_red[0][tid] + sm_red[1][tid] + sm_red[2][tid] + sm_red[3][tid];
            float vt = v[qkv_base + v0 + tid];
            float bt = beta[static_cast<size_t>(t) * num_heads + h];
            sm_vec[tid] = (vt - kv_mem) * bt;
        }
        __syncthreads();

        // Rank-1 update S[tid, j] += kt * delta[j] and compute out[j] = sum_tid S[tid, j] * qt
        #pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) {
            s_reg[j] = fmaf(kt, sm_vec[j], s_reg[j]);
            float o = wave32_sum(s_reg[j] * qt);
            if (lane == 0u) sm_red[warp_id][j] = o;
        }
        __syncthreads();

        if (tid < 32u) {
            out[qkv_base + v0 + tid] = sm_red[0][tid] + sm_red[1][tid] + sm_red[2][tid] + sm_red[3][tid];
        }
        __syncthreads();
    }

    // Write final updated S[h, tid, v0..v0+31] back to global state
    #pragma unroll
    for (uint32_t j = 0u; j < 32u; ++j) {
        s_row_ptr[j] = s_reg[j];
    }
}

// High-occupancy prefill KDA recurrence (`V_TILE = 8`, Grid `(16, num_heads, 1)` = 1,024 blocks on 188 SMs).
// 4x fewer registers/thread (`s_reg[8]`) and 4x higher SM occupancy hide barrier & expf latency across long chunks!
extern "C" __global__ void smalltide_glm5_kda_recurrent_prefill_f32(
    float* __restrict__ out,
    float* __restrict__ state,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    uint32_t num_heads,
    uint32_t seq_len,
    float* state_out // where the updated state goes; null = in place
) {
    uint32_t v_tile = blockIdx.x; // 0..15 -> v0 = v_tile * 8
    uint32_t h = blockIdx.y;
    if (h >= num_heads || v_tile >= 16u) return;

    uint32_t tid = threadIdx.x; // 0..127
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t v0 = v_tile * 8u;
    uint32_t qkv_dim = num_heads * 128u;

    float* s_row_ptr = state + (static_cast<size_t>(h) * 128u + tid) * 128u + v0;
    float4 s0 = *reinterpret_cast<const float4*>(s_row_ptr);
    float4 s1 = *reinterpret_cast<const float4*>(s_row_ptr + 4u);
    float s_reg[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};

    __shared__ float sm_q_sq[4];
    __shared__ float sm_k_sq[4];
    __shared__ float sm_red[4][8];
    __shared__ float sm_vec[8];

    const float inv_sqrt_128 = 0.08838834764831845f;

    for (uint32_t t = 0u; t < seq_len; ++t) {
        size_t qkv_base = static_cast<size_t>(t) * qkv_dim + static_cast<size_t>(h) * 128u;
        float qt = __ldg(q + qkv_base + tid);
        float kt = __ldg(k + qkv_base + tid);
        float gt_exp = __expf(__ldg(g + qkv_base + tid));

        float q2 = wave32_sum(qt * qt);
        float k2 = wave32_sum(kt * kt);
        if (lane == 0u) {
            sm_q_sq[warp_id] = q2;
            sm_k_sq[warp_id] = k2;
        }
        __syncthreads();
        float inv_qn = rsqrtf(sm_q_sq[0] + sm_q_sq[1] + sm_q_sq[2] + sm_q_sq[3] + 1e-6f) * inv_sqrt_128;
        float inv_kn = rsqrtf(sm_k_sq[0] + sm_k_sq[1] + sm_k_sq[2] + sm_k_sq[3] + 1e-6f);
        qt *= inv_qn;
        kt *= inv_kn;

        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            s_reg[j] *= gt_exp;
            float p = wave32_sum(s_reg[j] * kt);
            if (lane == 0u) sm_red[warp_id][j] = p;
        }
        __syncthreads();

        if (tid < 8u) {
            float kv_mem = sm_red[0][tid] + sm_red[1][tid] + sm_red[2][tid] + sm_red[3][tid];
            float vt = __ldg(v + qkv_base + v0 + tid);
            float bt = __ldg(beta + static_cast<size_t>(t) * num_heads + h);
            sm_vec[tid] = (vt - kv_mem) * bt;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            s_reg[j] = fmaf(kt, sm_vec[j], s_reg[j]);
            float o = wave32_sum(s_reg[j] * qt);
            if (lane == 0u) sm_red[warp_id][j] = o;
        }
        __syncthreads();

        if (tid < 8u) {
            out[qkv_base + v0 + tid] = sm_red[0][tid] + sm_red[1][tid] + sm_red[2][tid] + sm_red[3][tid];
        }
    }

    float* s_dst_ptr = (state_out != nullptr)
        ? state_out + (static_cast<size_t>(h) * 128u + tid) * 128u + v0
        : s_row_ptr;
    *reinterpret_cast<float4*>(s_dst_ptr)      = make_float4(s_reg[0], s_reg[1], s_reg[2], s_reg[3]);
    *reinterpret_cast<float4*>(s_dst_ptr + 4u) = make_float4(s_reg[4], s_reg[5], s_reg[6], s_reg[7]);
}

// Zero-barrier warp-independent prefill KDA recurrence (`seq_len > 16`, `head_dim == 128`).
// Each warp owns all 128 K-dims (4 elems/lane via coalesced float4) and 4 V-cols (`s[4][4] = 16` regs):
// ZERO `__syncthreads()` and ZERO shared memory across the entire 1,024-token chunk!
// Grid: (8, num_heads, 1) = 512 blocks x 4 warps = 2,048 warps (~11 warps/SM on 188 SMs), Block: 128.
extern "C" __global__ __launch_bounds__(128, 8) void smalltide_glm5_kda_recurrent_chunk_f32(
    float* __restrict__ out,
    float* __restrict__ state,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    uint32_t num_heads,
    uint32_t seq_len,
    float* state_out
) {
    uint32_t h = blockIdx.y;
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t v0 = blockIdx.x * 16u + warp_id * 4u;
    if (h >= num_heads || v0 >= 128u) return;

    uint32_t k0 = lane * 4u;
    uint32_t qkv_dim = num_heads * 128u;
    size_t head_st_off = static_cast<size_t>(h) * 128u * 128u;

    float s[4][4];
    #pragma unroll
    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        float4 sv = *reinterpret_cast<const float4*>(
            state + head_st_off + static_cast<size_t>(k0 + ki) * 128u + v0
        );
        s[ki][0] = sv.x;
        s[ki][1] = sv.y;
        s[ki][2] = sv.z;
        s[ki][3] = sv.w;
    }

    const float inv_sqrt_128 = 0.08838834764831845f;
    for (uint32_t t = 0u; t < seq_len; ++t) {
        size_t qkv_base = static_cast<size_t>(t) * qkv_dim + static_cast<size_t>(h) * 128u;
        float4 qv = __ldg(reinterpret_cast<const float4*>(q + qkv_base + k0));
        float4 kv = __ldg(reinterpret_cast<const float4*>(k + qkv_base + k0));
        float4 gv = __ldg(reinterpret_cast<const float4*>(g + qkv_base + k0));

        float ge0 = __expf(gv.x);
        float ge1 = __expf(gv.y);
        float ge2 = __expf(gv.z);
        float ge3 = __expf(gv.w);

        float q2 = wave32_sum(fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w))));
        float k2 = wave32_sum(fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w))));
        float inv_qn = rsqrtf(q2 + 1e-6f) * inv_sqrt_128;
        float inv_kn = rsqrtf(k2 + 1e-6f);
        qv.x *= inv_qn; qv.y *= inv_qn; qv.z *= inv_qn; qv.w *= inv_qn;
        kv.x *= inv_kn; kv.y *= inv_kn; kv.z *= inv_kn; kv.w *= inv_kn;

        float4 vv = __ldg(reinterpret_cast<const float4*>(v + qkv_base + v0));
        float bt = __ldg(beta + static_cast<size_t>(t) * num_heads + h);
        float v_arr[4] = {vv.x, vv.y, vv.z, vv.w};
        float o_arr[4];

        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            s[0][j] *= ge0;
            s[1][j] *= ge1;
            s[2][j] *= ge2;
            s[3][j] *= ge3;
            float p = wave32_sum(fmaf(s[0][j], kv.x, fmaf(s[1][j], kv.y, fmaf(s[2][j], kv.z, s[3][j] * kv.w))));
            float dv = (v_arr[j] - p) * bt;
            s[0][j] = fmaf(kv.x, dv, s[0][j]);
            s[1][j] = fmaf(kv.y, dv, s[1][j]);
            s[2][j] = fmaf(kv.z, dv, s[2][j]);
            s[3][j] = fmaf(kv.w, dv, s[3][j]);
            o_arr[j] = wave32_sum(fmaf(s[0][j], qv.x, fmaf(s[1][j], qv.y, fmaf(s[2][j], qv.z, s[3][j] * qv.w))));
        }

        if (lane == 0u) {
            *reinterpret_cast<float4*>(out + qkv_base + v0) = make_float4(o_arr[0], o_arr[1], o_arr[2], o_arr[3]);
        }
    }

    float* st_dst = (state_out != nullptr) ? state_out : state;
    #pragma unroll
    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        *reinterpret_cast<float4*>(
            st_dst + head_st_off + static_cast<size_t>(k0 + ki) * 128u + v0
        ) = make_float4(s[ki][0], s[ki][1], s[ki][2], s[ki][3]);
    }
}

// Per-head FP32 RMSNorm * sigmoid(gate) (`Glm5NextTextRMSNormGated`, `head_dim == 128`).
// Grid: (num_heads, seq_len, 1), Block: 32 threads (4 elems per lane).
extern "C" __global__ void smalltide_glm5_kda_gated_rmsnorm_f32(
    float* __restrict__ out,
    const float* __restrict__ in,
    const float* __restrict__ gate,
    const float* __restrict__ weight, // [128] FP32
    uint32_t num_heads,
    uint32_t seq_len,
    float eps
) {
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t lane = threadIdx.x & 31u;
    if (h >= num_heads || t >= seq_len) return;

    size_t base = (static_cast<size_t>(t) * num_heads + h) * 128u + lane * 4u;
    float4 xv = *reinterpret_cast<const float4*>(in + base);
    float4 gv = *reinterpret_cast<const float4*>(gate + base);
    float4 wv = *reinterpret_cast<const float4*>(weight + lane * 4u);

    float sq = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    float inv_rms = rsqrtf(wave32_sum(sq) * (1.0f / 128.0f) + eps);

    float4 ov;
    ov.x = (xv.x * inv_rms * wv.x) * glm5_rcp_approx(1.0f + __expf(-gv.x));
    ov.y = (xv.y * inv_rms * wv.y) * glm5_rcp_approx(1.0f + __expf(-gv.y));
    ov.z = (xv.z * inv_rms * wv.z) * glm5_rcp_approx(1.0f + __expf(-gv.z));
    ov.w = (xv.w * inv_rms * wv.w) * glm5_rcp_approx(1.0f + __expf(-gv.w));
    *reinterpret_cast<float4*>(out + base) = ov;
}

// =================================================================================================
// 3. DSA / MLA Sparse Attention Kernels (11 layers, NoPE, KPool-4)
// =================================================================================================

// Standard LayerNorm on `[rows, 128]` with `weight[128]` & `bias[128]` (`indexer.k_norm`, `eps = 1e-6`).
// Grid: (rows, 1, 1), Block: 32 threads (4 elems per lane).
extern "C" __global__ void smalltide_glm5_layernorm_128_f32(
    float* __restrict__ out,
    const float* __restrict__ in,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    uint32_t rows,
    float eps
) {
    uint32_t r = blockIdx.x;
    uint32_t lane = threadIdx.x & 31u;
    if (r >= rows) return;

    size_t base = static_cast<size_t>(r) * 128u + lane * 4u;
    float4 xv = *reinterpret_cast<const float4*>(in + base);
    float4 wv = *reinterpret_cast<const float4*>(weight + lane * 4u);
    float4 bv = *reinterpret_cast<const float4*>(bias + lane * 4u);

    float mean = wave32_sum(xv.x + xv.y + xv.z + xv.w) * (1.0f / 128.0f);
    float dx = xv.x - mean, dy = xv.y - mean, dz = xv.z - mean, dw = xv.w - mean;
    float var = wave32_sum(dx * dx + dy * dy + dz * dz + dw * dw) * (1.0f / 128.0f);
    float inv_std = rsqrtf(var + eps);

    float4 ov;
    ov.x = dx * inv_std * wv.x + bv.x;
    ov.y = dy * inv_std * wv.y + bv.y;
    ov.z = dz * inv_std * wv.z + bv.z;
    ov.w = dw * inv_std * wv.w + bv.w;
    *reinterpret_cast<float4*>(out + base) = ov;
}

// Appends `seq_len` tokens starting at `pos_start` into the KPool-4 indexer cache.
// Maintains `tail_k[4, 128]` and `tail_g[4, 128]` (FP32) and whenever a 4-token pool finishes,
// writes the compressed `pool_keys_f16[p, 128]` (exact FP16) via softmax(gate + ape, dim=4).
// Grid: (1, 1, 1), Block: 128 threads (one thread per head_dim element `0..127`).
extern "C" __global__ void smalltide_glm5_dsa_kpool_append_f32(
    uint16_t* __restrict__ pool_keys_f16, // [max_pools, 128]
    float* __restrict__ tail_k,           // [4, 128]
    float* __restrict__ tail_g,           // [4, 128]
    const float* __restrict__ k_in,       // [seq_len, 128]
    const float* __restrict__ g_in,       // [seq_len, 128]
    const float* __restrict__ ape,        // [4, 128]
    uint32_t pos_start,
    uint32_t seq_len,
    float* tail_k_out,                    // where the updated tails go; null = in place
    float* tail_g_out
) {
    uint32_t d = threadIdx.x;
    if (d >= 128u) return;
    float* tk_dst = (tail_k_out != nullptr) ? tail_k_out : tail_k;
    float* tg_dst = (tail_g_out != nullptr) ? tail_g_out : tail_g;

    float ape0 = ape[0u * 128u + d];
    float ape1 = ape[1u * 128u + d];
    float ape2 = ape[2u * 128u + d];
    float ape3 = ape[3u * 128u + d];

    float tk[4];
    float tg[4];
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        tk[i] = tail_k[i * 128u + d];
        tg[i] = tail_g[i * 128u + d];
    }

    for (uint32_t t = 0u; t < seq_len; ++t) {
        uint32_t pos = pos_start + t;
        uint32_t slot = pos & 3u;
        tk[slot] = k_in[static_cast<size_t>(t) * 128u + d];
        tg[slot] = g_in[static_cast<size_t>(t) * 128u + d];
        if (slot == 3u) {
            float l0 = tg[0] + ape0;
            float l1 = tg[1] + ape1;
            float l2 = tg[2] + ape2;
            float l3 = tg[3] + ape3;
            float m = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
            float e0 = expf(l0 - m);
            float e1 = expf(l1 - m);
            float e2 = expf(l2 - m);
            float e3 = expf(l3 - m);
            float inv = 1.0f / (e0 + e1 + e2 + e3);
            float pk = (e0 * tk[0] + e1 * tk[1] + e2 * tk[2] + e3 * tk[3]) * inv;
            uint32_t p = pos >> 2;
            pool_keys_f16[static_cast<size_t>(p) * 128u + d] = __half_as_ushort(__float2half_rn(pk));
        }
    }

    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        tk_dst[i * 128u + d] = tk[i];
        tg_dst[i * 128u + d] = tg[i];
    }
}

// Appends normalized latent KV `[seq_len, 512]` starting at `pos_start` into either FP8 E4M3FN
// (with per-token FP32 scale `absmax / 448.0f`, `is_fp8 != 0`) or exact FP16 (`is_fp8 == 0`).
// Grid: (seq_len, 1, 1), Block: 256 threads (2 elems/thread).
extern "C" __global__ void smalltide_glm5_dsa_kv_append_f32(
    uint8_t* __restrict__ kv_cache, // [max_ctx, 512] u8 (fp8) or [max_ctx, 512] u16 (fp16)
    float* __restrict__ kv_scales,  // [max_ctx] FP32 (used when is_fp8 != 0)
    const float* __restrict__ k_pass, // [seq_len, 512] FP32
    uint32_t pos_start,
    uint32_t seq_len,
    uint32_t is_fp8
) {
    uint32_t t = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (t >= seq_len || tid >= 256u) return;

    uint32_t pos = pos_start + t;
    const float* src = k_pass + static_cast<size_t>(t) * 512u;
    float v0 = src[tid];
    float v1 = src[tid + 256u];

    if (is_fp8 == 0u) {
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(kv_cache) + static_cast<size_t>(pos) * 512u;
        dst16[tid] = __half_as_ushort(__float2half_rn(v0));
        dst16[tid + 256u] = __half_as_ushort(__float2half_rn(v1));
        return;
    }

    __shared__ float s_wmax[8];
    float m = wave32_max(fmaxf(fabsf(v0), fabsf(v1)));
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    if (lane == 0u) s_wmax[warp_id] = m;
    __syncthreads();
    if (tid == 0u) {
        float amax = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) amax = fmaxf(amax, s_wmax[w]);
        float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
        s_wmax[0] = sc;
        kv_scales[pos] = sc;
    }
    __syncthreads();
    float inv_sc = 1.0f / s_wmax[0];
    uint8_t* dst8 = kv_cache + static_cast<size_t>(pos) * 512u;
    dst8[tid] = encode_fp8_e4m3fn(v0 * inv_sc);
    dst8[tid + 256u] = encode_fp8_e4m3fn(v1 * inv_sc);
}

// Scores all visible KPool-4 pools for each query `t in 0..seq_len`:
// `pool_scores[t, p] = sum_{h=0..31} (w_idx[t, h] * 32^-0.5) * relu(dot(q_idx[t, h], pool_keys[p]) * 128^-0.5)`.
// Grid: (max_pools.div_ceil(4), seq_len, 1), Block: 128 threads (4 warps, 1 warp per pool).
extern "C" __global__ void smalltide_glm5_dsa_index_scores_f32(
    float* __restrict__ pool_scores,      // [seq_len, max_pools]
    const float* __restrict__ q_idx,      // [seq_len, 32, 128]
    const float* __restrict__ w_idx,      // [seq_len, 32]
    const uint16_t* __restrict__ pool_keys_f16, // [max_pools, 128]
    uint32_t pos_start,
    uint32_t seq_len,
    uint32_t max_pools
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t p = blockIdx.x * 4u + warp_id;
    uint32_t t = blockIdx.y;
    if (t >= seq_len || p >= max_pools) return;

    uint32_t q_pos = pos_start + t;
    uint32_t vis_pools = (q_pos + 1u) >> 2; // complete pools with pool_end <= q_pos
    if (p >= vis_pools) {
        if (lane == 0u) pool_scores[static_cast<size_t>(t) * max_pools + p] = -3.4028234e38f;
        return;
    }

    // Load pool key [128] (4 floats/lane) into registers!
    const uint16_t* pk_ptr = pool_keys_f16 + static_cast<size_t>(p) * 128u + lane * 4u;
    float k0 = __half2float(__ushort_as_half(pk_ptr[0]));
    float k1 = __half2float(__ushort_as_half(pk_ptr[1]));
    float k2 = __half2float(__ushort_as_half(pk_ptr[2]));
    float k3 = __half2float(__ushort_as_half(pk_ptr[3]));

    const float* q_base = q_idx + static_cast<size_t>(t) * (32u * 128u);
    const float* w_base = w_idx + static_cast<size_t>(t) * 32u;
    const float q_scale = 0.08838834764831845f; // 128^-0.5
    const float w_scale = 0.1767766952966369f;  // 32^-0.5

    float total = 0.0f;
    for (uint32_t h = 0u; h < 32u; ++h) {
        float4 qv = *reinterpret_cast<const float4*>(q_base + h * 128u + lane * 4u);
        float dot = wave32_sum(qv.x * k0 + qv.y * k1 + qv.z * k2 + qv.w * k3) * q_scale;
        if (dot > 0.0f) {
            total = fmaf(w_base[h] * w_scale, dot, total);
        }
    }
    if (lane == 0u) {
        pool_scores[static_cast<size_t>(t) * max_pools + p] = total;
    }
}

// Selects top `select_k = min(index_topk / 4, vis_pools)` pools per query `t`, expands each pool `p`
// to tokens `[4p, 4p+1, 4p+2, 4p+3]`, and appends the incomplete tail `[4*vis_pools .. q_pos]`.
// Fast path: if `vis_pools <= index_topk / 4`, simply emits all `[0 .. q_pos]` directly!
// Grid: (seq_len, 1, 1), Block: 256 threads.
extern "C" __global__ void smalltide_glm5_dsa_select_topk_tokens_i32(
    int32_t* __restrict__ topk_tokens,  // [seq_len, out_stride] (out_stride >= index_topk + 3)
    uint32_t* __restrict__ topk_counts, // [seq_len]
    const float* __restrict__ pool_scores, // [seq_len, max_pools]
    uint32_t pos_start,
    uint32_t seq_len,
    uint32_t max_pools,
    uint32_t index_topk,
    uint32_t out_stride
) {
    uint32_t t = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (t >= seq_len) return;

    uint32_t q_pos = pos_start + t;
    uint32_t visible = q_pos + 1u;
    uint32_t vis_pools = visible >> 2;
    uint32_t max_select_pools = index_topk >> 2; // 512
    int32_t* dst = topk_tokens + static_cast<size_t>(t) * out_stride;

    // Fast path when all visible pools fit within topk budget (e.g. context <= 2051 tokens!)
    if (vis_pools <= max_select_pools) {
        for (uint32_t i = tid; i < visible; i += blockDim.x) {
            dst[i] = static_cast<int32_t>(i);
        }
        if (tid == 0u) topk_counts[t] = visible;
        return;
    }

    // Parallel threshold-based top-512 selection over `vis_pools` (up to 81,920 pools at 327K!):
    // Step 1: 32-step binary search on IEEE float score threshold to find exact 512th largest value!
    const float* sc = pool_scores + static_cast<size_t>(t) * max_pools;
    __shared__ float s_min[8];
    __shared__ float s_max[8];
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_write;
    __shared__ float s_lo;
    __shared__ float s_hi;

    float lmin = 3.4e38f;
    float lmax = -3.4e38f;
    for (uint32_t p = tid; p < vis_pools; p += 256u) {
        float v = sc[p];
        if (v < lmin) lmin = v;
        if (v > lmax) lmax = v;
    }
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    // warp min/max
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        lmin = fminf(lmin, __shfl_xor_sync(0xffffffffu, lmin, off));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
    }
    if (lane == 0u) {
        s_min[warp_id] = lmin;
        s_max[warp_id] = lmax;
    }
    __syncthreads();
    if (tid == 0u) {
        float gmin = s_min[0], gmax = s_max[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            gmin = fminf(gmin, s_min[w]);
            gmax = fmaxf(gmax, s_max[w]);
        }
        s_lo = gmin;
        s_hi = gmax;
    }
    __syncthreads();

    // 26 iterations of binary search narrow threshold to < 1e-7 relative precision
    for (uint32_t it = 0u; it < 26u; ++it) {
        float mid = 0.5f * (s_lo + s_hi);
        if (tid == 0u) s_cnt = 0u;
        __syncthreads();
        uint32_t c = 0u;
        for (uint32_t p = tid; p < vis_pools; p += 256u) {
            if (sc[p] > mid) c += 1u;
        }
        c = static_cast<uint32_t>(wave32_sum(static_cast<float>(c)));
        if (lane == 0u) atomicAdd(&s_cnt, c);
        __syncthreads();
        if (tid == 0u) {
            if (s_cnt >= max_select_pools) s_lo = mid;
            else s_hi = mid;
        }
        __syncthreads();
    }

    float thresh = s_hi;
    if (tid == 0u) s_write = 0u;
    __syncthreads();

    // Pass 1: emit strictly greater than thresh
    for (uint32_t p = tid; p < vis_pools; p += 256u) {
        if (sc[p] > thresh) {
            uint32_t idx = atomicAdd(&s_write, 1u);
            if (idx < max_select_pools) {
                uint32_t base = idx * 4u;
                int32_t tok0 = static_cast<int32_t>(p * 4u);
                dst[base + 0u] = tok0 + 0;
                dst[base + 1u] = tok0 + 1;
                dst[base + 2u] = tok0 + 2;
                dst[base + 3u] = tok0 + 3;
            }
        }
    }
    __syncthreads();

    // Pass 2: fill any remaining ties at >= s_lo
    if (s_write < max_select_pools) {
        float tie_lo = s_lo;
        for (uint32_t p = tid; p < vis_pools; p += 256u) {
            float v = sc[p];
            if (v <= thresh && v >= tie_lo) {
                uint32_t idx = atomicAdd(&s_write, 1u);
                if (idx < max_select_pools) {
                    uint32_t base = idx * 4u;
                    int32_t tok0 = static_cast<int32_t>(p * 4u);
                    dst[base + 0u] = tok0 + 0;
                    dst[base + 1u] = tok0 + 1;
                    dst[base + 2u] = tok0 + 2;
                    dst[base + 3u] = tok0 + 3;
                }
            }
        }
    }
    __syncthreads();

    // Append visible incomplete tail tokens `[4*vis_pools .. q_pos]`
    if (tid == 0u) {
        uint32_t n_pools = (s_write < max_select_pools) ? s_write : max_select_pools;
        uint32_t n_toks = n_pools * 4u;
        uint32_t tail_start = vis_pools * 4u;
        uint32_t tail_len = visible - tail_start;
        for (uint32_t i = 0u; i < tail_len; ++i) {
            dst[n_toks + i] = static_cast<int32_t>(tail_start + i);
        }
        topk_counts[t] = n_toks + tail_len;
    }
}

// MLA Weight Absorption (Q):
// `kv_b_proj` has shape `[64 * 512, 512]` (each head `h` has `W_K[256, 512]` then `W_V[256, 512]`).
// Computes `q_abs[t, h, l] = sum_{d=0..255} q_nope[t, h, d] * W_K[h, d, l]` (`l in 0..511`).
// Grid: (4, num_heads, seq_len) = 256 blocks saturating all 188 SMs! Block: 128 threads (`l = blockIdx.x*128 + tid`).
extern "C" __global__ void smalltide_glm5_mla_absorb_q_f32(
    float* __restrict__ q_abs,        // [seq_len, 64, 512]
    const float* __restrict__ q_nope, // [seq_len, 64, 256]
    const uint8_t* __restrict__ kv_b_weight, // [64*512, 512] bf16 or fp8
    const float* __restrict__ kv_b_scales,   // [64*512] fp32 (if is_fp8 != 0)
    uint32_t num_heads,
    uint32_t seq_len,
    uint32_t is_fp8
) {
    uint32_t tile = blockIdx.x; // 0..3 -> 128 latent cols each
    uint32_t h = blockIdx.y;
    uint32_t t = blockIdx.z;
    uint32_t tid = threadIdx.x; // 0..127
    if (tile >= 4u || h >= num_heads || t >= seq_len) return;
    uint32_t l = tile * 128u + tid;

    __shared__ float s_q[256];
    const float* q_src = q_nope + (static_cast<size_t>(t) * num_heads + h) * 256u;
    s_q[tid] = q_src[tid];
    s_q[tid + 128u] = q_src[tid + 128u];
    __syncthreads();

    float acc = 0.0f;
    size_t head_row_base = static_cast<size_t>(h) * 512u; // first 256 rows are W_K!

    if (is_fp8 == 0u) {
        const uint16_t* w16 = reinterpret_cast<const uint16_t*>(kv_b_weight) + head_row_base * 512u + l;
        #pragma unroll 4
        for (uint32_t d = 0u; d < 256u; ++d) {
            float w = __uint_as_float(static_cast<uint32_t>(w16[static_cast<size_t>(d) * 512u]) << 16);
            acc = fmaf(s_q[d], w, acc);
        }
    } else {
        const uint8_t* w8 = kv_b_weight + head_row_base * 512u + l;
        const float* sc = kv_b_scales + head_row_base;
        #pragma unroll 4
        for (uint32_t d = 0u; d < 256u; ++d) {
            float qd = s_q[d] * sc[d];
            acc = fmaf(qd, decode_fp8_e4m3fn(w8[static_cast<size_t>(d) * 512u]), acc);
        }
    }

    q_abs[(static_cast<size_t>(t) * num_heads + h) * 512u + l] = acc;
}

// Sparse MLA Latent Attention (NoPE, absorbed Q, FP8 or FP16 KV cache):
// Attends over `topk_tokens[t, 0..topk_counts[t]]` latent KV entries `c[512]` with online softmax.
// Grid: (num_heads, seq_len, 1), Block: 256 threads (each thread holds 2 of 512 dims of q_abs & o_lat!).
extern "C" __global__ void smalltide_glm5_mla_sparse_attn_f32(
    float* __restrict__ o_latent,         // [seq_len, 64, 512]
    const float* __restrict__ q_abs,      // [seq_len, 64, 512]
    const uint8_t* __restrict__ kv_cache, // [max_ctx, 512] fp8 or fp16
    const float* __restrict__ kv_scales,  // [max_ctx] fp32 (if is_fp8 != 0)
    const int32_t* __restrict__ topk_tokens, // [seq_len, out_stride]
    const uint32_t* __restrict__ topk_counts, // [seq_len]
    uint32_t num_heads,
    uint32_t seq_len,
    uint32_t out_stride,
    uint32_t is_fp8,
    float attn_scale // 256^-0.5 = 0.0625f
) {
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t tid = threadIdx.x; // 0..255
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    if (h >= num_heads || t >= seq_len) return;

    const float* q_ptr = q_abs + (static_cast<size_t>(t) * num_heads + h) * 512u;
    float q0 = q_ptr[tid] * attn_scale;
    float q1 = q_ptr[tid + 256u] * attn_scale;

    float o0 = 0.0f;
    float o1 = 0.0f;
    float running_max = -3.4028234e38f;
    float running_sum = 0.0f;

    uint32_t count = topk_counts[t];
    const int32_t* toks = topk_tokens + static_cast<size_t>(t) * out_stride;

    __shared__ float s_dot[8];

    for (uint32_t i = 0u; i < count; ++i) {
        int32_t tok = toks[i];
        if (tok < 0) continue;

        float c0, c1;
        if (is_fp8 == 0u) {
            const uint16_t* c16 = reinterpret_cast<const uint16_t*>(kv_cache) + static_cast<size_t>(tok) * 512u;
            c0 = __half2float(__ushort_as_half(c16[tid]));
            c1 = __half2float(__ushort_as_half(c16[tid + 256u]));
        } else {
            const uint8_t* c8 = kv_cache + static_cast<size_t>(tok) * 512u;
            float sc = kv_scales[tok];
            c0 = decode_fp8_e4m3fn(c8[tid]) * sc;
            c1 = decode_fp8_e4m3fn(c8[tid + 256u]) * sc;
        }

        float p = wave32_sum(q0 * c0 + q1 * c1);
        if (lane == 0u) s_dot[warp_id] = p;
        __syncthreads();
        float score = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]
                    + s_dot[4] + s_dot[5] + s_dot[6] + s_dot[7];

        float new_max = fmaxf(running_max, score);
        float alpha = expf(running_max - new_max);
        float beta = expf(score - new_max);
        o0 = fmaf(o0, alpha, beta * c0);
        o1 = fmaf(o1, alpha, beta * c1);
        running_sum = fmaf(running_sum, alpha, beta);
        running_max = new_max;
        __syncthreads();
    }

    float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    float* dst = o_latent + (static_cast<size_t>(t) * num_heads + h) * 512u;
    dst[tid] = o0 * inv_sum;
    dst[tid + 256u] = o1 * inv_sum;
}

// Tensor-Core (WMMA mma.sync) Flash Sparse MLA Latent Attention for Prefill (`seq_len > 8`):
// Processes 16 query heads together in one block so each latent KV vector `c[tok, 512]` is loaded
// ONCE per 16 heads (16x less KV traffic!) and BOTH `Q @ K^T` and `P @ V` execute on FP16 Tensor Cores!
// Grid: (num_heads / 16, seq_len, 1), Block: 128 threads (4 warps; warp w owns latent dims w*128..+127).
extern "C" __global__ void smalltide_glm5_mla_sparse_attn_wmma_f32(
    float* __restrict__ o_latent,          // [seq_len, num_heads, 512]
    const float* __restrict__ q_abs,       // [seq_len, num_heads, 512]
    const uint8_t* __restrict__ kv_cache,  // [max_ctx, 512] fp8 or fp16
    const float* __restrict__ kv_scales,   // [max_ctx] fp32 (if is_fp8 != 0)
    const int32_t* __restrict__ topk_tokens, // [seq_len, out_stride]
    const uint32_t* __restrict__ topk_counts, // [seq_len]
    uint32_t num_heads,
    uint32_t seq_len,
    uint32_t out_stride,
    uint32_t is_fp8,
    float attn_scale
) {
    uint32_t h_base = blockIdx.x * 16u;
    uint32_t t = blockIdx.y;
    if (h_base + 16u > num_heads || t >= seq_len) return;

    uint32_t tid = threadIdx.x; // 0..127
    uint32_t warp_id = tid >> 5; // 0..3
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2;      // 0..7
    uint32_t t_grp = lane & 3u;  // 0..3
    uint32_t d_base = warp_id * 128u;

    __shared__ uint16_t s_q[16][512];
    __shared__ uint16_t s_kv[16][520]; // +8 padding avoids shared-memory bank conflicts on column reads
    __shared__ float s_part[4][16][16];
    __shared__ uint16_t s_p[16][16];
    __shared__ float s_rmax[16];
    __shared__ float s_rsum[16];
    __shared__ float s_alpha[16];

    // Prologue: load Q_abs[t, h_base..+16, 0..512] * attn_scale -> FP16 in s_q
    {
        uint32_t row_q = tid >> 3;         // 0..15 (8 threads per head)
        uint32_t col0 = (tid & 7u) * 64u;  // 64 floats per thread
        const float4* q4 = reinterpret_cast<const float4*>(
            q_abs + (static_cast<size_t>(t) * num_heads + (h_base + row_q)) * 512u + col0
        );
        uint2* sq2 = reinterpret_cast<uint2*>(&s_q[row_q][col0]);
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            float4 v = q4[i];
            float x0 = fminf(fmaxf(v.x * attn_scale, -65504.0f), 65504.0f);
            float x1 = fminf(fmaxf(v.y * attn_scale, -65504.0f), 65504.0f);
            float x2 = fminf(fmaxf(v.z * attn_scale, -65504.0f), 65504.0f);
            float x3 = fminf(fmaxf(v.w * attn_scale, -65504.0f), 65504.0f);
            __half2 h01 = __floats2half2_rn(x0, x1);
            __half2 h23 = __floats2half2_rn(x2, x3);
            sq2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        }
    }
    if (tid < 16u) {
        s_rmax[tid] = -3.4028234e38f;
        s_rsum[tid] = 0.0f;
    }

    MmaTile16x16 o_acc[8];
    #pragma unroll
    for (uint32_t nt = 0u; nt < 8u; ++nt) {
        o_acc[nt] = mma_zero();
    }

    uint32_t count = topk_counts[t];
    const int32_t* toks = topk_tokens + static_cast<size_t>(t) * out_stride;
    __syncthreads();

    uint32_t kv_row = tid >> 3;        // 0..15
    uint32_t kv_col0 = (tid & 7u) * 64u;
    uint32_t k_off_lo = t_grp << 1;
    uint32_t k_off_hi = k_off_lo + 8u;
    uint32_t sc_c0 = t_grp << 1;
    uint32_t sc_c1 = sc_c0 + 1u;
    uint32_t sc_c2 = sc_c0 + 8u;
    uint32_t sc_c3 = sc_c2 + 1u;

    for (uint32_t i0 = 0u; i0 < count; i0 += 16u) {
        // 1. Load 16 KV tokens -> FP16 in s_kv[16][512]
        int32_t tok = (i0 + kv_row < count) ? toks[i0 + kv_row] : -1;
        uint4* dst4 = reinterpret_cast<uint4*>(&s_kv[kv_row][kv_col0]);
        if (tok < 0) {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) dst4[i] = z;
        } else if (is_fp8 == 0u) {
            const uint4* src4 = reinterpret_cast<const uint4*>(
                reinterpret_cast<const uint16_t*>(kv_cache) + static_cast<size_t>(tok) * 512u + kv_col0
            );
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) dst4[i] = src4[i];
        } else {
            float sc = kv_scales[tok];
            const uint4* src4 = reinterpret_cast<const uint4*>(
                kv_cache + static_cast<size_t>(tok) * 512u + kv_col0
            );
            uint2* dst2 = reinterpret_cast<uint2*>(&s_kv[kv_row][kv_col0]);
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                uint4 w = src4[i];
                uint32_t ww[4] = {w.x, w.y, w.z, w.w};
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    float4 d = decode_fp8x4(ww[j]);
                    __half2 h01 = __floats2half2_rn(
                        fminf(fmaxf(d.x * sc, -65504.0f), 65504.0f),
                        fminf(fmaxf(d.y * sc, -65504.0f), 65504.0f)
                    );
                    __half2 h23 = __floats2half2_rn(
                        fminf(fmaxf(d.z * sc, -65504.0f), 65504.0f),
                        fminf(fmaxf(d.w * sc, -65504.0f), 65504.0f)
                    );
                    dst2[i * 4u + j] = make_uint2(
                        *reinterpret_cast<const uint32_t*>(&h01),
                        *reinterpret_cast<const uint32_t*>(&h23)
                    );
                }
            }
        }
        __syncthreads();

        // 2. Score GEMM: warp_id computes partial [16 heads x 16 KV] over dims d_base..+128
        MmaTile16x16 s_tile = mma_zero();
        #pragma unroll
        for (uint32_t dk = 0u; dk < 128u; dk += 16u) {
            uint32_t kl = d_base + dk + k_off_lo;
            uint32_t kh = d_base + dk + k_off_hi;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[g][kl]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8u][kl]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[g][kh]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8u][kh]);
            uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&s_kv[g][kl]);
            uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&s_kv[g][kh]);
            uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&s_kv[g + 8u][kl]);
            uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&s_kv[g + 8u][kh]);
            st_mma_16x16x16_f16(s_tile, a0, a1, a2, a3, b0_lo, b1_lo, b0_hi, b1_hi);
        }
        s_part[warp_id][g][sc_c0] = s_tile.v[0];
        s_part[warp_id][g][sc_c1] = s_tile.v[1];
        s_part[warp_id][g][sc_c2] = s_tile.v[4];
        s_part[warp_id][g][sc_c3] = s_tile.v[5];
        s_part[warp_id][g + 8u][sc_c0] = s_tile.v[2];
        s_part[warp_id][g + 8u][sc_c1] = s_tile.v[3];
        s_part[warp_id][g + 8u][sc_c2] = s_tile.v[6];
        s_part[warp_id][g + 8u][sc_c3] = s_tile.v[7];
        __syncthreads();

        // 3. Online softmax over the 16 KV tokens for each of the 16 heads (threads 0..15)
        if (tid < 16u) {
            float sc_row[16];
            float tile_max = -3.4028234e38f;
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                int32_t tj = (i0 + j < count) ? toks[i0 + j] : -1;
                if (tj >= 0) {
                    float s = s_part[0][tid][j] + s_part[1][tid][j] + s_part[2][tid][j] + s_part[3][tid][j];
                    sc_row[j] = s;
                    if (s > tile_max) tile_max = s;
                } else {
                    sc_row[j] = -3.4028234e38f;
                }
            }
            float old_max = s_rmax[tid];
            float new_max = fmaxf(old_max, tile_max);
            float alpha = (old_max > -1e37f) ? expf(old_max - new_max) : 0.0f;
            float rsum = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                float p = (sc_row[j] > -1e37f) ? expf(sc_row[j] - new_max) : 0.0f;
                rsum += p;
                s_p[tid][j] = __half_as_ushort(__float2half_rn(p));
            }
            s_rmax[tid] = new_max;
            s_rsum[tid] = fmaf(s_rsum[tid], alpha, rsum);
            s_alpha[tid] = alpha;
        }
        __syncthreads();

        // 4. Value GEMM: rescale O_acc by alpha + accumulate P[16, 16] @ V[16, d_base..+128]
        float al_a = s_alpha[g];
        float al_b = s_alpha[g + 8u];
        uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][k_off_lo]);
        uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][k_off_lo]);
        uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][k_off_hi]);
        uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][k_off_hi]);
        #pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            o_acc[nt].v[0] *= al_a;
            o_acc[nt].v[1] *= al_a;
            o_acc[nt].v[4] *= al_a;
            o_acc[nt].v[5] *= al_a;
            o_acc[nt].v[2] *= al_b;
            o_acc[nt].v[3] *= al_b;
            o_acc[nt].v[6] *= al_b;
            o_acc[nt].v[7] *= al_b;

            uint32_t col_lo = d_base + (nt << 4) + g;
            uint32_t col_hi = col_lo + 8u;
            uint32_t b0_lo = static_cast<uint32_t>(s_kv[k_off_lo][col_lo])
                           | (static_cast<uint32_t>(s_kv[k_off_lo + 1u][col_lo]) << 16);
            uint32_t b1_lo = static_cast<uint32_t>(s_kv[k_off_hi][col_lo])
                           | (static_cast<uint32_t>(s_kv[k_off_hi + 1u][col_lo]) << 16);
            uint32_t b0_hi = static_cast<uint32_t>(s_kv[k_off_lo][col_hi])
                           | (static_cast<uint32_t>(s_kv[k_off_lo + 1u][col_hi]) << 16);
            uint32_t b1_hi = static_cast<uint32_t>(s_kv[k_off_hi][col_hi])
                           | (static_cast<uint32_t>(s_kv[k_off_hi + 1u][col_hi]) << 16);
            st_mma_16x16x16_f16(o_acc[nt], pa0, pa1, pa2, pa3, b0_lo, b1_lo, b0_hi, b1_hi);
        }
        __syncthreads();
    }

    // Epilogue: normalize O_acc by 1 / running_sum and write to o_latent
    float inv_a = (s_rsum[g] > 0.0f) ? (1.0f / s_rsum[g]) : 0.0f;
    float inv_b = (s_rsum[g + 8u] > 0.0f) ? (1.0f / s_rsum[g + 8u]) : 0.0f;
    float* dst_a = o_latent + (static_cast<size_t>(t) * num_heads + (h_base + g)) * 512u + d_base;
    float* dst_b = o_latent + (static_cast<size_t>(t) * num_heads + (h_base + g + 8u)) * 512u + d_base;
    #pragma unroll
    for (uint32_t nt = 0u; nt < 8u; ++nt) {
        uint32_t off = nt << 4;
        dst_a[off + sc_c0] = o_acc[nt].v[0] * inv_a;
        dst_a[off + sc_c1] = o_acc[nt].v[1] * inv_a;
        dst_a[off + sc_c2] = o_acc[nt].v[4] * inv_a;
        dst_a[off + sc_c3] = o_acc[nt].v[5] * inv_a;
        dst_b[off + sc_c0] = o_acc[nt].v[2] * inv_b;
        dst_b[off + sc_c1] = o_acc[nt].v[3] * inv_b;
        dst_b[off + sc_c2] = o_acc[nt].v[6] * inv_b;
        dst_b[off + sc_c3] = o_acc[nt].v[7] * inv_b;
    }
}

// Split-K Tensor-Core (WMMA mma.sync) Flash-Decoding Sparse MLA Attention for Decode & Spec Verify!
// Splits `count` KV tokens across `num_splits` blocks (`Grid = (num_heads/16, seq_len, num_splits)`)
// so even `seq_len = 1..8` launches 128..256 blocks saturating all 188 Blackwell SMs!
extern "C" __global__ void smalltide_glm5_mla_sparse_attn_wmma_splitk_f32(
    float* __restrict__ o_part,             // [seq_len, num_splits, num_heads, 512]
    float* __restrict__ lse_part,           // [seq_len, num_splits, num_heads, 2] (rmax, rsum)
    const float* __restrict__ q_abs,        // [seq_len, num_heads, 512]
    const uint8_t* __restrict__ kv_cache,   // [max_ctx, 512] fp8 or fp16
    const float* __restrict__ kv_scales,    // [max_ctx] fp32 (if is_fp8 != 0)
    const int32_t* __restrict__ topk_tokens,  // [seq_len, out_stride]
    const uint32_t* __restrict__ topk_counts, // [seq_len]
    uint32_t num_heads,
    uint32_t seq_len,
    uint32_t num_splits,
    uint32_t out_stride,
    uint32_t is_fp8,
    float attn_scale
) {
    uint32_t h_base = blockIdx.x * 16u;
    uint32_t t = blockIdx.y;
    uint32_t sp = blockIdx.z;
    if (h_base + 16u > num_heads || t >= seq_len || sp >= num_splits) return;

    uint32_t tid = threadIdx.x;
    uint32_t count = topk_counts[t];
    uint32_t n_tiles_kv = (count + 15u) >> 4;
    uint32_t tiles_per_sp = (n_tiles_kv + num_splits - 1u) / num_splits;
    uint32_t tile_start = sp * tiles_per_sp;
    uint32_t tile_end = tile_start + tiles_per_sp;
    if (tile_end > n_tiles_kv) tile_end = n_tiles_kv;

    size_t lse_base = ((static_cast<size_t>(t) * num_splits + sp) * num_heads + h_base) * 2u;
    if (tile_start >= tile_end) {
        if (tid < 16u) {
            lse_part[lse_base + tid * 2u + 0u] = -3.4028234e38f;
            lse_part[lse_base + tid * 2u + 1u] = 0.0f;
        }
        return;
    }

    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2;
    uint32_t t_grp = lane & 3u;
    uint32_t d_base = warp_id * 128u;

    __shared__ uint16_t s_q[16][512];
    __shared__ uint16_t s_kv[16][520];
    __shared__ float s_part[4][16][16];
    __shared__ uint16_t s_p[16][16];
    __shared__ float s_rmax[16];
    __shared__ float s_rsum[16];
    __shared__ float s_alpha[16];

    {
        uint32_t row_q = tid >> 3;
        uint32_t col0 = (tid & 7u) * 64u;
        const float4* q4 = reinterpret_cast<const float4*>(
            q_abs + (static_cast<size_t>(t) * num_heads + (h_base + row_q)) * 512u + col0
        );
        uint2* sq2 = reinterpret_cast<uint2*>(&s_q[row_q][col0]);
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            float4 v = q4[i];
            float x0 = fminf(fmaxf(v.x * attn_scale, -65504.0f), 65504.0f);
            float x1 = fminf(fmaxf(v.y * attn_scale, -65504.0f), 65504.0f);
            float x2 = fminf(fmaxf(v.z * attn_scale, -65504.0f), 65504.0f);
            float x3 = fminf(fmaxf(v.w * attn_scale, -65504.0f), 65504.0f);
            __half2 h01 = __floats2half2_rn(x0, x1);
            __half2 h23 = __floats2half2_rn(x2, x3);
            sq2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        }
    }
    if (tid < 16u) {
        s_rmax[tid] = -3.4028234e38f;
        s_rsum[tid] = 0.0f;
    }

    MmaTile16x16 o_acc[8];
    #pragma unroll
    for (uint32_t nt = 0u; nt < 8u; ++nt) {
        o_acc[nt] = mma_zero();
    }

    const int32_t* toks = topk_tokens + static_cast<size_t>(t) * out_stride;
    __syncthreads();

    uint32_t kv_row = tid >> 3;
    uint32_t kv_col0 = (tid & 7u) * 64u;
    uint32_t k_off_lo = t_grp << 1;
    uint32_t k_off_hi = k_off_lo + 8u;
    uint32_t sc_c0 = t_grp << 1;
    uint32_t sc_c1 = sc_c0 + 1u;
    uint32_t sc_c2 = sc_c0 + 8u;
    uint32_t sc_c3 = sc_c2 + 1u;

    for (uint32_t kt = tile_start; kt < tile_end; ++kt) {
        uint32_t i0 = kt << 4;
        int32_t tok = (i0 + kv_row < count) ? toks[i0 + kv_row] : -1;
        uint4* dst4 = reinterpret_cast<uint4*>(&s_kv[kv_row][kv_col0]);
        if (tok < 0) {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) dst4[i] = z;
        } else if (is_fp8 == 0u) {
            const uint4* src4 = reinterpret_cast<const uint4*>(
                reinterpret_cast<const uint16_t*>(kv_cache) + static_cast<size_t>(tok) * 512u + kv_col0
            );
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) dst4[i] = src4[i];
        } else {
            float sc = kv_scales[tok];
            const uint4* src4 = reinterpret_cast<const uint4*>(
                kv_cache + static_cast<size_t>(tok) * 512u + kv_col0
            );
            uint2* dst2 = reinterpret_cast<uint2*>(&s_kv[kv_row][kv_col0]);
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                uint4 w = src4[i];
                uint32_t ww[4] = {w.x, w.y, w.z, w.w};
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    float4 d = decode_fp8x4(ww[j]);
                    __half2 h01 = __floats2half2_rn(
                        fminf(fmaxf(d.x * sc, -65504.0f), 65504.0f),
                        fminf(fmaxf(d.y * sc, -65504.0f), 65504.0f)
                    );
                    __half2 h23 = __floats2half2_rn(
                        fminf(fmaxf(d.z * sc, -65504.0f), 65504.0f),
                        fminf(fmaxf(d.w * sc, -65504.0f), 65504.0f)
                    );
                    dst2[i * 4u + j] = make_uint2(
                        *reinterpret_cast<const uint32_t*>(&h01),
                        *reinterpret_cast<const uint32_t*>(&h23)
                    );
                }
            }
        }
        __syncthreads();

        MmaTile16x16 s_tile = mma_zero();
        #pragma unroll
        for (uint32_t dk = 0u; dk < 128u; dk += 16u) {
            uint32_t kl = d_base + dk + k_off_lo;
            uint32_t kh = d_base + dk + k_off_hi;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[g][kl]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8u][kl]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[g][kh]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8u][kh]);
            uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&s_kv[g][kl]);
            uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&s_kv[g][kh]);
            uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&s_kv[g + 8u][kl]);
            uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&s_kv[g + 8u][kh]);
            st_mma_16x16x16_f16(s_tile, a0, a1, a2, a3, b0_lo, b1_lo, b0_hi, b1_hi);
        }
        s_part[warp_id][g][sc_c0] = s_tile.v[0];
        s_part[warp_id][g][sc_c1] = s_tile.v[1];
        s_part[warp_id][g][sc_c2] = s_tile.v[4];
        s_part[warp_id][g][sc_c3] = s_tile.v[5];
        s_part[warp_id][g + 8u][sc_c0] = s_tile.v[2];
        s_part[warp_id][g + 8u][sc_c1] = s_tile.v[3];
        s_part[warp_id][g + 8u][sc_c2] = s_tile.v[6];
        s_part[warp_id][g + 8u][sc_c3] = s_tile.v[7];
        __syncthreads();

        if (tid < 16u) {
            float sc_row[16];
            float tile_max = -3.4028234e38f;
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                int32_t tj = (i0 + j < count) ? toks[i0 + j] : -1;
                if (tj >= 0) {
                    float s = s_part[0][tid][j] + s_part[1][tid][j] + s_part[2][tid][j] + s_part[3][tid][j];
                    sc_row[j] = s;
                    if (s > tile_max) tile_max = s;
                } else {
                    sc_row[j] = -3.4028234e38f;
                }
            }
            float old_max = s_rmax[tid];
            float new_max = fmaxf(old_max, tile_max);
            float alpha = (old_max > -1e37f) ? expf(old_max - new_max) : 0.0f;
            float rsum = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                float p = (sc_row[j] > -1e37f) ? expf(sc_row[j] - new_max) : 0.0f;
                rsum += p;
                s_p[tid][j] = __half_as_ushort(__float2half_rn(p));
            }
            s_rmax[tid] = new_max;
            s_rsum[tid] = fmaf(s_rsum[tid], alpha, rsum);
            s_alpha[tid] = alpha;
        }
        __syncthreads();

        float al_a = s_alpha[g];
        float al_b = s_alpha[g + 8u];
        uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][k_off_lo]);
        uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][k_off_lo]);
        uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][k_off_hi]);
        uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][k_off_hi]);
        #pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            o_acc[nt].v[0] *= al_a;
            o_acc[nt].v[1] *= al_a;
            o_acc[nt].v[4] *= al_a;
            o_acc[nt].v[5] *= al_a;
            o_acc[nt].v[2] *= al_b;
            o_acc[nt].v[3] *= al_b;
            o_acc[nt].v[6] *= al_b;
            o_acc[nt].v[7] *= al_b;

            uint32_t col_lo = d_base + (nt << 4) + g;
            uint32_t col_hi = col_lo + 8u;
            uint32_t b0_lo = static_cast<uint32_t>(s_kv[k_off_lo][col_lo])
                           | (static_cast<uint32_t>(s_kv[k_off_lo + 1u][col_lo]) << 16);
            uint32_t b1_lo = static_cast<uint32_t>(s_kv[k_off_hi][col_lo])
                           | (static_cast<uint32_t>(s_kv[k_off_hi + 1u][col_lo]) << 16);
            uint32_t b0_hi = static_cast<uint32_t>(s_kv[k_off_lo][col_hi])
                           | (static_cast<uint32_t>(s_kv[k_off_lo + 1u][col_hi]) << 16);
            uint32_t b1_hi = static_cast<uint32_t>(s_kv[k_off_hi][col_hi])
                           | (static_cast<uint32_t>(s_kv[k_off_hi + 1u][col_hi]) << 16);
            st_mma_16x16x16_f16(o_acc[nt], pa0, pa1, pa2, pa3, b0_lo, b1_lo, b0_hi, b1_hi);
        }
        __syncthreads();
    }

    // Write unnormalized partial O and (rmax, rsum) for Split-K reduce
    if (tid < 16u) {
        lse_part[lse_base + tid * 2u + 0u] = s_rmax[tid];
        lse_part[lse_base + tid * 2u + 1u] = s_rsum[tid];
    }
    size_t sp_head_base = (static_cast<size_t>(t) * num_splits + sp) * num_heads;
    float* dst_a = o_part + (sp_head_base + (h_base + g)) * 512u + d_base;
    float* dst_b = o_part + (sp_head_base + (h_base + g + 8u)) * 512u + d_base;
    #pragma unroll
    for (uint32_t nt = 0u; nt < 8u; ++nt) {
        uint32_t off = nt << 4;
        dst_a[off + sc_c0] = o_acc[nt].v[0];
        dst_a[off + sc_c1] = o_acc[nt].v[1];
        dst_a[off + sc_c2] = o_acc[nt].v[4];
        dst_a[off + sc_c3] = o_acc[nt].v[5];
        dst_b[off + sc_c0] = o_acc[nt].v[2];
        dst_b[off + sc_c1] = o_acc[nt].v[3];
        dst_b[off + sc_c2] = o_acc[nt].v[6];
        dst_b[off + sc_c3] = o_acc[nt].v[7];
    }
}

// Split-K Reduction for Flash-Decoding MLA Attention: combines `num_splits` partial outputs with exact LSE.
// Grid: (num_heads, seq_len, 1), Block: 256 threads (each thread handles dims `tid` and `tid + 256`).
extern "C" __global__ void smalltide_glm5_mla_splitk_reduce_f32(
    float* __restrict__ o_latent,      // [seq_len, num_heads, 512]
    const float* __restrict__ o_part,  // [seq_len, num_splits, num_heads, 512]
    const float* __restrict__ lse_part,// [seq_len, num_splits, num_heads, 2]
    uint32_t num_heads,
    uint32_t seq_len,
    uint32_t num_splits
) {
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (h >= num_heads || t >= seq_len) return;

    __shared__ float s_scales[32];
    __shared__ float s_inv_sum;

    if (tid == 0u) {
        float g_max = -3.4028234e38f;
        float rmaxs[32];
        float rsums[32];
        for (uint32_t sp = 0u; sp < num_splits; ++sp) {
            size_t idx = ((static_cast<size_t>(t) * num_splits + sp) * num_heads + h) * 2u;
            float m = lse_part[idx];
            float s = lse_part[idx + 1u];
            rmaxs[sp] = m;
            rsums[sp] = s;
            if (s > 0.0f && m > g_max) g_max = m;
        }
        float g_sum = 0.0f;
        for (uint32_t sp = 0u; sp < num_splits; ++sp) {
            if (rsums[sp] > 0.0f) {
                float sc = expf(rmaxs[sp] - g_max);
                s_scales[sp] = sc;
                g_sum = fmaf(rsums[sp], sc, g_sum);
            } else {
                s_scales[sp] = 0.0f;
            }
        }
        s_inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    }
    __syncthreads();

    float o0 = 0.0f;
    float o1 = 0.0f;
    for (uint32_t sp = 0u; sp < num_splits; ++sp) {
        float sc = s_scales[sp];
        if (sc > 0.0f) {
            const float* src = o_part + ((static_cast<size_t>(t) * num_splits + sp) * num_heads + h) * 512u;
            o0 = fmaf(src[tid], sc, o0);
            o1 = fmaf(src[tid + 256u], sc, o1);
        }
    }
    float inv = s_inv_sum;
    float* dst = o_latent + (static_cast<size_t>(t) * num_heads + h) * 512u;
    dst[tid] = o0 * inv;
    dst[tid + 256u] = o1 * inv;
}

// MLA Weight Expansion (O):
// Computes `o_out[t, h, d] = sum_{l=0..511} o_latent[t, h, l] * W_V[h, d, l]` (`d in 0..255`).
// Grid: (4, num_heads, seq_len) = 256 blocks saturating all 188 SMs! Block: 256 threads (8 warps x 8 dims/warp).
extern "C" __global__ void smalltide_glm5_mla_expand_o_f32(
    float* __restrict__ o_out,            // [seq_len, 64, 256]
    const float* __restrict__ o_latent,   // [seq_len, 64, 512]
    const uint8_t* __restrict__ kv_b_weight, // [64*512, 512] bf16 or fp8
    const float* __restrict__ kv_b_scales,   // [64*512] fp32 (if is_fp8 != 0)
    uint32_t num_heads,
    uint32_t seq_len,
    uint32_t is_fp8
) {
    uint32_t tile = blockIdx.x; // 0..3 -> 64 output dims per block
    uint32_t h = blockIdx.y;
    uint32_t t = blockIdx.z;
    uint32_t tid = threadIdx.x; // 0..255
    if (tile >= 4u || h >= num_heads || t >= seq_len) return;

    __shared__ float s_ol[512];
    const float* ol_ptr = o_latent + (static_cast<size_t>(t) * num_heads + h) * 512u;
    s_ol[tid] = ol_ptr[tid];
    s_ol[tid + 256u] = ol_ptr[tid + 256u];
    __syncthreads();

    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    size_t v_row_base = static_cast<size_t>(h) * 512u + 256u;
    float* dst = o_out + (static_cast<size_t>(t) * num_heads + h) * 256u;
    const float4* ol4 = reinterpret_cast<const float4*>(s_ol);
    uint32_t d0 = tile * 64u;

    if (is_fp8 == 0u) {
        const uint16_t* w16 = reinterpret_cast<const uint16_t*>(kv_b_weight) + v_row_base * 512u;
        for (uint32_t d = d0 + warp_id; d < d0 + 64u; d += 8u) {
            const uint2* w4 = reinterpret_cast<const uint2*>(w16 + static_cast<size_t>(d) * 512u);
            float acc = 0.0f;
            #pragma unroll
            for (uint32_t i = lane; i < 128u; i += 32u) {
                float4 ov = ol4[i];
                float4 wv = decode_bf16x4(w4[i]);
                acc = fmaf(ov.x, wv.x, fmaf(ov.y, wv.y, fmaf(ov.z, wv.z, fmaf(ov.w, wv.w, acc))));
            }
            acc = wave32_sum(acc);
            if (lane == 0u) dst[d] = acc;
        }
    } else {
        const uint8_t* w8 = kv_b_weight + v_row_base * 512u;
        const float* sc = kv_b_scales + v_row_base;
        for (uint32_t d = d0 + warp_id; d < d0 + 64u; d += 8u) {
            const uint32_t* w4 = reinterpret_cast<const uint32_t*>(w8 + static_cast<size_t>(d) * 512u);
            float acc = 0.0f;
            #pragma unroll
            for (uint32_t i = lane; i < 128u; i += 32u) {
                float4 ov = ol4[i];
                float4 wv = decode_fp8x4(w4[i]);
                acc = fmaf(ov.x, wv.x, fmaf(ov.y, wv.y, fmaf(ov.z, wv.z, fmaf(ov.w, wv.w, acc))));
            }
            acc = wave32_sum(acc) * sc[d];
            if (lane == 0u) dst[d] = acc;
        }
    }
}

// =================================================================================================
// 4. Clamped SwiGLU (Dense / Shared) & Sigmoid noaux_tc Router (288 experts, top-8)
// =================================================================================================

// Exact GLM-5.3-Flash clamped SwiGLU:
// `out[i] = silu(min(gate[i], limit)) * clamp(up[i], -limit, limit)`.
// Grid: (n.div_ceil(256), 1, 1), Block: 256.
extern "C" __global__ void smalltide_glm5_swiglu_clamp_f32(
    float* __restrict__ out,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    uint32_t n,
    float swiglu_limit
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float u = up[i];
    if (swiglu_limit > 0.0f) {
        g = fminf(g, swiglu_limit);
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    out[i] = (g / (1.0f + expf(-g))) * u;
}

// Exact `Glm5NextTextTopkRouter` (`noaux_tc`, sigmoid, `e_score_correction_bias`, `routed_scaling_factor=2.5`).
// 32-lane warp-parallel register top-K + optional zero-sync host-mapped `route_mailbox` write for 1..=64 rows!
// Mailbox layout (`4160` bytes = `1040` u32s):
//   - for each row `r in 0..rows`: `[r*16 + 0..8] = ids`, `[r*16 + 8..16] = weights_bits`
//   - `[1024] = route_ticket` (written after `__syncthreads(); __threadfence_system();`)
// Launch config:
//   - mailbox != nullptr && rows <= 64: Grid=(1, 1, 1), Block=(min(rows, 32) * 32)
//   - otherwise:                        Grid=(rows, 1, 1), Block=32
extern "C" __global__ void smalltide_glm5_router_noaux_tc_f32(
    uint32_t* __restrict__ topk_ids,    // [rows, top_k]
    float* __restrict__ topk_weights,   // [rows, top_k]
    const float* __restrict__ logits,   // [rows, num_experts] FP32
    const float* __restrict__ bias,     // [num_experts] FP32
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t rows,
    float routed_scaling_factor,
    uint32_t norm_topk_prob,
    uint32_t* __restrict__ route_mailbox, // optional 4160-byte host-mapped mailbox (nullptr if unused)
    uint32_t route_ticket
) {
    bool use_mb = (route_mailbox != nullptr && rows <= 64u);
    uint32_t num_warps = blockDim.x >> 5;
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r_start = use_mb ? warp_id : blockIdx.x;
    uint32_t r_step = use_mb ? num_warps : rows;

    for (uint32_t r = r_start; r < rows; r += r_step) {
        // Each lane owns up to 16 experts in registers (`288 / 32 = 9` elems/lane!)
        float my_score[16];
        float my_choice[16];
        uint32_t my_cnt = 0u;
        const float* row = logits + static_cast<size_t>(r) * num_experts;
        for (uint32_t e = lane; e < num_experts; e += 32u) {
            float sc = 1.0f / (1.0f + expf(-row[e]));
            my_score[my_cnt] = sc;
            my_choice[my_cnt] = sc + bias[e];
            ++my_cnt;
        }

        uint32_t* ids_out = topk_ids + static_cast<size_t>(r) * top_k;
        float* wts_out = topk_weights + static_cast<size_t>(r) * top_k;

        float picked_w = 0.0f;
        uint32_t picked_id = 0u;
        float sum_w = 0.0f;

        for (uint32_t k = 0u; k < top_k; ++k) {
            float best_c = -3.4028234e38f;
            uint32_t best_e = 0xFFFFFFFFu;
            float best_s = 0.0f;
            uint32_t best_j = 0u;
            for (uint32_t j = 0u; j < my_cnt; ++j) {
                float c = my_choice[j];
                if (c > best_c) {
                    best_c = c;
                    best_e = lane + j * 32u;
                    best_s = my_score[j];
                    best_j = j;
                }
            }
            #pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                float oc = __shfl_xor_sync(0xffffffffu, best_c, off);
                uint32_t oe = __shfl_xor_sync(0xffffffffu, best_e, off);
                float os = __shfl_xor_sync(0xffffffffu, best_s, off);
                if (oc > best_c || (oc == best_c && oe < best_e)) {
                    best_c = oc;
                    best_e = oe;
                    best_s = os;
                }
            }
            if ((best_e & 31u) == lane && best_j < my_cnt && (lane + best_j * 32u) == best_e) {
                my_choice[best_j] = -3.4028234e38f;
            }
            if (lane == k) {
                picked_id = best_e;
                picked_w = best_s;
            }
            sum_w += best_s;
        }

        float scale = (norm_topk_prob != 0u) ? (routed_scaling_factor / (sum_w + 1e-20f)) : routed_scaling_factor;
        if (lane < top_k) {
            float final_w = picked_w * scale;
            ids_out[lane] = picked_id;
            wts_out[lane] = final_w;
            if (use_mb && r < 64u) {
                uint32_t base = r * 16u;
                route_mailbox[base + lane] = picked_id;
                route_mailbox[base + 8u + lane] = __float_as_uint(final_w);
            }
        }
    }
    if (use_mb && route_ticket != 0u) {
        __syncthreads();
        if (threadIdx.x == 0u) {
            __threadfence_system();
            volatile uint32_t* mb = route_mailbox;
            mb[1024] = route_ticket;
        }
    }
}

// =================================================================================================
// 5. Multi-Lane Batched KDA & Unified Paged Multi-Lane DSA/MLA Kernels (up to 8 active lanes/launch)
// =================================================================================================

struct Glm5KdaConvSlice {
    uint32_t row_off;
    uint32_t width;
    uint64_t q_st;
    uint64_t k_st;
    uint64_t v_st;
    uint64_t q_dst;
    uint64_t k_dst;
    uint64_t v_dst;
};

struct Glm5KdaConvMultiArgs {
    Glm5KdaConvSlice s[8];
    uint32_t num_lanes;
    uint32_t _pad;
};

// Multi-lane fused Q/K/V depthwise Conv1d + SiLU in ONE launch across `num_lanes <= 8` slices!
// Grid: ((channels / 4 + 63) / 64, 3, num_lanes), Block: 64.
extern "C" __global__ void smalltide_glm5_kda_conv1d_qkv_silu_multi_f32(
    float* __restrict__ q_out, const float* __restrict__ q_in, const float* __restrict__ q_w,
    float* __restrict__ k_out, const float* __restrict__ k_in, const float* __restrict__ k_w,
    float* __restrict__ v_out, const float* __restrict__ v_in, const float* __restrict__ v_w,
    uint32_t channels,
    Glm5KdaConvMultiArgs multi
) {
    uint32_t ch4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t which = blockIdx.y;
    uint32_t li = blockIdx.z;
    uint32_t vec_c = channels >> 2;
    if (ch4 >= vec_c || which >= 3u || li >= multi.num_lanes) return;

    const Glm5KdaConvSlice sl = multi.s[li];
    float* out = (which == 0u) ? q_out : ((which == 1u) ? k_out : v_out);
    const float* in = (which == 0u) ? q_in : ((which == 1u) ? k_in : v_in);
    const float* weight = (which == 0u) ? q_w : ((which == 1u) ? k_w : v_w);
    uint64_t st_addr = (which == 0u) ? sl.q_st : ((which == 1u) ? sl.k_st : sl.v_st);
    uint64_t dst_addr = (which == 0u) ? sl.q_dst : ((which == 1u) ? sl.k_dst : sl.v_dst);
    float4* st4 = reinterpret_cast<float4*>(st_addr);
    float4* dst4 = (dst_addr != 0ull) ? reinterpret_cast<float4*>(dst_addr) : st4;

    const float4* wp = reinterpret_cast<const float4*>(weight) + static_cast<size_t>(ch4) * 4u;
    float4 wa = __ldg(wp + 0u);
    float4 wb = __ldg(wp + 1u);
    float4 wc = __ldg(wp + 2u);
    float4 wd = __ldg(wp + 3u);

    const float4* in4 = reinterpret_cast<const float4*>(in);
    float4* out4 = reinterpret_cast<float4*>(out);

    float4 h0 = st4[0u * vec_c + ch4];
    float4 h1 = st4[1u * vec_c + ch4];
    float4 h2 = st4[2u * vec_c + ch4];

    for (uint32_t t = 0u; t < sl.width; ++t) {
        size_t row_off4 = static_cast<size_t>(sl.row_off + t) * vec_c + ch4;
        float4 x = __ldg(in4 + row_off4);
        float ax = fmaf(wa.w, x.x, fmaf(wa.z, h2.x, fmaf(wa.y, h1.x, wa.x * h0.x)));
        float ay = fmaf(wb.w, x.y, fmaf(wb.z, h2.y, fmaf(wb.y, h1.y, wb.x * h0.y)));
        float az = fmaf(wc.w, x.z, fmaf(wc.z, h2.z, fmaf(wc.y, h1.z, wc.x * h0.z)));
        float aw = fmaf(wd.w, x.w, fmaf(wd.z, h2.w, fmaf(wd.y, h1.w, wd.x * h0.w)));
        out4[row_off4] = make_float4(
            ax * glm5_rcp_approx(1.0f + __expf(-ax)),
            ay * glm5_rcp_approx(1.0f + __expf(-ay)),
            az * glm5_rcp_approx(1.0f + __expf(-az)),
            aw * glm5_rcp_approx(1.0f + __expf(-aw))
        );
        h0 = h1;
        h1 = h2;
        h2 = x;
    }

    dst4[0u * vec_c + ch4] = h0;
    dst4[1u * vec_c + ch4] = h1;
    dst4[2u * vec_c + ch4] = h2;
}

struct Glm5KdaRecSlice {
    uint32_t row_off;
    uint32_t width;
    uint64_t rec_st;
    uint64_t rec_dst;
};

struct Glm5KdaRecMultiArgs {
    Glm5KdaRecSlice s[8];
    uint32_t num_lanes;
    uint32_t _pad;
};

// Multi-lane register-resident V_TILE=8 KDA recurrence across `num_lanes <= 8` slices in ONE launch!
// Grid: (16, num_heads, num_lanes), Block: 128.
extern "C" __global__ void smalltide_glm5_kda_recurrent_multi_f32(
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    uint32_t num_heads,
    Glm5KdaRecMultiArgs multi
) {
    uint32_t v_tile = blockIdx.x;
    uint32_t h = blockIdx.y;
    uint32_t li = blockIdx.z;
    if (h >= num_heads || v_tile >= 16u || li >= multi.num_lanes) return;

    const Glm5KdaRecSlice sl = multi.s[li];
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t v0 = v_tile * 8u;
    uint32_t qkv_dim = num_heads * 128u;

    float* state = reinterpret_cast<float*>(sl.rec_st);
    float* state_out = reinterpret_cast<float*>(sl.rec_dst);
    float* s_row_ptr = state + (static_cast<size_t>(h) * 128u + tid) * 128u + v0;
    float4 s0 = *reinterpret_cast<const float4*>(s_row_ptr);
    float4 s1 = *reinterpret_cast<const float4*>(s_row_ptr + 4u);
    float s_reg[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};

    __shared__ float sm_q_sq[4];
    __shared__ float sm_k_sq[4];
    __shared__ float sm_red[4][8];
    __shared__ float sm_vec[8];
    const float inv_sqrt_128 = 0.08838834764831845f;

    for (uint32_t t = 0u; t < sl.width; ++t) {
        uint32_t r = sl.row_off + t;
        size_t qkv_base = static_cast<size_t>(r) * qkv_dim + static_cast<size_t>(h) * 128u;
        float qt = __ldg(q + qkv_base + tid);
        float kt = __ldg(k + qkv_base + tid);
        float gt_exp = __expf(__ldg(g + qkv_base + tid));

        float q2 = wave32_sum(qt * qt);
        float k2 = wave32_sum(kt * kt);
        if (lane == 0u) {
            sm_q_sq[warp_id] = q2;
            sm_k_sq[warp_id] = k2;
        }
        __syncthreads();
        float inv_qn = rsqrtf(sm_q_sq[0] + sm_q_sq[1] + sm_q_sq[2] + sm_q_sq[3] + 1e-6f) * inv_sqrt_128;
        float inv_kn = rsqrtf(sm_k_sq[0] + sm_k_sq[1] + sm_k_sq[2] + sm_k_sq[3] + 1e-6f);
        qt *= inv_qn;
        kt *= inv_kn;

        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            s_reg[j] *= gt_exp;
            float p = wave32_sum(s_reg[j] * kt);
            if (lane == 0u) sm_red[warp_id][j] = p;
        }
        __syncthreads();

        if (tid < 8u) {
            float kv_mem = sm_red[0][tid] + sm_red[1][tid] + sm_red[2][tid] + sm_red[3][tid];
            float vt = __ldg(v + qkv_base + v0 + tid);
            float bt = __ldg(beta + static_cast<size_t>(r) * num_heads + h);
            sm_vec[tid] = (vt - kv_mem) * bt;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            s_reg[j] = fmaf(kt, sm_vec[j], s_reg[j]);
            float o = wave32_sum(s_reg[j] * qt);
            if (lane == 0u) sm_red[warp_id][j] = o;
        }
        __syncthreads();

        if (tid < 8u) {
            out[qkv_base + v0 + tid] = sm_red[0][tid] + sm_red[1][tid] + sm_red[2][tid] + sm_red[3][tid];
        }
    }

    float* s_dst_ptr = (state_out != nullptr)
        ? state_out + (static_cast<size_t>(h) * 128u + tid) * 128u + v0
        : s_row_ptr;
    *reinterpret_cast<float4*>(s_dst_ptr)      = make_float4(s_reg[0], s_reg[1], s_reg[2], s_reg[3]);
    *reinterpret_cast<float4*>(s_dst_ptr + 4u) = make_float4(s_reg[4], s_reg[5], s_reg[6], s_reg[7]);
}

struct Glm5DsaSlice {
    uint32_t row_off;
    uint32_t width;
    uint32_t pos_start;
    uint32_t _pad;
    uint64_t page_table;
    uint64_t tail_k;
    uint64_t tail_g;
    uint64_t tail_k_out;
    uint64_t tail_g_out;
};

struct Glm5DsaMultiArgs {
    Glm5DsaSlice s[8];
    uint32_t num_lanes;
    uint32_t total_rows;
};

__device__ __forceinline__ uint32_t glm5_find_dsa_slice(const Glm5DsaMultiArgs& m, uint32_t r) {
    for (uint32_t i = 0u; i < m.num_lanes; ++i) {
        if (r >= m.s[i].row_off && r < m.s[i].row_off + m.s[i].width) return i;
    }
    return 0u;
}

// Unified paged multi-lane KV append (`PAGE_POS = 256` tokens/page).
// Grid: (total_rows, 1, 1), Block: 256.
extern "C" __global__ void smalltide_glm5_dsa_kv_append_paged_f32(
    uint8_t* __restrict__ kv_cache,
    float* __restrict__ kv_scales,
    const float* __restrict__ k_pass,
    uint32_t is_fp8,
    Glm5DsaMultiArgs multi
) {
    uint32_t r = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (r >= multi.total_rows || tid >= 256u) return;

    uint32_t li = glm5_find_dsa_slice(multi, r);
    const Glm5DsaSlice sl = multi.s[li];
    uint32_t pos = sl.pos_start + (r - sl.row_off);
    const uint32_t* pt = reinterpret_cast<const uint32_t*>(sl.page_table);
    uint32_t phys_tok = (pt[pos >> 8u] << 8u) | (pos & 255u);

    const float* src = k_pass + static_cast<size_t>(r) * 512u;
    float v0 = src[tid];
    float v1 = src[tid + 256u];

    if (is_fp8 == 0u) {
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(kv_cache) + static_cast<size_t>(phys_tok) * 512u;
        dst16[tid] = __half_as_ushort(__float2half_rn(v0));
        dst16[tid + 256u] = __half_as_ushort(__float2half_rn(v1));
        return;
    }

    __shared__ float s_wmax[8];
    float m = wave32_max(fmaxf(fabsf(v0), fabsf(v1)));
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    if (lane == 0u) s_wmax[warp_id] = m;
    __syncthreads();
    if (tid == 0u) {
        float amax = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) amax = fmaxf(amax, s_wmax[w]);
        float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
        s_wmax[0] = sc;
        kv_scales[phys_tok] = sc;
    }
    __syncthreads();
    float inv_sc = 1.0f / s_wmax[0];
    uint8_t* dst8 = kv_cache + static_cast<size_t>(phys_tok) * 512u;
    dst8[tid] = encode_fp8_e4m3fn(v0 * inv_sc);
    dst8[tid + 256u] = encode_fp8_e4m3fn(v1 * inv_sc);
}

// Unified paged multi-lane KPool-4 append (`POOLS_PER_PAGE = 64`).
// Grid: (num_lanes, 1, 1), Block: 128.
extern "C" __global__ void smalltide_glm5_dsa_kpool_append_paged_f32(
    uint16_t* __restrict__ pool_keys_f16,
    const float* __restrict__ k_in,
    const float* __restrict__ g_in,
    const float* __restrict__ ape,
    Glm5DsaMultiArgs multi
) {
    uint32_t li = blockIdx.x;
    uint32_t d = threadIdx.x;
    if (li >= multi.num_lanes || d >= 128u) return;

    const Glm5DsaSlice sl = multi.s[li];
    const uint32_t* pt = reinterpret_cast<const uint32_t*>(sl.page_table);
    float* tail_k = reinterpret_cast<float*>(sl.tail_k);
    float* tail_g = reinterpret_cast<float*>(sl.tail_g);
    float* tk_dst = (sl.tail_k_out != 0ull) ? reinterpret_cast<float*>(sl.tail_k_out) : tail_k;
    float* tg_dst = (sl.tail_g_out != 0ull) ? reinterpret_cast<float*>(sl.tail_g_out) : tail_g;

    float ape0 = ape[0u * 128u + d];
    float ape1 = ape[1u * 128u + d];
    float ape2 = ape[2u * 128u + d];
    float ape3 = ape[3u * 128u + d];

    float tk[4];
    float tg[4];
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        tk[i] = tail_k[i * 128u + d];
        tg[i] = tail_g[i * 128u + d];
    }

    for (uint32_t t = 0u; t < sl.width; ++t) {
        uint32_t pos = sl.pos_start + t;
        uint32_t r = sl.row_off + t;
        uint32_t slot = pos & 3u;
        tk[slot] = k_in[static_cast<size_t>(r) * 128u + d];
        tg[slot] = g_in[static_cast<size_t>(r) * 128u + d];
        if (slot == 3u) {
            float l0 = tg[0] + ape0;
            float l1 = tg[1] + ape1;
            float l2 = tg[2] + ape2;
            float l3 = tg[3] + ape3;
            float m = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
            float e0 = expf(l0 - m);
            float e1 = expf(l1 - m);
            float e2 = expf(l2 - m);
            float e3 = expf(l3 - m);
            float inv = 1.0f / (e0 + e1 + e2 + e3);
            float pk = (e0 * tk[0] + e1 * tk[1] + e2 * tk[2] + e3 * tk[3]) * inv;
            uint32_t p = pos >> 2u;
            uint32_t phys_pool = (pt[p >> 6u] << 6u) | (p & 63u);
            pool_keys_f16[static_cast<size_t>(phys_pool) * 128u + d] = __half_as_ushort(__float2half_rn(pk));
        }
    }

    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        tk_dst[i * 128u + d] = tk[i];
        tg_dst[i * 128u + d] = tg[i];
    }
}

// Unified paged multi-lane KPool-4 indexer scoring.
// Grid: (max_vis_pools.div_ceil(4), total_rows, 1), Block: 128.
extern "C" __global__ void smalltide_glm5_dsa_index_scores_paged_f32(
    float* __restrict__ pool_scores,
    const float* __restrict__ q_idx,
    const float* __restrict__ w_idx,
    const uint16_t* __restrict__ pool_keys_f16,
    uint32_t max_pools,
    Glm5DsaMultiArgs multi
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t p = blockIdx.x * 4u + warp_id;
    uint32_t r = blockIdx.y;
    if (r >= multi.total_rows || p >= max_pools) return;

    uint32_t li = glm5_find_dsa_slice(multi, r);
    const Glm5DsaSlice sl = multi.s[li];
    uint32_t q_pos = sl.pos_start + (r - sl.row_off);
    uint32_t vis_pools = (q_pos + 1u) >> 2u;
    if (p >= vis_pools) {
        if (lane == 0u) pool_scores[static_cast<size_t>(r) * max_pools + p] = -3.4028234e38f;
        return;
    }

    const uint32_t* pt = reinterpret_cast<const uint32_t*>(sl.page_table);
    uint32_t phys_pool = (pt[p >> 6u] << 6u) | (p & 63u);
    const uint16_t* pk_ptr = pool_keys_f16 + static_cast<size_t>(phys_pool) * 128u + lane * 4u;
    float k0 = __half2float(__ushort_as_half(pk_ptr[0]));
    float k1 = __half2float(__ushort_as_half(pk_ptr[1]));
    float k2 = __half2float(__ushort_as_half(pk_ptr[2]));
    float k3 = __half2float(__ushort_as_half(pk_ptr[3]));

    const float* q_base = q_idx + static_cast<size_t>(r) * (32u * 128u);
    const float* w_base = w_idx + static_cast<size_t>(r) * 32u;
    const float q_scale = 0.08838834764831845f;
    const float w_scale = 0.1767766952966369f;

    float total = 0.0f;
    for (uint32_t h = 0u; h < 32u; ++h) {
        float4 qv = *reinterpret_cast<const float4*>(q_base + h * 128u + lane * 4u);
        float dot = wave32_sum(qv.x * k0 + qv.y * k1 + qv.z * k2 + qv.w * k3) * q_scale;
        if (dot > 0.0f) {
            total = fmaf(w_base[h] * w_scale, dot, total);
        }
    }
    if (lane == 0u) {
        pool_scores[static_cast<size_t>(r) * max_pools + p] = total;
    }
}

// Unified paged multi-lane top-K token selector: emits PHYSICAL token IDs directly into `topk_tokens`
// so `smalltide_glm5_mla_sparse_attn_*` runs unchanged across all lanes in ONE launch!
// Grid: (total_rows, 1, 1), Block: 256.
extern "C" __global__ void smalltide_glm5_dsa_select_topk_tokens_paged_i32(
    int32_t* __restrict__ topk_tokens,
    uint32_t* __restrict__ topk_counts,
    const float* __restrict__ pool_scores,
    uint32_t max_pools,
    uint32_t index_topk,
    uint32_t out_stride,
    Glm5DsaMultiArgs multi
) {
    uint32_t r = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (r >= multi.total_rows) return;

    uint32_t li = glm5_find_dsa_slice(multi, r);
    const Glm5DsaSlice sl = multi.s[li];
    const uint32_t* pt = reinterpret_cast<const uint32_t*>(sl.page_table);

    uint32_t q_pos = sl.pos_start + (r - sl.row_off);
    uint32_t visible = q_pos + 1u;
    uint32_t vis_pools = visible >> 2u;
    uint32_t max_select_pools = index_topk >> 2u;
    int32_t* dst = topk_tokens + static_cast<size_t>(r) * out_stride;

    if (vis_pools <= max_select_pools) {
        for (uint32_t i = tid; i < visible; i += blockDim.x) {
            uint32_t phys_p = pt[i >> 8u];
            dst[i] = static_cast<int32_t>((phys_p << 8u) | (i & 255u));
        }
        if (tid == 0u) topk_counts[r] = visible;
        return;
    }

    const float* sc = pool_scores + static_cast<size_t>(r) * max_pools;
    __shared__ float s_min[8];
    __shared__ float s_max[8];
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_write;
    __shared__ float s_lo;
    __shared__ float s_hi;

    float lmin = 3.4e38f;
    float lmax = -3.4e38f;
    for (uint32_t p = tid; p < vis_pools; p += 256u) {
        float v = sc[p];
        if (v < lmin) lmin = v;
        if (v > lmax) lmax = v;
    }
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        lmin = fminf(lmin, __shfl_xor_sync(0xffffffffu, lmin, off));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
    }
    if (lane == 0u) {
        s_min[warp_id] = lmin;
        s_max[warp_id] = lmax;
    }
    __syncthreads();
    if (tid == 0u) {
        float gmin = s_min[0], gmax = s_max[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            gmin = fminf(gmin, s_min[w]);
            gmax = fmaxf(gmax, s_max[w]);
        }
        s_lo = gmin;
        s_hi = gmax;
    }
    __syncthreads();

    for (uint32_t it = 0u; it < 26u; ++it) {
        float mid = 0.5f * (s_lo + s_hi);
        if (tid == 0u) s_cnt = 0u;
        __syncthreads();
        uint32_t c = 0u;
        for (uint32_t p = tid; p < vis_pools; p += 256u) {
            if (sc[p] > mid) c += 1u;
        }
        c = static_cast<uint32_t>(wave32_sum(static_cast<float>(c)));
        if (lane == 0u) atomicAdd(&s_cnt, c);
        __syncthreads();
        if (tid == 0u) {
            if (s_cnt >= max_select_pools) s_lo = mid;
            else s_hi = mid;
        }
        __syncthreads();
    }

    float thresh = s_hi;
    if (tid == 0u) s_write = 0u;
    __syncthreads();

    for (uint32_t p = tid; p < vis_pools; p += 256u) {
        if (sc[p] > thresh) {
            uint32_t idx = atomicAdd(&s_write, 1u);
            if (idx < max_select_pools) {
                uint32_t base = idx * 4u;
                uint32_t phys_p = pt[p >> 6u];
                int32_t tok0 = static_cast<int32_t>((phys_p << 8u) | ((p & 63u) << 2u));
                dst[base + 0u] = tok0 + 0;
                dst[base + 1u] = tok0 + 1;
                dst[base + 2u] = tok0 + 2;
                dst[base + 3u] = tok0 + 3;
            }
        }
    }
    __syncthreads();

    if (s_write < max_select_pools) {
        float tie_lo = s_lo;
        for (uint32_t p = tid; p < vis_pools; p += 256u) {
            float v = sc[p];
            if (v <= thresh && v >= tie_lo) {
                uint32_t idx = atomicAdd(&s_write, 1u);
                if (idx < max_select_pools) {
                    uint32_t base = idx * 4u;
                    uint32_t phys_p = pt[p >> 6u];
                    int32_t tok0 = static_cast<int32_t>((phys_p << 8u) | ((p & 63u) << 2u));
                    dst[base + 0u] = tok0 + 0;
                    dst[base + 1u] = tok0 + 1;
                    dst[base + 2u] = tok0 + 2;
                    dst[base + 3u] = tok0 + 3;
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t n_pools = (s_write < max_select_pools) ? s_write : max_select_pools;
        uint32_t n_toks = n_pools * 4u;
        uint32_t tail_start = vis_pools * 4u;
        uint32_t tail_len = visible - tail_start;
        if (tail_len > 0u) {
            uint32_t phys_p = pt[tail_start >> 8u];
            uint32_t off0 = tail_start & 255u;
            for (uint32_t i = 0u; i < tail_len; ++i) {
                dst[n_toks + i] = static_cast<int32_t>((phys_p << 8u) | (off0 + i));
            }
        }
        topk_counts[r] = n_toks + tail_len;
    }
}

// SmallTide CUDA (sm_120) Parallel Batched Kernels.

#pragma once

extern "C" __global__ void smalltide_gemm_fp8_e4m3_batched_f32(
    float* __restrict__ y,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scale,
    uint32_t batch_size,
    uint32_t n_rows,
    uint32_t k_cols
) {
    uint32_t warp_in_block = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_in_block;
    uint32_t b0 = blockIdx.y * 8u;
    if (row >= n_rows || b0 >= batch_size) return;

    uint32_t bm = min(8u, batch_size - b0);
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(row) * k_cols);
    uint32_t k_chunks16 = k_cols >> 4;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t c = lane; c < k_chunks16; c += 32u) {
        uint4 w16 = w_vec[c];
        float4 d0 = decode_fp8x4(w16.x), d1 = decode_fp8x4(w16.y), d2 = decode_fp8x4(w16.z), d3 = decode_fp8x4(w16.w);
        uint32_t base4 = c << 2;
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < bm) {
                const float4* xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(b0 + m) * k_cols);
                float4 x0 = xv[base4 + 0], x1 = xv[base4 + 1], x2 = xv[base4 + 2], x3 = xv[base4 + 3];
                float a = acc[m];
                a = fmaf(d0.x, x0.x, a); a = fmaf(d0.y, x0.y, a); a = fmaf(d0.z, x0.z, a); a = fmaf(d0.w, x0.w, a);
                a = fmaf(d1.x, x1.x, a); a = fmaf(d1.y, x1.y, a); a = fmaf(d1.z, x1.z, a); a = fmaf(d1.w, x1.w, a);
                a = fmaf(d2.x, x2.x, a); a = fmaf(d2.y, x2.y, a); a = fmaf(d2.z, x2.z, a); a = fmaf(d2.w, x2.w, a);
                a = fmaf(d3.x, x3.x, a); a = fmaf(d3.y, x3.y, a); a = fmaf(d3.z, x3.z, a); a = fmaf(d3.w, x3.w, a);
                acc[m] = a;
            }
        }
    }

    float sc = (row_scale != nullptr) ? row_scale[row] : 1.0f;
    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < bm) {
            float sum = wave32_sum(acc[m]);
            if (lane == 0u) y[static_cast<size_t>(b0 + m) * n_rows + row] = sum * sc;
        }
    }
}

extern "C" __global__ void smalltide_gemm_nvfp4_batched_f32(
    float* __restrict__ y,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scales,
    float outer_scale,
    uint32_t batch_size,
    uint32_t n_rows,
    uint32_t k_cols
) {
    uint32_t warp_in_block = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_in_block;
    uint32_t b0 = blockIdx.y * 8u;
    if (row >= n_rows || b0 >= batch_size) return;

    uint32_t bm = min(8u, batch_size - b0);
    uint32_t n_blocks16 = k_cols >> 4;
    const uint2* w_row = reinterpret_cast<const uint2*>(w_packed + static_cast<size_t>(row) * (k_cols >> 1));
    const uint8_t* s_row = w_scales + static_cast<size_t>(row) * n_blocks16;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t b = lane; b < n_blocks16; b += 32u) {
        uint2 w8 = w_row[b];
        float blk_scale = decode_fp8_e4m3fn(s_row[b]);
        float4 ev0, od0, ev1, od1;
        e2m1x8(w8.x, ev0, od0);
        e2m1x8(w8.y, ev1, od1);
        uint32_t base4 = b << 2;
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < bm) {
                const float4* xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(b0 + m) * k_cols);
                float4 x0 = xv[base4 + 0], x1 = xv[base4 + 1], x2 = xv[base4 + 2], x3 = xv[base4 + 3];
                float sub = ev0.x * x0.x;
                sub = fmaf(od0.x, x0.y, sub); sub = fmaf(ev0.y, x0.z, sub); sub = fmaf(od0.y, x0.w, sub);
                sub = fmaf(ev0.z, x1.x, sub); sub = fmaf(od0.z, x1.y, sub); sub = fmaf(ev0.w, x1.z, sub); sub = fmaf(od0.w, x1.w, sub);
                sub = fmaf(ev1.x, x2.x, sub); sub = fmaf(od1.x, x2.y, sub); sub = fmaf(ev1.y, x2.z, sub); sub = fmaf(od1.y, x2.w, sub);
                sub = fmaf(ev1.z, x3.x, sub); sub = fmaf(od1.z, x3.y, sub); sub = fmaf(ev1.w, x3.z, sub); sub = fmaf(od1.w, x3.w, sub);
                acc[m] = fmaf(sub, blk_scale, acc[m]);
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < bm) {
            float sum = wave32_sum(acc[m]);
            if (lane == 0u) y[static_cast<size_t>(b0 + m) * n_rows + row] = sum * outer_scale;
        }
    }
}

extern "C" __global__ void smalltide_paged_flash_decode_fp8_split(
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_pages,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_pages,
    const float* __restrict__ v_scales,
    const uint32_t* __restrict__ block_tables,
    const uint32_t* __restrict__ seq_lens,
    uint32_t num_seqs,
    uint32_t max_pages_per_seq,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t num_splits,
    float inv_sqrt_d
) {
    uint32_t kvh = blockIdx.x;
    uint32_t split = blockIdx.y;
    uint32_t seq = blockIdx.z;
    if (kvh >= n_kv_heads || split >= num_splits || seq >= num_seqs) return;

    uint32_t seq_len = seq_lens[seq];
    uint32_t gqa_ratio = n_q_heads / n_kv_heads;
    uint32_t qh0 = kvh * gqa_ratio;

    uint32_t tokens_per_split = (seq_len + num_splits - 1u) / num_splits;
    uint32_t t_start = split * tokens_per_split;
    uint32_t t_end = min(t_start + tokens_per_split, seq_len);

    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;

    const float* q_seq = q + static_cast<size_t>(seq) * n_q_heads * 128u;
    float4 qv0 = reinterpret_cast<const float4*>(q_seq + (qh0 + 0u) * 128u)[lane];
    float4 qv1 = (gqa_ratio > 1u) ? reinterpret_cast<const float4*>(q_seq + (qh0 + 1u) * 128u)[lane] : make_float4(0,0,0,0);
    float4 qv2 = (gqa_ratio > 2u) ? reinterpret_cast<const float4*>(q_seq + (qh0 + 2u) * 128u)[lane] : make_float4(0,0,0,0);

    float m0 = -1e30f, l0 = 0.0f; float4 o0 = make_float4(0,0,0,0);
    float m1 = -1e30f, l1 = 0.0f; float4 o1 = make_float4(0,0,0,0);
    float m2 = -1e30f, l2 = 0.0f; float4 o2 = make_float4(0,0,0,0);

    const uint32_t* bt = block_tables + static_cast<size_t>(seq) * max_pages_per_seq;
    const float inv_sqrt_d_log2 = inv_sqrt_d * 1.4426950408889634f;
    size_t page_kv_stride = static_cast<size_t>(n_kv_heads) * 16u * 128u;
    size_t page_sc_stride = static_cast<size_t>(n_kv_heads) * 16u;

    for (uint32_t t = t_start + warp_id; t < t_end; t += 4u) {
        uint32_t logical_page = t >> 4;
        uint32_t in_page = t & 15u;
        uint32_t phys_page = bt[logical_page];

        size_t kv_off = static_cast<size_t>(phys_page) * page_kv_stride + (static_cast<size_t>(kvh) * 16u + in_page) * 128u;
        size_t sc_off = static_cast<size_t>(phys_page) * page_sc_stride + static_cast<size_t>(kvh) * 16u + in_page;

        float4 kf = decode_fp8x4(reinterpret_cast<const uint32_t*>(k_pages + kv_off)[lane]);
        float k_scale = k_scales[sc_off] * inv_sqrt_d_log2;

        float4 vf = decode_fp8x4(reinterpret_cast<const uint32_t*>(v_pages + kv_off)[lane]);
        float v_scale = v_scales[sc_off];
        float vx = vf.x * v_scale, vy = vf.y * v_scale, vz = vf.z * v_scale, vw = vf.w * v_scale;

        {
            float d = fmaf(kf.x, qv0.x, fmaf(kf.y, qv0.y, fmaf(kf.z, qv0.z, kf.w * qv0.w)));
            float sc = wave32_sum(d) * k_scale;
            float mn = fmaxf(m0, sc);
            float al = exp2f(m0 - mn), p = exp2f(sc - mn);
            l0 = l0 * al + p; m0 = mn;
            o0.x = fmaf(vx, p, o0.x * al); o0.y = fmaf(vy, p, o0.y * al);
            o0.z = fmaf(vz, p, o0.z * al); o0.w = fmaf(vw, p, o0.w * al);
        }
        if (gqa_ratio > 1u) {
            float d = fmaf(kf.x, qv1.x, fmaf(kf.y, qv1.y, fmaf(kf.z, qv1.z, kf.w * qv1.w)));
            float sc = wave32_sum(d) * k_scale;
            float mn = fmaxf(m1, sc);
            float al = exp2f(m1 - mn), p = exp2f(sc - mn);
            l1 = l1 * al + p; m1 = mn;
            o1.x = fmaf(vx, p, o1.x * al); o1.y = fmaf(vy, p, o1.y * al);
            o1.z = fmaf(vz, p, o1.z * al); o1.w = fmaf(vw, p, o1.w * al);
        }
        if (gqa_ratio > 2u) {
            float d = fmaf(kf.x, qv2.x, fmaf(kf.y, qv2.y, fmaf(kf.z, qv2.z, kf.w * qv2.w)));
            float sc = wave32_sum(d) * k_scale;
            float mn = fmaxf(m2, sc);
            float al = exp2f(m2 - mn), p = exp2f(sc - mn);
            l2 = l2 * al + p; m2 = mn;
            o2.x = fmaf(vx, p, o2.x * al); o2.y = fmaf(vy, p, o2.y * al);
            o2.z = fmaf(vz, p, o2.z * al); o2.w = fmaf(vw, p, o2.w * al);
        }
    }

    const float LN2 = 0.6931471805599453f;
    m0 *= LN2; m1 *= LN2; m2 *= LN2;

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float4 s_o[4][32];

    auto flush_q = [&](uint32_t qh, float mi, float li, float4 oi) {
        if (lane == 0u) { s_m[warp_id] = mi; s_l[warp_id] = li; }
        s_o[warp_id][lane] = oi;
        __syncthreads();
        if (warp_id == 0u) {
            float m_blk = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
            float l_blk = 0.0f;
            float4 o_blk = make_float4(0,0,0,0);
            for (uint32_t w = 0u; w < 4u; ++w) {
                if (s_l[w] > 0.0f) {
                    float f = expf(s_m[w] - m_blk);
                    l_blk += s_l[w] * f;
                    float4 ow = s_o[w][lane];
                    o_blk.x = fmaf(ow.x, f, o_blk.x); o_blk.y = fmaf(ow.y, f, o_blk.y);
                    o_blk.z = fmaf(ow.z, f, o_blk.z); o_blk.w = fmaf(ow.w, f, o_blk.w);
                }
            }
            size_t meta_idx = (static_cast<size_t>(seq) * n_q_heads + qh) * num_splits + split;
            if (lane == 0u) { partial_m[meta_idx] = m_blk; partial_l[meta_idx] = l_blk; }
            reinterpret_cast<float4*>(partial_out + meta_idx * 128u)[lane] = o_blk;
        }
        __syncthreads();
    };

    flush_q(qh0 + 0u, m0, l0, o0);
    if (gqa_ratio > 1u) flush_q(qh0 + 1u, m1, l1, o1);
    if (gqa_ratio > 2u) flush_q(qh0 + 2u, m2, l2, o2);
}

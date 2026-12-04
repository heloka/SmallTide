// SmallTide RDNA 4 (gfx1201 / RX 9070 XT 16 GB) Qwen4-35B-A3B HIP Kernels.
// 1:1 Wave32 port of `crates/smalltide-backend-cuda/kernels/qwen4_ops.cuh`.

#pragma once

// =================================================================================================
// 1. Grouped Zero-Centered RMSNorm (`Qwen4MoeTextRMSNorm`: `norm(x) * (1.0 + weight)`)
// =================================================================================================

extern "C" __global__ void smalltide_qwen4_rmsnorm_1plus_f32(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    uint32_t rows,
    uint32_t groups,
    uint32_t group_size,
    uint32_t weight_per_group,
    float eps
) {
    uint32_t g = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (r >= rows || g >= groups) return;

    size_t base = (static_cast<size_t>(r) * groups + g) * group_size;
    const float* xr = x + base;
    float* orow = out + base;
    const float* wr = weight + (weight_per_group ? static_cast<size_t>(g) * group_size : 0u);

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t n_warps = blockDim.x >> 5;

    float sq = 0.0f;
    if ((group_size & 3u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        uint32_t n4 = group_size >> 2;
        for (uint32_t i = tid; i < n4; i += blockDim.x) {
            float4 v = x4[i];
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
    } else {
        for (uint32_t i = tid; i < group_size; i += blockDim.x) {
            float v = xr[i];
            sq = fmaf(v, v, sq);
        }
    }

    __shared__ float s_warp[32];
    __shared__ float s_inv;
    sq = wave32_sum(sq);
    if (lane == 0u) s_warp[wid] = sq;
    __syncthreads();
    if (wid == 0u) {
        float v = (lane < n_warps) ? s_warp[lane] : 0.0f;
        float tot = wave32_sum(v);
        if (lane == 0u) s_inv = rsqrtf(tot / static_cast<float>(group_size) + eps);
    }
    __syncthreads();
    float inv = s_inv;

    if ((group_size & 3u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* w4 = reinterpret_cast<const float4*>(wr);
        float4* o4 = reinterpret_cast<float4*>(orow);
        uint32_t n4 = group_size >> 2;
        for (uint32_t i = tid; i < n4; i += blockDim.x) {
            float4 v = x4[i];
            float4 w = w4[i];
            o4[i] = make_float4(
                v.x * inv * (1.0f + w.x),
                v.y * inv * (1.0f + w.y),
                v.z * inv * (1.0f + w.z),
                v.w * inv * (1.0f + w.w)
            );
        }
    } else {
        for (uint32_t i = tid; i < group_size; i += blockDim.x) {
            orow[i] = xr[i] * inv * (1.0f + wr[i]);
        }
    }
}

// =================================================================================================
// 2. 4-Stream Hyper-Connections (`Qwen4MoeTextGatedResidual`)
// =================================================================================================

extern "C" __global__ void smalltide_qwen4_repeat_hc_f32(
    float* __restrict__ out,
    const float* __restrict__ emb,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = blockIdx.y;
    uint32_t h4 = hidden >> 2;
    if (r >= rows || d4 >= h4) return;
    float4 v = reinterpret_cast<const float4*>(emb + static_cast<size_t>(r) * hidden)[d4];
    float4* dst = reinterpret_cast<float4*>(out + static_cast<size_t>(r) * hc_count * hidden);
    for (uint32_t s = 0u; s < hc_count; ++s) {
        dst[static_cast<size_t>(s) * h4 + d4] = v;
    }
}

extern "C" __global__ void smalltide_qwen4_scale_silu_f32(
    float* __restrict__ x,
    float scale,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i] * scale;
    x[i] = v / (1.0f + expf(-v));
}

extern "C" __global__ void smalltide_qwen4_hc_mix_reduce_f32(
    float* __restrict__ out,
    const float* __restrict__ w_up,
    const float* __restrict__ h_norm,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = blockIdx.y;
    uint32_t h4 = hidden >> 2;
    if (r >= rows || d4 >= h4) return;

    const float4* wu = reinterpret_cast<const float4*>(w_up + static_cast<size_t>(r) * hc_count * hidden);
    const float4* hn = reinterpret_cast<const float4*>(h_norm + static_cast<size_t>(r) * hc_count * hidden);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0u; s < hc_count; ++s) {
        size_t off = static_cast<size_t>(s) * h4 + d4;
        float4 u = wu[off];
        float4 h = hn[off];
        acc.x = fmaf(sigmoid_f32(u.x), h.x, acc.x);
        acc.y = fmaf(sigmoid_f32(u.y), h.y, acc.y);
        acc.z = fmaf(sigmoid_f32(u.z), h.z, acc.z);
        acc.w = fmaf(sigmoid_f32(u.w), h.w, acc.w);
    }
    float inv_c = 1.0f / static_cast<float>(hc_count);
    reinterpret_cast<float4*>(out + static_cast<size_t>(r) * hidden)[d4] =
        make_float4(acc.x * inv_c, acc.y * inv_c, acc.z * inv_c, acc.w * inv_c);
}

extern "C" __global__ void smalltide_qwen4_hc_inject_f32(
    float* __restrict__ hyper,
    const float* __restrict__ y,
    const float* __restrict__ inj_raw,
    float* __restrict__ h_norm_out,
    const float* __restrict__ norm_w,
    const float* __restrict__ shared_out,
    const float* __restrict__ shared_gate,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t hidden,
    float eps
) {
    uint32_t s = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (r >= rows || s >= hc_count) return;

    uint32_t tid = threadIdx.x;
    uint32_t h4 = hidden >> 2;
    float inv_c = 1.0f / static_cast<float>(hc_count);
    float w = 2.0f * sigmoid_f32(inj_raw[static_cast<size_t>(r) * 16u + s] * inv_c);
    bool has_sh = (shared_out != nullptr);
    float sh_g = has_sh ? sigmoid_f32(shared_gate[static_cast<size_t>(r) * 16u]) : 0.0f;

    const float4* yp = reinterpret_cast<const float4*>(y + static_cast<size_t>(r) * hidden);
    const float4* sp = has_sh ? reinterpret_cast<const float4*>(shared_out + static_cast<size_t>(r) * hidden) : nullptr;
    float4* hp = reinterpret_cast<float4*>(hyper + (static_cast<size_t>(r) * hc_count + s) * hidden);

    if (h_norm_out == nullptr) {
        for (uint32_t i = tid; i < h4; i += 256u) {
            float4 yv = yp[i];
            if (has_sh) {
                float4 sv = sp[i];
                yv.x = fmaf(sh_g, sv.x, yv.x);
                yv.y = fmaf(sh_g, sv.y, yv.y);
                yv.z = fmaf(sh_g, sv.z, yv.z);
                yv.w = fmaf(sh_g, sv.w, yv.w);
            }
            float4 hv = hp[i];
            hp[i] = make_float4(
                fmaf(w, yv.x, hv.x),
                fmaf(w, yv.y, hv.y),
                fmaf(w, yv.z, hv.z),
                fmaf(w, yv.w, hv.w)
            );
        }
        return;
    }

    float sq = 0.0f;
    float4 r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 r1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (h4 == 512u) {
        float4 y0 = yp[tid], h0 = hp[tid];
        float4 y1 = yp[tid + 256u], h1 = hp[tid + 256u];
        if (has_sh) {
            float4 s0 = sp[tid], s1 = sp[tid + 256u];
            y0.x = fmaf(sh_g, s0.x, y0.x); y0.y = fmaf(sh_g, s0.y, y0.y);
            y0.z = fmaf(sh_g, s0.z, y0.z); y0.w = fmaf(sh_g, s0.w, y0.w);
            y1.x = fmaf(sh_g, s1.x, y1.x); y1.y = fmaf(sh_g, s1.y, y1.y);
            y1.z = fmaf(sh_g, s1.z, y1.z); y1.w = fmaf(sh_g, s1.w, y1.w);
        }
        r0 = make_float4(fmaf(w, y0.x, h0.x), fmaf(w, y0.y, h0.y), fmaf(w, y0.z, h0.z), fmaf(w, y0.w, h0.w));
        hp[tid] = r0;
        r1 = make_float4(fmaf(w, y1.x, h1.x), fmaf(w, y1.y, h1.y), fmaf(w, y1.z, h1.z), fmaf(w, y1.w, h1.w));
        hp[tid + 256u] = r1;
        sq = fmaf(r0.x, r0.x, fmaf(r0.y, r0.y, fmaf(r0.z, r0.z, r0.w * r0.w)));
        sq = fmaf(r1.x, r1.x, fmaf(r1.y, r1.y, fmaf(r1.z, r1.z, fmaf(r1.w, r1.w, sq))));
    } else {
        for (uint32_t i = tid; i < h4; i += 256u) {
            float4 yv = yp[i], hv = hp[i];
            if (has_sh) {
                float4 sv = sp[i];
                yv.x = fmaf(sh_g, sv.x, yv.x);
                yv.y = fmaf(sh_g, sv.y, yv.y);
                yv.z = fmaf(sh_g, sv.z, yv.z);
                yv.w = fmaf(sh_g, sv.w, yv.w);
            }
            float4 nv = make_float4(fmaf(w, yv.x, hv.x), fmaf(w, yv.y, hv.y), fmaf(w, yv.z, hv.z), fmaf(w, yv.w, hv.w));
            hp[i] = nv;
            sq = fmaf(nv.x, nv.x, fmaf(nv.y, nv.y, fmaf(nv.z, nv.z, fmaf(nv.w, nv.w, sq))));
        }
    }

    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    sq = wave32_sum(sq);
    if (lane == 0u) s_warp[wid] = sq;
    __syncthreads();
    if (wid == 0u) {
        float v = (lane < 8u) ? s_warp[lane] : 0.0f;
        float tot = wave32_sum(v);
        if (lane == 0u) s_inv = rsqrtf(tot / static_cast<float>(hidden) + eps);
    }
    __syncthreads();
    float inv = s_inv;

    const float4* wp = reinterpret_cast<const float4*>(norm_w + static_cast<size_t>(s) * hidden);
    float4* op = reinterpret_cast<float4*>(h_norm_out + (static_cast<size_t>(r) * hc_count + s) * hidden);
    if (h4 == 512u) {
        float4 w0 = wp[tid];
        op[tid] = make_float4(r0.x * inv * (1.0f + w0.x), r0.y * inv * (1.0f + w0.y), r0.z * inv * (1.0f + w0.z), r0.w * inv * (1.0f + w0.w));
        float4 w1 = wp[tid + 256u];
        op[tid + 256u] = make_float4(r1.x * inv * (1.0f + w1.x), r1.y * inv * (1.0f + w1.y), r1.z * inv * (1.0f + w1.z), r1.w * inv * (1.0f + w1.w));
    } else {
        for (uint32_t i = tid; i < h4; i += 256u) {
            float4 hv = hp[i], wv = wp[i];
            op[i] = make_float4(hv.x * inv * (1.0f + wv.x), hv.y * inv * (1.0f + wv.y), hv.z * inv * (1.0f + wv.z), hv.w * inv * (1.0f + wv.w));
        }
    }
}

// =================================================================================================
// 3. PLE Layer Gating & Dilated Depthwise Causal Conv1d (`k=4, dilation=3`)
// =================================================================================================

extern "C" __global__ void smalltide_qwen4_ple_gate_f32(
    float* __restrict__ gv_out,
    const float* __restrict__ key_normed,
    const float* __restrict__ query_normed,
    const float* __restrict__ value,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t s = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (r >= rows || s >= hc_count) return;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t n_warps = blockDim.x >> 5;
    uint32_t h4 = hidden >> 2;

    size_t hs_off = (static_cast<size_t>(r) * hc_count + s) * hidden;
    const float4* k4 = reinterpret_cast<const float4*>(key_normed + hs_off);
    const float4* q4 = reinterpret_cast<const float4*>(query_normed + hs_off);

    float acc = 0.0f;
    for (uint32_t i = tid; i < h4; i += blockDim.x) {
        float4 kv = k4[i];
        float4 qv = q4[i];
        acc = fmaf(kv.x, qv.x, fmaf(kv.y, qv.y, fmaf(kv.z, qv.z, fmaf(kv.w, qv.w, acc))));
    }

    __shared__ float s_warp[32];
    __shared__ float s_sig;
    acc = wave32_sum(acc);
    if (lane == 0u) s_warp[wid] = acc;
    __syncthreads();
    if (wid == 0u) {
        float v = (lane < n_warps) ? s_warp[lane] : 0.0f;
        float tot = wave32_sum(v);
        if (lane == 0u) {
            float raw = tot * rsqrtf(static_cast<float>(hidden));
            float sgn = (raw > 0.0f) ? 1.0f : ((raw < 0.0f) ? -1.0f : 0.0f);
            float g = sqrtf(fmaxf(fabsf(raw), 1e-6f)) * sgn;
            s_sig = sigmoid_f32(g);
        }
    }
    __syncthreads();
    float sig = s_sig;

    const float4* v4 = reinterpret_cast<const float4*>(value + static_cast<size_t>(r) * hidden);
    float4* o4 = reinterpret_cast<float4*>(gv_out + hs_off);
    for (uint32_t i = tid; i < h4; i += blockDim.x) {
        float4 vv = v4[i];
        o4[i] = make_float4(vv.x * sig, vv.y * sig, vv.z * sig, vv.w * sig);
    }
}

extern "C" __global__ void smalltide_qwen4_ple_conv_add_f32(
    float* __restrict__ hyper,
    float* __restrict__ state,
    const float* __restrict__ gv,
    const float* __restrict__ gv_norm,
    const float* __restrict__ weight,
    float* __restrict__ hist,
    uint32_t dim,
    uint32_t rows
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;

    float s[9];
    #pragma unroll
    for (uint32_t i = 0u; i < 9u; ++i) {
        s[i] = state[static_cast<size_t>(i) * dim + c];
        if (hist != nullptr) hist[static_cast<size_t>(i) * dim + c] = s[i];
    }

    float4 w = reinterpret_cast<const float4*>(weight)[c];
    for (uint32_t r = 0u; r < rows; ++r) {
        size_t off = static_cast<size_t>(r) * dim + c;
        float xn = gv_norm[off];
        if (hist != nullptr) hist[static_cast<size_t>(9u + r) * dim + c] = xn;
        float y = fmaf(s[0], w.x, fmaf(s[3], w.y, fmaf(s[6], w.z, xn * w.w)));
        float sy = y / (1.0f + expf(-y));
        hyper[off] += gv[off] + sy;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) s[i] = s[i + 1u];
        s[8] = xn;
    }

    #pragma unroll
    for (uint32_t i = 0u; i < 9u; ++i) {
        state[static_cast<size_t>(i) * dim + c] = s[i];
    }
}

// =================================================================================================
// 4. Gated DeltaNet (GDN): Causal Conv1d+SiLU, Gate, Zero-Barrier Wave32 Recurrence, RMSNormGated
// =================================================================================================

extern "C" __global__ void smalltide_qwen4_gdn_conv1d_silu_f32(
    float* __restrict__ out,
    float* __restrict__ state,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ hist,
    uint32_t dim,
    uint32_t rows
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;

    float s0 = state[0u * dim + c];
    float s1 = state[1u * dim + c];
    float s2 = state[2u * dim + c];
    if (hist != nullptr) {
        hist[0u * dim + c] = s0;
        hist[1u * dim + c] = s1;
        hist[2u * dim + c] = s2;
    }
    float4 w = reinterpret_cast<const float4*>(weight)[c];

    for (uint32_t r = 0u; r < rows; ++r) {
        size_t off = static_cast<size_t>(r) * dim + c;
        float xv = x[off];
        if (hist != nullptr) hist[static_cast<size_t>(3u + r) * dim + c] = xv;
        float y = fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, xv * w.w)));
        out[off] = y / (1.0f + expf(-y));
        s0 = s1;
        s1 = s2;
        s2 = xv;
    }
    state[0u * dim + c] = s0;
    state[1u * dim + c] = s1;
    state[2u * dim + c] = s2;
}

extern "C" __global__ void smalltide_qwen4_gdn_conv1d_silu_prefill_f32(
    float* __restrict__ out,
    float* __restrict__ state,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    uint32_t dim,
    uint32_t rows
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r0 = blockIdx.y * 64u;
    if (c >= dim || r0 >= rows) return;
    uint32_t r_end = min(rows, r0 + 64u);

    float s0, s1, s2;
    if (r0 == 0u) {
        s0 = state[0u * dim + c];
        s1 = state[1u * dim + c];
        s2 = state[2u * dim + c];
    } else {
        s0 = x[static_cast<size_t>(r0 - 3u) * dim + c];
        s1 = x[static_cast<size_t>(r0 - 2u) * dim + c];
        s2 = x[static_cast<size_t>(r0 - 1u) * dim + c];
    }
    float4 w = reinterpret_cast<const float4*>(weight)[c];

    for (uint32_t r = r0; r < r_end; ++r) {
        size_t off = static_cast<size_t>(r) * dim + c;
        float xv = x[off];
        float y = fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, xv * w.w)));
        out[off] = y / (1.0f + expf(-y));
        s0 = s1;
        s1 = s2;
        s2 = xv;
    }
    if (r_end == rows) {
        state[0u * dim + c] = s0;
        state[1u * dim + c] = s1;
        state[2u * dim + c] = s2;
    }
}

extern "C" __global__ void smalltide_qwen4_gdn_gate_f32(
    float* __restrict__ beta_out,
    float* __restrict__ g_out,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    uint32_t num_v_heads,
    uint32_t rows
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = rows * num_v_heads;
    if (idx >= total) return;
    uint32_t h = idx % num_v_heads;
    float a = a_raw[idx] + dt_bias[h];
    float sp = (a > 20.0f) ? a : log1pf(expf(a));
    g_out[idx] = -expf(a_log[h]) * sp;
    beta_out[idx] = sigmoid_f32(b_raw[idx]);
}

extern "C" __global__ void smalltide_qwen4_gdn_recurrent_f32(
    float* __restrict__ out,
    float* __restrict__ state_out,
    const float* __restrict__ state_in,
    const float* __restrict__ qkv_conv,
    const float* __restrict__ beta,
    const float* __restrict__ g,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t rows
) {
    uint32_t hv = blockIdx.x;
    uint32_t v_blk = blockIdx.y;
    if (hv >= num_v_heads) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t v0 = v_blk * 16u + warp * 4u;
    uint32_t hk = hv / (num_v_heads / num_k_heads);

    const uint32_t key_dim = num_k_heads * 128u;
    const uint32_t val_dim = num_v_heads * 128u;
    const uint32_t qkv_stride = 2u * key_dim + val_dim;

    size_t s_head_base = static_cast<size_t>(hv) * 128u * 32u;
    const float4* sin4 = reinterpret_cast<const float4*>(state_in) + s_head_base;
    float4 s0 = sin4[static_cast<size_t>(v0 + 0u) * 32u + lane];
    float4 s1 = sin4[static_cast<size_t>(v0 + 1u) * 32u + lane];
    float4 s2 = sin4[static_cast<size_t>(v0 + 2u) * 32u + lane];
    float4 s3 = sin4[static_cast<size_t>(v0 + 3u) * 32u + lane];

    const float inv_sqrt_d = 0.08838834764831845f;

    for (uint32_t t = 0u; t < rows; ++t) {
        const float* row_ptr = qkv_conv + static_cast<size_t>(t) * qkv_stride;
        float4 qv = reinterpret_cast<const float4*>(row_ptr + static_cast<size_t>(hk) * 128u)[lane];
        float4 kv = reinterpret_cast<const float4*>(row_ptr + key_dim + static_cast<size_t>(hk) * 128u)[lane];

        float qsq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
        float ksq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
        float q_inv = rsqrtf(wave32_sum(qsq) + 1e-6f) * inv_sqrt_d;
        float k_inv = rsqrtf(wave32_sum(ksq) + 1e-6f);
        qv.x *= q_inv; qv.y *= q_inv; qv.z *= q_inv; qv.w *= q_inv;
        kv.x *= k_inv; kv.y *= k_inv; kv.z *= k_inv; kv.w *= k_inv;

        float decay = expf(g[static_cast<size_t>(t) * num_v_heads + hv]);
        float bt = beta[static_cast<size_t>(t) * num_v_heads + hv];
        float4 vv = *reinterpret_cast<const float4*>(row_ptr + 2u * key_dim + static_cast<size_t>(hv) * 128u + v0);

        s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
        s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
        s2.x *= decay; s2.y *= decay; s2.z *= decay; s2.w *= decay;
        s3.x *= decay; s3.y *= decay; s3.z *= decay; s3.w *= decay;

        float m0 = wave32_sum(fmaf(s0.x, kv.x, fmaf(s0.y, kv.y, fmaf(s0.z, kv.z, s0.w * kv.w))));
        float m1 = wave32_sum(fmaf(s1.x, kv.x, fmaf(s1.y, kv.y, fmaf(s1.z, kv.z, s1.w * kv.w))));
        float m2 = wave32_sum(fmaf(s2.x, kv.x, fmaf(s2.y, kv.y, fmaf(s2.z, kv.z, s2.w * kv.w))));
        float m3 = wave32_sum(fmaf(s3.x, kv.x, fmaf(s3.y, kv.y, fmaf(s3.z, kv.z, s3.w * kv.w))));

        float d0 = (vv.x - m0) * bt;
        float d1 = (vv.y - m1) * bt;
        float d2 = (vv.z - m2) * bt;
        float d3 = (vv.w - m3) * bt;

        s0.x = fmaf(kv.x, d0, s0.x); s0.y = fmaf(kv.y, d0, s0.y); s0.z = fmaf(kv.z, d0, s0.z); s0.w = fmaf(kv.w, d0, s0.w);
        s1.x = fmaf(kv.x, d1, s1.x); s1.y = fmaf(kv.y, d1, s1.y); s1.z = fmaf(kv.z, d1, s1.z); s1.w = fmaf(kv.w, d1, s1.w);
        s2.x = fmaf(kv.x, d2, s2.x); s2.y = fmaf(kv.y, d2, s2.y); s2.z = fmaf(kv.z, d2, s2.z); s2.w = fmaf(kv.w, d2, s2.w);
        s3.x = fmaf(kv.x, d3, s3.x); s3.y = fmaf(kv.y, d3, s3.y); s3.z = fmaf(kv.z, d3, s3.z); s3.w = fmaf(kv.w, d3, s3.w);

        float o0 = wave32_sum(fmaf(s0.x, qv.x, fmaf(s0.y, qv.y, fmaf(s0.z, qv.z, s0.w * qv.w))));
        float o1 = wave32_sum(fmaf(s1.x, qv.x, fmaf(s1.y, qv.y, fmaf(s1.z, qv.z, s1.w * qv.w))));
        float o2 = wave32_sum(fmaf(s2.x, qv.x, fmaf(s2.y, qv.y, fmaf(s2.z, qv.z, s2.w * qv.w))));
        float o3 = wave32_sum(fmaf(s3.x, qv.x, fmaf(s3.y, qv.y, fmaf(s3.z, qv.z, s3.w * qv.w))));

        if (lane == 0u) {
            float* op = out + (static_cast<size_t>(t) * num_v_heads + hv) * 128u + v0;
            op[0] = o0; op[1] = o1; op[2] = o2; op[3] = o3;
        }
    }

    float4* sout4 = reinterpret_cast<float4*>(state_out) + s_head_base;
    sout4[static_cast<size_t>(v0 + 0u) * 32u + lane] = s0;
    sout4[static_cast<size_t>(v0 + 1u) * 32u + lane] = s1;
    sout4[static_cast<size_t>(v0 + 2u) * 32u + lane] = s2;
    sout4[static_cast<size_t>(v0 + 3u) * 32u + lane] = s3;
}

extern "C" __global__ void smalltide_qwen4_rmsnorm_gated_f32(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ z,
    const float* __restrict__ weight,
    uint32_t num_v_heads,
    uint32_t rows,
    float eps,
    uint32_t use_silu
) {
    uint32_t h = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (r >= rows || h >= num_v_heads) return;

    uint32_t lane = threadIdx.x & 31u;
    size_t off4 = (static_cast<size_t>(r) * num_v_heads + h) * 32u + lane;
    float4 xv = reinterpret_cast<const float4*>(x)[off4];
    float4 zv = reinterpret_cast<const float4*>(z)[off4];
    float4 wv = reinterpret_cast<const float4*>(weight)[lane];

    float sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
    float inv = rsqrtf(wave32_sum(sq) * (1.0f / 128.0f) + eps);

    auto act = [&](float g) -> float {
        float s = sigmoid_f32(g);
        return use_silu ? (g * s) : s;
    };
    reinterpret_cast<float4*>(out)[off4] = make_float4(
        xv.x * inv * wv.x * act(zv.x),
        xv.y * inv * wv.y * act(zv.y),
        xv.z * inv * wv.z * act(zv.z),
        xv.w * inv * wv.w * act(zv.w)
    );
}

// =================================================================================================
// 5. Qwen Sparse Attention (QSA)
// =================================================================================================

#define QWEN4_KV_PAGE_POS 64u

extern "C" __global__ void smalltide_qwen4_qsa_prep_f32(
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    uint8_t* __restrict__ k_cache,
    float* __restrict__ k_scales,
    uint8_t* __restrict__ v_cache,
    float* __restrict__ v_scales,
    const float* __restrict__ qg_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const uint32_t* __restrict__ page_table,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t pos0,
    uint32_t rows,
    float log2_theta,
    float eps,
    const uint32_t* __restrict__ pos_thw,
    int32_t rope_delta
) {
    uint32_t b = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (r >= rows) return;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t pos = pos0 + r;

    __shared__ float s_buf[256];
    __shared__ float s_warp[2];
    __shared__ float s_val;

    if (b < n_q_heads) {
        uint32_t h = b;
        const float* qg_ptr = qg_in + (static_cast<size_t>(r) * n_q_heads + h) * 512u;
        float* g_ptr = gate_out + (static_cast<size_t>(r) * n_q_heads + h) * 256u;
        float4 qv = reinterpret_cast<const float4*>(qg_ptr)[tid];
        float4 gv = reinterpret_cast<const float4*>(qg_ptr + 256u)[tid];
        reinterpret_cast<float4*>(g_ptr)[tid] = gv;

        float sq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
        sq = wave32_sum(sq);
        if (lane == 0u) s_warp[wid] = sq;
        __syncthreads();
        if (tid == 0u) s_val = rsqrtf((s_warp[0] + s_warp[1]) * (1.0f / 256.0f) + eps);
        __syncthreads();
        float inv = s_val;

        float4 nw = reinterpret_cast<const float4*>(q_norm_w)[tid];
        reinterpret_cast<float4*>(s_buf)[tid] = make_float4(
            qv.x * inv * (1.0f + nw.x),
            qv.y * inv * (1.0f + nw.y),
            qv.z * inv * (1.0f + nw.z),
            qv.w * inv * (1.0f + nw.w)
        );
        __syncthreads();

        if (tid < 32u) {
            float inv_freq = exp2f(-log2_theta * (2.0f * static_cast<float>(tid)) / 64.0f);
            float p_rope = (pos_thw != nullptr)
                ? static_cast<float>(pos_thw[static_cast<size_t>(r) * 3u + (tid % 3u)])
                : static_cast<float>(static_cast<int32_t>(pos) + rope_delta);
            float ang = p_rope * inv_freq;
            float cs, sn;
            sincosf(ang, &sn, &cs);
            float x0 = s_buf[tid];
            float x1 = s_buf[tid + 32u];
            s_buf[tid]       = x0 * cs - x1 * sn;
            s_buf[tid + 32u] = x1 * cs + x0 * sn;
        }
        __syncthreads();

        float* qo = q_out + (static_cast<size_t>(r) * n_q_heads + h) * 256u;
        reinterpret_cast<float4*>(qo)[tid] = reinterpret_cast<const float4*>(s_buf)[tid];
    } else {
        uint32_t kvh = b - n_q_heads;
        if (kvh >= n_kv_heads) return;

        const float* kp = k_in + (static_cast<size_t>(r) * n_kv_heads + kvh) * 256u;
        const float* vp = v_in + (static_cast<size_t>(r) * n_kv_heads + kvh) * 256u;
        float4 kv = reinterpret_cast<const float4*>(kp)[tid];
        float4 vv = reinterpret_cast<const float4*>(vp)[tid];

        float sq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
        sq = wave32_sum(sq);
        if (lane == 0u) s_warp[wid] = sq;
        __syncthreads();
        if (tid == 0u) s_val = rsqrtf((s_warp[0] + s_warp[1]) * (1.0f / 256.0f) + eps);
        __syncthreads();
        float inv = s_val;

        float4 nw = reinterpret_cast<const float4*>(k_norm_w)[tid];
        reinterpret_cast<float4*>(s_buf)[tid] = make_float4(
            kv.x * inv * (1.0f + nw.x),
            kv.y * inv * (1.0f + nw.y),
            kv.z * inv * (1.0f + nw.z),
            kv.w * inv * (1.0f + nw.w)
        );
        __syncthreads();

        if (tid < 32u) {
            float inv_freq = exp2f(-log2_theta * (2.0f * static_cast<float>(tid)) / 64.0f);
            float p_rope = (pos_thw != nullptr)
                ? static_cast<float>(pos_thw[static_cast<size_t>(r) * 3u + (tid % 3u)])
                : static_cast<float>(static_cast<int32_t>(pos) + rope_delta);
            float ang = p_rope * inv_freq;
            float cs, sn;
            sincosf(ang, &sn, &cs);
            float x0 = s_buf[tid];
            float x1 = s_buf[tid + 32u];
            s_buf[tid]       = x0 * cs - x1 * sn;
            s_buf[tid + 32u] = x1 * cs + x0 * sn;
        }
        __syncthreads();

        float4 kr = reinterpret_cast<const float4*>(s_buf)[tid];
        float kamax = fmaxf(fmaxf(fabsf(kr.x), fabsf(kr.y)), fmaxf(fabsf(kr.z), fabsf(kr.w)));
        float vamax = fmaxf(fmaxf(fabsf(vv.x), fabsf(vv.y)), fmaxf(fabsf(vv.z), fabsf(vv.w)));
        for (int off = 16; off > 0; off >>= 1) {
            kamax = fmaxf(kamax, __shfl_xor(kamax, off, 32));
            vamax = fmaxf(vamax, __shfl_xor(vamax, off, 32));
        }
        __shared__ float s_km[2], s_vm[2];
        if (lane == 0u) { s_km[wid] = kamax; s_vm[wid] = vamax; }
        __syncthreads();
        float ksc = fmaxf(fmaxf(s_km[0], s_km[1]) * (1.0f / 448.0f), 1e-12f);
        float vsc = fmaxf(fmaxf(s_vm[0], s_vm[1]) * (1.0f / 448.0f), 1e-12f);
        float kinv = 1.0f / ksc;
        float vinv = 1.0f / vsc;

        uint32_t phys_pos = page_table[pos / QWEN4_KV_PAGE_POS] * QWEN4_KV_PAGE_POS + (pos % QWEN4_KV_PAGE_POS);
        size_t head_slot = static_cast<size_t>(phys_pos) * n_kv_heads + kvh;
        if (tid == 0u) {
            k_scales[head_slot] = ksc;
            v_scales[head_slot] = vsc;
        }
        uint8_t* kd = k_cache + head_slot * 256u + tid * 4u;
        uint8_t* vd = v_cache + head_slot * 256u + tid * 4u;
        kd[0] = encode_fp8_e4m3fn(kr.x * kinv);
        kd[1] = encode_fp8_e4m3fn(kr.y * kinv);
        kd[2] = encode_fp8_e4m3fn(kr.z * kinv);
        kd[3] = encode_fp8_e4m3fn(kr.w * kinv);
        vd[0] = encode_fp8_e4m3fn(vv.x * vinv);
        vd[1] = encode_fp8_e4m3fn(vv.y * vinv);
        vd[2] = encode_fp8_e4m3fn(vv.z * vinv);
        vd[3] = encode_fp8_e4m3fn(vv.w * vinv);
    }
}

extern "C" __global__ void smalltide_qwen4_qsa_indexer_q_f32(
    float* __restrict__ iq_out,
    const float* __restrict__ index_qk,
    const float* __restrict__ q_ln_w,
    uint32_t pos0,
    uint32_t rows,
    float log2_theta,
    float eps,
    const uint32_t* __restrict__ pos_thw,
    int32_t rope_delta
) {
    uint32_t h = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (h >= 4u || r >= rows) return;

    uint32_t lane = threadIdx.x & 31u;
    const float* src = index_qk + static_cast<size_t>(r) * 640u + static_cast<size_t>(h) * 128u;
    float4 v = reinterpret_cast<const float4*>(src)[lane];
    float sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
    float inv = rsqrtf(wave32_sum(sq) * (1.0f / 128.0f) + eps);
    float4 w = reinterpret_cast<const float4*>(q_ln_w)[lane];

    __shared__ float s_q[128];
    reinterpret_cast<float4*>(s_q)[lane] = make_float4(
        v.x * inv * (1.0f + w.x),
        v.y * inv * (1.0f + w.y),
        v.z * inv * (1.0f + w.z),
        v.w * inv * (1.0f + w.w)
    );
    __syncthreads();

    float inv_freq = exp2f(-log2_theta * (2.0f * static_cast<float>(lane)) / 64.0f);
    float p_rope = (pos_thw != nullptr)
        ? static_cast<float>(pos_thw[static_cast<size_t>(r) * 3u + (lane % 3u)])
        : static_cast<float>(static_cast<int32_t>(pos0 + r) + rope_delta);
    float ang = p_rope * inv_freq;
    float cs, sn;
    sincosf(ang, &sn, &cs);
    float x0 = s_q[lane];
    float x1 = s_q[lane + 32u];
    s_q[lane]       = x0 * cs - x1 * sn;
    s_q[lane + 32u] = x1 * cs + x0 * sn;
    __syncthreads();

    float* dst = iq_out + (static_cast<size_t>(r) * 4u + h) * 128u;
    reinterpret_cast<float4*>(dst)[lane] = reinterpret_cast<const float4*>(s_q)[lane];
}

extern "C" __global__ void smalltide_qwen4_qsa_indexer_k_f32(
    _Float16* __restrict__ ik_comp,
    float* __restrict__ ik_tail,
    const float* __restrict__ index_qk,
    const float* __restrict__ k_ln_w,
    uint32_t pos0,
    uint32_t rows,
    float log2_theta,
    float eps,
    const uint32_t* __restrict__ pos_thw,
    int32_t rope_delta
) {
    uint32_t lane = threadIdx.x & 31u;
    float4 nw = reinterpret_cast<const float4*>(k_ln_w)[lane];
    float4 t0 = reinterpret_cast<const float4*>(ik_tail + 0u * 128u)[lane];
    float4 t1 = reinterpret_cast<const float4*>(ik_tail + 1u * 128u)[lane];
    float4 t2 = reinterpret_cast<const float4*>(ik_tail + 2u * 128u)[lane];
    float4 t3 = reinterpret_cast<const float4*>(ik_tail + 3u * 128u)[lane];

    __shared__ float s_k[128];
    float inv_freq = exp2f(-log2_theta * (2.0f * static_cast<float>(lane)) / 64.0f);

    for (uint32_t r = 0u; r < rows; ++r) {
        uint32_t pos = pos0 + r;
        uint32_t slot = pos & 3u;
        float4 kv = reinterpret_cast<const float4*>(index_qk + static_cast<size_t>(r) * 640u + 512u)[lane];
        if (slot == 0u) t0 = kv;
        else if (slot == 1u) t1 = kv;
        else if (slot == 2u) t2 = kv;
        else t3 = kv;

        if (slot == 3u) {
            uint32_t grp = pos >> 2;
            float4 m = make_float4(
                0.25f * (t0.x + t1.x + t2.x + t3.x),
                0.25f * (t0.y + t1.y + t2.y + t3.y),
                0.25f * (t0.z + t1.z + t2.z + t3.z),
                0.25f * (t0.w + t1.w + t2.w + t3.w)
            );
            float sq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, m.w * m.w)));
            float inv = rsqrtf(wave32_sum(sq) * (1.0f / 128.0f) + eps);
            reinterpret_cast<float4*>(s_k)[lane] = make_float4(
                m.x * inv * (1.0f + nw.x),
                m.y * inv * (1.0f + nw.y),
                m.z * inv * (1.0f + nw.z),
                m.w * inv * (1.0f + nw.w)
            );
            __syncthreads();

            float p_rope = (pos_thw != nullptr)
                ? static_cast<float>(pos_thw[static_cast<size_t>(r >= 3u ? (r - 3u) : 0u) * 3u + (lane % 3u)])
                : static_cast<float>(static_cast<int32_t>(grp * 4u) + rope_delta);
            float ang = p_rope * inv_freq;
            float cs, sn;
            sincosf(ang, &sn, &cs);
            float x0 = s_k[lane];
            float x1 = s_k[lane + 32u];
            s_k[lane]       = x0 * cs - x1 * sn;
            s_k[lane + 32u] = x1 * cs + x0 * sn;
            __syncthreads();

            float4 out4 = reinterpret_cast<const float4*>(s_k)[lane];
            _Float16* dst = ik_comp + static_cast<size_t>(grp) * 128u + lane * 4u;
            dst[0] = static_cast<_Float16>(out4.x);
            dst[1] = static_cast<_Float16>(out4.y);
            dst[2] = static_cast<_Float16>(out4.z);
            dst[3] = static_cast<_Float16>(out4.w);
        }
    }

    reinterpret_cast<float4*>(ik_tail + 0u * 128u)[lane] = t0;
    reinterpret_cast<float4*>(ik_tail + 1u * 128u)[lane] = t1;
    reinterpret_cast<float4*>(ik_tail + 2u * 128u)[lane] = t2;
    reinterpret_cast<float4*>(ik_tail + 3u * 128u)[lane] = t3;
}

extern "C" __global__ void smalltide_qwen4_qsa_indexer_score_f32(
    float* __restrict__ scores_out,
    const float* __restrict__ iq,
    const _Float16* __restrict__ ik_comp,
    uint32_t pos0,
    uint32_t rows,
    uint32_t score_stride
) {
    uint32_t r = blockIdx.y;
    if (r >= rows) return;
    uint32_t complete_groups = (pos0 + r + 1u) >> 2;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g = blockIdx.x * 8u + warp;
    if (g >= complete_groups) return;

    const _Float16* kp = ik_comp + static_cast<size_t>(g) * 128u + lane * 4u;
    float4 kv = make_float4(static_cast<float>(kp[0]), static_cast<float>(kp[1]), static_cast<float>(kp[2]), static_cast<float>(kp[3]));

    const float4* iq4 = reinterpret_cast<const float4*>(iq + static_cast<size_t>(r) * 4u * 128u);
    float total = 0.0f;
    #pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        float4 qv = iq4[h * 32u + lane];
        float d = wave32_sum(fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w))));
        total += fmaxf(d, 0.0f);
    }
    if (lane == 0u) {
        scores_out[static_cast<size_t>(r) * score_stride + g] = total * 0.08838834764831845f;
    }
}

extern "C" __global__ void smalltide_qwen4_qsa_topk_groups_f32(
    uint32_t* __restrict__ topk_out,
    const float* __restrict__ scores,
    uint32_t pos0,
    uint32_t rows,
    uint32_t score_stride,
    uint32_t budget_groups
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    uint32_t complete_groups = (pos0 + r + 1u) >> 2;
    if (complete_groups <= budget_groups) return;

    const float* sc = scores + static_cast<size_t>(r) * score_stride;
    uint32_t* dst = topk_out + static_cast<size_t>(r) * budget_groups;
    uint32_t tid = threadIdx.x;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_remain;
    __shared__ uint32_t s_write;

    if (tid == 0u) {
        s_prefix = 0u;
        s_remain = budget_groups;
        s_write = 0u;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();

        uint32_t mask = (shift == 24) ? 0u : (~((1u << (shift + 8)) - 1u));
        uint32_t pfx = s_prefix;
        for (uint32_t g = tid; g < complete_groups; g += 256u) {
            uint32_t bits = __float_as_uint(sc[g]);
            if ((bits & mask) == pfx) {
                uint32_t bucket = (bits >> shift) & 0xFFu;
                atomicAdd(&s_hist[bucket], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t rem = s_remain;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                uint32_t cnt = s_hist[b];
                if (cnt >= rem) {
                    chosen = static_cast<uint32_t>(b);
                    break;
                }
                rem -= cnt;
            }
            s_prefix = pfx | (chosen << shift);
            s_remain = rem;
        }
        __syncthreads();
    }

    uint32_t thresh = s_prefix;
    for (uint32_t g = tid; g < complete_groups; g += 256u) {
        if (__float_as_uint(sc[g]) > thresh) {
            uint32_t idx = atomicAdd(&s_write, 1u);
            if (idx < budget_groups) dst[idx] = g;
        }
    }
    __syncthreads();
    for (uint32_t g = tid; g < complete_groups; g += 256u) {
        if (__float_as_uint(sc[g]) == thresh) {
            uint32_t idx = atomicAdd(&s_write, 1u);
            if (idx < budget_groups) dst[idx] = g;
        }
    }
}

extern "C" __global__ void smalltide_qwen4_qsa_attn_split_f32(
    float* __restrict__ out,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ v_scales,
    const uint32_t* __restrict__ page_table,
    const uint32_t* __restrict__ topk_groups,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t pos0,
    uint32_t rows,
    uint32_t budget_groups,
    uint32_t num_splits
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t qh = blockIdx.x * 4u + warp;
    uint32_t r = blockIdx.y;
    uint32_t sp = blockIdx.z;
    if (qh >= n_q_heads || r >= rows || sp >= num_splits) return;

    uint32_t kvh = qh / (n_q_heads / n_kv_heads);
    uint32_t pos = pos0 + r;
    uint32_t complete_groups = (pos + 1u) >> 2;
    bool is_sparse = (topk_groups != nullptr) && (complete_groups > budget_groups);
    uint32_t tail_start = complete_groups << 2;
    uint32_t tail_len = (pos + 1u) - tail_start;
    uint32_t n_keys = is_sparse ? (budget_groups * 4u + tail_len) : (pos + 1u);

    uint32_t k_per_sp = (n_keys + num_splits - 1u) / num_splits;
    uint32_t k_beg = sp * k_per_sp;
    uint32_t k_end = min(k_beg + k_per_sp, n_keys);

    const float4* q4p = reinterpret_cast<const float4*>(q + (static_cast<size_t>(r) * n_q_heads + qh) * 256u);
    const float4 q0 = q4p[lane];
    const float4 q1 = q4p[lane + 32u];
    const float scale = 0.0625f;

    float m_cur = -1e30f;
    float l_cur = 0.0f;
    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const uint32_t* tg_row = is_sparse ? (topk_groups + static_cast<size_t>(r) * budget_groups) : nullptr;

    for (uint32_t ki = k_beg; ki < k_end; ++ki) {
        uint32_t kv_pos;
        if (is_sparse) {
            uint32_t sparse_main = budget_groups * 4u;
            if (ki < sparse_main) {
                kv_pos = (tg_row[ki >> 2] << 2) | (ki & 3u);
            } else {
                kv_pos = tail_start + (ki - sparse_main);
            }
        } else {
            kv_pos = ki;
        }

        uint32_t phys_pos = page_table[kv_pos / QWEN4_KV_PAGE_POS] * QWEN4_KV_PAGE_POS + (kv_pos % QWEN4_KV_PAGE_POS);
        size_t head_slot = static_cast<size_t>(phys_pos) * n_kv_heads + kvh;

        const uint32_t* kp = reinterpret_cast<const uint32_t*>(k_cache + head_slot * 256u);
        const uint32_t* vp = reinterpret_cast<const uint32_t*>(v_cache + head_slot * 256u);
        float4 k0 = decode_fp8x4(kp[lane]);
        float4 k1 = decode_fp8x4(kp[lane + 32u]);
        float4 v0 = decode_fp8x4(vp[lane]);
        float4 v1 = decode_fp8x4(vp[lane + 32u]);
        float ksc = k_scales[head_slot];
        float vsc = v_scales[head_slot];

        float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k0.z, q0.w * k0.w)));
        dot = fmaf(q1.x, k1.x, fmaf(q1.y, k1.y, fmaf(q1.z, k1.z, fmaf(q1.w, k1.w, dot))));
        float logit = wave32_sum(dot) * ksc * scale;

        float m_new = fmaxf(m_cur, logit);
        float alpha = expf(m_cur - m_new);
        float p = expf(logit - m_new);
        float pv = p * vsc;

        o0.x = fmaf(pv, v0.x, o0.x * alpha);
        o0.y = fmaf(pv, v0.y, o0.y * alpha);
        o0.z = fmaf(pv, v0.z, o0.z * alpha);
        o0.w = fmaf(pv, v0.w, o0.w * alpha);
        o1.x = fmaf(pv, v1.x, o1.x * alpha);
        o1.y = fmaf(pv, v1.y, o1.y * alpha);
        o1.z = fmaf(pv, v1.z, o1.z * alpha);
        o1.w = fmaf(pv, v1.w, o1.w * alpha);
        l_cur = l_cur * alpha + p;
        m_cur = m_new;
    }

    if (num_splits == 1u) {
        float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
        const float4* gp = reinterpret_cast<const float4*>(gate + (static_cast<size_t>(r) * n_q_heads + qh) * 256u);
        float4 g0 = gp[lane], g1 = gp[lane + 32u];
        float4* op = reinterpret_cast<float4*>(out + (static_cast<size_t>(r) * n_q_heads + qh) * 256u);
        op[lane] = make_float4(
            o0.x * inv_l * sigmoid_f32(g0.x),
            o0.y * inv_l * sigmoid_f32(g0.y),
            o0.z * inv_l * sigmoid_f32(g0.z),
            o0.w * inv_l * sigmoid_f32(g0.w)
        );
        op[lane + 32u] = make_float4(
            o1.x * inv_l * sigmoid_f32(g1.x),
            o1.y * inv_l * sigmoid_f32(g1.y),
            o1.z * inv_l * sigmoid_f32(g1.z),
            o1.w * inv_l * sigmoid_f32(g1.w)
        );
    } else {
        size_t pidx = (static_cast<size_t>(r) * n_q_heads + qh) * num_splits + sp;
        float4* pop = reinterpret_cast<float4*>(part_o + pidx * 256u);
        pop[lane] = o0;
        pop[lane + 32u] = o1;
        if (lane == 0u) {
            part_m[pidx] = m_cur;
            part_l[pidx] = l_cur;
        }
    }
}

extern "C" __global__ void smalltide_qwen4_qsa_attn_reduce_f32(
    float* __restrict__ out,
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ gate,
    uint32_t n_q_heads,
    uint32_t rows,
    uint32_t num_splits
) {
    uint32_t qh = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (qh >= n_q_heads || r >= rows) return;
    uint32_t tid = threadIdx.x;

    size_t base = (static_cast<size_t>(r) * n_q_heads + qh) * num_splits;
    float m_max = -1e30f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        if (part_l[base + s] > 0.0f) m_max = fmaxf(m_max, part_m[base + s]);
    }

    float l_tot = 0.0f;
    float4 o_tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0u; s < num_splits; ++s) {
        float ls = part_l[base + s];
        if (ls <= 0.0f) continue;
        float w = expf(part_m[base + s] - m_max);
        float4 os = reinterpret_cast<const float4*>(part_o + (base + s) * 256u)[tid];
        o_tot.x = fmaf(w, os.x, o_tot.x);
        o_tot.y = fmaf(w, os.y, o_tot.y);
        o_tot.z = fmaf(w, os.z, o_tot.z);
        o_tot.w = fmaf(w, os.w, o_tot.w);
        l_tot += w * ls;
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float4 gv = reinterpret_cast<const float4*>(gate + (static_cast<size_t>(r) * n_q_heads + qh) * 256u)[tid];
    reinterpret_cast<float4*>(out + (static_cast<size_t>(r) * n_q_heads + qh) * 256u)[tid] = make_float4(
        o_tot.x * inv_l * sigmoid_f32(gv.x),
        o_tot.y * inv_l * sigmoid_f32(gv.y),
        o_tot.z * inv_l * sigmoid_f32(gv.z),
        o_tot.w * inv_l * sigmoid_f32(gv.w)
    );
}

// =================================================================================================
// 6. MoE: 256-Expert Softmax Top-8 Router, 256-Expert GPU Row Grouper, Shared Expert Gate Add
// =================================================================================================

extern "C" __global__ void smalltide_qwen4_router_softmax_topk8_f32(
    uint32_t* __restrict__ route,
    const float* __restrict__ logits,
    uint32_t num_experts,
    uint32_t rows,
    uint32_t row_stride_words,
    uint32_t norm_topk_prob
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;

    __shared__ float s_warp[8];
    __shared__ float s_max;
    __shared__ float s_sum;

    float lg = (tid < num_experts) ? logits[static_cast<size_t>(r) * num_experts + tid] : -1e30f;

    float wmax = lg;
    for (int off = 16; off > 0; off >>= 1) wmax = fmaxf(wmax, __shfl_xor(wmax, off, 32));
    if (lane == 0u) s_warp[wid] = wmax;
    __syncthreads();
    if (tid == 0u) {
        float m = s_warp[0];
        for (uint32_t w = 1u; w < 8u; ++w) m = fmaxf(m, s_warp[w]);
        s_max = m;
    }
    __syncthreads();

    float ex = (tid < num_experts) ? expf(lg - s_max) : 0.0f;
    float wsum = wave32_sum(ex);
    if (lane == 0u) s_warp[wid] = wsum;
    __syncthreads();
    if (tid == 0u) {
        float s = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) s += s_warp[w];
        s_sum = (s > 0.0f) ? (1.0f / s) : 0.0f;
    }
    __syncthreads();

    float p = (tid < num_experts) ? (ex * s_sum) : -1.0f;

    __shared__ float s_wval[8];
    __shared__ uint32_t s_widx[8];
    __shared__ uint32_t s_ids[8];
    __shared__ float s_wts[8];
    float cur_p = p;
    uint32_t my_id = tid;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        float bv = cur_p;
        uint32_t bi = my_id;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            uint32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            s_wval[wid] = bv;
            s_widx[wid] = bi;
        }
        __syncthreads();
        if (tid == 0u) {
            float best_v = s_wval[0];
            uint32_t best_i = s_widx[0];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) {
                float ov = s_wval[w];
                uint32_t oi = s_widx[w];
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            s_ids[k] = best_i;
            s_wts[k] = best_v;
        }
        __syncthreads();
        if (my_id == s_ids[k]) cur_p = -1.0f;
    }

    if (tid < 8u) {
        float w = s_wts[tid];
        if (norm_topk_prob != 0u) {
            float tot = s_wts[0] + s_wts[1] + s_wts[2] + s_wts[3] + s_wts[4] + s_wts[5] + s_wts[6] + s_wts[7];
            if (tot > 1e-12f) w /= tot;
        }
        uint32_t* dst = route + static_cast<size_t>(r) * row_stride_words;
        dst[tid] = s_ids[tid];
        reinterpret_cast<float*>(dst + 8u)[tid] = w;
    }
}

extern "C" __global__ void smalltide_qwen4_moe_group_rows_256(
    uint32_t* __restrict__ work,
    uint32_t* __restrict__ pairs,
    const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ slot_table,
    uint32_t rows,
    _Float16* __restrict__ x16,
    const float* __restrict__ x,
    uint32_t n_x
) {
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < n_x; i += 256u) {
        x16[i] = static_cast<_Float16>(x[i]);
    }

    __shared__ uint16_t s_pe[512];
    __shared__ uint32_t s_wsum[8], s_osum[8];
    __shared__ uint32_t s_tot_nw;
    const uint32_t np_total = rows * 8u;
    if (tid < np_total) s_pe[tid] = static_cast<uint16_t>(route[(tid >> 3) * 16u + (tid & 7u)]);
    if (tid + 256u < np_total) s_pe[tid + 256u] = static_cast<uint16_t>(route[((tid + 256u) >> 3) * 16u + ((tid + 256u) & 7u)]);
    __syncthreads();

    uint32_t slot = slot_table[tid];
    uint32_t cnt = 0u, nw = 0u;
    uint64_t hit_mask = 0ull;
    if (slot != 0xFFFFFFFFu) {
        if (np_total <= 64u) {
            for (uint32_t q = 0u; q < np_total; ++q) {
                if (s_pe[q] == tid) hit_mask |= (1ull << q);
            }
            cnt = static_cast<uint32_t>(__popcll(hit_mask));
        } else {
            for (uint32_t q = 0u; q < np_total; ++q) {
                if (s_pe[q] == tid) ++cnt;
            }
        }
        nw = (cnt + 15u) >> 4;
    }

    const uint32_t lane = tid & 31u, wid = tid >> 5;
    uint32_t w_inc = nw, o_inc = cnt;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        uint32_t w_up = __shfl_up(w_inc, d, 32);
        uint32_t o_up = __shfl_up(o_inc, d, 32);
        if (lane >= d) { w_inc += w_up; o_inc += o_up; }
    }
    if (lane == 31u) { s_wsum[wid] = w_inc; s_osum[wid] = o_inc; }
    uint32_t wi0 = w_inc - nw;
    uint32_t off = o_inc - cnt;
    __syncthreads();

    if (tid == 0u) {
        uint32_t wt = 0u, ot = 0u;
        for (uint32_t w = 0u; w < 8u; ++w) {
            uint32_t wn = s_wsum[w], on = s_osum[w];
            s_wsum[w] = wt;
            s_osum[w] = ot;
            wt += wn;
            ot += on;
        }
        s_tot_nw = wt;
    }
    __syncthreads();

    wi0 += s_wsum[wid];
    off += s_osum[wid];
    if (cnt > 0u) {
        uint32_t dst = off;
        if (np_total <= 64u) {
            uint64_t m = hit_mask;
            while (m != 0ull) {
                uint32_t q = static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
                pairs[dst++] = q;
                m &= m - 1ull;
            }
        } else {
            for (uint32_t q = 0u; q < np_total; ++q) {
                if (s_pe[q] == tid) pairs[dst++] = q;
            }
        }
        for (uint32_t p = 0u; p < cnt; p += 16u) {
            uint32_t k = wi0 + (p >> 4);
            work[k * 4u + 0u] = slot;
            work[k * 4u + 1u] = off + p;
            work[k * 4u + 2u] = min(16u, cnt - p);
            work[k * 4u + 3u] = 0u;
        }
    }

    uint32_t cap = (rows <= 16u) ? (rows * 8u) : 256u;
    uint32_t tot_nw = s_tot_nw;
    for (uint32_t k = tot_nw + tid; k < cap; k += 256u) {
        work[k * 4u + 0u] = 0u;
        work[k * 4u + 1u] = 0u;
        work[k * 4u + 2u] = 0u;
        work[k * 4u + 3u] = 0u;
    }
}

extern "C" __global__ void smalltide_qwen4_shared_gate_add_f32(
    float* __restrict__ out,
    const float* __restrict__ routed,
    const float* __restrict__ shared,
    const float* __restrict__ gate_scalar,
    uint32_t rows,
    uint32_t hidden
) {
    uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = blockIdx.y;
    uint32_t h4 = hidden >> 2;
    if (r >= rows || d4 >= h4) return;
    float s = sigmoid_f32(gate_scalar[static_cast<size_t>(r) * 16u]);
    size_t idx = static_cast<size_t>(r) * h4 + d4;
    float4 rv = reinterpret_cast<const float4*>(routed)[idx];
    float4 sv = reinterpret_cast<const float4*>(shared)[idx];
    reinterpret_cast<float4*>(out)[idx] = make_float4(
        fmaf(s, sv.x, rv.x),
        fmaf(s, sv.y, rv.y),
        fmaf(s, sv.z, rv.z),
        fmaf(s, sv.w, rv.w)
    );
}

extern "C" __global__ void smalltide_qwen4_moe_group_prefill_256(
    uint32_t* __restrict__ desc,
    const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ slot_table,
    uint32_t rows,
    uint32_t item_pairs,
    uint32_t pairs_off_u32,
    uint32_t max_work
) {
    uint32_t tid = threadIdx.x;
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_off[256];
    __shared__ uint32_t s_cur[256];
    __shared__ uint32_t s_wi0[256];
    __shared__ uint32_t s_tot_nw;

    s_cnt[tid] = 0u;
    __syncthreads();

    uint32_t total_pairs = rows * 8u;
    for (uint32_t q = tid; q < total_pairs; q += 256u) {
        uint32_t r = q >> 3;
        uint32_t k = q & 7u;
        uint32_t e = route[r * 16u + k];
        if (e < 256u) {
            atomicAdd(&s_cnt[e], 1u);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t off = 0u;
        uint32_t nw = 0u;
        for (uint32_t e = 0u; e < 256u; ++e) {
            uint32_t c = s_cnt[e];
            uint32_t sl = slot_table[e];
            s_off[e] = off;
            s_cur[e] = off;
            s_wi0[e] = nw;
            if (c > 0u && sl != 0xFFFFFFFFu) {
                off += c;
                nw += (c + item_pairs - 1u) / item_pairs;
            }
        }
        s_tot_nw = nw;
    }
    __syncthreads();

    uint32_t* work = desc;
    uint32_t* pairs = desc + pairs_off_u32;

    uint32_t cnt = s_cnt[tid];
    uint32_t slot = slot_table[tid];
    if (cnt > 0u && slot != 0xFFFFFFFFu) {
        uint32_t off = s_off[tid];
        uint32_t wi = s_wi0[tid];
        for (uint32_t p = 0u; p < cnt; p += item_pairs, ++wi) {
            if (wi < max_work) {
                work[wi * 4u + 0u] = slot;
                work[wi * 4u + 1u] = off + p;
                work[wi * 4u + 2u] = min(item_pairs, cnt - p);
                work[wi * 4u + 3u] = 0u;
            }
        }
    }
    uint32_t tot_nw = s_tot_nw;
    for (uint32_t k = tot_nw + tid; k < max_work; k += 256u) {
        work[k * 4u + 0u] = 0u;
        work[k * 4u + 1u] = 0u;
        work[k * 4u + 2u] = 0u;
        work[k * 4u + 3u] = 0u;
    }

    for (uint32_t q = tid; q < total_pairs; q += 256u) {
        uint32_t r = q >> 3;
        uint32_t k = q & 7u;
        uint32_t e = route[r * 16u + k];
        if (e < 256u && slot_table[e] != 0xFFFFFFFFu) {
            uint32_t dst = atomicAdd(&s_cur[e], 1u);
            pairs[dst] = q;
        }
    }
}

extern "C" __global__ void smalltide_qwen4_hc_up_mix_reduce_fp8_f32(
    float* __restrict__ x_mixed,
    const float* __restrict__ hc_down,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales,
    const float* __restrict__ h_norm,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t d = blockIdx.x * 4u + warp;
    if (d >= hidden) return;

    __shared__ __align__(16) float s_x[16][256];
    float inv_c = 1.0f / static_cast<float>(hc_count);
    uint32_t total_x = rows * 256u;
    for (uint32_t idx = tid; idx < total_x; idx += 128u) {
        float v = hc_down[idx] * inv_c;
        s_x[idx >> 8][idx & 255u] = v / (1.0f + expf(-v));
    }
    __syncthreads();

    float mix[16];
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) mix[r] = 0.0f;

    for (uint32_t s = 0u; s < hc_count; ++s) {
        uint32_t wrow = s * hidden + d;
        uint2 w8 = reinterpret_cast<const uint2*>(w_fp8 + static_cast<size_t>(wrow) * 256u)[lane];
        float4 w0 = decode_fp8x4(w8.x);
        float4 w1 = decode_fp8x4(w8.y);
        float sc_w = row_scales[wrow];

        #pragma unroll
        for (uint32_t r = 0u; r < 16u; ++r) {
            if (r < rows) {
                const float4* x4 = reinterpret_cast<const float4*>(s_x[r]);
                float4 x0 = x4[lane * 2u + 0u];
                float4 x1 = x4[lane * 2u + 1u];
                float dot = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w0.z, x0.z, w0.w * x0.w)));
                dot = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, fmaf(w1.z, x1.z, fmaf(w1.w, x1.w, dot))));
                float u = wave32_sum(dot) * sc_w;
                if (lane == 0u) {
                    float hn = h_norm[(static_cast<size_t>(r) * hc_count + s) * hidden + d];
                    mix[r] = fmaf(sigmoid_f32(u), hn, mix[r]);
                }
            }
        }
    }

    if (lane == 0u) {
        for (uint32_t r = 0u; r < rows; ++r) {
            x_mixed[static_cast<size_t>(r) * hidden + d] = mix[r] * inv_c;
        }
    }
}

extern "C" __global__ void smalltide_qwen4_hc_down_inj_fp8_f32(
    float* __restrict__ y_down,
    float* __restrict__ y_inj,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_down,
    const float* __restrict__ sc_down,
    const uint8_t* __restrict__ w_inj,
    const float* __restrict__ sc_inj,
    uint32_t rows,
    uint32_t n_down,
    uint32_t n_inj,
    uint32_t k_cols
) {
    uint32_t b = blockIdx.x;
    bool is_inj = (b >= n_down);
    uint32_t row_w = is_inj ? (b - n_down) : b;
    if (is_inj && row_w >= n_inj) return;

    const uint8_t* wp = (is_inj ? w_inj : w_down) + static_cast<size_t>(row_w) * k_cols;
    float sc = is_inj ? sc_inj[row_w] : sc_down[row_w];

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint32_t k16 = k_cols >> 4;
    for (uint32_t i = tid; i < k16; i += 256u) {
        uint4 wv = reinterpret_cast<const uint4*>(wp)[i];
        float4 f0 = decode_fp8x4(wv.x);
        float4 f1 = decode_fp8x4(wv.y);
        float4 f2 = decode_fp8x4(wv.z);
        float4 f3 = decode_fp8x4(wv.w);
        uint32_t x4_off = i << 2;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            if (r < rows) {
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols) + x4_off;
                float4 x0 = xp[0u];
                float4 x1 = xp[1u];
                float4 x2 = xp[2u];
                float4 x3 = xp[3u];
                float s = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f0.z, x0.z, f0.w * x0.w)));
                s = fmaf(f1.x, x1.x, fmaf(f1.y, x1.y, fmaf(f1.z, x1.z, fmaf(f1.w, x1.w, s))));
                s = fmaf(f2.x, x2.x, fmaf(f2.y, x2.y, fmaf(f2.z, x2.z, fmaf(f2.w, x2.w, s))));
                s = fmaf(f3.x, x3.x, fmaf(f3.y, x3.y, fmaf(f3.z, x3.z, fmaf(f3.w, x3.w, s))));
                acc[r] += s;
            }
        }
    }

    __shared__ float s_red[8][8];
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
        if (r < rows) {
            float ws = wave32_sum(acc[r]);
            if (lane == 0u) s_red[r][wid] = ws;
        }
    }
    __syncthreads();

    if (tid < rows) {
        float tot = s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3]
                  + s_red[tid][4] + s_red[tid][5] + s_red[tid][6] + s_red[tid][7];
        if (is_inj) {
            y_inj[static_cast<size_t>(tid) * n_inj + row_w] = tot * sc;
        } else {
            y_down[static_cast<size_t>(tid) * n_down + row_w] = tot * sc;
        }
    }
}

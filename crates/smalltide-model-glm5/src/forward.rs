//! Exact GPU forward pass for GLM-5.3-Flash layers (KDA, DSA/MLA, mHC, Dense/Shared MLP, Router)
//! + live RTX PRO 6000 PyTorch-vs-CUDA real-weight parity verification tests!

use crate::config::Glm5Config;
use crate::kv_pager::Glm5KvPool;
use crate::state::{Glm5DsaLayerState, Glm5DsaTailOut, Glm5KdaLayerState, Glm5KdaStateOut, Glm5KvFormat, Glm5Scratch};
use crate::weights::{
    Glm5AttnWeights, Glm5DenseMlpWeights, Glm5DsaAttnWeights, Glm5KdaAttnWeights,
    Glm5LayerWeights, Glm5MlpWeights, Glm5RouterWeights,
};
use smalltide_backend_cuda::{CudaBackend, Glm5DsaPagedSlice, Glm5KdaMultiSlice};
use smalltide_core::{ComputeBackend, DeviceBuf, Result, Stream};

/// Executes KDA linear attention (`x_norm [rows, H]` -> `out [rows, H]`). The updated state goes
/// to `state_out`, or back into `state` when that is `None`.
#[allow(clippy::too_many_arguments)]
pub fn forward_kda_attn(
    b: &CudaBackend,
    cfg: &Glm5Config,
    w: &Glm5KdaAttnWeights,
    state: &Glm5KdaLayerState,
    state_out: Option<Glm5KdaStateOut>,
    sc: &Glm5Scratch,
    out: DeviceBuf,
    x_norm: DeviceBuf,
    rows: usize,
    stream: Stream,
) -> Result<()> {
    let qkv_dim = cfg.linear_num_heads * cfg.linear_head_dim;
    let conv_out = state_out.map(|o| [o.q_conv, o.k_conv, o.v_conv]);
    if rows == 1 {
        // Fuse all 6 `x_norm` projections (`q, k, v, f_a, g_a, b`) into ONE multi-GEMV launch!
        let segs_in = [
            w.q_proj.to_segment(sc.kda_q, x_norm),
            w.k_proj.to_segment(sc.kda_k, x_norm),
            w.v_proj.to_segment(sc.kda_v, x_norm),
            w.f_a_proj.to_segment(sc.kda_fa, x_norm),
            w.g_a_proj.to_segment(sc.kda_ga, x_norm),
            w.b_proj.to_segment(sc.kda_beta, x_norm),
        ];
        b.gemv_multi(&segs_in, stream)?;

        // Fuse Q/K/V depthwise Conv1d + SiLU into ONE launch + fuse `f_b, g_b` into ONE launch!
        b.glm5_kda_conv1d_qkv_silu_to_f32(
            sc.kda_qc, state.q_conv_state, sc.kda_q, w.q_conv1d_f32,
            sc.kda_kc, state.k_conv_state, sc.kda_k, w.k_conv1d_f32,
            sc.kda_vc, state.v_conv_state, sc.kda_v, w.v_conv1d_f32,
            qkv_dim,
            1,
            conv_out,
            stream,
        )?;
        let segs_mid = [
            w.f_b_proj.to_segment(sc.kda_fb, sc.kda_fa),
            w.g_b_proj.to_segment(sc.kda_gb, sc.kda_ga),
        ];
        b.gemv_multi(&segs_mid, stream)?;
    } else if rows <= 8 {
        // Fast Tensor-Core / xstream batched verify (`rows = 2..=8`): group same-dtype segments!
        let segs_qkv = [
            w.q_proj.to_segment(sc.kda_q, x_norm),
            w.k_proj.to_segment(sc.kda_k, x_norm),
            w.v_proj.to_segment(sc.kda_v, x_norm),
        ];
        b.gemv_multi_rows_f32act(&segs_qkv, rows, stream)?;
        let segs_fab = [
            w.f_a_proj.to_segment(sc.kda_fa, x_norm),
            w.g_a_proj.to_segment(sc.kda_ga, x_norm),
            w.b_proj.to_segment(sc.kda_beta, x_norm),
        ];
        b.gemv_multi_rows_f32act(&segs_fab, rows, stream)?;
        b.glm5_kda_conv1d_qkv_silu_to_f32(
            sc.kda_qc, state.q_conv_state, sc.kda_q, w.q_conv1d_f32,
            sc.kda_kc, state.k_conv_state, sc.kda_k, w.k_conv1d_f32,
            sc.kda_vc, state.v_conv_state, sc.kda_v, w.v_conv1d_f32,
            qkv_dim,
            rows,
            conv_out,
            stream,
        )?;
        let segs_fgb = [
            w.f_b_proj.to_segment(sc.kda_fb, sc.kda_fa),
            w.g_b_proj.to_segment(sc.kda_gb, sc.kda_ga),
        ];
        b.gemv_multi_rows_f32act(&segs_fgb, rows, stream)?;
    } else {
        w.q_proj.apply(b, sc.kda_q, x_norm, rows, stream)?;
        w.k_proj.apply(b, sc.kda_k, x_norm, rows, stream)?;
        w.v_proj.apply(b, sc.kda_v, x_norm, rows, stream)?;
        b.glm5_kda_conv1d_qkv_silu_to_f32(
            sc.kda_qc, state.q_conv_state, sc.kda_q, w.q_conv1d_f32,
            sc.kda_kc, state.k_conv_state, sc.kda_k, w.k_conv1d_f32,
            sc.kda_vc, state.v_conv_state, sc.kda_v, w.v_conv1d_f32,
            qkv_dim,
            rows,
            conv_out,
            stream,
        )?;
        w.f_a_proj.apply(b, sc.kda_fa, x_norm, rows, stream)?;
        w.f_b_proj.apply(b, sc.kda_fb, sc.kda_fa, rows, stream)?;
        w.b_proj.apply(b, sc.kda_beta, x_norm, rows, stream)?;
        w.g_a_proj.apply(b, sc.kda_ga, x_norm, rows, stream)?;
        w.g_b_proj.apply(b, sc.kda_gb, sc.kda_ga, rows, stream)?;
    }

    b.glm5_kda_forget_gate_f32(
        sc.kda_g,
        Some(sc.kda_beta),
        sc.kda_fb,
        w.dt_bias_f32,
        w.a_log_f32,
        cfg.linear_num_heads,
        cfg.linear_head_dim,
        rows,
        cfg.linear_gate_lower_bound,
        stream,
    )?;

    b.glm5_kda_recurrent_to_f32(
        sc.kda_core,
        state.recurrent_state,
        sc.kda_qc,
        sc.kda_kc,
        sc.kda_vc,
        sc.kda_g,
        sc.kda_beta,
        cfg.linear_num_heads,
        rows,
        state_out.map(|o| o.recurrent),
        stream,
    )?;

    b.glm5_kda_gated_rmsnorm_f32(
        sc.kda_core,
        sc.kda_core,
        sc.kda_gb,
        w.o_norm_f32,
        cfg.linear_num_heads,
        rows,
        cfg.rms_norm_eps,
        stream,
    )?;

    w.o_proj.apply(b, out, sc.kda_core, rows, stream)
}

/// Executes DSA / MLA sparse attention (`x_norm [rows, H]` -> `out [rows, H]`),
/// appending new latent KV & KPool-4 entries starting at `pos_start`.
#[allow(clippy::too_many_arguments)]
pub fn forward_dsa_attn(
    b: &CudaBackend,
    cfg: &Glm5Config,
    w: &Glm5DsaAttnWeights,
    state: &Glm5DsaLayerState,
    sc: &Glm5Scratch,
    out: DeviceBuf,
    x_norm: DeviceBuf,
    pos_start: usize,
    rows: usize,
    override_index_topk: Option<usize>,
    tail_out: Option<Glm5DsaTailOut>,
    stream: Stream,
) -> Result<()> {
    let index_topk = override_index_topk.unwrap_or(cfg.index_topk);
    let kv_is_fp8 = state.kv_format == Glm5KvFormat::Fp8;

    if rows == 1 {
        // Fuse ALL 5 `x_norm` projections (`q_a, kv_a, idx_wk, idx_kpool_gate, idx_weights_proj`) into ONE launch!
        let segs_x = [
            w.q_a_proj.to_segment(sc.dsa_qa, x_norm),
            w.kv_a_proj_with_mqa.to_segment(sc.dsa_kv_a, x_norm),
            w.idx_wk.to_segment(sc.dsa_k_raw, x_norm),
            w.idx_kpool_gate.to_segment(sc.dsa_g_idx, x_norm),
            w.idx_weights_proj.to_segment(sc.dsa_w_idx, x_norm),
        ];
        b.gemv_multi(&segs_x, stream)?;
        b.rms_norm(sc.dsa_q_resid, sc.dsa_qa, w.q_a_layernorm_f32, 1, cfg.q_lora_rank, cfg.rms_norm_eps, stream)?;
        b.rms_norm(sc.dsa_kv_pass, sc.dsa_kv_a, w.kv_a_layernorm_f32, 1, cfg.kv_lora_rank, cfg.rms_norm_eps, stream)?;
        // Fuse `q_b` + `idx_wq_b` (both read `dsa_q_resid`!) into ONE launch!
        let segs_q = [
            w.q_b_proj.to_segment(sc.dsa_q_nope, sc.dsa_q_resid),
            w.idx_wq_b.to_segment(sc.dsa_q_idx, sc.dsa_q_resid),
        ];
        b.gemv_multi(&segs_q, stream)?;
    } else if rows <= 8 {
        let segs_qk = [
            w.q_a_proj.to_segment(sc.dsa_qa, x_norm),
            w.kv_a_proj_with_mqa.to_segment(sc.dsa_kv_a, x_norm),
        ];
        b.gemv_multi_rows_f32act(&segs_qk, rows, stream)?;
        let segs_idx = [
            w.idx_wk.to_segment(sc.dsa_k_raw, x_norm),
            w.idx_kpool_gate.to_segment(sc.dsa_g_idx, x_norm),
            w.idx_weights_proj.to_segment(sc.dsa_w_idx, x_norm),
        ];
        b.gemv_multi_rows_f32act(&segs_idx, rows, stream)?;
        b.rms_norm(sc.dsa_q_resid, sc.dsa_qa, w.q_a_layernorm_f32, rows, cfg.q_lora_rank, cfg.rms_norm_eps, stream)?;
        b.rms_norm(sc.dsa_kv_pass, sc.dsa_kv_a, w.kv_a_layernorm_f32, rows, cfg.kv_lora_rank, cfg.rms_norm_eps, stream)?;
        let segs_q = [
            w.q_b_proj.to_segment(sc.dsa_q_nope, sc.dsa_q_resid),
            w.idx_wq_b.to_segment(sc.dsa_q_idx, sc.dsa_q_resid),
        ];
        b.gemv_multi_rows_f32act(&segs_q, rows, stream)?;
    } else {
        // 1. Q LoRA + RMSNorm + Q_b
        w.q_a_proj.apply(b, sc.dsa_qa, x_norm, rows, stream)?;
        b.rms_norm(sc.dsa_q_resid, sc.dsa_qa, w.q_a_layernorm_f32, rows, cfg.q_lora_rank, cfg.rms_norm_eps, stream)?;
        w.q_b_proj.apply(b, sc.dsa_q_nope, sc.dsa_q_resid, rows, stream)?;

        // 2. KV LoRA + RMSNorm
        w.kv_a_proj_with_mqa.apply(b, sc.dsa_kv_a, x_norm, rows, stream)?;
        b.rms_norm(sc.dsa_kv_pass, sc.dsa_kv_a, w.kv_a_layernorm_f32, rows, cfg.kv_lora_rank, cfg.rms_norm_eps, stream)?;

        // 3. Indexer projections
        w.idx_wq_b.apply(b, sc.dsa_q_idx, sc.dsa_q_resid, rows, stream)?;
        w.idx_wk.apply(b, sc.dsa_k_raw, x_norm, rows, stream)?;
        w.idx_kpool_gate.apply(b, sc.dsa_g_idx, x_norm, rows, stream)?;
        w.idx_weights_proj.apply(b, sc.dsa_w_idx, x_norm, rows, stream)?;
    }

    b.glm5_dsa_kv_append_f32(
        state.kv_cache,
        state.kv_scales,
        sc.dsa_kv_pass,
        pos_start,
        rows,
        kv_is_fp8,
        stream,
    )?;
    b.glm5_layernorm_128_f32(
        sc.dsa_k_idx,
        sc.dsa_k_raw,
        w.idx_k_norm_w_f32,
        w.idx_k_norm_b_f32,
        rows,
        1e-6,
        stream,
    )?;
    b.glm5_dsa_kpool_append_to_f32(
        state.pool_keys_f16,
        state.tail_k,
        state.tail_g,
        sc.dsa_k_idx,
        sc.dsa_g_idx,
        w.idx_kpool_ape_f32,
        pos_start,
        rows,
        tail_out.map(|o| [o.tail_k, o.tail_g]),
        stream,
    )?;
    b.glm5_dsa_index_and_select(
        sc.dsa_topk_tokens,
        sc.dsa_topk_counts,
        sc.dsa_pool_scores,
        sc.dsa_q_idx,
        sc.dsa_w_idx,
        state.pool_keys_f16,
        pos_start,
        rows,
        sc.max_pools,
        index_topk,
        sc.topk_stride,
        stream,
    )?;

    // 4. MLA Weight Absorption: Q_abs = Q_nope @ W_K -> sparse latent attention -> O = O_lat @ W_V^T -> o_proj
    let (kv_b_buf, kv_b_sc) = w.kv_b_proj.raw_buf_and_scales();
    let kv_b_fp8 = w.kv_b_proj.is_fp8();
    b.glm5_mla_absorb_q_f32(
        sc.dsa_q_abs,
        sc.dsa_q_nope,
        kv_b_buf,
        kv_b_sc,
        cfg.num_attention_heads,
        rows,
        kv_b_fp8,
        stream,
    )?;
    let attn_scale = (cfg.qk_nope_head_dim as f32).powf(-0.5);
    b.glm5_mla_sparse_attn_f32(
        sc.dsa_o_lat,
        sc.dsa_q_abs,
        state.kv_cache,
        state.kv_scales,
        sc.dsa_topk_tokens,
        sc.dsa_topk_counts,
        cfg.num_attention_heads,
        rows,
        sc.topk_stride,
        kv_is_fp8,
        attn_scale,
        stream,
    )?;
    b.glm5_mla_expand_o_f32(
        sc.dsa_o_exp,
        sc.dsa_o_lat,
        kv_b_buf,
        kv_b_sc,
        cfg.num_attention_heads,
        rows,
        kv_b_fp8,
        stream,
    )?;
    w.o_proj.apply(b, out, sc.dsa_o_exp, rows, stream)
}

/// Multi-lane batched KDA linear attention: runs all shared dense projections once across
/// `total_rows`, and executes Conv1d + recurrence across all active lanes in ONE kernel launch each.
#[allow(clippy::too_many_arguments)]
pub fn forward_kda_attn_multi(
    b: &CudaBackend,
    cfg: &Glm5Config,
    w: &Glm5KdaAttnWeights,
    slices: &[Glm5KdaMultiSlice],
    sc: &Glm5Scratch,
    out: DeviceBuf,
    x_norm: DeviceBuf,
    total_rows: usize,
    stream: Stream,
) -> Result<()> {
    let qkv_dim = cfg.linear_num_heads * cfg.linear_head_dim;
    if total_rows <= 8 {
        let segs_qkv = [
            w.q_proj.to_segment(sc.kda_q, x_norm),
            w.k_proj.to_segment(sc.kda_k, x_norm),
            w.v_proj.to_segment(sc.kda_v, x_norm),
        ];
        b.gemv_multi_rows_f32act(&segs_qkv, total_rows, stream)?;
        let segs_fab = [
            w.f_a_proj.to_segment(sc.kda_fa, x_norm),
            w.g_a_proj.to_segment(sc.kda_ga, x_norm),
            w.b_proj.to_segment(sc.kda_beta, x_norm),
        ];
        b.gemv_multi_rows_f32act(&segs_fab, total_rows, stream)?;
        b.glm5_kda_conv1d_qkv_silu_multi_f32(
            sc.kda_qc, sc.kda_q, w.q_conv1d_f32,
            sc.kda_kc, sc.kda_k, w.k_conv1d_f32,
            sc.kda_vc, sc.kda_v, w.v_conv1d_f32,
            qkv_dim,
            slices,
            stream,
        )?;
        let segs_fgb = [
            w.f_b_proj.to_segment(sc.kda_fb, sc.kda_fa),
            w.g_b_proj.to_segment(sc.kda_gb, sc.kda_ga),
        ];
        b.gemv_multi_rows_f32act(&segs_fgb, total_rows, stream)?;
    } else if total_rows <= 16 {
        let segs_qkv = [
            w.q_proj.to_segment(sc.kda_q, x_norm),
            w.k_proj.to_segment(sc.kda_k, x_norm),
            w.v_proj.to_segment(sc.kda_v, x_norm),
        ];
        b.gemv_multi_rows(&segs_qkv, total_rows, stream)?;
        let segs_fab = [
            w.f_a_proj.to_segment(sc.kda_fa, x_norm),
            w.g_a_proj.to_segment(sc.kda_ga, x_norm),
            w.b_proj.to_segment(sc.kda_beta, x_norm),
        ];
        b.gemv_multi_rows(&segs_fab, total_rows, stream)?;
        b.glm5_kda_conv1d_qkv_silu_multi_f32(
            sc.kda_qc, sc.kda_q, w.q_conv1d_f32,
            sc.kda_kc, sc.kda_k, w.k_conv1d_f32,
            sc.kda_vc, sc.kda_v, w.v_conv1d_f32,
            qkv_dim,
            slices,
            stream,
        )?;
        let segs_fgb = [
            w.f_b_proj.to_segment(sc.kda_fb, sc.kda_fa),
            w.g_b_proj.to_segment(sc.kda_gb, sc.kda_ga),
        ];
        b.gemv_multi_rows(&segs_fgb, total_rows, stream)?;
    } else {
        w.q_proj.apply(b, sc.kda_q, x_norm, total_rows, stream)?;
        w.k_proj.apply(b, sc.kda_k, x_norm, total_rows, stream)?;
        w.v_proj.apply(b, sc.kda_v, x_norm, total_rows, stream)?;
        b.glm5_kda_conv1d_qkv_silu_multi_f32(
            sc.kda_qc, sc.kda_q, w.q_conv1d_f32,
            sc.kda_kc, sc.kda_k, w.k_conv1d_f32,
            sc.kda_vc, sc.kda_v, w.v_conv1d_f32,
            qkv_dim,
            slices,
            stream,
        )?;
        w.f_a_proj.apply(b, sc.kda_fa, x_norm, total_rows, stream)?;
        w.f_b_proj.apply(b, sc.kda_fb, sc.kda_fa, total_rows, stream)?;
        w.b_proj.apply(b, sc.kda_beta, x_norm, total_rows, stream)?;
        w.g_a_proj.apply(b, sc.kda_ga, x_norm, total_rows, stream)?;
        w.g_b_proj.apply(b, sc.kda_gb, sc.kda_ga, total_rows, stream)?;
    }

    b.glm5_kda_forget_gate_f32(
        sc.kda_g,
        Some(sc.kda_beta),
        sc.kda_fb,
        w.dt_bias_f32,
        w.a_log_f32,
        cfg.linear_num_heads,
        cfg.linear_head_dim,
        total_rows,
        cfg.linear_gate_lower_bound,
        stream,
    )?;

    b.glm5_kda_recurrent_multi_f32(
        sc.kda_core,
        sc.kda_qc,
        sc.kda_kc,
        sc.kda_vc,
        sc.kda_g,
        sc.kda_beta,
        cfg.linear_num_heads,
        slices,
        stream,
    )?;

    b.glm5_kda_gated_rmsnorm_f32(
        sc.kda_core,
        sc.kda_core,
        sc.kda_gb,
        w.o_norm_f32,
        cfg.linear_num_heads,
        total_rows,
        cfg.rms_norm_eps,
        stream,
    )?;

    w.o_proj.apply(b, out, sc.kda_core, total_rows, stream)
}

/// Unified paged single- or multi-lane DSA / MLA sparse attention across `slices` (`<= 8` lanes).
/// Shared dense projections and MLA latent attention run ONCE across all `total_rows`.
#[allow(clippy::too_many_arguments)]
pub fn forward_dsa_attn_paged_multi(
    b: &CudaBackend,
    cfg: &Glm5Config,
    w: &Glm5DsaAttnWeights,
    kv_pool: &Glm5KvPool,
    slices: &[Glm5DsaPagedSlice],
    sc: &Glm5Scratch,
    out: DeviceBuf,
    x_norm: DeviceBuf,
    total_rows: usize,
    override_index_topk: Option<usize>,
    stream: Stream,
) -> Result<()> {
    let index_topk = override_index_topk.unwrap_or(cfg.index_topk);
    let kv_is_fp8 = kv_pool.kv_format == Glm5KvFormat::Fp8;

    if total_rows == 1 {
        let segs_x = [
            w.q_a_proj.to_segment(sc.dsa_qa, x_norm),
            w.kv_a_proj_with_mqa.to_segment(sc.dsa_kv_a, x_norm),
            w.idx_wk.to_segment(sc.dsa_k_raw, x_norm),
            w.idx_kpool_gate.to_segment(sc.dsa_g_idx, x_norm),
            w.idx_weights_proj.to_segment(sc.dsa_w_idx, x_norm),
        ];
        b.gemv_multi(&segs_x, stream)?;
        b.rms_norm(sc.dsa_q_resid, sc.dsa_qa, w.q_a_layernorm_f32, 1, cfg.q_lora_rank, cfg.rms_norm_eps, stream)?;
        b.rms_norm(sc.dsa_kv_pass, sc.dsa_kv_a, w.kv_a_layernorm_f32, 1, cfg.kv_lora_rank, cfg.rms_norm_eps, stream)?;
        let segs_q = [
            w.q_b_proj.to_segment(sc.dsa_q_nope, sc.dsa_q_resid),
            w.idx_wq_b.to_segment(sc.dsa_q_idx, sc.dsa_q_resid),
        ];
        b.gemv_multi(&segs_q, stream)?;
    } else if total_rows <= 8 {
        let segs_qk = [
            w.q_a_proj.to_segment(sc.dsa_qa, x_norm),
            w.kv_a_proj_with_mqa.to_segment(sc.dsa_kv_a, x_norm),
        ];
        b.gemv_multi_rows_f32act(&segs_qk, total_rows, stream)?;
        let segs_idx = [
            w.idx_wk.to_segment(sc.dsa_k_raw, x_norm),
            w.idx_kpool_gate.to_segment(sc.dsa_g_idx, x_norm),
            w.idx_weights_proj.to_segment(sc.dsa_w_idx, x_norm),
        ];
        b.gemv_multi_rows_f32act(&segs_idx, total_rows, stream)?;
        b.rms_norm(sc.dsa_q_resid, sc.dsa_qa, w.q_a_layernorm_f32, total_rows, cfg.q_lora_rank, cfg.rms_norm_eps, stream)?;
        b.rms_norm(sc.dsa_kv_pass, sc.dsa_kv_a, w.kv_a_layernorm_f32, total_rows, cfg.kv_lora_rank, cfg.rms_norm_eps, stream)?;
        // Split FP8 `q_b_proj` (WMMA N8) from BF16 `idx_wq_b` (xstream) so neither falls back to scalar `gemv_multi_rows`!
        w.q_b_proj.apply(b, sc.dsa_q_nope, sc.dsa_q_resid, total_rows, stream)?;
        w.idx_wq_b.apply(b, sc.dsa_q_idx, sc.dsa_q_resid, total_rows, stream)?;
    } else if total_rows <= 16 {
        let segs_qk = [
            w.q_a_proj.to_segment(sc.dsa_qa, x_norm),
            w.kv_a_proj_with_mqa.to_segment(sc.dsa_kv_a, x_norm),
        ];
        b.gemv_multi_rows(&segs_qk, total_rows, stream)?;
        let segs_idx = [
            w.idx_wk.to_segment(sc.dsa_k_raw, x_norm),
            w.idx_kpool_gate.to_segment(sc.dsa_g_idx, x_norm),
            w.idx_weights_proj.to_segment(sc.dsa_w_idx, x_norm),
        ];
        b.gemv_multi_rows(&segs_idx, total_rows, stream)?;
        b.rms_norm(sc.dsa_q_resid, sc.dsa_qa, w.q_a_layernorm_f32, total_rows, cfg.q_lora_rank, cfg.rms_norm_eps, stream)?;
        b.rms_norm(sc.dsa_kv_pass, sc.dsa_kv_a, w.kv_a_layernorm_f32, total_rows, cfg.kv_lora_rank, cfg.rms_norm_eps, stream)?;
        w.q_b_proj.apply(b, sc.dsa_q_nope, sc.dsa_q_resid, total_rows, stream)?;
        w.idx_wq_b.apply(b, sc.dsa_q_idx, sc.dsa_q_resid, total_rows, stream)?;
    } else {
        w.q_a_proj.apply(b, sc.dsa_qa, x_norm, total_rows, stream)?;
        b.rms_norm(sc.dsa_q_resid, sc.dsa_qa, w.q_a_layernorm_f32, total_rows, cfg.q_lora_rank, cfg.rms_norm_eps, stream)?;
        w.q_b_proj.apply(b, sc.dsa_q_nope, sc.dsa_q_resid, total_rows, stream)?;

        w.kv_a_proj_with_mqa.apply(b, sc.dsa_kv_a, x_norm, total_rows, stream)?;
        b.rms_norm(sc.dsa_kv_pass, sc.dsa_kv_a, w.kv_a_layernorm_f32, total_rows, cfg.kv_lora_rank, cfg.rms_norm_eps, stream)?;

        w.idx_wq_b.apply(b, sc.dsa_q_idx, sc.dsa_q_resid, total_rows, stream)?;
        w.idx_wk.apply(b, sc.dsa_k_raw, x_norm, total_rows, stream)?;
        w.idx_kpool_gate.apply(b, sc.dsa_g_idx, x_norm, total_rows, stream)?;
        w.idx_weights_proj.apply(b, sc.dsa_w_idx, x_norm, total_rows, stream)?;
    }

    b.glm5_dsa_kv_append_paged_multi_f32(
        kv_pool.kv_cache,
        kv_pool.kv_scales,
        sc.dsa_kv_pass,
        kv_is_fp8,
        slices,
        total_rows,
        stream,
    )?;
    b.glm5_layernorm_128_f32(
        sc.dsa_k_idx,
        sc.dsa_k_raw,
        w.idx_k_norm_w_f32,
        w.idx_k_norm_b_f32,
        total_rows,
        1e-6,
        stream,
    )?;
    b.glm5_dsa_kpool_append_paged_multi_f32(
        kv_pool.pool_keys_f16,
        sc.dsa_k_idx,
        sc.dsa_g_idx,
        w.idx_kpool_ape_f32,
        slices,
        total_rows,
        stream,
    )?;
    b.glm5_dsa_index_and_select_paged_multi(
        sc.dsa_topk_tokens,
        sc.dsa_topk_counts,
        sc.dsa_pool_scores,
        sc.dsa_q_idx,
        sc.dsa_w_idx,
        kv_pool.pool_keys_f16,
        slices,
        total_rows,
        sc.max_pools,
        index_topk,
        sc.topk_stride,
        stream,
    )?;

    let (kv_b_buf, kv_b_sc) = w.kv_b_proj.raw_buf_and_scales();
    let kv_b_fp8 = w.kv_b_proj.is_fp8();
    b.glm5_mla_absorb_q_f32(
        sc.dsa_q_abs,
        sc.dsa_q_nope,
        kv_b_buf,
        kv_b_sc,
        cfg.num_attention_heads,
        total_rows,
        kv_b_fp8,
        stream,
    )?;
    let attn_scale = (cfg.qk_nope_head_dim as f32).powf(-0.5);
    b.glm5_mla_sparse_attn_f32(
        sc.dsa_o_lat,
        sc.dsa_q_abs,
        kv_pool.kv_cache,
        kv_pool.kv_scales,
        sc.dsa_topk_tokens,
        sc.dsa_topk_counts,
        cfg.num_attention_heads,
        total_rows,
        sc.topk_stride,
        kv_is_fp8,
        attn_scale,
        stream,
    )?;
    b.glm5_mla_expand_o_f32(
        sc.dsa_o_exp,
        sc.dsa_o_lat,
        kv_b_buf,
        kv_b_sc,
        cfg.num_attention_heads,
        total_rows,
        kv_b_fp8,
        stream,
    )?;
    w.o_proj.apply(b, out, sc.dsa_o_exp, total_rows, stream)
}

/// Executes a dense or shared clamped SwiGLU MLP (`x_norm [rows, H]` -> `out [rows, H]`).
pub fn forward_dense_mlp(
    b: &CudaBackend,
    cfg: &Glm5Config,
    w: &Glm5DenseMlpWeights,
    sc: &Glm5Scratch,
    out: DeviceBuf,
    x_norm: DeviceBuf,
    rows: usize,
    stream: Stream,
) -> Result<()> {
    let inter = w.gate_proj.n_rows();
    if rows == 1 {
        let segs = [
            w.gate_proj.to_segment(sc.mlp_gate, x_norm),
            w.up_proj.to_segment(sc.mlp_up, x_norm),
        ];
        b.gemv_multi(&segs, stream)?;
    } else if rows <= 8 {
        let segs = [
            w.gate_proj.to_segment(sc.mlp_gate, x_norm),
            w.up_proj.to_segment(sc.mlp_up, x_norm),
        ];
        b.gemv_multi_rows_f32act(&segs, rows, stream)?;
    } else if rows <= 16 {
        let segs = [
            w.gate_proj.to_segment(sc.mlp_gate, x_norm),
            w.up_proj.to_segment(sc.mlp_up, x_norm),
        ];
        b.gemv_multi_rows(&segs, rows, stream)?;
    } else {
        w.gate_proj.apply(b, sc.mlp_gate, x_norm, rows, stream)?;
        w.up_proj.apply(b, sc.mlp_up, x_norm, rows, stream)?;
    }
    b.glm5_swiglu_clamp_f32(sc.mlp_mid, sc.mlp_gate, sc.mlp_up, rows * inter, cfg.swiglu_limit, stream)?;
    w.down_proj.apply(b, out, sc.mlp_mid, rows, stream)
}

/// Executes the strict-FP32 `noaux_tc` sigmoid router -> writes `sc.topk_ids [rows, 8]` & `sc.topk_weights [rows, 8]`.
pub fn forward_router(
    b: &CudaBackend,
    cfg: &Glm5Config,
    w: &Glm5RouterWeights,
    sc: &Glm5Scratch,
    x_norm: DeviceBuf,
    rows: usize,
    stream: Stream,
) -> Result<()> {
    w.gate_weight_f32.apply(b, sc.router_logits, x_norm, rows, stream)?;
    b.glm5_router_noaux_tc_f32(
        sc.topk_ids,
        sc.topk_weights,
        sc.router_logits,
        w.e_score_bias_f32,
        cfg.n_routed_experts,
        cfg.num_experts_per_tok,
        rows,
        cfg.routed_scaling_factor,
        cfg.norm_topk_prob,
        stream,
    )
}

/// Executes a full GLM-5.3-Flash dense decoder layer (`L0..2`: mHC -> KDA -> mHC mix -> mHC -> Dense MLP -> mHC mix).
#[allow(clippy::too_many_arguments)]
pub fn forward_dense_layer(
    b: &CudaBackend,
    cfg: &Glm5Config,
    layer: &Glm5LayerWeights,
    kda_state: Option<&Glm5KdaLayerState>,
    dsa_state: Option<&Glm5DsaLayerState>,
    sc: &Glm5Scratch,
    pos_start: usize,
    rows: usize,
    stream: Stream,
) -> Result<()> {
    // 1. Attention mHC pre -> input_layernorm -> KDA/DSA -> mHC mix
    b.glm5_mhc_pre_f32(
        sc.x_collapsed,
        sc.mhc_coeffs,
        sc.streams,
        layer.hc_attn.fn_bf16,
        layer.hc_attn.base_f32,
        layer.hc_attn.scale_f32,
        cfg.hidden_size,
        rows,
        cfg.rms_norm_eps,
        cfg.hc_eps,
        cfg.hc_sinkhorn_iters,
        stream,
    )?;
    b.rms_norm(sc.x_norm, sc.x_collapsed, layer.input_layernorm_f32, rows, cfg.hidden_size, cfg.rms_norm_eps, stream)?;
    match &layer.attn {
        Glm5AttnWeights::Kda(w) => {
            forward_kda_attn(b, cfg, w, kda_state.expect("KDA state"), None, sc, sc.block_out, sc.x_norm, rows, stream)?;
        }
        Glm5AttnWeights::Dsa(w) => {
            forward_dsa_attn(b, cfg, w, dsa_state.expect("DSA state"), sc, sc.block_out, sc.x_norm, pos_start, rows, None, None, stream)?;
        }
    }
    b.glm5_mhc_mix_f32(sc.streams, sc.streams, sc.block_out, sc.mhc_coeffs, cfg.hidden_size, rows, stream)?;

    // 2. FFN mHC pre -> post_attention_layernorm -> Dense MLP -> mHC mix
    b.glm5_mhc_pre_f32(
        sc.x_collapsed,
        sc.mhc_coeffs,
        sc.streams,
        layer.hc_ffn.fn_bf16,
        layer.hc_ffn.base_f32,
        layer.hc_ffn.scale_f32,
        cfg.hidden_size,
        rows,
        cfg.rms_norm_eps,
        cfg.hc_eps,
        cfg.hc_sinkhorn_iters,
        stream,
    )?;
    b.rms_norm(
        sc.x_norm,
        sc.x_collapsed,
        layer.post_attention_layernorm_f32,
        rows,
        cfg.hidden_size,
        cfg.rms_norm_eps,
        stream,
    )?;
    match &layer.mlp {
        Glm5MlpWeights::Dense(w) => {
            forward_dense_mlp(b, cfg, w, sc, sc.block_out, sc.x_norm, rows, stream)?;
        }
        Glm5MlpWeights::MoE { shared, .. } => {
            // Caller uses `forward_moe_layer` when routed experts are attached; shared-only fallback here
            forward_dense_mlp(b, cfg, shared, sc, sc.block_out, sc.x_norm, rows, stream)?;
        }
    }
    b.glm5_mhc_mix_f32(sc.streams, sc.streams, sc.block_out, sc.mhc_coeffs, cfg.hidden_size, rows, stream)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::{DensePrecision, ShardedSafetensorsLoader};
    use smalltide_core::QueueKind;
    use std::path::Path;

    fn read_f32_bin(path: &Path) -> Vec<f32> {
        let bytes = std::fs::read(path).unwrap();
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn read_u32_bin(path: &Path) -> Vec<u32> {
        let bytes = std::fs::read(path).unwrap();
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn rel_l2(a: &[f32], b: &[f32]) -> (f64, f32) {
        assert_eq!(a.len(), b.len());
        let mut err2 = 0.0f64;
        let mut ref2 = 0.0f64;
        let mut max_abs = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = (x - y).abs();
            if d > max_abs {
                max_abs = d;
            }
            err2 += (d as f64) * (d as f64);
            ref2 += (y as f64) * (y as f64);
        }
        (err2.sqrt() / ref2.sqrt().max(1e-12), max_abs)
    }

    fn upload_f32(b: &CudaBackend, dst: DeviceBuf, data: &[f32], stream: Stream) {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        let p = b.alloc_pinned(bytes.len()).unwrap();
        unsafe {
            b.pinned_as_mut_slice(p).unwrap()[..bytes.len()].copy_from_slice(bytes);
        }
        b.memcpy_h2d_async(dst, 0, p, 0, bytes.len(), stream).unwrap();
        b.sync_stream(stream).unwrap();
        b.free_pinned(p).unwrap();
    }

    fn download_f32(b: &CudaBackend, src: DeviceBuf, len: usize, stream: Stream) -> Vec<f32> {
        let mut bytes = vec![0u8; len * 4];
        b.memcpy_d2h_sync(&mut bytes, src, 0, stream).unwrap();
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[test]
    fn layer0_kda_mhc_dense_matches_pytorch_golden_prefill_plus_decode() {
        let model_dir = Path::new(r"D:\models\GLM-5.3-Flash-EXL3-4bpw");
        let golden_dir = Path::new(
            r"C:\Users\raspb\.gemini\antigravity\brain\949ed5cc-5c28-4b9a-b692-358ce71cd185\scratch\glm5_ref\golden",
        );
        if !model_dir.join("model-00002-of-00083.safetensors").exists() || !golden_dir.join("l0_out_streams.f32").exists() {
            return;
        }
        let Ok(b) = CudaBackend::new(0) else {
            return;
        };
        let stream = b.create_stream(QueueKind::Compute).unwrap();
        let cfg = Glm5Config::from_model_dir(model_dir).unwrap();
        let mut loader = ShardedSafetensorsLoader::open(model_dir).unwrap();
        let l0 = loader.load_layer(&b, &cfg, 0, DensePrecision::Bf16, stream).unwrap();
        let kda_state = Glm5KdaLayerState::alloc(&b, &cfg, stream).unwrap();
        let sc = Glm5Scratch::alloc(&b, &cfg, 8, 64).unwrap();

        let emb = read_f32_bin(&golden_dir.join("l0_embed.f32")); // [6, 4096]
        let ref_out = read_f32_bin(&golden_dir.join("l0_out_streams.f32")); // [6, 4, 4096]

        // Step A: Prefill tokens 0..5 (rows = 5)
        let d_emb = b.alloc_device(6 * cfg.hidden_size * 4).unwrap();
        upload_f32(&b, d_emb, &emb[..5 * cfg.hidden_size], stream);
        b.glm5_mhc_expand_init_f32(sc.streams, d_emb, cfg.hidden_size, 5, stream).unwrap();
        forward_dense_layer(&b, &cfg, &l0, Some(&kda_state), None, &sc, 0, 5, stream).unwrap();
        b.sync_stream(stream).unwrap();
        let out_prefill = download_f32(&b, sc.streams, 5 * 4 * cfg.hidden_size, stream);

        // Step B: Incremental single-token decode for token 5 (rows = 1), reusing KDA conv + recurrent state!
        upload_f32(&b, d_emb, &emb[5 * cfg.hidden_size..6 * cfg.hidden_size], stream);
        b.glm5_mhc_expand_init_f32(sc.streams, d_emb, cfg.hidden_size, 1, stream).unwrap();
        forward_dense_layer(&b, &cfg, &l0, Some(&kda_state), None, &sc, 5, 1, stream).unwrap();
        b.sync_stream(stream).unwrap();
        let out_decode = download_f32(&b, sc.streams, 4 * cfg.hidden_size, stream);

        let (rel_pre, max_pre) = rel_l2(&out_prefill, &ref_out[..5 * 4 * cfg.hidden_size]);
        let (rel_dec, max_dec) = rel_l2(&out_decode, &ref_out[5 * 4 * cfg.hidden_size..]);
        eprintln!(
            "[GLM-5.3-Flash Layer 0 KDA+mHC+Dense BF16] prefill(5): rel_err={rel_pre:.2e} max_abs={max_pre:.2e} | decode(1): rel_err={rel_dec:.2e} max_abs={max_dec:.2e}"
        );
        // Prefill uses BF16 Tensor Core GEMM (~2e-3 BF16 activation precision); decode uses FP32 GEMV (~1e-4)
        assert!(rel_pre < 5e-3, "Layer 0 prefill mismatch: rel={rel_pre} max={max_pre}");
        assert!(rel_dec < 2e-4, "Layer 0 decode mismatch: rel={rel_dec} max={max_dec}");

        // Also verify DensePrecision::Fp8 on Layer 0 (used on 96 GB workstation to leave ~79 GiB VRAM for EXL3!)
        let l0_fp8 = loader.load_layer(&b, &cfg, 0, DensePrecision::Fp8, stream).unwrap();
        kda_state.reset(&b, stream).unwrap();
        upload_f32(&b, d_emb, &emb[..5 * cfg.hidden_size], stream);
        b.glm5_mhc_expand_init_f32(sc.streams, d_emb, cfg.hidden_size, 5, stream).unwrap();
        forward_dense_layer(&b, &cfg, &l0_fp8, Some(&kda_state), None, &sc, 0, 5, stream).unwrap();
        upload_f32(&b, d_emb, &emb[5 * cfg.hidden_size..6 * cfg.hidden_size], stream);
        b.glm5_mhc_expand_init_f32(sc.streams, d_emb, cfg.hidden_size, 1, stream).unwrap();
        forward_dense_layer(&b, &cfg, &l0_fp8, Some(&kda_state), None, &sc, 5, 1, stream).unwrap();
        b.sync_stream(stream).unwrap();
        let out_fp8_dec = download_f32(&b, sc.streams, 4 * cfg.hidden_size, stream);
        let (rel_fp8, _) = rel_l2(&out_fp8_dec, &ref_out[5 * 4 * cfg.hidden_size..]);
        eprintln!("[GLM-5.3-Flash Layer 0 KDA+mHC+Dense FP8]  decode(1): rel_err={rel_fp8:.2e}");
        assert!(rel_fp8 < 3e-2, "Layer 0 FP8 dense mismatch: rel={rel_fp8}");
    }

    #[test]
    fn layer3_dsa_kpool_router_shared_matches_pytorch_golden() {
        let model_dir = Path::new(r"D:\models\GLM-5.3-Flash-EXL3-4bpw");
        let golden_dir = Path::new(
            r"C:\Users\raspb\.gemini\antigravity\brain\949ed5cc-5c28-4b9a-b692-358ce71cd185\scratch\glm5_ref\golden",
        );
        if !model_dir.join("model-00005-of-00083.safetensors").exists() || !golden_dir.join("l3_dsa_out_sparse8.f32").exists() {
            return;
        }
        let Ok(b) = CudaBackend::new(0) else {
            return;
        };
        let stream = b.create_stream(QueueKind::Compute).unwrap();
        let cfg = Glm5Config::from_model_dir(model_dir).unwrap();
        let mut loader = ShardedSafetensorsLoader::open(model_dir).unwrap();
        let l3 = loader.load_layer(&b, &cfg, 3, DensePrecision::Bf16, stream).unwrap();
        let sc = Glm5Scratch::alloc(&b, &cfg, 24, 64).unwrap();

        let x3_in = read_f32_bin(&golden_dir.join("l3_x_in.f32")); // [21, 4096]
        let ref_dsa_full = read_f32_bin(&golden_dir.join("l3_dsa_out_full.f32"));
        let ref_dsa_sparse8 = read_f32_bin(&golden_dir.join("l3_dsa_out_sparse8.f32"));
        let ref_shared = read_f32_bin(&golden_dir.join("l3_shared_out.f32"));
        let ref_topk_ids = read_u32_bin(&golden_dir.join("l3_topk_ids.u32"));
        let ref_topk_wts = read_f32_bin(&golden_dir.join("l3_topk_weights.f32"));

        let s3 = 21usize;
        let d_x = b.alloc_device(s3 * cfg.hidden_size * 4).unwrap();
        upload_f32(&b, d_x, &x3_in, stream);
        b.rms_norm(sc.x_norm, d_x, l3.input_layernorm_f32, s3, cfg.hidden_size, cfg.rms_norm_eps, stream).unwrap();

        let Glm5AttnWeights::Dsa(ref dsa_w) = l3.attn else {
            panic!("Layer 3 must be DSA");
        };

        // Test 1: Exact FP16 KV cache, full visibility (17-token prefill + 4-token incremental decode!)
        let st_fp16 = Glm5DsaLayerState::alloc(&b, &cfg, 64, Glm5KvFormat::Fp16, stream).unwrap();
        forward_dsa_attn(&b, &cfg, dsa_w, &st_fp16, &sc, sc.block_out, sc.x_norm, 0, 17, Some(2048), None, stream).unwrap();
        b.sync_stream(stream).unwrap();
        let out_full_pre = download_f32(&b, sc.block_out, 17 * cfg.hidden_size, stream);

        // Incremental 4 tokens (17..21) using a slice buffer
        let d_x_tail = b.alloc_device(4 * cfg.hidden_size * 4).unwrap();
        upload_f32(&b, d_x_tail, &x3_in[17 * cfg.hidden_size..], stream);
        let d_x_tail_ln = b.alloc_device(4 * cfg.hidden_size * 4).unwrap();
        b.rms_norm(d_x_tail_ln, d_x_tail, l3.input_layernorm_f32, 4, cfg.hidden_size, cfg.rms_norm_eps, stream).unwrap();
        forward_dsa_attn(&b, &cfg, dsa_w, &st_fp16, &sc, sc.block_out, d_x_tail_ln, 17, 4, Some(2048), None, stream).unwrap();
        b.sync_stream(stream).unwrap();
        let out_full_dec = download_f32(&b, sc.block_out, 4 * cfg.hidden_size, stream);

        let mut out_full = out_full_pre;
        out_full.extend_from_slice(&out_full_dec);
        let (rel_full, _) = rel_l2(&out_full, &ref_dsa_full);

        // Test 2: Sparse KPool-4 selection (test_topk = 8 -> top 2 of 5 pools + 1 tail token!) on FP16 KV
        let st_sp_fp16 = Glm5DsaLayerState::alloc(&b, &cfg, 64, Glm5KvFormat::Fp16, stream).unwrap();
        forward_dsa_attn(&b, &cfg, dsa_w, &st_sp_fp16, &sc, sc.block_out, sc.x_norm, 0, s3, Some(8), None, stream).unwrap();
        b.sync_stream(stream).unwrap();
        let out_sp16 = download_f32(&b, sc.block_out, s3 * cfg.hidden_size, stream);
        let (rel_sp16, _) = rel_l2(&out_sp16, &ref_dsa_sparse8);

        // Test 3: Sparse KPool-4 selection (test_topk = 8) on FP8 KV cache!
        let st_sp_fp8 = Glm5DsaLayerState::alloc(&b, &cfg, 64, Glm5KvFormat::Fp8, stream).unwrap();
        forward_dsa_attn(&b, &cfg, dsa_w, &st_sp_fp8, &sc, sc.block_out, sc.x_norm, 0, s3, Some(8), None, stream).unwrap();
        b.sync_stream(stream).unwrap();
        let out_sp8 = download_f32(&b, sc.block_out, s3 * cfg.hidden_size, stream);
        let (rel_sp8, _) = rel_l2(&out_sp8, &ref_dsa_sparse8);

        // Test 4: Router noaux_tc + Shared MLP
        let Glm5MlpWeights::MoE { ref router, ref shared } = l3.mlp else {
            panic!("Layer 3 must be MoE");
        };
        forward_router(&b, &cfg, router, &sc, sc.x_norm, s3, stream).unwrap();
        forward_dense_mlp(&b, &cfg, shared, &sc, sc.block_out, sc.x_norm, s3, stream).unwrap();
        b.sync_stream(stream).unwrap();

        let mut ids_bytes = vec![0u8; s3 * 8 * 4];
        b.memcpy_d2h_sync(&mut ids_bytes, sc.topk_ids, 0, stream).unwrap();
        let got_ids: Vec<u32> = ids_bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let got_wts = download_f32(&b, sc.topk_weights, s3 * 8, stream);
        let got_shared = download_f32(&b, sc.block_out, s3 * cfg.hidden_size, stream);

        let (rel_wts, _) = rel_l2(&got_wts, &ref_topk_wts);
        let (rel_shared, _) = rel_l2(&got_shared, &ref_shared);
        let mut exact_id_matches = 0usize;
        for (a, b) in got_ids.iter().zip(ref_topk_ids.iter()) {
            if a == b {
                exact_id_matches += 1;
            }
        }

        // Test 2b: Incremental 20-token prefill + single-token (rows=1) sparse8 decode on token 20!
        let st_sp1 = Glm5DsaLayerState::alloc(&b, &cfg, 64, Glm5KvFormat::Fp16, stream).unwrap();
        forward_dsa_attn(&b, &cfg, dsa_w, &st_sp1, &sc, sc.block_out, sc.x_norm, 0, 20, Some(8), None, stream).unwrap();
        let d_x20 = b.alloc_device(cfg.hidden_size * 4).unwrap();
        let d_x20_ln = b.alloc_device(cfg.hidden_size * 4).unwrap();
        upload_f32(&b, d_x20, &x3_in[20 * cfg.hidden_size..], stream);
        b.rms_norm(d_x20_ln, d_x20, l3.input_layernorm_f32, 1, cfg.hidden_size, cfg.rms_norm_eps, stream).unwrap();
        forward_dsa_attn(&b, &cfg, dsa_w, &st_sp1, &sc, sc.block_out, d_x20_ln, 20, 1, Some(8), None, stream).unwrap();
        b.sync_stream(stream).unwrap();
        let out_sp1 = download_f32(&b, sc.block_out, cfg.hidden_size, stream);
        let (rel_sp1, max_sp1) = rel_l2(&out_sp1, &ref_dsa_sparse8[20 * cfg.hidden_size..]);

        eprintln!(
            "[GLM-5.3-Flash Layer 3 DSA/MLA+KPool4+Router+Shared] full_fp16={rel_full:.2e} | sparse8_fp16={rel_sp16:.2e} | sparse8_dec1_fp16={rel_sp1:.2e} (max={max_sp1:.2e}) | sparse8_fp8_kv={rel_sp8:.2e} | router_ids={exact_id_matches}/{} wts={rel_wts:.2e} | shared={rel_shared:.2e}",
            s3 * 8
        );
        assert!(rel_full < 5e-3, "Layer 3 DSA full mismatch: {rel_full}");
        assert!(rel_sp16 < 5e-3, "Layer 3 DSA sparse8 FP16 mismatch: {rel_sp16}");
        assert!(rel_sp1 < 2e-3, "Layer 3 DSA sparse8 decode(1) FP16 mismatch: {rel_sp1}");
        assert!(rel_sp8 < 4e-2, "Layer 3 DSA sparse8 FP8 KV mismatch: {rel_sp8}");
        assert_eq!(exact_id_matches, s3 * 8, "Router topk_ids mismatch!");
        assert!(rel_wts < 1e-5, "Router topk_weights mismatch: {rel_wts}");
        assert!(rel_shared < 5e-3, "Shared MLP mismatch: {rel_shared}");
    }
}

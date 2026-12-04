//! GPU inference state & reusable scratch buffers for GLM-5.3-Flash.

use crate::config::Glm5Config;
use smalltide_backend_cuda::CudaBackend;
use smalltide_core::{ComputeBackend, DeviceBuf, Result, Stream};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Glm5KvFormat {
    /// FP8 E4M3FN latent KV cache (`512 B/tok/layer` + `4 B` scale -> `1.85 GiB` @ 327K across 11 DSA layers).
    Fp8,
    /// Exact FP16 latent KV cache (`1024 B/tok/layer` -> `3.67 GiB` @ 327K across 11 DSA layers).
    Fp16,
}

/// Where a pass writes a KDA layer's updated state instead of in place. A verify pass uses it so
/// the committed state stays intact until the accepted rows are known (no snapshot copies).
#[derive(Clone, Copy)]
pub struct Glm5KdaStateOut {
    pub recurrent: DeviceBuf,
    pub q_conv: DeviceBuf,
    pub k_conv: DeviceBuf,
    pub v_conv: DeviceBuf,
}

/// Where a pass writes a DSA layer's updated KPool tails instead of in place.
#[derive(Clone, Copy)]
pub struct Glm5DsaTailOut {
    pub tail_k: DeviceBuf,
    pub tail_g: DeviceBuf,
}

/// Recurrent state for one KDA linear-attention layer (`~4.3 MiB` fixed, independent of context length!).
pub struct Glm5KdaLayerState {
    pub q_conv_state: DeviceBuf,    // [3, 8192] f32
    pub k_conv_state: DeviceBuf,    // [3, 8192] f32
    pub v_conv_state: DeviceBuf,    // [3, 8192] f32
    pub recurrent_state: DeviceBuf, // [64, 128, 128] f32
    qkv_dim: usize,
    rec_elems: usize,
}

impl Glm5KdaLayerState {
    pub fn alloc(b: &CudaBackend, cfg: &Glm5Config, stream: Stream) -> Result<Self> {
        let qkv_dim = cfg.linear_num_heads * cfg.linear_head_dim;
        let conv_bytes = 3 * qkv_dim * 4;
        let rec_elems = cfg.linear_num_heads * cfg.linear_head_dim * cfg.linear_head_dim;
        let s = Self {
            q_conv_state: b.alloc_device(conv_bytes)?,
            k_conv_state: b.alloc_device(conv_bytes)?,
            v_conv_state: b.alloc_device(conv_bytes)?,
            recurrent_state: b.alloc_device(rec_elems * 4)?,
            qkv_dim,
            rec_elems,
        };
        s.reset(b, stream)?;
        Ok(s)
    }

    pub fn reset(&self, b: &CudaBackend, stream: Stream) -> Result<()> {
        b.zero_f32(self.q_conv_state, 3 * self.qkv_dim, stream)?;
        b.zero_f32(self.k_conv_state, 3 * self.qkv_dim, stream)?;
        b.zero_f32(self.v_conv_state, 3 * self.qkv_dim, stream)?;
        b.zero_f32(self.recurrent_state, self.rec_elems, stream)?;
        Ok(())
    }
}

/// Per-lane KPool-4 incomplete tail state for one DSA/MLA attention layer (`4 KiB` VRAM;
/// latent KV and completed KPool-4 keys live in the shared `Glm5KvPool`).
pub struct Glm5DsaTailState {
    pub tail_k: DeviceBuf, // [4, 128] f32
    pub tail_g: DeviceBuf, // [4, 128] f32
}

impl Glm5DsaTailState {
    pub fn alloc(b: &CudaBackend, cfg: &Glm5Config, stream: Stream) -> Result<Self> {
        let bytes = cfg.index_kpool * cfg.index_head_dim * 4;
        let s = Self {
            tail_k: b.alloc_device(bytes)?,
            tail_g: b.alloc_device(bytes)?,
        };
        s.reset(b, cfg, stream)?;
        Ok(s)
    }

    pub fn reset(&self, b: &CudaBackend, cfg: &Glm5Config, stream: Stream) -> Result<()> {
        b.zero_f32(self.tail_k, cfg.index_kpool * cfg.index_head_dim, stream)?;
        b.zero_f32(self.tail_g, cfg.index_kpool * cfg.index_head_dim, stream)?;
        Ok(())
    }
}

/// Compressed latent KV + KPool-4 indexer state for one DSA/MLA attention layer.
pub struct Glm5DsaLayerState {
    pub kv_format: Glm5KvFormat,
    pub max_ctx: usize,
    pub max_pools: usize,
    pub kv_cache: DeviceBuf,            // [max_ctx, 512] u8 (FP8) or u16 (FP16)
    pub kv_scales: Option<DeviceBuf>,   // [max_ctx] f32 (only for FP8)
    pub pool_keys_f16: DeviceBuf,       // [max_pools, 128] u16
    pub tail_k: DeviceBuf,              // [4, 128] f32
    pub tail_g: DeviceBuf,              // [4, 128] f32
}

impl Glm5DsaLayerState {
    pub fn alloc(
        b: &CudaBackend,
        cfg: &Glm5Config,
        max_ctx: usize,
        kv_format: Glm5KvFormat,
        stream: Stream,
    ) -> Result<Self> {
        let max_pools = (max_ctx + cfg.index_kpool - 1) / cfg.index_kpool;
        let kv_elem_bytes = match kv_format {
            Glm5KvFormat::Fp8 => 1,
            Glm5KvFormat::Fp16 => 2,
        };
        let kv_cache = b.alloc_device(max_ctx * cfg.kv_lora_rank * kv_elem_bytes)?;
        let kv_scales = match kv_format {
            Glm5KvFormat::Fp8 => Some(b.alloc_device(max_ctx * 4)?),
            Glm5KvFormat::Fp16 => None,
        };
        let pool_keys_f16 = b.alloc_device(max_pools.max(1) * cfg.index_head_dim * 2)?;
        let tail_k = b.alloc_device(cfg.index_kpool * cfg.index_head_dim * 4)?;
        let tail_g = b.alloc_device(cfg.index_kpool * cfg.index_head_dim * 4)?;
        let s = Self {
            kv_format,
            max_ctx,
            max_pools: max_pools.max(1),
            kv_cache,
            kv_scales,
            pool_keys_f16,
            tail_k,
            tail_g,
        };
        s.reset(b, cfg, stream)?;
        Ok(s)
    }

    pub fn reset(&self, b: &CudaBackend, cfg: &Glm5Config, stream: Stream) -> Result<()> {
        b.zero_f32(self.tail_k, cfg.index_kpool * cfg.index_head_dim, stream)?;
        b.zero_f32(self.tail_g, cfg.index_kpool * cfg.index_head_dim, stream)?;
        Ok(())
    }
}

/// Reusable GPU scratch buffers sized for up to `max_batch_rows` tokens in one forward call.
pub struct Glm5Scratch {
    pub max_rows: usize,
    pub max_pools: usize,
    pub topk_stride: usize,
    // mHC & layer hidden buffers
    pub streams: DeviceBuf,       // [R, 4, H]
    pub streams_alt: DeviceBuf,   // [R, 4, H] (ping-pong target for fused mhc_mix_weights_sk)
    pub mhc_coeffs: DeviceBuf,    // [R, 24] + partials
    pub mhc_coeffs_alt: DeviceBuf,// [R, 24] + partials (ping-pong target for fused mhc_mix_weights_sk)
    pub x_collapsed: DeviceBuf,   // [R, H]
    pub x_norm: DeviceBuf,        // [R, H]
    pub block_out: DeviceBuf,     // [R, H]
    // KDA buffers (qkv_dim = 8192)
    pub kda_q: DeviceBuf,         // [R, 8192]
    pub kda_k: DeviceBuf,         // [R, 8192]
    pub kda_v: DeviceBuf,         // [R, 8192]
    pub kda_qc: DeviceBuf,        // [R, 8192]
    pub kda_kc: DeviceBuf,        // [R, 8192]
    pub kda_vc: DeviceBuf,        // [R, 8192]
    pub kda_fa: DeviceBuf,        // [R, 128]
    pub kda_fb: DeviceBuf,        // [R, 8192]
    pub kda_g: DeviceBuf,         // [R, 8192]
    pub kda_beta: DeviceBuf,      // [R, 64]
    pub kda_core: DeviceBuf,      // [R, 8192]
    pub kda_ga: DeviceBuf,        // [R, 128]
    pub kda_gb: DeviceBuf,        // [R, 8192]
    // DSA / MLA buffers
    pub dsa_qa: DeviceBuf,        // [R, 1536]
    pub dsa_q_resid: DeviceBuf,   // [R, 1536]
    pub dsa_q_nope: DeviceBuf,    // [R, 64*256]
    pub dsa_q_abs: DeviceBuf,     // [R, 64*512]
    pub dsa_kv_a: DeviceBuf,      // [R, 512]
    pub dsa_kv_pass: DeviceBuf,   // [R, 512]
    pub dsa_o_lat: DeviceBuf,     // [R, 64*512]
    pub dsa_o_exp: DeviceBuf,     // [R, 64*256]
    pub dsa_q_idx: DeviceBuf,     // [R, 32*128]
    pub dsa_k_raw: DeviceBuf,     // [R, 128]
    pub dsa_k_idx: DeviceBuf,     // [R, 128]
    pub dsa_g_idx: DeviceBuf,     // [R, 128]
    pub dsa_w_idx: DeviceBuf,     // [R, 32]
    pub dsa_pool_scores: DeviceBuf, // [R, max_pools]
    pub dsa_topk_tokens: DeviceBuf, // [R, topk_stride] i32
    pub dsa_topk_counts: DeviceBuf, // [R] u32
    // Dense / Shared MLP buffers (max intermediate = 12288)
    pub mlp_gate: DeviceBuf,      // [R, 12288]
    pub mlp_up: DeviceBuf,        // [R, 12288]
    pub mlp_mid: DeviceBuf,       // [R, 12288]
    // MoE router + EXL3 indirect decode buffers
    pub router_logits: DeviceBuf, // [R, 288]
    pub topk_ids: DeviceBuf,      // [R, 8] u32
    pub topk_weights: DeviceBuf,  // [R, 8] f32
    pub exl3_x_had: DeviceBuf,    // [2 * 8, H]
    pub exl3_gate_up_h: DeviceBuf,// [2 * 8, 2048]
    pub exl3_mid_had: DeviceBuf,  // [8, 2048]
    pub exl3_down_h: DeviceBuf,   // [8, H]
}

impl Glm5Scratch {
    pub fn alloc(b: &CudaBackend, cfg: &Glm5Config, max_rows: usize, max_ctx: usize) -> Result<Self> {
        let r = max_rows.max(1);
        let h = cfg.hidden_size;
        let qkv = cfg.linear_num_heads * cfg.linear_head_dim;
        let max_pools = ((max_ctx + cfg.index_kpool - 1) / cfg.index_kpool).max(1);
        let topk_stride = cfg.index_topk + cfg.index_kpool;
        let max_inter = cfg.intermediate_size.max(cfg.moe_intermediate_size);
        let tk = cfg.num_experts_per_tok;

        Ok(Self {
            max_rows: r,
            max_pools,
            topk_stride,
            streams: b.alloc_device(r * cfg.hc_mult * h * 4)?,
            streams_alt: b.alloc_device(r * cfg.hc_mult * h * 4)?,
            mhc_coeffs: b.alloc_device((r * 24 + 64 * 25 * 8) * 4)?,
            mhc_coeffs_alt: b.alloc_device((r * 24 + 64 * 25 * 8) * 4)?,
            x_collapsed: b.alloc_device(r * h * 4)?,
            x_norm: b.alloc_device(r * h * 4)?,
            block_out: b.alloc_device(r * h * 4)?,
            kda_q: b.alloc_device(r * qkv * 4)?,
            kda_k: b.alloc_device(r * qkv * 4)?,
            kda_v: b.alloc_device(r * qkv * 4)?,
            kda_qc: b.alloc_device(r * qkv * 4)?,
            kda_kc: b.alloc_device(r * qkv * 4)?,
            kda_vc: b.alloc_device(r * qkv * 4)?,
            kda_fa: b.alloc_device(r * cfg.linear_head_dim * 4)?,
            kda_fb: b.alloc_device(r * qkv * 4)?,
            kda_g: b.alloc_device(r * qkv * 4)?,
            kda_beta: b.alloc_device(r * cfg.linear_num_heads * 4)?,
            kda_core: b.alloc_device(r * qkv * 4)?,
            kda_ga: b.alloc_device(r * cfg.linear_head_dim * 4)?,
            kda_gb: b.alloc_device(r * qkv * 4)?,
            dsa_qa: b.alloc_device(r * cfg.q_lora_rank * 4)?,
            dsa_q_resid: b.alloc_device(r * cfg.q_lora_rank * 4)?,
            dsa_q_nope: b.alloc_device(r * cfg.num_attention_heads * cfg.qk_nope_head_dim * 4)?,
            dsa_q_abs: b.alloc_device(r * cfg.num_attention_heads * cfg.kv_lora_rank * 4)?,
            dsa_kv_a: b.alloc_device(r * cfg.kv_lora_rank * 4)?,
            dsa_kv_pass: b.alloc_device(r * cfg.kv_lora_rank * 4)?,
            dsa_o_lat: b.alloc_device(r * cfg.num_attention_heads * cfg.kv_lora_rank * 4)?,
            dsa_o_exp: b.alloc_device(r * cfg.num_attention_heads * cfg.v_head_dim * 4)?,
            dsa_q_idx: b.alloc_device(r * cfg.index_n_heads * cfg.index_head_dim * 4)?,
            dsa_k_raw: b.alloc_device(r * cfg.index_head_dim * 4)?,
            dsa_k_idx: b.alloc_device(r * cfg.index_head_dim * 4)?,
            dsa_g_idx: b.alloc_device(r * cfg.index_head_dim * 4)?,
            dsa_w_idx: b.alloc_device(r * cfg.index_n_heads * 4)?,
            dsa_pool_scores: b.alloc_device(r * max_pools * 4)?,
            dsa_topk_tokens: b.alloc_device(r * topk_stride * 4)?,
            dsa_topk_counts: b.alloc_device(r * 4)?,
            mlp_gate: b.alloc_device(r * max_inter * 4)?,
            mlp_up: b.alloc_device(r * max_inter * 4)?,
            mlp_mid: b.alloc_device(r * max_inter * 4)?,
            router_logits: b.alloc_device(r * cfg.n_routed_experts * 4)?,
            topk_ids: b.alloc_device(r * tk * 4)?,
            topk_weights: b.alloc_device(r * tk * 4)?,
            exl3_x_had: b.alloc_device(2 * tk * h * 4)?,
            exl3_gate_up_h: b.alloc_device(2 * tk * cfg.moe_intermediate_size * 4)?,
            exl3_mid_had: b.alloc_device(tk * cfg.moe_intermediate_size * 4)?,
            exl3_down_h: b.alloc_device(tk * h * 4)?,
        })
    }
}

//! Configuration parser for `Glm5NextForConditionalGeneration` (`GLM-5.3-Flash`).

use serde::Deserialize;
use smalltide_core::{Result, SmallTideError};
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct Glm5RootConfigFile {
    pub text_config: Glm5TextConfigRaw,
    #[serde(default)]
    pub quantization_config: Option<Glm5QuantConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Glm5QuantConfig {
    #[serde(default)]
    pub quant_method: String,
    #[serde(default)]
    pub bits: f64,
    #[serde(default)]
    pub codebook: String,
    #[serde(default)]
    pub scope: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Glm5LinearAttnConfigRaw {
    pub num_heads: usize,
    pub head_dim: usize,
    pub short_conv_kernel_size: usize,
    #[serde(default)]
    pub gate_lower_bound: Option<f32>,
    #[serde(default)]
    pub kda_layers: Vec<usize>,
    #[serde(default)]
    pub full_attn_layers: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Glm5TextConfigRaw {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub first_k_dense_replace: usize,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub routed_scaling_factor: f32,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_swiglu_limit")]
    pub swiglu_limit: f32,
    pub rms_norm_eps: f32,
    #[serde(default = "default_hc_mult")]
    pub hc_mult: usize,
    #[serde(default = "default_hc_eps")]
    pub hc_eps: f32,
    #[serde(default = "default_hc_iters")]
    pub hc_sinkhorn_iters: u32,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    #[serde(default)]
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_kpool: usize,
    pub index_topk: usize,
    #[serde(default = "default_true")]
    pub index_kpool_always_select_tail: bool,
    #[serde(default)]
    pub num_nextn_predict_layers: usize,
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub mlp_layer_types: Vec<String>,
    pub linear_attn_config: Glm5LinearAttnConfigRaw,
    #[serde(default)]
    pub eos_token_id: Vec<u32>,
}

fn default_true() -> bool {
    true
}
fn default_swiglu_limit() -> f32 {
    10.0
}
fn default_hc_mult() -> usize {
    4
}
fn default_hc_eps() -> f32 {
    1e-6
}
fn default_hc_iters() -> u32 {
    20
}

#[derive(Debug, Clone)]
pub struct Glm5Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub first_k_dense_replace: usize,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub routed_scaling_factor: f32,
    pub norm_topk_prob: bool,
    pub swiglu_limit: f32,
    pub rms_norm_eps: f32,
    pub hc_mult: usize,
    pub hc_eps: f32,
    pub hc_sinkhorn_iters: u32,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_kpool: usize,
    pub index_topk: usize,
    pub linear_num_heads: usize,
    pub linear_head_dim: usize,
    pub linear_conv_kernel_size: usize,
    pub linear_gate_lower_bound: f32,
    pub num_nextn_predict_layers: usize,
    pub max_position_embeddings: usize,
    pub is_dsa: Vec<bool>,
    pub is_moe: Vec<bool>,
    pub eos_token_ids: Vec<u32>,
}

impl Glm5Config {
    pub fn from_model_dir(model_dir: &Path) -> Result<Self> {
        let cfg_path = model_dir.join("config.json");
        let bytes = std::fs::read(&cfg_path)?;
        let root: Glm5RootConfigFile = serde_json::from_slice(&bytes)
            .map_err(|e| SmallTideError::InvalidModel(format!("invalid GLM-5 config.json: {e}")))?;
        let t = root.text_config;

        let mut is_dsa = vec![false; t.num_hidden_layers];
        if !t.layer_types.is_empty() {
            for (i, lt) in t.layer_types.iter().enumerate().take(t.num_hidden_layers) {
                is_dsa[i] = lt != "linear_attention";
            }
        } else {
            for &l in &t.linear_attn_config.full_attn_layers {
                if l < t.num_hidden_layers {
                    is_dsa[l] = true;
                }
            }
        }

        let mut is_moe = vec![false; t.num_hidden_layers];
        if !t.mlp_layer_types.is_empty() {
            for (i, mt) in t.mlp_layer_types.iter().enumerate().take(t.num_hidden_layers) {
                is_moe[i] = mt == "sparse";
            }
        } else {
            for i in t.first_k_dense_replace..t.num_hidden_layers {
                is_moe[i] = true;
            }
        }

        Ok(Self {
            vocab_size: t.vocab_size,
            hidden_size: t.hidden_size,
            intermediate_size: t.intermediate_size,
            moe_intermediate_size: t.moe_intermediate_size,
            num_hidden_layers: t.num_hidden_layers,
            num_attention_heads: t.num_attention_heads,
            first_k_dense_replace: t.first_k_dense_replace,
            n_routed_experts: t.n_routed_experts,
            n_shared_experts: t.n_shared_experts,
            num_experts_per_tok: t.num_experts_per_tok,
            routed_scaling_factor: t.routed_scaling_factor,
            norm_topk_prob: t.norm_topk_prob,
            swiglu_limit: t.swiglu_limit,
            rms_norm_eps: t.rms_norm_eps,
            hc_mult: t.hc_mult,
            hc_eps: t.hc_eps,
            hc_sinkhorn_iters: t.hc_sinkhorn_iters,
            q_lora_rank: t.q_lora_rank,
            kv_lora_rank: t.kv_lora_rank,
            qk_nope_head_dim: t.qk_nope_head_dim,
            qk_rope_head_dim: t.qk_rope_head_dim,
            v_head_dim: t.v_head_dim,
            index_n_heads: t.index_n_heads,
            index_head_dim: t.index_head_dim,
            index_kpool: t.index_kpool,
            index_topk: t.index_topk,
            linear_num_heads: t.linear_attn_config.num_heads,
            linear_head_dim: t.linear_attn_config.head_dim,
            linear_conv_kernel_size: t.linear_attn_config.short_conv_kernel_size,
            linear_gate_lower_bound: t.linear_attn_config.gate_lower_bound.unwrap_or(0.0),
            num_nextn_predict_layers: t.num_nextn_predict_layers,
            max_position_embeddings: t.max_position_embeddings,
            is_dsa,
            is_moe,
            eos_token_ids: t.eos_token_id,
        })
    }

    pub fn is_dsa_layer(&self, layer: usize) -> bool {
        self.is_dsa.get(layer).copied().unwrap_or(false)
    }

    pub fn is_kda_layer(&self, layer: usize) -> bool {
        !self.is_dsa_layer(layer)
    }

    pub fn is_moe_layer(&self, layer: usize) -> bool {
        self.is_moe.get(layer).copied().unwrap_or(false)
    }

    pub fn num_moe_layers(&self) -> usize {
        self.is_moe.iter().filter(|&&b| b).count()
    }

    pub fn num_dsa_layers(&self) -> usize {
        self.is_dsa.iter().filter(|&&b| b).count()
    }

    pub fn num_kda_layers(&self) -> usize {
        self.num_hidden_layers - self.num_dsa_layers()
    }

    /// Maps a model layer index `0..45` to its compact MoE layer index `0..42`.
    pub fn moe_layer_index(&self, layer: usize) -> Option<usize> {
        if !self.is_moe_layer(layer) {
            return None;
        }
        Some(self.is_moe[..layer].iter().filter(|&&b| b).count())
    }
}

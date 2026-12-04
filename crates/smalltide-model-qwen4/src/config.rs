//! Configuration parser for `Qwen4MoeForConditionalGeneration` (`qwen4_moe` / `qwen4_moe_text`).

use serde::Deserialize;
use smalltide_core::{Result, SmallTideError};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
struct RootConfigJson {
    #[serde(default)]
    model_type: String,
    text_config: Option<Qwen4TextConfigJson>,
    #[serde(flatten)]
    flat_text: Option<Qwen4TextConfigJson>,
}

#[derive(Debug, Clone, Deserialize)]
struct RopeParamsJson {
    #[serde(default = "default_rope_theta")]
    rope_theta: f32,
    #[serde(default = "default_partial_rotary")]
    partial_rotary_factor: f32,
}

fn default_rope_theta() -> f32 {
    10_000_000.0
}
fn default_partial_rotary() -> f32 {
    0.25
}
fn default_hc_count() -> usize {
    4
}
fn default_hc_lowrank() -> usize {
    256
}
fn default_head_dim() -> usize {
    256
}
fn default_num_q_heads() -> usize {
    16
}
fn default_num_kv_heads() -> usize {
    2
}
fn default_indexer_budget() -> usize {
    2048
}
fn default_indexer_compress_ratio() -> usize {
    4
}
fn default_indexer_head_dim() -> usize {
    128
}
fn default_indexer_n_heads() -> usize {
    4
}
fn default_indexer_kv_heads() -> usize {
    1
}
fn default_linear_conv_kernel() -> usize {
    4
}
fn default_linear_k_heads() -> usize {
    16
}
fn default_linear_v_heads() -> usize {
    32
}
fn default_linear_head_dim() -> usize {
    128
}
fn default_moe_inter() -> usize {
    512
}
fn default_num_experts() -> usize {
    256
}
fn default_top_k() -> usize {
    8
}
fn default_norm_topk_prob() -> bool {
    true
}
fn default_rms_eps() -> f32 {
    1e-6
}
fn default_ngram_size() -> usize {
    3
}
fn default_heads_per_ngram() -> usize {
    8
}
fn default_ngram_vocab_base() -> usize {
    10_000_000
}
fn default_ngram_divisible() -> usize {
    512
}
fn default_ple_conv_k() -> usize {
    4
}
fn default_ple_embed_dim() -> usize {
    2048
}
fn default_ple_seed() -> u64 {
    1234
}
fn default_split_ngram_parts() -> usize {
    128
}
fn default_max_pos() -> usize {
    1_048_576
}
fn default_output_gate_type() -> String {
    "sigmoid".to_string()
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum EosField {
    One(u32),
    Many(Vec<u32>),
}

impl EosField {
    fn primary(&self) -> u32 {
        match self {
            EosField::One(v) => *v,
            EosField::Many(vs) => vs.first().copied().unwrap_or(248044),
        }
    }
    fn all(&self) -> Vec<u32> {
        match self {
            EosField::One(v) => vec![*v],
            EosField::Many(vs) => vs.clone(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct Qwen4TextConfigJson {
    #[serde(default)]
    vocab_size: usize,
    #[serde(default)]
    hidden_size: usize,
    #[serde(default)]
    num_hidden_layers: usize,
    #[serde(default = "default_hc_count")]
    hc_count: usize,
    #[serde(default = "default_hc_lowrank")]
    hc_lowrank: usize,
    #[serde(default = "default_head_dim")]
    head_dim: usize,
    #[serde(default = "default_num_q_heads")]
    num_attention_heads: usize,
    #[serde(default = "default_num_kv_heads")]
    num_key_value_heads: usize,
    #[serde(default)]
    layer_types: Vec<String>,
    #[serde(default = "default_indexer_budget")]
    indexer_budget: usize,
    #[serde(default = "default_indexer_compress_ratio")]
    indexer_compress_ratio: usize,
    #[serde(default = "default_indexer_head_dim")]
    indexer_head_dim: usize,
    #[serde(default = "default_indexer_n_heads")]
    indexer_n_heads: usize,
    #[serde(default = "default_indexer_kv_heads")]
    indexer_kv_heads: usize,
    #[serde(default = "default_linear_conv_kernel")]
    linear_conv_kernel_dim: usize,
    #[serde(default = "default_linear_k_heads")]
    linear_num_key_heads: usize,
    #[serde(default = "default_linear_v_heads")]
    linear_num_value_heads: usize,
    #[serde(default = "default_linear_head_dim")]
    linear_key_head_dim: usize,
    #[serde(default = "default_linear_head_dim")]
    linear_value_head_dim: usize,
    #[serde(default = "default_output_gate_type")]
    output_gate_type: String,
    #[serde(default = "default_moe_inter")]
    moe_intermediate_size: usize,
    #[serde(default = "default_moe_inter")]
    shared_expert_intermediate_size: usize,
    #[serde(default = "default_num_experts")]
    num_experts: usize,
    #[serde(default = "default_top_k")]
    num_experts_per_tok: usize,
    #[serde(default = "default_norm_topk_prob")]
    norm_topk_prob: bool,
    #[serde(default = "default_rms_eps")]
    rms_norm_eps: f32,
    #[serde(default = "default_partial_rotary")]
    partial_rotary_factor: f32,
    #[serde(default)]
    rope_parameters: Option<RopeParamsJson>,
    #[serde(default = "default_max_pos")]
    max_position_embeddings: usize,
    #[serde(default)]
    bos_token_id: Option<u32>,
    #[serde(default)]
    eos_token_id: Option<EosField>,
    // PLE N-gram parameters
    #[serde(default)]
    ple_layer_ids: Vec<usize>,
    #[serde(default = "default_ngram_size")]
    ngram_size: usize,
    #[serde(default = "default_heads_per_ngram")]
    heads_per_ngram: usize,
    #[serde(default = "default_ngram_vocab_base")]
    ngram_vocab_size_base: usize,
    #[serde(default = "default_ngram_divisible")]
    make_ngram_vocab_size_divisible_by: usize,
    #[serde(default = "default_ple_conv_k")]
    ple_conv_kernel_size: usize,
    #[serde(default = "default_ple_embed_dim")]
    ple_embed_dim: usize,
    #[serde(default = "default_ple_seed")]
    seed: u64,
    #[serde(default = "default_split_ngram_parts")]
    split_ngram_parts: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4LayerKind {
    LinearAttention,
    FullAttention,
}

/// Complete validated configuration for Qwen4-35B-A3B.
#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub layer_kinds: Vec<Qwen4LayerKind>,
    // Full attention (QSA)
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub partial_rotary_factor: f32,
    pub rope_theta: f32,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub indexer_head_dim: usize,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    // Linear attention (Gated DeltaNet)
    pub linear_conv_kernel_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub gdn_use_silu_gate: bool,
    // MoE
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub norm_topk_prob: bool,
    // PLE (0-indexed layer IDs converted from 1-indexed `ple_layer_ids`)
    pub ple_layer_indices: Vec<usize>,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub make_ngram_vocab_size_divisible_by: usize,
    pub ple_conv_kernel_size: usize,
    pub ple_embed_dim: usize,
    pub ple_seed: u64,
    pub split_ngram_parts: usize,
    // Misc
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub stop_token_ids: Vec<u32>,
}

impl Qwen4Config {
    pub fn from_model_dir(dir: &Path) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let raw = fs::read_to_string(&cfg_path).map_err(|e| {
            SmallTideError::InvalidModel(format!("read {}: {e}", cfg_path.display()))
        })?;
        let root: RootConfigJson = serde_json::from_str(&raw).map_err(|e| {
            SmallTideError::InvalidModel(format!("parse {}: {e}", cfg_path.display()))
        })?;
        if !root.model_type.is_empty()
            && root.model_type != "qwen4_moe"
            && root.model_type != "qwen4_moe_text"
        {
            return Err(SmallTideError::InvalidModel(format!(
                "expected qwen4_moe config, got model_type={}",
                root.model_type
            )));
        }
        let tc = root
            .text_config
            .or(root.flat_text)
            .ok_or_else(|| SmallTideError::InvalidModel("missing text_config in config.json".into()))?;

        if tc.hidden_size == 0 || tc.num_hidden_layers == 0 || tc.vocab_size == 0 {
            return Err(SmallTideError::InvalidModel(format!(
                "invalid qwen4 dimensions: vocab={} hidden={} layers={}",
                tc.vocab_size, tc.hidden_size, tc.num_hidden_layers
            )));
        }

        let layer_kinds: Vec<Qwen4LayerKind> = if tc.layer_types.len() == tc.num_hidden_layers {
            tc.layer_types
                .iter()
                .map(|s| match s.as_str() {
                    "linear_attention" => Ok(Qwen4LayerKind::LinearAttention),
                    "full_attention" => Ok(Qwen4LayerKind::FullAttention),
                    other => Err(SmallTideError::InvalidModel(format!(
                        "unsupported qwen4 layer_type '{other}'"
                    ))),
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            (0..tc.num_hidden_layers)
                .map(|i| {
                    if (i + 1) % 4 == 0 {
                        Qwen4LayerKind::FullAttention
                    } else {
                        Qwen4LayerKind::LinearAttention
                    }
                })
                .collect()
        };

        let (rope_theta, partial_rotary_factor) = match &tc.rope_parameters {
            Some(rp) => (rp.rope_theta, rp.partial_rotary_factor),
            None => (10_000_000.0, tc.partial_rotary_factor),
        };

        let eos_token_id = tc.eos_token_id.as_ref().map(|e| e.primary()).unwrap_or(248044);
        let mut stop_token_ids = tc
            .eos_token_id
            .as_ref()
            .map(|e| e.all())
            .unwrap_or_else(|| vec![248046, 248044]);
        // Also check generation_config.json for additional EOS tokens (e.g. <|im_end|> = 248046).
        if let Ok(gen_raw) = fs::read_to_string(dir.join("generation_config.json")) {
            if let Ok(gen_val) = serde_json::from_str::<serde_json::Value>(&gen_raw) {
                if let Some(arr) = gen_val.get("eos_token_id").and_then(|v| v.as_array()) {
                    for x in arr {
                        if let Some(id) = x.as_u64() {
                            let id32 = id as u32;
                            if !stop_token_ids.contains(&id32) {
                                stop_token_ids.push(id32);
                            }
                        }
                    }
                } else if let Some(id) = gen_val.get("eos_token_id").and_then(|v| v.as_u64()) {
                    let id32 = id as u32;
                    if !stop_token_ids.contains(&id32) {
                        stop_token_ids.push(id32);
                    }
                }
            }
        }
        // Ensure `<|im_end|>` (248046) and `<|endoftext|>` (248044) are always present.
        for &tok in &[248046u32, 248044u32] {
            if !stop_token_ids.contains(&tok) {
                stop_token_ids.push(tok);
            }
        }

        // `ple_layer_ids` is 1-indexed in HuggingFace `modeling_qwen4_moe.py` (`layer_idx + 1 in config.ple_layer_ids`).
        let ple_layer_indices: Vec<usize> = tc
            .ple_layer_ids
            .iter()
            .filter_map(|&one_based| one_based.checked_sub(1))
            .collect();

        Ok(Self {
            vocab_size: tc.vocab_size,
            hidden_size: tc.hidden_size,
            num_hidden_layers: tc.num_hidden_layers,
            hc_count: tc.hc_count,
            hc_lowrank: tc.hc_lowrank,
            layer_kinds,
            num_attention_heads: tc.num_attention_heads,
            num_key_value_heads: tc.num_key_value_heads,
            head_dim: tc.head_dim,
            partial_rotary_factor,
            rope_theta,
            indexer_budget: tc.indexer_budget,
            indexer_compress_ratio: tc.indexer_compress_ratio,
            indexer_head_dim: tc.indexer_head_dim,
            indexer_n_heads: tc.indexer_n_heads,
            indexer_kv_heads: tc.indexer_kv_heads,
            linear_conv_kernel_dim: tc.linear_conv_kernel_dim,
            linear_num_key_heads: tc.linear_num_key_heads,
            linear_num_value_heads: tc.linear_num_value_heads,
            linear_key_head_dim: tc.linear_key_head_dim,
            linear_value_head_dim: tc.linear_value_head_dim,
            gdn_use_silu_gate: tc.output_gate_type.eq_ignore_ascii_case("silu"),
            moe_intermediate_size: tc.moe_intermediate_size,
            shared_expert_intermediate_size: tc.shared_expert_intermediate_size,
            num_experts: tc.num_experts,
            num_experts_per_tok: tc.num_experts_per_tok,
            norm_topk_prob: tc.norm_topk_prob,
            ple_layer_indices,
            ngram_size: tc.ngram_size,
            heads_per_ngram: tc.heads_per_ngram,
            ngram_vocab_size_base: tc.ngram_vocab_size_base,
            make_ngram_vocab_size_divisible_by: tc.make_ngram_vocab_size_divisible_by,
            ple_conv_kernel_size: tc.ple_conv_kernel_size,
            ple_embed_dim: tc.ple_embed_dim,
            ple_seed: tc.seed,
            split_ngram_parts: tc.split_ngram_parts,
            rms_norm_eps: tc.rms_norm_eps,
            max_position_embeddings: tc.max_position_embeddings,
            bos_token_id: tc.bos_token_id.unwrap_or(248044),
            eos_token_id,
            stop_token_ids,
        })
    }

    #[inline]
    pub fn hc_hidden_size(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    #[inline]
    pub fn gdn_key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    #[inline]
    pub fn gdn_val_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    #[inline]
    pub fn gdn_conv_dim(&self) -> usize {
        2 * self.gdn_key_dim() + self.gdn_val_dim()
    }

    #[inline]
    pub fn is_linear_layer(&self, layer: usize) -> bool {
        self.layer_kinds[layer] == Qwen4LayerKind::LinearAttention
    }

    #[inline]
    pub fn is_full_layer(&self, layer: usize) -> bool {
        self.layer_kinds[layer] == Qwen4LayerKind::FullAttention
    }

    #[inline]
    pub fn has_ple(&self, layer: usize) -> bool {
        self.ple_layer_indices.contains(&layer)
    }

    pub fn num_full_layers(&self) -> usize {
        self.layer_kinds
            .iter()
            .filter(|&&k| k == Qwen4LayerKind::FullAttention)
            .count()
    }

    pub fn num_linear_layers(&self) -> usize {
        self.layer_kinds
            .iter()
            .filter(|&&k| k == Qwen4LayerKind::LinearAttention)
            .count()
    }

    /// Maps a model layer index to its 0..num_full_layers QSA index (or None for GDN layers).
    pub fn full_layer_slot(&self, layer: usize) -> Option<usize> {
        if !self.is_full_layer(layer) {
            return None;
        }
        Some(
            self.layer_kinds[..layer]
                .iter()
                .filter(|&&k| k == Qwen4LayerKind::FullAttention)
                .count(),
        )
    }

    /// Maps a model layer index to its 0..num_linear_layers GDN index (or None for QSA layers).
    pub fn linear_layer_slot(&self, layer: usize) -> Option<usize> {
        if !self.is_linear_layer(layer) {
            return None;
        }
        Some(
            self.layer_kinds[..layer]
                .iter()
                .filter(|&&k| k == Qwen4LayerKind::LinearAttention)
                .count(),
        )
    }

    #[inline]
    pub fn budget_groups(&self) -> usize {
        self.indexer_budget / self.indexer_compress_ratio.max(1)
    }

    #[inline]
    pub fn total_experts(&self) -> usize {
        self.num_hidden_layers * self.num_experts
    }
}

//! Multi-shard safetensors weight loader for GLM-5.3-Flash (`Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold`).
//!
//! Supports BOTH exact BF16 dense weights (for bit-level PyTorch parity checks) AND load-time
//! row-wise FP8 E4M3FN dense quantization (`DensePrecision::Fp8`, ~10.5 GiB VRAM total so a
//! 96 GB GPU keeps ~79 GiB for 56% resident EXL3 routed experts).

use crate::config::Glm5Config;
use smalltide_backend_cuda::CudaBackend;
use smalltide_core::{ComputeBackend, DeviceBuf, Result, SmallTideError, Stream};
use smalltide_io::quant::{bf16_to_f32, quantize_bf16_bytes_to_fp8_rows};
use smalltide_io::safetensors::{inspect_safetensors_header, SafetensorsHeader};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DensePrecision {
    /// Exact native BF16 dense weights.
    Bf16,
    /// Load-time per-row FP8 E4M3FN dense weights (~2x smaller VRAM & faster decode GEMV).
    Fp8,
}

/// A 2D dense linear projection `[n_rows, k_cols]` stored on GPU in BF16, FP8 (row-scaled), or F32.
pub enum LinearWeight {
    Bf16 {
        weight: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
    },
    Fp8 {
        weight: DeviceBuf,
        row_scales: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
    },
    F32 {
        weight: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
    },
}

impl LinearWeight {
    pub fn n_rows(&self) -> usize {
        match *self {
            Self::Bf16 { n_rows, .. } | Self::Fp8 { n_rows, .. } | Self::F32 { n_rows, .. } => n_rows,
        }
    }

    pub fn k_cols(&self) -> usize {
        match *self {
            Self::Bf16 { k_cols, .. } | Self::Fp8 { k_cols, .. } | Self::F32 { k_cols, .. } => k_cols,
        }
    }

    pub fn is_fp8(&self) -> bool {
        matches!(self, Self::Fp8 { .. })
    }

    pub fn raw_buf_and_scales(&self) -> (DeviceBuf, Option<DeviceBuf>) {
        match *self {
            Self::Bf16 { weight, .. } | Self::F32 { weight, .. } => (weight, None),
            Self::Fp8 { weight, row_scales, .. } => (weight, Some(row_scales)),
        }
    }

    #[inline]
    pub fn to_segment(&self, y: DeviceBuf, x: DeviceBuf) -> smalltide_core::backend::GemvSegment {
        match *self {
            Self::Bf16 { weight, n_rows, k_cols } => smalltide_core::backend::GemvSegment {
                w: weight,
                row_scales: None,
                x,
                y,
                n_rows,
                k_cols,
                is_bf16: true,
            },
            Self::Fp8 { weight, row_scales, n_rows, k_cols } => smalltide_core::backend::GemvSegment {
                w: weight,
                row_scales: Some(row_scales),
                x,
                y,
                n_rows,
                k_cols,
                is_bf16: false,
            },
            Self::F32 { weight, n_rows, k_cols } => smalltide_core::backend::GemvSegment {
                w: weight,
                row_scales: None,
                x,
                y,
                n_rows,
                k_cols,
                is_bf16: false,
            },
        }
    }

    /// Computes `y[rows, n_rows] = x[rows, k_cols] @ W^T`.
    pub fn apply(
        &self,
        b: &CudaBackend,
        y: DeviceBuf,
        x: DeviceBuf,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        match *self {
            Self::Bf16 { weight, n_rows, k_cols } => {
                if rows == 1 {
                    b.gemv_bf16(y, x, weight, n_rows, k_cols, stream)
                } else {
                    b.gemm_bf16_rows(y, x, weight, rows, n_rows, k_cols, stream)
                }
            }
            Self::Fp8 { weight, row_scales, n_rows, k_cols } => {
                if rows == 1 {
                    b.gemv_fp8(y, x, weight, row_scales, n_rows, k_cols, stream)
                } else if rows <= 8 {
                    b.gemv_fp8_rows_f32act(y, x, weight, row_scales, rows, n_rows, k_cols, stream)
                } else {
                    b.gemm_fp8_rows(y, x, weight, row_scales, rows, n_rows, k_cols, stream)
                }
            }
            Self::F32 { weight, n_rows, k_cols } => {
                if rows == 1 {
                    b.gemv_f32(y, x, weight, n_rows, k_cols, stream)
                } else {
                    b.gemm_f32_rows(y, x, weight, rows, n_rows, k_cols, stream)
                }
            }
        }
    }
}

pub struct Glm5MhcWeights {
    pub fn_bf16: DeviceBuf, // [24, 4*H] BF16
    pub base_f32: DeviceBuf, // [24] FP32
    pub scale_f32: DeviceBuf, // [3] FP32
}

pub struct Glm5KdaAttnWeights {
    pub q_proj: LinearWeight,
    pub k_proj: LinearWeight,
    pub v_proj: LinearWeight,
    pub q_conv1d_f32: DeviceBuf, // [8192, 4] FP32
    pub k_conv1d_f32: DeviceBuf, // [8192, 4] FP32
    pub v_conv1d_f32: DeviceBuf, // [8192, 4] FP32
    pub f_a_proj: LinearWeight,  // [128, 4096]
    pub f_b_proj: LinearWeight,  // [8192, 128]
    pub dt_bias_f32: DeviceBuf,  // [8192] FP32
    pub a_log_f32: DeviceBuf,    // [64] FP32
    pub b_proj: LinearWeight,    // [64, 4096]
    pub g_a_proj: LinearWeight,  // [128, 4096]
    pub g_b_proj: LinearWeight,  // [8192, 128]
    pub o_norm_f32: DeviceBuf,   // [128] FP32
    pub o_proj: LinearWeight,    // [4096, 8192]
}

pub struct Glm5DsaAttnWeights {
    pub q_a_proj: LinearWeight,           // [1536, 4096]
    pub q_a_layernorm_f32: DeviceBuf,     // [1536] FP32
    pub q_b_proj: LinearWeight,           // [64*256, 1536]
    pub kv_a_proj_with_mqa: LinearWeight, // [512, 4096]
    pub kv_a_layernorm_f32: DeviceBuf,    // [512] FP32
    pub kv_b_proj: LinearWeight,          // [64*512, 512]
    pub o_proj: LinearWeight,             // [4096, 64*256]
    // KPool-4 Indexer
    pub idx_wq_b: LinearWeight,           // [32*128, 1536]
    pub idx_wk: LinearWeight,             // [128, 4096]
    pub idx_k_norm_w_f32: DeviceBuf,      // [128] FP32
    pub idx_k_norm_b_f32: DeviceBuf,      // [128] FP32
    pub idx_weights_proj: LinearWeight,   // [32, 4096]
    pub idx_kpool_ape_f32: DeviceBuf,     // [4, 128] FP32
    pub idx_kpool_gate: LinearWeight,     // [128, 4096]
}

pub enum Glm5AttnWeights {
    Kda(Glm5KdaAttnWeights),
    Dsa(Glm5DsaAttnWeights),
}

pub struct Glm5DenseMlpWeights {
    pub gate_proj: LinearWeight,
    pub up_proj: LinearWeight,
    pub down_proj: LinearWeight,
}

pub struct Glm5RouterWeights {
    pub gate_weight_f32: LinearWeight, // [288, 4096] strict FP32
    pub e_score_bias_f32: DeviceBuf,   // [288] FP32
}

pub enum Glm5MlpWeights {
    Dense(Glm5DenseMlpWeights),
    MoE {
        router: Glm5RouterWeights,
        shared: Glm5DenseMlpWeights,
    },
}

pub struct Glm5LayerWeights {
    pub layer_idx: usize,
    pub hc_attn: Glm5MhcWeights,
    pub input_layernorm_f32: DeviceBuf,
    pub attn: Glm5AttnWeights,
    pub hc_ffn: Glm5MhcWeights,
    pub post_attention_layernorm_f32: DeviceBuf,
    pub mlp: Glm5MlpWeights,
}

pub struct Glm5ModelWeights {
    /// Host-resident BF16 embedding table `[vocab_size, hidden_size]` (`1.21 GiB` RAM, 0 VRAM).
    pub embed_tokens_bf16: Vec<u16>,
    pub layers: Vec<Glm5LayerWeights>,
    pub final_norm_f32: DeviceBuf,
    pub lm_head: LinearWeight,
}

/// Single-stream Layer 45 DeepSeek/GLM-5 Multi-Token Prediction (MTP) drafter weights.
pub struct Glm5MtpWeights {
    pub layer_idx: usize,
    pub enorm_f32: DeviceBuf,                    // [H]
    pub hnorm_f32: DeviceBuf,                    // [H]
    pub eh_proj: LinearWeight,                   // [H, 2*H]
    pub input_layernorm_f32: DeviceBuf,          // [H]
    pub attn: Glm5DsaAttnWeights,                // Full DSA/MLA + KPool-4
    pub post_attention_layernorm_f32: DeviceBuf, // [H]
    pub router: Glm5RouterWeights,               // Strict-FP32 288-expert router
    pub shared: Glm5DenseMlpWeights,             // Shared MLP
    pub shared_head_norm_f32: DeviceBuf,         // [H] RMSNorm before shared lm_head
}

/// Cached multi-shard safetensors reader backed by `model.safetensors.index.json`.
pub struct ShardedSafetensorsLoader {
    model_dir: PathBuf,
    weight_map: HashMap<String, String>,
    open_shards: HashMap<String, (File, SafetensorsHeader)>,
}

impl ShardedSafetensorsLoader {
    pub fn open(model_dir: &Path) -> Result<Self> {
        let idx_path = model_dir.join("model.safetensors.index.json");
        let raw = std::fs::read(&idx_path)?;
        let val: serde_json::Value = serde_json::from_slice(&raw)
            .map_err(|e| SmallTideError::InvalidModel(format!("invalid index.json: {e}")))?;
        let obj = val
            .get("weight_map")
            .and_then(|v| v.as_object())
            .ok_or_else(|| SmallTideError::InvalidModel("missing weight_map".into()))?;
        let mut weight_map = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if let Some(s) = v.as_str() {
                weight_map.insert(k.clone(), s.to_string());
            }
        }
        Ok(Self {
            model_dir: model_dir.to_path_buf(),
            weight_map,
            open_shards: HashMap::new(),
        })
    }

    /// Opens one standalone `.safetensors` file (no `model.safetensors.index.json`), e.g. a drafter checkpoint.
    pub fn open_single(path: &Path) -> Result<Self> {
        let hdr = inspect_safetensors_header(path)?;
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| SmallTideError::InvalidModel(format!("bad safetensors path {}", path.display())))?
            .to_string();
        let weight_map = hdr.tensors.keys().map(|k| (k.clone(), file_name.clone())).collect();
        Ok(Self {
            model_dir: path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf(),
            weight_map,
            open_shards: HashMap::new(),
        })
    }

    /// Uploads a `[n_rows, k_cols]` BF16 matrix given as raw little-endian bytes.
    pub fn linear_from_bf16_bytes(
        b: &CudaBackend,
        raw: &[u8],
        n_rows: usize,
        k_cols: usize,
        prec: DensePrecision,
        stream: Stream,
    ) -> Result<LinearWeight> {
        match prec {
            DensePrecision::Bf16 => {
                let weight = Self::upload_bytes(b, raw, stream)?;
                Ok(LinearWeight::Bf16 { weight, n_rows, k_cols })
            }
            DensePrecision::Fp8 => {
                let (fp8, scales) = quantize_bf16_bytes_to_fp8_rows(raw, n_rows, k_cols);
                let weight = Self::upload_bytes(b, &fp8, stream)?;
                let scale_bytes =
                    unsafe { std::slice::from_raw_parts(scales.as_ptr() as *const u8, scales.len() * 4) };
                let row_scales = Self::upload_bytes(b, scale_bytes, stream)?;
                Ok(LinearWeight::Fp8 { weight, row_scales, n_rows, k_cols })
            }
        }
    }

    pub fn read_raw_tensor(&mut self, name: &str) -> Result<(String, Vec<usize>, Vec<u8>)> {
        let shard_name = self
            .weight_map
            .get(name)
            .ok_or_else(|| SmallTideError::InvalidModel(format!("missing tensor '{name}' in index.json")))?
            .clone();
        if !self.open_shards.contains_key(&shard_name) {
            if self.open_shards.len() >= 8 {
                self.open_shards.clear();
            }
            let p = self.model_dir.join(&shard_name);
            let hdr = inspect_safetensors_header(&p)?;
            let file = File::open(&p)?;
            self.open_shards.insert(shard_name.clone(), (file, hdr));
        }
        let (file, hdr) = self.open_shards.get_mut(&shard_name).unwrap();
        let entry = hdr.tensors.get(name).ok_or_else(|| {
            SmallTideError::InvalidModel(format!("missing tensor '{name}' in shard '{shard_name}'"))
        })?;
        let len = entry.data_offsets[1] - entry.data_offsets[0];
        let mut buf = vec![0u8; len];
        let off = 8u64 + hdr.header_len + entry.data_offsets[0] as u64;
        file.seek(SeekFrom::Start(off))?;
        file.read_exact(&mut buf)?;
        Ok((entry.dtype.clone(), entry.shape.clone(), buf))
    }

    pub fn upload_bytes(b: &CudaBackend, bytes: &[u8], stream: Stream) -> Result<DeviceBuf> {
        let dev = b.alloc_device(bytes.len().max(4))?;
        if !bytes.is_empty() {
            let p = b.alloc_pinned(bytes.len())?;
            unsafe {
                b.pinned_as_mut_slice(p)?[..bytes.len()].copy_from_slice(bytes);
            }
            b.memcpy_h2d_async(dev, 0, p, 0, bytes.len(), stream)?;
            b.sync_stream(stream)?;
            b.free_pinned(p)?;
        }
        Ok(dev)
    }

    pub fn load_tensor_as_f32(&mut self, b: &CudaBackend, name: &str, stream: Stream) -> Result<DeviceBuf> {
        let (dtype, _, raw) = self.read_raw_tensor(name)?;
        match dtype.as_str() {
            "F32" => Self::upload_bytes(b, &raw, stream),
            "BF16" => {
                let mut f32_bytes = Vec::with_capacity(raw.len() * 2);
                for c in raw.chunks_exact(2) {
                    let v = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                    f32_bytes.extend_from_slice(&v.to_le_bytes());
                }
                Self::upload_bytes(b, &f32_bytes, stream)
            }
            other => Err(SmallTideError::InvalidModel(format!(
                "unsupported dtype '{other}' for f32 tensor '{name}'"
            ))),
        }
    }

    pub fn load_tensor_as_bf16(&mut self, b: &CudaBackend, name: &str, stream: Stream) -> Result<DeviceBuf> {
        let (dtype, _, raw) = self.read_raw_tensor(name)?;
        if dtype != "BF16" {
            return Err(SmallTideError::InvalidModel(format!(
                "expected BF16 for '{name}', got '{dtype}'"
            )));
        }
        Self::upload_bytes(b, &raw, stream)
    }

    pub fn load_linear(
        &mut self,
        b: &CudaBackend,
        name: &str,
        prec: DensePrecision,
        stream: Stream,
    ) -> Result<LinearWeight> {
        let (dtype, shape, raw) = self.read_raw_tensor(name)?;
        if shape.len() != 2 {
            return Err(SmallTideError::InvalidModel(format!(
                "expected 2D matrix for '{name}', got shape {shape:?}"
            )));
        }
        let (n_rows, k_cols) = (shape[0], shape[1]);
        match (dtype.as_str(), prec) {
            ("F32", _) => {
                let weight = Self::upload_bytes(b, &raw, stream)?;
                Ok(LinearWeight::F32 { weight, n_rows, k_cols })
            }
            ("BF16", DensePrecision::Bf16) => {
                let weight = Self::upload_bytes(b, &raw, stream)?;
                Ok(LinearWeight::Bf16 { weight, n_rows, k_cols })
            }
            ("BF16", DensePrecision::Fp8) => {
                let (fp8, scales) = quantize_bf16_bytes_to_fp8_rows(&raw, n_rows, k_cols);
                let weight = Self::upload_bytes(b, &fp8, stream)?;
                let scale_bytes = unsafe {
                    std::slice::from_raw_parts(scales.as_ptr() as *const u8, scales.len() * 4)
                };
                let row_scales = Self::upload_bytes(b, scale_bytes, stream)?;
                Ok(LinearWeight::Fp8 { weight, row_scales, n_rows, k_cols })
            }
            (other, _) => Err(SmallTideError::InvalidModel(format!(
                "unsupported linear weight dtype '{other}' for '{name}'"
            ))),
        }
    }

    pub fn load_linear_strict_f32(
        &mut self,
        b: &CudaBackend,
        name: &str,
        stream: Stream,
    ) -> Result<LinearWeight> {
        let (dtype, shape, raw) = self.read_raw_tensor(name)?;
        if shape.len() != 2 {
            return Err(SmallTideError::InvalidModel(format!(
                "expected 2D matrix for '{name}', got shape {shape:?}"
            )));
        }
        let (n_rows, k_cols) = (shape[0], shape[1]);
        let weight = match dtype.as_str() {
            "F32" => Self::upload_bytes(b, &raw, stream)?,
            "BF16" => {
                let mut f32_bytes = Vec::with_capacity(raw.len() * 2);
                for c in raw.chunks_exact(2) {
                    let v = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                    f32_bytes.extend_from_slice(&v.to_le_bytes());
                }
                Self::upload_bytes(b, &f32_bytes, stream)?
            }
            other => {
                return Err(SmallTideError::InvalidModel(format!(
                    "unsupported strict-f32 linear dtype '{other}' for '{name}'"
                )))
            }
        };
        Ok(LinearWeight::F32 { weight, n_rows, k_cols })
    }

    pub fn load_mhc(
        &mut self,
        b: &CudaBackend,
        layer: usize,
        kind: &str, // "attn" or "ffn"
        stream: Stream,
    ) -> Result<Glm5MhcWeights> {
        let p = format!("model.language_model.layers.{layer}.hc_{kind}");
        Ok(Glm5MhcWeights {
            fn_bf16: self.load_tensor_as_bf16(b, &format!("{p}_fn"), stream)?,
            base_f32: self.load_tensor_as_f32(b, &format!("{p}_base"), stream)?,
            scale_f32: self.load_tensor_as_f32(b, &format!("{p}_scale"), stream)?,
        })
    }

    pub fn load_kda_attn(
        &mut self,
        b: &CudaBackend,
        layer: usize,
        prec: DensePrecision,
        stream: Stream,
    ) -> Result<Glm5KdaAttnWeights> {
        let p = format!("model.language_model.layers.{layer}.self_attn");
        // Keep tiny low-rank projections (f_a, f_b, g_a, g_b, b_proj) in BF16 for exact gating
        Ok(Glm5KdaAttnWeights {
            q_proj: self.load_linear(b, &format!("{p}.q_proj.weight"), prec, stream)?,
            k_proj: self.load_linear(b, &format!("{p}.k_proj.weight"), prec, stream)?,
            v_proj: self.load_linear(b, &format!("{p}.v_proj.weight"), prec, stream)?,
            q_conv1d_f32: self.load_tensor_as_f32(b, &format!("{p}.q_conv1d.weight"), stream)?,
            k_conv1d_f32: self.load_tensor_as_f32(b, &format!("{p}.k_conv1d.weight"), stream)?,
            v_conv1d_f32: self.load_tensor_as_f32(b, &format!("{p}.v_conv1d.weight"), stream)?,
            f_a_proj: self.load_linear(b, &format!("{p}.f_a_proj.weight"), DensePrecision::Bf16, stream)?,
            f_b_proj: self.load_linear(b, &format!("{p}.f_b_proj.weight"), DensePrecision::Bf16, stream)?,
            dt_bias_f32: self.load_tensor_as_f32(b, &format!("{p}.dt_bias"), stream)?,
            a_log_f32: self.load_tensor_as_f32(b, &format!("{p}.A_log"), stream)?,
            b_proj: self.load_linear(b, &format!("{p}.b_proj.weight"), DensePrecision::Bf16, stream)?,
            g_a_proj: self.load_linear(b, &format!("{p}.g_a_proj.weight"), DensePrecision::Bf16, stream)?,
            g_b_proj: self.load_linear(b, &format!("{p}.g_b_proj.weight"), DensePrecision::Bf16, stream)?,
            o_norm_f32: self.load_tensor_as_f32(b, &format!("{p}.o_norm.weight"), stream)?,
            o_proj: self.load_linear(b, &format!("{p}.o_proj.weight"), prec, stream)?,
        })
    }

    pub fn load_dsa_attn(
        &mut self,
        b: &CudaBackend,
        layer: usize,
        prec: DensePrecision,
        stream: Stream,
    ) -> Result<Glm5DsaAttnWeights> {
        let p = format!("model.language_model.layers.{layer}.self_attn");
        Ok(Glm5DsaAttnWeights {
            q_a_proj: self.load_linear(b, &format!("{p}.q_a_proj.weight"), prec, stream)?,
            q_a_layernorm_f32: self.load_tensor_as_f32(b, &format!("{p}.q_a_layernorm.weight"), stream)?,
            q_b_proj: self.load_linear(b, &format!("{p}.q_b_proj.weight"), prec, stream)?,
            kv_a_proj_with_mqa: self.load_linear(b, &format!("{p}.kv_a_proj_with_mqa.weight"), prec, stream)?,
            kv_a_layernorm_f32: self.load_tensor_as_f32(b, &format!("{p}.kv_a_layernorm.weight"), stream)?,
            kv_b_proj: self.load_linear(b, &format!("{p}.kv_b_proj.weight"), prec, stream)?,
            o_proj: self.load_linear(b, &format!("{p}.o_proj.weight"), prec, stream)?,
            idx_wq_b: self.load_linear(b, &format!("{p}.indexer.wq_b.weight"), DensePrecision::Bf16, stream)?,
            idx_wk: self.load_linear(b, &format!("{p}.indexer.wk.weight"), DensePrecision::Bf16, stream)?,
            idx_k_norm_w_f32: self.load_tensor_as_f32(b, &format!("{p}.indexer.k_norm.weight"), stream)?,
            idx_k_norm_b_f32: self.load_tensor_as_f32(b, &format!("{p}.indexer.k_norm.bias"), stream)?,
            idx_weights_proj: self.load_linear(b, &format!("{p}.indexer.weights_proj.weight"), DensePrecision::Bf16, stream)?,
            idx_kpool_ape_f32: self.load_tensor_as_f32(b, &format!("{p}.indexer.index_kpool_compress_ape"), stream)?,
            idx_kpool_gate: self.load_linear(b, &format!("{p}.indexer.index_kpool_compress_gate"), DensePrecision::Bf16, stream)?,
        })
    }

    pub fn load_dense_mlp(
        &mut self,
        b: &CudaBackend,
        prefix: &str,
        prec: DensePrecision,
        stream: Stream,
    ) -> Result<Glm5DenseMlpWeights> {
        Ok(Glm5DenseMlpWeights {
            gate_proj: self.load_linear(b, &format!("{prefix}.gate_proj.weight"), prec, stream)?,
            up_proj: self.load_linear(b, &format!("{prefix}.up_proj.weight"), prec, stream)?,
            down_proj: self.load_linear(b, &format!("{prefix}.down_proj.weight"), prec, stream)?,
        })
    }

    pub fn load_layer(
        &mut self,
        b: &CudaBackend,
        cfg: &Glm5Config,
        layer: usize,
        prec: DensePrecision,
        stream: Stream,
    ) -> Result<Glm5LayerWeights> {
        let p = format!("model.language_model.layers.{layer}");
        let hc_attn = self.load_mhc(b, layer, "attn", stream)?;
        let input_layernorm_f32 = self.load_tensor_as_f32(b, &format!("{p}.input_layernorm.weight"), stream)?;
        let attn = if cfg.is_dsa_layer(layer) {
            Glm5AttnWeights::Dsa(self.load_dsa_attn(b, layer, prec, stream)?)
        } else {
            Glm5AttnWeights::Kda(self.load_kda_attn(b, layer, prec, stream)?)
        };
        let hc_ffn = self.load_mhc(b, layer, "ffn", stream)?;
        let post_attention_layernorm_f32 =
            self.load_tensor_as_f32(b, &format!("{p}.post_attention_layernorm.weight"), stream)?;
        let mlp = if cfg.is_moe_layer(layer) {
            let router = Glm5RouterWeights {
                gate_weight_f32: self.load_linear_strict_f32(b, &format!("{p}.mlp.gate.weight"), stream)?,
                e_score_bias_f32: self.load_tensor_as_f32(
                    b,
                    &format!("{p}.mlp.gate.e_score_correction_bias"),
                    stream,
                )?,
            };
            let shared = self.load_dense_mlp(b, &format!("{p}.mlp.shared_experts"), prec, stream)?;
            Glm5MlpWeights::MoE { router, shared }
        } else {
            Glm5MlpWeights::Dense(self.load_dense_mlp(b, &format!("{p}.mlp"), prec, stream)?)
        };

        Ok(Glm5LayerWeights {
            layer_idx: layer,
            hc_attn,
            input_layernorm_f32,
            attn,
            hc_ffn,
            post_attention_layernorm_f32,
            mlp,
        })
    }

    pub fn load_embed_tokens_host(&mut self) -> Result<Vec<u16>> {
        let (dtype, _, raw) = self.read_raw_tensor("model.language_model.embed_tokens.weight")?;
        if dtype != "BF16" {
            return Err(SmallTideError::InvalidModel(format!(
                "expected BF16 embed_tokens, got '{dtype}'"
            )));
        }
        Ok(raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect())
    }

    pub fn load_full_model(
        &mut self,
        b: &CudaBackend,
        cfg: &Glm5Config,
        prec: DensePrecision,
        stream: Stream,
    ) -> Result<Glm5ModelWeights> {
        let embed_tokens_bf16 = self.load_embed_tokens_host()?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            layers.push(self.load_layer(b, cfg, l, prec, stream)?);
        }
        let final_norm_f32 = self.load_tensor_as_f32(b, "model.language_model.norm.weight", stream)?;
        let lm_head = self.load_linear(b, "lm_head.weight", prec, stream)?;
        Ok(Glm5ModelWeights {
            embed_tokens_bf16,
            layers,
            final_norm_f32,
            lm_head,
        })
    }

    /// Loads Layer 45 single-stream MTP drafter weights if present in `model.safetensors.index.json`.
    pub fn load_mtp_layer(
        &mut self,
        b: &CudaBackend,
        cfg: &Glm5Config,
        prec: DensePrecision,
        stream: Stream,
    ) -> Result<Option<Glm5MtpWeights>> {
        let layer = cfg.num_hidden_layers; // Layer 45
        let p = format!("model.language_model.layers.{layer}");
        if !self.weight_map.contains_key(&format!("{p}.eh_proj.weight")) {
            return Ok(None);
        }
        let enorm_f32 = self.load_tensor_as_f32(b, &format!("{p}.enorm.weight"), stream)?;
        let hnorm_f32 = self.load_tensor_as_f32(b, &format!("{p}.hnorm.weight"), stream)?;
        let eh_proj = self.load_linear(b, &format!("{p}.eh_proj.weight"), prec, stream)?;
        let input_layernorm_f32 = self.load_tensor_as_f32(b, &format!("{p}.input_layernorm.weight"), stream)?;
        let attn = self.load_dsa_attn(b, layer, prec, stream)?;
        let post_attention_layernorm_f32 =
            self.load_tensor_as_f32(b, &format!("{p}.post_attention_layernorm.weight"), stream)?;
        let router = Glm5RouterWeights {
            gate_weight_f32: self.load_linear_strict_f32(b, &format!("{p}.mlp.gate.weight"), stream)?,
            e_score_bias_f32: self.load_tensor_as_f32(
                b,
                &format!("{p}.mlp.gate.e_score_correction_bias"),
                stream,
            )?,
        };
        let shared = self.load_dense_mlp(b, &format!("{p}.mlp.shared_experts"), prec, stream)?;
        let shared_head_norm_f32 =
            self.load_tensor_as_f32(b, &format!("{p}.shared_head.norm.weight"), stream)?;
        Ok(Some(Glm5MtpWeights {
            layer_idx: layer,
            enorm_f32,
            hnorm_f32,
            eh_proj,
            input_layernorm_f32,
            attn,
            post_attention_layernorm_f32,
            router,
            shared,
            shared_head_norm_f32,
        }))
    }
}

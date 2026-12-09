//! Dense weight loader for Qwen4-35B-A3B (`RadixArk/Qwen4-35B-A3B-NVFP4` or BF16 checkpoints).
//!
//! Memory layout optimized for BOTH 16 GB cards (RX 9070 XT / RTX 5060 Ti / 5070 Ti) and 96 GB cards:
//! - `embed_tokens [248320, 2048]` stays in **Host RAM (BF16 = 970 MiB, 0 GiB VRAM)** — single row
//!   lookup is 4 KB (< 1 us) and saves nearly 1 GiB of precious VRAM on 16 GB cards!
//! - All 40 layers' dense weights (`hyper_connections`, `linear_attn`, `self_attn`, `shared_expert`,
//!   `ple.key_proj/value_proj`, `lm_head`) can be loaded as **FP8 E4M3FN row-scaled** (`2.21 GiB` VRAM)
//!   or **native BF16** (`4.49 GiB` VRAM), selectable via `DensePrecision`!
//! - All 40 MoE routers (`mlp.gate.weight [256, 2048]`) + `shared_expert_gate [1, 2048]` + norms +
//!   `A_log` + `dt_bias` + conv1d weights stay in exact **FP32** (~85 MiB total)!

use crate::config::{Qwen4Config, Qwen4LayerKind};
use crate::packer::ShardedSafetensors;
use smalltide_core::backend::GemvSegment;
use smalltide_core::{ComputeBackend, DeviceBuf, PinnedBuf, Result, SmallTideError, Stream};
use smalltide_io::quant::{bf16_to_f32, f32_to_fp8_e4m3fn};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DensePrecision {
    /// Per-row FP8 E4M3FN (~2.21 GiB VRAM total — ideal for 16 GB cards & fast bandwidth!).
    Fp8,
    /// Native BF16 (~4.49 GiB VRAM total — zero quantization error on dense projections).
    Bf16,
}

/// Linear weight stored in GPU VRAM (either FP8 E4M3FN + f32 row scales, or BF16, or F32).
pub enum Qwen4LinearWeight {
    Fp8 {
        w: DeviceBuf,
        scales: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
    },
    Bf16 {
        w: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
    },
    F32 {
        w: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
    },
}

impl Qwen4LinearWeight {
    #[inline]
    pub fn dims(&self) -> (usize, usize) {
        match *self {
            Self::Fp8 { n_rows, k_cols, .. }
            | Self::Bf16 { n_rows, k_cols, .. }
            | Self::F32 { n_rows, k_cols, .. } => (n_rows, k_cols),
        }
    }

    #[inline]
    pub fn seg(&self, x: DeviceBuf, y: DeviceBuf) -> GemvSegment {
        match *self {
            Self::Fp8 { w, scales, n_rows, k_cols } => GemvSegment {
                w,
                row_scales: Some(scales),
                x,
                y,
                n_rows,
                k_cols,
                is_bf16: false,
            },
            Self::Bf16 { w, n_rows, k_cols } => GemvSegment {
                w,
                row_scales: None,
                x,
                y,
                n_rows,
                k_cols,
                is_bf16: true,
            },
            Self::F32 { w, n_rows, k_cols } => GemvSegment {
                w,
                row_scales: None,
                x,
                y,
                n_rows,
                k_cols,
                is_bf16: false,
            },
        }
    }

    pub fn matmul_rows<B: ComputeBackend>(
        &self,
        backend: &B,
        y: DeviceBuf,
        x: DeviceBuf,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        match *self {
            Self::Fp8 { w, scales, n_rows, k_cols } => {
                if rows == 1 {
                    backend.gemv_fp8(y, x, w, scales, n_rows, k_cols, stream)
                } else if rows <= 8 {
                    backend.gemm_fp8_rows_decode(y, x, w, scales, rows, n_rows, k_cols, stream)
                } else {
                    backend.gemm_fp8_rows(y, x, w, scales, rows, n_rows, k_cols, stream)
                }
            }
            Self::Bf16 { w, n_rows, k_cols } => {
                if rows == 1 {
                    backend.gemv_bf16(y, x, w, n_rows, k_cols, stream)
                } else {
                    backend.gemm_bf16_rows(y, x, w, rows, n_rows, k_cols, stream)
                }
            }
            Self::F32 { w, n_rows, k_cols } => {
                if rows == 1 {
                    backend.gemv_f32(y, x, w, n_rows, k_cols, stream)
                } else {
                    backend.gemm_f32_rows(y, x, w, rows, n_rows, k_cols, stream)
                }
            }
        }
    }

    /// Fused `y = W @ (silu(g) * u)`: uses fused `gemm_fp8_swiglu_rows` on FP8 weights (`rows <= 8`)
    /// to eliminate standalone `silu_mul` launches + DRAM round-trips!
    pub fn matmul_swiglu_rows<B: ComputeBackend>(
        &self,
        backend: &B,
        y: DeviceBuf,
        g: DeviceBuf,
        u: DeviceBuf,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        match *self {
            Self::Fp8 { w, scales, n_rows, k_cols } => {
                backend.gemm_fp8_swiglu_rows(y, g, u, w, scales, rows, n_rows, k_cols, stream)
            }
            Self::Bf16 { k_cols, .. } | Self::F32 { k_cols, .. } => {
                backend.silu_mul(g, g, u, rows * k_cols, stream)?;
                self.matmul_rows(backend, y, g, rows, stream)
            }
        }
    }

    fn free<B: ComputeBackend>(&self, backend: &B) {
        match *self {
            Self::Fp8 { w, scales, .. } => {
                let _ = backend.free_device(w);
                let _ = backend.free_device(scales);
            }
            Self::Bf16 { w, .. } | Self::F32 { w, .. } => {
                let _ = backend.free_device(w);
            }
        }
    }
}

/// Batched multi-projection helper:
/// - For `rows == 1`: fuses ALL segments (FP8/BF16 + F32) into 1 `gemv_multi` launch.
/// - For `rows >= 2`: groups tensor-core-eligible FP8/BF16 segments (`n_rows % 16 == 0 && k_cols % 32 == 0`)
///   into a dedicated `gemv_multi_rows` call so DFlash2 verify (`rows = 8`) & prefill hit full WMMA
///   Tensor Cores on both Blackwell and RDNA 4, while tiny F32 segments (`in_proj_a/b`, `hc.inject`,
///   `router_w`, `shared_expert_gate`) run together without disabling WMMA for the big matrices!
pub fn matmul_multi_rows<B: ComputeBackend>(
    backend: &B,
    items: &[(&Qwen4LinearWeight, DeviceBuf, DeviceBuf)], // (weight, x, y)
    rows: usize,
    stream: Stream,
) -> Result<()> {
    if rows == 1 {
        let mut segs = Vec::with_capacity(items.len());
        for &(w, x, y) in items {
            segs.push(w.seg(x, y));
        }
        return backend.gemv_multi(&segs, stream);
    }

    if rows > 64 {
        // Group FP8 projections sharing the exact same `x` input into ONE `gemm_fp8_multi_rows` call
        // so `x -> FP16` conversion runs ONCE instead of 2-4x per subblock!
        let mut fp8_groups: Vec<(DeviceBuf, usize, Vec<(DeviceBuf, DeviceBuf, DeviceBuf, usize)>)> = Vec::new();
        let mut others: Vec<(&Qwen4LinearWeight, DeviceBuf, DeviceBuf)> = Vec::new();
        for &(w, x, y) in items {
            if let Qwen4LinearWeight::Fp8 { w: wbuf, scales, n_rows, k_cols } = *w {
                if let Some(grp) = fp8_groups.iter_mut().find(|g| g.0 == x && g.1 == k_cols) {
                    grp.2.push((y, wbuf, scales, n_rows));
                } else {
                    fp8_groups.push((x, k_cols, vec![(y, wbuf, scales, n_rows)]));
                }
            } else {
                others.push((w, x, y));
            }
        }
        for (x, k_cols, outs) in fp8_groups {
            backend.gemm_fp8_multi_rows(x, &outs, rows, k_cols, stream)?;
        }
        for (w, x, y) in others {
            w.matmul_rows(backend, y, x, rows, stream)?;
        }
        return Ok(());
    }

    let mut fp8_wmma = Vec::new();
    let mut bf16_wmma = Vec::new();
    let mut rest_segs = Vec::new();
    let mut rest_items = Vec::new();

    for &(w, x, y) in items {
        let sg = w.seg(x, y);
        let aligned = sg.n_rows % 16 == 0 && sg.k_cols % 32 == 0;
        if aligned && !sg.is_bf16 && sg.row_scales.is_some() {
            fp8_wmma.push(sg);
        } else if aligned && sg.is_bf16 {
            bf16_wmma.push(sg);
        } else {
            rest_segs.push(sg);
            rest_items.push((w, x, y));
        }
    }

    if !fp8_wmma.is_empty() {
        backend.gemv_multi_rows(&fp8_wmma, rows, stream)?;
    }
    if !bf16_wmma.is_empty() {
        backend.gemv_multi_rows(&bf16_wmma, rows, stream)?;
    }
    if !rest_items.is_empty() {
        if rest_segs.len() > 1 && rows <= 8 && rest_segs.iter().all(|sg| !sg.is_bf16 && sg.row_scales.is_none() && sg.k_cols % 4 == 0) {
            // Fuses F32 pairs (`in_proj_a + in_proj_b`, `shared_expert_gate + router_w`) into 1 zero-SMEM launch!
            backend.gemv_multi_rows(&rest_segs, rows, stream)?;
        } else {
            for (w, x, y) in rest_items {
                w.matmul_rows(backend, y, x, rows, stream)?;
            }
        }
    }
    Ok(())
}

/// Hyper-Connection GatedResidual weights (`attn_hyper_connection`, `mlp_hyper_connection`, final mixer).
pub struct Qwen4HcWeights {
    pub hc_norm: DeviceBuf,              // [hc_hidden=8192] f32 (1+w)
    pub down: Qwen4LinearWeight,         // [256, 8192]
    pub up: Qwen4LinearWeight,           // [8192, 256]
    pub inject: Option<Qwen4LinearWeight>, // [4, 8192] f32 (None for final hyper_connection_mixer)
}

/// Layer-1 PLE dense projection & dilated conv weights (the 19.1 GiB n-gram table stays on NVMe!).
pub struct Qwen4PleWeights {
    pub key_proj: Qwen4LinearWeight,   // [8192, 2048]
    pub value_proj: Qwen4LinearWeight, // [2048, 2048]
    pub norm_key: DeviceBuf,           // [8192] f32 (1+w)
    pub norm_query: DeviceBuf,         // [8192] f32 (1+w)
    pub norm_conv: DeviceBuf,          // [8192] f32 (1+w)
    pub conv1d_w: DeviceBuf,           // [8192, 4] f32
}

/// Gated DeltaNet (`linear_attention`) layer dense weights.
pub struct Qwen4GdnWeights {
    pub in_proj_qkv: Qwen4LinearWeight, // [8192, 2048]
    pub in_proj_z: Qwen4LinearWeight,   // [4096, 2048]
    pub in_proj_a: Qwen4LinearWeight,   // [32, 2048] f32
    pub in_proj_b: Qwen4LinearWeight,   // [32, 2048] f32
    pub conv1d_w: DeviceBuf,            // [8192, 4] f32
    pub a_log: DeviceBuf,               // [32] f32
    pub dt_bias: DeviceBuf,             // [32] f32
    pub norm_w: DeviceBuf,              // [128] f32 (1-centered!)
    pub out_proj: Qwen4LinearWeight,    // [2048, 4096]
}

/// Qwen Sparse Attention (`full_attention`) layer dense weights.
pub struct Qwen4QsaWeights {
    pub q_proj: Qwen4LinearWeight,        // [8192, 2048] (16 heads x 512 = q+gate)
    pub k_proj: Qwen4LinearWeight,        // [512, 2048]
    pub v_proj: Qwen4LinearWeight,        // [512, 2048]
    pub o_proj: Qwen4LinearWeight,        // [2048, 4096]
    pub q_norm: DeviceBuf,                // [256] f32 (1+w)
    pub k_norm: DeviceBuf,                // [256] f32 (1+w)
    pub index_qk_proj: Qwen4LinearWeight, // [640, 2048]
    pub index_q_ln: DeviceBuf,            // [128] f32 (1+w)
    pub index_k_ln: DeviceBuf,            // [128] f32 (1+w)
}

pub enum Qwen4AttnWeights {
    Gdn(Qwen4GdnWeights),
    Qsa(Qwen4QsaWeights),
}

pub struct Qwen4LayerWeights {
    pub ple: Option<Qwen4PleWeights>,
    pub attn_hc: Qwen4HcWeights,
    pub attn: Qwen4AttnWeights,
    pub mlp_hc: Qwen4HcWeights,
    pub router_w: Qwen4LinearWeight,      // [256, 2048] f32
    pub shared_gate_proj: Qwen4LinearWeight, // [512, 2048]
    pub shared_up_proj: Qwen4LinearWeight,   // [512, 2048]
    pub shared_down_proj: Qwen4LinearWeight, // [2048, 512]
    pub shared_expert_gate: Qwen4LinearWeight, // [1, 2048] f32
}

/// Complete dense weights of Qwen4-35B-A3B (`embed_tokens` in Host RAM, everything else in VRAM).
pub struct Qwen4DenseWeights<B: ComputeBackend> {
    backend: Arc<B>,
    /// Host RAM BF16 `embed_tokens [vocab_size, hidden_size]` (`970 MiB` RAM, **0 VRAM**!).
    pub embed_tokens_bf16: Vec<u16>,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub layers: Vec<Qwen4LayerWeights>,
    pub final_hc_mixer: Qwen4HcWeights,
    pub lm_head: Qwen4LinearWeight,
    pub vram_bytes: usize,
}

/// Optional PEFT LoRA adapter merged in-memory into dense weights during model load
/// (`SMALLTIDE_QWEN4_LORA=/path/to/lora_dir`, optional `SMALLTIDE_QWEN4_LORA_SCALE=1.0`).
/// Zero extra VRAM and zero runtime latency overhead!
struct Qwen4PeftLoraEntry {
    n_rows: usize,
    k_cols: usize,
    rank: usize,
    a: Vec<f32>, // [rank, k_cols]
    b: Vec<f32>, // [n_rows, rank]
    applied: bool,
}

struct Qwen4PeftLora {
    source: PathBuf,
    user_scale: f32,
    alpha: f32,
    use_rslora: bool,
    entries: HashMap<String, Qwen4PeftLoraEntry>,
    global_max_delta: f32,
    total_merge_ms: f64,
}

fn canonical_lora_key(raw: &str) -> String {
    let mut s = raw.trim();
    if let Some(rest) = s.strip_suffix(".weight") {
        s = rest;
    }
    loop {
        if let Some(rest) = s.strip_prefix("base_model.model.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("model.language_model.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("language_model.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("model.") {
            s = rest;
        } else {
            break;
        }
    }
    s.to_string()
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            f32::from_bits(sign | ((e as u32) << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

impl Qwen4PeftLora {
    fn from_env() -> Result<Option<Self>> {
        let Ok(raw) = std::env::var("SMALLTIDE_QWEN4_LORA") else {
            return Ok(None);
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        let user_scale: f32 = std::env::var("SMALLTIDE_QWEN4_LORA_SCALE")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1.0);
        if user_scale == 0.0 {
            eprintln!("[qwen4-lora] Disabled (SMALLTIDE_QWEN4_LORA_SCALE=0)");
            return Ok(None);
        }
        Self::load_from_path(Path::new(trimmed), user_scale).map(Some)
    }

    fn load_from_path(path: &Path, user_scale: f32) -> Result<Self> {
        let (st_path, cfg_path) = if path.is_dir() {
            (path.join("adapter_model.safetensors"), path.join("adapter_config.json"))
        } else {
            let parent = path.parent().unwrap_or_else(|| Path::new("."));
            (path.to_path_buf(), parent.join("adapter_config.json"))
        };
        if !st_path.exists() {
            return Err(SmallTideError::InvalidModel(format!(
                "SMALLTIDE_QWEN4_LORA safetensors not found: {}",
                st_path.display()
            )));
        }

        let mut cfg_alpha: Option<f32> = None;
        let mut use_rslora = false;
        if cfg_path.exists() {
            if let Ok(txt) = std::fs::read_to_string(&cfg_path) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                    cfg_alpha = v.get("lora_alpha").and_then(|x| x.as_f64()).map(|x| x as f32);
                    use_rslora = v.get("use_rslora").and_then(|x| x.as_bool()).unwrap_or(false);
                }
            }
        }

        let bytes = std::fs::read(&st_path)?;
        if bytes.len() < 8 {
            return Err(SmallTideError::InvalidModel(format!(
                "invalid safetensors file: {}",
                st_path.display()
            )));
        }
        let hdr_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        let data_base = 8 + hdr_len;
        if data_base > bytes.len() {
            return Err(SmallTideError::InvalidModel(format!(
                "truncated safetensors header: {}",
                st_path.display()
            )));
        }
        let hdr: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&bytes[8..data_base]).map_err(|e| {
                SmallTideError::InvalidModel(format!("parse LoRA safetensors header: {e}"))
            })?;

        let read_mat = |key: &str| -> Result<(usize, usize, Vec<f32>)> {
            let meta = hdr.get(key).ok_or_else(|| {
                SmallTideError::InvalidModel(format!("missing LoRA tensor '{key}'"))
            })?;
            let dtype = meta.get("dtype").and_then(|v| v.as_str()).unwrap_or("");
            let shape: Vec<usize> = meta
                .get("shape")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect())
                .unwrap_or_default();
            if shape.len() != 2 {
                return Err(SmallTideError::InvalidModel(format!(
                    "expected 2D LoRA tensor '{key}', got {shape:?}"
                )));
            }
            let offs = meta
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| SmallTideError::InvalidModel(format!("missing offsets for '{key}'")))?;
            let o0 = offs[0].as_u64().unwrap_or(0) as usize;
            let o1 = offs[1].as_u64().unwrap_or(0) as usize;
            let slice = &bytes[data_base + o0..data_base + o1];
            let vals: Vec<f32> = match dtype {
                "F32" => slice
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
                "BF16" => slice
                    .chunks_exact(2)
                    .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect(),
                "F16" => slice
                    .chunks_exact(2)
                    .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect(),
                other => {
                    return Err(SmallTideError::InvalidModel(format!(
                        "unsupported LoRA dtype '{other}' for '{key}'"
                    )));
                }
            };
            Ok((shape[0], shape[1], vals))
        };

        let mut a_keys: HashMap<String, String> = HashMap::new();
        let mut b_keys: HashMap<String, String> = HashMap::new();
        for k in hdr.keys() {
            if k == "__metadata__" {
                continue;
            }
            if let Some(stem) = k.strip_suffix(".lora_A.weight").or_else(|| k.strip_suffix(".lora_A")) {
                a_keys.insert(canonical_lora_key(stem), k.clone());
            } else if let Some(stem) = k.strip_suffix(".lora_B.weight").or_else(|| k.strip_suffix(".lora_B")) {
                b_keys.insert(canonical_lora_key(stem), k.clone());
            }
        }

        let mut entries = HashMap::with_capacity(a_keys.len());
        let mut default_rank = 1usize;
        for (canon, ka) in a_keys {
            let Some(kb) = b_keys.get(&canon) else {
                continue;
            };
            let (rank_a, k_cols, a) = read_mat(&ka)?;
            let (n_rows, rank_b, b) = read_mat(kb)?;
            if rank_a != rank_b || rank_a == 0 {
                return Err(SmallTideError::InvalidModel(format!(
                    "LoRA rank mismatch for '{canon}': A=[{rank_a},{k_cols}] B=[{n_rows},{rank_b}]"
                )));
            }
            default_rank = rank_a;
            entries.insert(
                canon,
                Qwen4PeftLoraEntry {
                    n_rows,
                    k_cols,
                    rank: rank_a,
                    a,
                    b,
                    applied: false,
                },
            );
        }

        let alpha = cfg_alpha.unwrap_or(default_rank as f32);
        Ok(Self {
            source: path.to_path_buf(),
            user_scale,
            alpha,
            use_rslora,
            entries,
            global_max_delta: 0.0,
            total_merge_ms: 0.0,
        })
    }

    #[inline]
    fn keep_exact_f32(&self) -> bool {
        self.entries.len() <= 8
    }

    fn merge_into_matrix(
        &mut self,
        tensor_name: &str,
        orig_rows: usize,
        k_cols: usize,
        dtype: &mut String,
        raw: &mut Vec<u8>,
    ) -> Result<bool> {
        let canon = canonical_lora_key(tensor_name);
        let verbose = self.entries.len() <= 8;
        let keep_f32 = self.keep_exact_f32();
        let alpha = self.alpha;
        let use_rslora = self.use_rslora;
        let user_scale = self.user_scale;
        let Some(entry) = self.entries.get_mut(&canon) else {
            return Ok(false);
        };
        if entry.n_rows != orig_rows || entry.k_cols != k_cols {
            return Err(SmallTideError::InvalidModel(format!(
                "LoRA shape mismatch for '{tensor_name}': base=[{orig_rows},{k_cols}] lora=[{},{}]",
                entry.n_rows, entry.k_cols
            )));
        }
        let tm0 = Instant::now();
        let mut vals: Vec<f32> = match dtype.as_str() {
            "F32" => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            "BF16" => raw
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            other => {
                return Err(SmallTideError::InvalidModel(format!(
                    "unsupported base dtype '{other}' for LoRA merge on '{tensor_name}'"
                )));
            }
        };
        let scale = if use_rslora {
            alpha / (entry.rank as f32).sqrt()
        } else {
            alpha / (entry.rank as f32)
        } * user_scale;

        let rank = entry.rank;
        let a = entry.a.as_slice();
        let b = entry.b.as_slice();
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(16);
        let rows_per = orig_rows.div_ceil(n_threads).max(1);
        let max_delta = if orig_rows >= 64 && n_threads > 1 {
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                let mut rem = vals.as_mut_slice();
                let mut r0 = 0usize;
                while r0 < orig_rows {
                    let take = (orig_rows - r0).min(rows_per);
                    let (blk, rest) = rem.split_at_mut(take * k_cols);
                    rem = rest;
                    let b_slice = &b[r0 * rank..(r0 + take) * rank];
                    handles.push(s.spawn(move || {
                        let mut local_max = 0.0f32;
                        let mut row_delta = vec![0.0f32; k_cols];
                        for lr in 0..take {
                            row_delta.fill(0.0);
                            let b_row = &b_slice[lr * rank..(lr + 1) * rank];
                            for k in 0..rank {
                                let bk = b_row[k] * scale;
                                if bk == 0.0 {
                                    continue;
                                }
                                let a_row = &a[k * k_cols..(k + 1) * k_cols];
                                for c in 0..k_cols {
                                    row_delta[c] += bk * a_row[c];
                                }
                            }
                            let dst_row = &mut blk[lr * k_cols..(lr + 1) * k_cols];
                            for c in 0..k_cols {
                                let d = row_delta[c];
                                dst_row[c] += d;
                                let ad = d.abs();
                                if ad > local_max {
                                    local_max = ad;
                                }
                            }
                        }
                        local_max
                    }));
                    r0 += take;
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or(0.0))
                    .fold(0.0f32, f32::max)
            })
        } else {
            let mut local_max = 0.0f32;
            let mut row_delta = vec![0.0f32; k_cols];
            for r in 0..orig_rows {
                row_delta.fill(0.0);
                let b_row = &b[r * rank..(r + 1) * rank];
                for k in 0..rank {
                    let bk = b_row[k] * scale;
                    if bk == 0.0 {
                        continue;
                    }
                    let a_row = &a[k * k_cols..(k + 1) * k_cols];
                    for c in 0..k_cols {
                        row_delta[c] += bk * a_row[c];
                    }
                }
                let dst_row = &mut vals[r * k_cols..(r + 1) * k_cols];
                for c in 0..k_cols {
                    let d = row_delta[c];
                    dst_row[c] += d;
                    let ad = d.abs();
                    if ad > local_max {
                        local_max = ad;
                    }
                }
            }
            local_max
        };
        entry.applied = true;
        if max_delta > self.global_max_delta {
            self.global_max_delta = max_delta;
        }
        self.total_merge_ms += tm0.elapsed().as_secs_f64() * 1000.0;
        if verbose {
            eprintln!(
                "[qwen4-lora] Merged {} [{orig_rows}x{k_cols}] -> {} (r={rank}, alpha={}, scale={:.2}, max|dW|={:.6})",
                canon,
                if keep_f32 { "exact F32" } else { "FP8/BF16" },
                self.alpha,
                self.user_scale,
                max_delta
            );
        }

        let mut out_bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            out_bytes.extend_from_slice(&v.to_le_bytes());
        }
        *raw = out_bytes;
        *dtype = "F32".to_string();
        Ok(keep_f32)
    }

    fn log_summary(&self) {
        let total = self.entries.len();
        let applied = self.entries.values().filter(|e| e.applied).count();
        eprintln!(
            "[qwen4-lora] Applied {applied}/{total} PEFT LoRA matrices from {} (scale={:.2}, alpha={}, rslora={}, max|dW|={:.5}, mode={}, merge={:.0} ms)",
            self.source.display(),
            self.user_scale,
            self.alpha,
            self.use_rslora,
            self.global_max_delta,
            if self.keep_exact_f32() { "exact-F32" } else { "dense-prec" },
            self.total_merge_ms
        );
        if applied < total {
            let missing: Vec<&str> = self
                .entries
                .iter()
                .filter(|(_, e)| !e.applied)
                .map(|(k, _)| k.as_str())
                .collect();
            eprintln!("[qwen4-lora] WARNING: unmatched LoRA keys ({}): {:?}", missing.len(), &missing[..missing.len().min(10)]);
        }
    }
}

pub(crate) struct Uploader<'a, B: ComputeBackend> {
    backend: &'a B,
    pinned: PinnedBuf,
    stream: Stream,
    lora: Option<Qwen4PeftLora>,
    pub(crate) vram_bytes: usize,
}

impl<'a, B: ComputeBackend> Uploader<'a, B> {
    pub(crate) fn new(backend: &'a B, stream: Stream) -> Result<Self> {
        let pinned = backend.alloc_pinned(64 * 1024 * 1024)?;
        Ok(Self {
            backend,
            pinned,
            stream,
            lora: None,
            vram_bytes: 0,
        })
    }

    pub(crate) fn with_env_lora(mut self) -> Result<Self> {
        self.lora = Qwen4PeftLora::from_env()?;
        Ok(self)
    }

    pub(crate) fn finish_lora(&self) {
        if let Some(ref lora) = self.lora {
            lora.log_summary();
        }
    }

    pub(crate) fn upload_bytes(&mut self, data: &[u8]) -> Result<DeviceBuf> {
        let dev = self.backend.alloc_device(data.len().max(16))?;
        self.vram_bytes += data.len().max(16);
        let chunk_max = self.pinned.size_bytes;
        let mut off = 0usize;
        while off < data.len() {
            let take = (data.len() - off).min(chunk_max);
            unsafe {
                let dst = self.backend.pinned_as_mut_slice(self.pinned)?;
                dst[..take].copy_from_slice(&data[off..off + take]);
            }
            self.backend
                .memcpy_h2d_async(dev, off, self.pinned, 0, take, self.stream)?;
            self.backend.sync_stream(self.stream)?;
            off += take;
        }
        Ok(dev)
    }

    fn upload_f32(&mut self, vals: &[f32]) -> Result<DeviceBuf> {
        let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
        self.upload_bytes(bytes)
    }

    fn load_f32_vec(st: &mut ShardedSafetensors, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (dtype, shape, raw) = st.read_tensor_bytes(name)?;
        let vals = match dtype.as_str() {
            "F32" => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            "BF16" => raw
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            other => {
                return Err(SmallTideError::InvalidModel(format!(
                    "unsupported dense dtype '{other}' for '{name}'"
                )));
            }
        };
        Ok((shape, vals))
    }

    pub(crate) fn upload_tensor_f32(&mut self, st: &mut ShardedSafetensors, name: &str) -> Result<DeviceBuf> {
        let (_shape, vals) = Self::load_f32_vec(st, name)?;
        self.upload_f32(&vals)
    }

    pub(crate) fn upload_linear(
        &mut self,
        st: &mut ShardedSafetensors,
        name: &str,
        prec: DensePrecision,
        force_f32: bool,
    ) -> Result<Qwen4LinearWeight> {
        self.upload_linear_opts(st, name, prec, force_f32, false)
    }

    pub(crate) fn upload_linear_padded16(
        &mut self,
        st: &mut ShardedSafetensors,
        name: &str,
        prec: DensePrecision,
    ) -> Result<Qwen4LinearWeight> {
        self.upload_linear_opts(st, name, prec, false, true)
    }

    fn upload_linear_opts(
        &mut self,
        st: &mut ShardedSafetensors,
        name: &str,
        prec: DensePrecision,
        force_f32: bool,
        pad_rows_to_16: bool,
    ) -> Result<Qwen4LinearWeight> {
        let (mut dtype, shape, mut raw) = st.read_tensor_bytes(name)?;
        if shape.len() != 2 {
            return Err(SmallTideError::InvalidModel(format!(
                "expected 2D matrix for '{name}', got {shape:?}"
            )));
        }
        let orig_rows = shape[0];
        let k_cols = shape[1];
        // Keep LoRA-merged matrices in exact F32 so small RL deltas (~1e-4) aren't erased by FP8/BF16 rounding!
        let mut lora_merged = false;
        if let Some(ref mut lora) = self.lora {
            lora_merged = lora.merge_into_matrix(name, orig_rows, k_cols, &mut dtype, &mut raw)?;
        }
        let n_rows = if pad_rows_to_16 && orig_rows % 16 != 0 {
            let padded = orig_rows.div_ceil(16) * 16;
            let elem_bytes = if dtype == "F32" { 4 } else { 2 };
            raw.resize(padded * k_cols * elem_bytes, 0);
            padded
        } else {
            orig_rows
        };

        if force_f32 || lora_merged || (k_cols % 16 != 0) {
            let vals: Vec<f32> = match dtype.as_str() {
                "F32" => raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
                "BF16" => raw
                    .chunks_exact(2)
                    .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect(),
                other => {
                    return Err(SmallTideError::InvalidModel(format!(
                        "unsupported matrix dtype '{other}' for '{name}'"
                    )));
                }
            };
            let w = self.upload_f32(&vals)?;
            return Ok(Qwen4LinearWeight::F32 { w, n_rows, k_cols });
        }

        match prec {
            DensePrecision::Bf16 => {
                let bf16_bytes: Vec<u8> = match dtype.as_str() {
                    "BF16" => raw,
                    "F32" => {
                        let mut out = Vec::with_capacity(n_rows * k_cols * 2);
                        for c in raw.chunks_exact(4) {
                            let f = f32::from_le_bytes(c.try_into().unwrap());
                            let b = ((f.to_bits() + 0x7FFF + ((f.to_bits() >> 16) & 1)) >> 16) as u16;
                            out.extend_from_slice(&b.to_le_bytes());
                        }
                        out
                    }
                    other => {
                        return Err(SmallTideError::InvalidModel(format!(
                            "unsupported matrix dtype '{other}' for '{name}'"
                        )));
                    }
                };
                let w = self.upload_bytes(&bf16_bytes)?;
                Ok(Qwen4LinearWeight::Bf16 { w, n_rows, k_cols })
            }
            DensePrecision::Fp8 => {
                // Per-row FP8 E4M3FN quantization (parallelized via std::thread::scope for fast load!).
                let is_bf16 = dtype == "BF16";
                if !is_bf16 && dtype != "F32" {
                    return Err(SmallTideError::InvalidModel(format!(
                        "unsupported matrix dtype '{dtype}' for '{name}'"
                    )));
                }
                let mut fp8 = vec![0u8; n_rows * k_cols];
                let mut scales = vec![0.0f32; n_rows];
                let row_in_bytes = k_cols * if is_bf16 { 2 } else { 4 };
                let n_threads = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(16);
                let rows_per = n_rows.div_ceil(n_threads).max(1);
                let raw_slice = raw.as_slice();
                std::thread::scope(|s| {
                    let mut fp8_rem = fp8.as_mut_slice();
                    let mut sc_rem = scales.as_mut_slice();
                    let mut r0 = 0usize;
                    while r0 < n_rows {
                        let take = (n_rows - r0).min(rows_per);
                        let (fp8_blk, fp8_rest) = fp8_rem.split_at_mut(take * k_cols);
                        let (sc_blk, sc_rest) = sc_rem.split_at_mut(take);
                        fp8_rem = fp8_rest;
                        sc_rem = sc_rest;
                        let start_r = r0;
                        s.spawn(move || {
                            for local_r in 0..take {
                                let r = start_r + local_r;
                                let src_row = &raw_slice[r * row_in_bytes..(r + 1) * row_in_bytes];
                                let dst_row = &mut fp8_blk[local_r * k_cols..(local_r + 1) * k_cols];
                                let mut amax = 0.0f32;
                                if is_bf16 {
                                    for c in 0..k_cols {
                                        let v = bf16_to_f32(u16::from_le_bytes([src_row[2 * c], src_row[2 * c + 1]]));
                                        amax = amax.max(v.abs());
                                    }
                                    let sc = (amax / 448.0).max(1e-12);
                                    let inv = 1.0 / sc;
                                    sc_blk[local_r] = sc;
                                    for c in 0..k_cols {
                                        let v = bf16_to_f32(u16::from_le_bytes([src_row[2 * c], src_row[2 * c + 1]]));
                                        dst_row[c] = f32_to_fp8_e4m3fn(v * inv);
                                    }
                                } else {
                                    for c in 0..k_cols {
                                        let v = f32::from_le_bytes(src_row[4 * c..4 * c + 4].try_into().unwrap());
                                        amax = amax.max(v.abs());
                                    }
                                    let sc = (amax / 448.0).max(1e-12);
                                    let inv = 1.0 / sc;
                                    sc_blk[local_r] = sc;
                                    for c in 0..k_cols {
                                        let v = f32::from_le_bytes(src_row[4 * c..4 * c + 4].try_into().unwrap());
                                        dst_row[c] = f32_to_fp8_e4m3fn(v * inv);
                                    }
                                }
                            }
                        });
                        r0 += take;
                    }
                });
                let w = self.upload_bytes(&fp8)?;
                let sc_dev = self.upload_f32(&scales)?;
                Ok(Qwen4LinearWeight::Fp8 {
                    w,
                    scales: sc_dev,
                    n_rows,
                    k_cols,
                })
            }
        }
    }
}

impl<'a, B: ComputeBackend> Drop for Uploader<'a, B> {
    fn drop(&mut self) {
        let _ = self.backend.free_pinned(self.pinned);
    }
}

impl<B: ComputeBackend> Qwen4DenseWeights<B> {
    pub fn load(
        backend: Arc<B>,
        cfg: &Qwen4Config,
        model_dir: &Path,
        dense_prec: DensePrecision,
        lm_head_prec: DensePrecision,
        stream: Stream,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let mut st = ShardedSafetensors::open(model_dir)?;
        let mut up = Uploader::new(&*backend, stream)?.with_env_lora()?;

        // 1. Host RAM embed_tokens [vocab_size, hidden_size] BF16 (0 VRAM!).
        let (et_dtype, et_shape, et_raw) = st.read_tensor_bytes("model.language_model.embed_tokens.weight")?;
        if et_shape != [cfg.vocab_size, cfg.hidden_size] {
            return Err(SmallTideError::InvalidModel(format!(
                "embed_tokens shape mismatch: {:?} != [{}, {}]",
                et_shape, cfg.vocab_size, cfg.hidden_size
            )));
        }
        let embed_tokens_bf16: Vec<u16> = match et_dtype.as_str() {
            "BF16" => et_raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect(),
            "F32" => et_raw
                .chunks_exact(4)
                .map(|c| {
                    let f = f32::from_le_bytes(c.try_into().unwrap());
                    ((f.to_bits() + 0x7FFF + ((f.to_bits() >> 16) & 1)) >> 16) as u16
                })
                .collect(),
            other => {
                return Err(SmallTideError::InvalidModel(format!(
                    "unsupported embed_tokens dtype '{other}'"
                )));
            }
        };

        let load_hc = |up: &mut Uploader<'_, B>, st: &mut ShardedSafetensors, pfx: &str, has_inj: bool| -> Result<Qwen4HcWeights> {
            let hc_norm = up.upload_tensor_f32(st, &format!("{pfx}.hc_norm.weight"))?;
            let down = up.upload_linear(st, &format!("{pfx}.input_mix_weight_down.weight"), dense_prec, false)?;
            let up_w = up.upload_linear(st, &format!("{pfx}.input_mix_weight_up.weight"), dense_prec, false)?;
            let inject = if has_inj {
                // Pad [4, 8192] -> [16, 8192] FP8/BF16 so it fuses into `hc.down` WMMA launch (0 extra launch!)
                Some(up.upload_linear_padded16(st, &format!("{pfx}.block_inject_weight.weight"), dense_prec)?)
            } else {
                None
            };
            Ok(Qwen4HcWeights {
                hc_norm,
                down,
                up: up_w,
                inject,
            })
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("model.language_model.layers.{l}");
            let ple = if cfg.has_ple(l) {
                let pp = format!("{lp}.ple");
                let key_proj = up.upload_linear(&mut st, &format!("{pp}.key_proj.weight"), dense_prec, false)?;
                let value_proj = up.upload_linear(&mut st, &format!("{pp}.value_proj.weight"), dense_prec, false)?;
                let norm_key = up.upload_tensor_f32(&mut st, &format!("{pp}.norm_key.weight"))?;
                let norm_query = up.upload_tensor_f32(&mut st, &format!("{pp}.norm_query.weight"))?;
                let norm_conv = up.upload_tensor_f32(&mut st, &format!("{pp}.norm_conv.weight"))?;
                let conv1d_w = up.upload_tensor_f32(&mut st, &format!("{pp}.conv1d.weight"))?;
                Some(Qwen4PleWeights {
                    key_proj,
                    value_proj,
                    norm_key,
                    norm_query,
                    norm_conv,
                    conv1d_w,
                })
            } else {
                None
            };

            let attn_hc = load_hc(&mut up, &mut st, &format!("{lp}.attn_hyper_connection"), true)?;
            let attn = match cfg.layer_kinds[l] {
                Qwen4LayerKind::LinearAttention => {
                    let ap = format!("{lp}.linear_attn");
                    Qwen4AttnWeights::Gdn(Qwen4GdnWeights {
                        in_proj_qkv: up.upload_linear(&mut st, &format!("{ap}.in_proj_qkv.weight"), dense_prec, false)?,
                        in_proj_z: up.upload_linear(&mut st, &format!("{ap}.in_proj_z.weight"), dense_prec, false)?,
                        in_proj_a: up.upload_linear(&mut st, &format!("{ap}.in_proj_a.weight"), dense_prec, false)?,
                        in_proj_b: up.upload_linear(&mut st, &format!("{ap}.in_proj_b.weight"), dense_prec, false)?,
                        conv1d_w: up.upload_tensor_f32(&mut st, &format!("{ap}.conv1d.weight"))?,
                        a_log: up.upload_tensor_f32(&mut st, &format!("{ap}.A_log"))?,
                        dt_bias: up.upload_tensor_f32(&mut st, &format!("{ap}.dt_bias"))?,
                        norm_w: up.upload_tensor_f32(&mut st, &format!("{ap}.norm.weight"))?,
                        out_proj: up.upload_linear(&mut st, &format!("{ap}.out_proj.weight"), dense_prec, false)?,
                    })
                }
                Qwen4LayerKind::FullAttention => {
                    let ap = format!("{lp}.self_attn");
                    Qwen4AttnWeights::Qsa(Qwen4QsaWeights {
                        q_proj: up.upload_linear(&mut st, &format!("{ap}.q_proj.weight"), dense_prec, false)?,
                        k_proj: up.upload_linear(&mut st, &format!("{ap}.k_proj.weight"), dense_prec, false)?,
                        v_proj: up.upload_linear(&mut st, &format!("{ap}.v_proj.weight"), dense_prec, false)?,
                        o_proj: up.upload_linear(&mut st, &format!("{ap}.o_proj.weight"), dense_prec, false)?,
                        q_norm: up.upload_tensor_f32(&mut st, &format!("{ap}.q_norm.weight"))?,
                        k_norm: up.upload_tensor_f32(&mut st, &format!("{ap}.k_norm.weight"))?,
                        index_qk_proj: up.upload_linear(&mut st, &format!("{ap}.indexer.index_qk_proj.weight"), dense_prec, false)?,
                        index_q_ln: up.upload_tensor_f32(&mut st, &format!("{ap}.indexer.q_layernorm.weight"))?,
                        index_k_ln: up.upload_tensor_f32(&mut st, &format!("{ap}.indexer.k_layernorm.weight"))?,
                    })
                }
            };
            let mlp_hc = load_hc(&mut up, &mut st, &format!("{lp}.mlp_hyper_connection"), true)?;
            let mp = format!("{lp}.mlp");
            let router_f32 = std::env::var("SMALLTIDE_QWEN4_ROUTER_F32")
                .map_or(false, |v| v.trim() == "1");
            let router_w = up.upload_linear(&mut st, &format!("{mp}.gate.weight"), dense_prec, router_f32)?;
            let shared_gate_proj = up.upload_linear(&mut st, &format!("{mp}.shared_expert.gate_proj.weight"), dense_prec, false)?;
            let shared_up_proj = up.upload_linear(&mut st, &format!("{mp}.shared_expert.up_proj.weight"), dense_prec, false)?;
            let shared_down_proj = up.upload_linear(&mut st, &format!("{mp}.shared_expert.down_proj.weight"), dense_prec, false)?;
            // Pad [1, 2048] -> [16, 2048] FP8/BF16 so it fuses with shared_gate + shared_up in 1 WMMA launch!
            let shared_expert_gate = up.upload_linear_padded16(&mut st, &format!("{mp}.shared_expert_gate.weight"), dense_prec)?;

            layers.push(Qwen4LayerWeights {
                ple,
                attn_hc,
                attn,
                mlp_hc,
                router_w,
                shared_gate_proj,
                shared_up_proj,
                shared_down_proj,
                shared_expert_gate,
            });
        }

        let final_hc_mixer = load_hc(&mut up, &mut st, "model.language_model.hyper_connection_mixer", false)?;
        let lm_head = up.upload_linear(&mut st, "lm_head.weight", lm_head_prec, false)?;
        up.finish_lora();
        let vram_bytes = up.vram_bytes;
        drop(up);

        eprintln!(
            "[qwen4-weights] Loaded 40 dense layers ({:?}) + lm_head ({:?}) in {:.2}s: {:.2} GiB VRAM (+ {:.0} MiB RAM embed_tokens)",
            dense_prec,
            lm_head_prec,
            t0.elapsed().as_secs_f64(),
            vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            (embed_tokens_bf16.len() * 2) as f64 / (1024.0 * 1024.0),
        );

        Ok(Self {
            backend,
            embed_tokens_bf16,
            hidden_size: cfg.hidden_size,
            vocab_size: cfg.vocab_size,
            layers,
            final_hc_mixer,
            lm_head,
            vram_bytes,
        })
    }

    /// Fills `out [tokens.len() * hidden_size]` f32 from Host RAM BF16 `embed_tokens`.
    pub fn lookup_embeddings(&self, tokens: &[u32], out: &mut [f32]) {
        let h = self.hidden_size;
        for (r, &tok) in tokens.iter().enumerate() {
            let tid = (tok as usize).min(self.vocab_size - 1);
            let src = &self.embed_tokens_bf16[tid * h..(tid + 1) * h];
            let dst = &mut out[r * h..(r + 1) * h];
            for (d, &b) in dst.iter_mut().zip(src.iter()) {
                *d = bf16_to_f32(b);
            }
        }
    }
}

impl<B: ComputeBackend> Drop for Qwen4DenseWeights<B> {
    fn drop(&mut self) {
        let b = &*self.backend;
        let free_hc = |hc: &Qwen4HcWeights| {
            let _ = b.free_device(hc.hc_norm);
            hc.down.free(b);
            hc.up.free(b);
            if let Some(ref inj) = hc.inject {
                inj.free(b);
            }
        };
        for l in &self.layers {
            if let Some(ref ple) = l.ple {
                ple.key_proj.free(b);
                ple.value_proj.free(b);
                let _ = b.free_device(ple.norm_key);
                let _ = b.free_device(ple.norm_query);
                let _ = b.free_device(ple.norm_conv);
                let _ = b.free_device(ple.conv1d_w);
            }
            free_hc(&l.attn_hc);
            match &l.attn {
                Qwen4AttnWeights::Gdn(g) => {
                    g.in_proj_qkv.free(b);
                    g.in_proj_z.free(b);
                    g.in_proj_a.free(b);
                    g.in_proj_b.free(b);
                    let _ = b.free_device(g.conv1d_w);
                    let _ = b.free_device(g.a_log);
                    let _ = b.free_device(g.dt_bias);
                    let _ = b.free_device(g.norm_w);
                    g.out_proj.free(b);
                }
                Qwen4AttnWeights::Qsa(q) => {
                    q.q_proj.free(b);
                    q.k_proj.free(b);
                    q.v_proj.free(b);
                    q.o_proj.free(b);
                    let _ = b.free_device(q.q_norm);
                    let _ = b.free_device(q.k_norm);
                    q.index_qk_proj.free(b);
                    let _ = b.free_device(q.index_q_ln);
                    let _ = b.free_device(q.index_k_ln);
                }
            }
            free_hc(&l.mlp_hc);
            l.router_w.free(b);
            l.shared_gate_proj.free(b);
            l.shared_up_proj.free(b);
            l.shared_down_proj.free(b);
            l.shared_expert_gate.free(b);
        }
        free_hc(&self.final_hc_mixer);
        self.lm_head.free(b);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peft_lora_key_norm_and_exact_merge() {
        assert_eq!(
            canonical_lora_key("base_model.model.model.layers.39.self_attn.q_proj"),
            "layers.39.self_attn.q_proj"
        );
        assert_eq!(
            canonical_lora_key("model.language_model.layers.39.self_attn.q_proj.weight"),
            "layers.39.self_attn.q_proj"
        );

        let mut entries = HashMap::new();
        entries.insert(
            "layers.39.self_attn.v_proj".to_string(),
            Qwen4PeftLoraEntry {
                n_rows: 2,
                k_cols: 3,
                rank: 2,
                // A: [2, 3]
                a: vec![1.0, 2.0, 3.0, 0.5, -1.0, 2.0],
                // B: [2, 2]
                b: vec![2.0, -1.0, 0.0, 4.0],
                applied: false,
            },
        );
        let mut lora = Qwen4PeftLora {
            source: PathBuf::from("test"),
            user_scale: 1.0,
            alpha: 4.0, // scale = 4 / 2 = 2.0
            use_rslora: false,
            entries,
            global_max_delta: 0.0,
            total_merge_ms: 0.0,
        };
        let base_f32 = [1.0f32, 0.0, -1.0, 2.0, 3.0, 4.0];
        let mut raw = Vec::new();
        for v in base_f32 {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let mut dtype = "F32".to_string();
        let merged_flag = lora
            .merge_into_matrix(
                "model.language_model.layers.39.self_attn.v_proj.weight",
                2,
                3,
                &mut dtype,
                &mut raw,
            )
            .unwrap();
        assert!(merged_flag);
        let merged: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        // row 0: base [1, 0, -1] + 2*(2*[1,2,3] - 1*[0.5,-1,2]) = [1,0,-1] + [3, 10, 8] = [4, 10, 7]
        // row 1: base [2, 3, 4] + 2*(4*[0.5,-1,2]) = [2,3,4] + [4, -8, 16] = [6, -5, 20]
        assert_eq!(merged, vec![4.0, 10.0, 7.0, 6.0, -5.0, 20.0]);
        assert!(lora.entries["layers.39.self_attn.v_proj"].applied);
    }
}

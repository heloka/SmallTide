//! One-time fast streaming packer for `RadixArk/Qwen4-35B-A3B-NVFP4` (or compatible checkpoints):
//!
//! Produces two compact, NVMe-optimized files inside `<model_dir>`:
//! 1. `experts_nvfp4.stide` (~16.91 GiB): all `40 x 256 = 10,240` NVFP4 experts packed into
//!    4 KB-aligned `STIDE001` contiguous slabs (`1,773,568 B`/expert), with interleaved `gate`/`up`
//!    rows, exact separate `w13_outer_scale` (`gate`) and `_reserved[0]` (`up`), and `_reserved[1] = 1`
//!    (exact SwiGLU flag). Read directly by `StidePackReader` (`FILE_FLAG_NO_BUFFERING`).
//! 2. `ple_ngram.bin` (~19.1 GiB): flat row-major Layer-1 PLE N-gram table streamed sequentially
//!    from `shard_0..127` with a 4 KB metadata header (`multipliers`, `offsets`, `vocab_sizes`,
//!    `weight_scale`), keeping PLE 100% on NVMe (0 GiB VRAM, < 64 MiB RAM cache).

use crate::config::Qwen4Config;
use crate::ple::{PleNgramMeta, PleRowFormat, PLE_HEADER_BYTES};
use serde::Deserialize;
use smalltide_core::{DType, Result, SmallTideError};
use smalltide_io::quant::{bf16_to_f32, decode_fp8_e4m3fn, f32_to_fp8_e4m3fn, FP8_E4M3FN_MAX};
use smalltide_io::safetensors::{inspect_safetensors_header, SafetensorsHeader};
use smalltide_io::stide_pack::{ExpertSlabHeader, ExpertSlabLayout, STIDE_MAGIC};
use smalltide_io::win_direct_io::{align_up, SECTOR_ALIGN};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

/// Summary statistics returned by `pack_qwen4_model`.
#[derive(Debug, Clone)]
pub struct Qwen4PackStats {
    pub experts_packed: usize,
    pub slab_bytes: usize,
    pub stide_bytes: u64,
    pub ple_rows: u64,
    pub ple_bytes: u64,
    pub elapsed_secs: f64,
}

/// Helper to locate and read arbitrary tensors across multi-shard safetensors.
pub struct ShardedSafetensors {
    dir: std::path::PathBuf,
    weight_map: HashMap<String, String>,
    headers: HashMap<String, SafetensorsHeader>,
    files: HashMap<String, File>,
}

impl ShardedSafetensors {
    pub fn open(dir: &Path) -> Result<Self> {
        let index_path = dir.join("model.safetensors.index.json");
        let weight_map = if index_path.exists() {
            let raw = std::fs::read_to_string(&index_path)?;
            let idx: SafetensorsIndex = serde_json::from_str(&raw).map_err(|e| {
                SmallTideError::InvalidModel(format!("parse {}: {e}", index_path.display()))
            })?;
            idx.weight_map
        } else {
            let single = dir.join("model.safetensors");
            let hdr = inspect_safetensors_header(&single)?;
            hdr.tensors
                .keys()
                .map(|k| (k.clone(), "model.safetensors".to_string()))
                .collect()
        };
        Ok(Self {
            dir: dir.to_path_buf(),
            weight_map,
            headers: HashMap::new(),
            files: HashMap::new(),
        })
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.weight_map.contains_key(name)
    }

    fn ensure_shard(&mut self, shard: &str) -> Result<()> {
        if !self.headers.contains_key(shard) {
            let p = self.dir.join(shard);
            let hdr = inspect_safetensors_header(&p)?;
            let f = File::open(&p)?;
            self.headers.insert(shard.to_string(), hdr);
            self.files.insert(shard.to_string(), f);
        }
        Ok(())
    }

    /// Returns `(shard_filename, absolute_file_offset, byte_len, dtype_str, shape)`.
    pub fn tensor_meta(&mut self, name: &str) -> Result<(String, u64, usize, String, Vec<usize>)> {
        let shard = self
            .weight_map
            .get(name)
            .ok_or_else(|| SmallTideError::InvalidModel(format!("missing tensor '{name}'")))?
            .clone();
        self.ensure_shard(&shard)?;
        let hdr = self.headers.get(&shard).unwrap();
        let entry = hdr
            .tensors
            .get(name)
            .ok_or_else(|| SmallTideError::InvalidModel(format!("tensor '{name}' missing in {shard}")))?;
        let len = entry.data_offsets[1]
            .checked_sub(entry.data_offsets[0])
            .ok_or_else(|| SmallTideError::InvalidModel(format!("bad offsets for '{name}'")))?;
        let off = 8u64 + hdr.header_len + entry.data_offsets[0] as u64;
        Ok((shard, off, len, entry.dtype.clone(), entry.shape.clone()))
    }

    pub fn read_tensor_bytes(&mut self, name: &str) -> Result<(String, Vec<usize>, Vec<u8>)> {
        let (shard, off, len, dtype, shape) = self.tensor_meta(name)?;
        let f = self.files.get_mut(&shard).unwrap();
        f.seek(SeekFrom::Start(off))?;
        let mut buf = vec![0u8; len];
        f.read_exact(&mut buf)?;
        Ok((dtype, shape, buf))
    }

    pub fn read_scalar_f32(&mut self, name: &str) -> Result<f32> {
        let (dtype, _shape, buf) = self.read_tensor_bytes(name)?;
        match dtype.as_str() {
            "F32" if buf.len() >= 4 => Ok(f32::from_le_bytes(buf[0..4].try_into().unwrap())),
            "BF16" if buf.len() >= 2 => {
                let b = u16::from_le_bytes(buf[0..2].try_into().unwrap());
                Ok(smalltide_io::quant::bf16_to_f32(b))
            }
            "F16" if buf.len() >= 2 => {
                let b = u16::from_le_bytes(buf[0..2].try_into().unwrap());
                Ok(f16_bits_to_f32(b))
            }
            other => Err(SmallTideError::InvalidModel(format!(
                "unsupported scalar dtype '{other}' ({} bytes) for '{name}'",
                buf.len()
            ))),
        }
    }

    pub fn read_i64_vec(&mut self, name: &str) -> Result<Vec<i64>> {
        let (dtype, _shape, buf) = self.read_tensor_bytes(name)?;
        if dtype != "I64" {
            return Err(SmallTideError::InvalidModel(format!(
                "expected I64 for '{name}', got {dtype}"
            )));
        }
        Ok(buf
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Reads any floating-point tensor (`F32`, `BF16`, or `F16`) as a flat `Vec<f32>`.
    pub fn read_f32_vec(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (dtype, shape, buf) = self.read_tensor_bytes(name)?;
        let vals = match dtype.as_str() {
            "F32" => buf
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            "BF16" => buf
                .chunks_exact(2)
                .map(|c| smalltide_io::quant::bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                .collect(),
            "F16" => buf
                .chunks_exact(2)
                .map(|c| f16_bits_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                .collect(),
            other => {
                return Err(SmallTideError::InvalidModel(format!(
                    "unsupported float tensor dtype '{other}' for '{name}'"
                )));
            }
        };
        Ok((shape, vals))
    }

    /// Streams raw bytes of tensor `name` into `writer` using a reusable `chunk_buf`.
    pub fn stream_tensor_to<W: Write>(
        &mut self,
        name: &str,
        writer: &mut W,
        chunk_buf: &mut [u8],
    ) -> Result<usize> {
        let (shard, off, len, _dtype, _shape) = self.tensor_meta(name)?;
        let f = self.files.get_mut(&shard).unwrap();
        f.seek(SeekFrom::Start(off))?;
        let mut rem = len;
        while rem > 0 {
            let take = rem.min(chunk_buf.len());
            f.read_exact(&mut chunk_buf[..take])?;
            writer.write_all(&chunk_buf[..take])?;
            rem -= take;
        }
        Ok(len)
    }
}

#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x3FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127i32 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            f32::from_bits(sign | ((e as u32) << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xFF << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
    }
}

/// Auto-detects the routed MoE expert quantization format of a Qwen4 model directory:
/// - `DType::FP8B128` for `[128, 128]` block-scaled FP8 checkpoints (`Qwen/Qwen4-35B-A3B-FP8`),
///   or for 3D BF16 checkpoints when `SMALLTIDE_QWEN4_BF16_EXPERTS=fp8` (or only `experts_fp8.stide` exists)
/// - `DType::NVFP4` for NVFP4 checkpoints (`RadixArk/Qwen4-35B-A3B-NVFP4`) and 3D BF16
///   checkpoints (`Qwen/Qwen4-35B-A3B`, `nokeepai/Qwen4-35B-A3B-Unbound`) by default
pub fn detect_qwen4_expert_dtype(model_dir: &Path) -> Result<DType> {
    if let Ok(st) = ShardedSafetensors::open(model_dir) {
        if st.has_tensor("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv") {
            return Ok(DType::FP8B128);
        }
        if st.has_tensor("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2") {
            return Ok(DType::NVFP4);
        }
        if st.has_tensor("model.language_model.layers.0.mlp.experts.gate_up_proj") {
            if let Ok(pref) = std::env::var("SMALLTIDE_QWEN4_BF16_EXPERTS") {
                match pref.trim().to_ascii_lowercase().as_str() {
                    "nvfp4" | "fp4" => return Ok(DType::NVFP4),
                    "fp8" | "fp8_b128" | "fp8b128" => return Ok(DType::FP8B128),
                    _ => {}
                }
            }
            if model_dir.join("experts_fp8.stide").exists()
                && !model_dir.join("experts_nvfp4.stide").exists()
            {
                return Ok(DType::FP8B128);
            }
            return Ok(DType::NVFP4);
        }
    }
    if model_dir.join("experts_fp8.stide").exists() {
        return Ok(DType::FP8B128);
    }
    Ok(DType::NVFP4)
}

/// Returns the `.stide` filename corresponding to `expert_dtype`.
pub fn qwen4_stide_filename(expert_dtype: DType) -> &'static str {
    match expert_dtype {
        DType::FP8B128 => "experts_fp8.stide",
        _ => "experts_nvfp4.stide",
    }
}

/// Returns the `ExpertSlabLayout` for a Qwen4 model with the given `expert_dtype`.
pub fn qwen4_slab_layout(cfg: &Qwen4Config, expert_dtype: DType) -> ExpertSlabLayout {
    match expert_dtype {
        DType::FP8B128 => ExpertSlabLayout::for_fp8_b128(cfg.hidden_size, cfg.moe_intermediate_size),
        _ => ExpertSlabLayout::for_nvfp4(cfg.hidden_size, cfg.moe_intermediate_size),
    }
}

/// Packs routed experts (`experts_nvfp4.stide` or `experts_fp8.stide`) and optional `ple_ngram.bin`
/// inside `model_dir` (skips any file that already exists unless `force == true`).
pub fn pack_qwen4_model(model_dir: &Path, force: bool) -> Result<Qwen4PackStats> {
    let t0 = Instant::now();
    let cfg = Qwen4Config::from_model_dir(model_dir)?;
    let mut st = ShardedSafetensors::open(model_dir)?;
    let expert_dtype = detect_qwen4_expert_dtype(model_dir)?;

    let stide_path = model_dir.join(qwen4_stide_filename(expert_dtype));
    let ple_path = model_dir.join("ple_ngram.bin");

    let layout = qwen4_slab_layout(&cfg, expert_dtype);
    let total_experts = cfg.total_experts();

    // ---- 1. Pack Routed Experts -> experts_{nvfp4,fp8}.stide ----
    let is_bf16_3d = st.has_tensor("model.language_model.layers.0.mlp.experts.gate_up_proj");
    let stide_bytes = if force || !stide_path.exists() {
        eprintln!(
            "[qwen4-pack] Packing {} {}{:?} experts ({} B/slab = {:.2} GiB) -> {}",
            total_experts,
            if is_bf16_3d { "BF16 -> " } else { "" },
            expert_dtype,
            layout.aligned_slab_bytes,
            (total_experts as f64 * layout.aligned_slab_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            stide_path.display()
        );
        match (is_bf16_3d, expert_dtype) {
            (true, DType::FP8B128) => {
                pack_bf16_3d_to_fp8_b128_stide(&cfg, &mut st, &layout, &stide_path)?
            }
            (true, _) => pack_bf16_3d_to_nvfp4_stide(&cfg, &mut st, &layout, &stide_path)?,
            (false, DType::FP8B128) => pack_fp8_b128_stide(&cfg, &mut st, &layout, &stide_path)?,
            (false, _) => pack_nvfp4_stide(&cfg, &mut st, &layout, &stide_path)?,
        }
    } else {
        let len = std::fs::metadata(&stide_path)?.len();
        eprintln!(
            "[qwen4-pack] Skipping existing {} ({:.2} GiB)",
            stide_path.display(),
            len as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        len
    };

    // ---- 2. Optional Layer-1 PLE N-gram Table -> ple_ngram.bin ----
    // By default `PleNgramStore::open_auto` reads the 128 safetensors shards directly (zero-copy, saves 19.1 GiB!).
    // Set `SMALLTIDE_QWEN4_PACK_PLE=1` to materialize a single flat `ple_ngram.bin`.
    let want_pack_ple = std::env::var("SMALLTIDE_QWEN4_PACK_PLE")
        .map(|v| matches!(v.trim(), "1" | "true" | "yes"))
        .unwrap_or(false);
    let (ple_rows, ple_bytes) = if !cfg.ple_layer_indices.is_empty() && want_pack_ple && (force || !ple_path.exists()) {
        let ple_layer = cfg.ple_layer_indices[0];
        eprintln!(
            "[qwen4-pack] Streaming PLE N-gram shards (layer {}, {} parts) -> {}",
            ple_layer,
            cfg.split_ngram_parts,
            ple_path.display()
        );
        pack_ple_bin(&cfg, &mut st, ple_layer, &ple_path)?
    } else if ple_path.exists() {
        let len = std::fs::metadata(&ple_path)?.len();
        let store = crate::ple::PleNgramStore::open(&ple_path, 1)?;
        eprintln!(
            "[qwen4-pack] Skipping existing {} ({} rows, {:.2} GiB)",
            ple_path.display(),
            store.meta.num_rows,
            len as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        (store.meta.num_rows, len)
    } else {
        (0, 0)
    };

    Ok(Qwen4PackStats {
        experts_packed: total_experts,
        slab_bytes: layout.aligned_slab_bytes,
        stide_bytes,
        ple_rows,
        ple_bytes,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

fn pack_nvfp4_stide(
    cfg: &Qwen4Config,
    st: &mut ShardedSafetensors,
    layout: &ExpertSlabLayout,
    out_path: &Path,
) -> Result<u64> {
    let total_experts = cfg.total_experts();
    let toc_bytes = align_up(16 + total_experts * 16, SECTOR_ALIGN);
    let mut toc = vec![0u8; toc_bytes];
    toc[0..8].copy_from_slice(STIDE_MAGIC);
    toc[8..12].copy_from_slice(&(total_experts as u32).to_le_bytes());
    toc[12..16].copy_from_slice(&(cfg.num_experts as u32).to_le_bytes());

    let mut cursor = toc_bytes as u64;
    for i in 0..total_experts {
        let off = 16 + i * 16;
        toc[off..off + 8].copy_from_slice(&cursor.to_le_bytes());
        toc[off + 8..off + 16].copy_from_slice(&(layout.aligned_slab_bytes as u64).to_le_bytes());
        cursor += layout.aligned_slab_bytes as u64;
    }

    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(out_path)?;
    let mut w = BufWriter::with_capacity(16 * 1024 * 1024, file);
    w.write_all(&toc)?;

    let h = cfg.hidden_size;
    let inter = cfg.moe_intermediate_size;
    let w13_w_row = h / 2;
    let w13_s_row = h / 16;
    let w2_w_bytes = h * (inter / 2);
    let w2_s_bytes = h * (inter / 16);

    let mut slab = vec![0u8; layout.aligned_slab_bytes];
    for layer in 0..cfg.num_hidden_layers {
        let t_layer = Instant::now();
        for exp in 0..cfg.num_experts {
            slab.fill(0);
            let pfx = format!("model.language_model.layers.{layer}.mlp.experts.{exp}");

            let (_dt, _sh, gate_w) = st.read_tensor_bytes(&format!("{pfx}.gate_proj.weight"))?;
            let (_dt, _sh, gate_s) = st.read_tensor_bytes(&format!("{pfx}.gate_proj.weight_scale"))?;
            let gate_s2 = st.read_scalar_f32(&format!("{pfx}.gate_proj.weight_scale_2"))?;

            let (_dt, _sh, up_w) = st.read_tensor_bytes(&format!("{pfx}.up_proj.weight"))?;
            let (_dt, _sh, up_s) = st.read_tensor_bytes(&format!("{pfx}.up_proj.weight_scale"))?;
            let up_s2 = st.read_scalar_f32(&format!("{pfx}.up_proj.weight_scale_2"))?;

            let (_dt, _sh, down_w) = st.read_tensor_bytes(&format!("{pfx}.down_proj.weight"))?;
            let (_dt, _sh, down_s) = st.read_tensor_bytes(&format!("{pfx}.down_proj.weight_scale"))?;
            let down_s2 = st.read_scalar_f32(&format!("{pfx}.down_proj.weight_scale_2"))?;

            if gate_w.len() != inter * w13_w_row
                || up_w.len() != inter * w13_w_row
                || gate_s.len() != inter * w13_s_row
                || up_s.len() != inter * w13_s_row
                || down_w.len() != w2_w_bytes
                || down_s.len() != w2_s_bytes
            {
                return Err(SmallTideError::InvalidModel(format!(
                    "unexpected NVFP4 expert tensor sizes at layer {layer} exp {exp}: \
                     gate_w={} up_w={} gate_s={} up_s={} down_w={} down_s={}",
                    gate_w.len(),
                    up_w.len(),
                    gate_s.len(),
                    up_s.len(),
                    down_w.len(),
                    down_s.len()
                )));
            }

            let mut reserved = [0u32; 9];
            reserved[0] = up_s2.to_bits(); // exact separate up_proj outer scale
            reserved[1] = 1u32; // bit 0 = plain SwiGLU (no SiTU softcap)

            let hdr = ExpertSlabHeader {
                w13_outer_scale: gate_s2,
                w2_outer_scale: down_s2,
                w13_weight_offset: layout.w13_weight_offset as u32,
                w13_scale_offset: layout.w13_scale_offset as u32,
                w2_weight_offset: layout.w2_weight_offset as u32,
                w2_scale_offset: layout.w2_scale_offset as u32,
                dtype_tag: 0, // NVFP4
                _reserved: reserved,
            };
            let hdr_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    (&hdr as *const ExpertSlabHeader) as *const u8,
                    std::mem::size_of::<ExpertSlabHeader>(),
                )
            };
            slab[..64].copy_from_slice(hdr_bytes);

            // Interleave gate_proj (even rows 2*r) and up_proj (odd rows 2*r + 1) to match moe_ops.cuh!
            {
                let w13_w_dst = &mut slab[layout.w13_weight_offset..layout.w13_weight_offset + layout.w13_weight_bytes];
                for r in 0..inter {
                    let gw_src = &gate_w[r * w13_w_row..(r + 1) * w13_w_row];
                    let uw_src = &up_w[r * w13_w_row..(r + 1) * w13_w_row];
                    w13_w_dst[(2 * r) * w13_w_row..(2 * r + 1) * w13_w_row].copy_from_slice(gw_src);
                    w13_w_dst[(2 * r + 1) * w13_w_row..(2 * r + 2) * w13_w_row].copy_from_slice(uw_src);
                }
            }
            {
                let w13_s_dst = &mut slab[layout.w13_scale_offset..layout.w13_scale_offset + layout.w13_scale_bytes];
                for r in 0..inter {
                    let gs_src = &gate_s[r * w13_s_row..(r + 1) * w13_s_row];
                    let us_src = &up_s[r * w13_s_row..(r + 1) * w13_s_row];
                    w13_s_dst[(2 * r) * w13_s_row..(2 * r + 1) * w13_s_row].copy_from_slice(gs_src);
                    w13_s_dst[(2 * r + 1) * w13_s_row..(2 * r + 2) * w13_s_row].copy_from_slice(us_src);
                }
            }

            slab[layout.w2_weight_offset..layout.w2_weight_offset + w2_w_bytes].copy_from_slice(&down_w);
            slab[layout.w2_scale_offset..layout.w2_scale_offset + w2_s_bytes].copy_from_slice(&down_s);

            w.write_all(&slab)?;
        }
        if layer % 5 == 0 || layer + 1 == cfg.num_hidden_layers {
            eprintln!(
                "  [qwen4-pack] layer {:2}/{} packed ({:.2}s)",
                layer + 1,
                cfg.num_hidden_layers,
                t_layer.elapsed().as_secs_f64()
            );
        }
    }
    w.flush()?;
    Ok(cursor)
}

/// Packs `[128, 128]` f32 block-scaled FP8 E4M3FN routed experts (`Qwen/Qwen4-35B-A3B-FP8`) into
/// `STIDE001` contiguous slabs (`dtype_tag = 3`), interleaving `gate_proj` (even rows) and
/// `up_proj` (odd rows) and expanding each `[128, 128]` f32 scale block into per-row `[K/128]` f32s.
fn pack_fp8_b128_stide(
    cfg: &Qwen4Config,
    st: &mut ShardedSafetensors,
    layout: &ExpertSlabLayout,
    out_path: &Path,
) -> Result<u64> {
    let total_experts = cfg.total_experts();
    let toc_bytes = align_up(16 + total_experts * 16, SECTOR_ALIGN);
    let mut toc = vec![0u8; toc_bytes];
    toc[0..8].copy_from_slice(STIDE_MAGIC);
    toc[8..12].copy_from_slice(&(total_experts as u32).to_le_bytes());
    toc[12..16].copy_from_slice(&(cfg.num_experts as u32).to_le_bytes());

    let mut cursor = toc_bytes as u64;
    for i in 0..total_experts {
        let off = 16 + i * 16;
        toc[off..off + 8].copy_from_slice(&cursor.to_le_bytes());
        toc[off + 8..off + 16].copy_from_slice(&(layout.aligned_slab_bytes as u64).to_le_bytes());
        cursor += layout.aligned_slab_bytes as u64;
    }

    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(out_path)?;
    let mut w = BufWriter::with_capacity(16 * 1024 * 1024, file);
    w.write_all(&toc)?;

    let h = cfg.hidden_size;
    let inter = cfg.moe_intermediate_size;
    let w13_w_row = h;
    let w13_k_blks = h / 128;
    let w13_s_row = w13_k_blks * 4;
    let w2_w_bytes = h * inter;
    let w2_k_blks = inter / 128;
    let w2_s_row = w2_k_blks * 4;
    let inter_r_blks = inter / 128;
    let h_r_blks = h / 128;

    let mut slab = vec![0u8; layout.aligned_slab_bytes];
    for layer in 0..cfg.num_hidden_layers {
        let t_layer = Instant::now();
        for exp in 0..cfg.num_experts {
            slab.fill(0);
            let pfx = format!("model.language_model.layers.{layer}.mlp.experts.{exp}");

            let (_dt, _sh, gate_w) = st.read_tensor_bytes(&format!("{pfx}.gate_proj.weight"))?;
            let (_gsh, gate_s) = st.read_f32_vec(&format!("{pfx}.gate_proj.weight_scale_inv"))?;

            let (_dt, _sh, up_w) = st.read_tensor_bytes(&format!("{pfx}.up_proj.weight"))?;
            let (_ush, up_s) = st.read_f32_vec(&format!("{pfx}.up_proj.weight_scale_inv"))?;

            let (_dt, _sh, down_w) = st.read_tensor_bytes(&format!("{pfx}.down_proj.weight"))?;
            let (_dsh, down_s) = st.read_f32_vec(&format!("{pfx}.down_proj.weight_scale_inv"))?;

            if gate_w.len() != inter * w13_w_row
                || up_w.len() != inter * w13_w_row
                || down_w.len() != w2_w_bytes
                || gate_s.len() != inter_r_blks * w13_k_blks
                || up_s.len() != inter_r_blks * w13_k_blks
                || down_s.len() != h_r_blks * w2_k_blks
            {
                return Err(SmallTideError::InvalidModel(format!(
                    "unexpected FP8_B128 expert tensor sizes at layer {layer} exp {exp}: \
                     gate_w={} up_w={} down_w={} gate_s={} up_s={} down_s={}",
                    gate_w.len(),
                    up_w.len(),
                    down_w.len(),
                    gate_s.len(),
                    up_s.len(),
                    down_s.len(),
                )));
            }

            let mut reserved = [0u32; 9];
            reserved[1] = 1u32; // bit 0 = plain SwiGLU (no SiTU softcap)

            let hdr = ExpertSlabHeader {
                w13_outer_scale: 1.0,
                w2_outer_scale: 1.0,
                w13_weight_offset: layout.w13_weight_offset as u32,
                w13_scale_offset: layout.w13_scale_offset as u32,
                w2_weight_offset: layout.w2_weight_offset as u32,
                w2_scale_offset: layout.w2_scale_offset as u32,
                dtype_tag: 3, // FP8_B128 ([128, 128] f32 block-scaled FP8 E4M3FN)
                _reserved: reserved,
            };
            let hdr_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    (&hdr as *const ExpertSlabHeader) as *const u8,
                    std::mem::size_of::<ExpertSlabHeader>(),
                )
            };
            slab[..64].copy_from_slice(hdr_bytes);

            // Interleave gate_proj (even rows 2*r) and up_proj (odd rows 2*r + 1).
            {
                let w13_w_dst = &mut slab[layout.w13_weight_offset..layout.w13_weight_offset + layout.w13_weight_bytes];
                for r in 0..inter {
                    let gw_src = &gate_w[r * w13_w_row..(r + 1) * w13_w_row];
                    let uw_src = &up_w[r * w13_w_row..(r + 1) * w13_w_row];
                    w13_w_dst[(2 * r) * w13_w_row..(2 * r + 1) * w13_w_row].copy_from_slice(gw_src);
                    w13_w_dst[(2 * r + 1) * w13_w_row..(2 * r + 2) * w13_w_row].copy_from_slice(uw_src);
                }
            }
            {
                let w13_s_dst = &mut slab[layout.w13_scale_offset..layout.w13_scale_offset + layout.w13_scale_bytes];
                for r in 0..inter {
                    let rb = r / 128;
                    let gs = &gate_s[rb * w13_k_blks..(rb + 1) * w13_k_blks];
                    let us = &up_s[rb * w13_k_blks..(rb + 1) * w13_k_blks];
                    let gs_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(gs.as_ptr() as *const u8, w13_s_row)
                    };
                    let us_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(us.as_ptr() as *const u8, w13_s_row)
                    };
                    w13_s_dst[(2 * r) * w13_s_row..(2 * r + 1) * w13_s_row].copy_from_slice(gs_bytes);
                    w13_s_dst[(2 * r + 1) * w13_s_row..(2 * r + 2) * w13_s_row].copy_from_slice(us_bytes);
                }
            }

            slab[layout.w2_weight_offset..layout.w2_weight_offset + w2_w_bytes].copy_from_slice(&down_w);
            {
                let w2_s_dst = &mut slab[layout.w2_scale_offset..layout.w2_scale_offset + layout.w2_scale_bytes];
                for row in 0..h {
                    let rb = row / 128;
                    let ds = &down_s[rb * w2_k_blks..(rb + 1) * w2_k_blks];
                    let ds_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(ds.as_ptr() as *const u8, w2_s_row)
                    };
                    w2_s_dst[row * w2_s_row..(row + 1) * w2_s_row].copy_from_slice(ds_bytes);
                }
            }

            w.write_all(&slab)?;
        }
        if layer % 5 == 0 || layer + 1 == cfg.num_hidden_layers {
            eprintln!(
                "  [qwen4-pack] layer {:2}/{} packed ({:.2}s)",
                layer + 1,
                cfg.num_hidden_layers,
                t_layer.elapsed().as_secs_f64()
            );
        }
    }
    w.flush()?;
    Ok(cursor)
}

fn pack_ple_bin(
    cfg: &Qwen4Config,
    st: &mut ShardedSafetensors,
    ple_layer: usize,
    out_path: &Path,
) -> Result<(u64, u64)> {
    let pfx = format!("model.language_model.layers.{ple_layer}.ple.ple_embedding");
    let shard0_key = format!("{pfx}.ngram_embedding.shard_0.weight");
    let single_key = format!("{pfx}.ngram_embedding.weight");

    let has_shards = st.has_tensor(&shard0_key);
    let first_key = if has_shards { &shard0_key } else { &single_key };
    let (_sh, _off, _len, dtype, shape) = st.tensor_meta(first_key)?;
    let (row_format, global_scale) = match dtype.as_str() {
        "F8_E4M3" => {
            let scale_key = format!("{pfx}.ngram_embedding.weight_scale");
            let sc = if st.has_tensor(&scale_key) {
                st.read_scalar_f32(&scale_key)?
            } else {
                1.0
            };
            (PleRowFormat::Fp8PerTensor, sc)
        }
        "BF16" => (PleRowFormat::Bf16, 1.0),
        other => {
            return Err(SmallTideError::InvalidModel(format!(
                "unsupported PLE ngram_embedding dtype '{other}'"
            )));
        }
    };

    let mut meta = PleNgramMeta::from_config(cfg, 0, row_format, global_scale);
    // Prefer exact checkpoint buffers if present (guarantees 100% match with checkpoint!).
    if st.has_tensor(&format!("{pfx}.layer_multipliers")) {
        meta.multipliers = st.read_i64_vec(&format!("{pfx}.layer_multipliers"))?;
    }
    if st.has_tensor(&format!("{pfx}.ngram_heads_vocab_sizes")) {
        meta.head_vocab_sizes = st.read_i64_vec(&format!("{pfx}.ngram_heads_vocab_sizes"))?;
    }
    if st.has_tensor(&format!("{pfx}.ngram_heads_offsets")) {
        meta.head_offsets = st.read_i64_vec(&format!("{pfx}.ngram_heads_offsets"))?;
    }
    if shape.len() == 2 {
        meta.head_dim = shape[1];
    }

    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(out_path)?;
    let mut w = BufWriter::with_capacity(16 * 1024 * 1024, file);
    // Write placeholder header first, update exact num_rows after streaming all shards.
    w.write_all(&[0u8; PLE_HEADER_BYTES])?;

    let mut chunk_buf = vec![0u8; 8 * 1024 * 1024];
    let mut total_payload_bytes: u64 = 0;

    if has_shards {
        for part in 0..cfg.split_ngram_parts {
            let key = format!("{pfx}.ngram_embedding.shard_{part}.weight");
            let n = st.stream_tensor_to(&key, &mut w, &mut chunk_buf)?;
            total_payload_bytes += n as u64;
            if (part + 1) % 32 == 0 || part + 1 == cfg.split_ngram_parts {
                eprintln!(
                    "  [qwen4-pack] PLE shard {:3}/{} streamed ({:.2} GiB)",
                    part + 1,
                    cfg.split_ngram_parts,
                    total_payload_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                );
            }
        }
    } else {
        let n = st.stream_tensor_to(&single_key, &mut w, &mut chunk_buf)?;
        total_payload_bytes += n as u64;
    }

    meta.num_rows = total_payload_bytes / (meta.row_bytes() as u64);
    let mut inner = w.into_inner().map_err(|e| SmallTideError::Io(e.into_error()))?;
    inner.seek(SeekFrom::Start(0))?;
    inner.write_all(&meta.serialize_header())?;
    inner.flush()?;

    Ok((meta.num_rows, PLE_HEADER_BYTES as u64 + total_payload_bytes))
}

/// Quantizes a BF16 `[rows, cols]` (`cols % 128 == 0`) matrix into per-row `[1, 128]`
/// group-scaled FP8 E4M3FN (`w_out: [rows * cols]`, `s_out: [rows * (cols / 128)]` f32 scales).
///
/// Because `STIDE001` `dtype_tag = 3` (`FP8_B128`) stores per-row `[K/128]` `f32` scales,
/// quantizing BF16 experts with per-row `[1, 128]` scales gives 128x finer granularity than
/// `[128, 128]` blockwise FP8 at identical memory footprint and kernel speed.
fn quantize_bf16_to_fp8_g128(bf16_bytes: &[u8], rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
    debug_assert_eq!(bf16_bytes.len(), rows * cols * 2);
    debug_assert_eq!(cols % 128, 0);

    let k_blks = cols / 128;
    let mut w_out = vec![0u8; rows * cols];
    let mut s_out = vec![0.0f32; rows * k_blks];
    let mut blk_vals = [0.0f32; 128];

    for r in 0..rows {
        let row_in = &bf16_bytes[r * cols * 2..(r + 1) * cols * 2];
        let row_w = &mut w_out[r * cols..(r + 1) * cols];
        let row_s = &mut s_out[r * k_blks..(r + 1) * k_blks];

        for kb in 0..k_blks {
            let base = kb * 128;
            let mut amax = 0.0f32;
            for j in 0..128 {
                let off = (base + j) * 2;
                let v = bf16_to_f32(u16::from_le_bytes([row_in[off], row_in[off + 1]]));
                blk_vals[j] = v;
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let scale = if amax > 0.0 {
                amax / FP8_E4M3FN_MAX
            } else {
                1.0
            };
            let inv_scale = 1.0 / scale;
            row_s[kb] = scale;
            for j in 0..128 {
                row_w[base + j] = f32_to_fp8_e4m3fn(blk_vals[j] * inv_scale);
            }
        }
    }

    (w_out, s_out)
}

/// Quantizes a BF16 `[rows, cols]` (`cols % 16 == 0`) matrix into NVFP4 packed weights
/// (`[rows, cols/2]`), FP8 E4M3FN 16-elem scales (`[rows, cols/16]`), and tensor `outer_scale`.
fn quantize_bf16_to_nvfp4(bf16_bytes: &[u8], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>, f32) {
    debug_assert_eq!(bf16_bytes.len(), rows * cols * 2);
    debug_assert_eq!(cols % 16, 0);

    let n = rows * cols;
    let mut vals = vec![0.0f32; n];
    let mut tensor_amax = 0.0f32;
    for i in 0..n {
        let bits = u16::from_le_bytes([bf16_bytes[2 * i], bf16_bytes[2 * i + 1]]);
        let v = bf16_to_f32(bits);
        vals[i] = v;
        let a = v.abs();
        if a > tensor_amax {
            tensor_amax = a;
        }
    }
    let outer_scale = if tensor_amax > 0.0 {
        (tensor_amax / (6.0 * FP8_E4M3FN_MAX)).max(1e-30)
    } else {
        1.0
    };
    let inv_outer_6 = 1.0 / (6.0 * outer_scale);

    let blocks_per_row = cols / 16;
    let mut w_out = vec![0u8; rows * (cols / 2)];
    let mut s_out = vec![0u8; rows * blocks_per_row];

    #[inline(always)]
    fn quant_e2m1(v: f32) -> u8 {
        let sign = if v < 0.0 { 8u8 } else { 0u8 };
        let a = v.abs();
        let mag = if a < 0.25 {
            0u8
        } else if a < 0.75 {
            1u8
        } else if a < 1.25 {
            2u8
        } else if a < 1.75 {
            3u8
        } else if a < 2.50 {
            4u8
        } else if a < 3.50 {
            5u8
        } else if a < 5.00 {
            6u8
        } else {
            7u8
        };
        sign | mag
    }

    for r in 0..rows {
        let row_v = &vals[r * cols..(r + 1) * cols];
        let row_w = &mut w_out[r * (cols / 2)..(r + 1) * (cols / 2)];
        let row_s = &mut s_out[r * blocks_per_row..(r + 1) * blocks_per_row];
        for b in 0..blocks_per_row {
            let base = b * 16;
            let mut blk_amax = 0.0f32;
            for j in 0..16 {
                let a = row_v[base + j].abs();
                if a > blk_amax {
                    blk_amax = a;
                }
            }
            let s_u8 = f32_to_fp8_e4m3fn(blk_amax * inv_outer_6);
            row_s[b] = s_u8;
            let eff_s = decode_fp8_e4m3fn(s_u8) * outer_scale;
            let inv_s = if eff_s > 0.0 { 1.0 / eff_s } else { 0.0 };
            for k in 0..8 {
                let lo = quant_e2m1(row_v[base + 2 * k] * inv_s);
                let hi = quant_e2m1(row_v[base + 2 * k + 1] * inv_s);
                row_w[b * 8 + k] = lo | (hi << 4);
            }
        }
    }
    (w_out, s_out, outer_scale)
}

/// Packs 3D-batched BF16 routed experts (`model.language_model.layers.{L}.mlp.experts.{gate_up_proj,down_proj}`,
/// as shipped in `Qwen/Qwen4-35B-A3B` and `nokeepai/Qwen4-35B-A3B-Unbound`) into `STIDE001`
/// contiguous per-row `[1, 128]` FP8 E4M3FN slabs (`dtype_tag = 3`, ~30.98 GiB).
fn pack_bf16_3d_to_fp8_b128_stide(
    cfg: &Qwen4Config,
    st: &mut ShardedSafetensors,
    layout: &ExpertSlabLayout,
    out_path: &Path,
) -> Result<u64> {
    let total_experts = cfg.total_experts();
    let n_exp = cfg.num_experts;
    let toc_bytes = align_up(16 + total_experts * 16, SECTOR_ALIGN);
    let mut toc = vec![0u8; toc_bytes];
    toc[0..8].copy_from_slice(STIDE_MAGIC);
    toc[8..12].copy_from_slice(&(total_experts as u32).to_le_bytes());
    toc[12..16].copy_from_slice(&(n_exp as u32).to_le_bytes());

    let mut cursor = toc_bytes as u64;
    for i in 0..total_experts {
        let off = 16 + i * 16;
        toc[off..off + 8].copy_from_slice(&cursor.to_le_bytes());
        toc[off + 8..off + 16].copy_from_slice(&(layout.aligned_slab_bytes as u64).to_le_bytes());
        cursor += layout.aligned_slab_bytes as u64;
    }

    let tmp_path = out_path.with_extension("stide.tmp");
    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp_path)?;
    let mut w = BufWriter::with_capacity(16 * 1024 * 1024, file);
    w.write_all(&toc)?;

    let h = cfg.hidden_size;
    let inter = cfg.moe_intermediate_size;
    let w13_w_row = h;
    let w13_k_blks = h / 128;
    let w13_s_row = w13_k_blks * 4;
    let w2_w_bytes = h * inter;
    let w2_k_blks = inter / 128;
    let w2_s_row = w2_k_blks * 4;
    let gu_exp_bytes = 2 * inter * h * 2;
    let dn_exp_bytes = h * inter * 2;
    let slab_b = layout.aligned_slab_bytes;

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(4);
    let mut layer_slabs = vec![0u8; n_exp * slab_b];

    for layer in 0..cfg.num_hidden_layers {
        let t_layer = Instant::now();
        let gu_key = format!("model.language_model.layers.{layer}.mlp.experts.gate_up_proj");
        let dn_key = format!("model.language_model.layers.{layer}.mlp.experts.down_proj");
        let (gu_dt, gu_sh, gu_raw) = st.read_tensor_bytes(&gu_key)?;
        let (dn_dt, dn_sh, dn_raw) = st.read_tensor_bytes(&dn_key)?;

        if gu_dt != "BF16"
            || dn_dt != "BF16"
            || gu_sh != [n_exp, 2 * inter, h]
            || dn_sh != [n_exp, h, inter]
        {
            return Err(SmallTideError::InvalidModel(format!(
                "unexpected 3D BF16 expert tensor formats at layer {layer}: \
                 gate_up={gu_dt}{gu_sh:?}, down={dn_dt}{dn_sh:?}"
            )));
        }

        layer_slabs.fill(0);
        let chunk_exps = n_exp.div_ceil(n_threads);
        std::thread::scope(|s| {
            let mut rem = layer_slabs.as_mut_slice();
            let mut e0 = 0usize;
            while e0 < n_exp {
                let take = (n_exp - e0).min(chunk_exps);
                let (chunk_out, rest) = rem.split_at_mut(take * slab_b);
                rem = rest;
                let gu_ref = &gu_raw;
                let dn_ref = &dn_raw;
                let start_e = e0;
                s.spawn(move || {
                    for local in 0..take {
                        let e = start_e + local;
                        let slab = &mut chunk_out[local * slab_b..(local + 1) * slab_b];
                        let gu_slice = &gu_ref[e * gu_exp_bytes..(e + 1) * gu_exp_bytes];
                        let gate_bf16 = &gu_slice[..inter * h * 2];
                        let up_bf16 = &gu_slice[inter * h * 2..];
                        let dn_bf16 = &dn_ref[e * dn_exp_bytes..(e + 1) * dn_exp_bytes];

                        let (gate_w, gate_s) = quantize_bf16_to_fp8_g128(gate_bf16, inter, h);
                        let (up_w, up_s) = quantize_bf16_to_fp8_g128(up_bf16, inter, h);
                        let (down_w, down_s) = quantize_bf16_to_fp8_g128(dn_bf16, h, inter);

                        let mut reserved = [0u32; 9];
                        reserved[1] = 1u32; // bit 0 = plain SwiGLU (no SiTU softcap)

                        let hdr = ExpertSlabHeader {
                            w13_outer_scale: 1.0,
                            w2_outer_scale: 1.0,
                            w13_weight_offset: layout.w13_weight_offset as u32,
                            w13_scale_offset: layout.w13_scale_offset as u32,
                            w2_weight_offset: layout.w2_weight_offset as u32,
                            w2_scale_offset: layout.w2_scale_offset as u32,
                            dtype_tag: 3, // FP8_B128 (per-row [K/128] f32 scales)
                            _reserved: reserved,
                        };
                        let hdr_bytes: &[u8] = unsafe {
                            std::slice::from_raw_parts(
                                (&hdr as *const ExpertSlabHeader) as *const u8,
                                std::mem::size_of::<ExpertSlabHeader>(),
                            )
                        };
                        slab[..64].copy_from_slice(hdr_bytes);

                        {
                            let w13_w_dst = &mut slab[layout.w13_weight_offset
                                ..layout.w13_weight_offset + layout.w13_weight_bytes];
                            for r in 0..inter {
                                w13_w_dst[(2 * r) * w13_w_row..(2 * r + 1) * w13_w_row]
                                    .copy_from_slice(&gate_w[r * w13_w_row..(r + 1) * w13_w_row]);
                                w13_w_dst[(2 * r + 1) * w13_w_row..(2 * r + 2) * w13_w_row]
                                    .copy_from_slice(&up_w[r * w13_w_row..(r + 1) * w13_w_row]);
                            }
                        }
                        {
                            let w13_s_dst = &mut slab[layout.w13_scale_offset
                                ..layout.w13_scale_offset + layout.w13_scale_bytes];
                            for r in 0..inter {
                                let gs = &gate_s[r * w13_k_blks..(r + 1) * w13_k_blks];
                                let us = &up_s[r * w13_k_blks..(r + 1) * w13_k_blks];
                                let gs_bytes: &[u8] = unsafe {
                                    std::slice::from_raw_parts(gs.as_ptr() as *const u8, w13_s_row)
                                };
                                let us_bytes: &[u8] = unsafe {
                                    std::slice::from_raw_parts(us.as_ptr() as *const u8, w13_s_row)
                                };
                                w13_s_dst[(2 * r) * w13_s_row..(2 * r + 1) * w13_s_row]
                                    .copy_from_slice(gs_bytes);
                                w13_s_dst[(2 * r + 1) * w13_s_row..(2 * r + 2) * w13_s_row]
                                    .copy_from_slice(us_bytes);
                            }
                        }

                        slab[layout.w2_weight_offset..layout.w2_weight_offset + w2_w_bytes]
                            .copy_from_slice(&down_w);
                        {
                            let w2_s_dst = &mut slab[layout.w2_scale_offset
                                ..layout.w2_scale_offset + layout.w2_scale_bytes];
                            for row in 0..h {
                                let ds = &down_s[row * w2_k_blks..(row + 1) * w2_k_blks];
                                let ds_bytes: &[u8] = unsafe {
                                    std::slice::from_raw_parts(ds.as_ptr() as *const u8, w2_s_row)
                                };
                                w2_s_dst[row * w2_s_row..(row + 1) * w2_s_row]
                                    .copy_from_slice(ds_bytes);
                            }
                        }
                    }
                });
                e0 += take;
            }
        });

        w.write_all(&layer_slabs)?;
        if layer % 5 == 0 || layer + 1 == cfg.num_hidden_layers {
            eprintln!(
                "  [qwen4-pack] layer {:2}/{} BF16->FP8 packed ({:.2}s)",
                layer + 1,
                cfg.num_hidden_layers,
                t_layer.elapsed().as_secs_f64()
            );
        }
    }
    w.flush()?;
    drop(w);
    if out_path.exists() {
        let _ = std::fs::remove_file(out_path);
    }
    std::fs::rename(&tmp_path, out_path)?;
    Ok(cursor)
}

/// Packs 3D-batched BF16 routed experts into `STIDE001` contiguous NVFP4 slabs (`dtype_tag = 0`,
/// ~16.91 GiB), enabled via `SMALLTIDE_QWEN4_BF16_EXPERTS=nvfp4` for 16-24 GB GPUs.
fn pack_bf16_3d_to_nvfp4_stide(
    cfg: &Qwen4Config,
    st: &mut ShardedSafetensors,
    layout: &ExpertSlabLayout,
    out_path: &Path,
) -> Result<u64> {
    let total_experts = cfg.total_experts();
    let n_exp = cfg.num_experts;
    let toc_bytes = align_up(16 + total_experts * 16, SECTOR_ALIGN);
    let mut toc = vec![0u8; toc_bytes];
    toc[0..8].copy_from_slice(STIDE_MAGIC);
    toc[8..12].copy_from_slice(&(total_experts as u32).to_le_bytes());
    toc[12..16].copy_from_slice(&(n_exp as u32).to_le_bytes());

    let mut cursor = toc_bytes as u64;
    for i in 0..total_experts {
        let off = 16 + i * 16;
        toc[off..off + 8].copy_from_slice(&cursor.to_le_bytes());
        toc[off + 8..off + 16].copy_from_slice(&(layout.aligned_slab_bytes as u64).to_le_bytes());
        cursor += layout.aligned_slab_bytes as u64;
    }

    let tmp_path = out_path.with_extension("stide.tmp");
    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp_path)?;
    let mut w = BufWriter::with_capacity(16 * 1024 * 1024, file);
    w.write_all(&toc)?;

    let h = cfg.hidden_size;
    let inter = cfg.moe_intermediate_size;
    let w13_w_row = h / 2;
    let w13_s_row = h / 16;
    let gu_exp_bytes = 2 * inter * h * 2;
    let dn_exp_bytes = h * inter * 2;
    let slab_b = layout.aligned_slab_bytes;

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(4);
    let mut layer_slabs = vec![0u8; n_exp * slab_b];

    for layer in 0..cfg.num_hidden_layers {
        let t_layer = Instant::now();
        let gu_key = format!("model.language_model.layers.{layer}.mlp.experts.gate_up_proj");
        let dn_key = format!("model.language_model.layers.{layer}.mlp.experts.down_proj");
        let (gu_dt, gu_sh, gu_raw) = st.read_tensor_bytes(&gu_key)?;
        let (dn_dt, dn_sh, dn_raw) = st.read_tensor_bytes(&dn_key)?;

        if gu_dt != "BF16"
            || dn_dt != "BF16"
            || gu_sh != [n_exp, 2 * inter, h]
            || dn_sh != [n_exp, h, inter]
        {
            return Err(SmallTideError::InvalidModel(format!(
                "unexpected 3D BF16 expert tensor formats at layer {layer}: \
                 gate_up={gu_dt}{gu_sh:?}, down={dn_dt}{dn_sh:?}"
            )));
        }

        layer_slabs.fill(0);
        let chunk_exps = n_exp.div_ceil(n_threads);
        std::thread::scope(|s| {
            let mut rem = layer_slabs.as_mut_slice();
            let mut e0 = 0usize;
            while e0 < n_exp {
                let take = (n_exp - e0).min(chunk_exps);
                let (chunk_out, rest) = rem.split_at_mut(take * slab_b);
                rem = rest;
                let gu_ref = &gu_raw;
                let dn_ref = &dn_raw;
                let start_e = e0;
                s.spawn(move || {
                    for local in 0..take {
                        let e = start_e + local;
                        let slab = &mut chunk_out[local * slab_b..(local + 1) * slab_b];
                        let gu_slice = &gu_ref[e * gu_exp_bytes..(e + 1) * gu_exp_bytes];
                        let gate_bf16 = &gu_slice[..inter * h * 2];
                        let up_bf16 = &gu_slice[inter * h * 2..];
                        let dn_bf16 = &dn_ref[e * dn_exp_bytes..(e + 1) * dn_exp_bytes];

                        let (gate_w, gate_s, gate_s2) = quantize_bf16_to_nvfp4(gate_bf16, inter, h);
                        let (up_w, up_s, up_s2) = quantize_bf16_to_nvfp4(up_bf16, inter, h);
                        let (down_w, down_s, down_s2) = quantize_bf16_to_nvfp4(dn_bf16, h, inter);

                        let mut reserved = [0u32; 9];
                        reserved[0] = up_s2.to_bits();
                        reserved[1] = 1u32; // plain SwiGLU

                        let hdr = ExpertSlabHeader {
                            w13_outer_scale: gate_s2,
                            w2_outer_scale: down_s2,
                            w13_weight_offset: layout.w13_weight_offset as u32,
                            w13_scale_offset: layout.w13_scale_offset as u32,
                            w2_weight_offset: layout.w2_weight_offset as u32,
                            w2_scale_offset: layout.w2_scale_offset as u32,
                            dtype_tag: 0, // NVFP4
                            _reserved: reserved,
                        };
                        let hdr_bytes: &[u8] = unsafe {
                            std::slice::from_raw_parts(
                                (&hdr as *const ExpertSlabHeader) as *const u8,
                                std::mem::size_of::<ExpertSlabHeader>(),
                            )
                        };
                        slab[..64].copy_from_slice(hdr_bytes);

                        {
                            let dst = &mut slab[layout.w13_weight_offset
                                ..layout.w13_weight_offset + layout.w13_weight_bytes];
                            for r in 0..inter {
                                dst[(2 * r) * w13_w_row..(2 * r + 1) * w13_w_row]
                                    .copy_from_slice(&gate_w[r * w13_w_row..(r + 1) * w13_w_row]);
                                dst[(2 * r + 1) * w13_w_row..(2 * r + 2) * w13_w_row]
                                    .copy_from_slice(&up_w[r * w13_w_row..(r + 1) * w13_w_row]);
                            }
                        }
                        {
                            let dst = &mut slab[layout.w13_scale_offset
                                ..layout.w13_scale_offset + layout.w13_scale_bytes];
                            for r in 0..inter {
                                dst[(2 * r) * w13_s_row..(2 * r + 1) * w13_s_row]
                                    .copy_from_slice(&gate_s[r * w13_s_row..(r + 1) * w13_s_row]);
                                dst[(2 * r + 1) * w13_s_row..(2 * r + 2) * w13_s_row]
                                    .copy_from_slice(&up_s[r * w13_s_row..(r + 1) * w13_s_row]);
                            }
                        }
                        slab[layout.w2_weight_offset
                            ..layout.w2_weight_offset + layout.w2_weight_bytes]
                            .copy_from_slice(&down_w);
                        slab[layout.w2_scale_offset
                            ..layout.w2_scale_offset + layout.w2_scale_bytes]
                            .copy_from_slice(&down_s);
                    }
                });
                e0 += take;
            }
        });

        w.write_all(&layer_slabs)?;
        if layer % 5 == 0 || layer + 1 == cfg.num_hidden_layers {
            eprintln!(
                "  [qwen4-pack] layer {:2}/{} BF16->NVFP4 packed ({:.2}s)",
                layer + 1,
                cfg.num_hidden_layers,
                t_layer.elapsed().as_secs_f64()
            );
        }
    }
    w.flush()?;
    drop(w);
    if out_path.exists() {
        let _ = std::fs::remove_file(out_path);
    }
    std::fs::rename(&tmp_path, out_path)?;
    Ok(cursor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use smalltide_io::quant::f32_to_bf16;

    #[test]
    fn test_quantize_bf16_to_fp8_g128_roundtrip() {
        let rows = 4;
        let cols = 256;
        let mut src = Vec::with_capacity(rows * cols);
        let mut bf16_bytes = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            for c in 0..cols {
                // Mix magnitudes across blocks to verify per-[1,128] block scaling.
                let blk_gain = if c < 128 { 0.05 } else { 2.5 };
                let v = ((r * 31 + c) as f32 * 0.17).sin() * blk_gain * (r + 1) as f32;
                let b = f32_to_bf16(v);
                src.push(bf16_to_f32(b));
                bf16_bytes.extend_from_slice(&b.to_le_bytes());
            }
        }
        let (fp8, scales) = quantize_bf16_to_fp8_g128(&bf16_bytes, rows, cols);
        assert_eq!(fp8.len(), rows * cols);
        assert_eq!(scales.len(), rows * (cols / 128));
        for r in 0..rows {
            for c in 0..cols {
                let kb = c / 128;
                let orig = src[r * cols + c];
                let sc = scales[r * (cols / 128) + kb];
                let rec = decode_fp8_e4m3fn(fp8[r * cols + c]) * sc;
                let tol = (orig.abs() * 0.075).max(sc * 0.01);
                assert!(
                    (orig - rec).abs() <= tol,
                    "r={r} c={c} orig={orig} rec={rec} sc={sc}"
                );
            }
        }
    }

    #[test]
    fn test_quantize_bf16_to_nvfp4_roundtrip() {
        const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let rows = 4;
        let cols = 128;
        let mut src = Vec::with_capacity(rows * cols);
        let mut bf16_bytes = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            for c in 0..cols {
                let v = ((r * 23 + c) as f32 * 0.19).sin() * ((r + 1) as f32 * 0.35);
                let b = f32_to_bf16(v);
                src.push(bf16_to_f32(b));
                bf16_bytes.extend_from_slice(&b.to_le_bytes());
            }
        }
        let (w_packed, s_fp8, outer) = quantize_bf16_to_nvfp4(&bf16_bytes, rows, cols);
        assert_eq!(w_packed.len(), rows * (cols / 2));
        assert_eq!(s_fp8.len(), rows * (cols / 16));
        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        for r in 0..rows {
            for c in 0..cols {
                let byte = w_packed[r * (cols / 2) + (c / 2)];
                let nib = if c % 2 == 0 { byte & 0x0F } else { (byte >> 4) & 0x0F };
                let mag = E2M1[(nib & 7) as usize];
                let q = if (nib & 8) != 0 { -mag } else { mag };
                let s = decode_fp8_e4m3fn(s_fp8[r * (cols / 16) + (c / 16)]) * outer;
                let rec = q * s;
                let orig = src[r * cols + c];
                sq_err += ((orig - rec) as f64).powi(2);
                sq_ref += (orig as f64).powi(2);
            }
        }
        let rel_rmse = (sq_err / sq_ref).sqrt();
        assert!(rel_rmse < 0.14, "NVFP4 relative RMSE too high: {rel_rmse}");
    }
}

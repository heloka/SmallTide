//! DFlash 2 block-diffusion drafter for GLM-5.3-Flash (`incoai/GLM-5.3-Flash-DFlash2`).
//!
//! A 5-layer, non-causal, sliding-window (2048) Qwen3-style backbone that drafts a block of
//! `[anchor, mask x 7]` in one pass. Its context is the target's hidden state at five layers
//! (`target_layer_ids`, each the mean of the 4 mHC streams after that layer), projected through
//! `fc` + `hidden_norm` and stored per drafter layer as FP8 K/V in a position ring. Around
//! attention and MLP sit 2-tap grouped dynamic causal convolutions; the target `lm_head` gives
//! each drafted position its top-16 candidates and a rank-256 pairwise selector (codebooks in host
//! RAM) traces one path through them.
//!
//! Reference: `dflash/model.py` (`DFlash2DraftModel`) in github.com/z-lab/dflash, and the GLM-5
//! capture points of SGLang PR 36708 (`hc_contract` of the stream state before layer `id + 1`).

use crate::config::Glm5Config;
use crate::weights::{DensePrecision, LinearWeight, ShardedSafetensorsLoader};
use serde::Deserialize;
use smalltide_backend_cuda::CudaBackend;
use smalltide_core::{ComputeBackend, DeviceBuf, PinnedBuf, Result, SmallTideError, Stream};
use smalltide_io::quant::bf16_to_f32;
use std::path::Path;

/// Tokens per drafted block, the anchor included.
pub const DFLASH_BLOCK: usize = 8;
const HD: usize = 128;
const THETA: f32 = 10_000.0;
const TOP_K: usize = 16;
const MAX_ATTN_SPLITS: usize = 16;
/// Rows projected per pass when committed positions are added to the context.
const CTX_CHUNK: usize = 256;

#[derive(Deserialize)]
struct DflashSection {
    block_size: usize,
    conv_group_size: usize,
    conv_kernel_size: usize,
    mask_token_id: usize,
    selector_rank: usize,
    selector_top_k: usize,
    target_layer_ids: Vec<usize>,
}

#[derive(Deserialize)]
struct DrafterConfigFile {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rms_norm_eps: f32,
    sliding_window: usize,
    vocab_size: usize,
    dflash_config: DflashSection,
}

struct LayerRing {
    /// FP8 context K / V ring `[ring][HK * 128]` with per-head scales `[ring][HK]`.
    kc: DeviceBuf,
    ks: DeviceBuf,
    vc: DeviceBuf,
    vs: DeviceBuf,
}

struct LaneRings {
    /// All layers' context rings for this lane in one allocation (what a checkpoint copies).
    ring_buf: DeviceBuf,
    layers: Vec<LayerRing>,
    /// The rings hold the context of positions `ctx_from..ctx_end` (older ones as far as the ring reaches).
    ctx_from: usize,
    ctx_end: usize,
}

struct Layer {
    in_ln: DeviceBuf,
    post_ln: DeviceBuf,
    attn_conv_base: DeviceBuf, // [2, 2, D] f32
    attn_conv_proj: LinearWeight, // [4 * D / G, D]
    mlp_conv_base: DeviceBuf,
    mlp_conv_proj: LinearWeight,
    q: LinearWeight,
    k: LinearWeight,
    v: LinearWeight,
    o: LinearWeight,
    gate: LinearWeight,
    up: LinearWeight,
    down: LinearWeight,
    q_norm: DeviceBuf,
    k_norm: DeviceBuf,
}

struct Scratch {
    max_batch_lanes: usize,
    max_nd: usize,
    res: DeviceBuf,        // [max_nb][D]
    xn: DeviceBuf,         // [max_nb][D]
    xn_conv: DeviceBuf,    // [max_nb][D]
    tmp: DeviceBuf,        // [max_nb][D]
    hb_pack: DeviceBuf,    // [max_nd][D]
    conv_coeff: DeviceBuf, // [max_nb][4 * D / G]
    q: DeviceBuf,          // [max_nb][HQ * 128]
    kb: DeviceBuf,         // [max_nb][HK * 128]
    vb: DeviceBuf,         // [max_nb][HK * 128]
    att: DeviceBuf,        // [max_nb][HQ * 128]
    part_o: DeviceBuf,
    part_m: DeviceBuf,
    part_l: DeviceBuf,
    g: DeviceBuf,          // [max_nb][FF]
    u: DeviceBuf,          // [max_nb][FF]
    ctx_c: DeviceBuf,      // [CTX_CHUNK][D]
    ctx_tmp: DeviceBuf,    // [CTX_CHUNK][D]
    ctx_k: DeviceBuf,      // [CTX_CHUNK][HK * 128]
    ctx_v: DeviceBuf,      // [CTX_CHUNK][HK * 128]
    logits: DeviceBuf,     // [max_nd][vocab]
    part_val: DeviceBuf,
    part_idx: DeviceBuf,
    /// One D2H block: `[topk_val (max_nd * 16) | topk_idx (max_nd * 16) | h_proj (max_nd * R)]`.
    sel_out: DeviceBuf,
    topk_val: DeviceBuf,
    topk_idx: DeviceBuf,
    h_proj: DeviceBuf,
    pinned_anchor: PinnedBuf,
}

/// Request for one lane inside `draft_batch`.
#[derive(Clone, Copy)]
pub struct DFlash2BatchReq {
    pub lane: usize,
    pub anchor: u32,
    pub pos: usize,
    pub n: usize,
    pub temperature: f32,
}

/// One drafted token; `q_dist` is the distribution it was sampled from (`None` when greedy).
pub struct DraftProposal {
    pub token: u32,
    pub q_dist: Option<Vec<(u32, f32)>>,
    /// The selector's probability of this token among its 16 candidates (given the path so far).
    pub conf: f32,
}

pub struct Glm5DFlash2Drafter {
    d: usize,
    ff: usize,
    hq: usize,
    hk: usize,
    conv_g: usize,
    rank: usize,
    window: usize,
    ring: usize,
    eps: f32,
    vocab: usize,
    /// Target layers (0-based) whose output feeds the drafter, in `fc` column order.
    pub tap_layers: Vec<usize>,
    /// `fc.weight [D, taps * D]` as one `[D, D]` projection per tap.
    fc: Vec<LinearWeight>,
    hidden_norm: DeviceBuf,
    norm_w: DeviceBuf,
    layers: Vec<Layer>,
    /// Raw target embedding of the mask token, repeated for block rows `1..8`.
    mask_rows: DeviceBuf,
    sel_hidden_proj: LinearWeight,
    /// Host BF16 selector codebooks `[vocab, rank]`.
    pred_cb: Vec<u16>,
    succ_cb: Vec<u16>,
    /// Captured target hidden states `[taps][tap_rows][D]` f32 of the last forward pass.
    taps: DeviceBuf,
    tap_rows: usize,
    /// Per-lane context rings (`~21 MiB` each).
    lanes: Vec<LaneRings>,
    ring_bytes: usize,
    sc: Scratch,
    pub vram_bytes: usize,
}

fn bad(msg: String) -> SmallTideError {
    SmallTideError::InvalidModel(format!("DFlash2 drafter: {msg}"))
}

impl Glm5DFlash2Drafter {
    /// Loads the drafter from `dir` (`config.json` + `model.safetensors`). `tap_rows` is the most
    /// rows one target forward pass runs (the prefill chunk). `n_lanes` allocates one independent
    /// `~21 MiB` FP8 context ring per concurrent lane.
    pub fn load(
        b: &CudaBackend,
        cfg: &Glm5Config,
        dir: &Path,
        embed_tokens_bf16: &[u16],
        prec: DensePrecision,
        tap_rows: usize,
        n_lanes: usize,
        stream: Stream,
    ) -> Result<Self> {
        let t0 = std::time::Instant::now();
        let raw = std::fs::read(dir.join("config.json"))?;
        let dc: DrafterConfigFile =
            serde_json::from_slice(&raw).map_err(|e| bad(format!("invalid config.json: {e}")))?;
        let x = &dc.dflash_config;
        let d = dc.hidden_size;
        let (hq, hk) = (dc.num_attention_heads, dc.num_key_value_heads);
        if d != cfg.hidden_size || dc.vocab_size != cfg.vocab_size {
            return Err(bad(format!(
                "made for hidden {} / vocab {}, the target has {} / {}",
                d, dc.vocab_size, cfg.hidden_size, cfg.vocab_size
            )));
        }
        if x.block_size != DFLASH_BLOCK
            || dc.head_dim != HD
            || hq != 4 * hk
            || x.conv_kernel_size != 2
            || x.selector_top_k != TOP_K
            || d % x.conv_group_size != 0
            || d > 4096
            || x.mask_token_id >= cfg.vocab_size
        {
            return Err(bad("unsupported shape (block 8, head_dim 128, GQA-4, 2-tap conv, top-16, hidden <= 4096)".into()));
        }
        if x.target_layer_ids.is_empty() || x.target_layer_ids.iter().any(|&l| l >= cfg.num_hidden_layers) {
            return Err(bad(format!("target_layer_ids {:?} out of range", x.target_layer_ids)));
        }
        let (ff, rank, window) = (dc.intermediate_size, x.selector_rank, dc.sliding_window);
        let ring = window + 16;
        let kvd = hk * HD;
        let n_taps = x.target_layer_ids.len();

        let mut ld = ShardedSafetensorsLoader::open_single(&dir.join("model.safetensors"))?;
        let mut bytes = 0usize;
        let lin = |ld: &mut ShardedSafetensorsLoader, name: &str, bytes: &mut usize| -> Result<LinearWeight> {
            let w = ld.load_linear(b, name, prec, stream)?;
            *bytes += w.n_rows() * w.k_cols() * if w.is_fp8() { 1 } else { 2 };
            Ok(w)
        };

        // fc.weight [D, taps * D] -> one [D, D] projection per tap.
        let (dtype, shape, fc_raw) = ld.read_raw_tensor("fc.weight")?;
        if dtype != "BF16" || shape != [d, n_taps * d] {
            return Err(bad(format!("fc.weight is {dtype} {shape:?}")));
        }
        let mut fc = Vec::with_capacity(n_taps);
        let mut block = vec![0u8; d * d * 2];
        for t in 0..n_taps {
            for r in 0..d {
                let src = (r * n_taps + t) * d * 2;
                block[r * d * 2..(r + 1) * d * 2].copy_from_slice(&fc_raw[src..src + d * 2]);
            }
            fc.push(ShardedSafetensorsLoader::linear_from_bf16_bytes(b, &block, d, d, prec, stream)?);
            bytes += d * d * if prec == DensePrecision::Fp8 { 1 } else { 2 };
        }
        drop(block);
        drop(fc_raw);
        let hidden_norm = ld.load_tensor_as_f32(b, "hidden_norm.weight", stream)?;
        let norm_w = ld.load_tensor_as_f32(b, "norm.weight", stream)?;

        let n_lanes = n_lanes.max(1);
        let max_batch_lanes = n_lanes.min(8);
        let per_layer_ring = ring * (2 * kvd + 2 * hk * 4);
        let ring_bytes = dc.num_hidden_layers * per_layer_ring;
        let mut lanes = Vec::with_capacity(n_lanes);
        for _ in 0..n_lanes {
            let ring_buf = b.alloc_device(ring_bytes)?;
            bytes += ring_bytes;
            let mut lrs = Vec::with_capacity(dc.num_hidden_layers);
            for l in 0..dc.num_hidden_layers {
                let base = l * per_layer_ring;
                lrs.push(LayerRing {
                    kc: ring_buf.slice(base, ring * kvd),
                    ks: ring_buf.slice(base + ring * kvd, ring * hk * 4),
                    vc: ring_buf.slice(base + ring * kvd + ring * hk * 4, ring * kvd),
                    vs: ring_buf.slice(base + 2 * ring * kvd + ring * hk * 4, ring * hk * 4),
                });
            }
            lanes.push(LaneRings { ring_buf, layers: lrs, ctx_from: 0, ctx_end: 0 });
        }

        let mut layers = Vec::with_capacity(dc.num_hidden_layers);
        for l in 0..dc.num_hidden_layers {
            let p = format!("layers.{l}");
            layers.push(Layer {
                in_ln: ld.load_tensor_as_f32(b, &format!("{p}.input_layernorm.weight"), stream)?,
                post_ln: ld.load_tensor_as_f32(b, &format!("{p}.post_attention_layernorm.weight"), stream)?,
                attn_conv_base: ld.load_tensor_as_f32(b, &format!("{p}.attention_conv.base_kernel"), stream)?,
                attn_conv_proj: lin(&mut ld, &format!("{p}.attention_conv.kernel_projection.weight"), &mut bytes)?,
                mlp_conv_base: ld.load_tensor_as_f32(b, &format!("{p}.mlp_conv.base_kernel"), stream)?,
                mlp_conv_proj: lin(&mut ld, &format!("{p}.mlp_conv.kernel_projection.weight"), &mut bytes)?,
                q: lin(&mut ld, &format!("{p}.self_attn.q_proj.weight"), &mut bytes)?,
                k: lin(&mut ld, &format!("{p}.self_attn.k_proj.weight"), &mut bytes)?,
                v: lin(&mut ld, &format!("{p}.self_attn.v_proj.weight"), &mut bytes)?,
                o: lin(&mut ld, &format!("{p}.self_attn.o_proj.weight"), &mut bytes)?,
                gate: lin(&mut ld, &format!("{p}.mlp.gate_proj.weight"), &mut bytes)?,
                up: lin(&mut ld, &format!("{p}.mlp.up_proj.weight"), &mut bytes)?,
                down: lin(&mut ld, &format!("{p}.mlp.down_proj.weight"), &mut bytes)?,
                q_norm: ld.load_tensor_as_f32(b, &format!("{p}.self_attn.q_norm.weight"), stream)?,
                k_norm: ld.load_tensor_as_f32(b, &format!("{p}.self_attn.k_norm.weight"), stream)?,
            });
            let ly = &layers[l];
            if ly.q.n_rows() != hq * HD
                || ly.k.n_rows() != kvd
                || ly.gate.n_rows() != ff
                || ly.attn_conv_proj.n_rows() != 4 * d / x.conv_group_size
            {
                return Err(bad(format!("layer {l} has unexpected projection shapes")));
            }
        }

        let sel_hidden_proj = lin(&mut ld, "candidate_selector.hidden_projection.weight", &mut bytes)?;
        let mut codebook = |name: &str| -> Result<Vec<u16>> {
            let (dtype, shape, raw) = ld.read_raw_tensor(name)?;
            if dtype != "BF16" || shape != [cfg.vocab_size, rank] {
                return Err(bad(format!("{name} is {dtype} {shape:?}")));
            }
            Ok(raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
        };
        let pred_cb = codebook("candidate_selector.predecessor_codebook")?;
        let succ_cb = codebook("candidate_selector.successor_codebook")?;

        // Block rows 1..8 start as the raw target embedding of the mask token.
        let mask = &embed_tokens_bf16[x.mask_token_id * d..(x.mask_token_id + 1) * d];
        let mut mask_bytes = Vec::with_capacity((DFLASH_BLOCK - 1) * d * 4);
        for _ in 0..DFLASH_BLOCK - 1 {
            for &m in mask {
                mask_bytes.extend_from_slice(&bf16_to_f32(m).to_le_bytes());
            }
        }
        let mask_rows = ShardedSafetensorsLoader::upload_bytes(b, &mask_bytes, stream)?;

        let tap_rows = tap_rows.max(max_batch_lanes * DFLASH_BLOCK);
        let taps = b.alloc_device(n_taps * tap_rows * d * 4)?;
        let f = |n: usize| b.alloc_device(n * 4);
        let nb = DFLASH_BLOCK;
        let max_nb = max_batch_lanes * nb;
        let max_nd = max_batch_lanes * (nb - 1);
        let topk_blocks = cfg.vocab_size.div_ceil(4096).max(1);
        let sel_out = b.alloc_device((max_nd * TOP_K * 2 + max_nd * rank) * 4)?;
        let sc = Scratch {
            max_batch_lanes,
            max_nd,
            res: f(max_nb * d)?,
            xn: f(max_nb * d)?,
            xn_conv: f(max_nb * d)?,
            tmp: f(max_nb * d)?,
            hb_pack: f(max_nd * d)?,
            conv_coeff: f(max_nb * 4 * d / x.conv_group_size)?,
            q: f(max_nb * hq * HD)?,
            kb: f(max_nb * kvd)?,
            vb: f(max_nb * kvd)?,
            att: f(max_nb * hq * HD)?,
            part_o: f(nb * hq * MAX_ATTN_SPLITS * HD)?,
            part_m: f(nb * hq * MAX_ATTN_SPLITS)?,
            part_l: f(nb * hq * MAX_ATTN_SPLITS)?,
            g: f(max_nb * ff)?,
            u: f(max_nb * ff)?,
            ctx_c: f(CTX_CHUNK * d)?,
            ctx_tmp: f(CTX_CHUNK * d)?,
            ctx_k: f(CTX_CHUNK * kvd)?,
            ctx_v: f(CTX_CHUNK * kvd)?,
            logits: f(max_nd * cfg.vocab_size)?,
            part_val: f(max_nd * topk_blocks * TOP_K)?,
            part_idx: f(max_nd * topk_blocks * TOP_K)?,
            sel_out,
            topk_val: sel_out.slice(0, max_nd * TOP_K * 4),
            topk_idx: sel_out.slice(max_nd * TOP_K * 4, max_nd * TOP_K * 4),
            h_proj: sel_out.slice(max_nd * TOP_K * 8, max_nd * rank * 4),
            pinned_anchor: b.alloc_pinned(max_batch_lanes * d * 4)?,
        };
        bytes += (n_taps * tap_rows * d
            + max_nd * (cfg.vocab_size + d)
            + CTX_CHUNK * (2 * d + 2 * kvd)
            + max_nb * (4 * d + 2 * ff + 2 * hq * HD + 2 * kvd)
            + nb * hq * MAX_ATTN_SPLITS * (HD + 2))
            * 4;
        b.sync_stream(stream)?;

        eprintln!(
            "[glm5-dflash2] drafter ready in {:.2}s: {} layers, {} lanes, taps after target layers {:?}, {:.2} GiB VRAM ({:?}), selector codebooks {:.0} MiB host RAM",
            t0.elapsed().as_secs_f64(),
            layers.len(),
            n_lanes,
            x.target_layer_ids,
            bytes as f64 / (1u64 << 30) as f64,
            prec,
            (pred_cb.len() + succ_cb.len()) as f64 * 2.0 / (1u64 << 20) as f64,
        );

        Ok(Self {
            d,
            ff,
            hq,
            hk,
            conv_g: x.conv_group_size,
            rank,
            window,
            ring,
            eps: dc.rms_norm_eps,
            vocab: cfg.vocab_size,
            tap_layers: x.target_layer_ids.clone(),
            fc,
            hidden_norm,
            norm_w,
            layers,
            mask_rows,
            sel_hidden_proj,
            pred_cb,
            succ_cb,
            taps,
            tap_rows,
            lanes,
            ring_bytes,
            sc,
            vram_bytes: bytes,
        })
    }

    /// Where the target writes tap `t` (the mean of its mHC streams) for `rows` rows of a pass.
    pub fn tap_buf(&self, t: usize, rows: usize) -> DeviceBuf {
        debug_assert!(rows <= self.tap_rows);
        self.taps.slice(t * self.tap_rows * self.d * 4, rows * self.d * 4)
    }

    /// Index of `layer` among the tapped target layers.
    pub fn tap_index(&self, layer: usize) -> Option<usize> {
        self.tap_layers.iter().position(|&l| l == layer)
    }

    /// Forgets all context for `lane`.
    pub fn reset_lane(&mut self, lane: usize) {
        self.lanes[lane].ctx_from = 0;
        self.lanes[lane].ctx_end = 0;
    }

    /// Forgets all context for lane 0.
    pub fn reset(&mut self) {
        self.reset_lane(0);
    }

    /// Host RAM a ring snapshot takes.
    pub fn ring_snapshot_bytes(&self) -> usize {
        self.ring_bytes
    }

    /// Copies `lane`'s context rings to host RAM: `(bytes, first position they are valid from)`.
    pub fn capture_ring_lane(&self, b: &CudaBackend, lane: usize, stream: Stream) -> Result<(Vec<u8>, usize)> {
        let mut out = vec![0u8; self.ring_bytes];
        b.memcpy_d2h_sync(&mut out, self.lanes[lane].ring_buf, 0, stream)?;
        Ok((out, self.lanes[lane].ctx_from))
    }

    pub fn capture_ring(&self, b: &CudaBackend, stream: Stream) -> Result<(Vec<u8>, usize)> {
        self.capture_ring_lane(b, 0, stream)
    }

    /// Brings back rings captured at position `pos` into `lane`.
    pub fn restore_ring_lane(
        &mut self,
        b: &CudaBackend,
        lane: usize,
        bytes: &[u8],
        ctx_from: usize,
        pos: usize,
        stream: Stream,
    ) -> Result<()> {
        if bytes.len() != self.ring_bytes {
            self.truncate_lane(lane, pos);
            return Ok(());
        }
        let stage = b.alloc_pinned(self.ring_bytes)?;
        unsafe {
            b.pinned_as_mut_slice(stage)?[..self.ring_bytes].copy_from_slice(bytes);
        }
        let res = b
            .memcpy_h2d_async(self.lanes[lane].ring_buf, 0, stage, 0, self.ring_bytes, stream)
            .and_then(|_| b.sync_stream(stream));
        b.free_pinned(stage)?;
        res?;
        self.lanes[lane].ctx_from = ctx_from.min(pos);
        self.lanes[lane].ctx_end = pos;
        Ok(())
    }

    pub fn restore_ring(&mut self, b: &CudaBackend, bytes: &[u8], ctx_from: usize, pos: usize, stream: Stream) -> Result<()> {
        self.restore_ring_lane(b, 0, bytes, ctx_from, pos, stream)
    }

    /// The sequence in `lane` was cut back to `pos` without a ring snapshot: keep what the rings still hold.
    pub fn truncate_lane(&mut self, lane: usize, pos: usize) {
        let lr = &mut self.lanes[lane];
        if pos >= lr.ctx_end {
            if pos > lr.ctx_end {
                lr.ctx_from = pos;
                lr.ctx_end = pos;
            }
            return;
        }
        let kept_from = lr.ctx_from.max(lr.ctx_end.saturating_sub(self.ring));
        lr.ctx_from = kept_from.min(pos);
        if kept_from >= pos {
            lr.ctx_from = pos;
        }
        lr.ctx_end = pos;
    }

    pub fn truncate(&mut self, pos: usize) {
        self.truncate_lane(0, pos);
    }

    /// Adds the committed positions `pos0..pos0 + m` to `lane`'s context from tap rows `row_off..`.
    pub fn ingest_lane(&mut self, b: &CudaBackend, lane: usize, row_off: usize, pos0: usize, m: usize, s: Stream) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        if row_off + m > self.tap_rows {
            return Err(bad(format!("ingest of {m} rows at tap row {row_off} (capacity {})", self.tap_rows)));
        }
        let (d, hk, eps) = (self.d, self.hk, self.eps);
        let sc = &self.sc;
        let mut done = 0usize;
        while done < m {
            let mc = (m - done).min(CTX_CHUNK);
            let pos = pos0 + done;
            for t in 0..self.fc.len() {
                let src = self.taps.slice((t * self.tap_rows + row_off + done) * d * 4, mc * d * 4);
                let dst = if t == 0 { sc.ctx_c } else { sc.ctx_tmp };
                if mc <= 8 {
                    b.gemv_multi_rows(&[self.fc[t].to_segment(dst, src)], mc, s)?;
                } else {
                    self.fc[t].apply(b, dst, src, mc, s)?;
                }
                if t > 0 {
                    b.vec_add(sc.ctx_c, sc.ctx_c, sc.ctx_tmp, mc * d, s)?;
                }
            }
            b.rms_norm(sc.ctx_c, sc.ctx_c, self.hidden_norm, mc, d, eps, s)?;
            for (l, ly) in self.layers.iter().enumerate() {
                let ring_l = &self.lanes[lane].layers[l];
                if mc <= 8 {
                    b.gemv_multi_rows(&[ly.k.to_segment(sc.ctx_k, sc.ctx_c), ly.v.to_segment(sc.ctx_v, sc.ctx_c)], mc, s)?;
                } else {
                    ly.k.apply(b, sc.ctx_k, sc.ctx_c, mc, s)?;
                    ly.v.apply(b, sc.ctx_v, sc.ctx_c, mc, s)?;
                }
                b.dspark_head_norm_rope(sc.ctx_k, ly.k_norm, hk, mc, pos, THETA, eps, s)?;
                b.dspark_ctx_store_fp8(ring_l.kc, ring_l.ks, ring_l.vc, ring_l.vs, sc.ctx_k, sc.ctx_v, pos, mc, self.ring, hk, false, None, s)?;
            }
            done += mc;
        }
        let lr = &mut self.lanes[lane];
        if pos0 != lr.ctx_end {
            lr.ctx_from = pos0;
        }
        lr.ctx_end = pos0 + m;
        Ok(())
    }

    pub fn ingest(&mut self, b: &CudaBackend, row_off: usize, pos0: usize, m: usize, s: Stream) -> Result<()> {
        self.ingest_lane(b, 0, row_off, pos0, m, s)
    }

    /// Batched multi-lane context ingest: packs all lanes' committed tap rows `(lane, row_off, pos0, m)`
    /// so `fc[0..5]` and every drafter layer's `k/v` projections read weights ONCE across all lanes!
    pub fn ingest_batch(
        &mut self,
        b: &CudaBackend,
        items: &[(usize, usize, usize, usize)],
        s: Stream,
    ) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        if items.len() == 1 {
            let (lane, row_off, pos0, m) = items[0];
            return self.ingest_lane(b, lane, row_off, pos0, m, s);
        }
        let total_m: usize = items.iter().map(|it| it.3).sum();
        if total_m == 0 {
            return Ok(());
        }
        let max_nb = self.sc.max_batch_lanes * DFLASH_BLOCK;
        if total_m > max_nb || total_m > CTX_CHUNK {
            for &(lane, row_off, pos0, m) in items {
                self.ingest_lane(b, lane, row_off, pos0, m, s)?;
            }
            return Ok(());
        }
        let (d, hk, eps) = (self.d, self.hk, self.eps);
        let kvd = hk * HD;
        let sc = &self.sc;

        // 1. Project all 5 target taps in ONE batched pass across all `total_m` committed rows.
        for t in 0..self.fc.len() {
            let mut off = 0usize;
            for &(_, row_off, _, m) in items {
                if m == 0 {
                    continue;
                }
                if row_off + m > self.tap_rows {
                    return Err(bad(format!("ingest_batch of {m} rows at tap row {row_off} (capacity {})", self.tap_rows)));
                }
                let src_off = (t * self.tap_rows + row_off) * d * 4;
                b.memcpy_d2d_async(sc.xn, off * d * 4, self.taps, src_off, m * d * 4, s)?;
                off += m;
            }
            let dst = if t == 0 { sc.ctx_c } else { sc.ctx_tmp };
            b.gemv_multi_rows(&[self.fc[t].to_segment(dst, sc.xn)], total_m, s)?;
            if t > 0 {
                b.vec_add(sc.ctx_c, sc.ctx_c, sc.ctx_tmp, total_m * d, s)?;
            }
        }
        b.rms_norm(sc.ctx_c, sc.ctx_c, self.hidden_norm, total_m, d, eps, s)?;

        // 2. Project K & V ONCE per drafter layer across all `total_m` rows, then RoPE + store per lane.
        for (l, ly) in self.layers.iter().enumerate() {
            b.gemv_multi_rows(
                &[ly.k.to_segment(sc.ctx_k, sc.ctx_c), ly.v.to_segment(sc.ctx_v, sc.ctx_c)],
                total_m,
                s,
            )?;
            let mut off = 0usize;
            for &(lane, _, pos0, m) in items {
                if m == 0 {
                    continue;
                }
                let ring_l = &self.lanes[lane].layers[l];
                let ki = sc.ctx_k.slice(off * kvd * 4, m * kvd * 4);
                let vi = sc.ctx_v.slice(off * kvd * 4, m * kvd * 4);
                b.dspark_head_norm_rope(ki, ly.k_norm, hk, m, pos0, THETA, eps, s)?;
                b.dspark_ctx_store_fp8(ring_l.kc, ring_l.ks, ring_l.vc, ring_l.vs, ki, vi, pos0, m, self.ring, hk, false, None, s)?;
                off += m;
            }
        }
        for &(lane, _, pos0, m) in items {
            if m == 0 {
                continue;
            }
            let lr = &mut self.lanes[lane];
            if pos0 != lr.ctx_end {
                lr.ctx_from = pos0;
            }
            lr.ctx_end = pos0 + m;
        }
        Ok(())
    }

    /// Drafts `n` (`1..=7`) tokens to follow `anchor` for a single `lane`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_lane(
        &mut self,
        b: &CudaBackend,
        lane: usize,
        embed_tokens_bf16: &[u16],
        lm_head: &LinearWeight,
        anchor: u32,
        p: usize,
        n: usize,
        temperature: f32,
        rng_next_f32: &mut dyn FnMut() -> f32,
        s: Stream,
    ) -> Result<Vec<DraftProposal>> {
        let n = n.clamp(1, DFLASH_BLOCK - 1);
        let (d, hq, hk, eps, nb) = (self.d, self.hq, self.hk, self.eps, DFLASH_BLOCK);
        let sc = &self.sc;
        if anchor as usize >= self.vocab {
            return Err(bad(format!("anchor token {anchor} out of range")));
        }
        let lr = &self.lanes[lane];
        let ctx_from = if lr.ctx_end == p { lr.ctx_from.min(p) } else { p };
        let window = self.window.min(p - ctx_from + 1);

        unsafe {
            let dst = b.pinned_as_mut_slice(sc.pinned_anchor)?;
            let row = &embed_tokens_bf16[anchor as usize * d..(anchor as usize + 1) * d];
            for (i, &e) in row.iter().enumerate() {
                dst[i * 4..i * 4 + 4].copy_from_slice(&bf16_to_f32(e).to_le_bytes());
            }
        }
        b.memcpy_h2d_async(sc.res, 0, sc.pinned_anchor, 0, d * 4, s)?;
        b.memcpy_d2d_async(sc.res, d * 4, self.mask_rows, 0, (nb - 1) * d * 4, s)?;
        b.rms_norm(sc.xn, sc.res, self.layers[0].in_ln, nb, d, eps, s)?;

        let scale = 1.0 / (HD as f32).sqrt();
        for (l, ly) in self.layers.iter().enumerate() {
            let ring_l = &self.lanes[lane].layers[l];
            b.gemv_multi_rows(&[ly.attn_conv_proj.to_segment(sc.conv_coeff, sc.xn)], nb, s)?;
            b.dflash2_conv_prepare(sc.xn_conv, sc.xn, sc.conv_coeff, ly.attn_conv_base, nb, d, self.conv_g, s)?;
            b.gemv_multi_rows(
                &[
                    ly.q.to_segment(sc.q, sc.xn_conv),
                    ly.k.to_segment(sc.kb, sc.xn_conv),
                    ly.v.to_segment(sc.vb, sc.xn_conv),
                ],
                nb,
                s,
            )?;
            b.dspark_qk_norm_rope(sc.q, sc.kb, ly.q_norm, ly.k_norm, hq, hk, nb, p, THETA, eps, s)?;
            b.dflash2_attn_fp8(
                sc.att, sc.part_o, sc.part_m, sc.part_l, sc.q, sc.kb, sc.vb, ring_l.kc, ring_l.ks, ring_l.vc, ring_l.vs,
                nb, p, window, self.ring, hq, hk, nb, scale, false, None, s,
            )?;
            b.gemv_multi_rows(&[ly.o.to_segment(sc.tmp, sc.att)], nb, s)?;
            b.dflash2_conv_finish_add_rmsnorm(
                sc.res, sc.xn, sc.tmp, sc.conv_coeff, ly.attn_conv_base, ly.post_ln, nb, d, self.conv_g, eps, s,
            )?;

            b.gemv_multi_rows(&[ly.mlp_conv_proj.to_segment(sc.conv_coeff, sc.xn)], nb, s)?;
            b.dflash2_conv_prepare(sc.xn_conv, sc.xn, sc.conv_coeff, ly.mlp_conv_base, nb, d, self.conv_g, s)?;
            b.gemv_multi_rows(&[ly.gate.to_segment(sc.g, sc.xn_conv), ly.up.to_segment(sc.u, sc.xn_conv)], nb, s)?;
            b.silu_mul(sc.g, sc.g, sc.u, nb * self.ff, s)?;
            b.gemv_multi_rows(&[ly.down.to_segment(sc.tmp, sc.g)], nb, s)?;
            let next = if l + 1 < self.layers.len() { self.layers[l + 1].in_ln } else { self.norm_w };
            b.dflash2_conv_finish_add_rmsnorm(
                sc.res, sc.xn, sc.tmp, sc.conv_coeff, ly.mlp_conv_base, next, nb, d, self.conv_g, eps, s,
            )?;
        }

        let hb = sc.xn.slice(d * 4, n * d * 4);
        lm_head.apply(b, sc.logits, hb, n, s)?;
        b.topk16_rows(sc.topk_val, sc.topk_idx, sc.part_val, sc.part_idx, sc.logits, n, self.vocab, s)?;
        b.gemv_multi_rows(&[self.sel_hidden_proj.to_segment(sc.h_proj, hb)], n, s)?;

        let mut raw = vec![0u8; sc.sel_out.size_bytes];
        b.memcpy_d2h_sync(&mut raw, sc.sel_out, 0, s)?;
        Ok(self.select_slice(&raw, 0, anchor, n, temperature, rng_next_f32))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        b: &CudaBackend,
        embed_tokens_bf16: &[u16],
        lm_head: &LinearWeight,
        anchor: u32,
        p: usize,
        n: usize,
        temperature: f32,
        rng_next_f32: &mut dyn FnMut() -> f32,
        s: Stream,
    ) -> Result<Vec<DraftProposal>> {
        self.draft_lane(b, 0, embed_tokens_bf16, lm_head, anchor, p, n, temperature, rng_next_f32, s)
    }

    /// Batched multi-lane DFlash 2 drafting (`1..=8` active lanes): reads all 5 drafter layers'
    /// FP8 weights AND the target `lm_head` (~634 MiB) ONCE across all active lanes!
    pub fn draft_batch(
        &mut self,
        b: &CudaBackend,
        embed_tokens_bf16: &[u16],
        lm_head: &LinearWeight,
        reqs: &[DFlash2BatchReq],
        rngs: &mut [&mut dyn FnMut() -> f32],
        s: Stream,
    ) -> Result<Vec<Vec<DraftProposal>>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        if reqs.len() == 1 {
            let r = reqs[0];
            return Ok(vec![self.draft_lane(
                b, r.lane, embed_tokens_bf16, lm_head, r.anchor, r.pos, r.n, r.temperature, rngs[0], s,
            )?]);
        }
        assert!(reqs.len() <= self.sc.max_batch_lanes, "draft_batch exceeded max_batch_lanes");
        let k = reqs.len();
        let (d, hq, hk, eps, nb) = (self.d, self.hq, self.hk, self.eps, DFLASH_BLOCK);
        let total_nb = k * nb;
        let kvd = hk * HD;
        let sc = &self.sc;

        // 1. Pack all `k` anchor embeddings in one pinned buffer and assemble `[k * 8, D]` in `sc.res`.
        let mut windows = [0usize; 8];
        let mut ns = [0usize; 8];
        unsafe {
            let dst = b.pinned_as_mut_slice(sc.pinned_anchor)?;
            for (i, req) in reqs.iter().enumerate() {
                if req.anchor as usize >= self.vocab {
                    return Err(bad(format!("anchor token {} out of range", req.anchor)));
                }
                ns[i] = req.n.clamp(1, nb - 1);
                let lr = &self.lanes[req.lane];
                let ctx_from = if lr.ctx_end == req.pos { lr.ctx_from.min(req.pos) } else { req.pos };
                windows[i] = self.window.min(req.pos - ctx_from + 1);
                let row = &embed_tokens_bf16[req.anchor as usize * d..(req.anchor as usize + 1) * d];
                let base = i * d * 4;
                for (j, &e) in row.iter().enumerate() {
                    dst[base + j * 4..base + j * 4 + 4].copy_from_slice(&bf16_to_f32(e).to_le_bytes());
                }
            }
        }
        for i in 0..k {
            let row_byte = i * nb * d * 4;
            b.memcpy_h2d_async(sc.res, row_byte, sc.pinned_anchor, i * d * 4, d * 4, s)?;
            b.memcpy_d2d_async(sc.res, row_byte + d * 4, self.mask_rows, 0, (nb - 1) * d * 4, s)?;
        }
        b.rms_norm(sc.xn, sc.res, self.layers[0].in_ln, total_nb, d, eps, s)?;

        // 2. Run all 5 DFlash 2 layers with shared batched weight reads + single-launch conv across all `k * 8` rows!
        let scale = 1.0 / (HD as f32).sqrt();
        for (l, ly) in self.layers.iter().enumerate() {
            ly.attn_conv_proj.apply(b, sc.conv_coeff, sc.xn, total_nb, s)?;
            b.dflash2_conv_prepare(sc.xn_conv, sc.xn, sc.conv_coeff, ly.attn_conv_base, total_nb, d, self.conv_g, s)?;
            b.gemv_multi_rows(
                &[
                    ly.q.to_segment(sc.q, sc.xn_conv),
                    ly.k.to_segment(sc.kb, sc.xn_conv),
                    ly.v.to_segment(sc.vb, sc.xn_conv),
                ],
                total_nb,
                s,
            )?;
            for (i, req) in reqs.iter().enumerate() {
                let r0 = i * nb;
                let ring_l = &self.lanes[req.lane].layers[l];
                let qi = sc.q.slice(r0 * hq * HD * 4, nb * hq * HD * 4);
                let ki = sc.kb.slice(r0 * kvd * 4, nb * kvd * 4);
                let vi = sc.vb.slice(r0 * kvd * 4, nb * kvd * 4);
                let ai = sc.att.slice(r0 * hq * HD * 4, nb * hq * HD * 4);
                b.dspark_qk_norm_rope(qi, ki, ly.q_norm, ly.k_norm, hq, hk, nb, req.pos, THETA, eps, s)?;
                b.dflash2_attn_fp8(
                    ai, sc.part_o, sc.part_m, sc.part_l, qi, ki, vi, ring_l.kc, ring_l.ks, ring_l.vc, ring_l.vs,
                    nb, req.pos, windows[i], self.ring, hq, hk, nb, scale, false, None, s,
                )?;
            }
            ly.o.apply(b, sc.tmp, sc.att, total_nb, s)?;
            b.dflash2_conv_finish_add_rmsnorm(
                sc.res, sc.xn, sc.tmp, sc.conv_coeff, ly.attn_conv_base, ly.post_ln, total_nb, d, self.conv_g, eps, s,
            )?;

            ly.mlp_conv_proj.apply(b, sc.conv_coeff, sc.xn, total_nb, s)?;
            b.dflash2_conv_prepare(sc.xn_conv, sc.xn, sc.conv_coeff, ly.mlp_conv_base, total_nb, d, self.conv_g, s)?;
            b.gemv_multi_rows(
                &[ly.gate.to_segment(sc.g, sc.xn_conv), ly.up.to_segment(sc.u, sc.xn_conv)],
                total_nb,
                s,
            )?;
            b.silu_mul(sc.g, sc.g, sc.u, total_nb * self.ff, s)?;
            ly.down.apply(b, sc.tmp, sc.g, total_nb, s)?;
            let next = if l + 1 < self.layers.len() { self.layers[l + 1].in_ln } else { self.norm_w };
            b.dflash2_conv_finish_add_rmsnorm(
                sc.res, sc.xn, sc.tmp, sc.conv_coeff, ly.mlp_conv_base, next, total_nb, d, self.conv_g, eps, s,
            )?;
        }

        // 3. Pack drafted rows `1..=n_i` contiguously into `sc.hb_pack` -> ONE `lm_head`, ONE `topk16`, ONE `sel_hidden_proj`!
        let mut row_offs = [0usize; 8];
        let mut total_n = 0usize;
        for i in 0..k {
            row_offs[i] = total_n;
            let ni = ns[i];
            b.memcpy_d2d_async(sc.hb_pack, total_n * d * 4, sc.xn, (i * nb + 1) * d * 4, ni * d * 4, s)?;
            total_n += ni;
        }
        lm_head.apply(b, sc.logits, sc.hb_pack, total_n, s)?;
        b.topk16_rows(sc.topk_val, sc.topk_idx, sc.part_val, sc.part_idx, sc.logits, total_n, self.vocab, s)?;
        self.sel_hidden_proj.apply(b, sc.h_proj, sc.hb_pack, total_n, s)?;

        let mut raw = vec![0u8; sc.sel_out.size_bytes];
        b.memcpy_d2h_sync(&mut raw, sc.sel_out, 0, s)?;

        let mut results = Vec::with_capacity(k);
        for (i, req) in reqs.iter().enumerate() {
            results.push(self.select_slice(&raw, row_offs[i], req.anchor, ns[i], req.temperature, rngs[i]));
        }
        Ok(results)
    }

    /// Pairwise path selection: `score = unary + (pred_cb[prev] * h_proj) . succ_cb[candidate]`.
    fn select_slice(
        &self,
        raw: &[u8],
        row_off: usize,
        anchor: u32,
        n: usize,
        temperature: f32,
        rng_next_f32: &mut dyn FnMut() -> f32,
    ) -> Vec<DraftProposal> {
        let r = self.rank;
        let max_nd = self.sc.max_nd;
        let (val_off, idx_off, hp_off) = (0usize, max_nd * TOP_K * 4, max_nd * TOP_K * 8);
        let rd_f32 = |o: usize| f32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
        let rd_u32 = |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());

        let mut out = Vec::with_capacity(n);
        let mut pred = anchor as usize;
        let mut qv = vec![0.0f32; r];
        for pos in 0..n {
            let abs_pos = row_off + pos;
            let pc = &self.pred_cb[pred * r..(pred + 1) * r];
            for i in 0..r {
                qv[i] = bf16_to_f32(pc[i]) * rd_f32(hp_off + (abs_pos * r + i) * 4);
            }
            let mut cids = [0u32; TOP_K];
            let mut scores = [f32::NEG_INFINITY; TOP_K];
            let mut best = 0usize;
            for c in 0..TOP_K {
                let slot = abs_pos * TOP_K + c;
                let cid = rd_u32(idx_off + slot * 4);
                cids[c] = cid;
                if cid as usize >= self.vocab {
                    continue;
                }
                let scb = &self.succ_cb[cid as usize * r..(cid as usize + 1) * r];
                let mut acc = [0.0f32; 4];
                for (i, (&q, &sv)) in qv.iter().zip(scb.iter()).enumerate() {
                    acc[i & 3] += q * bf16_to_f32(sv);
                }
                scores[c] = rd_f32(val_off + slot * 4) + (acc[0] + acc[1]) + (acc[2] + acc[3]);
                if scores[c] > scores[best] {
                    best = c;
                }
            }
            if temperature > 0.0 {
                let inv_t = 1.0 / temperature;
                let max_s = scores[best];
                let mut probs = [0.0f32; TOP_K];
                let mut sum = 0.0f32;
                for c in 0..TOP_K {
                    if scores[c].is_finite() {
                        probs[c] = ((scores[c] - max_s) * inv_t).exp();
                        sum += probs[c];
                    }
                }
                let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                let u = rng_next_f32().clamp(0.0, 0.999_999_9);
                let mut acc = 0.0f32;
                let mut chosen = best;
                let mut picked = false;
                let mut q_dist = Vec::with_capacity(TOP_K);
                for c in 0..TOP_K {
                    let pr = probs[c] * inv_sum;
                    if pr > 0.0 {
                        q_dist.push((cids[c], pr));
                        acc += pr;
                        if !picked && acc >= u {
                            chosen = c;
                            picked = true;
                        }
                    }
                }
                pred = cids[chosen] as usize;
                out.push(DraftProposal { token: cids[chosen], q_dist: Some(q_dist), conf: probs[chosen] * inv_sum });
            } else {
                let max_s = scores[best];
                let sum: f32 = scores.iter().filter(|x| x.is_finite()).map(|&x| (x - max_s).exp()).sum();
                pred = cids[best] as usize;
                out.push(DraftProposal { token: cids[best], q_dist: None, conf: if sum > 0.0 { 1.0 / sum } else { 0.0 } });
            }
        }
        out
    }
}

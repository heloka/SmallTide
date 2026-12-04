//! Complete 45-layer GLM-5.3-Flash inference engine with 3-tier EXL3 4bpw TideLM paging
//! (`VRAM -> RAM -> NVMe`), Layer 45 MTP speculative decoding with exact KDA/DSA rollback,
//! 327K+ KPool-4 DSA/MLA KV cache, and O(1) KDA recurrent state.

use crate::config::Glm5Config;
use crate::dflash2::{DFlash2BatchReq, Glm5DFlash2Drafter, DFLASH_BLOCK};
use crate::forward::{
    forward_dense_mlp, forward_dsa_attn_paged_multi, forward_kda_attn, forward_kda_attn_multi,
    forward_router,
};
use crate::kv_pager::{Glm5KvPool, Glm5KvSnapshot};
use crate::mtp::{Glm5MtpDrafter, Glm5RollbackCommit, Glm5SpecRollback, Glm5SpecStats};
use crate::pager::{Glm5BulkRebalanceReport, Glm5ExpertDatabase, Glm5PagerStats, Glm5TidePager, Glm5TidePagerConfig};
use crate::state::{Glm5DsaTailState, Glm5KdaLayerState, Glm5KvFormat, Glm5Scratch};
use crate::weights::{
    DensePrecision, Glm5AttnWeights, Glm5MlpWeights, Glm5ModelWeights, ShardedSafetensorsLoader,
};
use smalltide_backend_cuda::{CudaBackend, Glm5DsaPagedSlice, Glm5KdaMultiSlice};
use smalltide_core::{ComputeBackend, DeviceBuf, PinnedBuf, QueueKind, Result, SmallTideError, Stream};
use smalltide_io::quant::bf16_to_f32;
use smalltide_io::stide_pack::StidePackReader;
use std::path::{Path, PathBuf};

const MAX_VERIFY_ROWS: usize = 8;
pub const MAX_BATCH_VERIFY_ROWS: usize = 64;
pub const MAX_CONCURRENT_LANES: usize = 8;

/// Per-lane request for batched multi-lane speculative decoding (`spec_decode_step_batch`).
#[derive(Clone, Copy)]
pub struct Glm5BatchSpecReq {
    pub lane: usize,
    pub first_tok: u32,
    pub draft_k: usize,
    pub temp: f32,
    pub top_p: f32,
}

/// Per-lane request for batched multi-lane non-speculative decoding (`decode_batch`).
#[derive(Clone, Copy)]
pub struct Glm5BatchDecodeReq {
    pub lane: usize,
    pub tok: u32,
    pub temp: f32,
    pub top_p: f32,
}

#[derive(Clone, Copy)]
struct Glm5BatchSlice {
    lane: usize,
    row_off: usize,
    width: usize,
    pos_start: usize,
}

pub struct Glm5EngineConfig {
    pub dense_precision: DensePrecision,
    pub kv_format: Glm5KvFormat,
    pub max_ctx: usize,
    /// Total tokens across the shared unified paged KV pool (`0` -> defaults to `max_ctx`).
    pub kv_tokens: usize,
    /// Number of concurrent GPU sequence lanes (`1..=8`; `1` for CLI `run`, `4..=8` for `serve`).
    pub lanes: usize,
    pub prefill_chunk: usize,
    /// Optional explicit path for `experts.stide`.
    pub stide_path: Option<PathBuf>,
    /// Optional explicit path for Layer 45 `mtp_experts.stide` (defaults to `<model_dir>/mtp_experts.stide`).
    pub mtp_stide_path: Option<PathBuf>,
    /// Enable native Layer 45 MTP speculative decoding when `mtp_experts.stide` is available (default `true`).
    pub spec_enabled: bool,
    /// Draft tokens per speculative verify step (`1..=7`, default `3`).
    pub spec_draft_k: usize,
    /// Which drafter speculative decoding uses.
    pub drafter: Glm5DrafterChoice,
    /// Directory of the DFlash 2 drafter (`config.json` + `model.safetensors`). Unset: looked up
    /// as `<model_dir>/dflash2` and `<model_dir>/../GLM-5.3-Flash-DFlash2`.
    pub dflash2_dir: Option<PathBuf>,
    /// DFlash 2: a block is cut before the first draft whose path confidence (the product of the
    /// selector's probabilities up to it) falls below this. `0` verifies every drafted token.
    pub spec_min_conf: f32,
    pub pager: Glm5TidePagerConfig,
}

/// Drafter of the speculative decode step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Glm5DrafterChoice {
    /// DFlash 2 when its checkpoint is found, the Layer 45 MTP head otherwise.
    Auto,
    Mtp,
    DFlash2,
}

impl Default for Glm5EngineConfig {
    fn default() -> Self {
        Self {
            dense_precision: DensePrecision::Fp8,
            kv_format: Glm5KvFormat::Fp8,
            max_ctx: 327_680,
            kv_tokens: 0,
            lanes: 1,
            prefill_chunk: 512,
            stide_path: None,
            mtp_stide_path: None,
            spec_enabled: true,
            spec_draft_k: 3,
            drafter: Glm5DrafterChoice::Auto,
            dflash2_dir: None,
            spec_min_conf: 0.0,
            pager: Glm5TidePagerConfig::default(),
        }
    }
}

/// Fast argmax over FP32 logits.
pub fn argmax_logits(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

/// Computes sparse normalized top-p probability distribution over `logits` at `temp > 0`.
/// Returns `(token_id, prob)` sorted descending by `prob` (typically 1..32 entries instead of
/// allocating and scanning a 154,880-element dense vector!).
fn top_p_sparse(logits: &[f32], temp: f32, top_p: f32) -> Vec<(u32, f32)> {
    let inv_t = 1.0 / temp.max(1e-5);
    let mut max_v = f32::NEG_INFINITY;
    for &x in logits {
        if x > max_v {
            max_v = x;
        }
    }
    let thresh = max_v - 20.0 * temp.max(1e-5);
    let mut cands: Vec<(u32, f32)> = Vec::with_capacity(64);
    let mut total = 0.0f32;
    for (i, &x) in logits.iter().enumerate() {
        if x >= thresh {
            let p = ((x - max_v) * inv_t).exp();
            total += p;
            cands.push((i as u32, p));
        }
    }
    if cands.is_empty() || total <= 0.0 {
        return vec![(argmax_logits(logits), 1.0)];
    }
    cands.sort_by(|a, b| b.1.total_cmp(&a.1));
    let cutoff = top_p.clamp(0.01, 1.0) * total;
    let mut cum = 0.0f32;
    let mut keep = cands.len();
    for (idx, &(_, p)) in cands.iter().enumerate() {
        cum += p;
        if cum >= cutoff {
            keep = idx + 1;
            break;
        }
    }
    cands.truncate(keep);
    let kept_sum: f32 = cands.iter().map(|x| x.1).sum();
    if kept_sum > 0.0 {
        let inv_kept = 1.0 / kept_sum;
        for (_, p) in &mut cands {
            *p *= inv_kept;
        }
    }
    cands
}

#[inline]
fn sparse_prob(dist: &[(u32, f32)], tok: u32) -> f32 {
    for &(id, p) in dist {
        if id == tok {
            return p;
        }
    }
    0.0
}

fn sample_from_sparse(dist: &[(u32, f32)], rng_next_f32: &mut dyn FnMut() -> f32) -> u32 {
    if dist.is_empty() {
        return 0;
    }
    let r = rng_next_f32().clamp(0.0, 0.999_999_9);
    let mut acc = 0.0f32;
    for &(id, p) in dist {
        acc += p;
        if acc >= r {
            return id;
        }
    }
    dist[dist.len() - 1].0
}

/// Samples a token from `logits` (greedy if `temp <= 1e-5`, otherwise temperature + top-p).
pub fn sample_from_logits(
    logits: &[f32],
    temp: f32,
    top_p: f32,
    rng_next_f32: &mut dyn FnMut() -> f32,
) -> u32 {
    if temp <= 1e-5 {
        return argmax_logits(logits);
    }
    let probs = top_p_sparse(logits, temp, top_p);
    sample_from_sparse(&probs, rng_next_f32)
}

/// What a verify pass yields per row: the greedy token (found on the GPU), and the full logits
/// only when the caller samples.
struct VerifyOut {
    argmax: Vec<u32>,
    logits: Vec<Vec<f32>>,
}

/// Verifies drafted tokens against the target's logits (`verify.logits[j]` predicts the token
/// after verify row `j`): exact match when greedy, otherwise lossless rejection sampling against
/// the draft distributions. Returns `(accepted drafts, the token that follows them)`.
fn accept_drafts(
    draft_toks: &[u32],
    draft_probs: &[Vec<(u32, f32)>],
    verify: &VerifyOut,
    temp: f32,
    top_p: f32,
    rng_next_f32: &mut dyn FnMut() -> f32,
) -> (usize, u32) {
    let k = draft_toks.len();
    let greedy = temp <= 1e-5;
    let verify_logits = &verify.logits;
    let mut n_draft_acc = 0usize;
    let mut final_tok = 0u32;
    if greedy {
        while n_draft_acc < k && draft_toks[n_draft_acc] == verify.argmax[n_draft_acc] {
            n_draft_acc += 1;
        }
        final_tok = verify.argmax[n_draft_acc];
    } else {
        let mut rejected = false;
        for j in 0..k {
            let p = top_p_sparse(&verify_logits[j], temp, top_p);
            let q = &draft_probs[j];
            let x = draft_toks[j];
            let px = sparse_prob(&p, x);
            let qx = sparse_prob(q, x);
            if px >= qx || rng_next_f32() * qx < px {
                n_draft_acc += 1;
            } else {
                // Sample corrected token from sparse residual `normalize(max(0, p - q))`
                let mut res_sum = 0.0f32;
                let mut res: Vec<(u32, f32)> = Vec::with_capacity(p.len());
                for &(id, pv) in &p {
                    let d = (pv - sparse_prob(q, id)).max(0.0);
                    if d > 0.0 {
                        res.push((id, d));
                        res_sum += d;
                    }
                }
                if res_sum > 1e-9 {
                    let inv = 1.0 / res_sum;
                    for (_, r) in &mut res {
                        *r *= inv;
                    }
                    final_tok = sample_from_sparse(&res, rng_next_f32);
                } else {
                    final_tok = sample_from_sparse(&p, rng_next_f32);
                }
                rejected = true;
                break;
            }
        }
        if !rejected {
            let p_bonus = top_p_sparse(&verify_logits[k], temp, top_p);
            final_tok = sample_from_sparse(&p_bonus, rng_next_f32);
        }
    }
    (n_draft_acc, final_tok)
}

/// Lightweight host-RAM state checkpoint (`~73 MiB` RAM, `0` VRAM) capturing all 34 KDA
/// recurrent/conv states, 11 DSA KPool-4 tails, MTP tail, and `d_last_h` at prefix position `pos`.
/// Because DSA KV caches (`kv_cache[0..pos]`, `pool_keys_f16[0..pos/4]`) are append-only in VRAM,
/// any checkpoint with `cp.pos <= lcp(new_prompt, cached_tokens)` restores bit-exactly in ~3 ms!
#[derive(Clone)]
pub struct Glm5PrefixCheckpoint {
    pub tokens: Vec<u32>,
    pub pos: usize,
    pub mtp_pos: usize,
    kda_rec: Vec<Option<Vec<u8>>>,
    kda_conv: Vec<Option<Vec<u8>>>,
    dsa_tails: Vec<Option<Vec<u8>>>,
    mtp_tail: Option<Vec<u8>>,
    last_h: Option<Vec<u8>>,
    /// DFlash 2 context rings at `pos` and the first position they are valid from.
    dflash_ring: Option<(Vec<u8>, usize)>,
    /// Next-token logits at `pos`, when the caller has them: a prompt that ends exactly here
    /// can then resume without re-processing a token. Set by the caller after `capture_checkpoint`.
    pub logits: Option<Vec<f32>>,
}

impl Glm5PrefixCheckpoint {
    /// Host RAM this checkpoint holds.
    pub fn host_bytes(&self) -> usize {
        let opt = |v: &Option<Vec<u8>>| v.as_ref().map_or(0, |x| x.len());
        self.tokens.len() * 4
            + self.kda_rec.iter().map(opt).sum::<usize>()
            + self.kda_conv.iter().map(opt).sum::<usize>()
            + self.dsa_tails.iter().map(opt).sum::<usize>()
            + opt(&self.mtp_tail)
            + opt(&self.last_h)
            + self.dflash_ring.as_ref().map_or(0, |r| r.0.len())
            + self.logits.as_ref().map_or(0, |l| l.len() * 4)
    }
}

pub struct Glm5Engine {
    pub cfg: Glm5Config,
    pub backend: CudaBackend,
    pub stream: Stream,
    pub weights: Glm5ModelWeights,
    pub pager: Glm5TidePager,
    /// Unified paged latent KV + KPool-4 pool shared across all 11 DSA layers and all lanes.
    pub kv_pool: Glm5KvPool,
    /// Per-lane KDA recurrent/conv state `[lane][layer]`.
    pub lane_kda: Vec<Vec<Option<Glm5KdaLayerState>>>,
    /// Per-lane DSA KPool-4 tail state `[lane][layer]`.
    pub lane_dsa: Vec<Vec<Option<Glm5DsaTailState>>>,
    /// Per-lane sequence position `[lane]`.
    pub lane_pos: Vec<usize>,
    /// Global layer index -> `0..11` DSA layer index inside `kv_pool`.
    dsa_layer_map: Vec<Option<usize>>,
    pub n_lanes: usize,
    pub sc: Glm5Scratch,
    pub d_embed_in: DeviceBuf,
    pub d_logits: DeviceBuf,
    pub pinned_embed: PinnedBuf,
    pub pinned_logits: PinnedBuf,
    // Optional Layer 45 MTP speculative drafter + exact KDA/DSA rollback state
    pub mtp: Option<Glm5MtpDrafter>,
    /// DFlash 2 block drafter (replaces the MTP head when loaded).
    pub dflash: Option<Glm5DFlash2Drafter>,
    dflash_stats: Glm5SpecStats,
    pub spec_rollback: Option<Glm5SpecRollback>,
    pub spec_draft_k: usize,
    pub spec_min_conf: f32,
    verify_cap_rows: usize,
    d_last_h: Option<DeviceBuf>,
    d_mtp_prev_hs: Option<DeviceBuf>,
    d_mtp_cur_h: Option<DeviceBuf>,
    d_verify_h: Option<DeviceBuf>,
    d_verify_logits: Option<DeviceBuf>,
    pinned_verify_logits: Option<PinnedBuf>,
    /// Greedy verify: `[top-16 values | top-16 ids]` per row and the scan's partials.
    d_verify_top: Option<DeviceBuf>,
    d_verify_top_part: Option<DeviceBuf>,
    pinned_mtp_embed: Option<PinnedBuf>,
    /// Lane 0 position cursor (mirrors `lane_pos[0]` for single-lane CLI/tests).
    pub pos: usize,
    pub max_ctx: usize,
    pub prefill_chunk: usize,
}

impl Glm5Engine {
    /// Loads full 45-layer GLM-5.3-Flash from `model_dir` (expects `config.json`,
    /// `model.safetensors.index.json`, safetensors shards, and `experts.stide` — auto-builds
    /// `experts.stide` if not yet present!).
    pub fn load(model_dir: &Path, device_id: usize, ecfg: Glm5EngineConfig) -> Result<Self> {
        let cfg = Glm5Config::from_model_dir(model_dir)?;
        let n_lanes = ecfg.lanes.clamp(1, MAX_CONCURRENT_LANES);
        let verify_cap_rows = if n_lanes > 1 { MAX_BATCH_VERIFY_ROWS } else { MAX_VERIFY_ROWS };
        let spec_min_conf = ecfg.spec_min_conf;
        let backend = CudaBackend::new(device_id as i32)?;
        backend.set_small_rows_split_warps(8);
        let stream = backend.create_stream(QueueKind::Compute)?;

        // Ensure 4 KiB-aligned `experts.stide` exists
        let stide_path = ecfg
            .stide_path
            .unwrap_or_else(|| model_dir.join("experts.stide"));
        if !stide_path.exists() {
            let moe_layers: Vec<usize> = (0..cfg.num_hidden_layers)
                .filter(|&l| cfg.is_moe_layer(l))
                .collect();
            eprintln!(
                "[glm5] Building 4 KiB-aligned EXL3 4bpw experts.stide ({} layers x {} experts)...",
                moe_layers.len(),
                cfg.n_routed_experts
            );
            StidePackReader::build_glm5_exl3_from_dir(
                model_dir,
                &stide_path,
                "model.language_model.layers",
                &moe_layers,
                cfg.n_routed_experts,
                cfg.hidden_size,
                cfg.moe_intermediate_size,
            )?;
        }
        let stide = StidePackReader::open(&stide_path)?;

        let mut loader = ShardedSafetensorsLoader::open(model_dir)?;
        let weights = loader.load_full_model(&backend, &cfg, ecfg.dense_precision, stream)?;

        let mut dsa_layer_map = vec![None; cfg.num_hidden_layers];
        let mut dsa_count = 0usize;
        for l in 0..cfg.num_hidden_layers {
            if cfg.is_dsa_layer(l) {
                dsa_layer_map[l] = Some(dsa_count);
                dsa_count += 1;
            }
        }

        let total_kv_tokens = if ecfg.kv_tokens > 0 { ecfg.kv_tokens } else { ecfg.max_ctx };
        let kv_pool = Glm5KvPool::alloc(
            &backend,
            &cfg,
            n_lanes,
            ecfg.max_ctx,
            total_kv_tokens,
            ecfg.kv_format,
            stream,
        )?;
        eprintln!(
            "[glm5-kv] Unified paged KV pool ready: {} pages ({} tok capacity across {} lanes, max_ctx={}, {:.2} GiB VRAM)",
            kv_pool.n_pages,
            kv_pool.total_token_capacity(),
            n_lanes,
            ecfg.max_ctx,
            kv_pool.vram_bytes as f64 / (1u64 << 30) as f64,
        );

        let mut lane_kda = Vec::with_capacity(n_lanes);
        let mut lane_dsa = Vec::with_capacity(n_lanes);
        for _ in 0..n_lanes {
            let mut kda_states = Vec::with_capacity(cfg.num_hidden_layers);
            let mut dsa_tails = Vec::with_capacity(cfg.num_hidden_layers);
            for l in 0..cfg.num_hidden_layers {
                if cfg.is_dsa_layer(l) {
                    kda_states.push(None);
                    dsa_tails.push(Some(Glm5DsaTailState::alloc(&backend, &cfg, stream)?));
                } else {
                    kda_states.push(Some(Glm5KdaLayerState::alloc(&backend, &cfg, stream)?));
                    dsa_tails.push(None);
                }
            }
            lane_kda.push(kda_states);
            lane_dsa.push(dsa_tails);
        }

        let max_rows = ecfg.prefill_chunk.max(verify_cap_rows);
        let sc = Glm5Scratch::alloc(&backend, &cfg, max_rows, ecfg.max_ctx)?;
        let d_embed_in = backend.alloc_device(max_rows * cfg.hidden_size * 4)?;
        let d_logits = backend.alloc_device(cfg.vocab_size * 4)?;
        let pinned_embed = backend.alloc_pinned(max_rows * cfg.hidden_size * 4)?;
        let pinned_logits = backend.alloc_pinned(cfg.vocab_size * 4)?;

        let mtp_stide_path = ecfg
            .mtp_stide_path
            .unwrap_or_else(|| model_dir.join("mtp_experts.stide"));
        let dflash_dir = ecfg.dflash2_dir.clone().or_else(|| {
            let mut cands = vec![model_dir.join("dflash2")];
            if let Some(parent) = model_dir.parent() {
                cands.push(parent.join("GLM-5.3-Flash-DFlash2"));
            }
            cands.into_iter().find(|d| d.join("model.safetensors").exists() && d.join("config.json").exists())
        });
        let dflash = if ecfg.spec_enabled && ecfg.drafter != Glm5DrafterChoice::Mtp {
            match dflash_dir {
                Some(dir) => Some(Glm5DFlash2Drafter::load(
                    &backend,
                    &cfg,
                    &dir,
                    &weights.embed_tokens_bf16,
                    ecfg.dense_precision,
                    max_rows,
                    n_lanes,
                    stream,
                )?),
                None if ecfg.drafter == Glm5DrafterChoice::DFlash2 => {
                    return Err(SmallTideError::InvalidModel(
                        "the DFlash 2 drafter was requested but its model.safetensors + config.json were not found (set SMALLTIDE_DFLASH2_DIR)".into(),
                    ));
                }
                None => None,
            }
        } else {
            None
        };

        let mtp = if ecfg.spec_enabled && dflash.is_none() {
            Glm5MtpDrafter::load(
                &backend,
                &cfg,
                &mut loader,
                &mtp_stide_path,
                ecfg.dense_precision,
                ecfg.kv_format,
                ecfg.max_ctx,
                max_rows,
                stream,
            )?
        } else {
            None
        };

        // Verify/batch state (needed for speculative decode OR multi-lane batched decode).
        let need_verify_bufs = mtp.is_some() || dflash.is_some() || n_lanes > 1;
        let spec_rollback = if mtp.is_some() || dflash.is_some() {
            Some(Glm5SpecRollback::alloc_lanes(&backend, &cfg, verify_cap_rows, n_lanes)?)
        } else {
            None
        };
        let (d_verify_logits, pinned_verify_logits, d_verify_top, d_verify_top_part) = if need_verify_bufs {
            let part = verify_cap_rows * cfg.vocab_size.div_ceil(4096).max(1) * 16 * 4;
            (
                Some(backend.alloc_device(verify_cap_rows * cfg.vocab_size * 4)?),
                Some(backend.alloc_pinned(verify_cap_rows * cfg.vocab_size * 4)?),
                Some(backend.alloc_device(2 * verify_cap_rows * 16 * 4)?),
                Some(backend.alloc_device(2 * part)?),
            )
        } else {
            (None, None, None, None)
        };
        let (d_last_h, d_mtp_prev_hs, d_mtp_cur_h, d_verify_h, pinned_mtp_embed) = if mtp.is_some() {
            let h = cfg.hidden_size;
            (
                Some(backend.alloc_device(h * 4)?),
                Some(backend.alloc_device(max_rows * h * 4)?),
                Some(backend.alloc_device(h * 4)?),
                Some(backend.alloc_device(MAX_VERIFY_ROWS * h * 4)?),
                Some(backend.alloc_pinned(MAX_VERIFY_ROWS * h * 4)?),
            )
        } else {
            (None, None, None, None, None)
        };

        let priors_path = model_dir.join("tide_priors.json");
        let mut pager = Glm5TidePager::new(&backend, &cfg, Some(stide), ecfg.pager, stream)?;
        pager.prewarm_from_stide(&backend, Some(&priors_path), stream)?;
        let spec_draft_k = ecfg.spec_draft_k.clamp(1, MAX_VERIFY_ROWS - 1);
        eprintln!(
            "[glm5] Ready! VRAM slots={}/{} ({:.1}%), RAM slots={} ({:.1}%), lanes={}, max_ctx={}, spec={}",
            pager.vram_slots,
            pager.num_moe_layers * pager.n_routed_experts,
            100.0 * pager.vram_slots as f64 / (pager.num_moe_layers * pager.n_routed_experts) as f64,
            pager.ram_slots,
            100.0 * pager.ram_slots as f64 / (pager.num_moe_layers * pager.n_routed_experts) as f64,
            n_lanes,
            ecfg.max_ctx,
            if dflash.is_some() {
                format!("DFlash2 (K={spec_draft_k})")
            } else if mtp.is_some() {
                format!("MTP (K={spec_draft_k})")
            } else {
                "OFF".to_string()
            },
        );

        Ok(Self {
            cfg,
            backend,
            stream,
            weights,
            pager,
            kv_pool,
            lane_kda,
            lane_dsa,
            lane_pos: vec![0; n_lanes],
            dsa_layer_map,
            n_lanes,
            sc,
            d_embed_in,
            d_logits,
            pinned_embed,
            pinned_logits,
            mtp,
            dflash,
            dflash_stats: Glm5SpecStats::default(),
            spec_rollback,
            spec_draft_k,
            spec_min_conf,
            verify_cap_rows,
            d_last_h,
            d_mtp_prev_hs,
            d_mtp_cur_h,
            d_verify_h,
            d_verify_logits,
            pinned_verify_logits,
            d_verify_top,
            d_verify_top_part,
            pinned_mtp_embed,
            pos: 0,
            max_ctx: ecfg.max_ctx,
            prefill_chunk: max_rows,
        })
    }

    pub fn num_lanes(&self) -> usize {
        self.n_lanes
    }

    pub fn lane_pos(&self, lane: usize) -> usize {
        self.lane_pos[lane]
    }

    pub fn set_lane_pinned(&mut self, lane: usize, pinned: bool) {
        self.kv_pool.set_lane_pinned(lane, pinned);
    }

    pub fn take_lost_lanes(&mut self) -> Vec<usize> {
        let lost = self.kv_pool.take_lost_lanes();
        for &l in &lost {
            self.lane_pos[l] = 0;
            if l == 0 {
                self.pos = 0;
            }
            if let Some(ref mut df) = self.dflash {
                df.reset_lane(l);
            }
        }
        lost
    }

    pub fn kv_reserve_lane(&mut self, lane: usize, pos_end: usize) -> Result<bool> {
        self.kv_pool.ensure_lane_len(&self.backend, lane, pos_end, self.stream)
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some() && self.spec_rollback.is_some()
    }

    pub fn has_dflash2(&self) -> bool {
        self.dflash.is_some() && self.spec_rollback.is_some()
    }

    /// True when a drafter is loaded and `spec_decode_step` speculates.
    pub fn has_spec(&self) -> bool {
        self.spec_rollback.is_some() && (self.mtp.is_some() || self.dflash.is_some())
    }

    /// Name of the loaded drafter.
    pub fn drafter_name(&self) -> &'static str {
        if self.dflash.is_some() {
            "DFlash2"
        } else if self.mtp.is_some() {
            "MTP"
        } else {
            "none"
        }
    }

    pub fn spec_stats(&self) -> Option<Glm5SpecStats> {
        if self.dflash.is_some() {
            return Some(self.dflash_stats);
        }
        self.mtp.as_ref().map(|m| m.stats)
    }

    pub fn reset_spec_stats(&mut self) {
        self.dflash_stats = Glm5SpecStats::default();
        if let Some(ref mut m) = self.mtp {
            m.reset_stats();
        }
    }

    /// Resets KV pages, KDA recurrent/conv states, DSA tails, drafter ring, and cursor for `lane`.
    pub fn reset_lane(&mut self, lane: usize) -> Result<()> {
        for s in self.lane_kda[lane].iter().flatten() {
            s.reset(&self.backend, self.stream)?;
        }
        for s in self.lane_dsa[lane].iter().flatten() {
            s.reset(&self.backend, &self.cfg, self.stream)?;
        }
        self.kv_pool.release_lane_from(lane, 0);
        if lane == 0 {
            if let Some(ref mut mtp) = self.mtp {
                mtp.reset(&self.backend, &self.cfg, self.stream)?;
            }
        }
        if let Some(ref mut df) = self.dflash {
            df.reset_lane(lane);
        }
        self.backend.sync_stream(self.stream)?;
        self.lane_pos[lane] = 0;
        if lane == 0 {
            self.pos = 0;
        }
        Ok(())
    }

    /// Resets lane 0 (single-lane CLI/tests).
    pub fn reset(&mut self) -> Result<()> {
        self.reset_lane(0)
    }

    pub fn pager_stats(&self) -> Glm5PagerStats {
        self.pager.stats
    }

    pub fn reset_pager_stats(&mut self) {
        self.pager.reset_stats();
    }

    pub fn save_priors(&self, model_dir: &Path) -> Result<()> {
        self.pager.save_priors(&model_dir.join("tide_priors.json"))
    }

    pub fn export_session_db(&self) -> Glm5ExpertDatabase {
        self.pager.export_session_db()
    }

    pub fn reset_session_db(&mut self) {
        self.pager.reset_session_db();
    }

    fn upload_embeddings_with(&self, pinned: PinnedBuf, tokens: &[u32]) -> Result<()> {
        let h = self.cfg.hidden_size;
        let rows = tokens.len();
        let mut host_f32 = Vec::with_capacity(rows * h);
        for &tok in tokens {
            let tid = tok as usize;
            if tid >= self.cfg.vocab_size {
                return Err(SmallTideError::InvalidModel(format!("token id {tid} >= vocab_size")));
            }
            let base = tid * h;
            for &b16 in &self.weights.embed_tokens_bf16[base..base + h] {
                host_f32.push(bf16_to_f32(b16));
            }
        }
        let bytes = unsafe {
            std::slice::from_raw_parts(host_f32.as_ptr() as *const u8, host_f32.len() * 4)
        };
        unsafe {
            self.backend.pinned_as_mut_slice(pinned)?[..bytes.len()].copy_from_slice(bytes);
        }
        self.backend
            .memcpy_h2d_async(self.d_embed_in, 0, pinned, 0, bytes.len(), self.stream)
    }

    fn upload_embeddings(&self, tokens: &[u32]) -> Result<()> {
        self.upload_embeddings_with(self.pinned_embed, tokens)
    }

    /// Runs a chunk of `1..=prefill_chunk` tokens on `lane` through all 45 layers.
    pub fn forward_chunk_lane_opts(&mut self, lane: usize, tokens: &[u32], compute_logits: bool) -> Result<Vec<f32>> {
        let rows = tokens.len();
        if rows == 0 || rows > self.prefill_chunk {
            return Err(SmallTideError::InvalidModel(format!(
                "invalid chunk size {rows} (max {})",
                self.prefill_chunk
            )));
        }
        let cur_pos = self.lane_pos[lane];
        if cur_pos + rows > self.max_ctx {
            return Err(SmallTideError::InvalidModel(format!(
                "context length {} exceeds max_ctx {}",
                cur_pos + rows,
                self.max_ctx
            )));
        }
        if !self.kv_pool.ensure_lane_len(&self.backend, lane, cur_pos + rows, self.stream)? {
            return Err(SmallTideError::InvalidModel(format!(
                "paged KV pool exhausted at pos {} on lane {lane}",
                cur_pos + rows
            )));
        }

        let had_prev_h = cur_pos > 0;
        let b = &self.backend;
        let cfg = &self.cfg;
        let stream = self.stream;

        self.upload_embeddings(tokens)?;
        let mut streams_cur = self.sc.streams;
        let mut streams_nxt = self.sc.streams_alt;
        let mut coeffs_cur = self.sc.mhc_coeffs;
        let mut coeffs_nxt = self.sc.mhc_coeffs_alt;
        b.glm5_mhc_expand_init_f32(streams_cur, self.d_embed_in, cfg.hidden_size, rows, stream)?;
        if cfg.num_hidden_layers > 0 {
            let l0 = &self.weights.layers[0];
            b.glm5_mhc_pre_rmsnorm_f32(
                self.sc.x_norm,
                self.sc.x_collapsed,
                coeffs_cur,
                streams_cur,
                l0.hc_attn.fn_bf16,
                l0.hc_attn.base_f32,
                l0.hc_attn.scale_f32,
                l0.input_layernorm_f32,
                cfg.hidden_size,
                rows,
                cfg.rms_norm_eps,
                cfg.hc_eps,
                cfg.hc_sinkhorn_iters,
                stream,
            )?;
        }

        for l in 0..cfg.num_hidden_layers {
            b.tag_auto_graph(stream, ((l as u64) << 8) | (rows as u64));
            let layer = &self.weights.layers[l];

            // 1. Attention (KDA or Paged DSA) -> fused mHC mix + FFN mHC pre-RMSNorm
            match &layer.attn {
                Glm5AttnWeights::Kda(w) => {
                    let st = self.lane_kda[lane][l].as_ref().unwrap();
                    forward_kda_attn(b, cfg, w, st, None, &self.sc, self.sc.block_out, self.sc.x_norm, rows, stream)?;
                }
                Glm5AttnWeights::Dsa(w) => {
                    let di = self.dsa_layer_map[l].unwrap();
                    let st = self.lane_dsa[lane][l].as_ref().unwrap();
                    let sl = [Glm5DsaPagedSlice {
                        row_off: 0,
                        width: rows,
                        pos_start: cur_pos,
                        page_table: self.kv_pool.lane_layer_table(lane, di),
                        tail_k: st.tail_k,
                        tail_g: st.tail_g,
                        tail_k_out: None,
                        tail_g_out: None,
                    }];
                    forward_dsa_attn_paged_multi(
                        b,
                        cfg,
                        w,
                        &self.kv_pool,
                        &sl,
                        &self.sc,
                        self.sc.block_out,
                        self.sc.x_norm,
                        rows,
                        None,
                        stream,
                    )?;
                }
            }

            // 2. Fused Attn mHC mix + FFN mHC pre -> post_attention_layernorm -> Dense or 3-Tier EXL3 MoE
            b.glm5_mhc_mix_pre_rmsnorm_f32(
                self.sc.x_norm,
                self.sc.x_collapsed,
                coeffs_nxt,
                streams_nxt,
                streams_cur,
                self.sc.block_out,
                coeffs_cur,
                layer.hc_ffn.fn_bf16,
                layer.hc_ffn.base_f32,
                layer.hc_ffn.scale_f32,
                layer.post_attention_layernorm_f32,
                cfg.hidden_size,
                rows,
                cfg.rms_norm_eps,
                cfg.hc_eps,
                cfg.hc_sinkhorn_iters,
                stream,
            )?;
            std::mem::swap(&mut streams_cur, &mut streams_nxt);
            std::mem::swap(&mut coeffs_cur, &mut coeffs_nxt);
            match &layer.mlp {
                Glm5MlpWeights::Dense(w) => {
                    forward_dense_mlp(b, cfg, w, &self.sc, self.sc.block_out, self.sc.x_norm, rows, stream)?;
                }
                Glm5MlpWeights::MoE { router, shared } => {
                    let ml = cfg.moe_layer_index(l).unwrap();
                    if rows == 1 {
                        self.pager.execute_moe_decode_1_with_router(
                            b,
                            cfg,
                            &self.sc,
                            ml,
                            router,
                            shared,
                            self.sc.block_out,
                            self.sc.x_norm,
                            stream,
                        )?;
                    } else {
                        forward_router(b, cfg, router, &self.sc, self.sc.x_norm, rows, stream)?;
                        self.pager.execute_moe_rows(
                            b,
                            cfg,
                            &self.sc,
                            ml,
                            Some(shared),
                            self.sc.block_out,
                            self.sc.x_norm,
                            rows,
                            stream,
                        )?;
                    }
                }
            }
            if l + 1 < cfg.num_hidden_layers {
                let next_layer = &self.weights.layers[l + 1];
                b.glm5_mhc_mix_pre_rmsnorm_f32(
                    self.sc.x_norm,
                    self.sc.x_collapsed,
                    coeffs_nxt,
                    streams_nxt,
                    streams_cur,
                    self.sc.block_out,
                    coeffs_cur,
                    next_layer.hc_attn.fn_bf16,
                    next_layer.hc_attn.base_f32,
                    next_layer.hc_attn.scale_f32,
                    next_layer.input_layernorm_f32,
                    cfg.hidden_size,
                    rows,
                    cfg.rms_norm_eps,
                    cfg.hc_eps,
                    cfg.hc_sinkhorn_iters,
                    stream,
                )?;
                std::mem::swap(&mut streams_cur, &mut streams_nxt);
                std::mem::swap(&mut coeffs_cur, &mut coeffs_nxt);
            } else {
                b.glm5_mhc_mix_f32(
                    streams_cur,
                    streams_cur,
                    self.sc.block_out,
                    coeffs_cur,
                    cfg.hidden_size,
                    rows,
                    stream,
                )?;
            }
            // DFlash 2 context feature: the mean of the mHC streams after a tapped layer.
            if let Some(df) = self.dflash.as_ref() {
                if let Some(t) = df.tap_index(l) {
                    b.glm5_mhc_head_mean_f32(df.tap_buf(t, rows), streams_cur, cfg.hidden_size, rows, stream)?;
                }
            }
        }

        if let Some(df) = self.dflash.as_mut() {
            df.ingest_lane(b, lane, 0, cur_pos, rows, stream)?;
        }
        self.lane_pos[lane] = cur_pos + rows;
        if lane == 0 {
            self.pos = self.lane_pos[0];
        }

        let h = cfg.hidden_size;
        let h_bytes = h * 4;
        let has_mtp = lane == 0 && self.mtp.is_some();

        if !compute_logits && !has_mtp {
            b.sync_stream(stream)?;
            return Ok(Vec::new());
        }

        b.glm5_mhc_head_mean_f32(self.sc.x_collapsed, streams_cur, h, rows, stream)?;

        if lane == 0 {
            if let (Some(mtp), Some(d_last_h), Some(d_prev_hs)) =
                (self.mtp.as_mut(), self.d_last_h, self.d_mtp_prev_hs)
            {
                let h_src = if mtp.pre_final_norm {
                    self.sc.x_collapsed
                } else {
                    b.rms_norm(
                        self.sc.x_norm,
                        self.sc.x_collapsed,
                        self.weights.final_norm_f32,
                        rows,
                        h,
                        cfg.rms_norm_eps,
                        stream,
                    )?;
                    self.sc.x_norm
                };

                if had_prev_h {
                    b.memcpy_d2d_async(d_prev_hs, 0, d_last_h, 0, h_bytes, stream)?;
                    if rows > 1 {
                        b.memcpy_d2d_async(d_prev_hs, h_bytes, h_src, 0, (rows - 1) * h_bytes, stream)?;
                    }
                    b.memcpy_d2d_async(d_last_h, 0, h_src, (rows - 1) * h_bytes, h_bytes, stream)?;
                    mtp.advance_batch(b, cfg, &self.sc, self.d_embed_in, d_prev_hs, rows, stream)?;
                } else {
                    if rows > 1 {
                        b.memcpy_d2d_async(d_prev_hs, 0, h_src, 0, (rows - 1) * h_bytes, stream)?;
                    }
                    b.memcpy_d2d_async(d_last_h, 0, h_src, (rows - 1) * h_bytes, h_bytes, stream)?;
                    if rows > 1 {
                        let embed_from_1 = DeviceBuf {
                            id: self.d_embed_in.id,
                            offset_bytes: self.d_embed_in.offset_bytes + h_bytes,
                            size_bytes: (rows - 1) * h_bytes,
                        };
                        mtp.advance_batch(b, cfg, &self.sc, embed_from_1, d_prev_hs, rows - 1, stream)?;
                    }
                }
            }
        }

        if !compute_logits {
            b.sync_stream(stream)?;
            return Ok(Vec::new());
        }

        let last_collapsed = DeviceBuf {
            id: self.sc.x_collapsed.id,
            offset_bytes: self.sc.x_collapsed.offset_bytes + (rows - 1) * h_bytes,
            size_bytes: h_bytes,
        };
        b.rms_norm(
            self.sc.x_norm,
            last_collapsed,
            self.weights.final_norm_f32,
            1,
            h,
            cfg.rms_norm_eps,
            stream,
        )?;
        self.weights.lm_head.apply(b, self.d_logits, self.sc.x_norm, 1, stream)?;
        let nbytes = cfg.vocab_size * 4;
        b.memcpy_d2h_async(self.pinned_logits, 0, self.d_logits, 0, nbytes, stream)?;
        b.sync_stream(stream)?;
        let mut out_logits = vec![0.0f32; cfg.vocab_size];
        unsafe {
            let src = b.pinned_as_mut_slice(self.pinned_logits)?;
            std::ptr::copy_nonoverlapping(src.as_ptr(), out_logits.as_mut_ptr() as *mut u8, nbytes);
        }
        Ok(out_logits)
    }

    pub fn forward_chunk_opts(&mut self, tokens: &[u32], compute_logits: bool) -> Result<Vec<f32>> {
        self.forward_chunk_lane_opts(0, tokens, compute_logits)
    }

    pub fn forward_chunk(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.forward_chunk_lane_opts(0, tokens, true)
    }

    pub fn prefill(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        self.prefill_lane_with_callback(0, prompt, |_, _, _, _| {})
    }

    pub fn prefill_with_callback<F>(&mut self, prompt: &[u32], on_chunk: F) -> Result<Vec<f32>>
    where
        F: FnMut(usize, usize, usize, f64),
    {
        self.prefill_lane_with_callback(0, prompt, on_chunk)
    }

    pub fn prefill_lane_with_callback<F>(&mut self, lane: usize, prompt: &[u32], mut on_chunk: F) -> Result<Vec<f32>>
    where
        F: FnMut(usize, usize, usize, f64),
    {
        if prompt.is_empty() {
            return Err(SmallTideError::InvalidModel("empty prompt".into()));
        }
        let chunks: Vec<&[u32]> = prompt.chunks(self.prefill_chunk).collect();
        let total_chunks = chunks.len();
        let last = total_chunks - 1;
        let mut logits = Vec::new();
        let mut done = 0usize;
        self.begin_prefill();
        for (idx, chunk) in chunks.into_iter().enumerate() {
            let t0 = std::time::Instant::now();
            match self.forward_chunk_lane_opts(lane, chunk, idx == last) {
                Ok(l) => logits = l,
                Err(e) => {
                    self.end_prefill();
                    return Err(e);
                }
            }
            done += chunk.len();
            on_chunk(idx, total_chunks, done, t0.elapsed().as_secs_f64());
        }
        self.end_prefill();
        Ok(logits)
    }

    /// Marks the start of one request's prefill: the pager's prefill disk-read limits (per-chunk
    /// budget and per-request hard limit) apply to every `forward_chunk_opts` call until
    /// `end_prefill`, single-row chunks included. A caller that feeds chunks itself brackets
    /// them with this pair; `prefill*` do it themselves.
    pub fn begin_prefill(&mut self) {
        self.pager.begin_prefill();
    }

    /// Marks the end of the prefill started by `begin_prefill`.
    pub fn end_prefill(&mut self) {
        self.pager.end_prefill();
    }

    /// Runs TideLM demand-driven bulk adaptive loading across memory tiers
    /// (Pinned RAM, Pageable RAM, and NVMe `.stide` -> Tier-0a VRAM & Tier-1a Pinned RAM;
    /// pass `nvme_only = true` for disk-only mid-decode bulk loading).
    #[allow(clippy::too_many_arguments)]
    pub fn rebalance_from_demand(
        &mut self,
        use_prefill_focus: bool,
        max_vram_swaps: usize,
        max_nvme_vram_swaps: usize,
        max_pinned_swaps: usize,
        min_demand_share: f32,
        nvme_only: bool,
    ) -> Result<Glm5BulkRebalanceReport> {
        self.pager.rebalance_from_demand(
            &self.backend,
            self.stream,
            use_prefill_focus,
            max_vram_swaps,
            max_nvme_vram_swaps,
            max_pinned_swaps,
            min_demand_share,
            nvme_only,
        )
    }

    /// NVMe reads of the current (or last) prefill as `(expert slabs, bytes)`.
    pub fn prefill_nvme_reads(&self) -> (usize, u64) {
        let slabs = self.pager.prefill_nvme_reads();
        (slabs, slabs as u64 * self.pager.slab_bytes() as u64)
    }

    /// The pager's per-request prefill hard limit as `(expert slabs, bytes)` (`None` = unlimited).
    pub fn prefill_nvme_hard_limit(&self) -> Option<(usize, u64)> {
        self.pager
            .prefill_nvme_hard_limit
            .map(|s| (s, s as u64 * self.pager.slab_bytes() as u64))
    }

    /// Captures a lightweight `~73 MiB` host-RAM checkpoint of `lane`'s 34 KDA states, 11 DSA
    /// KPool-4 tails, DFlash 2 ring (or MTP tail on lane 0) at `lane_pos[lane]`.
    pub fn capture_checkpoint_lane(&self, lane: usize, tokens: Vec<u32>) -> Result<Glm5PrefixCheckpoint> {
        let b = &self.backend;
        let cfg = &self.cfg;
        let stream = self.stream;
        b.sync_stream(stream)?;

        let qkv = cfg.linear_num_heads * cfg.linear_head_dim;
        let rec_bytes = cfg.linear_num_heads * cfg.linear_head_dim * cfg.linear_head_dim * 4;
        let conv_bytes = (cfg.linear_conv_kernel_size - 1) * qkv * 4;
        let tail_bytes = cfg.index_kpool * cfg.index_head_dim * 4;

        let mut kda_rec = Vec::with_capacity(cfg.num_hidden_layers);
        let mut kda_conv = Vec::with_capacity(cfg.num_hidden_layers);
        let mut dsa_tails = Vec::with_capacity(cfg.num_hidden_layers);

        for l in 0..cfg.num_hidden_layers {
            if let Some(st) = &self.lane_kda[lane][l] {
                let mut rec = vec![0u8; rec_bytes];
                b.memcpy_d2h_sync(&mut rec, st.recurrent_state, 0, stream)?;
                let mut conv = vec![0u8; conv_bytes * 3];
                b.memcpy_d2h_sync(&mut conv[0..conv_bytes], st.q_conv_state, 0, stream)?;
                b.memcpy_d2h_sync(&mut conv[conv_bytes..conv_bytes * 2], st.k_conv_state, 0, stream)?;
                b.memcpy_d2h_sync(&mut conv[conv_bytes * 2..conv_bytes * 3], st.v_conv_state, 0, stream)?;
                kda_rec.push(Some(rec));
                kda_conv.push(Some(conv));
                dsa_tails.push(None);
            } else if let Some(st) = &self.lane_dsa[lane][l] {
                let mut tail = vec![0u8; tail_bytes * 2];
                b.memcpy_d2h_sync(&mut tail[0..tail_bytes], st.tail_k, 0, stream)?;
                b.memcpy_d2h_sync(&mut tail[tail_bytes..tail_bytes * 2], st.tail_g, 0, stream)?;
                kda_rec.push(None);
                kda_conv.push(None);
                dsa_tails.push(Some(tail));
            } else {
                kda_rec.push(None);
                kda_conv.push(None);
                dsa_tails.push(None);
            }
        }

        let mtp_tail = if lane == 0 {
            if let Some(ref mtp) = self.mtp {
                let mut tail = vec![0u8; tail_bytes * 2];
                b.memcpy_d2h_sync(&mut tail[0..tail_bytes], mtp.dsa_state.tail_k, 0, stream)?;
                b.memcpy_d2h_sync(&mut tail[tail_bytes..tail_bytes * 2], mtp.dsa_state.tail_g, 0, stream)?;
                Some(tail)
            } else {
                None
            }
        } else {
            None
        };
        let last_h = if lane == 0 {
            if let Some(d_lh) = self.d_last_h {
                let mut lh = vec![0u8; cfg.hidden_size * 4];
                b.memcpy_d2h_sync(&mut lh, d_lh, 0, stream)?;
                Some(lh)
            } else {
                None
            }
        } else {
            None
        };
        let mtp_pos = if lane == 0 {
            self.mtp.as_ref().map(|m| m.pos).unwrap_or(0)
        } else {
            0
        };
        let dflash_ring = match &self.dflash {
            Some(df) => Some(df.capture_ring_lane(b, lane, stream)?),
            None => None,
        };

        Ok(Glm5PrefixCheckpoint {
            tokens,
            pos: self.lane_pos[lane],
            mtp_pos,
            kda_rec,
            kda_conv,
            dsa_tails,
            mtp_tail,
            last_h,
            dflash_ring,
            logits: None,
        })
    }

    pub fn capture_checkpoint(&self, tokens: Vec<u32>) -> Result<Glm5PrefixCheckpoint> {
        self.capture_checkpoint_lane(0, tokens)
    }

    /// Copies the paged device KV of positions `0..lane_pos[lane]` to host RAM.
    pub fn capture_kv_snapshot_lane(&self, lane: usize) -> Result<Glm5KvSnapshot> {
        self.backend.sync_stream(self.stream)?;
        self.kv_pool
            .capture_lane_snapshot(&self.backend, lane, self.lane_pos[lane], self.stream)
    }

    pub fn capture_kv_snapshot(&self) -> Result<Glm5KvSnapshot> {
        self.capture_kv_snapshot_lane(0)
    }

    /// Writes a `Glm5KvSnapshot` back into `lane`'s paged device KV.
    pub fn restore_kv_snapshot_lane(&mut self, lane: usize, snap: &Glm5KvSnapshot) -> Result<()> {
        self.backend.sync_stream(self.stream)?;
        self.kv_pool
            .restore_lane_snapshot(&self.backend, lane, snap, self.stream)
    }

    pub fn restore_kv_snapshot(&mut self, snap: &Glm5KvSnapshot) -> Result<()> {
        self.restore_kv_snapshot_lane(0, snap)
    }

    /// Restores a previously captured `Glm5PrefixCheckpoint` into `lane`.
    pub fn restore_checkpoint_lane(&mut self, lane: usize, cp: &Glm5PrefixCheckpoint) -> Result<()> {
        let b = &self.backend;
        let cfg = &self.cfg;
        let stream = self.stream;

        let qkv = cfg.linear_num_heads * cfg.linear_head_dim;
        let rec_bytes = cfg.linear_num_heads * cfg.linear_head_dim * cfg.linear_head_dim * 4;
        let conv_bytes = (cfg.linear_conv_kernel_size - 1) * qkv * 4;
        let tail_bytes = cfg.index_kpool * cfg.index_head_dim * 4;

        let stage_bytes = rec_bytes.max(conv_bytes * 3).max(tail_bytes * 2).max(cfg.hidden_size * 4);
        let p_stage = b.alloc_pinned(stage_bytes)?;

        for l in 0..cfg.num_hidden_layers {
            if let (Some(st), Some(rec), Some(conv)) =
                (&self.lane_kda[lane][l], &cp.kda_rec[l], &cp.kda_conv[l])
            {
                unsafe {
                    b.pinned_as_mut_slice(p_stage)?[..rec_bytes].copy_from_slice(rec);
                }
                b.memcpy_h2d_async(st.recurrent_state, 0, p_stage, 0, rec_bytes, stream)?;
                b.sync_stream(stream)?;
                unsafe {
                    b.pinned_as_mut_slice(p_stage)?[..conv_bytes * 3].copy_from_slice(conv);
                }
                b.memcpy_h2d_async(st.q_conv_state, 0, p_stage, 0, conv_bytes, stream)?;
                b.memcpy_h2d_async(st.k_conv_state, 0, p_stage, conv_bytes, conv_bytes, stream)?;
                b.memcpy_h2d_async(st.v_conv_state, 0, p_stage, conv_bytes * 2, conv_bytes, stream)?;
                b.sync_stream(stream)?;
            } else if let (Some(st), Some(tail)) = (&self.lane_dsa[lane][l], &cp.dsa_tails[l]) {
                unsafe {
                    b.pinned_as_mut_slice(p_stage)?[..tail_bytes * 2].copy_from_slice(tail);
                }
                b.memcpy_h2d_async(st.tail_k, 0, p_stage, 0, tail_bytes, stream)?;
                b.memcpy_h2d_async(st.tail_g, 0, p_stage, tail_bytes, tail_bytes, stream)?;
                b.sync_stream(stream)?;
            }
        }

        if lane == 0 {
            if let (Some(ref mut mtp), Some(ref tail)) = (&mut self.mtp, &cp.mtp_tail) {
                unsafe {
                    b.pinned_as_mut_slice(p_stage)?[..tail_bytes * 2].copy_from_slice(tail);
                }
                b.memcpy_h2d_async(mtp.dsa_state.tail_k, 0, p_stage, 0, tail_bytes, stream)?;
                b.memcpy_h2d_async(mtp.dsa_state.tail_g, 0, p_stage, tail_bytes, tail_bytes, stream)?;
                b.sync_stream(stream)?;
                mtp.pos = cp.mtp_pos;
            }
            if let (Some(d_lh), Some(ref lh)) = (self.d_last_h, &cp.last_h) {
                let n = cfg.hidden_size * 4;
                unsafe {
                    b.pinned_as_mut_slice(p_stage)?[..n].copy_from_slice(lh);
                }
                b.memcpy_h2d_async(d_lh, 0, p_stage, 0, n, stream)?;
                b.sync_stream(stream)?;
            }
        }

        b.free_pinned(p_stage)?;
        // Free any KV pages beyond `cp.pos` so abandoned suffix pages return to the shared pool!
        self.kv_pool.release_lane_from(lane, cp.pos);
        if let Some(df) = self.dflash.as_mut() {
            match &cp.dflash_ring {
                Some((bytes, from)) => df.restore_ring_lane(b, lane, bytes, *from, cp.pos, stream)?,
                None => df.truncate_lane(lane, cp.pos),
            }
        }
        self.lane_pos[lane] = cp.pos;
        if lane == 0 {
            self.pos = cp.pos;
        }
        Ok(())
    }

    pub fn restore_checkpoint(&mut self, cp: &Glm5PrefixCheckpoint) -> Result<()> {
        self.restore_checkpoint_lane(0, cp)
    }

    /// Prefills tokens on lane 0 without computing final logits (for fast calibration).
    pub fn prefill_no_logits(&mut self, prompt: &[u32]) -> Result<()> {
        if prompt.is_empty() {
            return Ok(());
        }
        self.begin_prefill();
        for chunk in prompt.chunks(self.prefill_chunk) {
            if let Err(e) = self.forward_chunk_lane_opts(0, chunk, false) {
                self.end_prefill();
                return Err(e);
            }
        }
        self.end_prefill();
        Ok(())
    }

    /// Single-token decode step on `lane`.
    pub fn decode_one_lane(&mut self, lane: usize, token: u32) -> Result<Vec<f32>> {
        self.forward_chunk_lane_opts(lane, &[token], true)
    }

    /// Single-token decode step on lane 0.
    pub fn decode_one(&mut self, token: u32) -> Result<Vec<f32>> {
        self.decode_one_lane(0, token)
    }

    /// Runs a single- or multi-lane batched forward pass (`2 <= tokens.len() <= verify_cap_rows`)
    /// through all 45 layers, sharing ALL dense projections, MoE expert slabs, Rescue Ring,
    /// MLA attention, and `lm_head` across all rows in `slices`!
    fn forward_verify_batch_multi(
        &mut self,
        tokens: &[u32],
        slices: &[Glm5BatchSlice],
        want_logits: bool,
        capture_for_rollback: bool,
    ) -> Result<VerifyOut> {
        let rows = tokens.len();
        assert!((2..=self.verify_cap_rows).contains(&rows));

        let b = &self.backend;
        let cfg = &self.cfg;
        let stream = self.stream;
        let rb = self.spec_rollback.as_ref();
        let d_verify_h = if slices.len() == 1 && slices[0].lane == 0 { self.d_verify_h } else { None };
        let d_verify_logits = self.d_verify_logits.unwrap();
        let pinned_verify_logits = self.pinned_verify_logits.unwrap();
        let pre_final_norm = self.mtp.as_ref().map(|m| m.pre_final_norm).unwrap_or(false);

        self.pager.begin_verify_step(b, cfg, rows, stream)?;
        let megagraph = self.pager.megagraph_step_active();
        self.upload_embeddings(tokens)?;
        if megagraph {
            b.tag_auto_graph(stream, 0x4D45_4741_0000_0000u64 | (rows as u64));
        }
        let mut streams_cur = self.sc.streams;
        let mut streams_nxt = self.sc.streams_alt;
        let mut coeffs_cur = self.sc.mhc_coeffs;
        let mut coeffs_nxt = self.sc.mhc_coeffs_alt;
        b.glm5_mhc_expand_init_f32(streams_cur, self.d_embed_in, cfg.hidden_size, rows, stream)?;
        if cfg.num_hidden_layers > 0 {
            let l0 = &self.weights.layers[0];
            b.glm5_mhc_pre_rmsnorm_f32(
                self.sc.x_norm,
                self.sc.x_collapsed,
                coeffs_cur,
                streams_cur,
                l0.hc_attn.fn_bf16,
                l0.hc_attn.base_f32,
                l0.hc_attn.scale_f32,
                l0.input_layernorm_f32,
                cfg.hidden_size,
                rows,
                cfg.rms_norm_eps,
                cfg.hc_eps,
                cfg.hc_sinkhorn_iters,
                stream,
            )?;
        }

        let mut kda_slices_buf: Vec<Glm5KdaMultiSlice> = Vec::with_capacity(slices.len());
        let mut dsa_slices_buf: Vec<Glm5DsaPagedSlice> = Vec::with_capacity(slices.len());

        for l in 0..cfg.num_hidden_layers {
            if !megagraph {
                b.tag_auto_graph(stream, ((l as u64) << 8) | (rows as u64));
            }
            let layer = &self.weights.layers[l];

            // 1. Attention (KDA or Paged DSA) -> fused mHC mix + FFN mHC pre-RMSNorm
            match &layer.attn {
                Glm5AttnWeights::Kda(w) => {
                    if slices.len() == 1 {
                        let sl = slices[0];
                        let st = self.lane_kda[sl.lane][l].as_ref().unwrap();
                        let out_st = if capture_for_rollback {
                            rb.and_then(|r| r.kda_out_lane(l, sl.lane))
                        } else {
                            None
                        };
                        forward_kda_attn(b, cfg, w, st, out_st, &self.sc, self.sc.block_out, self.sc.x_norm, rows, stream)?;
                    } else {
                        kda_slices_buf.clear();
                        for sl in slices {
                            let st = self.lane_kda[sl.lane][l].as_ref().unwrap();
                            let out_st = if capture_for_rollback {
                                rb.and_then(|r| r.kda_out_lane(l, sl.lane))
                            } else {
                                None
                            };
                            kda_slices_buf.push(Glm5KdaMultiSlice {
                                row_off: sl.row_off,
                                width: sl.width,
                                q_conv: st.q_conv_state,
                                k_conv: st.k_conv_state,
                                v_conv: st.v_conv_state,
                                recurrent: st.recurrent_state,
                                q_conv_out: out_st.map(|o| o.q_conv),
                                k_conv_out: out_st.map(|o| o.k_conv),
                                v_conv_out: out_st.map(|o| o.v_conv),
                                recurrent_out: out_st.map(|o| o.recurrent),
                            });
                        }
                        forward_kda_attn_multi(
                            b, cfg, w, &kda_slices_buf, &self.sc, self.sc.block_out, self.sc.x_norm, rows, stream,
                        )?;
                    }
                    if capture_for_rollback {
                        if let Some(r) = rb {
                            r.capture_kda(b, cfg, l, &self.sc, rows, stream)?;
                        }
                    }
                }
                Glm5AttnWeights::Dsa(w) => {
                    let di = self.dsa_layer_map[l].unwrap();
                    dsa_slices_buf.clear();
                    for sl in slices {
                        let st = self.lane_dsa[sl.lane][l].as_ref().unwrap();
                        let out_st = if capture_for_rollback {
                            rb.and_then(|r| r.dsa_out_lane(l, sl.lane))
                        } else {
                            None
                        };
                        dsa_slices_buf.push(Glm5DsaPagedSlice {
                            row_off: sl.row_off,
                            width: sl.width,
                            pos_start: sl.pos_start,
                            page_table: self.kv_pool.lane_layer_table(sl.lane, di),
                            tail_k: st.tail_k,
                            tail_g: st.tail_g,
                            tail_k_out: out_st.map(|o| o.tail_k),
                            tail_g_out: out_st.map(|o| o.tail_g),
                        });
                    }
                    forward_dsa_attn_paged_multi(
                        b,
                        cfg,
                        w,
                        &self.kv_pool,
                        &dsa_slices_buf,
                        &self.sc,
                        self.sc.block_out,
                        self.sc.x_norm,
                        rows,
                        None,
                        stream,
                    )?;
                    if capture_for_rollback {
                        if let Some(r) = rb {
                            r.capture_dsa(b, cfg, l, &self.sc, rows, stream)?;
                        }
                    }
                }
            }

            // 2. Fused Attn mHC mix + FFN mHC pre -> post_attention_layernorm -> Dense or Rescue-Gated Verify MoE
            b.glm5_mhc_mix_pre_rmsnorm_f32(
                self.sc.x_norm,
                self.sc.x_collapsed,
                coeffs_nxt,
                streams_nxt,
                streams_cur,
                self.sc.block_out,
                coeffs_cur,
                layer.hc_ffn.fn_bf16,
                layer.hc_ffn.base_f32,
                layer.hc_ffn.scale_f32,
                layer.post_attention_layernorm_f32,
                cfg.hidden_size,
                rows,
                cfg.rms_norm_eps,
                cfg.hc_eps,
                cfg.hc_sinkhorn_iters,
                stream,
            )?;
            std::mem::swap(&mut streams_cur, &mut streams_nxt);
            std::mem::swap(&mut coeffs_cur, &mut coeffs_nxt);
            match &layer.mlp {
                Glm5MlpWeights::Dense(w) => {
                    forward_dense_mlp(b, cfg, w, &self.sc, self.sc.block_out, self.sc.x_norm, rows, stream)?;
                }
                Glm5MlpWeights::MoE { router, shared } => {
                    let ml = cfg.moe_layer_index(l).unwrap();
                    self.pager.execute_moe_verify_batch_with_router(
                        b,
                        cfg,
                        &self.sc,
                        ml,
                        router,
                        shared,
                        self.sc.block_out,
                        self.sc.x_norm,
                        rows,
                        stream,
                    )?;
                }
            }
            if l + 1 < cfg.num_hidden_layers {
                let next_layer = &self.weights.layers[l + 1];
                b.glm5_mhc_mix_pre_rmsnorm_f32(
                    self.sc.x_norm,
                    self.sc.x_collapsed,
                    coeffs_nxt,
                    streams_nxt,
                    streams_cur,
                    self.sc.block_out,
                    coeffs_cur,
                    next_layer.hc_attn.fn_bf16,
                    next_layer.hc_attn.base_f32,
                    next_layer.hc_attn.scale_f32,
                    next_layer.input_layernorm_f32,
                    cfg.hidden_size,
                    rows,
                    cfg.rms_norm_eps,
                    cfg.hc_eps,
                    cfg.hc_sinkhorn_iters,
                    stream,
                )?;
                std::mem::swap(&mut streams_cur, &mut streams_nxt);
                std::mem::swap(&mut coeffs_cur, &mut coeffs_nxt);
            } else {
                b.glm5_mhc_mix_f32(
                    streams_cur,
                    streams_cur,
                    self.sc.block_out,
                    coeffs_cur,
                    cfg.hidden_size,
                    rows,
                    stream,
                )?;
            }
            // DFlash 2 context feature: the mean of the mHC streams after a tapped layer.
            if let Some(df) = self.dflash.as_ref() {
                if let Some(t) = df.tap_index(l) {
                    b.glm5_mhc_head_mean_f32(df.tap_buf(t, rows), streams_cur, cfg.hidden_size, rows, stream)?;
                }
            }
        }

        let h = cfg.hidden_size;
        let h_bytes = h * 4;
        b.glm5_mhc_head_mean_f32(self.sc.x_collapsed, streams_cur, h, rows, stream)?;
        b.rms_norm(
            self.sc.x_norm,
            self.sc.x_collapsed,
            self.weights.final_norm_f32,
            rows,
            h,
            cfg.rms_norm_eps,
            stream,
        )?;
        if let Some(d_verify_h) = d_verify_h {
            let h_src = if pre_final_norm { self.sc.x_collapsed } else { self.sc.x_norm };
            b.memcpy_d2d_async(d_verify_h, 0, h_src, 0, rows * h_bytes, stream)?;
        }

        self.weights.lm_head.apply(b, d_verify_logits, self.sc.x_norm, rows, stream)?;

        let cap = self.verify_cap_rows;
        let top = self.d_verify_top.unwrap();
        let part = self.d_verify_top_part.unwrap();
        let (top_val, top_idx) = (top.slice(0, cap * 64), top.slice(cap * 64, cap * 64));
        let part_bytes = part.size_bytes / 2;
        b.topk16_rows(
            top_val,
            top_idx,
            part.slice(0, part_bytes),
            part.slice(part_bytes, part_bytes),
            d_verify_logits,
            rows,
            cfg.vocab_size,
            stream,
        )?;
        let nbytes = rows * cfg.vocab_size * 4;
        if want_logits {
            b.memcpy_d2h_async(pinned_verify_logits, 0, d_verify_logits, 0, nbytes, stream)?;
        }
        let mut idx_raw = [0u8; MAX_BATCH_VERIFY_ROWS * 64];
        b.memcpy_d2h_sync(&mut idx_raw[..rows * 64], top_idx, 0, stream)?;
        self.pager.finish_megagraph_verify_step(b, cfg.num_experts_per_tok, rows)?;
        let argmax = (0..rows)
            .map(|r| u32::from_le_bytes(idx_raw[r * 64..r * 64 + 4].try_into().unwrap()))
            .collect();

        let mut logits = Vec::new();
        if want_logits {
            logits.reserve(rows);
            unsafe {
                let src = b.pinned_as_mut_slice(pinned_verify_logits)?;
                for r in 0..rows {
                    let mut v = vec![0.0f32; cfg.vocab_size];
                    let off = r * cfg.vocab_size * 4;
                    std::ptr::copy_nonoverlapping(src.as_ptr().add(off), v.as_mut_ptr() as *mut u8, cfg.vocab_size * 4);
                    logits.push(v);
                }
            }
        }
        Ok(VerifyOut { argmax, logits })
    }

    /// Batched non-speculative 1-token decode across `1..=8` active lanes in ONE 45-layer pass!
    pub fn decode_batch(
        &mut self,
        reqs: &[Glm5BatchDecodeReq],
        rngs: &mut [&mut dyn FnMut() -> f32],
    ) -> Result<Vec<u32>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        if reqs.len() == 1 {
            let r = reqs[0];
            let logits = self.decode_one_lane(r.lane, r.tok)?;
            return Ok(vec![sample_from_logits(&logits, r.temp, r.top_p, rngs[0])]);
        }
        let mut tokens = Vec::with_capacity(reqs.len());
        let mut slices = Vec::with_capacity(reqs.len());
        let mut any_sampled = false;
        for (i, r) in reqs.iter().enumerate() {
            let pos = self.lane_pos[r.lane];
            if !self.kv_pool.ensure_lane_len(&self.backend, r.lane, pos + 1, self.stream)? {
                return Err(SmallTideError::InvalidModel(format!(
                    "paged KV pool exhausted during decode_batch on lane {}",
                    r.lane
                )));
            }
            tokens.push(r.tok);
            slices.push(Glm5BatchSlice {
                lane: r.lane,
                row_off: i,
                width: 1,
                pos_start: pos,
            });
            if r.temp > 1e-5 {
                any_sampled = true;
            }
        }
        let out = self.forward_verify_batch_multi(&tokens, &slices, any_sampled, false)?;
        let mut next_toks = Vec::with_capacity(reqs.len());
        let mut ingest_items = Vec::with_capacity(reqs.len());
        for (i, r) in reqs.iter().enumerate() {
            let pos = slices[i].pos_start;
            self.lane_pos[r.lane] = pos + 1;
            if r.lane == 0 {
                self.pos = self.lane_pos[0];
            }
            ingest_items.push((r.lane, i, pos, 1));
            let tok = if r.temp <= 1e-5 {
                out.argmax[i]
            } else {
                sample_from_logits(&out.logits[i], r.temp, r.top_p, rngs[i])
            };
            next_toks.push(tok);
        }
        if let Some(df) = self.dflash.as_mut() {
            df.ingest_batch(&self.backend, &ingest_items, self.stream)?;
        }
        Ok(next_toks)
    }

    /// Executes ONE speculative decode step on lane 0 (single-lane CLI/tests).
    pub fn spec_decode_step(
        &mut self,
        first_tok: u32,
        draft_k: usize,
        temp: f32,
        top_p: f32,
        rng_next_f32: &mut dyn FnMut() -> f32,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        self.spec_decode_step_lane(0, first_tok, draft_k, temp, top_p, rng_next_f32)
    }

    /// Executes ONE speculative decode step on `lane`.
    pub fn spec_decode_step_lane(
        &mut self,
        lane: usize,
        first_tok: u32,
        draft_k: usize,
        temp: f32,
        top_p: f32,
        rng_next_f32: &mut dyn FnMut() -> f32,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        let k = draft_k.min(MAX_VERIFY_ROWS - 1);
        let cur_pos = self.lane_pos[lane];
        if !self.has_spec() || k == 0 || cur_pos + k + 2 > self.max_ctx || (self.dflash.is_none() && lane != 0) {
            let logits = self.decode_one_lane(lane, first_tok)?;
            let next_tok = sample_from_logits(&logits, temp, top_p, rng_next_f32);
            return Ok((vec![next_tok], vec![first_tok]));
        }
        if self.dflash.is_some() {
            return self.spec_decode_step_dflash_lane(lane, first_tok, k, temp, top_p, rng_next_f32);
        }

        // Layer 45 MTP path (lane 0 only)
        let h_bytes = self.cfg.hidden_size * 4;
        let d_last_h = self.d_last_h.unwrap();
        let d_mtp_cur_h = self.d_mtp_cur_h.unwrap();
        let d_mtp_prev_hs = self.d_mtp_prev_hs.unwrap();
        let d_verify_h = self.d_verify_h.unwrap();
        let pos_start = cur_pos;

        if !self.kv_pool.ensure_lane_len(&self.backend, 0, pos_start + k + 1, self.stream)? {
            let logits = self.decode_one_lane(0, first_tok)?;
            let next_tok = sample_from_logits(&logits, temp, top_p, rng_next_f32);
            return Ok((vec![next_tok], vec![first_tok]));
        }

        let t_draft = std::time::Instant::now();
        let mtp_pos_before = self.mtp.as_ref().unwrap().pos;
        self.mtp
            .as_ref()
            .unwrap()
            .snapshot_tail(&self.backend, &self.cfg, self.stream)?;
        self.backend
            .memcpy_d2d_async(d_mtp_cur_h, 0, d_last_h, 0, h_bytes, self.stream)?;

        let greedy = temp <= 1e-5;
        let mut draft_toks = Vec::with_capacity(k);
        let mut draft_probs: Vec<Vec<(u32, f32)>> = if greedy { Vec::new() } else { Vec::with_capacity(k) };
        let mut cur_tok = first_tok;

        for _ in 0..k {
            self.upload_embeddings(&[cur_tok])?;
            let d_h_out = self.mtp.as_mut().unwrap().step_one(
                &self.backend,
                &self.cfg,
                &self.sc,
                self.d_embed_in,
                d_mtp_cur_h,
                self.stream,
            )?;
            let d_logits = self.mtp.as_ref().unwrap().compute_logits_1(
                &self.backend,
                &self.cfg,
                &self.sc,
                &self.weights.lm_head,
                d_h_out,
                self.d_logits,
                self.pinned_logits,
                self.stream,
            )?;
            let next_d = if greedy {
                argmax_logits(&d_logits)
            } else {
                let q = top_p_sparse(&d_logits, temp, top_p);
                let tok = sample_from_sparse(&q, rng_next_f32);
                draft_probs.push(q);
                tok
            };
            draft_toks.push(next_d);
            cur_tok = next_d;
            self.backend
                .memcpy_d2d_async(d_mtp_cur_h, 0, d_h_out, 0, h_bytes, self.stream)?;
        }

        self.mtp.as_mut().unwrap().restore_tail(
            &self.backend,
            &self.cfg,
            mtp_pos_before,
            self.stream,
        )?;
        let draft_us = t_draft.elapsed().as_micros() as u64;

        let t_verify = std::time::Instant::now();
        let mut verify_toks = Vec::with_capacity(k + 1);
        verify_toks.push(first_tok);
        verify_toks.extend_from_slice(&draft_toks);
        let slices = [Glm5BatchSlice {
            lane: 0,
            row_off: 0,
            width: k + 1,
            pos_start,
        }];
        let verify_logits = self.forward_verify_batch_multi(&verify_toks, &slices, !greedy, true)?;
        let verify_us = t_verify.elapsed().as_micros() as u64;

        let (n_draft_acc, final_tok) =
            accept_drafts(&draft_toks, &draft_probs, &verify_logits, temp, top_p, rng_next_f32);

        let t_rb = std::time::Instant::now();
        let accepted_verify_rows = 1 + n_draft_acc;
        let commit = [Glm5RollbackCommit {
            lane: 0,
            row_off: 0,
            pos_start,
            accepted: accepted_verify_rows,
            width: k + 1,
        }];
        self.spec_rollback.as_mut().unwrap().commit_paged_batch(
            &self.backend,
            &self.cfg,
            &self.weights,
            &self.kv_pool,
            &mut self.lane_kda,
            &mut self.lane_dsa,
            &self.sc,
            &commit,
            self.stream,
        )?;
        self.lane_pos[0] = pos_start + accepted_verify_rows;
        self.pos = self.lane_pos[0];

        let committed = verify_toks[..accepted_verify_rows].to_vec();
        self.upload_embeddings_with(self.pinned_mtp_embed.unwrap(), &committed)?;
        self.backend
            .memcpy_d2d_async(d_mtp_prev_hs, 0, d_last_h, 0, h_bytes, self.stream)?;
        if n_draft_acc > 0 {
            self.backend.memcpy_d2d_async(
                d_mtp_prev_hs,
                h_bytes,
                d_verify_h,
                0,
                n_draft_acc * h_bytes,
                self.stream,
            )?;
        }
        self.mtp.as_mut().unwrap().advance_batch(
            &self.backend,
            &self.cfg,
            &self.sc,
            self.d_embed_in,
            d_mtp_prev_hs,
            accepted_verify_rows,
            self.stream,
        )?;
        self.backend.memcpy_d2d_async(
            d_last_h,
            0,
            d_verify_h,
            n_draft_acc * h_bytes,
            h_bytes,
            self.stream,
        )?;
        let rollback_us = t_rb.elapsed().as_micros() as u64;

        if let Some(ref mut mtp) = self.mtp {
            mtp.stats.record(k, n_draft_acc);
            mtp.stats.draft_us += draft_us;
            mtp.stats.verify_us += verify_us;
            mtp.stats.rollback_us += rollback_us;
        }

        let mut emitted = Vec::with_capacity(n_draft_acc + 1);
        emitted.extend_from_slice(&draft_toks[..n_draft_acc]);
        emitted.push(final_tok);
        Ok((emitted, committed))
    }

    fn spec_decode_step_dflash_lane(
        &mut self,
        lane: usize,
        first_tok: u32,
        k: usize,
        temp: f32,
        top_p: f32,
        rng_next_f32: &mut dyn FnMut() -> f32,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        let pos_start = self.lane_pos[lane];
        let greedy = temp <= 1e-5;
        let k = k.min(DFLASH_BLOCK - 1);

        let t_draft = std::time::Instant::now();
        let props = self.dflash.as_mut().unwrap().draft_lane(
            &self.backend,
            lane,
            &self.weights.embed_tokens_bf16,
            &self.weights.lm_head,
            first_tok,
            pos_start,
            k,
            if greedy { 0.0 } else { temp },
            rng_next_f32,
            self.stream,
        )?;
        let draft_us = t_draft.elapsed().as_micros() as u64;
        let mut k = props.len();
        if self.spec_min_conf > 0.0 {
            let mut path = 1.0f32;
            for (j, p) in props.iter().enumerate() {
                path *= p.conf;
                if j > 0 && path < self.spec_min_conf {
                    k = j;
                    break;
                }
            }
        }
        if !self.kv_pool.ensure_lane_len(&self.backend, lane, pos_start + k + 1, self.stream)? {
            let logits = self.decode_one_lane(lane, first_tok)?;
            let next_tok = sample_from_logits(&logits, temp, top_p, rng_next_f32);
            return Ok((vec![next_tok], vec![first_tok]));
        }
        let props = &props[..k];
        let mut draft_toks = Vec::with_capacity(k);
        let mut draft_probs: Vec<Vec<(u32, f32)>> = Vec::with_capacity(if greedy { 0 } else { k });
        for p in props {
            draft_toks.push(p.token);
            if !greedy {
                draft_probs.push(p.q_dist.clone().unwrap_or_else(|| vec![(p.token, 1.0)]));
            }
        }

        let t_verify = std::time::Instant::now();
        let mut verify_toks = Vec::with_capacity(k + 1);
        verify_toks.push(first_tok);
        verify_toks.extend_from_slice(&draft_toks);
        let slices = [Glm5BatchSlice {
            lane,
            row_off: 0,
            width: k + 1,
            pos_start,
        }];
        let verify_logits = self.forward_verify_batch_multi(&verify_toks, &slices, !greedy, true)?;
        let verify_us = t_verify.elapsed().as_micros() as u64;

        let (n_draft_acc, final_tok) =
            accept_drafts(&draft_toks, &draft_probs, &verify_logits, temp, top_p, rng_next_f32);

        let t_rb = std::time::Instant::now();
        let accepted_verify_rows = 1 + n_draft_acc;
        let commit = [Glm5RollbackCommit {
            lane,
            row_off: 0,
            pos_start,
            accepted: accepted_verify_rows,
            width: k + 1,
        }];
        self.spec_rollback.as_mut().unwrap().commit_paged_batch(
            &self.backend,
            &self.cfg,
            &self.weights,
            &self.kv_pool,
            &mut self.lane_kda,
            &mut self.lane_dsa,
            &self.sc,
            &commit,
            self.stream,
        )?;
        self.lane_pos[lane] = pos_start + accepted_verify_rows;
        if lane == 0 {
            self.pos = self.lane_pos[0];
        }
        self.dflash.as_mut().unwrap().ingest_lane(
            &self.backend,
            lane,
            0,
            pos_start,
            accepted_verify_rows,
            self.stream,
        )?;
        let rollback_us = t_rb.elapsed().as_micros() as u64;

        static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *TRACE.get_or_init(|| std::env::var_os("SMALLTIDE_SPEC_TRACE").is_some()) {
            let confs: Vec<String> = props.iter().map(|p| format!("{:.3}", p.conf)).collect();
            eprintln!("[spec-trace] lane={lane} acc={n_draft_acc} conf={}", confs.join(","));
        }
        let st = &mut self.dflash_stats;
        st.record(k, n_draft_acc);
        st.draft_us += draft_us;
        st.verify_us += verify_us;
        st.rollback_us += rollback_us;

        let committed = verify_toks[..accepted_verify_rows].to_vec();
        let mut emitted = Vec::with_capacity(n_draft_acc + 1);
        emitted.extend_from_slice(&draft_toks[..n_draft_acc]);
        emitted.push(final_tok);
        Ok((emitted, committed))
    }

    /// Batched multi-lane DFlash 2 speculative decode step (`1..=8` active lanes):
    /// 1. ONE batched `dflash.draft_batch` reading all 5 drafter layers + target `lm_head` once;
    /// 2. ONE batched 45-layer `forward_verify_batch_multi` sharing all dense weights, MoE expert
    ///    slabs, Rescue Ring, MLA attention, and `lm_head` across all active lanes;
    /// 3. ONE batched `spec_rollback.commit_paged_batch` + per-lane DFlash 2 context ingest!
    pub fn spec_decode_step_batch(
        &mut self,
        reqs: &[Glm5BatchSpecReq],
        rngs: &mut [&mut dyn FnMut() -> f32],
    ) -> Result<Vec<(Vec<u32>, Vec<u32>)>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        if reqs.len() == 1 {
            let r = reqs[0];
            return Ok(vec![self.spec_decode_step_lane(
                r.lane, r.first_tok, r.draft_k, r.temp, r.top_p, rngs[0],
            )?]);
        }
        if !self.has_dflash2() {
            let dreqs: Vec<Glm5BatchDecodeReq> = reqs
                .iter()
                .map(|r| Glm5BatchDecodeReq { lane: r.lane, tok: r.first_tok, temp: r.temp, top_p: r.top_p })
                .collect();
            let toks = self.decode_batch(&dreqs, rngs)?;
            return Ok(reqs
                .iter()
                .zip(toks)
                .map(|(r, t)| (vec![t], vec![r.first_tok]))
                .collect());
        }

        let k_lanes = reqs.len();
        let t_draft = std::time::Instant::now();
        let mut d_reqs = Vec::with_capacity(k_lanes);
        for r in reqs {
            let pos = self.lane_pos[r.lane];
            let max_k = r.draft_k.min(DFLASH_BLOCK - 1).min(self.max_ctx.saturating_sub(pos + 2));
            d_reqs.push(DFlash2BatchReq {
                lane: r.lane,
                anchor: r.first_tok,
                pos,
                n: max_k.max(1),
                temperature: if r.temp <= 1e-5 { 0.0 } else { r.temp },
            });
        }
        let all_props = self.dflash.as_mut().unwrap().draft_batch(
            &self.backend,
            &self.weights.embed_tokens_bf16,
            &self.weights.lm_head,
            &d_reqs,
            rngs,
            self.stream,
        )?;
        let draft_us = t_draft.elapsed().as_micros() as u64;

        // Cut each lane by `spec_min_conf`, KV pool capacity, and `verify_cap_rows` budget.
        let mut all_tokens: Vec<u32> = Vec::with_capacity(self.verify_cap_rows);
        let mut slices: Vec<Glm5BatchSlice> = Vec::with_capacity(k_lanes);
        let mut lane_draft_toks: Vec<Vec<u32>> = Vec::with_capacity(k_lanes);
        let mut lane_draft_probs: Vec<Vec<Vec<(u32, f32)>>> = Vec::with_capacity(k_lanes);
        let mut any_sampled = false;

        static BATCH_MIN_CONF: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        let batch_min_conf = *BATCH_MIN_CONF.get_or_init(|| {
            std::env::var("SMALLTIDE_BATCH_SPEC_MIN_CONF")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .unwrap_or(0.75f32)
                .max(self.spec_min_conf)
        });
        let mut row_budget_left = self.verify_cap_rows;
        for (i, r) in reqs.iter().enumerate() {
            let pos = self.lane_pos[r.lane];
            let greedy = r.temp <= 1e-5;
            if !greedy {
                any_sampled = true;
            }
            let min_reserve_for_rest = k_lanes - 1 - i;
            let max_width = row_budget_left
                .saturating_sub(min_reserve_for_rest)
                .min(r.draft_k + 1)
                .min(DFLASH_BLOCK)
                .min(self.max_ctx.saturating_sub(pos));
            let props = &all_props[i];
            let mut n_draft = props.len().min(max_width.saturating_sub(1));
            if batch_min_conf > 0.0 && n_draft > 0 {
                let mut path = 1.0f32;
                for (j, p) in props[..n_draft].iter().enumerate() {
                    path *= p.conf;
                    if path < batch_min_conf {
                        n_draft = j;
                        break;
                    }
                }
            }
            // Shrink if paged KV pool is tight
            while n_draft > 0 && !self.kv_pool.ensure_lane_len(&self.backend, r.lane, pos + n_draft + 1, self.stream)? {
                n_draft -= 1;
            }
            if n_draft == 0 && !self.kv_pool.ensure_lane_len(&self.backend, r.lane, pos + 1, self.stream)? {
                return Err(SmallTideError::InvalidModel(format!(
                    "paged KV pool exhausted during spec_decode_step_batch on lane {}",
                    r.lane
                )));
            }
            let width = 1 + n_draft;
            let row_off = all_tokens.len();
            all_tokens.push(r.first_tok);
            let mut dt = Vec::with_capacity(n_draft);
            let mut dp = Vec::with_capacity(if greedy { 0 } else { n_draft });
            for p in &props[..n_draft] {
                all_tokens.push(p.token);
                dt.push(p.token);
                if !greedy {
                    dp.push(p.q_dist.clone().unwrap_or_else(|| vec![(p.token, 1.0)]));
                }
            }
            slices.push(Glm5BatchSlice {
                lane: r.lane,
                row_off,
                width,
                pos_start: pos,
            });
            lane_draft_toks.push(dt);
            lane_draft_probs.push(dp);
            row_budget_left -= width;
        }

        let t_verify = std::time::Instant::now();
        let verify_out = self.forward_verify_batch_multi(&all_tokens, &slices, any_sampled, true)?;
        let verify_us = t_verify.elapsed().as_micros() as u64;

        let t_rb = std::time::Instant::now();
        let mut commits = Vec::with_capacity(k_lanes);
        let mut results = Vec::with_capacity(k_lanes);
        let mut per_lane_stats: Vec<(usize, usize)> = Vec::with_capacity(k_lanes);

        for (i, r) in reqs.iter().enumerate() {
            let sl = slices[i];
            let sub_out = VerifyOut {
                argmax: verify_out.argmax[sl.row_off..sl.row_off + sl.width].to_vec(),
                logits: if any_sampled {
                    verify_out.logits[sl.row_off..sl.row_off + sl.width].to_vec()
                } else {
                    Vec::new()
                },
            };
            let (n_draft_acc, final_tok) = accept_drafts(
                &lane_draft_toks[i],
                &lane_draft_probs[i],
                &sub_out,
                r.temp,
                r.top_p,
                rngs[i],
            );
            let accepted = 1 + n_draft_acc;
            per_lane_stats.push((lane_draft_toks[i].len(), n_draft_acc));
            commits.push(Glm5RollbackCommit {
                lane: sl.lane,
                row_off: sl.row_off,
                pos_start: sl.pos_start,
                accepted,
                width: sl.width,
            });
            let committed = all_tokens[sl.row_off..sl.row_off + accepted].to_vec();
            let mut emitted = Vec::with_capacity(accepted);
            emitted.extend_from_slice(&lane_draft_toks[i][..n_draft_acc]);
            emitted.push(final_tok);
            results.push((emitted, committed));
        }

        self.spec_rollback.as_mut().unwrap().commit_paged_batch(
            &self.backend,
            &self.cfg,
            &self.weights,
            &self.kv_pool,
            &mut self.lane_kda,
            &mut self.lane_dsa,
            &self.sc,
            &commits,
            self.stream,
        )?;
        let mut ingest_items = Vec::with_capacity(commits.len());
        for c in &commits {
            self.lane_pos[c.lane] = c.pos_start + c.accepted;
            if c.lane == 0 {
                self.pos = self.lane_pos[0];
            }
            ingest_items.push((c.lane, c.row_off, c.pos_start, c.accepted));
        }
        self.dflash.as_mut().unwrap().ingest_batch(&self.backend, &ingest_items, self.stream)?;
        let rollback_us = t_rb.elapsed().as_micros() as u64;

        let st = &mut self.dflash_stats;
        for (d, a) in per_lane_stats {
            st.record(d, a);
        }
        st.draft_us += draft_us;
        st.verify_us += verify_us;
        st.rollback_us += rollback_us;

        Ok(results)
    }
}

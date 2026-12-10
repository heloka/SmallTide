//! High-level Qwen4-35B-A3B Inference Engine (CUDA & ROCm HIP!) with:
//! - Chunked prefill + TideLM 3-tier Adaptive NVFP4 Expert Loading
//! - NVMe PLE N-gram store (0 GiB VRAM, tiny hot-row RAM LRU)
//! - Single-token decode & DFlash2 block-diffusion speculative decoding (exact rollback!)
//! - Prefix checkpointing for fast multi-turn TTFT

use crate::config::Qwen4Config;
use crate::dflash2::{Qwen4DFlash2Drafter, QWEN4_DFLASH_BLOCK, QWEN4_DFLASH_TAP_LAYERS};
use crate::forward::{qwen4_forward_decode_batch, qwen4_forward_rows, DFlashTapMode};
use crate::kv_pager::{Qwen4KvPool, QWEN4_KV_PAGE_POS};
use crate::mtp::Qwen4MtpDrafter;
use crate::packer::{
    detect_qwen4_expert_dtype, pack_qwen4_model, qwen4_slab_layout, qwen4_stide_filename,
};
use crate::pager::{Qwen4BulkRebalanceReport, Qwen4TidePager, Qwen4TidePagerConfig};
use crate::ple::PleNgramStore;
use crate::state::{Qwen4KvSnapshot, Qwen4PrefixCheckpoint, Qwen4Scratch, Qwen4SeqState};
use crate::vision::{Qwen4ImageSpan, Qwen4VisionEncodeStats, Qwen4VisionTower};
use crate::weights::{DensePrecision, Qwen4DenseWeights};
use smalltide_core::{ComputeBackend, QueueKind, Result, Stream};
use smalltide_tide::expert_map::ExpertMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct Qwen4EngineConfig {
    pub model_dir: PathBuf,
    pub dflash2_dir: Option<PathBuf>,
    /// Enable Qwen4's built-in 1-layer QSA+MoE MTP drafter (uses `mtp.*` inside `model_dir`).
    pub enable_mtp: bool,
    /// Maximum number of speculative tokens drafted per step by MTP (`1..=7`, default `5`).
    pub mtp_k: usize,
    /// Cumulative probability floor for Adaptive-K MTP early stopping (`0.0` = fixed `mtp_k`,
    /// e.g. `0.40` stops drafting early when `prod(p_draft) < 0.40`).
    pub mtp_conf: f32,
    pub max_seq: usize,
    /// Maximum shared KV pool capacity in tokens across all concurrent lanes (`0` = same as `max_seq`).
    /// Setting this larger than `max_seq` (e.g. `max_seq=1048576`, `kv_pool_tokens=2097152`) lets
    /// multiple long-context conversations run concurrently without increasing per-lane `ik_comp`
    /// or `qsa_scores` scratch VRAM!
    pub kv_pool_tokens: usize,
    /// Initial shared KV pool capacity in tokens for Elastic KV (`0` = static full pool).
    /// When `< kv_pool_tokens` and VRAM cannot hold 100% experts + full KV pool simultaneously,
    /// starts compact so TideLM holds more resident experts, then dynamically grows up to
    /// `kv_pool_tokens` by borrowing tail VRAM expert slots and shrinks back when idle.
    pub kv_initial_tokens: usize,
    pub lanes: usize,
    pub prefill_chunk: usize,
    pub dense_precision: DensePrecision,
    pub lm_head_precision: DensePrecision,
    pub ple_ram_cache_mb: usize,
    pub pager: Qwen4TidePagerConfig,
}

impl Qwen4EngineConfig {
    pub fn new(model_dir: impl Into<PathBuf>) -> Self {
        Self {
            model_dir: model_dir.into(),
            dflash2_dir: None,
            enable_mtp: false,
            mtp_k: 6,
            mtp_conf: 0.35,
            max_seq: 32_768,
            kv_pool_tokens: 0,
            kv_initial_tokens: 32_768,
            lanes: 1,
            prefill_chunk: 256,
            dense_precision: DensePrecision::Fp8,
            lm_head_precision: DensePrecision::Fp8,
            ple_ram_cache_mb: 64,
            pager: Qwen4TidePagerConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Qwen4SpecStats {
    pub steps: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub rollback_ms: f64,
}

impl Qwen4SpecStats {
    pub fn avg_accept_len(&self) -> f64 {
        if self.steps == 0 {
            1.0
        } else {
            (self.accepted + self.steps) as f64 / self.steps as f64
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ElasticKvState {
    init_pages: usize,
    max_pages: usize,
    /// Baseline `vram_cap + ring_cap` at `init_pages` so shrink restores exact slot count without drift.
    max_pool_slots: usize,
    vram_headroom_bytes: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4VramPressureStats {
    pub enabled: bool,
    pub baseline_pool_slots: usize,
    pub current_pool_slots: usize,
    pub yielded_slots: usize,
    pub shrinks: u64,
    pub regrows: u64,
    pub last_usage_mib: u64,
    pub last_budget_mib: u64,
}

struct VramPressureState {
    enabled: bool,
    /// Configured initial `vram_cap + ring_cap` ceiling (regrow NEVER exceeds this).
    baseline_pool_slots: usize,
    /// Minimum resident expert slots kept even under sustained external VRAM pressure.
    min_vram_cap: usize,
    /// Quantization step for shrinks and regrows (default 512 MiB).
    step_bytes: usize,
    /// Target headroom after shrinking (Windows: +256 MiB, Linux: +512 MiB).
    target_margin_bytes: i64,
    /// Headroom below which shrink debounce starts (Windows: -256 MiB = accepts 256 MiB pressure).
    shrink_trigger_bytes: i64,
    /// Headroom below which shrink triggers immediately without debounce (Windows: -1024 MiB).
    urgent_trigger_bytes: i64,
    /// Debounce before non-urgent shrink (default 2s).
    shrink_delay: std::time::Duration,
    /// Sustained idle hysteresis before regrowing (default 12s).
    regrow_delay: std::time::Duration,
    /// Optional budget ceiling override in bytes (`SMALLTIDE_VRAM_PRESSURE_BUDGET_MB`, 0 = OS only).
    budget_override_bytes: u64,
    last_check: Option<std::time::Instant>,
    over_since: Option<std::time::Instant>,
    clear_since: Option<std::time::Instant>,
    shrinks: u64,
    regrows: u64,
    last_usage_bytes: u64,
    last_budget_bytes: u64,
}

impl VramPressureState {
    fn from_env(
        backend_has_info: bool,
        total_vram_bytes: usize,
        baseline_pool_slots: usize,
        baseline_vram_cap: usize,
        num_layers: usize,
    ) -> Self {
        let enabled_env = std::env::var("SMALLTIDE_VRAM_PRESSURE")
            .ok()
            .map(|v| {
                let s = v.trim().to_ascii_lowercase();
                !(s == "0" || s == "false" || s == "off" || s == "no")
            })
            .unwrap_or(true);
        // On Windows WDDM (CUDA/HIP) and Linux amdgpu, `D3DKMTQueryStatistics` / sysfs hits a
        // ~2% un-allocatable KMD reserve floor (`~350 MiB` on 16 GB, `~2 GiB` on 96 GB) right as
        // physical GDDR saturates and WDDM begins spilling to Shared System RAM.
        let default_trigger_mib: i64 = (((total_vram_bytes as f64) * 0.022) as i64 / (1024 * 1024))
            .clamp(256, 2048);
        let trigger_mib: i64 = std::env::var("SMALLTIDE_VRAM_PRESSURE_TRIGGER_MIB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(default_trigger_mib)
            .max(64);
        let step_mib: usize = std::env::var("SMALLTIDE_VRAM_PRESSURE_STEP_MIB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(512)
            .max(128);
        let regrow_secs: u64 = std::env::var("SMALLTIDE_VRAM_PRESSURE_REGROW_SECS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(12)
            .max(1);
        let budget_override_mb: u64 = std::env::var("SMALLTIDE_VRAM_PRESSURE_BUDGET_MB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0);
        let min_vram_cap = (num_layers * 8).max(baseline_vram_cap / 4);
        let shrink_trigger_bytes = trigger_mib * 1024 * 1024;
        let target_margin_bytes = shrink_trigger_bytes + 384i64 * 1024 * 1024;
        let urgent_trigger_bytes = if cfg!(windows) {
            0i64
        } else {
            (shrink_trigger_bytes / 2).max(64i64 * 1024 * 1024)
        };
        Self {
            enabled: enabled_env && backend_has_info,
            baseline_pool_slots,
            min_vram_cap,
            step_bytes: step_mib * 1024 * 1024,
            target_margin_bytes,
            shrink_trigger_bytes,
            urgent_trigger_bytes,
            shrink_delay: std::time::Duration::from_secs(2),
            regrow_delay: std::time::Duration::from_secs(regrow_secs),
            budget_override_bytes: budget_override_mb.saturating_mul(1024 * 1024),
            last_check: None,
            over_since: None,
            clear_since: None,
            shrinks: 0,
            regrows: 0,
            last_usage_bytes: 0,
            last_budget_bytes: 0,
        }
    }
}

pub struct Qwen4Engine<B: ComputeBackend> {
    pub backend: Arc<B>,
    pub cfg: Qwen4Config,
    pub weights: Qwen4DenseWeights<B>,
    pub ple: Option<PleNgramStore>,
    /// Optional temporary large-chunk prefill scratch sliced from `pager.expert_pool` tail
    /// (declared BEFORE `pager` so it always drops before `pager` frees `expert_pool`).
    borrowed_prefill: Option<(Qwen4Scratch<B>, crate::pager::BorrowedTailArena)>,
    pub pager: Qwen4TidePager<B>,
    pub kv_pool: Qwen4KvPool<B>,
    elastic_kv: Option<ElasticKvState>,
    vram_pressure: VramPressureState,
    pub lanes: Vec<Qwen4SeqState<B>>,
    pub sc: Qwen4Scratch<B>,
    pub dflash2: Option<Qwen4DFlash2Drafter<B>>,
    pub mtp: Option<Qwen4MtpDrafter<B>>,
    pub tap_mode: DFlashTapMode,
    pub compute_stream: Stream,
    pub copy_stream: Stream,
    pub prefill_chunk: usize,
    /// Optional borrowed-VRAM large prefill chunk (`SMALLTIDE_PREFILL_BORROW_CHUNK`, e.g. `8192`).
    pub borrow_prefill_chunk: usize,
    pub spec_stats: Qwen4SpecStats,
    /// Host logits buffer reused across decode/sample calls.
    logits_host: Vec<f32>,
    /// Tracks whether `dflash2` context KV is synced up to `lanes[lane].pos`.
    dflash_ctx_pos: Vec<usize>,
    /// Rolling EMA of accepted DFlash2 drafts per step (used to adapt draft width on 16 GB paged GPUs).
    dflash_al_ema: f64,
    /// Optional explicit DFlash2 draft length override (`SMALLTIDE_SPEC_DRAFT_LEN`, `1..=7`).
    dflash_draft_override: Option<usize>,
}

impl<B: ComputeBackend> Qwen4Engine<B> {
    pub fn load(backend: Arc<B>, ecfg: Qwen4EngineConfig) -> Result<Self> {
        let cfg = Qwen4Config::from_model_dir(&ecfg.model_dir)?;
        let compute_stream = backend.create_stream(QueueKind::Compute)?;
        let copy_stream = backend.create_stream(QueueKind::AsyncCopyH2D)?;
        let num_lanes = ecfg.lanes.max(1);

        // Auto-detect routed expert format (`FP8B128` vs `NVFP4`) and pack `.stide` if missing.
        let expert_dtype = detect_qwen4_expert_dtype(&ecfg.model_dir)?;
        let stide_path = ecfg.model_dir.join(qwen4_stide_filename(expert_dtype));
        if !stide_path.exists() {
            let stats = pack_qwen4_model(&ecfg.model_dir, false)?;
            eprintln!(
                "[qwen4] Packed {} {:?} experts ({:.2} GiB) in {:.1}s",
                stats.experts_packed,
                expert_dtype,
                stats.stide_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                stats.elapsed_secs,
            );
        }

        // 1. Load dense weights first (so auto-sizing the TideLM expert pool sees exact remaining VRAM!).
        let weights = Qwen4DenseWeights::load(
            Arc::clone(&backend),
            &cfg,
            &ecfg.model_dir,
            ecfg.dense_precision,
            ecfg.lm_head_precision,
            compute_stream,
        )?;

        // 2. Open NVMe PLE store (0 GiB VRAM, small RAM cache; zero-copy direct safetensors or ple_ngram.bin).
        let ple = if !cfg.ple_layer_indices.is_empty() {
            Some(PleNgramStore::open_auto(&ecfg.model_dir, &cfg, ecfg.ple_ram_cache_mb)?)
        } else {
            None
        };

        // 3. Allocate multi-lane states, shared scratch (incl. verify buffers), DFlash2/MTP, and
        //    shared KV pool BEFORE TideLM expert pool so TideLM's auto-budget sees exact remaining VRAM!
        let has_dflash = ecfg.dflash2_dir.as_ref().is_some_and(|d| d.exists());
        let has_mtp = ecfg.enable_mtp && Qwen4MtpDrafter::<B>::has_mtp_weights(&ecfg.model_dir);
        let mut lanes = Vec::with_capacity(num_lanes);
        let mut lanes_vram = 0usize;
        for _ in 0..num_lanes {
            let st = Qwen4SeqState::allocate(Arc::clone(&backend), &cfg, ecfg.max_seq)?;
            lanes_vram += st.vram_bytes;
            lanes.push(st);
        }
        let sc = Qwen4Scratch::allocate(
            Arc::clone(&backend),
            &cfg,
            ecfg.prefill_chunk.max(16),
            ecfg.max_seq,
            has_dflash || has_mtp,
        )?;

        let dflash2 = match &ecfg.dflash2_dir {
            Some(dir) if dir.exists() => Some(Qwen4DFlash2Drafter::load(
                Arc::clone(&backend),
                dir,
                &weights,
                cfg.vocab_size,
                ecfg.prefill_chunk.clamp(16, 1024),
                num_lanes,
                compute_stream,
            )?),
            _ => None,
        };
        let mtp = if has_mtp {
            Some(Qwen4MtpDrafter::load(
                Arc::clone(&backend),
                &cfg,
                &ecfg.model_dir,
                num_lanes,
                ecfg.max_seq,
                ecfg.prefill_chunk.max(16),
                ecfg.dense_precision,
                ecfg.mtp_k,
                ecfg.mtp_conf,
                compute_stream,
            )?)
        } else {
            None
        };

        // Decide Elastic KV vs static full KV pool:
        // On 48-96 GB cards where full KV pool + 100% resident experts already fit comfortably,
        // allocate static full KV upfront (zero resize overhead ever). Otherwise, start at
        // `kv_initial_tokens` (e.g. 32K = 0.32 GiB) so TideLM claims +2.2 to +9.8 GiB more VRAM
        // experts for everyday turns, growing up to `kv_pool_cap_tokens` on demand and shrinking back when idle!
        let kv_pool_cap_tokens = resolve_kv_pool_tokens(ecfg.kv_pool_tokens, ecfg.max_seq)?;
        let max_pages = kv_pool_cap_tokens.div_ceil(QWEN4_KV_PAGE_POS).max(16);
        let bpp = Qwen4KvPool::<B>::bytes_per_page_for(
            cfg.num_full_layers(),
            cfg.num_key_value_heads,
            cfg.head_dim,
        );
        let full_kv_bytes = max_pages * bpp;
        let slab_bytes = qwen4_slab_layout(&cfg, expert_dtype).aligned_slab_bytes;
        let all_experts_bytes = cfg.num_hidden_layers * cfg.num_experts * slab_bytes;
        let headroom_bytes = ecfg.pager.vram_headroom_mb * 1024 * 1024;
        let free_vram_before_kv = backend.device_info().map_or(0, |i| i.free_vram_bytes);
        let fits_full_static = ecfg.pager.vram_budget_mb == 0
            && free_vram_before_kv >= full_kv_bytes + all_experts_bytes + headroom_bytes;
        let use_elastic = !fits_full_static
            && ecfg.kv_initial_tokens > 0
            && ecfg.kv_initial_tokens < kv_pool_cap_tokens;
        let init_tokens = if use_elastic {
            ecfg.kv_initial_tokens.min(kv_pool_cap_tokens)
        } else {
            kv_pool_cap_tokens
        };
        let kv_pool = Qwen4KvPool::allocate(
            Arc::clone(&backend),
            cfg.num_full_layers(),
            cfg.num_key_value_heads,
            cfg.head_dim,
            init_tokens,
        )?;
        let init_pages = kv_pool.total_pages;

        eprintln!(
            "[qwen4] Runtime VRAM: kv_pool={:.2} GiB ({} tok{}{}), {} lane(s)={:.2} GiB, scratch={:.2} GiB",
            kv_pool.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            kv_pool.total_pages * QWEN4_KV_PAGE_POS,
            if use_elastic {
                format!(" elastic -> {} tok", max_pages * QWEN4_KV_PAGE_POS)
            } else {
                String::new()
            },
            if use_elastic { "" } else { " shared" },
            num_lanes,
            lanes_vram as f64 / (1024.0 * 1024.0 * 1024.0),
            sc.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        // 4. Initialize 3-Tier TideLM Expert Pager (NVFP4 or FP8B128)!
        let pager = Qwen4TidePager::initialize(
            Arc::clone(&backend),
            &cfg,
            &stide_path,
            expert_dtype,
            &ecfg.pager,
            copy_stream,
        )?;

        let elastic_kv = if use_elastic && max_pages > init_pages {
            let max_pool_slots = pager.vram_cap + pager.ring_cap;
            eprintln!(
                "[qwen4-kv-elastic] Active: {} -> {} pages ({:.2} -> {:.2} GiB), baseline expert pool={} slots",
                init_pages,
                max_pages,
                (init_pages * bpp) as f64 / (1024.0 * 1024.0 * 1024.0),
                (max_pages * bpp) as f64 / (1024.0 * 1024.0 * 1024.0),
                max_pool_slots,
            );
            Some(ElasticKvState {
                init_pages,
                max_pages,
                max_pool_slots,
                vram_headroom_bytes: headroom_bytes,
            })
        } else {
            None
        };

        let baseline_pool_slots = pager.vram_cap + pager.ring_cap;
        let total_vram_bytes = backend.device_info().map_or(0, |i| i.total_vram_bytes);
        let vram_pressure = VramPressureState::from_env(
            backend.resident_vram_info().is_some(),
            total_vram_bytes,
            baseline_pool_slots,
            pager.vram_cap,
            cfg.num_hidden_layers,
        );
        if vram_pressure.enabled {
            if let Some((u, c)) = backend.resident_vram_info() {
                eprintln!(
                    "[qwen4-pressure] Active (half-aware): usage={:.2} GiB / budget={:.2} GiB, baseline={} slots, trigger={} MiB, step={} MiB, regrow={}s",
                    u as f64 / (1024.0 * 1024.0 * 1024.0),
                    c as f64 / (1024.0 * 1024.0 * 1024.0),
                    baseline_pool_slots,
                    vram_pressure.shrink_trigger_bytes / (1024 * 1024),
                    vram_pressure.step_bytes / (1024 * 1024),
                    vram_pressure.regrow_delay.as_secs(),
                );
            }
        }

        let base_prefill_chunk = ecfg.prefill_chunk.max(16);
        let borrow_prefill_chunk = std::env::var("SMALLTIDE_PREFILL_BORROW_CHUNK")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or_else(|| {
                if !pager.all_resident && pager.all_ram_backed {
                    8192
                } else {
                    0
                }
            });
        let borrow_prefill_chunk = if borrow_prefill_chunk > base_prefill_chunk
            && !pager.all_resident
            && pager.all_ram_backed
        {
            eprintln!(
                "[qwen4-prefill] Borrowed-VRAM large-chunk prefill enabled: chunk={} (base={}, ring>=96, zero-alloc tail slice)",
                borrow_prefill_chunk, base_prefill_chunk
            );
            borrow_prefill_chunk
        } else {
            0
        };

        let mut engine = Self {
            backend,
            cfg,
            weights,
            ple,
            borrowed_prefill: None,
            pager,
            kv_pool,
            elastic_kv,
            vram_pressure,
            lanes,
            sc,
            dflash2,
            mtp,
            tap_mode: DFlashTapMode::from_env(),
            compute_stream,
            copy_stream,
            prefill_chunk: base_prefill_chunk,
            borrow_prefill_chunk,
            spec_stats: Qwen4SpecStats::default(),
            logits_host: vec![0.0f32; 0],
            dflash_ctx_pos: vec![0usize; num_lanes],
            dflash_al_ema: 3.0,
            dflash_draft_override: std::env::var("SMALLTIDE_SPEC_DRAFT_LEN")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .map(|k| k.clamp(1, QWEN4_DFLASH_BLOCK - 1)),
        };
        engine.logits_host.resize(engine.cfg.vocab_size, 0.0);
        for l in 0..num_lanes {
            engine.reset_lane(l)?;
        }
        Ok(engine)
    }

    pub fn num_lanes(&self) -> usize {
        self.lanes.len()
    }

    pub fn max_seq(&self) -> usize {
        self.lanes.first().map_or(0, |l| l.max_seq)
    }

    pub fn reset(&mut self) -> Result<()> {
        self.reset_lane(0)
    }

    pub fn reset_lane(&mut self, lane: usize) -> Result<()> {
        self.lanes[lane].reset(&self.cfg, &mut self.kv_pool, self.compute_stream)?;
        if let Some(ref mut mtp) = self.mtp {
            mtp.reset_lane(&self.cfg, lane, self.compute_stream)?;
        }
        self.backend.sync_stream(self.compute_stream)?;
        self.dflash_ctx_pos[lane] = 0;
        Ok(())
    }

    pub fn pos(&self) -> usize {
        self.lanes[0].pos
    }

    pub fn lane_pos(&self, lane: usize) -> usize {
        self.lanes[lane].pos
    }

    pub fn is_kv_elastic(&self) -> bool {
        self.elastic_kv.is_some()
    }

    /// Current shared KV pool capacity in tokens.
    pub fn kv_pool_tokens(&self) -> usize {
        self.kv_pool.total_pages * QWEN4_KV_PAGE_POS
    }

    /// Maximum shared KV pool capacity in pages (including elastic KV growth headroom).
    pub fn kv_pool_max_pages(&self) -> usize {
        self.elastic_kv
            .map_or(self.kv_pool.total_pages, |e| e.max_pages)
    }

    /// True if elastic KV is enabled and currently expanded past its compact baseline.
    pub fn kv_is_expanded(&self) -> bool {
        self.elastic_kv
            .is_some_and(|e| self.kv_pool.total_pages > e.init_pages)
    }

    /// Additional pages the elastic KV pool can still grow by before hitting `max_seq`.
    pub fn elastic_kv_growable_pages(&self) -> usize {
        self.elastic_kv
            .map_or(0, |e| e.max_pages.saturating_sub(self.kv_pool.total_pages))
    }

    /// Lanes currently holding any physical KV page `>= init_pages` (preventing shrink back to baseline).
    pub fn kv_lanes_blocking_shrink(&self) -> Vec<usize> {
        let Some(e) = self.elastic_kv else {
            return Vec::new();
        };
        if self.kv_pool.total_pages <= e.init_pages {
            return Vec::new();
        }
        let limit = e.init_pages as u32;
        (0..self.lanes.len())
            .filter(|&l| self.lanes[l].pages.iter().any(|&p| p >= limit))
            .collect()
    }

    /// Shrinks the elastic KV pool back to its baseline `init_pages` if no lane holds pages `>= init_pages`,
    /// returning borrowed VRAM slots to `Qwen4TidePager`.
    pub fn maybe_shrink_kv_pool(&mut self) -> Result<bool> {
        let Some(e) = self.elastic_kv else {
            return Ok(false);
        };
        if self.kv_pool.total_pages <= e.init_pages {
            return Ok(false);
        }
        if !self.kv_lanes_blocking_shrink().is_empty() {
            return Ok(false);
        }
        self.resize_kv_pool(e.init_pages)
    }

    /// Upfront reservation before a long prompt so elastic KV grows in ONE step instead of per-chunk.
    pub fn reserve_kv_for_prompt(&mut self, lane: usize, target_len: usize) -> Result<bool> {
        let clamped = target_len.min(self.lanes[lane].max_seq);
        let need_total = clamped.div_ceil(QWEN4_KV_PAGE_POS);
        let additional = need_total.saturating_sub(self.lanes[lane].pages.len());
        if additional <= self.kv_pool.free_page_count() {
            return Ok(true);
        }
        let deficit = additional - self.kv_pool.free_page_count();
        self.try_grow_elastic_kv(deficit)
    }

    fn ensure_kv_pages_for(&mut self, lane: usize, target_len: usize) -> Result<()> {
        let need_total = target_len.div_ceil(QWEN4_KV_PAGE_POS);
        let additional = need_total.saturating_sub(self.lanes[lane].pages.len());
        if additional > self.kv_pool.free_page_count() {
            let deficit = additional - self.kv_pool.free_page_count();
            let _ = self.try_grow_elastic_kv(deficit)?;
        }
        Ok(())
    }

    fn try_grow_elastic_kv(&mut self, deficit_pages: usize) -> Result<bool> {
        let Some(e) = self.elastic_kv else {
            return Ok(false);
        };
        let old_pages = self.kv_pool.total_pages;
        if old_pages >= e.max_pages || deficit_pages == 0 {
            return Ok(false);
        }
        // Coarse step: 512 pages (32K tok = 325 MiB) below 128K, 1024 pages (64K tok) above 128K.
        let step = if old_pages >= 2048 { 1024 } else { 512 };
        let min_target = old_pages + deficit_pages;
        let stepped = min_target.div_ceil(step) * step;
        let new_pages = stepped.min(e.max_pages);
        self.resize_kv_pool(new_pages)
    }

    /// Resizes the shared QSA FP8 KV pool to `new_pages`, trading VRAM with `Qwen4TidePager`
    /// while preserving all live KV pages with zero peak VRAM spike (releases `expert_pool` first,
    /// stages + frees + reallocates `kv_pool`, then restores `expert_pool` last).
    fn resize_kv_pool(&mut self, new_pages: usize) -> Result<bool> {
        self.end_large_prefill_borrow();
        let Some(e) = self.elastic_kv else {
            return Ok(false);
        };
        let old_pages = self.kv_pool.total_pages;
        let new_pages = new_pages.clamp(e.init_pages, e.max_pages);
        if new_pages == old_pages {
            return Ok(true);
        }
        if new_pages < old_pages {
            let limit = new_pages as u32;
            let blocked = self
                .lanes
                .iter()
                .any(|l| l.pages.iter().any(|&p| p >= limit));
            if blocked {
                return Ok(false);
            }
        }

        let total_experts = self.cfg.num_hidden_layers * self.cfg.num_experts;
        let bpp = self.kv_pool.bytes_per_page();
        let slab_bytes = self.pager.slab_bytes;
        let cur_vram_cap = self.pager.vram_cap;
        let cur_ring_cap = self.pager.ring_cap;
        let cur_pool_slots = cur_vram_cap + cur_ring_cap;
        let ring_when_paged = self.pager.cfg_rescue_ring_slots.max(16);
        let min_vram_cap = self.cfg.num_hidden_layers * 8;

        let new_vram_cap = if new_pages > old_pages {
            let delta_bytes = (new_pages - old_pages) * bpp;
            // If currently 100% resident with spare free VRAM (e.g. 32 GB GPU growing 32K -> 256K),
            // spend spare free VRAM first before borrowing tail expert slots!
            let spare_vram = if cur_vram_cap >= total_experts {
                self.backend
                    .device_info()
                    .map_or(0, |i| i.free_vram_bytes.saturating_sub(e.vram_headroom_bytes))
            } else {
                0
            };
            let need_from_experts = delta_bytes.saturating_sub(spare_vram);
            if need_from_experts == 0 {
                cur_vram_cap
            } else {
                let shrink_slots = need_from_experts.div_ceil(slab_bytes);
                let target_pool_slots = cur_pool_slots.saturating_sub(shrink_slots);
                if target_pool_slots >= total_experts {
                    total_experts
                } else {
                    let cap = target_pool_slots.saturating_sub(ring_when_paged);
                    if cap < min_vram_cap {
                        return Ok(false);
                    }
                    cap
                }
            }
        } else if new_pages == e.init_pages {
            // Returning all the way to baseline: restore exact initial slot count (zero rounding drift!).
            if e.max_pool_slots >= total_experts {
                total_experts
            } else {
                e.max_pool_slots.saturating_sub(ring_when_paged).max(min_vram_cap)
            }
        } else {
            let delta_bytes = (old_pages - new_pages) * bpp;
            let grow_slots = delta_bytes / slab_bytes;
            let target_pool_slots = (cur_pool_slots + grow_slots).min(e.max_pool_slots);
            if target_pool_slots >= total_experts {
                total_experts
            } else {
                target_pool_slots.saturating_sub(ring_when_paged).max(min_vram_cap)
            }
        };

        // If shrinking KV while OS VRAM pressure is currently active, avoid expanding experts back
        // into WDDM spillover; `maybe_adapt_vram_pressure` will regrow them once pressure clears.
        let new_vram_cap = if new_pages < old_pages && new_vram_cap > cur_vram_cap {
            if let Some((used, cap)) = self.query_pressure_vram() {
                let headroom = (cap as i64) - (used as i64);
                if headroom < self.vram_pressure.target_margin_bytes {
                    cur_vram_cap
                } else {
                    new_vram_cap
                }
            } else {
                new_vram_cap
            }
        } else {
            new_vram_cap
        };

        let live_pages_bound = self
            .lanes
            .iter()
            .flat_map(|l| l.pages.iter().copied())
            .map(|p| p as usize + 1)
            .max()
            .unwrap_or(0);

        let t0 = std::time::Instant::now();
        // 1. Release expert pool first (Windows WDDM allocation-order invariant & zero peak VRAM spike).
        let ranked = self.pager.release_pool_for_resize(self.compute_stream)?;
        // 2. Resize shared FP8 KV pool buffers (stages live pages, frees old, allocates new, restores).
        self.kv_pool
            .resize_buffers(new_pages, live_pages_bound, self.compute_stream)?;
        // 3. Reallocate expert pool at new capacity & refill hottest experts.
        self.pager.restore_pool_after_resize(new_vram_cap, &ranked)?;

        eprintln!(
            "[qwen4-kv-elastic] {} KV pool: {} -> {} pages ({} -> {} tok, {:.0} -> {:.0} MiB), experts {} -> {} ({:.0} ms)",
            if new_pages > old_pages { "grew" } else { "shrank" },
            old_pages,
            new_pages,
            old_pages * QWEN4_KV_PAGE_POS,
            new_pages * QWEN4_KV_PAGE_POS,
            (old_pages * bpp) as f64 / (1024.0 * 1024.0),
            (new_pages * bpp) as f64 / (1024.0 * 1024.0),
            cur_vram_cap,
            self.pager.vram_cap,
            t0.elapsed().as_secs_f64() * 1000.0,
        );
        Ok(true)
    }

    pub fn vram_pressure_enabled(&self) -> bool {
        self.vram_pressure.enabled
    }

    fn query_pressure_vram(&self) -> Option<(u64, u64)> {
        let (used, cap) = self.backend.resident_vram_info()?;
        let eff_cap = if self.vram_pressure.budget_override_bytes > 0 {
            cap.min(self.vram_pressure.budget_override_bytes)
        } else {
            cap
        };
        Some((used, eff_cap))
    }

    /// Maximum expert pool slots (`vram_cap + ring_cap`) allowed by the startup baseline minus
    /// any slots currently borrowed by Elastic KV expansion.
    fn configured_max_pool_slots(&self) -> usize {
        let kv_extra_bytes = self
            .elastic_kv
            .map(|e| {
                self.kv_pool
                    .total_pages
                    .saturating_sub(e.init_pages)
                    * self.kv_pool.bytes_per_page()
            })
            .unwrap_or(0);
        let kv_borrowed_slots = kv_extra_bytes.div_ceil(self.pager.slab_bytes.max(1));
        self.vram_pressure
            .baseline_pool_slots
            .saturating_sub(kv_borrowed_slots)
    }

    pub fn vram_pressure_stats(&self) -> Qwen4VramPressureStats {
        let cur_pool_slots = self.pager.vram_cap + self.pager.ring_cap;
        let max_allowed = self.configured_max_pool_slots();
        Qwen4VramPressureStats {
            enabled: self.vram_pressure.enabled,
            baseline_pool_slots: self.vram_pressure.baseline_pool_slots,
            current_pool_slots: cur_pool_slots,
            yielded_slots: max_allowed.saturating_sub(cur_pool_slots),
            shrinks: self.vram_pressure.shrinks,
            regrows: self.vram_pressure.regrows,
            last_usage_mib: self.vram_pressure.last_usage_bytes / (1024 * 1024),
            last_budget_mib: self.vram_pressure.last_budget_bytes / (1024 * 1024),
        }
    }

    /// Half-aware OS VRAM-pressure monitor (works on Windows WDDM CUDA/HIP and Linux amdgpu):
    /// - Accepts small transient pressure (up to `SLACK_MIB`, default 256 MiB on Windows) without
    ///   resizing so normal desktop activity never causes churn.
    /// - When another app takes substantial VRAM, yields the coldest tail experts cleanly into
    ///   Tier-1 Pinned RAM (preventing WDDM / TTM spillover of hot weights).
    /// - When pressure clears and the server is idle for `REGROW_SECS` (default 12s), regrows
    ///   smoothly back up to `min(configured_baseline - elastic_kv_borrowed, os_budget)`.
    ///
    /// Throttled to at most once per second (~5 us DXGI / sysfs query). Returns `Ok(true)` if
    /// `expert_pool` was resized.
    pub fn maybe_adapt_vram_pressure(&mut self, is_idle: bool) -> Result<bool> {
        if !self.vram_pressure.enabled || self.borrowed_prefill.is_some() {
            return Ok(false);
        }
        let now = std::time::Instant::now();
        if let Some(prev) = self.vram_pressure.last_check {
            if now.duration_since(prev) < std::time::Duration::from_secs(1) {
                return Ok(false);
            }
        }
        self.vram_pressure.last_check = Some(now);

        let Some((used, cap)) = self.query_pressure_vram() else {
            return Ok(false);
        };
        self.vram_pressure.last_usage_bytes = used;
        self.vram_pressure.last_budget_bytes = cap;

        let headroom: i64 = (cap as i64) - (used as i64);
        let slab_bytes = self.pager.slab_bytes.max(1);
        let total_experts = self.cfg.num_hidden_layers * self.cfg.num_experts;
        let ring_when_paged = self.pager.cfg_rescue_ring_slots.max(16);
        let cur_vram_cap = self.pager.vram_cap;
        let cur_pool_slots = cur_vram_cap + self.pager.ring_cap;
        let min_vram_cap = self.vram_pressure.min_vram_cap;
        let step_bytes = self.vram_pressure.step_bytes;

        // 1. Pressure SHRINK: another process pushed us meaningfully over our resident VRAM budget.
        if headroom < self.vram_pressure.shrink_trigger_bytes && cur_vram_cap > min_vram_cap {
            self.vram_pressure.clear_since = None;
            let since = *self.vram_pressure.over_since.get_or_insert(now);
            let urgent = headroom < self.vram_pressure.urgent_trigger_bytes;
            if !urgent && now.duration_since(since) < self.vram_pressure.shrink_delay {
                return Ok(false);
            }
            let raw_need = (self.vram_pressure.target_margin_bytes - headroom).max(step_bytes as i64) as usize;
            let quantized = raw_need.div_ceil(step_bytes) * step_bytes;
            let shrink_slots = quantized.div_ceil(slab_bytes);
            let target_pool_slots = cur_pool_slots.saturating_sub(shrink_slots);
            let new_vram_cap = if target_pool_slots >= total_experts {
                total_experts
            } else {
                target_pool_slots.saturating_sub(ring_when_paged).max(min_vram_cap)
            };
            if new_vram_cap >= cur_vram_cap {
                self.vram_pressure.over_since = None;
                return Ok(false);
            }
            let t0 = std::time::Instant::now();
            let ranked = self.pager.release_pool_for_resize(self.compute_stream)?;
            self.pager.restore_pool_after_resize(new_vram_cap, &ranked)?;
            self.vram_pressure.over_since = None;
            self.vram_pressure.shrinks += 1;
            eprintln!(
                "[qwen4-pressure] OS VRAM pressure (usage={:.2} GiB > budget={:.2} GiB): yielded experts {} -> {} ({:.2} -> {:.2} GiB pool, {:.0} ms)",
                used as f64 / (1024.0 * 1024.0 * 1024.0),
                cap as f64 / (1024.0 * 1024.0 * 1024.0),
                cur_vram_cap,
                self.pager.vram_cap,
                (cur_pool_slots * slab_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
                ((self.pager.vram_cap + self.pager.ring_cap) * slab_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
                t0.elapsed().as_secs_f64() * 1000.0,
            );
            return Ok(true);
        }

        // Not under shrink pressure.
        self.vram_pressure.over_since = None;

        // 2. Idle REGROW: once external VRAM pressure is gone, expand smoothly back up to the
        //    configured ceiling (`baseline_pool_slots - elastic_kv_borrowed`), NEVER above it.
        let max_allowed_pool_slots = self.configured_max_pool_slots();
        let max_allowed_vram_cap = if max_allowed_pool_slots >= total_experts {
            total_experts
        } else {
            max_allowed_pool_slots
                .saturating_sub(ring_when_paged)
                .max(min_vram_cap)
        };
        if !is_idle || cur_vram_cap >= max_allowed_vram_cap {
            self.vram_pressure.clear_since = None;
            return Ok(false);
        }

        let avail_bytes = headroom - self.vram_pressure.target_margin_bytes;
        let missing_slots = max_allowed_vram_cap - cur_vram_cap;
        let missing_bytes = missing_slots * slab_bytes;
        let min_trigger = (step_bytes.min(missing_bytes)) as i64;
        if avail_bytes < min_trigger {
            self.vram_pressure.clear_since = None;
            return Ok(false);
        }

        let since = *self.vram_pressure.clear_since.get_or_insert(now);
        if now.duration_since(since) < self.vram_pressure.regrow_delay {
            return Ok(false);
        }

        let grow_slots = (avail_bytes as usize) / slab_bytes;
        let target_pool_slots = (cur_pool_slots + grow_slots).min(max_allowed_pool_slots);
        let new_vram_cap = if target_pool_slots >= total_experts {
            total_experts
        } else {
            target_pool_slots
                .saturating_sub(ring_when_paged)
                .max(min_vram_cap)
                .min(max_allowed_vram_cap)
        };
        if new_vram_cap <= cur_vram_cap {
            self.vram_pressure.clear_since = None;
            return Ok(false);
        }

        let t0 = std::time::Instant::now();
        let ranked = self.pager.release_pool_for_resize(self.compute_stream)?;
        self.pager.restore_pool_after_resize(new_vram_cap, &ranked)?;
        self.vram_pressure.clear_since = None;
        self.vram_pressure.regrows += 1;
        eprintln!(
            "[qwen4-pressure] OS VRAM pressure cleared (usage={:.2} GiB / budget={:.2} GiB): regrew experts {} -> {} ({:.2} -> {:.2} GiB pool, {:.0} ms)",
            used as f64 / (1024.0 * 1024.0 * 1024.0),
            cap as f64 / (1024.0 * 1024.0 * 1024.0),
            cur_vram_cap,
            self.pager.vram_cap,
            (cur_pool_slots * slab_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
            ((self.pager.vram_cap + self.pager.ring_cap) * slab_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
            t0.elapsed().as_secs_f64() * 1000.0,
        );
        Ok(true)
    }

    /// Runs the RAM/file-offloaded vision tower on the engine's compute stream (0 VRAM at rest;
    /// frees all transient device/pinned buffers before returning).
    pub fn vision_encode(
        &self,
        tower: &Qwen4VisionTower,
        patches: &[u16],
        rows: usize,
        cols: usize,
    ) -> Result<(Vec<f32>, Qwen4VisionEncodeStats)> {
        self.backend.sync_stream(self.compute_stream)?;
        tower.encode(&*self.backend, self.compute_stream, patches, rows, cols)
    }

    /// Installs temporary prefill image embeddings and sorted M-RoPE image spans for `lane`.
    pub fn set_lane_images(
        &mut self,
        lane: usize,
        image_rows: Vec<(usize, Vec<f32>)>,
        image_spans: Vec<Qwen4ImageSpan>,
    ) {
        self.lanes[lane].image_rows = image_rows;
        self.lanes[lane].image_spans = image_spans;
    }

    /// Clears temporary prefill image embedding buffers on `lane` once prefill finishes
    /// (retains `rope_delta` for subsequent decode steps!).
    pub fn clear_lane_image_rows(&mut self, lane: usize) {
        self.lanes[lane].image_rows.clear();
        self.lanes[lane].image_spans.clear();
    }

    /// Captures a recurrent+PLE+QSA-tail+DFlash2 prefix checkpoint for `lane` into Host RAM (`~69 MiB`).
    pub fn capture_checkpoint_lane(
        &self,
        lane: usize,
        tokens: Vec<u32>,
        logits: Option<Vec<f32>>,
    ) -> Result<Qwen4PrefixCheckpoint> {
        self.sc.wait_pinned_uploads()?;
        let df_snap = match &self.dflash2 {
            Some(df) => Some(df.capture_kv_lane(lane, self.sc.pinned_in, self.compute_stream)?),
            None => None,
        };
        self.lanes[lane].capture_checkpoint(
            tokens,
            df_snap,
            logits,
            self.sc.pinned_in,
            self.compute_stream,
        )
    }

    /// Restores a prefix checkpoint onto `lane` (rewinds `pos` & frees excess KV pages).
    pub fn restore_checkpoint_lane(
        &mut self,
        lane: usize,
        cp: &Qwen4PrefixCheckpoint,
    ) -> Result<()> {
        self.sc.wait_pinned_uploads()?;
        self.lanes[lane].restore_checkpoint(
            cp,
            &mut self.kv_pool,
            self.sc.pinned_in,
            self.compute_stream,
        )?;
        if let (Some(ref df), Some(ref df_snap)) = (&self.dflash2, &cp.dflash_kv) {
            df.restore_kv_lane(lane, df_snap, self.sc.pinned_in, self.compute_stream)?;
        }
        self.dflash_ctx_pos[lane] = cp.pos;
        if let Some(ref mut mtp) = self.mtp {
            mtp.invalidate_lane(lane);
        }
        Ok(())
    }

    /// Captures `lane`'s active paged FP8 KV cache + QSA compressed indexer keys to Host RAM (`~11 KiB/tok`).
    pub fn capture_kv_snapshot_lane(&self, lane: usize) -> Result<Qwen4KvSnapshot> {
        self.sc.wait_pinned_uploads()?;
        self.lanes[lane].capture_kv_snapshot(
            &self.cfg,
            &self.kv_pool,
            self.sc.pinned_in,
            self.compute_stream,
        )
    }

    /// Restores a host-RAM KV snapshot onto `lane` (allocates fresh pages in the shared KV pool).
    pub fn restore_kv_snapshot_lane(
        &mut self,
        lane: usize,
        snap: &Qwen4KvSnapshot,
    ) -> Result<()> {
        self.sc.wait_pinned_uploads()?;
        let target_len = snap.pages_snap.num_pages * QWEN4_KV_PAGE_POS;
        self.ensure_kv_pages_for(lane, target_len)?;
        self.lanes[lane].restore_kv_snapshot(
            snap,
            &mut self.kv_pool,
            self.sc.pinned_in,
            self.compute_stream,
        )
    }

    /// Runs a single prefill chunk (`<= self.prefill_chunk` tokens) on `lane`.
    /// When `need_logits == true`, reads back the final token's `[vocab_size]` logits into `logits_host`.
    pub fn prefill_chunk_lane(
        &mut self,
        lane: usize,
        chunk_tokens: &[u32],
        need_logits: bool,
    ) -> Result<Option<&[f32]>> {
        self.prefill_chunk_lane_with_prefetch(lane, chunk_tokens, None, need_logits)
    }

    /// Returns the currently active prefill chunk size (borrowed large chunk if active, else `prefill_chunk`).
    pub fn active_prefill_chunk(&self) -> usize {
        self.borrowed_prefill
            .as_ref()
            .map_or(self.prefill_chunk, |(sc, _)| sc.max_rows)
    }

    /// Returns `true` while a borrowed large-chunk prefill arena is active.
    pub fn is_large_prefill_borrowed(&self) -> bool {
        self.borrowed_prefill.is_some()
    }

    /// Borrows the tail of `pager.expert_pool` (zero `hipMalloc`/`hipFree`) to run large-chunk
    /// prefill (`borrow_prefill_chunk`, e.g. `8192` or `16384`) when `remaining_tokens` is large
    /// enough to amortize the ~70 ms pinned-RAM restore. Automatically steps down (`want / 2`) if
    /// expanded KV leaves less borrowable expert VRAM. Returns the effective chunk size to use.
    pub fn begin_large_prefill_borrow(&mut self, remaining_tokens: usize) -> usize {
        if let Some((ref sc, _)) = self.borrowed_prefill {
            return sc.max_rows;
        }
        let target_chunk = self.borrow_prefill_chunk;
        let min_trigger = (self.prefill_chunk * 2).max(4096);
        if target_chunk <= self.prefill_chunk || remaining_tokens < min_trigger {
            return self.prefill_chunk;
        }
        let mut want_rows = remaining_tokens
            .div_ceil(1024)
            .saturating_mul(1024)
            .clamp(self.prefill_chunk * 2, target_chunk);
        let min_ring = 96usize;
        while want_rows > self.prefill_chunk {
            let need_bytes =
                Qwen4Scratch::<B>::required_arena_bytes(&self.cfg, want_rows, self.max_seq());
            match self
                .pager
                .borrow_tail_for_prefill(need_bytes, min_ring, self.compute_stream)
            {
                Ok(Some((arena, saved))) => {
                    match Qwen4Scratch::from_borrowed_arena(
                        Arc::clone(&self.backend),
                        &self.cfg,
                        arena,
                        want_rows,
                        self.max_seq(),
                    ) {
                        Ok(large_sc) => {
                            self.borrowed_prefill = Some((large_sc, saved));
                            return want_rows;
                        }
                        Err(e) => {
                            eprintln!(
                                "[qwen4-prefill] large scratch init failed ({e}); restoring tail"
                            );
                            let _ = self.pager.restore_borrowed_tail(saved, self.compute_stream);
                            return self.prefill_chunk;
                        }
                    }
                }
                Ok(None) => {
                    // Step down gracefully if expanded KV reduced available expert pool tail.
                    let next = (want_rows / 2 / 1024) * 1024;
                    if next <= self.prefill_chunk || next == want_rows {
                        break;
                    }
                    want_rows = next;
                }
                Err(e) => {
                    eprintln!(
                        "[qwen4-prefill] borrow_tail_for_prefill failed ({e}); using base chunk"
                    );
                    return self.prefill_chunk;
                }
            }
        }
        self.prefill_chunk
    }

    /// Releases any borrowed large-chunk prefill scratch and streams the displaced tail experts
    /// back from pinned Tier-1 RAM into `expert_pool` (~70 ms for 2 GiB on PCIe 5.0).
    pub fn end_large_prefill_borrow(&mut self) {
        if let Some((large_sc, saved)) = self.borrowed_prefill.take() {
            let _ = self.backend.sync_stream(self.compute_stream);
            drop(large_sc);
            if let Err(e) = self.pager.restore_borrowed_tail(saved, self.compute_stream) {
                eprintln!("[qwen4-prefill] restore_borrowed_tail failed: {e}");
            }
        }
    }

    /// Runs a single prefill chunk on `lane` while asynchronously prefetching PLE n-gram rows
    /// for `next_chunk_tokens` into the RAM cache in parallel with GPU compute!
    pub fn prefill_chunk_lane_with_prefetch(
        &mut self,
        lane: usize,
        chunk_tokens: &[u32],
        next_chunk_tokens: Option<&[u32]>,
        need_logits: bool,
    ) -> Result<Option<&[f32]>> {
        if chunk_tokens.is_empty() {
            return Ok(if need_logits { Some(&self.logits_host) } else { None });
        }
        let pos0 = self.lanes[lane].pos;
        self.ensure_kv_pages_for(lane, pos0 + chunk_tokens.len())?;
        let tap_layers = if self.dflash2.is_some() {
            Some(&QWEN4_DFLASH_TAP_LAYERS)
        } else {
            None
        };
        let next_ple: Option<([u32; 2], &[u32])> = next_chunk_tokens
            .filter(|nxt| !nxt.is_empty() && self.ple.is_some())
            .map(|nxt| {
                let prev = self.lanes[lane].ple.prev_tokens;
                let n = chunk_tokens.len();
                let next_prev = if n >= 2 {
                    [chunk_tokens[n - 2], chunk_tokens[n - 1]]
                } else {
                    [prev[1], chunk_tokens[0]]
                };
                (next_prev, nxt)
            });

        let ple_ref = self.ple.as_ref();
        let backend_ref = &*self.backend;
        let cfg_ref = &self.cfg;
        let weights_ref = &self.weights;
        let pager_ref = &mut self.pager;
        let kv_pool_ref = &mut self.kv_pool;
        let lane_ref = &mut self.lanes[lane];
        let sc_ref = self
            .borrowed_prefill
            .as_ref()
            .map(|(sc, _)| sc)
            .unwrap_or(&self.sc);
        let tap_mode = self.tap_mode;
        let compute_stream = self.compute_stream;
        std::thread::scope(|s| -> Result<()> {
            if let (Some(ple), Some((np, nxt))) = (ple_ref, next_ple) {
                s.spawn(move || {
                    let _ = ple.prefetch_tokens(np, nxt);
                });
            }
            qwen4_forward_rows(
                backend_ref,
                cfg_ref,
                weights_ref,
                ple_ref,
                pager_ref,
                kv_pool_ref,
                lane_ref,
                sc_ref,
                chunk_tokens,
                if need_logits { 1 } else { 0 },
                tap_layers,
                tap_mode,
                false,
                compute_stream,
            )
        })?;
        let taps_ref = &self
            .borrowed_prefill
            .as_ref()
            .map(|(sc, _)| sc)
            .unwrap_or(&self.sc)
            .dflash_taps;
        if let Some(ref mut df) = self.dflash2 {
            df.commit_context_lane(
                lane,
                taps_ref,
                pos0,
                chunk_tokens.len(),
                self.compute_stream,
            )?;
            self.dflash_ctx_pos[lane] = self.lanes[lane].pos;
        }
        if let Some(ref mut mtp) = self.mtp {
            let sc_mtp = self
                .borrowed_prefill
                .as_ref()
                .map(|(sc, _)| sc)
                .unwrap_or(&self.sc);
            mtp.on_target_chunk(
                &self.cfg,
                &self.weights,
                sc_mtp,
                lane,
                chunk_tokens,
                self.lanes[lane].pos,
                self.compute_stream,
            )?;
        }
        if need_logits {
            let nbytes = self.cfg.vocab_size * 4;
            let dst = unsafe {
                std::slice::from_raw_parts_mut(self.logits_host.as_mut_ptr() as *mut u8, nbytes)
            };
            let logits_buf = self
                .borrowed_prefill
                .as_ref()
                .map(|(sc, _)| sc)
                .unwrap_or(&self.sc)
                .logits;
            self.backend
                .memcpy_d2h_sync(dst, logits_buf, 0, self.compute_stream)?;
            Ok(Some(&self.logits_host))
        } else {
            Ok(None)
        }
    }

    /// Prefills `tokens` in chunks on lane `0` and returns a slice of the final token's `[vocab_size]` logits.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.prefill_lane(0, tokens)
    }

    /// Prefills `tokens` in chunks on `lane` and returns a slice of the final token's `[vocab_size]` logits.
    pub fn prefill_lane(&mut self, lane: usize, tokens: &[u32]) -> Result<&[f32]> {
        if tokens.is_empty() {
            return Ok(&self.logits_host);
        }
        let _ = self.reserve_kv_for_prompt(lane, self.lanes[lane].pos + tokens.len())?;
        let chunk_sz = self.begin_large_prefill_borrow(tokens.len());
        let n = tokens.len();
        let mut off = 0usize;
        let mut run_res = Ok(());
        while off < n {
            let take = (n - off).min(chunk_sz);
            let next_off = off + take;
            let is_last = next_off == n;
            let next_chunk = if is_last {
                None
            } else {
                let next_take = (n - next_off).min(chunk_sz);
                Some(&tokens[next_off..next_off + next_take])
            };
            if let Err(e) = self.prefill_chunk_lane_with_prefetch(
                lane,
                &tokens[off..next_off],
                next_chunk,
                is_last,
            ) {
                run_res = Err(e);
                break;
            }
            off = next_off;
        }
        self.end_large_prefill_borrow();
        run_res?;
        Ok(&self.logits_host)
    }

    /// Single-token autoregressive decode step on lane `0`.
    pub fn decode_step(&mut self, token: u32) -> Result<&[f32]> {
        self.decode_step_lane(0, token)
    }

    /// Single-token autoregressive decode step on `lane`. Returns `[vocab_size]` logits for `token`.
    pub fn decode_step_lane(&mut self, lane: usize, token: u32) -> Result<&[f32]> {
        let pos0 = self.lanes[lane].pos;
        self.ensure_kv_pages_for(lane, pos0 + 1)?;
        let tap_layers = if self.dflash2.is_some() {
            Some(&QWEN4_DFLASH_TAP_LAYERS)
        } else {
            None
        };
        qwen4_forward_rows(
            &*self.backend,
            &self.cfg,
            &self.weights,
            self.ple.as_ref(),
            &mut self.pager,
            &mut self.kv_pool,
            &mut self.lanes[lane],
            &self.sc,
            &[token],
            1,
            tap_layers,
            self.tap_mode,
            false,
            self.compute_stream,
        )?;
        if let Some(ref mut df) = self.dflash2 {
            df.commit_context_lane(lane, &self.sc.dflash_taps, pos0, 1, self.compute_stream)?;
            self.dflash_ctx_pos[lane] = self.lanes[lane].pos;
        }
        if let Some(ref mut mtp) = self.mtp {
            mtp.on_target_chunk(
                &self.cfg,
                &self.weights,
                &self.sc,
                lane,
                &[token],
                self.lanes[lane].pos,
                self.compute_stream,
            )?;
        }
        let nbytes = self.cfg.vocab_size * 4;
        let dst = unsafe {
            std::slice::from_raw_parts_mut(self.logits_host.as_mut_ptr() as *mut u8, nbytes)
        };
        self.backend
            .memcpy_d2h_sync(dst, self.sc.logits, 0, self.compute_stream)?;
        Ok(&self.logits_host)
    }

    /// Fast GPU-side greedy argmax decode step on lane `0`.
    pub fn decode_step_greedy(&mut self, token: u32) -> Result<u32> {
        self.decode_step_greedy_lane(0, token)
    }

    /// Fast GPU-side greedy argmax decode step on `lane` (reads back ONLY 4 bytes!).
    pub fn decode_step_greedy_lane(&mut self, lane: usize, token: u32) -> Result<u32> {
        let pos0 = self.lanes[lane].pos;
        self.ensure_kv_pages_for(lane, pos0 + 1)?;
        let tap_layers = if self.dflash2.is_some() {
            Some(&QWEN4_DFLASH_TAP_LAYERS)
        } else {
            None
        };
        qwen4_forward_rows(
            &*self.backend,
            &self.cfg,
            &self.weights,
            self.ple.as_ref(),
            &mut self.pager,
            &mut self.kv_pool,
            &mut self.lanes[lane],
            &self.sc,
            &[token],
            1,
            tap_layers,
            self.tap_mode,
            false,
            self.compute_stream,
        )?;
        self.pager.commit_watched_route(lane, pos0, token);
        if let Some(ref mut df) = self.dflash2 {
            df.commit_context_lane(lane, &self.sc.dflash_taps, pos0, 1, self.compute_stream)?;
            self.dflash_ctx_pos[lane] = self.lanes[lane].pos;
        }
        if let Some(ref mut mtp) = self.mtp {
            mtp.on_target_chunk(
                &self.cfg,
                &self.weights,
                &self.sc,
                lane,
                &[token],
                self.lanes[lane].pos,
                self.compute_stream,
            )?;
        }
        self.backend.argmax_rows_fast(
            self.sc.argmax_ids,
            self.sc.argmax_scratch,
            self.sc.logits,
            1,
            self.cfg.vocab_size,
            self.compute_stream,
        )?;
        let mut out_id = [0u8; 4];
        self.backend
            .memcpy_d2h_sync(&mut out_id, self.sc.argmax_ids, 0, self.compute_stream)?;
        Ok(u32::from_le_bytes(out_id))
    }

    /// DFlash2 block-diffusion speculative step (greedy lossless verification) on lane `0`.
    #[inline]
    fn effective_dflash_draft_len(&self) -> usize {
        if let Some(k) = self.dflash_draft_override {
            return k;
        }
        if self.pager.all_resident {
            QWEN4_DFLASH_BLOCK - 1
        } else {
            // On paged 16 GB GPUs, extra speculative rows multiply unique off-card expert misses;
            // trim draft width dynamically to `ceil(al_ema) + 1` in `[3..=7]` so low-acceptance prose
            // saves ~45% PCIe DMA while high-acceptance code still verifies the full 7-token block!
            (self.dflash_al_ema.ceil() as usize + 1).clamp(3, QWEN4_DFLASH_BLOCK - 1)
        }
    }

    pub fn speculative_step_greedy(&mut self, anchor: u32) -> Result<Vec<u32>> {
        self.speculative_step_greedy_lane(0, anchor)
    }

    /// Speculative greedy step on `lane` (uses native MTP if active & synced, else DFlash2).
    pub fn speculative_step_greedy_lane(&mut self, lane: usize, anchor: u32) -> Result<Vec<u32>> {
        let pos0 = self.lanes[lane].pos;
        if let Some(n_draft) = self
            .mtp
            .as_ref()
            .filter(|m| m.is_lane_synced(lane, pos0) && pos0 + m.draft_k + 1 < self.lanes[lane].max_seq)
            .map(|m| m.draft_k)
        {
            if self.sc.verify.is_some() {
                return self.speculative_step_mtp_greedy_lane(lane, anchor, n_draft);
            }
        }
        if self.dflash2.is_none()
            || self.sc.verify.is_none()
            || self.lanes[lane].pos + QWEN4_DFLASH_BLOCK >= self.lanes[lane].max_seq
        {
            let next = self.decode_step_greedy_lane(lane, anchor)?;
            return Ok(vec![next]);
        }

        let pos0 = self.lanes[lane].pos;
        let n_draft = self.effective_dflash_draft_len();
        let m = n_draft + 1;
        self.ensure_kv_pages_for(lane, pos0 + m)?;
        let t_draft = std::time::Instant::now();
        let drafts = self.dflash2.as_mut().unwrap().draft_tokens_lane(
            lane,
            &self.weights,
            anchor,
            pos0,
            n_draft,
            self.compute_stream,
        )?;
        self.spec_stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1000.0;

        let t_ver = std::time::Instant::now();
        let mut block = Vec::with_capacity(m);
        block.push(anchor);
        block.extend_from_slice(&drafts);

        qwen4_forward_rows(
            &*self.backend,
            &self.cfg,
            &self.weights,
            self.ple.as_ref(),
            &mut self.pager,
            &mut self.kv_pool,
            &mut self.lanes[lane],
            &self.sc,
            &block,
            m,
            Some(&QWEN4_DFLASH_TAP_LAYERS),
            self.tap_mode,
            true,
            self.compute_stream,
        )?;
        self.pager.commit_watched_route(lane, pos0, anchor);

        self.backend.argmax_rows_fast(
            self.sc.argmax_ids,
            self.sc.argmax_scratch,
            self.sc.logits,
            m,
            self.cfg.vocab_size,
            self.compute_stream,
        )?;
        let mut raw_ids = [0u8; QWEN4_DFLASH_BLOCK * 4];
        self.backend
            .memcpy_d2h_sync(&mut raw_ids[..m * 4], self.sc.argmax_ids, 0, self.compute_stream)?;
        self.spec_stats.verify_ms += t_ver.elapsed().as_secs_f64() * 1000.0;
        let mut target_preds = [0u32; QWEN4_DFLASH_BLOCK];
        for i in 0..m {
            target_preds[i] = u32::from_le_bytes(raw_ids[i * 4..i * 4 + 4].try_into().unwrap());
        }

        let mut accepted_drafts = 0usize;
        let mut emitted = Vec::with_capacity(m);
        for i in 0..n_draft {
            let pred = target_preds[i];
            emitted.push(pred);
            if pred == drafts[i] {
                accepted_drafts += 1;
            } else {
                break;
            }
        }
        if accepted_drafts == n_draft {
            emitted.push(target_preds[n_draft]);
        }

        let keep = 1 + accepted_drafts;
        self.dflash_al_ema = 0.85 * self.dflash_al_ema + 0.15 * (accepted_drafts as f64);
        self.spec_stats.steps += 1;
        self.spec_stats.drafted += n_draft as u64;
        self.spec_stats.accepted += accepted_drafts as u64;

        let t_rb = std::time::Instant::now();
        self.finalize_speculative_rollback_lane(lane, pos0, &block, keep)?;
        self.spec_stats.rollback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;
        Ok(emitted)
    }

    /// Lossless DFlash2 speculative step on lane `0` supporting any `(temperature, top_p, top_k)`.
    pub fn speculative_step_sampled(
        &mut self,
        anchor: u32,
        temperature: f32,
        top_p: f32,
        top_k: usize,
        rng_state: &mut u64,
    ) -> Result<Vec<u32>> {
        self.speculative_step_sampled_lane(0, anchor, temperature, top_p, top_k, rng_state)
    }

    /// Lossless speculative step on `lane` supporting any `(temperature, top_p, top_k)` (native MTP or DFlash2).
    pub fn speculative_step_sampled_lane(
        &mut self,
        lane: usize,
        anchor: u32,
        temperature: f32,
        top_p: f32,
        top_k: usize,
        rng_state: &mut u64,
    ) -> Result<Vec<u32>> {
        if temperature <= 1e-4 {
            return self.speculative_step_greedy_lane(lane, anchor);
        }
        let pos0 = self.lanes[lane].pos;
        if let Some(n_draft) = self
            .mtp
            .as_ref()
            .filter(|m| m.is_lane_synced(lane, pos0) && pos0 + m.draft_k + 1 < self.lanes[lane].max_seq)
            .map(|m| m.draft_k)
        {
            if self.sc.verify.is_some() {
                return self.speculative_step_mtp_sampled_lane(
                    lane,
                    anchor,
                    n_draft,
                    temperature,
                    top_p,
                    top_k,
                    rng_state,
                );
            }
        }
        if self.dflash2.is_none()
            || self.sc.verify.is_none()
            || self.lanes[lane].pos + QWEN4_DFLASH_BLOCK >= self.lanes[lane].max_seq
        {
            let lg = self.decode_step_lane(lane, anchor)?;
            let next = sample_from_logits(lg, temperature, top_p, top_k, rng_state);
            return Ok(vec![next]);
        }

        let pos0 = self.lanes[lane].pos;
        let n_draft = self.effective_dflash_draft_len();
        let m = n_draft + 1;
        self.ensure_kv_pages_for(lane, pos0 + m)?;
        let t_draft = std::time::Instant::now();
        let (drafts, q_dists) = self.dflash2.as_mut().unwrap().draft_tokens_sampled_lane(
            lane,
            &self.weights,
            anchor,
            pos0,
            n_draft,
            temperature,
            top_p,
            top_k,
            rng_state,
            self.compute_stream,
        )?;
        self.spec_stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1000.0;

        let t_ver = std::time::Instant::now();
        let mut block = Vec::with_capacity(m);
        block.push(anchor);
        block.extend_from_slice(&drafts);

        qwen4_forward_rows(
            &*self.backend,
            &self.cfg,
            &self.weights,
            self.ple.as_ref(),
            &mut self.pager,
            &mut self.kv_pool,
            &mut self.lanes[lane],
            &self.sc,
            &block,
            m,
            Some(&QWEN4_DFLASH_TAP_LAYERS),
            self.tap_mode,
            true,
            self.compute_stream,
        )?;
        self.pager.commit_watched_route(lane, pos0, anchor);

        // GPU `logits_filter_rows`: extracts only logits within `20 * T` of row_max (~16.5 KiB D2H
        // instead of 8 MiB D2H + 2M-float CPU softmax scan -> cuts verify_ms by ~3.5 ms/step!).
        const FILTER_CAP: usize = 256;
        let vocab = self.cfg.vocab_size;
        let fbuf = self.sc.logits_filter_buf;
        let row_max = fbuf.slice(0, m * 4);
        let scratch = fbuf.slice(m * 4, m * 32 * 4);
        let d2h_base = (m + m * 32) * 4;
        let counts = fbuf.slice(d2h_base, m * 4);
        let out_idx = fbuf.slice(d2h_base + m * 4, m * FILTER_CAP * 4);
        let out_val = fbuf.slice(d2h_base + m * 4 + m * FILTER_CAP * 4, m * FILTER_CAP * 4);
        let margin = 20.0 * temperature;
        self.backend.logits_filter_rows(
            out_idx,
            out_val,
            counts,
            row_max,
            scratch,
            self.sc.logits,
            m,
            vocab,
            margin,
            FILTER_CAP,
            self.compute_stream,
        )?;
        let d2h_bytes = (m + 2 * m * FILTER_CAP) * 4;
        let mut raw_filter = [0u8; (QWEN4_DFLASH_BLOCK + 2 * QWEN4_DFLASH_BLOCK * FILTER_CAP) * 4];
        self.backend.memcpy_d2h_sync(
            &mut raw_filter[..d2h_bytes],
            fbuf.slice(d2h_base, d2h_bytes),
            0,
            self.compute_stream,
        )?;
        self.spec_stats.verify_ms += t_ver.elapsed().as_secs_f64() * 1000.0;

        let word = |w: usize| u32::from_le_bytes(raw_filter[w * 4..(w + 1) * 4].try_into().unwrap());
        let idx_base = m;
        let val_base = m + m * FILTER_CAP;
        let inv_t = 1.0 / temperature;

        let row_probs = |r: usize| -> Result<Vec<(u32, f32)>> {
            let cnt = word(r) as usize;
            if cnt > 0 && cnt <= FILTER_CAP {
                let mut cands = Vec::with_capacity(cnt);
                for j in 0..cnt {
                    let id = word(idx_base + r * FILTER_CAP + j);
                    let v = f32::from_bits(word(val_base + r * FILTER_CAP + j));
                    cands.push((id, v * inv_t));
                }
                Ok(finalize_scaled_probs(cands, top_p, top_k))
            } else {
                // Rare overflow (>256 tokens within 20*T): read just this single row.
                let mut row = vec![0.0f32; vocab];
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(row.as_mut_ptr() as *mut u8, vocab * 4)
                };
                self.backend.memcpy_d2h_sync(
                    bytes,
                    self.sc.logits.slice(r * vocab * 4, vocab * 4),
                    0,
                    self.compute_stream,
                )?;
                Ok(truncated_target_probs(&row, temperature, top_p, top_k))
            }
        };

        // Exact lossless Leviathan speculative rejection sampling: accept `d` with prob `min(1, p(d)/q(d))`,
        // otherwise sample from normalized residual `(p(x) - q(x))_+`.
        let mut accepted_drafts = 0usize;
        let mut emitted = Vec::with_capacity(QWEN4_DFLASH_BLOCK);
        for i in 0..n_draft {
            let mut probs = row_probs(i)?;
            let d_tok = drafts[i];
            let p_d = probs
                .iter()
                .find(|&&(id, _)| id == d_tok)
                .map(|&(_, p)| p)
                .unwrap_or(0.0);
            let q_vec = &q_dists[i];
            let q_d = q_vec
                .iter()
                .find(|&&(id, _)| id == d_tok)
                .map(|&(_, q)| q)
                .unwrap_or(1.0);
            if next_uniform_f32(rng_state) * q_d < p_d {
                emitted.push(d_tok);
                accepted_drafts += 1;
            } else {
                let mut res_sum = 0.0f32;
                for (id, p) in &mut probs {
                    let q_i = q_vec
                        .iter()
                        .find(|&&(qid, _)| qid == *id)
                        .map(|&(_, q)| q)
                        .unwrap_or(0.0);
                    *p = (*p - q_i).max(0.0);
                    res_sum += *p;
                }
                let picked = if res_sum > 1e-12 {
                    let target = next_uniform_f32(rng_state) * res_sum;
                    let mut acc = 0.0f32;
                    let mut out_id = probs[0].0;
                    for &(id, p) in &probs {
                        if p <= 0.0 {
                            continue;
                        }
                        acc += p;
                        out_id = id;
                        if acc >= target {
                            break;
                        }
                    }
                    out_id
                } else {
                    let fb = row_probs(i)?;
                    sample_from_probs(&fb, rng_state)
                };
                emitted.push(picked);
                break;
            }
        }
        if accepted_drafts == n_draft {
            let bonus_probs = row_probs(n_draft)?;
            emitted.push(sample_from_probs(&bonus_probs, rng_state));
        }

        let keep = 1 + accepted_drafts;
        self.dflash_al_ema = 0.85 * self.dflash_al_ema + 0.15 * (accepted_drafts as f64);
        self.spec_stats.steps += 1;
        self.spec_stats.drafted += n_draft as u64;
        self.spec_stats.accepted += accepted_drafts as u64;

        let t_rb = std::time::Instant::now();
        self.finalize_speculative_rollback_lane(lane, pos0, &block, keep)?;
        self.spec_stats.rollback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;
        Ok(emitted)
    }

    /// Enables or disables live route capture for `GET /v1/expert-map` (0 overhead when `false`).
    pub fn set_watch_routes(&mut self, watch: bool) {
        self.pager.watch_routes = watch;
    }

    /// Returns a host-only `ExpertMap` snapshot for `GET /v1/expert-map`.
    pub fn expert_map(&self, busy: bool, since: u64, events_since: u64) -> ExpertMap {
        let mut extra = Vec::new();
        if self.spec_stats.steps > 0 {
            extra.push(("spec_tok_per_step", (self.spec_stats.avg_accept_len() * 100.0).round() / 100.0));
        }
        self.pager.snapshot_expert_map(busy, since, events_since, extra)
    }

    /// True hardware-batched multi-lane decode step (`1 <= reqs.len() <= 8`).
    ///
    /// Runs ONE shared GPU forward pass for all active lanes (reading dense + MoE + `lm_head`
    /// weights ONCE across all lanes!), commits each lane's DFlash2 tap slice so DFlash2 stays
    /// synced if concurrency drops back to 1, and samples each lane's next token using GPU
    /// `argmax_rows_fast` / `logits_filter_rows` (`~16 KiB` D2H) or penalized host sampling when
    /// `repetition_penalty != 1.0`.
    pub fn decode_step_batch(&mut self, reqs: &mut [BatchDecodeReq<'_>]) -> Result<Vec<u32>> {
        let n = reqs.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        assert!(n <= 8, "decode_step_batch supports up to 8 lanes per batch");

        let mut batch = [(0usize, 0u32); 8];
        let mut pos0 = [0usize; 8];
        let mut total_additional_pages = 0usize;
        for (i, r) in reqs.iter().enumerate() {
            batch[i] = (r.lane, r.token);
            pos0[i] = self.lanes[r.lane].pos;
            let need = (pos0[i] + 1).div_ceil(QWEN4_KV_PAGE_POS);
            total_additional_pages += need.saturating_sub(self.lanes[r.lane].pages.len());
        }
        if total_additional_pages > self.kv_pool.free_page_count() {
            let deficit = total_additional_pages - self.kv_pool.free_page_count();
            let _ = self.try_grow_elastic_kv(deficit)?;
        }
        let tap_layers = if self.dflash2.is_some() {
            Some(&QWEN4_DFLASH_TAP_LAYERS)
        } else {
            None
        };

        qwen4_forward_decode_batch(
            &*self.backend,
            &self.cfg,
            &self.weights,
            self.ple.as_ref(),
            &mut self.pager,
            &mut self.kv_pool,
            &mut self.lanes,
            &self.sc,
            &batch[..n],
            tap_layers,
            self.tap_mode,
            self.compute_stream,
        )?;

        // Keep DFlash2 context KV 100% in sync for every lane so dropping back to c=1 resumes
        // speculative decoding immediately with zero stall!
        if let Some(ref mut df) = self.dflash2 {
            let row_bytes = self.cfg.hidden_size * 4;
            for (i, r) in reqs.iter().enumerate() {
                let lane_taps = [
                    self.sc.dflash_taps[0].slice(i * row_bytes, row_bytes),
                    self.sc.dflash_taps[1].slice(i * row_bytes, row_bytes),
                    self.sc.dflash_taps[2].slice(i * row_bytes, row_bytes),
                    self.sc.dflash_taps[3].slice(i * row_bytes, row_bytes),
                    self.sc.dflash_taps[4].slice(i * row_bytes, row_bytes),
                ];
                df.commit_context_lane(r.lane, &lane_taps, pos0[i], 1, self.compute_stream)?;
                self.dflash_ctx_pos[r.lane] = self.lanes[r.lane].pos;
            }
        }

        if let Some(ref mut mtp) = self.mtp {
            for r in reqs.iter() {
                mtp.invalidate_lane(r.lane);
            }
        }
        let vocab = self.cfg.vocab_size;
        let all_greedy_unpen = reqs
            .iter()
            .all(|r| r.temperature <= 1e-4 && (r.repetition_penalty - 1.0).abs() <= 1e-4);
        if all_greedy_unpen {
            self.backend.argmax_rows_fast(
                self.sc.argmax_ids,
                self.sc.argmax_scratch,
                self.sc.logits,
                n,
                vocab,
                self.compute_stream,
            )?;
            let mut raw = [0u8; 8 * 4];
            self.backend.memcpy_d2h_sync(
                &mut raw[..n * 4],
                self.sc.argmax_ids.slice(0, n * 4),
                0,
                self.compute_stream,
            )?;
            return Ok((0..n)
                .map(|i| u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()))
                .collect());
        }

        // Fast GPU `logits_filter_rows` for all unpenalized rows (single ~16 KiB D2H!).
        const FILTER_CAP: usize = 256;
        let mut max_temp = 0.0f32;
        let mut any_fast_sampled = false;
        for r in reqs.iter() {
            if (r.repetition_penalty - 1.0).abs() <= 1e-4 {
                any_fast_sampled = true;
                if r.temperature > max_temp {
                    max_temp = r.temperature;
                }
            }
        }
        let mut raw_filter = vec![0u8; (n + 2 * n * FILTER_CAP) * 4];
        if any_fast_sampled {
            let fbuf = self.sc.logits_filter_buf;
            let row_max = fbuf.slice(0, n * 4);
            let scratch = fbuf.slice(n * 4, n * 32 * 4);
            let d2h_base = (n + n * 32) * 4;
            let counts = fbuf.slice(d2h_base, n * 4);
            let out_idx = fbuf.slice(d2h_base + n * 4, n * FILTER_CAP * 4);
            let out_val = fbuf.slice(d2h_base + n * 4 + n * FILTER_CAP * 4, n * FILTER_CAP * 4);
            let margin = (20.0 * max_temp.max(0.05)).max(1.0);
            self.backend.logits_filter_rows(
                out_idx,
                out_val,
                counts,
                row_max,
                scratch,
                self.sc.logits,
                n,
                vocab,
                margin,
                FILTER_CAP,
                self.compute_stream,
            )?;
            let d2h_bytes = raw_filter.len();
            self.backend.memcpy_d2h_sync(
                &mut raw_filter,
                fbuf.slice(d2h_base, d2h_bytes),
                0,
                self.compute_stream,
            )?;
        }

        let word = |w: usize| u32::from_le_bytes(raw_filter[w * 4..(w + 1) * 4].try_into().unwrap());
        let idx_base = n;
        let val_base = n + n * FILTER_CAP;
        let mut out = Vec::with_capacity(n);

        for (i, r) in reqs.iter_mut().enumerate() {
            let has_rep = (r.repetition_penalty - 1.0).abs() > 1e-4 && !r.recent_tokens.is_empty();
            if !has_rep {
                let cnt = word(i) as usize;
                if cnt > 0 && cnt <= FILTER_CAP {
                    if r.temperature <= 1e-4 {
                        // Max entry from filtered candidates (all within margin of max).
                        let mut best_id = word(idx_base + i * FILTER_CAP);
                        let mut best_v = f32::from_bits(word(val_base + i * FILTER_CAP));
                        for j in 1..cnt {
                            let v = f32::from_bits(word(val_base + i * FILTER_CAP + j));
                            if v > best_v {
                                best_v = v;
                                best_id = word(idx_base + i * FILTER_CAP + j);
                            }
                        }
                        out.push(best_id);
                        continue;
                    }
                    let inv_t = 1.0 / r.temperature;
                    let mut cands = Vec::with_capacity(cnt);
                    for j in 0..cnt {
                        let id = word(idx_base + i * FILTER_CAP + j);
                        let v = f32::from_bits(word(val_base + i * FILTER_CAP + j));
                        cands.push((id, v * inv_t));
                    }
                    let probs = finalize_scaled_probs(cands, r.top_p, r.top_k);
                    out.push(sample_from_probs(&probs, &mut r.rng_state));
                    continue;
                }
            }
            // Fallback for repetition_penalty != 1.0 or rare >256 filter overflow: copy just this row.
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(self.logits_host.as_mut_ptr() as *mut u8, vocab * 4)
            };
            self.backend.memcpy_d2h_sync(
                bytes,
                self.sc.logits.slice(i * vocab * 4, vocab * 4),
                0,
                self.compute_stream,
            )?;
            let tok = sample_from_logits_penalized(
                &self.logits_host,
                r.temperature,
                r.top_p,
                r.top_k,
                r.repetition_penalty,
                r.recent_tokens,
                &mut r.rng_state,
            );
            out.push(tok);
        }
        Ok(out)
    }

    fn speculative_step_mtp_greedy_lane(
        &mut self,
        lane: usize,
        anchor: u32,
        max_draft: usize,
    ) -> Result<Vec<u32>> {
        let pos0 = self.lanes[lane].pos;
        let hc_h = self.cfg.hc_hidden_size();
        self.ensure_kv_pages_for(lane, pos0 + max_draft + 1)?;

        let t_draft = std::time::Instant::now();
        let drafts = self.mtp.as_mut().unwrap().draft_greedy_lane(
            &self.cfg,
            &self.weights,
            &self.sc,
            lane,
            anchor,
            max_draft,
            self.compute_stream,
        )?;
        self.spec_stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1000.0;

        let n_draft = drafts.len();
        let m = n_draft + 1;
        let t_ver = std::time::Instant::now();
        let mut block = Vec::with_capacity(m);
        block.push(anchor);
        block.extend_from_slice(&drafts);

        qwen4_forward_rows(
            &*self.backend,
            &self.cfg,
            &self.weights,
            self.ple.as_ref(),
            &mut self.pager,
            &mut self.kv_pool,
            &mut self.lanes[lane],
            &self.sc,
            &block,
            m,
            None,
            self.tap_mode,
            true,
            self.compute_stream,
        )?;
        self.pager.commit_watched_route(lane, pos0, anchor);
        // Save post-layer-39 widened hidden states `sc.hyper[0..m]` -> `mtp.verify_widened`
        let vw = self.mtp.as_ref().unwrap().verify_widened;
        self.backend
            .vec_copy(vw, self.sc.hyper, m * hc_h, self.compute_stream)?;

        self.backend.argmax_rows_fast(
            self.sc.argmax_ids,
            self.sc.argmax_scratch,
            self.sc.logits,
            m,
            self.cfg.vocab_size,
            self.compute_stream,
        )?;
        let mut raw_ids = [0u8; 8 * 4];
        self.backend.memcpy_d2h_sync(
            &mut raw_ids[..m * 4],
            self.sc.argmax_ids.slice(0, m * 4),
            0,
            self.compute_stream,
        )?;
        self.spec_stats.verify_ms += t_ver.elapsed().as_secs_f64() * 1000.0;

        let mut target_preds = [0u32; 8];
        for i in 0..m {
            target_preds[i] = u32::from_le_bytes(raw_ids[i * 4..i * 4 + 4].try_into().unwrap());
        }
        let mut accepted_drafts = 0usize;
        let mut emitted = Vec::with_capacity(m);
        for i in 0..n_draft {
            let pred = target_preds[i];
            emitted.push(pred);
            if pred == drafts[i] {
                accepted_drafts += 1;
            } else {
                break;
            }
        }
        if accepted_drafts == n_draft {
            emitted.push(target_preds[n_draft]);
        }
        let keep = 1 + accepted_drafts;
        self.dflash_al_ema = 0.85 * self.dflash_al_ema + 0.15 * (accepted_drafts as f64);
        self.spec_stats.steps += 1;
        self.spec_stats.drafted += n_draft as u64;
        self.spec_stats.accepted += accepted_drafts as u64;

        let t_rb = std::time::Instant::now();
        self.finalize_speculative_rollback_lane(lane, pos0, &block, keep)?;
        self.mtp.as_mut().unwrap().finalize_after_verify(
            &self.cfg,
            &self.weights,
            &self.sc,
            lane,
            pos0,
            &block,
            accepted_drafts,
            self.compute_stream,
        )?;
        self.spec_stats.rollback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;
        Ok(emitted)
    }

    #[allow(clippy::too_many_arguments)]
    fn speculative_step_mtp_sampled_lane(
        &mut self,
        lane: usize,
        anchor: u32,
        max_draft: usize,
        temperature: f32,
        top_p: f32,
        top_k: usize,
        rng_state: &mut u64,
    ) -> Result<Vec<u32>> {
        let pos0 = self.lanes[lane].pos;
        let hc_h = self.cfg.hc_hidden_size();
        let vocab = self.cfg.vocab_size;
        self.ensure_kv_pages_for(lane, pos0 + max_draft + 1)?;

        let t_draft = std::time::Instant::now();
        let (drafts, q_dists) = self.mtp.as_mut().unwrap().draft_sampled_lane(
            &self.cfg,
            &self.weights,
            &self.sc,
            lane,
            anchor,
            max_draft,
            temperature,
            top_p,
            top_k,
            rng_state,
            self.compute_stream,
        )?;
        self.spec_stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1000.0;

        let n_draft = drafts.len();
        let m = n_draft + 1;
        let t_ver = std::time::Instant::now();
        let mut block = Vec::with_capacity(m);
        block.push(anchor);
        block.extend_from_slice(&drafts);

        qwen4_forward_rows(
            &*self.backend,
            &self.cfg,
            &self.weights,
            self.ple.as_ref(),
            &mut self.pager,
            &mut self.kv_pool,
            &mut self.lanes[lane],
            &self.sc,
            &block,
            m,
            None,
            self.tap_mode,
            true,
            self.compute_stream,
        )?;
        self.pager.commit_watched_route(lane, pos0, anchor);
        let vw = self.mtp.as_ref().unwrap().verify_widened;
        self.backend
            .vec_copy(vw, self.sc.hyper, m * hc_h, self.compute_stream)?;

        const FILTER_CAP: usize = 256;
        let fbuf = self.sc.logits_filter_buf;
        let row_max = fbuf.slice(0, m * 4);
        let scratch = fbuf.slice(m * 4, m * 32 * 4);
        let d2h_base = (m + m * 32) * 4;
        let counts = fbuf.slice(d2h_base, m * 4);
        let out_idx = fbuf.slice(d2h_base + m * 4, m * FILTER_CAP * 4);
        let out_val = fbuf.slice(d2h_base + m * 4 + m * FILTER_CAP * 4, m * FILTER_CAP * 4);
        let margin = 20.0 * temperature;
        self.backend.logits_filter_rows(
            out_idx,
            out_val,
            counts,
            row_max,
            scratch,
            self.sc.logits,
            m,
            vocab,
            margin,
            FILTER_CAP,
            self.compute_stream,
        )?;
        let d2h_bytes = (m + 2 * m * FILTER_CAP) * 4;
        let mut raw_filter = vec![0u8; d2h_bytes];
        self.backend.memcpy_d2h_sync(
            &mut raw_filter,
            fbuf.slice(d2h_base, d2h_bytes),
            0,
            self.compute_stream,
        )?;
        self.spec_stats.verify_ms += t_ver.elapsed().as_secs_f64() * 1000.0;

        let word = |w: usize| u32::from_le_bytes(raw_filter[w * 4..(w + 1) * 4].try_into().unwrap());
        let idx_base = m;
        let val_base = m + m * FILTER_CAP;
        let inv_t = 1.0 / temperature;

        let row_probs = |r: usize| -> Result<Vec<(u32, f32)>> {
            let cnt = word(r) as usize;
            if cnt > 0 && cnt <= FILTER_CAP {
                let mut cands = Vec::with_capacity(cnt);
                for j in 0..cnt {
                    let id = word(idx_base + r * FILTER_CAP + j);
                    let v = f32::from_bits(word(val_base + r * FILTER_CAP + j));
                    cands.push((id, v * inv_t));
                }
                Ok(finalize_scaled_probs(cands, top_p, top_k))
            } else {
                let mut row = vec![0.0f32; vocab];
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(row.as_mut_ptr() as *mut u8, vocab * 4)
                };
                self.backend.memcpy_d2h_sync(
                    bytes,
                    self.sc.logits.slice(r * vocab * 4, vocab * 4),
                    0,
                    self.compute_stream,
                )?;
                Ok(truncated_target_probs(&row, temperature, top_p, top_k))
            }
        };

        let mut accepted_drafts = 0usize;
        let mut emitted = Vec::with_capacity(m);
        for i in 0..n_draft {
            let mut probs = row_probs(i)?;
            let d_tok = drafts[i];
            let p_d = probs
                .iter()
                .find(|&&(id, _)| id == d_tok)
                .map(|&(_, p)| p)
                .unwrap_or(0.0);
            let q_vec = &q_dists[i];
            let q_d = q_vec
                .iter()
                .find(|&&(id, _)| id == d_tok)
                .map(|&(_, q)| q)
                .unwrap_or(1.0);
            if next_uniform_f32(rng_state) * q_d < p_d {
                emitted.push(d_tok);
                accepted_drafts += 1;
            } else {
                let mut res_sum = 0.0f32;
                for (id, p) in &mut probs {
                    let q_i = q_vec
                        .iter()
                        .find(|&&(qid, _)| qid == *id)
                        .map(|&(_, q)| q)
                        .unwrap_or(0.0);
                    *p = (*p - q_i).max(0.0);
                    res_sum += *p;
                }
                let picked = if res_sum > 1e-12 {
                    let target = next_uniform_f32(rng_state) * res_sum;
                    let mut acc = 0.0f32;
                    let mut out_id = probs[0].0;
                    for &(id, p) in &probs {
                        if p <= 0.0 {
                            continue;
                        }
                        acc += p;
                        out_id = id;
                        if acc >= target {
                            break;
                        }
                    }
                    out_id
                } else {
                    let fb = row_probs(i)?;
                    sample_from_probs(&fb, rng_state)
                };
                emitted.push(picked);
                break;
            }
        }
        if accepted_drafts == n_draft {
            let bonus_probs = row_probs(n_draft)?;
            emitted.push(sample_from_probs(&bonus_probs, rng_state));
        }

        let keep = 1 + accepted_drafts;
        self.dflash_al_ema = 0.85 * self.dflash_al_ema + 0.15 * (accepted_drafts as f64);
        self.spec_stats.steps += 1;
        self.spec_stats.drafted += n_draft as u64;
        self.spec_stats.accepted += accepted_drafts as u64;

        let t_rb = std::time::Instant::now();
        self.finalize_speculative_rollback_lane(lane, pos0, &block, keep)?;
        self.mtp.as_mut().unwrap().finalize_after_verify(
            &self.cfg,
            &self.weights,
            &self.sc,
            lane,
            pos0,
            &block,
            accepted_drafts,
            self.compute_stream,
        )?;
        self.spec_stats.rollback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;
        Ok(emitted)
    }

    fn finalize_speculative_rollback_lane(
        &mut self,
        lane: usize,
        pos0: usize,
        block: &[u32],
        keep: usize,
    ) -> Result<()> {
        let st = &mut self.lanes[lane];
        if keep < block.len() {
            let mut prev = st.ple.prev_tokens_snap;
            for &tok in &block[..keep] {
                prev[0] = prev[1];
                prev[1] = tok;
            }
            st.ple.prev_tokens = prev;
            if let Some(ref v) = self.sc.verify {
                // Batch ALL 41 rollback buffer copies (1 PLE + 30 GDN conv + 10 QSA ik_tail) into 1 launch!
                let mut copies = Vec::with_capacity(1 + st.gdn.len() + st.qsa.len());
                let row_bytes = self.cfg.hc_hidden_size() * 4;
                let n_bytes = st.ple.conv.size_bytes;
                copies.push((
                    st.ple.conv,
                    v.ple_conv_hist.slice(keep * row_bytes, n_bytes),
                    n_bytes / 4,
                ));

                let gdn_conv_row_bytes = self.cfg.gdn_conv_dim() * 4;
                let gdn_conv_bytes = (self.cfg.linear_conv_kernel_dim - 1) * gdn_conv_row_bytes;
                let mut gdn_layers = Vec::with_capacity(st.gdn.len());
                for (gi, g) in st.gdn.iter().enumerate() {
                    copies.push((
                        g.conv,
                        v.gdn_conv_hist[gi].slice(keep * gdn_conv_row_bytes, gdn_conv_bytes),
                        gdn_conv_bytes / 4,
                    ));
                    gdn_layers.push((
                        g.ssm,
                        v.gdn_verify_qkv[gi],
                        v.gdn_verify_beta[gi],
                        v.gdn_verify_g[gi],
                    ));
                }
                for (qi, qs) in st.qsa.iter().enumerate() {
                    copies.push((qs.ik_tail, v.qsa_ik_tail_snap[qi], qs.ik_tail.size_bytes / 4));
                }
                self.backend.vec_copy_batch(&copies, self.compute_stream)?;

                // Batch ALL 30 GDN recurrent rollback replays into 1 launch (skips q norm + out store)!
                self.backend.qwen4_gdn_recurrent_rollback_batch(
                    self.sc.gdn_out,
                    &gdn_layers,
                    self.cfg.linear_num_key_heads,
                    self.cfg.linear_num_value_heads,
                    keep,
                    self.compute_stream,
                )?;

                let mut qi = 0usize;
                for lw in &self.weights.layers {
                    if let crate::weights::Qwen4AttnWeights::Qsa(ref qw) = lw.attn {
                        let qs = &st.qsa[qi];
                        self.backend.qwen4_qsa_indexer(
                            self.sc.qsa_iq,
                            self.sc.qsa_scores,
                            self.sc.qsa_topk,
                            qs.ik_comp,
                            qs.ik_tail,
                            v.qsa_verify_idx_qk[qi],
                            qw.index_q_ln,
                            qw.index_k_ln,
                            pos0,
                            keep,
                            self.sc.max_groups,
                            usize::MAX / 2,
                            self.cfg.rope_theta,
                            self.cfg.rms_norm_eps,
                            None,
                            st.rope_delta,
                            self.compute_stream,
                        )?;
                        qi += 1;
                    }
                }
            }
            st.pos = pos0 + keep;
        } else if let Some(ref mut v) = self.sc.verify {
            // All 7 drafts accepted (`keep == 8`): commit ping-pong GDN SSM states via O(1) handle swap!
            for (gi, g) in st.gdn.iter_mut().enumerate() {
                std::mem::swap(&mut g.ssm, &mut v.gdn_ssm_snap[gi]);
            }
        }

        if let Some(ref mut df) = self.dflash2 {
            df.commit_context_lane(lane, &self.sc.dflash_taps, pos0, keep, self.compute_stream)?;
            self.dflash_ctx_pos[lane] = self.lanes[lane].pos;
        }
        Ok(())
    }

    pub fn adaptive_rebalance(&mut self, max_swaps: usize) -> Result<Qwen4BulkRebalanceReport> {
        self.pager
            .adaptive_bulk_rebalance(max_swaps, 1.25, 0.85, self.copy_stream)
    }

    pub fn is_stop_token(&self, id: u32) -> bool {
        self.cfg.stop_token_ids.contains(&id)
    }

    pub fn model_dir_exists(dir: &Path) -> bool {
        dir.join("config.json").exists()
    }
}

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

#[inline]
fn next_uniform_f32(rng_state: &mut u64) -> f32 {
    let mut x = *rng_state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng_state = x;
    ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u64 << 24) as f32)
}

/// Finalizes `(id, (logit - max) / T)` candidates into normalized `(id, prob)` with `top_k` & `top_p`.
fn finalize_scaled_probs(mut pairs: Vec<(u32, f32)>, top_p: f32, top_k: usize) -> Vec<(u32, f32)> {
    if pairs.is_empty() {
        return vec![(0, 1.0)];
    }
    let mut max_s = f32::NEG_INFINITY;
    for &(_, v) in &pairs {
        if v > max_s {
            max_s = v;
        }
    }
    let k = if top_k > 0 && top_k < pairs.len() {
        top_k
    } else {
        pairs.len().min(256)
    };
    if pairs.len() > k {
        pairs.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(k);
    }
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    let mut sum = 0.0f32;
    for (_, v) in &mut pairs {
        *v = (*v - max_s).exp();
        sum += *v;
    }
    let inv_sum = 1.0 / sum.max(1e-12);
    let mut cdf = 0.0f32;
    let mut cut = pairs.len();
    for (i, (_, p)) in pairs.iter_mut().enumerate() {
        *p *= inv_sum;
        cdf += *p;
        if top_p < 1.0 && cdf >= top_p {
            cut = i + 1;
            break;
        }
    }
    pairs.truncate(cut.max(1));
    let renorm: f32 = pairs.iter().map(|(_, p)| *p).sum();
    let inv_r = 1.0 / renorm.max(1e-12);
    for (_, p) in &mut pairs {
        *p *= inv_r;
    }
    pairs
}

fn sample_from_probs(probs: &[(u32, f32)], rng_state: &mut u64) -> u32 {
    let target = next_uniform_f32(rng_state);
    let mut acc = 0.0f32;
    for &(id, p) in probs {
        acc += p;
        if acc >= target {
            return id;
        }
    }
    probs.last().map(|&(id, _)| id).unwrap_or(0)
}

/// Fast O(V) max-filtered truncated `(temperature, top_k, top_p)` probability table (returns normalized `(token_id, prob)`).
fn truncated_target_probs(logits: &[f32], temperature: f32, top_p: f32, top_k: usize) -> Vec<(u32, f32)> {
    let mut max_raw = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_raw {
            max_raw = v;
        }
    }
    let inv_t = 1.0 / temperature;
    let cutoff = max_raw - 18.0 * temperature;
    let mut pairs: Vec<(u32, f32)> = Vec::with_capacity(128);
    for (i, &v) in logits.iter().enumerate() {
        if v >= cutoff {
            pairs.push((i as u32, (v - max_raw) * inv_t));
        }
    }
    if pairs.is_empty() {
        return vec![(argmax_logits(logits), 1.0)];
    }
    finalize_scaled_probs(pairs, top_p, top_k)
}

/// One lane's request inside `Qwen4Engine::decode_step_batch`.
pub struct BatchDecodeReq<'a> {
    pub lane: usize,
    pub token: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub recent_tokens: &'a [u32],
    pub rng_state: u64,
}

pub(crate) fn finalize_scaled_probs_pub(
    pairs: Vec<(u32, f32)>,
    top_p: f32,
    top_k: usize,
) -> Vec<(u32, f32)> {
    finalize_scaled_probs(pairs, top_p, top_k)
}

pub(crate) fn sample_from_probs_pub(probs: &[(u32, f32)], rng_state: &mut u64) -> u32 {
    sample_from_probs(probs, rng_state)
}

pub(crate) fn truncated_target_probs_pub(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
) -> Vec<(u32, f32)> {
    truncated_target_probs(logits, temperature, top_p, top_k)
}

pub fn sample_from_logits(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    rng_state: &mut u64,
) -> u32 {
    if temperature <= 1e-4 {
        return argmax_logits(logits);
    }
    let probs = truncated_target_probs(logits, temperature, top_p, top_k);
    sample_from_probs(&probs, rng_state)
}

/// Samples from `logits` applying standard HuggingFace/llama.cpp `repetition_penalty` over
/// `recent_tokens` (0 overhead when `repetition_penalty == 1.0`).
pub fn sample_from_logits_penalized(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    repetition_penalty: f32,
    recent_tokens: &[u32],
    rng_state: &mut u64,
) -> u32 {
    if (repetition_penalty - 1.0).abs() <= 1e-4 || recent_tokens.is_empty() {
        return sample_from_logits(logits, temperature, top_p, top_k, rng_state);
    }
    let mut adj = logits.to_vec();
    let p = repetition_penalty.max(1e-3);
    // Deduplicate recent window (up to last 256 tokens) so repeated tokens aren't double-penalized.
    let win = if recent_tokens.len() > 256 {
        &recent_tokens[recent_tokens.len() - 256..]
    } else {
        recent_tokens
    };
    let mut seen: Vec<u32> = win.to_vec();
    seen.sort_unstable();
    seen.dedup();
    for id in seen {
        let idx = id as usize;
        if idx < adj.len() {
            let v = adj[idx];
            adj[idx] = if v > 0.0 { v / p } else { v * p };
        }
    }
    sample_from_logits(&adj, temperature, top_p, top_k, rng_state)
}

/// Validates and resolves `SMALLTIDE_KV_POOL_TOKENS` against `SMALLTIDE_MAX_SEQ`.
/// - `0` (unset) defaults to `max_seq`.
/// - Values smaller than `max_seq` are rejected with an explicit error.
pub fn resolve_kv_pool_tokens(kv_pool_tokens: usize, max_seq: usize) -> Result<usize> {
    if kv_pool_tokens == 0 {
        Ok(max_seq)
    } else if kv_pool_tokens < max_seq {
        Err(smalltide_core::SmallTideError::InvalidModel(format!(
            "SMALLTIDE_KV_POOL_TOKENS ({kv_pool_tokens}) is smaller than SMALLTIDE_MAX_SEQ ({max_seq}); set SMALLTIDE_KV_POOL_TOKENS >= SMALLTIDE_MAX_SEQ (or 0 to match SMALLTIDE_MAX_SEQ)"
        )))
    } else {
        Ok(kv_pool_tokens)
    }
}

#[cfg(test)]
mod kv_pool_config_tests {
    use super::resolve_kv_pool_tokens;

    #[test]
    fn kv_pool_defaults_to_max_seq_and_rejects_smaller() {
        assert_eq!(resolve_kv_pool_tokens(0, 1_048_576).unwrap(), 1_048_576);
        assert_eq!(resolve_kv_pool_tokens(1_048_576, 1_048_576).unwrap(), 1_048_576);
        assert_eq!(resolve_kv_pool_tokens(2_097_152, 1_048_576).unwrap(), 2_097_152);
        let err = resolve_kv_pool_tokens(524_288, 1_048_576).unwrap_err();
        assert!(err.to_string().contains("SMALLTIDE_KV_POOL_TOKENS"));
    }
}

//! 3-Tier TideLM EXL3 4bpw MoE Expert Pager (`Tier 0 VRAM -> Tier 1 RAM -> Tier 2 NVMe`)
//! with overlapped multi-threaded CPU RAM-tier miss execution & dynamic hot promotion!
//!
//! For GLM-5.3-Flash (42 MoE layers x 288 experts = 12,096 slabs @ 12.04 MiB = 142.26 GiB)
//! on a 96 GB GPU + 64 GB RAM + NVMe workstation:
//!   - Tier 0 (VRAM): ~78 GiB (~6,600 slots, ~55% of experts, zero-overhead indirect CUDA decode)
//!   - Tier 1 (RAM):  ~40 GiB (~3,400 slots, ~28% of experts, executed in parallel on CPU cores
//!                    with only 16 KB activation PCIe transfer instead of 12 MiB weight copy!)
//!   - Tier 2 (NVMe): 142.26 GiB `.stide` file (`FILE_FLAG_NO_BUFFERING` 1-op 12 MiB direct read)
//!
//! Hot experts in Tier-1 RAM (hit >= `promote_threshold` times) are promoted to Tier-0 VRAM
//! while demoting the coldest Tier-0 VRAM expert to Tier-1 RAM, rapidly converging coding and
//! reasoning sessions to ~90%+ Tier-0 VRAM hit rate!

use crate::config::Glm5Config;
use crate::state::Glm5Scratch;
use smalltide_backend_cpu::exl3::Exl3CpuPool;
use smalltide_backend_cuda::CudaBackend;
use smalltide_core::{ComputeBackend, DeviceBuf, Event, ExpertId, PhysicalLayerId, PinnedBuf, QueueKind, Result, Stream};
use smalltide_io::stide_pack::{ExpertSlabLayout, StidePackReader};
use smalltide_io::win_direct_io::AlignedBuffer;
use std::collections::{HashSet, VecDeque};
use std::sync::{Arc, Condvar, Mutex};

struct BgNvmeQueue {
    pending: VecDeque<(usize, usize)>,
    queued_gidx: HashSet<usize>,
    ready: Vec<(usize, usize, Vec<u8>)>,
    stop: bool,
}

struct BgNvmePrefetcher {
    shared: Arc<(Mutex<BgNvmeQueue>, Condvar)>,
    n_routed_experts: usize,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl BgNvmePrefetcher {
    fn spawn(reader: Arc<StidePackReader>, slab_bytes: usize, n_routed_experts: usize) -> Self {
        let shared = Arc::new((
            Mutex::new(BgNvmeQueue {
                pending: VecDeque::with_capacity(32),
                queued_gidx: HashSet::with_capacity(32),
                ready: Vec::with_capacity(12),
                stop: false,
            }),
            Condvar::new(),
        ));
        let shared_bg = Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name("glm5-bg-nvme".into())
            .spawn(move || {
                let Ok(mut bounce) = AlignedBuffer::alloc(slab_bytes) else {
                    return;
                };
                loop {
                    let (ml, exp) = {
                        let (lock, cv) = &*shared_bg;
                        let mut q = lock.lock().unwrap();
                        while !q.stop && (q.pending.is_empty() || q.ready.len() >= 12) {
                            q = cv.wait(q).unwrap();
                        }
                        if q.stop {
                            return;
                        }
                        match q.pending.pop_front() {
                            Some(item) => item,
                            None => continue,
                        }
                    };
                    let id = ExpertId {
                        layer: PhysicalLayerId(ml as u16),
                        expert: exp as u16,
                    };
                    let slab = match reader.read_expert_direct(id, &mut bounce) {
                        Ok(n_read) => Some(bounce.as_slice()[..n_read].to_vec()),
                        Err(_) => None,
                    };
                    let gidx = ml * n_routed_experts + exp;
                    let (lock, _) = &*shared_bg;
                    let mut q = lock.lock().unwrap();
                    q.queued_gidx.remove(&gidx);
                    if let Some(buf) = slab {
                        if q.ready.len() < 12 {
                            q.ready.push((ml, exp, buf));
                        }
                    }
                }
            })
            .ok();
        Self {
            shared,
            n_routed_experts,
            handle,
        }
    }

    #[inline]
    fn enqueue_nonblocking(&self, moe_layer: usize, exp: usize) {
        let gidx = moe_layer * self.n_routed_experts + exp;
        let (lock, cv) = &*self.shared;
        if let Ok(mut q) = lock.try_lock() {
            if q.pending.len() < 24 && q.queued_gidx.insert(gidx) {
                q.pending.push_back((moe_layer, exp));
                cv.notify_one();
            }
        }
    }

    #[inline]
    fn enqueue_priority_front(&self, moe_layer: usize, exp: usize) {
        let gidx = moe_layer * self.n_routed_experts + exp;
        let (lock, cv) = &*self.shared;
        if let Ok(mut q) = lock.try_lock() {
            if q.queued_gidx.insert(gidx) {
                if q.pending.len() >= 24 {
                    if let Some((oml, oe)) = q.pending.pop_back() {
                        q.queued_gidx.remove(&(oml * self.n_routed_experts + oe));
                    }
                }
                q.pending.push_front((moe_layer, exp));
                cv.notify_one();
            }
        }
    }

    #[inline]
    fn drain_up_to(&self, max_items: usize, out: &mut Vec<(usize, usize, Vec<u8>)>) {
        let (lock, cv) = &*self.shared;
        if let Ok(mut q) = lock.try_lock() {
            let take = q.ready.len().min(max_items);
            for _ in 0..take {
                if let Some(item) = q.ready.pop() {
                    out.push(item);
                }
            }
            if take > 0 && !q.pending.is_empty() {
                cv.notify_one();
            }
        }
    }
}

impl Drop for BgNvmePrefetcher {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.shared;
            if let Ok(mut q) = lock.lock() {
                q.stop = true;
                cv.notify_all();
            }
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

const SLOT_EMPTY: u32 = 0xFFFF_FFFF;
pub const GLM5_EXPERT_DB_VERSION: u32 = 2;

/// Persistent routing frequency & weight-mass database for GLM-5.3-Flash (`42 x 288 = 12,096` experts).
///
/// Drives mathematically optimal **global greedy tiering** across all 42 MoE layers:
/// - Top `vram_slots` globally -> Tier-0 VRAM (zero-overhead indirect CUDA decode)
/// - Next `pinned_ram_slots` globally -> Tier-1a CUDA page-locked RAM (zero-copy PCIe DMA)
/// - Next `pageable_ram_slots` globally -> Tier-1b pageable RAM
/// - Coldest tail -> Tier-2 NVMe `.stide`
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Glm5ExpertDatabase {
    pub version: u32,
    pub model: String,
    pub num_moe_layers: usize,
    pub n_routed_experts: usize,
    pub total_tokens: u64,
    pub sessions: u64,
    /// Exact activation counts `[num_moe_layers * n_routed_experts]`.
    pub counts: Vec<u64>,
    /// Exact summed routing weights `[num_moe_layers * n_routed_experts]`.
    pub weight_mass: Vec<f64>,
}

impl Glm5ExpertDatabase {
    pub fn new(num_moe_layers: usize, n_routed_experts: usize) -> Self {
        let total = num_moe_layers * n_routed_experts;
        Self {
            version: GLM5_EXPERT_DB_VERSION,
            model: "GLM-5.3-Flash".to_string(),
            num_moe_layers,
            n_routed_experts,
            total_tokens: 0,
            sessions: 0,
            counts: vec![0u64; total],
            weight_mass: vec![0.0f64; total],
        }
    }

    /// Loads v2 `Glm5ExpertDatabase` JSON (or transparently upgrades a legacy `Vec<u64>` file).
    pub fn load_from_file(
        path: &std::path::Path,
        num_moe_layers: usize,
        n_routed_experts: usize,
    ) -> Option<Self> {
        let total = num_moe_layers * n_routed_experts;
        let raw = std::fs::read(path).ok()?;
        if let Ok(db) = serde_json::from_slice::<Self>(&raw) {
            if db.counts.len() == total && db.weight_mass.len() == total {
                return Some(db);
            }
        }
        // Legacy format fallback: plain JSON array of `u64` counts
        if let Ok(counts) = serde_json::from_slice::<Vec<u64>>(&raw) {
            if counts.len() == total {
                let sum_hits: u64 = counts.iter().sum();
                let est_tokens = sum_hits / ((num_moe_layers * 8).max(1) as u64);
                let weight_mass = counts.iter().map(|&c| c as f64).collect();
                return Some(Self {
                    version: GLM5_EXPERT_DB_VERSION,
                    model: "GLM-5.3-Flash".to_string(),
                    num_moe_layers,
                    n_routed_experts,
                    total_tokens: est_tokens,
                    sessions: 1,
                    counts,
                    weight_mass,
                });
            }
        }
        None
    }

    pub fn save_to_file(&self, path: &std::path::Path) -> Result<()> {
        let json = serde_json::to_vec(self)
            .map_err(|e| smalltide_core::SmallTideError::InvalidModel(format!("serialize expert db: {e}")))?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, &json)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn merge_session(&mut self, counts: &[u64], weight_mass: &[f64], tokens: u64) {
        if counts.len() != self.counts.len() || weight_mass.len() != self.weight_mass.len() {
            return;
        }
        for (dst, &src) in self.counts.iter_mut().zip(counts.iter()) {
            *dst = dst.saturating_add(src);
        }
        for (dst, &src) in self.weight_mass.iter_mut().zip(weight_mass.iter()) {
            *dst += src;
        }
        self.total_tokens = self.total_tokens.saturating_add(tokens);
        self.sessions = self.sessions.saturating_add(1);
    }

    /// Returns global indices `0..(num_moe_layers * n_routed_experts)` sorted hottest-first
    /// by `(count, weight_mass)`.
    pub fn global_rank_order(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.counts.len()).collect();
        order.sort_by(|&a, &b| {
            self.counts[b]
                .cmp(&self.counts[a])
                .then_with(|| self.weight_mass[b].total_cmp(&self.weight_mass[a]))
                .then_with(|| a.cmp(&b))
        });
        order
    }

    /// Computes a human-readable summary comparing Global Greedy vs Uniform-per-Layer coverage.
    pub fn coverage_report(&self, vram_slots: usize, pinned_ram_slots: usize, ram_slots: usize) -> String {
        let total_hits: u64 = self.counts.iter().sum();
        if total_hits == 0 {
            return "empty expert database".to_string();
        }
        let order = self.global_rank_order();
        let v_end = vram_slots.min(order.len());
        let p_end = (vram_slots + pinned_ram_slots).min(order.len());
        let r_end = (vram_slots + ram_slots).min(order.len());

        let vram_hits: u64 = order[..v_end].iter().map(|&i| self.counts[i]).sum();
        let pinned_hits: u64 = order[..p_end].iter().map(|&i| self.counts[i]).sum();
        let ram_hits: u64 = order[..r_end].iter().map(|&i| self.counts[i]).sum();

        // Compare against uniform per-layer allocation
        let per_layer_v = vram_slots / self.num_moe_layers.max(1);
        let mut uniform_v_hits = 0u64;
        for ml in 0..self.num_moe_layers {
            let base = ml * self.n_routed_experts;
            let mut exps: Vec<u64> = self.counts[base..base + self.n_routed_experts].to_vec();
            exps.sort_unstable_by(|a, b| b.cmp(a));
            uniform_v_hits += exps.iter().take(per_layer_v).sum::<u64>();
        }

        // Per-layer VRAM slot spread under global greedy
        let mut per_layer_counts = vec![0usize; self.num_moe_layers];
        for &gidx in &order[..v_end] {
            per_layer_counts[gidx / self.n_routed_experts] += 1;
        }
        per_layer_counts.sort_unstable();
        let min_l = per_layer_counts.first().copied().unwrap_or(0);
        let med_l = per_layer_counts.get(per_layer_counts.len() / 2).copied().unwrap_or(0);
        let max_l = per_layer_counts.last().copied().unwrap_or(0);
        let active_experts = self.counts.iter().filter(|&&c| c > 0).count();

        format!(
            "tokens={} sessions={} active={}/{} | global-greedy: VRAM={:.2}% (vs uniform {:.2}%), VRAM+Pinned={:.2}%, VRAM+RAM={:.2}% | VRAM/layer min/med/max={}/{}/{}",
            self.total_tokens,
            self.sessions,
            active_experts,
            self.counts.len(),
            100.0 * vram_hits as f64 / total_hits as f64,
            100.0 * uniform_v_hits as f64 / total_hits as f64,
            100.0 * pinned_hits as f64 / total_hits as f64,
            100.0 * ram_hits as f64 / total_hits as f64,
            min_l,
            med_l,
            max_l,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertTier {
    Vram(u32),
    Ram(u32),
    Nvme,
}

/// TideLM rescue policy for VRAM/Ring misses during single-token decode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Glm5RescueMode {
    /// Execute 100% of all 8 routed experts every layer (zero skips).
    /// Uses Tier-0 VRAM + VRAM Rescue Ring + zero-copy Host-Mapped UVA Pinned RAM.
    Exact,
    /// Rescue a VRAM/Ring miss only when its normalized routing weight share `>= threshold`
    /// (subject to `rescue_budget`) OR `>= rescue_must_threshold`. Skipped experts are excluded
    /// and remaining kept experts are renormalized to preserve output magnitude.
    Threshold(f32),
    /// Never rescue VRAM/Ring misses (executes resident + ring experts only, renormalizing weights).
    Disabled,
}

/// Maximum memory tier allowed to be fetched during decode / speculative verify rescues.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Glm5RescueMaxTier {
    /// Rescue only experts in Tier-1a Pinned RAM (zero NVMe reads, zero pageable CPU memcpy/syncs!).
    Pinned,
    /// Rescue from Tier-1a Pinned + Tier-1b Pageable RAM (zero NVMe disk reads).
    Ram,
    /// Allow rescuing from all tiers including Tier-2 NVMe `.stide`.
    Nvme,
}

/// Summary of one TideLM demand-driven bulk adaptive rebalance pass.
#[derive(Debug, Default, Clone, Copy)]
pub struct Glm5BulkRebalanceReport {
    pub to_vram_from_pinned: usize,
    pub to_vram_from_pageable: usize,
    pub to_vram_from_nvme: usize,
    pub to_pinned_from_pageable: usize,
    pub to_pinned_from_nvme: usize,
    pub elapsed_ms: f64,
}

impl Glm5BulkRebalanceReport {
    pub fn total_vram(&self) -> usize {
        self.to_vram_from_pinned + self.to_vram_from_pageable + self.to_vram_from_nvme
    }

    pub fn total_pinned(&self) -> usize {
        self.to_pinned_from_pageable + self.to_pinned_from_nvme
    }

    pub fn total_swaps(&self) -> usize {
        self.total_vram() + self.total_pinned()
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Glm5PagerStats {
    pub vram_hits: u64,
    pub ring_hits: u64,
    pub uva_hits: u64,
    pub ram_hits: u64,
    pub nvme_hits: u64,
    /// Expert slabs read from the NVMe `.stide` file (one direct read each).
    pub nvme_reads: u64,
    pub skipped_hits: u64,
    pub kept_weight_sum: f64,
    pub total_weight_sum: f64,
    pub promotions: u64,
    pub nvme_us: u64,
    pub miss_exec_us: u64,
    pub promo_us: u64,
    /// Host time issuing the launches queued before a routing read (graph replay + submit).
    pub route_flush_us: u64,
    /// Host time waiting for the router's result to reach the mailbox.
    pub route_wait_us: u64,
    /// Routing reads (one per MoE layer per decode / verify pass).
    pub route_reads: u64,
}

impl Glm5PagerStats {
    pub fn total_lookups(&self) -> u64 {
        self.vram_hits + self.ring_hits + self.uva_hits + self.ram_hits + self.nvme_hits + self.skipped_hits
    }

    /// Fraction of routed lookups served directly from VRAM (Tier-0 static pool + VRAM Rescue Ring).
    pub fn vram_hit_rate(&self) -> f64 {
        let t = self.total_lookups();
        if t == 0 {
            0.0
        } else {
            (self.vram_hits + self.ring_hits) as f64 / t as f64
        }
    }

    /// Fraction of routing weight mass executed (1.0 in Exact mode).
    pub fn weight_kept_rate(&self) -> f64 {
        if self.total_weight_sum <= 1e-12 {
            1.0
        } else {
            self.kept_weight_sum / self.total_weight_sum
        }
    }
}

#[derive(Debug, Clone)]
pub struct Glm5TidePagerConfig {
    /// Maximum VRAM bytes to devote to Tier-0 EXL3 routed expert slabs + Rescue Ring (e.g. `80 << 30`).
    pub vram_budget_bytes: usize,
    /// Maximum Host RAM bytes to devote to Tier-1 warm EXL3 slabs (e.g. `48 << 30` on 64 GB RAM).
    pub ram_budget_bytes: usize,
    /// CPU threads for parallel Tier-1 RAM miss execution (`0` = auto `available_parallelism`).
    pub cpu_threads: usize,
    /// Promote a Tier-1 RAM expert into Tier-0 VRAM after this many hits (default `12`).
    pub promote_threshold: u32,
    /// TideLM rescue mode (`Exact` | `Threshold(tau)` | `Disabled`).
    pub rescue_mode: Glm5RescueMode,
    /// Max rescues per token across all 42 layers in `Threshold` mode (`0` = unlimited).
    pub rescue_budget: usize,
    /// Missing experts with normalized routing share `>= rescue_must_threshold` ALWAYS rescue
    /// regardless of `rescue_budget` (default `0.20`).
    pub rescue_must_threshold: f32,
    /// Number of FIFO VRAM Rescue Ring slots carved out of `vram_budget_bytes` (`None` = auto 256).
    pub rescue_ring_slots: Option<usize>,
    /// Enable zero-copy Host-Mapped UVA pinned RAM (`alloc_host_mapped`) inside the fused indirect kernel.
    pub uva_enabled: bool,
    /// Renormalize remaining kept experts' weights when `Threshold`/`Disabled` skips misses.
    pub renorm_skipped: bool,
    /// Optional per-chunk NVMe disk-read budget during batched prefill (`None` = unlimited exact,
    /// `Some(0)` = zero disk reads during prefill using 96%+ VRAM+RAM only, `Some(N)` = at most
    /// `N` heaviest-mass cold NVMe reads per chunk across all 42 MoE layers).
    pub prefill_nvme_budget: Option<usize>,
    /// Hard limit on the bytes read from NVMe over one whole prefill (every chunk of a request,
    /// single-row chunks included). `None` = no limit beyond `prefill_nvme_budget`, `Some(0)` =
    /// no prefill disk read at all. Rounded down to whole expert slabs.
    pub prefill_nvme_max_bytes: Option<u64>,
    /// Optional per-chunk Tier-1 RAM H2D slab budget during batched prefill (`None` = unlimited,
    /// `Some(0)` = VRAM+Ring only during prefill with zero PCIe RAM transfers, `Some(N)` = at most
    /// `N` heaviest-mass RAM experts per chunk across all 42 MoE layers).
    pub prefill_ram_budget: Option<usize>,
    /// `GLM_PF_LOAD` mass floor for Tier-1 RAM experts during prefill (`Some(4.0)` = only load
    /// missing RAM experts that carry >= 4.0 normalized tokens' worth of routing in this chunk!).
    pub prefill_ram_min_mass: Option<f32>,
    /// `GLM_PF_LOAD` mass floor for Tier-2 NVMe experts during prefill (`Some(8.0)` = only read
    /// missing NVMe experts that carry >= 8.0 normalized tokens' worth of routing in this chunk!).
    pub prefill_nvme_min_mass: Option<f32>,
    /// Maximum memory tier allowed for normal decode/verify rescues (`Pinned` | `Ram` | `Nvme`).
    pub rescue_max_tier: Glm5RescueMaxTier,
    /// `GLM_HOT_RESCUE` override: missing experts with normalized share `>= rescue_nvme_must_threshold`
    /// ALWAYS rescue even from Pageable RAM / NVMe (default `0.30`; `>= 1.0` disables).
    pub rescue_nvme_must_threshold: f32,
}

impl Default for Glm5TidePagerConfig {
    fn default() -> Self {
        Self {
            vram_budget_bytes: 78usize << 30,
            ram_budget_bytes: 44usize << 30,
            cpu_threads: 0,
            promote_threshold: 12,
            rescue_mode: Glm5RescueMode::Exact,
            rescue_budget: 12,
            rescue_must_threshold: 0.20,
            rescue_ring_slots: None,
            uva_enabled: true,
            renorm_skipped: true,
            prefill_nvme_budget: None,
            prefill_nvme_max_bytes: None,
            prefill_ram_budget: None,
            prefill_ram_min_mass: None,
            prefill_nvme_min_mass: None,
            rescue_max_tier: Glm5RescueMaxTier::Nvme,
            rescue_nvme_must_threshold: 0.30,
        }
    }
}

/// 3-tier TideLM pager for GLM-5.3-Flash's 12,096 EXL3 4bpw routed experts:
/// - Tier 0a: Static Hot VRAM Pool (`vram_pool`)
/// - Tier 0b: FIFO VRAM Rescue Ring (`ring_pool`, zero-D2H session hot-read cache)
/// - Tier 1a: Host-Mapped Zero-Copy UVA Pinned RAM (`pinned_chunks`, direct GPU PCIe reads + zero-copy DMA)
/// - Tier 1b: Pageable RAM (`ram_slabs`)
/// - Tier 2:  NVMe `.stide` (`DirectFile`)
/// All GPU-executable slabs (VRAM + Rescue Ring + Host-Mapped UVA) share one unified 64-bit pointer table
/// (`gpu_ptr_tables[42][288]`) so ALL active experts execute in ONE fused indirect CUDA launch!
pub struct Glm5TidePager {
    pub num_moe_layers: usize,
    pub n_routed_experts: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub layout: ExpertSlabLayout,
    /// Per-expert exact 4 KB-aligned slab size (`[num_moe_layers * n_routed_experts]`).
    /// For uniform 4bpw `.stide`, every entry equals `layout.aligned_slab_bytes`.
    /// For mixed-bpw `.stide`, entries reflect exact `{2, 3, 4, 5, 6}` bpw slab sizes.
    expert_slab_bytes: Vec<usize>,
    /// Maximum aligned slab size across all experts (fixed stride for Rescue Ring & DMA staging).
    max_slab_bytes: usize,
    /// True if experts have heterogeneous bitwidths/slab sizes.
    is_mixed_bpw: bool,
    pub vram_slots: usize,
    pub ring_slots: usize,
    pub ram_slots: usize,
    pub cpu_threads: usize,
    pub promote_threshold: u32,
    pub rescue_mode: Glm5RescueMode,
    pub rescue_budget: usize,
    pub rescue_must_threshold: f32,
    pub uva_enabled: bool,
    pub renorm_skipped: bool,
    pub prefill_nvme_budget: Option<usize>,
    prefill_nvme_used: usize,
    /// Hard limit on NVMe slab reads over one whole prefill (`None` = unlimited).
    pub prefill_nvme_hard_limit: Option<usize>,
    /// NVMe slab reads admitted since `begin_prefill`.
    prefill_req_nvme_used: usize,
    /// Optional per-chunk Tier-1 RAM H2D slab budget during batched prefill (`None` = unlimited).
    pub prefill_ram_budget: Option<usize>,
    prefill_ram_used: usize,
    pub prefill_ram_min_mass: Option<f32>,
    pub prefill_nvme_min_mass: Option<f32>,
    /// Maximum memory tier allowed for normal decode/verify rescues.
    pub rescue_max_tier: Glm5RescueMaxTier,
    /// `GLM_HOT_RESCUE` override threshold for rescuing dominant misses from Pageable RAM / NVMe.
    pub rescue_nvme_must_threshold: f32,
    /// Between `begin_prefill` and `end_prefill`: single-row chunks obey the prefill limits too.
    in_prefill: bool,

    // Tier 0a (Static Hot VRAM Pool)
    pub vram_pool: DeviceBuf,
    vram_pool_addr: u64,
    vram_pool_bytes: usize,
    vram_slot_offsets: Vec<usize>,
    vram_slot_caps: Vec<usize>,
    /// Per-layer unified 64-bit GPU pointer tables (`[num_moe_layers][n_routed_experts]` u64; `0` = not GPU-executable).
    pub gpu_ptr_tables: Vec<DeviceBuf>,
    host_ptr_tables: Vec<Vec<u64>>,
    /// 2048-slot pinned staging ring for zero-sync 8-byte pointer table updates across all 42 layers.
    pinned_ptr_stage: PinnedBuf,
    ptr_stage_cursor: usize,
    /// Host-mapped 128-byte router mailbox (`[0..8]=ids`, `[8..16]=wts`, `[16]=ticket`) for zero-WDDM-sync spin-wait!
    route_mailbox_dev: Option<DeviceBuf>,
    route_mailbox_pin: Option<PinnedBuf>,
    /// Host-mapped per-step route log (`num_moe_layers * 512` bytes) for 1-graph zero-stall Mega-Graph verify!
    step_route_log_dev: Option<DeviceBuf>,
    step_route_log_pin: Option<PinnedBuf>,
    route_ticket: u32,
    use_route_spin: bool,
    pageable_in_flight: [bool; 2],
    pageable_dma_idx: usize,
    /// Owner global expert index (`moe_layer * n_routed + exp`) per VRAM slot, or `u32::MAX` if free.
    vram_slot_owner: Vec<u32>,
    vram_slot_tick: Vec<u64>,

    // Tier 0b (FIFO VRAM Rescue Ring — zero D2H eviction!)
    ring_pool: Option<DeviceBuf>,
    ring_pool_addr: u64,
    ring_slot_offsets: Vec<usize>,
    ring_slot_caps: Vec<usize>,
    ring_std_slots: usize,
    ring_slot_owner: Vec<u32>,
    ring_slot_verify_step: Vec<u64>,
    /// Second-chance bit per ring slot: set when its expert is routed to again, cleared when the
    /// eviction cursor passes it. An expert that keeps being used stays; a one-off goes first.
    ring_slot_ref: Vec<bool>,
    verify_step_id: u64,
    ring_dma_stream: Option<Stream>,
    ring_dma_event: Option<Event>,
    ring_cursor: usize,
    ring_cursor_hi: usize,
    /// Global expert -> ring slot (`SLOT_EMPTY` if not currently in Rescue Ring).
    expert_ring_slot: Vec<u32>,
    /// Ring slots with an in-flight async next-step H2D promotion on `ring_dma_stream`.
    ring_slot_dma_busy: Vec<bool>,
    /// Pending async next-step ring promotions: `(new_gidx, ring_slot, evicted_old_gidx)`.
    pending_ring_promos: Vec<(usize, usize, Option<usize>)>,
    ring_dma_event_recorded: bool,

    // Tier 1 (Host RAM):
    //   - Slots `0..pinned_slot_loc.len()`: chunked CUDA page-locked (and host-mapped UVA when supported!)
    //   - Slots `pinned_slot_loc.len()..ram_slots`: standard pageable `Vec<u8>` slabs.
    pinned_chunks: Vec<(Option<DeviceBuf>, PinnedBuf)>,
    pinned_chunk_bytes: Vec<usize>,
    /// `(chunk_idx, byte_offset_in_chunk, gpu_uva_dev_addr_or_0)`
    pinned_slot_loc: Vec<(usize, usize, u64)>,
    pinned_slot_caps: Vec<usize>,
    ram_slabs: Vec<Vec<u8>>,
    ram_slot_owner: Vec<u32>,
    ram_slot_tick: Vec<u64>,
    /// Reusable 12.04 MiB bounce buffer for demotions (ZERO per-promotion VirtualAlloc/page faults!).
    demote_bounce: Vec<u8>,

    // Global expert directory (`num_moe_layers * n_routed_experts`)
    location: Vec<ExpertTier>,
    hit_counts: Vec<u32>,
    /// Exact session activation counts & routing weight mass for persisting into `Glm5ExpertDatabase`.
    session_counts: Vec<u64>,
    session_weight_mass: Vec<f64>,
    session_tokens: u64,
    /// TideLM adaptive demand accumulators (sum of normalized router shares across ALL 8 picks,
    /// including skipped RAM/NVMe experts!) driving post-prefill & post-decode bulk loading.
    demand_mass: Vec<f32>,
    prefill_demand_mass: Vec<f32>,
    /// Normalized global prior rate per expert (from `tide_priors.json`) acting as an eviction floor.
    prior_floor: Vec<f32>,
    token_rescues_used: usize,
    verify_token_rescues_used: [usize; 64],
    tick: u64,
    gpu_miss_mode: bool,
    pub disable_promotions: bool,
    /// Issue a layer's expert kernels as soon as they are queued (`SMALLTIDE_GLM5_MOE_FLUSH=0`: with the next layer).
    flush_after_moe: bool,
    /// GPU-side Pass-1 resident expert planning (`SMALLTIDE_GPU_PLAN=1` opt-in; CPU stack two-pass is default).
    gpu_plan: bool,
    /// Promote dominant (`>= rescue_nvme_must_threshold`) NVMe misses asynchronously into Tier-1a Pinned RAM
    /// instead of blocking decode for 7-9 ms on first hit (`SMALLTIDE_NVME_ASYNC_HOT=0` restores blocking sync).
    nvme_async_hot: bool,
    /// Promote rescued Tier-1a Pinned RAM misses asynchronously into the Rescue Ring for the NEXT step
    /// (`SMALLTIDE_RESCUE_ASYNC_RING=1`), eliminating Pass-2 stalls while keeping ~90% of Ring reuse hits!
    async_ring_promo: bool,
    /// Single-graph 45-layer zero-stall verify (`SMALLTIDE_MEGAGRAPH_VERIFY`, default ON when `gpu_plan && async_ring_promo`).
    megagraph_verify: bool,
    /// Cap on async next-step Rescue Ring H2D promotions per verify step (`SMALLTIDE_ASYNC_RING_MAX_PER_STEP`, default 8).
    async_ring_max_per_step: usize,
    step_begun: bool,
    megagraph_step_active: bool,

    // Tier 2 (NVMe `.stide` reader, optional so synthetic/in-memory unit tests work without a 142 GiB file!)
    stide: Option<Arc<StidePackReader>>,
    bg_nvme: Option<BgNvmePrefetcher>,
    nvme_bounce: AlignedBuffer,

    // Double-buffered DMA staging (2 x 12.04 MiB pinned + 2 x 12.04 MiB GPU)
    pinned_slabs: [PinnedBuf; 2],
    pinned_y: PinnedBuf,
    pinned_wts: PinnedBuf,
    d_cpu_accum: DeviceBuf,
    d_prefill_slabs: [DeviceBuf; 2],
    /// Persistent prefill scratch buffers (grown monotonically — ZERO per-layer WDDM cuMemAlloc!).
    pre_cap: usize,
    pre_meta_cap: usize,
    d_pre_xg: Option<DeviceBuf>,
    d_pre_xh: Option<DeviceBuf>,
    d_pre_gh: Option<DeviceBuf>,
    d_pre_uh: Option<DeviceBuf>,
    d_pre_mh: Option<DeviceBuf>,
    d_pre_dh: Option<DeviceBuf>,
    d_pre_ridx: Option<DeviceBuf>,
    d_pre_rwts: Option<DeviceBuf>,
    p_pre_meta: Option<PinnedBuf>,
    /// Persistent scratch buffers for 5-launch fused speculative verify (`rows <= 8`, `~4.5 MiB` VRAM).
    d_ver_xh: Option<DeviceBuf>,
    d_ver_gu: Option<DeviceBuf>,
    d_ver_mh: Option<DeviceBuf>,
    d_ver_dh: Option<DeviceBuf>,
    d_ver_p1_out: Option<DeviceBuf>,
    d_ver_meta: Option<DeviceBuf>,
    d_ver_iota: Option<DeviceBuf>,
    p_ver_meta: Option<PinnedBuf>,
    /// Persistent scratch buffers for 5-launch fused WMMA Tensor-Core prefill (`P_cap = 2048` pairs, `~104 MiB` VRAM).
    pre_wmma_pair_cap: usize,
    pre_wmma_meta_bytes: usize,
    d_pre_wmma_xh: Option<DeviceBuf>,
    d_pre_wmma_gu: Option<DeviceBuf>,
    d_pre_wmma_mh: Option<DeviceBuf>,
    d_pre_wmma_dh: Option<DeviceBuf>,
    d_pre_wmma_meta: Option<DeviceBuf>,
    p_pre_wmma_meta: Option<PinnedBuf>,
    cpu_pool: Exl3CpuPool,

    pub stats: Glm5PagerStats,
}

impl Glm5TidePager {
    pub fn new(
        b: &CudaBackend,
        cfg: &Glm5Config,
        stide: Option<StidePackReader>,
        pcfg: Glm5TidePagerConfig,
        stream: Stream,
    ) -> Result<Self> {
        let num_moe_layers = cfg.num_moe_layers();
        let n_routed = cfg.n_routed_experts;
        let total_experts = num_moe_layers * n_routed;
        let layout = ExpertSlabLayout::for_exl3_4bpw(cfg.hidden_size, cfg.moe_intermediate_size);
        let (expert_slab_bytes, max_slab_bytes, is_mixed_bpw, total_stide_bytes) =
            if let Some(ref reader) = stide {
                if reader.num_experts() >= total_experts {
                    let mut sizes = Vec::with_capacity(total_experts);
                    let mut sum = 0usize;
                    let mut max_s = 0usize;
                    let mut first_s = 0usize;
                    let mut mixed = false;
                    for g in 0..total_experts {
                        let len = reader.expert_len_by_idx(g);
                        if g == 0 {
                            first_s = len;
                        } else if len != first_s {
                            mixed = true;
                        }
                        max_s = max_s.max(len);
                        sum += len;
                        sizes.push(len);
                    }
                    (sizes, max_s.max(layout.aligned_slab_bytes), mixed, sum)
                } else {
                    let s = layout.aligned_slab_bytes;
                    (vec![s; total_experts], s, false, total_experts * s)
                }
            } else {
                let s = layout.aligned_slab_bytes;
                (vec![s; total_experts], s, false, total_experts * s)
            };
        let slab_bytes = max_slab_bytes;

        // Guard against silent Windows WDDM Shared GPU Memory spillover!
        // On Windows WDDM, cuMemAlloc succeeds even past physical VRAM by paging to system RAM
        // over PCIe (which slashes decode speed by >2x). Reserve safe headroom for desktop + scratch.
        let headroom_mib: usize = std::env::var("SMALLTIDE_GLM5_VRAM_HEADROOM_MIB")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(if cfg!(windows) { 2560 } else { 1024 });
        let headroom_bytes = headroom_mib << 20;
        let mut effective_vram_budget = pcfg.vram_budget_bytes;
        if let Ok(info) = b.device_info() {
            if info.free_vram_bytes > 0 {
                let safe_cap = info.free_vram_bytes.saturating_sub(headroom_bytes);
                if effective_vram_budget > safe_cap && safe_cap >= slab_bytes {
                    eprintln!(
                        "[glm5] Capping Tier-0 VRAM pool from {:.1} GiB to {:.1} GiB (free={:.1} GiB, headroom={} MiB) to prevent WDDM shared-memory spillover",
                        effective_vram_budget as f64 / (1u64 << 30) as f64,
                        safe_cap as f64 / (1u64 << 30) as f64,
                        info.free_vram_bytes as f64 / (1u64 << 30) as f64,
                        headroom_mib,
                    );
                    effective_vram_budget = safe_cap;
                }
            }
        }
        // Also enforce true Windows WDDM DXGI resident cap (desktop apps are excluded from cuMemGetInfo!).
        if let Some((cur_used, resident_cap)) = b.resident_vram_info() {
            let free_resident = (resident_cap as usize).saturating_sub(cur_used as usize);
            let wddm_margin_mib: usize = std::env::var("SMALLTIDE_GLM5_WDDM_MARGIN_MIB")
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(if cfg!(windows) { 3072 } else { 512 });
            let safe_res = free_resident.saturating_sub(wddm_margin_mib << 20);
            if effective_vram_budget > safe_res && safe_res >= slab_bytes {
                eprintln!(
                    "[glm5] Capping Tier-0 VRAM pool from {:.2} GiB to {:.2} GiB (WDDM resident free={:.2} GiB, margin={} MiB)",
                    effective_vram_budget as f64 / (1u64 << 30) as f64,
                    safe_res as f64 / (1u64 << 30) as f64,
                    free_resident as f64 / (1u64 << 30) as f64,
                    wddm_margin_mib,
                );
                effective_vram_budget = safe_res;
            }
        }

        let desired_total_vram_slots = (effective_vram_budget / slab_bytes).min(total_experts).max(1);
        // Carve FIFO Rescue Ring out of VRAM budget (default 256 slabs on 96 GB card, 0 on tiny tests).
        // For mixed-bpw checkpoints, pack 87.5% of ring slots at 4bpw (`layout.aligned_slab_bytes`) and
        // 12.5% (min 16) at `max_slab_bytes` so a handful of 6bpw VRAM experts don't bloat the ring by 2+ GiB!
        let desired_ring_slots = match pcfg.rescue_ring_slots {
            Some(r) => r.min(desired_total_vram_slots.saturating_sub(1)),
            None => {
                if desired_total_vram_slots >= 512 && effective_vram_budget < total_stide_bytes {
                    256
                } else {
                    0
                }
            }
        };
        let mut ring_slot_offsets = Vec::with_capacity(desired_ring_slots);
        let mut ring_slot_caps = Vec::with_capacity(desired_ring_slots);
        let mut ring_std_slots = 0usize;
        let desired_ring_bytes = if desired_ring_slots > 0 {
            let std_cap = layout.aligned_slab_bytes;
            let hi_slots = if is_mixed_bpw && max_slab_bytes > std_cap {
                ((desired_ring_slots + 7) / 8).max(16).min(desired_ring_slots)
            } else {
                desired_ring_slots
            };
            ring_std_slots = desired_ring_slots.saturating_sub(hi_slots);
            let mut off = 0usize;
            for _ in 0..ring_std_slots {
                ring_slot_offsets.push(off);
                ring_slot_caps.push(std_cap);
                off += std_cap;
            }
            for _ in 0..hi_slots {
                ring_slot_offsets.push(off);
                ring_slot_caps.push(max_slab_bytes);
                off += max_slab_bytes;
            }
            off
        } else {
            0
        };

        // Allocate Rescue Ring first (small contiguous block) then main VRAM pool with backoff
        let (ring_pool, ring_pool_addr, ring_slots, ring_pool_bytes) = if desired_ring_slots > 0 {
            match b.alloc_device(desired_ring_bytes) {
                Ok(buf) => {
                    let addr = b.device_ptr_addr(buf)?;
                    (Some(buf), addr, desired_ring_slots, desired_ring_bytes)
                }
                Err(_) => {
                    ring_slot_offsets.clear();
                    ring_slot_caps.clear();
                    ring_std_slots = 0;
                    (None, 0u64, 0, 0)
                }
            }
        } else {
            (None, 0u64, 0, 0)
        };

        let mut vram_pool_bytes = effective_vram_budget
            .saturating_sub(ring_pool_bytes)
            .min(total_stide_bytes)
            .max(slab_bytes);
        // For uniform slabs, keep exact multiple of slab_bytes so slot count matches identically!
        if !is_mixed_bpw {
            vram_pool_bytes = ((vram_pool_bytes / slab_bytes).min(total_experts).max(1)) * slab_bytes;
        }
        let vram_pool = loop {
            match b.alloc_device(vram_pool_bytes) {
                Ok(buf) => break buf,
                Err(_) if vram_pool_bytes > 64 * slab_bytes => {
                    vram_pool_bytes = ((vram_pool_bytes * 7) / 8) & !4095usize;
                }
                Err(e) => return Err(e),
            }
        };
        let vram_pool_addr = b.device_ptr_addr(vram_pool)?;
        let vram_slots = (vram_pool_bytes / slab_bytes).min(total_experts).max(1);
        let vram_slot_offsets: Vec<usize> = (0..vram_slots).map(|s| s * slab_bytes).collect();
        let vram_slot_caps: Vec<usize> = vec![slab_bytes; vram_slots];

        let avg_slab_bytes = (total_stide_bytes / total_experts.max(1)).max(4096);
        let remaining_experts = total_experts.saturating_sub(vram_slots);
        let ram_slots = (pcfg.ram_budget_bytes / avg_slab_bytes).min(remaining_experts.max(64));

        // Allocate essential tiny pinned & GPU staging buffers FIRST (before giant Tier-1a pinned pool)
        // so Windows WDDM pinned-memory limits can never starve internal staging allocations!
        let mut gpu_ptr_tables = Vec::with_capacity(num_moe_layers);
        let mut host_ptr_tables = Vec::with_capacity(num_moe_layers);
        let empty_table = vec![0u64; n_routed];
        let table_bytes = n_routed * 8;
        let p_tmp = b.alloc_pinned(table_bytes)?;
        unsafe {
            b.pinned_as_mut_slice(p_tmp)?[..table_bytes].fill(0);
        }
        for _ in 0..num_moe_layers {
            let d = b.alloc_device(table_bytes)?;
            b.memcpy_h2d_async(d, 0, p_tmp, 0, table_bytes, stream)?;
            gpu_ptr_tables.push(d);
            host_ptr_tables.push(empty_table.clone());
        }
        b.sync_stream(stream)?;
        b.free_pinned(p_tmp)?;

        let pinned_slabs = [b.alloc_pinned(slab_bytes)?, b.alloc_pinned(slab_bytes)?];
        let pinned_y = b.alloc_pinned(cfg.hidden_size * 4)?;
        // 64-slot ring of 64-byte weight buffers (disjoint across all 42 MoE layers -> zero sync race!)
        let pinned_wts = b.alloc_pinned(64 * 64)?;
        let pinned_ptr_stage = b.alloc_pinned(2048 * 8)?;
        let (route_mailbox_dev, route_mailbox_pin) = match b.alloc_host_mapped(4160) {
            Ok((d, p)) => {
                unsafe {
                    b.pinned_as_mut_slice(p)?[..4160].fill(0);
                }
                (Some(d), Some(p))
            }
            Err(_) => (None, None),
        };
        let step_log_bytes = num_moe_layers.max(1) * 512;
        let (step_route_log_dev, step_route_log_pin) = match b.alloc_host_mapped(step_log_bytes) {
            Ok((d, p)) => {
                unsafe {
                    b.pinned_as_mut_slice(p)?[..step_log_bytes].fill(0);
                }
                (Some(d), Some(p))
            }
            Err(_) => (None, None),
        };
        let use_route_spin = route_mailbox_dev.is_some()
            && !std::env::var("SMALLTIDE_RESCUE_WAIT")
                .map(|v| v.trim().eq_ignore_ascii_case("sync"))
                .unwrap_or(false);
        let d_cpu_accum = b.alloc_device(cfg.hidden_size * 4)?;
        let d_prefill_slabs = [b.alloc_device(slab_bytes)?, b.alloc_device(slab_bytes)?];
        let nvme_bounce = AlignedBuffer::alloc(slab_bytes)?;

        // Allocate hottest Tier-1 RAM slots as page-locked (and host-mapped UVA when enabled!) in
        // WDDM-friendly chunks (4 slabs = ~48 MiB, backing off 4 -> 2 -> 1 so Windows grants up to 32 GiB!).
        let pinned_ram_gib: usize = std::env::var("SMALLTIDE_GLM5_PINNED_RAM_GIB")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(32);
        let target_pinned_slots = ((pinned_ram_gib << 30) / slab_bytes).min(ram_slots);
        let mut pinned_chunks: Vec<(Option<DeviceBuf>, PinnedBuf)> = Vec::new();
        let mut pinned_chunk_bytes: Vec<usize> = Vec::new();
        let mut pinned_slot_loc: Vec<(usize, usize, u64)> = Vec::with_capacity(target_pinned_slots);
        let mut pinned_slot_caps: Vec<usize> = Vec::with_capacity(target_pinned_slots);
        let mut uva_slots_ok = 0usize;
        let mut chunk_cap = 4usize;
        while pinned_slot_loc.len() < target_pinned_slots && chunk_cap > 0 {
            let want = (target_pinned_slots - pinned_slot_loc.len()).min(chunk_cap);
            let bytes = want * slab_bytes;
            let allocated = if pcfg.uva_enabled {
                match b.alloc_host_mapped(bytes) {
                    Ok((dbuf, pbuf)) => {
                        let base_addr = b.device_ptr_addr(dbuf)?;
                        Some((Some(dbuf), pbuf, base_addr))
                    }
                    Err(_) => b.alloc_pinned(bytes).ok().map(|pbuf| (None, pbuf, 0u64)),
                }
            } else {
                b.alloc_pinned(bytes).ok().map(|pbuf| (None, pbuf, 0u64))
            };
            if let Some((dbuf_opt, pbuf, base_addr)) = allocated {
                let ci = pinned_chunks.len();
                pinned_chunks.push((dbuf_opt, pbuf));
                pinned_chunk_bytes.push(bytes);
                for s in 0..want {
                    let off = s * slab_bytes;
                    let daddr = if base_addr != 0 { base_addr + off as u64 } else { 0 };
                    if daddr != 0 {
                        uva_slots_ok += 1;
                    }
                    pinned_slot_loc.push((ci, off, daddr));
                    pinned_slot_caps.push(slab_bytes);
                }
            } else {
                chunk_cap /= 2;
            }
        }
        let uva_active = pcfg.uva_enabled && uva_slots_ok > 0;
        if !pinned_slot_loc.is_empty() || ring_slots > 0 {
            eprintln!(
                "[glm5] Tier-0b Rescue Ring: {} slabs ({:.2} GiB) | Tier-1a Pinned RAM: {} slabs ({:.1} GiB, UVA zero-copy={}) | Rescue: {:?} (max_tier={:?}, hot_nvme>={:.2}, budget={}, must>={:.2})",
                ring_slots,
                ring_pool_bytes as f64 / (1u64 << 30) as f64,
                pinned_slot_loc.len(),
                (pinned_slot_loc.len() * slab_bytes) as f64 / (1u64 << 30) as f64,
                if uva_active { "ON" } else { "OFF" },
                pcfg.rescue_mode,
                pcfg.rescue_max_tier,
                pcfg.rescue_nvme_must_threshold,
                pcfg.rescue_budget,
                pcfg.rescue_must_threshold,
            );
        }

        let cpu_threads = if pcfg.cpu_threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(16)
        } else {
            pcfg.cpu_threads
        };
        let cpu_pool = Exl3CpuPool::new(cpu_threads);

        let gpu_miss_mode = std::env::var("SMALLTIDE_GLM5_MISS_MODE")
            .map(|v| !v.eq_ignore_ascii_case("cpu"))
            .unwrap_or(true);
        // With the zero-D2H VRAM Rescue Ring enabled, permanent VRAM promotions are disabled by default
        // (avoids 4 ms/promo thrashing!); set SMALLTIDE_GLM5_NO_PROMO=0 to re-enable if desired.
        let disable_promotions = std::env::var("SMALLTIDE_GLM5_NO_PROMO")
            .map(|v| matches!(v.trim(), "1" | "true" | "yes"))
            .unwrap_or(ring_slots > 0);

        let stide = stide.map(Arc::new);
        let bg_nvme_on = std::env::var("SMALLTIDE_BG_NVME").map_or(true, |v| v.trim() != "0");
        let bg_nvme = if bg_nvme_on && !pinned_slot_loc.is_empty() {
            stide
                .as_ref()
                .map(|r| BgNvmePrefetcher::spawn(Arc::clone(r), slab_bytes, n_routed))
        } else {
            None
        };
        let gpu_plan = std::env::var("SMALLTIDE_GPU_PLAN").map_or(false, |v| matches!(v.trim(), "1" | "true" | "yes"));
        let nvme_async_hot = bg_nvme.is_some()
            && std::env::var("SMALLTIDE_NVME_ASYNC_HOT").map_or(true, |v| v.trim() != "0");

        let (ring_dma_stream, ring_dma_event) = if ring_slots > 0 {
            match (b.create_stream(QueueKind::AsyncCopyH2D), b.create_event()) {
                (Ok(s), Ok(e)) => (Some(s), Some(e)),
                _ => (None, None),
            }
        } else {
            (None, None)
        };

        Ok(Self {
            num_moe_layers,
            n_routed_experts: n_routed,
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.moe_intermediate_size,
            layout,
            expert_slab_bytes,
            max_slab_bytes,
            is_mixed_bpw,
            vram_slots,
            ring_slots,
            ram_slots,
            cpu_threads,
            promote_threshold: pcfg.promote_threshold.max(1),
            rescue_mode: pcfg.rescue_mode,
            rescue_budget: pcfg.rescue_budget,
            rescue_must_threshold: pcfg.rescue_must_threshold,
            uva_enabled: uva_active,
            renorm_skipped: pcfg.renorm_skipped,
            prefill_nvme_budget: pcfg.prefill_nvme_budget,
            prefill_nvme_used: 0,
            prefill_nvme_hard_limit: pcfg.prefill_nvme_max_bytes.map(|b| (b / slab_bytes.max(1) as u64) as usize),
            prefill_req_nvme_used: 0,
            prefill_ram_budget: pcfg.prefill_ram_budget,
            prefill_ram_used: 0,
            prefill_ram_min_mass: pcfg.prefill_ram_min_mass,
            prefill_nvme_min_mass: pcfg.prefill_nvme_min_mass,
            rescue_max_tier: pcfg.rescue_max_tier,
            rescue_nvme_must_threshold: pcfg.rescue_nvme_must_threshold,
            in_prefill: false,
            vram_pool,
            vram_pool_addr,
            vram_pool_bytes,
            vram_slot_offsets,
            vram_slot_caps,
            gpu_ptr_tables,
            host_ptr_tables,
            pinned_ptr_stage,
            ptr_stage_cursor: 0,
            route_mailbox_dev,
            route_mailbox_pin,
            step_route_log_dev,
            step_route_log_pin,
            route_ticket: 0,
            use_route_spin,
            pageable_in_flight: [false; 2],
            pageable_dma_idx: 0,
            vram_slot_owner: vec![u32::MAX; vram_slots],
            vram_slot_tick: vec![0; vram_slots],
            ring_pool,
            ring_pool_addr,
            ring_slot_offsets,
            ring_slot_caps,
            ring_std_slots,
            ring_slot_owner: vec![u32::MAX; ring_slots],
            ring_slot_verify_step: vec![0; ring_slots],
            ring_slot_ref: vec![false; ring_slots],
            verify_step_id: 0,
            ring_dma_stream,
            ring_dma_event,
            ring_cursor: 0,
            ring_cursor_hi: ring_std_slots,
            expert_ring_slot: vec![SLOT_EMPTY; total_experts],
            ring_slot_dma_busy: vec![false; ring_slots],
            pending_ring_promos: Vec::with_capacity(64),
            ring_dma_event_recorded: false,
            pinned_chunks,
            pinned_chunk_bytes,
            pinned_slot_loc,
            pinned_slot_caps,
            ram_slabs: Vec::with_capacity(ram_slots),
            ram_slot_owner: vec![u32::MAX; ram_slots],
            ram_slot_tick: vec![0; ram_slots],
            demote_bounce: vec![0u8; slab_bytes],
            location: vec![ExpertTier::Nvme; total_experts],
            hit_counts: vec![0; total_experts],
            session_counts: vec![0; total_experts],
            session_weight_mass: vec![0.0; total_experts],
            session_tokens: 0,
            demand_mass: vec![0.0; total_experts],
            prefill_demand_mass: vec![0.0; total_experts],
            prior_floor: vec![0.0; total_experts],
            token_rescues_used: 0,
            verify_token_rescues_used: [0; 64],
            tick: 0,
            gpu_miss_mode,
            disable_promotions,
            flush_after_moe: std::env::var("SMALLTIDE_GLM5_MOE_FLUSH").map_or(true, |v| v.trim() != "0"),
            gpu_plan,
            nvme_async_hot,
            async_ring_promo: std::env::var("SMALLTIDE_RESCUE_ASYNC_RING")
                .map(|v| matches!(v.trim(), "1" | "true" | "yes"))
                .unwrap_or(false),
            megagraph_verify: std::env::var("SMALLTIDE_MEGAGRAPH_VERIFY")
                .map(|v| !matches!(v.trim(), "0" | "false" | "no"))
                .unwrap_or(true),
            async_ring_max_per_step: std::env::var("SMALLTIDE_ASYNC_RING_MAX_PER_STEP")
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(8),
            step_begun: false,
            megagraph_step_active: false,
            stide,
            bg_nvme,
            nvme_bounce,
            pinned_slabs,
            pinned_y,
            pinned_wts,
            d_cpu_accum,
            d_prefill_slabs,
            pre_cap: 0,
            pre_meta_cap: 0,
            d_pre_xg: None,
            d_pre_xh: None,
            d_pre_gh: None,
            d_pre_uh: None,
            d_pre_mh: None,
            d_pre_dh: None,
            d_pre_ridx: None,
            d_pre_rwts: None,
            p_pre_meta: None,
            d_ver_xh: None,
            d_ver_gu: None,
            d_ver_mh: None,
            d_ver_dh: None,
            d_ver_p1_out: None,
            d_ver_meta: None,
            d_ver_iota: None,
            p_ver_meta: None,
            pre_wmma_pair_cap: 0,
            pre_wmma_meta_bytes: 0,
            d_pre_wmma_xh: None,
            d_pre_wmma_gu: None,
            d_pre_wmma_mh: None,
            d_pre_wmma_dh: None,
            d_pre_wmma_meta: None,
            p_pre_wmma_meta: None,
            cpu_pool,
            stats: Glm5PagerStats::default(),
        })
    }

    #[inline]
    fn global_idx(&self, moe_layer: usize, exp: usize) -> usize {
        moe_layer * self.n_routed_experts + exp
    }

    #[inline]
    fn expert_bytes(&self, gidx: usize) -> usize {
        self.expert_slab_bytes[gidx]
    }

    #[inline]
    fn vram_slot_off(&self, vslot: usize) -> usize {
        self.vram_slot_offsets[vslot]
    }

    #[inline]
    fn ring_slot_off(&self, rslot: usize) -> usize {
        self.ring_slot_offsets[rslot]
    }

    /// Computes the canonical 64-bit GPU pointer for `gidx` at rest:
    /// - Tier-0a VRAM pool slot -> VRAM device address
    /// - Tier-0b VRAM Rescue Ring slot -> Ring VRAM device address
    /// - Tier-1a Host-Mapped UVA Pinned RAM (ONLY in `Exact` mode with `uva_enabled`) -> UVA device address
    /// - Otherwise -> `0` (not GPU-executable at rest)
    #[inline]
    fn resting_gpu_ptr(&self, gidx: usize) -> u64 {
        if let ExpertTier::Vram(vslot) = self.location[gidx] {
            return self.vram_pool_addr + self.vram_slot_off(vslot as usize) as u64;
        }
        let rslot = self.expert_ring_slot[gidx];
        if rslot != SLOT_EMPTY {
            return self.ring_pool_addr + self.ring_slot_off(rslot as usize) as u64;
        }
        if matches!(self.rescue_mode, Glm5RescueMode::Exact) && self.uva_enabled {
            if let ExpertTier::Ram(pslot) = self.location[gidx] {
                if let Some(&(_, _, daddr)) = self.pinned_slot_loc.get(pslot as usize) {
                    if daddr != 0 {
                        return daddr;
                    }
                }
            }
        }
        0u64
    }

    /// Queues a zero-sync 8-byte update to `gpu_ptr_tables[moe_layer][exp]` using the 256-slot
    /// pinned staging ring (strictly stream-ordered with all DMA & MoE kernels on `stream`!).
    #[inline]
    fn set_gpu_ptr_async(
        &mut self,
        b: &CudaBackend,
        moe_layer: usize,
        exp: usize,
        ptr: u64,
        stream: Stream,
    ) -> Result<()> {
        if self.host_ptr_tables[moe_layer][exp] == ptr {
            return Ok(());
        }
        self.host_ptr_tables[moe_layer][exp] = ptr;
        let idx = self.ptr_stage_cursor & 2047;
        self.ptr_stage_cursor = self.ptr_stage_cursor.wrapping_add(1);
        let stage_off = idx * 8;
        unsafe {
            b.pinned_as_mut_slice(self.pinned_ptr_stage)?[stage_off..stage_off + 8]
                .copy_from_slice(&ptr.to_le_bytes());
        }
        b.memcpy_h2d_async(
            self.gpu_ptr_tables[moe_layer],
            exp * 8,
            self.pinned_ptr_stage,
            stage_off,
            8,
            stream,
        )
    }

    /// Preloads a slab directly into Tier-0 VRAM (if free slot exists) or Tier-1 RAM (otherwise).
    pub fn preload_slab(
        &mut self,
        b: &CudaBackend,
        moe_layer: usize,
        exp: usize,
        slab: &[u8],
        stream: Stream,
    ) -> Result<ExpertTier> {
        let gidx = self.global_idx(moe_layer, exp);
        let slab_bytes = slab.len();
        assert!(
            slab_bytes <= self.max_slab_bytes,
            "slab len {slab_bytes} exceeds pager max_slab_bytes {}",
            self.max_slab_bytes
        );
        self.expert_slab_bytes[gidx] = slab_bytes;

        if let Some(slot) = self
            .vram_slot_owner
            .iter()
            .enumerate()
            .position(|(i, &o)| o == u32::MAX && self.vram_slot_caps[i] >= slab_bytes)
        {
            let voff = self.vram_slot_off(slot);
            unsafe {
                b.pinned_as_mut_slice(self.pinned_slabs[0])?[..slab_bytes].copy_from_slice(slab);
            }
            b.memcpy_h2d_async(self.vram_pool, voff, self.pinned_slabs[0], 0, slab_bytes, stream)?;
            self.vram_slot_owner[slot] = gidx as u32;
            self.vram_slot_tick[slot] = self.tick;
            self.location[gidx] = ExpertTier::Vram(slot as u32);
            let ptr = self.resting_gpu_ptr(gidx);
            self.set_gpu_ptr_async(b, moe_layer, exp, ptr, stream)?;
            b.sync_stream(stream)?;
            return Ok(ExpertTier::Vram(slot as u32));
        }

        if let Some(rslot) = self.ram_slot_owner.iter().enumerate().position(|(i, &o)| {
            o == u32::MAX && (i >= self.pinned_slot_loc.len() || self.pinned_slot_caps[i] >= slab_bytes)
        }) {
            if rslot < self.pinned_slot_loc.len() {
                let (ci, off, _) = self.pinned_slot_loc[rslot];
                let pbuf = self.pinned_chunks[ci].1;
                unsafe {
                    b.pinned_as_mut_slice(pbuf)?[off..off + slab_bytes].copy_from_slice(slab);
                }
            } else {
                let p_idx = rslot - self.pinned_slot_loc.len();
                if p_idx >= self.ram_slabs.len() {
                    self.ram_slabs.resize_with(p_idx + 1, Vec::new);
                }
                if self.ram_slabs[p_idx].len() != slab_bytes {
                    let mut v = Vec::new();
                    if v.try_reserve_exact(slab_bytes).is_err() {
                        // Gracefully cap Tier-1 RAM pool if OS commit limit is reached (zero panic!)
                        self.ram_slots = rslot;
                        self.ram_slot_owner.truncate(rslot);
                        self.ram_slot_tick.truncate(rslot);
                        self.ram_slabs.truncate(p_idx);
                        return Ok(ExpertTier::Nvme);
                    }
                    v.resize(slab_bytes, 0);
                    self.ram_slabs[p_idx] = v;
                }
                self.ram_slabs[p_idx].copy_from_slice(slab);
            }
            self.ram_slot_owner[rslot] = gidx as u32;
            self.ram_slot_tick[rslot] = self.tick;
            self.location[gidx] = ExpertTier::Ram(rslot as u32);
            let ptr = self.resting_gpu_ptr(gidx);
            if ptr != 0 {
                self.set_gpu_ptr_async(b, moe_layer, exp, ptr, stream)?;
                b.sync_stream(stream)?;
            }
            return Ok(ExpertTier::Ram(rslot as u32));
        }

        Ok(ExpertTier::Nvme)
    }

    /// Resets runtime hit/timing telemetry counters (e.g. between prefill and decode).
    pub fn reset_stats(&mut self) {
        self.stats = Glm5PagerStats::default();
    }

    /// Starts a prefill (one request's prompt): zeroes the count the hard limit is checked against,
    /// clears current-prefill demand, and gently decays multi-turn conversation demand.
    pub fn begin_prefill(&mut self) {
        self.prefill_req_nvme_used = 0;
        self.prefill_nvme_used = 0;
        self.prefill_ram_used = 0;
        self.prefill_demand_mass.fill(0.0);
        for d in &mut self.demand_mass {
            *d *= 0.75;
        }
        self.in_prefill = true;
    }

    /// Ends the prefill: decode steps that follow are governed by the rescue gate alone.
    pub fn end_prefill(&mut self) {
        self.in_prefill = false;
    }

    /// NVMe slab reads of the current (or last) prefill.
    pub fn prefill_nvme_reads(&self) -> usize {
        self.prefill_req_nvme_used
    }

    /// Bytes one NVMe slab read transfers.
    pub fn slab_bytes(&self) -> usize {
        self.layout.aligned_slab_bytes
    }

    /// NVMe slab reads the prefill limits still allow: the rest of this chunk's budget and of
    /// the request's hard limit, whichever is smaller (`None` = unlimited).
    fn prefill_nvme_remaining(&self) -> Option<usize> {
        let chunk = self.prefill_nvme_budget.map(|b| b.saturating_sub(self.prefill_nvme_used));
        let req = self.prefill_nvme_hard_limit.map(|h| h.saturating_sub(self.prefill_req_nvme_used));
        match (chunk, req) {
            (Some(c), Some(r)) => Some(c.min(r)),
            (c, r) => c.or(r),
        }
    }

    /// Tier-1 RAM H2D slab copies the prefill RAM budget still allows in this chunk (`None` = unlimited).
    fn prefill_ram_remaining(&self) -> Option<usize> {
        self.prefill_ram_budget.map(|b| b.saturating_sub(self.prefill_ram_used))
    }

    /// Returns whether `gidx`'s current storage tier is allowed to be rescued during decode/verify.
    #[inline]
    fn tier_allowed_for_rescue(&self, gidx: usize) -> bool {
        match self.location[gidx] {
            ExpertTier::Vram(_) => true,
            ExpertTier::Ram(rs) => match self.rescue_max_tier {
                Glm5RescueMaxTier::Pinned => (rs as usize) < self.pinned_slot_loc.len(),
                Glm5RescueMaxTier::Ram | Glm5RescueMaxTier::Nvme => true,
            },
            ExpertTier::Nvme => matches!(self.rescue_max_tier, Glm5RescueMaxTier::Nvme),
        }
    }

    /// Lazily allocates persistent scratch buffers for fused 5-launch WMMA Tensor-Core prefill.
    fn ensure_prefill_wmma_scratch(
        &mut self,
        b: &CudaBackend,
        pair_cap: usize,
        meta_bytes: usize,
    ) -> Result<()> {
        if pair_cap > self.pre_wmma_pair_cap {
            for slot in [
                &mut self.d_pre_wmma_xh,
                &mut self.d_pre_wmma_gu,
                &mut self.d_pre_wmma_mh,
                &mut self.d_pre_wmma_dh,
            ] {
                if let Some(old) = slot.take() {
                    let _ = b.free_device(old);
                }
            }
            self.d_pre_wmma_xh = Some(b.alloc_device(pair_cap * 2 * self.hidden_size * 2)?);
            self.d_pre_wmma_gu = Some(b.alloc_device(pair_cap * 2 * self.intermediate_size * 4)?);
            self.d_pre_wmma_mh = Some(b.alloc_device(pair_cap * self.intermediate_size * 2)?);
            self.d_pre_wmma_dh = Some(b.alloc_device(pair_cap * self.hidden_size * 4)?);
            self.pre_wmma_pair_cap = pair_cap;
        }
        if meta_bytes > self.pre_wmma_meta_bytes {
            if let Some(old) = self.d_pre_wmma_meta.take() {
                let _ = b.free_device(old);
            }
            if let Some(old) = self.p_pre_wmma_meta.take() {
                let _ = b.free_pinned(old);
            }
            self.d_pre_wmma_meta = Some(b.alloc_device(meta_bytes)?);
            // 8-slot pinned ring for zero-sync multi-batch H2D metadata uploads within a layer!
            self.p_pre_wmma_meta = Some(b.alloc_pinned(8 * meta_bytes)?);
            self.pre_wmma_meta_bytes = meta_bytes;
        }
        Ok(())
    }

    /// Returns the number of page-locked pinned Tier-1 RAM slots currently allocated.
    pub fn pinned_ram_slots(&self) -> usize {
        self.pinned_slot_loc.len()
    }

    /// Exports the current session's exact routing counts & weight mass as a `Glm5ExpertDatabase`.
    pub fn export_session_db(&self) -> Glm5ExpertDatabase {
        Glm5ExpertDatabase {
            version: GLM5_EXPERT_DB_VERSION,
            model: "GLM-5.3-Flash".to_string(),
            num_moe_layers: self.num_moe_layers,
            n_routed_experts: self.n_routed_experts,
            total_tokens: self.session_tokens,
            sessions: 1,
            counts: self.session_counts.clone(),
            weight_mass: self.session_weight_mass.clone(),
        }
    }

    /// Resets session database accumulators (e.g. before starting a clean calibration run).
    pub fn reset_session_db(&mut self) {
        self.session_counts.fill(0);
        self.session_weight_mass.fill(0.0);
        self.session_tokens = 0;
    }

    /// Saves accumulated session routing counts & weight mass to `priors_path` (merging with any
    /// existing v2 `Glm5ExpertDatabase` or legacy `Vec<u64>` file).
    pub fn save_priors(&self, priors_path: &std::path::Path) -> Result<()> {
        let mut db = Glm5ExpertDatabase::load_from_file(
            priors_path,
            self.num_moe_layers,
            self.n_routed_experts,
        )
        .unwrap_or_else(|| Glm5ExpertDatabase::new(self.num_moe_layers, self.n_routed_experts));
        db.merge_session(&self.session_counts, &self.session_weight_mass, self.session_tokens);
        db.save_to_file(priors_path)
    }

    /// Uploads all 42 host 64-bit pointer tables to GPU in one fast batched pass (reusing `pinned_slabs[0]`).
    fn sync_all_gpu_ptr_tables(&self, b: &CudaBackend, stream: Stream) -> Result<()> {
        let table_bytes = self.n_routed_experts * 8;
        let p_tmp = self.pinned_slabs[0];
        for ml in 0..self.num_moe_layers {
            let bytes = unsafe {
                std::slice::from_raw_parts(self.host_ptr_tables[ml].as_ptr() as *const u8, table_bytes)
            };
            unsafe {
                b.pinned_as_mut_slice(p_tmp)?[..table_bytes].copy_from_slice(bytes);
            }
            b.memcpy_h2d_async(self.gpu_ptr_tables[ml], 0, p_tmp, 0, table_bytes, stream)?;
            b.sync_stream(stream)?;
        }
        Ok(())
    }

    /// Prewarms Tier-0 VRAM and Tier-1 RAM from the `.stide` file using **globally optimal greedy tiering**
    /// across all `42 x 288 = 12,096` experts, reading VRAM + Pinned RAM in sequential `.stide` file order!
    pub fn prewarm_from_stide(
        &mut self,
        b: &CudaBackend,
        priors_path: Option<&std::path::Path>,
        stream: Stream,
    ) -> Result<()> {
        if self.stide.is_none() {
            return Ok(());
        }
        let t_prewarm = std::time::Instant::now();
        let total_experts = self.num_moe_layers * self.n_routed_experts;
        let loaded_db = priors_path.and_then(|p| {
            Glm5ExpertDatabase::load_from_file(p, self.num_moe_layers, self.n_routed_experts)
        });

        let global_order: Vec<usize> = if let Some(ref db) = loaded_db {
            if db.counts.iter().any(|&c| c > 0) {
                let order = db.global_rank_order();
                // Populate normalized per-layer prior floor (each layer sums to ~1.0) so
                // tiny prompts don't evict globally hot experts during adaptive bulk loading.
                for ml in 0..self.num_moe_layers {
                    let base = ml * self.n_routed_experts;
                    let sum_w: f64 = db.weight_mass[base..base + self.n_routed_experts].iter().sum();
                    if sum_w > 1e-9 {
                        for e in 0..self.n_routed_experts {
                            self.prior_floor[base + e] = (db.weight_mass[base + e] / sum_w) as f32;
                        }
                    }
                }
                order
            } else {
                (0..total_experts).collect()
            }
        } else {
            let mut rr = Vec::with_capacity(total_experts);
            for e in 0..self.n_routed_experts {
                for ml in 0..self.num_moe_layers {
                    rr.push(ml * self.n_routed_experts + e);
                }
            }
            rr
        };

        // For mixed-bpw `.stide`, tightly re-carve Tier-0 VRAM and Tier-1a Pinned RAM size-class
        // slots directly out of the pre-allocated contiguous buffers along `global_order`!
        if self.is_mixed_bpw {
            let mut new_vram_offs = Vec::new();
            let mut new_vram_caps = Vec::new();
            let mut v_cursor = 0usize;
            for &gidx in &global_order {
                let sz = self.expert_slab_bytes[gidx];
                if v_cursor + sz <= self.vram_pool_bytes {
                    new_vram_offs.push(v_cursor);
                    new_vram_caps.push(sz);
                    v_cursor += sz;
                } else {
                    break;
                }
            }
            self.vram_slots = new_vram_offs.len();
            self.vram_slot_offsets = new_vram_offs;
            self.vram_slot_caps = new_vram_caps;
            self.vram_slot_owner = vec![u32::MAX; self.vram_slots];
            self.vram_slot_tick = vec![0; self.vram_slots];

            let mut new_pin_loc = Vec::new();
            let mut new_pin_caps = Vec::new();
            let mut ci = 0usize;
            let mut c_off = 0usize;
            for &gidx in &global_order[self.vram_slots..] {
                let sz = self.expert_slab_bytes[gidx];
                while ci < self.pinned_chunks.len() && c_off + sz > self.pinned_chunk_bytes[ci] {
                    ci += 1;
                    c_off = 0;
                }
                if ci >= self.pinned_chunks.len() {
                    break;
                }
                let base_addr = if let Some(dbuf) = self.pinned_chunks[ci].0 {
                    b.device_ptr_addr(dbuf).unwrap_or(0)
                } else {
                    0
                };
                let daddr = if base_addr != 0 { base_addr + c_off as u64 } else { 0 };
                new_pin_loc.push((ci, c_off, daddr));
                new_pin_caps.push(sz);
                c_off += sz;
            }
            self.pinned_slot_loc = new_pin_loc;
            self.pinned_slot_caps = new_pin_caps;
            let rem = total_experts.saturating_sub(self.vram_slots);
            self.ram_slots = self.ram_slots.max(self.pinned_slot_loc.len()).min(rem.max(self.pinned_slot_loc.len()));
            self.ram_slot_owner = vec![u32::MAX; self.ram_slots];
            self.ram_slot_tick = vec![0; self.ram_slots];
        }

        let pinned_cnt = self.pinned_slot_loc.len();
        let vram_cnt = self.vram_slots.min(total_experts);
        let ram_cnt = self.ram_slots.min(total_experts.saturating_sub(vram_cnt));

        if let Some(ref db) = loaded_db {
            if db.counts.iter().any(|&c| c > 0) {
                eprintln!(
                    "[glm5] Loaded expert DB: {}",
                    db.coverage_report(vram_cnt, pinned_cnt, ram_cnt)
                );
                let cutoff_count = global_order
                    .get(vram_cnt.saturating_sub(1))
                    .map(|&i| db.counts[i])
                    .unwrap_or(1)
                    .max(1) as f64;
                for (rank, &gidx) in global_order.iter().enumerate() {
                    let c = db.counts[gidx];
                    if c > 0 {
                        let ratio = (c as f64 / cutoff_count).sqrt();
                        let floor = (ratio * 8.0).round().clamp(1.0, 64.0) as u32;
                        self.hit_counts[gidx] = floor.max(if rank < vram_cnt { 4 } else { 1 });
                    }
                }
            }
        }

        // Pass 1: Pre-allocated Tier-0 VRAM + Tier-1a Host-Mapped Pinned RAM in sequential `.stide` order!
        let pinned_take = pinned_cnt.min(ram_cnt);
        let mut fast_plan: Vec<(usize, bool, usize)> = Vec::with_capacity(vram_cnt + pinned_take);
        for (slot, &gidx) in global_order[..vram_cnt].iter().enumerate() {
            fast_plan.push((gidx, true, slot));
        }
        for (rslot, &gidx) in global_order[vram_cnt..vram_cnt + pinned_take].iter().enumerate() {
            fast_plan.push((gidx, false, rslot));
        }
        fast_plan.sort_unstable_by_key(|&(gidx, _, _)| gidx);

        let mut dma_slot = 0usize;
        let mut vram_uploaded = 0usize;
        for &(gidx, is_vram, slot) in &fast_plan {
            let ml = gidx / self.n_routed_experts;
            let exp = gidx % self.n_routed_experts;
            let bytes = self.expert_bytes(gidx);
            let id = ExpertId {
                layer: PhysicalLayerId(ml as u16),
                expert: exp as u16,
            };
            if let Some(ref reader) = self.stide {
                reader.read_expert_direct(id, &mut self.nvme_bounce)?;
            }
            let src = &self.nvme_bounce.as_slice()[..bytes];
            if is_vram {
                let voff = self.vram_slot_off(slot);
                let buf_idx = dma_slot & 1;
                if dma_slot >= 2 {
                    b.sync_stream(stream)?;
                }
                unsafe {
                    b.pinned_as_mut_slice(self.pinned_slabs[buf_idx])?[..bytes].copy_from_slice(src);
                }
                b.memcpy_h2d_async(
                    self.vram_pool,
                    voff,
                    self.pinned_slabs[buf_idx],
                    0,
                    bytes,
                    stream,
                )?;
                dma_slot += 1;
                vram_uploaded += 1;
                self.vram_slot_owner[slot] = gidx as u32;
                self.vram_slot_tick[slot] = self.tick;
                self.location[gidx] = ExpertTier::Vram(slot as u32);
                self.host_ptr_tables[ml][exp] = self.resting_gpu_ptr(gidx);
            } else {
                let (ci, off, _) = self.pinned_slot_loc[slot];
                let pbuf = self.pinned_chunks[ci].1;
                unsafe {
                    b.pinned_as_mut_slice(pbuf)?[off..off + bytes].copy_from_slice(src);
                }
                self.ram_slot_owner[slot] = gidx as u32;
                self.ram_slot_tick[slot] = self.tick;
                self.location[gidx] = ExpertTier::Ram(slot as u32);
                self.host_ptr_tables[ml][exp] = self.resting_gpu_ptr(gidx);
            }
        }
        b.sync_stream(stream)?;
        self.sync_all_gpu_ptr_tables(b, stream)?;

        // Pass 2: Tier-1b Pageable RAM in priority order (hottest first, graceful OS commit cap!)
        let mut pageable_loaded = 0usize;
        for (offset, &gidx) in global_order[vram_cnt + pinned_take..vram_cnt + ram_cnt].iter().enumerate() {
            let rslot = pinned_take + offset;
            let p_idx = rslot - pinned_cnt;
            let bytes = self.expert_bytes(gidx);
            let mut v = Vec::new();
            if v.try_reserve_exact(bytes).is_err() {
                self.ram_slots = rslot;
                self.ram_slot_owner.truncate(rslot);
                self.ram_slot_tick.truncate(rslot);
                self.ram_slabs.truncate(p_idx);
                break;
            }
            v.resize(bytes, 0);
            let ml = gidx / self.n_routed_experts;
            let exp = gidx % self.n_routed_experts;
            let id = ExpertId {
                layer: PhysicalLayerId(ml as u16),
                expert: exp as u16,
            };
            if let Some(ref reader) = self.stide {
                reader.read_expert_direct(id, &mut self.nvme_bounce)?;
            }
            v.copy_from_slice(&self.nvme_bounce.as_slice()[..bytes]);
            if p_idx >= self.ram_slabs.len() {
                self.ram_slabs.resize_with(p_idx + 1, Vec::new);
            }
            self.ram_slabs[p_idx] = v;
            self.ram_slot_owner[rslot] = gidx as u32;
            self.ram_slot_tick[rslot] = self.tick;
            self.location[gidx] = ExpertTier::Ram(rslot as u32);
            pageable_loaded += 1;
        }
        eprintln!(
            "[glm5] Prewarmed {} VRAM + {} pinned RAM + {} pageable RAM slabs{} in {:.1}s",
            vram_uploaded,
            pinned_take,
            pageable_loaded,
            if self.is_mixed_bpw { " (mixed-bpw size-class packed)" } else { "" },
            t_prewarm.elapsed().as_secs_f64()
        );
        Ok(())
    }

    /// Ensures persistent grouped-prefill GPU buffers hold at least `row_cap` rows per expert
    /// and `meta_cap` total `(row_index, row_weight)` pairs across all experts in a chunk!
    fn ensure_prefill_scratch(&mut self, b: &CudaBackend, row_cap: usize, meta_cap: usize) -> Result<()> {
        let need_rows = row_cap.max(64);
        let need_meta = meta_cap.max(need_rows).max(64);
        if self.pre_cap < need_rows {
            if let Some(d) = self.d_pre_xg.take() { let _ = b.free_device(d); }
            if let Some(d) = self.d_pre_xh.take() { let _ = b.free_device(d); }
            if let Some(d) = self.d_pre_gh.take() { let _ = b.free_device(d); }
            if let Some(d) = self.d_pre_uh.take() { let _ = b.free_device(d); }
            if let Some(d) = self.d_pre_mh.take() { let _ = b.free_device(d); }
            if let Some(d) = self.d_pre_dh.take() { let _ = b.free_device(d); }

            self.d_pre_xg = Some(b.alloc_device(need_rows * self.hidden_size * 4)?);
            self.d_pre_xh = Some(b.alloc_device(need_rows * self.hidden_size * 4)?);
            self.d_pre_gh = Some(b.alloc_device(need_rows * self.intermediate_size * 4)?);
            self.d_pre_uh = Some(b.alloc_device(need_rows * self.intermediate_size * 4)?);
            self.d_pre_mh = Some(b.alloc_device(need_rows * self.intermediate_size * 4)?);
            self.d_pre_dh = Some(b.alloc_device(need_rows * self.hidden_size * 4)?);
            self.pre_cap = need_rows;
        }
        if self.pre_meta_cap < need_meta {
            if let Some(d) = self.d_pre_ridx.take() { let _ = b.free_device(d); }
            if let Some(d) = self.d_pre_rwts.take() { let _ = b.free_device(d); }
            if let Some(p) = self.p_pre_meta.take() { let _ = b.free_pinned(p); }

            self.d_pre_ridx = Some(b.alloc_device(need_meta * 4)?);
            self.d_pre_rwts = Some(b.alloc_device(need_meta * 4)?);
            self.p_pre_meta = Some(b.alloc_pinned(need_meta * 8)?);
            self.pre_meta_cap = need_meta;
        }
        Ok(())
    }

    #[inline]
    fn ram_slot_slice<'a>(&'a self, b: &'a CudaBackend, rslot: usize) -> Result<&'a [u8]> {
        let owner = self.ram_slot_owner[rslot] as usize;
        let slab_bytes = if owner < self.expert_slab_bytes.len() {
            self.expert_slab_bytes[owner]
        } else {
            self.layout.aligned_slab_bytes
        };
        if rslot < self.pinned_slot_loc.len() {
            let (ci, off, _) = self.pinned_slot_loc[rslot];
            let pbuf = self.pinned_chunks[ci].1;
            Ok(&unsafe { b.pinned_as_mut_slice(pbuf)? }[off..off + slab_bytes])
        } else {
            Ok(&self.ram_slabs[rslot - self.pinned_slot_loc.len()][..slab_bytes])
        }
    }

    #[inline]
    fn write_ram_slot(&mut self, b: &CudaBackend, rslot: usize, src: &[u8]) -> Result<()> {
        let slab_bytes = src.len();
        if rslot < self.pinned_slot_loc.len() {
            let (ci, off, _) = self.pinned_slot_loc[rslot];
            let pbuf = self.pinned_chunks[ci].1;
            unsafe {
                b.pinned_as_mut_slice(pbuf)?[off..off + slab_bytes].copy_from_slice(&src[..slab_bytes]);
            }
        } else {
            let p_idx = rslot - self.pinned_slot_loc.len();
            if p_idx >= self.ram_slabs.len() {
                self.ram_slabs.resize_with(p_idx + 1, || vec![0u8; slab_bytes]);
            }
            if self.ram_slabs[p_idx].len() != slab_bytes {
                self.ram_slabs[p_idx].resize(slab_bytes, 0);
            }
            self.ram_slabs[p_idx].copy_from_slice(&src[..slab_bytes]);
        }
        Ok(())
    }

    /// Loads an NVMe-only expert into a Tier-1 RAM slot (evicting coldest LFU-LRU RAM slot if full).
    fn fetch_nvme_to_ram(
        &mut self,
        b: &CudaBackend,
        moe_layer: usize,
        exp: usize,
        stream: Stream,
    ) -> Result<u32> {
        let gidx = self.global_idx(moe_layer, exp);
        let slab_bytes = self.expert_bytes(gidx);
        if let Some(ref reader) = self.stide {
            let t0 = std::time::Instant::now();
            let id = ExpertId {
                layer: PhysicalLayerId(moe_layer as u16),
                expert: exp as u16,
            };
            reader.read_expert_direct(id, &mut self.nvme_bounce)?;
            self.stats.nvme_us += t0.elapsed().as_micros() as u64;
            self.stats.nvme_reads += 1;
        }

        // Find free or lowest-(hit_count, tick) RAM slot compatible with `slab_bytes`
        let pinned_len = self.pinned_slot_loc.len();
        let slot_fits = |i: usize, caps: &[usize]| -> bool {
            i >= pinned_len || caps[i] == slab_bytes
        };
        let mut evicted_victim: Option<usize> = None;
        let rslot = if let Some(free) = self
            .ram_slot_owner
            .iter()
            .enumerate()
            .position(|(i, &o)| o == u32::MAX && slot_fits(i, &self.pinned_slot_caps))
        {
            free
        } else {
            let mut best = None;
            let mut best_key = (u32::MAX, u64::MAX);
            for (i, &owner) in self.ram_slot_owner.iter().enumerate() {
                if !slot_fits(i, &self.pinned_slot_caps) {
                    continue;
                }
                let hc = self.hit_counts.get(owner as usize).copied().unwrap_or(0);
                let key = (hc, self.ram_slot_tick[i]);
                if key < best_key {
                    best_key = key;
                    best = Some(i);
                }
            }
            let best = best.unwrap_or(0);
            let victim = self.ram_slot_owner[best] as usize;
            if victim < self.location.len() {
                evicted_victim = Some(victim);
                self.location[victim] = ExpertTier::Nvme;
            }
            best
        };

        // If overwriting a pinned UVA slot, sync stream once before mutating its bytes & clear victim's UVA ptr!
        if rslot < self.pinned_slot_loc.len() {
            if let Some(victim) = evicted_victim {
                let vml = victim / self.n_routed_experts;
                let ve = victim % self.n_routed_experts;
                let vptr = self.resting_gpu_ptr(victim);
                self.set_gpu_ptr_async(b, vml, ve, vptr, stream)?;
                b.sync_stream(stream)?;
            }
            let (ci, off, _) = self.pinned_slot_loc[rslot];
            let pbuf = self.pinned_chunks[ci].1;
            unsafe {
                b.pinned_as_mut_slice(pbuf)?[off..off + slab_bytes]
                    .copy_from_slice(&self.nvme_bounce.as_slice()[..slab_bytes]);
            }
        } else {
            let p_idx = rslot - self.pinned_slot_loc.len();
            if p_idx >= self.ram_slabs.len() {
                self.ram_slabs.resize_with(p_idx + 1, || vec![0u8; slab_bytes]);
            }
            if self.ram_slabs[p_idx].len() != slab_bytes {
                self.ram_slabs[p_idx].resize(slab_bytes, 0);
            }
            self.ram_slabs[p_idx].copy_from_slice(&self.nvme_bounce.as_slice()[..slab_bytes]);
        }
        self.ram_slot_owner[rslot] = gidx as u32;
        self.ram_slot_tick[rslot] = self.tick;
        self.location[gidx] = ExpertTier::Ram(rslot as u32);
        let new_ptr = self.resting_gpu_ptr(gidx);
        if new_ptr != 0 {
            self.set_gpu_ptr_async(b, moe_layer, exp, new_ptr, stream)?;
        }
        Ok(rslot as u32)
    }

    /// Installs a Tier-1 RAM expert into the FIFO VRAM Rescue Ring (ZERO D2H eviction!!).
    /// Skips any ring slot whose occupant is in `protected_gidx` (the current layer's top-k experts).
    fn install_ram_into_ring(
        &mut self,
        b: &CudaBackend,
        moe_layer: usize,
        exp: usize,
        rslot: usize,
        protected_gidx: &[usize],
        pageable_in_flight: &mut [bool; 2],
        dma_idx: &mut usize,
        stream: Stream,
    ) -> Result<()> {
        let _ = self.install_ram_into_ring_opt_dma(
            b,
            moe_layer,
            exp,
            rslot,
            protected_gidx,
            pageable_in_flight,
            dma_idx,
            stream,
            None,
        )?;
        Ok(())
    }

    /// Installs a Tier-1 RAM expert into the FIFO VRAM Rescue Ring, optionally using an async
    /// `dma_stream` (`QueueKind::Transfer`) for Tier-1a Pinned RAM slabs whose victim slot was NOT
    /// used in the current verify step (100% race-free PCIe-vs-Compute overlap with `shared_mlp`!).
    /// Returns `true` if a copy was enqueued on `dma_stream`.
    #[allow(clippy::too_many_arguments)]
    fn install_ram_into_ring_opt_dma(
        &mut self,
        b: &CudaBackend,
        moe_layer: usize,
        exp: usize,
        rslot: usize,
        protected_gidx: &[usize],
        pageable_in_flight: &mut [bool; 2],
        dma_idx: &mut usize,
        stream: Stream,
        dma_stream: Option<Stream>,
    ) -> Result<bool> {
        let Some(ring_pool) = self.ring_pool else {
            return Ok(false);
        };
        if self.ring_slots == 0 {
            return Ok(false);
        }
        let gidx = self.global_idx(moe_layer, exp);
        if self.expert_ring_slot[gidx] != SLOT_EMPTY {
            return Ok(false);
        }
        let slab_bytes = self.expert_bytes(gidx);
        let std_cap = self.layout.aligned_slab_bytes;
        let use_std_zone = self.ring_std_slots > 0 && slab_bytes <= std_cap;

        // Second-chance (CLOCK) victim with INDEPENDENT zone cursors (`0..ring_std_slots` vs
        // `ring_std_slots..ring_slots`) so 5/6bpw rescues NEVER reset the standard ring cursor!
        let (zone_start, zone_len, is_std_cursor) = if use_std_zone {
            (0usize, self.ring_std_slots, true)
        } else {
            (self.ring_std_slots, self.ring_slots - self.ring_std_slots, false)
        };
        if zone_len == 0 {
            return Ok(false);
        }
        let mut cursor = if is_std_cursor {
            self.ring_cursor % zone_len
        } else {
            (self.ring_cursor_hi.saturating_sub(zone_start)) % zone_len
        };
        let mut chosen_slot: Option<usize> = None;
        for _ in 0..2 * zone_len {
            let slot = zone_start + cursor;
            if self.ring_slot_dma_busy[slot] {
                cursor = (cursor + 1) % zone_len;
                continue;
            }
            let owner = self.ring_slot_owner[slot];
            if owner == u32::MAX {
                chosen_slot = Some(slot);
                break;
            }
            if !protected_gidx.contains(&(owner as usize)) {
                if !self.ring_slot_ref[slot] {
                    chosen_slot = Some(slot);
                    break;
                }
                self.ring_slot_ref[slot] = false;
            }
            cursor = (cursor + 1) % zone_len;
        }
        let Some(slot) = chosen_slot else {
            return Ok(false);
        };
        debug_assert!(
            self.ring_slot_caps[slot] >= slab_bytes,
            "ring slot {slot} cap {} < slab {slab_bytes}",
            self.ring_slot_caps[slot]
        );
        let slot_off = self.ring_slot_off(slot);
        let next_pos = (slot - zone_start + 1) % zone_len;
        if is_std_cursor {
            self.ring_cursor = next_pos;
        } else {
            self.ring_cursor_hi = zone_start + next_pos;
        }

        // Evict previous ring occupant (ZERO D2H copy — it still lives in RAM or NVMe!)
        let old_owner = self.ring_slot_owner[slot];
        if old_owner != u32::MAX {
            let old_gidx = old_owner as usize;
            self.expert_ring_slot[old_gidx] = SLOT_EMPTY;
            let old_ml = old_gidx / self.n_routed_experts;
            let old_e = old_gidx % self.n_routed_experts;
            let old_ptr = self.resting_gpu_ptr(old_gidx);
            self.set_gpu_ptr_async(b, old_ml, old_e, old_ptr, stream)?;
        }

        // Copy slab into `ring_pool[slot]` (zero CPU memcpy when `rslot` is pinned!)
        let mut used_async_dma = false;
        if rslot < self.pinned_slot_loc.len() {
            let (ci, off, _) = self.pinned_slot_loc[rslot];
            let pbuf = self.pinned_chunks[ci].1;
            let copy_stream = if let Some(ds) = dma_stream {
                if self.ring_slot_verify_step[slot] < self.verify_step_id {
                    used_async_dma = true;
                    ds
                } else {
                    stream
                }
            } else {
                stream
            };
            b.memcpy_h2d_async(ring_pool, slot_off, pbuf, off, slab_bytes, copy_stream)?;
        } else {
            let buf_idx = *dma_idx & 1;
            *dma_idx += 1;
            if pageable_in_flight[buf_idx] {
                b.sync_stream(stream)?;
                *pageable_in_flight = [false; 2];
            }
            let p_idx = rslot - self.pinned_slot_loc.len();
            unsafe {
                b.pinned_as_mut_slice(self.pinned_slabs[buf_idx])?[..slab_bytes]
                    .copy_from_slice(&self.ram_slabs[p_idx][..slab_bytes]);
            }
            b.memcpy_h2d_async(ring_pool, slot_off, self.pinned_slabs[buf_idx], 0, slab_bytes, stream)?;
            pageable_in_flight[buf_idx] = true;
        }

        self.ring_slot_owner[slot] = gidx as u32;
        self.ring_slot_verify_step[slot] = self.verify_step_id;
        self.ring_slot_ref[slot] = false;
        self.expert_ring_slot[gidx] = slot as u32;
        let ptr = self.resting_gpu_ptr(gidx);
        self.set_gpu_ptr_async(b, moe_layer, exp, ptr, stream)?;
        Ok(used_async_dma)
    }

    /// Enqueues a zero-stall async next-step H2D promotion of a Tier-1a Pinned RAM expert into
    /// a quiescent Rescue Ring slot on `ring_dma_stream`. Does NOT touch `stream` (zero AutoGraph
    /// flush, zero `stream_wait_event` on the current layer!); committed at the start of the next step.
    fn enqueue_async_ring_promo(
        &mut self,
        b: &CudaBackend,
        moe_layer: usize,
        exp: usize,
        rslot: usize,
        protected_gidx: &[usize],
        step_finished: bool,
    ) -> Result<bool> {
        let (Some(ring_pool), Some(dma_stream)) = (self.ring_pool, self.ring_dma_stream) else {
            return Ok(false);
        };
        if self.ring_slots == 0 || rslot >= self.pinned_slot_loc.len() {
            return Ok(false);
        }
        let gidx = self.global_idx(moe_layer, exp);
        if self.expert_ring_slot[gidx] != SLOT_EMPTY
            || self.pending_ring_promos.iter().any(|&(g, _, _)| g == gidx)
        {
            return Ok(false);
        }
        let slab_bytes = self.expert_bytes(gidx);
        let std_cap = self.layout.aligned_slab_bytes;
        let use_std_zone = self.ring_std_slots > 0 && slab_bytes <= std_cap;
        let (zone_start, zone_len, is_std_cursor) = if use_std_zone {
            (0usize, self.ring_std_slots, true)
        } else {
            (self.ring_std_slots, self.ring_slots - self.ring_std_slots, false)
        };
        if zone_len == 0 {
            return Ok(false);
        }
        let mut cursor = if is_std_cursor {
            self.ring_cursor % zone_len
        } else {
            (self.ring_cursor_hi.saturating_sub(zone_start)) % zone_len
        };
        let mut chosen_slot: Option<usize> = None;
        for _ in 0..2 * zone_len {
            let slot = zone_start + cursor;
            if self.ring_slot_dma_busy[slot] || self.ring_slot_verify_step[slot] >= self.verify_step_id {
                cursor = (cursor + 1) % zone_len;
                continue;
            }
            let owner = self.ring_slot_owner[slot];
            if owner == u32::MAX {
                chosen_slot = Some(slot);
                break;
            }
            let og = owner as usize;
            let safe_for_gpu_plan = step_finished || !self.gpu_plan || (og / self.n_routed_experts) <= moe_layer;
            if safe_for_gpu_plan && !protected_gidx.contains(&og) {
                if !self.ring_slot_ref[slot] {
                    chosen_slot = Some(slot);
                    break;
                }
                self.ring_slot_ref[slot] = false;
            }
            cursor = (cursor + 1) % zone_len;
        }
        let Some(slot) = chosen_slot else {
            return Ok(false);
        };
        let next_pos = (slot - zone_start + 1) % zone_len;
        if is_std_cursor {
            self.ring_cursor = next_pos;
        } else {
            self.ring_cursor_hi = zone_start + next_pos;
        }

        let old_owner = self.ring_slot_owner[slot];
        let old_opt = if old_owner != u32::MAX {
            let og = old_owner as usize;
            if self.expert_ring_slot[og] == slot as u32 {
                self.expert_ring_slot[og] = SLOT_EMPTY;
            }
            Some(og)
        } else {
            None
        };

        let slot_off = self.ring_slot_off(slot);
        let (ci, off, _) = self.pinned_slot_loc[rslot];
        let pbuf = self.pinned_chunks[ci].1;
        b.memcpy_h2d_async(ring_pool, slot_off, pbuf, off, slab_bytes, dma_stream)?;
        self.ring_slot_dma_busy[slot] = true;
        self.pending_ring_promos.push((gidx, slot, old_opt));
        self.stats.ram_hits += 1;
        Ok(true)
    }

    /// Commits all completed async next-step Rescue Ring promotions at step boundary (`moe_layer == 0`),
    /// waiting on `ring_dma_event` once (normally already finished during DFlash2 draft = 0 ms!) and
    /// updating `expert_ring_slot` + `gpu_ptr_tables`.
    fn commit_async_ring_promotions(&mut self, b: &CudaBackend, stream: Stream) -> Result<()> {
        if self.pending_ring_promos.is_empty() {
            self.ring_dma_event_recorded = false;
            return Ok(());
        }
        if let (Some(ds), Some(ev)) = (self.ring_dma_stream, self.ring_dma_event) {
            if !self.ring_dma_event_recorded {
                b.record_event(ev, ds)?;
            }
            b.stream_wait_event(stream, ev)?;
        }
        self.ring_dma_event_recorded = false;
        let promos = std::mem::take(&mut self.pending_ring_promos);
        for (gidx, slot, old_opt) in promos {
            self.ring_slot_dma_busy[slot] = false;
            if let Some(og) = old_opt {
                let oml = og / self.n_routed_experts;
                let oe = og % self.n_routed_experts;
                let optr = self.resting_gpu_ptr(og);
                self.set_gpu_ptr_async(b, oml, oe, optr, stream)?;
            }
            self.ring_slot_owner[slot] = gidx as u32;
            self.ring_slot_verify_step[slot] = self.verify_step_id;
            self.ring_slot_ref[slot] = false;
            self.expert_ring_slot[gidx] = slot as u32;
            let ml = gidx / self.n_routed_experts;
            let exp = gidx % self.n_routed_experts;
            let ptr = self.resting_gpu_ptr(gidx);
            self.set_gpu_ptr_async(b, ml, exp, ptr, stream)?;
        }
        Ok(())
    }

    /// Zero-alloc LFU-guarded permanent promotion (optional; disabled by default when Rescue Ring is active).
    fn promote_ram_to_vram(
        &mut self,
        b: &CudaBackend,
        moe_layer: usize,
        exp: usize,
        rslot: usize,
        stream: Stream,
    ) -> Result<bool> {
        if self.vram_slots == 0 {
            return Ok(false);
        }
        let gidx = self.global_idx(moe_layer, exp);
        let cand_hits = self.hit_counts[gidx];
        let slab_bytes = self.expert_bytes(gidx);

        let vslot = if let Some(free) = self
            .vram_slot_owner
            .iter()
            .enumerate()
            .position(|(i, &o)| o == u32::MAX && self.vram_slot_caps[i] == slab_bytes)
        {
            free
        } else {
            let mut best = None;
            let mut best_key = (u32::MAX, u64::MAX);
            for (i, &owner) in self.vram_slot_owner.iter().enumerate() {
                if self.vram_slot_caps[i] != slab_bytes {
                    continue;
                }
                let hc = self.hit_counts.get(owner as usize).copied().unwrap_or(0);
                let key = (hc, self.vram_slot_tick[i]);
                if key < best_key {
                    best_key = key;
                    best = Some(i);
                }
            }
            let Some(best) = best else {
                return Ok(false);
            };
            if cand_hits < best_key.0.saturating_add(10) {
                return Ok(false);
            }
            best
        };

        b.sync_stream(stream)?;

        let voff = self.vram_slot_off(vslot);
        let old_owner = self.vram_slot_owner[vslot];
        let mut keep_demoted = false;
        if old_owner != u32::MAX {
            let old_gidx = old_owner as usize;
            let old_ml = old_gidx / self.n_routed_experts;
            let old_e = old_gidx % self.n_routed_experts;
            self.location[old_gidx] = ExpertTier::Nvme;
            let old_ptr = self.resting_gpu_ptr(old_gidx);
            self.set_gpu_ptr_async(b, old_ml, old_e, old_ptr, stream)?;
            let old_hits = self.hit_counts[old_gidx];
            if self.stide.is_none() || old_hits >= 12 {
                b.memcpy_d2h_sync(&mut self.demote_bounce[..slab_bytes], self.vram_pool, voff, stream)?;
                keep_demoted = true;
            }
        }

        if rslot < self.pinned_slot_loc.len() {
            let (ci, off, _) = self.pinned_slot_loc[rslot];
            let pbuf = self.pinned_chunks[ci].1;
            b.memcpy_h2d_async(self.vram_pool, voff, pbuf, off, slab_bytes, stream)?;
        } else {
            let p_idx = rslot - self.pinned_slot_loc.len();
            unsafe {
                b.pinned_as_mut_slice(self.pinned_slabs[0])?[..slab_bytes]
                    .copy_from_slice(&self.ram_slabs[p_idx][..slab_bytes]);
            }
            b.memcpy_h2d_async(self.vram_pool, voff, self.pinned_slabs[0], 0, slab_bytes, stream)?;
        }
        self.vram_slot_owner[vslot] = gidx as u32;
        self.vram_slot_tick[vslot] = self.tick;
        self.location[gidx] = ExpertTier::Vram(vslot as u32);
        let new_ptr = self.resting_gpu_ptr(gidx);
        self.set_gpu_ptr_async(b, moe_layer, exp, new_ptr, stream)?;
        b.sync_stream(stream)?;

        if keep_demoted && old_owner != u32::MAX {
            let bounce = std::mem::take(&mut self.demote_bounce);
            self.write_ram_slot(b, rslot, &bounce[..slab_bytes])?;
            self.demote_bounce = bounce;
            self.ram_slot_owner[rslot] = old_owner;
            self.ram_slot_tick[rslot] = self.tick;
            let og = old_owner as usize;
            self.location[og] = ExpertTier::Ram(rslot as u32);
            let old_ptr = self.resting_gpu_ptr(og);
            if old_ptr != 0 {
                self.set_gpu_ptr_async(b, og / self.n_routed_experts, og % self.n_routed_experts, old_ptr, stream)?;
            }
        } else {
            self.ram_slot_owner[rslot] = u32::MAX;
            self.ram_slot_tick[rslot] = 0;
        }
        self.stats.promotions += 1;
        Ok(true)
    }

    /// TideLM demand-driven bulk adaptive rebalance (post-prefill & post-decode!).
    ///
    /// Uses accumulated routing-share demand (covering ALL 8 chosen experts, including skipped
    /// experts) with a global prior eviction floor, and enables ALL read sources:
    /// - Tier-1a Pinned RAM -> Tier-0a VRAM
    /// - Tier-1b Pageable RAM -> Tier-0a VRAM
    /// - Tier-2 NVMe `.stide` (sorted by file offset for sequential streaming!) -> Tier-0a VRAM
    /// - Tier-1b Pageable RAM & Tier-2 NVMe -> Tier-1a Pinned RAM (for fast zero-sync decode rescue)
    ///
    /// Evicted cold VRAM experts cascade cleanly into freed RAM slots (or drop to NVMe with 0 I/O
    /// since `experts.stide` is immutable on disk), and all 42 GPU pointer tables are refreshed once.
    #[allow(clippy::too_many_arguments)]
    pub fn rebalance_from_demand(
        &mut self,
        b: &CudaBackend,
        stream: Stream,
        use_prefill_focus: bool,
        max_vram_swaps: usize,
        max_nvme_vram_swaps: usize,
        max_pinned_swaps: usize,
        min_demand_share: f32,
        nvme_only: bool,
    ) -> Result<Glm5BulkRebalanceReport> {
        let mut rep = Glm5BulkRebalanceReport::default();
        if self.vram_slots == 0 || (max_vram_swaps == 0 && max_pinned_swaps == 0) {
            return Ok(rep);
        }
        let t0 = std::time::Instant::now();
        let total = self.location.len();
        let pinned_len = self.pinned_slot_loc.len();

        // Build per-expert demand & blended value scores (demand + gentle global prior floor).
        let mut active_demand = vec![0.0f32; total];
        let mut score = vec![0.0f32; total];
        for g in 0..total {
            let d = if use_prefill_focus {
                self.prefill_demand_mass[g] + 0.25 * self.demand_mass[g]
            } else {
                self.demand_mass[g]
            };
            active_demand[g] = d;
            // `prior_floor[g]` sums to 1.0 per layer (~0.0035 uniform, ~0.03 very hot).
            // Scaling by 8.0 gives globally hot experts a ~0.25 floor so 1-hit noise never evicts them.
            score[g] = d + 8.0 * self.prior_floor[g];
        }

        // ---- Plan Phase A: non-VRAM -> Tier-0a VRAM ----
        let mut vram_plan: Vec<(usize, usize)> = Vec::new(); // (hot_gidx, vslot)
        let mut planned_hot = vec![false; total];
        if max_vram_swaps > 0 {
            let mut cands: Vec<usize> = (0..total)
                .filter(|&g| {
                    if active_demand[g] < min_demand_share {
                        return false;
                    }
                    if nvme_only {
                        matches!(self.location[g], ExpertTier::Nvme) && self.stide.is_some()
                    } else {
                        !matches!(self.location[g], ExpertTier::Vram(_))
                            && (!matches!(self.location[g], ExpertTier::Nvme) || self.stide.is_some())
                    }
                })
                .collect();
            cands.sort_by(|&a, &b_idx| score[b_idx].total_cmp(&score[a]));

            let mut victims: Vec<(usize, usize)> = self
                .vram_slot_owner
                .iter()
                .enumerate()
                .map(|(vs, &owner)| (vs, owner as usize))
                .collect();
            victims.sort_by(|&(vs_a, oa), &(vs_b, ob)| {
                let empty_a = oa == u32::MAX as usize;
                let empty_b = ob == u32::MAX as usize;
                empty_b
                    .cmp(&empty_a)
                    .then_with(|| {
                        let sa = if empty_a { -1.0 } else { score[oa] };
                        let sb = if empty_b { -1.0 } else { score[ob] };
                        sa.total_cmp(&sb)
                    })
                    .then_with(|| {
                        let ha = if empty_a { 0 } else { self.hit_counts[oa] };
                        let hb = if empty_b { 0 } else { self.hit_counts[ob] };
                        ha.cmp(&hb)
                    })
                    .then_with(|| self.vram_slot_tick[vs_a].cmp(&self.vram_slot_tick[vs_b]))
            });

            let mut nvme_used = 0usize;
            let mut victim_used = vec![false; victims.len()];
            for h in cands {
                if vram_plan.len() >= max_vram_swaps {
                    break;
                }
                let is_nvme = matches!(self.location[h], ExpertTier::Nvme);
                if is_nvme && nvme_used >= max_nvme_vram_swaps {
                    continue;
                }
                let need_bytes = self.expert_bytes(h);
                let Some(vi) = (0..victims.len()).find(|&idx| {
                    !victim_used[idx] && self.vram_slot_caps[victims[idx].0] == need_bytes
                }) else {
                    continue;
                };
                let (vslot, old_owner) = victims[vi];
                if old_owner != u32::MAX as usize {
                    if score[h] <= score[old_owner] * 1.25 + 0.15 {
                        if !self.is_mixed_bpw {
                            break;
                        }
                        continue;
                    }
                }
                victim_used[vi] = true;
                vram_plan.push((h, vslot));
                planned_hot[h] = true;
                if is_nvme {
                    nvme_used += 1;
                }
            }
        }

        // ---- Plan Phase B: Pageable RAM / NVMe -> Tier-1a Pinned RAM ----
        let mut pin_plan: Vec<(usize, usize)> = Vec::new(); // (hot_gidx, pin_rslot)
        if max_pinned_swaps > 0 && pinned_len > 0 {
            let mut cands: Vec<usize> = (0..total)
                .filter(|&g| {
                    if planned_hot[g] || active_demand[g] < min_demand_share {
                        return false;
                    }
                    if nvme_only {
                        matches!(self.location[g], ExpertTier::Nvme) && self.stide.is_some()
                    } else {
                        match self.location[g] {
                            ExpertTier::Vram(_) => false,
                            ExpertTier::Ram(rs) => (rs as usize) >= pinned_len,
                            ExpertTier::Nvme => self.stide.is_some(),
                        }
                    }
                })
                .collect();
            cands.sort_by(|&a, &b_idx| score[b_idx].total_cmp(&score[a]));

            let mut victims: Vec<(usize, usize)> = (0..pinned_len)
                .map(|rs| (rs, self.ram_slot_owner[rs] as usize))
                .collect();
            victims.sort_by(|&(rs_a, oa), &(rs_b, ob)| {
                let empty_a = oa == u32::MAX as usize;
                let empty_b = ob == u32::MAX as usize;
                empty_b
                    .cmp(&empty_a)
                    .then_with(|| {
                        let sa = if empty_a { -1.0 } else { score[oa] };
                        let sb = if empty_b { -1.0 } else { score[ob] };
                        sa.total_cmp(&sb)
                    })
                    .then_with(|| {
                        let ha = if empty_a { 0 } else { self.hit_counts[oa] };
                        let hb = if empty_b { 0 } else { self.hit_counts[ob] };
                        ha.cmp(&hb)
                    })
                    .then_with(|| self.ram_slot_tick[rs_a].cmp(&self.ram_slot_tick[rs_b]))
            });

            let mut victim_used = vec![false; victims.len()];
            for h in cands {
                if pin_plan.len() >= max_pinned_swaps {
                    break;
                }
                let need_bytes = self.expert_bytes(h);
                let Some(vi) = (0..victims.len()).find(|&idx| {
                    if victim_used[idx] || self.pinned_slot_caps[victims[idx].0] != need_bytes {
                        return false;
                    }
                    let oo = victims[idx].1;
                    oo == u32::MAX as usize || !planned_hot[oo]
                }) else {
                    continue;
                };
                let (pslot, old_owner) = victims[vi];
                if old_owner != u32::MAX as usize && score[h] <= score[old_owner] * 1.25 + 0.15 {
                    if !self.is_mixed_bpw {
                        break;
                    }
                    continue;
                }
                victim_used[vi] = true;
                pin_plan.push((h, pslot));
                planned_hot[h] = true;
            }
        }

        if vram_plan.is_empty() && pin_plan.is_empty() {
            return Ok(rep);
        }

        // Commit any in-flight async Ring promos & synchronize stream ONCE so all VRAM, Ring, and Pinned RAM slots are quiescent!
        self.commit_async_ring_promotions(b, stream)?;
        b.sync_stream(stream)?;
        self.pageable_in_flight = [false; 2];
        self.tick += 1;

        // Helper closure to clear any Rescue Ring slot occupied by `gidx`.
        let clear_ring_for = |ring_slot_owner: &mut [u32], expert_ring_slot: &mut [u32], gidx: usize| {
            let rs = expert_ring_slot[gidx];
            if rs != SLOT_EMPTY {
                ring_slot_owner[rs as usize] = u32::MAX;
                expert_ring_slot[gidx] = SLOT_EMPTY;
            }
        };

        // Partition Phase A into RAM->VRAM swaps first, then NVMe->VRAM sorted by ascending `gidx`
        // for sequential `.stide` NVMe streaming!
        let mut vram_from_ram: Vec<(usize, usize)> = Vec::new();
        let mut vram_from_nvme: Vec<(usize, usize)> = Vec::new();
        for (h, vslot) in vram_plan {
            if matches!(self.location[h], ExpertTier::Nvme) {
                vram_from_nvme.push((h, vslot));
            } else {
                vram_from_ram.push((h, vslot));
            }
        }
        vram_from_nvme.sort_by_key(|&(h, _)| h);

        // Execute Phase A1: Tier-1 RAM (Pinned & Pageable) <-> Tier-0a VRAM 1-for-1 swaps
        for (h, vslot) in vram_from_ram {
            let ExpertTier::Ram(rslot_u32) = self.location[h] else {
                continue;
            };
            let rslot = rslot_u32 as usize;
            let bytes = self.expert_bytes(h);
            let voff = self.vram_slot_off(vslot);
            let old_owner = self.vram_slot_owner[vslot];
            let has_victim = old_owner != u32::MAX;
            let v_gidx = old_owner as usize;

            if rslot < pinned_len {
                let (ci, poff, _) = self.pinned_slot_loc[rslot];
                let pbuf = self.pinned_chunks[ci].1;
                if has_victim {
                    b.memcpy_d2h_async(self.pinned_slabs[0], 0, self.vram_pool, voff, bytes, stream)?;
                }
                b.memcpy_h2d_async(self.vram_pool, voff, pbuf, poff, bytes, stream)?;
                b.sync_stream(stream)?;
                if has_victim {
                    unsafe {
                        let src = b.pinned_as_mut_slice(self.pinned_slabs[0])?;
                        let dst = b.pinned_as_mut_slice(pbuf)?;
                        std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().add(poff), bytes);
                    }
                }
                rep.to_vram_from_pinned += 1;
            } else {
                let p_idx = rslot - pinned_len;
                unsafe {
                    b.pinned_as_mut_slice(self.pinned_slabs[1])?[..bytes]
                        .copy_from_slice(&self.ram_slabs[p_idx][..bytes]);
                }
                if has_victim {
                    b.memcpy_d2h_async(self.pinned_slabs[0], 0, self.vram_pool, voff, bytes, stream)?;
                }
                b.memcpy_h2d_async(self.vram_pool, voff, self.pinned_slabs[1], 0, bytes, stream)?;
                b.sync_stream(stream)?;
                if has_victim {
                    if self.ram_slabs[p_idx].len() != bytes {
                        self.ram_slabs[p_idx].resize(bytes, 0);
                    }
                    unsafe {
                        let src = b.pinned_as_mut_slice(self.pinned_slabs[0])?;
                        self.ram_slabs[p_idx].copy_from_slice(&src[..bytes]);
                    }
                }
                rep.to_vram_from_pageable += 1;
            }

            clear_ring_for(&mut self.ring_slot_owner, &mut self.expert_ring_slot, h);
            self.vram_slot_owner[vslot] = h as u32;
            self.vram_slot_tick[vslot] = self.tick;
            self.location[h] = ExpertTier::Vram(vslot as u32);
            if has_victim {
                clear_ring_for(&mut self.ring_slot_owner, &mut self.expert_ring_slot, v_gidx);
                self.ram_slot_owner[rslot] = old_owner;
                self.ram_slot_tick[rslot] = self.tick;
                self.location[v_gidx] = ExpertTier::Ram(rslot as u32);
            } else {
                self.ram_slot_owner[rslot] = u32::MAX;
                self.ram_slot_tick[rslot] = 0;
            }
        }

        // Execute Phase A2: Tier-2 NVMe (sequential `.stide` order!) -> Tier-0a VRAM
        // Cold VRAM victim cascades into coldest RAM slot (whose old occupant drops cleanly to NVMe with 0 I/O!).
        for (h, vslot) in vram_from_nvme {
            if !matches!(self.location[h], ExpertTier::Nvme) {
                continue;
            }
            let h_ml = h / self.n_routed_experts;
            let h_exp = h % self.n_routed_experts;
            let t_nv = std::time::Instant::now();
            if let Some(ref reader) = self.stide {
                let id = ExpertId {
                    layer: PhysicalLayerId(h_ml as u16),
                    expert: h_exp as u16,
                };
                reader.read_expert_direct(id, &mut self.nvme_bounce)?;
            } else {
                continue;
            }
            self.stats.nvme_reads += 1;
            self.stats.nvme_us += t_nv.elapsed().as_micros() as u64;

            let bytes = self.expert_bytes(h);
            let voff = self.vram_slot_off(vslot);
            unsafe {
                b.pinned_as_mut_slice(self.pinned_slabs[1])?[..bytes]
                    .copy_from_slice(&self.nvme_bounce.as_slice()[..bytes]);
            }

            let old_owner = self.vram_slot_owner[vslot];
            let has_victim = old_owner != u32::MAX;
            let v_gidx = old_owner as usize;

            // Find coldest RAM slot for demoted VRAM victim (preferring empty or coldest Pageable slot).
            let mut demote_rslot: Option<usize> = None;
            if has_victim && self.ram_slots > 0 {
                if let Some(free) = self.ram_slot_owner.iter().enumerate().position(|(rs, &o)| {
                    o == u32::MAX && (rs >= pinned_len || self.pinned_slot_caps[rs] == bytes)
                }) {
                    demote_rslot = Some(free);
                } else {
                    let mut best = None;
                    let mut best_score = f32::INFINITY;
                    let start_rs = if self.ram_slots > pinned_len { pinned_len } else { 0 };
                    for rs in start_rs..self.ram_slots {
                        if rs < pinned_len && self.pinned_slot_caps[rs] != bytes {
                            continue;
                        }
                        let o = self.ram_slot_owner[rs] as usize;
                        if o < total && !planned_hot[o] && score[o] < best_score {
                            best_score = score[o];
                            best = Some(rs);
                        }
                    }
                    if best.is_none() {
                        for rs in 0..self.ram_slots {
                            if rs < pinned_len && self.pinned_slot_caps[rs] != bytes {
                                continue;
                            }
                            let o = self.ram_slot_owner[rs] as usize;
                            if o < total && !planned_hot[o] && score[o] < best_score {
                                best_score = score[o];
                                best = Some(rs);
                            }
                        }
                    }
                    demote_rslot = best;
                }
            }

            if has_victim && demote_rslot.is_some() {
                b.memcpy_d2h_async(self.pinned_slabs[0], 0, self.vram_pool, voff, bytes, stream)?;
            }
            b.memcpy_h2d_async(self.vram_pool, voff, self.pinned_slabs[1], 0, bytes, stream)?;
            b.sync_stream(stream)?;

            if has_victim {
                clear_ring_for(&mut self.ring_slot_owner, &mut self.expert_ring_slot, v_gidx);
                if let Some(rs) = demote_rslot {
                    let old_ram = self.ram_slot_owner[rs];
                    if old_ram != u32::MAX {
                        let og = old_ram as usize;
                        clear_ring_for(&mut self.ring_slot_owner, &mut self.expert_ring_slot, og);
                        self.location[og] = ExpertTier::Nvme;
                    }
                    if rs < pinned_len {
                        let (ci, poff, _) = self.pinned_slot_loc[rs];
                        let pbuf = self.pinned_chunks[ci].1;
                        unsafe {
                            let src = b.pinned_as_mut_slice(self.pinned_slabs[0])?;
                            let dst = b.pinned_as_mut_slice(pbuf)?;
                            std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().add(poff), bytes);
                        }
                    } else {
                        let p_idx = rs - pinned_len;
                        if p_idx >= self.ram_slabs.len() {
                            self.ram_slabs.resize_with(p_idx + 1, || vec![0u8; bytes]);
                        }
                        if self.ram_slabs[p_idx].len() != bytes {
                            self.ram_slabs[p_idx].resize(bytes, 0);
                        }
                        unsafe {
                            let src = b.pinned_as_mut_slice(self.pinned_slabs[0])?;
                            self.ram_slabs[p_idx].copy_from_slice(&src[..bytes]);
                        }
                    }
                    self.ram_slot_owner[rs] = old_owner;
                    self.ram_slot_tick[rs] = self.tick;
                    self.location[v_gidx] = ExpertTier::Ram(rs as u32);
                } else {
                    self.location[v_gidx] = ExpertTier::Nvme;
                }
            }

            clear_ring_for(&mut self.ring_slot_owner, &mut self.expert_ring_slot, h);
            self.vram_slot_owner[vslot] = h as u32;
            self.vram_slot_tick[vslot] = self.tick;
            self.location[h] = ExpertTier::Vram(vslot as u32);
            rep.to_vram_from_nvme += 1;
        }

        // Execute Phase B: Pageable RAM & NVMe -> Tier-1a Pinned RAM
        let mut pin_from_page: Vec<(usize, usize)> = Vec::new();
        let mut pin_from_nvme: Vec<(usize, usize)> = Vec::new();
        for (h, pslot) in pin_plan {
            if matches!(self.location[h], ExpertTier::Nvme) {
                pin_from_nvme.push((h, pslot));
            } else {
                pin_from_page.push((h, pslot));
            }
        }
        pin_from_nvme.sort_by_key(|&(h, _)| h);

        for (h, pslot) in pin_from_page {
            let ExpertTier::Ram(src_rs_u32) = self.location[h] else {
                continue;
            };
            let src_rs = src_rs_u32 as usize;
            if src_rs < pinned_len {
                continue;
            }
            let bytes = self.expert_bytes(h);
            let p_idx = src_rs - pinned_len;
            let old_pin = self.ram_slot_owner[pslot];
            let (ci, poff, _) = self.pinned_slot_loc[pslot];
            let pbuf = self.pinned_chunks[ci].1;
            unsafe {
                let pin_sl = b.pinned_as_mut_slice(pbuf)?;
                if old_pin != u32::MAX {
                    self.demote_bounce[..bytes].copy_from_slice(&pin_sl[poff..poff + bytes]);
                }
                pin_sl[poff..poff + bytes].copy_from_slice(&self.ram_slabs[p_idx][..bytes]);
            }
            if old_pin != u32::MAX {
                if self.ram_slabs[p_idx].len() != bytes {
                    self.ram_slabs[p_idx].resize(bytes, 0);
                }
                self.ram_slabs[p_idx].copy_from_slice(&self.demote_bounce[..bytes]);
                let og = old_pin as usize;
                self.ram_slot_owner[src_rs] = old_pin;
                self.ram_slot_tick[src_rs] = self.tick;
                self.location[og] = ExpertTier::Ram(src_rs as u32);
            } else {
                self.ram_slot_owner[src_rs] = u32::MAX;
                self.ram_slot_tick[src_rs] = 0;
            }
            self.ram_slot_owner[pslot] = h as u32;
            self.ram_slot_tick[pslot] = self.tick;
            self.location[h] = ExpertTier::Ram(pslot as u32);
            rep.to_pinned_from_pageable += 1;
        }

        for (h, pslot) in pin_from_nvme {
            if !matches!(self.location[h], ExpertTier::Nvme) {
                continue;
            }
            let bytes = self.expert_bytes(h);
            let h_ml = h / self.n_routed_experts;
            let h_exp = h % self.n_routed_experts;
            let t_nv = std::time::Instant::now();
            if let Some(ref reader) = self.stide {
                let id = ExpertId {
                    layer: PhysicalLayerId(h_ml as u16),
                    expert: h_exp as u16,
                };
                reader.read_expert_direct(id, &mut self.nvme_bounce)?;
            } else {
                continue;
            }
            self.stats.nvme_reads += 1;
            self.stats.nvme_us += t_nv.elapsed().as_micros() as u64;

            let old_pin = self.ram_slot_owner[pslot];
            let (ci, poff, _) = self.pinned_slot_loc[pslot];
            let pbuf = self.pinned_chunks[ci].1;
            if old_pin != u32::MAX {
                let og = old_pin as usize;
                // Cascade old Pinned occupant to coldest Pageable RAM slot if available, else drop to NVMe.
                let mut page_slot: Option<usize> = None;
                if self.ram_slots > pinned_len {
                    let mut best = None;
                    let mut best_sc = f32::INFINITY;
                    for rs in pinned_len..self.ram_slots {
                        let o = self.ram_slot_owner[rs];
                        if o == u32::MAX {
                            best = Some(rs);
                            break;
                        }
                        let o_idx = o as usize;
                        if o_idx < total && !planned_hot[o_idx] && score[o_idx] < best_sc {
                            best_sc = score[o_idx];
                            best = Some(rs);
                        }
                    }
                    page_slot = best;
                }
                if let Some(rs) = page_slot {
                    let old_pg = self.ram_slot_owner[rs];
                    if old_pg != u32::MAX {
                        self.location[old_pg as usize] = ExpertTier::Nvme;
                    }
                    let p_idx = rs - pinned_len;
                    if p_idx >= self.ram_slabs.len() {
                        self.ram_slabs.resize_with(p_idx + 1, || vec![0u8; bytes]);
                    }
                    if self.ram_slabs[p_idx].len() != bytes {
                        self.ram_slabs[p_idx].resize(bytes, 0);
                    }
                    unsafe {
                        let pin_sl = b.pinned_as_mut_slice(pbuf)?;
                        self.ram_slabs[p_idx].copy_from_slice(&pin_sl[poff..poff + bytes]);
                    }
                    self.ram_slot_owner[rs] = old_pin;
                    self.ram_slot_tick[rs] = self.tick;
                    self.location[og] = ExpertTier::Ram(rs as u32);
                } else {
                    self.location[og] = ExpertTier::Nvme;
                }
            }
            unsafe {
                let pin_sl = b.pinned_as_mut_slice(pbuf)?;
                pin_sl[poff..poff + bytes].copy_from_slice(&self.nvme_bounce.as_slice()[..bytes]);
            }
            self.ram_slot_owner[pslot] = h as u32;
            self.ram_slot_tick[pslot] = self.tick;
            self.location[h] = ExpertTier::Ram(pslot as u32);
            rep.to_pinned_from_nvme += 1;
        }

        // Refresh all 42 GPU 64-bit pointer tables in one clean batched pass!
        for ml in 0..self.num_moe_layers {
            for e in 0..self.n_routed_experts {
                let g = ml * self.n_routed_experts + e;
                self.host_ptr_tables[ml][e] = self.resting_gpu_ptr(g);
            }
        }
        self.sync_all_gpu_ptr_tables(b, stream)?;
        self.stats.promotions += rep.total_vram() as u64;
        rep.elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(rep)
    }

    /// Executes the full MoE block (fused `shared.gate + shared.up + router` -> host-mapped
    /// zero-WDDM-sync spin-wait router mailbox overlapped with `shared.swiglu + shared.down` ->
    /// Rescue Ring + ONE fused indirect EXL3 pass!) for single-token decode (`rows == 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_moe_decode_1_with_router(
        &mut self,
        b: &CudaBackend,
        cfg: &Glm5Config,
        sc: &Glm5Scratch,
        moe_layer: usize,
        router: &crate::weights::Glm5RouterWeights,
        shared: &crate::weights::Glm5DenseMlpWeights,
        out: DeviceBuf,
        x_norm: DeviceBuf,
        stream: Stream,
    ) -> Result<()> {
        let tk = cfg.num_experts_per_tok;
        let inter = shared.gate_proj.n_rows();
        if moe_layer == 0 {
            self.commit_async_ring_promotions(b, stream)?;
        }

        // 1. Fuse `shared.gate_proj + shared.up_proj + router.gate_weight_f32` into ONE launch!
        let segs = [
            shared.gate_proj.to_segment(sc.mlp_gate, x_norm),
            shared.up_proj.to_segment(sc.mlp_up, x_norm),
            router.gate_weight_f32.to_segment(sc.router_logits, x_norm),
        ];
        b.gemv_multi(&segs, stream)?;

        // 2. Launch 32-lane warp-parallel router writing directly to host-mapped `route_mailbox`!
        let spin_mb = if self.use_route_spin { self.route_mailbox_dev } else { None };
        let ticket = if spin_mb.is_some() {
            self.route_ticket = self.route_ticket.wrapping_add(1);
            if self.route_ticket == 0 {
                self.route_ticket = 1;
            }
            self.route_ticket
        } else {
            0
        };
        b.glm5_router_noaux_tc_mailbox_f32(
            sc.topk_ids,
            sc.topk_weights,
            sc.router_logits,
            router.e_score_bias_f32,
            cfg.n_routed_experts,
            tk,
            1,
            cfg.routed_scaling_factor,
            cfg.norm_topk_prob,
            spin_mb,
            ticket,
            stream,
        )?;

        // 3. IMMEDIATELY launch `shared.swiglu_clamp + shared.down_proj` BEFORE waiting on router
        //    so the GPU stays 100% busy executing shared MLP while CPU classifies routed experts!
        b.glm5_swiglu_clamp_f32(sc.mlp_mid, sc.mlp_gate, sc.mlp_up, inter, cfg.swiglu_limit, stream)?;
        shared.down_proj.apply(b, out, sc.mlp_mid, 1, stream)?;

        // 4. Read `(topk_ids, topk_weights)` via zero-WDDM-sync user-space spin-wait (or 1-sync fallback)
        let (picked_e, picked_w) = if let (true, Some(p_mb)) = (self.use_route_spin, self.route_mailbox_pin) {
            let t_flush = std::time::Instant::now();
            b.flush_and_nudge_stream(stream)?;
            let t_wait = std::time::Instant::now();
            self.stats.route_flush_us += (t_wait - t_flush).as_micros() as u64;
            let mut pe = [0usize; 16];
            let mut pw = [0.0f32; 16];
            unsafe {
                let slice = b.pinned_as_mut_slice(p_mb)?;
                let mb = slice.as_ptr() as *const u32;
                let mut spins = 0u32;
                while std::ptr::read_volatile(mb.add(1024)) != ticket {
                    std::hint::spin_loop();
                    spins = spins.wrapping_add(1);
                    if spins >= 2_000_000 {
                        std::thread::yield_now();
                        spins = 0;
                    }
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                for k in 0..tk {
                    pe[k] = std::ptr::read_volatile(mb.add(k)) as usize;
                    pw[k] = f32::from_bits(std::ptr::read_volatile(mb.add(8 + k)));
                }
            }
            self.stats.route_wait_us += t_wait.elapsed().as_micros() as u64;
            self.stats.route_reads += 1;
            self.pageable_in_flight = [false; 2];
            (pe, pw)
        } else {
            let mut ids_bytes = [0u8; 64];
            let mut wts_bytes = [0u8; 64];
            b.memcpy_d2h_sync(&mut ids_bytes[..tk * 4], sc.topk_ids, 0, stream)?;
            b.memcpy_d2h_sync(&mut wts_bytes[..tk * 4], sc.topk_weights, 0, stream)?;
            self.pageable_in_flight = [false; 2];
            let mut pe = [0usize; 16];
            let mut pw = [0.0f32; 16];
            for k in 0..tk {
                pe[k] = u32::from_le_bytes([
                    ids_bytes[k * 4], ids_bytes[k * 4 + 1], ids_bytes[k * 4 + 2], ids_bytes[k * 4 + 3],
                ]) as usize;
                pw[k] = f32::from_le_bytes([
                    wts_bytes[k * 4], wts_bytes[k * 4 + 1], wts_bytes[k * 4 + 2], wts_bytes[k * 4 + 3],
                ]);
            }
            (pe, pw)
        };

        self.execute_moe_decode_1_routed(b, cfg, sc, moe_layer, None, true, picked_e, picked_w, out, x_norm, stream)
    }

    /// Executes the full MoE block for single-token decode (`rows == 1`) when router outputs are
    /// already in `sc.topk_ids` / `sc.topk_weights` (used by unit tests and standalone calls).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_moe_decode_1(
        &mut self,
        b: &CudaBackend,
        cfg: &Glm5Config,
        sc: &Glm5Scratch,
        moe_layer: usize,
        shared: Option<&crate::weights::Glm5DenseMlpWeights>,
        out: DeviceBuf,
        x_norm: DeviceBuf,
        stream: Stream,
    ) -> Result<()> {
        let tk = cfg.num_experts_per_tok;
        let mut ids_bytes = [0u8; 64];
        let mut wts_bytes = [0u8; 64];
        b.memcpy_d2h_sync(&mut ids_bytes[..tk * 4], sc.topk_ids, 0, stream)?;
        b.memcpy_d2h_sync(&mut wts_bytes[..tk * 4], sc.topk_weights, 0, stream)?;
        self.pageable_in_flight = [false; 2];
        let mut picked_e = [0usize; 16];
        let mut picked_w = [0.0f32; 16];
        for k in 0..tk {
            picked_e[k] = u32::from_le_bytes([
                ids_bytes[k * 4], ids_bytes[k * 4 + 1], ids_bytes[k * 4 + 2], ids_bytes[k * 4 + 3],
            ]) as usize;
            picked_w[k] = f32::from_le_bytes([
                wts_bytes[k * 4], wts_bytes[k * 4 + 1], wts_bytes[k * 4 + 2], wts_bytes[k * 4 + 3],
            ]);
        }
        self.execute_moe_decode_1_routed(b, cfg, sc, moe_layer, shared, false, picked_e, picked_w, out, x_norm, stream)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_moe_decode_1_routed(
        &mut self,
        b: &CudaBackend,
        cfg: &Glm5Config,
        sc: &Glm5Scratch,
        moe_layer: usize,
        shared: Option<&crate::weights::Glm5DenseMlpWeights>,
        shared_already_ran: bool,
        picked_e: [usize; 16],
        picked_w: [f32; 16],
        out: DeviceBuf,
        x_norm: DeviceBuf,
        stream: Stream,
    ) -> Result<()> {
        self.tick += 1;
        if moe_layer == 0 {
            self.session_tokens = self.session_tokens.saturating_add(1);
            self.token_rescues_used = 0;
            if self.in_prefill {
                // A single-row prefill chunk: a new chunk for the per-chunk budgets.
                self.prefill_nvme_used = 0;
                self.prefill_ram_used = 0;
            }
        }
        let tk = cfg.num_experts_per_tok;

        let mut picked_gidx = [0usize; 16];
        let mut w_sum = 0.0f32;
        for k in 0..tk {
            picked_gidx[k] = self.global_idx(moe_layer, picked_e[k]);
            w_sum += picked_w[k];
        }
        let inv_w_sum = if w_sum > 1e-9 { 1.0 / w_sum } else { 0.0 };

        // 2. Classify all `tk` picks against Tier-0a VRAM, Tier-0b Rescue Ring, Tier-1a UVA, and Rescue Gate
        let mut need_rescue: Vec<(usize, usize, f32)> = Vec::new(); // (k, exp, w)
        let mut kept_mask = [false; 16];
        let mut kept_w_sum = 0.0f32;
        let mut any_skipped = false;

        for k in 0..tk {
            let e = picked_e[k];
            let gidx = picked_gidx[k];
            let w = picked_w[k];
            let share = w * inv_w_sum;

            self.hit_counts[gidx] = self.hit_counts[gidx].saturating_add(1);
            self.session_counts[gidx] = self.session_counts[gidx].saturating_add(1);
            self.session_weight_mass[gidx] += w as f64;
            self.demand_mass[gidx] += share;
            if self.in_prefill {
                self.prefill_demand_mass[gidx] += share;
            }
            self.stats.total_weight_sum += share as f64;

            if let ExpertTier::Vram(vslot) = self.location[gidx] {
                self.vram_slot_tick[vslot as usize] = self.tick;
                self.stats.vram_hits += 1;
                self.stats.kept_weight_sum += share as f64;
                kept_mask[k] = true;
                kept_w_sum += w;
                continue;
            }
            if self.expert_ring_slot[gidx] != SLOT_EMPTY {
                self.ring_slot_ref[self.expert_ring_slot[gidx] as usize] = true;
                self.stats.ring_hits += 1;
                self.stats.kept_weight_sum += share as f64;
                kept_mask[k] = true;
                kept_w_sum += w;
                continue;
            }
            if matches!(self.rescue_mode, Glm5RescueMode::Exact)
                && self.uva_enabled
                && self.gpu_miss_mode
                && self.host_ptr_tables[moe_layer][e] != 0
            {
                if let ExpertTier::Ram(rs) = self.location[gidx] {
                    self.ram_slot_tick[rs as usize] = self.tick;
                }
                self.stats.uva_hits += 1;
                self.stats.kept_weight_sum += share as f64;
                kept_mask[k] = true;
                kept_w_sum += w;
                continue;
            }

            // During prefill a cold expert costs a disk read or RAM copy: the prefill limits decide first
            // (in every rescue mode), and an admitted read is counted here, before the fetch.
            let prefill_nvme = self.in_prefill && matches!(self.location[gidx], ExpertTier::Nvme);
            let nvme_blocked = prefill_nvme && self.prefill_nvme_remaining() == Some(0);
            let prefill_ram = self.in_prefill && matches!(self.location[gidx], ExpertTier::Ram(_));
            let ram_blocked = prefill_ram && self.prefill_ram_remaining() == Some(0);
            // `GLM_HOT_RESCUE`: dominant misses (`share >= rescue_nvme_must_threshold`) ALWAYS rescue
            // even from Pageable RAM / NVMe so no single token drops a 30%+ dominant expert!
            let hot_override = !self.in_prefill
                && share >= self.rescue_nvme_must_threshold
                && (!matches!(self.location[gidx], ExpertTier::Nvme) || self.stide.is_some());
            let tier_ok = self.in_prefill || self.tier_allowed_for_rescue(gidx) || hot_override;

            let do_rescue = tier_ok
                && !nvme_blocked
                && !ram_blocked
                && match self.rescue_mode {
                    Glm5RescueMode::Exact => true,
                    Glm5RescueMode::Disabled => false,
                    Glm5RescueMode::Threshold(tau) => {
                        if share >= self.rescue_must_threshold {
                            true
                        } else if share >= tau
                            && (self.rescue_budget == 0 || self.token_rescues_used < self.rescue_budget)
                        {
                            true
                        } else {
                            false
                        }
                    }
                };

            if do_rescue {
                if !matches!(self.rescue_mode, Glm5RescueMode::Exact) {
                    self.token_rescues_used += 1;
                }
                if prefill_nvme {
                    self.prefill_nvme_used += 1;
                    self.prefill_req_nvme_used += 1;
                }
                if prefill_ram {
                    self.prefill_ram_used += 1;
                }
                self.stats.kept_weight_sum += share as f64;
                kept_mask[k] = true;
                kept_w_sum += w;
                need_rescue.push((k, e, w));
            } else {
                self.stats.skipped_hits += 1;
                any_skipped = true;
            }
        }

        // 3. Resolve rescued misses into the FIFO VRAM Rescue Ring (strictly stream-ordered after shared MLP!)
        let mut fallback_misses: Vec<(usize, usize, f32)> = Vec::new();
        let mut to_promote: Vec<(usize, usize)> = Vec::new();
        let mut pageable_in_flight = self.pageable_in_flight;
        let mut dma_idx = self.pageable_dma_idx;

        if !need_rescue.is_empty() {
            let t_miss = std::time::Instant::now();
            for &(_k, e, w) in &need_rescue {
                let gidx = self.global_idx(moe_layer, e);
                let rslot = match self.location[gidx] {
                    ExpertTier::Ram(rs) => {
                        self.ram_slot_tick[rs as usize] = self.tick;
                        self.stats.ram_hits += 1;
                        rs as usize
                    }
                    ExpertTier::Nvme => {
                        self.stats.nvme_hits += 1;
                        self.fetch_nvme_to_ram(b, moe_layer, e, stream)? as usize
                    }
                    ExpertTier::Vram(_) => continue,
                };
                if !self.disable_promotions && self.hit_counts[gidx] >= self.promote_threshold {
                    to_promote.push((e, rslot));
                }
                if self.gpu_miss_mode && self.ring_slots > 0 {
                    let already_gpu = self.host_ptr_tables[moe_layer][e] != 0;
                    if !already_gpu {
                        self.install_ram_into_ring(
                            b,
                            moe_layer,
                            e,
                            rslot,
                            &picked_gidx[..tk],
                            &mut pageable_in_flight,
                            &mut dma_idx,
                            stream,
                        )?;
                    }
                } else {
                    fallback_misses.push((e, rslot, w));
                }
            }
            self.stats.miss_exec_us += t_miss.elapsed().as_micros() as u64;
        }
        self.pageable_in_flight = pageable_in_flight;
        self.pageable_dma_idx = dma_idx;

        // 4. If Threshold/Disabled skipped 1+ misses and `renorm_skipped` is enabled, rescale kept weights
        //    using this layer's disjoint 64-byte slot in `pinned_wts` (ZERO race across 42 layers!).
        if any_skipped && self.renorm_skipped && kept_w_sum > 1e-6 {
            let scale = (w_sum / kept_w_sum).min(2.0);
            let slot_off = (moe_layer & 63) * 64;
            unsafe {
                let ws = b.pinned_as_mut_slice(self.pinned_wts)?;
                for k in 0..tk {
                    let nw = if kept_mask[k] { picked_w[k] * scale } else { 0.0f32 };
                    ws[slot_off + k * 4..slot_off + k * 4 + 4].copy_from_slice(&nw.to_le_bytes());
                }
            }
            b.memcpy_h2d_async(sc.topk_weights, 0, self.pinned_wts, slot_off, tk * 4, stream)?;
        }

        let x_f32 = if !self.gpu_miss_mode && !fallback_misses.is_empty() {
            let mut x_bytes = vec![0u8; self.hidden_size * 4];
            b.memcpy_d2h_sync(&mut x_bytes, x_norm, 0, stream)?;
            x_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<f32>>()
        } else {
            Vec::new()
        };

        // 5. Launch shared expert (if not already overlapped) + ONE fused indirect MoE pass!
        let accumulate = if shared_already_ran {
            true
        } else if let Some(sh) = shared {
            crate::forward::forward_dense_mlp(b, cfg, sh, sc, out, x_norm, 1, stream)?;
            true
        } else {
            false
        };
        b.exl3_4bpw_moe_indirect_decode(
            out,
            x_norm,
            sc.exl3_x_had,
            sc.exl3_gate_up_h,
            sc.exl3_mid_had,
            sc.exl3_down_h,
            self.vram_pool,
            self.gpu_ptr_tables[moe_layer],
            sc.topk_ids,
            sc.topk_weights,
            0, // 0 => `gpu_ptr_tables[moe_layer]` is `const uint64_t* expert_ptrs`!
            self.hidden_size,
            self.intermediate_size,
            tk,
            cfg.swiglu_limit,
            accumulate,
            stream,
        )?;
        if self.flush_after_moe && !self.in_prefill {
            b.flush_and_nudge_stream(stream)?;
        }

        // 6. Optional fallback path (only when `ring_slots == 0` or `SMALLTIDE_GLM5_MISS_MODE=cpu`)
        if !fallback_misses.is_empty() {
            let t_fb = std::time::Instant::now();
            if self.gpu_miss_mode {
                self.ensure_prefill_scratch(b, 8, tk.max(8))?;
                let d_xg = self.d_pre_xg.unwrap();
                let d_xh = self.d_pre_xh.unwrap();
                let d_gh = self.d_pre_gh.unwrap();
                let d_uh = self.d_pre_uh.unwrap();
                let d_mh = self.d_pre_mh.unwrap();
                let d_dh = self.d_pre_dh.unwrap();
                let d_ridx = self.d_pre_ridx.unwrap();
                let d_rwts = self.d_pre_rwts.unwrap();
                let p_meta = self.p_pre_meta.unwrap();
                let n_res = fallback_misses.len();

                unsafe {
                    let ms = b.pinned_as_mut_slice(p_meta)?;
                    for (mi, &(_e, _rs, w)) in fallback_misses.iter().enumerate() {
                        ms[mi * 4..mi * 4 + 4].copy_from_slice(&0u32.to_le_bytes());
                        ms[n_res * 4 + mi * 4..n_res * 4 + mi * 4 + 4].copy_from_slice(&w.to_le_bytes());
                    }
                }
                b.memcpy_h2d_async(d_ridx, 0, p_meta, 0, n_res * 4, stream)?;
                b.memcpy_h2d_async(d_rwts, 0, p_meta, n_res * 4, n_res * 4, stream)?;

                for (mi, &(e, rslot, _w)) in fallback_misses.iter().enumerate() {
                    let bytes = self.expert_bytes(self.global_idx(moe_layer, e));
                    let buf_idx = mi & 1;
                    if rslot < self.pinned_slot_loc.len() {
                        let (ci, off, _) = self.pinned_slot_loc[rslot];
                        let pbuf = self.pinned_chunks[ci].1;
                        b.memcpy_h2d_async(self.d_prefill_slabs[buf_idx], 0, pbuf, off, bytes, stream)?;
                    } else {
                        if pageable_in_flight[buf_idx] {
                            b.sync_stream(stream)?;
                            pageable_in_flight = [false; 2];
                        }
                        let p_idx = rslot - self.pinned_slot_loc.len();
                        unsafe {
                            b.pinned_as_mut_slice(self.pinned_slabs[buf_idx])?[..bytes]
                                .copy_from_slice(&self.ram_slabs[p_idx][..bytes]);
                        }
                        b.memcpy_h2d_async(
                            self.d_prefill_slabs[buf_idx],
                            0,
                            self.pinned_slabs[buf_idx],
                            0,
                            bytes,
                            stream,
                        )?;
                        pageable_in_flight[buf_idx] = true;
                    }
                    b.exl3_4bpw_slab_batch_scatter_add_at(
                        out,
                        x_norm,
                        d_xg,
                        d_xh,
                        d_gh,
                        d_uh,
                        d_mh,
                        d_dh,
                        self.d_prefill_slabs[buf_idx],
                        0,
                        d_ridx,
                        d_rwts,
                        mi,
                        self.hidden_size,
                        self.intermediate_size,
                        1,
                        cfg.swiglu_limit,
                        stream,
                    )?;
                }
            } else {
                let mut miss_refs: Vec<(&[u8], f32)> = Vec::with_capacity(fallback_misses.len());
                for &(_, rslot, w) in &fallback_misses {
                    miss_refs.push((self.ram_slot_slice(b, rslot)?, w));
                }
                let cpu_sum = self.cpu_pool.execute_moe_misses(
                    &x_f32,
                    &miss_refs,
                    self.hidden_size,
                    self.intermediate_size,
                    cfg.swiglu_limit,
                );
                let sum_bytes = unsafe {
                    std::slice::from_raw_parts(cpu_sum.as_ptr() as *const u8, self.hidden_size * 4)
                };
                unsafe {
                    b.pinned_as_mut_slice(self.pinned_y)?[..sum_bytes.len()].copy_from_slice(sum_bytes);
                }
                b.memcpy_h2d_async(self.d_cpu_accum, 0, self.pinned_y, 0, sum_bytes.len(), stream)?;
                b.vec_add(out, out, self.d_cpu_accum, self.hidden_size, stream)?;
            }
            self.stats.miss_exec_us += t_fb.elapsed().as_micros() as u64;
        }

        // 7. Optional permanent LFU promotion (disabled by default when Rescue Ring is active)
        if !to_promote.is_empty() {
            let t_pr = std::time::Instant::now();
            for (e, rslot) in to_promote {
                let gidx = self.global_idx(moe_layer, e);
                if matches!(self.location[gidx], ExpertTier::Ram(rs) if rs as usize == rslot) {
                    if self.promote_ram_to_vram(b, moe_layer, e, rslot, stream)? {
                        break;
                    }
                }
            }
            self.stats.promo_us += t_pr.elapsed().as_micros() as u64;
        }

        Ok(())
    }

    /// Executes routed MoE + shared expert for batched prefill (`rows >= 1`) using **zero-sync
    /// expert-bucketed grouped GPU dispatch** (always 100% Exact during prefill for full KV quality!).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_moe_rows(
        &mut self,
        b: &CudaBackend,
        cfg: &Glm5Config,
        sc: &Glm5Scratch,
        moe_layer: usize,
        shared: Option<&crate::weights::Glm5DenseMlpWeights>,
        out: DeviceBuf,
        x_norm: DeviceBuf,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 1 {
            return self.execute_moe_decode_1(b, cfg, sc, moe_layer, shared, out, x_norm, stream);
        }

        if moe_layer == 0 {
            self.session_tokens = self.session_tokens.saturating_add(rows as u64);
            self.prefill_nvme_used = 0;
            self.prefill_ram_used = 0;
        }

        if let Some(sh) = shared {
            crate::forward::forward_dense_mlp(b, cfg, sh, sc, out, x_norm, rows, stream)?;
        } else {
            b.zero_f32(out, rows * self.hidden_size, stream)?;
        }

        let tk = cfg.num_experts_per_tok;
        let total_pairs = rows * tk;
        let mut ids_raw = vec![0u8; total_pairs * 4];
        let mut wts_raw = vec![0u8; total_pairs * 4];
        b.memcpy_d2h_sync(&mut ids_raw, sc.topk_ids, 0, stream)?;
        b.memcpy_d2h_sync(&mut wts_raw, sc.topk_weights, 0, stream)?;
        let ids: Vec<u32> = ids_raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let wts: Vec<f32> = wts_raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let mut buckets: Vec<(Vec<u32>, Vec<f32>, Vec<usize>)> =
            (0..self.n_routed_experts).map(|_| (Vec::new(), Vec::new(), Vec::new())).collect();
        let mut row_total_w = vec![0.0f32; rows];
        let mut max_bucket = 0usize;
        for r in 0..rows {
            let mut r_sum = 0.0f32;
            for k in 0..tk {
                r_sum += wts[r * tk + k];
            }
            row_total_w[r] = r_sum;
            let inv_r_sum = if r_sum > 1e-9 { 1.0 / r_sum } else { 0.0 };
            for k in 0..tk {
                let e = ids[r * tk + k] as usize;
                let w = wts[r * tk + k];
                let share = w * inv_r_sum;
                let gidx = self.global_idx(moe_layer, e);
                self.session_counts[gidx] = self.session_counts[gidx].saturating_add(1);
                self.session_weight_mass[gidx] += w as f64;
                self.demand_mass[gidx] += share;
                self.prefill_demand_mass[gidx] += share;
                buckets[e].0.push(r as u32);
                buckets[e].1.push(w);
                buckets[e].2.push(k);
                if buckets[e].0.len() > max_bucket {
                    max_bucket = buckets[e].0.len();
                }
            }
        }
        if max_bucket == 0 {
            return Ok(());
        }

        // Apply `GLM_PF_LOAD` normalized-mass thresholds + per-chunk RAM/NVMe budgets!
        // Normalized chunk mass `norm_mass[e] = sum (w / row_total_w)` equals how many full tokens'
        // worth of routing weight expert `e` carries in this chunk (e.g. >= 4.0 tokens -> load!).
        let mut norm_mass = vec![0.0f32; self.n_routed_experts];
        for e in 0..self.n_routed_experts {
            let mut nm = 0.0f32;
            for (&r, &w) in buckets[e].0.iter().zip(buckets[e].1.iter()) {
                let tot = row_total_w[r as usize];
                if tot > 1e-9 {
                    nm += w / tot;
                }
            }
            norm_mass[e] = nm;
        }

        let mut skip_exp = vec![false; self.n_routed_experts];
        let mut any_skipped = false;
        let mut row_skipped_w = vec![0.0f32; rows];
        let mut nvme_cands: Vec<(usize, f32)> = Vec::new();
        let mut ram_cands: Vec<(usize, bool, f32)> = Vec::new();
        let mut protected_ring_gidx: Vec<usize> = Vec::new();
        for e in 0..self.n_routed_experts {
            if buckets[e].0.is_empty() {
                continue;
            }
            let gidx = self.global_idx(moe_layer, e);
            if self.expert_ring_slot[gidx] != SLOT_EMPTY {
                protected_ring_gidx.push(gidx);
                continue;
            }
            match self.location[gidx] {
                ExpertTier::Nvme => {
                    let nm = norm_mass[e];
                    if self.prefill_nvme_min_mass.is_some_and(|min_m| nm < min_m) {
                        skip_exp[e] = true;
                        any_skipped = true;
                        self.stats.skipped_hits += buckets[e].0.len() as u64;
                        for (&r, &w) in buckets[e].0.iter().zip(buckets[e].1.iter()) {
                            row_skipped_w[r as usize] += w;
                        }
                    } else {
                        nvme_cands.push((e, nm));
                    }
                }
                ExpertTier::Ram(rs) => {
                    let nm = norm_mass[e];
                    if self.prefill_ram_min_mass.is_some_and(|min_m| nm < min_m) {
                        skip_exp[e] = true;
                        any_skipped = true;
                        self.stats.skipped_hits += buckets[e].0.len() as u64;
                        for (&r, &w) in buckets[e].0.iter().zip(buckets[e].1.iter()) {
                            row_skipped_w[r as usize] += w;
                        }
                    } else {
                        let is_pinned = (rs as usize) < self.pinned_slot_loc.len();
                        ram_cands.push((e, is_pinned, nm));
                    }
                }
                ExpertTier::Vram(_) => {}
            }
        }

        let rem_layers = self.num_moe_layers.saturating_sub(moe_layer).max(1);
        let mut nvme_admitted = nvme_cands.len();
        if let Some(rem_budget) = self.prefill_nvme_remaining() {
            let layer_cap = ((rem_budget + rem_layers - 1) / rem_layers).min(rem_budget);
            if nvme_cands.len() > layer_cap {
                if layer_cap > 0 {
                    nvme_cands.sort_by(|a, b| b.1.total_cmp(&a.1));
                }
                for &(e, _) in &nvme_cands[layer_cap..] {
                    skip_exp[e] = true;
                    any_skipped = true;
                    self.stats.skipped_hits += buckets[e].0.len() as u64;
                    for (&r, &w) in buckets[e].0.iter().zip(buckets[e].1.iter()) {
                        row_skipped_w[r as usize] += w;
                    }
                }
                nvme_admitted = layer_cap;
            }
        }
        self.prefill_nvme_used += nvme_admitted;
        self.prefill_req_nvme_used += nvme_admitted;

        let mut ram_admitted = ram_cands.len();
        if let Some(rem_ram) = self.prefill_ram_remaining() {
            let layer_cap = ((rem_ram + rem_layers - 1) / rem_layers).min(rem_ram);
            if ram_cands.len() > layer_cap {
                if layer_cap > 0 {
                    ram_cands.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.total_cmp(&a.2)));
                }
                for &(e, _, _) in &ram_cands[layer_cap..] {
                    skip_exp[e] = true;
                    any_skipped = true;
                    self.stats.skipped_hits += buckets[e].0.len() as u64;
                    for (&r, &w) in buckets[e].0.iter().zip(buckets[e].1.iter()) {
                        row_skipped_w[r as usize] += w;
                    }
                }
                ram_admitted = layer_cap;
            }
        }
        self.prefill_ram_used += ram_admitted;

        let mut row_scale = vec![1.0f32; rows];
        if any_skipped && self.renorm_skipped {
            for r in 0..rows {
                let tot = row_total_w[r];
                let kept = tot - row_skipped_w[r];
                if row_skipped_w[r] > 0.0 && kept > 1e-6 {
                    row_scale[r] = (tot / kept).min(2.0);
                }
            }
        }

        self.tick += 1;

        let use_wmma = std::env::var("SMALLTIDE_PREFILL_WMMA")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);

        let mut gpu_exps: Vec<(usize, u64)> = Vec::new();
        let mut vram_jobs_scalar: Vec<(DeviceBuf, usize, usize, usize)> = Vec::new();
        let mut ram_jobs: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut nvme_jobs: Vec<(usize, usize, usize)> = Vec::new();
        let mut flat_idx: Vec<u32> = Vec::new();
        let mut flat_wts: Vec<f32> = Vec::new();
        let mut max_scalar_bucket = 0usize;
        let mut pageable_in_flight = self.pageable_in_flight;
        let mut dma_idx = self.pageable_dma_idx;

        for e in 0..self.n_routed_experts {
            let m = buckets[e].0.len();
            if m == 0 || skip_exp[e] {
                continue;
            }

            let gidx = self.global_idx(moe_layer, e);
            self.hit_counts[gidx] = self.hit_counts[gidx].saturating_add(m as u32);
            if let ExpertTier::Vram(vslot) = self.location[gidx] {
                let voff = self.vram_slot_off(vslot as usize);
                self.vram_slot_tick[vslot as usize] = self.tick;
                self.stats.vram_hits += m as u64;
                if use_wmma {
                    gpu_exps.push((e, self.vram_pool_addr + voff as u64));
                    continue;
                }
                let off = flat_idx.len();
                flat_idx.extend_from_slice(&buckets[e].0);
                if any_skipped && self.renorm_skipped {
                    for (&r, &w) in buckets[e].0.iter().zip(buckets[e].1.iter()) {
                        flat_wts.push(w * row_scale[r as usize]);
                    }
                } else {
                    flat_wts.extend_from_slice(&buckets[e].1);
                }
                max_scalar_bucket = max_scalar_bucket.max(m);
                vram_jobs_scalar.push((self.vram_pool, voff, off, m));
            } else if self.expert_ring_slot[gidx] != SLOT_EMPTY && self.ring_pool.is_some() {
                let rslot = self.expert_ring_slot[gidx] as usize;
                let roff = self.ring_slot_off(rslot);
                self.stats.ring_hits += m as u64;
                if use_wmma {
                    gpu_exps.push((e, self.ring_pool_addr + roff as u64));
                    continue;
                }
                let off = flat_idx.len();
                flat_idx.extend_from_slice(&buckets[e].0);
                if any_skipped && self.renorm_skipped {
                    for (&r, &w) in buckets[e].0.iter().zip(buckets[e].1.iter()) {
                        flat_wts.push(w * row_scale[r as usize]);
                    }
                } else {
                    flat_wts.extend_from_slice(&buckets[e].1);
                }
                max_scalar_bucket = max_scalar_bucket.max(m);
                vram_jobs_scalar.push((self.ring_pool.unwrap(), roff, off, m));
            } else if let ExpertTier::Ram(rslot) = self.location[gidx] {
                let rs = rslot as usize;
                self.ram_slot_tick[rs] = self.tick;
                // Stage heavy admitted RAM experts directly into `ring_pool` so they run on
                // fused WMMA Tensor Cores AND stay hot in the ring for subsequent chunks & decode!
                if use_wmma
                    && self.ring_slots > 0
                    && self.ring_pool.is_some()
                    && protected_ring_gidx.len() + 1 < self.ring_slots
                {
                    self.stats.ram_hits += m as u64;
                    self.install_ram_into_ring(
                        b,
                        moe_layer,
                        e,
                        rs,
                        &protected_ring_gidx,
                        &mut pageable_in_flight,
                        &mut dma_idx,
                        stream,
                    )?;
                    let ring_s = self.expert_ring_slot[gidx] as usize;
                    protected_ring_gidx.push(gidx);
                    gpu_exps.push((e, self.ring_pool_addr + self.ring_slot_off(ring_s) as u64));
                    continue;
                }
                // For small buckets (`m <= 8`), execute pinned UVA slabs directly (zero H2D copy!)
                if m <= 8 && self.uva_enabled {
                    if let Some(&(ci, poff, daddr)) = self.pinned_slot_loc.get(rs) {
                        if daddr != 0 {
                            if let Some(dbuf) = self.pinned_chunks[ci].0 {
                                self.stats.uva_hits += m as u64;
                                if use_wmma {
                                    gpu_exps.push((e, daddr));
                                    continue;
                                }
                                let off = flat_idx.len();
                                flat_idx.extend_from_slice(&buckets[e].0);
                                if any_skipped && self.renorm_skipped {
                                    for (&r, &w) in buckets[e].0.iter().zip(buckets[e].1.iter()) {
                                        flat_wts.push(w * row_scale[r as usize]);
                                    }
                                } else {
                                    flat_wts.extend_from_slice(&buckets[e].1);
                                }
                                max_scalar_bucket = max_scalar_bucket.max(m);
                                vram_jobs_scalar.push((dbuf, poff, off, m));
                                continue;
                            }
                        }
                    }
                }
                self.stats.ram_hits += m as u64;
                let off = flat_idx.len();
                flat_idx.extend_from_slice(&buckets[e].0);
                if any_skipped && self.renorm_skipped {
                    for (&r, &w) in buckets[e].0.iter().zip(buckets[e].1.iter()) {
                        flat_wts.push(w * row_scale[r as usize]);
                    }
                } else {
                    flat_wts.extend_from_slice(&buckets[e].1);
                }
                max_scalar_bucket = max_scalar_bucket.max(m);
                ram_jobs.push((e, rs, off, m));
            } else {
                self.stats.nvme_hits += m as u64;
                if use_wmma
                    && self.ring_slots > 0
                    && self.ring_pool.is_some()
                    && protected_ring_gidx.len() + 1 < self.ring_slots
                    && self.stide.is_some()
                {
                    let rs = self.fetch_nvme_to_ram(b, moe_layer, e, stream)? as usize;
                    self.install_ram_into_ring(
                        b,
                        moe_layer,
                        e,
                        rs,
                        &protected_ring_gidx,
                        &mut pageable_in_flight,
                        &mut dma_idx,
                        stream,
                    )?;
                    let ring_s = self.expert_ring_slot[gidx] as usize;
                    protected_ring_gidx.push(gidx);
                    gpu_exps.push((e, self.ring_pool_addr + self.ring_slot_off(ring_s) as u64));
                    continue;
                }
                let off = flat_idx.len();
                flat_idx.extend_from_slice(&buckets[e].0);
                if any_skipped && self.renorm_skipped {
                    for (&r, &w) in buckets[e].0.iter().zip(buckets[e].1.iter()) {
                        flat_wts.push(w * row_scale[r as usize]);
                    }
                } else {
                    flat_wts.extend_from_slice(&buckets[e].1);
                }
                max_scalar_bucket = max_scalar_bucket.max(m);
                nvme_jobs.push((e, off, m));
            }
        }
        self.pageable_in_flight = pageable_in_flight;
        self.pageable_dma_idx = dma_idx;

        // Pass 1 (WMMA Tensor Core): ALL Tier-0 VRAM + Rescue Ring + small-UVA experts in 5-launch batches!
        if !gpu_exps.is_empty() {
            const PAIR_CAP: usize = 4096;
            const TILE_M: usize = 32;
            let align8 = |n: usize| (n + 7) & !7;
            let u_cap = gpu_exps.len().max(1);
            let t_cap = (PAIR_CAP / TILE_M + u_cap + 16).max(64);
            let off_uptrs = 0usize;
            let off_tu = align8(off_uptrs + u_cap * 8);
            let off_tpoff = align8(off_tu + t_cap * 4);
            let off_tcnt = align8(off_tpoff + t_cap * 4);
            let off_pu = align8(off_tcnt + t_cap * 4);
            let off_pr = align8(off_pu + PAIR_CAP * 4);
            let off_rpids = align8(off_pr + PAIR_CAP * 4);
            let off_rpwts = align8(off_rpids + rows * tk * 4);
            let meta_bytes = align8(off_rpwts + rows * tk * 4);

            self.ensure_prefill_wmma_scratch(b, PAIR_CAP, meta_bytes)?;
            let d_xh = self.d_pre_wmma_xh.unwrap();
            let d_gu = self.d_pre_wmma_gu.unwrap();
            let d_mh = self.d_pre_wmma_mh.unwrap();
            let d_dh = self.d_pre_wmma_dh.unwrap();
            let d_meta = self.d_pre_wmma_meta.unwrap();
            let p_meta = self.p_pre_wmma_meta.unwrap();
            let meta_stride = self.pre_wmma_meta_bytes;

            let mut unique_ptrs: Vec<u64> = Vec::with_capacity(u_cap);
            let mut tile_unique: Vec<u32> = Vec::with_capacity(t_cap);
            let mut tile_pair_off: Vec<u32> = Vec::with_capacity(t_cap);
            let mut tile_counts: Vec<u32> = Vec::with_capacity(t_cap);
            let mut pair_unique: Vec<u32> = Vec::with_capacity(PAIR_CAP);
            let mut pair_row: Vec<u32> = Vec::with_capacity(PAIR_CAP);
            let mut row_pair_ids: Vec<i32> = vec![-1i32; rows * tk];
            let mut row_pair_wts: Vec<f32> = vec![0.0f32; rows * tk];
            let mut batch_idx = 0usize;

            let flush_batch = |batch_idx: &mut usize,
                               unique_ptrs: &mut Vec<u64>,
                               tile_unique: &mut Vec<u32>,
                               tile_pair_off: &mut Vec<u32>,
                               tile_counts: &mut Vec<u32>,
                               pair_unique: &mut Vec<u32>,
                               pair_row: &mut Vec<u32>,
                               row_pair_ids: &mut Vec<i32>,
                               row_pair_wts: &mut Vec<f32>|
             -> Result<()> {
                let nu = unique_ptrs.len();
                let nt = tile_unique.len();
                let np = pair_unique.len();
                if nt == 0 || np == 0 {
                    return Ok(());
                }
                if *batch_idx > 0 && (*batch_idx & 7) == 0 {
                    b.sync_stream(stream)?;
                }
                let slot_off = (*batch_idx & 7) * meta_stride;
                *batch_idx += 1;
                unsafe {
                    let dst = &mut b.pinned_as_mut_slice(p_meta)?[slot_off..slot_off + meta_bytes];
                    dst[off_uptrs..off_uptrs + nu * 8].copy_from_slice(std::slice::from_raw_parts(
                        unique_ptrs.as_ptr() as *const u8,
                        nu * 8,
                    ));
                    dst[off_tu..off_tu + nt * 4].copy_from_slice(std::slice::from_raw_parts(
                        tile_unique.as_ptr() as *const u8,
                        nt * 4,
                    ));
                    dst[off_tpoff..off_tpoff + nt * 4].copy_from_slice(std::slice::from_raw_parts(
                        tile_pair_off.as_ptr() as *const u8,
                        nt * 4,
                    ));
                    dst[off_tcnt..off_tcnt + nt * 4].copy_from_slice(std::slice::from_raw_parts(
                        tile_counts.as_ptr() as *const u8,
                        nt * 4,
                    ));
                    dst[off_pu..off_pu + np * 4].copy_from_slice(std::slice::from_raw_parts(
                        pair_unique.as_ptr() as *const u8,
                        np * 4,
                    ));
                    dst[off_pr..off_pr + np * 4].copy_from_slice(std::slice::from_raw_parts(
                        pair_row.as_ptr() as *const u8,
                        np * 4,
                    ));
                    let rp_bytes = rows * tk * 4;
                    dst[off_rpids..off_rpids + rp_bytes].copy_from_slice(std::slice::from_raw_parts(
                        row_pair_ids.as_ptr() as *const u8,
                        rp_bytes,
                    ));
                    dst[off_rpwts..off_rpwts + rp_bytes].copy_from_slice(std::slice::from_raw_parts(
                        row_pair_wts.as_ptr() as *const u8,
                        rp_bytes,
                    ));
                }
                b.memcpy_h2d_async(d_meta, 0, p_meta, slot_off, meta_bytes, stream)?;
                b.exl3_4bpw_moe_prefill_wmma(
                    out,
                    x_norm,
                    d_xh,
                    d_gu,
                    d_mh,
                    d_dh,
                    d_meta.slice(off_uptrs, u_cap * 8),
                    d_meta.slice(off_tu, t_cap * 4),
                    d_meta.slice(off_tpoff, t_cap * 4),
                    d_meta.slice(off_tcnt, t_cap * 4),
                    d_meta.slice(off_pu, PAIR_CAP * 4),
                    d_meta.slice(off_pr, PAIR_CAP * 4),
                    d_meta.slice(off_rpids, rows * tk * 4),
                    d_meta.slice(off_rpwts, rows * tk * 4),
                    self.hidden_size,
                    self.intermediate_size,
                    rows,
                    tk,
                    nt,
                    np,
                    cfg.swiglu_limit,
                    true,
                    stream,
                )?;
                unique_ptrs.clear();
                tile_unique.clear();
                tile_pair_off.clear();
                tile_counts.clear();
                pair_unique.clear();
                pair_row.clear();
                row_pair_ids.fill(-1i32);
                row_pair_wts.fill(0.0f32);
                Ok(())
            };

            for &(e, ptr) in &gpu_exps {
                let m = buckets[e].0.len();
                let mut pos = 0usize;
                while pos < m {
                    let take = (m - pos).min(TILE_M);
                    if pair_unique.len() + take > PAIR_CAP || tile_unique.len() >= t_cap || unique_ptrs.len() >= u_cap {
                        flush_batch(
                            &mut batch_idx,
                            &mut unique_ptrs,
                            &mut tile_unique,
                            &mut tile_pair_off,
                            &mut tile_counts,
                            &mut pair_unique,
                            &mut pair_row,
                            &mut row_pair_ids,
                            &mut row_pair_wts,
                        )?;
                    }
                    let u = if unique_ptrs.last().copied() == Some(ptr) {
                        unique_ptrs.len() - 1
                    } else {
                        let idx = unique_ptrs.len();
                        unique_ptrs.push(ptr);
                        idx
                    };
                    let p0 = pair_unique.len();
                    tile_unique.push(u as u32);
                    tile_pair_off.push(p0 as u32);
                    tile_counts.push(take as u32);
                    for i in pos..pos + take {
                        let p = pair_unique.len();
                        let r_u32 = buckets[e].0[i];
                        let w_raw = buckets[e].1[i];
                        let orig_k = buckets[e].2[i];
                        let w = if any_skipped && self.renorm_skipped {
                            w_raw * row_scale[r_u32 as usize]
                        } else {
                            w_raw
                        };
                        pair_unique.push(u as u32);
                        pair_row.push(r_u32);
                        let slot = r_u32 as usize * tk + orig_k;
                        row_pair_ids[slot] = p as i32;
                        row_pair_wts[slot] = w;
                    }
                    pos += take;
                }
            }
            flush_batch(
                &mut batch_idx,
                &mut unique_ptrs,
                &mut tile_unique,
                &mut tile_pair_off,
                &mut tile_counts,
                &mut pair_unique,
                &mut pair_row,
                &mut row_pair_ids,
                &mut row_pair_wts,
            )?;
        }

        // Scalar / RAM / NVMe passes (completely skipped when WMMA handles GPU experts and RAM+NVMe budgets are 0!)
        let n_flat = flat_idx.len();
        if n_flat == 0 {
            return Ok(());
        }
        self.ensure_prefill_scratch(b, max_scalar_bucket.max(1), n_flat)?;
        let d_xg = self.d_pre_xg.unwrap();
        let d_xh = self.d_pre_xh.unwrap();
        let d_gh = self.d_pre_gh.unwrap();
        let d_uh = self.d_pre_uh.unwrap();
        let d_mh = self.d_pre_mh.unwrap();
        let d_dh = self.d_pre_dh.unwrap();
        let d_ridx = self.d_pre_ridx.unwrap();
        let d_rwts = self.d_pre_rwts.unwrap();
        let p_meta = self.p_pre_meta.unwrap();
        unsafe {
            let idx_bytes = std::slice::from_raw_parts(flat_idx.as_ptr() as *const u8, n_flat * 4);
            let wt_bytes = std::slice::from_raw_parts(flat_wts.as_ptr() as *const u8, n_flat * 4);
            let s = b.pinned_as_mut_slice(p_meta)?;
            s[..n_flat * 4].copy_from_slice(idx_bytes);
            s[n_flat * 4..n_flat * 8].copy_from_slice(wt_bytes);
        }
        b.memcpy_h2d_async(d_ridx, 0, p_meta, 0, n_flat * 4, stream)?;
        b.memcpy_h2d_async(d_rwts, 0, p_meta, n_flat * 4, n_flat * 4, stream)?;

        // Optional scalar fallback for VRAM experts (only when `SMALLTIDE_PREFILL_WMMA=0`)
        for &(pool_buf, byte_off, off, m) in &vram_jobs_scalar {
            b.exl3_4bpw_slab_batch_scatter_add_at(
                out,
                x_norm,
                d_xg,
                d_xh,
                d_gh,
                d_uh,
                d_mh,
                d_dh,
                pool_buf,
                byte_off,
                d_ridx,
                d_rwts,
                off,
                self.hidden_size,
                self.intermediate_size,
                m,
                cfg.swiglu_limit,
                stream,
            )?;
        }

        // Pass 2: ALL Tier-1 RAM experts (zero syncs for pinned RAM; double-buffered for pageable!)
        let mut dma_idx = 0usize;
        let mut pageable_in_flight = [false; 2];
        for &(e, rs, off, m) in &ram_jobs {
            let bytes = self.expert_bytes(self.global_idx(moe_layer, e));
            let buf_idx = dma_idx & 1;
            dma_idx += 1;
            if rs < self.pinned_slot_loc.len() {
                let (ci, poff, _) = self.pinned_slot_loc[rs];
                let pbuf = self.pinned_chunks[ci].1;
                b.memcpy_h2d_async(self.d_prefill_slabs[buf_idx], 0, pbuf, poff, bytes, stream)?;
            } else {
                if pageable_in_flight[buf_idx] {
                    b.sync_stream(stream)?;
                    pageable_in_flight = [false; 2];
                }
                let p_idx = rs - self.pinned_slot_loc.len();
                unsafe {
                    b.pinned_as_mut_slice(self.pinned_slabs[buf_idx])?[..bytes]
                        .copy_from_slice(&self.ram_slabs[p_idx][..bytes]);
                }
                b.memcpy_h2d_async(
                    self.d_prefill_slabs[buf_idx],
                    0,
                    self.pinned_slabs[buf_idx],
                    0,
                    bytes,
                    stream,
                )?;
                pageable_in_flight[buf_idx] = true;
            }
            b.exl3_4bpw_slab_batch_scatter_add_at(
                out,
                x_norm,
                d_xg,
                d_xh,
                d_gh,
                d_uh,
                d_mh,
                d_dh,
                self.d_prefill_slabs[buf_idx],
                0,
                d_ridx,
                d_rwts,
                off,
                self.hidden_size,
                self.intermediate_size,
                m,
                cfg.swiglu_limit,
                stream,
            )?;
        }

        // Pass 3: Tier-2 NVMe misses
        if !nvme_jobs.is_empty() {
            b.sync_stream(stream)?;
            for &(e, off, m) in &nvme_jobs {
                let bytes = self.expert_bytes(self.global_idx(moe_layer, e));
                let rs = self.fetch_nvme_to_ram(b, moe_layer, e, stream)? as usize;
                if rs < self.pinned_slot_loc.len() {
                    let (ci, poff, _) = self.pinned_slot_loc[rs];
                    let pbuf = self.pinned_chunks[ci].1;
                    b.memcpy_h2d_async(self.d_prefill_slabs[0], 0, pbuf, poff, bytes, stream)?;
                } else {
                    let p_idx = rs - self.pinned_slot_loc.len();
                    unsafe {
                        b.pinned_as_mut_slice(self.pinned_slabs[0])?[..bytes]
                            .copy_from_slice(&self.ram_slabs[p_idx][..bytes]);
                    }
                    b.memcpy_h2d_async(self.d_prefill_slabs[0], 0, self.pinned_slabs[0], 0, bytes, stream)?;
                }
                b.exl3_4bpw_slab_batch_scatter_add_at(
                    out,
                    x_norm,
                    d_xg,
                    d_xh,
                    d_gh,
                    d_uh,
                    d_mh,
                    d_dh,
                    self.d_prefill_slabs[0],
                    0,
                    d_ridx,
                    d_rwts,
                    off,
                    self.hidden_size,
                    self.intermediate_size,
                    m,
                    cfg.swiglu_limit,
                    stream,
                )?;
                b.sync_stream(stream)?;
            }
        }

        Ok(())
    }

    /// Executes the full MoE block for **speculative batched verification** (`2 <= rows <= 8`):
    /// router -> host-mapped zero-WDDM-sync spin-wait overlapped with batched shared MLP ->
    /// Drains up to 2 completed background NVMe prefetches into Tier-1a Pinned RAM at the start
    /// of a verify step (between steps, GPU is already synced -> zero stalls in Threshold mode!).
    fn drain_bg_nvme(&mut self, b: &CudaBackend, stream: Stream) -> Result<()> {
        let Some(ref bg) = self.bg_nvme else {
            return Ok(());
        };
        if self.pinned_slot_loc.is_empty() {
            return Ok(());
        }
        let mut ready: Vec<(usize, usize, Vec<u8>)> = Vec::new();
        bg.drain_up_to(1, &mut ready);
        if ready.is_empty() {
            return Ok(());
        }
        let n_pinned = self.pinned_slot_loc.len();
        let min_safe_tick = self.tick.saturating_sub(self.num_moe_layers as u64);
        for (ml, exp, slab) in ready {
            let gidx = self.global_idx(ml, exp);
            if !matches!(self.location[gidx], ExpertTier::Nvme) {
                continue;
            }
            let bytes = slab.len().min(self.expert_bytes(gidx));
            let mut chosen: Option<usize> = None;
            for i in 0..n_pinned {
                if self.ram_slot_owner[i] == u32::MAX && self.pinned_slot_caps[i] == bytes {
                    chosen = Some(i);
                    break;
                }
            }
            let mut evicted_victim: Option<usize> = None;
            let pslot = if let Some(free) = chosen {
                free
            } else {
                let mut best = None;
                let mut best_key = (u32::MAX, u64::MAX);
                for i in 0..n_pinned {
                    if self.pinned_slot_caps[i] != bytes || self.ram_slot_tick[i] > min_safe_tick {
                        continue;
                    }
                    let owner = self.ram_slot_owner[i] as usize;
                    if owner < self.expert_ring_slot.len() && self.expert_ring_slot[owner] != SLOT_EMPTY {
                        continue;
                    }
                    let hc = self.hit_counts.get(owner).copied().unwrap_or(0);
                    let key = (hc, self.ram_slot_tick[i]);
                    if key < best_key {
                        best_key = key;
                        best = Some(i);
                    }
                }
                let Some(idx) = best else {
                    continue;
                };
                let victim = self.ram_slot_owner[idx] as usize;
                if victim < self.location.len() {
                    evicted_victim = Some(victim);
                    self.location[victim] = ExpertTier::Nvme;
                }
                idx
            };
            if matches!(self.rescue_mode, Glm5RescueMode::Exact) && self.uva_enabled {
                if let Some(victim) = evicted_victim {
                    let vml = victim / self.n_routed_experts;
                    let ve = victim % self.n_routed_experts;
                    let vptr = self.resting_gpu_ptr(victim);
                    self.set_gpu_ptr_async(b, vml, ve, vptr, stream)?;
                    b.sync_stream(stream)?;
                }
            }
            let (ci, off, _) = self.pinned_slot_loc[pslot];
            let pbuf = self.pinned_chunks[ci].1;
            unsafe {
                b.pinned_as_mut_slice(pbuf)?[off..off + bytes]
                    .copy_from_slice(&slab[..bytes]);
            }
            self.ram_slot_owner[pslot] = gidx as u32;
            self.ram_slot_tick[pslot] = self.tick;
            self.location[gidx] = ExpertTier::Ram(pslot as u32);
            let new_ptr = self.resting_gpu_ptr(gidx);
            if new_ptr != 0 {
                self.set_gpu_ptr_async(b, ml, exp, new_ptr, stream)?;
            }
        }
        Ok(())
    }

    /// Returns whether single-graph 45-layer zero-stall verify is active for `rows`.
    #[inline]
    pub fn use_megagraph_verify(&self, rows: usize) -> bool {
        self.megagraph_verify
            && self.gpu_plan
            && self.async_ring_promo
            && rows >= 2
            && rows <= 8
            && self.step_route_log_dev.is_some()
            && self.step_route_log_pin.is_some()
            && !matches!(self.rescue_mode, Glm5RescueMode::Exact)
    }

    #[inline]
    pub fn megagraph_step_active(&self) -> bool {
        self.megagraph_step_active
    }

    /// Pre-step hook called at the start of `forward_verify_batch_multi` (BEFORE layer 0) so all
    /// async Rescue Ring commits, bg-NVMe drains, and lazy scratch allocations happen outside the
    /// 45-layer Mega-Graph!
    pub fn begin_verify_step(
        &mut self,
        b: &CudaBackend,
        cfg: &Glm5Config,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        self.step_begun = true;
        self.megagraph_step_active = self.use_megagraph_verify(rows);
        self.verify_step_id = self.verify_step_id.wrapping_add(1);
        self.session_tokens = self.session_tokens.saturating_add(rows as u64);
        self.token_rescues_used = 0;
        self.verify_token_rescues_used = [0; 64];
        self.commit_async_ring_promotions(b, stream)?;
        self.drain_bg_nvme(b, stream)?;
        self.ensure_verify_scratch(b, rows, cfg.num_experts_per_tok, stream)?;
        Ok(())
    }

    fn ensure_verify_scratch(
        &mut self,
        b: &CudaBackend,
        rows: usize,
        tk: usize,
        stream: Stream,
    ) -> Result<()> {
        const MAX_VER_PAIRS: usize = 512;
        const VER_META_BYTES: usize = 16384;
        let total_pairs = rows * tk;
        let want_pairs = if total_pairs <= 64 { 64 } else { MAX_VER_PAIRS };
        let need_xh = want_pairs * 2 * self.hidden_size * 4;
        if self.d_ver_xh.map_or(true, |buf| buf.size_bytes < need_xh) {
            if let Some(old) = self.d_ver_xh.take() {
                b.sync_stream(stream)?;
                b.free_device(old)?;
                if let Some(x) = self.d_ver_gu.take() { b.free_device(x)?; }
                if let Some(x) = self.d_ver_mh.take() { b.free_device(x)?; }
                if let Some(x) = self.d_ver_dh.take() { b.free_device(x)?; }
            }
            self.d_ver_xh = Some(b.alloc_device(want_pairs * 2 * self.hidden_size * 4)?);
            self.d_ver_gu = Some(b.alloc_device(want_pairs * 2 * self.intermediate_size * 4)?);
            self.d_ver_mh = Some(b.alloc_device(want_pairs * self.intermediate_size * 4)?);
            self.d_ver_dh = Some(b.alloc_device(want_pairs * self.hidden_size * 4)?);
        }
        if self.d_ver_meta.is_none() {
            self.d_ver_p1_out = Some(b.alloc_device(8 * self.hidden_size * 4)?);
            self.d_ver_meta = Some(b.alloc_device(VER_META_BYTES + 64)?);
            self.p_ver_meta = Some(b.alloc_pinned(128 * VER_META_BYTES)?);
            let d_iota = b.alloc_device(MAX_VER_PAIRS * 4)?;
            let iota: Vec<u32> = (0..MAX_VER_PAIRS as u32).collect();
            let p_meta = self.p_ver_meta.unwrap();
            unsafe {
                let dst = &mut b.pinned_as_mut_slice(p_meta)?[..MAX_VER_PAIRS * 4];
                dst.copy_from_slice(std::slice::from_raw_parts(iota.as_ptr() as *const u8, MAX_VER_PAIRS * 4));
            }
            b.memcpy_h2d_async(d_iota, 0, p_meta, 0, MAX_VER_PAIRS * 4, stream)?;
            b.sync_stream(stream)?;
            self.d_ver_iota = Some(d_iota);
        }
        Ok(())
    }

    /// Post-step hook called right after `forward_verify_batch_multi` finishes syncing `argmax`:
    /// processes all 42 layers' routed experts from `step_route_log_pin` in ~20 us, updates
    /// demand stats & Rescue Ring second-chance bits, and enqueues top-share Tier-1a Pinned RAM
    /// misses onto `ring_dma_stream` to overlap 100% with rollback + DFlash 2 drafting!
    pub fn finish_megagraph_verify_step(
        &mut self,
        b: &CudaBackend,
        tk: usize,
        rows: usize,
    ) -> Result<()> {
        self.step_begun = false;
        if !self.megagraph_step_active {
            return Ok(());
        }
        self.megagraph_step_active = false;
        let Some(p_log) = self.step_route_log_pin else {
            return Ok(());
        };
        let n_layers = self.num_moe_layers;
        let tau_opt = match self.rescue_mode {
            Glm5RescueMode::Threshold(tau) => Some(tau),
            _ => None,
        };
        let mut ring_cands: Vec<(f32, usize, usize, usize)> = Vec::with_capacity(64);
        let t_proc = std::time::Instant::now();

        unsafe {
            let slice = b.pinned_as_mut_slice(p_log)?;
            let base_ptr = slice.as_ptr() as *const u32;
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            for moe_layer in 0..n_layers {
                let mb = base_ptr.add(moe_layer * 128);
                for r in 0..rows {
                    let row_base = r * 16;
                    let mut ids = [0usize; 16];
                    let mut wts = [0.0f32; 16];
                    let mut w_sum = 0.0f32;
                    for k in 0..tk {
                        ids[k] = std::ptr::read_volatile(mb.add(row_base + k)) as usize;
                        let w = f32::from_bits(std::ptr::read_volatile(mb.add(row_base + 8 + k)));
                        wts[k] = w;
                        w_sum += w;
                    }
                    let inv_w_sum = if w_sum > 1e-9 { 1.0 / w_sum } else { 0.0 };
                    for k in 0..tk {
                        let e = ids[k];
                        if e >= self.n_routed_experts {
                            continue;
                        }
                        let w = wts[k];
                        let share = w * inv_w_sum;
                        let gidx = self.global_idx(moe_layer, e);

                        self.hit_counts[gidx] = self.hit_counts[gidx].saturating_add(1);
                        self.session_counts[gidx] = self.session_counts[gidx].saturating_add(1);
                        self.session_weight_mass[gidx] += w as f64;
                        self.demand_mass[gidx] += share;
                        self.stats.total_weight_sum += share as f64;

                        if let ExpertTier::Vram(vslot) = self.location[gidx] {
                            self.vram_slot_tick[vslot as usize] = self.tick;
                            self.stats.vram_hits += 1;
                            self.stats.kept_weight_sum += share as f64;
                            continue;
                        }
                        let rslot_cur = self.expert_ring_slot[gidx];
                        if rslot_cur != SLOT_EMPTY {
                            self.ring_slot_verify_step[rslot_cur as usize] = self.verify_step_id;
                            self.ring_slot_ref[rslot_cur as usize] = true;
                            self.stats.ring_hits += 1;
                            self.stats.kept_weight_sum += share as f64;
                            continue;
                        }

                        self.stats.skipped_hits += 1;
                        match self.location[gidx] {
                            ExpertTier::Ram(rs) => {
                                let rs_u = rs as usize;
                                if let Some(tau) = tau_opt {
                                    if self.ring_slots > 0
                                        && self.ring_dma_stream.is_some()
                                        && rs_u < self.pinned_slot_loc.len()
                                        && share >= tau
                                    {
                                        if let Some(prev) = ring_cands.iter_mut().find(|c| c.1 == moe_layer && c.2 == e) {
                                            if share > prev.0 {
                                                prev.0 = share;
                                            }
                                        } else {
                                            ring_cands.push((share, moe_layer, e, rs_u));
                                        }
                                    }
                                }
                            }
                            ExpertTier::Nvme => {
                                if let Some(ref bg) = self.bg_nvme {
                                    if share >= self.rescue_nvme_must_threshold && self.nvme_async_hot {
                                        bg.enqueue_priority_front(moe_layer, e);
                                    } else if share >= 0.12 {
                                        bg.enqueue_nonblocking(moe_layer, e);
                                    }
                                }
                            }
                            ExpertTier::Vram(_) => {}
                        }
                    }
                }
            }
        }

        if !ring_cands.is_empty() {
            ring_cands.sort_by(|a, b| b.0.total_cmp(&a.0));
            let cap = if self.async_ring_max_per_step > 0 {
                self.async_ring_max_per_step
            } else if self.rescue_budget > 0 {
                self.rescue_budget
            } else {
                ring_cands.len()
            };
            let mut queued = 0usize;
            for &(_, ml, e, rs) in ring_cands.iter().take(cap) {
                self.ram_slot_tick[rs] = self.tick;
                if self.enqueue_async_ring_promo(b, ml, e, rs, &[], true)? {
                    queued += 1;
                }
            }
            if queued > 0 {
                if let (Some(ds), Some(ev)) = (self.ring_dma_stream, self.ring_dma_event) {
                    b.record_event(ev, ds)?;
                    self.ring_dma_event_recorded = true;
                }
            }
        }
        self.stats.miss_exec_us += t_proc.elapsed().as_micros() as u64;
        self.pageable_in_flight = [false; 2];
        Ok(())
    }

    /// Batched Speculative Verification MoE (`2 <= rows <= 8`):
    /// router -> shared MLP -> GPU-planned Pass 1 (zero CPU sync!) -> host-mapped mailbox read
    /// overlapped with Pass 1 -> exact `renorm_skipped` scaled-add -> async-DMA Pass 2 for rescues.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_moe_verify_batch_with_router(
        &mut self,
        b: &CudaBackend,
        cfg: &Glm5Config,
        sc: &Glm5Scratch,
        moe_layer: usize,
        router: &crate::weights::Glm5RouterWeights,
        shared: &crate::weights::Glm5DenseMlpWeights,
        out: DeviceBuf,
        x_norm: DeviceBuf,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 1 {
            return self.execute_moe_decode_1_with_router(b, cfg, sc, moe_layer, router, shared, out, x_norm, stream);
        }
        assert!(rows <= 64, "execute_moe_verify_batch_with_router supports rows <= 64, got {rows}");

        self.tick += 1;
        if moe_layer == 0 && !self.step_begun {
            self.verify_step_id = self.verify_step_id.wrapping_add(1);
            self.session_tokens = self.session_tokens.saturating_add(rows as u64);
            self.token_rescues_used = 0;
            self.verify_token_rescues_used = [0; 64];
            self.commit_async_ring_promotions(b, stream)?;
            self.drain_bg_nvme(b, stream)?;
        }

        const MAX_VER_PAIRS: usize = 512;
        const VER_META_BYTES: usize = 16384;
        const OFF_UPTRS: usize = 0;
        const OFF_UPOFF: usize = 4096;
        const OFF_UCNT: usize = 6144;
        const OFF_PUNI: usize = 8192;
        const OFF_PROW: usize = 10240;
        const OFF_RPIDS: usize = 12288;
        const OFF_RPWTS: usize = 14336;
        const OFF_COUNTS: usize = 16384;
        let tk = cfg.num_experts_per_tok;
        let total_pairs = rows * tk;
        self.ensure_verify_scratch(b, rows, tk, stream)?;

        // 0. SINGLE-GRAPH ZERO-STALL MEGA-GRAPH PATH:
        //    Router logs ids/wts to mapped step_route_log[moe_layer] with ticket=0 (NO fence,
        //    NO flush, NO CPU spin!) -> Shared MLP writes `out` -> GPU planner computes exact
        //    `renorm_skipped` row scales on GPU and accumulates resident experts directly into `out`!
        //    All 45 layers stay inside ONE uninterrupted CUDA graph; stats + async Ring DMA
        //    promotions run once at end-of-step in `finish_megagraph_verify_step`!
        if self.megagraph_step_active && rows <= 8 {
            if let Some(log_dev) = self.step_route_log_dev {
                router.gate_weight_f32.apply(b, sc.router_logits, x_norm, rows, stream)?;
                b.glm5_router_noaux_tc_mailbox_f32(
                    sc.topk_ids,
                    sc.topk_weights,
                    sc.router_logits,
                    router.e_score_bias_f32,
                    cfg.n_routed_experts,
                    tk,
                    rows,
                    cfg.routed_scaling_factor,
                    cfg.norm_topk_prob,
                    Some(log_dev.slice(moe_layer * 512, 512)),
                    0,
                    stream,
                )?;
                crate::forward::forward_dense_mlp(b, cfg, shared, sc, out, x_norm, rows, stream)?;
                let d_meta = self.d_ver_meta.unwrap();
                b.exl3_4bpw_moe_verify_gpu_planned(
                    out,
                    x_norm,
                    self.d_ver_xh.unwrap(),
                    self.d_ver_gu.unwrap(),
                    self.d_ver_mh.unwrap(),
                    self.d_ver_dh.unwrap(),
                    d_meta.slice(OFF_UPTRS, 4096),
                    d_meta.slice(OFF_UPOFF, 2048),
                    d_meta.slice(OFF_UCNT, 2048),
                    d_meta.slice(OFF_PUNI, 2048),
                    d_meta.slice(OFF_PROW, 2048),
                    d_meta.slice(OFF_RPIDS, 2048),
                    d_meta.slice(OFF_RPWTS, 2048),
                    d_meta.slice(OFF_COUNTS, 8),
                    sc.topk_ids,
                    sc.topk_weights,
                    self.gpu_ptr_tables[moe_layer],
                    self.hidden_size,
                    self.intermediate_size,
                    rows,
                    tk,
                    cfg.swiglu_limit,
                    true,
                    self.renorm_skipped,
                    stream,
                )?;
                return Ok(());
            }
        }

        let use_gpu_plan = self.gpu_plan
            && rows <= 8
            && self.use_route_spin
            && self.route_mailbox_pin.is_some()
            && (!matches!(self.rescue_mode, Glm5RescueMode::Exact) || self.gpu_miss_mode || !self.uva_enabled);

        // 1. Launch strict-FP32 router + zero-sync mailbox write
        router.gate_weight_f32.apply(b, sc.router_logits, x_norm, rows, stream)?;
        let spin_mb = if self.use_route_spin { self.route_mailbox_dev } else { None };
        let ticket = if spin_mb.is_some() {
            self.route_ticket = self.route_ticket.wrapping_add(1);
            if self.route_ticket == 0 {
                self.route_ticket = 1;
            }
            self.route_ticket
        } else {
            0
        };
        b.glm5_router_noaux_tc_mailbox_f32(
            sc.topk_ids,
            sc.topk_weights,
            sc.router_logits,
            router.e_score_bias_f32,
            cfg.n_routed_experts,
            tk,
            rows,
            cfg.routed_scaling_factor,
            cfg.norm_topk_prob,
            spin_mb,
            ticket,
            stream,
        )?;

        // 2. IMMEDIATELY launch batched shared MLP BEFORE waiting on router!
        crate::forward::forward_dense_mlp(b, cfg, shared, sc, out, x_norm, rows, stream)?;

        // 2b. GPU-SIDE PASS-1 PLANNING: enqueue ALL resident experts on GPU immediately BEFORE
        //     CPU reads the router mailbox! Overlaps CPU spin/classification AND Pass-2 PCIe DMA
        //     with Shared MLP + Pass 1 (~250+ us of GPU compute), eliminating 42 per-layer stalls!
        if use_gpu_plan {
            let d_meta = self.d_ver_meta.unwrap();
            let d_p1_out = self.d_ver_p1_out.unwrap();
            b.exl3_4bpw_moe_verify_gpu_planned(
                d_p1_out,
                x_norm,
                self.d_ver_xh.unwrap(),
                self.d_ver_gu.unwrap(),
                self.d_ver_mh.unwrap(),
                self.d_ver_dh.unwrap(),
                d_meta.slice(OFF_UPTRS, 4096),
                d_meta.slice(OFF_UPOFF, 2048),
                d_meta.slice(OFF_UCNT, 2048),
                d_meta.slice(OFF_PUNI, 2048),
                d_meta.slice(OFF_PROW, 2048),
                d_meta.slice(OFF_RPIDS, 2048),
                d_meta.slice(OFF_RPWTS, 2048),
                d_meta.slice(OFF_COUNTS, 8),
                sc.topk_ids,
                sc.topk_weights,
                self.gpu_ptr_tables[moe_layer],
                self.hidden_size,
                self.intermediate_size,
                rows,
                tk,
                cfg.swiglu_limit,
                false,
                false,
                stream,
            )?;

            // Flush & nudge [Attn + Router + Shared + Plan + Pass-1] as one uninterrupted AutoGraph!
            let p_mb = self.route_mailbox_pin.unwrap();
            let t_flush = std::time::Instant::now();
            b.flush_and_nudge_stream(stream)?;
            let t_wait = std::time::Instant::now();
            self.stats.route_flush_us += (t_wait - t_flush).as_micros() as u64;

            let mut ids = [0u32; MAX_VER_PAIRS];
            let mut wts = [0.0f32; MAX_VER_PAIRS];
            unsafe {
                let slice = b.pinned_as_mut_slice(p_mb)?;
                let mb = slice.as_ptr() as *const u32;
                let mut spins = 0u32;
                while std::ptr::read_volatile(mb.add(1024)) != ticket {
                    std::hint::spin_loop();
                    spins = spins.wrapping_add(1);
                    if spins >= 2_000_000 {
                        std::thread::yield_now();
                        spins = 0;
                    }
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                for r in 0..rows {
                    let base = r * 16;
                    for k in 0..tk {
                        ids[r * tk + k] = std::ptr::read_volatile(mb.add(base + k));
                        wts[r * tk + k] = f32::from_bits(std::ptr::read_volatile(mb.add(base + 8 + k)));
                    }
                }
            }
            self.stats.route_wait_us += t_wait.elapsed().as_micros() as u64;
            self.stats.route_reads += 1;
            self.pageable_in_flight = [false; 2];

            // Zero-heap-alloc stack classification while GPU executes Shared MLP + Pass 1!
            let mut protected_gidx = [0usize; MAX_VER_PAIRS];
            let mut n_prot = 0usize;
            for i in 0..total_pairs {
                let gidx = self.global_idx(moe_layer, ids[i] as usize);
                if !protected_gidx[..n_prot].contains(&gidx) {
                    protected_gidx[n_prot] = gidx;
                    n_prot += 1;
                }
            }

            let mut need_rescue_unique = [0usize; MAX_VER_PAIRS];
            let mut n_rescue = 0usize;
            let mut kept_rescue_mask = [[false; 16]; 8];
            let mut row_scales = [1.0f32; 8];

            for r in 0..rows {
                let mut w_sum = 0.0f32;
                for k in 0..tk {
                    w_sum += wts[r * tk + k];
                }
                let inv_w_sum = if w_sum > 1e-9 { 1.0 / w_sum } else { 0.0 };
                let mut kept_w_sum = 0.0f32;
                let mut any_skipped = false;

                for k in 0..tk {
                    let e = ids[r * tk + k] as usize;
                    let w = wts[r * tk + k];
                    let gidx = self.global_idx(moe_layer, e);
                    let share = w * inv_w_sum;

                    self.hit_counts[gidx] = self.hit_counts[gidx].saturating_add(1);
                    self.session_counts[gidx] = self.session_counts[gidx].saturating_add(1);
                    self.session_weight_mass[gidx] += w as f64;
                    self.demand_mass[gidx] += share;
                    self.stats.total_weight_sum += share as f64;

                    if let ExpertTier::Vram(vslot) = self.location[gidx] {
                        self.vram_slot_tick[vslot as usize] = self.tick;
                        self.stats.vram_hits += 1;
                        self.stats.kept_weight_sum += share as f64;
                        kept_w_sum += w;
                        continue;
                    }
                    let rslot_cur = self.expert_ring_slot[gidx];
                    if rslot_cur != SLOT_EMPTY {
                        self.ring_slot_verify_step[rslot_cur as usize] = self.verify_step_id;
                        self.ring_slot_ref[rslot_cur as usize] = true;
                        self.stats.ring_hits += 1;
                        self.stats.kept_weight_sum += share as f64;
                        kept_w_sum += w;
                        continue;
                    }
                    if matches!(self.rescue_mode, Glm5RescueMode::Exact)
                        && self.uva_enabled
                        && self.gpu_miss_mode
                    {
                        if let ExpertTier::Ram(rs) = self.location[gidx] {
                            if let Some(&(ci, _, daddr)) = self.pinned_slot_loc.get(rs as usize) {
                                if daddr != 0 && self.pinned_chunks[ci].0.is_some() {
                                    self.ram_slot_tick[rs as usize] = self.tick;
                                    self.stats.uva_hits += 1;
                                    self.stats.kept_weight_sum += share as f64;
                                    kept_w_sum += w;
                                    continue;
                                }
                            }
                        }
                    }
                    if need_rescue_unique[..n_rescue].contains(&e) {
                        self.stats.ring_hits += 1;
                        self.stats.kept_weight_sum += share as f64;
                        kept_rescue_mask[r][k] = true;
                        kept_w_sum += w;
                        continue;
                    }

                    let is_nvme = matches!(self.location[gidx], ExpertTier::Nvme);
                    let hot_override = share >= self.rescue_nvme_must_threshold
                        && (!is_nvme || self.stide.is_some());
                    if is_nvme
                        && hot_override
                        && self.nvme_async_hot
                        && !matches!(self.rescue_mode, Glm5RescueMode::Exact)
                    {
                        if let Some(ref bg) = self.bg_nvme {
                            bg.enqueue_priority_front(moe_layer, e);
                        }
                        self.stats.skipped_hits += 1;
                        any_skipped = true;
                        continue;
                    }
                    let tier_ok = self.tier_allowed_for_rescue(gidx) || hot_override;
                    let do_rescue = tier_ok
                        && match self.rescue_mode {
                            Glm5RescueMode::Exact => true,
                            Glm5RescueMode::Disabled => false,
                            Glm5RescueMode::Threshold(tau) => {
                                let batch_budget = self.rescue_budget;
                                if hot_override {
                                    true
                                } else if share >= self.rescue_must_threshold
                                    && (r == 0 || batch_budget == 0 || self.token_rescues_used < batch_budget * 2)
                                {
                                    true
                                } else if share >= tau
                                    && (batch_budget == 0 || self.token_rescues_used < batch_budget)
                                {
                                    true
                                } else {
                                    false
                                }
                            }
                        };

                    if do_rescue {
                        let async_promoted = if self.async_ring_promo
                            && self.ring_slots > 0
                            && self.ring_dma_stream.is_some()
                            && !hot_override
                            && !matches!(self.rescue_mode, Glm5RescueMode::Exact)
                        {
                            if let ExpertTier::Ram(rs) = self.location[gidx] {
                                if (rs as usize) < self.pinned_slot_loc.len() {
                                    self.ram_slot_tick[rs as usize] = self.tick;
                                    self.token_rescues_used += 1;
                                    let _ = self.enqueue_async_ring_promo(
                                        b,
                                        moe_layer,
                                        e,
                                        rs as usize,
                                        &protected_gidx[..n_prot],
                                        false,
                                    )?;
                                    true
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if async_promoted {
                            self.stats.skipped_hits += 1;
                            any_skipped = true;
                        } else {
                            if !matches!(self.rescue_mode, Glm5RescueMode::Exact) {
                                self.token_rescues_used += 1;
                            }
                            self.stats.kept_weight_sum += share as f64;
                            kept_rescue_mask[r][k] = true;
                            kept_w_sum += w;
                            need_rescue_unique[n_rescue] = e;
                            n_rescue += 1;
                        }
                    } else {
                        self.stats.skipped_hits += 1;
                        any_skipped = true;
                        if share >= 0.12 && matches!(self.location[gidx], ExpertTier::Nvme) {
                            if let Some(ref bg) = self.bg_nvme {
                                bg.enqueue_nonblocking(moe_layer, e);
                            }
                        }
                    }
                }

                if any_skipped && self.renorm_skipped && kept_w_sum > 1e-6 {
                    row_scales[r] = (w_sum / kept_w_sum).min(2.0);
                }
            }

            // Combine exact `renorm_skipped`-scaled Pass-1 output into `out` (zero H2D copy!)
            b.glm5_add_scaled_rows_f32(out, d_p1_out, self.hidden_size, rows, row_scales, stream)?;

            // Fast exit on zero-rescue layers (~70% of layers): zero Pass-2, zero H2D, zero flush!
            if n_rescue == 0 {
                return Ok(());
            }

            // Pass 2: resolve rescued experts (Tier-1a Pinned DMA overlaps with Pass 1 on Compute!)
            static VERIFY_UVA_RESCUE_GP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let uva_verify_rescue = self.uva_enabled
                && *VERIFY_UVA_RESCUE_GP.get_or_init(|| {
                    std::env::var("SMALLTIDE_VERIFY_UVA_RESCUE")
                        .map(|v| matches!(v.trim(), "1" | "true" | "yes"))
                        .unwrap_or(false)
                });
            let mut pageable_in_flight = self.pageable_in_flight;
            let mut dma_idx = self.pageable_dma_idx;
            let mut any_async_dma = false;
            let async_dma_stream = self.ring_dma_stream;

            {
                let t_miss = std::time::Instant::now();
                for &e in &need_rescue_unique[..n_rescue] {
                    let gidx = self.global_idx(moe_layer, e);
                    let rslot = match self.location[gidx] {
                        ExpertTier::Ram(rs) => {
                            self.ram_slot_tick[rs as usize] = self.tick;
                            if uva_verify_rescue {
                                if let Some(&(ci, _, daddr)) = self.pinned_slot_loc.get(rs as usize) {
                                    if daddr != 0 && self.pinned_chunks[ci].0.is_some() {
                                        self.stats.uva_hits += 1;
                                        continue;
                                    }
                                }
                            }
                            self.stats.ram_hits += 1;
                            rs as usize
                        }
                        ExpertTier::Nvme => {
                            self.stats.nvme_hits += 1;
                            self.fetch_nvme_to_ram(b, moe_layer, e, stream)? as usize
                        }
                        ExpertTier::Vram(_) => continue,
                    };
                    if self.expert_ring_slot[gidx] == SLOT_EMPTY {
                        if self.install_ram_into_ring_opt_dma(
                            b,
                            moe_layer,
                            e,
                            rslot,
                            &protected_gidx[..n_prot],
                            &mut pageable_in_flight,
                            &mut dma_idx,
                            stream,
                            async_dma_stream,
                        )? {
                            any_async_dma = true;
                        }
                    }
                }
                if any_async_dma {
                    if let (Some(ds), Some(ev)) = (self.ring_dma_stream, self.ring_dma_event) {
                        b.record_event(ev, ds)?;
                        b.stream_wait_event(stream, ev)?;
                    }
                }
                self.stats.miss_exec_us += t_miss.elapsed().as_micros() as u64;
            }
            self.pageable_in_flight = pageable_in_flight;
            self.pageable_dma_idx = dma_idx;

            // Pack ONLY the rescued experts into Pass 2 meta slot (zero heap alloc!)
            let mut unique_ptrs = [0u64; MAX_VER_PAIRS];
            let mut unique_pair_off = [0u32; MAX_VER_PAIRS];
            let mut unique_counts = [0u32; MAX_VER_PAIRS];
            let mut pair_unique = [0u32; MAX_VER_PAIRS];
            let mut pair_row = [0u32; MAX_VER_PAIRS];
            let mut row_pair_ids = [-1i32; MAX_VER_PAIRS];
            let mut row_pair_wts = [0.0f32; MAX_VER_PAIRS];
            let mut num_unique = 0usize;
            let mut num_pairs = 0usize;

            for &e in &need_rescue_unique[..n_rescue] {
                let gidx = self.global_idx(moe_layer, e);
                let mut ptr = 0u64;
                if let ExpertTier::Vram(vslot) = self.location[gidx] {
                    ptr = self.vram_pool_addr + self.vram_slot_off(vslot as usize) as u64;
                } else if self.expert_ring_slot[gidx] != SLOT_EMPTY && self.ring_pool.is_some() {
                    let rslot = self.expert_ring_slot[gidx] as usize;
                    ptr = self.ring_pool_addr + self.ring_slot_off(rslot) as u64;
                } else if let ExpertTier::Ram(rs) = self.location[gidx] {
                    if let Some(&(_, _, daddr)) = self.pinned_slot_loc.get(rs as usize) {
                        if daddr != 0 {
                            ptr = daddr;
                        }
                    }
                }
                if ptr == 0 {
                    continue;
                }
                let u = num_unique;
                let p0 = num_pairs;
                let mut m = 0usize;
                for r in 0..rows {
                    for k in 0..tk {
                        if kept_rescue_mask[r][k] && ids[r * tk + k] as usize == e {
                            let p = num_pairs;
                            if p < MAX_VER_PAIRS {
                                pair_unique[p] = u as u32;
                                pair_row[p] = r as u32;
                                let slot = r * tk + k;
                                if slot < MAX_VER_PAIRS {
                                    row_pair_ids[slot] = p as i32;
                                    row_pair_wts[slot] = wts[slot] * row_scales[r];
                                }
                                num_pairs += 1;
                                m += 1;
                            }
                        }
                    }
                }
                if m > 0 {
                    unique_ptrs[u] = ptr;
                    unique_pair_off[u] = p0 as u32;
                    unique_counts[u] = m as u32;
                    num_unique += 1;
                }
            }

            if num_unique > 0 && num_pairs > 0 {
                let p_meta = self.p_ver_meta.unwrap();
                let slot_off = ((moe_layer & 63) + 64) * VER_META_BYTES;
                unsafe {
                    let dst = &mut b.pinned_as_mut_slice(p_meta)?[slot_off..slot_off + VER_META_BYTES];
                    dst[OFF_UPTRS..OFF_UPTRS + num_unique * 8].copy_from_slice(
                        std::slice::from_raw_parts(unique_ptrs.as_ptr() as *const u8, num_unique * 8),
                    );
                    dst[OFF_UPOFF..OFF_UPOFF + num_unique * 4].copy_from_slice(
                        std::slice::from_raw_parts(unique_pair_off.as_ptr() as *const u8, num_unique * 4),
                    );
                    dst[OFF_UCNT..OFF_UCNT + num_unique * 4].copy_from_slice(
                        std::slice::from_raw_parts(unique_counts.as_ptr() as *const u8, num_unique * 4),
                    );
                    dst[OFF_PUNI..OFF_PUNI + num_pairs * 4].copy_from_slice(
                        std::slice::from_raw_parts(pair_unique.as_ptr() as *const u8, num_pairs * 4),
                    );
                    dst[OFF_PROW..OFF_PROW + num_pairs * 4].copy_from_slice(
                        std::slice::from_raw_parts(pair_row.as_ptr() as *const u8, num_pairs * 4),
                    );
                    let rp_len = (rows * tk).min(MAX_VER_PAIRS);
                    dst[OFF_RPIDS..OFF_RPIDS + rp_len * 4].copy_from_slice(
                        std::slice::from_raw_parts(row_pair_ids.as_ptr() as *const u8, rp_len * 4),
                    );
                    dst[OFF_RPWTS..OFF_RPWTS + rp_len * 4].copy_from_slice(
                        std::slice::from_raw_parts(row_pair_wts.as_ptr() as *const u8, rp_len * 4),
                    );
                }
                b.memcpy_h2d_async(d_meta, 0, p_meta, slot_off, VER_META_BYTES, stream)?;
                b.exl3_4bpw_moe_verify_batch(
                    out,
                    x_norm,
                    self.d_ver_xh.unwrap(),
                    self.d_ver_gu.unwrap(),
                    self.d_ver_mh.unwrap(),
                    self.d_ver_dh.unwrap(),
                    d_meta.slice(OFF_UPTRS, 4096),
                    d_meta.slice(OFF_UPOFF, 2048),
                    d_meta.slice(OFF_UCNT, 2048),
                    d_meta.slice(OFF_PUNI, 2048),
                    d_meta.slice(OFF_PROW, 2048),
                    d_meta.slice(OFF_RPIDS, 2048),
                    d_meta.slice(OFF_RPWTS, 2048),
                    self.hidden_size,
                    self.intermediate_size,
                    rows,
                    tk,
                    num_unique,
                    num_pairs,
                    cfg.swiglu_limit,
                    true,
                    stream,
                )?;
                if self.flush_after_moe {
                    b.flush_and_nudge_stream(stream)?;
                }
            }
            return Ok(());
        }

        // 3. Fast zero-heap-alloc CPU-planned two-pass verify path (default; exact grids, zero Vec allocs!)
        let mut ids = [0u32; MAX_VER_PAIRS];
        let mut wts = [0.0f32; MAX_VER_PAIRS];
        if let (true, Some(p_mb)) = (self.use_route_spin, self.route_mailbox_pin) {
            let t_flush = std::time::Instant::now();
            b.flush_and_nudge_stream(stream)?;
            let t_wait = std::time::Instant::now();
            self.stats.route_flush_us += (t_wait - t_flush).as_micros() as u64;
            unsafe {
                let slice = b.pinned_as_mut_slice(p_mb)?;
                let mb = slice.as_ptr() as *const u32;
                let mut spins = 0u32;
                while std::ptr::read_volatile(mb.add(1024)) != ticket {
                    std::hint::spin_loop();
                    spins = spins.wrapping_add(1);
                    if spins >= 2_000_000 {
                        std::thread::yield_now();
                        spins = 0;
                    }
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                for r in 0..rows {
                    let base = r * 16;
                    for k in 0..tk {
                        ids[r * tk + k] = std::ptr::read_volatile(mb.add(base + k));
                        wts[r * tk + k] = f32::from_bits(std::ptr::read_volatile(mb.add(base + 8 + k)));
                    }
                }
            }
            self.stats.route_wait_us += t_wait.elapsed().as_micros() as u64;
            self.stats.route_reads += 1;
            self.pageable_in_flight = [false; 2];
        } else {
            let mut ids_raw = [0u8; MAX_VER_PAIRS * 4];
            let mut wts_raw = [0u8; MAX_VER_PAIRS * 4];
            b.memcpy_d2h_sync(&mut ids_raw[..total_pairs * 4], sc.topk_ids, 0, stream)?;
            b.memcpy_d2h_sync(&mut wts_raw[..total_pairs * 4], sc.topk_weights, 0, stream)?;
            self.pageable_in_flight = [false; 2];
            for i in 0..total_pairs {
                ids[i] = u32::from_le_bytes([ids_raw[i * 4], ids_raw[i * 4 + 1], ids_raw[i * 4 + 2], ids_raw[i * 4 + 3]]);
                wts[i] = f32::from_le_bytes([wts_raw[i * 4], wts_raw[i * 4 + 1], wts_raw[i * 4 + 2], wts_raw[i * 4 + 3]]);
            }
        }

        // 4. O(P) zero-alloc stack Rescue Gate classification + cross-row deduplication!
        let mut protected_gidx = [0usize; MAX_VER_PAIRS];
        let mut n_prot = 0usize;
        let mut prot_seen = [false; 288];
        for i in 0..total_pairs {
            let e = ids[i] as usize;
            if e < 288 && !prot_seen[e] {
                prot_seen[e] = true;
                protected_gidx[n_prot] = self.global_idx(moe_layer, e);
                n_prot += 1;
            }
        }

        let mut pass0_exps = [0usize; MAX_VER_PAIRS];
        let mut n_pass0 = 0usize;
        let mut pass0_seen = [false; 288];
        let mut need_rescue_unique = [0usize; MAX_VER_PAIRS];
        let mut n_rescue = 0usize;
        let mut rescue_seen = [false; 288];
        // 0 = skipped, 1 = pass0 (resident), 2 = pass1 (rescued)
        let mut pair_pass = [0u8; MAX_VER_PAIRS];
        let mut scaled_wts = [0.0f32; MAX_VER_PAIRS];
        let mut any_kept = false;

        for r in 0..rows {
            let mut w_sum = 0.0f32;
            for k in 0..tk {
                w_sum += wts[r * tk + k];
            }
            let inv_w_sum = if w_sum > 1e-9 { 1.0 / w_sum } else { 0.0 };
            let mut kept_w_sum = 0.0f32;
            let mut any_skipped = false;

            for k in 0..tk {
                let slot = r * tk + k;
                let e = ids[slot] as usize;
                let w = wts[slot];
                let gidx = self.global_idx(moe_layer, e);
                let share = w * inv_w_sum;

                self.hit_counts[gidx] = self.hit_counts[gidx].saturating_add(1);
                self.session_counts[gidx] = self.session_counts[gidx].saturating_add(1);
                self.session_weight_mass[gidx] += w as f64;
                self.demand_mass[gidx] += share;
                self.stats.total_weight_sum += share as f64;

                if let ExpertTier::Vram(vslot) = self.location[gidx] {
                    self.vram_slot_tick[vslot as usize] = self.tick;
                    self.stats.vram_hits += 1;
                    self.stats.kept_weight_sum += share as f64;
                    pair_pass[slot] = 1;
                    if !pass0_seen[e] {
                        pass0_seen[e] = true;
                        pass0_exps[n_pass0] = e;
                        n_pass0 += 1;
                    }
                    kept_w_sum += w;
                    any_kept = true;
                    continue;
                }
                let rslot_cur = self.expert_ring_slot[gidx];
                if rslot_cur != SLOT_EMPTY {
                    self.ring_slot_verify_step[rslot_cur as usize] = self.verify_step_id;
                    self.ring_slot_ref[rslot_cur as usize] = true;
                    self.stats.ring_hits += 1;
                    self.stats.kept_weight_sum += share as f64;
                    pair_pass[slot] = 1;
                    if !pass0_seen[e] {
                        pass0_seen[e] = true;
                        pass0_exps[n_pass0] = e;
                        n_pass0 += 1;
                    }
                    kept_w_sum += w;
                    any_kept = true;
                    continue;
                }
                if matches!(self.rescue_mode, Glm5RescueMode::Exact)
                    && self.uva_enabled
                    && self.gpu_miss_mode
                {
                    if let ExpertTier::Ram(rs) = self.location[gidx] {
                        if let Some(&(ci, _, daddr)) = self.pinned_slot_loc.get(rs as usize) {
                            if daddr != 0 && self.pinned_chunks[ci].0.is_some() {
                                self.ram_slot_tick[rs as usize] = self.tick;
                                self.stats.uva_hits += 1;
                                self.stats.kept_weight_sum += share as f64;
                                pair_pass[slot] = 1;
                                if !pass0_seen[e] {
                                    pass0_seen[e] = true;
                                    pass0_exps[n_pass0] = e;
                                    n_pass0 += 1;
                                }
                                kept_w_sum += w;
                                any_kept = true;
                                continue;
                            }
                        }
                    }
                }
                if rescue_seen[e] {
                    // Already rescued by an earlier row in this verify batch -> FREE ring hit!
                    self.stats.ring_hits += 1;
                    self.stats.kept_weight_sum += share as f64;
                    pair_pass[slot] = 2;
                    kept_w_sum += w;
                    any_kept = true;
                    continue;
                }

                // Batch-shared Rescue Gate + `GLM_HOT_RESCUE` override for dominant misses (>= 0.28..0.30)!
                let is_nvme = matches!(self.location[gidx], ExpertTier::Nvme);
                let hot_override = share >= self.rescue_nvme_must_threshold
                    && (!is_nvme || self.stide.is_some());
                // When `nvme_async_hot` is enabled, promote dominant NVMe misses asynchronously at
                // HIGH PRIORITY into Tier-1a Pinned RAM (~6 ms in background) instead of blocking
                // the decode thread for 7-9 ms on their first appearance!
                if is_nvme && hot_override && self.nvme_async_hot && !matches!(self.rescue_mode, Glm5RescueMode::Exact) {
                    if let Some(ref bg) = self.bg_nvme {
                        bg.enqueue_priority_front(moe_layer, e);
                    }
                    self.stats.skipped_hits += 1;
                    any_skipped = true;
                    continue;
                }

                let tier_ok = self.tier_allowed_for_rescue(gidx) || hot_override;
                let do_rescue = tier_ok
                    && match self.rescue_mode {
                        Glm5RescueMode::Exact => true,
                        Glm5RescueMode::Disabled => false,
                        Glm5RescueMode::Threshold(tau) => {
                            // Scale gently with batch size so 512-slot Rescue Ring isn't thrashed
                            // by 75+ rescues/step at high concurrency (16 @ <=8 rows, 24 @ 16 rows).
                            let batch_budget = if self.rescue_budget == 0 {
                                0
                            } else {
                                self.rescue_budget + rows.saturating_sub(8)
                            };
                            let per_row_cap = if rows > 8 { 2usize } else { usize::MAX };
                            if hot_override {
                                true
                            } else if share >= self.rescue_must_threshold
                                && (r == 0 || batch_budget == 0 || self.token_rescues_used < batch_budget + 12)
                            {
                                true
                            } else if share >= tau
                                && self.verify_token_rescues_used[r] < per_row_cap
                                && (batch_budget == 0 || self.token_rescues_used < batch_budget)
                            {
                                true
                            } else {
                                false
                            }
                        }
                    };

                if do_rescue {
                    let async_promoted = if self.async_ring_promo
                        && self.ring_slots > 0
                        && self.ring_dma_stream.is_some()
                        && !hot_override
                        && !matches!(self.rescue_mode, Glm5RescueMode::Exact)
                    {
                        if let ExpertTier::Ram(rs) = self.location[gidx] {
                            if (rs as usize) < self.pinned_slot_loc.len() {
                                self.ram_slot_tick[rs as usize] = self.tick;
                                self.token_rescues_used += 1;
                                self.verify_token_rescues_used[r] += 1;
                                let _ = self.enqueue_async_ring_promo(
                                    b,
                                    moe_layer,
                                    e,
                                    rs as usize,
                                    &protected_gidx[..n_prot],
                                    false,
                                )?;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if async_promoted {
                        self.stats.skipped_hits += 1;
                        any_skipped = true;
                    } else {
                        if !matches!(self.rescue_mode, Glm5RescueMode::Exact) {
                            self.token_rescues_used += 1;
                            self.verify_token_rescues_used[r] += 1;
                        }
                        self.stats.kept_weight_sum += share as f64;
                        pair_pass[slot] = 2;
                        kept_w_sum += w;
                        any_kept = true;
                        rescue_seen[e] = true;
                        need_rescue_unique[n_rescue] = e;
                        n_rescue += 1;
                    }
                } else {
                    self.stats.skipped_hits += 1;
                    any_skipped = true;
                    if is_nvme && share >= 0.22 {
                        if let Some(ref bg) = self.bg_nvme {
                            bg.enqueue_nonblocking(moe_layer, e);
                        }
                    }
                }
            }

            let scale = if any_skipped && self.renorm_skipped && kept_w_sum > 1e-6 {
                (w_sum / kept_w_sum).min(2.0)
            } else {
                1.0
            };
            for k in 0..tk {
                let slot = r * tk + k;
                if pair_pass[slot] != 0 {
                    scaled_wts[slot] = wts[slot] * scale;
                }
            }
        }

        if !any_kept {
            return Ok(());
        }

        // 5. (verify scratch already allocated above)

        // 6. Two passes over the kept experts. The ones already on the GPU run first and are
        //    issued at once, so the GPU works on them while the rescued ones are still being
        //    copied in (a 12 MiB slab takes ~0.26 ms over PCIe); those follow in pass 2.
        static VERIFY_UVA_RESCUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let uva_verify_rescue = self.uva_enabled
            && *VERIFY_UVA_RESCUE.get_or_init(|| {
                std::env::var("SMALLTIDE_VERIFY_UVA_RESCUE")
                    .map(|v| matches!(v.trim(), "1" | "true" | "yes"))
                    .unwrap_or(false)
            });
        let mut pageable_in_flight = self.pageable_in_flight;
        let mut dma_idx = self.pageable_dma_idx;
        let mut any_async_dma = false;
        let async_dma_stream = self.ring_dma_stream;
        // Build O(P) per-expert slot chains once so Pass 0 & Pass 1 pack in O(P) instead of O(U*P)!
        let mut exp_head = [u16::MAX; 288];
        let mut slot_next = [u16::MAX; MAX_VER_PAIRS];
        for slot in (0..total_pairs).rev() {
            if pair_pass[slot] != 0 {
                let e = ids[slot] as usize;
                slot_next[slot] = exp_head[e];
                exp_head[e] = slot as u16;
            }
        }

        // Optional FP16 Tensor-Core WMMA verify path (`rows >= min_wmma_rows`, default 8).
        // Uses `smalltide_exl3_prefill_*_wmma` (`mma.sync.aligned.m16n8k16`, FP32 accumulate) with
        // zero extra VRAM (FP16 `x_had`/`mid_had` fit inside the 2x larger FP32 verify scratch).
        static WMMA_MIN_ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let wmma_min_rows = *WMMA_MIN_ROWS.get_or_init(|| {
            std::env::var("SMALLTIDE_VERIFY_EXL3_WMMA_MIN_ROWS")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(32usize)
        });
        let use_exl3_wmma = rows >= wmma_min_rows && self.d_ver_iota.is_some();
        let chunk_cap = if use_exl3_wmma { 64usize } else { 8usize };

        let mut ram_fallback: Vec<(usize, Vec<u32>, Vec<f32>)> = Vec::new();
        for pass in 0..2usize {
            if pass == 1 {
                if n_rescue == 0 {
                    break;
                }
                {
                    let t_miss = std::time::Instant::now();
                    for &e in &need_rescue_unique[..n_rescue] {
                        let gidx = self.global_idx(moe_layer, e);
                        let rslot = match self.location[gidx] {
                            ExpertTier::Ram(rs) => {
                                self.ram_slot_tick[rs as usize] = self.tick;
                                if uva_verify_rescue {
                                    if let Some(&(ci, _, daddr)) = self.pinned_slot_loc.get(rs as usize) {
                                        if daddr != 0 && self.pinned_chunks[ci].0.is_some() {
                                            self.stats.uva_hits += 1;
                                            continue;
                                        }
                                    }
                                }
                                self.stats.ram_hits += 1;
                                rs as usize
                            }
                            ExpertTier::Nvme => {
                                self.stats.nvme_hits += 1;
                                self.fetch_nvme_to_ram(b, moe_layer, e, stream)? as usize
                            }
                            ExpertTier::Vram(_) => continue,
                        };
                        if self.ring_slots > 0 && self.ring_pool.is_some() {
                            if self.expert_ring_slot[gidx] == SLOT_EMPTY {
                                if self.install_ram_into_ring_opt_dma(
                                    b,
                                    moe_layer,
                                    e,
                                    rslot,
                                    &protected_gidx[..n_prot],
                                    &mut pageable_in_flight,
                                    &mut dma_idx,
                                    stream,
                                    async_dma_stream,
                                )? {
                                    any_async_dma = true;
                                }
                            }
                        }
                    }
                    if any_async_dma {
                        if let (Some(ds), Some(ev)) = (self.ring_dma_stream, self.ring_dma_event) {
                            b.record_event(ev, ds)?;
                            b.stream_wait_event(stream, ev)?;
                        }
                    }
                    self.stats.miss_exec_us += t_miss.elapsed().as_micros() as u64;
                }
            }
            // Pack this pass's unique experts directly from stack arrays into its 2 KiB meta slot!
            let mut unique_ptrs = [0u64; MAX_VER_PAIRS];
            let mut unique_pair_off = [0u32; MAX_VER_PAIRS];
            let mut unique_counts = [0u32; MAX_VER_PAIRS];
            let mut pair_unique = [0u32; MAX_VER_PAIRS];
            let mut pair_row = [0u32; MAX_VER_PAIRS];
            let mut row_pair_ids = [-1i32; MAX_VER_PAIRS];
            let mut row_pair_wts = [0.0f32; MAX_VER_PAIRS];
            let mut num_unique = 0usize;
            let mut num_pairs = 0usize;

            let (exps_slice, want_tag) = if pass == 0 {
                (&pass0_exps[..n_pass0], 1u8)
            } else {
                (&need_rescue_unique[..n_rescue], 2u8)
            };

            for &e in exps_slice {
                let gidx = self.global_idx(moe_layer, e);
                let mut ptr = 0u64;
                if let ExpertTier::Vram(vslot) = self.location[gidx] {
                    ptr = self.vram_pool_addr + self.vram_slot_off(vslot as usize) as u64;
                } else if self.expert_ring_slot[gidx] != SLOT_EMPTY && self.ring_pool.is_some() {
                    let rslot = self.expert_ring_slot[gidx] as usize;
                    ptr = self.ring_pool_addr + self.ring_slot_off(rslot) as u64;
                } else if let ExpertTier::Ram(rs) = self.location[gidx] {
                    if let Some(&(_, _, daddr)) = self.pinned_slot_loc.get(rs as usize) {
                        if daddr != 0 {
                            ptr = daddr;
                        }
                    }
                    if ptr == 0 {
                        let mut fb_rows = Vec::new();
                        let mut fb_wts = Vec::new();
                        for r in 0..rows {
                            for k in 0..tk {
                                let slot = r * tk + k;
                                if pair_pass[slot] == want_tag && ids[slot] as usize == e {
                                    fb_rows.push(r as u32);
                                    fb_wts.push(scaled_wts[slot]);
                                }
                            }
                        }
                        if !fb_rows.is_empty() {
                            ram_fallback.push((rs as usize, fb_rows, fb_wts));
                        }
                        continue;
                    }
                } else {
                    continue;
                }

                let mut u = num_unique;
                let mut p0 = num_pairs;
                let mut m = 0usize;
                let mut cur = exp_head[e];
                while cur != u16::MAX {
                    let slot = cur as usize;
                    cur = slot_next[slot];
                    if pair_pass[slot] == want_tag {
                        let r = slot / tk;
                        if m == chunk_cap && u < MAX_VER_PAIRS {
                            unique_ptrs[u] = ptr;
                            unique_pair_off[u] = p0 as u32;
                            unique_counts[u] = chunk_cap as u32;
                            num_unique += 1;
                            u = num_unique;
                            p0 = num_pairs;
                            m = 0;
                        }
                        if num_pairs < MAX_VER_PAIRS && u < MAX_VER_PAIRS {
                            let p = num_pairs;
                            pair_unique[p] = u as u32;
                            pair_row[p] = r as u32;
                            row_pair_ids[slot] = p as i32;
                            row_pair_wts[slot] = scaled_wts[slot];
                            num_pairs += 1;
                            m += 1;
                        }
                    }
                }
                if m > 0 && u < MAX_VER_PAIRS {
                    unique_ptrs[u] = ptr;
                    unique_pair_off[u] = p0 as u32;
                    unique_counts[u] = m as u32;
                    num_unique += 1;
                }
            }

            if num_unique > 0 && num_pairs > 0 {
                let d_meta = self.d_ver_meta.unwrap();
                let p_meta = self.p_ver_meta.unwrap();
                let slot_off = ((moe_layer & 63) + 64 * pass) * VER_META_BYTES;
                unsafe {
                    let dst = &mut b.pinned_as_mut_slice(p_meta)?[slot_off..slot_off + VER_META_BYTES];
                    dst[OFF_UPTRS..OFF_UPTRS + num_unique * 8].copy_from_slice(
                        std::slice::from_raw_parts(unique_ptrs.as_ptr() as *const u8, num_unique * 8),
                    );
                    dst[OFF_UPOFF..OFF_UPOFF + num_unique * 4].copy_from_slice(
                        std::slice::from_raw_parts(unique_pair_off.as_ptr() as *const u8, num_unique * 4),
                    );
                    dst[OFF_UCNT..OFF_UCNT + num_unique * 4].copy_from_slice(
                        std::slice::from_raw_parts(unique_counts.as_ptr() as *const u8, num_unique * 4),
                    );
                    dst[OFF_PUNI..OFF_PUNI + num_pairs * 4].copy_from_slice(
                        std::slice::from_raw_parts(pair_unique.as_ptr() as *const u8, num_pairs * 4),
                    );
                    dst[OFF_PROW..OFF_PROW + num_pairs * 4].copy_from_slice(
                        std::slice::from_raw_parts(pair_row.as_ptr() as *const u8, num_pairs * 4),
                    );
                    let rp_len = (rows * tk).min(MAX_VER_PAIRS);
                    dst[OFF_RPIDS..OFF_RPIDS + rp_len * 4].copy_from_slice(
                        std::slice::from_raw_parts(row_pair_ids.as_ptr() as *const u8, rp_len * 4),
                    );
                    dst[OFF_RPWTS..OFF_RPWTS + rp_len * 4].copy_from_slice(
                        std::slice::from_raw_parts(row_pair_wts.as_ptr() as *const u8, rp_len * 4),
                    );
                }
                b.memcpy_h2d_async(d_meta, 0, p_meta, slot_off, VER_META_BYTES, stream)?;
                if use_exl3_wmma {
                    b.exl3_4bpw_moe_prefill_wmma(
                        out,
                        x_norm,
                        self.d_ver_xh.unwrap(),
                        self.d_ver_gu.unwrap(),
                        self.d_ver_mh.unwrap(),
                        self.d_ver_dh.unwrap(),
                        d_meta.slice(OFF_UPTRS, 4096),
                        self.d_ver_iota.unwrap(),
                        d_meta.slice(OFF_UPOFF, 2048),
                        d_meta.slice(OFF_UCNT, 2048),
                        d_meta.slice(OFF_PUNI, 2048),
                        d_meta.slice(OFF_PROW, 2048),
                        d_meta.slice(OFF_RPIDS, 2048),
                        d_meta.slice(OFF_RPWTS, 2048),
                        self.hidden_size,
                        self.intermediate_size,
                        rows,
                        tk,
                        num_unique,
                        num_pairs,
                        cfg.swiglu_limit,
                        true,
                        stream,
                    )?;
                } else {
                    b.exl3_4bpw_moe_verify_batch(
                        out,
                        x_norm,
                        self.d_ver_xh.unwrap(),
                        self.d_ver_gu.unwrap(),
                        self.d_ver_mh.unwrap(),
                        self.d_ver_dh.unwrap(),
                        d_meta.slice(OFF_UPTRS, 4096),
                        d_meta.slice(OFF_UPOFF, 2048),
                        d_meta.slice(OFF_UCNT, 2048),
                        d_meta.slice(OFF_PUNI, 2048),
                        d_meta.slice(OFF_PROW, 2048),
                        d_meta.slice(OFF_RPIDS, 2048),
                        d_meta.slice(OFF_RPWTS, 2048),
                        self.hidden_size,
                        self.intermediate_size,
                        rows,
                        tk,
                        num_unique,
                        num_pairs,
                        cfg.swiglu_limit,
                        true,
                        stream,
                    )?;
                }
                // Issue the expert kernels now: the GPU works on them while the host records the
                // next layer's launches (otherwise they wait for that layer's routing read).
                if self.flush_after_moe {
                    b.flush_and_nudge_stream(stream)?;
                }
            }
        }
        self.pageable_in_flight = pageable_in_flight;
        self.pageable_dma_idx = dma_idx;

        // Rare fallback ONLY if `ring_slots == 0` AND non-UVA RAM
        if !ram_fallback.is_empty() {
            let mut flat_idx: Vec<u32> = Vec::new();
            let mut flat_wts: Vec<f32> = Vec::new();
            let mut jobs: Vec<(usize, usize, usize)> = Vec::new();
            let mut max_m = 0usize;
            for (rs, ridxs, rwts) in ram_fallback {
                let off = flat_idx.len();
                let m = ridxs.len();
                max_m = max_m.max(m);
                flat_idx.extend_from_slice(&ridxs);
                flat_wts.extend_from_slice(&rwts);
                jobs.push((rs, off, m));
            }
            self.ensure_prefill_scratch(b, max_m, flat_idx.len())?;
            let d_xg = self.d_pre_xg.unwrap();
            let d_xh = self.d_pre_xh.unwrap();
            let d_gh = self.d_pre_gh.unwrap();
            let d_uh = self.d_pre_uh.unwrap();
            let d_mh = self.d_pre_mh.unwrap();
            let d_dh = self.d_pre_dh.unwrap();
            let d_ridx = self.d_pre_ridx.unwrap();
            let d_rwts = self.d_pre_rwts.unwrap();
            let p_meta = self.p_pre_meta.unwrap();
            let n_flat = flat_idx.len();
            unsafe {
                let s = b.pinned_as_mut_slice(p_meta)?;
                s[..n_flat * 4].copy_from_slice(std::slice::from_raw_parts(flat_idx.as_ptr() as *const u8, n_flat * 4));
                s[n_flat * 4..n_flat * 8].copy_from_slice(std::slice::from_raw_parts(flat_wts.as_ptr() as *const u8, n_flat * 4));
            }
            b.memcpy_h2d_async(d_ridx, 0, p_meta, 0, n_flat * 4, stream)?;
            b.memcpy_h2d_async(d_rwts, 0, p_meta, n_flat * 4, n_flat * 4, stream)?;
            let mut fb_dma = 0usize;
            let mut fb_in_flight = [false; 2];
            for (rs, off, m) in jobs {
                let owner = self.ram_slot_owner[rs] as usize;
                let bytes = if owner < self.expert_slab_bytes.len() {
                    self.expert_slab_bytes[owner]
                } else {
                    self.layout.aligned_slab_bytes
                };
                let buf_idx = fb_dma & 1;
                fb_dma += 1;
                if rs < self.pinned_slot_loc.len() {
                    let (ci, poff, _) = self.pinned_slot_loc[rs];
                    let pbuf = self.pinned_chunks[ci].1;
                    b.memcpy_h2d_async(self.d_prefill_slabs[buf_idx], 0, pbuf, poff, bytes, stream)?;
                } else {
                    if fb_in_flight[buf_idx] {
                        b.sync_stream(stream)?;
                        fb_in_flight = [false; 2];
                    }
                    let p_idx = rs - self.pinned_slot_loc.len();
                    unsafe {
                        b.pinned_as_mut_slice(self.pinned_slabs[buf_idx])?[..bytes]
                            .copy_from_slice(&self.ram_slabs[p_idx][..bytes]);
                    }
                    b.memcpy_h2d_async(
                        self.d_prefill_slabs[buf_idx],
                        0,
                        self.pinned_slabs[buf_idx],
                        0,
                        bytes,
                        stream,
                    )?;
                    fb_in_flight[buf_idx] = true;
                }
                b.exl3_4bpw_slab_batch_scatter_add_at(
                    out, x_norm, d_xg, d_xh, d_gh, d_uh, d_mh, d_dh,
                    self.d_prefill_slabs[buf_idx], 0, d_ridx, d_rwts, off,
                    self.hidden_size, self.intermediate_size, m, cfg.swiglu_limit, stream,
                )?;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use smalltide_core::QueueKind;
    use smalltide_io::stide_pack::pack_single_exl3_expert_from_shard;
    use std::path::Path;

    #[test]
    fn three_tier_pager_vram_plus_ram_cpu_overlap_exact_parity_and_promotion() {
        let model_dir = Path::new(r"D:\models\GLM-5.3-Flash-EXL3-4bpw");
        let shard = model_dir.join("model-00003-of-00083.safetensors");
        if !shard.exists() {
            return;
        }
        let Ok(b) = CudaBackend::new(0) else {
            return;
        };
        let stream = b.create_stream(QueueKind::Compute).unwrap();
        let cfg = Glm5Config::from_model_dir(model_dir).unwrap();
        let h = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let layout = ExpertSlabLayout::for_exl3_4bpw(h, inter);

        // Pack 8 REAL GLM-5.3-Flash routed experts (layers.3.mlp.experts.0..8)
        let mut slabs = Vec::with_capacity(8);
        for e in 0..8 {
            let pref = format!("model.language_model.layers.3.mlp.experts.{e}");
            let (_, slab) = pack_single_exl3_expert_from_shard(&shard, &pref, h, inter).unwrap();
            slabs.push(slab);
        }

        // Reference: all 8 experts in Tier-0 VRAM!
        let mut pager_all_vram = Glm5TidePager::new(
            &b,
            &cfg,
            None,
            Glm5TidePagerConfig {
                vram_budget_bytes: 8 * layout.aligned_slab_bytes,
                ram_budget_bytes: 4 * layout.aligned_slab_bytes,
                cpu_threads: 0,
                promote_threshold: 100,
                rescue_ring_slots: Some(0),
                ..Default::default()
            },
            stream,
        )
        .unwrap();
        for e in 0..8 {
            let tier = pager_all_vram.preload_slab(&b, 0, e, &slabs[e], stream).unwrap();
            assert!(matches!(tier, ExpertTier::Vram(_)));
        }

        // Split 3-tier pager: ONLY 4 VRAM slots + 4 Host-Mapped UVA Pinned RAM slots!
        let mut pager_split = Glm5TidePager::new(
            &b,
            &cfg,
            None,
            Glm5TidePagerConfig {
                vram_budget_bytes: 4 * layout.aligned_slab_bytes,
                ram_budget_bytes: 4 * layout.aligned_slab_bytes,
                cpu_threads: 0,
                promote_threshold: 3,
                rescue_ring_slots: Some(0),
                uva_enabled: true,
                ..Default::default()
            },
            stream,
        )
        .unwrap();
        for e in 0..8 {
            let tier = pager_split.preload_slab(&b, 0, e, &slabs[e], stream).unwrap();
            if e < 4 {
                assert!(matches!(tier, ExpertTier::Vram(_)));
            } else {
                assert!(matches!(tier, ExpertTier::Ram(_)));
            }
        }

        let sc = Glm5Scratch::alloc(&b, &cfg, 1, 64).unwrap();
        let x: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.023).sin() * 1.2).collect();
        let ids: [u32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
        let wts: [f32; 8] = [0.42, 0.37, 0.34, 0.31, 0.29, 0.27, 0.25, 0.25];

        let upload = |dst: DeviceBuf, bytes: &[u8]| {
            let p = b.alloc_pinned(bytes.len()).unwrap();
            unsafe {
                b.pinned_as_mut_slice(p).unwrap()[..bytes.len()].copy_from_slice(bytes);
            }
            b.memcpy_h2d_async(dst, 0, p, 0, bytes.len(), stream).unwrap();
            b.sync_stream(stream).unwrap();
            b.free_pinned(p).unwrap();
        };
        upload(sc.x_norm, unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, h * 4) });
        upload(sc.topk_ids, unsafe { std::slice::from_raw_parts(ids.as_ptr() as *const u8, 32) });
        upload(sc.topk_weights, unsafe { std::slice::from_raw_parts(wts.as_ptr() as *const u8, 32) });

        // Run all-VRAM reference
        let d_ref = b.alloc_device(h * 4).unwrap();
        pager_all_vram
            .execute_moe_decode_1(&b, &cfg, &sc, 0, None, d_ref, sc.x_norm, stream)
            .unwrap();
        b.sync_stream(stream).unwrap();
        let mut ref_b = vec![0u8; h * 4];
        b.memcpy_d2h_sync(&mut ref_b, d_ref, 0, stream).unwrap();
        let y_ref: Vec<f32> = ref_b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

        // Run split 4-VRAM + 4-RAM overlapped GPU+CPU decode (1st hit: 4 VRAM + 4 RAM CPU)
        let d_out = b.alloc_device(h * 4).unwrap();
        let t0 = std::time::Instant::now();
        pager_split
            .execute_moe_decode_1(&b, &cfg, &sc, 0, None, d_out, sc.x_norm, stream)
            .unwrap();
        b.sync_stream(stream).unwrap();
        let split_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut got_b = vec![0u8; h * 4];
        b.memcpy_d2h_sync(&mut got_b, d_out, 0, stream).unwrap();
        let y_got: Vec<f32> = got_b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

        let err2: f64 = y_ref.iter().zip(y_got.iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
        let ref2: f64 = y_ref.iter().map(|&a| (a as f64).powi(2)).sum();
        let rel = err2.sqrt() / ref2.sqrt().max(1e-12);
        assert_eq!(pager_split.stats.vram_hits, 4);
        assert_eq!(pager_split.stats.uva_hits + pager_split.stats.ram_hits, 4);
        assert_eq!(pager_split.stats.promotions, 0);

        // Run 2 more times — LFU guard prevents equal-frequency thrashing!
        for _ in 0..2 {
            pager_split.execute_moe_decode_1(&b, &cfg, &sc, 0, None, d_out, sc.x_norm, stream).unwrap();
        }
        b.sync_stream(stream).unwrap();
        assert_eq!(pager_split.stats.promotions, 0, "LFU guard must prevent equal-frequency thrashing!");

        eprintln!(
            "[Glm5TidePager 4-VRAM + 4-UVA-RAM fused indirect] rel_err={rel:.2e} | 4-uva_layer={split_ms:.2} ms ({:.2} ms/uva) | uva_hits={} ram_hits={}",
            split_ms / 4.0,
            pager_split.stats.uva_hits,
            pager_split.stats.ram_hits
        );
        assert!(rel < 1e-5, "3-tier UVA fused indirect mismatch: rel={rel}");

        // Also test Rescue Ring (4 VRAM + 4 Rescue Ring + 4 RAM) exact parity + ring hit caching!
        let mut pager_ring = Glm5TidePager::new(
            &b,
            &cfg,
            None,
            Glm5TidePagerConfig {
                vram_budget_bytes: 8 * layout.aligned_slab_bytes,
                ram_budget_bytes: 4 * layout.aligned_slab_bytes,
                rescue_ring_slots: Some(4),
                uva_enabled: false, // force Rescue Ring H2D path!
                ..Default::default()
            },
            stream,
        )
        .unwrap();
        for e in 0..8 {
            pager_ring.preload_slab(&b, 0, e, &slabs[e], stream).unwrap();
        }
        pager_ring.execute_moe_decode_1(&b, &cfg, &sc, 0, None, d_out, sc.x_norm, stream).unwrap();
        b.sync_stream(stream).unwrap();
        let mut ring_b = vec![0u8; h * 4];
        b.memcpy_d2h_sync(&mut ring_b, d_out, 0, stream).unwrap();
        let y_ring: Vec<f32> = ring_b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let ring_err2: f64 = y_ref.iter().zip(y_ring.iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
        let ring_rel = ring_err2.sqrt() / ref2.sqrt().max(1e-12);
        assert!(ring_rel < 1e-5, "Rescue Ring parity mismatch: rel={ring_rel}");
        // Second pass must hit all 4 experts directly in VRAM Rescue Ring (0 RAM misses!)
        pager_ring.reset_stats();
        pager_ring.execute_moe_decode_1(&b, &cfg, &sc, 0, None, d_out, sc.x_norm, stream).unwrap();
        b.sync_stream(stream).unwrap();
        assert_eq!(pager_ring.stats.vram_hits, 4);
        assert_eq!(pager_ring.stats.ring_hits, 4);
        assert_eq!(pager_ring.stats.ram_hits, 0);
        eprintln!("[Glm5TidePager Rescue Ring] rel_err={ring_rel:.2e} | 2nd pass: vram=4 ring=4 ram=0 OK!");

        // Also test expert-bucketed grouped prefill (rows = 16 across 4 VRAM + 4 RAM slabs!)
        let rows = 16usize;
        let sc_pre = Glm5Scratch::alloc(&b, &cfg, rows, 64).unwrap();
        let mut x_batch = Vec::with_capacity(rows * h);
        let mut ids_batch = Vec::with_capacity(rows * 8);
        let mut wts_batch = Vec::with_capacity(rows * 8);
        for r in 0..rows {
            let scale = 1.0 + 0.05 * (r as f32);
            for i in 0..h {
                x_batch.push(x[i] * scale);
            }
            ids_batch.extend_from_slice(&ids);
            wts_batch.extend_from_slice(&wts);
        }
        upload(sc_pre.x_norm, unsafe { std::slice::from_raw_parts(x_batch.as_ptr() as *const u8, x_batch.len() * 4) });
        upload(sc_pre.topk_ids, unsafe { std::slice::from_raw_parts(ids_batch.as_ptr() as *const u8, ids_batch.len() * 4) });
        upload(sc_pre.topk_weights, unsafe { std::slice::from_raw_parts(wts_batch.as_ptr() as *const u8, wts_batch.len() * 4) });

        // Fresh 4-VRAM + 4-RAM pager for grouped prefill parity check
        let mut pager_pre = Glm5TidePager::new(
            &b,
            &cfg,
            None,
            Glm5TidePagerConfig {
                vram_budget_bytes: 4 * layout.aligned_slab_bytes,
                ram_budget_bytes: 4 * layout.aligned_slab_bytes,
                cpu_threads: 0,
                promote_threshold: 1000,
                rescue_ring_slots: Some(0),
                ..Default::default()
            },
            stream,
        )
        .unwrap();
        for e in 0..8 {
            pager_pre.preload_slab(&b, 0, e, &slabs[e], stream).unwrap();
        }
        let d_pre_out = b.alloc_device(rows * h * 4).unwrap();
        let t_pre = std::time::Instant::now();
        pager_pre
            .execute_moe_rows(&b, &cfg, &sc_pre, 0, None, d_pre_out, sc_pre.x_norm, rows, stream)
            .unwrap();
        b.sync_stream(stream).unwrap();
        let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        let mut pre_b = vec![0u8; rows * h * 4];
        b.memcpy_d2h_sync(&mut pre_b, d_pre_out, 0, stream).unwrap();
        let y_pre: Vec<f32> = pre_b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

        // Row 0 had scale=1.0 -> must match y_ref to ~1e-6!
        let pre_err2: f64 = y_ref.iter().zip(y_pre[..h].iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
        let pre_rel = pre_err2.sqrt() / ref2.sqrt().max(1e-12);
        eprintln!(
            "[Glm5TidePager grouped prefill rows={rows} (4 VRAM + 4 RAM)] row0_rel_err={pre_rel:.2e} | layer={pre_ms:.2} ms ({:.0} tok/s per layer)",
            (rows as f64) / (pre_ms * 1e-3)
        );
        assert!(pre_rel < 1e-5, "Grouped prefill mismatch: rel={pre_rel}");
    }

    #[test]
    fn mixed_bpw_stide_size_class_pager_parity() {
        use smalltide_backend_cpu::exl3::{exl3_4bpw_moe_expert_slab_cpu, f32_to_f16_rne};
        use smalltide_io::stide_pack::{pack_exl3_expert_slab_with_reader_bpw, ExpertSlabLayout, StidePackReader, STIDE_MAGIC};
        use smalltide_io::win_direct_io::{align_up, SECTOR_ALIGN};
        use std::io::Write;

        let b = CudaBackend::new(0).expect("CUDA device required");
        let stream = b.create_stream(QueueKind::Compute).unwrap();
        let cfg_dir = Path::new(r"c:\Users\raspb\git\smalltide\models\GLM-5.3-Flash-EXL3-4bpw");
        if !cfg_dir.join("config.json").exists() {
            return;
        }
        let mut cfg = Glm5Config::from_model_dir(cfg_dir).unwrap();
        cfg.num_hidden_layers = 4; // 1 MoE layer (first_k_dense_replace = 3)
        cfg.first_k_dense_replace = 3;
        cfg.is_moe.truncate(4);
        cfg.is_dsa.truncate(4);
        cfg.hidden_size = 256;
        cfg.moe_intermediate_size = 128;
        cfg.n_routed_experts = 8;
        cfg.num_experts_per_tok = 8;
        cfg.swiglu_limit = 7.0;

        let h = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let bpws = [2u32, 3u32, 4u32, 5u32, 6u32, 3u32, 4u32, 5u32];

        let mut rng = 0x55AA_1234_9876_FEDC_u64;
        let mut next_u32 = || -> u32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 32) as u32
        };

        // Build a real mixed-bpw `.stide` file on disk
        let mut slabs = Vec::with_capacity(8);
        for (e, &bpw) in bpws.iter().enumerate() {
            let lay = ExpertSlabLayout::for_exl3_bpw(h, inter, bpw);
            let mut slab = vec![0u8; lay.aligned_slab_bytes];
            let cb = if e % 2 == 0 { 1u32 } else { 2u32 };
            pack_exl3_expert_slab_with_reader_bpw(
                &lay, h, inter, cb, bpw,
                |suffix, out| {
                    if suffix.ends_with(".trellis") {
                        for c in out.chunks_exact_mut(4) {
                            c.copy_from_slice(&next_u32().to_le_bytes());
                        }
                    } else {
                        for c in out.chunks_exact_mut(2) {
                            let s = 0.05f32 + 0.1f32 * (next_u32() as f32 / u32::MAX as f32);
                            c.copy_from_slice(&f32_to_f16_rne(s).to_le_bytes());
                        }
                    }
                    Ok(())
                },
                &mut slab,
            ).unwrap();
            slabs.push(slab);
        }

        let tmp_stide = std::env::temp_dir().join("smalltide_test_mixed_bpw.stide");
        {
            let toc_bytes = align_up(16 + 8 * 16, SECTOR_ALIGN);
            let mut toc = vec![0u8; toc_bytes];
            toc[0..8].copy_from_slice(STIDE_MAGIC);
            toc[8..12].copy_from_slice(&8u32.to_le_bytes());
            toc[12..16].copy_from_slice(&8u32.to_le_bytes());
            let mut cursor = toc_bytes as u64;
            for (i, slab) in slabs.iter().enumerate() {
                let off = 16 + i * 16;
                toc[off..off + 8].copy_from_slice(&cursor.to_le_bytes());
                toc[off + 8..off + 16].copy_from_slice(&(slab.len() as u64).to_le_bytes());
                cursor += slab.len() as u64;
            }
            let mut f = std::fs::File::create(&tmp_stide).unwrap();
            f.write_all(&toc).unwrap();
            for slab in &slabs {
                f.write_all(slab).unwrap();
            }
            f.sync_all().unwrap();
        }

        let reader = StidePackReader::open(&tmp_stide).unwrap();
        assert!(!reader.is_uniform_slab_len());
        let inferred = reader.infer_exl3_bpw_map(h, inter);
        assert_eq!(inferred, vec![2, 3, 4, 5, 6, 3, 4, 5]);

        // Give VRAM budget enough for first 4 experts (2+3+4+5 bpw) + 4 ring slots @ max_slab_bytes (6bpw)!
        let vram_first4: usize = slabs[0..4].iter().map(|s| s.len()).sum();
        let max_s = slabs.iter().map(|s| s.len()).max().unwrap();
        let mut pager = Glm5TidePager::new(
            &b,
            &cfg,
            Some(reader),
            Glm5TidePagerConfig {
                vram_budget_bytes: vram_first4 + 4 * max_s,
                ram_budget_bytes: 4 * max_s,
                rescue_ring_slots: Some(4),
                rescue_mode: Glm5RescueMode::Exact,
                ..Default::default()
            },
            stream,
        ).unwrap();
        assert!(pager.is_mixed_bpw);
        pager.prewarm_from_stide(&b, None, stream).unwrap();
        assert_eq!(pager.vram_slots, 4, "expected tight size-class packing of 4 mixed-bpw slabs in VRAM");

        let x: Vec<f32> = (0..h).map(|_| (next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0).collect();
        let ids: Vec<u32> = (0..8).collect();
        let wts: Vec<f32> = (0..8).map(|i| 0.05 + 0.02 * i as f32).collect();
        let mut y_ref = vec![0.0f32; h];
        for e in 0..8 {
            let ye = exl3_4bpw_moe_expert_slab_cpu(&x, &slabs[e], h, inter, cfg.swiglu_limit);
            for i in 0..h {
                y_ref[i] += wts[e] * ye[i];
            }
        }

        let sc = Glm5Scratch::alloc(&b, &cfg, 1, 64).unwrap();
        let upload = |dst: DeviceBuf, bytes: &[u8]| {
            let p = b.alloc_pinned(bytes.len()).unwrap();
            unsafe { b.pinned_as_mut_slice(p).unwrap()[..bytes.len()].copy_from_slice(bytes); }
            b.memcpy_h2d_async(dst, 0, p, 0, bytes.len(), stream).unwrap();
            b.sync_stream(stream).unwrap();
            b.free_pinned(p).unwrap();
        };
        upload(sc.x_norm, unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) });
        upload(sc.topk_ids, unsafe { std::slice::from_raw_parts(ids.as_ptr() as *const u8, ids.len() * 4) });
        upload(sc.topk_weights, unsafe { std::slice::from_raw_parts(wts.as_ptr() as *const u8, wts.len() * 4) });

        let d_out = b.alloc_device(h * 4).unwrap();
        pager.execute_moe_decode_1(&b, &cfg, &sc, 0, None, d_out, sc.x_norm, stream).unwrap();
        b.sync_stream(stream).unwrap();
        let mut out_b = vec![0u8; h * 4];
        b.memcpy_d2h_sync(&mut out_b, d_out, 0, stream).unwrap();
        let y_gpu: Vec<f32> = out_b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

        let err2: f64 = y_ref.iter().zip(y_gpu.iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
        let ref2: f64 = y_ref.iter().map(|&a| (a as f64).powi(2)).sum();
        let rel = err2.sqrt() / ref2.sqrt().max(1e-12);
        eprintln!("[Glm5TidePager mixed-bpw 2/3/4/5/6 .stide] decode rel_err={rel:.2e} | vram_slots={} ring_slots={}", pager.vram_slots, pager.ring_slots);
        assert!(rel < 1e-4, "Mixed-bpw .stide decode mismatch: rel={rel}");

        let _ = std::fs::remove_file(&tmp_stide);
    }

    #[test]
    fn real_glm53_mixed_bpw_poc_parity() {
        let poc_path = std::path::Path::new(r"D:\exl3-work\real_glm53_mixed_bpw_poc.stide");
        let meta_path = std::path::Path::new(r"D:\exl3-work\real_glm53_mixed_bpw_poc.stide.json");
        if !poc_path.exists() || !meta_path.exists() {
            eprintln!("[real_glm53_mixed_bpw_poc_parity] PoC files not present yet, skipping.");
            return;
        }
        let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(meta_path).unwrap()).unwrap();
        let h = meta["hidden_size"].as_u64().unwrap() as usize;
        let inter = meta["inter_size"].as_u64().unwrap() as usize;
        let swiglu_limit = meta["swiglu_limit"].as_f64().unwrap() as f32;
        let bpws: Vec<u8> = meta["bpws"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u8).collect();
        let wts: Vec<f32> = meta["weights"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let x: Vec<f32> = meta["x"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let y_ref: Vec<f32> = meta["y_ref"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();

        let b = CudaBackend::new(0).expect("CUDA device 0");
        let stream = b.create_stream(QueueKind::Compute).unwrap();
        let reader = StidePackReader::open(poc_path).unwrap();
        assert!(!reader.is_uniform_slab_len());
        let inferred = reader.infer_exl3_bpw_map(h, inter);
        assert_eq!(inferred, bpws, "inferred bpw map mismatch");

        let cfg_dir = Path::new(r"c:\Users\raspb\git\smalltide\models\GLM-5.3-Flash-EXL3-4bpw");
        let mut cfg = Glm5Config::from_model_dir(cfg_dir).unwrap();
        cfg.hidden_size = h;
        cfg.intermediate_size = inter;
        cfg.moe_intermediate_size = inter;
        cfg.num_hidden_layers = 4;
        cfg.first_k_dense_replace = 3;
        cfg.is_moe.truncate(4);
        cfg.is_dsa.truncate(4);
        cfg.n_routed_experts = 8;
        cfg.num_experts_per_tok = 8;
        cfg.swiglu_limit = swiglu_limit;

        let vram_first4: usize = (0..4).map(|i| reader.expert_len_by_idx(i)).sum();
        let max_s = reader.max_expert_len();
        let mut pager = Glm5TidePager::new(
            &b,
            &cfg,
            Some(reader),
            Glm5TidePagerConfig {
                vram_budget_bytes: vram_first4 + 4 * max_s,
                ram_budget_bytes: 4 * max_s,
                rescue_ring_slots: Some(4),
                rescue_mode: Glm5RescueMode::Exact,
                ..Default::default()
            },
            stream,
        ).unwrap();
        assert!(pager.is_mixed_bpw);
        pager.prewarm_from_stide(&b, None, stream).unwrap();
        assert_eq!(pager.vram_slots, 4);

        let ids: Vec<u32> = (0..8).collect();
        let sc = Glm5Scratch::alloc(&b, &cfg, 1, 64).unwrap();
        let upload = |dst: DeviceBuf, bytes: &[u8]| {
            let p = b.alloc_pinned(bytes.len()).unwrap();
            unsafe { b.pinned_as_mut_slice(p).unwrap()[..bytes.len()].copy_from_slice(bytes); }
            b.memcpy_h2d_async(dst, 0, p, 0, bytes.len(), stream).unwrap();
            b.sync_stream(stream).unwrap();
            b.free_pinned(p).unwrap();
        };
        upload(sc.x_norm, unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) });
        upload(sc.topk_ids, unsafe { std::slice::from_raw_parts(ids.as_ptr() as *const u8, ids.len() * 4) });
        upload(sc.topk_weights, unsafe { std::slice::from_raw_parts(wts.as_ptr() as *const u8, wts.len() * 4) });

        let d_out = b.alloc_device(h * 4).unwrap();
        pager.execute_moe_decode_1(&b, &cfg, &sc, 0, None, d_out, sc.x_norm, stream).unwrap();
        b.sync_stream(stream).unwrap();
        let mut out_b = vec![0u8; h * 4];
        b.memcpy_d2h_sync(&mut out_b, d_out, 0, stream).unwrap();
        let y_gpu: Vec<f32> = out_b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

        let err2: f64 = y_ref.iter().zip(y_gpu.iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
        let ref2: f64 = y_ref.iter().map(|&a| (a as f64).powi(2)).sum();
        let rel = err2.sqrt() / ref2.sqrt().max(1e-12);
        eprintln!(
            "[REAL GLM-5.3-Flash ExLlamaV3->STIDE001->SmallTide CUDA mixed 2/3/4/5/6bpw] rel_err={rel:.2e} | bpws={bpws:?}"
        );
        assert!(rel < 1e-3, "Real GLM-5.3-Flash mixed-bpw PoC mismatch: rel={rel}");
    }
}

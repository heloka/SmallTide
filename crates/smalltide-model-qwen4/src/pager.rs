//! 3-Tier TideLM Adaptive NVFP4 Expert Pager for Qwen4-35B-A3B (CUDA & ROCm HIP!).
//!
//! Tiers (`1,773,568 B` = `1.691 MiB` per NVFP4 expert slab; `10,240` experts = `16.91 GiB` total):
//! - **Tier-0a (VRAM Resident Pool)**: Fixed high-speed GPU pool holding `N_vram` hot experts
//!   (`10,240` = 100% resident on RTX PRO 6000 96 GB; `~7,000` = 68.4% on RX 9070 XT 16 GB!).
//! - **Tier-0b (VRAM Rescue Ring)**: `R` scratch slots (`R = 32` -> `54 MiB`) inside the SAME
//!   contiguous GPU `expert_pool` buffer so misses DMA straight from RAM/NVMe -> Rescue Ring
//!   and execute through the exact same `slot_table` indirection with **100% exact accuracy**!
//! - **Tier-1 (Host RAM Warm Pool)**: Configurable RAM cache (`ram_budget_mb`, e.g. `4096 MiB`
//!   = `~2,420` experts on a 16 GB RAM PC -> **92.7% combined VRAM+RAM**!).
//! - **Tier-2 (NVMe Cold Tail)**: `experts_nvfp4.stide` read via `StidePackReader` (`NO_BUFFERING`).
//! - **Adaptive Bulk Load**: Tracks exact EMA activation heat per `(layer, expert)` and promotes
//!   newly hot experts into Tier-0a VRAM during idle/post-prefill windows!

use crate::config::Qwen4Config;
use smalltide_core::{
    ComputeBackend, DeviceBuf, DType, ExpertId, PhysicalLayerId, PinnedBuf, Result, SmallTideError,
    Stream,
};
use smalltide_io::stide_pack::{ExpertSlabLayout, StidePackReader};
use smalltide_io::win_direct_io::AlignedBuffer;
use smalltide_tide::expert_map::{
    EventLog, ExpertMap, RouteLog, ABSENT, EV_ADAPT, EV_RESCUE, HOT, RESIDENT,
};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub const MISSING_SLOT: u32 = 0xFFFF_FFFF;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertTier {
    VramResident(u32),
    RamWarm(usize),
    NvmeCold,
}

#[derive(Debug, Clone)]
pub struct Qwen4TidePagerConfig {
    /// Maximum VRAM budget for the NVFP4 expert pool (in MiB). `0` = auto-fit (100% if fits,
    /// otherwise `free_vram - headroom`).
    pub vram_budget_mb: usize,
    /// Maximum System RAM budget for Tier-1 warm expert pool (in MiB). E.g. `4096` on 16 GB RAM PCs.
    pub ram_budget_mb: usize,
    /// Number of rescue-ring slots appended to the VRAM pool (default `32` = `54 MiB`).
    pub rescue_ring_slots: usize,
    /// Reserve headroom in VRAM when auto-sizing (in MiB, default `1024`).
    pub vram_headroom_mb: usize,
}

impl Default for Qwen4TidePagerConfig {
    fn default() -> Self {
        Self {
            vram_budget_mb: 0,
            ram_budget_mb: 4096,
            rescue_ring_slots: 32,
            vram_headroom_mb: 1024,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Qwen4PagerStats {
    pub total_experts: usize,
    pub vram_resident: usize,
    pub ram_warm: usize,
    pub nvme_cold: usize,
    pub rescue_ring_slots: usize,
    pub slab_bytes: usize,
    pub vram_hits: u64,
    pub ram_rescues: u64,
    pub nvme_rescues: u64,
    pub bulk_promotions: u64,
}

#[derive(Debug, Clone, Default)]
pub struct Qwen4BulkRebalanceReport {
    pub promoted: usize,
    pub from_ram: usize,
    pub from_nvme: usize,
    pub elapsed_ms: f64,
}

/// On-disk NVFP4 `.stide` reader wrapper.
pub struct Qwen4ExpertDatabase {
    pub reader: StidePackReader,
    pub layout: ExpertSlabLayout,
    pub num_layers: usize,
    pub num_experts: usize,
}

impl Qwen4ExpertDatabase {
    pub fn open(cfg: &Qwen4Config, stide_path: &Path) -> Result<Self> {
        let reader = StidePackReader::open(stide_path)?;
        let layout = ExpertSlabLayout::for_nvfp4(cfg.hidden_size, cfg.moe_intermediate_size);
        Ok(Self {
            reader,
            layout,
            num_layers: cfg.num_hidden_layers,
            num_experts: cfg.num_experts,
        })
    }

    pub fn read_slab(&self, layer: usize, expert: usize, dst: &mut AlignedBuffer) -> Result<()> {
        let id = ExpertId {
            layer: PhysicalLayerId(layer as u16),
            expert: expert as u16,
        };
        self.reader.read_expert_direct(id, dst)?;
        Ok(())
    }
}

/// 3-Tier TideLM Adaptive NVFP4 Expert Pager (generic over `B: ComputeBackend`).
pub struct Qwen4TidePager<B: ComputeBackend> {
    backend: Arc<B>,
    db: Option<Qwen4ExpertDatabase>,
    pub num_layers: usize,
    pub num_experts: usize,
    pub slab_bytes: usize,
    /// Single contiguous VRAM pool: `[0..vram_cap]` resident + `[vram_cap..vram_cap+ring_cap]` rescue ring!
    pub expert_pool: DeviceBuf,
    pub vram_cap: usize,
    pub ring_cap: usize,
    /// Per-layer GPU `slot_table [num_experts]` (`u32`, `MISSING_SLOT` if not in VRAM).
    pub slot_tables_gpu: Vec<DeviceBuf>,
    /// Mirror of GPU slot tables on host (`[layer][expert] -> slot or MISSING_SLOT`).
    slot_tables_host: Vec<Vec<u32>>,
    /// Reverse map of Tier-0a resident slots (`slot -> (layer, expert)`).
    vram_slot_owner: Vec<Option<(usize, usize)>>,
    /// Tier-1 Host RAM warm slabs: pinned chunks (zero-copy PCIe DMA!) + optional pageable overflow.
    ram_pinned_chunks: Vec<(PinnedBuf, usize)>,
    ram_pinned_cap: usize,
    ram_pageable: Vec<u8>,
    _ram_cap: usize,
    ram_slot_owner: Vec<Option<(usize, usize)>>,
    /// Location of every `(layer, expert)` across the 3 tiers.
    tier_map: Vec<Vec<ExpertTier>>,
    /// Exponential moving average heat score per `(layer, expert)` for TideLM adaptive loading.
    heat: Vec<Vec<f32>>,
    /// Pinned DMA staging buffer for H2D NVMe rescue, pageable fallback & bulk loads.
    dma_pinned: PinnedBuf,
    dma_pinned_slots: usize,
    /// Double-buffered pinned buffer for slot_table updates (`2 * num_experts * 4`):
    /// slot 0 (`off = 0`) = `ensure_routed_in_vram`, slot 1 (`off = num_experts * 4`) = `clear_rescues`
    /// so `clear_rescues` NEVER overwrites an in-flight `ensure_routed_in_vram` H2D copy!
    slot_update_pinned: PinnedBuf,
    /// Scratch aligned buffer for `NO_BUFFERING` NVMe reads.
    nvme_buf: AlignedBuffer,
    /// True when 100% of experts fit in Tier-0a VRAM (fast static path: 0 rescue overhead!).
    pub all_resident: bool,
    pub stats: Qwen4PagerStats,
    pub vram_bytes: usize,
    /// Live `/expert-map` telemetry (routes captured ONLY when `watch_routes` is enabled).
    pub watch_routes: bool,
    pub events: EventLog,
    pub routes: RouteLog,
    pending_route: Vec<(u16, f32, bool)>,
}

impl<B: ComputeBackend> Qwen4TidePager<B> {
    pub fn initialize(
        backend: Arc<B>,
        cfg: &Qwen4Config,
        stide_path: &Path,
        pager_cfg: &Qwen4TidePagerConfig,
        copy_stream: Stream,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let layout = ExpertSlabLayout::for_nvfp4(cfg.hidden_size, cfg.moe_intermediate_size);
        let num_layers = cfg.num_hidden_layers;
        let num_experts = cfg.num_experts;
        let total_experts = num_layers * num_experts;
        let slab_bytes = layout.aligned_slab_bytes;

        // Determine VRAM capacity for NVFP4 expert pool.
        let vram_budget_bytes = if pager_cfg.vram_budget_mb > 0 {
            pager_cfg.vram_budget_mb * 1024 * 1024
        } else {
            let info = backend.device_info()?;
            let headroom = pager_cfg.vram_headroom_mb * 1024 * 1024;
            info.free_vram_bytes.saturating_sub(headroom)
        };

        let all_bytes = total_experts * slab_bytes;
        let all_resident = vram_budget_bytes >= all_bytes;
        let (vram_cap, ring_cap) = if all_resident {
            (total_experts, 0usize)
        } else {
            let ring = pager_cfg.rescue_ring_slots.max(16);
            let ring_bytes = ring * slab_bytes;
            let avail_for_res = vram_budget_bytes.saturating_sub(ring_bytes);
            let cap = (avail_for_res / slab_bytes).min(total_experts).max(num_layers * 8);
            (cap, ring)
        };

        let pool_slots = vram_cap + ring_cap;
        let pool_bytes = pool_slots * slab_bytes;
        let expert_pool = backend.alloc_device(pool_bytes)?;
        let mut vram_bytes = pool_bytes;

        let mut slot_tables_gpu = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            slot_tables_gpu.push(backend.alloc_device(num_experts * 4)?);
            vram_bytes += num_experts * 4;
        }

        // Tier-1 RAM warm pool: allocate pinned 128-slab chunks (~216 MiB each) for zero-copy PCIe DMA,
        // falling back to pageable RAM only if the OS pinned-memory cap is reached.
        const RAM_CHUNK_SLOTS: usize = 128;
        let overflow = total_experts.saturating_sub(vram_cap);
        let ram_cap = if overflow == 0 || pager_cfg.ram_budget_mb == 0 {
            0
        } else {
            let max_by_budget = (pager_cfg.ram_budget_mb * 1024 * 1024) / slab_bytes;
            max_by_budget.min(overflow)
        };
        let mut ram_pinned_chunks: Vec<(PinnedBuf, usize)> = Vec::new();
        let mut ram_pinned_cap = 0usize;
        let mut rem_ram = ram_cap;
        while rem_ram > 0 {
            let take = rem_ram.min(RAM_CHUNK_SLOTS);
            match backend.alloc_pinned(take * slab_bytes) {
                Ok(pb) => {
                    ram_pinned_chunks.push((pb, take));
                    ram_pinned_cap += take;
                    rem_ram -= take;
                }
                Err(_) => break,
            }
        }
        let mut ram_pageable = vec![0u8; ram_cap.saturating_sub(ram_pinned_cap) * slab_bytes];
        let mut ram_slot_owner = vec![None; ram_cap];

        let dma_pinned_slots = 16usize.max(ring_cap.min(32));
        let dma_pinned = backend.alloc_pinned(dma_pinned_slots * slab_bytes)?;
        // 2x slots so `ensure_routed_in_vram` (off=0) and `clear_rescues` (off=num_experts*4) never race!
        let slot_update_pinned = backend.alloc_pinned(2 * num_experts * 4)?;
        let nvme_buf = AlignedBuffer::alloc(slab_bytes)?;

        let mut slot_tables_host = vec![vec![MISSING_SLOT; num_experts]; num_layers];
        let mut vram_slot_owner = vec![None; vram_cap];
        let mut tier_map = vec![vec![ExpertTier::NvmeCold; num_experts]; num_layers];
        let heat = vec![vec![0.0f32; num_experts]; num_layers];

        // Even initial placement across all 40 layers: first `per_layer` experts in VRAM, next `ram_per_layer` in RAM.
        let per_layer_vram = vram_cap / num_layers;
        let extra_vram = vram_cap % num_layers;
        let per_layer_ram = if num_layers > 0 { ram_cap / num_layers } else { 0 };
        let extra_ram = if num_layers > 0 { ram_cap % num_layers } else { 0 };

        let mut v_cursor = 0usize;
        let mut r_cursor = 0usize;

        eprintln!(
            "[qwen4-tide] Loading experts: Tier-0 VRAM = {}/{} ({:.1}%, {:.2} GiB{}) | Tier-1 RAM = {} ({:.2} GiB, {} pinned) | Tier-2 NVMe = {}",
            vram_cap,
            total_experts,
            100.0 * vram_cap as f64 / total_experts as f64,
            pool_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            if ring_cap > 0 { format!(" + {ring_cap} ring") } else { String::new() },
            ram_cap,
            (ram_cap * slab_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
            ram_pinned_cap,
            total_experts.saturating_sub(vram_cap + ram_cap),
        );

        // Stream in batches of `dma_pinned_slots` into VRAM using buffered sequential `std::fs::File`
        // (populates OS Standby RAM cache so repeat starts load in ~2-3s instead of re-reading slow USB/NVMe!).
        // On-demand Tier-2 rescues still use `db.reader` (`FILE_FLAG_NO_BUFFERING`) to keep 16 GB RAM PCs lean.
        use std::io::{Read as _, Seek as _, SeekFrom};
        let mut bulk_file = std::fs::File::open(stide_path)?;
        let mut toc_hdr = vec![0u8; 16 + total_experts * 16];
        bulk_file.read_exact(&mut toc_hdr)?;
        let slab_offset = |layer: usize, exp: usize| -> u64 {
            let idx = layer * num_experts + exp;
            let o = 16 + idx * 16;
            u64::from_le_bytes(toc_hdr[o..o + 8].try_into().unwrap())
        };
        let mut cur_file_pos = toc_hdr.len() as u64;

        let mut batch_slots: Vec<(usize, usize, usize)> = Vec::with_capacity(dma_pinned_slots);
        for layer in 0..num_layers {
            let n_v = per_layer_vram + usize::from(layer < extra_vram);
            let n_r = per_layer_ram + usize::from(layer < extra_ram);
            for exp in 0..num_experts {
                if exp < n_v && v_cursor < vram_cap {
                    let slot = v_cursor;
                    v_cursor += 1;
                    let off = slab_offset(layer, exp);
                    if cur_file_pos != off {
                        bulk_file.seek(SeekFrom::Start(off))?;
                        cur_file_pos = off;
                    }
                    let bi = batch_slots.len();
                    unsafe {
                        let dst = backend.pinned_as_mut_slice(dma_pinned)?;
                        bulk_file.read_exact(&mut dst[bi * slab_bytes..(bi + 1) * slab_bytes])?;
                    }
                    cur_file_pos += slab_bytes as u64;
                    batch_slots.push((layer, exp, slot));
                    slot_tables_host[layer][exp] = slot as u32;
                    vram_slot_owner[slot] = Some((layer, exp));
                    tier_map[layer][exp] = ExpertTier::VramResident(slot as u32);

                    if batch_slots.len() == dma_pinned_slots {
                        let first_slot = batch_slots[0].2;
                        let contiguous = batch_slots
                            .iter()
                            .enumerate()
                            .all(|(k, &(_, _, sl))| sl == first_slot + k);
                        if contiguous {
                            backend.memcpy_h2d_async(
                                expert_pool,
                                first_slot * slab_bytes,
                                dma_pinned,
                                0,
                                batch_slots.len() * slab_bytes,
                                copy_stream,
                            )?;
                        } else {
                            for (k, &(_l, _e, sl)) in batch_slots.iter().enumerate() {
                                backend.memcpy_h2d_async(
                                    expert_pool,
                                    sl * slab_bytes,
                                    dma_pinned,
                                    k * slab_bytes,
                                    slab_bytes,
                                    copy_stream,
                                )?;
                            }
                        }
                        backend.sync_stream(copy_stream)?;
                        batch_slots.clear();
                    }
                } else if exp < n_v + n_r && r_cursor < ram_cap {
                    let rslot = r_cursor;
                    r_cursor += 1;
                    let off = slab_offset(layer, exp);
                    if cur_file_pos != off {
                        bulk_file.seek(SeekFrom::Start(off))?;
                        cur_file_pos = off;
                    }
                    if rslot < ram_pinned_cap {
                        let ci = rslot / RAM_CHUNK_SLOTS;
                        let si = rslot % RAM_CHUNK_SLOTS;
                        unsafe {
                            let dst = backend.pinned_as_mut_slice(ram_pinned_chunks[ci].0)?;
                            bulk_file.read_exact(&mut dst[si * slab_bytes..(si + 1) * slab_bytes])?;
                        }
                    } else {
                        let pi = rslot - ram_pinned_cap;
                        bulk_file.read_exact(&mut ram_pageable[pi * slab_bytes..(pi + 1) * slab_bytes])?;
                    }
                    cur_file_pos += slab_bytes as u64;
                    ram_slot_owner[rslot] = Some((layer, exp));
                    tier_map[layer][exp] = ExpertTier::RamWarm(rslot);
                }
            }
        }
        if !batch_slots.is_empty() {
            for (k, &(_l, _e, sl)) in batch_slots.iter().enumerate() {
                backend.memcpy_h2d_async(
                    expert_pool,
                    sl * slab_bytes,
                    dma_pinned,
                    k * slab_bytes,
                    slab_bytes,
                    copy_stream,
                )?;
            }
            backend.sync_stream(copy_stream)?;
            batch_slots.clear();
        }

        // Upload all 40 slot tables to GPU.
        for layer in 0..num_layers {
            unsafe {
                let dst = backend.pinned_as_mut_slice(slot_update_pinned)?;
                let src = std::slice::from_raw_parts(
                    slot_tables_host[layer].as_ptr() as *const u8,
                    num_experts * 4,
                );
                dst[..num_experts * 4].copy_from_slice(src);
            }
            backend.memcpy_h2d_async(
                slot_tables_gpu[layer],
                0,
                slot_update_pinned,
                0,
                num_experts * 4,
                copy_stream,
            )?;
            backend.sync_stream(copy_stream)?;
        }

        let stats = Qwen4PagerStats {
            total_experts,
            vram_resident: v_cursor,
            ram_warm: r_cursor,
            nvme_cold: total_experts.saturating_sub(v_cursor + r_cursor),
            rescue_ring_slots: ring_cap,
            slab_bytes,
            ..Default::default()
        };
        eprintln!(
            "[qwen4-tide] Ready in {:.2}s (all_resident={})",
            t0.elapsed().as_secs_f64(),
            all_resident
        );

        drop(bulk_file);
        // Only open `FILE_FLAG_NO_BUFFERING` direct NVMe reader when Tier-2 NVMe rescues are needed
        // (avoids invalidating Windows Standby RAM cache when `all_resident = true`!).
        let db = if all_resident {
            None
        } else {
            Some(Qwen4ExpertDatabase::open(cfg, stide_path)?)
        };

        Ok(Self {
            backend,
            db,
            num_layers,
            num_experts,
            slab_bytes,
            expert_pool,
            vram_cap,
            ring_cap,
            slot_tables_gpu,
            slot_tables_host,
            vram_slot_owner,
            ram_pinned_chunks,
            ram_pinned_cap,
            ram_pageable,
            _ram_cap: ram_cap,
            ram_slot_owner,
            tier_map,
            heat,
            dma_pinned,
            dma_pinned_slots,
            slot_update_pinned,
            nvme_buf,
            all_resident,
            stats,
            vram_bytes,
            watch_routes: false,
            events: EventLog::default(),
            routes: RouteLog::default(),
            pending_route: Vec::new(),
        })
    }

    /// Starts collecting per-layer top-8 routing picks for a watched decode pass.
    #[inline]
    pub fn begin_watched_route(&mut self) {
        if self.watch_routes {
            self.pending_route.clear();
            self.pending_route.reserve(self.num_layers * 8);
        }
    }

    /// Appends one layer's row-0 top-8 routing picks `[id0..id7, w0..w7]` when watched.
    #[inline]
    pub fn record_layer_route(&mut self, layer: usize, r_host: &[u32; 16]) {
        if !self.watch_routes {
            return;
        }
        for k in 0..8usize {
            let id = r_host[k] as usize;
            let wt = f32::from_bits(r_host[8 + k]);
            if id < self.num_experts {
                self.heat[layer][id] += wt;
                self.pending_route.push((id as u16, wt, false));
            } else {
                self.pending_route.push((0, 0.0, false));
            }
        }
    }

    /// Commits the collected 40x8 picks to `RouteLog` after a watched decode pass.
    #[inline]
    pub fn commit_watched_route(&mut self, lane: usize, pos: usize, token: u32) {
        if self.watch_routes && !self.pending_route.is_empty() {
            let picks = std::mem::take(&mut self.pending_route);
            self.routes.push(lane, pos, token, 8, picks);
        }
    }

    #[inline]
    pub fn layer_slot_table(&self, layer: usize) -> DeviceBuf {
        self.slot_tables_gpu[layer]
    }

    /// Writes `slab_bytes` into Tier-1 RAM slot `rslot` (pinned chunk or pageable fallback).
    fn write_ram_slot(&mut self, rslot: usize, src: &[u8]) -> Result<()> {
        const RAM_CHUNK_SLOTS: usize = 128;
        if rslot < self.ram_pinned_cap {
            let ci = rslot / RAM_CHUNK_SLOTS;
            let si = rslot % RAM_CHUNK_SLOTS;
            unsafe {
                let dst = self.backend.pinned_as_mut_slice(self.ram_pinned_chunks[ci].0)?;
                dst[si * self.slab_bytes..(si + 1) * self.slab_bytes]
                    .copy_from_slice(&src[..self.slab_bytes]);
            }
        } else {
            let pi = rslot - self.ram_pinned_cap;
            self.ram_pageable[pi * self.slab_bytes..(pi + 1) * self.slab_bytes]
                .copy_from_slice(&src[..self.slab_bytes]);
        }
        Ok(())
    }

    /// Queues an async H2D DMA of Tier-1 RAM slot `rslot` -> `expert_pool[dst_vram_off]`.
    /// When `rslot` is in pinned memory (default), this is a **zero-copy direct PCIe DMA** with
    /// zero CPU memcpy and zero `dma_pinned` staging contention!
    fn dma_ram_slot_to_vram(
        &self,
        rslot: usize,
        dst_vram_off: usize,
        dma_used: &mut usize,
        stream: Stream,
    ) -> Result<()> {
        const RAM_CHUNK_SLOTS: usize = 128;
        if rslot < self.ram_pinned_cap {
            let ci = rslot / RAM_CHUNK_SLOTS;
            let si = rslot % RAM_CHUNK_SLOTS;
            self.backend.memcpy_h2d_async(
                self.expert_pool,
                dst_vram_off,
                self.ram_pinned_chunks[ci].0,
                si * self.slab_bytes,
                self.slab_bytes,
                stream,
            )
        } else {
            let p_idx = *dma_used % self.dma_pinned_slots;
            if *dma_used > 0 && p_idx == 0 {
                self.backend.sync_stream(stream)?;
            }
            *dma_used += 1;
            let pi = rslot - self.ram_pinned_cap;
            let src = &self.ram_pageable[pi * self.slab_bytes..(pi + 1) * self.slab_bytes];
            unsafe {
                let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                dst[p_idx * self.slab_bytes..(p_idx + 1) * self.slab_bytes].copy_from_slice(src);
            }
            self.backend.memcpy_h2d_async(
                self.expert_pool,
                dst_vram_off,
                self.dma_pinned,
                p_idx * self.slab_bytes,
                self.slab_bytes,
                stream,
            )
        }
    }

    /// Tries to stage every unique missed expert across `rows` rows (`r_host[r*16..r*16+8]`) into
    /// the Tier-0b Rescue Ring in a single pass. Returns `Ok(Some(temp_mapped))` if all misses fit
    /// in `ring_cap` (fast single-launch GPU MoE path!), or `Ok(None)` without mutating state if
    /// misses overflow `ring_cap` (caller falls back to `run_prefill_moe_grouped`).
    pub fn try_ensure_routed_in_vram(
        &mut self,
        layer: usize,
        route_host: &[u32],
        rows: usize,
        stream: Stream,
    ) -> Result<Option<Vec<usize>>> {
        if self.all_resident {
            self.stats.vram_hits += (rows * 8) as u64;
            return Ok(Some(Vec::new()));
        }

        let mut misses: Vec<usize> = Vec::new();
        let mut hit_count = 0u64;
        for r in 0..rows {
            for k in 0..8usize {
                let e = route_host[r * 16 + k] as usize;
                if e >= self.num_experts {
                    continue;
                }
                if self.slot_tables_host[layer][e] != MISSING_SLOT {
                    hit_count += 1;
                } else if !misses.contains(&e) {
                    misses.push(e);
                }
            }
        }
        if misses.len() > self.ring_cap {
            return Ok(None);
        }
        // Record heat + hits now that we've committed to this fast path.
        for r in 0..rows {
            for k in 0..8usize {
                let e = route_host[r * 16 + k] as usize;
                if e < self.num_experts {
                    self.heat[layer][e] += 1.0;
                }
            }
        }
        self.stats.vram_hits += hit_count;
        if misses.is_empty() {
            return Ok(Some(Vec::new()));
        }

        let mut temp_mapped = Vec::with_capacity(misses.len());
        let mut dma_used = 0usize;
        for (k, &e) in misses.iter().enumerate() {
            let ring_slot = (self.vram_cap + k) as u32;
            let dst_off = (ring_slot as usize) * self.slab_bytes;
            match self.tier_map[layer][e] {
                ExpertTier::RamWarm(rslot) => {
                    self.stats.ram_rescues += 1;
                    self.dma_ram_slot_to_vram(rslot, dst_off, &mut dma_used, stream)?;
                }
                ExpertTier::NvmeCold => {
                    self.stats.nvme_rescues += 1;
                    let p_idx = dma_used % self.dma_pinned_slots;
                    if dma_used > 0 && p_idx == 0 {
                        self.backend.sync_stream(stream)?;
                    }
                    dma_used += 1;
                    self.db.as_ref().expect("nvme db").read_slab(layer, e, &mut self.nvme_buf)?;
                    unsafe {
                        let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                        dst[p_idx * self.slab_bytes..(p_idx + 1) * self.slab_bytes]
                            .copy_from_slice(&self.nvme_buf.as_slice()[..self.slab_bytes]);
                    }
                    self.backend.memcpy_h2d_async(
                        self.expert_pool,
                        dst_off,
                        self.dma_pinned,
                        p_idx * self.slab_bytes,
                        self.slab_bytes,
                        stream,
                    )?;
                }
                ExpertTier::VramResident(_) => continue,
            }
            self.slot_tables_host[layer][e] = ring_slot;
            self.events.push(layer, e, EV_RESCUE, 0.0, None);
            temp_mapped.push(e);
        }

        // Upload updated slot table from slot 0 (`off = 0`) of `slot_update_pinned`.
        let st_bytes = self.num_experts * 4;
        unsafe {
            let dst = self.backend.pinned_as_mut_slice(self.slot_update_pinned)?;
            let src = std::slice::from_raw_parts(
                self.slot_tables_host[layer].as_ptr() as *const u8,
                st_bytes,
            );
            dst[..st_bytes].copy_from_slice(src);
        }
        self.backend.memcpy_h2d_async(
            self.slot_tables_gpu[layer],
            0,
            self.slot_update_pinned,
            0,
            st_bytes,
            stream,
        )?;
        Ok(Some(temp_mapped))
    }

    /// Records routing heat and ensures every unique routed expert in `expert_ids` is mapped in
    /// `slot_tables_gpu[layer]` (using the Tier-0b Rescue Ring for any miss on 16 GB cards!).
    /// Returns a list of temporary rescue-ring mappings `(expert_id)` that `clear_rescues` unmaps
    /// right after the MoE kernel finishes (so `slot_tables_host` stays exact!).
    pub fn ensure_routed_in_vram(
        &mut self,
        layer: usize,
        expert_ids: &[u32],
        stream: Stream,
    ) -> Result<Vec<usize>> {
        if self.all_resident {
            self.stats.vram_hits += expert_ids.len() as u64;
            return Ok(Vec::new());
        }

        let mut misses: Vec<usize> = Vec::new();
        for &eid in expert_ids {
            let e = eid as usize;
            if e >= self.num_experts {
                continue;
            }
            self.heat[layer][e] += 1.0;
            if self.slot_tables_host[layer][e] != MISSING_SLOT {
                self.stats.vram_hits += 1;
            } else if !misses.contains(&e) {
                misses.push(e);
            }
        }
        if misses.is_empty() {
            return Ok(Vec::new());
        }
        if misses.len() > self.ring_cap {
            return Err(SmallTideError::Backend {
                backend: "qwen4-tide",
                message: format!(
                    "layer {layer} has {} unique misses > rescue_ring_slots={}",
                    misses.len(),
                    self.ring_cap
                ),
            });
        }

        // Stage each missed expert from Tier-1 RAM (zero-copy pinned DMA!) or Tier-2 NVMe into rescue ring `[vram_cap + k]`.
        let mut temp_mapped = Vec::with_capacity(misses.len());
        let mut dma_used = 0usize;
        for (k, &e) in misses.iter().enumerate() {
            let ring_slot = (self.vram_cap + k) as u32;
            let dst_off = (ring_slot as usize) * self.slab_bytes;
            match self.tier_map[layer][e] {
                ExpertTier::RamWarm(rslot) => {
                    self.stats.ram_rescues += 1;
                    self.dma_ram_slot_to_vram(rslot, dst_off, &mut dma_used, stream)?;
                }
                ExpertTier::NvmeCold => {
                    self.stats.nvme_rescues += 1;
                    let p_idx = dma_used % self.dma_pinned_slots;
                    if dma_used > 0 && p_idx == 0 {
                        self.backend.sync_stream(stream)?;
                    }
                    dma_used += 1;
                    self.db.as_ref().expect("nvme db").read_slab(layer, e, &mut self.nvme_buf)?;
                    unsafe {
                        let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                        dst[p_idx * self.slab_bytes..(p_idx + 1) * self.slab_bytes]
                            .copy_from_slice(&self.nvme_buf.as_slice()[..self.slab_bytes]);
                    }
                    self.backend.memcpy_h2d_async(
                        self.expert_pool,
                        dst_off,
                        self.dma_pinned,
                        p_idx * self.slab_bytes,
                        self.slab_bytes,
                        stream,
                    )?;
                }
                ExpertTier::VramResident(_) => continue,
            }
            self.slot_tables_host[layer][e] = ring_slot;
            self.events.push(layer, e, EV_RESCUE, 0.0, None);
            temp_mapped.push(e);
        }

        // Upload updated slot table from slot 0 (`off = 0`) of `slot_update_pinned`.
        let st_bytes = self.num_experts * 4;
        unsafe {
            let dst = self.backend.pinned_as_mut_slice(self.slot_update_pinned)?;
            let src = std::slice::from_raw_parts(
                self.slot_tables_host[layer].as_ptr() as *const u8,
                st_bytes,
            );
            dst[..st_bytes].copy_from_slice(src);
        }
        self.backend.memcpy_h2d_async(
            self.slot_tables_gpu[layer],
            0,
            self.slot_update_pinned,
            0,
            st_bytes,
            stream,
        )?;
        Ok(temp_mapped)
    }

    /// Restores temporary rescue-ring entries back to `MISSING_SLOT` after the layer's MoE completes.
    /// Uses slot 1 (`off = num_experts * 4`) of `slot_update_pinned` so it NEVER overwrites the
    /// in-flight H2D copy queued by `ensure_routed_in_vram`!
    pub fn clear_rescues(&mut self, layer: usize, temp_mapped: &[usize], stream: Stream) -> Result<()> {
        if temp_mapped.is_empty() {
            return Ok(());
        }
        for &e in temp_mapped {
            self.slot_tables_host[layer][e] = MISSING_SLOT;
        }
        let st_bytes = self.num_experts * 4;
        unsafe {
            let dst = self.backend.pinned_as_mut_slice(self.slot_update_pinned)?;
            let src = std::slice::from_raw_parts(
                self.slot_tables_host[layer].as_ptr() as *const u8,
                st_bytes,
            );
            dst[st_bytes..2 * st_bytes].copy_from_slice(src);
        }
        self.backend.memcpy_h2d_async(
            self.slot_tables_gpu[layer],
            0,
            self.slot_update_pinned,
            st_bytes,
            st_bytes,
            stream,
        )
    }

    /// Builds a grouped `(work, pairs)` descriptor on host for chunked prefill (`rows > 16`),
    /// staging chunks of experts through the Rescue Ring if needed so prefill works even on 16 GB cards!
    /// Calls `dispatch_fn(n_work, desc_gpu, pairs_off)` for each batch (usually just 1 batch!).
    pub fn run_prefill_moe_grouped<F>(
        &mut self,
        layer: usize,
        route_host: &[u32], // [rows * 16]
        rows: usize,
        desc_gpu: DeviceBuf,
        desc_pinned: PinnedBuf,
        stream: Stream,
        mut dispatch_fn: F,
    ) -> Result<()>
    where
        F: FnMut(usize, usize) -> Result<()>,
    {
        // Group all (row, k) pairs by expert id.
        let mut by_exp: HashMap<usize, Vec<u32>> = HashMap::new();
        for r in 0..rows {
            for k in 0..8usize {
                let e = route_host[r * 16 + k] as usize;
                if e < self.num_experts {
                    self.heat[layer][e] += 1.0;
                    by_exp.entry(e).or_default().push((r * 8 + k) as u32);
                }
            }
        }

        // Partition into resident experts (run in pass 0) and missed experts (batched through rescue ring).
        let mut resident: Vec<(u32, Vec<u32>)> = Vec::new();
        let mut missed: Vec<(usize, Vec<u32>)> = Vec::new();
        for (e, pairs) in by_exp {
            let sl = self.slot_tables_host[layer][e];
            if sl != MISSING_SLOT {
                self.stats.vram_hits += pairs.len() as u64;
                resident.push((sl, pairs));
            } else {
                missed.push((e, pairs));
            }
        }

        let item_pairs = self
            .backend
            .moe_grouped_item_pairs(DType::NVFP4)
            .unwrap_or(64);
        let pairs_off = 16384usize;

        let launch_batch = |backend: &B, items: &[(u32, &[u32])], dispatch: &mut F| -> Result<()> {
            if items.is_empty() {
                return Ok(());
            }
            let mut work: Vec<u32> = Vec::new();
            let mut flat_pairs: Vec<u32> = Vec::new();
            for &(slot, plist) in items {
                let mut idx = 0usize;
                while idx < plist.len() {
                    let take = (plist.len() - idx).min(item_pairs);
                    work.push(slot);
                    work.push(flat_pairs.len() as u32);
                    work.push(take as u32);
                    work.push(0);
                    flat_pairs.extend_from_slice(&plist[idx..idx + take]);
                    idx += take;
                }
            }
            let n_work = work.len() / 4;
            let w_bytes = work.len() * 4;
            let p_bytes = flat_pairs.len() * 4;
            if w_bytes > pairs_off || pairs_off + p_bytes > desc_gpu.size_bytes {
                return Err(SmallTideError::Backend {
                    backend: "qwen4-tide",
                    message: format!(
                        "prefill moe_desc too small: w={w_bytes} p={p_bytes} cap={}",
                        desc_gpu.size_bytes
                    ),
                });
            }
            unsafe {
                let dst = backend.pinned_as_mut_slice(desc_pinned)?;
                dst[..w_bytes].copy_from_slice(std::slice::from_raw_parts(
                    work.as_ptr() as *const u8,
                    w_bytes,
                ));
                dst[pairs_off..pairs_off + p_bytes].copy_from_slice(std::slice::from_raw_parts(
                    flat_pairs.as_ptr() as *const u8,
                    p_bytes,
                ));
            }
            backend.memcpy_h2d_async(desc_gpu, 0, desc_pinned, 0, pairs_off + p_bytes, stream)?;
            dispatch(n_work, pairs_off)
        };

        // Pass 0: all Tier-0a resident experts in one grouped launch!
        if !resident.is_empty() {
            let refs: Vec<(u32, &[u32])> = resident.iter().map(|(s, v)| (*s, v.as_slice())).collect();
            launch_batch(&self.backend, &refs, &mut dispatch_fn)?;
        }

        // Subsequent passes: stage missed experts in chunks of `ring_cap` into Rescue Ring!
        if !missed.is_empty() {
            let chunk_cap = self.ring_cap.max(1);
            let mut pos = 0usize;
            while pos < missed.len() {
                // Only wait for previous ring batch before reusing ring slots (`pos == 0` overlaps with Pass 0!).
                if pos > 0 {
                    self.backend.sync_stream(stream)?;
                }
                let end = (pos + chunk_cap).min(missed.len());
                let mut batch_refs: Vec<(u32, &[u32])> = Vec::with_capacity(end - pos);
                let mut dma_used = 0usize;
                for (k, (e, plist)) in missed[pos..end].iter().enumerate() {
                    let ring_slot = (self.vram_cap + k) as u32;
                    let dst_off = (ring_slot as usize) * self.slab_bytes;
                    match self.tier_map[layer][*e] {
                        ExpertTier::RamWarm(rslot) => {
                            self.stats.ram_rescues += plist.len() as u64;
                            self.dma_ram_slot_to_vram(rslot, dst_off, &mut dma_used, stream)?;
                        }
                        ExpertTier::NvmeCold => {
                            self.stats.nvme_rescues += plist.len() as u64;
                            let p_idx = dma_used % self.dma_pinned_slots;
                            if dma_used > 0 && p_idx == 0 {
                                self.backend.sync_stream(stream)?;
                            }
                            dma_used += 1;
                            self.db.as_ref().expect("nvme db").read_slab(layer, *e, &mut self.nvme_buf)?;
                            unsafe {
                                let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                                dst[p_idx * self.slab_bytes..(p_idx + 1) * self.slab_bytes]
                                    .copy_from_slice(&self.nvme_buf.as_slice()[..self.slab_bytes]);
                            }
                            self.backend.memcpy_h2d_async(
                                self.expert_pool,
                                dst_off,
                                self.dma_pinned,
                                p_idx * self.slab_bytes,
                                self.slab_bytes,
                                stream,
                            )?;
                        }
                        ExpertTier::VramResident(_) => {}
                    }
                    batch_refs.push((ring_slot, plist.as_slice()));
                }
                if pos == 0 && !resident.is_empty() {
                    // Wait for Pass 0 to finish reading `desc_gpu` before Pass 1 reuses `desc_pinned`/`desc_gpu`
                    // (all Pass 1 RAM/NVMe staging + H2D expert transfers already overlapped with Pass 0!).
                    self.backend.sync_stream(stream)?;
                }
                launch_batch(&self.backend, &batch_refs, &mut dispatch_fn)?;
                pos = end;
            }
        }
        Ok(())
    }

    /// TideLM Adaptive Bulk Load: promotes hot non-resident experts into Tier-0a VRAM by evicting
    /// the coldest resident experts (moving evicted experts into Tier-1 RAM when available), then
    /// decays heat by `decay` (e.g. `0.85`).
    pub fn adaptive_bulk_rebalance(
        &mut self,
        max_swaps: usize,
        min_heat_ratio: f32,
        decay: f32,
        stream: Stream,
    ) -> Result<Qwen4BulkRebalanceReport> {
        let mut rep = Qwen4BulkRebalanceReport::default();
        if self.all_resident || max_swaps == 0 {
            return Ok(rep);
        }
        let t0 = Instant::now();

        // Collect coldest resident slots and hottest non-resident experts globally.
        let mut res_list: Vec<(f32, usize, usize, usize)> = Vec::with_capacity(self.vram_cap);
        for (slot, owner) in self.vram_slot_owner.iter().enumerate() {
            if let Some((l, e)) = *owner {
                res_list.push((self.heat[l][e], slot, l, e));
            }
        }
        let mut cold_list: Vec<(f32, usize, usize)> = Vec::new();
        for l in 0..self.num_layers {
            for e in 0..self.num_experts {
                if !matches!(self.tier_map[l][e], ExpertTier::VramResident(_))
                    && self.heat[l][e] > 0.0
                {
                    cold_list.push((self.heat[l][e], l, e));
                }
            }
        }
        if res_list.is_empty() || cold_list.is_empty() {
            return Ok(rep);
        }

        res_list.sort_by(|a, b| a.0.total_cmp(&b.0)); // coldest first
        cold_list.sort_by(|a, b| b.0.total_cmp(&a.0)); // hottest first

        let mut dirty_layers = vec![false; self.num_layers];
        let limit = max_swaps.min(res_list.len()).min(cold_list.len());

        for i in 0..limit {
            let (ev_heat, vslot, ev_l, ev_e) = res_list[i];
            let (in_heat, in_l, in_e) = cold_list[i];
            if in_heat <= ev_heat * min_heat_ratio + 1.0 {
                break;
            }

            match self.tier_map[in_l][in_e] {
                ExpertTier::RamWarm(rslot) => {
                    rep.from_ram += 1;
                    // Copy evicted expert straight from VRAM -> `dma_pinned[0]` (0 NVMe IO!),
                    // DMA incoming expert directly from `rslot` -> VRAM `vslot`, then save evicted -> `rslot`.
                    unsafe {
                        let ev_dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                        self.backend.memcpy_d2h_sync(
                            &mut ev_dst[..self.slab_bytes],
                            self.expert_pool,
                            vslot * self.slab_bytes,
                            stream,
                        )?;
                    }
                    let mut dma_used = 1usize; // slot 0 holds evicted slab
                    self.dma_ram_slot_to_vram(rslot, vslot * self.slab_bytes, &mut dma_used, stream)?;
                    self.backend.sync_stream(stream)?;
                    let ev_copy = unsafe {
                        let ev_src = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                        ev_src[..self.slab_bytes].to_vec()
                    };
                    self.write_ram_slot(rslot, &ev_copy)?;
                    self.ram_slot_owner[rslot] = Some((ev_l, ev_e));
                    self.tier_map[ev_l][ev_e] = ExpertTier::RamWarm(rslot);
                }
                ExpertTier::NvmeCold => {
                    rep.from_nvme += 1;
                    self.db.as_ref().expect("nvme db").read_slab(in_l, in_e, &mut self.nvme_buf)?;
                    unsafe {
                        let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                        dst[..self.slab_bytes]
                            .copy_from_slice(&self.nvme_buf.as_slice()[..self.slab_bytes]);
                    }
                    self.backend.memcpy_h2d_async(
                        self.expert_pool,
                        vslot * self.slab_bytes,
                        self.dma_pinned,
                        0,
                        self.slab_bytes,
                        stream,
                    )?;
                    self.backend.sync_stream(stream)?;
                    self.tier_map[ev_l][ev_e] = ExpertTier::NvmeCold;
                }
                ExpertTier::VramResident(_) => continue,
            }

            self.slot_tables_host[ev_l][ev_e] = MISSING_SLOT;
            self.slot_tables_host[in_l][in_e] = vslot as u32;
            self.vram_slot_owner[vslot] = Some((in_l, in_e));
            self.tier_map[in_l][in_e] = ExpertTier::VramResident(vslot as u32);
            self.events.push(in_l, in_e, EV_ADAPT, 0.0, Some((ev_l, ev_e)));
            dirty_layers[ev_l] = true;
            dirty_layers[in_l] = true;
            rep.promoted += 1;
        }

        // Upload modified slot tables.
        for (l, &dirty) in dirty_layers.iter().enumerate() {
            if dirty {
                unsafe {
                    let dst = self.backend.pinned_as_mut_slice(self.slot_update_pinned)?;
                    let src = std::slice::from_raw_parts(
                        self.slot_tables_host[l].as_ptr() as *const u8,
                        self.num_experts * 4,
                    );
                    dst[..self.num_experts * 4].copy_from_slice(src);
                }
                self.backend.memcpy_h2d_async(
                    self.slot_tables_gpu[l],
                    0,
                    self.slot_update_pinned,
                    0,
                    self.num_experts * 4,
                    stream,
                )?;
                self.backend.sync_stream(stream)?;
            }
        }

        // Decay heat for next window.
        if decay < 1.0 {
            for row in &mut self.heat {
                for h in row.iter_mut() {
                    *h *= decay;
                }
            }
        }
        self.stats.bulk_promotions += rep.promoted as u64;
        rep.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(rep)
    }

    /// Captures a host-only `ExpertMap` snapshot for `GET /v1/expert-map`.
    pub fn snapshot_expert_map(
        &self,
        busy: bool,
        since: u64,
        events_since: u64,
        extra_counters: Vec<(&'static str, f64)>,
    ) -> ExpertMap {
        let n_layers = self.num_layers;
        let n_exp = self.num_experts;
        let mut state = Vec::with_capacity(n_layers * n_exp);
        let mut demand = Vec::with_capacity(n_layers * n_exp);
        for l in 0..n_layers {
            for e in 0..n_exp {
                let s = match self.tier_map[l][e] {
                    ExpertTier::VramResident(_) => RESIDENT,
                    ExpertTier::RamWarm(_) => HOT,
                    ExpertTier::NvmeCold => ABSENT,
                };
                state.push(s);
                demand.push(self.heat[l][e] as f64);
            }
        }
        let tot = self.stats.vram_hits + self.stats.ram_rescues + self.stats.nvme_rescues;
        let hit_pct = if tot > 0 {
            100.0 * self.stats.vram_hits as f64 / tot as f64
        } else {
            100.0
        };
        let mut counters = vec![
            ("vram_hit_pct", (hit_pct * 10.0).round() / 10.0),
            ("vram_hits", self.stats.vram_hits as f64),
            ("ram_rescues", self.stats.ram_rescues as f64),
            ("nvme_rescues", self.stats.nvme_rescues as f64),
            ("promotions", self.stats.bulk_promotions as f64),
        ];
        counters.extend(extra_counters);

        let events = self
            .events
            .recent(60.0, 256)
            .into_iter()
            .filter(|e| e.seq > events_since)
            .collect();
        let routes = self
            .routes
            .recent(30.0, 64)
            .into_iter()
            .filter(|r| r.seq > since)
            .collect();

        ExpertMap {
            layers: (0..n_layers).collect(),
            physical: Vec::new(),
            experts: n_exp,
            state,
            demand: Some(demand),
            slots: self.vram_cap,
            spare: self.ring_cap,
            world: 1,
            busy,
            counters,
            events,
            routes,
            rescue: None,
        }
    }
}

impl<B: ComputeBackend> Drop for Qwen4TidePager<B> {
    fn drop(&mut self) {
        let _ = self.backend.free_device(self.expert_pool);
        for &b in &self.slot_tables_gpu {
            let _ = self.backend.free_device(b);
        }
        for &(pb, _) in &self.ram_pinned_chunks {
            let _ = self.backend.free_pinned(pb);
        }
        let _ = self.backend.free_pinned(self.dma_pinned);
        let _ = self.backend.free_pinned(self.slot_update_pinned);
    }
}

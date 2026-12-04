//! Unified Paged Latent KV + KPool-4 Indexer pool for GLM-5.3-Flash.
//!
//! All 11 DSA/MLA attention layers and all concurrent sequence lanes (`SMALLTIDE_LANES`) share ONE
//! physical pool of single-layer pages (`GLM5_KV_PAGE_POS = 256` tokens = `64` KPool-4 pools per
//! page):
//! - `kv_cache`:      `[n_pages * 256, 512]` u8 (FP8) or u16 (FP16) (`128 KiB / page` FP8)
//! - `kv_scales`:     `[n_pages * 256]` f32 (FP8 only, `1 KiB / page`)
//! - `pool_keys_f16`: `[n_pages * 64, 128]` u16 (`16 KiB / page`)
//!
//! Total per single-layer FP8 page = `145 KiB` (`~1.56 MiB` per 256 tokens across all 11 DSA
//! layers, `~1.95 GiB` for 327,680 total tokens shared across all lanes!).
//!
//! Idle lanes hold 0 physical pages (0 bytes of KV VRAM). When free pages run low, the pool
//! reclaims all pages from the unpinned idle lane holding the most pages and records it in `lost`
//! so the server invalidates that lane's cached prefix metadata.

use crate::config::Glm5Config;
use crate::state::Glm5KvFormat;
use smalltide_backend_cuda::CudaBackend;
use smalltide_core::{ComputeBackend, DeviceBuf, PinnedBuf, Result, SmallTideError, Stream};

/// Logical token positions covered by one single-layer physical page (must match `GLM5_KV_PAGE_SHIFT = 8`).
pub const GLM5_KV_PAGE_POS: usize = 256;
/// KPool-4 entries per page (`256 / 4 = 64`, must match `GLM5_KV_POOL_SHIFT = 6`).
pub const GLM5_KV_POOLS_PER_PAGE: usize = GLM5_KV_PAGE_POS / 4;
const STAGING_RING: usize = 4;

/// Host-RAM snapshot of a single lane's DSA/MLA latent KV + KPool-4 keys up to `pos` tokens
/// (used by the server's parked-conversation prefix cache).
#[derive(Clone)]
pub struct Glm5KvSnapshot {
    pub pos: usize,
    pub kv_format: Glm5KvFormat,
    /// Per DSA layer: `pos * 512 * (1 or 2)` bytes of contiguous logical KV.
    pub kv_bytes: Vec<Vec<u8>>,
    /// Per DSA layer: `pos * 4` bytes of FP32 scales (empty when FP16).
    pub scale_bytes: Vec<Vec<u8>>,
    /// Per DSA layer: `(pos / 4) * 128 * 2` bytes of FP16 KPool-4 keys.
    pub pool_bytes: Vec<Vec<u8>>,
}

impl Glm5KvSnapshot {
    pub fn host_bytes(&self) -> usize {
        self.kv_bytes.iter().map(Vec::len).sum::<usize>()
            + self.scale_bytes.iter().map(Vec::len).sum::<usize>()
            + self.pool_bytes.iter().map(Vec::len).sum::<usize>()
    }

    pub fn same_bytes(&self, other: &Self) -> bool {
        self.pos == other.pos
            && self.kv_format == other.kv_format
            && self.kv_bytes == other.kv_bytes
            && self.scale_bytes == other.scale_bytes
            && self.pool_bytes == other.pool_bytes
    }
}

struct LanePageState {
    /// `[n_dsa_layers][mapped_logical_pages]` -> physical page ID.
    slots: Vec<Vec<u32>>,
    /// Device page table `[n_dsa_layers, max_pages_per_lane]` u32.
    table_dev: DeviceBuf,
    /// Per-layer slices into `table_dev`.
    layer_tables: Vec<DeviceBuf>,
    /// 4-deep pinned staging ring for zero-sync async page-table uploads.
    staging: [PinnedBuf; STAGING_RING],
    stage_idx: usize,
    dirty: bool,
}

impl LanePageState {
    fn total_pages(&self) -> usize {
        self.slots.iter().map(Vec::len).sum()
    }

    fn next_staging(&mut self) -> PinnedBuf {
        let p = self.staging[self.stage_idx];
        self.stage_idx = (self.stage_idx + 1) % STAGING_RING;
        p
    }
}

/// Unified physical KV + KPool-4 page pool shared by all 11 DSA layers and all concurrent lanes.
pub struct Glm5KvPool {
    pub kv_format: Glm5KvFormat,
    pub n_dsa_layers: usize,
    pub kv_lora_rank: usize,
    pub index_head_dim: usize,
    pub max_ctx: usize,
    pub max_pages_per_lane: usize,
    pub n_pages: usize,
    pub kv_cache: DeviceBuf,
    pub kv_scales: Option<DeviceBuf>,
    pub pool_keys_f16: DeviceBuf,
    pub vram_bytes: usize,
    free: Vec<u32>,
    lanes: Vec<LanePageState>,
    pub pinned: Vec<bool>,
    lost: Vec<bool>,
}

impl Glm5KvPool {
    /// Allocates one unified physical pool of `total_kv_tokens` tokens across all DSA layers,
    /// shared dynamically among `n_lanes` lanes (each capable of growing up to `max_ctx`).
    pub fn alloc(
        b: &CudaBackend,
        cfg: &Glm5Config,
        n_lanes: usize,
        max_ctx: usize,
        total_kv_tokens: usize,
        kv_format: Glm5KvFormat,
        stream: Stream,
    ) -> Result<Self> {
        let n_lanes = n_lanes.max(1);
        let n_dsa_layers = (0..cfg.num_hidden_layers).filter(|&l| cfg.is_dsa_layer(l)).count();
        let max_pages_per_lane = max_ctx.div_ceil(GLM5_KV_PAGE_POS).max(1);
        // Ensure the pool always holds at least one full `max_ctx` sequence (or `total_kv_tokens`).
        let pool_tokens = total_kv_tokens.max(max_ctx);
        let n_pages = pool_tokens.div_ceil(GLM5_KV_PAGE_POS) * n_dsa_layers;

        let kv_elem_bytes = match kv_format {
            Glm5KvFormat::Fp8 => 1usize,
            Glm5KvFormat::Fp16 => 2usize,
        };
        let total_phys_toks = n_pages * GLM5_KV_PAGE_POS;
        let total_phys_pools = n_pages * GLM5_KV_POOLS_PER_PAGE;

        let kv_bytes = total_phys_toks * cfg.kv_lora_rank * kv_elem_bytes;
        let sc_bytes = if kv_format == Glm5KvFormat::Fp8 {
            total_phys_toks * 4
        } else {
            0
        };
        let pk_bytes = total_phys_pools * cfg.index_head_dim * 2;

        let kv_cache = b.alloc_device(kv_bytes)?;
        let kv_scales = if sc_bytes > 0 {
            Some(b.alloc_device(sc_bytes)?)
        } else {
            None
        };
        let pool_keys_f16 = b.alloc_device(pk_bytes)?;

        let table_bytes = n_dsa_layers * max_pages_per_lane * 4;
        let mut lanes = Vec::with_capacity(n_lanes);
        let mut tables_vram = 0usize;
        for _ in 0..n_lanes {
            let table_dev = b.alloc_device(table_bytes)?;
            tables_vram += table_bytes;
            let mut layer_tables = Vec::with_capacity(n_dsa_layers);
            for di in 0..n_dsa_layers {
                layer_tables.push(table_dev.slice(di * max_pages_per_lane * 4, max_pages_per_lane * 4));
            }
            let staging = [
                b.alloc_pinned(table_bytes)?,
                b.alloc_pinned(table_bytes)?,
                b.alloc_pinned(table_bytes)?,
                b.alloc_pinned(table_bytes)?,
            ];
            lanes.push(LanePageState {
                slots: vec![Vec::new(); n_dsa_layers],
                table_dev,
                layer_tables,
                staging,
                stage_idx: 0,
                dirty: false,
            });
        }
        b.sync_stream(stream)?;

        // Lowest-ID free stack (pop from end -> store reversed so low page IDs are handed out first).
        let free: Vec<u32> = (0..n_pages as u32).rev().collect();
        let vram_bytes = kv_bytes + sc_bytes + pk_bytes + tables_vram;

        Ok(Self {
            kv_format,
            n_dsa_layers,
            kv_lora_rank: cfg.kv_lora_rank,
            index_head_dim: cfg.index_head_dim,
            max_ctx,
            max_pages_per_lane,
            n_pages,
            kv_cache,
            kv_scales,
            pool_keys_f16,
            vram_bytes,
            free,
            lanes,
            pinned: vec![false; n_lanes],
            lost: vec![false; n_lanes],
        })
    }

    pub fn num_lanes(&self) -> usize {
        self.lanes.len()
    }

    pub fn free_pages(&self) -> usize {
        self.free.len()
    }

    pub fn total_token_capacity(&self) -> usize {
        (self.n_pages / self.n_dsa_layers.max(1)) * GLM5_KV_PAGE_POS
    }

    pub fn lane_mapped_tokens(&self, lane: usize) -> usize {
        self.lanes[lane]
            .slots
            .first()
            .map_or(0, |v| v.len() * GLM5_KV_PAGE_POS)
    }

    pub fn set_lane_pinned(&mut self, lane: usize, p: bool) {
        if lane < self.pinned.len() {
            self.pinned[lane] = p;
        }
    }

    pub fn take_lost_lanes(&mut self) -> Vec<usize> {
        let mut out = Vec::new();
        for (i, flag) in self.lost.iter_mut().enumerate() {
            if *flag {
                *flag = false;
                out.push(i);
            }
        }
        out
    }

    /// Returns the `[max_pages_per_lane]` u32 device page-table slice for `(lane, dsa_layer_idx)`.
    #[inline]
    pub fn lane_layer_table(&self, lane: usize, dsa_idx: usize) -> DeviceBuf {
        self.lanes[lane].layer_tables[dsa_idx]
    }

    /// Frees pages `>= pos_keep.div_ceil(GLM5_KV_PAGE_POS)` owned by `lane` back to the free pool.
    pub fn release_lane_from(&mut self, lane: usize, pos_keep: usize) {
        let keep_pages = pos_keep.div_ceil(GLM5_KV_PAGE_POS);
        let st = &mut self.lanes[lane];
        for layer_slots in &mut st.slots {
            if layer_slots.len() > keep_pages {
                for p in layer_slots.drain(keep_pages..) {
                    self.free.push(p);
                }
                st.dirty = true;
            }
        }
    }

    /// Reclaims all pages from the unpinned idle lane holding the most pages (excluding `exclude_lane`).
    fn reclaim_one_idle_lane(&mut self, exclude_lane: usize) -> bool {
        let victim = (0..self.lanes.len())
            .filter(|&l| l != exclude_lane && !self.pinned[l] && self.lanes[l].total_pages() > 0)
            .max_by_key(|&l| self.lanes[l].total_pages());
        let Some(v) = victim else {
            return false;
        };
        self.release_lane_from(v, 0);
        self.lost[v] = true;
        true
    }

    /// Ensures `lane` has physical pages mapped for positions `0..pos_end` across all 11 DSA layers,
    /// uploading updated device page tables asynchronously on `stream`.
    /// Returns `Ok(true)` if reserved, or `Ok(false)` if the pool is full across pinned active lanes.
    pub fn ensure_lane_len(
        &mut self,
        b: &CudaBackend,
        lane: usize,
        pos_end: usize,
        stream: Stream,
    ) -> Result<bool> {
        if pos_end > self.max_ctx {
            return Ok(false);
        }
        let need_pages = pos_end.div_ceil(GLM5_KV_PAGE_POS);
        let mut missing = 0usize;
        for di in 0..self.n_dsa_layers {
            let cur = self.lanes[lane].slots[di].len();
            if need_pages > cur {
                missing += need_pages - cur;
            }
        }
        if missing == 0 {
            if self.lanes[lane].dirty {
                self.upload_lane_tables(b, lane, stream)?;
            }
            return Ok(true);
        }
        while self.free.len() < missing {
            if !self.reclaim_one_idle_lane(lane) {
                return Ok(false);
            }
        }
        for di in 0..self.n_dsa_layers {
            let cur = self.lanes[lane].slots[di].len();
            if need_pages > cur {
                for _ in cur..need_pages {
                    let p = self.free.pop().unwrap();
                    self.lanes[lane].slots[di].push(p);
                }
                self.lanes[lane].dirty = true;
            }
        }
        self.upload_lane_tables(b, lane, stream)?;
        Ok(true)
    }

    fn upload_lane_tables(&mut self, b: &CudaBackend, lane: usize, stream: Stream) -> Result<()> {
        let max_p = self.max_pages_per_lane;
        let n_dsa = self.n_dsa_layers;
        let total_bytes = n_dsa * max_p * 4;
        let st = &mut self.lanes[lane];
        let pbuf = st.next_staging();
        unsafe {
            let dst = b.pinned_as_mut_slice(pbuf)?;
            let dst_u32 = std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u32, n_dsa * max_p);
            for di in 0..n_dsa {
                let row = &mut dst_u32[di * max_p..(di + 1) * max_p];
                let src = &st.slots[di];
                row[..src.len()].copy_from_slice(src);
            }
        }
        b.memcpy_h2d_async(st.table_dev, 0, pbuf, 0, total_bytes, stream)?;
        st.dirty = false;
        Ok(())
    }

    /// Captures a contiguous logical host-RAM KV snapshot of `lane` for positions `0..pos`.
    pub fn capture_lane_snapshot(
        &self,
        b: &CudaBackend,
        lane: usize,
        pos: usize,
        stream: Stream,
    ) -> Result<Glm5KvSnapshot> {
        let kv_elem_bytes = match self.kv_format {
            Glm5KvFormat::Fp8 => 1usize,
            Glm5KvFormat::Fp16 => 2usize,
        };
        let tok_kv_bytes = self.kv_lora_rank * kv_elem_bytes;
        let page_kv_bytes = GLM5_KV_PAGE_POS * tok_kv_bytes;
        let page_sc_bytes = GLM5_KV_PAGE_POS * 4;
        let pool_entry_bytes = self.index_head_dim * 2;
        let page_pool_bytes = GLM5_KV_POOLS_PER_PAGE * pool_entry_bytes;

        let n_pools = pos / 4;
        let n_pages_needed = pos.div_ceil(GLM5_KV_PAGE_POS);
        let mut kv_bytes = Vec::with_capacity(self.n_dsa_layers);
        let mut scale_bytes = Vec::with_capacity(self.n_dsa_layers);
        let mut pool_bytes = Vec::with_capacity(self.n_dsa_layers);

        for di in 0..self.n_dsa_layers {
            let slots = &self.lanes[lane].slots[di];
            if slots.len() < n_pages_needed {
                return Err(SmallTideError::InvalidModel(format!(
                    "capture_lane_snapshot: lane {lane} layer {di} has {} pages < {n_pages_needed}",
                    slots.len()
                )));
            }
            let mut kv_out = vec![0u8; pos * tok_kv_bytes];
            let mut sc_out = if self.kv_scales.is_some() {
                vec![0u8; pos * 4]
            } else {
                Vec::new()
            };
            let mut pk_out = vec![0u8; n_pools * pool_entry_bytes];

            for lp in 0..n_pages_needed {
                let phys = slots[lp] as usize;
                let tok0 = lp * GLM5_KV_PAGE_POS;
                let n_tok = (pos - tok0).min(GLM5_KV_PAGE_POS);
                b.memcpy_d2h_sync(
                    &mut kv_out[tok0 * tok_kv_bytes..(tok0 + n_tok) * tok_kv_bytes],
                    self.kv_cache,
                    phys * page_kv_bytes,
                    stream,
                )?;
                if let Some(sc_buf) = self.kv_scales {
                    b.memcpy_d2h_sync(
                        &mut sc_out[tok0 * 4..(tok0 + n_tok) * 4],
                        sc_buf,
                        phys * page_sc_bytes,
                        stream,
                    )?;
                }
                let p0 = lp * GLM5_KV_POOLS_PER_PAGE;
                if p0 < n_pools {
                    let n_p = (n_pools - p0).min(GLM5_KV_POOLS_PER_PAGE);
                    b.memcpy_d2h_sync(
                        &mut pk_out[p0 * pool_entry_bytes..(p0 + n_p) * pool_entry_bytes],
                        self.pool_keys_f16,
                        phys * page_pool_bytes,
                        stream,
                    )?;
                }
            }
            kv_bytes.push(kv_out);
            scale_bytes.push(sc_out);
            pool_bytes.push(pk_out);
        }

        Ok(Glm5KvSnapshot {
            pos,
            kv_format: self.kv_format,
            kv_bytes,
            scale_bytes,
            pool_bytes,
        })
    }

    /// Restores a host-RAM KV snapshot into `lane` (allocating required pages first).
    pub fn restore_lane_snapshot(
        &mut self,
        b: &CudaBackend,
        lane: usize,
        snap: &Glm5KvSnapshot,
        stream: Stream,
    ) -> Result<()> {
        if snap.kv_format != self.kv_format {
            return Err(SmallTideError::InvalidModel(
                "restore_lane_snapshot: kv_format mismatch".into(),
            ));
        }
        self.release_lane_from(lane, 0);
        if snap.pos == 0 {
            return Ok(());
        }
        if !self.ensure_lane_len(b, lane, snap.pos, stream)? {
            return Err(SmallTideError::InvalidModel(format!(
                "restore_lane_snapshot: KV pool exhausted restoring {} tokens into lane {lane}",
                snap.pos
            )));
        }
        let kv_elem_bytes = match self.kv_format {
            Glm5KvFormat::Fp8 => 1usize,
            Glm5KvFormat::Fp16 => 2usize,
        };
        let tok_kv_bytes = self.kv_lora_rank * kv_elem_bytes;
        let page_kv_bytes = GLM5_KV_PAGE_POS * tok_kv_bytes;
        let page_sc_bytes = GLM5_KV_PAGE_POS * 4;
        let pool_entry_bytes = self.index_head_dim * 2;
        let page_pool_bytes = GLM5_KV_POOLS_PER_PAGE * pool_entry_bytes;

        let n_pools = snap.pos / 4;
        let n_pages_needed = snap.pos.div_ceil(GLM5_KV_PAGE_POS);
        let stage_bytes = page_kv_bytes.max(page_sc_bytes).max(page_pool_bytes);
        let stage = b.alloc_pinned(stage_bytes)?;
        let upload_one = |dst: DeviceBuf, dst_off: usize, src: &[u8]| -> Result<()> {
            if src.is_empty() {
                return Ok(());
            }
            unsafe {
                b.pinned_as_mut_slice(stage)?[..src.len()].copy_from_slice(src);
            }
            b.memcpy_h2d_async(dst, dst_off, stage, 0, src.len(), stream)?;
            b.sync_stream(stream)
        };
        let mut res = Ok(());
        'outer: for di in 0..self.n_dsa_layers {
            for lp in 0..n_pages_needed {
                let phys = self.lanes[lane].slots[di][lp] as usize;
                let tok0 = lp * GLM5_KV_PAGE_POS;
                let n_tok = (snap.pos - tok0).min(GLM5_KV_PAGE_POS);
                res = upload_one(
                    self.kv_cache,
                    phys * page_kv_bytes,
                    &snap.kv_bytes[di][tok0 * tok_kv_bytes..(tok0 + n_tok) * tok_kv_bytes],
                );
                if res.is_err() {
                    break 'outer;
                }
                if let Some(sc_buf) = self.kv_scales {
                    res = upload_one(
                        sc_buf,
                        phys * page_sc_bytes,
                        &snap.scale_bytes[di][tok0 * 4..(tok0 + n_tok) * 4],
                    );
                    if res.is_err() {
                        break 'outer;
                    }
                }
                let p0 = lp * GLM5_KV_POOLS_PER_PAGE;
                if p0 < n_pools {
                    let n_p = (n_pools - p0).min(GLM5_KV_POOLS_PER_PAGE);
                    res = upload_one(
                        self.pool_keys_f16,
                        phys * page_pool_bytes,
                        &snap.pool_bytes[di][p0 * pool_entry_bytes..(p0 + n_p) * pool_entry_bytes],
                    );
                    if res.is_err() {
                        break 'outer;
                    }
                }
            }
        }
        b.free_pinned(stage)?;
        res
    }
}

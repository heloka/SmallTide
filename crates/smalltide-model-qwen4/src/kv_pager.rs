//! Unified Paged FP8 KV Cache Pool for the 10 QSA (`full_attention`) layers of Qwen4-35B-A3B.
//!
//! Each QSA layer has ONLY `2` KV heads x `256` head_dim = `512` elements/token:
//! - K cache (FP8): `512 B/tok/layer` + `8 B` scales
//! - V cache (FP8): `512 B/tok/layer` + `8 B` scales
//! - Total across all 10 QSA layers: **`10.4 KiB/tok`** (`332 MiB` @ 32K ctx, `665 MiB` @ 64K ctx!).
//! - Page size = `64` token positions (`QWEN4_KV_PAGE_POS = 64`), matching `qwen4_ops.cuh`.

use smalltide_core::{ComputeBackend, DeviceBuf, PinnedBuf, Result, SmallTideError, Stream};
use std::sync::Arc;

pub const QWEN4_KV_PAGE_POS: usize = 64;

/// Host-RAM snapshot of a sequence's active QSA FP8 KV pages (only active `pages.len() * 64` positions!).
/// Size: `~65 KiB/page` (`~10.4 KiB/tok`), e.g. `~42 MiB` for a 4K-token conversation!
pub struct Qwen4KvPagesSnapshot {
    pub num_pages: usize,
    pub num_qsa_layers: usize,
    pub page_kv_bytes: usize,
    pub page_sc_bytes: usize,
    /// Flat per-layer packed bytes: for each layer `0..num_qsa_layers`,
    /// `num_pages * (2 * page_kv_bytes + 2 * page_sc_bytes)` ordered `[k_data, k_scales, v_data, v_scales]`.
    pub data: Vec<u8>,
}

impl Qwen4KvPagesSnapshot {
    pub fn host_bytes(&self) -> usize {
        self.data.len()
    }
}

/// Copies `src` (host bytes) to `dst` at `dst_offset` using `pinned` in chunks.
pub(crate) fn h2d_via_pinned<B: ComputeBackend>(
    backend: &B,
    dst: DeviceBuf,
    dst_offset: usize,
    src: &[u8],
    pinned: PinnedBuf,
    stream: Stream,
) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    let chunk = pinned.size_bytes.max(4096);
    let mut off = 0usize;
    while off < src.len() {
        let take = (src.len() - off).min(chunk);
        unsafe {
            let sl = backend.pinned_as_mut_slice(pinned)?;
            sl[..take].copy_from_slice(&src[off..off + take]);
        }
        backend.memcpy_h2d_async(dst, dst_offset + off, pinned, 0, take, stream)?;
        backend.sync_stream(stream)?;
        off += take;
    }
    Ok(())
}

/// Copies `dst.len()` bytes from `src` at `src_offset` into `dst` (host bytes) via `pinned`.
pub(crate) fn d2h_via_pinned<B: ComputeBackend>(
    backend: &B,
    dst: &mut [u8],
    src: DeviceBuf,
    src_offset: usize,
    pinned: PinnedBuf,
    stream: Stream,
) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let chunk = pinned.size_bytes.max(4096);
    let mut off = 0usize;
    while off < dst.len() {
        let take = (dst.len() - off).min(chunk);
        backend.memcpy_d2h_async(pinned, 0, src, src_offset + off, take, stream)?;
        backend.sync_stream(stream)?;
        unsafe {
            let sl = backend.pinned_as_mut_slice(pinned)?;
            dst[off..off + take].copy_from_slice(&sl[..take]);
        }
        off += take;
    }
    Ok(())
}

/// Physical FP8 KV pool shared across all sequences/lanes for the 10 QSA layers.
pub struct Qwen4KvPool<B: ComputeBackend> {
    backend: Arc<B>,
    pub num_qsa_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub total_pages: usize,
    /// Per QSA layer: `k_cache [total_pages * 64, n_kv_heads, head_dim]` u8 FP8
    pub k_cache: Vec<DeviceBuf>,
    /// Per QSA layer: `k_scales [total_pages * 64, n_kv_heads]` f32
    pub k_scales: Vec<DeviceBuf>,
    /// Per QSA layer: `v_cache [total_pages * 64, n_kv_heads, head_dim]` u8 FP8
    pub v_cache: Vec<DeviceBuf>,
    /// Per QSA layer: `v_scales [total_pages * 64, n_kv_heads]` f32
    pub v_scales: Vec<DeviceBuf>,
    free_pages: Vec<u32>,
    pub vram_bytes: usize,
}

impl<B: ComputeBackend> Qwen4KvPool<B> {
    pub fn allocate(
        backend: Arc<B>,
        num_qsa_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_total_tokens: usize,
    ) -> Result<Self> {
        let total_pages = max_total_tokens.div_ceil(QWEN4_KV_PAGE_POS).max(16);
        let total_slots = total_pages * QWEN4_KV_PAGE_POS;
        let kv_bytes = total_slots * n_kv_heads * head_dim; // 1 B per FP8 elem
        let sc_bytes = total_slots * n_kv_heads * 4; // 4 B per f32 scale

        let mut k_cache = Vec::with_capacity(num_qsa_layers);
        let mut k_scales = Vec::with_capacity(num_qsa_layers);
        let mut v_cache = Vec::with_capacity(num_qsa_layers);
        let mut v_scales = Vec::with_capacity(num_qsa_layers);
        let mut vram_bytes = 0usize;

        for _ in 0..num_qsa_layers {
            k_cache.push(backend.alloc_device(kv_bytes)?);
            k_scales.push(backend.alloc_device(sc_bytes)?);
            v_cache.push(backend.alloc_device(kv_bytes)?);
            v_scales.push(backend.alloc_device(sc_bytes)?);
            vram_bytes += 2 * (kv_bytes + sc_bytes);
        }

        let free_pages: Vec<u32> = (0..total_pages as u32).rev().collect();
        Ok(Self {
            backend,
            num_qsa_layers,
            n_kv_heads,
            head_dim,
            total_pages,
            k_cache,
            k_scales,
            v_cache,
            v_scales,
            free_pages,
            vram_bytes,
        })
    }

    pub fn free_page_count(&self) -> usize {
        self.free_pages.len()
    }

    pub fn alloc_page(&mut self) -> Result<u32> {
        self.free_pages.pop().ok_or_else(|| {
            SmallTideError::Backend {
                backend: "qwen4-kv",
                message: format!(
                    "Qwen4KvPool exhausted (all {} pages = {} tokens in use)",
                    self.total_pages,
                    self.total_pages * QWEN4_KV_PAGE_POS
                ),
            }
        })
    }

    pub fn free_pages(&mut self, pages: &[u32]) {
        self.free_pages.extend_from_slice(pages);
    }

    /// Uploads a sequence's page table (`Vec<u32>`) into `dst_gpu` via `pinned`.
    pub fn upload_page_table(
        &self,
        dst_gpu: DeviceBuf,
        pinned: PinnedBuf,
        pages: &[u32],
        stream: Stream,
    ) -> Result<()> {
        if pages.is_empty() {
            return Ok(());
        }
        let nbytes = pages.len() * 4;
        unsafe {
            let sl = self.backend.pinned_as_mut_slice(pinned)?;
            let src = std::slice::from_raw_parts(pages.as_ptr() as *const u8, nbytes);
            sl[..nbytes].copy_from_slice(src);
        }
        self.backend.memcpy_h2d_async(dst_gpu, 0, pinned, 0, nbytes, stream)
    }

    /// Captures all active FP8 KV pages (`pages`) across all QSA layers into Host RAM (for parking a lane).
    pub fn capture_pages_snapshot(
        &self,
        pages: &[u32],
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<Qwen4KvPagesSnapshot> {
        let page_kv_bytes = QWEN4_KV_PAGE_POS * self.n_kv_heads * self.head_dim;
        let page_sc_bytes = QWEN4_KV_PAGE_POS * self.n_kv_heads * 4;
        let per_page_bytes = 2 * (page_kv_bytes + page_sc_bytes);
        let total_bytes = self.num_qsa_layers * pages.len() * per_page_bytes;
        let mut data = vec![0u8; total_bytes];
        if pages.is_empty() {
            return Ok(Qwen4KvPagesSnapshot {
                num_pages: 0,
                num_qsa_layers: self.num_qsa_layers,
                page_kv_bytes,
                page_sc_bytes,
                data,
            });
        }
        // Batch D2H transfers per pinned buffer capacity so we sync only once per pinned slab!
        let max_pages_per_batch = (pinned.size_bytes / per_page_bytes).max(1);
        let mut cursor = 0usize;
        for l in 0..self.num_qsa_layers {
            let mut p_off = 0usize;
            while p_off < pages.len() {
                let take = (pages.len() - p_off).min(max_pages_per_batch);
                for j in 0..take {
                    let phys = pages[p_off + j] as usize;
                    let base = j * per_page_bytes;
                    self.backend.memcpy_d2h_async(
                        pinned,
                        base,
                        self.k_cache[l],
                        phys * page_kv_bytes,
                        page_kv_bytes,
                        stream,
                    )?;
                    self.backend.memcpy_d2h_async(
                        pinned,
                        base + page_kv_bytes,
                        self.k_scales[l],
                        phys * page_sc_bytes,
                        page_sc_bytes,
                        stream,
                    )?;
                    self.backend.memcpy_d2h_async(
                        pinned,
                        base + page_kv_bytes + page_sc_bytes,
                        self.v_cache[l],
                        phys * page_kv_bytes,
                        page_kv_bytes,
                        stream,
                    )?;
                    self.backend.memcpy_d2h_async(
                        pinned,
                        base + 2 * page_kv_bytes + page_sc_bytes,
                        self.v_scales[l],
                        phys * page_sc_bytes,
                        page_sc_bytes,
                        stream,
                    )?;
                }
                self.backend.sync_stream(stream)?;
                let nbytes = take * per_page_bytes;
                unsafe {
                    let sl = self.backend.pinned_as_mut_slice(pinned)?;
                    data[cursor..cursor + nbytes].copy_from_slice(&sl[..nbytes]);
                }
                cursor += nbytes;
                p_off += take;
            }
        }
        Ok(Qwen4KvPagesSnapshot {
            num_pages: pages.len(),
            num_qsa_layers: self.num_qsa_layers,
            page_kv_bytes,
            page_sc_bytes,
            data,
        })
    }

    /// Restores a host-RAM FP8 KV snapshot into newly allocated physical `pages` across all QSA layers.
    pub fn restore_pages_snapshot(
        &self,
        pages: &[u32],
        snap: &Qwen4KvPagesSnapshot,
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<()> {
        if snap.num_pages == 0 {
            return Ok(());
        }
        if pages.len() < snap.num_pages || snap.num_qsa_layers != self.num_qsa_layers {
            return Err(SmallTideError::InvalidModel(format!(
                "KV snapshot mismatch: pages {} < {} or layers {} != {}",
                pages.len(),
                snap.num_pages,
                snap.num_qsa_layers,
                self.num_qsa_layers
            )));
        }
        let page_kv_bytes = snap.page_kv_bytes;
        let page_sc_bytes = snap.page_sc_bytes;
        let per_page_bytes = 2 * (page_kv_bytes + page_sc_bytes);
        let max_pages_per_batch = (pinned.size_bytes / per_page_bytes).max(1);
        let mut cursor = 0usize;
        for l in 0..self.num_qsa_layers {
            let mut p_off = 0usize;
            while p_off < snap.num_pages {
                let take = (snap.num_pages - p_off).min(max_pages_per_batch);
                let nbytes = take * per_page_bytes;
                unsafe {
                    let sl = self.backend.pinned_as_mut_slice(pinned)?;
                    sl[..nbytes].copy_from_slice(&snap.data[cursor..cursor + nbytes]);
                }
                for j in 0..take {
                    let phys = pages[p_off + j] as usize;
                    let base = j * per_page_bytes;
                    self.backend.memcpy_h2d_async(
                        self.k_cache[l],
                        phys * page_kv_bytes,
                        pinned,
                        base,
                        page_kv_bytes,
                        stream,
                    )?;
                    self.backend.memcpy_h2d_async(
                        self.k_scales[l],
                        phys * page_sc_bytes,
                        pinned,
                        base + page_kv_bytes,
                        page_sc_bytes,
                        stream,
                    )?;
                    self.backend.memcpy_h2d_async(
                        self.v_cache[l],
                        phys * page_kv_bytes,
                        pinned,
                        base + page_kv_bytes + page_sc_bytes,
                        page_kv_bytes,
                        stream,
                    )?;
                    self.backend.memcpy_h2d_async(
                        self.v_scales[l],
                        phys * page_sc_bytes,
                        pinned,
                        base + 2 * page_kv_bytes + page_sc_bytes,
                        page_sc_bytes,
                        stream,
                    )?;
                }
                self.backend.sync_stream(stream)?;
                cursor += nbytes;
                p_off += take;
            }
        }
        Ok(())
    }
}

impl<B: ComputeBackend> Drop for Qwen4KvPool<B> {
    fn drop(&mut self) {
        for b in self.k_cache.drain(..) {
            let _ = self.backend.free_device(b);
        }
        for b in self.k_scales.drain(..) {
            let _ = self.backend.free_device(b);
        }
        for b in self.v_cache.drain(..) {
            let _ = self.backend.free_device(b);
        }
        for b in self.v_scales.drain(..) {
            let _ = self.backend.free_device(b);
        }
    }
}

//! Per-sequence runtime state (GDN recurrent states, QSA indexer states, PLE dilated-conv state)
//! and reusable GPU scratch buffers for Qwen4-35B-A3B.

use crate::config::Qwen4Config;
use crate::dflash2::DFlash2KvSnapshot;
use crate::kv_pager::{
    d2h_via_pinned, h2d_via_pinned, Qwen4KvPagesSnapshot, Qwen4KvPool, QWEN4_KV_PAGE_POS,
};
use crate::vision::Qwen4ImageSpan;
use smalltide_core::{ComputeBackend, DeviceBuf, Event, PinnedBuf, Result, SmallTideError, Stream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Runtime state of one Gated DeltaNet (`linear_attention`) layer for one sequence.
/// Total size: `32 * 128 * 128 * 4` (2.0 MiB) + `3 * 8192 * 4` (96 KiB) = `2.09 MiB` / layer.
pub struct Qwen4GdnLayerState {
    /// `[num_v_heads=32, head_v_dim=128, head_k_dim=128]` f32 recurrent state (v-major).
    pub ssm: DeviceBuf,
    /// `[3, conv_dim=8192]` f32 causal conv1d ring state.
    pub conv: DeviceBuf,
}

/// Runtime state of Layer-1 PLE dilated conv (`k=4, dilation=3`, `state_len=9`) + token history.
pub struct Qwen4PleState {
    /// `[9, hc_hidden=8192]` f32 dilated conv1d state (`288 KiB`).
    pub conv: DeviceBuf,
    /// Previous 2 tokens `[t-2, t-1]` (initialized to `[eos_token_id, eos_token_id]`).
    pub prev_tokens: [u32; 2],
    pub prev_tokens_snap: [u32; 2],
}

/// Runtime state of one QSA (`full_attention`) layer's KPool-4 indexer for one sequence.
pub struct Qwen4QsaLayerState {
    /// Compressed keys `[max_groups, 128]` FP16 (`max_groups = max_seq / 4`).
    pub ik_comp: DeviceBuf,
    /// Incomplete group raw tail `[4, 128]` f32 (for `pos % 4` tokens).
    pub ik_tail: DeviceBuf,
}

/// Shared DFlash2 verify/rollback buffers (allocated ONCE on `Qwen4Scratch`, shared across ALL lanes!).
/// Saves `~78 MiB` per additional concurrent lane!
pub struct Qwen4VerifyScratch<B: ComputeBackend> {
    backend: Arc<B>,
    /// Ping-pong GDN SSM output buffers (`30 x 2.0 MiB = 60 MiB`) for zero-copy verify!
    pub gdn_ssm_snap: Vec<DeviceBuf>,
    /// Pre-verify GDN conv history (`30 x [3+8, 8192] f32`).
    pub gdn_conv_hist: Vec<DeviceBuf>,
    /// Saved verify inputs (`30 x [8, 8192]` qkv, `[8, 32]` beta, `[8, 32]` g) for 0.02 ms replay.
    pub gdn_verify_qkv: Vec<DeviceBuf>,
    pub gdn_verify_beta: Vec<DeviceBuf>,
    pub gdn_verify_g: Vec<DeviceBuf>,
    /// Saved QSA indexer tail & verify `index_qk` (`10 x [4, 128]` & `[8, 640]`).
    pub qsa_ik_tail_snap: Vec<DeviceBuf>,
    pub qsa_verify_idx_qk: Vec<DeviceBuf>,
    /// Pre-verify PLE dilated conv history `[9 + 8, 8192] f32`.
    pub ple_conv_hist: DeviceBuf,
    pub vram_bytes: usize,
}

impl<B: ComputeBackend> Qwen4VerifyScratch<B> {
    pub fn allocate(backend: Arc<B>, cfg: &Qwen4Config) -> Result<Self> {
        let n_lin = cfg.num_linear_layers();
        let n_full = cfg.num_full_layers();
        let ssm_bytes =
            cfg.linear_num_value_heads * cfg.linear_value_head_dim * cfg.linear_key_head_dim * 4;
        let ch_b = (cfg.linear_conv_kernel_dim - 1 + 8) * cfg.gdn_conv_dim() * 4;
        let vq_b = 8 * cfg.gdn_conv_dim() * 4;
        let vg_b = 8 * cfg.linear_num_value_heads * 4;
        let ik_tail_bytes = cfg.indexer_compress_ratio * cfg.indexer_head_dim * 4;
        let idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let ple_conv_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        let ple_hb = (ple_conv_len + 8) * cfg.hc_hidden_size() * 4;

        let mut vram_bytes = 0usize;
        let mut gdn_ssm_snap = Vec::with_capacity(n_lin);
        let mut gdn_conv_hist = Vec::with_capacity(n_lin);
        let mut gdn_verify_qkv = Vec::with_capacity(n_lin);
        let mut gdn_verify_beta = Vec::with_capacity(n_lin);
        let mut gdn_verify_g = Vec::with_capacity(n_lin);
        for _ in 0..n_lin {
            gdn_ssm_snap.push(backend.alloc_device(ssm_bytes)?);
            gdn_conv_hist.push(backend.alloc_device(ch_b)?);
            gdn_verify_qkv.push(backend.alloc_device(vq_b)?);
            gdn_verify_beta.push(backend.alloc_device(vg_b)?);
            gdn_verify_g.push(backend.alloc_device(vg_b)?);
            vram_bytes += ssm_bytes + ch_b + vq_b + 2 * vg_b;
        }
        let mut qsa_ik_tail_snap = Vec::with_capacity(n_full);
        let mut qsa_verify_idx_qk = Vec::with_capacity(n_full);
        for _ in 0..n_full {
            qsa_ik_tail_snap.push(backend.alloc_device(ik_tail_bytes)?);
            qsa_verify_idx_qk.push(backend.alloc_device(8 * idx_qk_dim * 4)?);
            vram_bytes += ik_tail_bytes + 8 * idx_qk_dim * 4;
        }
        let ple_conv_hist = backend.alloc_device(ple_hb)?;
        vram_bytes += ple_hb;

        Ok(Self {
            backend,
            gdn_ssm_snap,
            gdn_conv_hist,
            gdn_verify_qkv,
            gdn_verify_beta,
            gdn_verify_g,
            qsa_ik_tail_snap,
            qsa_verify_idx_qk,
            ple_conv_hist,
            vram_bytes,
        })
    }
}

impl<B: ComputeBackend> Drop for Qwen4VerifyScratch<B> {
    fn drop(&mut self) {
        for b in self
            .gdn_ssm_snap
            .iter()
            .chain(self.gdn_conv_hist.iter())
            .chain(self.gdn_verify_qkv.iter())
            .chain(self.gdn_verify_beta.iter())
            .chain(self.gdn_verify_g.iter())
            .chain(self.qsa_ik_tail_snap.iter())
            .chain(self.qsa_verify_idx_qk.iter())
        {
            let _ = self.backend.free_device(*b);
        }
        let _ = self.backend.free_device(self.ple_conv_hist);
    }
}

/// Host-RAM recurrent + PLE + QSA-tail + DFlash2 prefix checkpoint at `pos` (`~69 MiB` fixed size).
/// Allows instant mid-turn rewind on a live lane OR cross-lane restore when paired with `Qwen4KvSnapshot`.
pub struct Qwen4PrefixCheckpoint {
    pub pos: usize,
    pub rope_delta: i32,
    pub tokens: Vec<u32>,
    pub gdn_ssm: Vec<u8>,
    pub gdn_conv: Vec<u8>,
    pub ple_conv: Vec<u8>,
    pub ple_prev: [u32; 2],
    pub qsa_ik_tail: Vec<u8>,
    pub dflash_kv: Option<DFlash2KvSnapshot>,
    pub logits: Option<Vec<f32>>,
}

impl Qwen4PrefixCheckpoint {
    pub fn host_bytes(&self) -> usize {
        self.tokens.len() * 4
            + self.gdn_ssm.len()
            + self.gdn_conv.len()
            + self.ple_conv.len()
            + self.qsa_ik_tail.len()
            + self.dflash_kv.as_ref().map_or(0, |d| d.host_bytes())
            + self.logits.as_ref().map_or(0, |l| l.len() * 4)
    }
}

/// Host-RAM snapshot of a lane's active paged FP8 KV cache + QSA compressed indexer keys (`~11 KiB/tok`).
pub struct Qwen4KvSnapshot {
    pub pos: usize,
    pub pages_snap: Qwen4KvPagesSnapshot,
    pub ik_comp_groups: usize,
    pub ik_comp_row_bytes: usize,
    /// Flat per-QSA-layer `[ik_comp_groups * ik_comp_row_bytes]` FP16 bytes.
    pub ik_comp_data: Vec<u8>,
}

impl Qwen4KvSnapshot {
    pub fn host_bytes(&self) -> usize {
        self.pages_snap.host_bytes() + self.ik_comp_data.len()
    }
}

/// Complete per-sequence (per-lane) KV + recurrent + PLE state.
pub struct Qwen4SeqState<B: ComputeBackend> {
    backend: Arc<B>,
    pub pos: usize,
    pub rope_delta: i32,
    pub max_seq: usize,
    pub pages: Vec<u32>,
    pub page_table_gpu: DeviceBuf,
    pub page_table_pinned: PinnedBuf,
    pub gdn: Vec<Qwen4GdnLayerState>,
    pub qsa: Vec<Qwen4QsaLayerState>,
    pub ple: Qwen4PleState,
    /// Temporary per-lane vision embeddings `(start_token_pos, flat [tokens * H] f32)` during prefill.
    pub image_rows: Vec<(usize, Vec<f32>)>,
    /// Sorted image grid spans in the current prompt (for 3D interleaved M-RoPE).
    pub image_spans: Vec<Qwen4ImageSpan>,
    pub vram_bytes: usize,
}

impl<B: ComputeBackend> Qwen4SeqState<B> {
    pub fn allocate(backend: Arc<B>, cfg: &Qwen4Config, max_seq: usize) -> Result<Self> {
        let n_lin = cfg.num_linear_layers();
        let n_full = cfg.num_full_layers();
        let ssm_bytes =
            cfg.linear_num_value_heads * cfg.linear_value_head_dim * cfg.linear_key_head_dim * 4;
        let gdn_conv_bytes = (cfg.linear_conv_kernel_dim - 1) * cfg.gdn_conv_dim() * 4;
        let ple_conv_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size; // 9
        let ple_conv_bytes = ple_conv_len * cfg.hc_hidden_size() * 4;
        let max_groups = max_seq.div_ceil(cfg.indexer_compress_ratio).max(64);
        let ik_comp_bytes = max_groups * cfg.indexer_head_dim * 2; // FP16
        let ik_tail_bytes = cfg.indexer_compress_ratio * cfg.indexer_head_dim * 4;
        let max_pages = max_seq.div_ceil(QWEN4_KV_PAGE_POS).max(16);

        let mut vram_bytes = 0usize;
        let page_table_gpu = backend.alloc_device(max_pages * 4)?;
        let page_table_pinned = backend.alloc_pinned(max_pages * 4)?;
        vram_bytes += max_pages * 4;

        let mut gdn = Vec::with_capacity(n_lin);
        for _ in 0..n_lin {
            let ssm = backend.alloc_device(ssm_bytes)?;
            let conv = backend.alloc_device(gdn_conv_bytes)?;
            vram_bytes += ssm_bytes + gdn_conv_bytes;
            gdn.push(Qwen4GdnLayerState { ssm, conv });
        }

        let mut qsa = Vec::with_capacity(n_full);
        for _ in 0..n_full {
            let ik_comp = backend.alloc_device(ik_comp_bytes)?;
            let ik_tail = backend.alloc_device(ik_tail_bytes)?;
            vram_bytes += ik_comp_bytes + ik_tail_bytes;
            qsa.push(Qwen4QsaLayerState { ik_comp, ik_tail });
        }

        let ple_conv = backend.alloc_device(ple_conv_bytes)?;
        vram_bytes += ple_conv_bytes;
        let ple = Qwen4PleState {
            conv: ple_conv,
            prev_tokens: [cfg.eos_token_id; 2],
            prev_tokens_snap: [cfg.eos_token_id; 2],
        };

        Ok(Self {
            backend,
            pos: 0,
            rope_delta: 0,
            max_seq,
            pages: Vec::new(),
            page_table_gpu,
            page_table_pinned,
            gdn,
            qsa,
            ple,
            image_rows: Vec::new(),
            image_spans: Vec::new(),
            vram_bytes,
        })
    }

    pub fn reset(&mut self, cfg: &Qwen4Config, kv_pool: &mut Qwen4KvPool<B>, stream: Stream) -> Result<()> {
        if !self.pages.is_empty() {
            kv_pool.free_pages(&self.pages);
            self.pages.clear();
        }
        self.pos = 0;
        self.rope_delta = 0;
        self.image_rows.clear();
        self.image_spans.clear();
        self.ple.prev_tokens = [cfg.eos_token_id; 2];
        self.ple.prev_tokens_snap = [cfg.eos_token_id; 2];
        let ssm_elems = cfg.linear_num_value_heads * cfg.linear_value_head_dim * cfg.linear_key_head_dim;
        let conv_elems = (cfg.linear_conv_kernel_dim - 1) * cfg.gdn_conv_dim();
        for g in &self.gdn {
            self.backend.zero_f32(g.ssm, ssm_elems, stream)?;
            self.backend.zero_f32(g.conv, conv_elems, stream)?;
        }
        let tail_elems = cfg.indexer_compress_ratio * cfg.indexer_head_dim;
        for q in &self.qsa {
            self.backend.zero_f32(q.ik_tail, tail_elems, stream)?;
        }
        let ple_elems = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size * cfg.hc_hidden_size();
        self.backend.zero_f32(self.ple.conv, ple_elems, stream)?;
        Ok(())
    }

    /// Ensures enough KV pages are allocated for `[0, target_len)` and uploads the page table.
    pub fn ensure_pages(
        &mut self,
        target_len: usize,
        kv_pool: &mut Qwen4KvPool<B>,
        stream: Stream,
    ) -> Result<()> {
        let need = target_len.div_ceil(QWEN4_KV_PAGE_POS);
        if need <= self.pages.len() {
            return Ok(());
        }
        while self.pages.len() < need {
            self.pages.push(kv_pool.alloc_page()?);
        }
        kv_pool.upload_page_table(self.page_table_gpu, self.page_table_pinned, &self.pages, stream)
    }

    /// Frees any KV pages beyond `target_len.div_ceil(64)` back to the shared pool.
    pub fn truncate_pages_to(
        &mut self,
        target_len: usize,
        kv_pool: &mut Qwen4KvPool<B>,
        stream: Stream,
    ) -> Result<()> {
        let keep_pages = target_len.div_ceil(QWEN4_KV_PAGE_POS);
        if self.pages.len() > keep_pages {
            let excess = self.pages.split_off(keep_pages);
            kv_pool.free_pages(&excess);
            if !self.pages.is_empty() {
                kv_pool.upload_page_table(
                    self.page_table_gpu,
                    self.page_table_pinned,
                    &self.pages,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// Snapshots QSA-tail & PLE prev_tokens into shared `verify` scratch before speculative verify (`rows <= 8`).
    /// GDN `ssm` uses zero-copy ping-pong (`state_in = ssm`, `state_out = verify.gdn_ssm_snap`) so ZERO 60 MiB copy!
    pub fn snapshot_for_verify(
        &mut self,
        verify: &Qwen4VerifyScratch<B>,
        stream: Stream,
    ) -> Result<()> {
        self.ple.prev_tokens_snap = self.ple.prev_tokens;
        for (q, &snap) in self.qsa.iter().zip(verify.qsa_ik_tail_snap.iter()) {
            self.backend
                .vec_copy(snap, q.ik_tail, q.ik_tail.size_bytes / 4, stream)?;
        }
        Ok(())
    }

    /// Captures recurrent GDN + PLE + QSA-tail states into a Host-RAM prefix checkpoint (`~63 MiB + DFlash2`).
    pub fn capture_checkpoint(
        &self,
        tokens: Vec<u32>,
        dflash_kv: Option<DFlash2KvSnapshot>,
        logits: Option<Vec<f32>>,
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<Qwen4PrefixCheckpoint> {
        let ssm_b = self.gdn.first().map_or(0, |g| g.ssm.size_bytes);
        let conv_b = self.gdn.first().map_or(0, |g| g.conv.size_bytes);
        let mut gdn_ssm = vec![0u8; self.gdn.len() * ssm_b];
        let mut gdn_conv = vec![0u8; self.gdn.len() * conv_b];
        for (i, g) in self.gdn.iter().enumerate() {
            d2h_via_pinned(
                &*self.backend,
                &mut gdn_ssm[i * ssm_b..(i + 1) * ssm_b],
                g.ssm,
                0,
                pinned,
                stream,
            )?;
            d2h_via_pinned(
                &*self.backend,
                &mut gdn_conv[i * conv_b..(i + 1) * conv_b],
                g.conv,
                0,
                pinned,
                stream,
            )?;
        }
        let mut ple_conv = vec![0u8; self.ple.conv.size_bytes];
        d2h_via_pinned(&*self.backend, &mut ple_conv, self.ple.conv, 0, pinned, stream)?;

        let tail_b = self.qsa.first().map_or(0, |q| q.ik_tail.size_bytes);
        let mut qsa_ik_tail = vec![0u8; self.qsa.len() * tail_b];
        for (i, q) in self.qsa.iter().enumerate() {
            d2h_via_pinned(
                &*self.backend,
                &mut qsa_ik_tail[i * tail_b..(i + 1) * tail_b],
                q.ik_tail,
                0,
                pinned,
                stream,
            )?;
        }

        Ok(Qwen4PrefixCheckpoint {
            pos: self.pos,
            rope_delta: self.rope_delta,
            tokens,
            gdn_ssm,
            gdn_conv,
            ple_conv,
            ple_prev: self.ple.prev_tokens,
            qsa_ik_tail,
            dflash_kv,
            logits,
        })
    }

    /// Restores recurrent GDN + PLE + QSA-tail states from a prefix checkpoint and rewinds `pos` & excess KV pages.
    pub fn restore_checkpoint(
        &mut self,
        cp: &Qwen4PrefixCheckpoint,
        kv_pool: &mut Qwen4KvPool<B>,
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<()> {
        let ssm_b = self.gdn.first().map_or(0, |g| g.ssm.size_bytes);
        let conv_b = self.gdn.first().map_or(0, |g| g.conv.size_bytes);
        for (i, g) in self.gdn.iter().enumerate() {
            h2d_via_pinned(
                &*self.backend,
                g.ssm,
                0,
                &cp.gdn_ssm[i * ssm_b..(i + 1) * ssm_b],
                pinned,
                stream,
            )?;
            h2d_via_pinned(
                &*self.backend,
                g.conv,
                0,
                &cp.gdn_conv[i * conv_b..(i + 1) * conv_b],
                pinned,
                stream,
            )?;
        }
        h2d_via_pinned(&*self.backend, self.ple.conv, 0, &cp.ple_conv, pinned, stream)?;
        self.ple.prev_tokens = cp.ple_prev;
        self.ple.prev_tokens_snap = cp.ple_prev;

        let tail_b = self.qsa.first().map_or(0, |q| q.ik_tail.size_bytes);
        for (i, q) in self.qsa.iter().enumerate() {
            h2d_via_pinned(
                &*self.backend,
                q.ik_tail,
                0,
                &cp.qsa_ik_tail[i * tail_b..(i + 1) * tail_b],
                pinned,
                stream,
            )?;
        }
        self.pos = cp.pos;
        self.rope_delta = cp.rope_delta;
        self.image_rows.clear();
        self.image_spans.clear();
        self.truncate_pages_to(cp.pos, kv_pool, stream)?;
        Ok(())
    }

    /// Captures all active QSA FP8 KV pages + QSA compressed indexer keys into Host RAM (for parking a lane).
    pub fn capture_kv_snapshot(
        &self,
        cfg: &Qwen4Config,
        kv_pool: &Qwen4KvPool<B>,
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<Qwen4KvSnapshot> {
        let pages_snap = kv_pool.capture_pages_snapshot(&self.pages, pinned, stream)?;
        let ik_comp_groups = self.pos / cfg.indexer_compress_ratio;
        let ik_comp_row_bytes = cfg.indexer_head_dim * 2; // FP16
        let layer_bytes = ik_comp_groups * ik_comp_row_bytes;
        let mut ik_comp_data = vec![0u8; self.qsa.len() * layer_bytes];
        if layer_bytes > 0 {
            for (i, q) in self.qsa.iter().enumerate() {
                d2h_via_pinned(
                    &*self.backend,
                    &mut ik_comp_data[i * layer_bytes..(i + 1) * layer_bytes],
                    q.ik_comp,
                    0,
                    pinned,
                    stream,
                )?;
            }
        }
        Ok(Qwen4KvSnapshot {
            pos: self.pos,
            pages_snap,
            ik_comp_groups,
            ik_comp_row_bytes,
            ik_comp_data,
        })
    }

    /// Restores active QSA FP8 KV pages + QSA compressed indexer keys from Host RAM onto this lane.
    pub fn restore_kv_snapshot(
        &mut self,
        snap: &Qwen4KvSnapshot,
        kv_pool: &mut Qwen4KvPool<B>,
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<()> {
        let target_len = snap.pages_snap.num_pages * QWEN4_KV_PAGE_POS;
        self.truncate_pages_to(target_len, kv_pool, stream)?;
        self.ensure_pages(target_len, kv_pool, stream)?;
        kv_pool.restore_pages_snapshot(&self.pages, &snap.pages_snap, pinned, stream)?;
        let layer_bytes = snap.ik_comp_groups * snap.ik_comp_row_bytes;
        if layer_bytes > 0 {
            for (i, q) in self.qsa.iter().enumerate() {
                h2d_via_pinned(
                    &*self.backend,
                    q.ik_comp,
                    0,
                    &snap.ik_comp_data[i * layer_bytes..(i + 1) * layer_bytes],
                    pinned,
                    stream,
                )?;
            }
        }
        self.pos = snap.pos;
        Ok(())
    }
}

impl<B: ComputeBackend> Drop for Qwen4SeqState<B> {
    fn drop(&mut self) {
        let _ = self.backend.free_device(self.page_table_gpu);
        let _ = self.backend.free_pinned(self.page_table_pinned);
        for g in &self.gdn {
            let _ = self.backend.free_device(g.ssm);
            let _ = self.backend.free_device(g.conv);
        }
        for q in &self.qsa {
            let _ = self.backend.free_device(q.ik_comp);
            let _ = self.backend.free_device(q.ik_tail);
        }
        let _ = self.backend.free_device(self.ple.conv);
    }
}

/// Byte offset of `flat_pairs` inside each prefill grouped-MoE descriptor buffer (`64 KiB` allows up to 4,096 work items).
pub const PREFILL_DESC_PAIRS_OFF: usize = 65536;

/// Reusable GPU scratch workspace sized for up to `max_rows` (chunked prefill, e.g. 1024..16384).
///
/// Mutually exclusive per-phase tensors (`emb_in`, `hc_up`, `ple_{key,val,gv,gv_norm}`, `gdn_*`,
/// `qsa_*`, `moe_*`) are sub-allocated from a single shared `phase_arena` inside `arena`, cutting
/// per-row scratch VRAM by ~2.25x so large prefill chunks (4K–16K) fit easily on 16 GB GPUs.
pub struct Qwen4Scratch<B: ComputeBackend> {
    backend: Arc<B>,
    /// Single backing GPU arena (`owns_arena = true` for normal scratch, `false` when sliced from borrowed `expert_pool`).
    arena: DeviceBuf,
    owns_arena: bool,
    pub max_rows: usize,
    pub max_groups: usize,
    pub max_splits: usize,
    // Main residual stream & hyper-connections
    pub emb_in: DeviceBuf,     // [max_rows, H] (aliased in phase_arena, consumed before layer 0)
    pub hyper: DeviceBuf,      // [max_rows, 4*H]
    pub h_norm: DeviceBuf,     // [max_rows, 4*H]
    pub hc_down: DeviceBuf,    // [max_rows, 256]
    pub hc_up: DeviceBuf,      // [max_rows, 4*H] (aliased in phase_arena, only live in run_hc_pre)
    pub hc_inj: DeviceBuf,     // [max_rows, 4]
    pub x_mixed: DeviceBuf,    // [max_rows, H]
    pub block_out: DeviceBuf,  // [max_rows, H]
    // PLE scratch (`ple_emb` is dedicated since uploaded before layer 0 and read at layer 1)
    pub ple_emb: DeviceBuf,    // [max_rows, 2048]
    pub ple_key: DeviceBuf,    // [max_rows, 4*H] (aliased)
    pub ple_val: DeviceBuf,    // [max_rows, H] (aliased)
    pub ple_gv: DeviceBuf,     // [max_rows, 4*H] (aliased)
    pub ple_gv_norm: DeviceBuf,// [max_rows, 4*H] (aliased)
    // GDN scratch (aliased; placed AFTER `qsa_qg` so 2D conv1d `out = qsa_qg` never overlaps `gdn_qkv`!)
    pub gdn_qkv: DeviceBuf,    // [max_rows, 8192]
    pub gdn_z: DeviceBuf,      // [max_rows, 4096]
    pub gdn_a: DeviceBuf,      // [max_rows, 32]
    pub gdn_b: DeviceBuf,      // [max_rows, 32]
    pub gdn_beta: DeviceBuf,   // [max_rows, 32]
    pub gdn_g: DeviceBuf,      // [max_rows, 32]
    pub gdn_out: DeviceBuf,    // [max_rows, 4096]
    // QSA scratch (aliased; `qsa_scores` & `qsa_part_*` are dedicated fixed-size buffers)
    pub qsa_qg: DeviceBuf,     // [max_rows, 8192] (offset 0 of phase_arena)
    pub qsa_q: DeviceBuf,      // [max_rows, 4096]
    pub qsa_gate: DeviceBuf,   // [max_rows, 4096]
    pub qsa_k: DeviceBuf,      // [max_rows, 512]
    pub qsa_v: DeviceBuf,      // [max_rows, 512]
    pub qsa_idx_qk: DeviceBuf, // [max_rows, 640]
    pub qsa_iq: DeviceBuf,     // [max_rows, 512]
    pub qsa_scores: DeviceBuf, // [min(max_rows, 256), max_groups]
    pub qsa_topk: DeviceBuf,   // [max_rows, budget_groups] u32
    pub qsa_part_o: DeviceBuf, // [16, 16, max_splits, 256] f32 (for decode/verify <= 16 rows)
    pub qsa_part_m: DeviceBuf, // [16, 16, max_splits] f32
    pub qsa_part_l: DeviceBuf, // [16, 16, max_splits] f32
    pub qsa_out: DeviceBuf,    // [max_rows, 4096]
    // MoE scratch (aliased)
    pub router_logits: DeviceBuf, // [max_rows, 256] f32
    pub route: DeviceBuf,         // [max_rows, 16] u32 (8 ids + 8 weights)
    pub moe_mid: DeviceBuf,       // [max_rows * 8, 512] f32
    pub moe_tmp: DeviceBuf,       // [max_rows * 8, 2048] f32
    pub moe_x16: DeviceBuf,       // [max_rows, 2048] f16
    pub moe_desc: DeviceBuf,      // [PREFILL_DESC_PAIRS_OFF + max_rows * 8 * 4] bytes
    pub shared_g: DeviceBuf,      // [max_rows, 512]
    pub shared_u: DeviceBuf,      // [max_rows, 512]
    pub shared_out: DeviceBuf,    // [max_rows, 2048]
    pub shared_gate: DeviceBuf,   // [max_rows]
    // LM head & argmax / sampling
    pub logits: DeviceBuf,        // [verify_rows, vocab_size] f32 (verify_rows = 8)
    pub argmax_scratch: DeviceBuf,// [8 * 32 * 4]
    pub argmax_ids: DeviceBuf,    // [8] u32
    /// GPU `logits_filter_rows` buffer for 16 KiB stochastic verify D2H.
    pub logits_filter_buf: DeviceBuf,
    // DFlash2 taps: 5 tapped layers x [max_rows, H] f32
    pub dflash_taps: [DeviceBuf; 5],
    /// Optional shared DFlash2 verify/rollback buffers (1 copy shared across all lanes!).
    pub verify: Option<Qwen4VerifyScratch<B>>,
    /// 3D M-RoPE `[max_rows, 3]` u32 positions (only uploaded for chunks overlapping an image).
    pub mrope_pos: DeviceBuf,
    // Host pinned staging
    pub pinned_in: PinnedBuf,     // [max_rows * H * 4] bytes
    pub pinned_ple: PinnedBuf,    // [max_rows * ple_embed_dim * 4] bytes
    pub pinned_route: PinnedBuf,  // [max_rows * 16 * 4] bytes
    pub pinned_desc: PinnedBuf,   // [PREFILL_DESC_PAIRS_OFF + max_rows * 8 * 4] bytes
    /// 4-slot ring of prefill grouped-MoE descriptors for zero-stall async compute-DMA overlap.
    pub prefill_desc_gpu: [DeviceBuf; 4],
    pub prefill_desc_pinned: [PinnedBuf; 4],
    pub pinned_mrope: PinnedBuf,  // [max_rows * 3 * 4] bytes
    pub pinned_upload_done: Event,
    pinned_upload_pending: AtomicBool,
    pub vram_bytes: usize,
}

#[inline]
fn align256(n: usize) -> usize {
    n.max(64).next_multiple_of(256)
}

struct ScratchLayout {
    total_bytes: usize,
    max_groups: usize,
    max_splits: usize,
    desc_bytes: usize,
    // Persistent offsets
    hyper: (usize, usize),
    h_norm: (usize, usize),
    hc_down: (usize, usize),
    hc_inj: (usize, usize),
    x_mixed: (usize, usize),
    block_out: (usize, usize),
    ple_emb: (usize, usize),
    qsa_scores: (usize, usize),
    qsa_part_o: (usize, usize),
    qsa_part_m: (usize, usize),
    qsa_part_l: (usize, usize),
    moe_desc: (usize, usize),
    prefill_desc_gpu: [(usize, usize); 4],
    logits: (usize, usize),
    argmax_scratch: (usize, usize),
    argmax_ids: (usize, usize),
    logits_filter_buf: (usize, usize),
    dflash_taps: [(usize, usize); 5],
    mrope_pos: (usize, usize),
    // Aliased phase_arena offsets (relative to arena base)
    emb_in: (usize, usize),
    hc_up: (usize, usize),
    ple_key: (usize, usize),
    ple_val: (usize, usize),
    ple_gv: (usize, usize),
    ple_gv_norm: (usize, usize),
    qsa_qg: (usize, usize),
    gdn_qkv: (usize, usize),
    gdn_z: (usize, usize),
    gdn_a: (usize, usize),
    gdn_b: (usize, usize),
    gdn_beta: (usize, usize),
    gdn_g: (usize, usize),
    gdn_out: (usize, usize),
    qsa_q: (usize, usize),
    qsa_gate: (usize, usize),
    qsa_k: (usize, usize),
    qsa_v: (usize, usize),
    qsa_idx_qk: (usize, usize),
    qsa_iq: (usize, usize),
    qsa_topk: (usize, usize),
    qsa_out: (usize, usize),
    router_logits: (usize, usize),
    route: (usize, usize),
    moe_mid: (usize, usize),
    moe_tmp: (usize, usize),
    moe_x16: (usize, usize),
    shared_g: (usize, usize),
    shared_u: (usize, usize),
    shared_out: (usize, usize),
    shared_gate: (usize, usize),
}

impl ScratchLayout {
    fn compute(cfg: &Qwen4Config, max_rows: usize, max_seq: usize) -> Self {
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        let max_groups = max_seq.div_ceil(cfg.indexer_compress_ratio).max(64);
        let max_splits = 16usize;
        let verify_rows = 8usize;
        let desc_bytes = PREFILL_DESC_PAIRS_OFF + (max_rows * 8 * 4).max(4096);

        let mut cur = 0usize;
        let mut take = |bytes: usize| -> (usize, usize) {
            let sz = bytes.max(64);
            let off = cur;
            cur += align256(sz);
            (off, sz)
        };

        // 1. Persistent buffers (live across phases or fixed-size).
        let hyper = take(max_rows * hc_h * 4);
        let h_norm = take(max_rows * hc_h * 4);
        let hc_down = take(max_rows * cfg.hc_lowrank * 4);
        let hc_inj = take(max_rows * 16 * 4);
        let x_mixed = take(max_rows * h * 4);
        let block_out = take(max_rows * h * 4);
        let ple_emb = take(max_rows * cfg.ple_embed_dim * 4);

        let qsa_scores_rows = max_rows.min(256).max(16);
        let qsa_scores = take(qsa_scores_rows * max_groups * 4);
        let qsa_part_o = take(16 * cfg.num_attention_heads * max_splits * cfg.head_dim * 4);
        let qsa_part_m = take(16 * cfg.num_attention_heads * max_splits * 4);
        let qsa_part_l = take(16 * cfg.num_attention_heads * max_splits * 4);

        let moe_desc = take(desc_bytes);
        let prefill_desc_gpu = [
            take(desc_bytes),
            take(desc_bytes),
            take(desc_bytes),
            take(desc_bytes),
        ];

        let logits = take(verify_rows * cfg.vocab_size * 4);
        let argmax_scratch = take(verify_rows * 32 * 4);
        let argmax_ids = take(verify_rows * 4);
        let logits_filter_buf = take((verify_rows * (1 + 32 + 1 + 2 * 256)) * 4 + 256);

        let dflash_taps = [
            take(max_rows * h * 4),
            take(max_rows * h * 4),
            take(max_rows * h * 4),
            take(max_rows * h * 4),
            take(max_rows * h * 4),
        ];
        let mrope_pos = take(max_rows * 3 * 4);

        // 2. Shared mutually-exclusive `phase_arena` starting at `phase_base`.
        let phase_base = cur;
        let mut phase_end = phase_base;
        let sub_alloc = |pcur: &mut usize, bytes: usize| -> (usize, usize) {
            let sz = bytes.max(64);
            let off = *pcur;
            *pcur += align256(sz);
            (off, sz)
        };

        // Phase A: Entry emb_in (consumed before layer 0)
        let mut pc = phase_base;
        let emb_in = sub_alloc(&mut pc, max_rows * h * 4);
        phase_end = phase_end.max(pc);

        // Phase B: hc_up (only live inside `run_hc_pre`)
        let mut pc = phase_base;
        let hc_up = sub_alloc(&mut pc, max_rows * hc_h * 4);
        phase_end = phase_end.max(pc);

        // Phase C: Layer-1 PLE (runs before `run_hc_pre`)
        let mut pc = phase_base;
        let ple_key = sub_alloc(&mut pc, max_rows * hc_h * 4);
        let ple_val = sub_alloc(&mut pc, max_rows * h * 4);
        let ple_gv = sub_alloc(&mut pc, max_rows * hc_h * 4);
        let ple_gv_norm = sub_alloc(&mut pc, max_rows * hc_h * 4);
        phase_end = phase_end.max(pc);

        // Phase D: QSA full attention (`qsa_qg` pinned at offset 0 of phase_arena!)
        let mut pc = phase_base;
        let qsa_qg = sub_alloc(&mut pc, max_rows * cfg.num_attention_heads * cfg.head_dim * 2 * 4);
        let qsa_qg_end = pc;
        let qsa_q = sub_alloc(&mut pc, max_rows * cfg.num_attention_heads * cfg.head_dim * 4);
        let qsa_gate = sub_alloc(&mut pc, max_rows * cfg.num_attention_heads * cfg.head_dim * 4);
        let qsa_k = sub_alloc(&mut pc, max_rows * cfg.num_key_value_heads * cfg.head_dim * 4);
        let qsa_v = sub_alloc(&mut pc, max_rows * cfg.num_key_value_heads * cfg.head_dim * 4);
        let qsa_idx_qk = sub_alloc(
            &mut pc,
            max_rows * (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim * 4,
        );
        let qsa_iq = sub_alloc(&mut pc, max_rows * cfg.indexer_n_heads * cfg.indexer_head_dim * 4);
        let qsa_topk = sub_alloc(&mut pc, max_rows * cfg.budget_groups() * 4);
        let qsa_out = sub_alloc(&mut pc, max_rows * cfg.num_attention_heads * cfg.head_dim * 4);
        phase_end = phase_end.max(pc);

        // Phase E: GDN linear attention — starts AFTER `qsa_qg_end` so 2D conv1d prefill
        // (`out = sc.qsa_qg`, `in = sc.gdn_qkv`) NEVER overlaps!
        let mut pc = qsa_qg_end;
        let gdn_qkv = sub_alloc(&mut pc, max_rows * cfg.gdn_conv_dim() * 4);
        let gdn_z = sub_alloc(&mut pc, max_rows * cfg.gdn_val_dim() * 4);
        let gdn_a = sub_alloc(&mut pc, max_rows * cfg.linear_num_value_heads * 4);
        let gdn_b = sub_alloc(&mut pc, max_rows * cfg.linear_num_value_heads * 4);
        let gdn_beta = sub_alloc(&mut pc, max_rows * cfg.linear_num_value_heads * 4);
        let gdn_g = sub_alloc(&mut pc, max_rows * cfg.linear_num_value_heads * 4);
        let gdn_out = sub_alloc(&mut pc, max_rows * cfg.gdn_val_dim() * 4);
        phase_end = phase_end.max(pc);

        // Phase F: MoE + Shared Expert (runs in sub-block 2, disjoint from attention/PLE)
        let mut pc = phase_base;
        let router_logits = sub_alloc(&mut pc, max_rows * cfg.num_experts * 4);
        let route = sub_alloc(&mut pc, max_rows * 16 * 4);
        let moe_mid = sub_alloc(&mut pc, max_rows * cfg.num_experts_per_tok * cfg.moe_intermediate_size * 4);
        let moe_tmp = sub_alloc(&mut pc, max_rows * cfg.num_experts_per_tok * h * 4);
        let moe_x16 = sub_alloc(&mut pc, max_rows * h * 2);
        let shared_g = sub_alloc(&mut pc, max_rows * cfg.shared_expert_intermediate_size * 4);
        let shared_u = sub_alloc(&mut pc, max_rows * cfg.shared_expert_intermediate_size * 4);
        let shared_out = sub_alloc(&mut pc, max_rows * h * 4);
        let shared_gate = sub_alloc(&mut pc, max_rows * 16 * 4);
        phase_end = phase_end.max(pc);

        Self {
            total_bytes: phase_end,
            max_groups,
            max_splits,
            desc_bytes,
            hyper,
            h_norm,
            hc_down,
            hc_inj,
            x_mixed,
            block_out,
            ple_emb,
            qsa_scores,
            qsa_part_o,
            qsa_part_m,
            qsa_part_l,
            moe_desc,
            prefill_desc_gpu,
            logits,
            argmax_scratch,
            argmax_ids,
            logits_filter_buf,
            dflash_taps,
            mrope_pos,
            emb_in,
            hc_up,
            ple_key,
            ple_val,
            ple_gv,
            ple_gv_norm,
            qsa_qg,
            gdn_qkv,
            gdn_z,
            gdn_a,
            gdn_b,
            gdn_beta,
            gdn_g,
            gdn_out,
            qsa_q,
            qsa_gate,
            qsa_k,
            qsa_v,
            qsa_idx_qk,
            qsa_iq,
            qsa_topk,
            qsa_out,
            router_logits,
            route,
            moe_mid,
            moe_tmp,
            moe_x16,
            shared_g,
            shared_u,
            shared_out,
            shared_gate,
        }
    }
}

impl<B: ComputeBackend> Qwen4Scratch<B> {
    /// Returns the exact GPU arena bytes needed for a phase-aliased scratch of `max_rows` (excluding `verify`).
    pub fn required_arena_bytes(cfg: &Qwen4Config, max_rows: usize, max_seq: usize) -> usize {
        ScratchLayout::compute(cfg, max_rows, max_seq).total_bytes
    }

    pub fn allocate(
        backend: Arc<B>,
        cfg: &Qwen4Config,
        max_rows: usize,
        max_seq: usize,
        enable_verify: bool,
    ) -> Result<Self> {
        let lay = ScratchLayout::compute(cfg, max_rows, max_seq);
        let arena = backend.alloc_device(lay.total_bytes)?;
        Self::from_arena_inner(backend, cfg, arena, true, lay, max_rows, enable_verify)
    }

    /// Constructs a temporary large-chunk prefill scratch directly from a borrowed VRAM slice
    /// (e.g. tail of `expert_pool`), doing **zero** GPU allocations (`owns_arena = false`).
    pub fn from_borrowed_arena(
        backend: Arc<B>,
        cfg: &Qwen4Config,
        arena: DeviceBuf,
        max_rows: usize,
        max_seq: usize,
    ) -> Result<Self> {
        let lay = ScratchLayout::compute(cfg, max_rows, max_seq);
        if arena.size_bytes < lay.total_bytes {
            return Err(SmallTideError::Backend {
                backend: "qwen4-scratch",
                message: format!(
                    "borrowed arena too small for max_rows={max_rows}: {} < {}",
                    arena.size_bytes, lay.total_bytes
                ),
            });
        }
        Self::from_arena_inner(backend, cfg, arena, false, lay, max_rows, false)
    }

    fn from_arena_inner(
        backend: Arc<B>,
        cfg: &Qwen4Config,
        arena: DeviceBuf,
        owns_arena: bool,
        lay: ScratchLayout,
        max_rows: usize,
        enable_verify: bool,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let sl = |(off, sz): (usize, usize)| -> DeviceBuf { arena.slice(off, sz) };

        let mut vram = if owns_arena { lay.total_bytes } else { 0 };
        let verify = if enable_verify {
            let v = Qwen4VerifyScratch::allocate(Arc::clone(&backend), cfg)?;
            vram += v.vram_bytes;
            Some(v)
        } else {
            None
        };

        let pinned_in = backend.alloc_pinned(max_rows * h * 4)?;
        let pinned_ple = backend.alloc_pinned(max_rows * cfg.ple_embed_dim * 4)?;
        let pinned_route = backend.alloc_pinned(max_rows * 16 * 4)?;
        let pinned_desc = backend.alloc_pinned(lay.desc_bytes)?;
        let prefill_desc_pinned = [
            backend.alloc_pinned(lay.desc_bytes)?,
            backend.alloc_pinned(lay.desc_bytes)?,
            backend.alloc_pinned(lay.desc_bytes)?,
            backend.alloc_pinned(lay.desc_bytes)?,
        ];
        let pinned_mrope = backend.alloc_pinned(max_rows * 3 * 4)?;
        let pinned_upload_done = backend.create_event()?;

        Ok(Self {
            backend,
            arena,
            owns_arena,
            max_rows,
            max_groups: lay.max_groups,
            max_splits: lay.max_splits,
            emb_in: sl(lay.emb_in),
            hyper: sl(lay.hyper),
            h_norm: sl(lay.h_norm),
            hc_down: sl(lay.hc_down),
            hc_up: sl(lay.hc_up),
            hc_inj: sl(lay.hc_inj),
            x_mixed: sl(lay.x_mixed),
            block_out: sl(lay.block_out),
            ple_emb: sl(lay.ple_emb),
            ple_key: sl(lay.ple_key),
            ple_val: sl(lay.ple_val),
            ple_gv: sl(lay.ple_gv),
            ple_gv_norm: sl(lay.ple_gv_norm),
            gdn_qkv: sl(lay.gdn_qkv),
            gdn_z: sl(lay.gdn_z),
            gdn_a: sl(lay.gdn_a),
            gdn_b: sl(lay.gdn_b),
            gdn_beta: sl(lay.gdn_beta),
            gdn_g: sl(lay.gdn_g),
            gdn_out: sl(lay.gdn_out),
            qsa_qg: sl(lay.qsa_qg),
            qsa_q: sl(lay.qsa_q),
            qsa_gate: sl(lay.qsa_gate),
            qsa_k: sl(lay.qsa_k),
            qsa_v: sl(lay.qsa_v),
            qsa_idx_qk: sl(lay.qsa_idx_qk),
            qsa_iq: sl(lay.qsa_iq),
            qsa_scores: sl(lay.qsa_scores),
            qsa_topk: sl(lay.qsa_topk),
            qsa_part_o: sl(lay.qsa_part_o),
            qsa_part_m: sl(lay.qsa_part_m),
            qsa_part_l: sl(lay.qsa_part_l),
            qsa_out: sl(lay.qsa_out),
            router_logits: sl(lay.router_logits),
            route: sl(lay.route),
            moe_mid: sl(lay.moe_mid),
            moe_tmp: sl(lay.moe_tmp),
            moe_x16: sl(lay.moe_x16),
            moe_desc: sl(lay.moe_desc),
            shared_g: sl(lay.shared_g),
            shared_u: sl(lay.shared_u),
            shared_out: sl(lay.shared_out),
            shared_gate: sl(lay.shared_gate),
            logits: sl(lay.logits),
            argmax_scratch: sl(lay.argmax_scratch),
            argmax_ids: sl(lay.argmax_ids),
            logits_filter_buf: sl(lay.logits_filter_buf),
            dflash_taps: [
                sl(lay.dflash_taps[0]),
                sl(lay.dflash_taps[1]),
                sl(lay.dflash_taps[2]),
                sl(lay.dflash_taps[3]),
                sl(lay.dflash_taps[4]),
            ],
            verify,
            mrope_pos: sl(lay.mrope_pos),
            pinned_in,
            pinned_ple,
            pinned_route,
            pinned_desc,
            prefill_desc_gpu: [
                sl(lay.prefill_desc_gpu[0]),
                sl(lay.prefill_desc_gpu[1]),
                sl(lay.prefill_desc_gpu[2]),
                sl(lay.prefill_desc_gpu[3]),
            ],
            prefill_desc_pinned,
            pinned_mrope,
            pinned_upload_done,
            pinned_upload_pending: AtomicBool::new(false),
            vram_bytes: vram,
        })
    }

    /// Waits for any in-flight GPU H2D DMA reading from `pinned_in`, `pinned_ple`, or `pinned_mrope`
    /// before the CPU writes new data into those host-pinned staging buffers.
    pub fn wait_pinned_uploads(&self) -> Result<()> {
        if self.pinned_upload_pending.swap(false, Ordering::AcqRel) {
            self.backend.sync_event(self.pinned_upload_done)?;
        }
        Ok(())
    }

    /// Records `pinned_upload_done` on `stream` right after queuing async H2D copies from
    /// `pinned_in` / `pinned_ple` / `pinned_mrope`.
    pub fn mark_pinned_uploads(&self, stream: Stream) -> Result<()> {
        self.backend.record_event(self.pinned_upload_done, stream)?;
        self.pinned_upload_pending.store(true, Ordering::Release);
        Ok(())
    }
}

impl<B: ComputeBackend> Drop for Qwen4Scratch<B> {
    fn drop(&mut self) {
        let _ = self.wait_pinned_uploads();
        let _ = self.backend.destroy_event(self.pinned_upload_done);
        if self.owns_arena {
            let _ = self.backend.free_device(self.arena);
        }
        let _ = self.backend.free_pinned(self.pinned_in);
        let _ = self.backend.free_pinned(self.pinned_ple);
        let _ = self.backend.free_pinned(self.pinned_route);
        let _ = self.backend.free_pinned(self.pinned_desc);
        for pb in self.prefill_desc_pinned {
            let _ = self.backend.free_pinned(pb);
        }
        let _ = self.backend.free_pinned(self.pinned_mrope);
    }
}

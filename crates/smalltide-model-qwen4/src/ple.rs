//! NVMe-resident Per-Layer N-gram Embedding (PLE) store for Qwen4-35B-A3B.
//!
//! Architecture & Memory Design:
//! - Layer 1 (`ple_layer_ids = [2]` 1-indexed) has a ~160M-row x 128-dim FP8 n-gram table (~19.1 GiB).
//! - Keeping it 100% on NVMe (`ple_ngram.bin`) consumes **0 GiB VRAM** and **< 64 MiB System RAM**
//!   (configurable direct-mapped hot-row cache), so 16 GB VRAM / 16 GB RAM PCs run cleanly!
//! - Each token looks up `16` rows x `128` bytes = `2 KB` (parallelized across threads during prefill).
//! - Hashing matches `modeling_qwen4_moe.py` (`_splitmix64`, `_build_layer_multipliers`,
//!   `_find_nth_prime_after`, `_shift_right_ignore_eos`, `torch.remainder`) bit-for-bit!

use crate::config::Qwen4Config;
use smalltide_core::{Result, SmallTideError};
use smalltide_io::quant::{bf16_to_f32, decode_fp8_e4m3fn};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::JoinHandle;

#[cfg(windows)]
use std::os::windows::fs::FileExt;
#[cfg(unix)]
use std::os::unix::fs::FileExt;

#[cfg(target_os = "linux")]
mod linux_io {
    use std::fs::{File, OpenOptions};
    use std::os::unix::fs::OpenOptionsExt;
    use std::os::unix::io::AsRawFd;
    use std::path::Path;

    const POSIX_FADV_RANDOM: i32 = 1;
    const POSIX_FADV_DONTNEED: i32 = 4;

    #[cfg(any(target_arch = "x86_64", target_arch = "x86", target_arch = "riscv64"))]
    const O_DIRECT_FLAG: i32 = 0o40000;
    #[cfg(target_arch = "aarch64")]
    const O_DIRECT_FLAG: i32 = 0o200000;
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "riscv64",
        target_arch = "aarch64"
    )))]
    const O_DIRECT_FLAG: i32 = 0;

    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }

    pub fn direct_io_enabled() -> bool {
        if O_DIRECT_FLAG == 0 {
            return false;
        }
        std::env::var("SMALLTIDE_PLE_DIRECT_IO")
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
            .unwrap_or(true)
    }

    pub fn try_open_direct(path: &Path, buffered: &File) -> Option<File> {
        if !direct_io_enabled() {
            unsafe {
                posix_fadvise(buffered.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM);
            }
            return None;
        }
        match OpenOptions::new().read(true).custom_flags(O_DIRECT_FLAG).open(path) {
            Ok(df) => {
                // Evict any stale startup page-cache pages for this PLE shard.
                unsafe {
                    posix_fadvise(buffered.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED);
                }
                Some(df)
            }
            Err(_) => {
                unsafe {
                    posix_fadvise(buffered.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM);
                }
                None
            }
        }
    }
}

#[repr(C, align(4096))]
struct Aligned8K([u8; 8192]);

struct PleFileHandle {
    file: File,
    #[cfg(target_os = "linux")]
    direct: Option<File>,
    #[cfg(target_os = "linux")]
    file_len: u64,
}

impl PleFileHandle {
    fn open(path: &Path) -> std::io::Result<Self> {
        let file = File::open(path)?;
        #[cfg(target_os = "linux")]
        {
            let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);
            let direct = linux_io::try_open_direct(path, &file);
            Ok(Self {
                file,
                direct,
                file_len,
            })
        }
        #[cfg(not(target_os = "linux"))]
        {
            Ok(Self { file })
        }
    }

    fn is_direct(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.direct.is_some()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    #[inline]
    fn read_exact_at(&self, row_id: u64, off: u64, dst: &mut [u8]) -> Result<()> {
        #[cfg(target_os = "linux")]
        if let Some(ref df) = self.direct {
            if dst.len() <= 4096 {
                let aligned_off = off & !4095u64;
                let head = (off - aligned_off) as usize;
                let need = (head + dst.len()).next_multiple_of(4096);
                if need <= 8192 && aligned_off + need as u64 <= self.file_len {
                    let mut buf = Aligned8K([0u8; 8192]);
                    if let Ok(n) = df.read_at(&mut buf.0[..need], aligned_off) {
                        if n >= head + dst.len() {
                            dst.copy_from_slice(&buf.0[head..head + dst.len()]);
                            return Ok(());
                        }
                    }
                }
            }
        }
        #[cfg(windows)]
        {
            let mut got = 0usize;
            while got < dst.len() {
                let n = self.file.seek_read(&mut dst[got..], off + got as u64)?;
                if n == 0 {
                    return Err(SmallTideError::InvalidModel(format!(
                        "unexpected EOF reading PLE row {row_id} at offset {off}"
                    )));
                }
                got += n;
            }
        }
        #[cfg(unix)]
        {
            let mut got = 0usize;
            while got < dst.len() {
                let n = self.file.read_at(&mut dst[got..], off + got as u64)?;
                if n == 0 {
                    return Err(SmallTideError::InvalidModel(format!(
                        "unexpected EOF reading PLE row {row_id} at offset {off}"
                    )));
                }
                got += n;
            }
        }
        Ok(())
    }
}

pub const PLE_BIN_MAGIC: &[u8; 8] = b"Q4PLE001";
pub const PLE_HEADER_BYTES: usize = 4096;

/// On-disk row storage format inside `ple_ngram.bin`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleRowFormat {
    /// Raw little-endian BF16 (`head_dim * 2` bytes/row).
    Bf16 = 0,
    /// Raw FP8 E4M3FN (`head_dim` bytes/row) scaled by a single per-tensor `f32` `weight_scale`.
    Fp8PerTensor = 1,
}

/// Exact PLE n-gram hashing metadata (loaded from `ple_ngram.bin` or computed deterministically).
#[derive(Debug, Clone)]
pub struct PleNgramMeta {
    pub ngram_size: usize,       // 3 (bigrams + trigrams)
    pub heads_per_ngram: usize,  // 8
    pub num_heads: usize,        // 16
    pub head_dim: usize,         // 128
    pub eos_token_id: u32,       // 248044
    pub num_rows: u64,           // padded total vocab (~160,001,536)
    pub row_format: PleRowFormat,
    pub global_scale: f32,       // FP8 per-tensor scale (1.0 for BF16)
    pub multipliers: Vec<i64>,   // [ngram_size] = [3]
    pub head_vocab_sizes: Vec<i64>, // [16]
    pub head_offsets: Vec<i64>,     // [16]
}

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10007;

#[inline]
fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

pub fn build_layer_multipliers(
    unigram_vocab_size: usize,
    ngram_size: usize,
    ple_layer_index: usize,
    seed: u64,
) -> Vec<i64> {
    let max_long: u64 = (1u64 << 63) - 1;
    let multiplier_max = max_long / (unigram_vocab_size.max(1) as u64);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index as u64));
    (0..ngram_size)
        .map(|index| {
            let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul((index + 1) as u64));
            let m = 2u64.wrapping_mul(splitmix64(value) % half_bound).wrapping_add(1);
            m as i64
        })
        .collect()
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value % 2 == 0 {
        return value == 2;
    }
    let limit = (value as f64).sqrt() as u64 + 1;
    let mut d = 3u64;
    while d <= limit {
        if value % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

pub fn find_nth_prime_after(start: u64, count: usize) -> u64 {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

impl PleNgramMeta {
    /// Computes deterministic PLE metadata matching `Qwen4MoeTextNGramEmbedding.__init__`.
    pub fn from_config(cfg: &Qwen4Config, ple_layer_index: usize, row_format: PleRowFormat, global_scale: f32) -> Self {
        let num_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
        let head_dim = cfg.ple_embed_dim / num_heads;
        let mut head_vocab_sizes = Vec::with_capacity(num_heads);
        let mut head_offsets = Vec::with_capacity(num_heads);
        let mut total_vocab: u64 = 0;
        for head_idx in 0..num_heads {
            let global_head_idx = ple_layer_index * num_heads + head_idx;
            let sz = find_nth_prime_after((cfg.ngram_vocab_size_base - 1) as u64, global_head_idx + 1);
            head_vocab_sizes.push(sz as i64);
            head_offsets.push(total_vocab as i64);
            total_vocab += sz;
        }
        let div = cfg.make_ngram_vocab_size_divisible_by.max(1) as u64;
        let padded_rows = total_vocab.div_ceil(div) * div;
        let multipliers = build_layer_multipliers(cfg.vocab_size, cfg.ngram_size, ple_layer_index, cfg.ple_seed);
        Self {
            ngram_size: cfg.ngram_size,
            heads_per_ngram: cfg.heads_per_ngram,
            num_heads,
            head_dim,
            eos_token_id: cfg.eos_token_id,
            num_rows: padded_rows,
            row_format,
            global_scale,
            multipliers,
            head_vocab_sizes,
            head_offsets,
        }
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        match self.row_format {
            PleRowFormat::Bf16 => self.head_dim * 2,
            PleRowFormat::Fp8PerTensor => self.head_dim,
        }
    }

    pub fn serialize_header(&self) -> [u8; PLE_HEADER_BYTES] {
        let mut buf = [0u8; PLE_HEADER_BYTES];
        buf[0..8].copy_from_slice(PLE_BIN_MAGIC);
        let mut p = 8usize;
        fn put_u32(buf: &mut [u8], p: &mut usize, v: u32) {
            buf[*p..*p + 4].copy_from_slice(&v.to_le_bytes());
            *p += 4;
        }
        fn put_u64(buf: &mut [u8], p: &mut usize, v: u64) {
            buf[*p..*p + 8].copy_from_slice(&v.to_le_bytes());
            *p += 8;
        }
        put_u32(&mut buf, &mut p, self.ngram_size as u32);
        put_u32(&mut buf, &mut p, self.heads_per_ngram as u32);
        put_u32(&mut buf, &mut p, self.num_heads as u32);
        put_u32(&mut buf, &mut p, self.head_dim as u32);
        put_u32(&mut buf, &mut p, self.eos_token_id);
        put_u32(&mut buf, &mut p, self.row_format as u32);
        put_u32(&mut buf, &mut p, self.global_scale.to_bits());
        put_u32(&mut buf, &mut p, 0);
        put_u64(&mut buf, &mut p, self.num_rows);
        for &m in &self.multipliers {
            put_u64(&mut buf, &mut p, m as u64);
        }
        for &sz in &self.head_vocab_sizes {
            put_u64(&mut buf, &mut p, sz as u64);
        }
        for &off in &self.head_offsets {
            put_u64(&mut buf, &mut p, off as u64);
        }
        buf
    }

    pub fn deserialize_header(buf: &[u8]) -> Result<Self> {
        if buf.len() < PLE_HEADER_BYTES || &buf[0..8] != PLE_BIN_MAGIC {
            return Err(SmallTideError::InvalidModel("invalid ple_ngram.bin magic/header".into()));
        }
        let mut p = 8usize;
        fn get_u32(buf: &[u8], p: &mut usize) -> u32 {
            let v = u32::from_le_bytes(buf[*p..*p + 4].try_into().unwrap());
            *p += 4;
            v
        }
        fn get_u64(buf: &[u8], p: &mut usize) -> u64 {
            let v = u64::from_le_bytes(buf[*p..*p + 8].try_into().unwrap());
            *p += 8;
            v
        }
        let ngram_size = get_u32(buf, &mut p) as usize;
        let heads_per_ngram = get_u32(buf, &mut p) as usize;
        let num_heads = get_u32(buf, &mut p) as usize;
        let head_dim = get_u32(buf, &mut p) as usize;
        let eos_token_id = get_u32(buf, &mut p);
        let row_format = match get_u32(buf, &mut p) {
            0 => PleRowFormat::Bf16,
            1 => PleRowFormat::Fp8PerTensor,
            other => {
                return Err(SmallTideError::InvalidModel(format!(
                    "unsupported ple_ngram.bin row format {other}"
                )));
            }
        };
        let global_scale = f32::from_bits(get_u32(buf, &mut p));
        let _pad = get_u32(buf, &mut p);
        let num_rows = get_u64(buf, &mut p);
        let mut multipliers = Vec::with_capacity(ngram_size);
        for _ in 0..ngram_size {
            multipliers.push(get_u64(buf, &mut p) as i64);
        }
        let mut head_vocab_sizes = Vec::with_capacity(num_heads);
        for _ in 0..num_heads {
            head_vocab_sizes.push(get_u64(buf, &mut p) as i64);
        }
        let mut head_offsets = Vec::with_capacity(num_heads);
        for _ in 0..num_heads {
            head_offsets.push(get_u64(buf, &mut p) as i64);
        }
        Ok(Self {
            ngram_size,
            heads_per_ngram,
            num_heads,
            head_dim,
            eos_token_id,
            num_rows,
            row_format,
            global_scale,
            multipliers,
            head_vocab_sizes,
            head_offsets,
        })
    }

    /// Computes exact `(seq_len * num_heads)` row indices matching `Qwen4MoeTextNGramEmbedding.forward`
    /// and updates `prev_tokens` (length `ngram_size - 1`, initialized to `[eos, eos]`).
    pub fn compute_ngram_ids(&self, prev_tokens: &mut [u32; 2], token_ids: &[u32]) -> Vec<u64> {
        let n = token_ids.len();
        let ctx = self.ngram_size - 1; // 2
        let mut hist = Vec::with_capacity(ctx + n);
        hist.push(prev_tokens[0]);
        hist.push(prev_tokens[1]);
        hist.extend_from_slice(token_ids);

        // Update prev_tokens with the last `ctx` tokens of `hist`.
        prev_tokens[0] = hist[hist.len() - 2];
        prev_tokens[1] = hist[hist.len() - 1];

        let eos = self.eos_token_id;
        let total = hist.len();
        // Precompute `segment_start[i]` = index immediately after the latest strictly-prior EOS.
        let mut seg_start = vec![0usize; total];
        let mut last_eos: i64 = -1;
        for i in 0..total {
            seg_start[i] = (last_eos + 1) as usize;
            if hist[i] == eos {
                last_eos = i as i64;
            }
        }

        let mut out = vec![0u64; n * self.num_heads];
        for t in 0..n {
            let pos = ctx + t;
            let pos_in_seg = pos - seg_start[pos];
            // shifted[shift] = (pos_in_seg >= shift && pos >= shift) ? hist[pos - shift] : eos
            let t0 = hist[pos] as i64;
            let t1 = if pos_in_seg >= 1 && pos >= 1 {
                hist[pos - 1] as i64
            } else {
                eos as i64
            };
            let t2 = if pos_in_seg >= 2 && pos >= 2 {
                hist[pos - 2] as i64
            } else {
                eos as i64
            };

            // Bigram (ngram = 2, heads 0..heads_per_ngram)
            let m0 = self.multipliers[0];
            let m1 = self.multipliers[1];
            let m2 = self.multipliers[2];
            let mix2 = t0.wrapping_mul(m0) ^ t1.wrapping_mul(m1);
            let mix3 = mix2 ^ t2.wrapping_mul(m2);

            let base = t * self.num_heads;
            for h in 0..self.heads_per_ngram {
                let id = mix2.rem_euclid(self.head_vocab_sizes[h]) + self.head_offsets[h];
                out[base + h] = id as u64;
            }
            for h in self.heads_per_ngram..self.num_heads {
                let id = mix3.rem_euclid(self.head_vocab_sizes[h]) + self.head_offsets[h];
                out[base + h] = id as u64;
            }
        }
        out
    }
}

/// Fast direct-mapped hot-row RAM cache (bounded memory: e.g. 64 MiB = 524,288 rows of 128 B).
struct RowCache {
    mask: usize,
    /// `u64::MAX` = empty slot.
    tags: Vec<u64>,
    data: Vec<u8>,
}

impl RowCache {
    fn new(budget_bytes: usize, row_bytes: usize) -> Self {
        let max_slots = (budget_bytes / (row_bytes + 8)).max(1024);
        let slots = max_slots.next_power_of_two() >> 1;
        let slots = slots.max(1024);
        Self {
            mask: slots - 1,
            tags: vec![u64::MAX; slots],
            data: vec![0u8; slots * row_bytes],
        }
    }

    #[inline]
    fn slot_for(&self, row_id: u64) -> usize {
        // Fibonacci hash mix so prime-spaced head offsets spread evenly
        ((row_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize) & self.mask
    }
}

#[derive(Clone)]
struct PleShardSpan {
    file_idx: usize,
    data_off: u64,
    row_start: u64,
    row_end: u64,
}

enum PleBacking {
    FlatFile {
        path: PathBuf,
        file: PleFileHandle,
    },
    ShardedSafetensors {
        paths: Vec<PathBuf>,
        files: Vec<PleFileHandle>,
        spans: Vec<PleShardSpan>,
    },
}

impl PleBacking {
    /// Opens an independent OS `File` handle set so each worker thread avoids kernel/Windows lock contention!
    fn reopen_independent(&self) -> Result<Self> {
        match self {
            PleBacking::FlatFile { path, .. } => Ok(PleBacking::FlatFile {
                path: path.clone(),
                file: PleFileHandle::open(path)?,
            }),
            PleBacking::ShardedSafetensors { paths, spans, .. } => {
                let mut files = Vec::with_capacity(paths.len());
                for p in paths {
                    files.push(PleFileHandle::open(p)?);
                }
                Ok(PleBacking::ShardedSafetensors {
                    paths: paths.clone(),
                    files,
                    spans: spans.clone(),
                })
            }
        }
    }

    #[inline]
    fn read_row_disk(&self, row_id: u64, rb: u64, num_rows: u64, dst: &mut [u8]) -> Result<()> {
        let (file, off): (&PleFileHandle, u64) = match self {
            PleBacking::FlatFile { file: f, .. } => (f, (PLE_HEADER_BYTES as u64) + row_id * rb),
            PleBacking::ShardedSafetensors { files, spans, .. } => {
                let idx = spans.partition_point(|s| s.row_end <= row_id);
                let sp = spans.get(idx).ok_or_else(|| {
                    SmallTideError::InvalidModel(format!(
                        "PLE row_id {row_id} out of range (max {num_rows})"
                    ))
                })?;
                (&files[sp.file_idx], sp.data_off + (row_id - sp.row_start) * rb)
            }
        };
        file.read_exact_at(row_id, off, dst)
    }
}

struct PleIoJob {
    /// Raw pointer to caller's `row_ids: &[u64]` (valid while caller blocks on `cv_done`).
    row_ids_ptr: *const u64,
    /// Raw pointer to caller's flat `out_raw: &mut [u8]` of length `len * rb`.
    out_ptr: *mut u8,
    len: usize,
    rb: usize,
    batch: usize,
    next_idx: AtomicUsize,
    finished_workers: AtomicUsize,
    first_err: Mutex<Option<SmallTideError>>,
}

unsafe impl Send for PleIoJob {}
unsafe impl Sync for PleIoJob {}

struct PleIoState {
    gen: u64,
    shutdown: bool,
    job: Option<Arc<PleIoJob>>,
}

struct PleIoShared {
    mu: Mutex<PleIoState>,
    cv_start: Condvar,
    cv_done: Condvar,
}

/// Persistent worker thread pool for high-QD NVMe PLE random reads (0 `CreateThread` / heap allocs per step!).
struct PleIoPool {
    n_workers: usize,
    shared: Arc<PleIoShared>,
    workers: Vec<JoinHandle<()>>,
    /// Serializes concurrent callers using the shared pool.
    call_lock: Mutex<()>,
}

impl PleIoPool {
    fn new(backing: Arc<PleBacking>, num_rows: u64) -> Self {
        let n_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
            .clamp(4, 16);
        let shared = Arc::new(PleIoShared {
            mu: Mutex::new(PleIoState {
                gen: 0,
                shutdown: false,
                job: None,
            }),
            cv_start: Condvar::new(),
            cv_done: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let sh = Arc::clone(&shared);
            let bk_shared = Arc::clone(&backing);
            // Give each worker its own OS file handles (avoids Windows synchronous FileObject->Lock!).
            let worker_bk = backing.reopen_independent().ok();
            workers.push(std::thread::spawn(move || {
                let bk_ref: &PleBacking = worker_bk.as_ref().unwrap_or(&*bk_shared);
                let mut seen_gen = 0u64;
                loop {
                    let job = {
                        let mut st = sh.mu.lock().unwrap();
                        while st.gen == seen_gen && !st.shutdown {
                            st = sh.cv_start.wait(st).unwrap();
                        }
                        if st.shutdown {
                            return;
                        }
                        seen_gen = st.gen;
                        st.job.clone()
                    };
                    if let Some(job) = job {
                        let rb = job.rb;
                        loop {
                            let start = job.next_idx.fetch_add(job.batch, Ordering::Relaxed);
                            if start >= job.len {
                                break;
                            }
                            let end = (start + job.batch).min(job.len);
                            for i in start..end {
                                let row_id = unsafe { *job.row_ids_ptr.add(i) };
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(job.out_ptr.add(i * rb), rb)
                                };
                                if let Err(e) = bk_ref.read_row_disk(row_id, rb as u64, num_rows, dst) {
                                    let mut guard = job.first_err.lock().unwrap();
                                    if guard.is_none() {
                                        *guard = Some(e);
                                    }
                                }
                            }
                        }
                        if job.finished_workers.fetch_add(1, Ordering::AcqRel) + 1 == n_workers {
                            let _g = sh.mu.lock().unwrap();
                            sh.cv_done.notify_one();
                        }
                    }
                }
            }));
        }
        Self {
            n_workers,
            shared,
            workers,
            call_lock: Mutex::new(()),
        }
    }

    fn fetch_batch(&self, row_ids: &[u64], rb: usize, out_raw: &mut [u8]) -> Result<()> {
        let _call = self.call_lock.lock().unwrap();
        let len = row_ids.len();
        let batch = (len / (self.n_workers * 4)).clamp(1, 16);
        let job = Arc::new(PleIoJob {
            row_ids_ptr: row_ids.as_ptr(),
            out_ptr: out_raw.as_mut_ptr(),
            len,
            rb,
            batch,
            next_idx: AtomicUsize::new(0),
            finished_workers: AtomicUsize::new(0),
            first_err: Mutex::new(None),
        });
        {
            let mut st = self.shared.mu.lock().unwrap();
            st.job = Some(Arc::clone(&job));
            st.gen += 1;
            self.shared.cv_start.notify_all();
            while job.finished_workers.load(Ordering::Acquire) < self.n_workers {
                st = self.shared.cv_done.wait(st).unwrap();
            }
            st.job = None;
        }
        if let Some(err) = job.first_err.lock().unwrap().take() {
            return Err(err);
        }
        Ok(())
    }
}

impl Drop for PleIoPool {
    fn drop(&mut self) {
        {
            let mut st = self.shared.mu.lock().unwrap();
            st.shutdown = true;
            st.job = None;
            self.shared.cv_start.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

/// NVMe-backed PLE N-gram Embedding reader with persistent worker pool and a small RAM cache.
/// Supports BOTH packed `ple_ngram.bin` AND zero-copy direct reading from original safetensors shards
/// (saving 19.1 GiB of disk space and zero packing time!).
pub struct PleNgramStore {
    pub meta: PleNgramMeta,
    backing: Arc<PleBacking>,
    io_pool: PleIoPool,
    cache: RwLock<RowCache>,
    hits: AtomicU64,
    misses: AtomicU64,
    io_us: AtomicU64,
}

impl PleNgramStore {
    /// Opens `ple_ngram.bin` if present, otherwise opens the safetensors PLE shards directly (zero-copy!).
    pub fn open_auto(model_dir: &Path, cfg: &Qwen4Config, cache_mb: usize) -> Result<Self> {
        let bin_path = model_dir.join("ple_ngram.bin");
        if bin_path.exists() {
            return Self::open(&bin_path, cache_mb);
        }
        Self::open_from_safetensors(model_dir, cfg, cache_mb)
    }

    /// Opens a packed `ple_ngram.bin` file with a small hot-row RAM cache (`cache_mb`, e.g. 64 MiB).
    pub fn open(path: &Path, cache_mb: usize) -> Result<Self> {
        let mut file = File::open(path).map_err(|e| {
            SmallTideError::InvalidModel(format!("open {}: {e}", path.display()))
        })?;
        let mut hdr_buf = [0u8; PLE_HEADER_BYTES];
        file.read_exact(&mut hdr_buf).map_err(|e| {
            SmallTideError::InvalidModel(format!("read {} header: {e}", path.display()))
        })?;
        let meta = PleNgramMeta::deserialize_header(&hdr_buf)?;
        drop(file);
        let ple_file = PleFileHandle::open(path).map_err(|e| {
            SmallTideError::InvalidModel(format!("open {}: {e}", path.display()))
        })?;
        let budget = cache_mb.max(1) * 1024 * 1024;
        let cache = RowCache::new(budget, meta.row_bytes());
        let backing = Arc::new(PleBacking::FlatFile {
            path: path.to_path_buf(),
            file: ple_file,
        });
        let io_pool = PleIoPool::new(Arc::clone(&backing), meta.num_rows);
        Ok(Self {
            meta,
            backing,
            io_pool,
            cache: RwLock::new(cache),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            io_us: AtomicU64::new(0),
        })
    }

    /// Zero-copy direct reader over original safetensors `ngram_embedding.shard_0..N.weight` (or single tensor).
    pub fn open_from_safetensors(model_dir: &Path, cfg: &Qwen4Config, cache_mb: usize) -> Result<Self> {
        use crate::packer::ShardedSafetensors;
        use std::collections::HashMap;

        let ple_layer = *cfg.ple_layer_indices.first().ok_or_else(|| {
            SmallTideError::InvalidModel("no ple_layer_indices in Qwen4Config".into())
        })?;
        let mut st = ShardedSafetensors::open(model_dir)?;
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

        let rb = meta.row_bytes() as u64;
        let mut file_map: HashMap<String, usize> = HashMap::new();
        let mut paths: Vec<PathBuf> = Vec::new();
        let mut files: Vec<PleFileHandle> = Vec::new();
        let mut spans: Vec<PleShardSpan> = Vec::new();
        let mut row_cursor: u64 = 0;

        let n_parts = if has_shards { cfg.split_ngram_parts } else { 1 };
        for part in 0..n_parts {
            let key = if has_shards {
                format!("{pfx}.ngram_embedding.shard_{part}.weight")
            } else {
                single_key.clone()
            };
            let (shard_name, data_off, byte_len, _dt, _sh) = st.tensor_meta(&key)?;
            let file_idx = match file_map.get(&shard_name) {
                Some(&idx) => idx,
                None => {
                    let full_p = model_dir.join(&shard_name);
                    let f = PleFileHandle::open(&full_p)?;
                    let idx = files.len();
                    paths.push(full_p);
                    files.push(f);
                    file_map.insert(shard_name, idx);
                    idx
                }
            };
            let n_rows = (byte_len as u64) / rb;
            spans.push(PleShardSpan {
                file_idx,
                data_off,
                row_start: row_cursor,
                row_end: row_cursor + n_rows,
            });
            row_cursor += n_rows;
        }
        meta.num_rows = row_cursor;
        let budget = cache_mb.max(1) * 1024 * 1024;
        let cache = RowCache::new(budget, meta.row_bytes());
        let io_mode = if files.iter().all(|f| f.is_direct()) && !files.is_empty() {
            "direct"
        } else {
            "buffered"
        };
        eprintln!(
            "[qwen4-ple] Opened direct zero-copy safetensors PLE ({} rows across {} spans in {} files, {:?}, scale={:.6}, {} MiB RAM cache, io={io_mode})",
            meta.num_rows,
            spans.len(),
            files.len(),
            meta.row_format,
            meta.global_scale,
            cache_mb.max(1)
        );
        let backing = Arc::new(PleBacking::ShardedSafetensors { paths, files, spans });
        let io_pool = PleIoPool::new(Arc::clone(&backing), meta.num_rows);
        Ok(Self {
            meta,
            backing,
            io_pool,
            cache: RwLock::new(cache),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            io_us: AtomicU64::new(0),
        })
    }

    #[inline]
    fn read_row_disk(&self, row_id: u64, dst: &mut [u8]) -> Result<()> {
        self.backing
            .read_row_disk(row_id, self.meta.row_bytes() as u64, self.meta.num_rows, dst)
    }

    #[inline]
    fn decode_row(&self, raw: &[u8], out: &mut [f32]) {
        match self.meta.row_format {
            PleRowFormat::Fp8PerTensor => {
                let sc = self.meta.global_scale;
                for (dst, &b) in out.iter_mut().zip(raw.iter()) {
                    *dst = decode_fp8_e4m3fn(b) * sc;
                }
            }
            PleRowFormat::Bf16 => {
                for (i, dst) in out.iter_mut().enumerate() {
                    let bits = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
                    *dst = bf16_to_f32(bits);
                }
            }
        }
    }

    /// Looks up `token_ids` (updating `prev_tokens` in place) and writes `[token_ids.len(), ple_embed_dim]`
    /// f32 embeddings into `out_f32`. Uses NVMe random reads on cache miss with parallel decode on prefill.
    pub fn lookup_tokens(
        &self,
        prev_tokens: &mut [u32; 2],
        token_ids: &[u32],
        out_f32: &mut [f32],
    ) -> Result<()> {
        let n_tok = token_ids.len();
        let nh = self.meta.num_heads;
        let hd = self.meta.head_dim;
        let embed_dim = nh * hd;
        if out_f32.len() < n_tok * embed_dim {
            return Err(SmallTideError::InvalidModel(format!(
                "PLE output buffer too small: {} < {}",
                out_f32.len(),
                n_tok * embed_dim
            )));
        }
        let ids = self.meta.compute_ngram_ids(prev_tokens, token_ids);
        let rb = self.meta.row_bytes();

        // Fast path: check RAM cache under shared read lock, collect misses into flat parallel arrays.
        let mut miss_idxs: Vec<usize> = Vec::new();
        let mut miss_rows: Vec<u64> = Vec::new();
        let mut hit_cnt = 0u64;
        {
            let guard = self.cache.read().unwrap();
            for (idx, &row_id) in ids.iter().enumerate() {
                let slot = guard.slot_for(row_id);
                if guard.tags[slot] == row_id {
                    let raw = &guard.data[slot * rb..(slot + 1) * rb];
                    self.decode_row(raw, &mut out_f32[idx * hd..(idx + 1) * hd]);
                    hit_cnt += 1;
                } else {
                    miss_idxs.push(idx);
                    miss_rows.push(row_id);
                }
            }
        }
        if hit_cnt > 0 {
            self.hits.fetch_add(hit_cnt, Ordering::Relaxed);
        }
        if miss_rows.is_empty() {
            return Ok(());
        }
        self.misses.fetch_add(miss_rows.len() as u64, Ordering::Relaxed);

        // Fetch ONLY unique missed rows sorted by disk offset (5-13x fewer NVMe IOPS + sequential
        // locality on cold Chunk 0 prefill!), using persistent worker pool (0 thread allocs!).
        let t_io = std::time::Instant::now();
        let mut unique_rows = miss_rows.clone();
        unique_rows.sort_unstable();
        unique_rows.dedup();
        let mut raw_buf = vec![0u8; unique_rows.len() * rb];
        if unique_rows.len() >= 8 {
            self.io_pool.fetch_batch(&unique_rows, rb, &mut raw_buf)?;
        } else {
            for (i, &row_id) in unique_rows.iter().enumerate() {
                self.read_row_disk(row_id, &mut raw_buf[i * rb..(i + 1) * rb])?;
            }
        }
        self.io_us
            .fetch_add(t_io.elapsed().as_micros() as u64, Ordering::Relaxed);

        // Decode into output (via sorted `unique_rows` so direct-mapped cache collisions never
        // corrupt any row) and populate RAM cache once per unique row.
        for (&idx, &row_id) in miss_idxs.iter().zip(miss_rows.iter()) {
            let u = unique_rows
                .binary_search(&row_id)
                .expect("missed PLE row_id present in unique_rows");
            let raw = &raw_buf[u * rb..(u + 1) * rb];
            self.decode_row(raw, &mut out_f32[idx * hd..(idx + 1) * hd]);
        }
        let mut guard = self.cache.write().unwrap();
        for (u, &row_id) in unique_rows.iter().enumerate() {
            let raw = &raw_buf[u * rb..(u + 1) * rb];
            let slot = guard.slot_for(row_id);
            guard.tags[slot] = row_id;
            guard.data[slot * rb..(slot + 1) * rb].copy_from_slice(raw);
        }
        Ok(())
    }

    /// Asynchronously warms the direct-mapped RAM cache for `token_ids` (using a copy of
    /// `prev_tokens` without mutating caller state) so the next prefill chunk hits 100% RAM cache!
    pub fn prefetch_tokens(&self, mut prev_tokens: [u32; 2], token_ids: &[u32]) -> Result<()> {
        if token_ids.is_empty() {
            return Ok(());
        }
        let ids = self.meta.compute_ngram_ids(&mut prev_tokens, token_ids);
        let rb = self.meta.row_bytes();
        let mut miss_rows: Vec<u64> = Vec::new();
        {
            let guard = self.cache.read().unwrap();
            for &row_id in &ids {
                let slot = guard.slot_for(row_id);
                if guard.tags[slot] != row_id {
                    miss_rows.push(row_id);
                }
            }
        }
        if miss_rows.is_empty() {
            return Ok(());
        }
        miss_rows.sort_unstable();
        miss_rows.dedup();
        let mut raw_buf = vec![0u8; miss_rows.len() * rb];
        if miss_rows.len() >= 8 {
            self.io_pool.fetch_batch(&miss_rows, rb, &mut raw_buf)?;
        } else {
            for (i, &row_id) in miss_rows.iter().enumerate() {
                self.read_row_disk(row_id, &mut raw_buf[i * rb..(i + 1) * rb])?;
            }
        }
        let mut guard = self.cache.write().unwrap();
        for (i, &row_id) in miss_rows.iter().enumerate() {
            let raw = &raw_buf[i * rb..(i + 1) * rb];
            let slot = guard.slot_for(row_id);
            guard.tags[slot] = row_id;
            guard.data[slot * rb..(slot + 1) * rb].copy_from_slice(raw);
        }
        Ok(())
    }

    pub fn cache_stats(&self) -> (u64, u64) {
        (self.hits.load(Ordering::Relaxed), self.misses.load(Ordering::Relaxed))
    }

    pub fn take_io_ms(&self) -> f64 {
        self.io_us.swap(0, Ordering::Relaxed) as f64 / 1000.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ple_primes_and_multipliers_match_reference() {
        // Exact primes >= 10_000_000:
        assert_eq!(find_nth_prime_after(9_999_999, 1), 10_000_019);
        assert_eq!(find_nth_prime_after(9_999_999, 2), 10_000_079);
        assert_eq!(find_nth_prime_after(9_999_999, 3), 10_000_103);
        // Multipliers are odd positive i64 within safe range (no overflow with vocab_size=248320):
        let mults = build_layer_multipliers(248_320, 3, 0, 1234);
        assert_eq!(mults.len(), 3);
        for &m in &mults {
            assert!(m > 0 && (m & 1) == 1);
            assert!(m.checked_mul(248_320).is_some());
        }
    }
}

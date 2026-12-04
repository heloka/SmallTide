//! Pure-Rust EXL3 (QTIP Trellis 4bpw + 128-pt Sylvester Hadamard) reference & fast CPU matvec.
//!
//! Uses a precomputed 65536-entry `f32` LUT (256 KiB, L2-resident on modern x86-64 CPUs) so
//! cold Tier-2 RAM expert misses can also be executed directly on CPU cores without copying
//! 12 MiB weight slabs over PCIe.

use std::sync::{
    atomic::{AtomicU64, AtomicUsize, Ordering},
    Arc, Condvar, Mutex, OnceLock,
};

/// EXL3 procedural codebook selector (matches `exl3_ops.cuh`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Exl3Codebook {
    /// Default 3INST codebook (`w * 89226354 + 64248484`).
    Inst3 = 0,
    /// MCG codebook (`w * 0xCBAC1FED`, used by Mia-AiLab / TR3 GLM-5.3-Flash 4bpw).
    Mcg = 1,
    /// MUL1 codebook (`w * 0x83DCD12D`).
    Mul1 = 2,
}

impl Exl3Codebook {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Mcg,
            2 => Self::Mul1,
            _ => Self::Inst3,
        }
    }
}

/// Exact IEEE-754 binary16 (FP16) bits -> `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let s = ((bits as u32) & 0x8000) << 16;
    let e = ((bits as u32) >> 10) & 0x1F;
    let m = (bits as u32) & 0x03FF;
    if e == 0 {
        if m == 0 {
            f32::from_bits(s)
        } else {
            let mut mant = m;
            let mut exp = 127i32 - 14;
            while (mant & 0x0400) == 0 {
                mant <<= 1;
                exp -= 1;
            }
            mant &= 0x03FF;
            f32::from_bits(s | ((exp as u32) << 23) | (mant << 13))
        }
    } else if e == 31 {
        f32::from_bits(s | 0x7F80_0000 | (m << 13))
    } else {
        f32::from_bits(s | ((e + 112) << 23) | (m << 13))
    }
}

/// Exact `f32` -> IEEE-754 binary16 (round-to-nearest-even), used to mirror `__hadd` in `codebook.cuh`.
#[inline]
pub fn f32_to_f16_rne(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = b & 0x007F_FFFF;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - exp);
        let round = (m >> 12) & 1;
        let sticky = (m & 0x0FFF) != 0;
        let mut r = (m >> 13) as u16;
        if round != 0 && (sticky || (r & 1) != 0) {
            r += 1;
        }
        sign | r
    } else if exp >= 31 {
        if exp == 143 && mant != 0 {
            sign | 0x7E00 | ((mant >> 13) as u16)
        } else {
            sign | 0x7C00
        }
    } else {
        let round = (mant >> 12) & 1;
        let sticky = (mant & 0x0FFF) != 0;
        let mut r = ((exp as u32) << 10) | (mant >> 13);
        if round != 0 && (sticky || (r & 1) != 0) {
            r += 1;
        }
        sign | (r as u16)
    }
}

fn build_lut(cb: Exl3Codebook) -> Box<[f32; 65536]> {
    let mut lut = Box::new([0.0f32; 65536]);
    for idx in 0..65536u32 {
        let val = match cb {
            Exl3Codebook::Inst3 => {
                let mut x = idx.wrapping_mul(89_226_354u32).wrapping_add(64_248_484u32);
                x = (x & 0x8FFF_8FFF) ^ 0x3B60_3B60;
                let lo = f16_to_f32((x & 0xFFFF) as u16);
                let hi = f16_to_f32((x >> 16) as u16);
                f16_to_f32(f32_to_f16_rne(lo + hi))
            }
            Exl3Codebook::Mcg => {
                let mut x = idx.wrapping_mul(0xCBAC_1FEDu32);
                x = (x & 0x8FFF_8FFF) ^ 0x3B60_3B60;
                let lo = f16_to_f32((x & 0xFFFF) as u16);
                let hi = f16_to_f32((x >> 16) as u16);
                f16_to_f32(f32_to_f16_rne(lo + hi))
            }
            Exl3Codebook::Mul1 => {
                let x = idx.wrapping_mul(0x83DC_D12Du32);
                let sum = 0x6400u32
                    + (x & 0xFF)
                    + ((x >> 8) & 0xFF)
                    + ((x >> 16) & 0xFF)
                    + ((x >> 24) & 0xFF);
                let h = f16_to_f32(sum as u16);
                let k_inv = f16_to_f32(0x1EEE);
                let k_bias = f16_to_f32(0xC931);
                f16_to_f32(f32_to_f16_rne(h * k_inv + k_bias))
            }
        };
        lut[idx as usize] = val;
    }
    lut
}

/// Returns the L2-cached 65536-entry `f32` codebook lookup table.
pub fn codebook_lut(cb: Exl3Codebook) -> &'static [f32; 65536] {
    static LUT_INST3: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    static LUT_MCG: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    static LUT_MUL1: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    match cb {
        Exl3Codebook::Inst3 => LUT_INST3.get_or_init(|| build_lut(cb)),
        Exl3Codebook::Mcg => LUT_MCG.get_or_init(|| build_lut(cb)),
        Exl3Codebook::Mul1 => LUT_MUL1.get_or_init(|| build_lut(cb)),
    }
}

/// In-place 128-point normalized Sylvester Walsh-Hadamard transform on every 128-element chunk,
/// with optional fp16 pre-scale (`suh`) and/or post-scale (`svh`).
pub fn had_r_128_f32(
    buf: &mut [f32],
    pre_scale_f16: Option<&[u16]>,
    post_scale_f16: Option<&[u16]>,
) {
    assert_eq!(buf.len() % 128, 0, "had_r_128_f32 dim must be multiple of 128");
    const INV_SQRT_128: f32 = 0.088_388_35;
    if let Some(pre) = pre_scale_f16 {
        assert_eq!(pre.len(), buf.len());
        for (v, &s) in buf.iter_mut().zip(pre.iter()) {
            *v *= f16_to_f32(s);
        }
    }
    for chunk in buf.chunks_exact_mut(128) {
        let mut step = 1usize;
        while step < 128 {
            let stride = step << 1;
            let mut base = 0usize;
            while base < 128 {
                for j in 0..step {
                    let a = chunk[base + j];
                    let b = chunk[base + j + step];
                    chunk[base + j] = a + b;
                    chunk[base + j + step] = a - b;
                }
                base += stride;
            }
            step = stride;
        }
        for v in chunk.iter_mut() {
            *v *= INV_SQRT_128;
        }
    }
    if let Some(post) = post_scale_f16 {
        assert_eq!(post.len(), buf.len());
        for (v, &s) in buf.iter_mut().zip(post.iter()) {
            *v *= f16_to_f32(s);
        }
    }
}

/// Extracts a single 16-bit QTIP trellis window at weight position `t in 0..256` from a
/// `16x16` tile packed at `bpw` bits per weight (`words = bpw * 8` little-endian `u32` words).
/// Bit-exact with ExLlamaV3 `exl3_dq.cuh::dq<bits, cb>`.
#[inline]
pub fn exl3_extract_window(tile: &[u32], words: usize, bpw: usize, t: usize) -> u16 {
    let b1 = (t + 257) * bpw;
    let b0 = b1 - 16;
    let i0 = (b0 >> 5) % words;
    let i1 = ((b1 - 1) >> 5) % words;
    let s0 = b1.wrapping_neg() & 31;
    let merged = ((tile[i0] as u64) << 32) | (tile[i1] as u64);
    ((merged >> s0) & 0xFFFF) as u16
}

/// Computes `y_h = x_h @ W_trellis` for any integer `bpw in 1..=8` directly from packed
/// `[K/16, N/16, bpw * 8]` little-endian `u32` EXL3 trellis tiles.
pub fn exl3_bpw_gemv_raw_cpu(
    x_h: &[f32],
    trellis_bytes: &[u8],
    k_dim: usize,
    n_dim: usize,
    bpw: usize,
    cb: Exl3Codebook,
    y_h_out: &mut [f32],
) {
    if bpw == 4 {
        exl3_4bpw_gemv_raw_cpu(x_h, trellis_bytes, k_dim, n_dim, cb, y_h_out);
        return;
    }
    assert!((1..=8).contains(&bpw), "unsupported EXL3 bpw={bpw}");
    assert_eq!(x_h.len(), k_dim);
    assert_eq!(y_h_out.len(), n_dim);
    assert_eq!(k_dim % 16, 0);
    assert_eq!(n_dim % 16, 0);
    let k_tiles = k_dim / 16;
    let n_tiles = n_dim / 16;
    let words = bpw * 8;
    let tile_bytes = words * 4;
    assert_eq!(trellis_bytes.len(), k_tiles * n_tiles * tile_bytes);

    let lut = codebook_lut(cb);
    y_h_out.fill(0.0);

    let mut tile_u32 = [0u32; 64];
    for kt in 0..k_tiles {
        let x_tile = &x_h[kt * 16..kt * 16 + 16];
        for nt in 0..n_tiles {
            let off = (kt * n_tiles + nt) * tile_bytes;
            let raw = &trellis_bytes[off..off + tile_bytes];
            for l in 0..words {
                tile_u32[l] = u32::from_le_bytes([
                    raw[l * 4],
                    raw[l * 4 + 1],
                    raw[l * 4 + 2],
                    raw[l * 4 + 3],
                ]);
            }
            let y_tile = &mut y_h_out[nt * 16..nt * 16 + 16];
            for lane in 0..32usize {
                let t0 = lane * 8;
                let w0 = lut[exl3_extract_window(&tile_u32[..words], words, bpw, t0) as usize];
                let w1 = lut[exl3_extract_window(&tile_u32[..words], words, bpw, t0 + 1) as usize];
                let w2 = lut[exl3_extract_window(&tile_u32[..words], words, bpw, t0 + 2) as usize];
                let w3 = lut[exl3_extract_window(&tile_u32[..words], words, bpw, t0 + 3) as usize];
                let w4 = lut[exl3_extract_window(&tile_u32[..words], words, bpw, t0 + 4) as usize];
                let w5 = lut[exl3_extract_window(&tile_u32[..words], words, bpw, t0 + 5) as usize];
                let w6 = lut[exl3_extract_window(&tile_u32[..words], words, bpw, t0 + 6) as usize];
                let w7 = lut[exl3_extract_window(&tile_u32[..words], words, bpw, t0 + 7) as usize];

                let r0 = (lane & 3) << 1;
                let c0 = ((lane >> 3) << 1) | ((lane >> 2) & 1);
                let x0 = x_tile[r0];
                let x1 = x_tile[r0 + 1];
                let x2 = x_tile[r0 + 8];
                let x3 = x_tile[r0 + 9];

                y_tile[c0] += w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
                y_tile[c0 + 8] += w4 * x0 + w5 * x1 + w6 * x2 + w7 * x3;
            }
        }
    }
}

/// Full EXL3 `bpw`-bit linear projection on CPU:
/// `y = had_r_128(had_r_128(x * suh) @ W_trellis) * svh`.
pub fn exl3_bpw_linear_cpu(
    x: &[f32],
    trellis_bytes: &[u8],
    suh_f16: &[u16],
    svh_f16: &[u16],
    k_dim: usize,
    n_dim: usize,
    bpw: usize,
    cb: Exl3Codebook,
) -> Vec<f32> {
    let mut x_h = x.to_vec();
    had_r_128_f32(&mut x_h, Some(suh_f16), None);
    let mut y = vec![0.0f32; n_dim];
    exl3_bpw_gemv_raw_cpu(&x_h, trellis_bytes, k_dim, n_dim, bpw, cb, &mut y);
    had_r_128_f32(&mut y, None, Some(svh_f16));
    y
}

/// Computes `y_h = x_h @ W_trellis` directly from packed `[K/16, N/16, 32]` little-endian `u32`
/// EXL3 4bpw trellis tiles (no Hadamard rotation applied — caller wraps with `had_r_128_f32`).
pub fn exl3_4bpw_gemv_raw_cpu(
    x_h: &[f32],
    trellis_bytes: &[u8],
    k_dim: usize,
    n_dim: usize,
    cb: Exl3Codebook,
    y_h_out: &mut [f32],
) {
    assert_eq!(x_h.len(), k_dim);
    assert_eq!(y_h_out.len(), n_dim);
    assert_eq!(k_dim % 16, 0);
    assert_eq!(n_dim % 16, 0);
    let k_tiles = k_dim / 16;
    let n_tiles = n_dim / 16;
    assert_eq!(trellis_bytes.len(), k_tiles * n_tiles * 128);

    let lut = codebook_lut(cb);
    y_h_out.fill(0.0);

    // Precompute lane -> (r0, c0) once in const-like arrays
    let mut tile_u32 = [0u32; 32];
    for kt in 0..k_tiles {
        let x_tile = &x_h[kt * 16..kt * 16 + 16];
        for nt in 0..n_tiles {
            let off = (kt * n_tiles + nt) * 128;
            let raw = &trellis_bytes[off..off + 128];
            for l in 0..32 {
                tile_u32[l] = u32::from_le_bytes([
                    raw[l * 4],
                    raw[l * 4 + 1],
                    raw[l * 4 + 2],
                    raw[l * 4 + 3],
                ]);
            }
            let y_tile = &mut y_h_out[nt * 16..nt * 16 + 16];
            for lane in 0..32usize {
                let b = tile_u32[lane];
                let a = tile_u32[(lane + 31) & 31];
                let s = ((((a as u64) << 32) | (b as u64)) >> 20) as u32;

                let w0 = lut[((s >> 8) & 0xFFFF) as usize];
                let w1 = lut[((s >> 4) & 0xFFFF) as usize];
                let w2 = lut[(s & 0xFFFF) as usize];
                let w3 = lut[((b >> 16) & 0xFFFF) as usize];
                let w4 = lut[((b >> 12) & 0xFFFF) as usize];
                let w5 = lut[((b >> 8) & 0xFFFF) as usize];
                let w6 = lut[((b >> 4) & 0xFFFF) as usize];
                let w7 = lut[(b & 0xFFFF) as usize];

                let r0 = (lane & 3) << 1;
                let c0 = ((lane >> 3) << 1) | ((lane >> 2) & 1);
                let x0 = x_tile[r0];
                let x1 = x_tile[r0 + 1];
                let x2 = x_tile[r0 + 8];
                let x3 = x_tile[r0 + 9];

                y_tile[c0] += w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
                y_tile[c0 + 8] += w4 * x0 + w5 * x1 + w6 * x2 + w7 * x3;
            }
        }
    }
}

/// Full EXL3 4bpw linear projection on CPU:
/// `y = had_r_128(had_r_128(x * suh) @ W_trellis) * svh`.
pub fn exl3_4bpw_linear_cpu(
    x: &[f32],
    trellis_bytes: &[u8],
    suh_f16: &[u16],
    svh_f16: &[u16],
    k_dim: usize,
    n_dim: usize,
    cb: Exl3Codebook,
) -> Vec<f32> {
    let mut x_h = x.to_vec();
    had_r_128_f32(&mut x_h, Some(suh_f16), None);
    let mut y = vec![0.0f32; n_dim];
    exl3_4bpw_gemv_raw_cpu(&x_h, trellis_bytes, k_dim, n_dim, cb, &mut y);
    had_r_128_f32(&mut y, None, Some(svh_f16));
    y
}

/// Executes a single packed 4 KiB-aligned EXL3 4bpw MoE expert slab (`dtype_tag == 2`) on CPU:
/// `gate = clamp(gate_proj(x), max=swiglu_limit)`, `up = clamp(up_proj(x), -swiglu_limit, swiglu_limit)`,
/// `out = down_proj(silu(gate) * up)`.
/// Used both for Tier-1 RAM parallel CPU miss execution and GPU-vs-CPU parity verification.
pub fn exl3_4bpw_moe_expert_slab_cpu(
    x: &[f32],
    slab: &[u8],
    hidden_size: usize,
    intermediate_size: usize,
    swiglu_limit: f32,
) -> Vec<f32> {
    assert_eq!(x.len(), hidden_size);
    assert!(slab.len() >= 64);
    let r_u32 = |off: usize| -> u32 {
        u32::from_le_bytes([slab[off], slab[off + 1], slab[off + 2], slab[off + 3]])
    };
    let gate_off = r_u32(8) as usize;
    let up_off = r_u32(12) as usize;
    let down_off = r_u32(16) as usize;
    let dtype_tag = r_u32(24);
    assert_eq!(dtype_tag, 2, "expected EXL3 4bpw slab (dtype_tag=2), got {dtype_tag}");

    let cb = Exl3Codebook::from_u32(r_u32(28));
    let gate_suh_off = r_u32(32) as usize;
    let gate_svh_off = r_u32(36) as usize;
    let up_suh_off = r_u32(40) as usize;
    let up_svh_off = r_u32(44) as usize;
    let down_suh_off = r_u32(48) as usize;
    let down_svh_off = r_u32(52) as usize;
    let bpw = match r_u32(56) {
        0 => 4usize,
        v => v as usize,
    };

    let proj_bytes = (hidden_size * intermediate_size * bpw) / 8;
    let read_f16 = |off: usize, len: usize| -> Vec<u16> {
        slab[off..off + len * 2]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    };

    let gate_suh = read_f16(gate_suh_off, hidden_size);
    let gate_svh = read_f16(gate_svh_off, intermediate_size);
    let up_suh = read_f16(up_suh_off, hidden_size);
    let up_svh = read_f16(up_svh_off, intermediate_size);
    let down_suh = read_f16(down_suh_off, intermediate_size);
    let down_svh = read_f16(down_svh_off, hidden_size);

    let gate = exl3_bpw_linear_cpu(
        x,
        &slab[gate_off..gate_off + proj_bytes],
        &gate_suh,
        &gate_svh,
        hidden_size,
        intermediate_size,
        bpw,
        cb,
    );
    let up = exl3_bpw_linear_cpu(
        x,
        &slab[up_off..up_off + proj_bytes],
        &up_suh,
        &up_svh,
        hidden_size,
        intermediate_size,
        bpw,
        cb,
    );

    let mut mid = vec![0.0f32; intermediate_size];
    for i in 0..intermediate_size {
        let mut g = gate[i];
        let mut u = up[i];
        if swiglu_limit > 0.0 {
            if g > swiglu_limit {
                g = swiglu_limit;
            }
            u = u.clamp(-swiglu_limit, swiglu_limit);
        }
        let silu_g = g / (1.0 + (-g).exp());
        mid[i] = silu_g * u;
    }

    exl3_bpw_linear_cpu(
        &mid,
        &slab[down_off..down_off + proj_bytes],
        &down_suh,
        &down_svh,
        intermediate_size,
        hidden_size,
        bpw,
        cb,
    )
}

/// Multi-threaded EXL3 4bpw GEMV: splits `n_tiles` cleanly across `num_threads` CPU threads
/// (zero locks, zero heap allocations per thread, L1-resident `[f32; 16]` tile accumulators).
pub fn exl3_4bpw_gemv_raw_cpu_mt(
    x_h: &[f32],
    trellis_bytes: &[u8],
    k_dim: usize,
    n_dim: usize,
    cb: Exl3Codebook,
    num_threads: usize,
    y_h_out: &mut [f32],
) {
    assert_eq!(x_h.len(), k_dim);
    assert_eq!(y_h_out.len(), n_dim);
    assert_eq!(k_dim % 16, 0);
    assert_eq!(n_dim % 16, 0);
    let k_tiles = k_dim / 16;
    let n_tiles = n_dim / 16;
    assert_eq!(trellis_bytes.len(), k_tiles * n_tiles * 128);

    let lut = codebook_lut(cb);
    let threads = num_threads.max(1).min(n_tiles);
    if threads == 1 {
        exl3_4bpw_gemv_raw_cpu(x_h, trellis_bytes, k_dim, n_dim, cb, y_h_out);
        return;
    }

    let tiles_per_thread = n_tiles.div_ceil(threads);
    std::thread::scope(|s| {
        for (tid, y_chunk) in y_h_out.chunks_mut(tiles_per_thread * 16).enumerate() {
            let nt_start = tid * tiles_per_thread;
            let nt_count = y_chunk.len() / 16;
            s.spawn(move || {
                let mut tile_u32 = [0u32; 32];
                for local_nt in 0..nt_count {
                    let nt = nt_start + local_nt;
                    let mut acc = [0.0f32; 16];
                    for kt in 0..k_tiles {
                        let x_tile = &x_h[kt * 16..kt * 16 + 16];
                        let off = (kt * n_tiles + nt) * 128;
                        let raw = &trellis_bytes[off..off + 128];
                        for l in 0..32 {
                            tile_u32[l] = u32::from_le_bytes([
                                raw[l * 4],
                                raw[l * 4 + 1],
                                raw[l * 4 + 2],
                                raw[l * 4 + 3],
                            ]);
                        }
                        for lane in 0..32usize {
                            let b = tile_u32[lane];
                            let a = tile_u32[(lane + 31) & 31];
                            let sh = ((((a as u64) << 32) | (b as u64)) >> 20) as u32;

                            let w0 = lut[((sh >> 8) & 0xFFFF) as usize];
                            let w1 = lut[((sh >> 4) & 0xFFFF) as usize];
                            let w2 = lut[(sh & 0xFFFF) as usize];
                            let w3 = lut[((b >> 16) & 0xFFFF) as usize];
                            let w4 = lut[((b >> 12) & 0xFFFF) as usize];
                            let w5 = lut[((b >> 8) & 0xFFFF) as usize];
                            let w6 = lut[((b >> 4) & 0xFFFF) as usize];
                            let w7 = lut[(b & 0xFFFF) as usize];

                            let r0 = (lane & 3) << 1;
                            let c0 = ((lane >> 3) << 1) | ((lane >> 2) & 1);
                            let x0 = x_tile[r0];
                            let x1 = x_tile[r0 + 1];
                            let x2 = x_tile[r0 + 8];
                            let x3 = x_tile[r0 + 9];

                            acc[c0] += w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
                            acc[c0 + 8] += w4 * x0 + w5 * x1 + w6 * x2 + w7 * x3;
                        }
                    }
                    y_chunk[local_nt * 16..local_nt * 16 + 16].copy_from_slice(&acc);
                }
            });
        }
    });
}

/// Multi-threaded execution of a packed 4 KiB-aligned EXL3 4bpw MoE expert slab directly from
/// Tier-1 Host RAM (used for zero-PCIe-copy overlapped CPU miss execution!).
pub fn exl3_4bpw_moe_expert_slab_cpu_mt(
    x: &[f32],
    slab: &[u8],
    hidden_size: usize,
    intermediate_size: usize,
    swiglu_limit: f32,
    num_threads: usize,
) -> Vec<f32> {
    assert_eq!(x.len(), hidden_size);
    assert!(slab.len() >= 64);
    let r_u32 = |off: usize| -> u32 {
        u32::from_le_bytes([slab[off], slab[off + 1], slab[off + 2], slab[off + 3]])
    };
    let gate_off = r_u32(8) as usize;
    let up_off = r_u32(12) as usize;
    let down_off = r_u32(16) as usize;
    let dtype_tag = r_u32(24);
    assert_eq!(dtype_tag, 2, "expected EXL3 4bpw slab (dtype_tag=2), got {dtype_tag}");

    let cb = Exl3Codebook::from_u32(r_u32(28));
    let gate_suh_off = r_u32(32) as usize;
    let gate_svh_off = r_u32(36) as usize;
    let up_suh_off = r_u32(40) as usize;
    let up_svh_off = r_u32(44) as usize;
    let down_suh_off = r_u32(48) as usize;
    let down_svh_off = r_u32(52) as usize;

    let proj_bytes = (hidden_size * intermediate_size) / 2;
    let read_f16 = |off: usize, len: usize| -> Vec<u16> {
        slab[off..off + len * 2]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    };

    let gate_suh = read_f16(gate_suh_off, hidden_size);
    let gate_svh = read_f16(gate_svh_off, intermediate_size);
    let up_suh = read_f16(up_suh_off, hidden_size);
    let up_svh = read_f16(up_svh_off, intermediate_size);
    let down_suh = read_f16(down_suh_off, intermediate_size);
    let down_svh = read_f16(down_svh_off, hidden_size);

    let mut x_gate = x.to_vec();
    had_r_128_f32(&mut x_gate, Some(&gate_suh), None);
    let mut gate = vec![0.0f32; intermediate_size];
    exl3_4bpw_gemv_raw_cpu_mt(
        &x_gate,
        &slab[gate_off..gate_off + proj_bytes],
        hidden_size,
        intermediate_size,
        cb,
        num_threads,
        &mut gate,
    );
    had_r_128_f32(&mut gate, None, Some(&gate_svh));

    let mut x_up = x.to_vec();
    had_r_128_f32(&mut x_up, Some(&up_suh), None);
    let mut up = vec![0.0f32; intermediate_size];
    exl3_4bpw_gemv_raw_cpu_mt(
        &x_up,
        &slab[up_off..up_off + proj_bytes],
        hidden_size,
        intermediate_size,
        cb,
        num_threads,
        &mut up,
    );
    had_r_128_f32(&mut up, None, Some(&up_svh));

    let mut mid = vec![0.0f32; intermediate_size];
    for i in 0..intermediate_size {
        let mut g = gate[i];
        let mut u = up[i];
        if swiglu_limit > 0.0 {
            if g > swiglu_limit {
                g = swiglu_limit;
            }
            u = u.clamp(-swiglu_limit, swiglu_limit);
        }
        mid[i] = (g / (1.0 + (-g).exp())) * u;
    }

    had_r_128_f32(&mut mid, Some(&down_suh), None);
    let mut out = vec![0.0f32; hidden_size];
    exl3_4bpw_gemv_raw_cpu_mt(
        &mid,
        &slab[down_off..down_off + proj_bytes],
        intermediate_size,
        hidden_size,
        cb,
        num_threads,
        &mut out,
    );
    had_r_128_f32(&mut out, None, Some(&down_svh));
    out
}

/// Inner sequential-memory `kt` slice GEMV (`kt_start..kt_end`) into `y_partial[n_dim]`.
/// Walks `trellis_bytes` strictly sequentially in memory with zero inner-loop bounds checks
/// and register-accumulated 4-lane column groups so CPU prefetchers saturate DDR5!
#[inline(never)]
fn exl3_4bpw_gemv_kt_slice(
    x_h: &[f32],
    trellis_bytes: &[u8],
    k_tiles: usize,
    n_tiles: usize,
    kt_start: usize,
    kt_end: usize,
    lut: &[f32; 65536],
    y_partial: &mut [f32],
) {
    assert!(kt_end <= k_tiles);
    assert!(x_h.len() >= kt_end * 16);
    assert!(y_partial.len() >= n_tiles * 16);
    assert!(trellis_bytes.len() >= kt_end * n_tiles * 128);
    y_partial[..n_tiles * 16].fill(0.0);

    let lut_ptr = lut.as_ptr();
    let tr_ptr = trellis_bytes.as_ptr();
    let x_ptr = x_h.as_ptr();
    let y_ptr = y_partial.as_mut_ptr();

    unsafe {
        for kt in kt_start..kt_end {
            let xp = x_ptr.add(kt * 16);
            // Load all 16 x values of this K-tile into registers once!
            let xv = [
                *xp.add(0), *xp.add(1), *xp.add(2), *xp.add(3),
                *xp.add(4), *xp.add(5), *xp.add(6), *xp.add(7),
                *xp.add(8), *xp.add(9), *xp.add(10), *xp.add(11),
                *xp.add(12), *xp.add(13), *xp.add(14), *xp.add(15),
            ];
            let row_base = kt * n_tiles * 128;
            for nt in 0..n_tiles {
                let tp = tr_ptr.add(row_base + nt * 128) as *const u32;
                let yp = y_ptr.add(nt * 16);
                let mut prev = u32::from_le(tp.add(31).read_unaligned());

                // 8 column groups (`g = lane >> 2`), each group of 4 lanes shares the exact same (c0, c0+8)!
                for g in 0..8usize {
                    let c0 = ((g >> 1) << 1) | (g & 1); // == g! Wait: (g>>1)<<1 | (g&1) IS literally g!!
                    let base_lane = g * 4;

                    let b0 = u32::from_le(tp.add(base_lane).read_unaligned());
                    let sh0 = ((((prev as u64) << 32) | (b0 as u64)) >> 20) as u32;
                    let mut acc_lo = *lut_ptr.add(((sh0 >> 8) & 0xFFFF) as usize) * xv[0]
                        + *lut_ptr.add(((sh0 >> 4) & 0xFFFF) as usize) * xv[1]
                        + *lut_ptr.add((sh0 & 0xFFFF) as usize) * xv[8]
                        + *lut_ptr.add(((b0 >> 16) & 0xFFFF) as usize) * xv[9];
                    let mut acc_hi = *lut_ptr.add(((b0 >> 12) & 0xFFFF) as usize) * xv[0]
                        + *lut_ptr.add(((b0 >> 8) & 0xFFFF) as usize) * xv[1]
                        + *lut_ptr.add(((b0 >> 4) & 0xFFFF) as usize) * xv[8]
                        + *lut_ptr.add((b0 & 0xFFFF) as usize) * xv[9];

                    let b1 = u32::from_le(tp.add(base_lane + 1).read_unaligned());
                    let sh1 = ((((b0 as u64) << 32) | (b1 as u64)) >> 20) as u32;
                    acc_lo += *lut_ptr.add(((sh1 >> 8) & 0xFFFF) as usize) * xv[2]
                        + *lut_ptr.add(((sh1 >> 4) & 0xFFFF) as usize) * xv[3]
                        + *lut_ptr.add((sh1 & 0xFFFF) as usize) * xv[10]
                        + *lut_ptr.add(((b1 >> 16) & 0xFFFF) as usize) * xv[11];
                    acc_hi += *lut_ptr.add(((b1 >> 12) & 0xFFFF) as usize) * xv[2]
                        + *lut_ptr.add(((b1 >> 8) & 0xFFFF) as usize) * xv[3]
                        + *lut_ptr.add(((b1 >> 4) & 0xFFFF) as usize) * xv[10]
                        + *lut_ptr.add((b1 & 0xFFFF) as usize) * xv[11];

                    let b2 = u32::from_le(tp.add(base_lane + 2).read_unaligned());
                    let sh2 = ((((b1 as u64) << 32) | (b2 as u64)) >> 20) as u32;
                    acc_lo += *lut_ptr.add(((sh2 >> 8) & 0xFFFF) as usize) * xv[4]
                        + *lut_ptr.add(((sh2 >> 4) & 0xFFFF) as usize) * xv[5]
                        + *lut_ptr.add((sh2 & 0xFFFF) as usize) * xv[12]
                        + *lut_ptr.add(((b2 >> 16) & 0xFFFF) as usize) * xv[13];
                    acc_hi += *lut_ptr.add(((b2 >> 12) & 0xFFFF) as usize) * xv[4]
                        + *lut_ptr.add(((b2 >> 8) & 0xFFFF) as usize) * xv[5]
                        + *lut_ptr.add(((b2 >> 4) & 0xFFFF) as usize) * xv[12]
                        + *lut_ptr.add((b2 & 0xFFFF) as usize) * xv[13];

                    let b3 = u32::from_le(tp.add(base_lane + 3).read_unaligned());
                    let sh3 = ((((b2 as u64) << 32) | (b3 as u64)) >> 20) as u32;
                    acc_lo += *lut_ptr.add(((sh3 >> 8) & 0xFFFF) as usize) * xv[6]
                        + *lut_ptr.add(((sh3 >> 4) & 0xFFFF) as usize) * xv[7]
                        + *lut_ptr.add((sh3 & 0xFFFF) as usize) * xv[14]
                        + *lut_ptr.add(((b3 >> 16) & 0xFFFF) as usize) * xv[15];
                    acc_hi += *lut_ptr.add(((b3 >> 12) & 0xFFFF) as usize) * xv[6]
                        + *lut_ptr.add(((b3 >> 8) & 0xFFFF) as usize) * xv[7]
                        + *lut_ptr.add(((b3 >> 4) & 0xFFFF) as usize) * xv[14]
                        + *lut_ptr.add((b3 & 0xFFFF) as usize) * xv[15];

                    prev = b3;
                    *yp.add(c0) += acc_lo;
                    *yp.add(c0 + 8) += acc_hi;
                }
            }
        }
    }
}

#[inline(never)]
fn exl3_bpw_gemv_kt_slice(
    x_h: &[f32],
    trellis_bytes: &[u8],
    k_tiles: usize,
    n_tiles: usize,
    kt_start: usize,
    kt_end: usize,
    bpw: usize,
    lut: &[f32; 65536],
    y_partial: &mut [f32],
) {
    if bpw == 4 {
        exl3_4bpw_gemv_kt_slice(x_h, trellis_bytes, k_tiles, n_tiles, kt_start, kt_end, lut, y_partial);
        return;
    }
    assert!((1..=8).contains(&bpw), "unsupported EXL3 bpw={bpw}");
    let words = bpw * 8;
    let tile_bytes = words * 4;
    assert!(kt_end <= k_tiles);
    assert!(x_h.len() >= kt_end * 16);
    assert!(y_partial.len() >= n_tiles * 16);
    assert!(trellis_bytes.len() >= kt_end * n_tiles * tile_bytes);
    y_partial[..n_tiles * 16].fill(0.0);

    let mut tile_u32 = [0u32; 64];
    for kt in kt_start..kt_end {
        let x_tile = &x_h[kt * 16..kt * 16 + 16];
        let row_base = kt * n_tiles * tile_bytes;
        for nt in 0..n_tiles {
            let raw = &trellis_bytes[row_base + nt * tile_bytes..row_base + (nt + 1) * tile_bytes];
            for l in 0..words {
                tile_u32[l] = u32::from_le_bytes([
                    raw[l * 4],
                    raw[l * 4 + 1],
                    raw[l * 4 + 2],
                    raw[l * 4 + 3],
                ]);
            }
            let y_tile = &mut y_partial[nt * 16..nt * 16 + 16];
            for lane in 0..32usize {
                let t0 = lane * 8;
                let w0 = lut[exl3_extract_window(&tile_u32[..words], words, bpw, t0) as usize];
                let w1 = lut[exl3_extract_window(&tile_u32[..words], words, bpw, t0 + 1) as usize];
                let w2 = lut[exl3_extract_window(&tile_u32[..words], words, bpw, t0 + 2) as usize];
                let w3 = lut[exl3_extract_window(&tile_u32[..words], words, bpw, t0 + 3) as usize];
                let w4 = lut[exl3_extract_window(&tile_u32[..words], words, bpw, t0 + 4) as usize];
                let w5 = lut[exl3_extract_window(&tile_u32[..words], words, bpw, t0 + 5) as usize];
                let w6 = lut[exl3_extract_window(&tile_u32[..words], words, bpw, t0 + 6) as usize];
                let w7 = lut[exl3_extract_window(&tile_u32[..words], words, bpw, t0 + 7) as usize];

                let r0 = (lane & 3) << 1;
                let c0 = ((lane >> 3) << 1) | ((lane >> 2) & 1);
                let x0 = x_tile[r0];
                let x1 = x_tile[r0 + 1];
                let x2 = x_tile[r0 + 8];
                let x3 = x_tile[r0 + 9];

                y_tile[c0] += w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
                y_tile[c0 + 8] += w4 * x0 + w5 * x1 + w6 * x2 + w7 * x3;
            }
        }
    }
}

struct PoolJob {
    /// Raw function + context pointers valid only during synchronous `dispatch()` barrier.
    func: fn(usize, usize, usize),
    ctx: usize,
    total_tasks: usize,
}

struct PoolShared {
    mu: Mutex<(u64, bool, Option<PoolJob>)>, // (generation, shutdown, job)
    cv: Condvar,
    next_task: AtomicUsize,
    done_workers: AtomicUsize,
    done_mu: Mutex<()>,
    done_cv: Condvar,
    gen_atomic: AtomicU64,
}

/// Persistent zero-spawn-overhead CPU worker pool for parallel sequential-DDR5 EXL3 4bpw MoE execution.
pub struct Exl3CpuPool {
    num_threads: usize,
    shared: Arc<PoolShared>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl Exl3CpuPool {
    pub fn new(num_threads: usize) -> Self {
        let num_threads = num_threads.max(1);
        let shared = Arc::new(PoolShared {
            mu: Mutex::new((0, false, None)),
            cv: Condvar::new(),
            next_task: AtomicUsize::new(0),
            done_workers: AtomicUsize::new(0),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
            gen_atomic: AtomicU64::new(0),
        });
        let mut handles = Vec::with_capacity(num_threads.saturating_sub(1));
        for wid in 1..num_threads {
            let sh = Arc::clone(&shared);
            handles.push(std::thread::spawn(move || {
                let mut seen_gen = 0u64;
                loop {
                    let (job_fn, job_ctx, total_tasks) = {
                        let mut g = sh.mu.lock().unwrap();
                        while g.0 == seen_gen && !g.1 {
                            g = sh.cv.wait(g).unwrap();
                        }
                        if g.1 {
                            return;
                        }
                        seen_gen = g.0;
                        let j = g.2.as_ref().unwrap();
                        (j.func, j.ctx, j.total_tasks)
                    };
                    loop {
                        let t = sh.next_task.fetch_add(1, Ordering::Relaxed);
                        if t >= total_tasks {
                            break;
                        }
                        job_fn(wid, t, job_ctx);
                    }
                    let prev = sh.done_workers.fetch_add(1, Ordering::AcqRel);
                    if prev + 1 == num_threads - 1 {
                        let _dg = sh.done_mu.lock().unwrap();
                        sh.done_cv.notify_one();
                    }
                }
            }));
        }
        Self {
            num_threads,
            shared,
            handles,
        }
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    fn dispatch(&self, total_tasks: usize, func: fn(usize, usize, usize), ctx: usize) {
        if total_tasks == 0 {
            return;
        }
        if self.num_threads <= 1 || total_tasks == 1 {
            for t in 0..total_tasks {
                func(0, t, ctx);
            }
            return;
        }
        self.shared.next_task.store(0, Ordering::Relaxed);
        self.shared.done_workers.store(0, Ordering::Release);
        {
            let mut g = self.shared.mu.lock().unwrap();
            g.0 += 1;
            self.shared.gen_atomic.store(g.0, Ordering::Release);
            g.2 = Some(PoolJob { func, ctx, total_tasks });
            self.shared.cv.notify_all();
        }
        // Main thread participates as worker 0!
        loop {
            let t = self.shared.next_task.fetch_add(1, Ordering::Relaxed);
            if t >= total_tasks {
                break;
            }
            func(0, t, ctx);
        }
        // Spin briefly then wait on condvar for workers to finish
        for _ in 0..2000 {
            if self.shared.done_workers.load(Ordering::Acquire) == self.num_threads - 1 {
                return;
            }
            std::hint::spin_loop();
        }
        let mut dg = self.shared.done_mu.lock().unwrap();
        while self.shared.done_workers.load(Ordering::Acquire) < self.num_threads - 1 {
            dg = self.shared.done_cv.wait(dg).unwrap();
        }
    }

    /// Executes a batch of missed EXL3 4bpw MoE slabs `(slab, weight)` in parallel using
    /// 100% sequential DDR5 memory reads and zero thread-spawn overhead, returning `sum_i w_i * E_i(x)`.
    pub fn execute_moe_misses(
        &self,
        x: &[f32],
        misses: &[(&[u8], f32)],
        hidden_size: usize,
        intermediate_size: usize,
        swiglu_limit: f32,
    ) -> Vec<f32> {
        let mut out_sum = vec![0.0f32; hidden_size];
        if misses.is_empty() {
            return out_sum;
        }
        let m = misses.len();
        let k_tiles_h = hidden_size / 16;
        let n_tiles_i = intermediate_size / 16;
        let k_tiles_i = intermediate_size / 16;
        let n_tiles_h = hidden_size / 16;

        // Parse headers & prepare Hadamard-rotated inputs for all `m` experts
        struct ParsedMiss<'a> {
            weight: f32,
            cb: Exl3Codebook,
            bpw: usize,
            gate_tr: &'a [u8],
            up_tr: &'a [u8],
            down_tr: &'a [u8],
            gate_svh: Vec<u16>,
            up_svh: Vec<u16>,
            down_suh: Vec<u16>,
            down_svh: Vec<u16>,
            x_gate: Vec<f32>,
            x_up: Vec<f32>,
            mid_had: Vec<f32>,
        }

        let read_f16 = |slab: &[u8], off: usize, len: usize| -> Vec<u16> {
            slab[off..off + len * 2]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()
        };

        let mut parsed: Vec<ParsedMiss<'_>> = Vec::with_capacity(m);
        for &(slab, w) in misses {
            let r_u32 = |off: usize| -> u32 {
                u32::from_le_bytes([slab[off], slab[off + 1], slab[off + 2], slab[off + 3]])
            };
            let gate_off = r_u32(8) as usize;
            let up_off = r_u32(12) as usize;
            let down_off = r_u32(16) as usize;
            let cb = Exl3Codebook::from_u32(r_u32(28));
            let bpw = match r_u32(56) {
                0 => 4usize,
                v => v as usize,
            };
            let proj_bytes = (hidden_size * intermediate_size * bpw) / 8;
            let gate_suh = read_f16(slab, r_u32(32) as usize, hidden_size);
            let gate_svh = read_f16(slab, r_u32(36) as usize, intermediate_size);
            let up_suh = read_f16(slab, r_u32(40) as usize, hidden_size);
            let up_svh = read_f16(slab, r_u32(44) as usize, intermediate_size);
            let down_suh = read_f16(slab, r_u32(48) as usize, intermediate_size);
            let down_svh = read_f16(slab, r_u32(52) as usize, hidden_size);

            let mut x_gate = x.to_vec();
            had_r_128_f32(&mut x_gate, Some(&gate_suh), None);
            let mut x_up = x.to_vec();
            had_r_128_f32(&mut x_up, Some(&up_suh), None);

            parsed.push(ParsedMiss {
                weight: w,
                cb,
                bpw,
                gate_tr: &slab[gate_off..gate_off + proj_bytes],
                up_tr: &slab[up_off..up_off + proj_bytes],
                down_tr: &slab[down_off..down_off + proj_bytes],
                gate_svh,
                up_svh,
                down_suh,
                down_svh,
                x_gate,
                x_up,
                mid_had: vec![0.0f32; intermediate_size],
            });
        }

        // Phase 1: Gate + Up for ALL `m` experts in ONE parallel dispatch!
        // Split each matrix into `splits_gu` sequential `kt` stripes so all cores stay busy even for `m == 1`!
        let splits_gu = (self.num_threads * 2).div_ceil(2 * m).max(1).min(k_tiles_h);
        let total_gu_tasks = 2 * m * splits_gu;
        let mut gu_partials = vec![0.0f32; total_gu_tasks * intermediate_size];

        struct GuCtx<'a> {
            parsed: &'a [ParsedMiss<'a>],
            partials_ptr: *mut f32,
            splits: usize,
            k_tiles: usize,
            n_tiles: usize,
            inter: usize,
        }
        let gu_ctx = GuCtx {
            parsed: &parsed,
            partials_ptr: gu_partials.as_mut_ptr(),
            splits: splits_gu,
            k_tiles: k_tiles_h,
            n_tiles: n_tiles_i,
            inter: intermediate_size,
        };
        fn gu_worker(_wid: usize, task: usize, ctx_addr: usize) {
            let ctx = unsafe { &*(ctx_addr as *const GuCtx<'_>) };
            let mat_idx = task / ctx.splits;
            let sp = task % ctx.splits;
            let exp_i = mat_idx >> 1;
            let is_up = (mat_idx & 1) != 0;
            let pm = &ctx.parsed[exp_i];
            let kt_start = (sp * ctx.k_tiles) / ctx.splits;
            let kt_end = ((sp + 1) * ctx.k_tiles) / ctx.splits;
            let lut = codebook_lut(pm.cb);
            let out_slice = unsafe {
                std::slice::from_raw_parts_mut(ctx.partials_ptr.add(task * ctx.inter), ctx.inter)
            };
            if is_up {
                exl3_bpw_gemv_kt_slice(&pm.x_up, pm.up_tr, ctx.k_tiles, ctx.n_tiles, kt_start, kt_end, pm.bpw, lut, out_slice);
            } else {
                exl3_bpw_gemv_kt_slice(&pm.x_gate, pm.gate_tr, ctx.k_tiles, ctx.n_tiles, kt_start, kt_end, pm.bpw, lut, out_slice);
            }
        }
        self.dispatch(total_gu_tasks, gu_worker, (&gu_ctx as *const GuCtx<'_>) as usize);

        // Reduce gate/up stripes + Hadamard + clamped SwiGLU + down pre-Hadamard for all `m` experts
        let mut gate_buf = vec![0.0f32; intermediate_size];
        let mut up_buf = vec![0.0f32; intermediate_size];
        for (exp_i, pm) in parsed.iter_mut().enumerate() {
            gate_buf.fill(0.0);
            up_buf.fill(0.0);
            let g_base = (exp_i * 2) * splits_gu;
            let u_base = (exp_i * 2 + 1) * splits_gu;
            for sp in 0..splits_gu {
                let gs = &gu_partials[(g_base + sp) * intermediate_size..(g_base + sp + 1) * intermediate_size];
                let us = &gu_partials[(u_base + sp) * intermediate_size..(u_base + sp + 1) * intermediate_size];
                for i in 0..intermediate_size {
                    gate_buf[i] += gs[i];
                    up_buf[i] += us[i];
                }
            }
            had_r_128_f32(&mut gate_buf, None, Some(&pm.gate_svh));
            had_r_128_f32(&mut up_buf, None, Some(&pm.up_svh));
            for i in 0..intermediate_size {
                let mut g = gate_buf[i];
                let mut u = up_buf[i];
                if swiglu_limit > 0.0 {
                    if g > swiglu_limit {
                        g = swiglu_limit;
                    }
                    u = u.clamp(-swiglu_limit, swiglu_limit);
                }
                pm.mid_had[i] = (g / (1.0 + (-g).exp())) * u;
            }
            had_r_128_f32(&mut pm.mid_had, Some(&pm.down_suh), None);
        }

        // Phase 2: Down for ALL `m` experts in ONE parallel dispatch!
        let splits_dn = (self.num_threads * 2).div_ceil(m).max(1).min(k_tiles_i);
        let total_dn_tasks = m * splits_dn;
        let mut dn_partials = vec![0.0f32; total_dn_tasks * hidden_size];

        struct DnCtx<'a> {
            parsed: &'a [ParsedMiss<'a>],
            partials_ptr: *mut f32,
            splits: usize,
            k_tiles: usize,
            n_tiles: usize,
            hidden: usize,
        }
        let dn_ctx = DnCtx {
            parsed: &parsed,
            partials_ptr: dn_partials.as_mut_ptr(),
            splits: splits_dn,
            k_tiles: k_tiles_i,
            n_tiles: n_tiles_h,
            hidden: hidden_size,
        };
        fn dn_worker(_wid: usize, task: usize, ctx_addr: usize) {
            let ctx = unsafe { &*(ctx_addr as *const DnCtx<'_>) };
            let exp_i = task / ctx.splits;
            let sp = task % ctx.splits;
            let pm = &ctx.parsed[exp_i];
            let kt_start = (sp * ctx.k_tiles) / ctx.splits;
            let kt_end = ((sp + 1) * ctx.k_tiles) / ctx.splits;
            let lut = codebook_lut(pm.cb);
            let out_slice = unsafe {
                std::slice::from_raw_parts_mut(ctx.partials_ptr.add(task * ctx.hidden), ctx.hidden)
            };
            exl3_bpw_gemv_kt_slice(&pm.mid_had, pm.down_tr, ctx.k_tiles, ctx.n_tiles, kt_start, kt_end, pm.bpw, lut, out_slice);
        }
        self.dispatch(total_dn_tasks, dn_worker, (&dn_ctx as *const DnCtx<'_>) as usize);

        // Reduce down stripes + post-Hadamard + weighted sum
        let mut y_buf = vec![0.0f32; hidden_size];
        for (exp_i, pm) in parsed.iter().enumerate() {
            y_buf.fill(0.0);
            let d_base = exp_i * splits_dn;
            for sp in 0..splits_dn {
                let ds = &dn_partials[(d_base + sp) * hidden_size..(d_base + sp + 1) * hidden_size];
                for i in 0..hidden_size {
                    y_buf[i] += ds[i];
                }
            }
            had_r_128_f32(&mut y_buf, None, Some(&pm.down_svh));
            let w = pm.weight;
            for i in 0..hidden_size {
                out_sum[i] += y_buf[i] * w;
            }
        }
        out_sum
    }
}

impl Drop for Exl3CpuPool {
    fn drop(&mut self) {
        {
            let mut g = self.shared.mu.lock().unwrap();
            g.1 = true;
            self.shared.cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn had_r_128_is_orthogonal_involution() {
        let orig: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.137).sin()).collect();
        let mut buf = orig.clone();
        had_r_128_f32(&mut buf, None, None);
        // Orthogonal: L2 norm preserved
        let n0: f32 = orig.iter().map(|v| v * v).sum::<f32>().sqrt();
        let n1: f32 = buf.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((n0 - n1).abs() < 1e-4, "norm drift: {n0} vs {n1}");
        // Involution: H * H = I
        had_r_128_f32(&mut buf, None, None);
        let max_err = orig.iter().zip(buf.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "H^2 != I max_err={max_err}");
    }

    #[test]
    fn mcg_codebook_distribution_matches_reference() {
        let lut = codebook_lut(Exl3Codebook::Mcg);
        let mean: f64 = lut.iter().map(|&v| v as f64).sum::<f64>() / 65536.0;
        let var: f64 = lut.iter().map(|&v| ((v as f64) - mean).powi(2)).sum::<f64>() / 65536.0;
        let std = var.sqrt();
        assert!(mean.abs() < 1e-3, "unexpected mean {mean}");
        assert!((std - 1.24411).abs() < 1e-3, "unexpected std {std}");
    }

    #[test]
    fn exl3_extract_window_matches_4bpw_fast_path() {
        let mut tile = [0u32; 32];
        for (i, w) in tile.iter_mut().enumerate() {
            *w = (i as u32).wrapping_mul(0x9E37_79B9).wrapping_add(0x1357_9BDF);
        }
        for lane in 0..32usize {
            let b = tile[lane];
            let a = tile[(lane + 31) & 31];
            let s = ((((a as u64) << 32) | (b as u64)) >> 20) as u32;
            let expected = [
                ((s >> 8) & 0xFFFF) as u16,
                ((s >> 4) & 0xFFFF) as u16,
                (s & 0xFFFF) as u16,
                ((b >> 16) & 0xFFFF) as u16,
                ((b >> 12) & 0xFFFF) as u16,
                ((b >> 8) & 0xFFFF) as u16,
                ((b >> 4) & 0xFFFF) as u16,
                (b & 0xFFFF) as u16,
            ];
            for k in 0..8usize {
                let got = exl3_extract_window(&tile, 32, 4, lane * 8 + k);
                assert_eq!(got, expected[k], "mismatch at lane={lane} k={k}");
            }
        }
    }
}

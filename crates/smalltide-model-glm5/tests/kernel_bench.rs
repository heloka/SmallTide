//! Device-time micro-benchmark of the small per-layer GLM-5 kernels (no model load).
//!
//! `cargo test --release -p smalltide-model-glm5 --test kernel_bench -- --ignored --nocapture`
//!
//! Each kernel is launched `N` times back to back and the stream is synchronized once, so the
//! figure is the kernel's own time on the device (the repeats replay as one CUDA graph).

use smalltide_backend_cuda::CudaBackend;
use smalltide_core::{ComputeBackend, DeviceBuf, QueueKind, Stream};
use std::time::Instant;

const H: usize = 4096;
const N: usize = 400;

fn upload(b: &CudaBackend, data: &[u8], s: Stream) -> DeviceBuf {
    let d = b.alloc_device(data.len().max(4)).unwrap();
    let p = b.alloc_pinned(data.len()).unwrap();
    unsafe {
        b.pinned_as_mut_slice(p).unwrap()[..data.len()].copy_from_slice(data);
    }
    b.memcpy_h2d_async(d, 0, p, 0, data.len(), s).unwrap();
    b.sync_stream(s).unwrap();
    b.free_pinned(p).unwrap();
    d
}

fn rand_f32(b: &CudaBackend, n: usize, scale: f32, seed: &mut u64, s: Stream) -> DeviceBuf {
    let mut v = Vec::with_capacity(n * 4);
    for _ in 0..n {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        let x = ((*seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * scale;
        v.extend_from_slice(&x.to_le_bytes());
    }
    upload(b, &v, s)
}

fn rand_bf16(b: &CudaBackend, n: usize, scale: f32, seed: &mut u64, s: Stream) -> DeviceBuf {
    let mut v = Vec::with_capacity(n * 2);
    for _ in 0..n {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        let x = ((*seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * scale;
        v.extend_from_slice(&((x.to_bits() >> 16) as u16).to_le_bytes());
    }
    upload(b, &v, s)
}

fn bench(b: &CudaBackend, s: Stream, name: &str, mut f: impl FnMut()) {
    let mut best = f64::MAX;
    for rep in 0..5 {
        let t = Instant::now();
        for _ in 0..N {
            f();
        }
        b.sync_stream(s).unwrap();
        let us = t.elapsed().as_secs_f64() * 1e6 / N as f64;
        if rep >= 2 {
            best = best.min(us);
        }
    }
    eprintln!("  {name:<44} {best:8.2} us");
}

#[test]
#[ignore]
fn glm5_small_kernel_device_times() {
    let Ok(b) = CudaBackend::new(0) else {
        return;
    };
    let s = b.create_stream(QueueKind::Compute).unwrap();
    let mut seed = 0x1234_5678_9abc_def1u64;
    let (heads, hd) = (64usize, 128usize);
    let qkv = heads * hd;

    for rows in [1usize, 4, 8] {
        eprintln!("rows = {rows}");
        // --- KDA forget gate
        let g = b.alloc_device(rows * qkv * 4).unwrap();
        let beta = rand_f32(&b, rows * heads, 1.0, &mut seed, s);
        let fb = rand_f32(&b, rows * qkv, 1.0, &mut seed, s);
        let dt = rand_f32(&b, qkv, 1.0, &mut seed, s);
        let alog = rand_f32(&b, heads, 1.0, &mut seed, s);
        bench(&b, s, "kda_forget_gate", || {
            b.glm5_kda_forget_gate_f32(g, Some(beta), fb, dt, alog, heads, hd, rows, -5.0, s).unwrap();
        });

        // --- value dependence: large-magnitude inputs (overflowing exponentials)
        for scale in [30.0f32, 3000.0] {
            let fb_big = rand_f32(&b, rows * qkv, scale, &mut seed, s);
            let beta_big = rand_f32(&b, rows * heads, scale, &mut seed, s);
            bench(&b, s, &format!("kda_forget_gate (inputs up to {scale})"), || {
                b.glm5_kda_forget_gate_f32(g, Some(beta_big), fb_big, dt, alog, heads, hd, rows, -5.0, s).unwrap();
            });
        }

        // --- the same small kernels right after a kernel that streams 100 MB of weights
        if rows == 4 {
            let (wn, wk) = (3 * 8192usize, 4096usize);
            let mut wbytes = vec![0u8; wn * wk];
            for (i, x) in wbytes.iter_mut().enumerate() {
                *x = (i as u32).wrapping_mul(2654435761) as u8 & 0x7f;
            }
            let w = upload(&b, &wbytes, s);
            let wsc = rand_f32(&b, wn, 0.01, &mut seed, s);
            let xin = rand_f32(&b, rows * wk, 1.0, &mut seed, s);
            let yout = b.alloc_device(rows * wn * 4).unwrap();
            let seg = smalltide_core::backend::GemvSegment { w, row_scales: Some(wsc), x: xin, y: yout, n_rows: wn, k_cols: wk, is_bf16: false };
            let lg = rand_f32(&b, rows * 288, 3.0, &mut seed, s);
            let bs = rand_f32(&b, 288, 0.1, &mut seed, s);
            let ids = b.alloc_device(rows * 8 * 4).unwrap();
            let wts = b.alloc_device(rows * 8 * 4).unwrap();
            bench(&b, s, "big gemv (100 MB FP8, 4 rows)", || {
                b.gemv_multi_rows(&[seg], rows, s).unwrap();
            });
            bench(&b, s, "big gemv + forget_gate", || {
                b.gemv_multi_rows(&[seg], rows, s).unwrap();
                b.glm5_kda_forget_gate_f32(g, Some(beta), fb, dt, alog, heads, hd, rows, -5.0, s).unwrap();
            });
            bench(&b, s, "big gemv + router", || {
                b.gemv_multi_rows(&[seg], rows, s).unwrap();
                b.glm5_router_noaux_tc_mailbox_f32(ids, wts, lg, bs, 288, 8, rows, 2.5, true, None, 0, s).unwrap();
            });
            bench(&b, s, "big gemv + 4x forget_gate", || {
                b.gemv_multi_rows(&[seg], rows, s).unwrap();
                for _ in 0..4 {
                    b.glm5_kda_forget_gate_f32(g, Some(beta), fb, dt, alog, heads, hd, rows, -5.0, s).unwrap();
                }
            });
        }

        // --- KDA recurrence + gated norm
        let state = rand_f32(&b, heads * hd * hd, 0.01, &mut seed, s);
        let q = rand_f32(&b, rows * qkv, 1.0, &mut seed, s);
        let k = rand_f32(&b, rows * qkv, 1.0, &mut seed, s);
        let v = rand_f32(&b, rows * qkv, 1.0, &mut seed, s);
        let gneg = rand_f32(&b, rows * qkv, 0.1, &mut seed, s);
        let core = b.alloc_device(rows * qkv * 4).unwrap();
        bench(&b, s, "kda_recurrent", || {
            b.glm5_kda_recurrent_f32(core, state, q, k, v, gneg, beta, heads, rows, s).unwrap();
        });
        let onorm = rand_f32(&b, hd, 1.0, &mut seed, s);
        let gated = b.alloc_device(rows * qkv * 4).unwrap();
        bench(&b, s, "kda_gated_rmsnorm", || {
            b.glm5_kda_gated_rmsnorm_f32(gated, core, fb, onorm, heads, rows, 1e-5, s).unwrap();
        });

        // --- router (device outputs only, then with the host-mapped mailbox)
        let logits = rand_f32(&b, rows * 288, 3.0, &mut seed, s);
        let bias = rand_f32(&b, 288, 0.1, &mut seed, s);
        let ids = b.alloc_device(rows * 8 * 4).unwrap();
        let wts = b.alloc_device(rows * 8 * 4).unwrap();
        bench(&b, s, "router_noaux_tc (no mailbox)", || {
            b.glm5_router_noaux_tc_mailbox_f32(ids, wts, logits, bias, 288, 8, rows, 2.5, true, None, 0, s).unwrap();
        });
        let (mb_dev, _mb_pin) = b.alloc_host_mapped(4096).unwrap();
        let mut ticket = 0u32;
        bench(&b, s, "router_noaux_tc (host-mapped mailbox)", || {
            ticket += 1;
            b.glm5_router_noaux_tc_mailbox_f32(ids, wts, logits, bias, 288, 8, rows, 2.5, true, Some(mb_dev), ticket, s)
                .unwrap();
        });

        // --- mHC: weights + collapse + RMSNorm, and the mix
        let streams = rand_f32(&b, rows * 4 * H, 1.0, &mut seed, s);
        let hc_fn = rand_bf16(&b, 24 * 4 * H, 0.02, &mut seed, s);
        let hc_base = rand_f32(&b, 24, 1.0, &mut seed, s);
        let hc_scale = rand_f32(&b, 3, 1.0, &mut seed, s);
        let ln = rand_f32(&b, H, 1.0, &mut seed, s);
        let x_norm = b.alloc_device(rows * H * 4).unwrap();
        let x_coll = b.alloc_device(rows * H * 4).unwrap();
        let coeffs = b.alloc_device((rows * 24 + rows * 200).max(4096) * 4).unwrap();
        bench(&b, s, "mhc_pre_rmsnorm (2 launches)", || {
            b.glm5_mhc_pre_rmsnorm_f32(x_norm, x_coll, coeffs, streams, hc_fn, hc_base, hc_scale, ln, H, rows, 1e-5, 1e-6, 20, s)
                .unwrap();
        });
        let block = rand_f32(&b, rows * H, 0.0, &mut seed, s);
        let streams2 = b.alloc_device(rows * 4 * H * 4).unwrap();
        bench(&b, s, "mhc_mix", || {
            b.glm5_mhc_mix_f32(streams2, streams, block, coeffs, H, rows, s).unwrap();
        });

        // --- SwiGLU clamp on the shared expert's intermediate
        let gate = rand_f32(&b, rows * 2048, 1.0, &mut seed, s);
        let up = rand_f32(&b, rows * 2048, 1.0, &mut seed, s);
        let mid = b.alloc_device(rows * 2048 * 4).unwrap();
        bench(&b, s, "swiglu_clamp", || {
            b.glm5_swiglu_clamp_f32(mid, gate, up, rows * 2048, 10.0, s).unwrap();
        });
        b.sync_stream(s).unwrap();
    }
}

/// The small per-layer sequences with cold weights: every iteration uses another layer's copy of
/// the weights and first streams 100 MB through the caches, as a real decode step does.
#[test]
#[ignore]
fn glm5_cold_layer_sequences() {
    use smalltide_model_glm5::LinearWeight;
    let Ok(b) = CudaBackend::new(0) else {
        return;
    };
    let s = b.create_stream(QueueKind::Compute).unwrap();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let (rows, heads, hd, layers) = (4usize, 64usize, 128usize, 40usize);
    let qkv = heads * hd;

    // Three 100 MB FP8 matrices to cycle through (cache flush between "layers").
    let (wn, wk) = (3 * 8192usize, 4096usize);
    let mut big = Vec::new();
    for c in 0..3u32 {
        let mut wbytes = vec![0u8; wn * wk];
        for (i, x) in wbytes.iter_mut().enumerate() {
            *x = ((i as u32).wrapping_mul(2654435761).wrapping_add(c)) as u8 & 0x7f;
        }
        let w = upload(&b, &wbytes, s);
        let wsc = rand_f32(&b, wn, 0.01, &mut seed, s);
        big.push((w, wsc));
    }
    let xin = rand_f32(&b, rows * wk, 1.0, &mut seed, s);
    let yout = b.alloc_device(rows * wn * 4).unwrap();
    let xin8 = rand_f32(&b, 8 * wk, 1.0, &mut seed, s);
    let yout8 = b.alloc_device(8 * wn * 4).unwrap();

    struct L {
        fb: LinearWeight,
        gb: LinearWeight,
        dt: DeviceBuf,
        alog: DeviceBuf,
        gate: LinearWeight,
        bias: DeviceBuf,
    }
    let mut ls = Vec::new();
    for _ in 0..layers {
        ls.push(L {
            fb: LinearWeight::Bf16 { weight: rand_bf16(&b, qkv * 128, 0.05, &mut seed, s), n_rows: qkv, k_cols: 128 },
            gb: LinearWeight::Bf16 { weight: rand_bf16(&b, qkv * 128, 0.05, &mut seed, s), n_rows: qkv, k_cols: 128 },
            dt: rand_f32(&b, qkv, 1.0, &mut seed, s),
            alog: rand_f32(&b, heads, 1.0, &mut seed, s),
            gate: LinearWeight::F32 { weight: rand_f32(&b, 288 * H, 0.05, &mut seed, s), n_rows: 288, k_cols: H },
            bias: rand_f32(&b, 288, 0.1, &mut seed, s),
        });
    }
    let fa = rand_f32(&b, rows * 128, 1.0, &mut seed, s);
    let ga = rand_f32(&b, rows * 128, 1.0, &mut seed, s);
    let fbo = b.alloc_device(rows * qkv * 4).unwrap();
    let gbo = b.alloc_device(rows * qkv * 4).unwrap();
    let g = b.alloc_device(rows * qkv * 4).unwrap();
    let beta = rand_f32(&b, rows * heads, 1.0, &mut seed, s);
    let xn = rand_f32(&b, rows * H, 1.0, &mut seed, s);
    let logits = b.alloc_device(rows * 288 * 4).unwrap();
    let ids = b.alloc_device(rows * 8 * 4).unwrap();
    let wts = b.alloc_device(rows * 8 * 4).unwrap();

    let i = std::cell::Cell::new(0usize);
    let flush = |i: usize| {
        let (w, wsc) = big[i % 3];
        let seg = smalltide_core::backend::GemvSegment { w, row_scales: Some(wsc), x: xin, y: yout, n_rows: wn, k_cols: wk, is_bf16: false };
        b.gemv_multi_rows(&[seg], rows, s).unwrap();
    };
    let next = || {
        let v = i.get();
        i.set(v + 1);
        v
    };
    bench(&b, s, "flush only (100 MB)", || {
        flush(next());
    });
    // Dense streaming rate by row count and weight format (cold, cycling three copies).
    for r in [1usize, 2, 4, 8] {
        bench(&b, s, &format!("cold 100 MB FP8 gemv_multi_rows_f32act rows={r}"), || {
            let (w, wsc) = big[next() % 3];
            let seg = smalltide_core::backend::GemvSegment { w, row_scales: Some(wsc), x: xin8, y: yout8, n_rows: wn, k_cols: wk, is_bf16: false };
            if r == 1 {
                b.gemv_multi(&[seg], s).unwrap();
            } else {
                b.gemv_multi_rows_f32act(&[seg], r, s).unwrap();
            }
        });
    }
    // lm_head-sized projection (154880 x 4096 FP8 = 634 MB) through the single-matrix path.
    {
        let (vn, vk) = (154_880usize, 4096usize);
        let mut wbytes = vec![0u8; vn * vk];
        for (i, x) in wbytes.iter_mut().enumerate() {
            *x = (i as u32).wrapping_mul(2654435761) as u8 & 0x7f;
        }
        let head = LinearWeight::Fp8 { weight: upload(&b, &wbytes, s), row_scales: rand_f32(&b, vn, 0.01, &mut seed, s), n_rows: vn, k_cols: vk };
        drop(wbytes);
        let lg = b.alloc_device(8 * vn * 4).unwrap();
        for r in [4usize, 8] {
            bench(&b, s, &format!("lm_head 634 MB FP8 rows={r}"), || {
                head.apply(&b, lg, xin8, r, s).unwrap();
            });
        }
    }
    // The verify pass's state snapshot: 34 x (4.2 MB + 3 x 98 KB) + 11 x 2 x 2 KB device copies.
    let snap_src: Vec<DeviceBuf> = (0..34).map(|_| b.alloc_device(heads * hd * hd * 4).unwrap()).collect();
    let snap_dst: Vec<DeviceBuf> = (0..34).map(|_| b.alloc_device(heads * hd * hd * 4).unwrap()).collect();
    let small_src = b.alloc_device(3 * qkv * 4).unwrap();
    let small_dst = b.alloc_device(3 * qkv * 4).unwrap();
    bench(&b, s, "state snapshot (158 device copies)", || {
        for l in 0..34 {
            b.memcpy_d2d_async(snap_dst[l], 0, snap_src[l], 0, heads * hd * hd * 4, s).unwrap();
            for _ in 0..3 {
                b.memcpy_d2d_async(small_dst, 0, small_src, 0, 3 * qkv * 4, s).unwrap();
            }
        }
        for _ in 0..22 {
            b.memcpy_d2d_async(small_dst, 0, small_src, 0, 2048, s).unwrap();
        }
    });
    bench(&b, s, "flush + gemv(f_b, g_b)", || {
        let k = next();
        let l = &ls[k % layers];
        flush(k);
        b.gemv_multi_rows_f32act(&[l.fb.to_segment(fbo, fa), l.gb.to_segment(gbo, ga)], rows, s).unwrap();
    });
    bench(&b, s, "flush + gemv(f_b, g_b) + forget_gate", || {
        let k = next();
        let l = &ls[k % layers];
        flush(k);
        b.gemv_multi_rows_f32act(&[l.fb.to_segment(fbo, fa), l.gb.to_segment(gbo, ga)], rows, s).unwrap();
        b.glm5_kda_forget_gate_f32(g, Some(beta), fbo, l.dt, l.alog, heads, hd, rows, -5.0, s).unwrap();
    });
    bench(&b, s, "flush + router gemm", || {
        let k = next();
        let l = &ls[k % layers];
        flush(k);
        l.gate.apply(&b, logits, xn, rows, s).unwrap();
    });
    bench(&b, s, "flush + router gemm + router", || {
        let k = next();
        let l = &ls[k % layers];
        flush(k);
        l.gate.apply(&b, logits, xn, rows, s).unwrap();
        b.glm5_router_noaux_tc_mailbox_f32(ids, wts, logits, l.bias, 288, 8, rows, 2.5, true, None, 0, s).unwrap();
    });
}

fn download(b: &CudaBackend, d: DeviceBuf, bytes: usize, s: Stream) -> Vec<u8> {
    let mut v = vec![0u8; bytes];
    b.memcpy_d2h_sync(&mut v, d, 0, s).unwrap();
    v
}

/// The verify pass writes updated KDA / KPool state to shadow buffers and replays the accepted
/// rows from the untouched committed state: that must give exactly the state of running the
/// accepted rows in place.
#[test]
#[ignore]
fn glm5_shadow_state_replay_is_bit_exact() {
    let Ok(b) = CudaBackend::new(0) else {
        return;
    };
    let s = b.create_stream(QueueKind::Compute).unwrap();
    let mut seed = 0x51ed_270b_9f1c_33a7u64;
    let (heads, hd, rows) = (64usize, 128usize, 4usize);
    let qkv = heads * hd;
    let rec_bytes = heads * hd * hd * 4;
    let conv_bytes = 3 * qkv * 4;

    let rec0 = rand_f32(&b, heads * hd * hd, 0.01, &mut seed, s);
    let conv0: Vec<DeviceBuf> = (0..3).map(|_| rand_f32(&b, 3 * qkv, 1.0, &mut seed, s)).collect();
    let cw: Vec<DeviceBuf> = (0..3).map(|_| rand_f32(&b, qkv * 4, 0.5, &mut seed, s)).collect();
    let xin: Vec<DeviceBuf> = (0..3).map(|_| rand_f32(&b, rows * qkv, 1.0, &mut seed, s)).collect();
    let g = rand_f32(&b, rows * qkv, 0.1, &mut seed, s);
    let beta = rand_f32(&b, rows * heads, 0.5, &mut seed, s);
    let outc: Vec<DeviceBuf> = (0..3).map(|_| b.alloc_device(rows * qkv * 4).unwrap()).collect();
    let core = b.alloc_device(rows * qkv * 4).unwrap();
    let copy = |src: DeviceBuf, bytes: usize| {
        let d = b.alloc_device(bytes).unwrap();
        b.memcpy_d2d_async(d, 0, src, 0, bytes, s).unwrap();
        d
    };

    for accepted in 1..=rows {
        // Reference: the accepted rows in place on a copy of the committed state.
        let rec_ref = copy(rec0, rec_bytes);
        let conv_ref: Vec<DeviceBuf> = conv0.iter().map(|&c| copy(c, conv_bytes)).collect();
        b.glm5_kda_conv1d_qkv_silu_f32(
            outc[0], conv_ref[0], xin[0], cw[0], outc[1], conv_ref[1], xin[1], cw[1], outc[2], conv_ref[2], xin[2], cw[2],
            qkv, accepted, s,
        )
        .unwrap();
        b.glm5_kda_recurrent_f32(core, rec_ref, outc[0], outc[1], outc[2], g, beta, heads, accepted, s).unwrap();
        let out_ref = download(&b, core, accepted * qkv * 4, s);

        // Verify pass over all rows into shadows, then the replay of the accepted rows.
        let rec_sh = b.alloc_device(rec_bytes).unwrap();
        let conv_sh: Vec<DeviceBuf> = (0..3).map(|_| b.alloc_device(conv_bytes).unwrap()).collect();
        for n in [rows, accepted] {
            b.glm5_kda_conv1d_qkv_silu_to_f32(
                outc[0], conv0[0], xin[0], cw[0], outc[1], conv0[1], xin[1], cw[1], outc[2], conv0[2], xin[2], cw[2],
                qkv, n, Some([conv_sh[0], conv_sh[1], conv_sh[2]]), s,
            )
            .unwrap();
            b.glm5_kda_recurrent_to_f32(core, rec0, outc[0], outc[1], outc[2], g, beta, heads, n, Some(rec_sh), s).unwrap();
        }
        assert_eq!(download(&b, core, accepted * qkv * 4, s), out_ref, "outputs, accepted={accepted}");
        assert_eq!(download(&b, rec_sh, rec_bytes, s), download(&b, rec_ref, rec_bytes, s), "recurrent state, accepted={accepted}");
        for i in 0..3 {
            assert_eq!(download(&b, conv_sh[i], conv_bytes, s), download(&b, conv_ref[i], conv_bytes, s), "conv state {i}, accepted={accepted}");
        }
    }

    // KPool tails (start mid-pool so a pool completes inside the rows).
    let tk0 = rand_f32(&b, 4 * 128, 1.0, &mut seed, s);
    let tg0 = rand_f32(&b, 4 * 128, 1.0, &mut seed, s);
    let kin = rand_f32(&b, rows * 128, 1.0, &mut seed, s);
    let gin = rand_f32(&b, rows * 128, 1.0, &mut seed, s);
    let ape = rand_f32(&b, 4 * 128, 0.5, &mut seed, s);
    for accepted in 1..=rows {
        let (pos, tail_bytes, pool_bytes) = (6usize, 4 * 128 * 4, 8 * 128 * 2);
        let pk_ref = b.alloc_device(pool_bytes).unwrap();
        let pk_sh = b.alloc_device(pool_bytes).unwrap();
        b.zero_f32(pk_ref, pool_bytes / 4, s).unwrap();
        b.zero_f32(pk_sh, pool_bytes / 4, s).unwrap();
        let (tk_ref, tg_ref) = (copy(tk0, tail_bytes), copy(tg0, tail_bytes));
        b.glm5_dsa_kpool_append_f32(pk_ref, tk_ref, tg_ref, kin, gin, ape, pos, accepted, s).unwrap();
        let (tk_sh, tg_sh) = (b.alloc_device(tail_bytes).unwrap(), b.alloc_device(tail_bytes).unwrap());
        for n in [rows, accepted] {
            b.glm5_dsa_kpool_append_to_f32(pk_sh, tk0, tg0, kin, gin, ape, pos, n, Some([tk_sh, tg_sh]), s).unwrap();
        }
        assert_eq!(download(&b, tk_sh, tail_bytes, s), download(&b, tk_ref, tail_bytes, s), "tail_k, accepted={accepted}");
        assert_eq!(download(&b, tg_sh, tail_bytes, s), download(&b, tg_ref, tail_bytes, s), "tail_g, accepted={accepted}");
        // Pools completed by the accepted rows hold the same keys.
        let done_pools = (pos + accepted) / 4;
        let (a, r) = (download(&b, pk_sh, pool_bytes, s), download(&b, pk_ref, pool_bytes, s));
        assert_eq!(a[128 * 2..done_pools * 128 * 2], r[128 * 2..done_pools * 128 * 2], "pool keys, accepted={accepted}");
    }
    eprintln!("shadow-state replay matches in-place processing bit for bit");
}

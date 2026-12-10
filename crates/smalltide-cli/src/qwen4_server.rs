//! CLI runner, benchmark harness, and OpenAI-compatible HTTP server for Qwen4-35B-A3B
//! (`RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`), supporting both
//! CUDA (`sm_120`) and ROCm HIP (`gfx1201`) backends via `ComputeBackend`!

use crate::chat_format::StopMatcher;
use crate::gpu::GpuBackend;
use crate::image::{load_url as load_image_url, prepare_qwen4, Prepared as PreparedImage};
use crate::lane_prefix_cache::{
    best_checkpoint_in, common_prefix_len, select_idle_lane, KvSnapshotLike, LanePrefixState,
    ParkedConv, ParkedConvPool, PrefixCheckpointLike,
};
use crate::qwen4_chat::{
    encode_qwen4_chat, encode_qwen4_chat_full, load_qwen4_tokenizer, Qwen4ChatMessage,
    Qwen4ContentPart, Qwen4EncodeOptions, Qwen4ParseEvent, Qwen4ResponseParser, Qwen4ToolCall,
    QWEN4_IMAGE_PAD,
};
use smalltide_core::ComputeBackend;
use smalltide_io::tokenizer::Utf8Stream;
use smalltide_model_qwen4::{
    argmax_logits, pack_qwen4_model, sample_from_logits, sample_from_logits_penalized,
    BatchDecodeReq, DFlash2KvSnapshot, DensePrecision, Qwen4Engine, Qwen4EngineConfig,
    Qwen4ImageSpan, Qwen4KvPagesSnapshot, Qwen4KvSnapshot, Qwen4PrefixCheckpoint, Qwen4RescueMode,
    Qwen4TidePagerConfig, Qwen4VisionTower,
};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

impl PrefixCheckpointLike for Qwen4PrefixCheckpoint {
    fn pos(&self) -> usize {
        self.pos
    }
    fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    fn has_logits(&self) -> bool {
        self.logits.is_some()
    }
    fn host_bytes(&self) -> usize {
        Qwen4PrefixCheckpoint::host_bytes(self)
    }
}

impl KvSnapshotLike for Qwen4KvSnapshot {
    fn host_bytes(&self) -> usize {
        Qwen4KvSnapshot::host_bytes(self)
    }
}

pub fn is_qwen4_model_dir(dir: &Path) -> bool {
    let p = dir.join("config.json");
    let Ok(raw) = std::fs::read_to_string(p) else {
        return false;
    };
    raw.contains("\"qwen4_moe\"") || raw.contains("\"qwen4_moe_text\"")
}

pub fn run_qwen4_pack(model_dir: &Path, force: bool) {
    match pack_qwen4_model(model_dir, force) {
        Ok(stats) => {
            println!(
                "Packed Qwen4-35B-A3B in {:.2}s:\n  experts .stide: {} experts x {} B = {:.2} GiB\n  ple_ngram.bin:  {} rows = {:.2} GiB",
                stats.elapsed_secs,
                stats.experts_packed,
                stats.slab_bytes,
                stats.stide_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                stats.ple_rows,
                stats.ple_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }
        Err(e) => {
            eprintln!("error: pack-qwen4 failed: {e}");
            std::process::exit(1);
        }
    }
}

fn build_qwen4_config_from_args(args: &[String]) -> (Qwen4EngineConfig, String, usize, f32, bool) {
    let mut model_dir = std::env::var("SMALLTIDE_MODEL_DIR")
        .unwrap_or_else(|_| r"D:\models\Qwen4-35B-A3B-NVFP4".to_string());
    let mut dflash2_dir = std::env::var("SMALLTIDE_DFLASH2_DIR").ok().filter(|s| !s.is_empty());
    let mut drafter_mode = std::env::var("SMALLTIDE_DRAFTER")
        .unwrap_or_else(|_| "auto".to_string())
        .trim()
        .to_ascii_lowercase();
    let mut mtp_k: usize = std::env::var("SMALLTIDE_MTP_K")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let mut mtp_conf: f32 = std::env::var("SMALLTIDE_MTP_CONF")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.35);
    let mut max_seq: usize = std::env::var("SMALLTIDE_MAX_SEQ")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32_768);
    let mut kv_pool_tokens: usize = std::env::var("SMALLTIDE_KV_POOL_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let mut kv_initial_tokens: usize = std::env::var("SMALLTIDE_KV_INITIAL_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32_768);
    let mut lanes: usize = std::env::var("SMALLTIDE_LANES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let mut vram_budget_mb: usize = std::env::var("SMALLTIDE_EXPERT_VRAM_MB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let mut ram_budget_mb: usize = std::env::var("SMALLTIDE_EXPERT_RAM_MB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    let mut ple_ram_mb: usize = std::env::var("SMALLTIDE_PLE_RAM_MB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let mut prefill_chunk: usize = std::env::var("SMALLTIDE_PREFILL_CHUNK")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);
    let mut dense_prec = match std::env::var("SMALLTIDE_QWEN4_DENSE")
        .unwrap_or_else(|_| "fp8".to_string())
        .to_ascii_lowercase()
        .as_str()
    {
        "bf16" => DensePrecision::Bf16,
        _ => DensePrecision::Fp8,
    };
    let mut lm_head_prec = match std::env::var("SMALLTIDE_QWEN4_LM_HEAD")
        .unwrap_or_else(|_| "fp8".to_string())
        .to_ascii_lowercase()
        .as_str()
    {
        "bf16" => DensePrecision::Bf16,
        _ => DensePrecision::Fp8,
    };
    let mut prompt = "Write a concise Rust function that computes the Fibonacci sequence iteratively.".to_string();
    let mut max_tokens: usize = 256;
    let mut temperature: f32 = 0.0;
    let mut thinking = true;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-m" | "--model" if i + 1 < args.len() => {
                model_dir = args[i + 1].clone();
                i += 2;
            }
            "--dflash2" if i + 1 < args.len() => {
                let v = args[i + 1].clone();
                dflash2_dir = if v == "none" || v == "off" { None } else { Some(v) };
                i += 2;
            }
            "--drafter" if i + 1 < args.len() => {
                let v = args[i + 1].clone();
                let vl = v.trim().to_ascii_lowercase();
                if matches!(vl.as_str(), "auto" | "dflash2" | "mtp" | "none" | "off") {
                    drafter_mode = vl;
                } else {
                    dflash2_dir = Some(v);
                    drafter_mode = "dflash2".to_string();
                }
                i += 2;
            }
            "--mtp-k" if i + 1 < args.len() => {
                mtp_k = args[i + 1].parse().unwrap_or(mtp_k);
                i += 2;
            }
            "--mtp-conf" if i + 1 < args.len() => {
                mtp_conf = args[i + 1].parse().unwrap_or(mtp_conf);
                i += 2;
            }
            "--max-seq" if i + 1 < args.len() => {
                max_seq = args[i + 1].parse().unwrap_or(max_seq);
                i += 2;
            }
            "--kv-pool-tokens" if i + 1 < args.len() => {
                kv_pool_tokens = args[i + 1].parse().unwrap_or(kv_pool_tokens);
                i += 2;
            }
            "--kv-initial-tokens" if i + 1 < args.len() => {
                kv_initial_tokens = args[i + 1].parse().unwrap_or(kv_initial_tokens);
                i += 2;
            }
            "--lanes" if i + 1 < args.len() => {
                lanes = args[i + 1].parse().unwrap_or(lanes);
                i += 2;
            }
            "--vram-mb" if i + 1 < args.len() => {
                vram_budget_mb = args[i + 1].parse().unwrap_or(vram_budget_mb);
                i += 2;
            }
            "--ram-mb" if i + 1 < args.len() => {
                ram_budget_mb = args[i + 1].parse().unwrap_or(ram_budget_mb);
                i += 2;
            }
            "--ple-ram-mb" if i + 1 < args.len() => {
                ple_ram_mb = args[i + 1].parse().unwrap_or(ple_ram_mb);
                i += 2;
            }
            "--prefill-chunk" if i + 1 < args.len() => {
                prefill_chunk = args[i + 1].parse().unwrap_or(prefill_chunk);
                i += 2;
            }
            "--dense" if i + 1 < args.len() => {
                dense_prec = if args[i + 1].eq_ignore_ascii_case("bf16") {
                    DensePrecision::Bf16
                } else {
                    DensePrecision::Fp8
                };
                i += 2;
            }
            "--lm-head" if i + 1 < args.len() => {
                lm_head_prec = if args[i + 1].eq_ignore_ascii_case("bf16") {
                    DensePrecision::Bf16
                } else {
                    DensePrecision::Fp8
                };
                i += 2;
            }
            "-p" | "--prompt" if i + 1 < args.len() => {
                prompt = args[i + 1].clone();
                i += 2;
            }
            "-n" | "--max-tokens" if i + 1 < args.len() => {
                max_tokens = args[i + 1].parse().unwrap_or(max_tokens);
                i += 2;
            }
            "--temp" | "--temperature" if i + 1 < args.len() => {
                temperature = args[i + 1].parse().unwrap_or(temperature);
                i += 2;
            }
            "--no-think" => {
                thinking = false;
                i += 1;
            }
            other if !other.starts_with('-') && i == 0 => {
                model_dir = other.to_string();
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    let mut cfg = Qwen4EngineConfig::new(PathBuf::from(model_dir));
    let dflash_path = dflash2_dir.map(PathBuf::from);
    match drafter_mode.as_str() {
        "mtp" => {
            cfg.dflash2_dir = None;
            cfg.enable_mtp = true;
        }
        "dflash2" => {
            cfg.dflash2_dir = dflash_path;
            cfg.enable_mtp = false;
        }
        "none" | "off" => {
            cfg.dflash2_dir = None;
            cfg.enable_mtp = false;
        }
        _ => {
            if dflash_path.as_ref().is_some_and(|p| p.exists()) {
                cfg.dflash2_dir = dflash_path;
                cfg.enable_mtp = false;
            } else {
                cfg.dflash2_dir = None;
                cfg.enable_mtp = true;
            }
        }
    }
    cfg.mtp_k = mtp_k.clamp(1, 7);
    cfg.mtp_conf = if mtp_conf.is_finite() { mtp_conf.clamp(0.0, 0.999) } else { 0.0 };
    if kv_pool_tokens > 0 && kv_pool_tokens < max_seq {
        eprintln!(
            "error: SMALLTIDE_KV_POOL_TOKENS ({kv_pool_tokens}) must be >= SMALLTIDE_MAX_SEQ ({max_seq}) (or 0/unset to match SMALLTIDE_MAX_SEQ)"
        );
        std::process::exit(2);
    }
    cfg.max_seq = max_seq;
    cfg.kv_pool_tokens = kv_pool_tokens;
    cfg.kv_initial_tokens = kv_initial_tokens;
    cfg.lanes = lanes.max(1);
    cfg.prefill_chunk = prefill_chunk;
    cfg.dense_precision = dense_prec;
    cfg.lm_head_precision = lm_head_prec;
    cfg.ple_ram_cache_mb = ple_ram_mb;
    let rescue_mode = match std::env::var("SMALLTIDE_RESCUE_MODE")
        .unwrap_or_else(|_| "threshold".to_string())
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "exact" => Qwen4RescueMode::Exact,
        "disabled" | "off" | "none" => Qwen4RescueMode::Disabled,
        _ => Qwen4RescueMode::Threshold,
    };
    let rescue_threshold: f32 = std::env::var("SMALLTIDE_RESCUE_THRESHOLD")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.10);
    let rescue_must_threshold: f32 = std::env::var("SMALLTIDE_RESCUE_MUST_THRESHOLD")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.25);
    let rescue_budget: usize = std::env::var("SMALLTIDE_RESCUE_BUDGET")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(160);
    let priors_update = std::env::var("SMALLTIDE_PRIORS_UPDATE")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(false);
    cfg.pager = Qwen4TidePagerConfig {
        vram_budget_mb,
        ram_budget_mb,
        rescue_ring_slots: 48,
        vram_headroom_mb: 1024,
        rescue_mode,
        rescue_threshold,
        rescue_must_threshold,
        rescue_budget,
        priors_update,
    };
    (cfg, prompt, max_tokens, temperature, thinking)
}

/// Runs a single prompt generation + full speed/residency/DFlash2 benchmark.
pub fn run_qwen4_generate(args: &[String]) {
    let (ecfg, prompt, max_tokens, temperature, thinking) = build_qwen4_config_from_args(args);
    let tok = match load_qwen4_tokenizer(&ecfg.model_dir) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: load Qwen4 tokenizer: {e}");
            std::process::exit(1);
        }
    };

    let backend = Arc::new(GpuBackend::new_auto().unwrap_or_else(|e| {
        eprintln!("error: init GPU backend: {e}");
        std::process::exit(1);
    }));
    let bench_suite = args.iter().any(|a| a == "--bench-suite");
    let bench_prefill: Option<usize> = args
        .windows(2)
        .find(|w| w[0] == "--bench-prefill")
        .and_then(|w| w[1].parse().ok());
    let kl_dump: Option<String> = args
        .windows(2)
        .find(|w| w[0] == "--kl-dump")
        .map(|w| w[1].clone());
    let kl_eval: Option<String> = args
        .windows(2)
        .find(|w| w[0] == "--kl-eval")
        .map(|w| w[1].clone());
    let kl_corpus: Option<String> = args
        .windows(2)
        .find(|w| w[0] == "--kl-corpus")
        .map(|w| w[1].clone());
    run_qwen4_generate_with(
        backend,
        ecfg,
        &tok,
        &prompt,
        max_tokens,
        temperature,
        thinking,
        bench_suite,
        bench_prefill,
        kl_dump.as_deref(),
        kl_eval.as_deref(),
        kl_corpus.as_deref(),
    );
}

#[allow(clippy::too_many_arguments)]
fn run_qwen4_generate_with<B: ComputeBackend>(
    backend: Arc<B>,
    ecfg: Qwen4EngineConfig,
    tok: &smalltide_io::tokenizer::BpeTokenizer,
    prompt: &str,
    max_tokens: usize,
    temperature: f32,
    thinking: bool,
    bench_suite: bool,
    bench_prefill: Option<usize>,
    kl_dump: Option<&str>,
    kl_eval: Option<&str>,
    kl_corpus: Option<&str>,
) {
    let info = backend.device_info().unwrap();
    eprintln!(
        "[qwen4] Backend: {} ({}, {:.2} GiB total, {:.2} GiB free)",
        info.backend_name,
        info.device_name,
        info.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        info.free_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    let mut engine = match Qwen4Engine::load(backend, ecfg) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("error: load Qwen4Engine: {e}");
            std::process::exit(1);
        }
    };

    let msgs = vec![Qwen4ChatMessage::simple("user", prompt)];
    let prompt_ids = encode_qwen4_chat(tok, &msgs, thinking, None);
    eprintln!("[qwen4] Prompt: {} tokens", prompt_ids.len());

    if kl_dump.is_some() || kl_eval.is_some() {
        run_qwen4_kl_eval(&mut engine, tok, kl_dump, kl_eval, kl_corpus);
        return;
    }

    if let Some(target_len) = bench_prefill {
        let mut long_ids = Vec::with_capacity(target_len);
        while long_ids.len() < target_len {
            let take = (target_len - long_ids.len()).min(prompt_ids.len());
            long_ids.extend_from_slice(&prompt_ids[..take]);
        }
        for pass in ["cold", "warm"] {
            engine.reset().expect("reset pf");
            if let Some(ref p) = engine.ple {
                let _ = p.take_io_ms();
            }
            let t0 = Instant::now();
            let _ = engine.prefill(&long_ids).expect("prefill bench");
            let sec = t0.elapsed().as_secs_f64();
            let ple_ms = engine.ple.as_ref().map(|p| p.take_io_ms()).unwrap_or(0.0);
            eprintln!(
                "[bench-prefill] {} ({} tok, chunk={}): {:.1} ms = {:.1} tok/s (ple_io={:.1}ms)",
                pass,
                long_ids.len(),
                engine.prefill_chunk,
                sec * 1000.0,
                long_ids.len() as f64 / sec.max(1e-6),
                ple_ms,
            );
        }
        return;
    }

    if bench_suite {
        use smalltide_model_qwen4::forward::DFlashTapMode;
        let run_len = max_tokens.min(128);
        // 1. Baseline greedy without DFlash2 (records exact reference token sequence + warm PLE pass!)
        let saved_df = engine.dflash2.take();
        engine.reset().expect("reset base");
        if let Some(ref p) = engine.ple {
            let _ = p.take_io_ms();
        }
        let first_tok = argmax_logits(engine.prefill(&prompt_ids).expect("prefill"));
        let mut base_toks = vec![first_tok];
        let mut cur = first_tok;
        let t0 = Instant::now();
        while base_toks.len() < run_len && !engine.is_stop_token(cur) {
            cur = engine.decode_step_greedy(cur).expect("decode");
            base_toks.push(cur);
        }
        let dt_base = t0.elapsed().as_secs_f64();
        let ple_cold = engine.ple.as_ref().map(|p| p.take_io_ms()).unwrap_or(0.0);
        eprintln!(
            "[bench] Baseline (no DFlash2, cold PLE): {} tok in {:.3}s = {:.1} tok/s (ple_io={:.1}ms)",
            base_toks.len() - 1,
            dt_base,
            (base_toks.len() - 1) as f64 / dt_base.max(1e-6),
            ple_cold
        );
        // Repeat baseline with warm PLE cache so we see pure GPU single-token decode tok/s!
        engine.reset().expect("reset base2");
        if let Some(ref p) = engine.ple {
            let _ = p.take_io_ms();
        }
        let first_tok2 = argmax_logits(engine.prefill(&prompt_ids).expect("prefill2"));
        let mut cur2 = first_tok2;
        let mut cnt2 = 1usize;
        let t1 = Instant::now();
        while cnt2 < run_len && !engine.is_stop_token(cur2) {
            cur2 = engine.decode_step_greedy(cur2).expect("decode2");
            cnt2 += 1;
        }
        let dt_base2 = t1.elapsed().as_secs_f64();
        let ple_warm = engine.ple.as_ref().map(|p| p.take_io_ms()).unwrap_or(0.0);
        eprintln!(
            "[bench] Baseline (no DFlash2, warm PLE): {} tok in {:.3}s = {:.1} tok/s (ple_io={:.1}ms)",
            cnt2 - 1,
            dt_base2,
            (cnt2 - 1) as f64 / dt_base2.max(1e-6),
            ple_warm
        );
        engine.dflash2 = saved_df;

        if engine.dflash2.is_some() {
            let modes = [
                ("next_attn", DFlashTapMode::NextAttnMix),
                ("mlp_mix", DFlashTapMode::MlpMix),
                ("final_mix", DFlashTapMode::FinalMixer),
                ("mlp_out", DFlashTapMode::MlpOut),
                ("sum", DFlashTapMode::SumStreams),
                ("mean", DFlashTapMode::MeanStreams),
                ("stream0", DFlashTapMode::Stream0),
            ];
            let mut best_mode = DFlashTapMode::MlpMix;
            let mut best_al = 0.0f64;
            for (name, mode) in modes {
                engine.reset().expect("reset df");
                engine.tap_mode = mode;
                engine.spec_stats = Default::default();
                if let Some(ref p) = engine.ple {
                    let _ = p.take_io_ms();
                }
                let f0 = argmax_logits(engine.prefill(&prompt_ids).expect("prefill df"));
                let mut toks = vec![f0];
                let mut cur = f0;
                let td = Instant::now();
                while toks.len() < run_len && !engine.is_stop_token(cur) {
                    let em = engine.speculative_step_greedy(cur).expect("spec");
                    for &t in &em {
                        if toks.len() >= run_len {
                            break;
                        }
                        toks.push(t);
                        cur = t;
                        if engine.is_stop_token(t) {
                            break;
                        }
                    }
                }
                let sec = td.elapsed().as_secs_f64();
                let ple_ms = engine.ple.as_ref().map(|p| p.take_io_ms()).unwrap_or(0.0);
                let st = &engine.spec_stats;
                let al = st.avg_accept_len();
                let tps = (toks.len() - 1) as f64 / sec.max(1e-6);
                let first_diff = toks
                    .iter()
                    .zip(base_toks.iter())
                    .position(|(a, b)| a != b);
                let parity = match first_diff {
                    None if toks.len() == base_toks.len() => "EXACT MATCH".to_string(),
                    Some(p) => format!("DIFF@{p} (df={} vs base={})", toks[p], base_toks[p]),
                    None => format!("LEN {} vs {}", toks.len(), base_toks.len()),
                };
                let steps = st.steps.max(1) as f64;
                eprintln!(
                    "[bench] DFlash2 tap={:<9} | AL={:.2} | {:>5.1} tok/s | draft={:.2}ms ver={:.2}ms (ple={:.2}ms) rb={:.2}ms/step | {}",
                    name,
                    al,
                    tps,
                    st.draft_ms / steps,
                    st.verify_ms / steps,
                    ple_ms / steps,
                    st.rollback_ms / steps,
                    parity,
                );
                if al > best_al {
                    best_al = al;
                    best_mode = mode;
                }
            }
            // Run longer 256-token pass on winning tap mode (twice: cold PLE + warm PLE!)
            for pass in ["cold", "warm"] {
                engine.reset().expect("reset best");
                engine.tap_mode = best_mode;
                engine.spec_stats = Default::default();
                if let Some(ref p) = engine.ple {
                    let _ = p.take_io_ms();
                }
                let f0 = argmax_logits(engine.prefill(&prompt_ids).expect("prefill best"));
                let mut toks = vec![f0];
                let mut cur = f0;
                let td = Instant::now();
                while toks.len() < max_tokens && !engine.is_stop_token(cur) {
                    let em = engine.speculative_step_greedy(cur).expect("spec best");
                    for &t in &em {
                        if toks.len() >= max_tokens {
                            break;
                        }
                        toks.push(t);
                        cur = t;
                        if engine.is_stop_token(t) {
                            break;
                        }
                    }
                }
                let sec = td.elapsed().as_secs_f64();
                let ple_ms = engine.ple.as_ref().map(|p| p.take_io_ms()).unwrap_or(0.0);
                let st = &engine.spec_stats;
                let steps = st.steps.max(1) as f64;
                eprintln!(
                    "[bench] WINNER ({:?}, {}, {} tok): AL={:.2} | {:.1} tok/s ({:.3}s) | draft={:.2}ms ver={:.2}ms (ple={:.2}ms) rb={:.2}ms/step",
                    best_mode,
                    pass,
                    toks.len() - 1,
                    st.avg_accept_len(),
                    (toks.len() - 1) as f64 / sec.max(1e-6),
                    sec,
                    st.draft_ms / steps,
                    st.verify_ms / steps,
                    ple_ms / steps,
                    st.rollback_ms / steps,
                );
                if pass == "warm" {
                    println!("{}", tok.decode(&toks));
                }
            }
        }
        return;
    }

    let t_pf = Instant::now();
    let first_logits = engine.prefill(&prompt_ids).expect("prefill failed");
    let pf_secs = t_pf.elapsed().as_secs_f64();
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let first_tok = if temperature <= 1e-4 {
        argmax_logits(first_logits)
    } else {
        sample_from_logits(first_logits, temperature, 0.95, 20, &mut rng)
    };
    eprintln!(
        "[qwen4] Prefill: {} tok in {:.1} ms ({:.1} tok/s)",
        prompt_ids.len(),
        pf_secs * 1000.0,
        prompt_ids.len() as f64 / pf_secs.max(1e-6),
    );

    let mut generated = vec![first_tok];
    let mut utf8 = Utf8Stream::default();
    let s0 = utf8.push(tok.token_bytes(first_tok));
    if !s0.is_empty() {
        print!("{s0}");
        let _ = std::io::stdout().flush();
    }

    let t_dec = Instant::now();
    let mut cur = first_tok;
    let use_dflash = engine.dflash2.is_some() || engine.mtp.is_some();
    while generated.len() < max_tokens && !engine.is_stop_token(cur) {
        if use_dflash {
            let emitted = if temperature <= 1e-4 {
                engine
                    .speculative_step_greedy(cur)
                    .expect("speculative_step_greedy failed")
            } else {
                engine
                    .speculative_step_sampled(cur, temperature, 0.95, 20, &mut rng)
                    .expect("speculative_step_sampled failed")
            };
            for &tid in &emitted {
                if generated.len() >= max_tokens {
                    break;
                }
                generated.push(tid);
                cur = tid;
                if engine.is_stop_token(tid) {
                    break;
                }
                let s = utf8.push(tok.token_bytes(tid));
                if !s.is_empty() {
                    print!("{s}");
                    let _ = std::io::stdout().flush();
                }
            }
        } else {
            let next = if temperature <= 1e-4 {
                engine.decode_step_greedy(cur).expect("decode_step_greedy failed")
            } else {
                let lg = engine.decode_step(cur).expect("decode_step failed");
                sample_from_logits(lg, temperature, 0.95, 20, &mut rng)
            };
            generated.push(next);
            cur = next;
            if engine.is_stop_token(next) {
                break;
            }
            let s = utf8.push(tok.token_bytes(next));
            if !s.is_empty() {
                print!("{s}");
                let _ = std::io::stdout().flush();
            }
        }
    }
    let tail = utf8.finish();
    if !tail.is_empty() {
        print!("{tail}");
    }
    println!();
    let dec_secs = t_dec.elapsed().as_secs_f64();
    let gen_dec = generated.len().saturating_sub(1);
    let ps = &engine.pager.stats;
    let total_acc = ps.vram_hits + ps.ram_rescues + ps.nvme_rescues;
    let hit_pct = if total_acc > 0 {
        100.0 * ps.vram_hits as f64 / total_acc as f64
    } else {
        100.0
    };
    let ple_info = engine
        .ple
        .as_ref()
        .map(|p| {
            let (h, m) = p.cache_stats();
            format!(" | PLE cache: {h} hits / {m} nvme")
        })
        .unwrap_or_default();
    let spec_info = if use_dflash {
        format!(
            " | DFlash2: AL={:.2} ({} steps, {}/{} drafts)",
            engine.spec_stats.avg_accept_len(),
            engine.spec_stats.steps,
            engine.spec_stats.accepted,
            engine.spec_stats.drafted,
        )
    } else {
        String::new()
    };
    eprintln!(
        "[qwen4] Decode: {} tok in {:.2}s ({:.1} tok/s) | VRAM hit: {:.1}% (res={}/{}, ram_res={}, nvme_res={}){}{}",
        gen_dec,
        dec_secs,
        gen_dec as f64 / dec_secs.max(1e-6),
        hit_pct,
        ps.vram_resident,
        ps.total_experts,
        ps.ram_rescues,
        ps.nvme_rescues,
        spec_info,
        ple_info,
    );
}

/// Teacher-forced exact full-vocabulary KL divergence, Top-1/Top-5 agreement, Perplexity, and
/// real DFlash 2 decode throughput benchmark across multi-domain passages.
fn run_qwen4_kl_eval<B: ComputeBackend>(
    engine: &mut Qwen4Engine<B>,
    tok: &smalltide_io::tokenizer::BpeTokenizer,
    kl_dump: Option<&str>,
    kl_eval: Option<&str>,
    kl_corpus: Option<&str>,
) {
    let raw_corpus = if let Some(path) = kl_corpus {
        std::fs::read_to_string(path).expect("read --kl-corpus file")
    } else {
        "Explain how a lock-free single-producer single-consumer ring buffer works in Rust with Acquire/Release memory ordering, cache-line padding to prevent false sharing, and power-of-two masking.".to_string()
    };
    let passages: Vec<Vec<u32>> = raw_corpus
        .split("\n===PASSAGE===\n")
        .map(|p| tok.encode(p.trim()))
        .filter(|ids| ids.len() >= 48)
        .collect();
    assert!(!passages.is_empty(), "kl corpus must contain at least one passage >= 48 tokens");

    let vocab = engine.cfg.vocab_size;
    let total_eval_tokens: usize = passages.iter().map(|ids| ids.len() - 32).sum();
    eprintln!(
        "[kl-eval] Corpus: {} passages, {} teacher-forced decode tokens (vocab={vocab})",
        passages.len(),
        total_eval_tokens
    );

    let log_softmax_stats = |logits: &[f32]| -> (f64, u32, [u32; 5]) {
        let mut max_v = f32::NEG_INFINITY;
        let mut top5 = [(f32::NEG_INFINITY, 0u32); 5];
        for (i, &v) in logits.iter().enumerate() {
            if v > max_v {
                max_v = v;
            }
            if v > top5[4].0 {
                top5[4] = (v, i as u32);
                let mut j = 4usize;
                while j > 0 && top5[j].0 > top5[j - 1].0 {
                    top5.swap(j, j - 1);
                    j -= 1;
                }
            }
        }
        let m = max_v as f64;
        let mut sum = 0.0f64;
        for &v in logits {
            sum += ((v as f64) - m).exp();
        }
        let lse = m + sum.ln();
        let top5_ids = [top5[0].1, top5[1].1, top5[2].1, top5[3].1, top5[4].1];
        (lse, top5_ids[0], top5_ids)
    };

    if let Some(dump_path) = kl_dump {
        let file = std::fs::File::create(dump_path).expect("create --kl-dump file");
        let mut w = std::io::BufWriter::with_capacity(8 * 1024 * 1024, file);
        w.write_all(&(total_eval_tokens as u32).to_le_bytes()).unwrap();
        w.write_all(&(vocab as u32).to_le_bytes()).unwrap();

        let mut nll_sum = 0.0f64;
        let mut n_tok = 0usize;
        let t0 = Instant::now();
        for (pi, ids) in passages.iter().enumerate() {
            engine.reset().expect("reset kl dump");
            let mut logits = engine.prefill(&ids[..32]).expect("prefill kl").to_vec();
            for pos in 32..ids.len() {
                let target = ids[pos];
                let (lse, top1, _) = log_softmax_stats(&logits);
                let lp_target = (logits[target as usize] as f64) - lse;
                nll_sum -= lp_target;
                n_tok += 1;

                w.write_all(&target.to_le_bytes()).unwrap();
                w.write_all(&top1.to_le_bytes()).unwrap();
                let raw_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(logits.as_ptr() as *const u8, vocab * 4)
                };
                w.write_all(raw_bytes).unwrap();

                if pos + 1 < ids.len() {
                    logits = engine.decode_step(target).expect("decode kl").to_vec();
                }
            }
            eprintln!(
                "[kl-dump] passage {}/{} ({} tok) done ({:.2}s)",
                pi + 1,
                passages.len(),
                ids.len() - 32,
                t0.elapsed().as_secs_f64()
            );
        }
        w.flush().unwrap();
        let ref_ppl = (nll_sum / (n_tok.max(1) as f64)).exp();

        let (speed_tps, spec_al) = bench_qwen4_dflash_speed(engine, tok);
        let j = serde_json::json!({
            "mode": "reference",
            "vram_experts": engine.pager.vram_cap,
            "total_experts": engine.pager.stats.total_experts,
            "eval_tokens": n_tok,
            "ref_ppl": ref_ppl,
            "cand_ppl": ref_ppl,
            "kl_mean": 0.0,
            "kl_median": 0.0,
            "kl_p95": 0.0,
            "top1_pct": 100.0,
            "top5_pct": 100.0,
            "vram_hit_pct": 100.0,
            "skipped_weight_pct": 0.0,
            "ram_rescues": 0,
            "nvme_rescues": 0,
            "dflash_tok_s": speed_tps,
            "dflash_al": spec_al,
        });
        println!("[kl-eval-json] {j}");
        return;
    }

    if let Some(eval_path) = kl_eval {
        let file = std::fs::File::open(eval_path).expect("open --kl-eval file");
        let mut r = std::io::BufReader::with_capacity(8 * 1024 * 1024, file);
        let mut hdr = [0u8; 8];
        r.read_exact(&mut hdr).unwrap();
        let ref_n = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
        let ref_vocab = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
        assert_eq!(ref_n, total_eval_tokens, "corpus token count mismatch vs ref dump");
        assert_eq!(ref_vocab, vocab, "vocab mismatch vs ref dump");

        let mut ref_logits = vec![0.0f32; vocab];
        let mut kl_vals: Vec<f64> = Vec::with_capacity(ref_n);
        let mut ref_nll_sum = 0.0f64;
        let mut cand_nll_sum = 0.0f64;
        let mut top1_hits = 0usize;
        let mut top5_hits = 0usize;
        let mut n_tok = 0usize;
        let mut steps_since_reb = 0usize;

        engine.pager.stats.vram_hits = 0;
        engine.pager.stats.ram_rescues = 0;
        engine.pager.stats.nvme_rescues = 0;
        engine.pager.stats.rescues_skipped = 0;
        engine.pager.stats.routed_weight_total = 0.0;
        engine.pager.stats.routed_weight_skipped = 0.0;

        let t0 = Instant::now();
        for (pi, ids) in passages.iter().enumerate() {
            engine.reset().expect("reset kl eval");
            let mut logits = engine.prefill(&ids[..32]).expect("prefill kl").to_vec();
            for pos in 32..ids.len() {
                let target = ids[pos];
                let mut rec_hdr = [0u8; 8];
                r.read_exact(&mut rec_hdr).unwrap();
                let ref_target = u32::from_le_bytes(rec_hdr[0..4].try_into().unwrap());
                let ref_top1 = u32::from_le_bytes(rec_hdr[4..8].try_into().unwrap());
                assert_eq!(ref_target, target);
                let ref_bytes: &mut [u8] = unsafe {
                    std::slice::from_raw_parts_mut(ref_logits.as_mut_ptr() as *mut u8, vocab * 4)
                };
                r.read_exact(ref_bytes).unwrap();

                let (lse_r, _, _) = log_softmax_stats(&ref_logits);
                let (lse_c, cand_top1, cand_top5) = log_softmax_stats(&logits);
                if cand_top1 == ref_top1 {
                    top1_hits += 1;
                }
                if cand_top5.contains(&ref_top1) {
                    top5_hits += 1;
                }
                ref_nll_sum -= (ref_logits[target as usize] as f64) - lse_r;
                cand_nll_sum -= (logits[target as usize] as f64) - lse_c;

                let mut kl = 0.0f64;
                for v in 0..vocab {
                    let lpr = (ref_logits[v] as f64) - lse_r;
                    let pr = lpr.exp();
                    if pr > 1e-12 {
                        let lpc = (logits[v] as f64) - lse_c;
                        kl += pr * (lpr - lpc);
                    }
                }
                kl_vals.push(kl.max(0.0));
                n_tok += 1;

                if pos + 1 < ids.len() {
                    logits = engine.decode_step(target).expect("decode kl").to_vec();
                    steps_since_reb += 1;
                    if !engine.pager.all_resident && steps_since_reb >= 64 {
                        steps_since_reb = 0;
                        let _ = engine.adaptive_rebalance(32);
                    }
                }
            }
            if !engine.pager.all_resident {
                let _ = engine.adaptive_rebalance(128);
            }
            eprintln!(
                "[kl-eval] passage {}/{} ({} tok) done ({:.2}s)",
                pi + 1,
                passages.len(),
                ids.len() - 32,
                t0.elapsed().as_secs_f64()
            );
        }

        let ps = &engine.pager.stats;
        let tot_routes = ps.vram_hits + ps.ram_rescues + ps.nvme_rescues + ps.rescues_skipped;
        let vram_hit_pct = if tot_routes > 0 {
            100.0 * (ps.vram_hits as f64) / (tot_routes as f64)
        } else {
            100.0
        };
        let skipped_wt_pct = if ps.routed_weight_total > 0.0 {
            100.0 * ps.routed_weight_skipped / ps.routed_weight_total
        } else {
            0.0
        };
        let ram_rescues = ps.ram_rescues;
        let nvme_rescues = ps.nvme_rescues;

        kl_vals.sort_by(|a, b| a.total_cmp(b));
        let kl_mean = kl_vals.iter().sum::<f64>() / (kl_vals.len().max(1) as f64);
        let kl_median = kl_vals[kl_vals.len() / 2];
        let kl_p95 = kl_vals[(kl_vals.len() * 95 / 100).min(kl_vals.len() - 1)];
        let ref_ppl = (ref_nll_sum / (n_tok as f64)).exp();
        let cand_ppl = (cand_nll_sum / (n_tok as f64)).exp();

        let (speed_tps, spec_al) = bench_qwen4_dflash_speed(engine, tok);
        let j = serde_json::json!({
            "mode": "paged",
            "vram_experts": engine.pager.vram_cap,
            "total_experts": engine.pager.stats.total_experts,
            "eval_tokens": n_tok,
            "ref_ppl": ref_ppl,
            "cand_ppl": cand_ppl,
            "kl_mean": kl_mean,
            "kl_median": kl_median,
            "kl_p95": kl_p95,
            "top1_pct": 100.0 * (top1_hits as f64) / (n_tok as f64),
            "top5_pct": 100.0 * (top5_hits as f64) / (n_tok as f64),
            "vram_hit_pct": vram_hit_pct,
            "skipped_weight_pct": skipped_wt_pct,
            "ram_rescues": ram_rescues,
            "nvme_rescues": nvme_rescues,
            "dflash_tok_s": speed_tps,
            "dflash_al": spec_al,
        });
        println!("[kl-eval-json] {j}");
    }
}

/// Runs 2 realistic 256-token greedy DFlash2 generations (code + prose) and returns `(tok/s, AL)`.
fn bench_qwen4_dflash_speed<B: ComputeBackend>(
    engine: &mut Qwen4Engine<B>,
    tok: &smalltide_io::tokenizer::BpeTokenizer,
) -> (f64, f64) {
    let prompts = [
        "Write a concise Rust function implementing Dijkstra's shortest path algorithm with BinaryHeap, including a brief usage example.",
        "Explain how modern NVMe SSDs manage wear leveling, garbage collection, and write amplification in clear technical prose.",
    ];
    engine.spec_stats = Default::default();
    let mut total_gen = 0usize;
    let mut total_secs = 0.0f64;
    for p in prompts {
        let msgs = vec![Qwen4ChatMessage::simple("user", p)];
        let ids = encode_qwen4_chat(tok, &msgs, false, None);
        engine.reset().expect("reset speed bench");
        let f0 = argmax_logits(engine.prefill(&ids).expect("prefill speed"));
        let mut cur = f0;
        let mut gen = 1usize;
        let t0 = Instant::now();
        while gen < 256 && !engine.is_stop_token(cur) {
            let em = if engine.dflash2.is_some() || engine.mtp.is_some() {
                engine.speculative_step_greedy(cur).expect("spec speed")
            } else {
                vec![engine.decode_step_greedy(cur).expect("dec speed")]
            };
            for &t in &em {
                if gen >= 256 {
                    break;
                }
                gen += 1;
                cur = t;
                if engine.is_stop_token(t) {
                    break;
                }
            }
        }
        total_secs += t0.elapsed().as_secs_f64();
        total_gen += gen.saturating_sub(1);
    }
    (total_gen as f64 / total_secs.max(1e-6), engine.spec_stats.avg_accept_len())
}

/// Multi-lane concurrent OpenAI-compatible HTTP server with common paged prefix cache for Qwen4.
pub fn run_qwen4_serve(args: &[String]) {
    let (mut ecfg, _prompt, _max_tokens, _temp, _thinking) = build_qwen4_config_from_args(args);
    let mut host = std::env::var("SMALLTIDE_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
    let mut port: u16 = std::env::var("SMALLTIDE_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8080);
    let explicit_lanes = std::env::var("SMALLTIDE_LANES").is_ok()
        || args.iter().any(|a| a == "--lanes");
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--host" if i + 1 < args.len() => {
                host = args[i + 1].clone();
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse().unwrap_or(port);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let tok = load_qwen4_tokenizer(&ecfg.model_dir).expect("load Qwen4 tokenizer");
    let backend = Arc::new(GpuBackend::new_auto().unwrap_or_else(|e| {
        eprintln!("error: init GPU backend: {e}");
        std::process::exit(1);
    }));
    if !explicit_lanes {
        let total_vram = backend.device_info().map(|d| d.total_vram_bytes).unwrap_or(0);
        ecfg.lanes = if total_vram >= 40 * 1024 * 1024 * 1024 { 4 } else { 2 };
    }
    run_qwen4_serve_with(backend, ecfg, tok, &host, port);
}

fn parse_thinking_controls(
    json: &serde_json::Value,
) -> (Option<bool>, Option<String>, bool) {
    let kwargs = json.get("chat_template_kwargs");
    let enable_thinking = json
        .get("enable_thinking")
        .and_then(|v| v.as_bool())
        .or_else(|| {
            kwargs
                .and_then(|k| k.get("enable_thinking"))
                .and_then(|v| v.as_bool())
        });
    let reasoning_effort = json
        .get("reasoning_effort")
        .and_then(|v| v.as_str())
        .or_else(|| {
            json.get("reasoning")
                .and_then(|r| r.get("effort"))
                .and_then(|v| v.as_str())
        })
        .or_else(|| {
            kwargs
                .and_then(|k| k.get("reasoning_effort"))
                .and_then(|v| v.as_str())
        })
        .map(|s| s.to_string());
    let preserve_thinking = json
        .get("preserve_thinking")
        .and_then(|v| v.as_bool())
        .or_else(|| {
            kwargs
                .and_then(|k| k.get("preserve_thinking"))
                .and_then(|v| v.as_bool())
        })
        .unwrap_or(true);
    (enable_thinking, reasoning_effort, preserve_thinking)
}

fn parse_stop_strings(json: &serde_json::Value) -> Vec<String> {
    match json.get("stop") {
        Some(serde_json::Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().filter(|s| !s.is_empty()).map(str::to_string))
            .collect(),
        _ => Vec::new(),
    }
}

/// Parses OpenAI `tools` + `tool_choice` + `parallel_tool_calls`.
/// Returns `(effective_tools, forced_tool, require_tool, single_tool_call)`.
fn parse_tools_and_choice(
    json: &serde_json::Value,
) -> (Vec<serde_json::Value>, Option<String>, bool, bool) {
    let raw_tools: Vec<serde_json::Value> = json
        .get("tools")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    if raw_tools.is_empty() {
        return (Vec::new(), None, false, false);
    }
    let parallel = json
        .get("parallel_tool_calls")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    match json.get("tool_choice") {
        Some(serde_json::Value::String(s)) if s.eq_ignore_ascii_case("none") => {
            (Vec::new(), None, false, false)
        }
        Some(serde_json::Value::String(s)) if s.eq_ignore_ascii_case("required") => {
            (raw_tools, None, true, !parallel)
        }
        Some(serde_json::Value::Object(obj)) => {
            let name = obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .or_else(|| obj.get("name").and_then(|v| v.as_str()))
                .map(str::to_string);
            if let Some(fname) = name {
                let filtered: Vec<serde_json::Value> = raw_tools
                    .iter()
                    .filter(|t| {
                        t.get("function")
                            .and_then(|f| f.get("name"))
                            .or_else(|| t.get("name"))
                            .and_then(|v| v.as_str())
                            == Some(fname.as_str())
                    })
                    .cloned()
                    .collect();
                let eff = if filtered.is_empty() { raw_tools } else { filtered };
                (eff, Some(fname), true, true)
            } else {
                (raw_tools, None, false, !parallel)
            }
        }
        _ => (raw_tools, None, false, !parallel),
    }
}

fn default_qwen4_max_tokens() -> usize {
    std::env::var("SMALLTIDE_MAX_TOKENS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(131_072)
}

fn default_qwen4_temperature() -> f32 {
    std::env::var("SMALLTIDE_TEMPERATURE")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.6)
}

fn default_qwen4_thinking_temperature() -> f32 {
    std::env::var("SMALLTIDE_THINKING_TEMPERATURE")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.93)
}

fn thermal_kick_enabled() -> bool {
    std::env::var("SMALLTIDE_THERMAL_KICK")
        .map(|v| {
            let s = v.trim();
            s != "0" && !s.eq_ignore_ascii_case("false") && !s.eq_ignore_ascii_case("off")
        })
        .unwrap_or(false)
}

fn thermal_kick_tokens() -> usize {
    std::env::var("SMALLTIDE_THERMAL_KICK_TOKENS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(12)
}

fn thermal_kick_delta() -> f32 {
    std::env::var("SMALLTIDE_THERMAL_KICK_DELTA")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(0.22)
}

/// Per-lane Adaptive Thermal-Kick state inside `<think>`.
///
/// When a genuine repetition loop or paraphrased 8-gram spiral is detected inside `<think>`,
/// instead of aborting generation or applying destructive `repetition_penalty`, this transiently
/// spikes sampling temperature for a short burst (default 12 tokens) to kick the trajectory out
/// of the local attractor, then smoothly returns to `thinking_temperature` (and immediately
/// cancels on `</think>` so final answers stay clean low-pass).
#[derive(Default)]
struct ThermalKickState {
    think_window: Vec<u32>,
    kick_left: usize,
    kick_temp: f32,
    cooldown: usize,
    kick_count: u32,
}

impl ThermalKickState {
    fn reset_think(&mut self) {
        self.think_window.clear();
        self.kick_left = 0;
        self.cooldown = 0;
    }

    fn effective_temp(&self, in_think: bool, base_think_temp: f32, answer_temp: f32) -> f32 {
        if !in_think {
            return answer_temp;
        }
        if self.kick_left > 0 && base_think_temp > 1e-4 {
            self.kick_temp
        } else {
            base_think_temp
        }
    }

    /// Detects an exact 3x periodic motif (`p in 4..=128`) or a fuzzy 8-gram spiral inside `<think>`.
    fn detect_think_loop(window: &[u32]) -> Option<&'static str> {
        let n = window.len();
        let max_p = (n / 3).min(128);
        for p in 4..=max_p {
            let a = &window[n - p..n];
            let b = &window[n - 2 * p..n - p];
            if a == b && a == &window[n - 3 * p..n - 2 * p] {
                return Some("periodic");
            }
        }
        if n >= 256 {
            let tail_len = 48usize;
            let tail = &window[n - tail_len..n];
            let prior_start = n.saturating_sub(tail_len + 768);
            let prior = &window[prior_start..n - tail_len];
            if prior.len() >= 16 {
                let mut counts: std::collections::HashMap<[u32; 8], u16> =
                    std::collections::HashMap::with_capacity(prior.len().min(512));
                for gram in prior.windows(8) {
                    let key: [u32; 8] = gram.try_into().unwrap();
                    *counts.entry(key).or_insert(0) += 1;
                }
                let total = tail.len() - 7;
                let hits = tail
                    .windows(8)
                    .filter(|g| {
                        let key: [u32; 8] = (*g).try_into().unwrap();
                        counts.get(&key).copied().unwrap_or(0) >= 2
                    })
                    .count();
                if hits * 100 >= total * 65 {
                    return Some("8gram-spiral");
                }
            }
        }
        None
    }

    /// Advances state by one emitted token inside `<think>`. Returns `Some((reason, kick_temp, count))`
    /// when a new Thermal Kick is triggered.
    fn on_think_token(
        &mut self,
        tid: u32,
        base_think_temp: f32,
        enabled: bool,
        kick_len: usize,
        kick_delta: f32,
    ) -> Option<(&'static str, f32, u32)> {
        if self.think_window.len() >= 1024 {
            self.think_window.remove(0);
        }
        self.think_window.push(tid);
        if self.kick_left > 0 {
            self.kick_left -= 1;
            if self.kick_left == 0 {
                self.cooldown = 48;
            }
            return None;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return None;
        }
        if !enabled || base_think_temp <= 1e-4 || self.think_window.len() < 12 {
            return None;
        }
        if self.think_window.len() % 8 != 0 {
            return None;
        }
        if let Some(reason) = Self::detect_think_loop(&self.think_window) {
            self.kick_count += 1;
            let escal = 0.05 * self.kick_count.saturating_sub(1).min(3) as f32;
            // Stay below the 1.00 diffusive cliff (1,188-trial GPQA sweep showed a sharp drop at T>=1.0).
            self.kick_temp = (base_think_temp + kick_delta + escal).clamp(base_think_temp, 0.98);
            self.kick_left = kick_len;
            return Some((reason, self.kick_temp, self.kick_count));
        }
        None
    }
}

#[derive(Debug)]
enum TokEvent {
    PrefillDone {
        prompt_tokens: usize,
        cached_tokens: usize,
        prompt_ms: f64,
    },
    Token(u32),
    Done {
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        prompt_ms: f64,
        predicted_ms: f64,
        draft_n: u64,
        draft_n_accepted: u64,
        finish_reason: &'static str,
    },
    Error(String),
}

enum ServerMsg {
    Job(ChatJob),
    ExpertMap {
        ask: crate::expert_map::Ask,
        include_text: bool,
        reply: mpsc::Sender<String>,
    },
    TideConfig {
        req: serde_json::Value,
        reply: mpsc::Sender<String>,
    },
}

struct ChatJob {
    prompt_ids: Vec<u32>,
    /// Decoded & preprocessed images as `(start_token_pos, PreparedImage)` in sorted prompt order.
    images: Vec<(usize, PreparedImage)>,
    /// Sorted token positions strictly inside `(0, prompt_ids.len())` where prefill should pause
    /// and capture a prefix checkpoint (e.g. end of system prompt, right before `<think>`).
    checkpoint_cuts: Vec<usize>,
    max_tokens: usize,
    max_tokens_from_client: bool,
    temperature: f32,
    thinking_temperature: f32,
    started_in_think: bool,
    top_p: f32,
    top_k: usize,
    repetition_penalty: f32,
    cache_prompt: bool,
    rng: u64,
    tx: mpsc::Sender<TokEvent>,
    submitted_at: Instant,
}

enum LanePhase {
    Prefill {
        off: usize,
        cached_tokens: usize,
        exact_logits: Option<Vec<f32>>,
    },
    Decode {
        cur: u32,
        generated: usize,
        cached_tokens: usize,
        pf_ms: f64,
        t_dec: Instant,
        spec_drafted0: u64,
        spec_accepted0: u64,
        recent_tokens: Vec<u32>,
        in_think: bool,
        thermal: ThermalKickState,
    },
}

struct ActiveJob {
    job: ChatJob,
    phase: LanePhase,
}

#[derive(Default)]
struct PrefixStats {
    live_hits: u64,
    park_hits: u64,
    disk_hits: u64,
    disk_spills: u64,
    misses: u64,
    cached_tokens_total: u64,
}

const CORS_HEADERS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\n";

fn write_http_json(stream: &mut TcpStream, status: &str, payload: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\n{CORS_HEADERS}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        payload.len(),
        payload
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
    let _ = stream.shutdown(Shutdown::Both);
}

fn write_http_html(stream: &mut TcpStream, html: &str) {
    let resp = format!(
        "HTTP/1.1 200 OK\r\n{CORS_HEADERS}Content-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        html.len(),
        html
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
    let _ = stream.shutdown(Shutdown::Both);
}

fn handle_http_client(
    mut stream: TcpStream,
    tok: Arc<smalltide_io::tokenizer::BpeTokenizer>,
    msg_tx: mpsc::Sender<ServerMsg>,
    stats_json: Arc<Mutex<String>>,
    vision_enabled: bool,
    vision_max_tokens: usize,
    max_seq: usize,
) {
    let is_loopback = stream
        .peer_addr()
        .map(|a| a.ip().is_loopback())
        .unwrap_or(false);
    let Ok(cloned) = stream.try_clone() else { return };
    let mut reader = BufReader::new(cloned);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
            content_len = v.trim().parse().unwrap_or(0);
        }
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 && reader.read_exact(&mut body).is_err() {
        return;
    }

    let mut req_parts = req_line.split_whitespace();
    let method = req_parts.next().unwrap_or("");
    let raw_target = req_parts.next().unwrap_or("");
    let (path, query) = raw_target.split_once('?').unwrap_or((raw_target, ""));

    if method == "OPTIONS" {
        let resp = format!(
            "HTTP/1.1 204 No Content\r\n{CORS_HEADERS}Access-Control-Max-Age: 86400\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
        let _ = stream.shutdown(Shutdown::Both);
        return;
    }

    if method == "GET" && path == "/health" {
        write_http_json(&mut stream, "200 OK", r#"{"status":"ok","model":"qwen4-35b-a3b"}"#);
        return;
    }
    if method == "GET" && path == "/v1/models" {
        let payload = serde_json::json!({
            "object": "list",
            "data": [{
                "id": "qwen4-35b-a3b",
                "object": "model",
                "max_model_len": max_seq,
                "context_length": max_seq,
            }]
        })
        .to_string();
        write_http_json(&mut stream, "200 OK", &payload);
        return;
    }
    if method == "GET" && path == "/expert-map" {
        write_http_html(&mut stream, crate::expert_map::PAGE);
        return;
    }
    if method == "GET" && path == "/v1/expert-map" {
        let ask = crate::expert_map::Ask::parse(query);
        let (tx, rx) = mpsc::channel::<String>();
        if msg_tx
            .send(ServerMsg::ExpertMap {
                ask,
                include_text: is_loopback,
                reply: tx,
            })
            .is_err()
        {
            write_http_json(&mut stream, "503 Service Unavailable", r#"{"error":"worker stopped"}"#);
            return;
        }
        match rx.recv_timeout(std::time::Duration::from_secs(10)) {
            Ok(payload) => write_http_json(&mut stream, "200 OK", &payload),
            Err(_) => write_http_json(&mut stream, "504 Gateway Timeout", r#"{"error":"expert-map timeout"}"#),
        }
        return;
    }
    if method == "GET" && path == "/v1/tide/stats" {
        let payload = stats_json.lock().unwrap().clone();
        write_http_json(&mut stream, "200 OK", &payload);
        return;
    }
    if method == "POST" && path == "/v1/tide/config" {
        let Ok(json) = serde_json::from_slice::<serde_json::Value>(&body) else {
            write_http_json(&mut stream, "400 Bad Request", r#"{"error":"invalid json"}"#);
            return;
        };
        let (tx, rx) = mpsc::channel::<String>();
        if msg_tx
            .send(ServerMsg::TideConfig { req: json, reply: tx })
            .is_err()
        {
            write_http_json(&mut stream, "503 Service Unavailable", r#"{"error":"worker stopped"}"#);
            return;
        }
        match rx.recv_timeout(std::time::Duration::from_secs(30)) {
            Ok(payload) => write_http_json(&mut stream, "200 OK", &payload),
            Err(_) => write_http_json(&mut stream, "504 Gateway Timeout", r#"{"error":"config timeout"}"#),
        }
        return;
    }
    if method == "POST" && path == "/v1/debug/prompt" {
        let Ok(json) = serde_json::from_slice::<serde_json::Value>(&body) else {
            write_http_json(&mut stream, "400 Bad Request", r#"{"error":"invalid json"}"#);
            return;
        };
        let (messages, raw_images) = if json.get("input").is_some() && json.get("messages").is_none() {
            match parse_responses_messages_and_images(&json, vision_enabled, vision_max_tokens) {
                Ok(v) => v,
                Err(e) => {
                    let payload = serde_json::json!({"error": e}).to_string();
                    write_http_json(&mut stream, "400 Bad Request", &payload);
                    return;
                }
            }
        } else {
            match parse_messages_and_images(&json, vision_enabled, vision_max_tokens) {
                Ok(v) => v,
                Err(e) => {
                    let payload = serde_json::json!({"error": e}).to_string();
                    write_http_json(&mut stream, "400 Bad Request", &payload);
                    return;
                }
            }
        };
        let (enable_thinking, reasoning_effort, preserve_thinking) =
            parse_thinking_controls(&json);
        let (tools, forced_tool, require_tool, _) = parse_tools_and_choice(&json);
        let opts = Qwen4EncodeOptions {
            enable_thinking,
            reasoning_effort: reasoning_effort.as_deref(),
            preserve_thinking,
            tools: &tools,
            forced_tool: forced_tool.as_deref(),
            require_tool,
        };
        let enc = encode_qwen4_chat_full(&tok, &messages, &opts);
        let (prompt_ids, _) = expand_qwen4_images(enc.token_ids, raw_images);
        let payload = serde_json::json!({"prompt_tokens": prompt_ids.len()}).to_string();
        write_http_json(&mut stream, "200 OK", &payload);
        return;
    }

    // ---- POST /v1/completions (raw non-chat completions, e.g. FIM) ----
    if method == "POST" && path == "/v1/completions" {
        let Ok(json) = serde_json::from_slice::<serde_json::Value>(&body) else {
            write_http_json(&mut stream, "400 Bad Request", r#"{"error":"invalid json"}"#);
            return;
        };
        let prompt_str = match json.get("prompt") {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(serde_json::Value::Array(arr)) => arr
                .first()
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            _ => String::new(),
        };
        let prompt_ids = tok.encode(&prompt_str);
        let client_max_tokens = json
            .get("max_tokens")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .filter(|&v| v > 0);
        let max_tokens = client_max_tokens.unwrap_or_else(default_qwen4_max_tokens);
        let max_tokens_from_client = client_max_tokens.is_some();
        let temperature = json
            .get("temperature")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or_else(default_qwen4_temperature);
        let top_p = json.get("top_p").and_then(|v| v.as_f64()).unwrap_or(0.95) as f32;
        let top_k = json.get("top_k").and_then(|v| v.as_u64()).unwrap_or(20) as usize;
        let repetition_penalty = json
            .get("repetition_penalty")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32;
        let cache_prompt = json
            .get("cache_prompt")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let stop_strings = parse_stop_strings(&json);
        let is_stream = json.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let rng = json
            .get("seed")
            .and_then(|v| v.as_u64())
            .unwrap_or_else(|| {
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(0xCAFE_BABE)
            })
            ^ 0x9E37_79B9_7F4A_7C15;

        if prompt_ids.is_empty() {
            let payload = serde_json::json!({
                "error": {
                    "message": "empty prompt",
                    "type": "invalid_request_error",
                    "param": "prompt",
                    "code": "invalid_request_error"
                }
            })
            .to_string();
            write_http_json(&mut stream, "400 Bad Request", &payload);
            return;
        }
        if prompt_ids.len() + 2 > max_seq {
            let msg = format!(
                "This model's maximum context length is {max_seq} tokens. However, your prompt resulted in {} tokens. Please reduce the length of the prompt.",
                prompt_ids.len()
            );
            eprintln!("[qwen4-server] rejected (400 context_length_exceeded): prompt={} > max_seq={max_seq}", prompt_ids.len());
            let payload = serde_json::json!({
                "error": {
                    "message": msg,
                    "type": "invalid_request_error",
                    "param": "prompt",
                    "code": "context_length_exceeded"
                }
            })
            .to_string();
            write_http_json(&mut stream, "400 Bad Request", &payload);
            return;
        }

        let (ev_tx, ev_rx) = mpsc::channel::<TokEvent>();
        let job = ChatJob {
            prompt_ids,
            images: Vec::new(),
            checkpoint_cuts: Vec::new(),
            max_tokens: max_tokens.max(1),
            max_tokens_from_client,
            temperature,
            thinking_temperature: temperature,
            started_in_think: false,
            top_p,
            top_k,
            repetition_penalty,
            cache_prompt,
            rng,
            tx: ev_tx,
            submitted_at: Instant::now(),
        };
        if msg_tx.send(ServerMsg::Job(job)).is_err() {
            write_http_json(&mut stream, "503 Service Unavailable", r#"{"error":"worker stopped"}"#);
            return;
        }
        let mut utf8 = Utf8Stream::default();
        let mut stopper = StopMatcher::new(stop_strings);
        if is_stream {
            let hdr = format!(
                "HTTP/1.1 200 OK\r\n{CORS_HEADERS}Content-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
            );
            if stream.write_all(hdr.as_bytes()).is_err() {
                return;
            }
            let mut prompt_tokens = 0usize;
            let mut cached_tokens = 0usize;
            let mut completion_tokens = 0usize;
            let mut prompt_ms = 0.0f64;
            let mut predicted_ms = 0.0f64;
            let mut draft_n = 0u64;
            let mut draft_n_accepted = 0u64;
            let mut t_first_tok: Option<Instant> = None;
            let mut finish_reason = "stop";
            while let Ok(ev) = ev_rx.recv() {
                match ev {
                    TokEvent::PrefillDone {
                        prompt_tokens: pt,
                        cached_tokens: ct,
                        prompt_ms: pm,
                    } => {
                        prompt_tokens = pt;
                        cached_tokens = ct;
                        prompt_ms = pm;
                    }
                    TokEvent::Token(tid) => {
                        if t_first_tok.is_none() {
                            t_first_tok = Some(Instant::now());
                        }
                        completion_tokens += 1;
                        let piece = utf8.push(tok.token_bytes(tid));
                        if !piece.is_empty() {
                            let (out, stopped) = stopper.push(&piece);
                            if !out.is_empty() {
                                let chunk = serde_json::json!({
                                    "id": "cmpl-q4",
                                    "object": "text_completion",
                                    "created": created,
                                    "model": "qwen4-35b-a3b",
                                    "choices": [{"index": 0, "text": out, "finish_reason": null}]
                                });
                                if write!(stream, "data: {}\n\n", chunk).is_err()
                                    || stream.flush().is_err()
                                {
                                    return;
                                }
                            }
                            if stopped {
                                if let Some(t0) = t_first_tok {
                                    predicted_ms = t0.elapsed().as_secs_f64() * 1000.0;
                                }
                                finish_reason = "stop";
                                break;
                            }
                        }
                    }
                    TokEvent::Done {
                        prompt_tokens: pt,
                        cached_tokens: ct,
                        completion_tokens: comp,
                        prompt_ms: pm,
                        predicted_ms: dm,
                        draft_n: dn,
                        draft_n_accepted: da,
                        finish_reason: fr,
                    } => {
                        prompt_tokens = pt;
                        cached_tokens = ct;
                        completion_tokens = comp;
                        prompt_ms = pm;
                        predicted_ms = dm;
                        draft_n = dn;
                        draft_n_accepted = da;
                        finish_reason = fr;
                        let tail = utf8.finish();
                        let (out1, stopped) = stopper.push(&tail);
                        let mut rem = out1;
                        if !stopped {
                            rem.push_str(&stopper.finish());
                        }
                        if !rem.is_empty() {
                            let chunk = serde_json::json!({
                                "id": "cmpl-q4",
                                "object": "text_completion",
                                "created": created,
                                "model": "qwen4-35b-a3b",
                                "choices": [{"index": 0, "text": rem, "finish_reason": null}]
                            });
                            let _ = write!(stream, "data: {}\n\n", chunk);
                        }
                        break;
                    }
                    TokEvent::Error(_) => {
                        let _ = stream.shutdown(Shutdown::Both);
                        return;
                    }
                }
            }
            let timings = crate::server::build_timings_json(
                prompt_tokens,
                cached_tokens,
                prompt_ms,
                completion_tokens,
                completion_tokens.saturating_sub(1),
                predicted_ms,
                draft_n,
                draft_n_accepted,
                None,
            );
            let done = serde_json::json!({
                "id": "cmpl-q4",
                "object": "text_completion",
                "created": created,
                "model": "qwen4-35b-a3b",
                "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
                "timings": timings,
            });
            let _ = write!(stream, "data: {}\n\ndata: [DONE]\n\n", done);
            let _ = stream.flush();
            let _ = stream.shutdown(Shutdown::Both);
        } else {
            let mut text = String::new();
            let mut prompt_tokens = 0usize;
            let mut cached_tokens = 0usize;
            let mut completion_tokens = 0usize;
            let mut prompt_ms = 0.0f64;
            let mut predicted_ms = 0.0f64;
            let mut draft_n = 0u64;
            let mut draft_n_accepted = 0u64;
            let mut t_first_tok: Option<Instant> = None;
            let mut finish_reason = "stop";
            while let Ok(ev) = ev_rx.recv() {
                match ev {
                    TokEvent::PrefillDone {
                        prompt_tokens: pt,
                        cached_tokens: ct,
                        prompt_ms: pm,
                    } => {
                        prompt_tokens = pt;
                        cached_tokens = ct;
                        prompt_ms = pm;
                    }
                    TokEvent::Token(tid) => {
                        if t_first_tok.is_none() {
                            t_first_tok = Some(Instant::now());
                        }
                        completion_tokens += 1;
                        let piece = utf8.push(tok.token_bytes(tid));
                        if !piece.is_empty() {
                            let (out, stopped) = stopper.push(&piece);
                            text.push_str(&out);
                            if stopped {
                                if let Some(t0) = t_first_tok {
                                    predicted_ms = t0.elapsed().as_secs_f64() * 1000.0;
                                }
                                finish_reason = "stop";
                                break;
                            }
                        }
                    }
                    TokEvent::Done {
                        prompt_tokens: pt,
                        cached_tokens: ct,
                        completion_tokens: comp,
                        prompt_ms: pm,
                        predicted_ms: dm,
                        draft_n: dn,
                        draft_n_accepted: da,
                        finish_reason: fr,
                    } => {
                        prompt_tokens = pt;
                        cached_tokens = ct;
                        completion_tokens = comp;
                        prompt_ms = pm;
                        predicted_ms = dm;
                        draft_n = dn;
                        draft_n_accepted = da;
                        finish_reason = fr;
                        let tail = utf8.finish();
                        let (out1, stopped) = stopper.push(&tail);
                        text.push_str(&out1);
                        if !stopped {
                            text.push_str(&stopper.finish());
                        }
                        break;
                    }
                    TokEvent::Error(e) => {
                        let payload = serde_json::json!({"error": e}).to_string();
                        write_http_json(&mut stream, "500 Internal Server Error", &payload);
                        return;
                    }
                }
            }
            let timings = crate::server::build_timings_json(
                prompt_tokens,
                cached_tokens,
                prompt_ms,
                completion_tokens,
                completion_tokens.saturating_sub(1),
                predicted_ms,
                draft_n,
                draft_n_accepted,
                None,
            );
            let payload = serde_json::json!({
                "id": "cmpl-q4",
                "object": "text_completion",
                "created": created,
                "model": "qwen4-35b-a3b",
                "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
                "timings": timings,
            })
            .to_string();
            write_http_json(&mut stream, "200 OK", &payload);
        }
        return;
    }

    let is_responses = method == "POST" && path == "/v1/responses";
    let is_chat = method == "POST" && path == "/v1/chat/completions";
    if !is_chat && !is_responses {
        write_http_json(&mut stream, "404 Not Found", r#"{"error":"not found"}"#);
        return;
    }

    let Ok(json) = serde_json::from_slice::<serde_json::Value>(&body) else {
        write_http_json(&mut stream, "400 Bad Request", r#"{"error":"invalid json"}"#);
        return;
    };
    let (messages, raw_images) = if is_responses {
        match parse_responses_messages_and_images(&json, vision_enabled, vision_max_tokens) {
            Ok(v) => v,
            Err(e) => {
                let payload = serde_json::json!({
                    "error": {
                        "message": e,
                        "type": "invalid_request_error",
                        "param": "input",
                        "code": "invalid_request_error"
                    }
                })
                .to_string();
                write_http_json(&mut stream, "400 Bad Request", &payload);
                return;
            }
        }
    } else {
        match parse_messages_and_images(&json, vision_enabled, vision_max_tokens) {
            Ok(v) => v,
            Err(e) => {
                let payload = serde_json::json!({"error": e}).to_string();
                write_http_json(&mut stream, "400 Bad Request", &payload);
                return;
            }
        }
    };
    let client_max_tokens = json
        .get("max_output_tokens")
        .or_else(|| json.get("max_completion_tokens"))
        .or_else(|| json.get("max_tokens"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .filter(|&v| v > 0);
    let max_tokens = client_max_tokens.unwrap_or_else(default_qwen4_max_tokens);
    let max_tokens_from_client = client_max_tokens.is_some();
    let client_temp = json
        .get("temperature")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32);
    let client_think_temp = json
        .get("thinking_temperature")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32);
    let temperature = client_temp.unwrap_or_else(default_qwen4_temperature);
    let thinking_temperature = client_think_temp
        .unwrap_or_else(|| client_temp.unwrap_or_else(default_qwen4_thinking_temperature));
    let top_p = json.get("top_p").and_then(|v| v.as_f64()).unwrap_or(0.95) as f32;
    let top_k = json.get("top_k").and_then(|v| v.as_u64()).unwrap_or(20) as usize;
    let repetition_penalty = json
        .get("repetition_penalty")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0) as f32;
    let cache_prompt = json
        .get("cache_prompt")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let stop_strings = parse_stop_strings(&json);
    let is_stream = json.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let (enable_thinking, reasoning_effort, preserve_thinking) = parse_thinking_controls(&json);
    let (tools, forced_tool, require_tool, single_tool_call) = parse_tools_and_choice(&json);
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let rng = json
        .get("seed")
        .and_then(|v| v.as_u64())
        .map(|s| s ^ 0x9E37_79B9_7F4A_7C15)
        .unwrap_or_else(|| {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0xCAFE_BABE);
            nanos ^ 0x9E37_79B9_7F4A_7C15
        });

    let opts = Qwen4EncodeOptions {
        enable_thinking,
        reasoning_effort: reasoning_effort.as_deref(),
        preserve_thinking,
        tools: &tools,
        forced_tool: forced_tool.as_deref(),
        require_tool,
    };
    let enc = encode_qwen4_chat_full(&tok, &messages, &opts);
    let extra_cuts = enc.extra_checkpoint_cuts;
    let (prompt_ids, images) = expand_qwen4_images(enc.token_ids, raw_images);
    let mut checkpoint_cuts: Vec<usize> = Vec::new();
    // 1. Shared system/tools boundaries (leading effort+tools turn and optional user system turn).
    let mut sys_cuts = 0usize;
    for (idx, &id) in prompt_ids.iter().enumerate() {
        if id == crate::qwen4_chat::QWEN4_IM_END {
            let cut = (idx + 2).min(prompt_ids.len());
            if cut >= 64 && cut < prompt_ids.len() {
                checkpoint_cuts.push(cut);
            }
            sys_cuts += 1;
            if sys_cuts >= 2 {
                break;
            }
        }
    }
    // 1b. Dynamic-anchor cuts inside long system prompts (e.g. immediately before `<cwd>`).
    for cut in extra_cuts {
        if cut >= 64 && cut < prompt_ids.len() {
            checkpoint_cuts.push(cut);
        }
    }
    // 2. Pre-`<think>` assistant-turn boundary so multi-turn follow-ups reuse 100% of the prompt!
    if let Some(think_idx) = prompt_ids
        .iter()
        .rposition(|&id| id == crate::qwen4_chat::QWEN4_THINK_START)
    {
        if think_idx >= 64 && think_idx < prompt_ids.len() {
            checkpoint_cuts.push(think_idx);
        }
    }
    checkpoint_cuts.sort_unstable();
    checkpoint_cuts.dedup();

    let (ev_tx, ev_rx) = mpsc::channel::<TokEvent>();
    let trace_file_path = std::env::var("SMALLTIDE_TRACE_FILE").ok().filter(|s| !s.trim().is_empty());
    let mut trace_f: Option<std::fs::File> = trace_file_path.as_ref().and_then(|p| {
        std::fs::OpenOptions::new().create(true).append(true).open(p).ok()
    });
    if let Some(ref mut f) = trace_f {
        let tool_names: Vec<&str> = tools
            .iter()
            .filter_map(|t| {
                t.get("function")
                    .and_then(|fn_obj| fn_obj.get("name"))
                    .or_else(|| t.get("name"))
                    .and_then(|v| v.as_str())
            })
            .collect();
        let _ = writeln!(
            f,
            "\n==================== REQ created={created} stream={is_stream} prompt_tok={} max_tokens={} ({}) temp={temperature:.2} top_p={top_p:.2} top_k={top_k} tools={} ({tool_names:?}) ====================",
            prompt_ids.len(),
            max_tokens.max(1),
            if max_tokens_from_client { "client" } else { "default" },
            tools.len(),
        );
        let _ = f.flush();
    }
    eprintln!(
        "[qwen4-server] req stream={is_stream} prompt_tok={} max_tokens={} ({}) temp={temperature:.2} think_temp={thinking_temperature:.2} top_p={top_p:.2} top_k={top_k} stop={}",
        prompt_ids.len(),
        max_tokens.max(1),
        if max_tokens_from_client { "client" } else { "default" },
        stop_strings.len(),
    );
    if prompt_ids.is_empty() {
        let payload = serde_json::json!({
            "error": {
                "message": "empty prompt",
                "type": "invalid_request_error",
                "param": "messages",
                "code": "invalid_request_error"
            }
        })
        .to_string();
        write_http_json(&mut stream, "400 Bad Request", &payload);
        return;
    }
    if prompt_ids.len() + 2 > max_seq {
        let msg = format!(
            "This model's maximum context length is {max_seq} tokens. However, your messages resulted in {} tokens. Please reduce the length of the messages.",
            prompt_ids.len()
        );
        eprintln!(
            "[qwen4-server] rejected (400 context_length_exceeded): prompt={} > max_seq={max_seq}",
            prompt_ids.len()
        );
        let payload = serde_json::json!({
            "error": {
                "message": msg,
                "type": "invalid_request_error",
                "param": "messages",
                "code": "context_length_exceeded"
            }
        })
        .to_string();
        write_http_json(&mut stream, "400 Bad Request", &payload);
        return;
    }
    let job = ChatJob {
        prompt_ids,
        images,
        checkpoint_cuts,
        max_tokens: max_tokens.max(1),
        max_tokens_from_client,
        temperature,
        thinking_temperature,
        started_in_think: enc.started_in_think,
        top_p,
        top_k,
        repetition_penalty,
        cache_prompt,
        rng,
        tx: ev_tx,
        submitted_at: Instant::now(),
    };
    if msg_tx.send(ServerMsg::Job(job)).is_err() {
        write_http_json(&mut stream, "503 Service Unavailable", r#"{"error":"worker stopped"}"#);
        return;
    }

    let mut parser =
        Qwen4ResponseParser::new(enc.started_in_think, tools, enc.prefilled_tool_prefix);
    let mut stopper = StopMatcher::new(stop_strings);

    if is_responses {
        let resp_model = json
            .get("model")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("qwen4-35b-a3b")
            .to_string();
        let resp_id = format!("resp_q4_{created}_{:08x}", rng as u32);
        handle_responses_output(
            &mut stream,
            &tok,
            ev_rx,
            &mut parser,
            &mut stopper,
            &mut trace_f,
            is_stream,
            single_tool_call,
            created,
            &resp_id,
            &resp_model,
        );
        return;
    }

    if is_stream {
        let hdr = format!(
            "HTTP/1.1 200 OK\r\n{CORS_HEADERS}Content-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
        );
        if stream.write_all(hdr.as_bytes()).is_err() {
            return;
        }
        let emit_events = |stream: &mut TcpStream,
                           evs: Vec<Qwen4ParseEvent>,
                           stopper: &mut StopMatcher,
                           single_tool: bool|
         -> Result<bool, ()> {
            let mut should_stop = false;
            for ev in evs {
                match ev {
                    Qwen4ParseEvent::Reasoning(r) => {
                        let chunk = serde_json::json!({
                            "id": "chatcmpl-q4",
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": "qwen4-35b-a3b",
                            "choices": [{"index": 0, "delta": {"reasoning_content": r}, "finish_reason": null}]
                        });
                        if write!(stream, "data: {}\n\n", chunk).is_err() {
                            return Err(());
                        }
                    }
                    Qwen4ParseEvent::Content(c) => {
                        let (safe, stopped) = stopper.push(&c);
                        if !safe.is_empty() {
                            let chunk = serde_json::json!({
                                "id": "chatcmpl-q4",
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": "qwen4-35b-a3b",
                                "choices": [{"index": 0, "delta": {"content": safe}, "finish_reason": null}]
                            });
                            if write!(stream, "data: {}\n\n", chunk).is_err() {
                                return Err(());
                            }
                        }
                        if stopped {
                            should_stop = true;
                            break;
                        }
                    }
                    Qwen4ParseEvent::ToolCall {
                        index,
                        id,
                        name,
                        arguments,
                    } => {
                        let rem = stopper.finish();
                        if !rem.is_empty() {
                            let chunk = serde_json::json!({
                                "id": "chatcmpl-q4",
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": "qwen4-35b-a3b",
                                "choices": [{"index": 0, "delta": {"content": rem}, "finish_reason": null}]
                            });
                            if write!(stream, "data: {}\n\n", chunk).is_err() {
                                return Err(());
                            }
                        }
                        let chunk = serde_json::json!({
                            "id": "chatcmpl-q4",
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": "qwen4-35b-a3b",
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "tool_calls": [{
                                        "index": index,
                                        "id": id,
                                        "type": "function",
                                        "function": {
                                            "name": name,
                                            "arguments": arguments
                                        }
                                    }]
                                },
                                "finish_reason": null
                            }]
                        });
                        if write!(stream, "data: {}\n\n", chunk).is_err() {
                            return Err(());
                        }
                        if single_tool {
                            should_stop = true;
                            break;
                        }
                    }
                }
            }
            if stream.flush().is_err() {
                return Err(());
            }
            Ok(should_stop)
        };

        let mut prompt_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut prompt_ms = 0.0f64;
        let mut predicted_ms = 0.0f64;
        let mut draft_n = 0u64;
        let mut draft_n_accepted = 0u64;
        let mut t_first_tok: Option<Instant> = None;
        let mut finish_reason = "stop";
        let mut trace_utf8 = Utf8Stream::default();

        while let Ok(ev) = ev_rx.recv() {
            match ev {
                TokEvent::PrefillDone {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                    prompt_ms: pm,
                } => {
                    prompt_tokens = pt;
                    cached_tokens = ct;
                    prompt_ms = pm;
                }
                TokEvent::Token(tid) => {
                    if t_first_tok.is_none() {
                        t_first_tok = Some(Instant::now());
                    }
                    completion_tokens += 1;
                    if let Some(ref mut f) = trace_f {
                        if tid >= 248044 {
                            let rem = trace_utf8.finish();
                            if !rem.is_empty() {
                                let _ = f.write_all(rem.as_bytes());
                            }
                            let _ = write!(f, "<<TOK:{tid}>>");
                            let _ = f.flush();
                        } else {
                            let piece = trace_utf8.push(tok.token_bytes(tid));
                            if !piece.is_empty() {
                                let _ = f.write_all(piece.as_bytes());
                            }
                            if completion_tokens % 64 == 0 {
                                let _ = f.flush();
                            }
                        }
                    }
                    let evs = parser.feed(tid, tok.token_bytes(tid));
                    if let Some(ref mut f) = trace_f {
                        for e in &evs {
                            if let Qwen4ParseEvent::ToolCall { index, name, arguments, .. } = e {
                                let _ = writeln!(
                                    f,
                                    "\n[PARSED_TOOL_CALL idx={index} name={name} args_len={}]",
                                    arguments.len()
                                );
                                let _ = f.flush();
                            }
                        }
                    }
                    if !evs.is_empty() {
                        match emit_events(&mut stream, evs, &mut stopper, single_tool_call) {
                            Ok(true) => {
                                if let Some(t0) = t_first_tok {
                                    predicted_ms = t0.elapsed().as_secs_f64() * 1000.0;
                                }
                                finish_reason = if parser.emitted_tool_calls > 0 {
                                    "tool_calls"
                                } else {
                                    "stop"
                                };
                                eprintln!(
                                    "[qwen4-server] sse early stop: reason={finish_reason} gen={completion_tokens}"
                                );
                                break;
                            }
                            Ok(false) => {}
                            Err(()) => {
                                eprintln!(
                                    "[qwen4-server] sse write failed (client closed) at gen={completion_tokens}"
                                );
                                if let Some(ref mut f) = trace_f {
                                    let _ = writeln!(f, "\n[END: sse write failed at gen={completion_tokens}]");
                                    let _ = f.flush();
                                }
                                return;
                            }
                        }
                    }
                }
                TokEvent::Done {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                    completion_tokens: comp,
                    prompt_ms: pm,
                    predicted_ms: dm,
                    draft_n: dn,
                    draft_n_accepted: da,
                    finish_reason: fr,
                } => {
                    prompt_tokens = pt;
                    cached_tokens = ct;
                    completion_tokens = comp;
                    prompt_ms = pm;
                    predicted_ms = dm;
                    draft_n = dn;
                    draft_n_accepted = da;
                    let tail = parser.finish();
                    if let Some(ref mut f) = trace_f {
                        let rem = trace_utf8.finish();
                        if !rem.is_empty() {
                            let _ = f.write_all(rem.as_bytes());
                        }
                        for e in &tail {
                            if let Qwen4ParseEvent::ToolCall { index, name, arguments, .. } = e {
                                let _ = writeln!(
                                    f,
                                    "\n[PARSED_TOOL_CALL_ON_FINISH idx={index} name={name} args_len={}]",
                                    arguments.len()
                                );
                            }
                        }
                        let _ = writeln!(
                            f,
                            "\n[END: finish_reason={fr} prompt={pt} cached={ct} gen={comp} emitted_tool_calls={}]",
                            parser.emitted_tool_calls
                        );
                        let _ = f.flush();
                    }
                    if !tail.is_empty() {
                        let _ = emit_events(&mut stream, tail, &mut stopper, false);
                    }
                    let rem = stopper.finish();
                    if !rem.is_empty() {
                        let chunk = serde_json::json!({
                            "id": "chatcmpl-q4",
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": "qwen4-35b-a3b",
                            "choices": [{"index": 0, "delta": {"content": rem}, "finish_reason": null}]
                        });
                        let _ = write!(stream, "data: {}\n\n", chunk);
                    }
                    finish_reason = if parser.emitted_tool_calls > 0 && fr != "length" {
                        "tool_calls"
                    } else {
                        fr
                    };
                    break;
                }
                TokEvent::Error(_) => {
                    let _ = stream.shutdown(Shutdown::Both);
                    return;
                }
            }
        }
        let timings = crate::server::build_timings_json(
            prompt_tokens,
            cached_tokens,
            prompt_ms,
            completion_tokens,
            completion_tokens.saturating_sub(1),
            predicted_ms,
            draft_n,
            draft_n_accepted,
            None,
        );
        let done = serde_json::json!({
            "id": "chatcmpl-q4",
            "object": "chat.completion.chunk",
            "created": created,
            "model": "qwen4-35b-a3b",
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "timings": timings,
        });
        let _ = write!(stream, "data: {}\n\ndata: [DONE]\n\n", done);
        let _ = stream.flush();
        let _ = stream.shutdown(Shutdown::Both);
    } else {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls: Vec<serde_json::Value> = Vec::new();
        let mut prompt_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut prompt_ms = 0.0f64;
        let mut predicted_ms = 0.0f64;
        let mut draft_n = 0u64;
        let mut draft_n_accepted = 0u64;
        let mut t_first_tok: Option<Instant> = None;
        let mut finish_reason = "stop";

        let mut apply_events = |evs: Vec<Qwen4ParseEvent>, stopper: &mut StopMatcher| -> bool {
            for ev in evs {
                match ev {
                    Qwen4ParseEvent::Reasoning(r) => reasoning.push_str(&r),
                    Qwen4ParseEvent::Content(c) => {
                        let (safe, stopped) = stopper.push(&c);
                        content.push_str(&safe);
                        if stopped {
                            return true;
                        }
                    }
                    Qwen4ParseEvent::ToolCall {
                        id,
                        name,
                        arguments,
                        ..
                    } => {
                        content.push_str(&stopper.finish());
                        tool_calls.push(serde_json::json!({
                            "id": id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": arguments,
                            }
                        }));
                        if single_tool_call {
                            return true;
                        }
                    }
                }
            }
            false
        };

        while let Ok(ev) = ev_rx.recv() {
            match ev {
                TokEvent::PrefillDone {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                    prompt_ms: pm,
                } => {
                    prompt_tokens = pt;
                    cached_tokens = ct;
                    prompt_ms = pm;
                }
                TokEvent::Token(tid) => {
                    if t_first_tok.is_none() {
                        t_first_tok = Some(Instant::now());
                    }
                    completion_tokens += 1;
                    let evs = parser.feed(tid, tok.token_bytes(tid));
                    if !evs.is_empty() && apply_events(evs, &mut stopper) {
                        if let Some(t0) = t_first_tok {
                            predicted_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        }
                        finish_reason = if !tool_calls.is_empty() {
                            "tool_calls"
                        } else {
                            "stop"
                        };
                        break;
                    }
                }
                TokEvent::Done {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                    completion_tokens: comp,
                    prompt_ms: pm,
                    predicted_ms: dm,
                    draft_n: dn,
                    draft_n_accepted: da,
                    finish_reason: fr,
                } => {
                    prompt_tokens = pt;
                    cached_tokens = ct;
                    completion_tokens = comp;
                    prompt_ms = pm;
                    predicted_ms = dm;
                    draft_n = dn;
                    draft_n_accepted = da;
                    let tail = parser.finish();
                    if !tail.is_empty() {
                        apply_events(tail, &mut stopper);
                    }
                    content.push_str(&stopper.finish());
                    finish_reason = if !tool_calls.is_empty() && fr != "length" {
                        "tool_calls"
                    } else {
                        fr
                    };
                    break;
                }
                TokEvent::Error(e) => {
                    let payload = serde_json::json!({"error": e}).to_string();
                    write_http_json(&mut stream, "500 Internal Server Error", &payload);
                    return;
                }
            }
        }
        let mut msg = serde_json::json!({
            "role": "assistant",
            "content": if content.is_empty() && !tool_calls.is_empty() {
                serde_json::Value::Null
            } else {
                serde_json::Value::String(content)
            }
        });
        if !reasoning.is_empty() {
            msg["reasoning_content"] = serde_json::Value::String(reasoning);
        }
        if !tool_calls.is_empty() {
            msg["tool_calls"] = serde_json::Value::Array(tool_calls);
        }
        let timings = crate::server::build_timings_json(
            prompt_tokens,
            cached_tokens,
            prompt_ms,
            completion_tokens,
            completion_tokens.saturating_sub(1),
            predicted_ms,
            draft_n,
            draft_n_accepted,
            None,
        );
        let payload = serde_json::json!({
            "id": "chatcmpl-q4",
            "object": "chat.completion",
            "created": created,
            "model": "qwen4-35b-a3b",
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "timings": timings,
        })
        .to_string();
        write_http_json(&mut stream, "200 OK", &payload);
    }
}

fn extract_image_bytes(part: &serde_json::Value) -> Result<Vec<u8>, String> {
    if let Some(u) = part.get("image_url").and_then(|v| {
        v.as_str()
            .or_else(|| v.get("url").and_then(|x| x.as_str()))
    }) {
        return load_image_url(u);
    }
    if let Some(u) = part
        .get("url")
        .or_else(|| part.get("image"))
        .and_then(|v| v.as_str())
    {
        return load_image_url(u);
    }
    if let Some(src) = part.get("source") {
        if let Some(data) = src.get("data").and_then(|v| v.as_str()) {
            return crate::image::b64(data);
        }
        if let Some(u) = src.get("url").and_then(|v| v.as_str()) {
            return load_image_url(u);
        }
    }
    Err("image part missing image_url / data".into())
}

fn extract_reasoning_text(val: &serde_json::Value) -> Option<String> {
    match val {
        serde_json::Value::Null => None,
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Array(items) => {
            let mut out = String::new();
            for item in items {
                if let Some(s) = item.as_str() {
                    out.push_str(s);
                } else if let Some(s) = item.get("text").and_then(|v| v.as_str()) {
                    out.push_str(s);
                } else {
                    out.push_str(&item.to_string());
                }
            }
            Some(out)
        }
        other => Some(other.to_string()),
    }
}

fn parse_messages_and_images(
    json: &serde_json::Value,
    vision_enabled: bool,
    vision_max_tokens: usize,
) -> Result<(Vec<Qwen4ChatMessage>, Vec<PreparedImage>), String> {
    let mut messages = Vec::new();
    let mut images = Vec::new();
    let Some(arr) = json.get("messages").and_then(|v| v.as_array()) else {
        return Ok((messages, images));
    };
    for m in arr {
        let role = m
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("user")
            .to_string();
        let reasoning_content = m
            .get("reasoning_content")
            .or_else(|| m.get("reasoning"))
            .and_then(extract_reasoning_text);
        let tool_call_id = m
            .get("tool_call_id")
            .or_else(|| m.get("id"))
            .and_then(|v| match v {
                serde_json::Value::String(s) => Some(s.clone()),
                serde_json::Value::Null => None,
                other => Some(other.to_string()),
            });
        let mut tool_calls = Vec::new();
        if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
            for tc in tcs {
                let id = tc.get("id").and_then(|v| match v {
                    serde_json::Value::String(s) => Some(s.clone()),
                    serde_json::Value::Null => None,
                    other => Some(other.to_string()),
                });
                let (name, arguments) = if let Some(f) = tc.get("function") {
                    (
                        f.get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string(),
                        f.get("arguments")
                            .cloned()
                            .unwrap_or(serde_json::Value::Null),
                    )
                } else {
                    (
                        tc.get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string(),
                        tc.get("arguments")
                            .cloned()
                            .unwrap_or(serde_json::Value::Null),
                    )
                };
                if !name.is_empty() {
                    tool_calls.push(Qwen4ToolCall {
                        id,
                        name,
                        arguments,
                    });
                }
            }
        }
        match m.get("content") {
            Some(serde_json::Value::String(s)) => {
                messages.push(Qwen4ChatMessage {
                    role,
                    content: s.clone(),
                    parts: Vec::new(),
                    reasoning_content,
                    tool_calls,
                    tool_call_id,
                });
            }
            Some(serde_json::Value::Array(items)) => {
                let mut parts = Vec::with_capacity(items.len());
                for item in items {
                    if let Some(s) = item.as_str() {
                        parts.push(Qwen4ContentPart::Text(s.to_string()));
                        continue;
                    }
                    let ty = item.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    match ty {
                        "text" | "input_text" => {
                            let s = item
                                .get("text")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            parts.push(Qwen4ContentPart::Text(s));
                        }
                        "image_url" | "image" | "input_image" => {
                            if !vision_enabled {
                                return Err("vision is disabled on this server".into());
                            }
                            let bytes = extract_image_bytes(item)?;
                            let prep = prepare_qwen4(&bytes, vision_max_tokens)?;
                            images.push(prep);
                            parts.push(Qwen4ContentPart::Image);
                        }
                        _ => {
                            if let Some(s) = item.get("text").and_then(|v| v.as_str()) {
                                parts.push(Qwen4ContentPart::Text(s.to_string()));
                            }
                        }
                    }
                }
                messages.push(Qwen4ChatMessage {
                    role,
                    content: String::new(),
                    parts,
                    reasoning_content,
                    tool_calls,
                    tool_call_id,
                });
            }
            Some(serde_json::Value::Null) | None => {
                messages.push(Qwen4ChatMessage {
                    role,
                    content: String::new(),
                    parts: Vec::new(),
                    reasoning_content,
                    tool_calls,
                    tool_call_id,
                });
            }
            Some(other) => {
                messages.push(Qwen4ChatMessage {
                    role,
                    content: other.to_string(),
                    parts: Vec::new(),
                    reasoning_content,
                    tool_calls,
                    tool_call_id,
                });
            }
        }
    }
    Ok((messages, images))
}

fn extract_responses_reasoning_text(item: &serde_json::Value) -> Option<String> {
    let mut parts = Vec::new();
    if let Some(arr) = item.get("content").and_then(|v| v.as_array()) {
        for c in arr {
            if let Some(t) = c.get("text").and_then(|v| v.as_str()) {
                if !t.is_empty() {
                    parts.push(t.to_string());
                }
            }
        }
    }
    if parts.is_empty() {
        if let Some(arr) = item.get("summary").and_then(|v| v.as_array()) {
            for s in arr {
                if let Some(t) = s.get("text").and_then(|v| v.as_str()) {
                    if !t.is_empty() {
                        parts.push(t.to_string());
                    }
                }
            }
        }
    }
    if parts.is_empty() {
        if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
            if !t.is_empty() {
                parts.push(t.to_string());
            }
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n\n"))
    }
}

fn parse_responses_content_value(
    val: Option<&serde_json::Value>,
    vision_enabled: bool,
    vision_max_tokens: usize,
    images: &mut Vec<PreparedImage>,
) -> Result<(String, Vec<Qwen4ContentPart>), String> {
    match val {
        Some(serde_json::Value::String(s)) => Ok((s.clone(), Vec::new())),
        Some(serde_json::Value::Array(items)) => {
            let mut parts = Vec::with_capacity(items.len());
            let mut has_image = false;
            for item in items {
                if let Some(s) = item.as_str() {
                    parts.push(Qwen4ContentPart::Text(s.to_string()));
                    continue;
                }
                let ty = item.get("type").and_then(|v| v.as_str()).unwrap_or("");
                match ty {
                    "text" | "input_text" | "output_text" => {
                        let s = item
                            .get("text")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        parts.push(Qwen4ContentPart::Text(s));
                    }
                    "refusal" => {
                        let s = item
                            .get("refusal")
                            .or_else(|| item.get("text"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        parts.push(Qwen4ContentPart::Text(s));
                    }
                    "image_url" | "image" | "input_image" => {
                        if !vision_enabled {
                            return Err("vision is disabled on this server".into());
                        }
                        let bytes = extract_image_bytes(item)?;
                        let prep = prepare_qwen4(&bytes, vision_max_tokens)?;
                        images.push(prep);
                        parts.push(Qwen4ContentPart::Image);
                        has_image = true;
                    }
                    _ => {
                        if let Some(s) = item.get("text").and_then(|v| v.as_str()) {
                            parts.push(Qwen4ContentPart::Text(s.to_string()));
                        }
                    }
                }
            }
            if !has_image {
                let mut combined = String::new();
                for p in parts {
                    if let Qwen4ContentPart::Text(t) = p {
                        combined.push_str(&t);
                    }
                }
                Ok((combined, Vec::new()))
            } else {
                Ok((String::new(), parts))
            }
        }
        Some(serde_json::Value::Null) | None => Ok((String::new(), Vec::new())),
        Some(other) => Ok((other.to_string(), Vec::new())),
    }
}

/// Parses OpenAI Responses API `instructions` + `input` into `Qwen4ChatMessage`s and decoded images.
/// Consecutive assistant items (`reasoning`, `message[role=assistant]`, `function_call`,
/// `custom_tool_call`) are coalesced into a single `Qwen4ChatMessage` so Qwen4's chat template
/// and live/parked KV prefix cache match multi-turn tool/thinking history cleanly.
fn parse_responses_messages_and_images(
    json: &serde_json::Value,
    vision_enabled: bool,
    vision_max_tokens: usize,
) -> Result<(Vec<Qwen4ChatMessage>, Vec<PreparedImage>), String> {
    let mut messages: Vec<Qwen4ChatMessage> = Vec::new();
    let mut images: Vec<PreparedImage> = Vec::new();

    if let Some(inst) = json.get("instructions").and_then(|v| v.as_str()) {
        if !inst.is_empty() {
            messages.push(Qwen4ChatMessage::simple("system", inst));
        }
    }

    let mut pending_asst: Option<Qwen4ChatMessage> = None;
    let flush_asst = |pending: &mut Option<Qwen4ChatMessage>, out: &mut Vec<Qwen4ChatMessage>| {
        if let Some(m) = pending.take() {
            if !m.content.is_empty()
                || !m.parts.is_empty()
                || m.reasoning_content.is_some()
                || !m.tool_calls.is_empty()
            {
                out.push(m);
            }
        }
    };
    fn ensure_asst(pending: &mut Option<Qwen4ChatMessage>) -> &mut Qwen4ChatMessage {
        pending.get_or_insert_with(|| Qwen4ChatMessage::simple("assistant", ""))
    }

    match json.get("input") {
        Some(serde_json::Value::String(s)) => {
            messages.push(Qwen4ChatMessage::simple("user", s.as_str()));
        }
        Some(serde_json::Value::Array(items)) => {
            for item in items {
                if let Some(s) = item.as_str() {
                    flush_asst(&mut pending_asst, &mut messages);
                    messages.push(Qwen4ChatMessage::simple("user", s));
                    continue;
                }
                let ty = item.get("type").and_then(|v| v.as_str()).unwrap_or("");
                match ty {
                    "reasoning" => {
                        if let Some(rtxt) = extract_responses_reasoning_text(item) {
                            let asst = ensure_asst(&mut pending_asst);
                            match asst.reasoning_content {
                                Some(ref mut prev) => {
                                    if !prev.is_empty() {
                                        prev.push_str("\n\n");
                                    }
                                    prev.push_str(&rtxt);
                                }
                                None => asst.reasoning_content = Some(rtxt),
                            }
                        }
                    }
                    "function_call" => {
                        let name = item
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        if !name.is_empty() {
                            let id = item
                                .get("call_id")
                                .or_else(|| item.get("id"))
                                .and_then(|v| v.as_str())
                                .map(str::to_string);
                            let arguments = item
                                .get("arguments")
                                .cloned()
                                .unwrap_or(serde_json::Value::Null);
                            let asst = ensure_asst(&mut pending_asst);
                            asst.tool_calls.push(Qwen4ToolCall {
                                id,
                                name,
                                arguments,
                            });
                        }
                    }
                    "custom_tool_call" => {
                        let name = item
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        if !name.is_empty() {
                            let id = item
                                .get("call_id")
                                .or_else(|| item.get("id"))
                                .and_then(|v| v.as_str())
                                .map(str::to_string);
                            let input_val = item
                                .get("input")
                                .cloned()
                                .unwrap_or(serde_json::Value::String(String::new()));
                            let asst = ensure_asst(&mut pending_asst);
                            asst.tool_calls.push(Qwen4ToolCall {
                                id,
                                name,
                                arguments: serde_json::json!({ "input": input_val }),
                            });
                        }
                    }
                    "function_call_output" | "custom_tool_call_output" => {
                        flush_asst(&mut pending_asst, &mut messages);
                        let tool_call_id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(|v| v.as_str())
                            .map(str::to_string);
                        let (content, parts) = parse_responses_content_value(
                            item.get("output"),
                            vision_enabled,
                            vision_max_tokens,
                            &mut images,
                        )?;
                        messages.push(Qwen4ChatMessage {
                            role: "tool".to_string(),
                            content,
                            parts,
                            reasoning_content: None,
                            tool_calls: Vec::new(),
                            tool_call_id,
                        });
                    }
                    "configuration_update" | "additional_tools" | "tool_search_call"
                    | "tool_search_output" => {}
                    _ => {
                        let role = item
                            .get("role")
                            .and_then(|v| v.as_str())
                            .unwrap_or("user");
                        let (content, parts) = parse_responses_content_value(
                            item.get("content"),
                            vision_enabled,
                            vision_max_tokens,
                            &mut images,
                        )?;
                        if role == "assistant" {
                            let asst = ensure_asst(&mut pending_asst);
                            if !parts.is_empty() {
                                if !asst.content.is_empty() {
                                    asst.parts
                                        .push(Qwen4ContentPart::Text(std::mem::take(&mut asst.content)));
                                }
                                asst.parts.extend(parts);
                            } else if !content.is_empty() {
                                if !asst.parts.is_empty() {
                                    asst.parts.push(Qwen4ContentPart::Text(content));
                                } else {
                                    asst.content.push_str(&content);
                                }
                            }
                        } else {
                            flush_asst(&mut pending_asst, &mut messages);
                            messages.push(Qwen4ChatMessage {
                                role: role.to_string(),
                                content,
                                parts,
                                reasoning_content: None,
                                tool_calls: Vec::new(),
                                tool_call_id: None,
                            });
                        }
                    }
                }
            }
        }
        _ => {}
    }
    flush_asst(&mut pending_asst, &mut messages);
    Ok((messages, images))
}

#[allow(clippy::too_many_arguments)]
fn handle_responses_output(
    stream: &mut TcpStream,
    tok: &smalltide_io::tokenizer::BpeTokenizer,
    ev_rx: mpsc::Receiver<TokEvent>,
    parser: &mut Qwen4ResponseParser,
    stopper: &mut StopMatcher,
    trace_f: &mut Option<std::fs::File>,
    is_stream: bool,
    single_tool_call: bool,
    created: u64,
    resp_id: &str,
    resp_model: &str,
) {
    let mut prompt_tokens = 0usize;
    let mut cached_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut reasoning_tokens = 0usize;
    let mut prompt_ms = 0.0f64;
    let mut predicted_ms = 0.0f64;
    let mut draft_n = 0u64;
    let mut draft_n_accepted = 0u64;
    let mut t_first_tok: Option<Instant> = None;
    let mut finish_reason = "stop";
    let mut trace_utf8 = Utf8Stream::default();

    let mut completed_output: Vec<serde_json::Value> = Vec::new();
    let mut output_index = 0usize;
    let mut seq = 0u64;

    let mut open_reasoning: Option<(usize, String, String)> = None; // (out_idx, item_id, text)
    let mut open_message: Option<(usize, String, String)> = None; // (out_idx, item_id, text)

    let send_sse = |stream: &mut TcpStream,
                    seq: &mut u64,
                    event_type: &str,
                    mut payload: serde_json::Value|
     -> Result<(), ()> {
        payload["type"] = serde_json::Value::String(event_type.to_string());
        payload["sequence_number"] = serde_json::json!(*seq);
        *seq += 1;
        write!(stream, "event: {event_type}\ndata: {}\n\n", payload).map_err(|_| ())
    };

    if is_stream {
        let hdr = format!(
            "HTTP/1.1 200 OK\r\n{CORS_HEADERS}Content-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
        );
        if stream.write_all(hdr.as_bytes()).is_err() {
            return;
        }
        let base_resp = serde_json::json!({
            "id": resp_id,
            "object": "response",
            "created_at": created,
            "status": "in_progress",
            "incomplete_details": serde_json::Value::Null,
            "model": resp_model,
            "output": [],
        });
        if send_sse(
            stream,
            &mut seq,
            "response.created",
            serde_json::json!({ "response": base_resp }),
        )
        .is_err()
            || send_sse(
                stream,
                &mut seq,
                "response.in_progress",
                serde_json::json!({ "response": base_resp }),
            )
            .is_err()
            || stream.flush().is_err()
        {
            return;
        }
    }

    let close_reasoning = |stream: &mut TcpStream,
                           seq: &mut u64,
                           open_reasoning: &mut Option<(usize, String, String)>,
                           completed_output: &mut Vec<serde_json::Value>|
     -> Result<(), ()> {
        if let Some((idx, item_id, text)) = open_reasoning.take() {
            let item = serde_json::json!({
                "id": item_id,
                "type": "reasoning",
                "status": "completed",
                "summary": [],
                "content": [{ "type": "reasoning_text", "text": text }],
            });
            if is_stream {
                send_sse(
                    stream,
                    seq,
                    "response.reasoning_text.done",
                    serde_json::json!({
                        "item_id": item_id,
                        "output_index": idx,
                        "content_index": 0,
                        "text": text,
                    }),
                )?;
                send_sse(
                    stream,
                    seq,
                    "response.output_item.done",
                    serde_json::json!({
                        "output_index": idx,
                        "item": item,
                    }),
                )?;
            }
            completed_output.push(item);
        }
        Ok(())
    };

    let close_message = |stream: &mut TcpStream,
                         seq: &mut u64,
                         open_message: &mut Option<(usize, String, String)>,
                         completed_output: &mut Vec<serde_json::Value>|
     -> Result<(), ()> {
        if let Some((idx, item_id, text)) = open_message.take() {
            let part = serde_json::json!({
                "type": "output_text",
                "text": text,
                "annotations": [],
            });
            let item = serde_json::json!({
                "id": item_id,
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [part],
            });
            if is_stream {
                send_sse(
                    stream,
                    seq,
                    "response.output_text.done",
                    serde_json::json!({
                        "item_id": item_id,
                        "output_index": idx,
                        "content_index": 0,
                        "text": text,
                    }),
                )?;
                send_sse(
                    stream,
                    seq,
                    "response.content_part.done",
                    serde_json::json!({
                        "item_id": item_id,
                        "output_index": idx,
                        "content_index": 0,
                        "part": { "type": "output_text", "text": text, "annotations": [] },
                    }),
                )?;
                send_sse(
                    stream,
                    seq,
                    "response.output_item.done",
                    serde_json::json!({
                        "output_index": idx,
                        "item": item,
                    }),
                )?;
            }
            completed_output.push(item);
        }
        Ok(())
    };

    let push_text = |stream: &mut TcpStream,
                     seq: &mut u64,
                     output_index: &mut usize,
                     open_reasoning: &mut Option<(usize, String, String)>,
                     open_message: &mut Option<(usize, String, String)>,
                     completed_output: &mut Vec<serde_json::Value>,
                     chunk_text: &str|
     -> Result<(), ()> {
        if chunk_text.is_empty() {
            return Ok(());
        }
        close_reasoning(stream, seq, open_reasoning, completed_output)?;
        if open_message.is_none() {
            let idx = *output_index;
            *output_index += 1;
            let item_id = format!("msg_{resp_id}_{idx}");
            if is_stream {
                send_sse(
                    stream,
                    seq,
                    "response.output_item.added",
                    serde_json::json!({
                        "output_index": idx,
                        "item": {
                            "id": item_id,
                            "type": "message",
                            "status": "in_progress",
                            "role": "assistant",
                            "content": [],
                        }
                    }),
                )?;
                send_sse(
                    stream,
                    seq,
                    "response.content_part.added",
                    serde_json::json!({
                        "item_id": item_id,
                        "output_index": idx,
                        "content_index": 0,
                        "part": { "type": "output_text", "text": "", "annotations": [] },
                    }),
                )?;
            }
            *open_message = Some((idx, item_id, String::new()));
        }
        let (idx, item_id, buf) = open_message.as_mut().unwrap();
        buf.push_str(chunk_text);
        if is_stream {
            send_sse(
                stream,
                seq,
                "response.output_text.delta",
                serde_json::json!({
                    "item_id": item_id,
                    "output_index": *idx,
                    "content_index": 0,
                    "delta": chunk_text,
                }),
            )?;
        }
        Ok(())
    };

    let mut emit_events = |stream: &mut TcpStream,
                           evs: Vec<Qwen4ParseEvent>,
                           stopper: &mut StopMatcher,
                           allow_single_stop: bool|
     -> Result<bool, ()> {
        let mut should_stop = false;
        for ev in evs {
            match ev {
                Qwen4ParseEvent::Reasoning(r) => {
                    if r.is_empty() {
                        continue;
                    }
                    close_message(stream, &mut seq, &mut open_message, &mut completed_output)?;
                    if open_reasoning.is_none() {
                        let idx = output_index;
                        output_index += 1;
                        let item_id = format!("rs_{resp_id}_{idx}");
                        if is_stream {
                            send_sse(
                                stream,
                                &mut seq,
                                "response.output_item.added",
                                serde_json::json!({
                                    "output_index": idx,
                                    "item": {
                                        "id": item_id,
                                        "type": "reasoning",
                                        "status": "in_progress",
                                        "summary": [],
                                        "content": [],
                                    }
                                }),
                            )?;
                        }
                        open_reasoning = Some((idx, item_id, String::new()));
                    }
                    let (idx, item_id, buf) = open_reasoning.as_mut().unwrap();
                    buf.push_str(&r);
                    if is_stream {
                        send_sse(
                            stream,
                            &mut seq,
                            "response.reasoning_text.delta",
                            serde_json::json!({
                                "item_id": item_id,
                                "output_index": *idx,
                                "content_index": 0,
                                "delta": r,
                            }),
                        )?;
                    }
                }
                Qwen4ParseEvent::Content(c) => {
                    let (safe, stopped) = stopper.push(&c);
                    push_text(
                        stream,
                        &mut seq,
                        &mut output_index,
                        &mut open_reasoning,
                        &mut open_message,
                        &mut completed_output,
                        &safe,
                    )?;
                    if stopped {
                        should_stop = true;
                        break;
                    }
                }
                Qwen4ParseEvent::ToolCall {
                    id,
                    name,
                    arguments,
                    ..
                } => {
                    let rem = stopper.finish();
                    push_text(
                        stream,
                        &mut seq,
                        &mut output_index,
                        &mut open_reasoning,
                        &mut open_message,
                        &mut completed_output,
                        &rem,
                    )?;
                    close_reasoning(stream, &mut seq, &mut open_reasoning, &mut completed_output)?;
                    close_message(stream, &mut seq, &mut open_message, &mut completed_output)?;
                    let idx = output_index;
                    output_index += 1;
                    let fc_id = format!("fc_{resp_id}_{idx}");
                    let item_done = serde_json::json!({
                        "id": fc_id,
                        "type": "function_call",
                        "status": "completed",
                        "call_id": id,
                        "name": name,
                        "arguments": arguments,
                    });
                    if is_stream {
                        send_sse(
                            stream,
                            &mut seq,
                            "response.output_item.added",
                            serde_json::json!({
                                "output_index": idx,
                                "item": {
                                    "id": fc_id,
                                    "type": "function_call",
                                    "status": "in_progress",
                                    "call_id": id,
                                    "name": name,
                                    "arguments": "",
                                }
                            }),
                        )?;
                        if !arguments.is_empty() {
                            send_sse(
                                stream,
                                &mut seq,
                                "response.function_call_arguments.delta",
                                serde_json::json!({
                                    "item_id": fc_id,
                                    "output_index": idx,
                                    "delta": arguments,
                                }),
                            )?;
                        }
                        send_sse(
                            stream,
                            &mut seq,
                            "response.function_call_arguments.done",
                            serde_json::json!({
                                "item_id": fc_id,
                                "output_index": idx,
                                "arguments": arguments,
                            }),
                        )?;
                        send_sse(
                            stream,
                            &mut seq,
                            "response.output_item.done",
                            serde_json::json!({
                                "output_index": idx,
                                "item": item_done,
                            }),
                        )?;
                    }
                    completed_output.push(item_done);
                    if allow_single_stop {
                        should_stop = true;
                        break;
                    }
                }
            }
        }
        if is_stream {
            stream.flush().map_err(|_| ())?;
        }
        Ok(should_stop)
    };

    while let Ok(ev) = ev_rx.recv() {
        match ev {
            TokEvent::PrefillDone {
                prompt_tokens: pt,
                cached_tokens: ct,
                prompt_ms: pm,
            } => {
                prompt_tokens = pt;
                cached_tokens = ct;
                prompt_ms = pm;
            }
            TokEvent::Token(tid) => {
                if t_first_tok.is_none() {
                    t_first_tok = Some(Instant::now());
                }
                completion_tokens += 1;
                if let Some(ref mut f) = trace_f {
                    if tid >= 248044 {
                        let rem = trace_utf8.finish();
                        if !rem.is_empty() {
                            let _ = f.write_all(rem.as_bytes());
                        }
                        let _ = write!(f, "<<TOK:{tid}>>");
                        let _ = f.flush();
                    } else {
                        let piece = trace_utf8.push(tok.token_bytes(tid));
                        if !piece.is_empty() {
                            let _ = f.write_all(piece.as_bytes());
                        }
                        if completion_tokens % 64 == 0 {
                            let _ = f.flush();
                        }
                    }
                }
                let evs = parser.feed(tid, tok.token_bytes(tid));
                if evs
                    .iter()
                    .any(|e| matches!(e, Qwen4ParseEvent::Reasoning(_)))
                {
                    reasoning_tokens += 1;
                }
                if !evs.is_empty() {
                    match emit_events(stream, evs, stopper, single_tool_call) {
                        Ok(true) => {
                            if let Some(t0) = t_first_tok {
                                predicted_ms = t0.elapsed().as_secs_f64() * 1000.0;
                            }
                            finish_reason = if parser.emitted_tool_calls > 0 {
                                "tool_calls"
                            } else {
                                "stop"
                            };
                            break;
                        }
                        Ok(false) => {}
                        Err(()) => {
                            eprintln!(
                                "[qwen4-server] responses sse write failed (client closed) at gen={completion_tokens}"
                            );
                            return;
                        }
                    }
                }
            }
            TokEvent::Done {
                prompt_tokens: pt,
                cached_tokens: ct,
                completion_tokens: comp,
                prompt_ms: pm,
                predicted_ms: dm,
                draft_n: dn,
                draft_n_accepted: da,
                finish_reason: fr,
            } => {
                prompt_tokens = pt;
                cached_tokens = ct;
                completion_tokens = comp;
                prompt_ms = pm;
                predicted_ms = dm;
                draft_n = dn;
                draft_n_accepted = da;
                let tail = parser.finish();
                if !tail.is_empty() {
                    let _ = emit_events(stream, tail, stopper, false);
                }
                let rem = stopper.finish();
                let _ = push_text(
                    stream,
                    &mut seq,
                    &mut output_index,
                    &mut open_reasoning,
                    &mut open_message,
                    &mut completed_output,
                    &rem,
                );
                let _ = close_reasoning(stream, &mut seq, &mut open_reasoning, &mut completed_output);
                let _ = close_message(stream, &mut seq, &mut open_message, &mut completed_output);
                finish_reason = fr;
                break;
            }
            TokEvent::Error(e) => {
                if is_stream {
                    let _ = send_sse(
                        stream,
                        &mut seq,
                        "response.failed",
                        serde_json::json!({
                            "response": {
                                "id": resp_id,
                                "object": "response",
                                "created_at": created,
                                "status": "failed",
                                "error": { "code": "server_error", "message": e },
                                "model": resp_model,
                                "output": completed_output,
                            }
                        }),
                    );
                    let _ = stream.flush();
                    let _ = stream.shutdown(Shutdown::Both);
                } else {
                    let payload = serde_json::json!({
                        "error": { "type": "server_error", "message": e }
                    })
                    .to_string();
                    write_http_json(stream, "500 Internal Server Error", &payload);
                }
                return;
            }
        }
    }

    let _ = close_reasoning(stream, &mut seq, &mut open_reasoning, &mut completed_output);
    let _ = close_message(stream, &mut seq, &mut open_message, &mut completed_output);

    let (status, terminal_event, incomplete_details) = if finish_reason == "length" {
        (
            "incomplete",
            "response.incomplete",
            serde_json::json!({ "reason": "max_output_tokens" }),
        )
    } else {
        ("completed", "response.completed", serde_json::Value::Null)
    };
    let timings = crate::server::build_timings_json(
        prompt_tokens,
        cached_tokens,
        prompt_ms,
        completion_tokens,
        completion_tokens.saturating_sub(1),
        predicted_ms,
        draft_n,
        draft_n_accepted,
        None,
    );
    let final_resp = serde_json::json!({
        "id": resp_id,
        "object": "response",
        "created_at": created,
        "status": status,
        "incomplete_details": incomplete_details,
        "model": resp_model,
        "output": completed_output,
        "usage": {
            "input_tokens": prompt_tokens,
            "input_tokens_details": {
                "cached_tokens": cached_tokens,
            },
            "output_tokens": completion_tokens,
            "output_tokens_details": {
                "reasoning_tokens": reasoning_tokens,
            },
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "timings": timings,
    });

    if is_stream {
        let _ = send_sse(
            stream,
            &mut seq,
            terminal_event,
            serde_json::json!({ "response": final_resp }),
        );
        let _ = stream.flush();
        let _ = stream.shutdown(Shutdown::Both);
    } else {
        write_http_json(stream, "200 OK", &final_resp.to_string());
    }
}

/// Expands each `QWEN4_IMAGE_PAD` placeholder into `im.tokens()` synthetic digest-keyed IDs
/// (`bit 31 = 1`) so live & parked prefix caches hit on repeated images and miss on distinct
/// same-size images; returns `(expanded_prompt_ids, [(start_pos, PreparedImage)])`.
fn expand_qwen4_images(
    raw_ids: Vec<u32>,
    images: Vec<PreparedImage>,
) -> (Vec<u32>, Vec<(usize, PreparedImage)>) {
    if images.is_empty() {
        return (raw_ids, Vec::new());
    }
    let extra: usize = images.iter().map(|im| im.tokens()).sum();
    let mut out = Vec::with_capacity(raw_ids.len() + extra);
    let mut placed = Vec::with_capacity(images.len());
    let mut it = images.into_iter();
    for id in raw_ids {
        if id == QWEN4_IMAGE_PAD {
            if let Some(im) = it.next() {
                let start = out.len();
                let n = im.tokens();
                let lo = im.digest as u64;
                let hi = (im.digest >> 64) as u64;
                for j in 0..n {
                    let mut h = lo
                        ^ hi.rotate_left(17)
                        ^ (j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    h ^= h >> 30;
                    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    out.push(0x8000_0000u32 | ((h as u32) & 0x7FFF_FFFFu32));
                }
                placed.push((start, im));
                continue;
            }
        }
        out.push(id);
    }
    (out, placed)
}

#[cfg(target_os = "linux")]
fn fadvise_dontneed(file: &std::fs::File) {
    use std::os::unix::io::AsRawFd;
    const POSIX_FADV_DONTNEED: i32 = 4;
    extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    unsafe {
        let _ = posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED);
    }
}

#[cfg(not(target_os = "linux"))]
fn fadvise_dontneed(_file: &std::fs::File) {}

const DISK_SPILL_MAGIC: &[u8; 8] = b"Q4PK0002";

fn fnv1a_hash_str(mut h: u64, s: &str) -> u64 {
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h ^ 0xFF
}

fn compute_model_fingerprint<B: ComputeBackend>(
    model_dir: &Path,
    ecfg: &Qwen4EngineConfig,
    engine: &Qwen4Engine<B>,
) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    let canon = std::fs::canonicalize(model_dir).unwrap_or_else(|_| model_dir.to_path_buf());
    h = fnv1a_hash_str(h, &canon.to_string_lossy());
    if let Ok(lora) = std::env::var("SMALLTIDE_QWEN4_LORA") {
        h = fnv1a_hash_str(h, lora.trim());
    }
    if let Ok(sc) = std::env::var("SMALLTIDE_QWEN4_LORA_SCALE") {
        h = fnv1a_hash_str(h, sc.trim());
    }
    h = fnv1a_hash_str(h, &format!("{:?}:{:?}", ecfg.dense_precision, ecfg.lm_head_precision));
    h = fnv1a_hash_str(
        h,
        &format!(
            "dflash={:?}:tap={:?}:L={}:H={}:V={}:pg={}",
            ecfg.dflash2_dir,
            engine.tap_mode,
            engine.cfg.num_hidden_layers,
            engine.cfg.hidden_size,
            engine.cfg.vocab_size,
            engine.kv_pool.bytes_per_page(),
        ),
    );
    h
}

fn write_u64<W: Write>(w: &mut W, v: u64) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_u32<W: Write>(w: &mut W, v: u32) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_i32<W: Write>(w: &mut W, v: i32) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_bytes<W: Write>(w: &mut W, data: &[u8]) -> std::io::Result<()> {
    write_u64(w, data.len() as u64)?;
    w.write_all(data)
}

fn write_u32_vec<W: Write>(w: &mut W, data: &[u32]) -> std::io::Result<()> {
    write_u64(w, data.len() as u64)?;
    #[cfg(target_endian = "little")]
    {
        let raw = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
        };
        w.write_all(raw)
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &v in data {
            write_u32(w, v)?;
        }
        Ok(())
    }
}

fn write_f32_vec<W: Write>(w: &mut W, data: &[f32]) -> std::io::Result<()> {
    write_u64(w, data.len() as u64)?;
    #[cfg(target_endian = "little")]
    {
        let raw = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
        };
        w.write_all(raw)
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &v in data {
            w.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }
}

fn read_u64<R: Read>(r: &mut R) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_i32<R: Read>(r: &mut R) -> std::io::Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn read_u8<R: Read>(r: &mut R) -> std::io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_bytes<R: Read>(r: &mut R) -> std::io::Result<Vec<u8>> {
    let len = read_u64(r)? as usize;
    let mut out = vec![0u8; len];
    r.read_exact(&mut out)?;
    Ok(out)
}

fn read_u32_vec<R: Read>(r: &mut R) -> std::io::Result<Vec<u32>> {
    let len = read_u64(r)? as usize;
    let mut out = vec![0u32; len];
    #[cfg(target_endian = "little")]
    {
        let raw = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, len * 4)
        };
        r.read_exact(raw)?;
    }
    #[cfg(not(target_endian = "little"))]
    {
        for slot in &mut out {
            *slot = read_u32(r)?;
        }
    }
    Ok(out)
}

fn read_f32_vec<R: Read>(r: &mut R) -> std::io::Result<Vec<f32>> {
    let len = read_u64(r)? as usize;
    let mut out = vec![0f32; len];
    #[cfg(target_endian = "little")]
    {
        let raw = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, len * 4)
        };
        r.read_exact(raw)?;
    }
    #[cfg(not(target_endian = "little"))]
    {
        for slot in &mut out {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            *slot = f32::from_le_bytes(b);
        }
    }
    Ok(out)
}

fn write_parked_conv_file(
    path: &Path,
    fingerprint: u64,
    conv: &ParkedConv<Qwen4PrefixCheckpoint, Qwen4KvSnapshot>,
    checkpoint_meta: &[(usize, bool)],
) -> std::io::Result<()> {
    let file = std::fs::File::create(path)?;
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);
    w.write_all(DISK_SPILL_MAGIC)?;
    write_u64(&mut w, fingerprint)?;
    write_u64(&mut w, conv.prompt_end as u64)?;
    write_u32(&mut w, conv.resumes)?;
    write_u64(&mut w, conv.bytes as u64)?;
    write_u32_vec(&mut w, &conv.tokens)?;
    write_u64(&mut w, checkpoint_meta.len() as u64)?;
    for &(pos, has_lg) in checkpoint_meta {
        write_u64(&mut w, pos as u64)?;
        w.write_all(&[u8::from(has_lg)])?;
    }
    write_u64(&mut w, conv.checkpoints.len() as u64)?;
    for cp in &conv.checkpoints {
        write_u64(&mut w, cp.pos as u64)?;
        write_i32(&mut w, cp.rope_delta)?;
        write_u32(&mut w, cp.ple_prev[0])?;
        write_u32(&mut w, cp.ple_prev[1])?;
        write_u32_vec(&mut w, &cp.tokens)?;
        write_bytes(&mut w, &cp.gdn_ssm)?;
        write_bytes(&mut w, &cp.gdn_conv)?;
        write_bytes(&mut w, &cp.ple_conv)?;
        write_bytes(&mut w, &cp.qsa_ik_tail)?;
        match &cp.dflash_kv {
            Some(df) => {
                w.write_all(&[1u8])?;
                write_bytes(&mut w, &df.data)?;
            }
            None => w.write_all(&[0u8])?,
        }
        match &cp.logits {
            Some(lg) => {
                w.write_all(&[1u8])?;
                write_f32_vec(&mut w, lg)?;
            }
            None => w.write_all(&[0u8])?,
        }
    }
    write_u64(&mut w, conv.kv.pos as u64)?;
    write_u64(&mut w, conv.kv.pages_snap.num_pages as u64)?;
    write_u64(&mut w, conv.kv.pages_snap.num_qsa_layers as u64)?;
    write_u64(&mut w, conv.kv.pages_snap.page_kv_bytes as u64)?;
    write_u64(&mut w, conv.kv.pages_snap.page_sc_bytes as u64)?;
    write_bytes(&mut w, &conv.kv.pages_snap.data)?;
    write_u64(&mut w, conv.kv.ik_comp_groups as u64)?;
    write_u64(&mut w, conv.kv.ik_comp_row_bytes as u64)?;
    write_bytes(&mut w, &conv.kv.ik_comp_data)?;
    w.flush()?;
    let file = w.into_inner().map_err(|e| e.into_error())?;
    let _ = file.sync_data();
    fadvise_dontneed(&file);
    Ok(())
}

/// Reads ONLY the lightweight index header (`tokens` + `checkpoint_meta`) from a persisted SSD
/// prefix file (< 1 ms, skips the hundreds of MiB of KV payload!), verifying `fingerprint`.
fn read_parked_conv_header(
    path: &Path,
    expected_fingerprint: u64,
) -> std::io::Result<(Vec<u32>, Vec<(usize, bool)>, usize, u32)> {
    let file = std::fs::File::open(path)?;
    let mut r = BufReader::with_capacity(64 * 1024, file);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != DISK_SPILL_MAGIC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid Qwen4 spill file magic",
        ));
    }
    let fp = read_u64(&mut r)?;
    if fp != expected_fingerprint {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "fingerprint mismatch",
        ));
    }
    let _prompt_end = read_u64(&mut r)?;
    let resumes = read_u32(&mut r)?;
    let bytes = read_u64(&mut r)? as usize;
    let tokens = read_u32_vec(&mut r)?;
    let n_meta = read_u64(&mut r)? as usize;
    let mut meta = Vec::with_capacity(n_meta);
    for _ in 0..n_meta {
        let pos = read_u64(&mut r)? as usize;
        let has_lg = read_u8(&mut r)? != 0;
        meta.push((pos, has_lg));
    }
    Ok((tokens, meta, bytes, resumes))
}

fn read_parked_conv_file(
    path: &Path,
    expected_fingerprint: u64,
) -> std::io::Result<ParkedConv<Qwen4PrefixCheckpoint, Qwen4KvSnapshot>> {
    let file = std::fs::File::open(path)?;
    let mut r = BufReader::with_capacity(4 * 1024 * 1024, file);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != DISK_SPILL_MAGIC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid Qwen4 spill file magic",
        ));
    }
    let fp = read_u64(&mut r)?;
    if fp != expected_fingerprint {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "fingerprint mismatch",
        ));
    }
    let prompt_end = read_u64(&mut r)? as usize;
    let resumes = read_u32(&mut r)?;
    let bytes = read_u64(&mut r)? as usize;
    let tokens = read_u32_vec(&mut r)?;
    let n_meta = read_u64(&mut r)? as usize;
    for _ in 0..n_meta {
        let _ = read_u64(&mut r)?;
        let _ = read_u8(&mut r)?;
    }
    let n_cp = read_u64(&mut r)? as usize;
    let mut checkpoints = Vec::with_capacity(n_cp);
    for _ in 0..n_cp {
        let pos = read_u64(&mut r)? as usize;
        let rope_delta = read_i32(&mut r)?;
        let ple_prev = [read_u32(&mut r)?, read_u32(&mut r)?];
        let cp_tokens = read_u32_vec(&mut r)?;
        let gdn_ssm = read_bytes(&mut r)?;
        let gdn_conv = read_bytes(&mut r)?;
        let ple_conv = read_bytes(&mut r)?;
        let qsa_ik_tail = read_bytes(&mut r)?;
        let dflash_kv = if read_u8(&mut r)? != 0 {
            Some(DFlash2KvSnapshot {
                data: read_bytes(&mut r)?,
            })
        } else {
            None
        };
        let logits = if read_u8(&mut r)? != 0 {
            Some(read_f32_vec(&mut r)?)
        } else {
            None
        };
        checkpoints.push(Qwen4PrefixCheckpoint {
            pos,
            rope_delta,
            tokens: cp_tokens,
            gdn_ssm,
            gdn_conv,
            ple_conv,
            ple_prev,
            qsa_ik_tail,
            dflash_kv,
            logits,
        });
    }
    let kv_pos = read_u64(&mut r)? as usize;
    let num_pages = read_u64(&mut r)? as usize;
    let num_qsa_layers = read_u64(&mut r)? as usize;
    let page_kv_bytes = read_u64(&mut r)? as usize;
    let page_sc_bytes = read_u64(&mut r)? as usize;
    let pages_data = read_bytes(&mut r)?;
    let ik_comp_groups = read_u64(&mut r)? as usize;
    let ik_comp_row_bytes = read_u64(&mut r)? as usize;
    let ik_comp_data = read_bytes(&mut r)?;
    let file = r.into_inner();
    fadvise_dontneed(&file);
    Ok(ParkedConv {
        tokens,
        checkpoints,
        kv: Qwen4KvSnapshot {
            pos: kv_pos,
            pages_snap: Qwen4KvPagesSnapshot {
                num_pages,
                num_qsa_layers,
                page_kv_bytes,
                page_sc_bytes,
                data: pages_data,
            },
            ik_comp_groups,
            ik_comp_row_bytes,
            ik_comp_data,
        },
        prompt_end,
        resumes,
        tick: 0,
        bytes,
    })
}

struct DiskSpillEntry {
    tokens: Vec<u32>,
    checkpoint_meta: Vec<(usize, bool)>,
    path: PathBuf,
    bytes: usize,
    resumes: u32,
    tick: u64,
}

impl DiskSpillEntry {
    fn reusable_tokens(&self, prompt: &[u32]) -> usize {
        let lcp = common_prefix_len(prompt, &self.tokens);
        self.checkpoint_meta
            .iter()
            .filter(|&&(p, has_lg)| p > 0 && p <= lcp && (p < prompt.len() || has_lg))
            .map(|&(p, _)| p)
            .max()
            .unwrap_or(0)
    }
}

/// Bounded NVMe SSD LRU spill pool for parked Qwen4 conversations that exceed or get evicted from
/// the Host-RAM `ParkedConvPool`. Keeps only a tiny token+checkpoint index in RAM (~400 KiB for
/// a 100K-token conversation) and drops Linux page cache via `POSIX_FADV_DONTNEED`.
struct Qwen4DiskSpillPool {
    dir: Option<PathBuf>,
    entries: Vec<DiskSpillEntry>,
    budget_bytes: usize,
    max_convs: usize,
    min_tokens: usize,
    fingerprint: u64,
    persist: bool,
    tick: u64,
    next_id: u64,
}

impl Qwen4DiskSpillPool {
    fn new(
        dir: Option<PathBuf>,
        budget_bytes: usize,
        max_convs: usize,
        min_tokens: usize,
        fingerprint: u64,
        persist: bool,
    ) -> Self {
        let mut entries: Vec<DiskSpillEntry> = Vec::new();
        let mut tick = 0u64;
        let active_dir = if budget_bytes == 0 {
            None
        } else {
            dir.and_then(|d| {
                if let Err(e) = std::fs::create_dir_all(&d) {
                    eprintln!("[qwen4-prefix-disk] Failed to create spill dir {}: {e}", d.display());
                    return None;
                }
                if let Ok(rd) = std::fs::read_dir(&d) {
                    let mut files: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
                    for ent in rd.flatten() {
                        let p = ent.path();
                        if p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.starts_with("q4conv-") && n.ends_with(".bin"))
                        {
                            if !persist {
                                let _ = std::fs::remove_file(&p);
                            } else {
                                let mt = ent
                                    .metadata()
                                    .and_then(|m| m.modified())
                                    .unwrap_or(UNIX_EPOCH);
                                files.push((mt, p));
                            }
                        }
                    }
                    if persist && !files.is_empty() {
                        let t0 = Instant::now();
                        // Sort oldest -> newest so LRU ticks reflect actual recency.
                        files.sort_by_key(|(mt, _)| *mt);
                        let mut purged = 0usize;
                        for (_, p) in files {
                            match read_parked_conv_header(&p, fingerprint) {
                                Ok((tokens, checkpoint_meta, bytes, resumes))
                                    if tokens.len() >= min_tokens
                                        && bytes <= budget_bytes
                                        && !checkpoint_meta.is_empty() =>
                                {
                                    tick += 1;
                                    entries.push(DiskSpillEntry {
                                        tokens,
                                        checkpoint_meta,
                                        path: p,
                                        bytes,
                                        resumes,
                                        tick,
                                    });
                                }
                                _ => {
                                    let _ = std::fs::remove_file(&p);
                                    purged += 1;
                                }
                            }
                        }
                        while entries.len() > max_convs.max(1)
                            || entries.iter().map(|e| e.bytes).sum::<usize>() > budget_bytes
                        {
                            let old = entries.remove(0);
                            let _ = std::fs::remove_file(&old.path);
                            purged += 1;
                        }
                        if !entries.is_empty() || purged > 0 {
                            let tot_mib: f64 = entries.iter().map(|e| e.bytes).sum::<usize>() as f64
                                / (1024.0 * 1024.0);
                            eprintln!(
                                "[qwen4-prefix-disk] Restored {} persistent prefix entries ({tot_mib:.1} MiB on SSD, purged={purged}) in {:.1} ms",
                                entries.len(),
                                t0.elapsed().as_secs_f64() * 1000.0,
                            );
                        }
                    }
                }
                Some(d)
            })
        };
        Self {
            dir: active_dir,
            entries,
            budget_bytes,
            max_convs: max_convs.max(1),
            min_tokens,
            fingerprint,
            persist,
            tick,
            next_id: 0,
        }
    }

    fn enabled(&self) -> bool {
        self.dir.is_some() && self.budget_bytes > 0
    }

    fn is_persistent(&self) -> bool {
        self.enabled() && self.persist
    }

    fn total_bytes(&self) -> usize {
        self.entries.iter().map(|e| e.bytes).sum()
    }

    fn best_reusable(&self, prompt: &[u32]) -> usize {
        self.entries
            .iter()
            .map(|e| e.reusable_tokens(prompt))
            .max()
            .unwrap_or(0)
    }

    fn spill(
        &mut self,
        conv: ParkedConv<Qwen4PrefixCheckpoint, Qwen4KvSnapshot>,
    ) -> Option<(usize, f64)> {
        let dir = self.dir.as_ref()?.clone();
        if conv.tokens.len() < self.min_tokens || conv.bytes > self.budget_bytes {
            return None;
        }
        let checkpoint_meta: Vec<(usize, bool)> = conv
            .checkpoints
            .iter()
            .filter(|c| c.pos > 0 && c.pos <= conv.tokens.len() && c.tokens == conv.tokens[..c.pos])
            .map(|c| (c.pos, c.logits.is_some()))
            .collect();
        if checkpoint_meta.is_empty() {
            return None;
        }
        // Drop any strictly shorter superseded disk entries.
        let mut i = 0;
        while i < self.entries.len() {
            if conv.tokens.starts_with(&self.entries[i].tokens) {
                let old = self.entries.remove(i);
                let _ = std::fs::remove_file(&old.path);
            } else {
                i += 1;
            }
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_convs
                || self.total_bytes().saturating_add(conv.bytes) > self.budget_bytes)
        {
            let victim = (0..self.entries.len())
                .min_by_key(|&j| (self.entries[j].resumes > 0, self.entries[j].tick))
                .unwrap();
            let old = self.entries.remove(victim);
            let _ = std::fs::remove_file(&old.path);
        }

        self.next_id += 1;
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let path = dir.join(format!("q4conv-{}-{}-{}.bin", ts, std::process::id(), self.next_id));
        let t0 = Instant::now();
        if let Err(e) = write_parked_conv_file(&path, self.fingerprint, &conv, &checkpoint_meta) {
            eprintln!("[qwen4-prefix-disk] Spill write failed ({}): {e}", path.display());
            let _ = std::fs::remove_file(&path);
            return None;
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.tick += 1;
        let bytes = conv.bytes;
        self.entries.push(DiskSpillEntry {
            tokens: conv.tokens,
            checkpoint_meta,
            path,
            bytes,
            resumes: conv.resumes,
            tick: self.tick,
        });
        Some((bytes, ms))
    }

    fn find_best(&self, prompt: &[u32], more_than: usize) -> Option<(usize, usize)> {
        if !self.enabled() {
            return None;
        }
        self.entries
            .iter()
            .enumerate()
            .map(|(i, e)| (i, e.reusable_tokens(prompt)))
            .filter(|&(_, r)| r > more_than)
            .max_by_key(|&(_, r)| r)
    }

    fn take(
        &mut self,
        idx: usize,
    ) -> std::io::Result<(ParkedConv<Qwen4PrefixCheckpoint, Qwen4KvSnapshot>, f64)> {
        let t0 = Instant::now();
        if self.persist {
            // In persistent mode, keep the SSD snapshot intact for future threads & restarts!
            let path = self.entries[idx].path.clone();
            let res = read_parked_conv_file(&path, self.fingerprint);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            match res {
                Ok(c) => {
                    self.tick += 1;
                    self.entries[idx].tick = self.tick;
                    self.entries[idx].resumes = self.entries[idx].resumes.saturating_add(1);
                    Ok((c, ms))
                }
                Err(e) => {
                    let bad = self.entries.remove(idx);
                    let _ = std::fs::remove_file(&bad.path);
                    Err(e)
                }
            }
        } else {
            let entry = self.entries.remove(idx);
            let res = read_parked_conv_file(&entry.path, self.fingerprint);
            let _ = std::fs::remove_file(&entry.path);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            res.map(|c| (c, ms))
        }
    }
}

impl Drop for Qwen4DiskSpillPool {
    fn drop(&mut self) {
        if !self.persist {
            for e in &self.entries {
                let _ = std::fs::remove_file(&e.path);
            }
        }
    }
}

fn format_tide_stats<B: ComputeBackend>(
    engine: &Qwen4Engine<B>,
    pstats: &PrefixStats,
    parked: &ParkedConvPool<Qwen4PrefixCheckpoint, Qwen4KvSnapshot>,
    disk_spill: &Qwen4DiskSpillPool,
) -> String {
    let ps = &engine.pager.stats;
    let tot = ps.vram_hits + ps.ram_rescues + ps.nvme_rescues + ps.rescues_skipped;
    let hit_pct = if tot > 0 {
        100.0 * ps.vram_hits as f64 / tot as f64
    } else {
        100.0
    };
    let rescues = ps.ram_rescues + ps.nvme_rescues;
    let bytes_xferred = rescues * engine.pager.slab_bytes as u64;
    let st = &engine.spec_stats;
    let steps = st.steps.max(1) as f64;
    let wt_total = if ps.routed_weight_total > 0.0 {
        ps.routed_weight_total
    } else {
        tot as f64
    };
    let vp = engine.vram_pressure_stats();
    serde_json::json!({
        "vram_hit_rate_pct": hit_pct,
        "prelude_hit_rate_pct": hit_pct,
        "loop_core_hit_rate_pct": hit_pct,
        "coda_hit_rate_pct": hit_pct,
        "routed_weight_total": wt_total,
        "routed_weight_skipped": ps.routed_weight_skipped,
        "rescues_skipped": ps.rescues_skipped,
        "stage1_sync_rescues": rescues,
        "stage1_bytes_transferred": bytes_xferred,
        "stage2_disk_reads": ps.nvme_rescues,
        "rescue_disk_reads": ps.nvme_rescues,
        "lanes": engine.num_lanes(),
        "max_seq": engine.max_seq(),
        "kv_pool_tokens": engine.kv_pool_tokens(),
        "kv_elastic": engine.is_kv_elastic(),
        "kv_expanded": engine.kv_is_expanded(),
        "vram_resident_experts": engine.pager.vram_cap,
        "total_experts": ps.total_experts,
        "vram_pressure": {
            "enabled": vp.enabled,
            "baseline_pool_slots": vp.baseline_pool_slots,
            "current_pool_slots": vp.current_pool_slots,
            "yielded_slots": vp.yielded_slots,
            "shrinks": vp.shrinks,
            "regrows": vp.regrows,
            "usage_mib": vp.last_usage_mib,
            "budget_mib": vp.last_budget_mib,
        },
        "prefix_cache": {
            "live_hits": pstats.live_hits,
            "park_hits": pstats.park_hits,
            "disk_hits": pstats.disk_hits,
            "disk_spills": pstats.disk_spills,
            "misses": pstats.misses,
            "cached_tokens_total": pstats.cached_tokens_total,
            "parked_convs": parked.entries.len(),
            "parked_mib": parked.total_bytes() as f64 / (1024.0 * 1024.0),
            "disk_convs": disk_spill.entries.len(),
            "disk_mib": disk_spill.total_bytes() as f64 / (1024.0 * 1024.0),
        },
        "last_req": {
            "spec_steps": st.steps,
            "tokens_per_step": st.avg_accept_len(),
            "draft_ms": st.draft_ms / steps,
            "verify_ms": st.verify_ms / steps,
        }
    })
    .to_string()
}

fn park_lane_if_eligible<B: ComputeBackend>(
    engine: &Qwen4Engine<B>,
    lane: usize,
    lm: &mut LanePrefixState<Qwen4PrefixCheckpoint>,
    parked: &mut ParkedConvPool<Qwen4PrefixCheckpoint, Qwen4KvSnapshot>,
    disk_spill: &mut Qwen4DiskSpillPool,
    pstats: &mut PrefixStats,
    max_checkpoints: usize,
) {
    if !lm.cacheable
        || lm.cached_tokens.len() < parked.min_tokens
        || (parked.budget_bytes == 0 && !disk_spill.enabled())
    {
        return;
    }
    let pos = engine.lane_pos(lane);
    if pos == 0 || pos != lm.cached_tokens.len() {
        return;
    }
    if lm.checkpoints.last().map_or(0, |c| c.pos) < pos {
        if let Ok(cp) = engine.capture_checkpoint_lane(lane, lm.cached_tokens.clone(), None) {
            lm.store_checkpoint(cp, max_checkpoints);
        }
    }
    if lm.checkpoints.is_empty() {
        return;
    }
    if let Ok(kv) = engine.capture_kv_snapshot_lane(lane) {
        let cp_bytes: usize = lm.checkpoints.iter().map(|c| c.host_bytes()).sum();
        let bytes = kv.host_bytes() + cp_bytes + lm.cached_tokens.len() * 4;
        let conv = ParkedConv {
            tokens: std::mem::take(&mut lm.cached_tokens),
            checkpoints: std::mem::take(&mut lm.checkpoints),
            kv,
            prompt_end: lm.live_prompt_end,
            resumes: lm.live_resumes,
            tick: 0,
            bytes,
        };
        let (kept, evicted) = parked.insert_returning_evicted(conv);
        let evicted_count = evicted.len();
        if kept {
            eprintln!(
                "[qwen4-prefix] Parked lane {lane} ({pos} tok, {:.1} MiB; pool={}/{} convs, {:.1} MiB, evicted={evicted_count})",
                bytes as f64 / (1024.0 * 1024.0),
                parked.entries.len(),
                parked.max_convs,
                parked.total_bytes() as f64 / (1024.0 * 1024.0),
            );
        }
        if disk_spill.enabled() {
            for ev in evicted {
                let ev_toks = ev.tokens.len();
                if let Some((spilled_bytes, ms)) = disk_spill.spill(ev) {
                    pstats.disk_spills += 1;
                    let gbps = if ms > 0.0 {
                        (spilled_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) / (ms / 1000.0)
                    } else {
                        0.0
                    };
                    eprintln!(
                        "[qwen4-prefix-disk] Spilled {ev_toks} tok ({:.1} MiB) to SSD in {ms:.0} ms ({gbps:.2} GiB/s; disk={}/{} convs, {:.1} MiB)",
                        spilled_bytes as f64 / (1024.0 * 1024.0),
                        disk_spill.entries.len(),
                        disk_spill.max_convs,
                        disk_spill.total_bytes() as f64 / (1024.0 * 1024.0),
                    );
                }
            }
        }
    }
}

const KV_DECODE_HEADROOM_PAGES: usize = 32; // 2,048 tokens of decode headroom per concurrent active lane

/// Returns `true` if a queued request requiring `job_prompt_pages` KV pages fits alongside already-active
/// lanes inside `kv_pool_max_pages`. Always returns `true` when `active_count == 0` so a single request
/// up to `max_seq` can never deadlock waiting for KV capacity.
fn kv_admission_fits(
    active_count: usize,
    active_committed_pages: usize,
    job_prompt_pages: usize,
    decode_headroom_pages: usize,
    kv_pool_max_pages: usize,
) -> bool {
    if active_count == 0 {
        return true;
    }
    active_committed_pages
        .saturating_add(job_prompt_pages)
        .saturating_add(decode_headroom_pages)
        <= kv_pool_max_pages
}

/// Evicts (and parks to host RAM if prefix caching is enabled) idle sibling lanes LRU-first until
/// `needed_additional` KV pages are available in `engine.kv_pool` (including elastic KV growth).
#[allow(clippy::too_many_arguments)]
fn reclaim_idle_kv_pages<B: ComputeBackend>(
    engine: &mut Qwen4Engine<B>,
    active: &[Option<ActiveJob>],
    lane_meta: &mut [LanePrefixState<Qwen4PrefixCheckpoint>],
    parked: &mut ParkedConvPool<Qwen4PrefixCheckpoint, Qwen4KvSnapshot>,
    disk_spill: &mut Qwen4DiskSpillPool,
    pstats: &mut PrefixStats,
    prefix_cache_enabled: bool,
    max_checkpoints: usize,
    protected_lane: Option<usize>,
    needed_additional: usize,
) {
    if needed_additional <= engine.kv_pool.free_page_count() + engine.elastic_kv_growable_pages() {
        return;
    }
    let mut idle_others: Vec<usize> = (0..engine.lanes.len())
        .filter(|&l| {
            Some(l) != protected_lane && active[l].is_none() && !engine.lanes[l].pages.is_empty()
        })
        .collect();
    idle_others.sort_by_key(|&l| lane_meta[l].last_used_tick);
    for other in idle_others {
        if needed_additional
            <= engine.kv_pool.free_page_count() + engine.elastic_kv_growable_pages()
        {
            break;
        }
        let freed_tok = engine.lane_pos(other);
        if prefix_cache_enabled {
            park_lane_if_eligible(
                engine,
                other,
                &mut lane_meta[other],
                parked,
                disk_spill,
                pstats,
                max_checkpoints,
            );
        }
        let _ = engine.reset_lane(other);
        lane_meta[other].clear();
        if freed_tok > 0 {
            eprintln!(
                "[qwen4-kv] Reclaimed idle lane {other} ({freed_tok} tok) for KV page demand (free={} pages)",
                engine.kv_pool.free_page_count()
            );
        }
    }
}

fn run_qwen4_serve_with<B: ComputeBackend>(
    backend: Arc<B>,
    ecfg: Qwen4EngineConfig,
    tok: smalltide_io::tokenizer::BpeTokenizer,
    host: &str,
    port: u16,
) {
    let model_dir = ecfg.model_dir.clone();
    let mut ecfg = ecfg;
    // `serve` learns & persists routing priors (`tide_priors.json`) by default unless SMALLTIDE_PRIORS_UPDATE=0.
    if std::env::var_os("SMALLTIDE_PRIORS_UPDATE").is_none() {
        ecfg.pager.priors_update = true;
    }
    let ecfg_for_fp = ecfg.clone();
    let mut engine = Qwen4Engine::load(backend, ecfg).expect("load Qwen4Engine");
    let model_fingerprint = compute_model_fingerprint(&model_dir, &ecfg_for_fp, &engine);
    let periodic_rebalance_swaps: usize = std::env::var("SMALLTIDE_PERIODIC_REBALANCE_SWAPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    let mut decode_steps_since_rebalance: usize = 0;
    let n_lanes = engine.num_lanes();
    let max_seq = engine.max_seq();

    let vision_on = std::env::var("SMALLTIDE_VISION")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);
    let vision_max_tokens: usize = std::env::var("SMALLTIDE_VISION_MAX_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1536);
    let vision_tower: Option<Qwen4VisionTower> = if vision_on {
        match Qwen4VisionTower::open(&model_dir, engine.cfg.hidden_size) {
            Ok(vt) => {
                eprintln!(
                    "[qwen4-vision] Offloaded 27L BF16 ViT ready (0 MiB VRAM at rest, max_tokens={vision_max_tokens})"
                );
                Some(vt)
            }
            Err(e) => {
                eprintln!("[qwen4-vision] Vision tower unavailable ({e}); text-only mode");
                None
            }
        }
    } else {
        None
    };
    let vision_enabled = vision_tower.is_some();

    let prefix_cache_on = std::env::var("SMALLTIDE_PREFIX_CACHE")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);
    let cache_mib: usize = std::env::var("SMALLTIDE_PREFIX_CACHE_MIB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    let cache_convs: usize = std::env::var("SMALLTIDE_PREFIX_CACHE_CONVS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let park_min_tok: usize = std::env::var("SMALLTIDE_PREFIX_CACHE_MIN_TOK")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    let max_checkpoints: usize = std::env::var("SMALLTIDE_PREFIX_CHECKPOINTS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);

    let spill_dir: Option<PathBuf> = std::env::var("SMALLTIDE_PREFIX_SPILL_DIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let spill_mib: usize = std::env::var("SMALLTIDE_PREFIX_SPILL_MIB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8192);
    let spill_convs: usize = std::env::var("SMALLTIDE_PREFIX_SPILL_CONVS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let spill_persist = std::env::var("SMALLTIDE_PREFIX_PERSIST")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    let mut parked: ParkedConvPool<Qwen4PrefixCheckpoint, Qwen4KvSnapshot> =
        ParkedConvPool::new(cache_mib * 1024 * 1024, cache_convs, park_min_tok);
    let mut disk_spill = Qwen4DiskSpillPool::new(
        spill_dir,
        spill_mib * 1024 * 1024,
        spill_convs,
        park_min_tok,
        model_fingerprint,
        spill_persist,
    );
    let mut pstats = PrefixStats::default();
    let stats_json = Arc::new(Mutex::new(format_tide_stats(
        &engine,
        &pstats,
        &parked,
        &disk_spill,
    )));

    let listener = TcpListener::bind((host, port)).expect("bind HTTP listener");
    eprintln!(
        "[qwen4-server] Listening on http://{host}:{port} (lanes={n_lanes}, max_seq={max_seq}, kv_pool={}, vision={vision_enabled}, prefix_cache={prefix_cache_on} [{cache_mib} MiB / {cache_convs} convs, ssd_spill={}])",
        engine.kv_pool_tokens(),
        if disk_spill.enabled() {
            format!(
                "{spill_mib} MiB / {spill_convs} convs @ {} (persist={spill_persist}, fp={model_fingerprint:016x})",
                disk_spill.dir.as_ref().unwrap().display()
            )
        } else {
            "off".to_string()
        },
    );
    eprintln!("  GET  http://127.0.0.1:{port}/expert-map");
    eprintln!("  GET  http://127.0.0.1:{port}/health");
    eprintln!("  GET  http://127.0.0.1:{port}/v1/models");
    eprintln!("  POST http://127.0.0.1:{port}/v1/completions");
    eprintln!("  POST http://127.0.0.1:{port}/v1/chat/completions");
    eprintln!("  POST http://127.0.0.1:{port}/v1/responses");
    eprintln!("  GET  http://127.0.0.1:{port}/v1/tide/stats");
    eprintln!("  POST http://127.0.0.1:{port}/v1/tide/config");

    let (msg_tx, msg_rx) = mpsc::channel::<ServerMsg>();
    let tok_arc = Arc::new(tok);
    let tok_worker = Arc::clone(&tok_arc);
    let stats_clone = Arc::clone(&stats_json);
    std::thread::spawn(move || {
        for incoming in listener.incoming() {
            let Ok(stream) = incoming else { continue };
            let t = Arc::clone(&tok_arc);
            let tx = msg_tx.clone();
            let st = Arc::clone(&stats_clone);
            std::thread::spawn(move || {
                handle_http_client(stream, t, tx, st, vision_enabled, vision_max_tokens, max_seq)
            });
        }
    });

    let mut pending: VecDeque<ChatJob> = VecDeque::new();
    let mut active: Vec<Option<ActiveJob>> = (0..n_lanes).map(|_| None).collect();
    let mut lane_meta: Vec<LanePrefixState<Qwen4PrefixCheckpoint>> =
        (0..n_lanes).map(|_| LanePrefixState::default()).collect();
    let mut tick: u64 = 0;
    let mut rebalanced_since_work = true;
    let mut persisted_since_work = true;
    let mut use_dflash = engine.dflash2.is_some() || engine.mtp.is_some();
    let mut prefix_cache_enabled = prefix_cache_on;
    let mut last_map_poll: Option<Instant> = None;
    let mut last_prefill_info: Option<(usize, f64, f64)> = None;
    let mut decoded_tokens_total: u64 = 0;
    let idle_shrink_secs: u64 = std::env::var("SMALLTIDE_KV_IDLE_SHRINK_SECS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(300);
    let mut idle_since: Option<Instant> = None;
    let mut last_kv_defer_log: Option<Instant> = None;

    let handle_admin = |msg: ServerMsg,
                            engine: &mut Qwen4Engine<B>,
                            pending: &mut VecDeque<ChatJob>,
                            active: &[Option<ActiveJob>],
                            use_dflash: &mut bool,
                            prefix_cache_enabled: &mut bool,
                            last_map_poll: &mut Option<Instant>,
                            last_prefill_info: Option<(usize, f64, f64)>,
                            decoded_tokens_total: u64| {
        match msg {
            ServerMsg::Job(j) => pending.push_back(j),
            ServerMsg::ExpertMap {
                ask,
                include_text,
                reply,
            } => {
                *last_map_poll = Some(Instant::now());
                engine.set_watch_routes(true);
                let busy = !pending.is_empty() || active.iter().any(|a| a.is_some());
                let m = engine.expert_map(busy, ask.since, ask.events_since);
                let text = |id: u32| tok_worker.decode(&[id]);
                let mut v = crate::expert_map::json(
                    &m,
                    "qwen4-35b-a3b",
                    "qwen4",
                    &ask,
                    include_text.then_some(&text as &dyn Fn(u32) -> String),
                );
                v["decoded_tokens"] = serde_json::json!(decoded_tokens_total);
                if let Some((toks, tps, pure_tps)) = last_prefill_info {
                    v["prefill"] = serde_json::json!({
                        "tokens": toks,
                        "tok_s": tps,
                        "pure_tok_s": pure_tps
                    });
                }
                let _ = reply.send(v.to_string());
            }
            ServerMsg::TideConfig { req, reply } => {
                if let Some(b) = req.get("dflash2").and_then(|v| v.as_bool()) {
                    *use_dflash = b && (engine.dflash2.is_some() || engine.mtp.is_some());
                }
                if let Some(b) = req.get("prefix_cache").and_then(|v| v.as_bool()) {
                    *prefix_cache_enabled = b;
                }
                let mut rebalanced = 0usize;
                if req.get("rebalance").and_then(|v| v.as_bool()).unwrap_or(false)
                    && !engine.pager.all_resident
                {
                    let swaps = req
                        .get("max_swaps")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(64) as usize;
                    if let Ok(rep) = engine.adaptive_rebalance(swaps) {
                        rebalanced = rep.promoted;
                    }
                }
                let resp = serde_json::json!({
                    "ok": true,
                    "dflash2": *use_dflash,
                    "prefix_cache": *prefix_cache_enabled,
                    "rebalanced": rebalanced,
                    "lanes": n_lanes,
                    "max_seq": max_seq,
                })
                .to_string();
                let _ = reply.send(resp);
            }
        }
    };

    loop {
        // Auto-disable live route capture when `/expert-map` hasn't polled in 10s (0 overhead!).
        if let Some(t_poll) = last_map_poll {
            if t_poll.elapsed() > std::time::Duration::from_secs(10) {
                engine.set_watch_routes(false);
                last_map_poll = None;
            }
        }

        // 1. Drain newly arrived HTTP requests & admin queries (blocking when completely idle).
        let any_active = active.iter().any(|a| a.is_some());
        if !any_active && pending.is_empty() {
            if !rebalanced_since_work && !engine.pager.all_resident {
                if let Ok(rep) = engine.adaptive_rebalance(256) {
                    if rep.promoted > 0 {
                        eprintln!(
                            "[qwen4-tide] Rebalanced +{} experts ({} ram, {} nvme) in {:.1} ms",
                            rep.promoted, rep.from_ram, rep.from_nvme, rep.elapsed_ms
                        );
                    }
                }
                rebalanced_since_work = true;
            }
            // In persistent SSD cache mode, snapshot live lane(s) to NVMe while idle (0 ms user
            // latency!) whenever a new static system prefix or >=4096 new tokens aren't yet on SSD.
            if !persisted_since_work && prefix_cache_enabled && disk_spill.is_persistent() {
                for l in 0..n_lanes {
                    let lm = &mut lane_meta[l];
                    let pos = engine.lane_pos(l);
                    if !lm.cacheable || pos < 1024 || pos != lm.cached_tokens.len() {
                        continue;
                    }
                    let already = disk_spill.best_reusable(&lm.cached_tokens);
                    let sys_target = lm
                        .checkpoints
                        .iter()
                        .map(|c| c.pos)
                        .filter(|&p| p < pos)
                        .max()
                        .unwrap_or(0);
                    let needs_sync = already < sys_target
                        || pos.saturating_sub(already) >= 4096;
                    if !needs_sync {
                        continue;
                    }
                    if lm.checkpoints.last().map_or(0, |c| c.pos) < pos {
                        if let Ok(cp) =
                            engine.capture_checkpoint_lane(l, lm.cached_tokens.clone(), None)
                        {
                            lm.store_checkpoint(cp, max_checkpoints);
                        }
                    }
                    if lm.checkpoints.is_empty() {
                        continue;
                    }
                    if let Ok(kv) = engine.capture_kv_snapshot_lane(l) {
                        // Clone only lightweight checkpoints metadata/bytes so the live lane stays warm!
                        let mut cps = Vec::with_capacity(lm.checkpoints.len());
                        for c in &lm.checkpoints {
                            cps.push(Qwen4PrefixCheckpoint {
                                pos: c.pos,
                                rope_delta: c.rope_delta,
                                tokens: c.tokens.clone(),
                                gdn_ssm: c.gdn_ssm.clone(),
                                gdn_conv: c.gdn_conv.clone(),
                                ple_conv: c.ple_conv.clone(),
                                ple_prev: c.ple_prev,
                                qsa_ik_tail: c.qsa_ik_tail.clone(),
                                dflash_kv: c.dflash_kv.as_ref().map(|d| DFlash2KvSnapshot {
                                    data: d.data.clone(),
                                }),
                                logits: c.logits.clone(),
                            });
                        }
                        let cp_bytes: usize = cps.iter().map(|c| c.host_bytes()).sum();
                        let bytes = kv.host_bytes() + cp_bytes + lm.cached_tokens.len() * 4;
                        let conv = ParkedConv {
                            tokens: lm.cached_tokens.clone(),
                            checkpoints: cps,
                            kv,
                            prompt_end: lm.live_prompt_end,
                            resumes: lm.live_resumes,
                            tick: 0,
                            bytes,
                        };
                        if let Some((spilled_bytes, ms)) = disk_spill.spill(conv) {
                            pstats.disk_spills += 1;
                            eprintln!(
                                "[qwen4-prefix-disk] Persisted live lane {l} ({pos} tok, {:.1} MiB) to SSD while idle in {ms:.0} ms (disk={}/{} convs, {:.1} MiB)",
                                spilled_bytes as f64 / (1024.0 * 1024.0),
                                disk_spill.entries.len(),
                                disk_spill.max_convs,
                                disk_spill.total_bytes() as f64 / (1024.0 * 1024.0),
                            );
                        }
                    }
                }
                persisted_since_work = true;
            }
            match engine.maybe_adapt_vram_pressure(true) {
                Ok(_) => {
                    *stats_json.lock().unwrap() =
                        format_tide_stats(&engine, &pstats, &parked, &disk_spill);
                }
                Err(e) => eprintln!("[qwen4-pressure] idle adapt failed: {e}"),
            }
            if idle_shrink_secs > 0 && engine.kv_is_expanded() {
                let since = *idle_since.get_or_insert_with(Instant::now);
                let full_wait = std::time::Duration::from_secs(idle_shrink_secs)
                    .saturating_sub(since.elapsed());
                let wait = if engine.vram_pressure_enabled() {
                    full_wait.min(std::time::Duration::from_secs(2))
                } else {
                    full_wait
                };
                let timed_out = if full_wait.is_zero() {
                    true
                } else {
                    match msg_rx.recv_timeout(wait) {
                        Ok(m) => {
                            handle_admin(
                                m,
                                &mut engine,
                                &mut pending,
                                &active,
                                &mut use_dflash,
                                &mut prefix_cache_enabled,
                                &mut last_map_poll,
                                last_prefill_info,
                                decoded_tokens_total,
                            );
                            false
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            since.elapsed() >= std::time::Duration::from_secs(idle_shrink_secs)
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                };
                if timed_out {
                    while let Ok(m) = msg_rx.try_recv() {
                        handle_admin(
                            m,
                            &mut engine,
                            &mut pending,
                            &active,
                            &mut use_dflash,
                            &mut prefix_cache_enabled,
                            &mut last_map_poll,
                            last_prefill_info,
                            decoded_tokens_total,
                        );
                    }
                    if pending.is_empty() {
                        let mut blocking = engine.kv_lanes_blocking_shrink();
                        blocking.sort_by_key(|&l| lane_meta[l].last_used_tick);
                        for l in blocking {
                            let pos = engine.lane_pos(l);
                            if prefix_cache_enabled {
                                park_lane_if_eligible(
                                    &engine,
                                    l,
                                    &mut lane_meta[l],
                                    &mut parked,
                                    &mut disk_spill,
                                    &mut pstats,
                                    max_checkpoints,
                                );
                            }
                            let _ = engine.reset_lane(l);
                            lane_meta[l].clear();
                            if pos > 0 {
                                eprintln!(
                                    "[qwen4-kv-elastic] idle shrink: released lane {l} ({pos} tokens)"
                                );
                            }
                        }
                        match engine.maybe_shrink_kv_pool() {
                            Ok(true) => {
                                *stats_json.lock().unwrap() =
                                    format_tide_stats(&engine, &pstats, &parked, &disk_spill);
                            }
                            Ok(false) => {}
                            Err(e) => eprintln!("[qwen4-kv-elastic] idle shrink failed: {e}"),
                        }
                        idle_since = Some(Instant::now());
                        continue;
                    }
                } else if pending.is_empty() {
                    continue;
                }
            } else {
                idle_since = None;
                let recv_res = if engine.vram_pressure_enabled() {
                    match msg_rx.recv_timeout(std::time::Duration::from_secs(2)) {
                        Ok(m) => Some(m),
                        Err(mpsc::RecvTimeoutError::Timeout) => continue,
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                } else {
                    match msg_rx.recv() {
                        Ok(m) => Some(m),
                        Err(_) => break,
                    }
                };
                if let Some(m) = recv_res {
                    handle_admin(
                        m,
                        &mut engine,
                        &mut pending,
                        &active,
                        &mut use_dflash,
                        &mut prefix_cache_enabled,
                        &mut last_map_poll,
                        last_prefill_info,
                        decoded_tokens_total,
                    );
                }
            }
        } else {
            idle_since = None;
            match engine.maybe_adapt_vram_pressure(false) {
                Ok(true) => {
                    *stats_json.lock().unwrap() =
                        format_tide_stats(&engine, &pstats, &parked, &disk_spill);
                }
                Ok(false) => {}
                Err(e) => eprintln!("[qwen4-pressure] active adapt failed: {e}"),
            }
        }
        while let Ok(m) = msg_rx.try_recv() {
            handle_admin(
                m,
                &mut engine,
                &mut pending,
                &active,
                &mut use_dflash,
                &mut prefix_cache_enabled,
                &mut last_map_poll,
                last_prefill_info,
                decoded_tokens_total,
            );
        }

        // 2. Admit pending requests into idle lanes using common paged prefix cache!
        while !pending.is_empty() {
            let lane_busy: Vec<bool> = active.iter().map(|a| a.is_some()).collect();
            if lane_busy.iter().all(|&b| b) {
                break;
            }
            // KV pool admission backpressure: if another lane is already active and admitting the
            // next queued prompt would exceed the shared KV pool capacity (even after reclaiming all
            // idle lanes), defer cleanly in FIFO order instead of exhausting KV mid-prefill/decode!
            {
                let active_count = lane_busy.iter().filter(|&&b| b).count();
                if active_count > 0 {
                    let mut active_committed_pages = 0usize;
                    for (l, slot) in active.iter().enumerate() {
                        if let Some(ref act) = slot {
                            let cur_pages = engine.lanes[l].pages.len();
                            let need_pages = match act.phase {
                                LanePhase::Prefill { .. } => cur_pages
                                    .max(act.job.prompt_ids.len().min(max_seq).div_ceil(64)),
                                LanePhase::Decode { .. } => cur_pages,
                            };
                            active_committed_pages = active_committed_pages
                                .saturating_add(need_pages)
                                .saturating_add(KV_DECODE_HEADROOM_PAGES);
                        }
                    }
                    let front_len = pending.front().unwrap().prompt_ids.len();
                    if front_len > 0 && front_len + 2 <= max_seq {
                        let job_prompt_pages = front_len.div_ceil(64);
                        let pool_max_pages = engine.kv_pool_max_pages();
                        if !kv_admission_fits(
                            active_count,
                            active_committed_pages,
                            job_prompt_pages,
                            KV_DECODE_HEADROOM_PAGES,
                            pool_max_pages,
                        ) {
                            let should_log = last_kv_defer_log.map_or(true, |t| {
                                t.elapsed() >= std::time::Duration::from_secs(10)
                            });
                            if should_log {
                                eprintln!(
                                    "[qwen4-kv] Deferring queued prompt ({front_len} tok = {job_prompt_pages} pages): active lanes hold {active_committed_pages}/{pool_max_pages} pages (pool={} tok)",
                                    pool_max_pages * 64,
                                );
                                last_kv_defer_log = Some(Instant::now());
                            }
                            break;
                        }
                    }
                }
            }
            let job = pending.pop_front().unwrap();
            if job.prompt_ids.is_empty() {
                let _ = job.tx.send(TokEvent::Error("empty prompt".into()));
                continue;
            }
            if job.prompt_ids.len() + 2 > max_seq {
                let _ = job.tx.send(TokEvent::Error(format!(
                    "prompt {} exceeds max_seq {}",
                    job.prompt_ids.len(),
                    max_seq
                )));
                continue;
            }
            tick += 1;
            rebalanced_since_work = false;
            persisted_since_work = false;
            let use_pc = prefix_cache_enabled && job.cache_prompt;

            let Some((lane, live_reuse)) =
                select_idle_lane(&lane_meta, &lane_busy, &job.prompt_ids, use_pc)
            else {
                pending.push_front(job);
                break;
            };

            let park_hit = if use_pc {
                parked.find_best(&job.prompt_ids, live_reuse)
            } else {
                None
            };
            let best_ram_reuse = park_hit.map_or(live_reuse, |(_, r)| r);
            let disk_hit = if use_pc {
                disk_spill.find_best(&job.prompt_ids, best_ram_reuse)
            } else {
                None
            };

            let mut start_off = 0usize;
            let mut cached_tokens = 0usize;
            let mut exact_logits: Option<Vec<f32>> = None;

            if let Some((disk_idx, disk_reuse)) = disk_hit {
                // Take the target conversation from `disk_spill` BEFORE parking the outgoing lane
                // so parking/spilling the outgoing lane can never shift `disk_idx` or evict it!
                let taken = disk_spill.take(disk_idx);
                park_lane_if_eligible(
                    &engine,
                    lane,
                    &mut lane_meta[lane],
                    &mut parked,
                    &mut disk_spill,
                    &mut pstats,
                    max_checkpoints,
                );
                let _ = engine.reset_lane(lane);
                lane_meta[lane].clear();

                match taken {
                    Ok((mut conv, read_ms)) => {
                        let lcp = common_prefix_len(&job.prompt_ids, &conv.tokens);
                        if let Some(cp_idx) =
                            best_checkpoint_in(&job.prompt_ids, lcp, &conv.checkpoints)
                        {
                            let cp_pos = conv.checkpoints[cp_idx].pos;
                            reclaim_idle_kv_pages(
                                &mut engine,
                                &active,
                                &mut lane_meta,
                                &mut parked,
                                &mut disk_spill,
                                &mut pstats,
                                prefix_cache_enabled,
                                max_checkpoints,
                                Some(lane),
                                conv.kv.pages_snap.num_pages,
                            );
                            let ok_kv = engine.restore_kv_snapshot_lane(lane, &conv.kv).is_ok();
                            let ok_cp = ok_kv
                                && engine
                                    .restore_checkpoint_lane(lane, &conv.checkpoints[cp_idx])
                                    .is_ok();
                            if ok_cp {
                                if cp_pos == job.prompt_ids.len() {
                                    exact_logits = conv.checkpoints[cp_idx].logits.clone();
                                }
                                conv.tokens.truncate(cp_pos);
                                conv.checkpoints.retain(|c| c.pos <= cp_pos);
                                lane_meta[lane].cached_tokens = conv.tokens;
                                lane_meta[lane].checkpoints = conv.checkpoints;
                                lane_meta[lane].live_prompt_end = conv.prompt_end.min(cp_pos);
                                lane_meta[lane].live_resumes = conv.resumes + 1;
                                lane_meta[lane].cacheable = true;
                                start_off = cp_pos;
                                cached_tokens = cp_pos;
                                pstats.disk_hits += 1;
                                pstats.cached_tokens_total += cached_tokens as u64;
                                eprintln!(
                                    "[qwen4-prefix-disk] Unparked onto lane {lane} from SSD in {read_ms:.0} ms: reused {disk_reuse}/{} tok",
                                    job.prompt_ids.len()
                                );
                            } else {
                                let _ = engine.reset_lane(lane);
                                lane_meta[lane].clear();
                                pstats.misses += 1;
                            }
                        } else {
                            pstats.misses += 1;
                        }
                    }
                    Err(e) => {
                        eprintln!("[qwen4-prefix-disk] SSD unpark read failed: {e}");
                        pstats.misses += 1;
                    }
                }
            } else if let Some((park_idx, park_reuse)) = park_hit {
                // Take from RAM pool BEFORE parking the outgoing lane so `park_idx` cannot shift
                // and the freed RAM budget can immediately absorb the outgoing lane!
                let mut conv = parked.take(park_idx);
                park_lane_if_eligible(
                    &engine,
                    lane,
                    &mut lane_meta[lane],
                    &mut parked,
                    &mut disk_spill,
                    &mut pstats,
                    max_checkpoints,
                );
                let _ = engine.reset_lane(lane);
                lane_meta[lane].clear();

                let lcp = common_prefix_len(&job.prompt_ids, &conv.tokens);
                if let Some(cp_idx) = best_checkpoint_in(&job.prompt_ids, lcp, &conv.checkpoints) {
                    let cp_pos = conv.checkpoints[cp_idx].pos;
                    reclaim_idle_kv_pages(
                        &mut engine,
                        &active,
                        &mut lane_meta,
                        &mut parked,
                        &mut disk_spill,
                        &mut pstats,
                        prefix_cache_enabled,
                        max_checkpoints,
                        Some(lane),
                        conv.kv.pages_snap.num_pages,
                    );
                    let ok_kv = engine.restore_kv_snapshot_lane(lane, &conv.kv).is_ok();
                    let ok_cp = ok_kv
                        && engine
                            .restore_checkpoint_lane(lane, &conv.checkpoints[cp_idx])
                            .is_ok();
                    if ok_cp {
                        if cp_pos == job.prompt_ids.len() {
                            exact_logits = conv.checkpoints[cp_idx].logits.clone();
                        }
                        conv.tokens.truncate(cp_pos);
                        conv.checkpoints.retain(|c| c.pos <= cp_pos);
                        lane_meta[lane].cached_tokens = conv.tokens;
                        lane_meta[lane].checkpoints = conv.checkpoints;
                        lane_meta[lane].live_prompt_end = conv.prompt_end.min(cp_pos);
                        lane_meta[lane].live_resumes = conv.resumes + 1;
                        lane_meta[lane].cacheable = true;
                        start_off = cp_pos;
                        cached_tokens = cp_pos;
                        pstats.park_hits += 1;
                        pstats.cached_tokens_total += cached_tokens as u64;
                        eprintln!(
                            "[qwen4-prefix] Unparked onto lane {lane}: reused {park_reuse}/{} tok",
                            job.prompt_ids.len()
                        );
                    } else {
                        let _ = engine.reset_lane(lane);
                        lane_meta[lane].clear();
                        pstats.misses += 1;
                    }
                } else {
                    pstats.misses += 1;
                }
            } else if live_reuse > 0 {
                let lm = &mut lane_meta[lane];
                let lcp = common_prefix_len(&job.prompt_ids, &lm.cached_tokens);
                if lcp == lm.cached_tokens.len()
                    && lcp < job.prompt_ids.len()
                    && engine.lane_pos(lane) == lcp
                {
                    start_off = lcp;
                    cached_tokens = lcp;
                    lm.live_resumes += 1;
                    pstats.live_hits += 1;
                    pstats.cached_tokens_total += cached_tokens as u64;
                } else if let Some(cp_idx) = lm.best_checkpoint(&job.prompt_ids, lcp) {
                    let cp_pos = lm.checkpoints[cp_idx].pos;
                    if engine.restore_checkpoint_lane(lane, &lm.checkpoints[cp_idx]).is_ok() {
                        if cp_pos == job.prompt_ids.len() {
                            exact_logits = lm.checkpoints[cp_idx].logits.clone();
                        }
                        lm.cached_tokens.truncate(cp_pos);
                        lm.checkpoints.retain(|c| c.pos <= cp_pos);
                        lm.live_resumes += 1;
                        start_off = cp_pos;
                        cached_tokens = cp_pos;
                        pstats.live_hits += 1;
                        pstats.cached_tokens_total += cached_tokens as u64;
                    } else {
                        let _ = engine.reset_lane(lane);
                        lm.clear();
                        pstats.misses += 1;
                    }
                } else {
                    if prefix_cache_enabled {
                        park_lane_if_eligible(
                            &engine,
                            lane,
                            lm,
                            &mut parked,
                            &mut disk_spill,
                            &mut pstats,
                            max_checkpoints,
                        );
                    }
                    let _ = engine.reset_lane(lane);
                    lm.clear();
                    pstats.misses += 1;
                }
            } else {
                if prefix_cache_enabled {
                    park_lane_if_eligible(
                        &engine,
                        lane,
                        &mut lane_meta[lane],
                        &mut parked,
                        &mut disk_spill,
                        &mut pstats,
                        max_checkpoints,
                    );
                }
                let _ = engine.reset_lane(lane);
                lane_meta[lane].clear();
                pstats.misses += 1;
            }

            lane_meta[lane].last_used_tick = tick;
            lane_meta[lane].cacheable = use_pc;
            // Reclaim KV pages from idle sibling lanes if needed, then reserve elastic KV upfront
            // so long prompts resize the KV pool ONCE instead of repeatedly across chunks.
            {
                let target_len = (job.prompt_ids.len() + 2048).min(max_seq);
                let need_total_pages = target_len.div_ceil(64);
                let additional = need_total_pages.saturating_sub(engine.lanes[lane].pages.len());
                reclaim_idle_kv_pages(
                    &mut engine,
                    &active,
                    &mut lane_meta,
                    &mut parked,
                    &mut disk_spill,
                    &mut pstats,
                    prefix_cache_enabled,
                    max_checkpoints,
                    Some(lane),
                    additional,
                );
                if let Err(e) = engine.reserve_kv_for_prompt(lane, target_len) {
                    eprintln!("[qwen4-kv-elastic] upfront reserve failed: {e}");
                }
            }
            if !job.images.is_empty() {
                let spans: Vec<Qwen4ImageSpan> = job
                    .images
                    .iter()
                    .map(|(st, im)| Qwen4ImageSpan {
                        start: *st,
                        rows: im.rows,
                        cols: im.cols,
                    })
                    .collect();
                let mut img_rows: Vec<(usize, Vec<f32>)> = Vec::new();
                let mut enc_err: Option<String> = None;
                for (img_start, im) in &job.images {
                    if img_start + im.tokens() <= start_off {
                        continue;
                    }
                    let Some(ref vt) = vision_tower else {
                        enc_err = Some("vision tower is unavailable".into());
                        break;
                    };
                    match engine.vision_encode(vt, &im.patches, im.rows, im.cols) {
                        Ok((emb, st)) => {
                            eprintln!(
                                "[qwen4-vision] lane={lane} encoded {}x{} ({} tok) in {:.1} ms ({:.1} MiB transient VRAM)",
                                im.rows,
                                im.cols,
                                st.tokens,
                                st.ms,
                                st.device_bytes as f64 / (1024.0 * 1024.0),
                            );
                            img_rows.push((*img_start, emb));
                        }
                        Err(e) => {
                            enc_err = Some(format!("vision encode failed: {e}"));
                            break;
                        }
                    }
                }
                if let Some(msg) = enc_err {
                    let _ = job.tx.send(TokEvent::Error(msg));
                    continue;
                }
                engine.set_lane_images(lane, img_rows, spans);
            } else {
                engine.clear_lane_image_rows(lane);
            }
            if active.iter().all(|a| a.is_none()) {
                engine.spec_stats = Default::default();
            }

            active[lane] = Some(ActiveJob {
                job,
                phase: LanePhase::Prefill {
                    off: start_off,
                    cached_tokens,
                    exact_logits,
                },
            });
        }

        // 3a. Step all lanes currently in Prefill (1 chunk per lane for responsive interleaving).
        // When no lane is decoding and a long prefill is active, borrow the tail of `expert_pool`
        // with zero hipMalloc/hipFree to run large-chunk prefill (e.g. 8192-16384 tokens/pass)!
        {
            let any_decoding = active
                .iter()
                .any(|a| matches!(a, Some(ActiveJob { phase: LanePhase::Decode { .. }, .. })));
            if !any_decoding && !engine.is_large_prefill_borrowed() {
                let max_prefill_rem = active
                    .iter()
                    .filter_map(|a| match a {
                        Some(ActiveJob {
                            job,
                            phase:
                                LanePhase::Prefill {
                                    off,
                                    exact_logits: None,
                                    ..
                                },
                        }) => Some(job.prompt_ids.len().saturating_sub(*off)),
                        _ => None,
                    })
                    .max()
                    .unwrap_or(0);
                if max_prefill_rem > engine.prefill_chunk {
                    let _ = engine.begin_large_prefill_borrow(max_prefill_rem);
                }
            }
        }
        for lane in 0..n_lanes {
            if !matches!(active[lane], Some(ActiveJob { phase: LanePhase::Prefill { .. }, .. })) {
                continue;
            }
            let Some(mut act) = active[lane].take() else { continue };
            let mut keep_active = true;
            let use_pc = prefix_cache_enabled && act.job.cache_prompt;

            if let LanePhase::Prefill {
                off,
                cached_tokens,
                ref mut exact_logits,
            } = act.phase
            {
                let n = act.job.prompt_ids.len();
                let finish_prefill =
                    |logits: &[f32],
                     job: &mut ChatJob,
                     engine: &Qwen4Engine<B>,
                     lm: &mut LanePrefixState<Qwen4PrefixCheckpoint>,
                     last_pf: &mut Option<(usize, f64, f64)>|
                     -> Option<LanePhase> {
                        let pf_ms = job.submitted_at.elapsed().as_secs_f64() * 1000.0;
                        let computed = n.saturating_sub(cached_tokens);
                        if computed > 0 && pf_ms > 0.0 {
                            let tps = computed as f64 / (pf_ms / 1000.0);
                            *last_pf = Some((computed, tps, tps));
                        }
                        lm.live_prompt_end = n;
                        if use_pc && n >= 64 {
                            if let Ok(cp) = engine.capture_checkpoint_lane(
                                lane,
                                lm.cached_tokens.clone(),
                                Some(logits.to_vec()),
                            ) {
                                lm.store_checkpoint(cp, max_checkpoints);
                            }
                        }
                        let first_temp = if job.started_in_think {
                            job.thinking_temperature
                        } else {
                            job.temperature
                        };
                        let _ = job.tx.send(TokEvent::PrefillDone {
                            prompt_tokens: n,
                            cached_tokens,
                            prompt_ms: pf_ms,
                        });
                        let first_tok = sample_from_logits_penalized(
                            logits,
                            first_temp,
                            job.top_p,
                            job.top_k,
                            job.repetition_penalty,
                            &[],
                            &mut job.rng,
                        );
                        let is_stop = engine.is_stop_token(first_tok);
                        if !is_stop && job.tx.send(TokEvent::Token(first_tok)).is_err() {
                            return None;
                        }
                        if is_stop || job.max_tokens <= 1 {
                            let pf_eval = n.saturating_sub(cached_tokens);
                            let pf_tps = if pf_eval > 0 && pf_ms > 0.0 {
                                pf_eval as f64 * 1000.0 / pf_ms
                            } else {
                                0.0
                            };
                            let _ = job.tx.send(TokEvent::Done {
                                prompt_tokens: n,
                                cached_tokens,
                                completion_tokens: usize::from(!is_stop),
                                prompt_ms: pf_ms,
                                predicted_ms: 0.0,
                                draft_n: 0,
                                draft_n_accepted: 0,
                                finish_reason: if is_stop { "stop" } else { "length" },
                            });
                            eprintln!(
                                "[qwen4-server] lane={lane} prompt={n} (cached={cached_tokens}, {pf_ms:.0} ms, {pf_tps:.1} tok/s) gen={}",
                                usize::from(!is_stop)
                            );
                            return None;
                        }
                        let mut in_think = job.started_in_think;
                        if first_tok == crate::qwen4_chat::QWEN4_THINK_START {
                            in_think = true;
                        } else if first_tok == crate::qwen4_chat::QWEN4_THINK_END {
                            in_think = false;
                        }
                        let mut thermal = ThermalKickState::default();
                        if in_think && first_tok != crate::qwen4_chat::QWEN4_THINK_START {
                            thermal.think_window.push(first_tok);
                        }
                        Some(LanePhase::Decode {
                            cur: first_tok,
                            generated: 1,
                            cached_tokens,
                            pf_ms,
                            t_dec: Instant::now(),
                            spec_drafted0: engine.spec_stats.drafted,
                            spec_accepted0: engine.spec_stats.accepted,
                            recent_tokens: vec![first_tok],
                            in_think,
                            thermal,
                        })
                    };

                if let Some(lg) = exact_logits.take() {
                    engine.clear_lane_image_rows(lane);
                    match finish_prefill(
                        &lg,
                        &mut act.job,
                        &engine,
                        &mut lane_meta[lane],
                        &mut last_prefill_info,
                    ) {
                        Some(next_phase) => act.phase = next_phase,
                        None => keep_active = false,
                    }
                } else {
                    let pf_chunk = engine.active_prefill_chunk();
                    let mut take = (n - off).min(pf_chunk);
                    let mut hit_cut = false;
                    if use_pc {
                        if let Some(&next_cut) =
                            act.job.checkpoint_cuts.iter().find(|&&c| c > off && c < n)
                        {
                            if off + take >= next_cut {
                                take = next_cut - off;
                                hit_cut = true;
                            }
                        }
                    }
                    let is_last = off + take == n;
                    let chunk = &act.job.prompt_ids[off..off + take];
                    {
                        let target_len = (engine.lane_pos(lane) + chunk.len() + 64).min(max_seq);
                        let need_add = target_len
                            .div_ceil(64)
                            .saturating_sub(engine.lanes[lane].pages.len());
                        reclaim_idle_kv_pages(
                            &mut engine,
                            &active,
                            &mut lane_meta,
                            &mut parked,
                            &mut disk_spill,
                            &mut pstats,
                            prefix_cache_enabled,
                            max_checkpoints,
                            Some(lane),
                            need_add,
                        );
                    }
                    let next_chunk = if is_last {
                        None
                    } else {
                        let next_off = off + take;
                        let next_take = (n - next_off).min(pf_chunk);
                        Some(&act.job.prompt_ids[next_off..next_off + next_take])
                    };
                    match engine
                        .prefill_chunk_lane_with_prefetch(lane, chunk, next_chunk, is_last)
                        .map(|o| o.map(|s| s.to_vec()))
                    {
                        Ok(opt_logits) => {
                            lane_meta[lane].cached_tokens.extend_from_slice(chunk);
                            if hit_cut && !is_last {
                                if let Ok(cp) = engine.capture_checkpoint_lane(
                                    lane,
                                    lane_meta[lane].cached_tokens.clone(),
                                    None,
                                ) {
                                    lane_meta[lane].store_checkpoint(cp, max_checkpoints);
                                }
                            }
                            if is_last {
                                engine.clear_lane_image_rows(lane);
                                let lg = opt_logits.unwrap();
                                match finish_prefill(
                                    &lg,
                                    &mut act.job,
                                    &engine,
                                    &mut lane_meta[lane],
                                    &mut last_prefill_info,
                                ) {
                                    Some(next_phase) => act.phase = next_phase,
                                    None => keep_active = false,
                                }
                            } else {
                                act.phase = LanePhase::Prefill {
                                    off: off + take,
                                    cached_tokens,
                                    exact_logits: None,
                                };
                            }
                        }
                        Err(e) => {
                            eprintln!("[qwen4-server] lane={lane} prefill error: {e}");
                            let _ = act.job.tx.send(TokEvent::Error(format!("{e}")));
                            let _ = engine.reset_lane(lane);
                            lane_meta[lane].clear();
                            keep_active = false;
                        }
                    }
                }
            }
            if keep_active {
                active[lane] = Some(act);
            } else {
                lane_meta[lane].last_used_tick = tick;
            }
        }

        // Release any borrowed large-chunk prefill arena and restore displaced tail experts from
        // pinned RAM BEFORE entering Decode (or once no lanes remain in Prefill).
        if engine.is_large_prefill_borrowed() {
            let any_still_prefill = active.iter().any(|a| {
                matches!(
                    a,
                    Some(ActiveJob {
                        phase: LanePhase::Prefill {
                            exact_logits: None,
                            ..
                        },
                        ..
                    })
                )
            });
            let any_now_decode = active
                .iter()
                .any(|a| matches!(a, Some(ActiveJob { phase: LanePhase::Decode { .. }, .. })));
            if !any_still_prefill || any_now_decode {
                engine.end_large_prefill_borrow();
            }
        }

        // 3b. Step all Decode lanes:
        //   - Single active decode lane -> DFlash2 speculative decoding (337-645 tok/s)!
        //   - 2+ active decode lanes   -> True hardware-batched multi-lane decode (`decode_step_batch`)
        //                                 sharing 100% of dense + MoE + lm_head weight reads!
        let decode_lanes: Vec<usize> = (0..n_lanes)
            .filter(|&l| matches!(active[l], Some(ActiveJob { phase: LanePhase::Decode { .. }, .. })))
            .collect();

        let mut finalize_emitted_lane = |lane: usize,
                                     mut act: ActiveJob,
                                     emitted: &[u32],
                                     engine: &Qwen4Engine<B>,
                                     lm: &mut LanePrefixState<Qwen4PrefixCheckpoint>|
         -> Option<ActiveJob> {
            decoded_tokens_total += emitted.len() as u64;
            let LanePhase::Decode {
                mut cur,
                mut generated,
                cached_tokens,
                pf_ms,
                t_dec,
                spec_drafted0,
                spec_accepted0,
                mut recent_tokens,
                mut in_think,
                mut thermal,
            } = act.phase
            else {
                return Some(act);
            };
            let tk_enabled = thermal_kick_enabled();
            let tk_tokens = thermal_kick_tokens();
            let tk_delta = thermal_kick_delta();
            lm.cached_tokens.push(cur);
            if emitted.len() > 1 {
                lm.cached_tokens.extend_from_slice(&emitted[..emitted.len() - 1]);
            }
            debug_assert_eq!(lm.cached_tokens.len(), engine.lane_pos(lane));

            let mut finished = false;
            let mut finish_reason = "length";
            let mut finish_detail = "max_tokens";
            let mut disconnected = false;

            for &tid in emitted {
                if generated >= act.job.max_tokens {
                    finished = true;
                    finish_reason = "length";
                    finish_detail = "max_tokens";
                    break;
                }
                cur = tid;
                if tid == crate::qwen4_chat::QWEN4_THINK_START {
                    in_think = true;
                    thermal.reset_think();
                } else if tid == crate::qwen4_chat::QWEN4_THINK_END {
                    in_think = false;
                    thermal.reset_think();
                } else if in_think {
                    if let Some((reason, ktemp, kcnt)) = thermal.on_think_token(
                        tid,
                        act.job.thinking_temperature,
                        tk_enabled,
                        tk_tokens,
                        tk_delta,
                    ) {
                        eprintln!(
                            "[qwen4-server] lane={lane} thermal-kick #{kcnt} ({reason}): temp {:.2} -> {ktemp:.2} for {tk_tokens} tok",
                            act.job.thinking_temperature
                        );
                    }
                }
                if engine.is_stop_token(tid) {
                    finished = true;
                    finish_reason = "stop";
                    finish_detail = "eos_token";
                    break;
                }
                generated += 1;
                if recent_tokens.len() >= 256 {
                    recent_tokens.remove(0);
                }
                recent_tokens.push(tid);
                if act.job.tx.send(TokEvent::Token(tid)).is_err() {
                    disconnected = true;
                    break;
                }
                if generated >= act.job.max_tokens {
                    finished = true;
                    finish_reason = "length";
                    finish_detail = "max_tokens";
                    break;
                }
            }

            if !finished && engine.lane_pos(lane) + 2 >= max_seq {
                finished = true;
                finish_reason = "length";
                finish_detail = "max_seq";
            }

            if disconnected {
                let dec_s = t_dec.elapsed().as_secs_f64();
                let dec_n = generated.saturating_sub(1);
                let pf_eval = act.job.prompt_ids.len().saturating_sub(cached_tokens);
                let pf_tps = if pf_eval > 0 && pf_ms > 0.0 {
                    pf_eval as f64 * 1000.0 / pf_ms
                } else {
                    0.0
                };
                eprintln!(
                    "[qwen4-server] lane={lane} prompt={} (cached={cached_tokens}, {pf_ms:.0} ms, {pf_tps:.1} tok/s) gen={generated} ({:.1} tok/s) finish=disconnected pos={}/{max_seq} max_tokens={} ({})",
                    act.job.prompt_ids.len(),
                    dec_n as f64 / dec_s.max(1e-6),
                    engine.lane_pos(lane),
                    act.job.max_tokens,
                    if act.job.max_tokens_from_client { "client" } else { "default" },
                );
                None
            } else if finished {
                let use_pc = prefix_cache_enabled && act.job.cache_prompt;
                if use_pc
                    && engine.lane_pos(lane) > lm.live_prompt_end
                    && engine.lane_pos(lane) == lm.cached_tokens.len()
                {
                    if let Ok(cp) =
                        engine.capture_checkpoint_lane(lane, lm.cached_tokens.clone(), None)
                    {
                        lm.store_checkpoint(cp, max_checkpoints);
                    }
                }
                let dec_s = t_dec.elapsed().as_secs_f64();
                let dec_n = generated.saturating_sub(1);
                let pf_eval = act.job.prompt_ids.len().saturating_sub(cached_tokens);
                let pf_tps = if pf_eval > 0 && pf_ms > 0.0 {
                    pf_eval as f64 * 1000.0 / pf_ms
                } else {
                    0.0
                };
                let draft_n = engine.spec_stats.drafted.saturating_sub(spec_drafted0);
                let draft_n_accepted = engine.spec_stats.accepted.saturating_sub(spec_accepted0);
                let _ = act.job.tx.send(TokEvent::Done {
                    prompt_tokens: act.job.prompt_ids.len(),
                    cached_tokens,
                    completion_tokens: generated,
                    prompt_ms: pf_ms,
                    predicted_ms: dec_s * 1000.0,
                    draft_n,
                    draft_n_accepted,
                    finish_reason,
                });
                eprintln!(
                    "[qwen4-server] lane={lane} prompt={} (cached={cached_tokens}, {pf_ms:.0} ms, {pf_tps:.1} tok/s) gen={generated} ({:.1} tok/s) finish={finish_reason}({finish_detail}, last_tok={cur}) pos={}/{max_seq} max_tokens={} ({})",
                    act.job.prompt_ids.len(),
                    dec_n as f64 / dec_s.max(1e-6),
                    engine.lane_pos(lane),
                    act.job.max_tokens,
                    if act.job.max_tokens_from_client { "client" } else { "default" },
                );
                if cur == crate::qwen4_chat::QWEN4_ENDOFTEXT {
                    let tail_n = recent_tokens.len().min(24);
                    let tail_ids = &recent_tokens[recent_tokens.len() - tail_n..];
                    let mut tail_bytes = Vec::new();
                    for &t in tail_ids {
                        tail_bytes.extend_from_slice(tok_worker.token_bytes(t));
                    }
                    eprintln!(
                        "[qwen4-server] WARNING: unexpected <|endoftext|> (248044) after gen={generated}: last_{tail_n}_ids={tail_ids:?} text={:?}",
                        String::from_utf8_lossy(&tail_bytes),
                    );
                }
                None
            } else {
                act.phase = LanePhase::Decode {
                    cur,
                    generated,
                    cached_tokens,
                    pf_ms,
                    t_dec,
                    spec_drafted0,
                    spec_accepted0,
                    recent_tokens,
                    in_think,
                    thermal,
                };
                Some(act)
            }
        };

        if decode_lanes.len() == 1 {
            let lane = decode_lanes[0];
            if let Some(mut act) = active[lane].take() {
                {
                    let target_len = (engine.lane_pos(lane) + 8).min(max_seq);
                    let need_add = target_len
                        .div_ceil(64)
                        .saturating_sub(engine.lanes[lane].pages.len());
                    reclaim_idle_kv_pages(
                        &mut engine,
                        &active,
                        &mut lane_meta,
                        &mut parked,
                        &mut disk_spill,
                        &mut pstats,
                        prefix_cache_enabled,
                        max_checkpoints,
                        Some(lane),
                        need_add,
                    );
                }
                let step_res = if let LanePhase::Decode {
                    cur,
                    ref recent_tokens,
                    in_think,
                    ref thermal,
                    ..
                } = act.phase
                {
                    let step_temp = thermal.effective_temp(
                        in_think,
                        act.job.thinking_temperature,
                        act.job.temperature,
                    );
                    let has_rep = (act.job.repetition_penalty - 1.0).abs() > 1e-4;
                    if use_dflash && !has_rep {
                        engine.speculative_step_sampled_lane(
                            lane,
                            cur,
                            step_temp,
                            act.job.top_p,
                            act.job.top_k,
                            &mut act.job.rng,
                        )
                    } else if step_temp <= 1e-4 && !has_rep {
                        engine.decode_step_greedy_lane(lane, cur).map(|t| vec![t])
                    } else {
                        let recent = recent_tokens.clone();
                        engine.decode_step_lane(lane, cur).map(|lg| {
                            vec![sample_from_logits_penalized(
                                lg,
                                step_temp,
                                act.job.top_p,
                                act.job.top_k,
                                act.job.repetition_penalty,
                                &recent,
                                &mut act.job.rng,
                            )]
                        })
                    }
                } else {
                    Ok(Vec::new())
                };
                match step_res {
                    Ok(emitted) => {
                        if let Some(next_act) =
                            finalize_emitted_lane(lane, act, &emitted, &engine, &mut lane_meta[lane])
                        {
                            active[lane] = Some(next_act);
                        } else {
                            lane_meta[lane].last_used_tick = tick;
                        }
                    }
                    Err(e) => {
                        eprintln!("[qwen4-server] lane={lane} decode error: {e}");
                        let _ = act.job.tx.send(TokEvent::Error(format!("{e}")));
                        let _ = engine.reset_lane(lane);
                        lane_meta[lane].clear();
                        lane_meta[lane].last_used_tick = tick;
                    }
                }
            }
        } else if decode_lanes.len() >= 2 {
            // True batched multi-lane concurrency (up to 8 lanes per GPU pass)!
            for chunk_lanes in decode_lanes.chunks(8) {
                let mut taken: Vec<(usize, ActiveJob)> = Vec::with_capacity(chunk_lanes.len());
                for &lane in chunk_lanes {
                    if let Some(act) = active[lane].take() {
                        taken.push((lane, act));
                    }
                }
                if taken.is_empty() {
                    continue;
                }
                // Reclaim idle sibling lanes before batched decode so active lanes never exhaust
                // the shared KV pool while idle cached lanes hold unused pages.
                let total_need_pages: usize = taken
                    .iter()
                    .map(|(l, _)| {
                        (engine.lane_pos(*l) + 1)
                            .min(max_seq)
                            .div_ceil(64)
                            .saturating_sub(engine.lanes[*l].pages.len())
                    })
                    .sum();
                reclaim_idle_kv_pages(
                    &mut engine,
                    &active,
                    &mut lane_meta,
                    &mut parked,
                    &mut disk_spill,
                    &mut pstats,
                    prefix_cache_enabled,
                    max_checkpoints,
                    None,
                    total_need_pages,
                );
                // If ALL lanes are active and even after reclaiming every idle lane the shared KV
                // pool has no free/growable pages left, gracefully finish only the lane(s) needing
                // a new page (`finish_reason = "length"`) instead of crashing the entire batch!
                if total_need_pages
                    > engine.kv_pool.free_page_count() + engine.elastic_kv_growable_pages()
                {
                    let mut avail =
                        engine.kv_pool.free_page_count() + engine.elastic_kv_growable_pages();
                    let mut kept: Vec<(usize, ActiveJob)> = Vec::with_capacity(taken.len());
                    for (lane, act) in taken {
                        let need = (engine.lane_pos(lane) + 1)
                            .min(max_seq)
                            .div_ceil(64)
                            .saturating_sub(engine.lanes[lane].pages.len());
                        if need <= avail {
                            avail -= need;
                            kept.push((lane, act));
                        } else {
                            let (generated, cached_tokens, pf_ms, t_dec, spec_d0, spec_a0) =
                                match act.phase {
                                    LanePhase::Decode {
                                        generated,
                                        cached_tokens,
                                        pf_ms,
                                        t_dec,
                                        spec_drafted0,
                                        spec_accepted0,
                                        ..
                                    } => (
                                        generated,
                                        cached_tokens,
                                        pf_ms,
                                        t_dec,
                                        spec_drafted0,
                                        spec_accepted0,
                                    ),
                                    LanePhase::Prefill { .. } => {
                                        (0, 0, 0.0, Instant::now(), 0, 0)
                                    }
                                };
                            let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                            let draft_n = engine.spec_stats.drafted.saturating_sub(spec_d0);
                            let draft_n_accepted =
                                engine.spec_stats.accepted.saturating_sub(spec_a0);
                            eprintln!(
                                "[qwen4-kv] lane={lane} reached shared KV pool limit ({} tok); finishing gracefully with finish_reason=length (gen={generated})",
                                engine.kv_pool_tokens()
                            );
                            let _ = act.job.tx.send(TokEvent::Done {
                                prompt_tokens: act.job.prompt_ids.len(),
                                cached_tokens,
                                completion_tokens: generated,
                                prompt_ms: pf_ms,
                                predicted_ms: dec_ms,
                                draft_n,
                                draft_n_accepted,
                                finish_reason: "length",
                            });
                            let _ = engine.reset_lane(lane);
                            lane_meta[lane].clear();
                            lane_meta[lane].last_used_tick = tick;
                            avail = engine.kv_pool.free_page_count()
                                + engine.elastic_kv_growable_pages();
                        }
                    }
                    taken = kept;
                    if taken.is_empty() {
                        continue;
                    }
                }
                let mut reqs: Vec<BatchDecodeReq<'_>> = taken
                    .iter()
                    .map(|(lane, act)| {
                        let LanePhase::Decode {
                            cur,
                            ref recent_tokens,
                            in_think,
                            ref thermal,
                            ..
                        } = act.phase
                        else {
                            unreachable!()
                        };
                        let step_temp = thermal.effective_temp(
                            in_think,
                            act.job.thinking_temperature,
                            act.job.temperature,
                        );
                        BatchDecodeReq {
                            lane: *lane,
                            token: cur,
                            temperature: step_temp,
                            top_p: act.job.top_p,
                            top_k: act.job.top_k,
                            repetition_penalty: act.job.repetition_penalty,
                            recent_tokens: recent_tokens.as_slice(),
                            rng_state: act.job.rng,
                        }
                    })
                    .collect();
                let batch_res = engine.decode_step_batch(&mut reqs);
                let updated_rngs: Vec<u64> = reqs.iter().map(|r| r.rng_state).collect();
                drop(reqs);

                match batch_res {
                    Ok(next_toks) => {
                        for ((lane, mut act), (tok_id, new_rng)) in
                            taken.into_iter().zip(next_toks.into_iter().zip(updated_rngs))
                        {
                            act.job.rng = new_rng;
                            if let Some(next_act) = finalize_emitted_lane(
                                lane,
                                act,
                                &[tok_id],
                                &engine,
                                &mut lane_meta[lane],
                            ) {
                                active[lane] = Some(next_act);
                            } else {
                                lane_meta[lane].last_used_tick = tick;
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("[qwen4-server] batched decode error: {e}");
                        for (lane, act) in taken {
                            let _ = act.job.tx.send(TokEvent::Error(format!("{e}")));
                            let _ = engine.reset_lane(lane);
                            lane_meta[lane].clear();
                            lane_meta[lane].last_used_tick = tick;
                        }
                    }
                }
            }
        }

        // Lightweight periodic mid-stream rebalance on paged 16 GB GPUs so even a single long turn
        // adapts VRAM residency in real time when switching topics/domains!
        if !engine.pager.all_resident && periodic_rebalance_swaps > 0 && !decode_lanes.is_empty() {
            decode_steps_since_rebalance += 1;
            if decode_steps_since_rebalance >= 64 {
                decode_steps_since_rebalance = 0;
                let _ = engine.adaptive_rebalance(periodic_rebalance_swaps);
            }
        }

        // Refresh lock-free `/v1/tide/stats` JSON snapshot.
        *stats_json.lock().unwrap() = format_tide_stats(&engine, &pstats, &parked, &disk_spill);
    }
}

#[cfg(test)]
mod thermal_kick_tests {
    use super::{kv_admission_fits, ThermalKickState, KV_DECODE_HEADROOM_PAGES};

    #[test]
    fn normal_varied_tokens_never_kick() {
        let mut st = ThermalKickState::default();
        for tid in 100u32..600 {
            assert!(
                st.on_think_token(tid, 0.93, true, 12, 0.22).is_none(),
                "false positive kick on varied token {tid}"
            );
        }
        assert_eq!(st.kick_count, 0);
        assert!((st.effective_temp(true, 0.93, 0.6) - 0.93).abs() < 1e-6);
        assert!((st.effective_temp(false, 0.93, 0.6) - 0.6).abs() < 1e-6);
    }

    #[test]
    fn exact_periodic_loop_triggers_and_recovers() {
        let mut st = ThermalKickState::default();
        let motif = [11u32, 22, 33, 44, 55, 66];
        let mut fired = None;
        for step in 0..32 {
            let tid = motif[step % motif.len()];
            if let Some(ev) = st.on_think_token(tid, 0.60, true, 12, 0.22) {
                fired = Some(ev);
                break;
            }
        }
        let (reason, ktemp, kcnt) = fired.expect("periodic loop should trigger thermal kick");
        assert_eq!(reason, "periodic");
        assert_eq!(kcnt, 1);
        assert!((ktemp - 0.82).abs() < 1e-4);
        assert!((st.effective_temp(true, 0.60, 0.6) - 0.82).abs() < 1e-4);
        // Immediately cancels after </think> so final output is untouched low-pass 0.6!
        assert!((st.effective_temp(false, 0.60, 0.6) - 0.6).abs() < 1e-6);
        // After 12 tokens, returns smoothly to 0.60
        for tid in 1000u32..1012 {
            assert!(st.on_think_token(tid, 0.60, true, 12, 0.22).is_none());
        }
        assert!((st.effective_temp(true, 0.60, 0.6) - 0.60).abs() < 1e-6);
        // Cap stays safely below the 1.00 diffusive cliff even from 0.93
        let mut hi = ThermalKickState::default();
        let mut hi_temp = None;
        for step in 0..32 {
            if let Some((_, t, _)) = hi.on_think_token(motif[step % motif.len()], 0.93, true, 12, 0.22) {
                hi_temp = Some(t);
                break;
            }
        }
        assert!((hi_temp.unwrap() - 0.98).abs() < 1e-4);
    }

    #[test]
    fn greedy_and_disabled_never_kick() {
        let mut st = ThermalKickState::default();
        let motif = [1u32, 2, 3, 4, 5, 6];
        for step in 0..48 {
            assert!(st.on_think_token(motif[step % 6], 0.0, true, 12, 0.22).is_none());
            assert!(st.on_think_token(motif[step % 6], 0.93, false, 12, 0.22).is_none());
        }
        assert_eq!(st.kick_count, 0);
    }

    #[test]
    fn kv_admission_backpressure_never_deadlocks_and_defers_overflow() {
        let pool_1m = 1_048_576 / 64; // 16,384 pages
        let pool_2m = 2_097_152 / 64; // 32,768 pages
        let p_514k = 514_320usize.div_ceil(64);
        let p_369k = 369_000usize.div_ceil(64);
        let p_600k = 600_000usize.div_ceil(64);

        // Single request up to full max_seq is always admitted when active_count == 0
        assert!(kv_admission_fits(0, 0, pool_1m, KV_DECODE_HEADROOM_PAGES, pool_1m));
        // 514K + 369K fits concurrently inside 1M pool (with decode headroom)
        assert!(kv_admission_fits(
            1,
            p_369k + KV_DECODE_HEADROOM_PAGES,
            p_514k,
            KV_DECODE_HEADROOM_PAGES,
            pool_1m,
        ));
        // 514K + 600K exceeds 1M pool -> deferred until active finishes
        assert!(!kv_admission_fits(
            1,
            p_514k + KV_DECODE_HEADROOM_PAGES,
            p_600k,
            KV_DECODE_HEADROOM_PAGES,
            pool_1m,
        ));
        // 514K + 600K fits concurrently inside 2M shared KV pool!
        assert!(kv_admission_fits(
            1,
            p_514k + KV_DECODE_HEADROOM_PAGES,
            p_600k,
            KV_DECODE_HEADROOM_PAGES,
            pool_2m,
        ));
    }

    #[test]
    fn responses_api_parses_instructions_reasoning_tool_calls_and_outputs() {
        let req = serde_json::json!({
            "model": "qwen4-35b-a3b",
            "instructions": "You are a coding agent.",
            "reasoning": { "effort": "high", "summary": "auto" },
            "input": [
                { "role": "user", "content": [{ "type": "input_text", "text": "Read foo.rs" }] },
                { "type": "reasoning", "id": "rs_1", "summary": [], "content": [{ "type": "reasoning_text", "text": "Need to read foo.rs first." }] },
                { "type": "message", "id": "msg_1", "role": "assistant", "content": [{ "type": "output_text", "text": "Reading file." }] },
                { "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read", "arguments": "{\"path\":\"foo.rs\"}" },
                { "type": "function_call_output", "call_id": "call_1", "output": "fn main() {}" },
                { "role": "user", "content": "Explain it." }
            ]
        });
        let (msgs, imgs) = super::parse_responses_messages_and_images(&req, true, 1024).unwrap();
        assert!(imgs.is_empty());
        assert_eq!(msgs.len(), 5);
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[0].content, "You are a coding agent.");
        assert_eq!(msgs[1].role, "user");
        assert_eq!(msgs[1].content, "Read foo.rs");
        // Reasoning + assistant message + function_call must coalesce into ONE assistant turn!
        assert_eq!(msgs[2].role, "assistant");
        assert_eq!(msgs[2].reasoning_content.as_deref(), Some("Need to read foo.rs first."));
        assert_eq!(msgs[2].content, "Reading file.");
        assert_eq!(msgs[2].tool_calls.len(), 1);
        assert_eq!(msgs[2].tool_calls[0].id.as_deref(), Some("call_1"));
        assert_eq!(msgs[2].tool_calls[0].name, "read");
        assert_eq!(msgs[3].role, "tool");
        assert_eq!(msgs[3].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(msgs[3].content, "fn main() {}");
        assert_eq!(msgs[4].role, "user");
        assert_eq!(msgs[4].content, "Explain it.");

        let (en, eff, pres) = super::parse_thinking_controls(&req);
        assert_eq!(en, None);
        assert_eq!(eff.as_deref(), Some("high"));
        assert!(pres);
    }

    #[test]
    fn disk_spill_pool_roundtrip_and_lru_eviction() {
        let dir = std::env::temp_dir().join(format!("smalltide-spill-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut pool = super::Qwen4DiskSpillPool::new(
            Some(dir.clone()),
            16 * 1024 * 1024,
            2,
            4,
            0xABCD_1234,
            false,
        );
        assert!(pool.enabled());

        let make_conv = |tokens: Vec<u32>, seed: u8| -> super::ParkedConv<
            super::Qwen4PrefixCheckpoint,
            super::Qwen4KvSnapshot,
        > {
            let n = tokens.len();
            let cp = super::Qwen4PrefixCheckpoint {
                pos: n,
                rope_delta: -3,
                tokens: tokens.clone(),
                gdn_ssm: vec![seed; 64],
                gdn_conv: vec![seed.wrapping_add(1); 32],
                ple_conv: vec![seed.wrapping_add(2); 16],
                ple_prev: [101, 202],
                qsa_ik_tail: vec![seed.wrapping_add(3); 24],
                dflash_kv: Some(super::DFlash2KvSnapshot {
                    data: vec![seed.wrapping_add(4); 48],
                }),
                logits: Some(vec![0.25, -1.5, 3.75]),
            };
            let kv = super::Qwen4KvSnapshot {
                pos: n,
                pages_snap: super::Qwen4KvPagesSnapshot {
                    num_pages: 2,
                    num_qsa_layers: 10,
                    page_kv_bytes: 32,
                    page_sc_bytes: 8,
                    data: vec![seed.wrapping_add(5); 160],
                },
                ik_comp_groups: 4,
                ik_comp_row_bytes: 16,
                ik_comp_data: vec![seed.wrapping_add(6); 64],
            };
            let bytes = cp.host_bytes() + kv.host_bytes() + n * 4;
            super::ParkedConv {
                tokens,
                checkpoints: vec![cp],
                kv,
                prompt_end: n,
                resumes: 1,
                tick: 0,
                bytes,
            }
        };

        assert!(pool.spill(make_conv(vec![1, 2, 3, 4, 5], 7)).is_some());
        assert!(pool.spill(make_conv(vec![9, 8, 7, 6, 5], 11)).is_some());
        assert_eq!(pool.entries.len(), 2);

        // Exact prefix lookup on spilled conversation #1
        let (idx, reuse) = pool.find_best(&[1, 2, 3, 4, 5, 99], 0).unwrap();
        assert_eq!(reuse, 5);
        let (restored, _ms) = pool.take(idx).unwrap();
        assert_eq!(restored.tokens, vec![1, 2, 3, 4, 5]);
        assert_eq!(restored.checkpoints.len(), 1);
        assert_eq!(restored.checkpoints[0].rope_delta, -3);
        assert_eq!(restored.checkpoints[0].ple_prev, [101, 202]);
        assert_eq!(restored.checkpoints[0].gdn_ssm, vec![7u8; 64]);
        assert_eq!(
            restored.checkpoints[0].dflash_kv.as_ref().unwrap().data,
            vec![11u8; 48]
        );
        assert_eq!(
            restored.checkpoints[0].logits.as_deref(),
            Some(&[0.25f32, -1.5, 3.75][..])
        );
        assert_eq!(restored.kv.pages_snap.data, vec![12u8; 160]);
        assert_eq!(restored.kv.ik_comp_data, vec![13u8; 64]);
        assert_eq!(pool.entries.len(), 1);

        drop(pool);
        // Ephemeral Drop should unlink remaining spill files cleanly.
        let leftover = std::fs::read_dir(&dir).unwrap().count();
        assert_eq!(leftover, 0);

        // Persistent mode: survives Drop & reload on matching fingerprint, auto-purges on mismatch!
        {
            let mut p1 = super::Qwen4DiskSpillPool::new(
                Some(dir.clone()),
                16 * 1024 * 1024,
                2,
                4,
                0xCAFE_BEEF,
                true,
            );
            assert!(p1.spill(make_conv(vec![10, 20, 30, 40, 50], 3)).is_some());
        }
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        {
            let mut p2 = super::Qwen4DiskSpillPool::new(
                Some(dir.clone()),
                16 * 1024 * 1024,
                2,
                4,
                0xCAFE_BEEF,
                true,
            );
            assert_eq!(p2.entries.len(), 1);
            let (idx, reuse) = p2.find_best(&[10, 20, 30, 40, 50, 60], 0).unwrap();
            assert_eq!(reuse, 5);
            let (restored, _) = p2.take(idx).unwrap();
            assert_eq!(restored.tokens, vec![10, 20, 30, 40, 50]);
            // Persistent take keeps entry on disk!
            assert_eq!(p2.entries.len(), 1);
        }
        // Mismatched fingerprint (e.g. different LoRA/model) purges stale file on startup.
        {
            let p3 = super::Qwen4DiskSpillPool::new(
                Some(dir.clone()),
                16 * 1024 * 1024,
                2,
                4,
                0xDEAD_0001,
                true,
            );
            assert_eq!(p3.entries.len(), 0);
            assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

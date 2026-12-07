# Qwen4-35B-A3B Quality & VRAM Scaling Study

This document measures exact token-level fidelity (**Top-1 / Top-5 agreement**, full-vocabulary **KL divergence**, and **Perplexity**) alongside **DFlash 2 speculative decode speed (`tok/s`)** and real process VRAM (`nvidia-smi` delta) for **Qwen4-35B-A3B**.

**All numbers in this document use a single un-normalized ground-truth reference:**
> **Reference = official `Qwen/Qwen4-35B-A3B-FP8` with native BF16 dense layers + native BF16 `lm_head`, 100% VRAM resident (`36.92 GiB`, `10,240/10,240` experts).**

![SmallTide Qwen4-35B-A3B 12 GB Precision & VRAM Scaling](qwen4-vram-quality-scaling-12gb.png)

---

## Key Findings

1. **Zero paging degradation on 16 GB headless GPUs (`15.0–15.5 GiB` real VRAM, even with 16 GB system RAM / `6 GB` RAM pool):**
   - Matches `23.19 GiB` 100%-resident NVFP4 down to the fifth decimal place: **`92.30%` Top-1, `99.61%` Top-5, `KL = 0.04638`, `PPL = 3.267` (`+0.002` vs `3.265` FP8+BF16)** at **`168.8–189.2 tok/s`** (`0` NVMe reads).
2. **Zero paging degradation down to `10.2 GiB` (12 GB GPU) on 24–32 GB+ system RAM hosts:**
   - Because fast Tier-1 Pinned RAM DMA (`~0.04 ms`/slab, overlapped with `shared_mlp`) is always rescued, sizing `SMALLTIDE_EXPERT_RAM_MB` to hold the remaining expert overflow (`7–11 GB` RAM) keeps the exact **`92.30%` Top-1 / `99.61%` Top-5 / `0.04638` KL / `3.267` PPL** of 100%-resident NVFP4 all the way down to `10.2 GiB` at **`168.8 → 153.3 → 140.4 → 115.5 tok/s`**.
3. **Graceful decline on tight 16 GB system RAM hosts (`6 GB` RAM pool cap):**
   - Only the coldest Tier-2 NVMe tail is threshold-gated (`t=0.10`), staying **≥ 90% Top-1** (`99.2–99.7%` Top-5) against the full `36.92 GiB` FP8+BF16 reference down to **`13.6 GiB` real VRAM** (`91.91%` at `14.5 GiB`, `91.01%` at `14.2 GiB`, `90.24%` at `13.6 GiB`, `87.93%` at `13.1 GiB`).

---

## Methodology

- **Reference:** Official `Qwen/Qwen4-35B-A3B-FP8` (`[128, 128]` block-FP8 experts, `10,240/10,240` resident in VRAM) + native BF16 dense layers & BF16 `lm_head` (`36.92 GiB` real VRAM).
- **Hardware:** NVIDIA RTX PRO 6000 Blackwell (96 GB, CUDA), using `SMALLTIDE_EXPERT_VRAM_MB` + `SMALLTIDE_EXPERT_RAM_MB` to emulate 12–16 GB GPU VRAM & 16–32 GB system RAM budgets.
- **Real VRAM (`nvidia-smi` Δ):** Peak total GPU `memory.used` during execution minus idle GPU baseline (captures weights, KV pool, lanes, scratch, DFlash 2 drafter, and CUDA context).
- **Quality Harness (`--kl-dump` / `--kl-eval`):** Teacher-forced forward pass over 4 multi-domain passages (**`1,558` evaluated decode positions**: Rust lock-free ring buffer code, statistical mechanics / Bayesian ELBO math, historical narrative prose, and structured JSON telemetry).
  - **Top-1 / Top-5 Agreement:** Exact `argmax` / top-5 overlap (`temp = 0`, deterministic).
  - **KL Divergence (`D_KL(P_ref || P_cand)`):** Exact `f64` softmax (`T = 1.0`) summed over all **`248,320`** vocabulary entries.
  - **Perplexity (`PPL`):** Exact teacher-forced `exp(mean NLL)` on the evaluation corpus.
- **Speed (`DFlash 2`):** Greedy (`temp = 0.0`) speculative decode throughput (`tok/s`) and mean accepted length (`AL`) over 2×256-token live generations in the same process.
- **Common Runtime Config:** Elastic KV `32K → 256K` (`SMALLTIDE_KV_INITIAL_TOKENS=32768`, `SMALLTIDE_MAX_SEQ=262144`), `2` lanes, `SMALLTIDE_PREFILL_CHUNK=256`, `SMALLTIDE_PRIORS_UPDATE=0` (fixed warm-start priors so every run starts identically).

---

## 1. Precision & Descending VRAM Scaling (Reference = `FP8 + BF16 Dense`)

| Config | Real VRAM | VRAM Resident | Top-1 | Top-5 | KL Mean (Median) | PPL (ΔPPL) | Skipped Wt | DFlash 2 Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ref: FP8 + BF16 dense (100% VRAM)** | **36.92 GiB** | `10,240/10,240` | **100.00%** | **100.00%** | `0.00000` (`0.00000`) | **3.265** (`+0.000`) | 0.00% | 155.7 tok/s (`AL=3.24`) |
| **FP8 + FP8 dense (100% VRAM)** | **34.62 GiB** | `10,240/10,240` | **93.58%** | **99.74%** | `0.02785` (`0.00360`) | **3.260** (`-0.005`) | 0.00% | **234.9 tok/s** (`AL=3.11`) |
| **NVFP4 + BF16 dense (100% VRAM)** | **25.29 GiB** | `10,240/10,240` | **93.52%** | **100.00%** | `0.04120` (`0.00593`) | **3.256** (`-0.009`) | 0.00% | 151.0 tok/s (`AL=2.91`) |
| **NVFP4 + FP8 dense (100% VRAM)** | **23.19 GiB** | `10,240/10,240` | **92.30%** | **99.61%** | `0.04638` (`0.00674`) | **3.267** (`+0.002`) | 0.00% | **251.3 tok/s** (`AL=3.10`) |
| **NVFP4 16 GB Headless (`15.5G`, `6G RAM`)** | **15.47 GiB** | `6,928/10,240` | **92.30%** | **99.61%** | `0.04638` (`0.00674`) | **3.267** (`+0.002`) | 0.00% | **168.8 tok/s** (`AL=2.74`) |
| **NVFP4 16 GB Safe (`15.0G`, `6G RAM`)** | **15.00 GiB** | `6,632/10,240` | **92.30%** | **99.61%** | `0.04638` (`0.00674`) | **3.267** (`+0.002`) | 0.00% | **170.5 tok/s** (`AL=2.74`) |
| **NVFP4 16 GB Mid (`14.5G`, `6G RAM`)** | **14.54 GiB** | `6,337/10,240` | **91.91%** | **99.68%** | `0.05191` (`0.00759`) | **3.262** (`-0.003`) | 0.44% | **143.1 tok/s** (`AL=2.66`) |
| **NVFP4 16 GB Monitor/DWM (`14.1G`, `7G RAM`)** | **14.27 GiB** | `6,100/10,240` | **92.30%** | **99.61%** | `0.04638` (`0.00674`) | **3.267** (`+0.002`) | 0.00% | **153.3 tok/s** (`AL=2.74`) |
| **NVFP4 16 GB Monitor/DWM (`14.1G`, `6G RAM`)** | **14.23 GiB** | `6,100/10,240` | **91.01%** | **99.68%** | `0.07167` (`0.00961`) | **3.291** (`+0.026`) | 1.36% | **137.2 tok/s** (`AL=2.71`) |
| **NVFP4 `13.5G` (`6G RAM`)** | **13.60 GiB** | `5,760/10,240` | **90.24%** | **99.23%** | `0.11025` (`0.01258`) | **3.389** (`+0.124`) | 2.91% | **116.0 tok/s** (`AL=2.79`) |
| **NVFP4 `13.0G` (`6G RAM`)** | **13.11 GiB** | `5,457/10,240` | **87.93%** | **98.78%** | `0.16120` (`0.01698`) | **3.541** (`+0.276`) | 4.70% | **100.4 tok/s** (`AL=2.46`) |

> **Why is `FP8 + FP8 dense` `93.58%` Top-1 while PPL stays flat (`3.260` vs `3.265`)?**  
> On a 248K-vocab model, ~6–7% of positions are near-ties between two equally plausible tokens; even pure BF16→FP8 dense quantization (`KL = 0.028`) flips those ties without hurting perplexity or Top-5 (`99.74–100.0%`). Crucially, `NVFP4 + FP8 dense` at **15.0–15.5 GiB headless** matches `23.19 GiB` 100%-resident NVFP4 identically (`92.30%` Top-1, `KL = 0.04638`, `PPL = 3.267`, `0.00%` skipped weight).

---

## 2. Scaling Down to 8–12 GB GPUs with Tier-1 Pinned RAM & 2-Pass DMA Overlap (24–32 GB+ System RAM)

Whenever `VRAM + Tier-1 Pinned RAM ≥ 17.5 GiB` (`0` experts on NVMe, `0.00%` skipped routing weight), output logits are bit-identical to `23.19 GiB` 100%-resident `NVFP4 + FP8 dense` — preserving **`92.30%` Top-1 / `99.61%` Top-5 / `0.04638` KL / `3.267` PPL** vs the `FP8 + BF16 dense` reference all the way down to **`7.78 GiB` real VRAM** (with Hit/Rescue 2-Pass compute-DMA overlap hiding Tier-1 PCIe transfers behind VRAM-hit MoE compute):

| **GPU Class** | Real VRAM | Tier-1 Pinned DRAM | VRAM Resident (Live Hit) | Top-1 (Full DRAM) | Top-1 (11G DRAM Cap / NVMe) | KL (Full) | PPL (Full) | DFlash 2 Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ref (`FP8 + BF16 dense`)** | **36.92 GiB** | `0 GiB` | `10,240/10,240` (100%) | **100.00%** | — | `0.00000` | 3.265 | 155.7 tok/s |
| **24 GB+ (`NVFP4 + FP8 dense`)** | **23.19 GiB** | `0 GiB` | `10,240/10,240` (100%) | **92.30%** | — | `0.04638` | 3.267 | **251.3 tok/s** |
| **16 GB Headless** | **15.12 GiB** | `6 GiB` | `6,691/10,240` (65.3% / 76.9%) | **92.30%** | `92.30%` (`0.0%` skip) | `0.04638` | 3.267 | **175.5 tok/s** |
| **16 GB Monitor / DWM** | **14.11 GiB** | `7 GiB` | `6,100/10,240` (59.6% / 72.2%) | **92.30%** | `92.30%` (`0.0%` skip) | `0.04638` | 3.267 | **176.4 tok/s** |
| **12 GB Headless** | **11.71 GiB** | `9 GiB` | `4,918/10,240` (48.0% / 62.0%) | **92.30%** | `92.30%` (`0.0%` skip) | `0.04638` | 3.267 | **139.5 tok/s** |
| **12 GB Monitor / WDDM** | **10.15 GiB** | `11 GiB` | `3,972/10,240` (38.8% / 53.5%) | **92.30%** | `92.30%` (`0.0%` skip) | `0.04638` | 3.267 | **114.9 tok/s** |
| **10 GB Class** | **8.75 GiB** | `12 GiB` | `3,144/10,240` (30.7% / 45.6%) | **92.30%** | `91.59%` (`1.1%` skip) | `0.04638` | 3.267 | **100.9 tok/s** |
| **8 GB Class** | **7.78 GiB** | `14 GiB` | `2,316/10,240` (22.6% / 37.6%) | **92.30%** | `87.23%` (`5.5%` skip) | `0.04638` | 3.267 | **91.6 tok/s** |

*(Measured on RTX PRO 6000 PCIe Gen5 x16 with VRAM/RAM caps; consumer PCIe Gen4 x8–x16 cards retain the exact same 0.00% skipped-weight fidelity with proportionally lower rescue-DMA bandwidth.)*

---

## 3. Real VRAM Accounting (Why Headless / iGPU Display Matters)

With `SMALLTIDE_QWEN4_DENSE=fp8`, `SMALLTIDE_QWEN4_LM_HEAD=fp8`, Elastic KV (`32K → 256K`), `2` lanes, and DFlash 2, fixed non-expert VRAM is **`3.94 GiB`**:

| Component | Real VRAM |
|---|---:|
| Dense layers + embeddings + `lm_head` (FP8) | `2.18 GiB` |
| DFlash 2 drafter (5L FP8) | `0.31 GiB` |
| Elastic KV initial pool (`32K` tokens) | `0.32 GiB` |
| 2 concurrent lanes (DeltaNet recurrent state + buffers) | `0.44 GiB` |
| Workspace + activation scratch | `0.28 GiB` |
| CUDA context + cuBLAS workspace | `0.41 GiB` |
| **Fixed non-expert total** | **`3.94 GiB`** |

- On a **headless 16 GB GPU** (no monitor / no Windows `dwm.exe` on the dGPU), `~15.0–15.5 GiB` is available → `11.1–11.6 GiB` for the expert pool (`6,632–6,928` NVFP4 experts). The remaining `3,312–3,608` experts (`5.5–5.9 GiB`) fit **100% inside a `6 GB` RAM pool** — zero NVMe reads even on a 16 GB system RAM PC.
- When a monitor is plugged into the dGPU (`dwm.exe` + desktop consuming `~1.5–2.0 GiB`), usable VRAM drops to `~14.1–14.2 GiB`; increasing `SMALLTIDE_EXPERT_RAM_MB=7168` (`7 GB` RAM on 24–32 GB+ RAM hosts) restores `0` NVMe reads (`92.30%` Top-1, `0.04638` KL) and adds **+16–28 tok/s**.

---

## 4. Reproducing Locally

`smalltide-cli` includes built-in `--kl-dump` and `--kl-eval` flags for Qwen4:

```powershell
# 1. Dump ground-truth reference logits (official FP8 + BF16 dense, 100% VRAM resident):
$env:SMALLTIDE_ENGINE="qwen4"; $env:SMALLTIDE_MODEL_DIR="models\Qwen4-35B-A3B-FP8"
$env:SMALLTIDE_QWEN4_DENSE="bf16"; $env:SMALLTIDE_QWEN4_LM_HEAD="bf16"
$env:SMALLTIDE_EXPERT_VRAM_MB="0"; $env:SMALLTIDE_EXPERT_RAM_MB="0"
.\target\release\smalltide-cli.exe run --kl-corpus corpus.txt --kl-dump ref_logits.bin

# 2. Evaluate any emulated VRAM/RAM configuration against the FP8+BF16 reference:
$env:SMALLTIDE_MODEL_DIR="models\Qwen4-35B-A3B-NVFP4"
$env:SMALLTIDE_QWEN4_DENSE="fp8"; $env:SMALLTIDE_QWEN4_LM_HEAD="fp8"
$env:SMALLTIDE_EXPERT_VRAM_MB="11800"; $env:SMALLTIDE_EXPERT_RAM_MB="6144"
.\target\release\smalltide-cli.exe run --kl-corpus corpus.txt --kl-eval ref_logits.bin
```
